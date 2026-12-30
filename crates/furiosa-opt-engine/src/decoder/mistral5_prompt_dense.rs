//! NemoChonk (Mistral 5)'s dense feed-forward layer and router for a prompt's 256 rows (innergate, 2026-12-30).
//!
//! [`dense256`] is `mistral5_dense` in the way of `mistral5_prompt_rows::shared256`, 24 middle values a slice; the
//! clusters' halves of its sums meet in [`dense_end256`]. [`router256`] is `mistral5_front` and `mistral5_route` in one
//! launch: a prompt a cluster, every slice two of the 512 logits and four of the 768 latent values from the same rows in
//! its registers, then a row a slice for the choice.

use super::mistral5_gdp_block::{Times, alloc, timed, upload};
use super::mistral5_gdp_prompt::{Blk, Half, In, PromptRows, Quad, Spread, Sub, Tok, Two, random_rows, spread};
use super::mistral5_layer::{floats, halves, ints, read};
use super::mistral5_prompt_rows::{Copy, Dozen, Halves, Joined, Ring, Up, both_halves};
use super::mistral5_route::{Exp, Top, choose, route_row10};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::io;

axes![Three = 3, Eight = 8, Duo = 2, Four = 4, Latent = 768];

type Chip = m![1];
type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Quad, Sub], E>;
type Middle = m![Two, Blk, Tok, Three, Eight];

/// `mistral5_dense::W1` and `W2`.
pub type W1 = HbmTensor<bf16, Chip, m![Half, Quad, Sub, Three, Eight, In]>;
pub type W2 = HbmTensor<bf16, Chip, m![Half, Quad, Sub, Copy, Ring, Dozen, Three, Eight]>;

/// Eight tokens' middle values.
fn up_block(
    device: &mut Device,
    weights: &Dm<bf16, m![Three, Eight, In]>,
    rows: &Spread,
    h: &mut Dm<f32, Middle>,
    prompt: usize,
    block: usize,
) {
    let rows = rows
        .view()
        .tile::<m![Two], 1, m![1 # 2, Blk, Tok, In / 1024, In % 16]>(prompt)
        .tile::<m![Blk], 1, m![1 # 2, 1 # 16, Tok, In / 1024, In % 16]>(block);
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Tok], m![In]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, Sub], m![Tok, In / 1024, In / 16 % 64]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Three, Eight, In / 16], m![In % 16]>()
        .collect::<m![Three, Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Three, Eight, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Three, Eight]>()
        .contract_lane::<m![Three, Eight], m![Tok]>(LaneMode::Interleaved)
        .transpose::<m![Three, Eight / 2, Tok], m![Eight % 2 # 8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit_view(
            h.view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok, Three, Eight]>(prompt)
                .tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok, Three, Eight]>(block),
        );
}

/// `bf16((16 bf16(max(tanh(h / 16), 0)))^2)`.
fn activate(device: &mut Device, h: &Dm<f32, Middle>) -> Dm<bf16, Middle> {
    let t: Dm<bf16, Middle> = device
        .main
        .begin(h.view())
        .fetch::<m![Two, Blk, Tok, Three], m![Eight]>()
        .collect::<m![Two, Blk, Tok, Three], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Two, Blk, Tok, Three, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_concat::<m![Two, Blk, Tok, Three], m![Eight]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![Eight # 16]>()
        .commit_trim::<m![Eight]>()
        .commit();
    device
        .main
        .begin(t.view())
        .fetch::<m![Two, Blk, Tok, Three], m![Eight]>()
        .fetch_cast::<f32>()
        .collect::<m![Two, Blk, Tok, Three], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Two, Blk, Tok, Three, Eight / 4], m![Eight % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 256.0f32)
        .vector_widen_concat::<m![Two, Blk, Tok, Three], m![Eight]>()
        .vector_final()
        .cast::<bf16, m![Eight # 16]>()
        .commit_trim::<m![Eight]>()
        .commit()
}

/// The dense layer over 256 rows, before the clusters' halves are added.
#[device(chip = 1)]
pub fn dense256(device: &mut Device, w1: &W1, w2: &W2, rows: &PromptRows, out: &mut Halves) {
    let rows = spread(device, rows);
    let w1: Dm<bf16, m![Three, Eight, In]> = w1.to_dm(&mut device.tdma);
    let mut h: Dm<f32, Middle> = DmTensor::new();
    up_block(device, &w1, &rows, &mut h, 0, 0);
    let w2: Dm<bf16, m![Copy, Ring, Dozen, Three, Eight]> = w2.to_dm(&mut device.tdma);
    #[unroll]
    for block in 1..16 {
        up_block(device, &w1, &rows, &mut h, 0, block);
    }
    #[unroll]
    for block in 0..16 {
        up_block(device, &w1, &rows, &mut h, 1, block);
    }
    let a = activate(device, &h);
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Tok], m![Two, Blk, Three, Eight # 16]> = device
        .sub
        .begin(a.view())
        .fetch::<m![Tok, Two, Blk, Three], m![Eight]>()
        .collect::<m![Tok, Two, Blk, Three], m![Eight # 16]>()
        .to_trf();
    let sums: DmTensor<f32, Chip, m![Half], m![Copy, Ring], m![Two, Blk, Dozen, Tok]> = device
        .main
        .begin(w2.view())
        .fetch::<m![Two, Blk, Copy, Ring, Dozen, Three], m![Eight]>()
        .collect::<m![Two, Blk, Copy, Ring, Dozen, Three], m![Eight # 16]>()
        .contract_outer::<m![Two, Blk, Copy, Ring, Dozen, Three, 1], m![1, Eight # 16], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Two, Blk, Copy, Ring, Dozen]>()
        .contract_lane::<m![Two, Blk, Copy, Ring, Dozen], m![Tok]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Copy, Ring], m![Two, Blk, Dozen]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Tok]>()
        .commit();
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The halves of [`dense256`]'s sums added and rounded.
#[device(chip = 1)]
pub fn dense_end256(device: &mut Device, sums: &Halves, out: &mut Joined) {
    let sums = both_halves(device, sums);
    let y: Up<bf16, m![Blk, Tok, Dozen]> = device
        .main
        .begin(sums.view())
        .fetch::<m![Blk, Dozen], m![Tok]>()
        .collect::<m![Blk, Dozen], m![Tok]>()
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Blk, Dozen / 4, Tok], m![Dozen % 4 # 16]>()
        .commit_trim::<m![Dozen % 4]>()
        .commit();
    let mut whole: DmTensor<bf16, Chip, m![Two], m![Blk, Tok, 1 # 2], m![Copy, Ring, Dozen]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The router's weights and the experts' down-projection in the checkpoint's order.
pub type Gate = HbmTensor<bf16, Chip, m![Exp, In]>;
pub type Down = HbmTensor<bf16, Chip, m![Latent, In]>;
/// 256 times the experts' biases, and 256 times 511 to 0.
pub type Bias = HbmTensor<f32, Chip, m![Two, Blk, Tok, Exp]>;
pub type Ranks = HbmTensor<i32, Chip, m![Two, Blk, Tok, Exp]>;
pub type LatentOut = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Latent]>;
/// 16 times `mistral5_route::RoutePicked` and `RouteWeights`.
pub type Picked = HbmTensor<i32, Chip, m![Two, Blk, Tok, Top, 1 # 8]>;
pub type Weights = HbmTensor<f32, Chip, m![Two, Blk, Tok, Top, 1 # 8]>;

/// A prompt a cluster.
type Of<D, E> = DmTensor<D, Chip, m![Two], m![Quad, Sub], E>;
type DownSl = m![Latent / 4 % 64, Latent / 256 # 4];
/// A row a slice.
type RowSl = m![Blk, Tok, 1 # 2];
type Prompt = DmTensor<bf16, Chip, m![Two], m![Quad, In / 16 % 64], m![Blk, Tok, In / 1024, In % 16]>;

/// Eight tokens' logits and latent values.
#[allow(clippy::too_many_arguments)]
fn router_block(
    device: &mut Device,
    gate: &Of<bf16, m![Duo, In]>,
    down: &Of<bf16, m![Four, In]>,
    rows: &Prompt,
    logits: &mut Of<f32, m![Blk, Tok, Duo]>,
    latent: &mut Of<bf16, m![Blk, Tok, Four]>,
    block: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![Two], m![Quad, Sub], m![Tok], m![In]> = device
        .sub
        .begin(rows.view().tile::<m![Blk], 1, m![1 # 16, Tok, In / 1024, In % 16]>(block))
        .fetch::<m![Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, Sub], m![Tok, In / 1024, In / 16 % 64]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(gate.view())
        .fetch::<m![Duo, In / 16], m![In % 16]>()
        .collect::<m![Duo, In / 16], m![In % 16]>()
        .contract_outer::<m![Duo, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Duo]>()
        .contract_lane::<m![Duo], m![Tok]>(LaneMode::Interleaved)
        .transpose::<m![Tok], m![Duo # 8]>()
        .commit_trim::<m![Duo]>()
        .commit_view(logits.view_mut().tile::<m![Blk], 1, m![1 #{!} 16, Tok, Duo]>(block));
    device
        .main
        .begin(down.view())
        .fetch::<m![Four, In / 16], m![In % 16]>()
        .collect::<m![Four, In / 16], m![In % 16]>()
        .contract_outer::<m![Four, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Four]>()
        .contract_lane::<m![Four], m![Tok]>(LaneMode::Interleaved)
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Tok], m![Four # 16]>()
        .commit_trim::<m![Four]>()
        .commit_view(latent.view_mut().tile::<m![Blk], 1, m![1 #{!} 16, Tok, Four]>(block));
}

/// The router's choice for 256 rows, and the rows the experts take.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn router256(
    device: &mut Device,
    gate: &Gate,
    down: &Down,
    bias: &Bias,
    ranks: &Ranks,
    rows: &PromptRows,
    latent: &mut LatentOut,
    picked: &mut Picked,
    weights: &mut Weights,
) {
    let once: DmTensor<bf16, Chip, m![Two], m![Blk % 4, In / 16 % 64], m![Blk / 4, Tok, In / 1024, In % 16]> =
        rows.to_dm(&mut device.tdma);
    let rows: Prompt = device
        .main
        .begin(once.view())
        .fetch::<m![Blk / 4, Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, In / 16 % 64], m![Blk / 4, Tok, In / 1024, Blk % 4]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 64,
        })
        .collect::<m![Blk / 4, Tok, In / 1024, Blk % 4], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit();
    let gate: DmTensor<bf16, Chip, m![Two], m![Exp / 2], m![Exp % 2, In]> = gate.to_dm(&mut device.tdma);
    let down: DmTensor<bf16, Chip, m![Two], DownSl, m![Latent % 4, In]> = down.to_dm(&mut device.tdma);
    // SAFETY (both): the same bytes under the slices' own names; the slices that hold no weights compute and are not read.
    let gate: Of<bf16, m![Duo, In]> = unsafe { gate.reshape() };
    let down: Of<bf16, m![Four, In]> = unsafe { down.reshape() };
    let mut g: Of<f32, m![Blk, Tok, Duo]> = DmTensor::new();
    let mut x: Of<bf16, m![Blk, Tok, Four]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        router_block(device, &gate, &down, &rows, &mut g, &mut x, block);
    }
    // SAFETY (both): back to the names of the outputs.
    let g: DmTensor<f32, Chip, m![Two], m![Exp / 2], m![Blk, Tok, Exp % 2]> = unsafe { g.reshape() };
    let x: DmTensor<bf16, Chip, m![Two], DownSl, m![Blk, Tok, Latent % 4]> = unsafe { x.reshape() };
    let mut logits: DmTensor<f32, Chip, m![Two], RowSl, m![Exp]> = DmTensor::new();
    g.view().to_dm_view(&mut device.tdma, logits.view_mut());
    let mut whole: DmTensor<bf16, Chip, m![Two], RowSl, m![Latent]> = DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole.view().to_hbm_view(&mut device.tdma, latent.view_mut());
    let bias = bias.to_dm(&mut device.tdma);
    let ranks = ranks.to_dm(&mut device.tdma);
    let (indices, scaled) = choose::<m![Two], RowSl>(device, logits, bias, ranks);
    indices.view().to_hbm_view(&mut device.tdma, picked.view_mut());
    scaled.view().to_hbm_view(&mut device.tdma, weights.view_mut());
}

/// The three kernels on random values against the host's f64 with the kernels' roundings; the choice against
/// `mistral5_route::route_row10`.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const ROWS: usize = 256;
    const WIDTH: usize = 3072;
    const MID: usize = 12288;
    const LATENT: usize = 768;
    const EXPERTS: usize = 512;
    const PICKS: usize = 10;
    let as_bytes = |values: &[bf16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    let mut taken = 0;
    let mut random = |count: usize, by: f32| -> Vec<bf16> {
        taken += 1;
        let rows = random_rows((count + 1000 * taken).div_ceil(WIDTH));
        halves(&rows[2000 * taken..][..count * 2]).into_iter().map(|v| bf16::from_f32(v.to_f32() * by)).collect()
    };
    let f = |v: &bf16| f64::from(v.to_f32());
    let round = |v: f64| f64::from(bf16::from_f32(v as f32).to_f32());
    let (w1, w2) = (random(MID * WIDTH, 0.02), random(MID * WIDTH, 0.01));
    let rows = random(ROWS * WIDTH, 2.0);
    let (gate, down) = (random(EXPERTS * WIDTH, 0.05), random(LATENT * WIDTH, 0.05));
    let bias: Vec<f32> = random(EXPERTS, 0.2).iter().map(|v| v.to_f32()).collect();

    // `w2` as the chip has it: [mid / 24, out, mid % 24].
    let dense_want: Vec<f64> = (rows.par_chunks_exact(WIDTH))
        .flat_map_iter(|x| {
            let x: Vec<f32> = x.iter().map(|x| x.to_f32()).collect();
            let mut y = vec![0f64; WIDTH];
            for m in 0..MID {
                let h: f64 = w1[m * WIDTH..][..WIDTH].iter().zip(&x).map(|(w, x)| f(w) * f64::from(*x)).sum();
                let t = round((h / 16.0).tanh()).max(0.0);
                let a = round((16.0 * t) * (16.0 * t));
                if a != 0.0 {
                    let part = &w2[m / 24 * WIDTH * 24..];
                    y.iter_mut().enumerate().for_each(|(o, y)| *y += a * f(&part[o * 24 + m % 24]));
                }
            }
            y
        })
        .collect();
    let product = |weights: &[bf16]| -> Vec<f64> {
        (rows.par_chunks_exact(WIDTH))
            .flat_map_iter(|x| {
                let of = |w: &[bf16]| w.iter().zip(x).map(|(w, x)| f(w) * f(x)).sum::<f64>();
                weights.chunks_exact(WIDTH).map(of).collect::<Vec<f64>>()
            })
            .collect()
    };
    let (logits, latent_want) = (product(&gate), product(&down));

    let (w1_on, w2_on) = (upload(device, as_bytes(&w1)).await?, upload(device, as_bytes(&w2)).await?);
    let rows_on = upload(device, as_bytes(&rows)).await?;
    let (gate_on, down_on) = (upload(device, as_bytes(&gate)).await?, upload(device, as_bytes(&down)).await?);
    let biases: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().repeat(ROWS);
    let bias_on = upload(device, biases).await?;
    let ranks: Vec<u8> = (0..EXPERTS as i32).rev().flat_map(i32::to_le_bytes).collect::<Vec<u8>>().repeat(ROWS);
    let ranks_on = upload(device, ranks).await?;
    let sums_out = alloc(device, 2 * ROWS * WIDTH * 4)?;
    let dense_out = alloc(device, ROWS * WIDTH * 2)?;
    let latent_out = alloc(device, ROWS * LATENT * 2)?;
    let (picks_out, weights_out) = (alloc(device, ROWS * PICKS * 32)?, alloc(device, ROWS * PICKS * 32)?);
    let mut spans: [Vec<f64>; 3] = Default::default();
    for _ in 0..10 {
        let mut times = Times::new();
        let (a, b, x): (W1, W2, PromptRows) = (tensor(&w1_on)?, tensor(&w2_on)?, tensor(&rows_on)?);
        let mut y: Halves = tensor(&sums_out)?;
        timed!(times, "dense", dense256, (&mut *device, &a, &b, &x, &mut y));
        let (y, mut u): (Halves, Joined) = (tensor(&sums_out)?, tensor(&dense_out)?);
        timed!(times, "dense end", dense_end256, (&mut *device, &y, &mut u));
        let (g, d): (Gate, Down) = (tensor(&gate_on)?, tensor(&down_on)?);
        let (b, r): (Bias, Ranks) = (tensor(&bias_on)?, tensor(&ranks_on)?);
        let (mut l, mut p, mut w): (LatentOut, Picked, Weights) =
            (tensor(&latent_out)?, tensor(&picks_out)?, tensor(&weights_out)?);
        timed!(times, "router", router256, (&mut *device, &g, &d, &b, &r, &x, &mut l, &mut p, &mut w));
        spans.iter_mut().zip(times.spans).for_each(|(all, (_, us))| all.push(us));
    }

    let mut report = Vec::new();
    for (name, out, want, row) in [("dense", &dense_out, &dense_want, WIDTH), ("latent", &latent_out, &latent_want, LATENT)] {
        let got: Vec<f64> = halves(&read(device, out).await?).iter().map(f).collect();
        let rms = (want.iter().map(|w| w * w).sum::<f64>() / want.len() as f64).sqrt();
        let off = |shift: usize| {
            let wrong = |&(at, g): &(usize, &f64)| {
                let want = want[(at + shift) % want.len()];
                !((g - want).abs() <= want.abs() / 200.0 + rms / 1000.0)
            };
            got.par_iter().enumerate().filter(wrong).count() as f64
        };
        report.push((format!("prompt {name}256, values off, of {}", want.len()), off(0)));
        report.push((format!("prompt {name}256, control, the next row's (must be nearly all)"), off(row)));
    }
    let picks: Vec<i32> = ints(&read(device, &picks_out).await?).into_iter().step_by(8).collect();
    let weights: Vec<f32> = floats(&read(device, &weights_out).await?).into_iter().step_by(8).collect();
    let (mut others, mut next, mut worst) = (0, 0, 0f64);
    for row in 0..ROWS {
        let of = |row: usize| {
            let logits: Vec<f32> = logits[row * EXPERTS..][..EXPERTS].iter().map(|&v| v as f32).collect();
            route_row10(&logits, &bias)
        };
        let same = |want: &[usize; 10]| want.iter().zip(&picks[row * PICKS..]).all(|(&want, &got)| want as i32 == got);
        let (want, shares) = of(row);
        others += usize::from(!same(&want));
        next += usize::from(!same(&of((row + 1) % ROWS).0));
        for (want, got) in shares.iter().zip(&weights[row * PICKS..]) {
            let off = f64::from((want - got).abs() / want);
            worst = if off.is_nan() { f64::INFINITY } else { worst.max(off) };
        }
    }
    report.push((format!("prompt router256, rows with other picks, of {ROWS}"), others as f64));
    report.push(("prompt router256, control, the next row's picks (must be nearly all)".into(), next as f64));
    report.push(("prompt router256, largest relative error of a weight".into(), worst));
    for (name, mut us) in ["dense256", "dense_end256", "router256"].into_iter().zip(spans) {
        us.remove(0);
        us.sort_by(f64::total_cmp);
        report.push((format!("prompt {name} us, 256 rows"), us[us.len() / 2]));
    }
    Ok(report)
}
