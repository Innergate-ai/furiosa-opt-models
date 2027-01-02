//! NemoChonk (Mistral 5)'s back of the recurrence for prompts (innergate, 2026-12-30): `mistral5_gdp_back` for 128 tokens
//! of two prompts in one launch, over the same weights.
//!
//! The gate and the norm run in the recurrence's slices, 128 tokens on the time axis. The 256 rows of 1,536 values then
//! lie spread over rings of 16 slices, a copy a ring, and eight at a time go to every slice's TRF before their
//! projection, as in `mistral5_gdp_prompt`. A value of a row is `[Hg, Hh, Vc, Vr]`.

use super::mistral5_gdp::{Hg, Hh, Vc, Vr};
use super::mistral5_gdp16::{Chip, Cl, Two};
use super::mistral5_gdp_block::{self as block, Gdp, Memory, Times, alloc, le, timed, upload};
use super::mistral5_gdp_prompt::random_rows;
use super::mistral5_layer::{floats, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use std::io;

axes![Blk = 16, Tok = 8, Copy = 16, Ring = 16, Dozen = 12];

type One = m![1 # 8];
type R<D, E> = DmTensor<D, Chip, Cl, m![Two, Hh # 16, Vc], E>;
type RVrf<E> = VrfTensor<f32, Chip, Cl, m![Two, Hh # 16, Vc], E>;
/// Twelve neighbouring outputs a slice, a prompt a cluster: output `(Copy 16 + Ring) 12 + Dozen`.
type Up<D, E> = DmTensor<D, Chip, m![Two], m![Copy, Ring], E>;
/// Where a cluster's rows wait, 24 KB a slice.
type Spread = DmTensor<bf16, Chip, m![Two], m![Copy, Hh % 4, Vc / 2], m![Blk, Tok, Hg, Hh / 4, Vc % 2, Vr]>;

/// The recurrence's outputs, and the output gate in the same layout.
pub type BlockOut = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, Tok, Vr]>;
/// `mistral5_gdp_back::Norm`.
pub type Norm = HbmTensor<bf16, Chip, m![Hg, Two, Hh # 16, Vc, Vr]>;
/// `mistral5_gdp_back::Weights`.
pub type Weights = HbmTensor<f8e4m3, Chip, m![Copy, Ring, Dozen, Hg, Hh, Vc, Vr]>;
/// The rows, 128 tokens of a prompt, then of the other.
pub type PromptOut = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Copy, Ring, Dozen]>;

/// As `Up` and `Spread` for half of the heads, a pair of prompts a cluster.
type HalfUp<D, E> = DmTensor<D, Chip, Cl, m![Copy, Ring], E>;
type HalfSpread = DmTensor<bf16, Chip, Cl, m![Copy, Hh % 4, Vc / 2], m![Blk, Tok, Two, Hh / 4, Vc % 2, Vr]>;
/// A head group's inputs of `wo`.
pub type HalfWeights = HbmTensor<f8e4m3, Chip, m![Copy, Ring, Dozen, Hh, Vc, Vr]>;
/// Two pairs of prompts.
pub type HalfOut = HbmTensor<bf16, Chip, m![Hg, Two, Blk, Tok, Copy, Ring, Dozen]>;

/// The gated outputs, each head at root mean square 1, times the norm's weights.
fn gate_and_norm(device: &mut Device, o: &BlockOut, z: &BlockOut, norm: &Norm) -> R<bf16, m![Blk, Tok, Vr]> {
    let o: R<f32, m![Blk, Tok, Vr]> = o.to_dm(&mut device.tdma);
    let z: R<f32, m![Blk, Tok, Vr]> = z.to_dm(&mut device.tdma);
    let norm: R<bf16, m![Vr]> = norm.to_dm(&mut device.tdma);
    let z: RVrf<m![Blk, Tok, Vr]> = device
        .sub
        .begin(z.view())
        .fetch::<m![Blk, Tok], m![Vr]>()
        .collect::<m![Blk, Tok], m![Vr]>()
        .to_vrf();
    let g: R<f32, m![Blk, Tok, Vr]> = device
        .main
        .begin(o.view())
        .fetch::<m![Blk, Tok], m![Vr]>()
        .collect::<m![Blk, Tok], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &z)
        .vector_widen_concat::<m![Blk, Tok], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(z);
    // A head's sum of squares over its eight slices, a token of eight a slice; the switch then gives all to all eight.
    let squares: DmTensor<f32, Chip, Cl, m![Two, Hh # 16, Tok], m![Blk, 1 # 8]> = device
        .main
        .begin(g.view())
        .fetch::<m![Blk, Tok], m![Vr]>()
        .collect::<m![Blk, Tok], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Vr, m![Blk, Tok], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![Two, Hh # 16, Tok], m![Blk]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let squares: R<f32, m![Blk, Tok, 1 # 8]> = device
        .main
        .begin(squares.view())
        .fetch::<m![Blk], One>()
        .switch::<m![Two, Hh # 16, Vc], m![Blk, Tok]>(SwitchConfig::Broadcast01 { slice1: 8, slice0: 1, time0: 1 })
        .collect::<m![Blk, Tok], One>()
        .commit_trim::<One>()
        .commit();
    // 1 / sqrt(sum / 64 + 1e-5) = 8 / sqrt(sum + 64e-5).
    let inverse: RVrf<m![Blk, Tok, 1 # 8]> = device
        .sub
        .begin(squares.view())
        .fetch::<m![Blk, Tok], One>()
        .collect::<m![Blk, Tok], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 64e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 8.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let norm: RVrf<m![Vr]> = device
        .sub
        .begin(norm.view())
        .fetch::<m![1], m![Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Vr]>()
        .to_vrf();
    device
        .main
        .begin(g.view())
        .fetch::<m![Blk, Tok], m![Vr]>()
        .collect::<m![Blk, Tok], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &norm)
        .vector_widen_concat::<m![Blk, Tok], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// Every row over 16 slices, a copy in each of a cluster's 16 rings.
fn spread(device: &mut Device, x: &R<bf16, m![Blk, Tok, Vr]>) -> Spread {
    // Through HBM: the slice to slice copy took 26,200 cycles with no pass beside it. The store writes
    // x in its own order, 2 KB a run; the load brings it back into `once`, and the pass below spreads
    // it over the rings.
    let xh: HbmTensor<bf16, Chip, m![Hg, Two, Hh # 16, Vc, Blk, Tok, Vr]> = x.to_hbm(&mut device.tdma);
    // SAFETY: h = (Hh / 4) outer of (Hh % 4), then its four pad heads; vc = (Vc / 2) outer of
    // (Vc % 2): the same cells in the same order as the store wrote them.
    let src = unsafe {
        xh.view().reshape::<Chip, m![Hg, Two, (Hh / 4, Hh % 4) # 16, Vc / 2, Vc % 2, Blk, Tok, Vr]>()
    };
    let once: DmTensor<bf16, Chip, m![Two], m![Blk, Hh % 4, Vc / 2], m![Tok, Hg, Hh / 4, Vc % 2, Vr]> =
        src.to_dm(&mut device.tdma);
    device
        .main
        .begin(once.view())
        .fetch::<m![Tok, Hg, Hh / 4], m![Vc % 2, Vr]>()
        .switch::<m![Copy, Hh % 4, Vc / 2], m![Tok, Hg, Hh / 4, Blk]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Tok, Hg, Hh / 4, Blk], m![Vc % 2, Vr]>()
        .commit_trim::<m![Vc % 2, Vr]>()
        .commit()
}

/// FP8 weights as BF16, once for all the passes that read them: through the table a pass takes twice as long.
fn widened(device: &mut Device, weights: &Up<f8e4m3, m![Dozen, Hg, Hh, Vc, Vr]>) -> Up<bf16, m![Dozen, Hg, Hh, Vc, Vr]> {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Hg, Hh, Vc / 4], m![Vc % 4, Vr]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Dozen, Hg, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .commit_trim::<m![Vc % 2, Vr]>()
        .commit()
}

/// FP8 weights as BF16, once for all the passes that read them: through the table a pass takes twice as long.
fn widened_half(device: &mut Device, weights: &HalfUp<f8e4m3, m![Dozen, Hh, Vc, Vr]>) -> HalfUp<bf16, m![Dozen, Hh, Vc, Vr]> {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Hh, Vc / 4], m![Vc % 4, Vr]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Dozen, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .commit_trim::<m![Vc % 2, Vr]>()
        .commit()
}

/// Eight tokens' up-projection, rounded.
fn project(
    device: &mut Device,
    weights: &Up<bf16, m![Dozen, Hg, Hh, Vc, Vr]>,
    rows: &Spread,
    y: &mut Up<bf16, m![Blk, Tok, Dozen]>,
    block: usize,
) {
    let rows = rows
        .view()
        .tile::<m![Blk], 1, m![1 # 16, Tok, Hg, Hh / 4, Vc % 2, Vr]>(block);
    let lanes: TrfTensor<bf16, Chip, m![Two], m![Copy, Ring], m![Tok], m![Hg, Hh, Vc, Vr]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, Hg, Hh / 4], m![Vc % 2, Vr]>()
        .switch::<m![Copy, Ring], m![Tok, Hg, Hh / 4, Hh % 4, Vc / 2]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, Hg, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Hg, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .collect::<m![Dozen, Hg, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .contract_outer::<m![Dozen, Hg, Hh, Vc / 4], m![Vc % 4, Vr], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Dozen]>()
        .contract_lane::<m![Dozen], m![Tok]>(LaneMode::Interleaved)
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Dozen / 4, Tok], m![Dozen % 4 # 16]>()
        .commit_trim::<m![Dozen % 4]>()
        .commit_view(y.view_mut().tile::<m![Blk], 1, m![1 #{!} 16, Tok, Dozen]>(block));
}

/// The back of the recurrence for 128 tokens of two prompts.
#[device(chip = 1)]
pub fn gdp_prompt_back(
    device: &mut Device,
    o: &BlockOut,
    z: &BlockOut,
    norm: &Norm,
    wo: &Weights,
    out: &mut PromptOut,
) {
    let x = gate_and_norm(device, o, z, norm);
    let rows = spread(device, &x);
    // The weights load runs under the spread's switch pass, not before it: 16,104 cycles of it hide
    // under the 13,063.
    let weights: Up<f8e4m3, m![Dozen, Hg, Hh, Vc, Vr]> = wo.to_dm(&mut device.tdma);
    let weights = widened(device, &weights);
    let mut y: Up<bf16, m![Blk, Tok, Dozen]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        project(device, &weights, &rows, &mut y, block);
    }
    // Through HBM: y in its own order, 6 KB a run on the store; the load into `whole` is the risk.
    let yh: HbmTensor<bf16, Chip, m![Two, Copy, Ring, Blk, Tok, Dozen]> = y.to_hbm(&mut device.tdma);
    let whole: DmTensor<bf16, Chip, m![Two], m![Blk, Tok, 1 # 2], m![Copy, Ring, Dozen]> =
        yh.view().to_dm::<m![Two], m![Blk, Tok, 1 # 2], m![Copy, Ring, Dozen]>(&mut device.tdma);
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Every row over 16 slices, a copy in each of a cluster's 16 rings.
fn spread_half(device: &mut Device, x: &R<bf16, m![Blk, Tok, Vr]>) -> HalfSpread {
    let mut once: DmTensor<bf16, Chip, Cl, m![Blk, Hh % 4, Vc / 2], m![Tok, Two, Hh / 4, Vc % 2, Vr]> =
        DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, once.view_mut());
    device
        .main
        .begin(once.view())
        .fetch::<m![Tok, Two, Hh / 4], m![Vc % 2, Vr]>()
        .switch::<m![Copy, Hh % 4, Vc / 2], m![Tok, Two, Hh / 4, Blk]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Tok, Two, Hh / 4, Blk], m![Vc % 2, Vr]>()
        .commit_trim::<m![Vc % 2, Vr]>()
        .commit()
}

/// Eight tokens' up-projection, rounded.
fn project_half(
    device: &mut Device,
    weights: &HalfUp<bf16, m![Dozen, Hh, Vc, Vr]>,
    rows: &HalfSpread,
    y: &mut HalfUp<bf16, m![Two, Blk, Tok, Dozen]>,
    (two, block): (usize, usize),
) {
    let rows = rows
        .view()
        .tile::<m![Blk], 1, m![1 # 16, Tok, Two, Hh / 4, Vc % 2, Vr]>(block)
        .tile::<m![Two], 1, m![1 # 16, Tok, 1 # 2, Hh / 4, Vc % 2, Vr]>(two);
    let lanes: TrfTensor<bf16, Chip, Cl, m![Copy, Ring], m![Tok], m![Hh, Vc, Vr]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, Hh / 4], m![Vc % 2, Vr]>()
        .switch::<m![Copy, Ring], m![Tok, Hh / 4, Hh % 4, Vc / 2]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .collect::<m![Dozen, Hh, Vc / 2], m![Vc % 2, Vr]>()
        .contract_outer::<m![Dozen, Hh, Vc / 4], m![Vc % 4, Vr], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Dozen]>()
        .contract_lane::<m![Dozen], m![Tok]>(LaneMode::Interleaved)
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Dozen / 4, Tok], m![Dozen % 4 # 16]>()
        .commit_trim::<m![Dozen % 4]>()
        .commit_view(y.view_mut().tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok, Dozen]>(two).tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok, Dozen]>(block));
}

/// The back of 12 of the 24 heads for 128 tokens of FOUR prompts: a pair of prompts in the place of a head group, as
/// `mistral5_gdp_prompt::gdp_prompt_front_half` lays them. A chip's half of the sums, rounded: the chips add them up.
#[device(chip = 1)]
pub fn gdp_prompt_back_half(
    device: &mut Device,
    o: &BlockOut,
    z: &BlockOut,
    norm: &Norm,
    wo: &HalfWeights,
    out: &mut HalfOut,
) {
    let x = gate_and_norm(device, o, z, norm);
    let weights: HalfUp<f8e4m3, m![Dozen, Hh, Vc, Vr]> = wo.to_dm(&mut device.tdma);
    let rows = spread_half(device, &x);
    let weights = widened_half(device, &weights);
    let mut y: HalfUp<bf16, m![Two, Blk, Tok, Dozen]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        project_half(device, &weights, &rows, &mut y, (0, block));
        project_half(device, &weights, &rows, &mut y, (1, block));
    }
    // A whole row a slice, so that the store writes long runs.
    let mut whole: DmTensor<bf16, Chip, Cl, m![Blk, Tok, 1 # 2], m![Two, Copy, Ring, Dozen]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The recurrence's outputs and output gates of the decode step, 128 random rows a prompt over block 0's real weights
/// (NEMO_GDP) with the prompts as users 0 and 9, through this kernel, against the rows the decode step made of them.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const TOKENS: usize = 128;
    const HEADS: usize = 24;
    let run = 3072 * 2;
    let rows = random_rows(2 * TOKENS);
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let (room, memory) = (block::Room::new(device)?, Memory::empty(device).await?);
    let step_out = alloc(device, 16 * run)?;
    // [Two, head, Vc, token, Vr]
    let size = 2 * HEADS * 8 * TOKENS * 8;
    let (mut o, mut z) = (vec![0f32; size], vec![0f32; size]);
    let mut want = vec![0f32; 2 * TOKENS * 3072];
    for token in 0..TOKENS {
        let mut users = vec![0u8; 16 * run];
        for (prompt, user) in [(0, 0), (1, 9)] {
            users[user * run..][..run].copy_from_slice(&rows[(prompt * TOKENS + token) * run..][..run]);
        }
        let users = upload(device, users).await?;
        gdp.run(device, &room, &memory, &users, &step_out, &mut Times::new()).await?;
        let (step_o, step_z) = (floats(&read(device, &room.o).await?), floats(&read(device, &room.gate).await?));
        let made = read(device, &step_out).await?;
        for (prompt, (two, round, user)) in [(0, 0, 0), (1, 4, 9)].into_iter().enumerate() {
            for part in 0..HEADS * 8 {
                let from = ((two * HEADS * 8 + part) * 8 + round) * 8;
                let to = ((prompt * HEADS * 8 + part) * TOKENS + token) * 8;
                o[to..][..8].copy_from_slice(&step_o[from..][..8]);
                z[to..][..8].copy_from_slice(&step_z[from..][..8]);
            }
            let made = made[user * run..][..run].chunks_exact(2);
            for (to, from) in want[(prompt * TOKENS + token) * 3072..][..3072].iter_mut().zip(made) {
                *to = bf16::from_le_bytes(from).to_f32();
            }
        }
    }
    let (o, z) = (upload(device, le(o)).await?, upload(device, le(z)).await?);
    let out = alloc(device, 2 * TOKENS * run)?;
    let mut us = Vec::new();
    for _ in 0..11 {
        let mut times = Times::new();
        let (a, b): (BlockOut, BlockOut) = (tensor(&o)?, tensor(&z)?);
        let (norm, wo): (Norm, Weights) = (tensor(&gdp.norm)?, tensor(&gdp.wo)?);
        let mut to: PromptOut = tensor(&out)?;
        timed!(times, "back", gdp_prompt_back, (&mut *device, &a, &b, &norm, &wo, &mut to));
        us.push(times.spans[0].1);
    }
    us.remove(0);
    us.sort_by(f64::total_cmp);
    let got: Vec<f32> = read(device, &out)
        .await?
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes(b).to_f32())
        .collect();
    let half = TOKENS * 3072;
    let mut report = Vec::new();
    for prompt in 0..2 {
        let got = &got[prompt * half..][..half];
        let far = |want: &[f32]| {
            let rms = (want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>() / half as f64).sqrt();
            got.iter().zip(want).fold(0f64, |worst, (g, w)| {
                let off = f64::from(g - w).abs();
                if off.is_nan() { f64::INFINITY } else { worst.max(off) }
            }) / rms
        };
        let (own, other) = (&want[prompt * half..][..half], &want[(1 - prompt) * half..][..half]);
        let off = got.iter().zip(own).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
        report.push((format!("prompt back, prompt {prompt}: largest error over rms"), far(own)));
        report.push((format!("prompt back, prompt {prompt}: values with other bits, of {half}"), off as f64));
        report.push((format!("prompt back, prompt {prompt}: control (must be large)"), far(other)));
    }
    report.push(("prompt back us, 2 x 128 tokens".to_string(), us[us.len() / 2]));
    Ok(report)
}
