//! NemoChonk (Mistral 5)'s expert fronts over 16 rows in one launch (innergate): the router's
//! logits and the down-projection's latent, `logits = r gate^T` and `x = r down^T` with FP32 sums,
//! the logits kept FP32 and `x` rounded once to BF16. `gate` is [512 out, 3072 in], `down`
//! [768 out, 3072 in], BF16, no bias.
//!
//! One cluster, 256 slices, all live. The 3072 inputs are split over the slices: a slice holds an
//! eighth of the inputs (`In / 384`, 8 pieces) and a 32nd of the outputs, so the gate's slices are
//! `m![Gate / 16, In / 384]` (16 outputs x 384 inputs, 12 KB) and the down's `m![Latent / 24,
//! In / 384]` (24 outputs x 384 inputs, 18 KB). The reduced axis `In / 384` is the innermost slice
//! axis, as the inter-slice reduce demands; the weights' HBM order carries the slice identity
//! outside so a slice's weights are one unbroken run.
//!
//! The rows load once, every slice taking all 16 rows but only its 384 inputs, broadcast over the
//! output-group slices by the switch; a TRF holds one group of 8 rows over the slice's 384 inputs (6 KB), a row a
//! lane. Each group's contraction reduces the slice's 384 inputs, then `vector_inter_slice_reduce`
//! (Add, FP32) meets the 8 `In / 384` slices. The sum over the 8 pieces is FP32; `x` is rounded to
//! BF16 only after that sum, once. The sums regroup into whole rows before the store, as
//! `qwen4_gemv::gemv_wide_body` does.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Front = 1280, In = 3072, Grp = 2, Row = 8, Gate = 512, Latent = 768];

type Chip = m![1];
pub(super) type Cl = m![1 # 2];
/// The gate's 256 slices: 32 output groups (`Gate / 16`) outer, 8 input pieces (`In / 384`) inner.
pub(super) type SlG = m![Gate / 16, In / 384];
/// The down-projection's 256 slices: 32 output groups (`Latent / 24`) outer, 8 input pieces inner.
pub(super) type SlD = m![Latent / 24, In / 384];
/// The regrouped sums, one whole row a slice, the cluster's other 240 slices padding.
type RunSl = m![Grp, Row, 1 # 16];

/// The gate's weights, [512, 3072], in the HBM order [Gate / 16, In / 384, Gate % 16, In % 384]: a
/// slice's [16, 384] weights are one 12 KB run.
pub type GateW = HbmTensor<bf16, Chip, m![Gate / 16, In / 384, Gate % 16, In % 384]>;
/// The down-projection's weights, [768, 3072], in the HBM order [Latent / 24, In / 384, Latent % 24, In % 384].
pub type DownW = HbmTensor<bf16, Chip, m![Latent / 24, In / 384, Latent % 24, In % 384]>;
/// The 16 rows, two groups of 8.
pub type RowsIn = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// The logits, [Grp, Row, 512] FP32, one run a row.
pub type Logits = HbmTensor<f32, Chip, m![Grp, Row, Gate]>;
/// The latent, [Grp, Row, 768] BF16, one run a row.
pub type LatentOut = HbmTensor<bf16, Chip, m![Grp, Row, Latent]>;

/// One gate slice's weights, [16, 384], 12 KB.
pub(super) type Wg = DmTensor<bf16, Chip, Cl, SlG, m![Gate % 16, In % 384]>;
/// One down slice's weights, [24, 384], 18 KB.
pub(super) type Wd = DmTensor<bf16, Chip, Cl, SlD, m![Latent % 24, In % 384]>;
/// The 16 rows in every gate slice's DM: all 16 rows, the slice's 384 inputs.
pub(super) type SpreadG = DmTensor<bf16, Chip, Cl, SlG, m![Grp, Row, In % 384]>;
/// One group's rows in every slice's TRF, the rows as lanes.
pub(super) type LanesG = TrfTensor<bf16, Chip, Cl, SlG, m![Row], m![In % 384]>;
/// One group's rows in every down slice's TRF, the rows as lanes.
pub(super) type LanesD = TrfTensor<bf16, Chip, Cl, SlD, m![Row], m![In % 384]>;
/// The gate's FP32 sums after the inter-slice reduce, 16 outputs of a row next to each other.
pub(super) type Hg = DmTensor<f32, Chip, Cl, m![Gate / 16, 1 # 8], m![Grp, Row, Gate % 16]>;
/// The down-projection's sums, rounded once to BF16 by the cast at the contraction's end.
pub(super) type Hd = DmTensor<bf16, Chip, Cl, m![Latent / 24, 1 # 8], m![Grp, Row, Latent % 24]>;

/// The 16 rows in every slice's DM, each slice its 384 inputs: loaded once over the slices, then the switch copies a
/// piece to the 32 slices with the same `In / 384`. A `to_dm` that copies counted 11,088 cycles for the same.
pub(super) fn load_rows_g(device: &mut Device, rows: &RowsIn) -> SpreadG {
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In % 384 / 192, In / 384], m![In % 192]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In % 192 / 16], m![In % 16]>()
        .switch::<SlG, m![In % 192 / 16, Grp, Row, In % 384 / 192]>(SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 })
        .collect::<m![In % 192 / 16, Grp, Row, In % 384 / 192], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// The same over the down-projection's slices: the rows depend only on `In / 384` and are constant
/// over the output-group axis, so the gate's spread's slice axis is renamed to the down's rather
/// than broadcasting the rows a second time.
pub(super) fn load_rows_d<'l>(
    spread_g: &'l SpreadG,
) -> DmTensorView<'l, bf16, Chip, Cl, SlD, m![Grp, Row, In % 384]> {
    // SAFETY: `Gate / 16` and `Latent / 24` are both 32 with the same wire structure (32 outer x
    // `In / 384` inner), and the rows are constant over that axis, so renaming moves no data.
    unsafe { spread_g.view().reshape::<Chip, Cl, SlD, m![Grp, Row, In % 384]>() }
}

/// One group's 8 rows into the TRF as lanes, a row a lane, over the slice's 384 inputs.
pub(super) fn rows_trf_g(device: &mut Device, spread: &SpreadG, group: usize) -> LanesG {
    device
        .sub
        .begin(spread.view().tile::<m![Grp], 1, m![1 # 2, Row, In % 384]>(group))
        .fetch::<m![Row, In % 384 / 16], m![In % 16]>()
        .collect::<m![Row, In % 384 / 16], m![In % 16]>()
        .to_trf()
}

/// The same over the down-projection's slices (the renamed spread of the gate's).
pub(super) fn rows_trf_d(
    device: &mut Device,
    spread: &DmTensorView<'_, bf16, Chip, Cl, SlD, m![Grp, Row, In % 384]>,
    group: usize,
) -> LanesD {
    device
        .sub
        .begin(spread.tile::<m![Grp], 1, m![1 # 2, Row, In % 384]>(group))
        .fetch::<m![Row, In % 384 / 16], m![In % 16]>()
        .collect::<m![Row, In % 384 / 16], m![In % 16]>()
        .to_trf()
}

/// One group's gate sums: the contraction over the slice's 384 inputs, the inter-slice reduce over
/// the 8 `In / 384` slices (FP32), committed to the group's slice of `h`.
pub(super) fn front_tile_g(device: &mut Device, w: &Wg, rows: &LanesG, h: &mut Hg, group: usize) {
    device
        .main
        .begin(w.view())
        .fetch::<m![Gate % 16, In % 384 / 16], m![In % 16]>()
        .collect::<m![Gate % 16, In % 384 / 16], m![In % 16]>()
        .contract_outer::<m![Gate % 16, In % 384 / 32], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Gate % 16]>()
        .contract_lane::<m![Gate % 16], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Gate / 16, 1 # 8], m![Gate % 16]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .transpose::<m![Gate % 16 / 2, Row], m![Gate % 2 # 8]>()
        .commit_trim::<m![Gate % 2]>()
        .commit_view(h.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Gate % 16]>(group));
}

/// One group's down sums: the FP32 sums, the one rounding of `x` at the cast engine right after the
/// inter-slice reduce, committed to the group's slice of `h` as BF16.
pub(super) fn down_tile_d(device: &mut Device, w: &Wd, rows: &LanesD, h: &mut Hd, group: usize) {
    device
        .main
        .begin(w.view())
        .fetch::<m![Latent % 24, In % 384 / 16], m![In % 16]>()
        .collect::<m![Latent % 24, In % 384 / 16], m![In % 16]>()
        .contract_outer::<m![Latent % 24, In % 384 / 32], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Latent % 24, 1]>()
        .contract_lane::<m![Latent % 24, 1], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Latent / 24, 1 # 8], m![Latent % 24]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Latent % 24 / 4, Row], m![Latent % 4 # 16]>()
        .commit_trim::<m![Latent % 4]>()
        .commit_view(h.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Latent % 24]>(group));
}

/// The expert fronts over 16 rows in one launch.
#[device(chip = 1)]
pub fn front16(
    device: &mut Device,
    gate: &GateW,
    down: &DownW,
    rows: &RowsIn,
    logits: &mut Logits,
    latent: &mut LatentOut,
) {
    let w_g: Wg = gate.to_dm(&mut device.tdma);
    let spread_g = load_rows_g(device, rows);
    // Beside the switch: a load overlaps only the pass written just before it.
    let w_d: Wd = down.to_dm(&mut device.tdma);
    let mut h_g: Hg = DmTensor::new();
    let lanes0 = rows_trf_g(device, &spread_g, 0);
    front_tile_g(device, &w_g, &lanes0, &mut h_g, 0);
    let lanes1 = rows_trf_g(device, &spread_g, 1);
    front_tile_g(device, &w_g, &lanes1, &mut h_g, 1);
    let spread_d = load_rows_d(&spread_g);
    let mut h_d: Hd = DmTensor::new();
    let lanes_d0 = rows_trf_d(device, &spread_d, 0);
    down_tile_d(device, &w_d, &lanes_d0, &mut h_d, 0);
    let lanes_d1 = rows_trf_d(device, &spread_d, 1);
    down_tile_d(device, &w_d, &lanes_d1, &mut h_d, 1);
    // The sums' few bytes a row a slice regroup into whole rows before the store.
    let mut runs: DmTensor<f32, Chip, Cl, RunSl, m![Gate]> = DmTensor::new();
    h_g.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(&mut device.tdma, logits.view_mut());
    let mut runs_x: DmTensor<bf16, Chip, Cl, RunSl, m![Latent]> = DmTensor::new();
    h_d.view().to_dm_view(&mut device.tdma, runs_x.view_mut());
    runs_x.view().to_hbm_view(&mut device.tdma, latent.view_mut());
}
/// `[outputs, 3072]` weights in the chip's order: `outputs` rows a slice, an eighth of the inputs.
pub fn lay(weights: &[bf16], outputs: usize) -> Vec<bf16> {
    let mut laid = Vec::with_capacity(weights.len());
    for rows in weights.chunks_exact(outputs * In::SIZE) {
        for piece in (0..In::SIZE).step_by(384) {
            rows.chunks_exact(In::SIZE).for_each(|row| laid.extend_from_slice(&row[piece..piece + 384]));
        }
    }
    laid
}

async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

/// The expert fronts against the host's f64 of the same products: for the logits and for `x`, the
/// largest error over the row's root mean square and the values off by more than a 1000th of it
/// (the logits) or a 200th (the BF16 `x`), and the median microseconds of launches 2 to 10. The
/// weights are about +-0.02 and the rows about +-2.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (inp, gate_n, lat_n) = (In::SIZE, Gate::SIZE, Latent::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 32
    };
    let mut uniform = |lo: f32, hi: f32| bf16::from_f32(lo + (hi - lo) * ((next() % 65536) as f32 / 65536.0));
    let gate_v: Vec<bf16> = (0..gate_n * inp).map(|_| uniform(-0.02, 0.02)).collect();
    let down_v: Vec<bf16> = (0..lat_n * inp).map(|_| uniform(-0.02, 0.02)).collect();
    let rows_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * inp).map(|_| uniform(-2.0, 2.0)).collect();
    let gate = put(device, lay(&gate_v, 16)).await?;
    let down = put(device, lay(&down_v, 24)).await?;
    let rows = put(device, rows_v.clone()).await?;
    let logit_size = Grp::SIZE * Row::SIZE * gate_n * 4;
    let latent_size = Grp::SIZE * Row::SIZE * lat_n * 2;
    let logit_buffer = HbmBuffer::alloc(device, logit_size).map_err(other)?;
    let mut logits: Logits = tensor(&logit_buffer)?;
    let latent_buffer = HbmBuffer::alloc(device, latent_size).map_err(other)?;
    let mut latent: LatentOut = tensor(&latent_buffer)?;
    let mut us = Vec::new();
    for n in 0..10 {
        let started = std::time::Instant::now();
        launch(front16, (&mut *device, &gate, &down, &rows, &mut logits, &mut latent))
            .await
            .map_err(other)?;
        if n >= 1 {
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
    }
    drop(logits);
    drop(latent);
    let mut logit_bytes = vec![0u8; logit_size];
    logit_buffer
        .slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut logit_bytes)
        .await
        .map_err(other)?;
    let mut latent_bytes = vec![0u8; latent_size];
    latent_buffer
        .slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut latent_bytes)
        .await
        .map_err(other)?;

    // A row's reference: the FP32-summed logits, and `x` with its one BF16 rounding.
    let gate_ref = &gate_v;
    let down_ref = &down_v;
    let row = |x: &[bf16]| -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = x.iter().map(|x| f64::from(x.to_f32())).collect();
        let mut logits = vec![0f64; gate_n];
        for o in 0..gate_n {
            logits[o] = (0..inp)
                .map(|i| f64::from(gate_ref[o * inp + i].to_f32()) * x[i])
                .sum();
        }
        let mut latent = vec![0f64; lat_n];
        for o in 0..lat_n {
            let s: f64 = (0..inp)
                .map(|i| f64::from(down_ref[o * inp + i].to_f32()) * x[i])
                .sum();
            latent[o] = f64::from(bf16::from_f32(s as f32).to_f32());
        }
        (logits, latent)
    };
    let want: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|scope| {
        let threads: Vec<_> = rows_v
            .chunks_exact(inp)
            .map(|x| scope.spawn(move || row(x)))
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a host row"))
            .collect()
    });
    let (mut worst_l, mut off_l, mut worst_x, mut off_x) = (0f64, 0f64, 0f64, 0f64);
    for (r, (want_l, want_x)) in want.iter().enumerate() {
        let rms_l = (want_l.iter().map(|y| y * y).sum::<f64>() / gate_n as f64).sqrt();
        let rms_x = (want_x.iter().map(|y| y * y).sum::<f64>() / lat_n as f64).sqrt();
        for (o, want) in want_l.iter().enumerate() {
            let at = (r * gate_n + o) * 4;
            let got = f64::from(f32::from_le_bytes([
                logit_bytes[at],
                logit_bytes[at + 1],
                logit_bytes[at + 2],
                logit_bytes[at + 3],
            ]));
            let error = (got - want).abs();
            // A NaN counts as wrong.
            off_l += f64::from(u8::from(!(error <= rms_l / 1000.0)));
            worst_l = if error.is_nan() { f64::INFINITY } else { worst_l.max(error / rms_l) };
        }
        for (o, want) in want_x.iter().enumerate() {
            let at = (r * lat_n + o) * 2;
            let got = f64::from(
                bf16::from_bits(u16::from_le_bytes([latent_bytes[at], latent_bytes[at + 1]])).to_f32(),
            );
            let error = (got - want).abs();
            // A NaN counts as wrong.
            off_x += f64::from(u8::from(!(error <= rms_x / 200.0)));
            worst_x = if error.is_nan() { f64::INFINITY } else { worst_x.max(error / rms_x) };
        }
    }
    us.sort_by(f64::total_cmp);
    let median = us[us.len() / 2];
    Ok(vec![
        ("front logits largest error over rms".into(), worst_l),
        (
            format!("front logits off (of {})", Grp::SIZE * Row::SIZE * gate_n),
            off_l,
        ),
        ("front x largest error over rms".into(), worst_x),
        (
            format!("front x off (of {})", Grp::SIZE * Row::SIZE * lat_n),
            off_x,
        ),
        ("front16 us of launches 2 to 10, median".into(), median),
    ])
}
