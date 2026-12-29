//! NemoChonk (Mistral 5)'s shared expert over 16 rows in one launch (innergate, 2026-12-30):
//! `w1` [4096 out, 3072 in] and `w2` [3072 out, 4096 in], BF16, no bias. For a row `x`:
//! `h = x w1^T` with FP32 sums, `t = bf16(tanh(h / 16))`, `a = bf16((16 max(t, 0))^2)`,
//! `y = bf16(a w2^T)` with FP32 sums and the one rounding of `y` at the end.
//!
//! One chip, 2 clusters x 256 slices, 16 rows = `Grp` x `Row`: `Mid = 4096` splits as
//! `Mid / 2048` clusters and `Mid / 8 % 256` slices, so a slice holds 8 middle values -- `w1`'s
//! outputs and `w2`'s inputs of those 8 never leave the slice. The rows load once, spread over a
//! cluster's slices and switch-broadcast to all 256 slices of each cluster, as
//! `mistral5_experts::load_rows` does; a TRF holds one group of 8 rows (48 KB), a row a lane. Each
//! group's `w1` contraction reduces all 3072 inputs inside the contraction, so the sums commit
//! straight after the packet-level transpose. The two clusters each hold half of `w2`'s sum (over
//! their 2048 middle values); the halves meet in an HBM scratch tensor with the cluster axis
//! outermost, are read back with that axis inside the slice, added in FP32, and rounded once to
//! BF16. No slice axis carries a factor of 3: 3072 = 12 x 256 splits as `Out / 256` inside a
//! slice, and the readback's 12 as `Out / 256 / 4` x `Out / 256 % 4`.

use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Grp = 2, Row = 8, Mid = 4096, In = 3072, Out = 3072];

type Chip = m![1];
type Cl = m![Mid / 2048];
/// The 256 slices of a cluster, 8 middle values each.
type Sl = m![Mid / 8 % 256];
type Dm<D, E> = DmTensor<D, Chip, Cl, Sl, E>;

/// `w1` [4096 out, 3072 in]: a slice's 8 rows are one 48 KB run.
pub type W1 = HbmTensor<bf16, Chip, m![Mid, In]>;
/// `w2` [3072 out, 4096 in], grouped by 8 middle values: a slice's [3072, 8] is one 48 KB run.
pub type W2 = HbmTensor<bf16, Chip, m![Mid / 8, Out, Mid % 8]>;
/// The 16 rows, two groups of 8.
pub type RowsIn = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// The 16 rows' results.
pub type RowsOut = HbmTensor<bf16, Chip, m![Grp, Row, Out]>;
/// The two clusters' half sums, the cluster axis outermost, each cluster's 256 slices in order.
pub type Scratch = HbmTensor<f32, Chip, m![Mid / 2048, Mid / 8 % 256, Grp, Row, Out / 256]>;

/// The 16 rows in every slice's DM: loaded once, spread over a cluster's slices, then
/// switch-broadcast to all 256 slices of each cluster, as `mistral5_experts::load_rows` does.
fn load_rows(device: &mut Device, rows: &RowsIn) -> Dm<bf16, m![Grp, Row, In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]> =
        rows.to_dm(&mut device.tdma);
    let spread: Dm<bf16, m![Grp, Row, In]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<Sl, m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit();
    spread
}

/// One group's 8 rows into the TRF as lanes, a row a lane.
fn rows_trf(
    device: &mut Device,
    spread: &Dm<bf16, m![Grp, Row, In]>,
    group: usize,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]> {
    device
        .sub
        .begin(spread.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// `w1`'s outputs of one group: the contraction over the 3072 inputs, the rows out of the packet,
/// the FP32 sums committed to the group's slice of `h`.
fn up_tile(
    device: &mut Device,
    w1: &Dm<bf16, m![Mid % 8, In]>,
    rows: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]>,
    h: &mut Dm<f32, m![Grp, Row, Mid % 8]>,
    group: usize,
) {
    device
        .main
        .begin(w1.view())
        .fetch::<m![Mid % 8, In / 16], m![In % 16]>()
        .collect::<m![Mid % 8, In / 16], m![In % 16]>()
        .contract_outer::<m![Mid % 8, In / 32, 1], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Mid % 8, 1]>()
        .contract_lane::<m![Mid % 8, 1], m![Row]>(LaneMode::Interleaved)
        .transpose::<m![Mid % 8 / 2, Row], m![Mid % 8 % 2 # 8]>()
        .commit_trim::<m![Mid % 8 % 2]>()
        .commit_view(h.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Mid % 8]>(group));
}

/// `t = bf16(max(tanh(h / 16), 0))` and `a = bf16((16 t)^2)` for both groups, one pass each, as
/// `mistral5_experts::activate` does.
fn activate(
    device: &mut Device,
    h: &Dm<f32, m![Grp, Row, Mid % 8]>,
) -> (Dm<bf16, m![Grp, Row, Mid % 8]>, Dm<bf16, m![Grp, Row, Mid % 8]>) {
    let t: Dm<bf16, m![Grp, Row, Mid % 8]> = device
        .main
        .begin(h.view())
        .fetch::<m![Grp, Row, Mid % 8 / 8], m![Mid % 8]>()
        .collect::<m![Grp, Row, Mid % 8 / 8], m![Mid % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Row, Mid % 8 / 4], m![Mid % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_concat::<m![Grp, Row], m![Mid % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![Mid % 8 # 16]>()
        .commit_trim::<m![Mid % 8]>()
        .commit();
    let a: Dm<bf16, m![Grp, Row, Mid % 8]> = device
        .main
        .begin(t.view())
        .fetch::<m![Grp, Row, Mid % 8 / 8], m![Mid % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Grp, Row, Mid % 8 / 8], m![Mid % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Row, Mid % 8 / 4], m![Mid % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 256.0f32)
        .vector_widen_concat::<m![Grp, Row], m![Mid % 8]>()
        .vector_final()
        .cast::<bf16, m![Mid % 8 # 16]>()
        .commit_trim::<m![Mid % 8]>()
        .commit();
    (t, a)
}

/// One group's `w2` contraction: `a` into the TRF (8 lanes x the group's 8 middle values, padded
/// to a packet), the contraction against the slice's [3072, 8] weights, the inter-slice sum over
/// the cluster's 256 slices onto 12 outputs a slice, committed to the group's slice of `sums`.
fn down_tile(
    device: &mut Device,
    w2: &Dm<bf16, m![Out, Mid % 8]>,
    a: &Dm<bf16, m![Grp, Row, Mid % 8]>,
    sums: &mut Dm<f32, m![Grp, Row, Out / 256]>,
    group: usize,
) {
    let lanes: TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Mid % 8 # 16]> = device
        .sub
        .begin(a.view().tile::<m![Grp], 1, m![1 # 2, Row, Mid % 8]>(group))
        .fetch::<m![Row, Mid % 8 / 8], m![Mid % 8]>()
        .collect::<m![Row, Mid % 8 / 8], m![Mid % 8 # 16]>()
        .to_trf();
    device
        .main
        .begin(w2.view())
        .fetch::<m![Out, 1], m![Mid % 8]>()
        .collect::<m![Out, 1], m![Mid % 8 # 16]>()
        .contract_outer::<m![Out, 1, 1], m![1, Mid % 8 # 16], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out, 1]>()
        .contract_lane::<m![Out, 1], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Out % 256], m![Out / 256]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .transpose::<m![Out / 256 / 2, Row], m![Out / 256 % 2 # 8]>()
        .commit_trim::<m![Out / 256 % 2]>()
        .commit_view(
            sums
                .view_mut()
                .tile::<m![Grp], 1, m![1 #{!} 2, Row, Out / 256]>(group),
        );
}

/// The shared expert over 16 rows in one launch.
#[device(chip = 1)]
pub fn shared16(
    device: &mut Device,
    w1: &W1,
    w2: &W2,
    rows: &RowsIn,
    scratch: &mut Scratch,
    out: &mut RowsOut,
) {
    let w1_dm: Dm<bf16, m![Mid % 8, In]> = w1.to_dm(&mut device.tdma);
    let spread = load_rows(device, rows);
    let mut h: Dm<f32, m![Grp, Row, Mid % 8]> = DmTensor::new();
    let lanes0 = rows_trf(device, &spread, 0);
    up_tile(device, &w1_dm, &lanes0, &mut h, 0);
    // `w2`'s load queued behind the first contraction: a load overlaps only the pass written just
    // before it. The DM copy is one contiguous 48 KB run a slice; the contraction's collect pads
    // each 8-input packet to 16.
    let w2_dm: Dm<bf16, m![Out, Mid % 8]> = w2.to_dm(&mut device.tdma);
    let lanes1 = rows_trf(device, &spread, 1);
    up_tile(device, &w1_dm, &lanes1, &mut h, 1);
    let (_t, a) = activate(device, &h);
    let mut sums: Dm<f32, m![Grp, Row, Out / 256]> = DmTensor::new();
    down_tile(device, &w2_dm, &a, &mut sums, 0);
    down_tile(device, &w2_dm, &a, &mut sums, 1);
    // The two clusters' halves meet in the scratch tensor, the cluster axis outermost.
    sums.view().to_hbm_view(&mut device.tdma, scratch.view_mut());
    // Read back with the cluster axis inside the slice, the 12 outputs a slice split 3 x 4 so the
    // vector engine's packets stay whole: the packet holds the two cluster halves and the 4 outputs.
    let readback: DmTensor<
        f32,
        Chip,
        m![1 # 2],
        Sl,
        m![Grp, Row, Out / 256 / 4, Mid / 2048, Out / 256 % 4],
    > = scratch.to_dm(&mut device.tdma);
    let summed: DmTensor<bf16, Chip, m![1 # 2], Sl, m![Grp, Row, Out / 256]> = device
        .main
        .begin(readback.view())
        .fetch::<m![Grp, Row, Out / 256 / 4], m![Mid / 2048, Out / 256 % 4]>()
        .collect::<m![Grp, Row, Out / 256 / 4], m![Mid / 2048, Out / 256 % 4]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Row, Out / 256 / 4, Mid / 2048], m![Out / 256 % 4]>()
        .vector_intra_slice_reduce::<Mid, m![Grp, Row, Out / 256 / 4], m![Out / 256 % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![Out / 256 % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![Out / 256 % 4 # 16]>()
        .commit_trim::<m![Out / 256 % 4]>()
        .commit();
    // SAFETY: [Grp, Row, Out] is [Grp, Row, Mid / 8 % 256, Out / 256] in order, and the store's
    // destination must name the slice axis the sums are distributed over.
    let out_named: HbmTensorViewMut<'_, bf16, Chip, m![Grp, Row, Mid / 8 % 256, Out / 256]> =
        unsafe { out.view_mut().reshape() };
    // The sums' 12 outputs a slice scatter over the result's rows in 24-byte pieces, which pay a
    // read-modify-write each in HBM: regroup into whole runs first, as `qwen4_gemv` does.
    let mut runs: DmTensor<bf16, Chip, Cl, m![Out / 96 # 256], m![Grp, Row, Out / 32]> =
        DmTensor::new();
    summed.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(&mut device.tdma, out_named);
}

async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

/// The shared expert against the host's f64 of the same formula with its two BF16 roundings: the
/// largest error over the row's root mean square, the values off by more than |y| / 128 +
/// rms / 256, and the median microseconds of launches 2 to 9.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (mid, inp, outs) = (Mid::SIZE, In::SIZE, Out::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 32
    };
    let mut uniform = |lo: f32, hi: f32| bf16::from_f32(lo + (hi - lo) * ((next() % 65536) as f32 / 65536.0));
    // `w1` about +-0.02, `w2` about +-0.01, the rows about +-2: `h` spans tens, so `tanh` covers
    // its bend.
    let w1_v: Vec<bf16> = (0..mid * inp).map(|_| uniform(-0.02, 0.02)).collect();
    // `w2` in its HBM order: [Mid / 8, Out, Mid % 8], the middle values grouped by 8; the logical
    // [Out, Mid] order stays for the host reference.
    let (w2_v, w2_logical): (Vec<bf16>, Vec<bf16>) = {
        let logical: Vec<bf16> = (0..outs * mid).map(|_| uniform(-0.01, 0.01)).collect();
        let mut laid = vec![bf16::from_f32(0.0); outs * mid];
        for g in 0..mid / 8 {
            for o in 0..outs {
                for mm in 0..8 {
                    laid[(g * outs + o) * 8 + mm] = logical[o * mid + g * 8 + mm];
                }
            }
        }
        (laid, logical)
    };
    let rows_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * inp).map(|_| uniform(-2.0, 2.0)).collect();
    let w1 = put(device, w1_v.clone()).await?;
    let w2 = put(device, w2_v.clone()).await?;
    let rows = put(device, rows_v.clone()).await?;
    let size = Grp::SIZE * Row::SIZE * outs * 2;
    let out_buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let mut out: RowsOut = tensor(&out_buffer)?;
    let scratch_size =
        (Mid::SIZE / 2048) * (Mid::SIZE / 16) * Grp::SIZE * Row::SIZE * (Out::SIZE / 256) * 4;
    let scratch_buffer = HbmBuffer::alloc(device, scratch_size).map_err(other)?;
    let mut scratch: Scratch = tensor(&scratch_buffer)?;
    let mut us = Vec::new();
    for n in 0..9 {
        let started = std::time::Instant::now();
        launch(
            shared16,
            (&mut *device, &w1, &w2, &rows, &mut scratch, &mut out),
        )
        .await
        .map_err(other)?;
        if n >= 1 {
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
    }
    drop(out);
    drop(scratch);

    // A row's reference: the FP32-summed `h`, the two BF16 roundings, the FP32-summed `y`.
    let w1_ref = &w1_v;
    let w2_ref = &w2_logical;
    let row = |x: &[bf16]| -> Vec<f64> {
        let x: Vec<f64> = x.iter().map(|x| f64::from(x.to_f32())).collect();
        let mut a = vec![0f64; mid];
        for m in 0..mid {
            let h: f64 = (0..inp)
                .map(|i| f64::from(w1_ref[m * inp + i].to_f32()) * x[i])
                .sum();
            let t = f64::from(bf16::from_f32((h / 16.0).tanh() as f32).to_f32()).max(0.0);
            a[m] = f64::from(bf16::from_f32(((16.0 * t) * (16.0 * t)) as f32).to_f32());
        }
        let mut want = vec![0f64; outs];
        for o in 0..outs {
            want[o] = (0..mid)
                .map(|m| a[m] * f64::from(w2_ref[o * mid + m].to_f32()))
                .sum();
        }
        want
    };
    let mut bytes = vec![0u8; size];
    out_buffer
        .slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut bytes)
        .await
        .map_err(other)?;
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = rows_v
            .chunks_exact(inp)
            .map(|x| scope.spawn(move || row(x)))
            .collect();
        threads.into_iter().map(|t| t.join().expect("a host row")).collect()
    });
    let (mut worst, mut off) = (0f64, 0f64);
    for (r, want) in want.iter().enumerate() {
        let rms = (want.iter().map(|y| y * y).sum::<f64>() / outs as f64).sqrt();
        for (o, want) in want.iter().enumerate() {
            let at = (r * outs + o) * 2;
            let got = f64::from(
                bf16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32(),
            );
            let error = (got - want).abs();
            // A NaN counts as wrong.
            off += f64::from(u8::from(!(error <= want.abs() / 128.0 + rms / 256.0)));
            worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
        }
    }
    us.sort_by(f64::total_cmp);
    let median = (us[us.len() / 2 - 1] + us[us.len() / 2]) / 2.0;
    Ok(vec![
        ("shared largest error over rms".into(), worst),
        (
            format!("shared values off (of {})", Grp::SIZE * Row::SIZE * outs),
            off,
        ),
        ("shared16 us of launches 2 to 9, median".into(), median),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared16_matches_the_host() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let report = check(&mut device).await?;
            println!("{report:?}");
            assert!(report[0].1 < 0.1, "{report:?}");
            assert_eq!(report[1].1, 0.0, "{report:?}");
            Ok(())
        })
    }
}