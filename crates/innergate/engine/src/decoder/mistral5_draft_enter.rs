//! NemoChonk (Mistral 5)'s draft layer's entry -- speculative decoding's guess -- for 16 rows in one
//! launch (innergate, 2027-01-01). The checkpoint's mtp_linear [3072 out, 6144 in] is two halves, E
//! and H: inputs 0..3072 go with a token's embedding `e` (already normed by the host), 3072..6144 with
//! the normed last hidden row `n`. For each of the 16 rows:
//!
//! - `n[r] = bf16(h[r] * (1 / sqrt(mean(h[r]^2) + 1e-5)) * w)`: the RMSNorm of the last hidden row, in
//!   FP32 with the single rounding the final cast -- the second half of `mistral5_wide::read_lines`,
//!   its passes copied here (its rows lie in that module's axis symbols; the bits are its own);
//! - `x[r] = bf16(e[r] * E^T + n[r] * H^T)`: the two contractions over the 3072 inputs each, their
//!   sums kept in FP32, the two sums added in FP32 and rounded once.
//!
//! One chip: a cluster takes each half, cluster 0 `e E^T`, cluster 1 `n H^T`, 256 slices of 12 outputs. Both clusters'
//! rows come from one tensor ([`Both`]): the host puts `e` into its first half, the launch `n` into its second, and a
//! cluster brings its own to all its slices as [`super::mistral5_gdp_front`] does. The halves' FP32 sums meet in HBM and
//! are added and rounded once, then regrouped into whole rows, as `mistral5_dense` does at its end. (innergate; begun by
//! qwen4 with 512 slices of 6 outputs, which the chip cannot turn into rows: a commit takes 8 bytes at least.)

use super::mistral5_gdp_front::{Dm, Grp, Half, In, Lanes, Part, Pieces, Row, RowsIn, lanes, to_all};
use super::mistral5_wide::{Hidden as WHidden, Rows as WRows, RowsHidden};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;

axes![Out = 3072, Rows = 16, Strm = 3, Hidden = 3072];

type Chip = m![1];

/// The checkpoint's mtp_linear as [`weights`] lays it out: E, then H, a slice's 12 outputs one run.
pub type Weights = HbmTensor<bf16, Chip, m![Half, Part, Out % 12, In]>;
/// What goes with E and what goes with H: the host's normed embeddings, and the room for the normed hidden rows.
pub type Both = HbmTensor<bf16, Chip, m![Half, Grp, Row, In]>;
/// The 16 rows' streams, the bytes of `mistral5_wide::RowsWide`: `[16, 3, 3072]`. `x` goes to stream
/// 0 and stream 1 of its row; stream 2 is not touched.
pub type Streams = HbmTensor<bf16, Chip, m![Rows, Strm, Hidden]>;

/// One value a slice, padded to 8.
type One = m![1 # 8];

/// Half `h` of each row (3072 = 3 x 1024) into the VRF in FP32; the VRF holds 8 KB a slice, as
/// `mistral5_wide::half_vrf` does.
fn half_vrf<C: M, S: M>(
    device: &mut Device,
    line: &DmTensor<bf16, Chip, C, S, m![In]>,
    h: usize,
) -> VrfTensor<f32, Chip, C, S, m![In % 1024]> {
    device
        .sub
        .begin(line.view().tile::<m![In / 1024], 1, m![In % 1024 # In]>(h))
        .fetch::<m![In % 1024 / 8], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![In % 1024 / 8], m![In % 8]>()
        .to_vrf()
}

/// The RMSNorm of the rows `x`, one a slice, by the weights `w`, one a slice: `a = bf16(x * (1 /
/// sqrt(mean(x^2) + 1e-5)) * w)`, everything between the two roundings in FP32 and the single BF16
/// rounding the final cast. The second half of `mistral5_wide::read_lines`, its passes copied (the
/// rows lie in `mistral5_gdp_front`'s axis symbols there); as `qwen4_front16::hc_norm_rows_dm` has
/// it.
fn normed_rows(
    device: &mut Device,
    x: &DmTensor<f32, Chip, m![Grp], m![Row # 256], m![In]>,
    w: &DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![In]>,
) -> DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![In]> {
    const EPS: f32 = 1e-5;
    let variance: DmTensor<f32, Chip, m![Grp], m![Row # 256], One> = device
        .main
        .begin(x.view())
        .fetch::<m![In / 8], m![In % 8]>()
        .collect::<m![In / 8], m![In % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![In / 4], m![In % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<In, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { In::SIZE as f32 })
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: VrfTensor<f32, Chip, m![Grp], m![Row # 256], One> = device
        .sub
        .begin(variance.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let mut out: DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![In]> = DmTensor::new();
    let mut pass = |device: &mut Device, h: usize| {
        let wv = half_vrf(device, w, h);
        device
            .main
            .begin(
                x.view()
                    .tile::<m![In / 1024], 1, m![In % 1024 # In]>(h),
            )
            .fetch::<m![In % 1024 / 8], m![In % 8]>()
            .collect::<m![In % 1024 / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![In % 1024 / 4], m![In % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &wv)
            .vector_widen_concat::<m![In % 1024 / 8], m![In % 8]>()
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![In / 1024], 1, m![In % 1024 #{!} In]>(h),
            );
        drop(wv);
    };
    pass(device, 0);
    pass(device, 1);
    pass(device, 2);
    drop(inverse);
    out
}

/// A group's sums over the 3072 inputs, 12 outputs a slice, FP32.
fn contract(
    device: &mut Device,
    weights: &Dm<bf16, m![Out % 12, In]>,
    lanes: &Lanes,
    sums: &mut Dm<f32, m![Grp, Out % 12, Row]>,
    group: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Out % 12, In / 16], m![In % 16]>()
        .collect::<m![Out % 12, In / 16], m![In % 16]>()
        .contract_outer::<m![Out % 12, In / 32], m![In % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out % 12]>()
        .contract_lane::<m![Out % 12], m![Row]>(LaneMode::Interleaved)
        .commit_trim::<m![Row]>()
        .commit_view(sums.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Out % 12, Row]>(group));
}

/// The draft layer's entry for 16 rows in one launch; `both` holds the normed embeddings in its first half.
#[device(chip = 1)]
pub fn draft_enter16(
    device: &mut Device,
    weights: &Weights,
    norm: &RowsHidden,
    hidden: &RowsIn,
    both: &mut Both,
    streams: &mut Streams,
) {
    let h: DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![In]> = hidden.to_dm(&mut device.tdma);
    // SAFETY: the 16 rows of 3072 as 2 groups of 8 rows, the same order.
    let w: HbmTensorView<bf16, Chip, m![Grp, Row, In]> = unsafe { norm.view().reshape() };
    let w: DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![In]> = w.to_dm(&mut device.tdma);
    // The norm takes under 10,000 cycles: the weights load after it, beside the rows' way to all slices.
    let x: DmTensor<f32, Chip, m![Grp], m![Row # 256], m![In]> = device
        .main
        .begin(h.view())
        .fetch::<m![In / 8], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![In / 8], m![In % 8]>()
        .commit_trim::<m![In % 8]>()
        .commit();
    let n = normed_rows(device, &x, &w);
    n.view().to_hbm_view(&mut device.tdma, both.view_mut().tile::<m![Half], 1, m![1 #{!} 2, Grp, Row, In]>(1));
    let pieces: Pieces = both.to_dm(&mut device.tdma);
    let rows = to_all(device, &pieces);
    let weights: Dm<bf16, m![Out % 12, In]> = weights.to_dm(&mut device.tdma);
    let mut sums: Dm<f32, m![Grp, Out % 12, Row]> = DmTensor::new();
    let group = lanes(device, &rows, 0);
    contract(device, &weights, &group, &mut sums, 0);
    drop(group);
    let group = lanes(device, &rows, 1);
    contract(device, &weights, &group, &mut sums, 1);
    drop(group);
    // The halves meet in HBM.
    let sums: HbmTensor<f32, Chip, m![Half, Part, Grp, Out % 12, Row]> = sums.to_hbm(&mut device.tdma);
    // SAFETY: the 256 parts are the outputs' 256 twelves, in order.
    let sums = unsafe { sums.view().reshape::<Chip, m![Half, Out / 12, Grp, Out % 12, Row]>() };
    let halves: DmTensor<f32, Chip, m![1 # 2], m![Out / 12], m![Half, Grp, Out % 12, Row]> = sums.to_dm(&mut device.tdma);
    let pieces: DmTensor<bf16, Chip, m![1 # 2], m![Out / 12], m![Grp, Row, Out % 12]> = device
        .main
        .begin(halves.view())
        .fetch::<m![Grp, Out % 12, Half], m![Row]>()
        .collect::<m![Grp, Out % 12, Half], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Out % 12, Half, Row / 4], m![Row % 4]>()
        .vector_intra_slice_reduce::<Half, m![Grp, Out % 12, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Grp, Out % 12], m![Row]>()
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Grp, Out % 12 / 4, Row], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit();
    let mut whole: DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![Out]> = DmTensor::new();
    pieces.view().to_dm_view(&mut device.tdma, whole.view_mut());
    // SAFETY (both): row 8 Grp + Row, the same order.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Grp, Row, Strm, Out]> = unsafe { streams.view_mut().reshape() };
    whole.view().to_hbm_view(&mut device.tdma, out.tile::<m![Strm], 1, m![Grp, Row, 1 #{!} 3, Out]>(0));
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Grp, Row, Strm, Out]> = unsafe { streams.view_mut().reshape() };
    whole.view().to_hbm_view(&mut device.tdma, out.tile::<m![Strm], 1, m![Grp, Row, 1 #{!} 3, Out]>(1));
}

/// The checkpoint's mtp_linear, [3072, 6144] BF16, as [`Weights`]: all outputs' first 3072 inputs, then their others.
pub(super) fn weights(linear: &[u8]) -> Vec<u8> {
    let run = In::SIZE * 2;
    (0..2).flat_map(|side| linear.chunks_exact(run).skip(side).step_by(2)).flatten().copied().collect()
}

async fn put<A: M>(
    device: &mut Device,
    values: Vec<bf16>,
) -> io::Result<HbmTensor<bf16, Chip, A>> {
    (HostTensor::<bf16, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

/// [`draft_enter16`] against the host's f64 of the same formulas with `n` rounded to BF16: the
/// largest error over the row's root mean square (BF16's rounding is about 4e-3), the stream 1 values
/// differing from stream 0, the stream 2 values changed from what was uploaded, the non-finite
/// values, and the microseconds of the third launch.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (inp, outs) = (In::SIZE, Out::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 32
    };
    let mut uniform = |lo: f32, hi: f32| {
        bf16::from_f32(lo + (hi - lo) * ((next() % 65536) as f32 / 65536.0))
    };
    // The weights about +-2 / sqrt(3072), a row's sums staying O(1); the rows about +-2; the norm
    // weights around 1, the same in every row.
    let scale = 2.0 / (inp as f32).sqrt();
    let logical: Vec<bf16> = (0..outs * 2 * inp).map(|_| uniform(-scale, scale)).collect();
    let linear: Vec<u8> = logical
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let laid = weights(&linear);
    let w_v: Vec<bf16> = laid
        .chunks_exact(2)
        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
        .collect();
    let mut w_ref = vec![bf16::from_f32(0.0); inp];
    for v in &mut w_ref {
        *v = uniform(0.5, 1.5);
    }
    let mut norm_v = w_ref.clone();
    for _ in 1..Rows::SIZE {
        norm_v.extend_from_slice(&w_ref);
    }
    let hidden_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * inp)
        .map(|_| uniform(-2.0, 2.0))
        .collect();
    let embedded_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * inp)
        .map(|_| uniform(-2.0, 2.0))
        .collect();
    let streams_v: Vec<bf16> = (0..Rows::SIZE * Strm::SIZE * Hidden::SIZE)
        .map(|_| uniform(-2.0, 2.0))
        .collect();
    let weights_t = put::<m![Half, Part, Out % 12, In]>(device, w_v).await?;
    let norm = put::<m![WRows, WHidden]>(device, norm_v).await?;
    let hidden = put::<m![Grp, Row, In]>(device, hidden_v.clone()).await?;
    // The second half is the launch's to fill.
    let nothing = vec![bf16::from_f32(f32::NAN); embedded_v.len()];
    let mut both = put::<m![Half, Grp, Row, In]>(device, [&embedded_v[..], &nothing].concat()).await?;
    let mut streams = put::<m![Rows, Strm, Hidden]>(device, streams_v.clone()).await?;
    let mut us = 0.0;
    for n in 0..3 {
        let started = Instant::now();
        launch(
            draft_enter16,
            (&mut *device, &weights_t, &norm, &hidden, &mut both, &mut streams),
        )
        .await
        .map_err(other)?;
        if n == 2 {
            us = started.elapsed().as_secs_f64() * 1e6;
        }
    }
    let got = streams
        .to_host::<m![Rows, Strm, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    // A row's reference: `n` in f64 rounded once to BF16, then the two dot products summed in f64,
    // added and rounded once.
    let row = |r: usize| -> Vec<f64> {
        let h: Vec<f64> = hidden_v[r * inp..(r + 1) * inp]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let mean = h.iter().map(|v| v * v).sum::<f64>() / inp as f64;
        let inverse = 1.0 / (mean + 1e-5).sqrt();
        let n: Vec<f64> = h
            .iter()
            .zip(&w_ref)
            .map(|(v, w)| {
                f64::from(bf16::from_f32((v * inverse * f64::from(w.to_f32())) as f32).to_f32())
            })
            .collect();
        let e: Vec<f64> = embedded_v[r * inp..(r + 1) * inp]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let mut want = vec![0f64; outs];
        for o in 0..outs {
            let mut se = 0.0;
            let mut sh = 0.0;
            for i in 0..inp {
                se += e[i] * f64::from(logical[o * 2 * inp + i].to_f32());
                sh += n[i] * f64::from(logical[o * 2 * inp + inp + i].to_f32());
            }
            want[o] = f64::from(bf16::from_f32((se + sh) as f32).to_f32());
        }
        want
    };
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..Rows::SIZE)
            .map(|r| scope.spawn(move || row(r)))
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a host row"))
            .collect()
    });
    let (mut worst, mut differing, mut changed, mut nonfinite) = (0f64, 0f64, 0f64, 0f64);
    for (r, want) in want.iter().enumerate() {
        let rms = (want.iter().map(|v| v * v).sum::<f64>() / outs as f64).sqrt();
        for o in 0..outs {
            let at0 = r * Strm::SIZE * Hidden::SIZE + o;
            let at1 = at0 + Hidden::SIZE;
            let at2 = at1 + Hidden::SIZE;
            let g0 = f64::from(got[at0].to_f32());
            let g1 = f64::from(got[at1].to_f32());
            let error = (g0 - want[o]).abs();
            // A NaN counts as wrong.
            worst = if error.is_nan() {
                f64::INFINITY
            } else {
                worst.max(error / rms)
            };
            differing += f64::from(got[at0].to_bits() != got[at1].to_bits());
            changed += f64::from(got[at2].to_bits() != streams_v[at2].to_bits());
            nonfinite += f64::from(!g0.is_finite() || !g1.is_finite());
        }
    }
    Ok(vec![
        ("draftenter largest error over rms".to_string(), worst),
        (
            "draftenter stream 1 values differing from stream 0".to_string(),
            differing,
        ),
        (
            "draftenter stream 2 values changed".to_string(),
            changed,
        ),
        ("draftenter non-finite values".to_string(), nonfinite),
        (
            "draftenter16 us of the third launch".to_string(),
            us,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_draft_weights_by_halves() {
        let linear: Vec<u8> = (0..Out::SIZE * 2 * In::SIZE).flat_map(|i| ((i % 65_521) as u16).to_le_bytes()).collect();
        let laid = weights(&linear);
        assert_eq!(laid.len(), linear.len());
        for (side, out, input) in [(0, 0, 0), (1, 0, 5), (0, 3071, 3071), (1, 3071, 3071), (1, 1234, 77)] {
            let (to, from) = (((side * Out::SIZE + out) * In::SIZE + input) * 2, ((out * 2 + side) * In::SIZE + input) * 2);
            assert_eq!(laid[to..to + 2], linear[from..from + 2], "{side} {out} {input}");
        }
    }
}
