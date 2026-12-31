//! NemoChonk (Mistral 5)'s two 16-row decode kernels over the three residual streams (innergate,
//! 2026-12-27). NemoChonk keeps 3 residual streams per token instead of one: every block reads
//! them into one row and writes a result back. The streams of the 16 rows are one tensor
//! `[16, 3, 3072]` row-major (row, stream, hidden): 48 "lines" of 3072, line `(r, i)` = row `r`,
//! stream `i`. The coefficients (`coef`, `keep`, `put`) are laid out like the streams
//! (`[16, 3 * 3072]`, every value of stream `i` equal to that row's scalar for it), so they load
//! with the same mapping.
//!
//! - [`wide_read_rows16`]: `x[r] = sum_i coef[r, i] * S[r, i]` in FP32 -- the products per line,
//!   then a row's three lines summed in one slice, as `qwen4_front16::mix_tail_rows` does with
//!   `sigmoid(w) x lines` -- then the RMSNorm `a[r] = bf16(x[r] * (1 / sqrt(mean(x[r]^2) + 1e-5))
//!   * w)`, as `qwen4_front16::hc_norm_rows_dm` over the summed rows. Everything between the two
//!   roundings is FP32: the products and the stream sum, the squares and their sum, the rsqrt and
//!   the two multiplies; the single BF16 rounding is the final cast. Two places run in the
//!   hardware's order rather than the formula's: the stream sum's intra-slice reduce tree may add
//!   the three products in hardware order rather than strictly 0, 1, 2, and the squares' reduce
//!   tree sums the 3072 terms in hardware order; both differences are a few FP32 ulps.
//! - [`wide_write_rows16`]: `S'[r, i] = bf16(keep[r, i] * S[r, i] + put[r, i] * u[r])`, FP32 with
//!   the single rounding at the end. `u` has no stream axis, so its DMA into the line layout
//!   replicates each row's vector over that row's three lines: the slice mapping's `Streams`
//!   factor has no counterpart in `u`'s mapping and the DMA broadcasts it, as `qwen4_ple` does
//!   with its per-stream norm weights. `put * u` is held in FP32 DM between the two passes, so no
//!   rounding precedes the last.

use furiosa_opt_std::prelude::*;

// 16 rows, 3 streams, 3072 hidden: 48 lines of 3072, `[16, 3 * 3072]` rows.
axes![
    Rows = 16,
    Lines = 48,
    Hidden = 3072,
    Streams = 3,
    Wide = 9216
];
const _: () = assert!(Lines::SIZE == Rows::SIZE * Streams::SIZE);
const _: () = assert!(Wide::SIZE == Streams::SIZE * Hidden::SIZE);

type Chip = m![1];

/// A row of the streams, the coefficients or the written streams: `[Rows, Wide]` BF16.
pub type RowsWide = HbmTensor<bf16, Chip, m![Rows, Wide]>;
/// One vector per row (`u`, the read kernel's output, `w`): `[Rows, Hidden]` BF16.
pub type RowsHidden = HbmTensor<bf16, Chip, m![Rows, Hidden]>;

/// The written streams, the bytes of [`RowsWide`].
pub type Written = HbmTensor<bf16, Chip, m![Rows, Streams, Hidden]>;

/// The 48 lines over two clusters: cluster `c` takes rows `8c..8c + 8`, and a slice holds one
/// line -- `(row 8c + r, stream i)` at slice `r * 4 + i` -- the other slices padding. A
/// line is 3072 BF16 (6 KB); a row's three lines are three consecutive slices of its cluster.
type WCl = m![Rows / 8];
/// An axis with a factor of 3 inside another slice axis is laid out wrongly
/// on the chip (compiler g7c347e1a, 2026-12-29; the CPU emulation is right): 3 lines take
/// the room of 4.
type WSl = m![(Rows % 8, Streams # 4) # 256];
pub(super) type Line<D = bf16> = DmTensor<D, Chip, WCl, WSl, m![Hidden]>;

/// One row a slice for the stream sum: cluster `c` takes rows `8c..8c + 8`, slice `r` the row, so
/// a row's three streams share one slice and their sum never leaves it.
type RCl = m![Rows / 8];
type RSl = m![Rows % 8 # 256];
/// One row's streams in one slice: `[Streams, Hidden]`, 18 KB BF16 or 36 KB FP32.
type RowStreams<D = bf16> = DmTensor<D, Chip, RCl, RSl, m![Streams, Hidden]>;

/// One value a slice, padded to 8.
type One = m![1 # 8];

/// Half `h` of each line (3072 = 3 x 1024) into the VRF in FP32; the VRF holds 8 KB a slice.
fn half_vrf<C: M, S: M>(
    device: &mut Device,
    line: &DmTensor<bf16, Chip, C, S, m![Hidden]>,
    h: usize,
) -> VrfTensor<f32, Chip, C, S, m![Hidden % 1024]> {
    device
        .sub
        .begin(line.view().tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h))
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

/// As [`half_vrf`] for an FP32 line.
fn half_vrf_f32<C: M, S: M>(
    device: &mut Device,
    line: &DmTensor<f32, Chip, C, S, m![Hidden]>,
    h: usize,
) -> VrfTensor<f32, Chip, C, S, m![Hidden % 1024]> {
    device
        .sub
        .begin(line.view().tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h))
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

/// The 48 lines of a `[Rows, Wide]` tensor into the line layout.
pub(super) fn lines_of(device: &mut Device, rows: &RowsWide) -> Line {
    lines_view(rows).to_dm(&mut device.tdma)
}

pub(super) fn lines_view(rows: &RowsWide) -> HbmTensorView<'_, bf16, Chip, m![Rows, Streams, Hidden]> {
    // SAFETY: [16, 9216] is 48 lines of 3072 in (row, stream, hidden) order.
    unsafe { rows.view().reshape() }
}

/// Uploads a host-filled tensor to HBM, as the checks and the host program do.
async fn put<A: M>(
    device: &mut Device,
    values: Vec<bf16>,
) -> std::io::Result<HbmTensor<bf16, Chip, A>> {
    HostTensor::<bf16, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))
}

/// `x[r] = sum_i coef[r, i] * S[r, i]` then `a[r] = bf16(x[r] * (1 / sqrt(mean(x[r]^2) + 1e-5))
/// * w)`, over the 16 rows in one launch. The products are committed as FP32 (no BF16 rounding
/// before the last cast), the stream sum reduces inside one row's slice, and the RMSNorm reads
/// the summed rows a slice each.
#[device(chip = 1)]
pub fn wide_read_rows16(
    device: &mut Device,
    coef: &RowsWide,
    w: &RowsHidden,
    streams: &RowsWide,
    result: &mut RowsHidden,
) {
    let coef = lines_of(device, coef);
    let streams = lines_of(device, streams);
    let out = read_lines(device, &coef, &streams, w, |_, _| ());
    out.view().to_hbm_view(&mut device.tdma, result.view_mut());
}

/// [`wide_read_rows16`] between its loads and its store. `meanwhile` runs twice, before the products (0) and
/// after the sums' trip through HBM (1): what it loads comes in under the passes. Passes are written out: a loop
/// (compiler g3b48f06f) lets no load run under it.
pub(super) fn read_lines(
    device: &mut Device,
    coef: &Line,
    streams: &Line,
    w: &RowsHidden,
    mut meanwhile: impl FnMut(&mut Device, usize),
) -> DmTensor<bf16, Chip, RCl, RSl, m![Hidden]> {
    meanwhile(device, 0);
    // --- the weighted lines: coef x streams per line, the products in FP32 ---
    let mut product: Line<f32> = DmTensor::new();
    let mut pass = |device: &mut Device, h: usize| {
        let c = half_vrf(device, coef, h);
        device
            .main
            .begin(
                streams
                    .view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &c)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                product
                    .view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(h),
            );
        drop(c);
    };
    pass(device, 0);
    pass(device, 1);
    pass(device, 2);
    // --- the stream sum in one slice: the products back through HBM with a row's three streams
    // a slice (as `qwen4_front16::mix_tail_rows`), the three summed by the intra-slice reduce.
    let product: HbmTensor<f32, Chip, m![Rows, Streams, Hidden]> =
        product.to_hbm(&mut device.tdma);
    let product: RowStreams<f32> = product.to_dm(&mut device.tdma);
    let w: DmTensor<bf16, Chip, RCl, RSl, m![Hidden]> = w.to_dm(&mut device.tdma);
    meanwhile(device, 1);
    let x: DmTensor<f32, Chip, RCl, RSl, m![Hidden]> = device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // --- the RMSNorm of the summed rows, as `qwen4_front16::hc_norm_rows_dm` ---
    const EPS: f32 = 1e-5;
    let variance: DmTensor<f32, Chip, RCl, RSl, One> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(3072.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: VrfTensor<f32, Chip, RCl, RSl, One> = device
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
    // --- a = bf16(x * inverse * w): the one rounding of the kernel. `w` arrives as 16 identical
    // rows; each row's slice reads its own. ---
    let mut out: DmTensor<bf16, Chip, RCl, RSl, m![Hidden]> = DmTensor::new();
    let mut pass = |device: &mut Device, h: usize| {
        let wv = half_vrf(device, &w, h);
        device
            .main
            .begin(
                x.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &wv)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(h),
            );
        drop(wv);
    };
    pass(device, 0);
    pass(device, 1);
    pass(device, 2);
    drop(inverse);
    out
}

/// `S'[r, i] = bf16(keep[r, i] * S[r, i] + put[r, i] * u[r])` for the 16 rows' 48 lines in one
/// launch, FP32 with the single rounding at the last cast.
#[device(chip = 1)]
pub fn wide_write_rows16(
    device: &mut Device,
    keep: &RowsWide,
    put: &RowsWide,
    streams: &RowsWide,
    u: &RowsHidden,
    result: &mut Written,
) {
    let streams = lines_of(device, streams);
    let keep = lines_of(device, keep);
    let put = lines_of(device, put);
    // `u` has no stream axis: its DMA into the line layout replicates each row's vector over
    // that row's three lines (the slice mapping's `Streams` factor broadcasts), as `qwen4_ple`
    // does with its per-stream norm weights.
    let u: Line = u.to_dm(&mut device.tdma);
    let out = write_lines(device, &keep, &put, &streams, &u);
    out.view().to_hbm_view(&mut device.tdma, result.view_mut());
}

/// [`wide_write_rows16`] between its loads and its store.
pub(super) fn write_lines(device: &mut Device, keep: &Line, put: &Line, streams: &Line, u: &Line) -> Line {
    // --- t = put * u, held in FP32 DM so no rounding precedes the last ---
    let mut t: Line<f32> = DmTensor::new();
    let mut pass = |device: &mut Device, h: usize| {
        let uv = half_vrf(device, u, h);
        device
            .main
            .begin(
                put.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &uv)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                t.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(h),
            );
        drop(uv);
    };
    pass(device, 0);
    pass(device, 1);
    pass(device, 2);
    // --- S' = bf16(keep * S + t): the two 4 KB VRF operands fit the 8 KB a slice has ---
    let mut out: Line = DmTensor::new();
    let mut pass = |device: &mut Device, h: usize| {
        let sv = half_vrf(device, streams, h);
        let tv = half_vrf_f32(device, &t, h);
        device
            .main
            .begin(
                keep.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(h),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
            .vector_fp_binary(FpBinaryOp::AddF, &tv)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(h),
            );
        drop(sv);
        drop(tv);
    };
    pass(device, 0);
    pass(device, 1);
    pass(device, 2);
    out
}

/// [`wide_read_rows16`] and [`wide_write_rows16`] against the host's FP64 of the same formulas
/// (innergate check): per kernel the largest absolute difference, the largest relative
/// difference, the fraction of BF16-equal outputs, then the wall time of a second launch of each
/// kernel (the first launch ran the kernels these numbers describe). No pass/fail threshold:
/// the numbers are judged by a person.
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move |lo: f32, hi: f32| -> bf16 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        bf16::from_f32(lo + (hi - lo) * ((seed >> 40) as f32 / (1u64 << 24) as f32))
    };
    // The streams, and the per-(row, stream) scalars the host spreads over a stream's 3072
    // values: every value of stream i equal to that row's coefficient.
    let mut streams_v = vec![bf16::from_f32(0.0); Rows::SIZE * Wide::SIZE];
    for v in &mut streams_v {
        *v = rand(-2.0, 2.0);
    }
    let mut spread = move |lo: f32, hi: f32| -> (Vec<bf16>, Vec<bf16>) {
        let mut scalars = vec![bf16::from_f32(0.0); Rows::SIZE * Streams::SIZE];
        for v in &mut scalars {
            *v = rand(lo, hi);
        }
        let mut full = vec![bf16::from_f32(0.0); Rows::SIZE * Wide::SIZE];
        for r in 0..Rows::SIZE {
            for i in 0..Streams::SIZE {
                let v = scalars[r * Streams::SIZE + i];
                for h in 0..Hidden::SIZE {
                    full[r * Wide::SIZE + i * Hidden::SIZE + h] = v;
                }
            }
        }
        (full, scalars)
    };
    let (coef_v, coefs) = spread(0.1, 2.0);
    let (keep_v, keeps) = spread(0.1, 2.0);
    let (put_v, puts) = spread(0.1, 2.0);
    // `w` as 16 identical rows; `u` once a row.
    let mut w_ref = vec![bf16::from_f32(0.0); Hidden::SIZE];
    for v in &mut w_ref {
        *v = rand(0.5, 1.5);
    }
    let mut w_v = w_ref.clone();
    for _ in 1..Rows::SIZE {
        w_v.extend_from_slice(&w_ref);
    }
    let mut u_v = vec![bf16::from_f32(0.0); Rows::SIZE * Hidden::SIZE];
    for v in &mut u_v {
        *v = rand(-1.0, 1.0);
    }
    let streams = put(device, streams_v.clone()).await?;
    let coef = put::<m![Rows, Wide]>(device, coef_v).await?;
    let keep = put::<m![Rows, Wide]>(device, keep_v).await?;
    let put_t = put::<m![Rows, Wide]>(device, put_v).await?;
    let w = put::<m![Rows, Hidden]>(device, w_v).await?;
    let u = put::<m![Rows, Hidden]>(device, u_v.clone()).await?;
    let mut a = put::<m![Rows, Hidden]>(device, vec![bf16::from_f32(0.0); Rows::SIZE * Hidden::SIZE]).await?;
    let mut s2 = put::<m![Rows, Streams, Hidden]>(device, vec![bf16::from_f32(0.0); Rows::SIZE * Wide::SIZE]).await?;
    launch(wide_read_rows16, (&mut *device, &coef, &w, &streams, &mut a))
        .await
        .map_err(other)?;
    launch(wide_write_rows16, (&mut *device, &keep, &put_t, &streams, &u, &mut s2))
        .await
        .map_err(other)?;
    let a_h = a
        .to_host::<m![Rows, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let s2_h = s2
        .to_host::<m![Rows, Streams, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    // The host's FP64 of the two formulas over the same BF16 inputs.
    let mut read = (0f64, 0f64, 0usize, 0usize);
    for r in 0..Rows::SIZE {
        let mut x = vec![0f64; Hidden::SIZE];
        for h in 0..Hidden::SIZE {
            let mut acc = 0f64;
            for i in 0..Streams::SIZE {
                let s = f64::from(streams_v[r * Wide::SIZE + i * Hidden::SIZE + h].to_f32());
                let c = f64::from(coefs[r * Streams::SIZE + i].to_f32());
                acc += c * s;
            }
            x[h] = acc;
        }
        let mean = x.iter().map(|v| v * v).sum::<f64>() / Hidden::SIZE as f64;
        let inverse = 1.0 / (mean + 1e-5).sqrt();
        for h in 0..Hidden::SIZE {
            let want =
                bf16::from_f32((x[h] * inverse * f64::from(w_ref[h].to_f32())) as f32);
            let got = a_h[r * Hidden::SIZE + h];
            let diff = f64::from(got.to_f32()) - f64::from(want.to_f32());
            read.0 = read.0.max(diff.abs());
            read.1 = read.1.max(diff.abs() / f64::from(want.to_f32()).abs().max(1e-6));
            read.2 += usize::from(got == want);
            read.3 += 1;
        }
    }
    let mut write = (0f64, 0f64, 0usize, 0usize);
    for r in 0..Rows::SIZE {
        for i in 0..Streams::SIZE {
            let keepv = f64::from(keeps[r * Streams::SIZE + i].to_f32());
            let putv = f64::from(puts[r * Streams::SIZE + i].to_f32());
            for h in 0..Hidden::SIZE {
                let s = f64::from(streams_v[r * Wide::SIZE + i * Hidden::SIZE + h].to_f32());
                let uu = f64::from(u_v[r * Hidden::SIZE + h].to_f32());
                let want = bf16::from_f32((keepv * s + putv * uu) as f32);
                let got = s2_h[r * Wide::SIZE + i * Hidden::SIZE + h];
                let diff = f64::from(got.to_f32()) - f64::from(want.to_f32());
                write.0 = write.0.max(diff.abs());
                write.1 = write.1.max(diff.abs() / f64::from(want.to_f32()).abs().max(1e-6));
                write.2 += usize::from(got == want);
                write.3 += 1;
            }
        }
    }
    // The second launch of each kernel, timed (the first ran the comparison above).
    let t = Instant::now();
    launch(wide_read_rows16, (&mut *device, &coef, &w, &streams, &mut a))
        .await
        .map_err(other)?;
    let read_us = t.elapsed().as_secs_f64() * 1e6;
    let t = Instant::now();
    launch(wide_write_rows16, (&mut *device, &keep, &put_t, &streams, &u, &mut s2))
        .await
        .map_err(other)?;
    let write_us = t.elapsed().as_secs_f64() * 1e6;
    Ok(vec![
        ("read.max_abs".to_string(), read.0),
        ("read.max_rel".to_string(), read.1),
        (
            "read.bf16_equal_frac".to_string(),
            read.2 as f64 / read.3 as f64,
        ),
        ("write.max_abs".to_string(), write.0),
        ("write.max_rel".to_string(), write.1),
        (
            "write.bf16_equal_frac".to_string(),
            write.2 as f64 / write.3 as f64,
        ),
        ("read.us".to_string(), read_us),
        ("write.us".to_string(), write_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed.
    #[test]
    fn mistral5_wide_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            for (name, value) in check(&mut device).await? {
                println!("{name}: {value:.6e}");
            }
            Ok(())
        })
    }
}
