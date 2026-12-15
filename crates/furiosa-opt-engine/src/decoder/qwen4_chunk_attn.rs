//! Qwen4's full attention for a chunk of 128 query rows at once (innergate, 2026-12-13): the
//! products on the contraction engine through fom's row projection, the key cache of a KV head as
//! the "weight" of the scores and its values, transposed, as the weight of the weighted sum.
//!
//! Per KV head: `S = Q K^T` in FP32 (Q: the 8 groups x 128 rows; the prologue's queries are BF16
//! values scaled by 1/16, so exact), the causal softmax of each score row in the line layout (a
//! slice holds a row of 2048 positions), the weights as BF16 high and low parts, `O = W V` as
//! the FP32 sum of both parts' products, rounded once. `V^T` comes from a product with the
//! identity (exact).
use super::qwen4_attn::{Cache, D, G, Kv, P8, Ps};
use super::qwen4_prefill::{Chunk, Lines};
use super::qwen4_project::Hidden;
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::linear::{Affine, Linear, Unrounded};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_std::prelude::*;

axes![QRows = 1024, Dr = 256, Half2 = 2, Quad = 4, Part2 = 2];

type Chip = m![1];
/// The queries of a chunk, FP32 as the prologue writes them (scaled by 1/16).
pub type Queries = HbmTensor<f32, Chip, m![Chunk, Kv, G, D]>;
/// The attended rows of a chunk, each as `AttendedRows`.
pub type ChunkAttended = HbmTensor<bf16, Chip, m![Chunk, Kv, G, D]>;
/// 0 where row `r` sees position `p`, -1e30 where not.
pub type ChunkBias = HbmTensor<bf16, Chip, m![Chunk, Hidden]>;
/// The 256 x 256 identity.
pub type Identity = HbmTensor<bf16, Chip, m![Dr, D]>;
/// FP32 zeros, the scores' (absent) bias.
pub type Zeros = HbmTensor<f32, Chip, m![Hidden]>;
/// FP32 zeros, the weighted sums' (absent) bias.
pub type ZerosD = HbmTensor<f32, Chip, m![D]>;

type LCl = m![Lines / 256];
type LSl = m![Lines % 256];
type Line<T = bf16> = DmTensor<T, Chip, LCl, LSl, m![Hidden]>;
type Scalar1 = DmTensor<f32, Chip, LCl, LSl, m![1 # 8]>;
type HalfVrf = VrfTensor<f32, Chip, LCl, LSl, m![Hidden % 1024]>;
type OCl = m![QRows / 512];
type OSl = m![QRows % 512 / 2];

fn half_vrf(device: &mut Device, line: &Line, h: usize) -> HalfVrf {
    device
        .sub
        .begin(
            line.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

fn scalar_vrf(device: &mut Device, x: &Scalar1) -> VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// Half `h` of each FP32 line `op` the VRF half `b`, into half `h` of `out` (FP32).
fn half_f32(
    device: &mut Device,
    a: &Line<f32>,
    b: &HalfVrf,
    op: FpBinaryOp,
    out: &mut Line<f32>,
    h: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, b)
        .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} 2048]>(h),
        );
}

/// `bf16(a op b)`, as [`half_f32`].
fn half_bf16(
    device: &mut Device,
    a: &Line<f32>,
    b: &HalfVrf,
    op: FpBinaryOp,
    out: &mut Line,
    h: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, b)
        .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} 2048]>(h),
        );
}

/// The causal softmax of 512 score rows (group-major: line `l` is row `l % 128` of its group),
/// the weights as BF16 high and low parts.
fn softmax_lines(device: &mut Device, scores: &Line<f32>, bias: &Line) -> (Line, Line) {
    let mut masked: Line<f32> = DmTensor::new();
    for h in 0..2 {
        let b = half_vrf(device, bias, h);
        half_f32(device, scores, &b, FpBinaryOp::AddF, &mut masked, h);
    }
    let peak: Scalar1 = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let peak = scalar_vrf(device, &peak);
    let mass: Scalar1 = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &peak)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .sub
        .begin(mass.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let w: Line<f32> = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &peak)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let hi: Line = device
        .main
        .begin(w.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut lo: Line = DmTensor::new();
    for h in 0..2 {
        let hv = half_vrf(device, &hi, h);
        half_bf16(device, &w, &hv, FpBinaryOp::SubF, &mut lo, h);
    }
    (hi, lo)
}

/// KV head `h` of a layer's chunk attention: its queries (group-major) to its attended rows.
#[allow(clippy::too_many_arguments)]
fn head(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    q: &HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]>,
    bias: &Line,
    identity: &Identity,
    (zeros, zeros_d): (&Zeros, &ZerosD),
    h: usize,
    out: &mut ChunkAttended,
) {
    let mut kh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    let mut vh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    {
        // SAFETY: 2048 positions are [256, 8] in order.
        let kv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { kh.view_mut().reshape() };
        keys.view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, kv);
        // SAFETY: as above.
        let vv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { vh.view_mut().reshape() };
        values
            .view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, vv);
    }
    // V^T: identity rows times V.
    let vt: HbmTensor<bf16, Chip, m![Dr, Hidden]> =
        Linear::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>>::new(Weight::new(&vh))
            .forward(device, identity);
    // SAFETY: Dr and D are both the 256 channels.
    let vt: HbmTensor<bf16, Chip, m![D, Hidden]> = unsafe { vt.reshape::<Chip, m![D, Hidden]>() };
    let mut qh: HbmTensor<bf16, Chip, m![QRows, D]> = HbmTensor::new();
    {
        // SAFETY: [8, 128] rows are 1024 in order.
        let dst: HbmTensorViewMut<'_, bf16, Chip, m![G, Chunk, D]> =
            unsafe { qh.view_mut().reshape() };
        q.view()
            .tile::<m![Kv], 1, m![Kv = 1 # 2, G, Chunk, D]>(h)
            .to_hbm_view(&mut device.tdma, dst);
    }
    let scores: HbmTensor<f32, Chip, m![QRows, Hidden]> =
        Unrounded::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>, &Zeros>(
            Affine::new(&kh, zeros),
            core::marker::PhantomData,
        )
        .forward(device, &qh);
    let mut w_hi: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    let mut w_lo: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    for half in 0..2 {
        // SAFETY: 1024 rows are two halves of 512 in order.
        let s: HbmTensorView<'_, f32, Chip, m![Half2, Lines, Hidden]> =
            unsafe { scores.view().reshape() };
        let lines: Line<f32> = s
            .tile::<m![Half2], 1, m![Half2 = 1 # 2, Lines, Hidden]>(half)
            .to_dm(&mut device.tdma);
        let (hi, lo) = softmax_lines(device, &lines, bias);
        // SAFETY: as above.
        let dh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_hi.view_mut().reshape() };
        hi.view().to_hbm_view(
            &mut device.tdma,
            dh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
        // SAFETY: as above.
        let dl: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_lo.view_mut().reshape() };
        lo.view().to_hbm_view(
            &mut device.tdma,
            dl.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
    }
    let product = |device: &mut Device, w: &HbmTensor<bf16, Chip, m![QRows, Hidden]>| {
        let o: HbmTensor<f32, Chip, m![QRows, D]> =
            Unrounded::<Hidden, D, Chip, &HbmTensor<bf16, Chip, m![D, Hidden]>, &ZerosD>(
                Affine::new(&vt, zeros_d),
                core::marker::PhantomData,
            )
            .forward(device, w);
        o
    };
    let o_hi = product(device, &w_hi);
    let o_lo = product(device, &w_lo);
    let a: DmTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = o_hi.to_dm(&mut device.tdma);
    let b: DmTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = o_lo.to_dm(&mut device.tdma);
    let bv: VrfTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = device
        .sub
        .begin(b.view())
        .fetch::<m![QRows % 2, D / 8], m![D % 8]>()
        .collect::<m![QRows % 2, D / 8], m![D % 8]>()
        .to_vrf();
    let sum: DmTensor<bf16, Chip, OCl, OSl, m![QRows % 2, D]> = device
        .main
        .begin(a.view())
        .fetch::<m![QRows % 2, D / 8], m![D % 8]>()
        .collect::<m![QRows % 2, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QRows % 2, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bv)
        .vector_widen_concat::<m![QRows % 2, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let o: HbmTensor<bf16, Chip, m![QRows, D]> = sum.to_hbm(&mut device.tdma);
    // SAFETY: 1024 rows are [8, 128] in order.
    let o: HbmTensorView<'_, bf16, Chip, m![G, Chunk, D]> = unsafe { o.view().reshape() };
    o.to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Kv], 1, m![Chunk, Kv = 1 #{!} 2, G, D]>(h),
    );
}

/// One layer's attention of a chunk: `queries` as the prologue wrote them, the chunk's keys and
/// values already in the cache, `bias` the chunk's causal mask.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_chunk(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut ChunkAttended,
) {
    // The queries in BF16 (exact), KV-head and group major.
    let qf: DmTensor<f32, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> =
        queries.to_dm(&mut device.tdma);
    let qb: DmTensor<bf16, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> = device
        .main
        .begin(qf.view())
        .fetch::<m![Chunk / 32, D / 8], m![D % 8]>()
        .collect::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 32, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let q: HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]> = qb.to_hbm(&mut device.tdma);
    // The mask, line `l` of a group of 512 taking row `l % 128`.
    let mut copies: HbmTensor<bf16, Chip, m![Quad, Chunk, Hidden]> = HbmTensor::new();
    for j in 0..4 {
        bias.view().to_hbm_view(
            &mut device.tdma,
            copies
                .view_mut()
                .tile::<m![Quad], 1, m![Quad = 1 #{!} 4, Chunk, Hidden]>(j),
        );
    }
    // SAFETY: [4, 128] rows are 512 lines in order.
    let copies: HbmTensor<bf16, Chip, m![Lines, Hidden]> =
        unsafe { copies.reshape::<Chip, m![Lines, Hidden]>() };
    let lines: Line = copies.to_dm(&mut device.tdma);
    head(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        0,
        out,
    );
    head(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        1,
        out,
    );
}
