//! The small per-token Qwen4 ops that keep a row on the chip between projections (innergate,
//! 2026-12-11), each rounded where Transformers' BF16 model rounds:
//! - `gated_norm`: GDN's gated RMS norm, `bf16(bf16(bf16(o / rms(o)) * w) * sigmoid(z))` per head;
//! - `inject`: a branch into the residual streams, `h[s] = bf16(h[s] + bf16(y * 2 g[s]))`;
//! - `combine`: the MoE sum, `acc = bf16(acc + bf16(row[e] * weight[e]))` over the rows in order.
//!
//! Rows lie 16 features a slice (a 2048 row on 128 slices, a 4096 row on 256), both clusters alike;
//! a scalar (a gate, a routing weight) is copied into every slice as an 8-lane packet.

use super::qwen4_hc::{Gates, Streams};
use super::qwen4_prefill::Chunk;
use super::qwen4_project::{Half, Hidden, Row};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::normalization::{Epsilon, Rms};
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_std::prelude::*;

axes![
    Heads = 32,
    HeadDim = 128,
    Rows16 = 16,
    AttnHeads = 16,
    GateHalf = 2,
    AttnDim = 256,
    Quad64 = 64
];

type Chip = m![1];
type Cl = m![1 # 2];
type HiddenSlices = m![Hidden / 16 # 256];
type HalfSlices = m![Half / 16];
pub type Norm = Rms<(), Epsilon<Chip>>;
/// GDN's output as heads, 128 values each.
pub type HeadRows = HbmTensor<bf16, Chip, m![Heads, HeadDim]>;
/// The residual streams.
pub type Streamed = HbmTensor<bf16, Chip, m![Streams, Hidden]>;
/// Expert output rows, the first 9 used.
pub type ExpertRows = HbmTensor<bf16, Chip, m![Rows16, Hidden]>;
/// A BF16 weight per expert row, the first 9 used.
pub type RowWeights = HbmTensor<bf16, Chip, m![Rows16]>;

/// The one element `value` views, in every slice of `S` as an FP32 packet.
pub(crate) fn scalar<S: M, E: M>(
    device: &mut Device,
    value: HbmTensorView<'_, bf16, Chip, E>,
) -> VrfTensor<f32, Chip, Cl, S, m![1 # 8]> {
    let mut one: HbmTensor<bf16, Chip, m![1]> = HbmTensor::new();
    value.to_hbm_view(&mut device.tdma, one.view_mut());
    let packed: HbmTensor<bf16, Chip, m![1 # 8]> = one.to_hbm(&mut device.tdma);
    let packed: DmTensor<bf16, Chip, Cl, S, m![1 # 8]> = packed.to_dm(&mut device.tdma);
    device
        .sub
        .begin(packed.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// GDN's gated RMS norm of `o` by `z` into `out`; `weight` is the norm's 128 weights tiled per head.
#[device(chip = 1)]
pub fn gated_norm(
    device: &mut Device,
    norm: &Norm,
    weight: &Row<Half>,
    o: &HeadRows,
    z: &Row<Half>,
    out: &mut Row<Half>,
) {
    gated_norm_body(device, norm, weight, o, z, out)
}

pub fn gated_norm_body(
    device: &mut Device,
    norm: &Norm,
    weight: &Row<Half>,
    o: &HeadRows,
    z: &Row<Half>,
    out: &mut Row<Half>,
) {
    let unit: HeadRows = norm.forward(device, o);
    // SAFETY: 32 heads of 128 are the 4096 values in order.
    let unit: Row<Half> = unsafe { unit.reshape::<Chip, m![Half]>() };
    let scaled: Row<Half> = Multiply.forward(device, (&unit, weight));
    let scaled: DmTensor<bf16, Chip, Cl, HalfSlices, m![Half % 16]> =
        scaled.to_dm(&mut device.tdma);
    let z: DmTensor<bf16, Chip, Cl, HalfSlices, m![Half % 16]> = z.to_dm(&mut device.tdma);
    let scaled: VrfTensor<f32, Chip, Cl, HalfSlices, m![Half % 16]> = device
        .sub
        .begin(scaled.view())
        .fetch::<m![Half % 16 / 8], m![Half % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Half % 16 / 8], m![Half % 8]>()
        .to_vrf();
    let gated: DmTensor<bf16, Chip, Cl, HalfSlices, m![Half % 16]> = device
        .main
        .begin(z.view())
        .fetch::<m![Half % 16 / 8], m![Half % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Half % 16 / 8], m![Half % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Half % 16 / 8, Half % 8 / 4], m![Half % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scaled)
        .vector_widen_concat::<m![Half % 16 / 8], m![Half % 8]>()
        .vector_final()
        .cast::<bf16, m![Half % 8 # 16]>()
        .commit_trim::<m![Half % 8]>()
        .commit();
    gated.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The query projection's rows: per head 256 query values, then 256 gate values.
pub type QRows = HbmTensor<bf16, Chip, m![AttnHeads, GateHalf, AttnDim]>;
/// Attention heads' rows, 256 values each.
pub type QHeadRows = HbmTensor<bf16, Chip, m![AttnHeads, AttnDim]>;
type QSlices = m![AttnHeads, AttnDim / 16];

/// Attention's output gate, `out = bf16(attended * sigmoid(gate))` per head, the gate the second
/// half of each head's query projection row.
#[device(chip = 1)]
pub fn gate_out(device: &mut Device, attended: &QHeadRows, q: &QRows, out: &mut QHeadRows) {
    gate_out_body(device, attended, q, out)
}

pub fn gate_out_body(device: &mut Device, attended: &QHeadRows, q: &QRows, out: &mut QHeadRows) {
    let gate: DmTensor<bf16, Chip, Cl, QSlices, m![AttnDim % 16]> = q
        .view()
        .tile::<m![GateHalf], 1, m![AttnHeads, AttnDim # 512]>(1)
        .to_dm(&mut device.tdma);
    let attended: DmTensor<bf16, Chip, Cl, QSlices, m![AttnDim % 16]> =
        attended.to_dm(&mut device.tdma);
    let attended: VrfTensor<f32, Chip, Cl, QSlices, m![AttnDim % 16]> = device
        .sub
        .begin(attended.view())
        .fetch::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
        .to_vrf();
    let gated: DmTensor<bf16, Chip, Cl, QSlices, m![AttnDim % 16]> = device
        .main
        .begin(gate.view())
        .fetch::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AttnDim % 16 / 8, AttnDim % 8 / 4], m![AttnDim % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &attended)
        .vector_widen_concat::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
        .vector_final()
        .cast::<bf16, m![AttnDim % 8 # 16]>()
        .commit_trim::<m![AttnDim % 8]>()
        .commit();
    gated.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// A chunk's attention heads' rows.
pub type ChunkHeadRows = HbmTensor<bf16, Chip, m![Chunk, AttnHeads, AttnDim]>;
/// A chunk's query projection rows ([`QRows`] each).
pub type ChunkQRows = HbmTensor<bf16, Chip, m![Chunk, AttnHeads, GateHalf, AttnDim]>;

/// [`gate_out`] over a chunk's 128 rows in one launch: the gates and attended rows in one
/// transfer each, a vector pass a row, the outputs stored once. The same arithmetic.
#[device(chip = 1)]
pub fn gate_out_rows(
    device: &mut Device,
    attended: &ChunkHeadRows,
    q: &ChunkQRows,
    out: &mut ChunkHeadRows,
) {
    type T = m![Chunk, AttnDim % 16];
    let gate: DmTensor<bf16, Chip, Cl, QSlices, T> = q
        .view()
        .tile::<m![GateHalf], 1, m![Chunk, AttnHeads, AttnDim # 512]>(1)
        .to_dm(&mut device.tdma);
    let att: DmTensor<bf16, Chip, Cl, QSlices, T> = attended.to_dm(&mut device.tdma);
    let mut gated: DmTensor<bf16, Chip, Cl, QSlices, T> = DmTensor::new();
    for r in 0..Chunk::SIZE {
        let a: VrfTensor<f32, Chip, Cl, QSlices, m![AttnDim % 16]> = device
            .sub
            .begin(
                att.view()
                    .tile::<m![Chunk], 1, m![1 # 128, AttnDim % 16]>(r),
            )
            .fetch::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
            .to_vrf();
        device
            .main
            .begin(
                gate.view()
                    .tile::<m![Chunk], 1, m![1 # 128, AttnDim % 16]>(r),
            )
            .fetch::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![AttnDim % 16 / 8, AttnDim % 8 / 4], m![AttnDim % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a)
            .vector_widen_concat::<m![AttnDim % 16 / 8], m![AttnDim % 8]>()
            .vector_final()
            .cast::<bf16, m![AttnDim % 8 # 16]>()
            .commit_trim::<m![AttnDim % 8]>()
            .commit_view(
                gated
                    .view_mut()
                    .tile::<m![Chunk], 1, m![1 #{!} 128, AttnDim % 16]>(r),
            );
    }
    gated.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Rows on slices: the chunk's 128 rows over both clusters' first 64 slices, a whole row (16 heads of 256)
/// in each slice's element.
pub(crate) type RowCl = m![Chunk / 64];
pub(crate) type RowSl = m![Chunk % 64 # 256];
pub(crate) type RowHeads<D> = DmTensor<D, Chip, RowCl, RowSl, m![AttnHeads, AttnDim]>;

/// [`gate_out_rows`] with the rows on slices (innergate 2026-12-16): the loads and the store move whole 8 KB rows
/// (the head-sliced store wrote 32-byte runs, 316k of its 432k static cycles). A vector pass a head; the same
/// arithmetic per value: `bf16(sigmoid(f32 gate) * f32 attended)`.
#[device(chip = 1)]
pub fn gate_out_rows2(
    device: &mut Device,
    attended: &ChunkHeadRows,
    q: &ChunkQRows,
    out: &mut ChunkHeadRows,
) {
    let gate: RowHeads<bf16> = q
        .view()
        .tile::<m![GateHalf], 1, m![Chunk, AttnHeads, AttnDim # 512]>(1)
        .to_dm(&mut device.tdma);
    let att: RowHeads<bf16> = attended.to_dm(&mut device.tdma);
    let mut gated: RowHeads<bf16> = DmTensor::new();
    for h in 0..AttnHeads::SIZE {
        let a: VrfTensor<f32, Chip, RowCl, RowSl, m![AttnDim]> = device
            .sub
            .begin(att.view().tile::<m![AttnHeads], 1, m![1 # 16, AttnDim]>(h))
            .fetch::<m![AttnDim / 8], m![AttnDim % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![AttnDim / 8], m![AttnDim % 8]>()
            .to_vrf();
        device
            .main
            .begin(gate.view().tile::<m![AttnHeads], 1, m![1 # 16, AttnDim]>(h))
            .fetch::<m![AttnDim / 8], m![AttnDim % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![AttnDim / 8], m![AttnDim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![AttnDim / 8, AttnDim % 8 / 4], m![AttnDim % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a)
            .vector_widen_concat::<m![AttnDim / 8], m![AttnDim % 8]>()
            .vector_final()
            .cast::<bf16, m![AttnDim % 8 # 16]>()
            .commit_trim::<m![AttnDim % 8]>()
            .commit_view(
                gated
                    .view_mut()
                    .tile::<m![AttnHeads], 1, m![1 #{!} 16, AttnDim]>(h),
            );
    }
    gated.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// `bf16(x * a * b)` of a hidden row, `a` and `b` FP32 scalars.
fn scale_row(
    device: &mut Device,
    x: &DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]>,
    a: &VrfTensor<f32, Chip, Cl, HiddenSlices, m![1 # 8]>,
    b: f32,
) -> DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), a)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), b)
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `bf16(x + y)` of two hidden rows.
fn add_rows(
    device: &mut Device,
    x: &DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]>,
    y: &DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]>,
) -> DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]> {
    let y: VrfTensor<f32, Chip, Cl, HiddenSlices, m![Hidden % 16]> = device
        .sub
        .begin(y.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(x.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &y)
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// The branch row `y` into the residual streams `h`, stream `s` weighted by `2 gates[s]`.
#[device(chip = 1)]
pub fn inject(device: &mut Device, h: &mut Streamed, y: &Row<Hidden>, gates: &Row<Gates>) {
    inject_body(device, h, y, gates)
}

pub fn inject_body(device: &mut Device, h: &mut Streamed, y: &Row<Hidden>, gates: &Row<Gates>) {
    // One pass over all four streams (innergate, 2026-12-12; was a loop of 4 loads, 3-DMA scalars
    // and 32-byte stores, 40k cycles): stream s lies in cluster s / 2, slices (s % 2, 16-value chunk).
    type InCl = m![Streams / 2];
    type InSl = m![Streams % 2, Hidden / 16];
    let hs: DmTensor<bf16, Chip, InCl, InSl, m![Hidden % 16]> = h.to_dm(&mut device.tdma);
    let ys: DmTensor<bf16, Chip, InCl, InSl, m![Hidden % 16]> = y.to_dm(&mut device.tdma);
    // The first 4 gates, one a slice: [256] -> [4] -> [4, 1 # 8] in HBM, then to every chunk.
    // SAFETY: [256] is [64, 4] in order.
    let quads: HbmTensorView<'_, bf16, Chip, m![Quad64, Streams]> =
        unsafe { gates.view().reshape() };
    let mut four: HbmTensor<bf16, Chip, m![Streams]> = HbmTensor::new();
    quads
        .tile::<m![Quad64], 1, m![1 # 64, Streams]>(0)
        .to_hbm_view(&mut device.tdma, four.view_mut());
    let padded: HbmTensor<bf16, Chip, m![Streams, 1 # 8]> = four.to_hbm(&mut device.tdma);
    let g: DmTensor<bf16, Chip, InCl, InSl, m![1 # 8]> = padded.to_dm(&mut device.tdma);
    let g: VrfTensor<f32, Chip, InCl, InSl, m![1 # 8]> = device
        .sub
        .begin(g.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let branch: DmTensor<bf16, Chip, InCl, InSl, m![Hidden % 16]> = device
        .main
        .begin(ys.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0_f32)
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let branch: VrfTensor<f32, Chip, InCl, InSl, m![Hidden % 16]> = device
        .sub
        .begin(branch.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .to_vrf();
    let sum: DmTensor<bf16, Chip, InCl, InSl, m![Hidden % 16]> = device
        .main
        .begin(hs.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &branch)
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // 256-byte runs before the store (32-byte pieces pay a read-modify-write each).
    let mut runs: DmTensor<
        bf16,
        Chip,
        InCl,
        m![Streams % 2, Hidden / 128 # 128],
        m![Hidden % 128],
    > = DmTensor::new();
    sum.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(&mut device.tdma, h.view_mut());
}

/// The first `9` rows of `rows` weighted by `weights` and summed in order into `out`.
#[device(chip = 1)]
pub fn combine(
    device: &mut Device,
    rows: &ExpertRows,
    weights: &RowWeights,
    out: &mut Row<Hidden>,
) {
    let term = |device: &mut Device, e: usize| {
        let weight =
            scalar::<HiddenSlices, _>(device, weights.view().tile::<m![Rows16], 1, m![1 # 16]>(e));
        let row: DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 16]> = rows
            .view()
            .tile::<m![Rows16], 1, m![1 # 16, Hidden]>(e)
            .to_dm(&mut device.tdma);
        scale_row(device, &row, &weight, 1.0)
    };
    // Two rows a trip, still summed in order: a sum carried straight into itself would need a copy a trip.
    let mut sum = term(device, 0);
    for pair in 0..4 {
        let first = term(device, 2 * pair + 1);
        let half = add_rows(device, &sum, &first);
        let second = term(device, 2 * pair + 2);
        sum = add_rows(device, &half, &second);
    }
    sum.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Each kernel on random rows against its host formula (innergate check): per kernel, the share of
/// values equal to the host's, and the count off by more than 1% (plus 1e-3).
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::io;
    let r = |x: f32| bf16::from_f32(x).to_f32();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |n: usize, scale: f32, base: f32| -> Vec<bf16> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32;
                bf16::from_f32(base + scale * (2.0 * u - 1.0))
            })
            .collect()
    };
    async fn put<A: M>(
        device: &mut Device,
        values: Vec<bf16>,
    ) -> io::Result<HbmTensor<bf16, Chip, A>> {
        HostTensor::<bf16, A>::from_vec(values)
            .to_hbm::<Chip, A>(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn get<A: M>(device: &mut Device, t: &HbmTensor<bf16, Chip, A>) -> io::Result<Vec<f32>> {
        let host = t
            .to_host::<A>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(host.into_vec().iter().map(|v| v.to_f32()).collect())
    }
    let score = |name: &str, got: &[f32], want: &[f32]| {
        let same = got.iter().zip(want).filter(|(g, w)| g == w).count() as f64 / want.len() as f64;
        let off = got
            .iter()
            .zip(want)
            .filter(|(g, w)| (*g - *w).abs() > 0.01 * w.abs() + 1e-3)
            .count() as f64;
        (name.to_string(), same, off)
    };
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut out = Vec::new();

    // gated_norm
    let (o, z, w) = (
        random(4096, 3.0, 0.0),
        random(4096, 4.0, 0.0),
        random(128, 0.5, 1.0),
    );
    let tiled: Vec<bf16> = (0..4096).map(|i| w[i % 128]).collect();
    let epsilon: Epsilon<Chip> =
        (HostTensor::<f32, m![1 # 8]>::from_vec(std::iter::once(1e-6f32).chain([0.0; 7]))
            .to_hbm(&mut device.pdma))
        .await
        .map_err(io::Error::other)?;
    let norm: Norm = Rms::new((), epsilon);
    let weight_d: Row<Half> = put::<m![Half]>(device, tiled).await?;
    let o_d: HeadRows = put::<m![Heads, HeadDim]>(device, o.clone()).await?;
    let z_d: Row<Half> = put::<m![Half]>(device, z.clone()).await?;
    let mut g_d: Row<Half> = put::<m![Half]>(device, vec![bf16::from_bits(0); 4096]).await?;
    launch(
        gated_norm,
        (&mut *device, &norm, &weight_d, &o_d, &z_d, &mut g_d),
    )
    .await
    .map_err(io::Error::other)?;
    let mut want = Vec::with_capacity(4096);
    for head in 0..32 {
        let x: Vec<f32> = o[head * 128..(head + 1) * 128]
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let scale = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt();
        for d in 0..128 {
            let normed = r(r(x[d] * scale) * w[d].to_f32());
            want.push(r(normed * sig(z[head * 128 + d].to_f32())));
        }
    }
    out.push(score("gated_norm", &get(device, &g_d).await?, &want));
    let mut g2_d: Row<Half> = put::<m![Half]>(device, vec![bf16::from_bits(0); 4096]).await?;
    launch(
        gated_norm2,
        (&mut *device, &weight_d, &o_d, &z_d, &mut g2_d),
    )
    .await
    .map_err(io::Error::other)?;
    let (a, b) = (get(device, &g_d).await?, get(device, &g2_d).await?);
    let differ = a
        .iter()
        .zip(&b)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    eprintln!("qwen4 tail check: gated_norm2 {differ} of 4096 differ from gated_norm");
    out.push(score("gated_norm2", &b, &want));

    // inject
    let (h, y) = (random(4 * 2048, 2.0, 0.0), random(2048, 1.0, 0.0));
    let mut gates = random(Gates::SIZE, 0.5, 0.5);
    for g in &mut gates[4..] {
        *g = bf16::from_bits(0);
    }
    let mut h_d: Streamed = put::<m![Streams, Hidden]>(device, h.clone()).await?;
    let y_d: Row<Hidden> = put::<m![Hidden]>(device, y.clone()).await?;
    let gates_d: Row<Gates> = put::<m![Gates]>(device, gates.clone()).await?;
    launch(inject, (&mut *device, &mut h_d, &y_d, &gates_d))
        .await
        .map_err(io::Error::other)?;
    let want: Vec<f32> = (0..4 * 2048)
        .map(|i| r(h[i].to_f32() + r(y[i % 2048].to_f32() * gates[i / 2048].to_f32() * 2.0)))
        .collect();
    out.push(score("inject", &get(device, &h_d).await?, &want));

    // combine
    let rows = random(16 * 2048, 1.0, 0.0);
    let weights = random(16, 0.5, 0.5);
    let rows_d: ExpertRows = put::<m![Rows16, Hidden]>(device, rows.clone()).await?;
    let weights_d: RowWeights = put::<m![Rows16]>(device, weights.clone()).await?;
    let mut sum_d: Row<Hidden> = put::<m![Hidden]>(device, vec![bf16::from_bits(0); 2048]).await?;
    launch(combine, (&mut *device, &rows_d, &weights_d, &mut sum_d))
        .await
        .map_err(io::Error::other)?;
    let want: Vec<f32> = (0..2048)
        .map(|i| {
            (0..9).fold(0f32, |acc, e| {
                r(acc + r(rows[e * 2048 + i].to_f32() * weights[e].to_f32()))
            })
        })
        .collect();
    out.push(score("combine", &get(device, &sum_d).await?, &want));
    Ok(out)
}

/// `gated_norm_body` with no HBM round trips (innergate, 2026-12-13), the same passes and
/// roundings (adapted from fom's `rms_norm::normalize`, Apache-2.0): `unit = bf16(o / rms(o))` per
/// head, `scaled = bf16(unit w)`, `bf16(sigmoid(z) scaled)`, all in DM in the norm's layout (a slice
/// holds 16 positions of all 32 heads), each head's 128 results regrouped into one 256-byte run
/// before the store (fom's ops stored three 8 KB rows in 32-byte pieces, 15k cycles).
pub fn gated_norm2_body(
    device: &mut Device,
    weight: &Row<Half>,
    o: &HeadRows,
    z: &Row<Half>,
    out: &mut Row<Half>,
) {
    type NSl = m![HeadDim / 16 # 256];
    type E = m![Heads, HeadDim % 16];
    type T = m![Heads, HeadDim % 16 / 8];
    type P = m![HeadDim % 8];
    type Nw = m![Heads, HeadDim % 16 / 8, HeadDim % 8 / 4 % 2];
    type Hf = m![HeadDim % 4];
    const EPS: f32 = 1e-6;
    let x: DmTensor<bf16, Chip, Cl, NSl, E> = o.to_dm(&mut device.tdma);
    // SAFETY: 32 heads of 128 are the 4096 values in order.
    let w4: HbmTensorView<'_, bf16, Chip, m![Heads, HeadDim]> = unsafe { weight.view().reshape() };
    let w: DmTensor<bf16, Chip, Cl, NSl, E> = w4.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let z4: HbmTensorView<'_, bf16, Chip, m![Heads, HeadDim]> = unsafe { z.view().reshape() };
    let z: DmTensor<bf16, Chip, Cl, NSl, E> = z4.to_dm(&mut device.tdma);
    let variance: DmTensor<f32, Chip, Cl, m![256], m![Heads, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<HeadDim, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(128.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 0.0f32)
        .vector_inter_slice_reduce::<m![256], m![Heads]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every slice holds the same head sums.
    let variance: DmTensor<f32, Chip, Cl, NSl, m![Heads, 1 # 8]> = unsafe { variance.reshape() };
    let inverse: VrfTensor<f32, Chip, Cl, NSl, m![Heads, 1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: DmTensor<bf16, Chip, Cl, NSl, E> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![HeadDim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let wv: VrfTensor<f32, Chip, Cl, NSl, E> = device
        .sub
        .begin(w.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let scaled: DmTensor<bf16, Chip, Cl, NSl, E> = device
        .main
        .begin(unit.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![HeadDim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let sv: VrfTensor<f32, Chip, Cl, NSl, E> = device
        .sub
        .begin(scaled.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let gated: DmTensor<bf16, Chip, Cl, NSl, E> = device
        .main
        .begin(z.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![HeadDim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Heads # 256], m![HeadDim]> = DmTensor::new();
    gated.view().to_dm_view(&mut device.tdma, runs.view_mut());
    // SAFETY: as above.
    let out4: HbmTensorViewMut<'_, bf16, Chip, m![Heads, HeadDim]> =
        unsafe { out.view_mut().reshape() };
    runs.view().to_hbm_view(&mut device.tdma, out4);
}

/// `gated_norm2_body` as a kernel, for `QWEN4_TAIL_CHECK`.
#[device(chip = 1)]
pub fn gated_norm2(
    device: &mut Device,
    weight: &Row<Half>,
    o: &HeadRows,
    z: &Row<Half>,
    out: &mut Row<Half>,
) {
    gated_norm2_body(device, weight, o, z, out)
}
