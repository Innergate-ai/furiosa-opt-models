//! Qwen4 decode backs over a chunk of 16 rows (innergate): the same arithmetic as the 128-row
//! [`super::qwen4_prefill`] backs (`out_inject_rows`, `gdn_back_rows`, `moe_combine_routed`) over a
//! single chunk's worth of at-most-16 users, so a decode step's rows no longer copy 112 empty rows.
//! Only the number of rows changes: the inputs split over slices and packets, the order of sums and
//! the casts are those of the 128-row kernels, so the first 16 rows come out bit-equal.
//!
//! The 128-row backs split the rows into two 64-row clusters (`Chunk / 64`), each 64 a slice axis
//! (`Chunk % 64`) times a minor factor. Here 16 rows split into two 8-row clusters (`Chunk / 8`),
//! each 8 rows the `Chunk % 8` slice factor; the minor factor (streams, head groups, hidden
//! quarters) is padded up so the DM slice mapping is a whole 256. The reductions stay inside a
//! slice, in the 128-row kernels' order, so every value is the same sum in the same order.

use super::qwen4_front16::{
    half_op, half_vrf, project_panel_split, Chunk, Panel, RowDm, Rows, StreamRows,
};
use super::qwen4_hc::{Gates, Rank, Streams};
use super::qwen4_gdn::{Kh, OutputChunkT, Vc, Vg, Vr};
use super::qwen4_prefill::{Chunk as Chunk128, Dim, G8, G16, G64, H32};
use super::qwen4_project::{Dense, Half, Hidden, Row};
use furiosa_opt_std::prelude::*;
use std::io;

type Chip = m![1];

/// Whether a decode step's backs run over its 16 rows (default) or over a chunk of 128 (`QWEN4_BACK16=0`).
pub(crate) fn back16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BACK16").map_or(true, |v| v != "0"))
}

/// [`super::qwen4_prefill::rows_panel`] over 16 rows: a relayout through DM, no arithmetic.
pub(crate) fn rows_panel16<W: AxisName, H: AxisName>(
    device: &mut Device,
    rows: &Rows<W>,
) -> Panel<W, H> {
    let rows: RowDm<W> = rows.to_dm(&mut device.tdma);
    rows.to_hbm(&mut device.tdma)
}

// ---------------------------------------------------------------------------------------------
// inject_rows16: the 128-row back's line layout, one stream of one row per slice. The 128-row
// `qwen4_prefill::inject_rows` slices `[Chunk % 64, Streams]` (64 rows a cluster); here 8 rows a
// cluster, `[Chunk % 8, Streams]`, padded up to 256 slices.
// ---------------------------------------------------------------------------------------------

type ICl = m![Chunk / 8];
type ISl = m![Chunk % 8, Streams # 32];
type SLine16<D = bf16> = DmTensor<D, Chip, ICl, ISl, m![Hidden]>;

/// `h_s = bf16(h_s + bf16(y 2 g_s))` of every row, as [`super::qwen4_prefill::inject_rows_lines`]
/// (`qwen4_hc::inject_core`), over 16 rows: the first version, kept as the checks' reference, its
/// gates copied within HBM on the way to their slices.
pub fn inject_rows16_lines(device: &mut Device, h: &mut StreamRows, y: &Rows<Hidden>, gates: &Rows<Gates>) {
    let hs: SLine16 = {
        // SAFETY: the 64 lines are [Chunk, Streams] in order.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { h.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let ys: SLine16 = y.to_dm(&mut device.tdma);
    // SAFETY: 256 gates are 64 groups of 4 in order; the first group are the stream gates.
    let gv: HbmTensorView<'_, bf16, Chip, m![Chunk, G64, Streams]> =
        unsafe { gates.view().reshape() };
    // The stream gates straight into their lines.
    let gd: DmTensor<bf16, Chip, ICl, ISl, m![1 # 8]> = {
        gv.tile::<m![G64], 1, m![Chunk, G64 = 1 # 64, Streams]>(0)
            .to_dm(&mut device.tdma)
    };
    let g2: VrfTensor<f32, Chip, ICl, ISl, m![1 # 8]> = device
        .sub
        .begin(gd.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let t: SLine16 = device
        .main
        .begin(ys.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g2)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut sum: SLine16 = DmTensor::new();
    for half in 0..2 {
        let tv = half_vrf(device, &t, half);
        half_op(device, &hs, &tv, FpBinaryOp::AddF, &mut sum, half);
    }
    // SAFETY: as above.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { h.view_mut().reshape() };
    sum.view().to_hbm_view(&mut device.tdma, out);
}

type CDm1632<E> = DmTensor<f32, Chip, CCl16, CSl16, E>;
/// A row's four streams in [`CDm16`]'s slices: a slice holds a quarter of every stream.
type QLine16 = CDm16<m![Streams, Hidden % 512]>;

/// The streams in quarters, as [`super::qwen4_prefill::load_quarters`].
fn load_quarters16(device: &mut Device, h: &StreamRows) -> QLine16 {
    // SAFETY: the 64 lines are [Chunk, Streams] in order.
    let v: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> = unsafe { h.view().reshape() };
    v.to_dm(&mut device.tdma)
}

/// The gate rows whole, as every slice of a row needs all four stream gates here, as
/// [`super::qwen4_prefill::load_gate_rows`].
fn load_gate_rows16(device: &mut Device, gates: &Rows<Gates>) -> CDm16<m![G64, Streams]> {
    // SAFETY: 256 gates are 64 groups of 4 in order; the first group are the stream gates.
    let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G64, Streams]> = unsafe { gates.view().reshape() };
    v.to_dm(&mut device.tdma)
}

/// [`super::qwen4_prefill::inject_quarters`] over 16 rows: the same passes on the same values. A
/// stream's gate is a step in time instead of a slice's own, so the gates need no copy within HBM,
/// and `y` is used where it lies.
fn inject_quarters16(
    device: &mut Device,
    h: &mut StreamRows,
    hs: &QLine16,
    y: &CDm16,
    gates: &CDm16<m![G64, Streams]>,
) {
    type T8 = m![Streams, Hidden % 512 / 8];
    type T4 = m![Streams, Hidden % 512 / 4];
    // As FP32 first: a fetch takes one FP32 value a step, not one BF16.
    let g2: CDm1632<m![Streams]> = device
        .main
        .begin(gates.view().tile::<m![G64], 1, m![1 # 64, Streams]>(0))
        .fetch::<m![1], m![Streams]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Streams # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Streams]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![Streams # 8]>()
        .vector_final()
        .commit_trim::<m![Streams]>()
        .commit();
    let g2: VrfTensor<f32, Chip, CCl16, CSl16, m![Streams, 1 # 8]> = device
        .sub
        .begin(g2.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .collect::<m![Streams], m![1 # 8]>()
        .to_vrf();
    let t: QLine16 = device
        .main
        .begin(y.view())
        .fetch::<T8, m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<T8, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<T4, m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g2)
        .vector_widen_concat::<T8, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut sum: QLine16 = DmTensor::new();
    // Two streams a pass: the VRF holds half a slice's values.
    for half in 0..2 {
        type H8 = m![Streams % 2, Hidden % 512 / 8];
        type H4 = m![Streams % 2, Hidden % 512 / 4];
        type Half = m![Streams / 2 = 1 # 2, Streams % 2, Hidden % 512];
        let tv: VrfTensor<f32, Chip, CCl16, CSl16, m![Streams % 2, Hidden % 512]> = device
            .sub
            .begin(t.view().tile::<m![Streams / 2], 1, Half>(half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .to_vrf();
        device
            .main
            .begin(hs.view().tile::<m![Streams / 2], 1, Half>(half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<H4, m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &tv)
            .vector_widen_concat::<H8, m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(sum.view_mut().tile::<m![Streams / 2], 1, m![Streams / 2 = 1 #{!} 2, Streams % 2, Hidden % 512]>(half));
    }
    // SAFETY: as above.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> = unsafe { h.view_mut().reshape() };
    sum.view().to_hbm_view(&mut device.tdma, out);
}

/// [`super::qwen4_prefill::inject_rows`] over 16 rows: the streams, `y` and the gate rows loaded,
/// then [`inject_quarters16`], no copies within HBM.
pub fn inject_rows16(device: &mut Device, h: &mut StreamRows, y: &Rows<Hidden>, gates: &Rows<Gates>) {
    let hs = load_quarters16(device, h);
    let y: CDm16 = y.to_dm(&mut device.tdma);
    let gates = load_gate_rows16(device, gates);
    inject_quarters16(device, h, &hs, &y, &gates);
}

/// What a chunk's inject reads: the streams, the projected rows and the gate rows, as
/// [`super::qwen4_prefill::InjectIn`] over 16 rows.
type InjectIn16 = (QLine16, CDm16, CDm16<m![G64, Streams]>);

/// [`super::qwen4_prefill::load_inject`] over 16 rows: the projection's own panel loads straight
/// into the inject's quarters, the rows no longer stored to HBM and loaded again. The panel's
/// `W % H` pieces (64 bytes at H = 32) fit the `Hidden / 512` slice factor as they are; the
/// projection stores its panel once and the inject reads it where it lies.
fn load_inject16<H: AxisName>(
    device: &mut Device,
    h: &StreamRows,
    y: &Panel<Hidden, H>,
    gates: &Rows<Gates>,
) -> InjectIn16 {
    let y: CDm16 = y.to_dm(&mut device.tdma);
    (load_quarters16(device, h), y, load_gate_rows16(device, gates))
}

/// Check kernel: [`inject_rows16_lines`].
#[device(chip = 1)]
pub fn inject_rows16_kernel(
    device: &mut Device,
    h: &mut StreamRows,
    y: &Rows<Hidden>,
    gates: &Rows<Gates>,
) {
    inject_rows16_lines(device, h, y, gates)
}

// ---------------------------------------------------------------------------------------------
// gdn_back_rows16: the gated norm over 16 rows, then the out projection and the inject. The norm's
// layout is the 128-row `qwen4_prefill::gated_norm_rows_core`'s (a slice holds 8 heads of one row,
// the variance summed in the slice over Dim); the 8 rows a cluster pad the slice mapping to 256.
// ---------------------------------------------------------------------------------------------

type NCl16 = m![Chunk / 8];
type NSl16 = m![Chunk % 8, H32 / 8 # 32];
type NE = m![H32 % 8, Dim];
type NDm16<D = bf16> = DmTensor<D, Chip, NCl16, NSl16, NE>;

/// [`super::qwen4_prefill::gated_norm_rows`] over 16 rows: `bf16(sigmoid(z) bf16(bf16(o / rms(o)) w))`
/// per head of every row, the variance a slice's in-slice sum over `Dim` as
/// `qwen4_tail::gated_norm2_body`.
pub fn gated_norm_rows16(
    device: &mut Device,
    weight: &Row<Half>,
    o: &Rows<Half>,
    z: &Rows<Half>,
) -> Rows<Half> {
    // SAFETY: 4096 values are 32 heads of 128 in order.
    let x: NDm16 = {
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, H32, Dim]> = unsafe { o.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    gated_norm_rows16_core(device, weight, x, z)
}

/// [`gated_norm_rows16`] of the first 16 rows of the recurrence's slice-major output, as
/// [`super::qwen4_prefill::gated_norm_rows_t`].
pub fn gated_norm_rows16_t(device: &mut Device, weight: &Row<Half>, o: &OutputChunkT, z: &Rows<Half>) -> Rows<Half> {
    let x: NDm16 = {
        // SAFETY: H32 is (Kh, Vg), and Dim is (Vc, Vr); the view retains memory order.
        let v: HbmTensorView<'_, bf16, Chip, m![H32, Vc, Chunk128, Vr]> = unsafe { o.view().reshape() };
        let v = v.tile::<m![Chunk128], 16, m![H32, Vc, Chunk128 = 16 # 128, Vr]>(0);
        // SAFETY: the tile's 16 rows by another name.
        let v: HbmTensorView<'_, bf16, Chip, m![H32, Vc, Chunk # 128, Vr]> = unsafe { v.reshape() };
        let x: DmTensor<bf16, Chip, NCl16, NSl16, m![H32 % 8, Vc, Vr]> = v.to_dm(&mut device.tdma);
        // SAFETY: Vc, Vr are the 128 Dim values in order.
        unsafe { x.reshape() }
    };
    gated_norm_rows16_core(device, weight, x, z)
}

fn gated_norm_rows16_core(device: &mut Device, weight: &Row<Half>, x: NDm16, z: &Rows<Half>) -> Rows<Half> {
    type T = m![H32 % 8, Dim / 8];
    type P = m![Dim % 8];
    type Nw = m![H32 % 8, Dim / 4];
    type Hf = m![Dim % 4];
    const EPS: f32 = 1e-6;
    // SAFETY: as above.
    let zs: NDm16 = {
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, H32, Dim]> = unsafe { z.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    // SAFETY: as above; every row reads the same weights.
    let w: NDm16 = {
        let v: HbmTensorView<'_, bf16, Chip, m![H32, Dim]> = unsafe { weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let variance: DmTensor<f32, Chip, NCl16, NSl16, m![H32 % 8, 1 # 8]> = device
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
        .vector_intra_slice_reduce::<Dim, m![H32 % 8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(128.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, NCl16, NSl16, m![H32 % 8, 1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![H32 % 8], m![1 # 8]>()
        .collect::<m![H32 % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: NDm16 = device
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
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    drop(inverse);
    let scaled: NDm16 = {
        let wv: VrfTensor<f32, Chip, NCl16, NSl16, NE> = device
            .sub
            .begin(w.view())
            .fetch::<T, P>()
            .fetch_cast::<f32>()
            .collect::<T, P>()
            .to_vrf();
        device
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
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<P>()
            .commit()
    };
    let sv: VrfTensor<f32, Chip, NCl16, NSl16, NE> = device
        .sub
        .begin(scaled.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let gated: NDm16 = device
        .main
        .begin(zs.view())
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
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let out: HbmTensor<bf16, Chip, m![Chunk, H32, Dim]> = gated.to_hbm(&mut device.tdma);
    // SAFETY: as above.
    unsafe { out.reshape::<Chip, m![Chunk, Half]>() }
}

/// A mixer's chunk back from its gated core rows over 16 rows: the output projection (the
/// split-cluster [`project_panel_split`], the weight loaded once) and the inject.
#[device(chip = 1)]
pub fn out_inject_rows16(
    device: &mut Device,
    core: &Rows<Half>,
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let core: Panel<Half, Rank> = rows_panel16(device, core);
    let y = project_panel_split(device, out, &core);
    let input = load_inject16(device, h, &y, gates);
    inject_quarters16(device, h, &input.0, &input.1, &input.2);
}

/// A GDN layer's chunk back over 16 rows: the gated norm, `out_proj`, the inject into the streams,
/// as [`super::qwen4_prefill::gdn_back_rows`].
///
/// shortcut: the 128-row kernel projects with fom's `project` (a row Linear); here the projection
/// goes through the split-cluster `project_panel_split`, whose per-output sum order the
/// `contract_landed_split` const assert keeps equal to the 128-row front's. If the on-chip check
/// shows ulp differences against `gdn_back_rows`, this projection is where they come from.
#[device(chip = 1)]
pub fn gdn_back_rows16(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&Rows<Half>, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let core = gated_norm_rows16(device, weight, o, z);
    let core: Panel<Half, Rank> = rows_panel16(device, &core);
    let y = project_panel_split(device, out, &core);
    let input = load_inject16(device, h, &y, gates);
    inject_quarters16(device, h, &input.0, &input.1, &input.2);
}

/// [`gdn_back_rows16`] with the recurrence's slice-major output, as
/// [`super::qwen4_prefill::gdn_back_rows_t`]: what a decode step runs after `gdn_tokens4`.
#[device(chip = 1)]
pub fn gdn_back_rows16_t(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&OutputChunkT, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    gdn_back_rows16_t_body(device, weight, (o, z), out, gates, h)
}

/// The body of [`gdn_back_rows16_t`], verbatim, so [`super::qwen4_gdn_layer16`] runs it inside one
/// joined launch: the same statements in the same order.
pub(super) fn gdn_back_rows16_t_body(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&OutputChunkT, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let core = gated_norm_rows16_t(device, weight, o, z);
    let core: Panel<Half, Rank> = rows_panel16(device, &core);
    let y = project_panel_split(device, out, &core);
    let input = load_inject16(device, h, &y, gates);
    inject_quarters16(device, h, &input.0, &input.1, &input.2);
}

// ---------------------------------------------------------------------------------------------
// moe_combine_routed16: the routed sums plus the gated shared expert, injected into the streams.
// The combine layout is the 128-row `qwen4_prefill` one (a slice holds a quarter of one hidden
// row), 8 rows a cluster, the quarter axis padded up to 256 slices.
// ---------------------------------------------------------------------------------------------

type CCl16 = m![Chunk / 8];
type CSl16 = m![Chunk % 8, Hidden / 512 # 32];
type CDm16<E = m![Hidden % 512]> = DmTensor<bf16, Chip, CCl16, CSl16, E>;

/// `bf16(a op b)` of every value, `b` through the VRF, as [`super::qwen4_prefill::combine_op`].
fn combine_op16(device: &mut Device, a: &CDm16, b: &CDm16, op: FpBinaryOp) -> CDm16 {
    let bv: VrfTensor<f32, Chip, CCl16, CSl16, m![Hidden % 512]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(a.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, &bv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// The end of the MoE half's end over 16 rows: `acc` plus the gated shared expert, injected into
/// the streams, as [`super::qwen4_prefill::combine_tail_g`]: the same passes on the same values, no
/// copies within HBM.
fn combine_tail16(
    device: &mut Device,
    acc: CDm16,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    // The streams and the gate rows load before the first pass.
    let hs = load_quarters16(device, h);
    let gates = load_gate_rows16(device, gates);
    // The shared gate: bf16(sigmoid(logit)), the logit in lane 0 of each row's 16. The sgl rows
    // load whole into DM and tile there, no copy within HBM.
    let rows: CDm16<m![G16 / 8, G8]> = {
        // SAFETY: 256 lanes are 32 groups of 8 in order.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G16 / 8, G8]> =
            unsafe { sgl.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let ld = rows.view().tile::<m![G16 / 8], 1, m![1 # 32, G8]>(0);
    let sg: CDm16<m![G8]> = device
        .main
        .begin(ld)
        .fetch::<m![1], m![G8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![G8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G8 / 4], m![G8 % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![1], m![G8]>()
        .vector_final()
        .cast::<bf16, m![G8 # 16]>()
        .commit_trim::<m![G8]>()
        .commit();
    // SAFETY: lane 0 holds the gate; `[1 # 8]` reads it as the row's scalar.
    let sg: CDm16<m![1 # 8]> = unsafe { sg.reshape() };
    let sgv: VrfTensor<f32, Chip, CCl16, CSl16, m![1 # 8]> = device
        .sub
        .begin(sg.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let sh: CDm16 = shared.to_dm(&mut device.tdma);
    let s: CDm16 = device
        .main
        .begin(sh.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sgv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(sgv);
    let y = combine_op16(device, &acc, &s, FpBinaryOp::AddF);
    inject_quarters16(device, h, &hs, &y, &gates);
}

/// [`super::qwen4_prefill::moe_combine_routed`] over 16 rows: the routed sums `bank_rows16`
/// finished, plus the gated shared expert, injected into the streams.
#[device(chip = 1)]
pub fn moe_combine_routed16(
    device: &mut Device,
    routed: &Rows<Hidden>,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    moe_combine_routed16_body(device, routed, shared, sgl, gates, h)
}

/// The body of [`moe_combine_routed16`], verbatim, so [`super::qwen4_moe_layer16`] runs it inside
/// one joined launch: the same statements in the same order.
pub(super) fn moe_combine_routed16_body(
    device: &mut Device,
    routed: &Rows<Hidden>,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let acc: CDm16 = routed.to_dm(&mut device.tdma);
    combine_tail16(device, acc, shared, sgl, gates, h);
}

/// The three 16-row backs against the 128-row ones, on the first 16 rows of random inputs: the
/// streams `h` each kernel injects into (its input and output), whose first 16 rows must come out
/// bit-equal, and microseconds a launch over `n`. Each kernel gets its own copy of the rows and it
/// is uploaded again before every run, so the two runs of a kernel both start from the same `h`.
pub async fn back16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_front16::{first, Lines as Lines16};
    use super::qwen4_prefill::{self as p, Lines as Lines512};
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |count: usize, scale: f32| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = 2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0;
                bf16::from_f32(scale * v)
            })
            .collect()
    };
    macro_rules! up {
        ($t:ty, $e:ty, $count:expr, $scale:expr) => {{
            let t: $t = HostTensor::<bf16, $e>::from_vec(random($count, $scale))
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    macro_rules! up_vec {
        ($t:ty, $e:ty, $vec:expr) => {{
            let t: $t = HostTensor::<bf16, $e>::from_vec($vec)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    // The weights and the 128-row inputs; the 16-row kernels read their first 16 rows.
    let out_w = up!(Dense<Half, Hidden>, m![Hidden, Half], Hidden::SIZE * Half::SIZE, 0.03);
    let gnorm_w = up!(Row<Half>, m![Half], Half::SIZE, 0.05);
    let core = up!(p::Rows<Half>, m![Chunk128, Half], 128 * Half::SIZE, 1.0);
    let z = up!(p::Rows<Half>, m![Chunk128, Half], 128 * Half::SIZE, 1.0);
    let core_t = up!(OutputChunkT, m![Kh, Vg, Vc, Chunk128, Vr], 128 * Half::SIZE, 1.0);
    let gates = up!(p::Rows<Gates>, m![Chunk128, Gates], 128 * Gates::SIZE, 0.1);
    let routed = up!(p::Rows<Hidden>, m![Chunk128, Hidden], 128 * Hidden::SIZE, 1.0);
    let shared = up!(p::Rows<Hidden>, m![Chunk128, Hidden], 128 * Hidden::SIZE, 1.0);
    let sgl = up!(p::Rows<G16>, m![Chunk128, G16], 128 * G16::SIZE, 0.1);
    let core16: Rows<Half> = first(&core)?;
    let z16: Rows<Half> = first(&z)?;
    let gates16: Rows<Gates> = first(&gates)?;
    let routed16: Rows<Hidden> = first(&routed)?;
    let shared16: Rows<Hidden> = first(&shared)?;
    let sgl16: Rows<G16> = first(&sgl)?;
    // The streams both kernels inject into: `h_base` is 128 rows of them, `h_new` its first 16.
    let h_base: Vec<bf16> = random(512 * Hidden::SIZE, 1.0);
    let h_new_bytes = 64 * Hidden::SIZE;
    let mut report: Vec<(String, f64)> = Vec::new();
    macro_rules! differ_h {
        ($name:literal, $h_old:expr, $h_new:expr) => {{
            let mut a = $h_old
                .to_host::<m![Lines512, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let b = $h_new
                .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let kept = h_new_bytes;
            a.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    // Each kernel runs twice; every run starts from a freshly uploaded copy of the rows.
    for _ in 0..2 {
        let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
        let mut h_new = up_vec!(StreamRows, m![Lines16, Hidden], h_base[..h_new_bytes].to_vec());
        launch(
            p::out_inject_rows,
            (&mut *device, &core, &out_w, &gates, &mut h_old),
        )
        .await
        .map_err(other)?;
        launch(
            out_inject_rows16,
            (&mut *device, &core16, &out_w, &gates16, &mut h_new),
        )
        .await
        .map_err(other)?;
        differ_h!("out_inject h", &h_old, &h_new);
        let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
        let mut h_new = up_vec!(StreamRows, m![Lines16, Hidden], h_base[..h_new_bytes].to_vec());
        launch(
            p::gdn_back_rows,
            (&mut *device, &gnorm_w, (&core, &z), &out_w, &gates, &mut h_old),
        )
        .await
        .map_err(other)?;
        launch(
            gdn_back_rows16,
            (&mut *device, &gnorm_w, (&core16, &z16), &out_w, &gates16, &mut h_new),
        )
        .await
        .map_err(other)?;
        differ_h!("gdn_back h", &h_old, &h_new);
        let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
        let mut h_new = up_vec!(StreamRows, m![Lines16, Hidden], h_base[..h_new_bytes].to_vec());
        launch(p::gdn_back_rows_t, (&mut *device, &gnorm_w, (&core_t, &z), &out_w, &gates, &mut h_old))
            .await
            .map_err(other)?;
        launch(gdn_back_rows16_t, (&mut *device, &gnorm_w, (&core_t, &z16), &out_w, &gates16, &mut h_new))
            .await
            .map_err(other)?;
        differ_h!("gdn_back_t h", &h_old, &h_new);
        let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
        let mut h_new = up_vec!(StreamRows, m![Lines16, Hidden], h_base[..h_new_bytes].to_vec());
        launch(
            p::moe_combine_routed,
            (&mut *device, &routed, &shared, &sgl, &gates, &mut h_old),
        )
        .await
        .map_err(other)?;
        launch(
            moe_combine_routed16,
            (&mut *device, &routed16, &shared16, &sgl16, &gates16, &mut h_new),
        )
        .await
        .map_err(other)?;
        differ_h!("moe_combine h", &h_old, &h_new);
    }
    macro_rules! time {
        ($name:literal, $run:expr) => {{
            let t = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending($run.submit()));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
    let mut h_new = up_vec!(StreamRows, m![Lines16, Hidden], h_base[..h_new_bytes].to_vec());
    time!(
        "out_inject 128 us",
        launch(p::out_inject_rows, (&mut *device, &core, &out_w, &gates, &mut h_old))
    );
    time!(
        "out_inject 16 us",
        launch(out_inject_rows16, (&mut *device, &core16, &out_w, &gates16, &mut h_new))
    );
    time!(
        "gdn_back 128 us",
        launch(p::gdn_back_rows, (&mut *device, &gnorm_w, (&core, &z), &out_w, &gates, &mut h_old))
    );
    time!(
        "gdn_back 16 us",
        launch(gdn_back_rows16, (&mut *device, &gnorm_w, (&core16, &z16), &out_w, &gates16, &mut h_new))
    );
    time!(
        "gdn_back_t 128 us",
        launch(p::gdn_back_rows_t, (&mut *device, &gnorm_w, (&core_t, &z), &out_w, &gates, &mut h_old))
    );
    time!(
        "gdn_back_t 16 us",
        launch(gdn_back_rows16_t, (&mut *device, &gnorm_w, (&core_t, &z16), &out_w, &gates16, &mut h_new))
    );
    time!(
        "moe_combine 128 us",
        launch(p::moe_combine_routed, (&mut *device, &routed, &shared, &sgl, &gates, &mut h_old))
    );
    time!(
        "moe_combine 16 us",
        launch(moe_combine_routed16, (&mut *device, &routed16, &shared16, &sgl16, &gates16, &mut h_new))
    );
    Ok(report)
}