//! The four-chunk prefill fronts pipelined (innergate, 2026-12-26): the same arithmetic as
//! [`super::qwen4_front_dm`]'s fronts, the statements in another order so that one block's transfers
//! run while the next block's passes run. A chip trace of `moe_router_rows_dm_x4` showed transfers
//! 200 us, passes 142 us, both together only 21 us: the chip runs one transfer queue and one pass
//! queue side by side, but a block-by-block order makes each queue wait for the other.
//!
//! Every value is computed by the same operations in the same order as the dm fronts; only the
//! statement order changes. `front_low_dm` splits into `L` (the input load), `N` (the norm's
//! passes), `T` (the normed rows to HBM and back into the projections' layout) and `C` (the two
//! projections and their activations); `front_mixed_dm` splits into `P` (the switch that lands
//! `low`, the up projection), `Q` (the mix's passes up to `product`), `R` (the mean, the store of
//! `x`, the rows into `once`) and `S` (the switch that lands the result). The offsets serve all
//! four blocks, so they load once before the first block.
//!
//! The first half's order is `L0 N0 L1 T0 N1 C0 L2 T1 N2 C1 L3 T2 N3 C2 T3 C3`: `L(i+1)` before
//! `T(i)` puts the next block's rows in DM while the pass engine works, and `T(i)` between `N(i+1)`
//! and `C(i)` runs the transfer queue beside the passes. The second half starts `P(i+1)`'s passes
//! right after the statement that issues `R(i)`'s transfer, before `S(i)`.

use super::qwen4_dense8::{Dense8, Dense8Scales};
use super::qwen4_front_dm::{store_ab, LowOnce, WLine};
use super::qwen4_hc::{Gates, Rank, Streams};
use super::qwen4_prefill::{
    contract_landed_dm, contract_landed_into, contract_landed_kept, dense8_slab, half_op, half_vrf, lines_of,
    load_up_turned, narrow_pair_slab, panel_first, panel_second, project_routes_landed, routes_slab,
    store_panel_rows, AbPanel, Chip, Chunk, FCl, FInRows, FR, FResult, FWeight, FS, FrontKeptOutputs, GateRows16,
    G16, KeyValue, LCl, Line, LSl, Panel, RowDm, Routes, Rows, StreamRows,
};
use super::qwen4_project::{Dense, Experts, Half, Hidden, IndexPadded, Narrow, Wide};
use furiosa_opt_std::prelude::*;

/// `QWEN4_FRONT_LAP=0`: the fronts of [`super::qwen4_front_dm`]. Read once.
pub(crate) fn front_lap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FRONT_LAP").map_or(true, |v| v != "0"))
}

/// `QWEN4_REST_LAP=0`: the four-chunk attention front, shared expert and recurrence output without the overlap.
/// Read once.
pub(crate) fn rest_lap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_REST_LAP").map_or(true, |v| v != "0"))
}

/// An activation of a projection's rounded result where it lies, rounded again, as
/// [`super::qwen4_front_dm`]'s `activate` does (the same chain, under a new name).
macro_rules! activate_lap {
    ($device:expr, $kept:expr, $i:ty, $o:ty, |$x:ident| $f:expr) => {{
        let kept: FResult<$i, $o> = $kept;
        let $x = $device
            .main
            .begin(kept.view())
            .fetch::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 4], m![$o % 4]>();
        let out: FResult<$i, $o> = $f
            .vector_widen_concat::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .vector_final()
            .cast::<bf16, m![$o % 8 # 16]>()
            .commit_trim::<m![$o % 8]>()
            .commit();
        out
    }};
}

/// `L(i)`: the input load, the first statement of `hc_norm_rows_dm`.
fn lap_input_dm(device: &mut Device, input: &StreamRows) -> Line {
    input.to_dm(&mut device.tdma)
}

/// `N(i)`: the passes of `hc_norm_rows_dm` over the loaded rows `x` and the offsets `off` (the
/// same for all four blocks, loaded once), ending in the normed line `n = u + bf16(u w)`,
/// `u = bf16(x / rms(x))` per stream.
fn lap_norm_dm(device: &mut Device, x: &Line, off: &Line) -> Line {
    const EPS: f32 = 1e-6;
    let variance: DmTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: Line = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut scaled: Line = DmTensor::new();
    let mut sum: Line = DmTensor::new();
    for h in 0..2 {
        let o = half_vrf(device, off, h);
        half_op(device, &unit, &o, FpBinaryOp::MulF(FpMulAlu::Mul0), &mut scaled, h);
    }
    for h in 0..2 {
        let sv = half_vrf(device, &scaled, h);
        half_op(device, &unit, &sv, FpBinaryOp::AddF, &mut sum, h);
    }
    sum
}

/// `T(i)`: the normed rows to HBM and back into the projections' input layout (two transfers).
fn lap_land_dm(device: &mut Device, normed: &WLine) -> FInRows<Wide, Rank> {
    // The copies to the slices that share the inputs cost 15,642 cycles from HBM and 26,200 from DM.
    let stored: HbmTensor<bf16, Chip, m![Chunk, Wide]> = normed.to_hbm(&mut device.tdma);
    stored.to_dm(&mut device.tdma)
}

/// `C(i)`: the down projection's Silu and the inject gates' sigmoid over the landed rows.
fn lap_low_dm(
    device: &mut Device,
    (down, inject): (&FWeight<Wide, Rank>, &FWeight<Wide, Gates>),
    landed: FInRows<Wide, Rank>,
    gates: &mut Rows<Gates>,
) -> LowOnce {
    let low = contract_landed_dm(device, down, &landed);
    let low = activate_lap!(device, low, Wide, Rank, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode10, Stash));
    let low: LowOnce = low.to_dm(&mut device.tdma);
    // SAFETY: equal output widths give the second projection the same physical input layout.
    let landed: FInRows<Wide, Gates> = unsafe { landed.reshape() };
    let injected = contract_landed_dm(device, inject, &landed);
    let g = activate_lap!(device, injected, Wide, Gates, |x| x.vector_fp_unary(FpUnaryOp::Sigmoid));
    let g: RowDm<Gates> = g.to_dm(&mut device.tdma);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    low
}

/// The mix's product rows in DM, as [`super::qwen4_front_dm::mix_tail_dm`] leaves them.
pub(crate) type ProdOnce = DmTensor<bf16, Chip, FCl, m![Chunk % 64 # 256], m![Streams, Hidden]>;

/// The mean rows into their `once` relabel target, as [`super::qwen4_front_dm::front_mixed_dm`]'s.
pub(crate) type MeanOnce =
    DmTensor<bf16, Chip, FCl, m![Chunk % 64 / 2, Hidden / 256], m![Chunk % 2, Hidden % 256]>;

/// `P(i)`: the switch pass that lands `low`, the up projection, and the result to DM.
fn lap_mix_p_dm(device: &mut Device, up: &FWeight<Rank, Wide>, low: &LowOnce) -> WLine {
    // As `land_low`: the switch's copies.
    let landed: FInRows<Rank, Wide> = device
        .main
        .begin(low.view())
        .fetch::<m![Chunk % 2, Rank % 32 / 16], m![Rank % 16]>()
        .switch::<FS<Rank, Wide>, m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2]>(
            SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2], m![Rank % 16]>()
        .commit_trim::<m![Rank % 16]>()
        .commit();
    let kept = contract_landed_dm(device, up, &landed);
    kept.to_dm(&mut device.tdma)
}

/// `Q(i)`: the passes of [`super::qwen4_front_dm::mix_tail_dm`] up to `product`, then the product
/// to DM.
fn lap_mix_q_dm(device: &mut Device, w: &WLine, n: WLine) -> ProdOnce {
    let s: WLine = device
        .main
        .begin(w.view())
        .fetch::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Wide % 2048 / 4], m![Wide % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .vector_final()
        .cast::<bf16, m![Wide % 8 # 16]>()
        .commit_trim::<m![Wide % 8]>()
        .commit();
    // SAFETY: as in `front_low_dm`.
    let (s, n): (Line, Line) = unsafe { (s.reshape(), n.reshape()) };
    let mut product: Line = DmTensor::new();
    for h in 0..2 {
        let nv = half_vrf(device, &n, h);
        half_op(device, &s, &nv, FpBinaryOp::MulF(FpMulAlu::Mul0), &mut product, h);
    }
    // SAFETY: 512 lines are 128 rows of 4 streams in order.
    let product: DmTensor<bf16, Chip, FCl, m![Chunk % 64, Streams], m![Hidden]> =
        unsafe { product.reshape() };
    product.to_dm(&mut device.tdma)
}

/// `R(i)`: the mean pass, the store of `x` when given, and the rows into `once`.
fn lap_mix_r_dm(device: &mut Device, product: ProdOnce, x: Option<&mut Rows<Hidden>>) -> MeanOnce {
    let mean: DmTensor<bf16, Chip, FCl, m![Chunk % 64 # 256], m![Hidden]> = device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25_f32)
        .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    if let Some(x) = x {
        mean.view().to_hbm_view(&mut device.tdma, x.view_mut());
    }
    // As `land_hidden`: one write of each value, and the switch's copies.
    mean.to_dm(&mut device.tdma)
}

/// `S(i)`: the switch pass that lands the result, as [`super::qwen4_front_dm::front_mixed_dm`]'s.
fn lap_mix_s_dm<O: AxisName>(device: &mut Device, once: &MeanOnce) -> FInRows<Hidden, O> {
    let landed: FInRows<Hidden, Routes> = device
        .main
        .begin(once.view())
        .fetch::<m![Chunk % 2, Hidden % 256 / 16], m![Hidden % 16]>()
        .switch::<FS<Hidden, Routes>, m![Chunk % 2, Hidden % 256 / 16, Chunk % 64 / 2]>(
            SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![Chunk % 2, Hidden % 256 / 16, Chunk % 64 / 2], m![Hidden % 16]>()
        .commit_trim::<m![Hidden % 16]>()
        .commit();
    // SAFETY: 8 input blocks give every projection 32 output groups of slices, each holding all rows.
    unsafe { landed.reshape() }
}

/// The first half of both kernels: the mixer's weights, the offsets, and the four blocks in the
/// pipelined order `L0 N0 L1 T0 N1 C0 L2 T1 N2 C1 L3 T2 N3 C2 T3 C3`, written out by hand.
/// Returns the four normed row streams, the four `low` rows and the up weight.
#[allow(clippy::too_many_arguments)]
fn lap_front_low_dm(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    gates: (
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
    ),
) -> (
    WLine,
    WLine,
    WLine,
    WLine,
    LowOnce,
    LowOnce,
    LowOnce,
    LowOnce,
    FWeight<Rank, Wide>,
) {
    let (down, up, inject) = mixer;
    let down: FWeight<Wide, Rank> = down.to_dm(&mut device.tdma);
    let inject: FWeight<Wide, Gates> = inject.to_dm(&mut device.tdma);
    let up = load_up_turned(device, up);
    // The offsets serve all four blocks: one load before the first.
    let off = lines_of(device, offsets);
    let x0 = lap_input_dm(device, inputs.0);
    let n0 = lap_norm_dm(device, &x0, &off);
    let x1 = lap_input_dm(device, inputs.1);
    // SAFETY: 512 lines of 2048 are 128 rows of 8192 in order, 256 of them a cluster.
    let w0: WLine = unsafe { n0.reshape() };
    let t0 = lap_land_dm(device, &w0);
    let n1 = lap_norm_dm(device, &x1, &off);
    let low0 = lap_low_dm(device, (&down, &inject), t0, gates.0);
    let x2 = lap_input_dm(device, inputs.2);
    // SAFETY: as above.
    let w1: WLine = unsafe { n1.reshape() };
    let t1 = lap_land_dm(device, &w1);
    let n2 = lap_norm_dm(device, &x2, &off);
    let low1 = lap_low_dm(device, (&down, &inject), t1, gates.1);
    let x3 = lap_input_dm(device, inputs.3);
    // SAFETY: as above.
    let w2: WLine = unsafe { n2.reshape() };
    let t2 = lap_land_dm(device, &w2);
    let n3 = lap_norm_dm(device, &x3, &off);
    let low2 = lap_low_dm(device, (&down, &inject), t2, gates.2);
    // SAFETY: as above.
    let w3: WLine = unsafe { n3.reshape() };
    let t3 = lap_land_dm(device, &w3);
    let low3 = lap_low_dm(device, (&down, &inject), t3, gates.3);
    (w0, w1, w2, w3, low0, low1, low2, low3, up)
}

/// [`super::qwen4_front_dm::moe_router_rows_dm_x4`] with the statements reordered so that one
/// block's transfers run beside the next block's passes. Same arithmetic, same order per value.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_rows_lap_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    x: (
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
    ),
    gates: (
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
    ),
    logits: (
        &mut Rows<Experts>,
        &mut Rows<Experts>,
        &mut Rows<Experts>,
        &mut Rows<Experts>,
    ),
    sgl: (&mut Rows<G16>, &mut Rows<G16>, &mut Rows<G16>, &mut Rows<G16>),
) {
    let (w0, w1, w2, w3, low0, low1, low2, low3, up) =
        lap_front_low_dm(device, offsets, mixer, inputs, gates);
    // The second half, order B: `P(i+1)`'s passes right after `R(i)`'s transfers, before `S(i)`.
    let p0 = lap_mix_p_dm(device, &up, &low0);
    let q0 = lap_mix_q_dm(device, &p0, w0);
    let r0 = lap_mix_r_dm(device, q0, Some(x.0));
    let p1 = lap_mix_p_dm(device, &up, &low1);
    let s0 = lap_mix_s_dm(device, &r0);
    let q1 = lap_mix_q_dm(device, &p1, w1);
    let r1 = lap_mix_r_dm(device, q1, Some(x.1));
    let p2 = lap_mix_p_dm(device, &up, &low2);
    let s1 = lap_mix_s_dm(device, &r1);
    let q2 = lap_mix_q_dm(device, &p2, w2);
    let r2 = lap_mix_r_dm(device, q2, Some(x.2));
    let p3 = lap_mix_p_dm(device, &up, &low3);
    let s2 = lap_mix_s_dm(device, &r2);
    let q3 = lap_mix_q_dm(device, &p3, w3);
    let r3 = lap_mix_r_dm(device, q3, Some(x.3));
    let s3 = lap_mix_s_dm(device, &r3);
    let slab = routes_slab(device, (router, gate16));
    project_routes_landed(device, &slab, &s0, (logits.0, sgl.0));
    project_routes_landed(device, &slab, &s1, (logits.1, sgl.1));
    project_routes_landed(device, &slab, &s2, (logits.2, sgl.2));
    project_routes_landed(device, &slab, &s3, (logits.3, sgl.3));
}

/// [`super::qwen4_front_dm::gdn_front_rows_dm_x4`] with the statements reordered as the router's.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_lap_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv_c, wqkv_s, wz, wab): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    gates: (&mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>),
    qkv: (&mut Rows<Wide>, &mut Rows<Wide>, &mut Rows<Wide>, &mut Rows<Wide>),
    z: (&mut Rows<Half>, &mut Rows<Half>, &mut Rows<Half>, &mut Rows<Half>),
    ab: (&mut AbPanel, &mut AbPanel, &mut AbPanel, &mut AbPanel),
) {
    let (w0, w1, w2, w3, low0, low1, low2, low3, up) =
        lap_front_low_dm(device, offsets, mixer, inputs, gates);
    // The second half, order B: `P(i+1)`'s passes right after `R(i)`'s transfers, before `S(i)`;
    // with no `x` store, `R(i)` is the mean pass and the rows into `once`.
    let p0 = lap_mix_p_dm(device, &up, &low0);
    let q0 = lap_mix_q_dm(device, &p0, w0);
    let r0 = lap_mix_r_dm(device, q0, None);
    let p1 = lap_mix_p_dm(device, &up, &low1);
    let s0 = lap_mix_s_dm(device, &r0);
    let q1 = lap_mix_q_dm(device, &p1, w1);
    let r1 = lap_mix_r_dm(device, q1, None);
    let p2 = lap_mix_p_dm(device, &up, &low2);
    let s1 = lap_mix_s_dm(device, &r1);
    let q2 = lap_mix_q_dm(device, &p2, w2);
    let r2 = lap_mix_r_dm(device, q2, None);
    let p3 = lap_mix_p_dm(device, &up, &low3);
    let s2 = lap_mix_s_dm(device, &r2);
    let q3 = lap_mix_q_dm(device, &p3, w3);
    let r3 = lap_mix_r_dm(device, q3, None);
    let s3 = lap_mix_s_dm(device, &r3);
    let slab = dense8_slab(device, wqkv_c, wqkv_s);
    let mut wz_dm: FWeight<Hidden, Half> = DmTensor::new();
    contract_landed_kept(device, &slab, &s0, qkv.0, |device| {
        wz.view().to_dm_view(&mut device.tdma, wz_dm.view_mut());
    });
    contract_landed_into(device, &slab, &s1, qkv.1);
    contract_landed_into(device, &slab, &s2, qkv.2);
    contract_landed_into(device, &slab, &s3, qkv.3);
    // SAFETY: the three projections tile their inputs alike, so the landed rows have one physical layout.
    let s0: FInRows<Hidden, Half> = unsafe { s0.reshape() };
    let s1: FInRows<Hidden, Half> = unsafe { s1.reshape() };
    let s2: FInRows<Hidden, Half> = unsafe { s2.reshape() };
    let s3: FInRows<Hidden, Half> = unsafe { s3.reshape() };
    let wab: FWeight<Hidden, Experts> = wab.to_dm(&mut device.tdma);
    contract_landed_into(device, &wz_dm, &s0, z.0);
    contract_landed_into(device, &wz_dm, &s1, z.1);
    contract_landed_into(device, &wz_dm, &s2, z.2);
    contract_landed_into(device, &wz_dm, &s3, z.3);
    // SAFETY: as above.
    let s0: FInRows<Hidden, Experts> = unsafe { s0.reshape() };
    let s1: FInRows<Hidden, Experts> = unsafe { s1.reshape() };
    let s2: FInRows<Hidden, Experts> = unsafe { s2.reshape() };
    let s3: FInRows<Hidden, Experts> = unsafe { s3.reshape() };
    store_ab(device, &wab, &s0, ab.0);
    store_ab(device, &wab, &s1, ab.1);
    store_ab(device, &wab, &s2, ab.2);
    store_ab(device, &wab, &s3, ab.3);
}

/// [`super::qwen4_prefill::attn_front_rows8_sw_x4`] with the statements reordered as [`gdn_front_rows_lap_x4`]:
/// the same arithmetic, the same order per value; only the statement order changes. The kv and the
/// index weights load under the earlier q contractions, as [`gdn_front_rows_lap_x4`] loads `wz`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows8_lap_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    gates: (&mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>),
    q: (
        &mut Rows<Wide>,
        &mut Rows<Wide>,
        &mut Rows<Wide>,
        &mut Rows<Wide>,
    ),
    k: (
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
    ),
    v: (
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
    ),
    index: (
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
    ),
) {
    let (w0, w1, w2, w3, low0, low1, low2, low3, up) =
        lap_front_low_dm(device, offsets, mixer, inputs, gates);
    // The second half, order B: `P(i+1)`'s passes right after `R(i)`'s transfers, before `S(i)`;
    // with no `x` store, `R(i)` is the mean pass and the rows into `once`.
    let mp0 = lap_mix_p_dm(device, &up, &low0);
    let mq0 = lap_mix_q_dm(device, &mp0, w0);
    let mr0 = lap_mix_r_dm(device, mq0, None);
    let mp1 = lap_mix_p_dm(device, &up, &low1);
    let ms0 = lap_mix_s_dm::<Wide>(device, &mr0);
    let mq1 = lap_mix_q_dm(device, &mp1, w1);
    let mr1 = lap_mix_r_dm(device, mq1, None);
    let mp2 = lap_mix_p_dm(device, &up, &low2);
    let ms1 = lap_mix_s_dm::<Wide>(device, &mr1);
    let mq2 = lap_mix_q_dm(device, &mp2, w2);
    let mr2 = lap_mix_r_dm(device, mq2, None);
    let mp3 = lap_mix_p_dm(device, &up, &low3);
    let ms2 = lap_mix_s_dm::<Wide>(device, &mr2);
    let mq3 = lap_mix_q_dm(device, &mp3, w3);
    let mr3 = lap_mix_r_dm(device, mq3, None);
    let ms3 = lap_mix_s_dm::<Wide>(device, &mr3);
    let slab = dense8_slab(device, wq_c, wq_s);
    // The kv and the index weights load under the earlier q contractions, one each, as `gdn_front_rows_lap_x4`
    // loads `wz` under its first.
    let mut kv_dm: FWeight<Hidden, KeyValue> = DmTensor::new();
    contract_landed_kept(device, &slab, &ms0, q.0, |device| {
        kv_dm = narrow_pair_slab(device, (wk, wv));
    });
    let mut widx_dm: FWeight<Hidden, IndexPadded> = DmTensor::new();
    contract_landed_kept(device, &slab, &ms1, q.1, |device| {
        widx_dm = windex.to_dm(&mut device.tdma);
    });
    contract_landed_into(device, &slab, &ms2, q.2);
    contract_landed_into(device, &slab, &ms3, q.3);
    // SAFETY: the three projections tile their inputs alike, so the landed rows have one physical layout.
    let ms0: FInRows<Hidden, KeyValue> = unsafe { ms0.reshape() };
    let ms1: FInRows<Hidden, KeyValue> = unsafe { ms1.reshape() };
    let ms2: FInRows<Hidden, KeyValue> = unsafe { ms2.reshape() };
    let ms3: FInRows<Hidden, KeyValue> = unsafe { ms3.reshape() };
    let mut kv0: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_dm, &ms0, &mut kv0);
    store_panel_rows(device, &panel_first(&kv0), k.0.view_mut());
    store_panel_rows(device, &panel_second(&kv0), v.0.view_mut());
    let mut kv1: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_dm, &ms1, &mut kv1);
    store_panel_rows(device, &panel_first(&kv1), k.1.view_mut());
    store_panel_rows(device, &panel_second(&kv1), v.1.view_mut());
    let mut kv2: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_dm, &ms2, &mut kv2);
    store_panel_rows(device, &panel_first(&kv2), k.2.view_mut());
    store_panel_rows(device, &panel_second(&kv2), v.2.view_mut());
    let mut kv3: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_dm, &ms3, &mut kv3);
    store_panel_rows(device, &panel_first(&kv3), k.3.view_mut());
    store_panel_rows(device, &panel_second(&kv3), v.3.view_mut());
    // SAFETY: as above.
    let ms0: FInRows<Hidden, IndexPadded> = unsafe { ms0.reshape() };
    let ms1: FInRows<Hidden, IndexPadded> = unsafe { ms1.reshape() };
    let ms2: FInRows<Hidden, IndexPadded> = unsafe { ms2.reshape() };
    let ms3: FInRows<Hidden, IndexPadded> = unsafe { ms3.reshape() };
    let mut idx0: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &widx_dm, &ms0, &mut idx0);
    store_panel_rows(device, &idx0, index.0.view_mut());
    let mut idx1: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &widx_dm, &ms1, &mut idx1);
    store_panel_rows(device, &idx1, index.1.view_mut());
    let mut idx2: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &widx_dm, &ms2, &mut idx2);
    store_panel_rows(device, &idx2, index.2.view_mut());
    let mut idx3: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &widx_dm, &ms3, &mut idx3);
    store_panel_rows(device, &idx3, index.3.view_mut());
}