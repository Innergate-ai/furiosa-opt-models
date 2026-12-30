//! Fused Qwen4 kernels (innergate): several of the engine's ops in one launch, so no launch gap
//! (~12.7 us each) separates them and each op's loads can issue behind the previous op's work.
//!
//! - `moe_half`: the MLP half of a layer, from the residual streams back into them: the hyper-
//!   connection norm, read and inject gates, the router projection and top-8, the shared expert,
//!   both expert banks and the inject. Nine launches before; the same bodies, so the same bits.
//! - `gdn_front` / `attn_front`: the mixer half's read and its input projections (six launches).
//! - `gdn_back` / `attn_back`: the gated norm or output gate, the output projection, the inject
//!   (three launches).
//! - The 4096-wide projections (`in_proj_z`, `out_proj`, `o_proj`) use `qwen4_gemv`'s 512-slice
//!   layout, not fom's `dense` (which `QWEN4_UNFUSED` keeps).

use super::qwen4_hc::{self, Gates, Norm, Rank, Streamed};
use super::qwen4_project::{Dense, Experts, Half, Hidden, Narrow, Row, Wide};
use super::qwen4_route::{self, Logits, PickWeights, Picked, Router, SharedGate};
use super::qwen4_tail::{HeadRows, Norm as TailNorm, QHeadRows, QRows};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

/// A layer's MLP half on the residual streams `h`, in place.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_half(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router_weight: &Dense<Hidden, Experts>,
    router: &Router,
    gate_row: &Row<Hidden>,
    gate: &Dense<Hidden, Narrow>,
    up_proj: &Dense<Hidden, Narrow>,
    down_proj: &Dense<Narrow, Hidden>,
    bank: &HbmBuffer,
    h: &mut Streamed,
) {
    moe_half_body::<false, false>(
        device,
        norm,
        offset,
        down,
        up,
        inject,
        router_weight,
        router,
        gate_row,
        gate,
        up_proj,
        down_proj,
        bank,
        h,
    )
}

/// `moe_half` with the bank kernels' small copies batched (`qwen4_bank::four_batched`).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_half_batched(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router_weight: &Dense<Hidden, Experts>,
    router: &Router,
    gate_row: &Row<Hidden>,
    gate: &Dense<Hidden, Narrow>,
    up_proj: &Dense<Hidden, Narrow>,
    down_proj: &Dense<Narrow, Hidden>,
    bank: &HbmBuffer,
    h: &mut Streamed,
) {
    moe_half_body::<true, false>(
        device,
        norm,
        offset,
        down,
        up,
        inject,
        router_weight,
        router,
        gate_row,
        gate,
        up_proj,
        down_proj,
        bank,
        h,
    )
}

/// `moe_half_batched` with fom's shared expert and `hc_gates` (QWEN4_EXACT_MOE, a bisection aid).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_half_exact(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router_weight: &Dense<Hidden, Experts>,
    router: &Router,
    gate_row: &Row<Hidden>,
    gate: &Dense<Hidden, Narrow>,
    up_proj: &Dense<Hidden, Narrow>,
    down_proj: &Dense<Narrow, Hidden>,
    bank: &HbmBuffer,
    h: &mut Streamed,
) {
    moe_half_body::<true, true>(
        device,
        norm,
        offset,
        down,
        up,
        inject,
        router_weight,
        router,
        gate_row,
        gate,
        up_proj,
        down_proj,
        bank,
        h,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_half_body<const BATCHED: bool, const EXACT: bool>(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router_weight: &Dense<Hidden, Experts>,
    router: &Router,
    gate_row: &Row<Hidden>,
    gate: &Dense<Hidden, Narrow>,
    up_proj: &Dense<Hidden, Narrow>,
    down_proj: &Dense<Narrow, Hidden>,
    bank: &HbmBuffer,
    h: &mut Streamed,
) {
    let normed = qwen4_hc::hc_norm_body(device, norm, offset, &*h);
    let x = super::qwen4_mix::mix_body(device, down, up, &normed);
    let mut gates: Row<Gates> = HbmTensor::new();
    gates_of::<EXACT>(device, inject, &normed, &mut gates);
    let logits: Row<Experts> = Affine::new(router_weight, ()).forward(device, &x);
    // SAFETY: one row of the experts' logits either way.
    let logits: Logits = unsafe { logits.reshape() };
    let mut picked: Picked = HbmTensor::new();
    let mut weights: PickWeights = HbmTensor::new();
    let mut shared_gate: SharedGate = HbmTensor::new();
    qwen4_route::route_body(
        device,
        router,
        &logits,
        gate_row,
        &x,
        &mut picked,
        &mut weights,
        &mut shared_gate,
    );
    let mut shared: Row<Hidden> = HbmTensor::new();
    if EXACT {
        super::qwen4_project::shared_expert_body(device, gate, up_proj, down_proj, &x, &mut shared);
    } else {
        let y = super::qwen4_bank::shared_body(device, gate, up_proj, down_proj, &x);
        y.view().to_hbm_view(&mut device.tdma, shared.view_mut());
    }
    let mut partial: Row<Hidden> = HbmTensor::new();
    super::qwen4_bank::bank_first_body::<BATCHED>(
        device,
        bank,
        &picked,
        &weights,
        &x,
        &mut partial,
    );
    let mut y: Row<Hidden> = HbmTensor::new();
    super::qwen4_bank::bank_rest_body::<BATCHED>(
        device,
        bank,
        &picked,
        &weights,
        &x,
        &partial,
        &shared,
        &shared_gate,
        &mut y,
    );
    super::qwen4_tail::inject_body(device, h, &y, &gates);
}

/// The inject gates: fom's `hc_gates` if `EXACT`, else `gates4_body`.
fn gates_of<const EXACT: bool>(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
    gates: &mut Row<Gates>,
) {
    if EXACT {
        let g = qwen4_hc::hc_gates_body(device, inject, normed);
        g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    } else {
        qwen4_hc::gates4_body(device, inject, normed, gates);
    }
}

/// The hyper-connection read of a layer's mixer half: `x` and the inject gates of `h`.
#[allow(clippy::too_many_arguments)]
fn read<const EXACT: bool>(
    device: &mut Device,
    (norm, offset): (&Norm, &Row<Wide>),
    (down, up, inject): (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    h: &Streamed,
    x: &mut Row<Hidden>,
    gates: &mut Row<Gates>,
) {
    let normed = if EXACT {
        qwen4_hc::hc_norm_body(device, norm, offset, h)
    } else {
        qwen4_hc::hc_norm2_body(device, offset, h)
    };
    let row = super::qwen4_mix::mix_body(device, down, up, &normed);
    row.view().to_hbm_view(&mut device.tdma, x.view_mut());
    gates_of::<EXACT>(device, inject, &normed, gates);
}

/// A GDN layer's front: the mixer read of `h` into `x` and `gates`, then `qkv`, `z`, `ab` of `x`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (qkv, z, ab): (&mut Row<Wide>, &mut Row<Half>, &mut Row<Experts>),
) {
    gdn_front_body::<false>(
        device,
        norm,
        mixer,
        (wqkv, wz, wab),
        h,
        (x, gates),
        (qkv, z, ab),
    )
}

/// `gdn_front` with fom's gates and dense projections (QWEN4_EXACT_MIXER, a bisection aid).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_exact(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (qkv, z, ab): (&mut Row<Wide>, &mut Row<Half>, &mut Row<Experts>),
) {
    gdn_front_body::<true>(
        device,
        norm,
        mixer,
        (wqkv, wz, wab),
        h,
        (x, gates),
        (qkv, z, ab),
    )
}

#[allow(clippy::too_many_arguments)]
fn gdn_front_body<const EXACT: bool>(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (qkv, z, ab): (&mut Row<Wide>, &mut Row<Half>, &mut Row<Experts>),
) {
    read::<EXACT>(device, norm, mixer, h, x, gates);
    let row: &Row<Hidden> = x;
    let o = super::qwen4_gemv::gemv_wide_body(device, wqkv, row);
    o.view().to_hbm_view(&mut device.tdma, qkv.view_mut());
    if EXACT {
        let o: Row<Half> = Affine::new(wz, ()).forward(device, row);
        o.view().to_hbm_view(&mut device.tdma, z.view_mut());
    } else {
        let o = super::qwen4_gemv::gemv_to_half_body(device, wz, row);
        o.view().to_hbm_view(&mut device.tdma, z.view_mut());
    }
    let o: Row<Experts> = Affine::new(wab, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, ab.view_mut());
}

/// An attention layer's front: the mixer read of `h` into `x` and `gates`, then `q`, `k`, `v`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (q, k, v): (&mut Row<Wide>, &mut Row<Narrow>, &mut Row<Narrow>),
) {
    attn_front_body::<false>(device, norm, mixer, (wq, wk, wv), h, (x, gates), (q, k, v))
}

/// `attn_front` with fom's gates and dense projections (QWEN4_EXACT_MIXER, a bisection aid).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_exact(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (q, k, v): (&mut Row<Wide>, &mut Row<Narrow>, &mut Row<Narrow>),
) {
    attn_front_body::<true>(device, norm, mixer, (wq, wk, wv), h, (x, gates), (q, k, v))
}

#[allow(clippy::too_many_arguments)]
fn attn_front_body<const EXACT: bool>(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (q, k, v): (&mut Row<Wide>, &mut Row<Narrow>, &mut Row<Narrow>),
) {
    read::<EXACT>(device, norm, mixer, h, x, gates);
    let row: &Row<Hidden> = x;
    let o = super::qwen4_gemv::gemv_wide_body(device, wq, row);
    o.view().to_hbm_view(&mut device.tdma, q.view_mut());
    let o: Row<Narrow> = Affine::new(wk, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, k.view_mut());
    let o: Row<Narrow> = Affine::new(wv, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, v.view_mut());
}

/// A GDN layer's back: the gated norm of `o` by `z`, the output projection, the inject into `h`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_back(
    device: &mut Device,
    (norm, weight): (&TailNorm, &Row<Half>),
    (o, z): (&HeadRows, &Row<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    gdn_back_body::<false>(device, (norm, weight), (o, z), out, gates, h)
}

/// `gdn_back` with fom's gates and dense projections (QWEN4_EXACT_MIXER, a bisection aid).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_back_exact(
    device: &mut Device,
    (norm, weight): (&TailNorm, &Row<Half>),
    (o, z): (&HeadRows, &Row<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    gdn_back_body::<true>(device, (norm, weight), (o, z), out, gates, h)
}

#[allow(clippy::too_many_arguments)]
fn gdn_back_body<const EXACT: bool>(
    device: &mut Device,
    (norm, weight): (&TailNorm, &Row<Half>),
    (o, z): (&HeadRows, &Row<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    let mut core: Row<Half> = HbmTensor::new();
    if EXACT {
        super::qwen4_tail::gated_norm_body(device, norm, weight, o, z, &mut core);
    } else {
        super::qwen4_tail::gated_norm2_body(device, weight, o, z, &mut core);
    }
    if EXACT {
        let y: Row<Hidden> = Affine::new(out, ()).forward(device, &core);
        super::qwen4_tail::inject_body(device, h, &y, gates);
    } else {
        let y = super::qwen4_gemv::gemv_from_half_body(device, out, &core);
        qwen4_hc::inject_hbm_body(device, h, &y, gates);
    }
}

/// An attention layer's back: the output gate of the attended heads, `o_proj`, the inject into `h`.
#[device(chip = 1)]
pub fn attn_back(
    device: &mut Device,
    attended: &QHeadRows,
    q: &QRows,
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    attn_back_body::<false>(device, attended, q, out, gates, h)
}

/// `attn_back` with fom's gates and dense projections (QWEN4_EXACT_MIXER, a bisection aid).
#[device(chip = 1)]
pub fn attn_back_exact(
    device: &mut Device,
    attended: &QHeadRows,
    q: &QRows,
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    attn_back_body::<true>(device, attended, q, out, gates, h)
}

#[allow(clippy::too_many_arguments)]
fn attn_back_body<const EXACT: bool>(
    device: &mut Device,
    attended: &QHeadRows,
    q: &QRows,
    out: &Dense<Half, Hidden>,
    gates: &Row<Gates>,
    h: &mut Streamed,
) {
    let mut core: QHeadRows = HbmTensor::new();
    super::qwen4_tail::gate_out_body(device, attended, q, &mut core);
    // SAFETY: the 16 heads of 256 are the 4096 inputs in order.
    let core: Row<Half> = unsafe { core.reshape() };
    if EXACT {
        let y: Row<Hidden> = Affine::new(out, ()).forward(device, &core);
        super::qwen4_tail::inject_body(device, h, &y, gates);
    } else {
        let y = super::qwen4_gemv::gemv_from_half_body(device, out, &core);
        qwen4_hc::inject_hbm_body(device, h, &y, gates);
    }
}

/// The block-FP8 qkv or q projection's codes and scales (`qwen4_gemv8::wide8`).
pub type Wide8<'a> = (
    &'a super::qwen4_gemv8::WIDE8Codes,
    &'a super::qwen4_gemv8::WIDE8Scales,
);

/// `gdn_front` with `in_proj_qkv` in block FP8 (QWEN4_FP8_DENSE); z and ab as before.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front8(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    ((qc, qs), wz, wab): (Wide8<'_>, &Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (qkv, z, ab): (&mut Row<Wide>, &mut Row<Half>, &mut Row<Experts>),
) {
    read::<false>(device, norm, mixer, h, x, gates);
    let row: &Row<Hidden> = x;
    let o = super::qwen4_gemv8::wide8_body(device, qc, qs, row);
    o.view().to_hbm_view(&mut device.tdma, qkv.view_mut());
    let o = super::qwen4_gemv::gemv_to_half_body(device, wz, row);
    o.view().to_hbm_view(&mut device.tdma, z.view_mut());
    let o: Row<Experts> = Affine::new(wab, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, ab.view_mut());
}

/// `attn_front` with `q_proj` in block FP8 (QWEN4_FP8_DENSE); k and v as before.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front8(
    device: &mut Device,
    norm: (&Norm, &Row<Wide>),
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    ((qc, qs), wk, wv): (Wide8<'_>, &Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>),
    h: &Streamed,
    (x, gates): (&mut Row<Hidden>, &mut Row<Gates>),
    (q, k, v): (&mut Row<Wide>, &mut Row<Narrow>, &mut Row<Narrow>),
) {
    read::<false>(device, norm, mixer, h, x, gates);
    let row: &Row<Hidden> = x;
    let o = super::qwen4_gemv8::wide8_body(device, qc, qs, row);
    o.view().to_hbm_view(&mut device.tdma, q.view_mut());
    let o: Row<Narrow> = Affine::new(wk, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, k.view_mut());
    let o: Row<Narrow> = Affine::new(wv, ()).forward(device, row);
    o.view().to_hbm_view(&mut device.tdma, v.view_mut());
}

/// `moe_half_batched` reordered (innergate, 2026-12-13): the router by `qwen4_gemv::router_body`
/// (fom's `Affine` stored the logits as 8-byte read-modify-writes), the inject gates and the
/// shared expert (neither needs the routing) under the first experts' weight loads, and the
/// partial sum and the shared row kept in DM instead of a store and a reload each.
/// `QWEN4_MOE_SERIAL=1` keeps `moe_half_batched`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_half_overlap(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router_weight: &Dense<Hidden, Experts>,
    router: &Router,
    gate_row: &Row<Hidden>,
    gate: &Dense<Hidden, Narrow>,
    up_proj: &Dense<Hidden, Narrow>,
    down_proj: &Dense<Narrow, Hidden>,
    bank: &HbmBuffer,
    h: &mut Streamed,
) {
    let normed = {
        let _ = norm;
        qwen4_hc::hc_norm2_body(device, offset, &*h)
    };
    let x = super::qwen4_mix::mix_body(device, down, up, &normed);
    let logits = super::qwen4_gemv::router_dm_body(device, router_weight, &x);
    // The ranks first (the top 8 needs them at once), then the shared expert's weights load under
    // the routing's vector passes.
    let ranks = qwen4_route::route_ranks(device, router);
    let shared_rows = super::qwen4_bank::shared_load(device, gate, up_proj, down_proj);
    let hs = qwen4_hc::inject_load(device, &*h);
    let mut picked: Picked = HbmTensor::new();
    let mut weights: PickWeights = HbmTensor::new();
    let mut shared_gate: SharedGate = HbmTensor::new();
    qwen4_route::route_ranked_body(
        device,
        &ranks,
        &logits,
        gate_row,
        &x,
        &mut picked,
        &mut weights,
        &mut shared_gate,
    );
    // The inject gates before the experts' loads; the shared expert's compute under them.
    let gates = qwen4_hc::gates4_all(device, inject, &normed);
    let sum = super::qwen4_bank::moe_body_shared(
        device,
        bank,
        &picked,
        &weights,
        &x,
        &shared_rows,
        &shared_gate,
        |_: &mut Device| {},
    );
    let mut y: Row<Hidden> = HbmTensor::new();
    sum.view().to_hbm_view(&mut device.tdma, y.view_mut());
    qwen4_hc::inject_loaded_body(device, h, hs, &y, gates);
}
