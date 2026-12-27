//! The GDN block's matrix products on the contraction engine (innergate, 2026-12-27).
//!
//! [`super::qwen4_gdn_block`] does its four matrix products (two `project_state`, two `mix_rows`,
//! the state update's `rank`) in FP32 on the Vector Engine, 4-8 values a cycle. The contraction
//! engine does ~256 multiply-adds a cycle but takes BF16: each FP32 operand `x` is split into
//! `hi = bf16(x)` and `lo = bf16(x - f32(hi))`, and `a b = a_hi b_hi + a_hi b_lo + a_lo b_hi`
//! (`a_lo b_lo` is left out), the three FP32 partial sums added in the vector stage behind each
//! contraction.
//!
//! A product's stream carries the row operand `[rows, inputs]` (packet `[rows % 2, inputs % 16]`,
//! the rows kept, the inputs reduced); the other operand sits in the TRF with the outputs as the
//! 8 lanes (`[outputs, inputs]` element order). The result's element mapping is then the stream's
//! Time x Packet, which for `[GRows, Vr]` outputs is `[GRows, Vr]` in order. This differs from the
//! prefill row projection (`contract_landed_kept`), whose lanes are the input rows: here the
//! outputs (`Vr = 8`) fill the lanes whole and the rows ride the time axes, so the product lands
//! in the layout the elementwise passes already fetch.

use super::qwen4_gdn::{
    Chunk, Gab, GRows, Kd, Kh, OutputChunkT, PGroup4, PreparedGateChunk, PreparedKeyChunk, PreparedValueChunk,
    State, Vc, Vg, Vr, output_chunk_group,
};
use super::qwen4_gdn_block::{
    BSl, By8, CRows, Eq8, GSl, J, Ln8, Masks, One, P_ROW, B_ROW, E_ROW, Side, Square, T, V, BlockCoefs, BlockMasks,
    coef_row, copy_row, gate_lane, mask, mix_rows, pack, project_state, rows_vrf, square, square_mut, square_vrf,
    unit8, values_vrf,
};
use furiosa_opt_std::prelude::*;
use std::io;

axes![MxSide = 2];
pub(crate) type Chip = m![1];
pub(crate) type Cl = m![Vg];
pub(crate) type Sl = m![Kh, Vc];
/// A slice's FP32 tensor. `pub(crate)` for [`super::qwen4_gdn_join`]'s joined recurrence.
pub(crate) type Tf<S, E> = DmTensor<f32, Chip, Cl, S, E>;
/// A slice's BF16 tensor. `pub(crate)` for [`super::qwen4_gdn_join`].
pub(crate) type Tb<S, E> = DmTensor<bf16, Chip, Cl, S, E>;

/// The probe's inputs and outputs: a chunk's keys, a state, and the projected rows.
pub type MxKeys = HbmTensor<f32, Chip, m![Vg, Kh, Vc, GRows, Kd]>;
pub type MxState = HbmTensor<f32, Chip, m![Vg, Kh, Vc, Kd, Vr]>;
pub type MxRows = HbmTensor<f32, Chip, m![Vg, Kh, Vc, GRows, Vr]>;

/// `x`'s two BF16 parts, `[GRows, Kd]` in the stream's order. The low part subtracts the high
/// part from `x` in an interleaved pass: the high part is widened to FP32 in DM first, because an
/// interleaved stream takes one dtype.
fn split_rows(device: &mut Device, x: &Tf<Sl, m![GRows, Kd]>) -> (Tb<Sl, m![GRows, Kd]>, Tb<Sl, m![GRows, Kd]>) {
    let hi: Tb<Sl, m![GRows, Kd]> = device
        .main
        .begin(x.view())
        .fetch::<m![GRows, Kd / 8], m![Kd % 8]>()
        .collect::<m![GRows, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![GRows, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .cast::<bf16, m![Kd % 8 # 16]>()
        .commit_trim::<m![Kd % 8]>()
        .commit();
    let hf: Tf<Sl, m![GRows, Kd]> = device
        .main
        .begin(hi.view())
        .fetch::<m![GRows, Kd / 16], m![Kd % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![GRows, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![GRows, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit();
    let lo: Tb<Sl, m![GRows, Kd]> = device
        .main
        .begin_interleaved::<MxSide, _, _, _, _, _>(x.view(), hf.view())
        .fetch::<m![GRows, Kd / 8, MxSide], m![Kd % 8]>()
        .collect::<m![GRows, Kd / 8, MxSide], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<MxSide, m![GRows, Kd / 8]>()
        .vector_narrow_split::<m![GRows, Kd / 8, Kd % 8 / 4], m![Kd % 8 % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_widen_concat::<m![GRows, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .cast::<bf16, m![Kd % 8 # 16]>()
        .commit_trim::<m![Kd % 8]>()
        .commit();
    (hi, lo)
}

/// `s`'s two BF16 parts as `[Vr, Kd]` — the transpose the product's TRF fetch reads contiguously.
/// Each part is committed in `[Kd, Vr]` order's high form, and the transpose engine turns it into
/// `[Vr, Kd]` on the way out: a commit writes its stream in order and a DM copy cannot move
/// 2-byte pieces.
fn split_state(device: &mut Device, s: &Tf<Sl, m![Kd, Vr]>) -> (Tb<Sl, m![Vr, Kd]>, Tb<Sl, m![Vr, Kd]>) {
    let hi0: Tb<Sl, m![Kd, Vr]> = device
        .main
        .begin(s.view())
        .fetch::<m![Kd, Vr / 8], m![Vr % 8]>()
        .collect::<m![Kd, Vr / 8], m![Vr % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Kd, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .commit_trim::<m![Vr % 8]>()
        .commit();
    // The low part: the high part widened to FP32 in DM (a full-flit fetch, as the cast adapter
    // wants), then the interleaved subtraction, transposed on the way out.
    let hf0: Tf<Sl, m![Kd, Vr]> = device
        .main
        .begin(hi0.view())
        .fetch::<m![Kd / 2], m![Kd % 2, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Kd, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .commit_trim::<m![Vr % 8]>()
        .commit();
    let mut lo: Tb<Sl, m![Vr, Kd]> = DmTensor::new();
    device
        .main
        .begin_interleaved::<MxSide, _, _, _, _, _>(s.view(), hf0.view())
        .fetch::<m![Kd, MxSide], m![Vr]>()
        .collect::<m![Kd, MxSide], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<MxSide, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .transpose::<m![Kd / 4, Vr], m![Kd % 4 # 16]>()
        .commit_trim::<m![Kd % 4]>()
        .commit_view(lo.view_mut());
    // The high part, widened back to FP32 so the collect absorbs `Kd % 2` into the time and the
    // transpose finds its row evidence there.
    let mut hi: Tb<Sl, m![Vr, Kd]> = DmTensor::new();
    device
        .main
        .begin(hi0.view())
        .fetch::<m![Kd / 2], m![Kd % 2, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Kd, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .transpose::<m![Kd / 4, Vr], m![Kd % 4 # 16]>()
        .commit_trim::<m![Kd % 4]>()
        .commit_view(hi.view_mut());
    (hi, lo)
}

/// One part of `s` in the TRF: the `Vr` outputs as 8 lanes, the `Kd` inputs in the stream's two
/// factors (`Kd / 16` in time, `Kd % 16` in the packet), so the contraction pairs them one to one.
fn state_trf(device: &mut Device, s: &Tb<Sl, m![Vr, Kd]>) -> TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![Kd / 16, Kd % 16]> {
    device
        .sub
        .begin(s.view())
        .fetch::<m![Vr % 8, Kd / 16], m![Kd % 16]>()
        .collect::<m![Vr % 8, Kd / 16], m![Kd % 16]>()
        .to_trf()
}

/// The accumulated partial sum, and the running sum's VRF for the next term's vector stage.
fn acc_vrf(device: &mut Device, acc: &Tf<Sl, m![GRows, Vr]>) -> VrfTensor<f32, Chip, Cl, Sl, m![GRows / 2, Vr / 8, GRows % 2, Vr % 8]> {
    device
        .sub
        .begin(acc.view())
        .fetch::<m![GRows / 2, Vr / 8, GRows % 2], m![Vr % 8]>()
        .collect::<m![GRows / 2, Vr / 8, GRows % 2], m![Vr % 8]>()
        .to_vrf()
}

/// One contraction of the product: the stream's `x` part against the TRF's `s` part, the result
/// added to `acc`'s previous value when there is one.
fn contract_term(
    device: &mut Device,
    x: &Tb<Sl, m![GRows, Kd]>,
    s: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![Kd / 16, Kd % 16]>,
    prev: Option<&VrfTensor<f32, Chip, Cl, Sl, m![GRows / 2, Vr / 8, GRows % 2, Vr % 8]>>,
    out: &mut Tf<Sl, m![GRows, Vr]>,
) {
    let stream = device
        .main
        .begin(x.view())
        .fetch::<m![GRows / 2, Kd / 16], m![GRows % 2, Kd % 16]>()
        .collect::<m![GRows / 2, Kd / 16, GRows % 2], m![Kd % 16]>()
        .contract_outer::<m![GRows / 2, Kd / 16, Vr / 8], m![GRows % 2, Kd % 16], _, _, _>(s)
        .contract_packet::<m![GRows % 2]>()
        .contract_time::<m![GRows / 2, Vr / 8]>()
        .contract_lane::<m![GRows / 2, Vr / 8, GRows % 2], m![Vr % 8]>(LaneMode::Interleaved);
    match prev {
        // The first term commits alone; the others add the previous sum in the vector stage
        // behind the contraction, so no pass is spent on adding alone.
        None => {
            stream.commit_trim::<m![Vr % 8]>().commit_view(out.view_mut());
        }
        Some(prev) => {
            stream
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![GRows / 2, Vr / 8, GRows % 2, Vr % 8 / 4], m![Vr % 8 % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, prev)
                .vector_widen_concat::<m![GRows / 2, Vr / 8, GRows % 2], m![Vr % 8]>()
                .vector_final()
                .commit_trim::<m![Vr % 8]>()
                .commit_view(out.view_mut());
        }
    }
}

/// `x s` for a block's rows `[GRows, Kd]` and state `[Kd, Vr]`, both already split, as `[GRows, Vr]`.
fn product_state(
    device: &mut Device,
    xh: &Tb<Sl, m![GRows, Kd]>,
    xl: &Tb<Sl, m![GRows, Kd]>,
    sh: &Tb<Sl, m![Vr, Kd]>,
    sl: &Tb<Sl, m![Vr, Kd]>,
) -> Tf<Sl, m![GRows, Vr]> {
    let sh_trf = state_trf(device, sh);
    let sl_trf = state_trf(device, sl);
    let mut acc: Tf<Sl, m![GRows, Vr]> = DmTensor::new();
    contract_term(device, xh, &sh_trf, None, &mut acc);
    let prev = acc_vrf(device, &acc);
    contract_term(device, xh, &sl_trf, Some(&prev), &mut acc);
    let prev = acc_vrf(device, &acc);
    contract_term(device, xl, &sh_trf, Some(&prev), &mut acc);
    acc
}

/// The new way: split both operands, then the three contractions.
#[device(chip = 1)]
pub fn gdn_mx_probe_new(device: &mut Device, x: &MxKeys, s: &MxState, out: &mut MxRows) {
    let xf: Tf<Sl, m![GRows, Kd]> = x.to_dm(&mut device.tdma);
    let sf: Tf<Sl, m![Kd, Vr]> = s.to_dm(&mut device.tdma);
    let (xh, xl) = split_rows(device, &xf);
    let (sh, sl) = split_state(device, &sf);
    let r = product_state(device, &xh, &xl, &sh, &sl);
    r.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The old way: the vector engine's `project_state`.
#[device(chip = 1)]
pub fn gdn_mx_probe_old(device: &mut Device, x: &MxKeys, s: &MxState, out: &mut MxRows) {
    let xf: Tf<Sl, m![GRows, Kd]> = x.to_dm(&mut device.tdma);
    let sf: Tf<Sl, m![Kd, Vr]> = s.to_dm(&mut device.tdma);
    let r = project_state(device, &sf, &xf);
    r.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

// ---------------------------------------------------------------------------------------------
// The whole block recurrence on the contraction engine (innergate, 2026-12-27).
//
// Keys and queries arrive as one BF16 part already in HBM ([`KeyChunk16`]), so a product of key or
// query rows with the state is two terms (`x s_hi + x s_lo`). The state is split once a block and
// held in the TRF for both `sk` and `sq`; `scaled` is split for the state update's `rank`, whose
// stream carries the keys transposed to `[Kd, GRows]`.
// ---------------------------------------------------------------------------------------------

/// A chunk's keys or queries as one BF16 part, already in HBM.
pub type KeyChunk16 = HbmTensor<bf16, Chip, m![PGroup4, Vg, Kh, GRows, Kd]>;
/// The keys transposed to `[Kd, GRows]`, the alternative to transposing them on the device.
pub type KeyChunk16T = HbmTensor<bf16, Chip, m![PGroup4, Vg, Kh, Kd, GRows]>;

/// Whether the BF16 matrix-product path is on (`QWEN4_GDN_MX=0`: off), read once.
pub fn gdn_mx() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_GDN_MX").map_or(true, |v| v != "0"))
}

/// `scaled`'s two BF16 parts as `[Vr, GRows]` — [`split_state`] with the row axis `GRows`.
fn split_scaled(device: &mut Device, s: &Tf<Sl, m![GRows, Vr]>) -> (Tb<Sl, m![Vr, GRows]>, Tb<Sl, m![Vr, GRows]>) {
    let hi0: Tb<Sl, m![GRows, Vr]> = device
        .main
        .begin(s.view())
        .fetch::<m![GRows, Vr / 8], m![Vr % 8]>()
        .collect::<m![GRows, Vr / 8], m![Vr % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![GRows, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .commit_trim::<m![Vr % 8]>()
        .commit();
    let hf0: Tf<Sl, m![GRows, Vr]> = device
        .main
        .begin(hi0.view())
        .fetch::<m![GRows / 2], m![GRows % 2, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![GRows, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .commit_trim::<m![Vr % 8]>()
        .commit();
    let mut lo: Tb<Sl, m![Vr, GRows]> = DmTensor::new();
    device
        .main
        .begin_interleaved::<MxSide, _, _, _, _, _>(s.view(), hf0.view())
        .fetch::<m![GRows, MxSide], m![Vr]>()
        .collect::<m![GRows, MxSide], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<MxSide, m![GRows]>()
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .transpose::<m![GRows / 4, Vr], m![GRows % 4 # 16]>()
        .commit_trim::<m![GRows % 4]>()
        .commit_view(lo.view_mut());
    let mut hi: Tb<Sl, m![Vr, GRows]> = DmTensor::new();
    device
        .main
        .begin(hi0.view())
        .fetch::<m![GRows / 2], m![GRows % 2, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![GRows, Vr / 8], m![Vr % 8]>()
        .vector_final()
        .cast::<bf16, m![Vr % 8 # 16]>()
        .transpose::<m![GRows / 4, Vr], m![GRows % 4 # 16]>()
        .commit_trim::<m![GRows % 4]>()
        .commit_view(hi.view_mut());
    (hi, lo)
}

/// One part of `scaled` in the TRF: [`state_trf`] with the input axis `GRows`.
fn scaled_trf(
    device: &mut Device,
    s: &Tb<Sl, m![Vr, GRows]>,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![GRows / 16, GRows % 16]> {
    device
        .sub
        .begin(s.view())
        .fetch::<m![Vr % 8, GRows / 16], m![GRows % 16]>()
        .collect::<m![Vr % 8, GRows / 16], m![GRows % 16]>()
        .to_trf()
}

/// `x s` for one BF16 part `x` and the state's two parts, as two terms: `x s_hi + x s_lo`.
fn product_bf16(
    device: &mut Device,
    x: &Tb<Sl, m![GRows, Kd]>,
    sh: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![Kd / 16, Kd % 16]>,
    sl: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![Kd / 16, Kd % 16]>,
) -> Tf<Sl, m![GRows, Vr]> {
    let mut acc: Tf<Sl, m![GRows, Vr]> = DmTensor::new();
    contract_term(device, x, sh, None, &mut acc);
    let prev = acc_vrf(device, &acc);
    contract_term(device, x, sl, Some(&prev), &mut acc);
    acc
}

/// [`contract_term`] for the state update's `rank`: the stream is the keys transposed
/// `[Kd, GRows]`, the TRF a part of `scaled` `[Vr, GRows]`, the result `[Kd, Vr]`.
fn contract_rank_term(
    device: &mut Device,
    x: &Tb<Sl, m![Kd, GRows]>,
    s: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![GRows / 16, GRows % 16]>,
    prev: Option<&VrfTensor<f32, Chip, Cl, Sl, m![Kd / 2, Vr / 8, Kd % 2, Vr % 8]>>,
    out: &mut Tf<Sl, m![Kd, Vr]>,
) {
    let stream = device
        .main
        .begin(x.view())
        .fetch::<m![Kd / 2, GRows / 16], m![Kd % 2, GRows % 16]>()
        .collect::<m![Kd / 2, GRows / 16, Kd % 2], m![GRows % 16]>()
        .contract_outer::<m![Kd / 2, GRows / 16, Vr / 8], m![Kd % 2, GRows % 16], _, _, _>(s)
        .contract_packet::<m![Kd % 2]>()
        .contract_time::<m![Kd / 2, Vr / 8]>()
        .contract_lane::<m![Kd / 2, Vr / 8, Kd % 2], m![Vr % 8]>(LaneMode::Interleaved);
    match prev {
        None => {
            stream.commit_trim::<m![Vr % 8]>().commit_view(out.view_mut());
        }
        Some(prev) => {
            stream
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Kd / 2, Vr / 8, Kd % 2, Vr % 8 / 4], m![Vr % 8 % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, prev)
                .vector_widen_concat::<m![Kd / 2, Vr / 8, Kd % 2], m![Vr % 8]>()
                .vector_final()
                .commit_trim::<m![Vr % 8]>()
                .commit_view(out.view_mut());
        }
    }
}

/// [`acc_vrf`] for a `[Kd, Vr]` accumulator.
fn rank_acc_vrf(
    device: &mut Device,
    acc: &Tf<Sl, m![Kd, Vr]>,
) -> VrfTensor<f32, Chip, Cl, Sl, m![Kd / 2, Vr / 8, Kd % 2, Vr % 8]> {
    device
        .sub
        .begin(acc.view())
        .fetch::<m![Kd / 2, Vr / 8, Kd % 2], m![Vr % 8]>()
        .collect::<m![Kd / 2, Vr / 8, Kd % 2], m![Vr % 8]>()
        .to_vrf()
}

/// `rank = k^T scaled` for the keys transposed `[Kd, GRows]` and `scaled`'s two parts, two terms.
fn rank_product(
    device: &mut Device,
    kt: &Tb<Sl, m![Kd, GRows]>,
    sch: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![GRows / 16, GRows % 16]>,
    scl: &TrfTensor<bf16, Chip, Cl, Sl, m![Vr % 8], m![GRows / 16, GRows % 16]>,
) -> Tf<Sl, m![Kd, Vr]> {
    let mut acc: Tf<Sl, m![Kd, Vr]> = DmTensor::new();
    contract_rank_term(device, kt, sch, None, &mut acc);
    let prev = rank_acc_vrf(device, &acc);
    contract_rank_term(device, kt, scl, Some(&prev), &mut acc);
    acc
}

/// The keys transposed `[GRows, Kd] -> [Kd, GRows]`: a pure BF16 relayout on the transpose engine
/// (`flash_values` in `qwen4_chunk_attn`), no vector stage.
fn transpose_keys(device: &mut Device, k: &Tb<Sl, m![GRows, Kd]>) -> Tb<Sl, m![Kd, GRows]> {
    let mut kt: Tb<Sl, m![Kd, GRows]> = DmTensor::new();
    device
        .sub
        .begin(k.view())
        .fetch::<m![Kd / 16, GRows], m![Kd % 16]>()
        .collect::<m![Kd / 16, GRows], m![Kd % 16]>()
        .transpose::<m![Kd / 16, GRows / 4, Kd % 16], m![GRows % 4 # 16]>()
        .commit_trim::<m![GRows % 4]>()
        .commit_view(kt.view_mut());
    kt
}

/// One block's inputs: the keys and queries as one BF16 part, the values and coefficients as FP32.
/// `pub(crate)` for [`super::qwen4_gdn_join`]'s joined recurrence.
pub(crate) struct Block_mx {
    q: Tb<Sl, m![GRows, Kd]>,
    k: Tb<Sl, m![GRows, Kd]>,
    v: Tf<Sl, m![GRows, Vr]>,
    coefs: Tf<Sl, m![CRows, J]>,
}

pub(crate) type Inputs_mx<'a> = (&'a KeyChunk16, &'a KeyChunk16, &'a PreparedValueChunk, &'a BlockCoefs);

impl Block_mx {
    pub(crate) fn new() -> Self {
        Self { q: DmTensor::new(), k: DmTensor::new(), v: DmTensor::new(), coefs: DmTensor::new() }
    }

    /// Issues load `piece` of 4 of a block, one at a time ahead of the long passes.
    pub(crate) fn load(&mut self, device: &mut Device, (query, key, value, coefs): Inputs_mx<'_>, block: usize, piece: usize) {
        match piece {
            2 => coefs
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, CRows, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            _ => self.load_rows(device, (query, key, value), block, piece),
        }
    }

    /// [`Self::load`] without the values (piece 3), which stay in the slices.
    pub(crate) fn load_kept(
        &mut self,
        device: &mut Device,
        (query, key, coefs): (&KeyChunk16, &KeyChunk16, &BlockCoefs),
        block: usize,
        piece: usize,
    ) {
        match piece {
            2 => coefs
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, CRows, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            _ => self.load_qk(device, (query, key), block, piece),
        }
    }

    /// A block's queries (piece 0) or keys (piece 1).
    pub(crate) fn load_qk(&mut self, device: &mut Device, (query, key): (&KeyChunk16, &KeyChunk16), block: usize, piece: usize) {
        match piece {
            0 => query
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => key
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            _ => {}
        }
    }

    /// [`Self::load`]'s pieces that are not the coefficients: 0 the queries, 1 the keys, 3 the values.
    pub(crate) fn load_rows(
        &mut self,
        device: &mut Device,
        (query, key, value): (&KeyChunk16, &KeyChunk16, &PreparedValueChunk),
        block: usize,
        piece: usize,
    ) {
        match piece {
            0 => query
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => key
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            _ => value
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Kh, Vg, Vc, GRows, Vr]>(block)
                .to_dm_view(&mut device.tdma, self.v.view_mut()),
        }
    }
}

/// A block's outputs and the state after it, the products on the contraction engine.
/// `pub(crate)` so [`super::qwen4_gdn_join::gdn_recur_joined`] runs the four-block loop itself
/// (the `#[unroll]` only works inside a `#[device]` function, so the loop is copied, not shared).
pub(crate) fn run_block_mx(
    device: &mut Device,
    s: Tf<Sl, m![Kd, Vr]>,
    block: &Block_mx,
    prefetch: impl FnMut(&mut Device, usize),
) -> (Tf<Sl, m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    run_block_mx_with(device, s, block, |device| values_vrf(device, &block.v), prefetch)
}

/// [`run_block_mx`] with the block's values fetched by `values`, for
/// [`super::qwen4_gdn_join::gdn_chunk_joined`], whose values never leave the slices.
pub(crate) fn run_block_mx_with(
    device: &mut Device,
    s: Tf<Sl, m![Kd, Vr]>,
    block: &Block_mx,
    values: impl FnOnce(&mut Device) -> VrfTensor<f32, Chip, Cl, Sl, m![GRows, Vr]>,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> (Tf<Sl, m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    let Block_mx { q, k, coefs, .. } = block;
    prefetch(device, 0);
    // The state is split once and held in the TRF; `sk` and `sq` each take two terms from it.
    let (sh, sl) = split_state(device, &s);
    let sh_trf = state_trf(device, &sh);
    let sl_trf = state_trf(device, &sl);
    let sk = product_bf16(device, k, &sh_trf, &sl_trf);
    prefetch(device, 1);
    let sq = product_bf16(device, q, &sh_trf, &sl_trf);
    let p = coef_row(device, coefs, P_ROW);
    let b = coef_row(device, coefs, B_ROW);
    let vv = values(device);
    let rhs: Tf<Sl, m![GRows, Vr]> = device
        .main
        .begin(sk.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &vv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &b)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(vv);
    drop(b);
    // SAFETY: rows by another name.
    let rhs: Tf<Sl, m![J, Vr]> = unsafe { rhs.reshape() };
    prefetch(device, 2);
    let delta = mix_rows(device, coefs, 0, &rhs);
    let e = coef_row(device, coefs, E_ROW);
    let scaled: Tf<Sl, m![GRows, Vr]> = device
        .main
        .begin(delta.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &e)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(e);
    // SAFETY: as above.
    let delta: Tf<Sl, m![J, Vr]> = unsafe { delta.reshape() };
    let mixed = mix_rows(device, coefs, 32, &delta);
    let mixed = values_vrf(device, &mixed);
    let outs = device
        .main
        .begin(sq.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary(FpBinaryOp::AddF, &mixed)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(p);
    drop(mixed);
    // The state's new part: the keys transposed once, `scaled` split, two contractions.
    prefetch(device, 3);
    let kt = transpose_keys(device, k);
    let (sch, scl) = split_scaled(device, &scaled);
    let sch_trf = scaled_trf(device, &sch);
    let scl_trf = scaled_trf(device, &scl);
    let rank = rank_product(device, &kt, &sch_trf, &scl_trf);
    let last: VrfTensor<f32, Chip, Cl, Sl, m![1 # 8]> = device
        .sub
        .begin(coefs.view().tile::<m![CRows], 1, m![1 # 68, J]>(P_ROW).tile::<m![J], 1, m![1 # 68, 1 # 32]>(31))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let s = device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(s.view(), rank.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &last, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    (s, outs)
}

/// The recurrence of a chunk's 128 rows in four blocks, the products on the contraction engine.
#[device(chip = 1)]
pub fn gdn_recur_blocks_mx(
    device: &mut Device,
    state: &mut State,
    query: &KeyChunk16,
    key: &KeyChunk16,
    value: &PreparedValueChunk,
    coefs: &BlockCoefs,
    out: &mut OutputChunkT,
) {
    let inputs = (query, key, value, coefs);
    let mut s: Tf<Sl, m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = Block_mx::new();
    cur.load(device, inputs, 0, 3);
    cur.load(device, inputs, 0, 2);
    cur.load(device, inputs, 0, 1);
    cur.load(device, inputs, 0, 0);
    #[unroll]
    for block in 0..3 {
        let mut next = Block_mx::new();
        let (after, outs) =
            run_block_mx(device, s, &cur, |device, piece| next.load(device, inputs, block + 1, piece));
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, block));
        cur = next;
    }
    let (after, outs) = run_block_mx(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

// ---------------------------------------------------------------------------------------------
// The same recurrence with the keys transposed on the host and uploaded beside the others
// (`key_t`), the alternative to the on-device transpose pass. Built only to measure the two
// options against each other.
// ---------------------------------------------------------------------------------------------

struct Block_mx_bt {
    q: Tb<Sl, m![GRows, Kd]>,
    k: Tb<Sl, m![GRows, Kd]>,
    kt: Tb<Sl, m![Kd, GRows]>,
    v: Tf<Sl, m![GRows, Vr]>,
    coefs: Tf<Sl, m![CRows, J]>,
}

type Inputs_mx_bt<'a> =
    (&'a KeyChunk16, &'a KeyChunk16, &'a KeyChunk16T, &'a PreparedValueChunk, &'a BlockCoefs);

impl Block_mx_bt {
    fn new() -> Self {
        Self {
            q: DmTensor::new(),
            k: DmTensor::new(),
            kt: DmTensor::new(),
            v: DmTensor::new(),
            coefs: DmTensor::new(),
        }
    }

    fn load(&mut self, device: &mut Device, (query, key, key_t, value, coefs): Inputs_mx_bt<'_>, block: usize, piece: usize) {
        match piece {
            0 => query
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => key
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            2 => coefs
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, CRows, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            3 => value
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Kh, Vg, Vc, GRows, Vr]>(block)
                .to_dm_view(&mut device.tdma, self.v.view_mut()),
            _ => key_t
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, Kd, GRows]>(block)
                .to_dm_view(&mut device.tdma, self.kt.view_mut()),
        }
    }
}

/// [`run_block_mx`] with the transposed keys loaded into the block instead of transposed on the device.
fn run_block_mx_bt(
    device: &mut Device,
    s: Tf<Sl, m![Kd, Vr]>,
    block: &Block_mx_bt,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> (Tf<Sl, m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    let Block_mx_bt { q, k, v, coefs, kt } = block;
    prefetch(device, 0);
    let (sh, sl) = split_state(device, &s);
    let sh_trf = state_trf(device, &sh);
    let sl_trf = state_trf(device, &sl);
    let sk = product_bf16(device, k, &sh_trf, &sl_trf);
    prefetch(device, 1);
    let sq = product_bf16(device, q, &sh_trf, &sl_trf);
    let p = coef_row(device, coefs, P_ROW);
    let b = coef_row(device, coefs, B_ROW);
    let vv = values_vrf(device, v);
    let rhs: Tf<Sl, m![GRows, Vr]> = device
        .main
        .begin(sk.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &vv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &b)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(vv);
    drop(b);
    // SAFETY: rows by another name.
    let rhs: Tf<Sl, m![J, Vr]> = unsafe { rhs.reshape() };
    prefetch(device, 2);
    let delta = mix_rows(device, coefs, 0, &rhs);
    let e = coef_row(device, coefs, E_ROW);
    let scaled: Tf<Sl, m![GRows, Vr]> = device
        .main
        .begin(delta.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &e)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(e);
    // SAFETY: as above.
    let delta: Tf<Sl, m![J, Vr]> = unsafe { delta.reshape() };
    let mixed = mix_rows(device, coefs, 32, &delta);
    let mixed = values_vrf(device, &mixed);
    let outs = device
        .main
        .begin(sq.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary(FpBinaryOp::AddF, &mixed)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(p);
    drop(mixed);
    prefetch(device, 4);
    prefetch(device, 3);
    let (sch, scl) = split_scaled(device, &scaled);
    let sch_trf = scaled_trf(device, &sch);
    let scl_trf = scaled_trf(device, &scl);
    let rank = rank_product(device, kt, &sch_trf, &scl_trf);
    let last: VrfTensor<f32, Chip, Cl, Sl, m![1 # 8]> = device
        .sub
        .begin(coefs.view().tile::<m![CRows], 1, m![1 # 68, J]>(P_ROW).tile::<m![J], 1, m![1 # 68, 1 # 32]>(31))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let s = device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(s.view(), rank.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &last, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    (s, outs)
}

/// [`gdn_recur_blocks_mx`] with the transposed keys uploaded beside the others.
#[device(chip = 1)]
pub fn gdn_recur_blocks_mx_bt(
    device: &mut Device,
    state: &mut State,
    query: &KeyChunk16,
    key: &KeyChunk16,
    key_t: &KeyChunk16T,
    value: &PreparedValueChunk,
    coefs: &BlockCoefs,
    out: &mut OutputChunkT,
) {
    let inputs = (query, key, key_t, value, coefs);
    let mut s: Tf<Sl, m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = Block_mx_bt::new();
    cur.load(device, inputs, 0, 4);
    cur.load(device, inputs, 0, 3);
    cur.load(device, inputs, 0, 2);
    cur.load(device, inputs, 0, 1);
    cur.load(device, inputs, 0, 0);
    #[unroll]
    for block in 0..3 {
        let mut next = Block_mx_bt::new();
        let (after, outs) = run_block_mx_bt(
            device,
            s,
            &cur,
            |device, piece| next.load(device, inputs, block + 1, piece),
        );
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, block));
        cur = next;
    }
    let (after, outs) = run_block_mx_bt(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// The 8 rows of a [`GSl`] slice in the TRF as the contraction's lanes (`state_trf` with the row
/// axis `GRows % 8`).
fn rows_trf(
    device: &mut Device,
    rows: &Tb<GSl, m![GRows % 8, Kd]>,
) -> TrfTensor<bf16, Chip, Cl, GSl, m![GRows % 8], m![Kd / 16, Kd % 16]> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![GRows % 8, Kd / 16], m![Kd % 16]>()
        .collect::<m![GRows % 8, Kd / 16], m![Kd % 16]>()
        .to_trf()
}

/// [`super::qwen4_gdn_block::gram`] with BF16 rows and keys: one contraction (the lanes are the
/// slice's 8 rows, the stream the block's 32 keys) gives each dot exactly, summed in FP32, so the
/// vector engine's multiply-reduce and the `unit` packing pass fall away. The contraction's result
/// is `[J, GRows % 8]` (the lanes are the rows); the transpose engine turns it on the way out.
fn gram_b16(
    device: &mut Device,
    rows: &Tb<GSl, m![GRows % 8, Kd]>,
    keys: &Tb<GSl, m![J, Kd]>,
) -> T<BSl, Square> {
    let rows_trf = rows_trf(device, rows);
    let stream = device
        .main
        .begin(keys.view())
        .fetch::<m![J / 2, Kd / 16], m![J % 2, Kd % 16]>()
        .collect::<m![J / 2, Kd / 16, J % 2], m![Kd % 16]>()
        .contract_outer::<m![J / 2, Kd / 16, (GRows % 8) / 8], m![J % 2, Kd % 16], _, _, _>(&rows_trf)
        .contract_packet::<m![J % 2]>()
        .contract_time::<m![J / 2, (GRows % 8) / 8]>()
        .contract_lane::<m![J / 2, (GRows % 8) / 8, J % 2], m![GRows % 8]>(LaneMode::Interleaved);
    let mut part: Tf<GSl, m![GRows % 8, J]> = DmTensor::new();
    stream
        .transpose::<m![J / 2, GRows % 8], m![J % 2 # 8]>()
        .commit_trim::<m![J % 2]>()
        .commit_view(part.view_mut());
    let mut out: T<BSl, Square> = DmTensor::new();
    part.view().to_dm_view(&mut device.tdma, out.view_mut());
    out
}

/// `$body` for each `$r`, written out: `#[unroll]` only works inside a `#[device]` function.
macro_rules! each_row {
    ($r:ident, $($n:literal)*, $body:expr) => {
        $({ let $r: usize = $n; $body; })*
    };
}

/// `t[r] = t[r - 1] step[r]`.
fn power_step(device: &mut Device, step: &T<BSl, Square>, t: &mut T<BSl, Square>, r: usize) {
    let before: V<BSl, m![J]> = device
        .sub
        .begin(t.view().tile::<m![GRows], 1, m![1 # 32, J]>(r - 1))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .to_vrf();
    device
        .main
        .begin(step.view().tile::<m![GRows], 1, m![1 # 32, J]>(r))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &before)
        .vector_widen_concat::<m![J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit_view(t.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, J]>(r));
}

/// Row `r` of the inverse of `lower`, from the rows before it.
fn inverse_step(device: &mut Device, lower: &T<BSl, Square>, coefs: &mut T<BSl, m![CRows, J]>, r: usize) {
    let row: V<BSl, m![GRows]> = device
        .sub
        // SAFETY: a row's 32 columns, named as the rows they weigh.
        .begin(unsafe { lower.view().reshape::<Chip, Cl, BSl, m![J, GRows]>() }.tile::<m![J], 1, m![1 # 32, GRows]>(r))
        .fetch::<m![GRows / 8], m![GRows % 8]>()
        .collect::<m![GRows / 8], m![GRows % 8]>()
        .to_vrf();
    let inverse: T<BSl, m![J]> = device
        .main
        .begin(square(coefs, 0))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &row)
        .vector_intra_slice_reduce::<GRows, m![J / 4], m![J % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    device
        .main
        .begin(inverse.view())
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRows], 1, m![1 #{!} 68, J]>(r));
}

/// [`super::qwen4_gdn_block::gdn_block_coefs`] with the keys and queries as one BF16 part
/// ([`KeyChunk16`]): the two `gram`s become [`gram_b16`] contractions, everything else is unchanged.
/// [`gdn_block_coefs_b16`]'s body, `pub(crate)` so [`super::qwen4_gdn_join::gdn_recur_joined`]
/// runs it before the recurrence and the last copy. Same operations, same order, same bits.
/// `prefetch(0..4)` issues the caller's own loads one at a time between the passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_block_coefs_b16_body(
    device: &mut Device,
    query: &KeyChunk16,
    key: &KeyChunk16,
    gates: &PreparedGateChunk,
    masks: &BlockMasks,
    out: &mut BlockCoefs,
    prefetch: impl FnMut(&mut Device, usize),
) {
    gdn_block_coefs_b16_with(device, query, key, gates, |device| load_masks(device, masks), out, prefetch);
}

/// The masks in the coefficients' slices, and their unit table.
pub(crate) type LoadedMasks = (T<BSl, m![Eq8, Ln8]>, T<BSl, m![Masks, GRows, J]>);

/// Loads [`LoadedMasks`].
pub(crate) fn load_masks(device: &mut Device, masks: &BlockMasks) -> LoadedMasks {
    let unit_b = unit8(device, masks);
    (unit_b, masks.to_dm(&mut device.tdma))
}

/// [`gdn_block_coefs_b16_body`] with the masks from `masks`, which may have loaded them long before.
pub(crate) fn gdn_block_coefs_b16_with(
    device: &mut Device,
    query: &KeyChunk16,
    key: &KeyChunk16,
    gates: &PreparedGateChunk,
    masks: impl FnOnce(&mut Device) -> LoadedMasks,
    out: &mut BlockCoefs,
    mut prefetch: impl FnMut(&mut Device, usize),
) {
    let pairs: T<BSl, m![GRows, Gab]> = gates.to_dm(&mut device.tdma);
    let (unit_b, masks) = masks(device);
    let k8: Tb<GSl, m![GRows % 8, Kd]> = key.to_dm(&mut device.tdma);
    let q8: Tb<GSl, m![GRows % 8, Kd]> = query.to_dm(&mut device.tdma);
    // SAFETY: only the row axis's name changes.
    let keys: HbmTensorView<'_, bf16, Chip, m![PGroup4, Vg, Kh, J, Kd]> = unsafe { key.view().reshape() };
    let keys: Tb<GSl, m![J, Kd]> = keys.to_dm(&mut device.tdma);

    let g = gate_lane(device, &unit_b, &pairs, 0);
    let b = gate_lane(device, &unit_b, &pairs, 1);
    // `step[r, j]`: `g_r` below the diagonal, 1 elsewhere.
    let gv = rows_vrf(device, &g);
    let above = mask(device, &masks, 1);
    let step: T<BSl, Square> = device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # 4, GRows, J]>(0))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gv)
        .vector_fp_binary(FpBinaryOp::AddF, &above)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(gv);
    drop(above);
    let mut coefs: T<BSl, m![CRows, J]> = DmTensor::new();
    // `t[r] = t[r - 1] step[r]`: row 0 is all ones.
    let mut t: T<BSl, Square> = DmTensor::new();
    device
        .main
        .begin(step.view().tile::<m![GRows], 1, m![1 # 32, J]>(0))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(t.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, J]>(0));
    // Written out: a loop runs on the chip as one, and the plan leaves about as long as its passes empty after it.
    prefetch(device, 0);
    each_row!(r, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15, power_step(device, &step, &mut t, r));
    prefetch(device, 1);
    each_row!(r, 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31, power_step(device, &step, &mut t, r));
    let kk = gram_b16(device, &k8, &keys);
    let qk = gram_b16(device, &q8, &keys);
    let tv = square_vrf(device, &t);
    // The outputs' factors.
    let upto = mask(device, &masks, 2);
    device
        .main
        .begin(qk.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &upto)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit_view(square_mut(&mut coefs, 32));
    drop(upto);
    // The triangular matrix: `-b_r t[r, j] (k_r . k_j)` below the diagonal, ones on it.
    let bv = rows_vrf(device, &b);
    let scaled: T<BSl, Square> = device
        .main
        .begin(kk.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &bv)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(tv);
    drop(bv);
    let below = mask(device, &masks, 0);
    let unit = mask(device, &masks, 3);
    let lower: T<BSl, Square> = device
        .main
        .begin(scaled.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &below)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &unit)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(below);
    drop(unit);
    // Its inverse by rows: row r starts as the unit row, which the diagonal's one picks up.
    device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # 4, GRows, J]>(3))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(square_mut(&mut coefs, 0));
    prefetch(device, 2);
    each_row!(r, 1 2 3 4 5 6 7 8 9 10 11 12, inverse_step(device, &lower, &mut coefs, r));
    prefetch(device, 3);
    each_row!(r, 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31, inverse_step(device, &lower, &mut coefs, r));
    // `p_r = g_0 t[r, 0]`.
    let g0: V<BSl, One> = device
        .sub
        .begin(g.view().tile::<m![GRows], 1, m![1 # 32]>(0))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    // SAFETY: rows by another name.
    let firsts: DmTensorView<'_, f32, Chip, Cl, BSl, m![By8, Eq8, J]> = unsafe { t.view().reshape() };
    let firsts: V<BSl, m![By8, Eq8, { One }]> = device
        .sub
        .begin(firsts.tile::<m![J], 1, m![By8, Eq8, 1 # 32]>(0))
        .fetch::<m![By8, Eq8], One>()
        .collect::<m![By8, Eq8], One>()
        .to_vrf();
    let firsts = pack(device, &unit_b, &firsts);
    let p: T<BSl, m![GRows]> = device
        .main
        .begin(firsts.view())
        .fetch::<m![GRows / 8], m![GRows % 8]>()
        .collect::<m![GRows / 8], m![GRows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows / 4], m![GRows % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g0)
        .vector_widen_concat::<m![GRows / 8], m![GRows % 8]>()
        .vector_final()
        .commit_trim::<m![GRows % 8]>()
        .commit();
    copy_row(device, p.view(), &mut coefs, P_ROW);
    copy_row(device, b.view(), &mut coefs, B_ROW);
    device
        .main
        .begin(t.view().tile::<m![GRows], 1, m![1 # 32, J]>(31))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRows], 1, m![1 #{!} 68, J]>(E_ROW));
    coefs.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// [`gdn_block_coefs_b16`] keeps its name, arguments and passes; its body moved to
/// [`gdn_block_coefs_b16_body`] so [`super::qwen4_gdn_join::gdn_recur_joined`] shares it.
#[device(chip = 1)]
pub fn gdn_block_coefs_b16(
    device: &mut Device,
    query: &KeyChunk16,
    key: &KeyChunk16,
    gates: &PreparedGateChunk,
    masks: &BlockMasks,
    out: &mut BlockCoefs,
) {
    gdn_block_coefs_b16_body(device, query, key, gates, masks, out, |_, _| {});
}

/// The block recurrence with the products on the contraction engine, against the vector engine's
/// (innergate, 2026-12-27). Random state, values, BF16-rounded keys and queries and random gates;
/// the coefficients from the real [`gdn_block_coefs`]. Each kernel warms up twice on its own state
/// copy, and the state is uploaded again before every counted run.
pub async fn mx_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, pending};
    use super::qwen4_gdn_block::{block_masks, gdn_block_coefs, gdn_recur_blocks};
    use furiosa_opt_std::runtime::launch;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |count: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = 2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0;
                scale * v
            })
            .collect()
    };
    let n_state = Vg::SIZE * Kh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE;
    let n_key = PGroup4::SIZE * Vg::SIZE * Kh::SIZE * GRows::SIZE * Kd::SIZE;
    let n_val = PGroup4::SIZE * Kh::SIZE * Vg::SIZE * Vc::SIZE * GRows::SIZE * Vr::SIZE;
    let n_gate = PGroup4::SIZE * Kh::SIZE * Vg::SIZE * GRows::SIZE * Gab::SIZE;

    // The keys and queries rounded to BF16 on the host: the new kernel takes the BF16, the old the
    // same values widened back to FP32.
    let unit = |rows: Vec<f32>| -> Vec<bf16> {
        rows.chunks(Kd::SIZE)
            .flat_map(|row| {
                let length = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                row.iter().map(move |v| bf16::from_f32(v / length)).collect::<Vec<_>>()
            })
            .collect()
    };
    let key_bf16: Vec<bf16> = unit(random(n_key, 1.0));
    let key_f32: Vec<f32> = key_bf16.iter().map(|b| b.to_f32()).collect();
    let query_bf16: Vec<bf16> = unit(random(n_key, 1.0));
    let query_f32: Vec<f32> = query_bf16.iter().map(|b| b.to_f32()).collect();
    let state_init = random(n_state, 1.0);
    let value = random(n_val, 1.0);
    // Decay and write gates between 0 and 1.
    let gates: Vec<f32> = random(n_gate, 0.5).iter().map(|v| 0.5 + v).collect();
    let masks = block_masks();

    macro_rules! up {
        ($t:ty, $s:ty, $e:ty, $values:expr) => {{
            let t: $t = HostTensor::<$s, $e>::from_vec($values)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    let query32 = up!(PreparedKeyChunk, f32, m![PGroup4, Vg, Kh, GRows, Kd], query_f32);
    let key32 = up!(PreparedKeyChunk, f32, m![PGroup4, Vg, Kh, GRows, Kd], key_f32);
    let query16 = up!(KeyChunk16, bf16, m![PGroup4, Vg, Kh, GRows, Kd], query_bf16);
    let key16 = up!(KeyChunk16, bf16, m![PGroup4, Vg, Kh, GRows, Kd], key_bf16);
    let value_t = up!(PreparedValueChunk, f32, m![PGroup4, Kh, Vg, Vc, GRows, Vr], value);
    let gates_t = up!(PreparedGateChunk, f32, m![PGroup4, Kh, Vg, GRows, Gab], gates);
    let masks_t = up!(BlockMasks, f32, m![Masks, GRows, J], masks);

    let mut coefs: BlockCoefs = HbmTensor::alloc(device).map_err(other)?;
    let mut coefs_b16: BlockCoefs = HbmTensor::alloc(device).map_err(other)?;
    let mut out_old: OutputChunkT = HbmTensor::alloc(device).map_err(other)?;
    let mut out_new: OutputChunkT = HbmTensor::alloc(device).map_err(other)?;
    let mut state_old: State = HbmTensor::alloc(device).map_err(other)?;
    let mut state_new: State = HbmTensor::alloc(device).map_err(other)?;

    macro_rules! put_state {
        ($tensor:expr) => {{
            (HostTensor::<f32, m![Vg, Kh, Vc, Kd, Vr]>::from_vec(state_init.clone())
                .to_hbm::<Chip, m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma))
                .output($tensor)
                .await
                .map_err(other)?;
        }};
    }

    launch(gdn_block_coefs, (&mut *device, &query32, &key32, &gates_t, &masks_t, &mut coefs))
        .await
        .map_err(other)?;
    launch(gdn_block_coefs_b16, (&mut *device, &query16, &key16, &gates_t, &masks_t, &mut coefs_b16))
        .await
        .map_err(other)?;
    // Each kernel twice before anything counts, each on its own copy of the state.
    for _ in 0..2 {
        launch(gdn_recur_blocks, (&mut *device, &mut state_old, &query32, &key32, &value_t, &coefs, &mut out_old))
            .await
            .map_err(other)?;
        launch(gdn_recur_blocks_mx, (&mut *device, &mut state_new, &query16, &key16, &value_t, &coefs, &mut out_new))
            .await
            .map_err(other)?;
    }
    // The counted run: the state uploaded again, one run of each, then the comparison.
    put_state!(&mut state_old);
    launch(gdn_recur_blocks, (&mut *device, &mut state_old, &query32, &key32, &value_t, &coefs, &mut out_old))
        .await
        .map_err(other)?;
    put_state!(&mut state_new);
    launch(gdn_recur_blocks_mx, (&mut *device, &mut state_new, &query16, &key16, &value_t, &coefs, &mut out_new))
        .await
        .map_err(other)?;

    let out_old_f: Vec<f32> = out_old
        .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let out_new_f: Vec<f32> = out_new
        .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let state_old_f: Vec<f32> = state_old
        .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let state_new_f: Vec<f32> = state_new
        .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    let mut report: Vec<(String, f64)> = Vec::new();
    let cmp = |old: &[f32], new: &[f32]| {
        let sq_diff: f64 = old
            .iter()
            .zip(new)
            .map(|(o, nn)| { let d = f64::from(nn - o); d * d })
            .sum();
        let sq_old: f64 = old.iter().map(|o| f64::from(*o) * f64::from(*o)).sum();
        let ratio = if sq_old > 0.0 { (sq_diff / sq_old).sqrt() } else { 0.0 };
        let nonfinite = new.iter().filter(|v| !v.is_finite()).count();
        let largest_new = new.iter().fold(0f32, |m, v| m.max(v.abs()));
        let largest_old = old.iter().fold(0f32, |m, v| m.max(v.abs()));
        (ratio, nonfinite, largest_new, largest_old)
    };
    let (ratio, nonfinite, largest_new, largest_old) = cmp(&out_old_f, &out_new_f);
    report.push(("outputs rms diff / rms old".into(), ratio));
    report.push(("outputs non-finite".into(), nonfinite as f64));
    report.push(("outputs largest new".into(), f64::from(largest_new)));
    report.push(("outputs largest old".into(), f64::from(largest_old)));
    let (ratio, nonfinite, largest_new, largest_old) = cmp(&state_old_f, &state_new_f);
    report.push(("state rms diff / rms old".into(), ratio));
    report.push(("state non-finite".into(), nonfinite as f64));
    report.push(("state largest new".into(), f64::from(largest_new)));
    report.push(("state largest old".into(), f64::from(largest_old)));

    // The coefficients: BF16 keys and queries against the same values in FP32.
    let coefs_old_f: Vec<f32> = coefs
        .to_host::<m![PGroup4, Vg, Kh, CRows, J]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let coefs_new_f: Vec<f32> = coefs_b16
        .to_host::<m![PGroup4, Vg, Kh, CRows, J]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    // By part: the inverse, the outputs' factors, `p`, `b`, `t[31]`; row 67 is padding no kernel writes.
    for (name, rows) in [
        ("coefs inverse", 0..32),
        ("coefs outputs", 32..64),
        ("coefs p b t", P_ROW..E_ROW + 1),
        ("coefs unwritten row", E_ROW + 1..CRows::SIZE),
    ] {
        let part = |all: &[f32]| -> Vec<f32> {
            all.chunks(CRows::SIZE * J::SIZE)
                .flat_map(|block| block[rows.start * J::SIZE..rows.end * J::SIZE].to_vec())
                .collect()
        };
        let (old, new) = (part(&coefs_old_f), part(&coefs_new_f));
        let (ratio, nonfinite, _, _) = cmp(&old, &new);
        let largest = old.iter().zip(&new).map(|(o, nn)| f64::from((nn - o).abs())).fold(0.0, f64::max);
        report.push((format!("{name} rms diff / rms old"), ratio));
        report.push((format!("{name} largest diff"), largest));
        report.push((format!("{name} non-finite"), nonfinite as f64));
    }

    // Microseconds a launch over n launches of each, the state uploaded again before the run.
    put_state!(&mut state_old);
    let t = std::time::Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        work.push(pending(
            launch(gdn_recur_blocks, (&mut *device, &mut state_old, &query32, &key32, &value_t, &coefs, &mut out_old))
                .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    put_state!(&mut state_new);
    let t = std::time::Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        work.push(pending(
            launch(gdn_recur_blocks_mx, (&mut *device, &mut state_new, &query16, &key16, &value_t, &coefs, &mut out_new))
                .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));

    // The two coefficient kernels, each twice before it counts.
    for _ in 0..2 {
        launch(gdn_block_coefs, (&mut *device, &query32, &key32, &gates_t, &masks_t, &mut coefs))
            .await
            .map_err(other)?;
        launch(gdn_block_coefs_b16, (&mut *device, &query16, &key16, &gates_t, &masks_t, &mut coefs_b16))
            .await
            .map_err(other)?;
    }
    let t = std::time::Instant::now();
    for _ in 0..n {
        launch(gdn_block_coefs, (&mut *device, &query32, &key32, &gates_t, &masks_t, &mut coefs))
            .await
            .map_err(other)?;
    }
    report.push(("coefs old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    let t = std::time::Instant::now();
    for _ in 0..n {
        launch(gdn_block_coefs_b16, (&mut *device, &query16, &key16, &gates_t, &masks_t, &mut coefs_b16))
            .await
            .map_err(other)?;
    }
    report.push(("coefs new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}
