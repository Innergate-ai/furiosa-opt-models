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

use super::qwen4_gdn::{GRows, Kd, Kh, Vc, Vg, Vr};
use super::qwen4_gdn_block::project_state;
use furiosa_opt_std::prelude::*;

axes![MxSide = 2];
type Chip = m![1];
type Cl = m![Vg];
type Sl = m![Kh, Vc];
/// A slice's FP32 tensor.
type Tf<S, E> = DmTensor<f32, Chip, Cl, S, E>;
/// A slice's BF16 tensor.
type Tb<S, E> = DmTensor<bf16, Chip, Cl, S, E>;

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