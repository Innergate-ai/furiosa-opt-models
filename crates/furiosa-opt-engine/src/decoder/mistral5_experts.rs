//! NemoChonk (Mistral 5)'s 4-bit experts (innergate, 2026-12-29): one kernel, four passes of 16 blocks, a block being
//! 8 rows of one expert.
//!
//! An expert has `w1` [4096 out, 768 in] and `w2` [768 out, 4096 in], `f4e2m1` codes with one `f8e4m3` scale per 16
//! inputs in a row of an output, and two FP32 gains. For a row `x`: `h = x w1^T g1`, `t = bf16(tanh(h / 16))`,
//! `a = bf16((16 max(t, 0))^2)`, `y = bf16(a w2^T g2)`; the sums are FP32.
//!
//! A pass holds 8 blocks a cluster, 32 slices a block, `Part` innermost. Slice `Part` holds 128 of the 4,096 middle
//! values: `w1`'s outputs and `w2`'s inputs, so nothing moves between the two. The codes go to the contraction through
//! the fetch's table and each 16-input sum takes its scale after it, as Furiosa's tiled `output` projection
//! (`furiosa-opt-models`, `ops/linear/nvfp4/tiled/output.rs`, Apache-2.0) does: no pass restores weights. The 32
//! slices' sums over `Part` meet eight outputs a slice. No slice axis has the 3 of 768 = 3 x 256.

use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Blk = 16, Part = 32, Row = 8, In = 768, MidPart = 128, Out = 768, Two = 2, Eight = 8, Pass = 4, UGrp = 2, User = 8, Expert = 512, Tok = 16];

pub(super) type Chip = m![1];
pub(super) type Cl = m![Blk / 8];
pub(super) type Sl = m![Blk % 8, Part];
/// The slices that hold eight outputs each of a block's sums.
pub(super) type OutSl = m![Blk % 8, Out % 256 / 8];
pub(super) type Dm<D, E> = DmTensor<D, Chip, Cl, Sl, E>;

/// An expert's bytes lie across its 32 slices in runs of 3 to 4 KB, one offset an expert: a gather with an offset a
/// slice and its 48 KB in one run counts 42,267 cycles, this 25,000 (`mistral5_loads.rs`).
pub type W1Codes = HbmTensor<f4e2m1, Chip, m![Expert, MidPart / 8, Part, MidPart % 8, In]>;
pub type W1Scales = HbmTensor<f8e4m3, Chip, m![Expert, MidPart / 64, Part, MidPart % 64, In / 16]>;
pub type W2Codes = HbmTensor<f4e2m1, Chip, m![Expert, Out / 64, Part, Out % 64, MidPart]>;
pub type W2Scales = HbmTensor<f8e4m3, Chip, m![Expert, Out / 384, Part, Out % 384, MidPart / 16]>;
/// `g1` and `g2`, each eight times.
pub type Gains = HbmTensor<f32, Chip, m![Expert, Two, Eight]>;
/// Every block's byte offset into one of the bank's tensors.
pub type Offsets = HbmTensor<i32, Chip, m![Blk]>;
/// Every slice's byte offset into the gains.
pub type GainOffsets = HbmTensor<i32, Chip, m![Blk, Part]>;
/// The users' rows.
pub type Latent = HbmTensor<bf16, Chip, m![Tok, In]>;
/// The byte offset in `Latent` of each block's 8 rows.
pub type RowOffsets = HbmTensor<i32, Chip, m![Blk, Row]>;
/// What each of 16 users takes of each place (a pass and a row) of a block: its pick's weight, or 0.
pub type PlaceWeights = HbmTensor<bf16, Chip, m![Blk, UGrp, User, Pass, Row]>;
/// The users' sums over the places of `Blk`, FP32: a launch's result is their sum over the 16 of `Blk`. A slice writes
/// 1,536 bytes in a row.
pub type Partial = HbmTensor<f32, Chip, m![Blk, Out % 256 / 8, UGrp, User, Out / 256, Out % 8]>;
type Rounded = DmTensor<bf16, Chip, Cl, OutSl, m![Out / 256, Out % 8, Pass, Row]>;
type Sums = DmTensor<f32, Chip, Cl, OutSl, m![Out / 256, Out % 8, Row]>;

/// A block's 8 rows in all its 32 slices, a row a lane.
fn load_rows(device: &mut Device, latent: &Latent, rows: &RowOffsets) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Blk % 8, Row, In % 256 / 64], m![In / 256, In % 64]> =
        latent.gather::<m![Tok], m![In]>().by_byte_offsets(rows).to_dm(&mut device.tdma);
    let spread: Dm<bf16, m![Row, In]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256, In % 64 / 16], m![In % 16]>()
        .switch::<Sl, m![In / 256, In % 64 / 16, Row, In % 256 / 64]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, In % 64 / 16, Row, In % 256 / 64], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit();
    device
        .sub
        .begin(spread.view())
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// `w1`'s outputs `32 tile ..`, FP32 sums before the gain.
fn up_tile(
    device: &mut Device,
    codes: &UpCodes,
    scales: &Dm<f8e4m3, m![MidPart, In / 16]>,
    rows: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]>,
    h: &mut Dm<f32, m![Row, MidPart]>,
    tile: usize,
) {
    let scales: VrfTensor<f32, Chip, Cl, Sl, m![MidPart % 32, In / 16]> = device
        .sub
        .begin(scales.view().tile::<m![MidPart / 32], 1, m![MidPart % 32 # 128, In / 16]>(tile))
        .fetch::<m![MidPart % 32, In / 128], m![In / 16 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![MidPart % 32, In / 128], m![In / 16 % 8]>()
        .to_vrf();
    device
        .main
        .begin(codes.view())
        .fetch::<m![MidPart % 32, In / 64], m![In % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![MidPart % 32, In / 16], m![In % 16]>()
        .contract_outer::<m![MidPart % 32, In / 16], m![In % 16], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![MidPart % 32, In / 16]>()
        .contract_lane::<m![MidPart % 32, In / 16], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![MidPart % 32, In / 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<In, m![MidPart % 32, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![MidPart % 32], m![Row]>()
        .vector_final()
        .transpose::<m![MidPart % 32 / 2, Row], m![MidPart % 2 # 8]>()
        .commit_trim::<m![MidPart % 2]>()
        .commit_view(h.view_mut().tile::<m![MidPart / 32], 1, m![Row, MidPart % 32 #{!} 128]>(tile));
}

/// `a` of `h`, a row a lane.
fn activate(
    device: &mut Device,
    h: &Dm<f32, m![Row, MidPart]>,
    gains: &Dm<f32, m![Two, Eight]>,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![MidPart]> {
    // SAFETY: eight equal values, read as one that every lane takes.
    let gains = unsafe { gains.view().reshape::<Chip, Cl, Sl, m![Two, 1 # 8]>() };
    let gain: VrfTensor<f32, Chip, Cl, Sl, m![1 # 8]> = device
        .sub
        .begin(gains.tile::<m![Two], 1, m![1 # 2, 1 # 8]>(0))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let t: Dm<bf16, m![Row, MidPart]> = device
        .main
        .begin(h.view())
        .fetch::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .collect::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row, MidPart / 4], m![MidPart % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.0625f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_concat::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![MidPart % 8 # 16]>()
        .commit_trim::<m![MidPart % 8]>()
        .commit();
    let a: Dm<bf16, m![Row, MidPart]> = device
        .main
        .begin(t.view())
        .fetch::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row, MidPart / 4], m![MidPart % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 256.0f32)
        .vector_widen_concat::<m![Row, MidPart / 8], m![MidPart % 8]>()
        .vector_final()
        .cast::<bf16, m![MidPart % 8 # 16]>()
        .commit_trim::<m![MidPart % 8]>()
        .commit();
    device
        .sub
        .begin(a.view())
        .fetch::<m![Row, MidPart / 16], m![MidPart % 16]>()
        .collect::<m![Row, MidPart / 16], m![MidPart % 16]>()
        .to_trf()
}

/// `w2`'s outputs `256 tile ..`, summed over the block's slices, before the gain.
fn down_tile(
    device: &mut Device,
    codes: &DownCodes,
    scales: &Dm<f8e4m3, m![Out, MidPart / 16]>,
    a: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![MidPart]>,
    y: &mut Sums,
    tile: usize,
) {
    let scales: VrfTensor<f32, Chip, Cl, Sl, m![Out % 256, MidPart / 16]> = device
        .sub
        .begin(scales.view().tile::<m![Out / 256], 1, m![Out % 256 # 768, MidPart / 16]>(tile))
        .fetch::<m![Out % 256], m![MidPart / 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Out % 256], m![MidPart / 16]>()
        .to_vrf();
    device
        .main
        .begin(codes.view())
        .fetch::<m![Out % 256, MidPart / 64], m![MidPart % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Out % 256, MidPart / 16], m![MidPart % 16]>()
        .contract_outer::<m![Out % 256, MidPart / 16], m![MidPart % 16], _, _, _>(a)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out % 256, MidPart / 16]>()
        .contract_lane::<m![Out % 256, MidPart / 16], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out % 256, MidPart / 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<MidPart, m![Out % 256, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Out % 256], m![Row]>()
        .vector_inter_slice_reduce::<OutSl, m![Out % 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Row]>()
        .commit_view(y.view_mut().tile::<m![Out / 256], 1, m![1 #{!} 3, Out % 8, Row]>(tile));
}

/// The gain and the one rounding.
fn round(device: &mut Device, y: &Sums, gains: &Dm<f32, m![Two, Eight]>, out: &mut Rounded, pass: usize) {
    // SAFETY: a block's 32 slices hold the same gains, eight equal values each: the slice axis changes its name, and
    // the values are read as one that every lane takes.
    let gains = unsafe { gains.view().reshape::<Chip, Cl, OutSl, m![Two, 1 # 8]>() };
    let gain: VrfTensor<f32, Chip, Cl, OutSl, m![1 # 8]> = device
        .sub
        .begin(gains.tile::<m![Two], 1, m![1 # 2, 1 # 8]>(1))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Out / 256, Out % 8], m![Row]>()
        .collect::<m![Out / 256, Out % 8], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out / 256, Out % 8, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_widen_concat::<m![Out / 256, Out % 8], m![Row]>()
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .commit_trim::<m![Row]>()
        .commit_view(out.view_mut().tile::<m![Pass], 1, m![Out / 256, Out % 8, 1 #{!} 4, Row]>(pass));
}

/// Eight users' sums over a slice's 32 places.
fn combine(
    device: &mut Device,
    y: &Rounded,
    weights: &Dm<bf16, m![UGrp, User, Pass, Row]>,
    out: &mut DmTensor<f32, Chip, Cl, OutSl, m![UGrp, User, Out / 256, Out % 8]>,
    group: usize,
) {
    // SAFETY: a block's 32 slices hold the same weights: the slice axis changes its name.
    let weights = unsafe { weights.view().reshape::<Chip, Cl, OutSl, m![UGrp, User, Pass, Row]>() };
    let lanes: TrfTensor<bf16, Chip, Cl, OutSl, m![User], m![Pass, Row]> = device
        .sub
        .begin(weights.tile::<m![UGrp], 1, m![1 # 2, User, Pass, Row]>(group))
        .fetch::<m![User, Pass / 2], m![Pass % 2, Row]>()
        .collect::<m![User, Pass / 2], m![Pass % 2, Row]>()
        .to_trf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Out / 256, Out % 8, Pass / 2], m![Pass % 2, Row]>()
        .collect::<m![Out / 256, Out % 8, Pass / 2], m![Pass % 2, Row]>()
        .contract_outer::<m![Out / 256, Out % 8], m![Pass, Row], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out / 256, Out % 8]>()
        .contract_lane::<m![Out / 256, Out % 8], m![User]>(LaneMode::Interleaved)
        .transpose::<m![Out / 256, Out % 8 / 2, User], m![Out % 2 # 8]>()
        .commit_trim::<m![Out % 2]>()
        .commit_view(out.view_mut().tile::<m![UGrp], 1, m![1 #{!} 2, User, Out / 256, Out % 8]>(group));
}

/// The bank.
pub(super) type Bank<'a> = (&'a W1Codes, &'a W1Scales, &'a W2Codes, &'a W2Scales, &'a Gains);
/// A pass's byte offsets in `w1`, its scales, `w2`, its scales and the gains.
pub(super) type Tables<'a> = (&'a Offsets, &'a Offsets, &'a Offsets, &'a Offsets, &'a GainOffsets);
pub(super) type UpScales = Dm<f8e4m3, m![MidPart, In / 16]>;
pub(super) type DownScales = Dm<f8e4m3, m![Out, MidPart / 16]>;
/// The codes of one tile.
pub(super) type UpCodes = Dm<f4e2m1, m![MidPart % 32, In]>;
pub(super) type DownCodes = Dm<f4e2m1, m![Out % 256, MidPart]>;

pub(super) fn up_scales(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>) -> UpScales {
    bank.1.gather::<m![Expert], m![MidPart / 64, Part, MidPart % 64, In / 16]>().by_byte_offsets(at.1).to_dm(&mut device.tdma)
}

pub(super) fn up_codes(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>, tile: usize) -> UpCodes {
    bank.0
        .view()
        .tile::<m![MidPart / 32], 1, m![Expert, MidPart / 32 = 1 # 4, MidPart / 8 % 4, Part, MidPart % 8, In]>(tile)
        .gather::<m![Expert], m![MidPart / 32 = 1 # 4, MidPart / 8 % 4, Part, MidPart % 8, In]>()
        .by_byte_offsets(at.0)
        .to_dm(&mut device.tdma)
}

pub(super) fn down_scales(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>) -> DownScales {
    bank.3.gather::<m![Expert], m![Out / 384, Part, Out % 384, MidPart / 16]>().by_byte_offsets(at.3).to_dm(&mut device.tdma)
}

pub(super) fn down_codes(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>, tile: usize) -> DownCodes {
    bank.2
        .view()
        .tile::<m![Out / 256], 1, m![Expert, Out / 256 = 1 # 3, Out / 64 % 4, Part, Out % 64, MidPart]>(tile)
        .gather::<m![Expert], m![Out / 256 = 1 # 3, Out / 64 % 4, Part, Out % 64, MidPart]>()
        .by_byte_offsets(at.2)
        .to_dm(&mut device.tdma)
}

/// A pass's offsets (`Tables`) and rows.
type PassIn<'a> = (&'a Offsets, &'a Offsets, &'a Offsets, &'a Offsets, &'a GainOffsets, &'a RowOffsets);

/// A pass from its first tile's codes on; `$next` is written before the last `w2` tile and `$first` after it: the next
/// pass's scales and first codes.
macro_rules! pass {
    ($device:ident, $bank:ident, $at:ident, $latent:ident, $rows:expr, $gain:ident, $scales:ident, $codes:ident, $rounded:ident, $($i:literal)+, {$($next:tt)*}, {$($first:tt)*}) => {
        let lanes = load_rows($device, $latent, $rows);
        let mut h: Dm<f32, m![Row, MidPart]> = DmTensor::new();
        up_tile($device, &$codes, &$scales, &lanes, &mut h, 0);
        let u1 = up_codes($device, &$bank, &$at, 1);
        let u2 = up_codes($device, &$bank, &$at, 2);
        up_tile($device, &u1, &$scales, &lanes, &mut h, 1);
        let u3 = up_codes($device, &$bank, &$at, 3);
        up_tile($device, &u2, &$scales, &lanes, &mut h, 2);
        let down = down_scales($device, &$bank, &$at);
        up_tile($device, &u3, &$scales, &lanes, &mut h, 3);
        let d0 = down_codes($device, &$bank, &$at, 0);
        let a = activate($device, &h, &$gain);
        let d1 = down_codes($device, &$bank, &$at, 1);
        let mut y: Sums = DmTensor::new();
        down_tile($device, &d0, &down, &a, &mut y, 0);
        let d2 = down_codes($device, &$bank, &$at, 2);
        down_tile($device, &d1, &down, &a, &mut y, 1);
        $($next)*
        down_tile($device, &d2, &down, &a, &mut y, 2);
        $($first)*
        $(round($device, &y, &$gain, &mut $rounded, $i);)+
    };
}

pub(super) fn gain(device: &mut Device, gains: &Gains, at: &GainOffsets) -> Dm<f32, m![Two, Eight]> {
    gains.gather::<m![Expert], m![Two, Eight]>().by_byte_offsets(at).to_dm(&mut device.tdma)
}

/// The users' sums over the places, stored.
fn finish(device: &mut Device, rounded: &Rounded, places: &PlaceWeights, at_places: &GainOffsets, out: &mut Partial) {
    let weights: Dm<bf16, m![UGrp, User, Pass, Row]> =
        places.gather::<m![Blk], m![UGrp, User, Pass, Row]>().by_byte_offsets(at_places).to_dm(&mut device.tdma);
    let mut sums: DmTensor<f32, Chip, Cl, OutSl, m![UGrp, User, Out / 256, Out % 8]> = DmTensor::new();
    combine(device, rounded, &weights, &mut sums, 0);
    combine(device, rounded, &weights, &mut sums, 1);
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Four passes of 16 blocks. Each tile's codes load beside the tile before: a load overlaps only the pass written just
/// before it, so the loads are cut as the passes are.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts16x4(
    device: &mut Device,
    w1: &W1Codes,
    s1: &W1Scales,
    w2: &W2Codes,
    s2: &W2Scales,
    gains: &Gains,
    latent: &Latent,
    p0: PassIn<'_>,
    p1: PassIn<'_>,
    p2: PassIn<'_>,
    p3: PassIn<'_>,
    places: &PlaceWeights,
    at_places: &GainOffsets,
    out: &mut Partial,
) {
    let bank = (w1, s1, w2, s2, gains);
    let at0 = (p0.0, p0.1, p0.2, p0.3, p0.4);
    let g0 = gain(device, gains, p0.4);
    let at1 = (p1.0, p1.1, p1.2, p1.3, p1.4);
    let g1 = gain(device, gains, p1.4);
    let at2 = (p2.0, p2.1, p2.2, p2.3, p2.4);
    let g2 = gain(device, gains, p2.4);
    let at3 = (p3.0, p3.1, p3.2, p3.3, p3.4);
    let g3 = gain(device, gains, p3.4);
    let mut rounded: Rounded = DmTensor::new();
    let us0 = up_scales(device, &bank, &at0);
    let uc0 = up_codes(device, &bank, &at0, 0);
    pass!(device, bank, at0, latent, p0.5, g0, us0, uc0, rounded, 0, {let us1 = up_scales(device, &bank, &at1);}, {let uc1 = up_codes(device, &bank, &at1, 0);});
    pass!(device, bank, at1, latent, p1.5, g1, us1, uc1, rounded, 1, {let us2 = up_scales(device, &bank, &at2);}, {let uc2 = up_codes(device, &bank, &at2, 0);});
    pass!(device, bank, at2, latent, p2.5, g2, us2, uc2, rounded, 2, {let us3 = up_scales(device, &bank, &at3);}, {let uc3 = up_codes(device, &bank, &at3, 0);});
    pass!(device, bank, at3, latent, p3.5, g3, us3, uc3, rounded, 3, {}, {});
    finish(device, &rounded, places, at_places, out);
}

/// `experts16x4` for a launch's first 16 blocks alone. The other passes' places take this pass's values, which are
/// finite; the host's weights there are 0.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts16x1(
    device: &mut Device,
    w1: &W1Codes,
    s1: &W1Scales,
    w2: &W2Codes,
    s2: &W2Scales,
    gains: &Gains,
    latent: &Latent,
    p0: PassIn<'_>,
    places: &PlaceWeights,
    at_places: &GainOffsets,
    out: &mut Partial,
) {
    let bank = (w1, s1, w2, s2, gains);
    let at0 = (p0.0, p0.1, p0.2, p0.3, p0.4);
    let g0 = gain(device, gains, p0.4);
    let mut rounded: Rounded = DmTensor::new();
    let us0 = up_scales(device, &bank, &at0);
    let uc0 = up_codes(device, &bank, &at0, 0);
    pass!(device, bank, at0, latent, p0.5, g0, us0, uc0, rounded, 0 1 2 3, {}, {});
    finish(device, &rounded, places, at_places, out);
}

/// As `experts16x1` for 32 blocks.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts16x2(
    device: &mut Device,
    w1: &W1Codes,
    s1: &W1Scales,
    w2: &W2Codes,
    s2: &W2Scales,
    gains: &Gains,
    latent: &Latent,
    p0: PassIn<'_>,
    p1: PassIn<'_>,
    places: &PlaceWeights,
    at_places: &GainOffsets,
    out: &mut Partial,
) {
    let bank = (w1, s1, w2, s2, gains);
    let at0 = (p0.0, p0.1, p0.2, p0.3, p0.4);
    let g0 = gain(device, gains, p0.4);
    let at1 = (p1.0, p1.1, p1.2, p1.3, p1.4);
    let g1 = gain(device, gains, p1.4);
    let mut rounded: Rounded = DmTensor::new();
    let us0 = up_scales(device, &bank, &at0);
    let uc0 = up_codes(device, &bank, &at0, 0);
    pass!(device, bank, at0, latent, p0.5, g0, us0, uc0, rounded, 0 2, {let us1 = up_scales(device, &bank, &at1);}, {let uc1 = up_codes(device, &bank, &at1, 0);});
    pass!(device, bank, at1, latent, p1.5, g1, us1, uc1, rounded, 1 3, {}, {});
    finish(device, &rounded, places, at_places, out);
}

pub(super) async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// The byte offsets of a pass's `experts` of `bytes` each, for `copies` readers a block.
pub(super) async fn offsets<A: M>(device: &mut Device, experts: &[usize], bytes: usize, copies: usize) -> io::Result<HbmTensor<i32, Chip, A>> {
    put(device, experts.iter().flat_map(|&e| std::iter::repeat_n((e * bytes) as i32, copies)).collect()).await
}

/// `values` of [expert, part, `piece`] as the bank holds them: [expert, run, part, `run`].
pub(super) fn lay<D: Copy>(values: &[D], piece: usize, run: usize) -> Vec<D> {
    let mut laid = Vec::with_capacity(values.len());
    for expert in values.chunks_exact(Part::SIZE * piece) {
        for at in (0..piece).step_by(run) {
            expert.chunks_exact(piece).for_each(|part| laid.extend_from_slice(&part[at..at + run]));
        }
    }
    laid
}

/// Random experts and rows, all passes against the host's f64 sums with the kernel's two BF16 roundings: the largest
/// error over its row's root mean square, the values off by more than |y| / 128 + rms / 256, and the median
/// microseconds of launches 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (mid, inp, outs) = (Part::SIZE * MidPart::SIZE, In::SIZE, Out::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 32
    };
    // 32 random experts, 16 times over; a block's expert comes from anywhere in the bank.
    const MADE: usize = 32;
    let times = Expert::SIZE / MADE;
    let count = MADE * mid * inp;
    let codes1: Vec<f4e2m1> = (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect();
    let codes2: Vec<f4e2m1> = (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect();
    let mut scale = || f8e4m3::from_f32(1.0 / (1u32 << (next() % 7)) as f32);
    let scales1: Vec<f8e4m3> = (0..count / 16).map(|_| scale()).collect();
    let scales2: Vec<f8e4m3> = (0..count / 16).map(|_| scale()).collect();
    let mut gains = vec![0f32; MADE * 16];
    for e in 0..MADE {
        gains[e * 16..][..8].fill(0.5 + (next() % 1024) as f32 / 1024.0);
        gains[e * 16 + 8..][..8].fill(0.01 + (next() % 1024) as f32 / 65536.0);
    }
    // Expert 7 twice in the first pass; every pass in another order.
    let mut picked: [Vec<usize>; 4] =
        std::array::from_fn(|p| (0..16).map(|b| (b * [5, 3, 7, 11][p] + [2, 31, 9, 20][p]) % MADE + (b * 7 + p) % times * MADE).collect());
    (picked[0][3], picked[0][12]) = (7, 7);
    let latent: Vec<bf16> =
        (0..Tok::SIZE * inp).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    let toks: [Vec<usize>; 4] =
        std::array::from_fn(|_| (0..Blk::SIZE * Row::SIZE).map(|_| next() as usize % Tok::SIZE).collect());
    let rows: Vec<Vec<bf16>> =
        toks.iter().map(|toks| toks.iter().flat_map(|&t| &latent[t * inp..][..inp]).copied().collect()).collect();

    let piece = MidPart::SIZE * inp;
    let w1: W1Codes = put(device, lay(&codes1, piece, 8 * inp).repeat(times)).await?;
    let s1: W1Scales = put(device, lay(&scales1, piece / 16, 64 * inp / 16).repeat(times)).await?;
    let w2: W2Codes = put(device, lay(&codes2, piece, 64 * MidPart::SIZE).repeat(times)).await?;
    let s2: W2Scales = put(device, lay(&scales2, piece / 16, 384 * MidPart::SIZE / 16).repeat(times)).await?;
    let g: Gains = put(device, gains.repeat(times)).await?;
    let mut tables = Vec::new();
    for experts in &picked {
        let codes = Part::SIZE * piece / 2;
        tables.push((
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 8, 1).await?,
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 8, 1).await?,
            offsets(device, experts, 64, Part::SIZE).await?,
        ));
    }
    let latent: Latent = put(device, latent).await?;
    let mut on_chip: Vec<RowOffsets> = Vec::new();
    for toks in &toks {
        on_chip.push(offsets(device, toks, inp * 2, 1).await?);
    }
    let users = UGrp::SIZE * User::SIZE;
    // Every user takes about half of the places.
    let taken: Vec<bf16> = (0..Blk::SIZE * users * 32)
        .map(|_| bf16::from_f32(if next() % 2 == 0 { 0.0 } else { (next() % 1024) as f32 / 1024.0 }))
        .collect();
    let blocks: Vec<usize> = (0..Blk::SIZE).collect();
    let at_places: GainOffsets = offsets(device, &blocks, users * 32 * 2, Part::SIZE).await?;
    let size = Blk::SIZE * users * outs * 4;
    let buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let pass = |p: usize| {
        let at = &tables[p];
        (&at.0, &at.1, &at.2, &at.3, &at.4, &on_chip[p])
    };
    // The kernels of 4, 2 and 1 passes: the weights they take, their bytes and microseconds.
    let mut runs = Vec::new();
    for passes in [4, 2, 1] {
        let taken: Vec<bf16> = (taken.iter().enumerate())
            .map(|(at, &w)| if at % 32 < passes * Row::SIZE { w } else { bf16::from_f32(0.0) })
            .collect();
        let places: PlaceWeights = put(device, taken.clone()).await?;
        let mut out: Partial = tensor(&buffer)?;
        let mut us = Vec::new();
        for _ in 0..10 {
            let started = std::time::Instant::now();
            let (device, out) = (&mut *device, &mut out);
            match passes {
                1 => launch(experts16x1, (device, &w1, &s1, &w2, &s2, &g, &latent, pass(0), &places, &at_places, out)).await,
                2 => {
                    let args = (device, &w1, &s1, &w2, &s2, &g, &latent, pass(0), pass(1), &places, &at_places, out);
                    launch(experts16x2, args).await
                }
                _ => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &g, &latent, pass(0), pass(1), pass(2), pass(3), &places, &at_places,
                        out,
                    );
                    launch(experts16x4, args).await
                }
            }
            .map_err(other)?;
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
        us.remove(0);
        us.sort_by(f64::total_cmp);
        let mut bytes = vec![0u8; size];
        buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
        // The full kernel with the same weights must give the same bits.
        let mut out: Partial = tensor(&buffer)?;
        let args = (
            &mut *device, &w1, &s1, &w2, &s2, &g, &latent, pass(0), pass(1), pass(2), pass(3), &places, &at_places,
            &mut out,
        );
        launch(experts16x4, args).await.map_err(other)?;
        let mut full = vec![0u8; size];
        buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut full).await.map_err(other)?;
        // -0 and 0 are the same value.
        let value = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let differ = bytes.chunks_exact(4).zip(full.chunks_exact(4)).filter(|(a, b)| value(a) != value(b)).count();
        runs.push((passes, taken, bytes, us[4], differ));
    }

    // A block's 8 rows on the host.
    let block = |e: usize, x: &[bf16]| -> Vec<f64> {
        let e = e % MADE;
        let mut want = vec![0f64; Row::SIZE * outs];
        for (x, want) in x.chunks_exact(inp).zip(want.chunks_exact_mut(outs)) {
            let x: Vec<f64> = x.iter().map(|x| f64::from(x.to_f32())).collect();
            for m in 0..mid {
                let at = (e * mid + m) * inp;
                let h: f64 = (0..inp).step_by(16).map(|i| {
                    let sum: f64 = (i..i + 16).map(|i| f64::from(codes1[at + i].to_f32()) * x[i]).sum();
                    sum * f64::from(scales1[(at + i) / 16].to_f32())
                }).sum();
                let t = bf16::from_f32((h * f64::from(gains[e * 16]) / 16.0).tanh() as f32).to_f32().max(0.0);
                let a = f64::from(bf16::from_f32((16.0 * t) * (16.0 * t)).to_f32());
                if a == 0.0 {
                    continue;
                }
                let (part, inside) = (m / MidPart::SIZE, m % MidPart::SIZE);
                for (o, want) in want.iter_mut().enumerate() {
                    let at = ((e * Part::SIZE + part) * outs + o) * MidPart::SIZE + inside;
                    *want += a * f64::from(codes2[at].to_f32()) * f64::from(scales2[at / 16].to_f32());
                }
            }
            // The kernel rounds an expert's outputs before the users' sums.
            want.iter_mut().for_each(|y| *y = f64::from(bf16::from_f32((*y * f64::from(gains[e * 16 + 8])) as f32).to_f32()));
        }
        want
    };
    let mut report = Vec::new();
    let block = &block;
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (picked.iter().flatten().zip(rows.iter().flat_map(|r| r.chunks_exact(Row::SIZE * inp))))
            .map(|(&e, x)| scope.spawn(move || block(e, x)))
            .collect();
        threads.into_iter().map(|t| t.join().expect("a host block")).collect()
    });
    for (passes, taken, bytes, us, differ) in runs {
        let (mut worst, mut off) = (0f64, 0f64);
        for b in 0..Blk::SIZE {
            for u in 0..users {
                let mut sums = vec![0f64; outs];
                for place in 0..32 {
                    let w = f64::from(taken[(b * users + u) * 32 + place].to_f32());
                    let y = &want[place / 8 * Blk::SIZE + b][place % 8 * outs..][..outs];
                    sums.iter_mut().zip(y).for_each(|(sum, y)| *sum += w * y);
                }
                let rms = (sums.iter().map(|y| y * y).sum::<f64>() / outs as f64).sqrt();
                for (o, want) in sums.iter().enumerate() {
                    let at = ((((b * 32 + o % 256 / 8) * users + u) * 3 + o / 256) * 8 + o % 8) * 4;
                    let got = f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                    let error = (f64::from(got) - want).abs();
                    // A NaN counts as wrong.
                    off += f64::from(u8::from(!(error <= rms / 200.0)));
                    worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
                }
            }
        }
        report.push((format!("experts16x{passes} largest error over rms"), worst));
        report.push((format!("experts16x{passes} sums off (of {})", Blk::SIZE * users * outs), off));
        report.push((format!("experts16x{passes} values other than experts16x4's"), differ as f64));
        report.push((format!("experts16x{passes} us, median of 9"), us));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts16x4_matches_the_host() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let report = check(&mut device).await?;
            println!("{report:?}");
            assert!([1, 2, 5, 6, 9, 10].iter().all(|&i| report[i].1 == 0.0), "{report:?}");
            Ok(())
        })
    }
}
