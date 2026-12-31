//! NemoChonk (Mistral 5)'s 4-bit experts split over two chips (innergate, 2026-12-31): `mistral5_experts` with half of
//! every expert's 4,096 middle values on a chip, so that a pass holds 32 blocks in place of 16 and loads as many bytes.
//! A chip's outputs are its half of the sums: the chips add them up once a layer.

use super::mistral5_experts::{offsets, put};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use rayon::prelude::*;
use std::io;

axes![Blk = 32, Part = 16, Row = 8, In = 768, MidPart = 128, Out = 768, Two = 2, Eight = 8, Pass = 4, UGrp = 4, User = 8, Expert = 512, Tok = 32];

pub(super) type Chip = m![1];
pub(super) type Cl = m![Blk / 16];
pub(super) type Sl = m![Blk % 16, Part];
/// The slices that hold eight outputs each of a block's sums.
pub(super) type OutSl = m![Blk % 16, Out % 256 / 16];
pub(super) type Dm<D, E> = DmTensor<D, Chip, Cl, Sl, E>;

/// An expert's bytes lie across its 32 slices in runs of 3 to 4 KB, one offset an expert: a gather with an offset a
/// slice and its 48 KB in one run counts 42,267 cycles, this 25,000 (`mistral5_loads.rs`).
pub type W1Codes = HbmTensor<f4e2m1, Chip, m![Expert, MidPart / 8, Part, MidPart % 8, In]>;
pub type W1Scales = HbmTensor<f8e4m3, Chip, m![Expert, Part, MidPart, In / 32]>;
pub type W2Codes = HbmTensor<f4e2m1, Chip, m![Expert, Out / 64, Part, Out % 64, MidPart]>;
pub type W2Scales = HbmTensor<f8e4m3, Chip, m![Expert, Part, Out, MidPart / 32]>;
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
pub type Partial = HbmTensor<f32, Chip, m![Blk, Out % 256 / 16, UGrp, User, Out / 256, Out % 16]>;
type Rounded = DmTensor<bf16, Chip, Cl, OutSl, m![Out / 256, Out % 16, Pass, Row]>;
type Sums = DmTensor<f32, Chip, Cl, OutSl, m![Out / 256, Out % 16, Row]>;

/// A block's 8 rows in all its 32 slices, a row a lane.
fn load_rows(device: &mut Device, latent: &Latent, rows: &RowOffsets) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Blk % 16, Row, In % 256 / 128], m![In / 256, In % 128]> =
        latent.gather::<m![Tok], m![In]>().by_byte_offsets(rows).to_dm(&mut device.tdma);
    let spread: Dm<bf16, m![Row, In]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256, In % 128 / 16], m![In % 16]>()
        .switch::<Sl, m![In / 256, In % 128 / 16, Row, In % 256 / 128]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, In % 128 / 16, Row, In % 256 / 128], m![In % 16]>()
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
    scales: &Dm<f8e4m3, m![MidPart, In / 32]>,
    rows: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]>,
    h: &mut Dm<f32, m![Row, MidPart]>,
    tile: usize,
) {
    let scales: VrfTensor<f32, Chip, Cl, Sl, m![MidPart % 32, In / 32]> = device
        .sub
        .begin(scales.view().tile::<m![MidPart / 32], 1, m![MidPart % 32 # 128, In / 32]>(tile))
        .fetch::<m![MidPart % 32, In / 256], m![In / 32 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![MidPart % 32, In / 256], m![In / 32 % 8]>()
        .to_vrf();
    device
        .main
        .begin(codes.view())
        .fetch::<m![MidPart % 32, In / 64], m![In % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![MidPart % 32, In / 16], m![In % 16]>()
        .contract_outer::<m![MidPart % 32, In / 32], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![MidPart % 32, In / 32]>()
        .contract_lane::<m![MidPart % 32, In / 32], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![MidPart % 32, In / 32, Row / 4], m![Row % 4]>()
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
    scales: &Dm<f8e4m3, m![Out, MidPart / 32]>,
    a: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![MidPart]>,
    y: &mut Sums,
    tile: usize,
) {
    let scales: VrfTensor<f32, Chip, Cl, Sl, m![Out % 256, MidPart / 32]> = device
        .sub
        .begin(scales.view().tile::<m![Out / 256], 1, m![Out % 256 # 768, MidPart / 32]>(tile))
        .fetch::<m![Out % 256 / 2], m![Out % 2, MidPart / 32]>()
        .fetch_cast::<f32>()
        .collect::<m![Out % 256 / 2], m![Out % 2, MidPart / 32]>()
        .to_vrf();
    device
        .main
        .begin(codes.view())
        .fetch::<m![Out % 256, MidPart / 64], m![MidPart % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Out % 256, MidPart / 16], m![MidPart % 16]>()
        .contract_outer::<m![Out % 256, MidPart / 32], m![MidPart % 32], _, _, _>(a)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out % 256, MidPart / 32]>()
        .contract_lane::<m![Out % 256, MidPart / 32], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out % 256, MidPart / 32, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<MidPart, m![Out % 256, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Out % 256], m![Row]>()
        .vector_inter_slice_reduce::<OutSl, m![Out % 16]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Row]>()
        .commit_view(y.view_mut().tile::<m![Out / 256], 1, m![1 #{!} 3, Out % 16, Row]>(tile));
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
        .fetch::<m![Out / 256, Out % 16], m![Row]>()
        .collect::<m![Out / 256, Out % 16], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out / 256, Out % 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_widen_concat::<m![Out / 256, Out % 16], m![Row]>()
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .commit_trim::<m![Row]>()
        .commit_view(out.view_mut().tile::<m![Pass], 1, m![Out / 256, Out % 16, 1 #{!} 4, Row]>(pass));
}

/// Eight users' sums over a slice's 32 places.
fn combine(
    device: &mut Device,
    y: &Rounded,
    weights: &Dm<bf16, m![UGrp, User, Pass, Row]>,
    out: &mut DmTensor<f32, Chip, Cl, OutSl, m![UGrp, User, Out / 256, Out % 16]>,
    group: usize,
) {
    // SAFETY: a block's 32 slices hold the same weights: the slice axis changes its name.
    let weights = unsafe { weights.view().reshape::<Chip, Cl, OutSl, m![UGrp, User, Pass, Row]>() };
    let lanes: TrfTensor<bf16, Chip, Cl, OutSl, m![User], m![Pass, Row]> = device
        .sub
        .begin(weights.tile::<m![UGrp], 1, m![1 # 4, User, Pass, Row]>(group))
        .fetch::<m![User, Pass / 2], m![Pass % 2, Row]>()
        .collect::<m![User, Pass / 2], m![Pass % 2, Row]>()
        .to_trf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Out / 256, Out % 16, Pass / 2], m![Pass % 2, Row]>()
        .collect::<m![Out / 256, Out % 16, Pass / 2], m![Pass % 2, Row]>()
        .contract_outer::<m![Out / 256, Out % 16], m![Pass, Row], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out / 256, Out % 16]>()
        .contract_lane::<m![Out / 256, Out % 16], m![User]>(LaneMode::Interleaved)
        .transpose::<m![Out / 256, Out % 16 / 2, User], m![Out % 2 # 8]>()
        .commit_trim::<m![Out % 2]>()
        .commit_view(out.view_mut().tile::<m![UGrp], 1, m![1 #{!} 4, User, Out / 256, Out % 16]>(group));
}

/// The bank.
pub(super) type Bank<'a> = (&'a W1Codes, &'a W1Scales, &'a W2Codes, &'a W2Scales, &'a Gains);
/// A pass's byte offsets in `w1`, its scales, `w2`, its scales and the gains.
pub(super) type Tables<'a> = (&'a Offsets, &'a Offsets, &'a Offsets, &'a Offsets, &'a GainOffsets);
pub(super) type UpScales = Dm<f8e4m3, m![MidPart, In / 32]>;
pub(super) type DownScales = Dm<f8e4m3, m![Out, MidPart / 32]>;
/// The codes of one tile.
pub(super) type UpCodes = Dm<f4e2m1, m![MidPart % 32, In]>;
pub(super) type DownCodes = Dm<f4e2m1, m![Out % 256, MidPart]>;

pub(super) fn up_scales(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>) -> UpScales {
    bank.1.gather::<m![Expert], m![Part, MidPart, In / 32]>().by_byte_offsets(at.1).to_dm(&mut device.tdma)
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
    bank.3.gather::<m![Expert], m![Part, Out, MidPart / 32]>().by_byte_offsets(at.3).to_dm(&mut device.tdma)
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
    let mut sums: DmTensor<f32, Chip, Cl, OutSl, m![UGrp, User, Out / 256, Out % 16]> = DmTensor::new();
    combine(device, rounded, &weights, &mut sums, 0);
    combine(device, rounded, &weights, &mut sums, 1);
    combine(device, rounded, &weights, &mut sums, 2);
    combine(device, rounded, &weights, &mut sums, 3);
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Four passes of 16 blocks. Each tile's codes load beside the tile before: a load overlaps only the pass written just
/// before it, so the loads are cut as the passes are.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn halves32x4(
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

/// `halves32x4` for a launch's first 32 blocks alone. The other passes' places take this pass's values, which are
/// finite; the host's weights there are 0.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn halves32x1(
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

/// As `halves32x1` for 64 blocks.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn halves32x2(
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

/// Random experts and rows: either half's sums against the host's f64 sums with the kernel's roundings, and the median
/// microseconds of launches 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const MADE: usize = 8;
    const PLACES: usize = Pass::SIZE * Row::SIZE;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (mid, inp, outs, users) = (Part::SIZE * MidPart::SIZE, In::SIZE, Out::SIZE, UGrp::SIZE * User::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as usize
    };
    let times = Expert::SIZE / MADE;
    let latent: Vec<bf16> = (0..Tok::SIZE * inp).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    let picked: Vec<Vec<usize>> = (0..Pass::SIZE).map(|_| (0..Blk::SIZE).map(|_| next() % Expert::SIZE).collect()).collect();
    let toks: Vec<Vec<usize>> = (0..Pass::SIZE).map(|_| (0..Blk::SIZE * Row::SIZE).map(|_| next() % Tok::SIZE).collect()).collect();
    let taken: Vec<bf16> = (0..Blk::SIZE * users * PLACES)
        .map(|_| bf16::from_f32(if next() % 2 == 0 { 0.0 } else { (next() % 1024) as f32 / 1024.0 }))
        .collect();
    let gains: Vec<f32> = (0..MADE)
        .flat_map(|_| [0.5 + (next() % 1024) as f32 / 1024.0, 0.01 + (next() % 1024) as f32 / 65536.0])
        .flat_map(|gain| [gain; 8])
        .collect();
    let rows: Latent = put(device, latent.clone()).await?;
    let g: Gains = put(device, gains.repeat(times)).await?;
    let places: PlaceWeights = put(device, taken.clone()).await?;
    let blocks: Vec<usize> = (0..Blk::SIZE).collect();
    let at_places: GainOffsets = offsets(device, &blocks, users * PLACES * 2, Part::SIZE).await?;
    let mut tables = Vec::new();
    for (experts, toks) in picked.iter().zip(&toks) {
        let codes = mid * inp / 2;
        tables.push((
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 16, 1).await?,
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 16, 1).await?,
            offsets(device, experts, 64, Part::SIZE).await?,
            offsets(device, toks, inp * 2, 1).await?,
        ));
    }
    let pass = |p: usize| {
        let at = &tables[p];
        (&at.0, &at.1, &at.2, &at.3, &at.4, &at.5)
    };
    // `values` of [expert, part, `piece`] as [expert, run, part, `run`].
    let lay = |values: &[f4e2m1], run: usize| -> Vec<f4e2m1> {
        let piece = values.len() / MADE / Part::SIZE;
        let expert = |expert: &[f4e2m1]| -> Vec<f4e2m1> {
            (0..piece).step_by(run).flat_map(|at| expert.chunks_exact(piece).flat_map(move |part| &part[at..at + run])).copied().collect()
        };
        values.chunks_exact(Part::SIZE * piece).flat_map(expert).collect()
    };
    let size = Blk::SIZE * users * outs * 4;
    let buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let mut report = Vec::new();
    for half in 0..2 {
        // [expert, part, middle, in] and [expert, part, out, middle]
        let count = MADE * mid * inp;
        let codes: [Vec<f4e2m1>; 2] = std::array::from_fn(|_| (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect());
        let scales: [Vec<f8e4m3>; 2] =
            std::array::from_fn(|_| (0..count / 32).map(|_| f8e4m3::from_f32(1.0 / (1u32 << (next() % 7)) as f32)).collect());
        let w1: W1Codes = put(device, lay(&codes[0], 8 * inp).repeat(times)).await?;
        let s1: W1Scales = put(device, scales[0].repeat(times)).await?;
        let w2: W2Codes = put(device, lay(&codes[1], 64 * MidPart::SIZE).repeat(times)).await?;
        let s2: W2Scales = put(device, scales[1].repeat(times)).await?;
        let mut us = Vec::new();
        for _ in 0..10 {
            let mut out: Partial = tensor(&buffer)?;
            let started = std::time::Instant::now();
            let args =
                (&mut *device, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), pass(2), pass(3), &places, &at_places, &mut out);
            launch(halves32x4, args).await.map_err(other)?;
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
        // Fewer passes against four whose other places weigh nothing.
        for passes in [1, 2] {
            let few = taken.iter().enumerate().map(|(at, &w)| if at % PLACES < passes * Row::SIZE { w } else { bf16::from_f32(0.0) });
            let places: PlaceWeights = put(device, few.collect()).await?;
            let mut made = Vec::new();
            for whole in [true, false] {
                let mut out: Partial = tensor(&buffer)?;
                let started = std::time::Instant::now();
                let d = &mut *device;
                match (whole, passes) {
                    (true, _) => {
                        let args = (d, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), pass(2), pass(3), &places, &at_places, &mut out);
                        launch(halves32x4, args).await.map_err(other)?;
                    }
                    (_, 1) => {
                        for _ in 0..3 {
                            let args = (&mut *d, &w1, &s1, &w2, &s2, &g, &rows, pass(0), &places, &at_places, &mut out);
                            launch(halves32x1, args).await.map_err(other)?;
                        }
                    }
                    _ => {
                        for _ in 0..3 {
                            let args = (&mut *d, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), &places, &at_places, &mut out);
                            launch(halves32x2, args).await.map_err(other)?;
                        }
                    }
                }
                if !whole {
                    report.push((format!("half {half}: us, mean of 3, {passes} passes"), started.elapsed().as_secs_f64() * 1e6 / 3.0));
                }
                let mut bytes = vec![0u8; size];
                buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
                made.push(bytes);
            }
            let value = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let differ = made[0].chunks_exact(4).zip(made[1].chunks_exact(4)).filter(|(a, b)| !(value(a) == value(b))).count();
            report.push((format!("half {half}: {passes} passes, sums that differ from four's"), differ as f64));
        }
        let mut out: Partial = tensor(&buffer)?;
        let args = (&mut *device, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), pass(2), pass(3), &places, &at_places, &mut out);
        launch(halves32x4, args).await.map_err(other)?;
        us.remove(0);
        us.sort_by(f64::total_cmp);
        let mut bytes = vec![0u8; size];
        buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;

        let wide: [Vec<f64>; 2] = std::array::from_fn(|w| {
            let scaled = |(at, code): (usize, &f4e2m1)| f64::from(code.to_f32()) * f64::from(scales[w][at / 32].to_f32());
            codes[w].iter().enumerate().map(scaled).collect()
        });
        let row = |expert: usize, tok: usize| -> Vec<f64> {
            let x: Vec<f64> = latent[tok * inp..][..inp].iter().map(|x| f64::from(x.to_f32())).collect();
            let mut y = vec![0f64; outs];
            for m in 0..mid {
                let h: f64 = wide[0][(expert * mid + m) * inp..][..inp].iter().zip(&x).map(|(w, x)| w * x).sum();
                let t = bf16::from_f32((h * f64::from(gains[expert * 16]) / 16.0).tanh() as f32).to_f32().max(0.0);
                let a = f64::from(bf16::from_f32((16.0 * t) * (16.0 * t)).to_f32());
                let (part, inside) = (m / MidPart::SIZE, m % MidPart::SIZE);
                let down = &wide[1][(expert * Part::SIZE + part) * outs * MidPart::SIZE..][..outs * MidPart::SIZE];
                y.iter_mut().enumerate().for_each(|(o, y)| *y += a * down[o * MidPart::SIZE + inside]);
            }
            y.iter().map(|y| f64::from(bf16::from_f32((y * f64::from(gains[expert * 16 + 8])) as f32).to_f32())).collect()
        };
        // [pass, block, row]
        let want: Vec<Vec<f64>> = (0..PLACES * Blk::SIZE)
            .into_par_iter()
            .map(|at| {
                let (pass, place) = (at / (Blk::SIZE * Row::SIZE), at % (Blk::SIZE * Row::SIZE));
                row(picked[pass][place / Row::SIZE] % MADE, toks[pass][place])
            })
            .collect();
        let of = |at: usize| -> (f64, usize) {
            let (b, u) = (at / users, at % users);
            let mut sums = vec![0f64; outs];
            for place in 0..PLACES {
                let w = f64::from(taken[(b * users + u) * PLACES + place].to_f32());
                let y = &want[(place / Row::SIZE * Blk::SIZE + b) * Row::SIZE + place % Row::SIZE];
                sums.iter_mut().zip(y).for_each(|(sum, y)| *sum += w * y);
            }
            let rms = (sums.iter().map(|y| y * y).sum::<f64>() / outs as f64).sqrt();
            let error = |(o, want): (usize, &f64)| {
                let at = ((((b * 16 + o % 256 / 16) * users + u) * 3 + o / 256) * 16 + o % 16) * 4;
                (f64::from(f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])) - want).abs() / rms
            };
            let errors: Vec<f64> = sums.iter().enumerate().map(error).collect();
            // A NaN counts as wrong.
            let off = errors.iter().filter(|&&error| !(error <= 0.005)).count();
            (errors.iter().fold(0.0, |most, &error| if error.is_nan() { f64::INFINITY } else { error.max(most) }), off)
        };
        let errors: Vec<(f64, usize)> = (0..Blk::SIZE * users).into_par_iter().map(of).collect();
        report.push((format!("half {half}: largest error over rms"), errors.iter().map(|error| error.0).fold(0.0, f64::max)));
        report.push((format!("half {half}: sums off (of {})", Blk::SIZE * users * outs), errors.iter().map(|error| error.1).sum::<usize>() as f64));
        report.push((format!("half {half}: us, median of 9, 128 blocks"), us[4]));
    }
    Ok(report)
}
