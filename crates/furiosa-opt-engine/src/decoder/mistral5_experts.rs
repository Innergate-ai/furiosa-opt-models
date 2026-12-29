//! NemoChonk (Mistral 5)'s 4-bit experts (innergate, 2026-12-29): one kernel, two passes of 16 blocks, a block being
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

axes![Blk = 16, Part = 32, Row = 8, In = 768, MidPart = 128, Out = 768, Two = 2, Eight = 8, Expert = 32];

type Chip = m![1];
type Cl = m![Blk / 8];
type Sl = m![Blk % 8, Part];
/// The slices that hold eight outputs each of a block's sums.
type OutSl = m![Blk % 8, Out % 256 / 8];
type Dm<D, E> = DmTensor<D, Chip, Cl, Sl, E>;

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
pub type PassRows = HbmTensor<bf16, Chip, m![Blk, Row, In]>;
/// Both passes' outputs, eight a slice, `Two` (the pass) and `Out / 256` inside: every slice writes 768 bytes in a row.
/// A store a pass counts 9,951 cycles each; padded to 512 bytes a pass, 37,575.
pub type PassOut = HbmTensor<bf16, Chip, m![Blk, Out % 256 / 8, Two, Row, Out / 256, Out % 8]>;
type Rounded = DmTensor<bf16, Chip, Cl, OutSl, m![Two, Row, Out / 256, Out % 8]>;

type Sums = DmTensor<f32, Chip, Cl, OutSl, m![Row, Out / 256, Out % 8]>;

/// A block's 8 rows in all its 32 slices, a row a lane.
fn load_rows(device: &mut Device, rows: &PassRows) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Blk % 8, Row, In % 256 / 64], m![In / 256, In % 64]> =
        rows.to_dm(&mut device.tdma);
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
        .transpose::<m![Out % 8 / 2, Row], m![Out % 2 # 8]>()
        .commit_trim::<m![Out % 2]>()
        .commit_view(y.view_mut().tile::<m![Out / 256], 1, m![Row, 1 #{!} 3, Out % 8]>(tile));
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
        .fetch::<m![Row, Out / 256], m![Out % 8]>()
        .collect::<m![Row, Out / 256], m![Out % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row, Out / 256, Out % 8 / 4], m![Out % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_widen_concat::<m![Row, Out / 256], m![Out % 8]>()
        .vector_final()
        .cast::<bf16, m![Out % 8 # 16]>()
        .commit_trim::<m![Out % 8]>()
        .commit_view(out.view_mut().tile::<m![Two], 1, m![1 #{!} 2, Row, Out / 256, Out % 8]>(pass));
}

/// The bank.
type Bank<'a> = (&'a W1Codes, &'a W1Scales, &'a W2Codes, &'a W2Scales, &'a Gains);
/// A pass's byte offsets in `w1`, its scales, `w2`, its scales and the gains.
type Tables<'a> = (&'a Offsets, &'a Offsets, &'a Offsets, &'a Offsets, &'a GainOffsets);
type UpScales = Dm<f8e4m3, m![MidPart, In / 16]>;
type DownScales = Dm<f8e4m3, m![Out, MidPart / 16]>;
/// The codes of one tile.
type UpCodes = Dm<f4e2m1, m![MidPart % 32, In]>;
type DownCodes = Dm<f4e2m1, m![Out % 256, MidPart]>;

fn up_scales(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>) -> UpScales {
    bank.1.gather::<m![Expert], m![MidPart / 64, Part, MidPart % 64, In / 16]>().by_byte_offsets(at.1).to_dm(&mut device.tdma)
}

fn up_codes(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>, tile: usize) -> UpCodes {
    bank.0
        .view()
        .tile::<m![MidPart / 32], 1, m![Expert, MidPart / 32 = 1 # 4, MidPart / 8 % 4, Part, MidPart % 8, In]>(tile)
        .gather::<m![Expert], m![MidPart / 32 = 1 # 4, MidPart / 8 % 4, Part, MidPart % 8, In]>()
        .by_byte_offsets(at.0)
        .to_dm(&mut device.tdma)
}

fn down_scales(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>) -> DownScales {
    bank.3.gather::<m![Expert], m![Out / 384, Part, Out % 384, MidPart / 16]>().by_byte_offsets(at.3).to_dm(&mut device.tdma)
}

fn down_codes(device: &mut Device, bank: &Bank<'_>, at: &Tables<'_>, tile: usize) -> DownCodes {
    bank.2
        .view()
        .tile::<m![Out / 256], 1, m![Expert, Out / 256 = 1 # 3, Out / 64 % 4, Part, Out % 64, MidPart]>(tile)
        .gather::<m![Expert], m![Out / 256 = 1 # 3, Out / 64 % 4, Part, Out % 64, MidPart]>()
        .by_byte_offsets(at.2)
        .to_dm(&mut device.tdma)
}

/// Two passes of 16 blocks. Each tile's codes load beside the tile before: a load overlaps only the pass written just
/// before it, so the loads are cut as the passes are.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts16x2(
    device: &mut Device,
    w1: &W1Codes,
    s1: &W1Scales,
    w2: &W2Codes,
    s2: &W2Scales,
    gains: &Gains,
    at1: (&Offsets, &Offsets, &Offsets, &Offsets, &GainOffsets),
    rows1: &PassRows,
    at2: (&Offsets, &Offsets, &Offsets, &Offsets, &GainOffsets),
    rows2: &PassRows,
    out: &mut PassOut,
) {
    let bank = (w1, s1, w2, s2, gains);
    let g1: Dm<f32, m![Two, Eight]> =
        gains.gather::<m![Expert], m![Two, Eight]>().by_byte_offsets(at1.4).to_dm(&mut device.tdma);
    let g2: Dm<f32, m![Two, Eight]> =
        gains.gather::<m![Expert], m![Two, Eight]>().by_byte_offsets(at2.4).to_dm(&mut device.tdma);
    let us1 = up_scales(device, &bank, &at1);
    let u10 = up_codes(device, &bank, &at1, 0);
    let lanes1 = load_rows(device, rows1);
    let mut h1: Dm<f32, m![Row, MidPart]> = DmTensor::new();
    up_tile(device, &u10, &us1, &lanes1, &mut h1, 0);
    let u11 = up_codes(device, &bank, &at1, 1);
    let u12 = up_codes(device, &bank, &at1, 2);
    up_tile(device, &u11, &us1, &lanes1, &mut h1, 1);
    let u13 = up_codes(device, &bank, &at1, 3);
    up_tile(device, &u12, &us1, &lanes1, &mut h1, 2);
    let ds1 = down_scales(device, &bank, &at1);
    up_tile(device, &u13, &us1, &lanes1, &mut h1, 3);
    let d10 = down_codes(device, &bank, &at1, 0);
    let a1 = activate(device, &h1, &g1);
    let d11 = down_codes(device, &bank, &at1, 1);
    let mut y1: Sums = DmTensor::new();
    down_tile(device, &d10, &ds1, &a1, &mut y1, 0);
    let d12 = down_codes(device, &bank, &at1, 2);
    down_tile(device, &d11, &ds1, &a1, &mut y1, 1);
    let us2 = up_scales(device, &bank, &at2);
    down_tile(device, &d12, &ds1, &a1, &mut y1, 2);
    let u20 = up_codes(device, &bank, &at2, 0);
    let mut rounded: Rounded = DmTensor::new();
    round(device, &y1, &g1, &mut rounded, 0);
    let lanes2 = load_rows(device, rows2);
    let mut h2: Dm<f32, m![Row, MidPart]> = DmTensor::new();
    up_tile(device, &u20, &us2, &lanes2, &mut h2, 0);
    let u21 = up_codes(device, &bank, &at2, 1);
    let u22 = up_codes(device, &bank, &at2, 2);
    up_tile(device, &u21, &us2, &lanes2, &mut h2, 1);
    let u23 = up_codes(device, &bank, &at2, 3);
    up_tile(device, &u22, &us2, &lanes2, &mut h2, 2);
    let ds2 = down_scales(device, &bank, &at2);
    up_tile(device, &u23, &us2, &lanes2, &mut h2, 3);
    let d20 = down_codes(device, &bank, &at2, 0);
    let a2 = activate(device, &h2, &g2);
    let d21 = down_codes(device, &bank, &at2, 1);
    let mut y2: Sums = DmTensor::new();
    down_tile(device, &d20, &ds2, &a2, &mut y2, 0);
    let d22 = down_codes(device, &bank, &at2, 2);
    down_tile(device, &d21, &ds2, &a2, &mut y2, 1);
    down_tile(device, &d22, &ds2, &a2, &mut y2, 2);
    round(device, &y2, &g2, &mut rounded, 1);
    rounded.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// The byte offsets of a pass's `experts` of `bytes` each, for `copies` readers a block.
async fn offsets<A: M>(device: &mut Device, experts: &[usize], bytes: usize, copies: usize) -> io::Result<HbmTensor<i32, Chip, A>> {
    put(device, experts.iter().flat_map(|&e| std::iter::repeat_n((e * bytes) as i32, copies)).collect()).await
}

/// `values` of [expert, part, `piece`] as the bank holds them: [expert, run, part, `run`].
fn lay<D: Copy>(values: &[D], piece: usize, run: usize) -> Vec<D> {
    let mut laid = Vec::with_capacity(values.len());
    for expert in values.chunks_exact(Part::SIZE * piece) {
        for at in (0..piece).step_by(run) {
            expert.chunks_exact(piece).for_each(|part| laid.extend_from_slice(&part[at..at + run]));
        }
    }
    laid
}

/// Random experts and rows, both passes against the host's f64 sums with the kernel's two BF16 roundings: the largest
/// error over its row's root mean square, the values off by more than |y| / 128 + rms / 256, and the second launch's
/// microseconds.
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
    let count = Expert::SIZE * mid * inp;
    let codes1: Vec<f4e2m1> = (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect();
    let codes2: Vec<f4e2m1> = (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect();
    let mut scale = || f8e4m3::from_f32(1.0 / (1u32 << (next() % 7)) as f32);
    let scales1: Vec<f8e4m3> = (0..count / 16).map(|_| scale()).collect();
    let scales2: Vec<f8e4m3> = (0..count / 16).map(|_| scale()).collect();
    let mut gains = vec![0f32; Expert::SIZE * 16];
    for e in 0..Expert::SIZE {
        gains[e * 16..][..8].fill(0.5 + (next() % 1024) as f32 / 1024.0);
        gains[e * 16 + 8..][..8].fill(0.01 + (next() % 1024) as f32 / 65536.0);
    }
    // Expert 7 twice in the first pass; the second in another order.
    let mut picked: [Vec<usize>; 2] = [(0..16).map(|b| (b * 5 + 2) % 32).collect(), (0..16).map(|b| (31 - b * 3 % 32) % 32).collect()];
    (picked[0][3], picked[0][12]) = (7, 7);
    let rows: [Vec<bf16>; 2] = std::array::from_fn(|_| {
        (0..Blk::SIZE * Row::SIZE * inp).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect()
    });

    let piece = MidPart::SIZE * inp;
    let w1: W1Codes = put(device, lay(&codes1, piece, 8 * inp)).await?;
    let s1: W1Scales = put(device, lay(&scales1, piece / 16, 64 * inp / 16)).await?;
    let w2: W2Codes = put(device, lay(&codes2, piece, 64 * MidPart::SIZE)).await?;
    let s2: W2Scales = put(device, lay(&scales2, piece / 16, 384 * MidPart::SIZE / 16)).await?;
    let g: Gains = put(device, gains.clone()).await?;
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
    let on_chip: [PassRows; 2] = [put(device, rows[0].clone()).await?, put(device, rows[1].clone()).await?];
    let size = 2 * Blk::SIZE * Row::SIZE * outs * 2;
    let buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let mut out: PassOut = tensor(&buffer)?;
    let [at1, at2] = &tables[..] else { unreachable!("two passes") };
    let mut us = 0f64;
    for _ in 0..2 {
        let started = std::time::Instant::now();
        launch(
            experts16x2,
            (
                &mut *device,
                &w1,
                &s1,
                &w2,
                &s2,
                &g,
                (&at1.0, &at1.1, &at1.2, &at1.3, &at1.4),
                &on_chip[0],
                (&at2.0, &at2.1, &at2.2, &at2.3, &at2.4),
                &on_chip[1],
                &mut out,
            ),
        )
        .await
        .map_err(other)?;
        us = started.elapsed().as_secs_f64() * 1e6;
    }
    drop(out);

    // A block's 8 rows on the host.
    let block = |e: usize, x: &[bf16]| -> Vec<f64> {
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
            want.iter_mut().for_each(|y| *y *= f64::from(gains[e * 16 + 8]));
        }
        want
    };
    let mut report = Vec::new();
    let mut bytes = vec![0u8; size];
    buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
    for pass in 0..2 {
        let got = |b: usize, r: usize, o: usize| {
            let at = (((((b * 32 + o % 256 / 8) * 2 + pass) * 8 + r) * 3 + o / 256) * 8 + o % 8) * 2;
            f64::from(bf16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32())
        };
        let block = &block;
        let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let threads: Vec<_> = (picked[pass].iter().zip(rows[pass].chunks_exact(Row::SIZE * inp)))
                .map(|(&e, x)| scope.spawn(move || block(e, x)))
                .collect();
            threads.into_iter().map(|t| t.join().expect("a host block")).collect()
        });
        let (mut worst, mut off) = (0f64, 0f64);
        for (b, want) in want.iter().enumerate() {
            for (r, want) in want.chunks_exact(outs).enumerate() {
                let rms = (want.iter().map(|y| y * y).sum::<f64>() / outs as f64).sqrt();
                for (o, want) in want.iter().enumerate() {
                    let error = (got(b, r, o) - want).abs();
                    // A NaN counts as wrong.
                    off += f64::from(u8::from(!(error <= want.abs() / 128.0 + rms / 256.0)));
                    worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
                }
            }
        }
        report.push((format!("experts pass {pass} largest error over rms"), worst));
        report.push((format!("experts pass {pass} values off (of {})", Blk::SIZE * Row::SIZE * outs), off));
    }
    report.push(("experts16x2 us of the second launch".into(), us));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts16x2_matches_the_host() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let report = check(&mut device).await?;
            println!("{report:?}");
            assert_eq!((report[1].1, report[3].1), (0.0, 0.0), "{report:?}");
            Ok(())
        })
    }
}
