//! NemoChonk (Mistral 5)'s 4-bit experts for prompts (innergate, 2026-12-30): a variant of
//! [`super::mistral5_experts`]'s `experts16x4` in which a block is 32 rows of one expert — four
//! groups of eight — instead of eight rows. The expert's weights load once for all 32 rows, and
//! there are no sums per user: every row's output is stored.
//!
//! The arithmetic is the decode kernel's: `h = x w1^T g1`, `t = bf16(tanh(h / 16))`,
//! `a = bf16((16 max(t, 0))^2)`, `y = bf16(a w2^T g2)`, with the middle values and the outputs
//! rounded to BF16 as the decode kernel rounds them. `Group` is the outer time axis throughout: the
//! rows of the four groups contract the same weights, and each group's rows are lanes as in decode.

use super::mistral5_experts::{
    Bank, Blk, Chip, Cl, Dm, DownCodes, Eight, Expert, GainOffsets, Gains, In, MidPart, Offsets, Out, OutSl, Part, Pass, Row,
    Sl, Two, UpCodes, W1Codes, W1Scales, W2Codes, W2Scales, down_codes, down_scales, gain, lay, offsets, put, up_codes,
    up_scales,
};
use super::mistral5_gdp_block::{Times, alloc, timed};
use super::mistral5_layer::{halves, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use std::io;

axes![Group = 4, Token = 2048];

/// The prompt's rows: 2,048 tokens of `In` each.
pub type PromptLatent = HbmTensor<bf16, Chip, m![Token, In]>;
/// Each row's byte offset in `PromptLatent` (token * 1536). Rows that are not used repeat a live
/// row; the kernel does not know about them.
pub type PromptRowOffsets = HbmTensor<i32, Chip, m![Blk, Group, Row]>;
/// Every row's output: a whole row in one 1,536-byte run. The order inside a row is
/// `[Out % 256 / 8, Out / 256, Out % 8]`, on purpose.
pub type RowsOut =
    HbmTensor<bf16, Chip, m![Pass, Blk, Group, Row, Out % 256 / 8, Out / 256, Out % 8]>;

type Sums = DmTensor<f32, Chip, Cl, OutSl, m![Group, Out / 256, Out % 8, Row]>;

/// A block's 32 rows in all its 32 slices: one gather spreads the block's rows with `Group` inside
/// the slice, the Broadcast01 gives every slice the block's whole 32 rows, and the register file
/// holds them a lane apiece (`Group` the outer time axis).
fn load_rows(
    device: &mut Device,
    latent: &PromptLatent,
    rows: &PromptRowOffsets,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Blk % 8, Row, In % 256 / 64], m![Group, In / 256, In % 64]> =
        latent.gather::<m![Token], m![In]>().by_byte_offsets(rows).to_dm(&mut device.tdma);
    let spread: Dm<bf16, m![Row, Group, In]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Group, In / 256, In % 64 / 16], m![In % 16]>()
        .switch::<Sl, m![Group, In / 256, In % 64 / 16, Row, In % 256 / 64]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Group, In / 256, In % 64 / 16, Row, In % 256 / 64], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit();
    device
        .sub
        .begin(spread.view())
        .fetch::<m![Row, Group, In / 16], m![In % 16]>()
        .collect::<m![Row, Group, In / 16], m![In % 16]>()
        .to_trf()
}

/// `w1`'s outputs `32 tile ..`, FP32 sums before the gain, for all four groups at once: the codes
/// are read once and the contraction tiles them across `Group`, the rows a lane apiece.
fn up_tile(
    device: &mut Device,
    codes: &UpCodes,
    scales: &Dm<f8e4m3, m![MidPart, In / 16]>,
    rows: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, In]>,
    h: &mut Dm<f32, m![Row, Group, MidPart]>,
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
        .fetch::<m![Group, MidPart % 32, In / 64], m![In % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Group, MidPart % 32, In / 16], m![In % 16]>()
        .contract_outer::<m![Group, MidPart % 32, In / 16], m![In % 16], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Group, MidPart % 32, In / 16]>()
        .contract_lane::<m![Group, MidPart % 32, In / 16], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Group, MidPart % 32, In / 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<In, m![Group, MidPart % 32, Row / 4], m![Row % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Group, MidPart % 32], m![Row]>()
        .vector_final()
        .transpose::<m![Group, MidPart % 32 / 2, Row], m![MidPart % 2 # 8]>()
        .commit_trim::<m![MidPart % 2]>()
        .commit_view(h.view_mut().tile::<m![MidPart / 32], 1, m![Row, Group, MidPart % 32 #{!} 128]>(tile));
}

/// `a` of `h`, a row a lane, the four groups on the time axis.
fn activate(
    device: &mut Device,
    h: &Dm<f32, m![Row, Group, MidPart]>,
    gains: &Dm<f32, m![Two, Eight]>,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, MidPart]> {
    // SAFETY: eight equal values, read as one that every lane takes.
    let gains = unsafe { gains.view().reshape::<Chip, Cl, Sl, m![Two, 1 # 8]>() };
    let gain: VrfTensor<f32, Chip, Cl, Sl, m![1 # 8]> = device
        .sub
        .begin(gains.tile::<m![Two], 1, m![1 # 2, 1 # 8]>(0))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let t: Dm<bf16, m![Row, Group, MidPart]> = device
        .main
        .begin(h.view())
        .fetch::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .collect::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row, Group, MidPart / 4], m![MidPart % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.0625f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_concat::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![MidPart % 8 # 16]>()
        .commit_trim::<m![MidPart % 8]>()
        .commit();
    let a: Dm<bf16, m![Row, Group, MidPart]> = device
        .main
        .begin(t.view())
        .fetch::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row, Group, MidPart / 4], m![MidPart % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 256.0f32)
        .vector_widen_concat::<m![Row, Group, MidPart / 8], m![MidPart % 8]>()
        .vector_final()
        .cast::<bf16, m![MidPart % 8 # 16]>()
        .commit_trim::<m![MidPart % 8]>()
        .commit();
    device
        .sub
        .begin(a.view())
        .fetch::<m![Row, Group, MidPart / 16], m![MidPart % 16]>()
        .collect::<m![Row, Group, MidPart / 16], m![MidPart % 16]>()
        .to_trf()
}
/// `w2`'s outputs `256 tile ..`, summed over the block's slices, before the gain.
fn down_tile(
    device: &mut Device,
    codes: &DownCodes,
    scales: &Dm<f8e4m3, m![Out, MidPart / 16]>,
    a: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, MidPart]>,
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
        .fetch::<m![Group, Out % 256, MidPart / 64], m![MidPart % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Group, Out % 256, MidPart / 16], m![MidPart % 16]>()
        .contract_outer::<m![Group, Out % 256, MidPart / 16], m![MidPart % 16], _, _, _>(a)
        .contract_packet::<m![1]>()
        .contract_time::<m![Group, Out % 256, MidPart / 16]>()
        .contract_lane::<m![Group, Out % 256, MidPart / 16], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Group, Out % 256, MidPart / 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<MidPart, m![Group, Out % 256, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Group, Out % 256], m![Row]>()
        .vector_inter_slice_reduce::<OutSl, m![Group, Out % 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Row]>()
        .commit_view(y.view_mut().tile::<m![Out / 256], 1, m![Group, 1 #{!} 3, Out % 8, Row]>(tile));
}

/// The gain and the one rounding, and the rows stored, each from a slice of its own.
fn store(device: &mut Device, y: &Sums, gains: &Dm<f32, m![Two, Eight]>, out: &mut RowsOut, pass: usize) {
    // SAFETY: a block's 32 slices hold the same gains, eight equal values each: the slice axis changes its name, and
    // the values are read as one that every lane takes.
    let gains = unsafe { gains.view().reshape::<Chip, Cl, OutSl, m![Two, 1 # 8]>() };
    let gain: VrfTensor<f32, Chip, Cl, OutSl, m![1 # 8]> = device
        .sub
        .begin(gains.tile::<m![Two], 1, m![1 # 2, 1 # 8]>(1))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let pieces: DmTensor<bf16, Chip, Cl, OutSl, m![Out / 256, Group, Row, Out % 8]> = device
        .main
        .begin(y.view())
        .fetch::<m![Out / 256, Group, Out % 8], m![Row]>()
        .collect::<m![Out / 256, Group, Out % 8], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out / 256, Group, Out % 8, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_widen_concat::<m![Out / 256, Group, Out % 8], m![Row]>()
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Out / 256, Group, Out % 8 / 4, Row], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit();
    let whole: DmTensor<bf16, Chip, Cl, m![Blk % 8, Group, Row], m![Out % 256 / 8, Out / 256, Out % 8]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Out / 256, Group, Row], m![Out % 8 # 16]>()
        .switch::<m![Blk % 8, Group, Row], m![Out / 256, Out % 256 / 8]>(SwitchConfig::InterTranspose {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Out / 256, Out % 256 / 8], m![Out % 8 # 16]>()
        .commit_trim::<m![Out % 8]>()
        .commit();
    whole.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Pass], 1, m![1 #{!} 4, Blk, Group, Row, Out % 256 / 8, Out / 256, Out % 8]>(pass),
    );
}

/// A pass's byte offsets in `w1`, its scales, `w2`, its scales and the gains, and its rows.
type PassIn<'a> = (&'a Offsets, &'a Offsets, &'a Offsets, &'a Offsets, &'a GainOffsets, &'a PromptRowOffsets);

/// `mistral5_experts`' pass: `$next` is written before the last `w2` tile and `$first` after it.
macro_rules! pass {
    ($device:ident, $bank:ident, $at:ident, $latent:ident, $rows:expr, $gain:ident, $scales:ident, $codes:ident, $out:ident, $i:literal, {$($next:tt)*}, {$($first:tt)*}) => {
        let lanes = load_rows($device, $latent, $rows);
        let mut h: Dm<f32, m![Row, Group, MidPart]> = DmTensor::new();
        up_tile($device, &$codes, &$scales, &lanes, &mut h, 0);
        let u1 = up_codes($device, &$bank, &$at, 1);
        let u2 = up_codes($device, &$bank, &$at, 2);
        up_tile($device, &u1, &$scales, &lanes, &mut h, 1);
        let u3 = up_codes($device, &$bank, &$at, 3);
        up_tile($device, &u2, &$scales, &lanes, &mut h, 2);
        let down = down_scales($device, &$bank, &$at);
        up_tile($device, &u3, &$scales, &lanes, &mut h, 3);
        drop(lanes);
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
        store($device, &y, &$gain, $out, $i);
    };
}

/// Four passes of 16 blocks, 2,048 rows.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_prompt16x4(
    device: &mut Device,
    w1: &W1Codes,
    s1: &W1Scales,
    w2: &W2Codes,
    s2: &W2Scales,
    gains: &Gains,
    latent: &PromptLatent,
    p0: PassIn<'_>,
    p1: PassIn<'_>,
    p2: PassIn<'_>,
    p3: PassIn<'_>,
    out: &mut RowsOut,
) {
    let bank: Bank<'_> = (w1, s1, w2, s2, gains);
    let at0 = (p0.0, p0.1, p0.2, p0.3, p0.4);
    let g0 = gain(device, gains, p0.4);
    let at1 = (p1.0, p1.1, p1.2, p1.3, p1.4);
    let g1 = gain(device, gains, p1.4);
    let at2 = (p2.0, p2.1, p2.2, p2.3, p2.4);
    let g2 = gain(device, gains, p2.4);
    let at3 = (p3.0, p3.1, p3.2, p3.3, p3.4);
    let g3 = gain(device, gains, p3.4);
    let us0 = up_scales(device, &bank, &at0);
    let uc0 = up_codes(device, &bank, &at0, 0);
    pass!(device, bank, at0, latent, p0.5, g0, us0, uc0, out, 0, {let us1 = up_scales(device, &bank, &at1);}, {let uc1 = up_codes(device, &bank, &at1, 0);});
    pass!(device, bank, at1, latent, p1.5, g1, us1, uc1, out, 1, {let us2 = up_scales(device, &bank, &at2);}, {let uc2 = up_codes(device, &bank, &at2, 0);});
    pass!(device, bank, at2, latent, p2.5, g2, us2, uc2, out, 2, {let us3 = up_scales(device, &bank, &at3);}, {let uc3 = up_codes(device, &bank, &at3, 0);});
    pass!(device, bank, at3, latent, p3.5, g3, us3, uc3, out, 3, {}, {});
}

/// Random experts and rows, every row's output against the host's f64 sums with the kernel's two BF16 roundings.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let (mid, inp, outs) = (Part::SIZE * MidPart::SIZE, In::SIZE, Out::SIZE);
    const ROWS: usize = 32;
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
    let mut picked: [Vec<usize>; 4] = std::array::from_fn(|p| {
        (0..16).map(|b| (b * [5, 3, 7, 11][p] + [2, 31, 9, 20][p]) % MADE + (b * 7 + p) % times * MADE).collect()
    });
    (picked[0][3], picked[0][12]) = (7, 7);
    let latent: Vec<bf16> =
        (0..Token::SIZE * inp).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    let toks: Vec<Vec<usize>> =
        (0..4).map(|_| (0..Blk::SIZE * ROWS).map(|_| next() as usize % Token::SIZE).collect()).collect();

    let piece = MidPart::SIZE * inp;
    let w1: W1Codes = put(device, lay(&codes1, piece, 8 * inp).repeat(times)).await?;
    let s1: W1Scales = put(device, lay(&scales1, piece / 16, 64 * inp / 16).repeat(times)).await?;
    let w2: W2Codes = put(device, lay(&codes2, piece, 64 * MidPart::SIZE).repeat(times)).await?;
    let s2: W2Scales = put(device, lay(&scales2, piece / 16, 384 * MidPart::SIZE / 16).repeat(times)).await?;
    let g: Gains = put(device, gains.repeat(times)).await?;
    let on_chip: PromptLatent = put(device, latent.clone()).await?;
    let mut tables = Vec::new();
    for (experts, toks) in picked.iter().zip(&toks) {
        let codes = Part::SIZE * piece / 2;
        let rows: PromptRowOffsets = offsets(device, toks, inp * 2, 1).await?;
        tables.push((
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 8, 1).await?,
            offsets(device, experts, codes, 1).await?,
            offsets(device, experts, codes / 8, 1).await?,
            offsets(device, experts, 64, Part::SIZE).await?,
            rows,
        ));
    }
    let buffer = alloc(device, 4 * Blk::SIZE * ROWS * outs * 2)?;
    let pass = |p: usize| {
        let at = &tables[p];
        (&at.0, &at.1, &at.2, &at.3, &at.4, &at.5)
    };
    let mut us = Vec::new();
    for _ in 0..10 {
        let mut times = Times::new();
        let mut out: RowsOut = tensor(&buffer)?;
        let args = (&mut *device, &w1, &s1, &w2, &s2, &g, &on_chip, pass(0), pass(1), pass(2), pass(3), &mut out);
        timed!(times, "experts", experts_prompt16x4, args);
        us.push(times.spans[0].1);
    }
    us.remove(0);
    us.sort_by(f64::total_cmp);
    let got: Vec<f64> = halves(&read(device, &buffer).await?).into_iter().map(|y| f64::from(y.to_f32())).collect();

    // A row's output on the host, its values in their own order.
    let row = |e: usize, token: usize| -> Vec<f64> {
        let e = e % MADE;
        let x: Vec<f64> = latent[token * inp..][..inp].iter().map(|x| f64::from(x.to_f32())).collect();
        let mut want = vec![0f64; outs];
        for m in 0..mid {
            let at = (e * mid + m) * inp;
            let h: f64 = (0..inp)
                .step_by(16)
                .map(|i| {
                    let sum: f64 = (i..i + 16).map(|i| f64::from(codes1[at + i].to_f32()) * x[i]).sum();
                    sum * f64::from(scales1[(at + i) / 16].to_f32())
                })
                .sum();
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
        want
    };
    let row = &row;
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (picked.iter().flatten())
            .zip(toks.iter().flat_map(|toks| toks.chunks_exact(ROWS)))
            .map(|(&e, toks)| scope.spawn(move || toks.iter().map(|&t| row(e, t)).collect::<Vec<_>>()))
            .collect();
        threads.into_iter().flat_map(|t| t.join().expect("a host block")).collect()
    });
    // The largest error over its row's root mean square, and the values off by more than a 200th of that.
    let far = |shift: usize| {
        let (mut worst, mut off) = (0f64, 0f64);
        for (at, got) in got.chunks_exact(outs).enumerate() {
            let want = &want[(at + shift) % want.len()];
            let rms = (want.iter().map(|y| y * y).sum::<f64>() / outs as f64).sqrt();
            for (o, want) in want.iter().enumerate() {
                let error = (got[(o % 256 / 8 * 3 + o / 256) * 8 + o % 8] - want).abs();
                off += f64::from(u8::from(!(error <= want.abs() / 200.0 + rms / 200.0)));
                worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
            }
        }
        (worst, off)
    };
    let ((worst, off), control) = (far(0), far(1));
    Ok(vec![
        ("prompt experts, largest error over its row's rms".into(), worst),
        (format!("prompt experts, values off, of {}", got.len()), off),
        ("prompt experts, control, the next row's (must be nearly all)".into(), control.1),
        ("prompt experts us, 64 experts of 32 rows".into(), us[us.len() / 2]),
    ])
}
