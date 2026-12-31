//! NemoChonk (Mistral 5)'s 4-bit experts for prompts, split over two chips (innergate, 2026-12-31):
//! `mistral5_experts_prompt` over `mistral5_experts_half`'s bank, so that a launch holds 128 experts of 32 rows in place of
//! 64 and loads as many bytes. A row's output is this chip's half of its sum.

use super::mistral5_experts_half::{
    Bank, Blk, Chip, Cl, Dm, DownCodes, Eight, GainOffsets, Gains, In, MidPart, Offsets, Out, OutSl, Pass, Row, Sl, Two,
    UpCodes, W1Codes, W1Scales, W2Codes, W2Scales, down_codes, down_scales, gain, up_codes, up_scales,
};
use super::mistral5_experts::{self as whole, offsets, put};
use super::mistral5_experts_prompt::{self as whole_prompt, experts_prompt16x4};
use super::mistral5_gdp_block::{Times, alloc, timed};
use super::mistral5_layer::{halves, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use std::io;

axes![Group = 4, Token = 4096];

/// The prompt's rows: 4,096 tokens of `In` each.
pub type PromptLatent = HbmTensor<bf16, Chip, m![Token, In]>;
/// Each row's byte offset in `PromptLatent` (token * 1536). Rows that are not used repeat a live
/// row; the kernel does not know about them.
pub type PromptRowOffsets = HbmTensor<i32, Chip, m![Blk, Group, Row]>;
/// Every row's output: a whole row in one 1,536-byte run. The order inside a row is
/// `[Out % 256 / 16, Out / 256, Out % 16]`, on purpose.
pub type RowsOut =
    HbmTensor<bf16, Chip, m![Pass, Blk, Group, Row, Out % 256 / 16, Out / 256, Out % 16]>;

type Sums = DmTensor<f32, Chip, Cl, OutSl, m![Group, Out / 256, Out % 16, Row]>;

/// A block's 32 rows in all its 32 slices: one gather spreads the block's rows with `Group` inside
/// the slice, the Broadcast01 gives every slice the block's whole 32 rows, and the register file
/// holds them a lane apiece (`Group` the outer time axis).
fn load_rows(
    device: &mut Device,
    latent: &PromptLatent,
    rows: &PromptRowOffsets,
) -> TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, In]> {
    let pieces: DmTensor<bf16, Chip, Cl, m![Blk % 16, Row, In % 256 / 128], m![Group, In / 256, In % 128]> =
        latent.gather::<m![Token], m![In]>().by_byte_offsets(rows).to_dm(&mut device.tdma);
    let spread: Dm<bf16, m![Row, Group, In]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Group, In / 256, In % 128 / 16], m![In % 16]>()
        .switch::<Sl, m![Group, In / 256, In % 128 / 16, Row, In % 256 / 128]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Group, In / 256, In % 128 / 16, Row, In % 256 / 128], m![In % 16]>()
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
    scales: &Dm<f8e4m3, m![MidPart, In / 32]>,
    rows: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, In]>,
    h: &mut Dm<f32, m![Row, Group, MidPart]>,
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
        .fetch::<m![Group, MidPart % 32, In / 64], m![In % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Group, MidPart % 32, In / 16], m![In % 16]>()
        .contract_outer::<m![Group, MidPart % 32, In / 32], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Group, MidPart % 32, In / 32]>()
        .contract_lane::<m![Group, MidPart % 32, In / 32], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Group, MidPart % 32, In / 32, Row / 4], m![Row % 4]>()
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
    scales: &Dm<f8e4m3, m![Out, MidPart / 32]>,
    a: &TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![Group, MidPart]>,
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
        .fetch::<m![Group, Out % 256, MidPart / 64], m![MidPart % 64]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Group, Out % 256, MidPart / 16], m![MidPart % 16]>()
        .contract_outer::<m![Group, Out % 256, MidPart / 32], m![MidPart % 32], _, _, _>(a)
        .contract_packet::<m![1]>()
        .contract_time::<m![Group, Out % 256, MidPart / 32]>()
        .contract_lane::<m![Group, Out % 256, MidPart / 32], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Group, Out % 256, MidPart / 32, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
        .vector_intra_slice_reduce::<MidPart, m![Group, Out % 256, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Group, Out % 256], m![Row]>()
        .vector_inter_slice_reduce::<OutSl, m![Group, Out % 16]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Row]>()
        .commit_view(y.view_mut().tile::<m![Out / 256], 1, m![Group, 1 #{!} 3, Out % 16, Row]>(tile));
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
    let pieces: DmTensor<bf16, Chip, Cl, OutSl, m![Out / 256, Group, Row, Out % 16]> = device
        .main
        .begin(y.view())
        .fetch::<m![Out / 256, Group, Out % 16], m![Row]>()
        .collect::<m![Out / 256, Group, Out % 16], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Out / 256, Group, Out % 16, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_widen_concat::<m![Out / 256, Group, Out % 16], m![Row]>()
        .vector_final()
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Out / 256, Group, Out % 16 / 4, Row], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit();
    let whole: DmTensor<bf16, Chip, Cl, m![Blk % 16, Group / 2, Row], m![Group % 2, Out % 256 / 16, Out / 256, Out % 16]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Group % 2, Out / 256, Group / 2, Row], m![Out % 16]>()
        .switch::<m![Blk % 16, Group / 2, Row], m![Group % 2, Out / 256, Out % 256 / 16]>(SwitchConfig::InterTranspose {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Group % 2, Out / 256, Out % 256 / 16], m![Out % 16]>()
        .commit_trim::<m![Out % 16]>()
        .commit();
    whole.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Pass], 1, m![1 #{!} 4, Blk, Group, Row, Out % 256 / 16, Out / 256, Out % 16]>(pass),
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

/// Four passes of 16 blocks, 4,096 rows.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn halves_prompt32x4(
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

/// Either half's rows added up against the whole kernel's, which has its own check: 128 blocks of random experts and rows.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const MADE: usize = 16;
    const PARTS: usize = 32;
    const EXPERTS: usize = 512;
    const ROWS: usize = 32;
    let (inp, outs, run) = (In::SIZE, Out::SIZE, MidPart::SIZE * In::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as usize
    };
    let count = MADE * PARTS * run;
    // [expert, part, ...]
    let codes: [Vec<f4e2m1>; 2] = std::array::from_fn(|_| (0..count).map(|_| f4e2m1::from_bits(next() as u8 & 15)).collect());
    let scales: [Vec<f8e4m3>; 2] =
        std::array::from_fn(|_| (0..count / 32).map(|_| f8e4m3::from_f32(1.0 / (1u32 << (next() % 7)) as f32)).collect());
    let gains: Vec<f32> = (0..MADE)
        .flat_map(|_| [0.5 + (next() % 1024) as f32 / 1024.0, 0.01 + (next() % 1024) as f32 / 65536.0])
        .flat_map(|gain| [gain; 8])
        .collect();
    let latent: Vec<bf16> = (0..Token::SIZE * inp).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    // Eight tables of 16 blocks; the whole kernel sees the first 2,048 tokens only.
    let picked: Vec<Vec<usize>> = (0..8).map(|_| (0..16).map(|_| next() % EXPERTS).collect()).collect();
    let toks: Vec<Vec<usize>> = (0..8).map(|_| (0..16 * ROWS).map(|_| next() % 2048).collect()).collect();
    // `parts` of every expert, as [expert, run, part, `run`].
    let lay = |values: &[f4e2m1], parts: std::ops::Range<usize>, size: usize| -> Vec<f4e2m1> {
        let mut laid = Vec::with_capacity(values.len() / PARTS * parts.len());
        for expert in values.chunks_exact(PARTS * run) {
            for at in (0..run).step_by(size) {
                parts.clone().for_each(|part| laid.extend_from_slice(&expert[part * run + at..][..size]));
            }
        }
        laid.repeat(EXPERTS / MADE)
    };
    let some = |values: &[f8e4m3], parts: std::ops::Range<usize>| -> Vec<f8e4m3> {
        let size = run / 32;
        let laid: Vec<f8e4m3> = values.chunks_exact(PARTS * size).flat_map(|expert| &expert[parts.start * size..parts.end * size]).copied().collect();
        laid.repeat(EXPERTS / MADE)
    };
    let gains = gains.repeat(EXPERTS / MADE);
    let values = |bytes: Vec<u8>| -> Vec<f32> { halves(&bytes).into_iter().map(|value| value.to_f32()).collect() };
    let mut report = Vec::new();

    // [table, block, row][output], in their own order.
    let mut want: Vec<f32> = Vec::new();
    {
        let w1: whole::W1Codes = put(device, lay(&codes[0], 0..PARTS, 8 * inp)).await?;
        let s1: whole::W1Scales = put(device, some(&scales[0], 0..PARTS)).await?;
        let w2: whole::W2Codes = put(device, lay(&codes[1], 0..PARTS, 64 * MidPart::SIZE)).await?;
        let s2: whole::W2Scales = put(device, some(&scales[1], 0..PARTS)).await?;
        let g: whole::Gains = put(device, gains.clone()).await?;
        let rows: whole_prompt::PromptLatent = put(device, latent[..2048 * inp].to_vec()).await?;
        let mut tables = Vec::new();
        for (experts, toks) in picked.iter().zip(&toks) {
            let size = PARTS * run / 2;
            let at: whole_prompt::PromptRowOffsets = offsets(device, toks, inp * 2, 1).await?;
            tables.push((
                offsets(device, experts, size, 1).await?,
                offsets(device, experts, size / 16, 1).await?,
                offsets(device, experts, 64, PARTS).await?,
                at,
            ));
        }
        let buffer = alloc(device, 64 * ROWS * outs * 2)?;
        for launch in 0..2 {
            let pass = |p: usize| {
                let at = &tables[launch * 4 + p];
                (&at.0, &at.1, &at.0, &at.1, &at.2, &at.3)
            };
            let mut us = 0.0;
            for _ in 0..3 {
                let mut out: whole_prompt::RowsOut = tensor(&buffer)?;
                let mut times = Times::new();
                let args = (&mut *device, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), pass(2), pass(3), &mut out);
                timed!(times, "experts", experts_prompt16x4, args);
                us = times.spans[0].1;
            }
            let got = values(read(device, &buffer).await?);
            want.extend((0..got.len()).map(|at| {
                let o = at % outs;
                got[at - o + (o % 256 / 8 * 3 + o / 256) * 8 + o % 8]
            }));
            report.push((format!("whole experts us, 2,048 rows, launch {launch}"), us));
        }
    }
    let mut sums = vec![0f32; want.len()];
    for half in 0..2 {
        let parts = half * PARTS / 2..(half + 1) * PARTS / 2;
        let w1: W1Codes = put(device, lay(&codes[0], parts.clone(), 8 * inp)).await?;
        let s1: W1Scales = put(device, some(&scales[0], parts.clone())).await?;
        let w2: W2Codes = put(device, lay(&codes[1], parts.clone(), 64 * MidPart::SIZE)).await?;
        let s2: W2Scales = put(device, some(&scales[1], parts.clone())).await?;
        let g: Gains = put(device, gains.clone()).await?;
        let rows: PromptLatent = put(device, latent.clone()).await?;
        let mut tables = Vec::new();
        for pass in 0..4 {
            let experts = picked[pass * 2..][..2].concat();
            let size = PARTS / 2 * run / 2;
            let at: PromptRowOffsets = offsets(device, &toks[pass * 2..][..2].concat(), inp * 2, 1).await?;
            tables.push((
                offsets(device, &experts, size, 1).await?,
                offsets(device, &experts, size / 16, 1).await?,
                offsets(device, &experts, 64, PARTS / 2).await?,
                at,
            ));
        }
        let pass = |p: usize| {
            let at = &tables[p];
            (&at.0, &at.1, &at.0, &at.1, &at.2, &at.3)
        };
        let buffer = alloc(device, 128 * ROWS * outs * 2)?;
        for launch in 0..3 {
            let mut out: RowsOut = tensor(&buffer)?;
            let mut times = Times::new();
            let args = (&mut *device, &w1, &s1, &w2, &s2, &g, &rows, pass(0), pass(1), pass(2), pass(3), &mut out);
            timed!(times, "experts", halves_prompt32x4, args);
            if launch == 2 {
                report.push((format!("half {half}: experts us, 4,096 rows"), times.spans[0].1));
            }
        }
        let got = values(read(device, &buffer).await?);
        for (at, sum) in sums.iter_mut().enumerate() {
            let o = at % outs;
            *sum += got[at - o + (o % 256 / 16 * 3 + o / 256) * 16 + o % 16];
        }
    }
    let far = |shift: usize| {
        let (mut worst, mut off) = (0f64, 0f64);
        for (at, sums) in sums.chunks_exact(outs).enumerate() {
            let want = &want[(at + shift) % (want.len() / outs) * outs..][..outs];
            let rms = (want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>() / outs as f64).sqrt();
            for (sum, want) in sums.iter().zip(want) {
                let error = f64::from(sum - want).abs() / rms;
                worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
                off += f64::from(u8::from(!(error <= 0.02)));
            }
        }
        (worst, off)
    };
    let ((worst, off), (_, control)) = (far(0), far(1));
    report.push(("halves' sum: largest error over a row's rms".into(), worst));
    report.push((format!("halves' sum: values off by more than 2% of it, of {}", want.len()), off));
    report.push(("control, the next row's (must be many)".into(), control));
    Ok(report)
}
