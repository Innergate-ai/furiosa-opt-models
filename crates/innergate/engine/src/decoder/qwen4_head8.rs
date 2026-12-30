//! The LM head in block FP8 (innergate, 2026-12-12): the checkpoint's BF16 `lm_head` quantized at load
//! as the checkpoint's experts are (128 x 128 blocks, scale = largest magnitude / 448, codes
//! saturated to nearest even), the row quantized on the device per 128 values as `qwen4_bank`
//! does, 16 rows a slice per 8192-row chunk (a slice's rows share one block row, so its 16 weight
//! scales), FP32 partial sums per (row, block) scaled and added. Half the bytes of
//! `qwen4_gemv::lm_head`; a numerics change (QWEN4_FP8_HEAD), to be judged against a GPU reference.

use super::qwen4_gemv::{HeadBlock, HeadChunk, HeadFix, HeadFixRow, HeadIn};
use super::qwen4_project::{Padded, Row, Wide};
use furiosa_opt_std::prelude::*;

axes![HB = 16, HG = 128];

type Chip = m![1];
type Cl = m![Wide / 4096];
type Sl = m![Wide / 16 % 256];
const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// E4M3 codes, [32, 8192, 16, 128]: rows past the vocabulary are zero.
pub type HeadCodes = HbmTensor<f8e4m3, Chip, m![HeadChunk, Wide, HB, HG]>;
/// Each 16-row group's 16 block scales, [32, 512, 16].
pub type HeadScales = HbmTensor<f32, Chip, m![HeadChunk, Wide / 16, HB]>;

type Lanes = TrfTensor<f8e4m3, Chip, Cl, Sl, m![1], m![HB % 8, HG]>;
type Scales8 = VrfTensor<f32, Chip, Cl, Sl, m![HB % 8, 1 # 8]>;

struct X {
    scales: [Scales8; 2],
    lanes: [Lanes; 2],
}

pub(crate) struct Chunk {
    pub(crate) codes: DmTensor<f8e4m3, Chip, Cl, Sl, m![Wide % 16, HB, HG]>,
    pub(crate) scales: DmTensor<f32, Chip, Cl, Sl, m![HB]>,
}

fn quantize(device: &mut Device, x: &Row<super::qwen4_project::Hidden>) -> X {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let x: HbmTensorView<'_, bf16, Chip, m![HB, HG]> = unsafe { x.view().reshape() };
    let xs: DmTensor<bf16, Chip, Cl, m![Wide / 2048 % 2, HB, HG / 16], m![HG % 16]> =
        x.to_dm(&mut device.tdma);
    let scales: DmTensor<f32, Chip, Cl, Sl, m![HB, 1 # 8]> = device
        .main
        .begin(xs.view())
        .fetch::<m![1], m![HG % 16]>()
        .fetch_cast::<f32>()
        .switch::<Sl, m![HB, HG / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![HB, HG / 8], m![HG % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![HB, HG / 4], m![HG % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<HG, m![HB], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, Cl, Sl, m![HB, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![HB], m![1 # 8]>()
        .collect::<m![HB], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, Cl, Sl, m![HB, HG]> = device
        .main
        .begin(xs.view())
        .fetch::<m![1], m![HG % 16]>()
        .fetch_cast::<f32>()
        .switch::<Sl, m![HB, HG / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![HB, HG / 8], m![HG % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![HB, HG / 4], m![HG % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![HB, HG / 8], m![HG % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![HG % 8 # 32]>()
        .commit_trim::<m![HG % 8]>()
        .commit();
    let half_scales = |device: &mut Device, h: usize| -> Scales8 {
        device
            .sub
            .begin(
                scales
                    .view()
                    .tile::<m![HB / 8], 1, m![HB % 8 # 16, 1 # 8]>(h),
            )
            .fetch::<m![HB % 8], m![1 # 8]>()
            .collect::<m![HB % 8], m![1 # 8]>()
            .to_vrf()
    };
    let half_lanes = |device: &mut Device, h: usize| -> Lanes {
        device
            .sub
            .begin(codes.view().tile::<m![HB / 8], 1, m![HB % 8 # 16, HG]>(h))
            .fetch::<m![HB % 8, HG / 32], m![HG % 32]>()
            .collect::<m![HB % 8, HG / 32], m![HG % 32]>()
            .to_trf()
    };
    let scales = [half_scales(device, 0), half_scales(device, 1)];
    let lanes = [half_lanes(device, 0), half_lanes(device, 1)];
    X { scales, lanes }
}

fn load(device: &mut Device, codes: &HeadCodes, scales: &HeadScales, c: usize) -> Chunk {
    Chunk {
        codes: codes
            .view()
            .tile::<m![HeadChunk], 1, m![1 # 32, Wide, HB, HG]>(c)
            .to_dm(&mut device.tdma),
        scales: scales
            .view()
            .tile::<m![HeadChunk], 1, m![1 # 32, Wide / 16, HB]>(c)
            .to_dm(&mut device.tdma),
    }
}

/// Half `h`'s FP32 sums of each slice's 16 rows.
fn half(
    device: &mut Device,
    w: &Chunk,
    x: &X,
    h: usize,
) -> DmTensor<f32, Chip, Cl, Sl, m![Wide % 16, 1 # 8]> {
    let scale: Scales8 = device
        .sub
        .begin(w.scales.view().tile::<m![HB / 8], 1, m![HB % 8 # 16]>(h))
        .fetch::<m![HB % 8], m![1 # 8]>()
        .collect::<m![HB % 8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(
            w.codes
                .view()
                .tile::<m![HB / 8], 1, m![Wide % 16, HB % 8 # 16, HG]>(h),
        )
        .fetch::<m![Wide % 16, HB % 8, HG / 32], m![HG % 32]>()
        .collect::<m![Wide % 16, HB % 8, HG / 32], m![HG % 32]>()
        .contract_outer::<m![Wide % 16, HB % 8, HG / 64], m![HG % 64], _, _, _>(&x.lanes[h])
        .contract_packet::<m![1]>()
        .contract_time::<m![Wide % 16, HB % 8]>()
        .contract_lane::<m![Wide % 16, HB % 8], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x.scales[h])
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<HB, m![Wide % 16], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn chunk(device: &mut Device, w: Chunk, x: &X, logits: &mut Row<Padded>, c: usize) {
    let first = half(device, &w, x, 0);
    let second = half(device, &w, x, 1);
    let second: VrfTensor<f32, Chip, Cl, Sl, m![Wide % 16, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Wide % 16], m![1 # 8]>()
        .collect::<m![Wide % 16], m![1 # 8]>()
        .to_vrf();
    let out: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 16]> = device
        .main
        .begin(first.view())
        .fetch::<m![Wide % 16], m![1 # 8]>()
        .collect::<m![Wide % 16], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Wide % 16 / 4], m![Wide % 4 # 16]>()
        .commit_trim::<m![Wide % 4]>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Wide / 128 % 32 # 256], m![Wide % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    // SAFETY: [262144] is [32, 8192] in order.
    let mut chunks: HbmTensorViewMut<'_, bf16, Chip, m![HeadChunk, Wide]> =
        unsafe { logits.view_mut().reshape() };
    runs.view().to_hbm_view(
        &mut device.tdma,
        chunks.tile::<m![HeadChunk], 1, m![1 #{!} 32, Wide]>(c),
    );
}

/// `logits = w x` in block FP8 over the padded vocabulary, then the padding logits set to `fill`.
#[device(chip = 1)]
pub fn lm_head8(
    device: &mut Device,
    codes: &HeadCodes,
    scales: &HeadScales,
    x: &Row<super::qwen4_project::Hidden>,
    logits: &mut Row<Padded>,
    fill: &HeadFixRow,
) {
    let x = quantize(device, x);
    let w0 = load(device, codes, scales, 0);
    let w1 = load(device, codes, scales, 1);
    chunk(device, w0, &x, logits, 0);
    let w2 = load(device, codes, scales, 2);
    chunk(device, w1, &x, logits, 1);
    let w3 = load(device, codes, scales, 3);
    chunk(device, w2, &x, logits, 2);
    let w4 = load(device, codes, scales, 4);
    chunk(device, w3, &x, logits, 3);
    let w5 = load(device, codes, scales, 5);
    chunk(device, w4, &x, logits, 4);
    let w6 = load(device, codes, scales, 6);
    chunk(device, w5, &x, logits, 5);
    let w7 = load(device, codes, scales, 7);
    chunk(device, w6, &x, logits, 6);
    let w8 = load(device, codes, scales, 8);
    chunk(device, w7, &x, logits, 7);
    let w9 = load(device, codes, scales, 9);
    chunk(device, w8, &x, logits, 8);
    let w10 = load(device, codes, scales, 10);
    chunk(device, w9, &x, logits, 9);
    let w11 = load(device, codes, scales, 11);
    chunk(device, w10, &x, logits, 10);
    let w12 = load(device, codes, scales, 12);
    chunk(device, w11, &x, logits, 11);
    let w13 = load(device, codes, scales, 13);
    chunk(device, w12, &x, logits, 12);
    let w14 = load(device, codes, scales, 14);
    chunk(device, w13, &x, logits, 13);
    let w15 = load(device, codes, scales, 15);
    chunk(device, w14, &x, logits, 14);
    let w16 = load(device, codes, scales, 16);
    chunk(device, w15, &x, logits, 15);
    let w17 = load(device, codes, scales, 17);
    chunk(device, w16, &x, logits, 16);
    let w18 = load(device, codes, scales, 18);
    chunk(device, w17, &x, logits, 17);
    let w19 = load(device, codes, scales, 19);
    chunk(device, w18, &x, logits, 18);
    let w20 = load(device, codes, scales, 20);
    chunk(device, w19, &x, logits, 19);
    let w21 = load(device, codes, scales, 21);
    chunk(device, w20, &x, logits, 20);
    let w22 = load(device, codes, scales, 22);
    chunk(device, w21, &x, logits, 21);
    let w23 = load(device, codes, scales, 23);
    chunk(device, w22, &x, logits, 22);
    let w24 = load(device, codes, scales, 24);
    chunk(device, w23, &x, logits, 23);
    let w25 = load(device, codes, scales, 25);
    chunk(device, w24, &x, logits, 24);
    let w26 = load(device, codes, scales, 26);
    chunk(device, w25, &x, logits, 25);
    let w27 = load(device, codes, scales, 27);
    chunk(device, w26, &x, logits, 26);
    let w28 = load(device, codes, scales, 28);
    chunk(device, w27, &x, logits, 27);
    let w29 = load(device, codes, scales, 29);
    chunk(device, w28, &x, logits, 28);
    let w30 = load(device, codes, scales, 30);
    chunk(device, w29, &x, logits, 29);
    chunk(device, w30, &x, logits, 30);
    let t: DmTensor<bf16, Chip, m![1 # 2], m![1 # 256], m![HeadFix, HeadIn]> =
        fill.to_dm(&mut device.tdma);
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(0)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(485),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(1)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(486),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(2)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(487),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(3)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(488),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(4)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(489),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(5)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(490),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(6)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(491),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(7)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(492),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(8)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(493),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(9)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(494),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(10)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(495),
        );
}

/// The host side: `w` ([248320, 2048] BF16, row-major) as zero-padded block-FP8 codes and each
/// 16-row group's block scales, fom's `Granularity::quantize` rule per 128 x 128 block.
pub fn quantize_host(w: &[u8]) -> (Vec<f8e4m3>, Vec<f32>) {
    let (rows, cols) = (w.len() / 2 / 2048, 2048);
    let value = |r: usize, c: usize| -> f32 {
        let at = (r * cols + c) * 2;
        bf16::from_bits(u16::from_le_bytes([w[at], w[at + 1]])).to_f32()
    };
    let largest = f32::from(f8e4m3::from_f32(f32::MAX));
    let padded = Padded::SIZE;
    let mut codes = vec![f8e4m3::from_f32(0.0); padded * cols];
    let mut block_scales = vec![0.0f32; padded / 128 * 16];
    for rb in 0..padded / 128 {
        for cb in 0..16 {
            let mut top = 0.0f32;
            for r in rb * 128..(rb * 128 + 128).min(rows) {
                for c in cb * 128..cb * 128 + 128 {
                    top = top.max(value(r, c).abs());
                }
            }
            let scale = top / largest;
            block_scales[rb * 16 + cb] = scale;
            let reciprocal = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for r in rb * 128..(rb * 128 + 128).min(rows) {
                for c in cb * 128..cb * 128 + 128 {
                    codes[r * cols + c] =
                        f8e4m3::from_f32((value(r, c) * reciprocal).min(largest).max(-largest));
                }
            }
        }
    }
    // Each 16-row group carries its block row's 16 scales: [32 chunks, 512 groups, 16].
    let scales = (0..padded / 16)
        .flat_map(|g| block_scales[(g * 16 / 128) * 16..(g * 16 / 128) * 16 + 16].to_vec())
        .collect();
    (codes, scales)
}
