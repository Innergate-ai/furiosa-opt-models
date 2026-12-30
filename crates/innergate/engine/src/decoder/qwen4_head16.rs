//! The block-FP8 LM head for 16 users' rows in one launch (innergate, 2026-12-23): `qwen4_head8`'s
//! arithmetic per row, so its bits, with the weights loaded once. They are ~85% of a one-row head.
//! The rows are two groups of eight; a group's rows share a contraction pass in its time axis, as in
//! `qwen4_rows8`.

use super::qwen4_arena::{Pending, finish, pending, tensor};
use super::qwen4_gemv::{HeadBlock, HeadChunk, HeadFix, HeadFixRow, HeadIn};
use super::qwen4_gemv8::{B16, G, WIDE8Codes, WIDE8Scales};
use super::qwen4_head8::{Chunk, HB, HG, HeadCodes, HeadScales};
use super::qwen4_project::{Greedy, Hidden, Padded, Row, Token, Wide, greedy};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};

axes![HU = 2, HR = 8];

type Chip = m![1];
type Cl = m![Wide / 4096];
type Sl = m![Wide / 16 % 256];
const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// 16 users' mixed rows.
pub type HeadRows = HbmTensor<bf16, Chip, m![HU, HR, Hidden]>;
/// 16 users' logits over the padded vocabulary.
pub type HeadLogits = HbmTensor<bf16, Chip, m![HU, HR, Padded]>;

type Lanes = TrfTensor<f8e4m3, Chip, Cl, Sl, m![1], m![HR, HB % 8, HG]>;
type Sums = DmTensor<f32, Chip, Cl, Sl, m![Wide % 16, HR, 1 # 8]>;

struct X {
    scales: DmTensor<f32, Chip, Cl, Sl, m![HU, HR, HB, 1 # 8]>,
    /// Each group's codes; the TRF does not hold both, so a pass loads its half.
    codes: [Codes; 2],
}

/// `qwen4_head8`'s quantization of every row.
fn quantize16(device: &mut Device, x: &HeadRows) -> X {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let x: HbmTensorView<'_, bf16, Chip, m![HU, HR, HB, HG]> = unsafe { x.view().reshape() };
    let xs: DmTensor<bf16, Chip, Cl, m![Wide / 2048 % 2, HB, HG / 16], m![HU, HR, HG % 16]> =
        x.to_dm(&mut device.tdma);
    let scales: DmTensor<f32, Chip, Cl, Sl, m![HU, HR, HB, 1 # 8]> = device
        .main
        .begin(xs.view())
        .fetch::<m![HU, HR], m![HG % 16]>()
        .fetch_cast::<f32>()
        .switch::<Sl, m![HU, HR, HB, HG / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![HU, HR, HB, HG / 8], m![HG % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![HU, HR, HB, HG / 4], m![HG % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<HG, m![HU, HR, HB], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let codes = [
        codes_of(device, &xs, &scales, 0),
        codes_of(device, &xs, &scales, 1),
    ];
    X { scales, codes }
}

type Codes = DmTensor<f8e4m3, Chip, Cl, Sl, m![HR, HB, HG]>;

/// Group `u`'s codes; a group at a time, as the 256 scales of both overfill the VRF.
fn codes_of(
    device: &mut Device,
    xs: &DmTensor<bf16, Chip, Cl, m![Wide / 2048 % 2, HB, HG / 16], m![HU, HR, HG % 16]>,
    scales: &DmTensor<f32, Chip, Cl, Sl, m![HU, HR, HB, 1 # 8]>,
    u: usize,
) -> Codes {
    let all: VrfTensor<f32, Chip, Cl, Sl, m![HR, HB, 1 # 8]> = device
        .sub
        .begin(
            scales
                .view()
                .tile::<m![HU], 1, m![1 # 2, HR, HB, 1 # 8]>(u),
        )
        .fetch::<m![HR, HB], m![1 # 8]>()
        .collect::<m![HR, HB], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(xs.view().tile::<m![HU], 1, m![1 # 2, HR, HG % 16]>(u))
        .fetch::<m![HR], m![HG % 16]>()
        .fetch_cast::<f32>()
        .switch::<Sl, m![HR, HB, HG / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![HR, HB, HG / 8], m![HG % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![HR, HB, HG / 4], m![HG % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![HR, HB, HG / 8], m![HG % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![HG % 8 # 32]>()
        .commit_trim::<m![HG % 8]>()
        .commit()
}

fn half_lanes(device: &mut Device, codes: &Codes, h: usize) -> Lanes {
    device
        .sub
        .begin(
            codes
                .view()
                .tile::<m![HB / 8], 1, m![HR, HB % 8 # 16, HG]>(h),
        )
        .fetch::<m![HR, HB % 8, HG / 32], m![HG % 32]>()
        .collect::<m![HR, HB % 8, HG / 32], m![HG % 32]>()
        .to_trf()
}

/// Group `u`'s half `h`: the FP32 sums of each slice's 16 vocabulary rows for its eight users.
fn half16(device: &mut Device, w: &Chunk, x: &X, u: usize, h: usize) -> Sums {
    let ws: VrfTensor<f32, Chip, Cl, Sl, m![HB % 8, 1 # 8]> = device
        .sub
        .begin(w.scales.view().tile::<m![HB / 8], 1, m![HB % 8 # 16]>(h))
        .fetch::<m![HB % 8], m![1 # 8]>()
        .collect::<m![HB % 8], m![1 # 8]>()
        .to_vrf();
    let xs: VrfTensor<f32, Chip, Cl, Sl, m![HB % 8, HR, 1 # 8]> = device
        .sub
        .begin(
            x.scales
                .view()
                .tile::<m![HU], 1, m![1 # 2, HR, HB, 1 # 8]>(u)
                .tile::<m![HB / 8], 1, m![1 # 2, HR, HB % 8 # 16, 1 # 8]>(h),
        )
        .fetch::<m![HB % 8, HR], m![1 # 8]>()
        .collect::<m![HB % 8, HR], m![1 # 8]>()
        .to_vrf();
    let lanes = half_lanes(device, &x.codes[u], h);
    device
        .main
        .begin(
            w.codes
                .view()
                .tile::<m![HB / 8], 1, m![Wide % 16, HB % 8 # 16, HG]>(h),
        )
        .fetch::<m![Wide % 16, HB % 8, HG / 32], m![HG % 32]>()
        .collect::<m![Wide % 16, HB % 8, HG / 32], m![HG % 32]>()
        .contract_outer::<m![Wide % 16, HB % 8, HG / 64, HR], m![HG % 64], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Wide % 16, HB % 8, HR]>()
        .contract_lane::<m![Wide % 16, HB % 8, HR], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &xs)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ws)
        .vector_intra_slice_reduce::<HB, m![Wide % 16, HR], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// Chunk `c`'s weights. The codes go last: a transfer issued behind them would hold back the compute
/// that runs while they load.
fn load(device: &mut Device, codes: &HeadCodes, scales: &HeadScales, c: usize) -> Chunk {
    let scales = scales
        .view()
        .tile::<m![HeadChunk], 1, m![1 # 32, Wide / 16, HB]>(c)
        .to_dm(&mut device.tdma);
    let codes = codes
        .view()
        .tile::<m![HeadChunk], 1, m![1 # 32, Wide, HB, HG]>(c)
        .to_dm(&mut device.tdma);
    Chunk { codes, scales }
}

type Out = DmTensor<bf16, Chip, Cl, Sl, m![HR, Wide % 16]>;

/// Group `u`'s logits of a chunk.
fn group(device: &mut Device, w: &Chunk, x: &X, u: usize) -> Out {
    let first = half16(device, w, x, u, 0);
    let second = half16(device, w, x, u, 1);
    let second: VrfTensor<f32, Chip, Cl, Sl, m![HR, Wide % 16, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![HR, Wide % 16], m![1 # 8]>()
        .collect::<m![HR, Wide % 16], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![HR, Wide % 16], m![1 # 8]>()
        .collect::<m![HR, Wide % 16], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![HR, Wide % 16 / 4], m![Wide % 4 # 16]>()
        .commit_trim::<m![Wide % 4]>()
        .commit()
}

fn store(device: &mut Device, out: &Out, logits: &mut HeadLogits, u: usize, c: usize) {
    let mut runs: DmTensor<bf16, Chip, Cl, m![Wide / 128 % 32 # 256], m![HR, Wide % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    // SAFETY: [262144] is [32, 8192] in order.
    let chunks: HbmTensorViewMut<'_, bf16, Chip, m![HU, HR, HeadChunk, Wide]> =
        unsafe { logits.view_mut().reshape() };
    runs.view().to_hbm_view(
        &mut device.tdma,
        chunks
            .tile::<m![HU], 1, m![1 #{!} 2, HR, HeadChunk, Wide]>(u)
            .tile::<m![HeadChunk], 1, m![1 #{!} 2, HR, 1 #{!} 32, Wide]>(c),
    );
}

fn chunk16(device: &mut Device, w: Chunk, x: &X, logits: &mut HeadLogits, c: usize) {
    let first = group(device, &w, x, 0);
    let second = group(device, &w, x, 1);
    store(device, &first, logits, 0, c);
    store(device, &second, logits, 1, c);
}

/// 16 users' rows of a [Wide, Hidden] projection.
pub type WideRows = HbmTensor<bf16, Chip, m![HU, HR, Wide]>;

/// `qwen4_gemv8::wide8_body` of 16 rows, in its bits: the weight has the shape of one vocabulary
/// chunk and the two kernels share their arithmetic.
#[device(chip = 1)]
pub fn wide16(
    device: &mut Device,
    codes: &WIDE8Codes,
    scales: &WIDE8Scales,
    x: &HeadRows,
    out: &mut WideRows,
) {
    wide16_body(device, codes, scales, x, out)
}

/// The body of [`wide16`], verbatim, so [`super::qwen4_gdn_layer16`] runs it inside one joined
/// launch: the same statements in the same order.
pub(super) fn wide16_body(
    device: &mut Device,
    codes: &WIDE8Codes,
    scales: &WIDE8Scales,
    x: &HeadRows,
    out: &mut WideRows,
) {
    let x = quantize16(device, x);
    // SAFETY: both name 16 blocks of 128 in order.
    let scales: HbmTensorView<'_, f32, Chip, m![Wide / 16, HB]> = unsafe { scales.view().reshape() };
    let scales = scales.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let codes: HbmTensorView<'_, f8e4m3, Chip, m![Wide, HB, HG]> = unsafe { codes.view().reshape() };
    let codes = codes.to_dm(&mut device.tdma);
    let w = Chunk { codes, scales };
    let first = group(device, &w, &x, 0);
    let second = group(device, &w, &x, 1);
    store_wide(device, &first, out, 0);
    store_wide(device, &second, out, 1);
}

fn store_wide(device: &mut Device, rows: &Out, out: &mut WideRows, u: usize) {
    let mut runs: DmTensor<bf16, Chip, Cl, m![Wide / 128 % 32 # 256], m![HR, Wide % 128]> =
        DmTensor::new();
    rows.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![HU], 1, m![1 #{!} 2, HR, Wide]>(u),
    );
}

type Fill = DmTensor<bf16, Chip, m![1 # 2], m![HU, HR # 128], m![HeadFix, HeadIn]>;

/// Padding block `k` of every user.
fn fix(device: &mut Device, t: &Fill, logits: &mut HeadLogits, k: usize) {
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HU, HR, HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(k)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![HU, HR, 1 #{!} 512, HeadIn]>(485 + k),
        );
}

/// `qwen4_head8::lm_head8` of 16 rows, vocabulary chunks 0 to 7. All 31 in one launch
/// are more than the compiler schedules.
#[device(chip = 1)]
pub fn lm_head16_0(
    device: &mut Device,
    codes: &HeadCodes,
    scales: &HeadScales,
    x: &HeadRows,
    logits: &mut HeadLogits,
) {
    let x = quantize16(device, x);
    let w0 = load(device, codes, scales, 0);
    let w1 = load(device, codes, scales, 1);
    chunk16(device, w0, &x, logits, 0);
    let w2 = load(device, codes, scales, 2);
    chunk16(device, w1, &x, logits, 1);
    let w3 = load(device, codes, scales, 3);
    chunk16(device, w2, &x, logits, 2);
    let w4 = load(device, codes, scales, 4);
    chunk16(device, w3, &x, logits, 3);
    let w5 = load(device, codes, scales, 5);
    chunk16(device, w4, &x, logits, 4);
    let w6 = load(device, codes, scales, 6);
    chunk16(device, w5, &x, logits, 5);
    let w7 = load(device, codes, scales, 7);
    chunk16(device, w6, &x, logits, 6);
    chunk16(device, w7, &x, logits, 7);
}

/// `qwen4_head8::lm_head8` of 16 rows, vocabulary chunks 8 to 15. All 31 in one launch
/// are more than the compiler schedules.
#[device(chip = 1)]
pub fn lm_head16_1(
    device: &mut Device,
    codes: &HeadCodes,
    scales: &HeadScales,
    x: &HeadRows,
    logits: &mut HeadLogits,
) {
    let x = quantize16(device, x);
    let w8 = load(device, codes, scales, 8);
    let w9 = load(device, codes, scales, 9);
    chunk16(device, w8, &x, logits, 8);
    let w10 = load(device, codes, scales, 10);
    chunk16(device, w9, &x, logits, 9);
    let w11 = load(device, codes, scales, 11);
    chunk16(device, w10, &x, logits, 10);
    let w12 = load(device, codes, scales, 12);
    chunk16(device, w11, &x, logits, 11);
    let w13 = load(device, codes, scales, 13);
    chunk16(device, w12, &x, logits, 12);
    let w14 = load(device, codes, scales, 14);
    chunk16(device, w13, &x, logits, 13);
    let w15 = load(device, codes, scales, 15);
    chunk16(device, w14, &x, logits, 14);
    chunk16(device, w15, &x, logits, 15);
}

/// `qwen4_head8::lm_head8` of 16 rows, vocabulary chunks 16 to 23. All 31 in one launch
/// are more than the compiler schedules.
#[device(chip = 1)]
pub fn lm_head16_2(
    device: &mut Device,
    codes: &HeadCodes,
    scales: &HeadScales,
    x: &HeadRows,
    logits: &mut HeadLogits,
) {
    let x = quantize16(device, x);
    let w16 = load(device, codes, scales, 16);
    let w17 = load(device, codes, scales, 17);
    chunk16(device, w16, &x, logits, 16);
    let w18 = load(device, codes, scales, 18);
    chunk16(device, w17, &x, logits, 17);
    let w19 = load(device, codes, scales, 19);
    chunk16(device, w18, &x, logits, 18);
    let w20 = load(device, codes, scales, 20);
    chunk16(device, w19, &x, logits, 19);
    let w21 = load(device, codes, scales, 21);
    chunk16(device, w20, &x, logits, 20);
    let w22 = load(device, codes, scales, 22);
    chunk16(device, w21, &x, logits, 21);
    let w23 = load(device, codes, scales, 23);
    chunk16(device, w22, &x, logits, 22);
    chunk16(device, w23, &x, logits, 23);
}

/// `qwen4_head8::lm_head8` of 16 rows, vocabulary chunks 24 to 30 and the padding. All 31 in one launch
/// are more than the compiler schedules.
#[device(chip = 1)]
pub fn lm_head16_3(
    device: &mut Device,
    codes: &HeadCodes,
    scales: &HeadScales,
    x: &HeadRows,
    logits: &mut HeadLogits,
    fill: &HeadFixRow,
) {
    let x = quantize16(device, x);
    let w24 = load(device, codes, scales, 24);
    let w25 = load(device, codes, scales, 25);
    chunk16(device, w24, &x, logits, 24);
    let w26 = load(device, codes, scales, 26);
    chunk16(device, w25, &x, logits, 25);
    let w27 = load(device, codes, scales, 27);
    chunk16(device, w26, &x, logits, 26);
    let w28 = load(device, codes, scales, 28);
    chunk16(device, w27, &x, logits, 27);
    let w29 = load(device, codes, scales, 29);
    chunk16(device, w28, &x, logits, 28);
    let w30 = load(device, codes, scales, 30);
    chunk16(device, w29, &x, logits, 29);
    chunk16(device, w30, &x, logits, 30);
    let t: Fill = fill.to_dm(&mut device.tdma);
    fix(device, &t, logits, 0);
    fix(device, &t, logits, 1);
    fix(device, &t, logits, 2);
    fix(device, &t, logits, 3);
    fix(device, &t, logits, 4);
    fix(device, &t, logits, 5);
    fix(device, &t, logits, 6);
    fix(device, &t, logits, 7);
    fix(device, &t, logits, 8);
    fix(device, &t, logits, 9);
    fix(device, &t, logits, 10);
}

/// The whole head of 16 rows, submitted into `work`.
pub fn submit(
    device: &mut Device,
    (codes, scales, fill): (&HeadCodes, &HeadScales, &HeadFixRow),
    x: &HeadRows,
    logits: &mut HeadLogits,
    work: &mut Vec<Pending>,
) {
    let (c, s) = (codes, scales);
    work.push(pending(launch(lm_head16_0, (&mut *device, c, s, x, &mut *logits)).submit()));
    work.push(pending(launch(lm_head16_1, (&mut *device, c, s, x, &mut *logits)).submit()));
    work.push(pending(launch(lm_head16_2, (&mut *device, c, s, x, &mut *logits)).submit()));
    work.push(pending(launch(lm_head16_3, (&mut *device, c, s, x, &mut *logits, fill)).submit()));
}

fn other(e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> std::io::Error {
    std::io::Error::other(e)
}

async fn upload(device: &mut Device, bytes: &[u8]) -> std::io::Result<HbmBuffer> {
    let mut buffer = HbmBuffer::alloc(device, bytes.len()).map_err(other)?;
    let whole = buffer.slice_mut(0, ..).map_err(other)?;
    device.pdma.to_hbm(vec![(bytes, whole)]).await.map_err(other)?;
    Ok(buffer)
}

/// Bytes of one user's padded logits.
pub const LOGITS: usize = Padded::SIZE * 2;

/// The batched head's rows, logits and tokens, kept between steps.
pub struct HeadUsers {
    x: HbmBuffer,
    logits: HbmBuffer,
    tokens: HbmBuffer,
}

impl HeadUsers {
    /// Zero rows, and logits of the lowest finite BF16, which the head never writes past chunk 30.
    pub async fn new(device: &mut Device) -> std::io::Result<Self> {
        let low: Vec<u8> = std::iter::repeat_n(0xFF7Fu16.to_le_bytes(), 16 * Padded::SIZE)
            .flatten()
            .collect();
        Ok(Self {
            x: upload(device, &vec![0u8; HeadRows::size()]).await?,
            logits: upload(device, &low).await?,
            tokens: upload(device, &[0u8; 16 * TOKEN]).await?,
        })
    }

    /// Where user `u`'s final mixed row goes.
    pub fn row(&self, u: usize) -> std::io::Result<HbmBuffer> {
        const BYTES: usize = Hidden::SIZE * 2;
        self.x.alias(u * BYTES..(u + 1) * BYTES).map_err(other)
    }

    /// The whole rows buffer as the 16-row fronts' `Rows<Hidden>`, for one launch over every
    /// user's row.
    pub fn rows(&self) -> std::io::Result<super::qwen4_front16::Rows<Hidden>> {
        let whole: HbmTensor<bf16, Chip, m![HU, HR, Hidden]> = tensor(&self.x)?;
        let buffer = whole.into_buffer();
        // SAFETY: [2, 8, 2048] is 16 rows of 2048 in order: the same bytes as the fronts'
        // [16, 2048], users in order, so a `Rows<Hidden>` over it is the head's rows.
        tensor(&buffer)
    }

    /// The first `users` rows' greedy tokens, after `work`.
    pub async fn tokens(
        &self,
        device: &mut Device,
        head: (&HeadCodes, &HeadScales, &HeadFixRow),
        argmax: &Greedy,
        users: usize,
        mut work: Vec<Pending>,
    ) -> std::io::Result<Vec<i32>> {
        let x: HeadRows = tensor(&self.x)?;
        let mut logits: HeadLogits = tensor(&self.logits)?;
        submit(device, head, &x, &mut logits, &mut work);
        for u in 0..users {
            let row = self.logits.alias(u * LOGITS..(u + 1) * LOGITS).map_err(other)?;
            let token = self.tokens.alias(u * TOKEN..(u + 1) * TOKEN).map_err(other)?;
            let row: Row<Padded> = tensor(&row)?;
            let mut token: Token = tensor(&token)?;
            work.push(pending(
                launch(greedy, (&mut *device, argmax, &row, &mut token)).submit(),
            ));
        }
        finish(device, work, &[]).await?;
        super::qwen4_profile::lap("gap.0 step");
        let read = finish(device, Vec::new(), &[&self.tokens]).await?;
        super::qwen4_profile::lap("gap.1 tokens to host");
        let bits = |at: usize| u32::from(read[0][at].to_bits());
        Ok((0..users)
            .map(|u| (bits(u * TOKEN / 2) | bits(u * TOKEN / 2 + 1) << 16) as i32)
            .collect())
    }
}

/// Bytes of one [`Token`].
const TOKEN: usize = 16;

/// [`submit`] against [`super::qwen4_head8::lm_head8`] a row at a time on random codes, scales
/// and rows: differing logits, non-finite ones and both times, `n` timed launches.
pub async fn check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Codes without E4M3's two NaN patterns.
    let mut codes = vec![0u8; Padded::SIZE * Hidden::SIZE];
    for eight in codes.chunks_exact_mut(8) {
        let mut v = next().to_le_bytes();
        for b in &mut v {
            if *b & 0x7f == 0x7f {
                *b ^= 1;
            }
        }
        eight.copy_from_slice(&v);
    }
    let scales: Vec<u8> = (0..HeadScales::size() / 4)
        .flat_map(|_| ((next() % 1000 + 1) as f32 * 1e-6).to_le_bytes())
        .collect();
    let rows: Vec<u8> = (0..16 * Hidden::SIZE)
        .flat_map(|_| {
            let v = (next() % 4096) as f32 / 1024.0 - 2.0;
            bf16::from_f32(v).to_bits().to_le_bytes()
        })
        .collect();
    let fill: Vec<u8> = std::iter::repeat_n(0xFF7Fu16.to_le_bytes(), HeadFix::SIZE * HeadIn::SIZE)
        .flatten()
        .collect();
    let tail: Vec<u8> = std::iter::repeat_n(0xFF7Fu16.to_le_bytes(), 16 * Padded::SIZE)
        .flatten()
        .collect();
    let codes: HeadCodes = tensor(&upload(device, &codes).await?)?;
    let scales: HeadScales = tensor(&upload(device, &scales).await?)?;
    let rows = upload(device, &rows).await?;
    let fill: HeadFixRow = tensor(&upload(device, &fill).await?)?;
    let (all, one) = (upload(device, &tail).await?, upload(device, &tail).await?);
    let x: HeadRows = tensor(&rows)?;
    let mut logits: HeadLogits = tensor(&all)?;
    let mut us = [0f64; 2];
    for round in 0..=n {
        let t = std::time::Instant::now();
        let mut work = Vec::new();
        submit(device, (&codes, &scales, &fill), &x, &mut logits, &mut work);
        finish(device, work, &[]).await?;
        if round > 0 {
            us[0] += t.elapsed().as_secs_f64() * 1e6 / n as f64;
        }
        let t = std::time::Instant::now();
        for u in 0..16 {
            let bytes = Hidden::SIZE * 2;
            let x: Row<Hidden> = tensor(&rows.alias(u * bytes..(u + 1) * bytes).map_err(other)?)?;
            let mut out: Row<Padded> =
                tensor(&one.alias(u * LOGITS..(u + 1) * LOGITS).map_err(other)?)?;
            launch(
                super::qwen4_head8::lm_head8,
                (&mut *device, &codes, &scales, &x, &mut out, &fill),
            )
            .await
            .map_err(other)?;
        }
        if round > 0 {
            us[1] += t.elapsed().as_secs_f64() * 1e6 / n as f64;
        }
    }
    let got = finish(device, Vec::new(), &[&all, &one]).await?;
    let differ = (got[0].iter().zip(&got[1])).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let odd = got[1].iter().filter(|v| !v.to_f32().is_finite()).count();
    let zero = got[1].iter().filter(|v| v.to_f32() == 0.0).count();
    Ok(vec![
        ("head16 logits that differ (of 4194304)".into(), differ as f64),
        ("head16 non-finite, reference".into(), odd as f64),
        ("head16 zero, reference".into(), zero as f64),
        ("head16 us".into(), us[0]),
        ("16 x head8 us".into(), us[1]),
    ])
}
