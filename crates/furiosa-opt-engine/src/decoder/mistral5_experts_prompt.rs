//! NemoChonk (Mistral 5)'s 4-bit experts for prompts (innergate, 2026-12-30): a variant of
//! [`super::mistral5_experts`]'s `experts16x4` in which a block is 32 rows of one expert — four
//! groups of eight — instead of eight rows. The expert's weights load once for all 32 rows, and
//! there are no sums per user: every row's output is stored.
//!
//! The arithmetic is the decode kernel's: `h = x w1^T g1`, `t = bf16(tanh(h / 16))`,
//! `a = bf16((16 max(t, 0))^2)`, `y = bf16(a w2^T g2)`, with the middle values and the outputs
//! rounded to BF16 as the decode kernel rounds them. `Group` is the outer time axis throughout: the
//! rows of the four groups contract the same weights, and each group's rows are lanes as in decode.

use super::mistral5_experts::{Blk, Chip, Cl, Dm, Eight, In, MidPart, Out, Pass, Row, Sl, Two, UpCodes};
use furiosa_opt_std::prelude::*;

axes![Group = 4, Token = 2048];

/// The prompt's rows: 2,048 tokens of `In` each.
pub(super) type PromptLatent = HbmTensor<bf16, Chip, m![Token, In]>;
/// Each row's byte offset in `PromptLatent` (token * 1536). Rows that are not used repeat a live
/// row; the kernel does not know about them.
pub(super) type PromptRowOffsets = HbmTensor<i32, Chip, m![Blk, Group, Row]>;
/// Every row's output: a whole row in one 1,536-byte run. The order inside a row is
/// `[Out % 256 / 8, Out / 256, Out % 8]`, on purpose.
pub(super) type RowsOut =
    HbmTensor<bf16, Chip, m![Pass, Blk, Group, Row, Out % 256 / 8, Out / 256, Out % 8]>;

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