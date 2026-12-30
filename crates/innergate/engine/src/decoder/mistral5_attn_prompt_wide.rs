//! NemoChonk (Mistral 5)'s attention over a prompt's 8,192 entries (innergate, 2026-12-30): the
//! [`super::mistral5_attn_prompt::attn_prompt_heads`] kernel widened from 2,048 entries a user to
//! 8,192, four windows of 2,048, with ONE softmax over all of them.
//!
//! A slice (`m![Ps]`, 256, both clusters `m![Kv]`) holds entries `[Win, P8]`, 32 of them. The keys
//! of a user lie in order `[Win, Ps, P8, D]`; the mask `[Ps, Blk, Tok, Win, P8]` is 0 where a token
//! sees an entry and about -1e30 elsewhere.
//!
//! The score pass runs once a window, because a slice's mask (`[Blk, Tok, Win, P8]`, 16 KB) does not
//! fit the 8 KB VRF while each window's `[Blk, Tok, P8]` (4 KB) does. Each pass commits into its
//! window of `scores: [Blk, Tok, Win, P8, G]`. [`over_entries4`] then reduces over `Win` AND `P8` in
//! the slice and over the slices, for the largest score and the sum of the exponentials, so the
//! softmax is over all 8,192. The value contraction sums over `Win`, `P8` and the slices.

use super::mistral5_attn_prompt::{Gathered, HeadDm, HeadVrf, HeadsOut, PromptQueries};
use super::mistral5_gdp_prompt::{Blk, Tok, Two};
use super::qwen4_attn::{D, G, Kv, P8, Ps};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};

axes![Win = 4, Entries = 32, Eight = 8];
const _: () = assert!(Entries::SIZE == Win::SIZE * P8::SIZE);

type Chip = m![1];

/// Of the slice that gathers a row's four heads.
type SliceVrf<E> = VrfTensor<f32, Chip, m![Kv], m![Blk, Tok, G / 4], E>;

/// One user's room of 8,192 entries: four windows of 2,048, in order.
pub type WideEntries = HbmTensor<f8e4m3, Chip, m![Win, Ps, P8, D]>;
/// 0 where a token sees an entry, a large negative number elsewhere.
pub type WideMask = HbmTensor<f32, Chip, m![Ps, Blk, Tok, Win, P8]>;

/// What a launch hands on of its softmax: every row's and head's largest score so far, or the sum of the exponentials of
/// the scores less that. With the heads so far, normalised by the sum, any number of launches have one softmax.
pub type Totals = HbmTensor<f32, Chip, m![Kv, Blk, Tok, G]>;

/// The largest score, or the sum, of every head of every token over all 8,192 entries, in every
/// slice: [`super::mistral5_attn_prompt`]`'s over_entries` generalised over `Win` AND `P8`.
fn over_entries4(
    device: &mut Device,
    x: &HeadDm<f32, m![Blk, Tok, Win, P8, G]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> HeadDm<f32, m![Blk, Tok, G]> {
    // SAFETY: `Win` and `P8` are adjacent in the element and `Win` is major, so regrouping them into
    // `Entries` (win-major) keeps the wire order; the reduce over `Entries` is the reduce over both.
    let x: DmTensorView<f32, Chip, m![Kv], m![Ps], m![Blk, Tok, Entries, G]> =
        unsafe { x.view().reshape() };
    let total: DmTensor<f32, Chip, m![Kv], m![1 # 256], m![Blk, Tok, G]> = device
        .main
        .begin(x)
        .fetch::<m![Blk, Tok, Entries], m![G]>()
        .collect::<m![Blk, Tok, Entries], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Entries, G / 4], m![G % 4]>()
        .vector_intra_slice_reduce::<Entries, m![Blk, Tok, G / 4], m![G % 4]>(op)
        .vector_widen_concat::<m![Blk, Tok], m![G]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Blk, Tok]>(across)
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's totals.
    unsafe { total.reshape() }
}

/// A value a row and head as an operand.
fn operand(device: &mut Device, x: &HeadDm<f32, m![Blk, Tok, G]>) -> HeadVrf<m![Blk, Tok, G]> {
    device.sub.begin(x.view()).fetch::<m![Blk, Tok], m![G]>().collect::<m![Blk, Tok], m![G]>().to_vrf()
}

/// Hands on what every slice holds.
fn hand_on(device: &mut Device, x: HeadDm<f32, m![Blk, Tok, G]>, out: &mut Totals) {
    // SAFETY: every slice of a cluster holds the same, and the first one's goes out.
    let x: DmTensor<f32, Chip, m![Kv], m![1 # 256], m![Blk, Tok, G]> = unsafe { x.reshape() };
    x.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// One user's queries, as the slices make them.
fn load_q(
    device: &mut Device,
    queries: &PromptQueries,
    user: usize,
) -> DmTensor<bf16, Chip, m![Kv], m![G, D / 8], m![Blk, Tok, D % 8]> {
    queries
        .view()
        .tile::<m![Two], 1, m![Kv, G, D / 8, 1 # 2, Blk, Tok, D % 8]>(user)
        .to_dm(&mut device.tdma)
}

/// A window's keys and mask. A load runs under the pass written just before it, so the next window's follow a window's
/// score pass.
fn load_window(
    device: &mut Device,
    keys: &WideEntries,
    mask: &WideMask,
    window: usize,
) -> (HeadDm<f8e4m3, m![P8, D]>, HeadDm<f32, m![Blk, Tok, P8]>) {
    // A slice's run of `Win` is unbroken in the HBM, so the tile reads once.
    let keys = keys.view().tile::<m![Win], 1, m![1 # 4, Ps, P8, D]>(window).to_dm(&mut device.tdma);
    (keys, mask.view().tile::<m![Win], 1, m![Ps, Blk, Tok, 1 # 4, P8]>(window).to_dm(&mut device.tdma))
}

/// A user's scores, window by window.
fn score_user(
    device: &mut Device,
    queries: &PromptQueries,
    user: usize,
    keys: &WideEntries,
    mask: &WideMask,
) -> HeadDm<f32, m![Blk, Tok, Win, P8, G]> {
    let mut scores: HeadDm<f32, m![Blk, Tok, Win, P8, G]> = DmTensor::new();
    let q = load_q(device, queries, user);
    let next = load_window(device, keys, mask, 0);
    score_window(device, &q, next, &mut scores, 0);
    let next = load_window(device, keys, mask, 1);
    score_window(device, &q, next, &mut scores, 1);
    let next = load_window(device, keys, mask, 2);
    score_window(device, &q, next, &mut scores, 2);
    let next = load_window(device, keys, mask, 3);
    score_window(device, &q, next, &mut scores, 3);
    scores
}

/// One window's score pass, committed into the window's `scores`.
fn score_window(
    device: &mut Device,
    q: &DmTensor<bf16, Chip, m![Kv], m![G, D / 8], m![Blk, Tok, D % 8]>,
    (keys, mask): (HeadDm<f8e4m3, m![P8, D]>, HeadDm<f32, m![Blk, Tok, P8]>),
    scores: &mut HeadDm<f32, m![Blk, Tok, Win, P8, G]>,
    window: usize,
) {
    let keys: HeadDm<bf16, m![P8, D]> = Convert::<bf16>::default().forward(device, keys);
    let keys: TrfTensor<bf16, Chip, m![Kv], m![Ps], m![P8], m![D / 8, D % 8 # 16]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![P8, D / 8], m![D % 8]>()
        .collect::<m![P8, D / 8], m![D % 8 # 16]>()
        .to_trf();
    // 4 KB in the VRF.
    let mask: HeadVrf<m![Blk, Tok, P8]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Blk, Tok], m![P8]>()
        .collect::<m![Blk, Tok], m![P8]>()
        .to_vrf();
    device
        .main
        .begin(q.view())
        .fetch::<m![Blk, Tok], m![D % 8]>()
        .switch::<m![Ps], m![Blk, Tok, G, D / 8]>(SwitchConfig::Broadcast01 { slice1: 256, slice0: 1, time0: 1 })
        .collect::<m![Blk, Tok, G, D / 8, 1], m![D % 8 # 16]>()
        .contract_outer::<m![Blk, Tok, G, D / 8, 1, 1], m![1, D % 8 # 16], _, _, _>(&keys)
        .contract_packet::<m![1]>()
        .contract_time::<m![Blk, Tok, G]>()
        .contract_lane::<m![Blk, Tok, G], m![P8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, G, P8 / 4], m![P8 % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &mask)
        .vector_widen_concat::<m![Blk, Tok, G], m![P8]>()
        .vector_final()
        .transpose::<m![Blk, Tok, G / 2, P8], m![G % 2 # 8]>()
        .commit_trim::<m![G % 2]>()
        .commit_view(scores.view_mut().tile::<m![Win], 1, m![Blk, Tok, 1 #{!} 4, P8, G]>(window));
}

/// A user's scores over the softmax and the value contraction, on top of what the launches `before` left (their largest
/// scores, sums and heads).
#[allow(clippy::too_many_arguments)]
fn finish_user(
    device: &mut Device,
    values: &WideEntries,
    scores: HeadDm<f32, m![Blk, Tok, Win, P8, G]>,
    largest: &Totals,
    sum: &Totals,
    heads: &Gathered,
    largest_after: &mut Totals,
    sum_after: &mut Totals,
    heads_after: &mut Gathered,
) {
    let before: HeadDm<f32, m![Blk, Tok, G]> = largest.to_dm(&mut device.tdma);
    let here = over_entries4(device, &scores, IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max);
    let here = operand(device, &here);
    let largest: HeadDm<f32, m![Blk, Tok, G]> = device
        .main
        .begin(before.view())
        .fetch::<m![Blk, Tok], m![G]>()
        .collect::<m![Blk, Tok], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &here)
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(here);
    let top = operand(device, &largest);
    let shares: HeadDm<f32, m![Blk, Tok, Win, P8, G]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Blk, Tok, Win, P8], m![G]>()
        .collect::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Win, P8, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(scores);
    // What the sum before is worth beside the largest score now.
    let worth: HeadDm<f32, m![Blk, Tok, G]> = device
        .main
        .begin(before.view())
        .fetch::<m![Blk, Tok], m![G]>()
        .collect::<m![Blk, Tok], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk, Tok], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(top);
    let worth = operand(device, &worth);
    let before: HeadDm<f32, m![Blk, Tok, G]> = sum.to_dm(&mut device.tdma);
    let before: HeadDm<f32, m![Blk, Tok, G]> = device
        .main
        .begin(before.view())
        .fetch::<m![Blk, Tok], m![G]>()
        .collect::<m![Blk, Tok], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &worth)
        .vector_widen_concat::<m![Blk, Tok], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(worth);
    let here = over_entries4(device, &shares, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
    let here = operand(device, &here);
    let sum: HeadDm<f32, m![Blk, Tok, G]> = device
        .main
        .begin(before.view())
        .fetch::<m![Blk, Tok], m![G]>()
        .collect::<m![Blk, Tok], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &here)
        .vector_widen_concat::<m![Blk, Tok], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(here);
    let all = operand(device, &sum);
    let shares: HeadDm<bf16, m![Blk, Tok, G, Win, P8]> = device
        .main
        .begin(shares.view())
        .fetch::<m![Blk, Tok, Win, P8], m![G]>()
        .collect::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Win, P8, G / 4], m![G % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_final()
        .cast::<bf16, m![G # 16]>()
        .transpose::<m![Blk, Tok, Win, P8 / 4, G], m![P8 % 4 # 16]>()
        .commit_trim::<m![P8 % 4]>()
        .commit();
    // The share of the heads so far, a 256th of it in every slice, eight times.
    let kept: HeadDm<f32, m![Blk, Tok, G, Eight]> = device
        .main
        .begin(before.view())
        .fetch::<m![Blk, Tok, Eight], m![G]>()
        .collect::<m![Blk, Tok, Eight], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Eight, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1.0f32 / Ps::SIZE as f32 })
        .vector_fp_div(&all)
        .vector_widen_concat::<m![Blk, Tok, Eight], m![G]>()
        .vector_final()
        .transpose::<m![Blk, Tok, Eight / 2, G], m![Eight % 2 # 8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit();
    drop(all);
    // Summed to the slice that holds the head.
    let kept: DmTensor<f32, Chip, m![Kv], m![Blk, Tok, G / 4], m![G % 4, Eight]> = device
        .main
        .begin(kept.view())
        .fetch::<m![Blk, Tok, G], m![Eight]>()
        .collect::<m![Blk, Tok, G], m![Eight]>()
        .vector_init()
        .vector_inter_slice_reduce::<m![Blk, Tok, G / 4], m![G % 4]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    hand_on(device, largest, largest_after);
    hand_on(device, sum, sum_after);
    let values: HeadDm<f8e4m3, m![Win, P8, D]> = values.to_dm(&mut device.tdma);
    let values: HeadDm<bf16, m![Win, P8, D]> = Convert::<bf16>::default().forward(device, values);
    let turned: HeadDm<bf16, m![D, Win, P8]> = device
        .main
        .begin(values.view())
        .fetch::<m![Win, D / 8, P8], m![D % 8]>()
        .collect::<m![Win, D / 8, P8], m![D % 8 # 16]>()
        .transpose::<m![Win, D / 8, P8 / 4, D % 8], m![P8 % 4 # 16]>()
        .commit_trim::<m![P8 % 4]>()
        .commit();
    let values: TrfTensor<bf16, Chip, m![Kv], m![Ps], m![D % 8], m![D / 8, Win, P8 # 16]> = device
        .sub
        .begin(turned.view())
        .fetch::<m![D % 8, D / 8, Win], m![P8]>()
        .collect::<m![D % 8, D / 8, Win], m![P8 # 16]>()
        .to_trf();
    let added: DmTensor<f32, Chip, m![Kv], m![Blk, Tok, G / 4], m![G % 4, D]> = device
        .main
        .begin(shares.view())
        .fetch::<m![Blk, Tok, G, D / 8, Win], m![P8]>()
        .collect::<m![Blk, Tok, G, D / 8, Win], m![P8 # 16]>()
        .contract_outer::<m![Blk, Tok, G, D / 8, Win, 1], m![1, P8 # 16], _, _, _>(&values)
        .contract_packet::<m![1]>()
        // The windows are summed here: the sum over the slices takes one value a slice at a time (as a sum over time
        // too, with the windows outside `D / 8`, it never ended on the chip, 2026-12-30).
        .contract_time::<m![Blk, Tok, G, D / 8]>()
        .contract_lane::<m![Blk, Tok, G, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Blk, Tok, G / 4], m![G % 4, D / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit();
    let slice = |device: &mut Device, x: &DmTensor<f32, Chip, m![Kv], m![Blk, Tok, G / 4], m![G % 4, D]>| -> SliceVrf<m![G % 4, D]> {
        device.sub.begin(x.view()).fetch::<m![G % 4, D / 8], m![D % 8]>().collect::<m![G % 4, D / 8], m![D % 8]>().to_vrf()
    };
    let added = slice(device, &added);
    let kept: SliceVrf<m![G % 4, Eight]> =
        device.sub.begin(kept.view()).fetch::<m![G % 4], m![Eight]>().collect::<m![G % 4], m![Eight]>().to_vrf();
    // SAFETY: a head's share stands in all eight lanes.
    let kept: SliceVrf<m![G % 4, 1 # 8]> = unsafe { kept.reshape() };
    let heads: HeadsOut = heads.to_dm(&mut device.tdma);
    let heads: HeadsOut = device
        .main
        .begin(heads.view())
        .fetch::<m![G % 4, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G % 4, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G % 4, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kept)
        .vector_fp_binary(FpBinaryOp::AddF, &added)
        .vector_widen_concat::<m![G % 4, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    heads.view().to_hbm_view(&mut device.tdma, heads_after.view_mut());
}

/// The heads of both users over 8,192 entries each, on top of the launches before.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_prompt_heads4(
    device: &mut Device,
    queries: &PromptQueries,
    key0: &WideEntries,
    value0: &WideEntries,
    key1: &WideEntries,
    value1: &WideEntries,
    mask0: &WideMask,
    mask1: &WideMask,
    largest0: &Totals,
    sum0: &Totals,
    heads0: &Gathered,
    largest1: &Totals,
    sum1: &Totals,
    heads1: &Gathered,
    largest_after0: &mut Totals,
    sum_after0: &mut Totals,
    heads_after0: &mut Gathered,
    largest_after1: &mut Totals,
    sum_after1: &mut Totals,
    heads_after1: &mut Gathered,
) {
    let scores = score_user(device, queries, 0, key0, mask0);
    finish_user(device, value0, scores, largest0, sum0, heads0, largest_after0, sum_after0, heads_after0);
    let scores = score_user(device, queries, 1, key1, mask1);
    finish_user(device, value1, scores, largest1, sum1, heads1, largest_after1, sum_after1, heads_after1);
}

/// Random queries, keys, values and masks: three launches over 24,576 entries, each on top of the one before, against one
/// softmax over all in f64. A row sees one entry in 16; row 0 none of the first launch, row 1 none but in the first, and
/// row 2 none at all.
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64)>> {
    use super::mistral5_gdp_block::{alloc, le, upload};
    use super::mistral5_index_scores::fp8_e4m3_f64;
    use super::mistral5_layer::{halves, other, read};
    use super::qwen4_arena::tensor;
    use rayon::prelude::*;
    const PARTS: usize = 3;
    const WIDE: usize = 8192;
    const ROWS: usize = 128;
    const HEADS: usize = 16;
    const WIDTH: usize = 256;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed >> 24
    };
    // FP8 below 2, either sign.
    let mut fp8 = |count: usize| -> Vec<u8> { (0..count).map(|_| (random() & 127) as u8).map(|b| (b & 64) << 1 | b & 63).collect() };
    let (keys, values) = (fp8(2 * PARTS * WIDE * WIDTH), fp8(2 * PARTS * WIDE * WIDTH));
    // [user, row, head, value]
    let queries: Vec<f32> = fp8(2 * ROWS * HEADS * WIDTH).into_iter().map(|b| (fp8_e4m3_f64(b) / 4.0) as f32).collect();
    let sees: Vec<bool> = fp8(2 * PARTS * WIDE * ROWS).into_iter().map(|b| b & 15 == 0).collect();
    let sees = |user: usize, row: usize, entry: usize| -> bool {
        let part = entry / WIDE;
        !(row == 0 && part == 0 || row == 1 && part > 0 || row == 2) && sees[((user * PARTS * WIDE) + entry) * ROWS + row]
    };
    // [cluster, head, eight values, user, row, value]
    let mut laid = vec![0u8; queries.len() * 2];
    for (i, q) in queries.iter().enumerate() {
        let (user, row, head, value) = (i / (ROWS * HEADS * WIDTH), i / (HEADS * WIDTH) % ROWS, i / WIDTH % HEADS, i % WIDTH);
        let at = ((((head * WIDTH / 8) + value / 8) * 2 + user) * ROWS + row) * 8 + value % 8;
        laid[at * 2..][..2].copy_from_slice(&((q.to_bits() >> 16) as u16).to_le_bytes());
    }
    let queries_on = upload(device, laid).await?;
    let q: PromptQueries = tensor(&queries_on)?;
    let (totals, heads) = (2 * ROWS * 8 * 4, ROWS * HEADS * WIDTH * 2);
    let mut turns: Vec<Vec<[HbmBuffer; 3]>> = Vec::new();
    for turn in 0..=PARTS {
        let mut both = Vec::new();
        for _ in 0..2 {
            both.push(if turn == 0 {
                [
                    upload(device, le(vec![-1e20; totals / 4])).await?,
                    upload(device, le(vec![1.0; totals / 4])).await?,
                    upload(device, vec![0; heads]).await?,
                ]
            } else {
                [alloc(device, totals)?, alloc(device, totals)?, alloc(device, heads)?]
            });
        }
        turns.push(both);
    }
    let mut us = 0.0;
    for part in 0..PARTS {
        let mut inputs = Vec::new();
        for user in 0..2 {
            let own = |all: &[u8]| all[(user * PARTS + part) * WIDE * WIDTH..][..WIDE * WIDTH].to_vec();
            // [slice, row, window, entry]
            let entry = |slice: usize, i: usize| part * WIDE + i / 8 * 2048 + slice * 8 + i % 8;
            let mask = (0..256).flat_map(|slice| (0..ROWS).flat_map(move |row| (0..32).map(move |i| (row, entry(slice, i)))));
            // As far below 0 as the masks of the chosen.
            let mask = mask.map(|(row, entry)| if sees(user, row, entry) { 0.0 } else { -1e24 - entry as f32 * 1e20 });
            inputs.push((upload(device, own(&keys)).await?, upload(device, own(&values)).await?, upload(device, le(mask)).await?));
        }
        let ((k0, v0, m0), (k1, v1, m1)) = (&inputs[0], &inputs[1]);
        let (k0, v0, m0): (WideEntries, WideEntries, WideMask) = (tensor(k0)?, tensor(v0)?, tensor(m0)?);
        let (k1, v1, m1): (WideEntries, WideEntries, WideMask) = (tensor(k1)?, tensor(v1)?, tensor(m1)?);
        let of = |turn: &[HbmBuffer; 3]| -> std::io::Result<(Totals, Totals, Gathered)> {
            Ok((tensor(&turn[0])?, tensor(&turn[1])?, tensor(&turn[2])?))
        };
        let ((bl0, bs0, bh0), (bl1, bs1, bh1)) = (of(&turns[part][0])?, of(&turns[part][1])?);
        let ((mut al0, mut as0, mut ah0), (mut al1, mut as1, mut ah1)) = (of(&turns[part + 1][0])?, of(&turns[part + 1][1])?);
        for _ in 0..2 {
            let args = (
                &mut *device, &q, &k0, &v0, &k1, &v1, &m0, &m1, &bl0, &bs0, &bh0, &bl1, &bs1, &bh1, &mut al0, &mut as0,
                &mut ah0, &mut al1, &mut as1, &mut ah1,
            );
            let started = std::time::Instant::now();
            launch(attn_prompt_heads4, args).await.map_err(other)?;
            us = started.elapsed().as_secs_f64() * 1e6;
        }
    }
    let mut report = Vec::new();
    let (keys, values): (Vec<f32>, Vec<f32>) = (
        keys.iter().map(|&b| fp8_e4m3_f64(b) as f32).collect(),
        values.iter().map(|&b| fp8_e4m3_f64(b) as f32).collect(),
    );
    for user in 0..2 {
        let got = halves(&read(device, &turns[PARTS][user][2]).await?);
        // Of every row the squares of the error and of what is right.
        let rows: Vec<(f64, f64)> = (0..ROWS)
            .into_par_iter()
            .map(|row| {
                let (mut off, mut all) = (0.0, 0.0);
                let seen: Vec<usize> = (0..PARTS * WIDE).filter(|&entry| sees(user, row, entry)).collect();
                for head in 0..HEADS {
                    let q = &queries[((user * ROWS + row) * HEADS + head) * WIDTH..][..WIDTH];
                    let of = |all: &[f32], entry: usize| all[(user * PARTS * WIDE + entry) * WIDTH..][..WIDTH].to_vec();
                    let score = |&entry: &usize| q.iter().zip(of(&keys, entry)).map(|(q, k)| f64::from(q * k)).sum::<f64>();
                    let scores: Vec<f64> = seen.iter().map(score).collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = scores.iter().map(|score| (score - top).exp()).sum();
                    let mut want = vec![0f64; WIDTH];
                    for (&entry, score) in seen.iter().zip(&scores) {
                        let share = (score - top).exp() / sum;
                        want.iter_mut().zip(of(&values, entry)).for_each(|(want, value)| *want += share * f64::from(value));
                    }
                    let got = &got[(row * HEADS + head) * WIDTH..][..WIDTH];
                    for (got, want) in got.iter().zip(want) {
                        off += (f64::from(got.to_f32()) - want).powi(2);
                        all += want * want;
                    }
                }
                (if f64::is_nan(off) { f64::INFINITY } else { off }, all)
            })
            .collect();
        let error = |row: usize| (rows[row].0 / rows[row].1).sqrt();
        let name = format!("wide attention, user {user}");
        report.push((format!("{name}: a row that sees nothing in the first launch, error over rms"), error(0)));
        report.push((format!("{name}: a row that sees only the first launch"), error(1)));
        report.push((format!("{name}: a row that sees nothing, squares that are not 0"), rows[2].0));
        report.push((format!("{name}: the worst of the others"), (3..ROWS).map(error).fold(0.0, f64::max)));
    }
    report.push(("wide attention us, last launch".into(), us));
    Ok(report)
}
