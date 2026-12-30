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
//!
//! The `#[unroll]` loops live in the device kernel (they need a device body); the per-window score
//! pass and the rest of a user are plain helpers, as `front_block` and `attend` are.

use super::mistral5_attn_prompt::{Gathered, HeadDm, HeadVrf, HeadsOut, PromptQueries};
use super::mistral5_gdp_prompt::{Blk, Tok, Two};
use super::qwen4_attn::{D, G, Kv, P8, Ps};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;

axes![Win = 4, Entries = 32];
const _: () = assert!(Entries::SIZE == Win::SIZE * P8::SIZE);

type Chip = m![1];

/// One user's room of 8,192 entries: four windows of 2,048, in order.
pub type WideEntries = HbmTensor<f8e4m3, Chip, m![Win, Ps, P8, D]>;
/// 0 where a token sees an entry, a large negative number elsewhere.
pub type WideMask = HbmTensor<f32, Chip, m![Ps, Blk, Tok, Win, P8]>;

/// The largest score, or the sum, of every head of every token over all 8,192 entries, in every
/// slice: [`super::mistral5_attn_prompt`]`'s over_entries` generalised over `Win` AND `P8`.
fn over_entries4(
    device: &mut Device,
    x: &HeadDm<f32, m![Blk, Tok, Win, P8, G]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> HeadVrf<m![Blk, Tok, G]> {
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
    let total: HeadDm<f32, m![Blk, Tok, G]> = unsafe { total.reshape() };
    device.sub.begin(total.view()).fetch::<m![Blk, Tok], m![G]>().collect::<m![Blk, Tok], m![G]>().to_vrf()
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

/// One window's score pass: the window's keys and mask, committed into the window's `scores`.
fn score_window(
    device: &mut Device,
    q: &DmTensor<bf16, Chip, m![Kv], m![G, D / 8], m![Blk, Tok, D % 8]>,
    keys: &WideEntries,
    mask: &WideMask,
    scores: &mut HeadDm<f32, m![Blk, Tok, Win, P8, G]>,
    window: usize,
) {
    // The window's keys: a slice's run of `Win` is unbroken in the HBM, so the tile reads once.
    let keys: HeadDm<f8e4m3, m![P8, D]> = keys
        .view()
        .tile::<m![Win], 1, m![1 # 4, Ps, P8, D]>(window)
        .to_dm(&mut device.tdma);
    let keys: HeadDm<bf16, m![P8, D]> = Convert::<bf16>::default().forward(device, keys);
    let keys: TrfTensor<bf16, Chip, m![Kv], m![Ps], m![P8], m![D / 8, D % 8 # 16]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![P8, D / 8], m![D % 8]>()
        .collect::<m![P8, D / 8], m![D % 8 # 16]>()
        .to_trf();
    // The window's mask, 4 KB in the VRF.
    let mask: HeadDm<f32, m![Blk, Tok, P8]> = mask
        .view()
        .tile::<m![Win], 1, m![Ps, Blk, Tok, 1 # 4, P8]>(window)
        .to_dm(&mut device.tdma);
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

/// A user's scores over the softmax and the value contraction: the gathered heads.
fn finish_user(device: &mut Device, values: &WideEntries, scores: HeadDm<f32, m![Blk, Tok, Win, P8, G]>) -> HeadsOut {
    let largest = over_entries4(device, &scores, IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max);
    let shares: HeadDm<f32, m![Blk, Tok, Win, P8, G]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Blk, Tok, Win, P8], m![G]>()
        .collect::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Win, P8, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &largest)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(largest);
    drop(scores);
    let sum = over_entries4(device, &shares, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
    let shares: HeadDm<bf16, m![Blk, Tok, G, Win, P8]> = device
        .main
        .begin(shares.view())
        .fetch::<m![Blk, Tok, Win, P8], m![G]>()
        .collect::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, Win, P8, G / 4], m![G % 4]>()
        .vector_fp_div(&sum)
        .vector_widen_concat::<m![Blk, Tok, Win, P8], m![G]>()
        .vector_final()
        .cast::<bf16, m![G # 16]>()
        .transpose::<m![Blk, Tok, Win, P8 / 4, G], m![P8 % 4 # 16]>()
        .commit_trim::<m![P8 % 4]>()
        .commit();
    drop(sum);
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
    device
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
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// The heads of both users over their 8,192 entries each.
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
    out0: &mut Gathered,
    out1: &mut Gathered,
) {
    let q0 = load_q(device, queries, 0);
    let mut scores0: HeadDm<f32, m![Blk, Tok, Win, P8, G]> = DmTensor::new();
    #[unroll]
    for window in 0..Win::SIZE {
        score_window(device, &q0, key0, mask0, &mut scores0, window);
    }
    let gathered0 = finish_user(device, value0, scores0);
    gathered0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    let q1 = load_q(device, queries, 1);
    let mut scores1: HeadDm<f32, m![Blk, Tok, Win, P8, G]> = DmTensor::new();
    #[unroll]
    for window in 0..Win::SIZE {
        score_window(device, &q1, key1, mask1, &mut scores1, window);
    }
    let gathered1 = finish_user(device, value1, scores1);
    gathered1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
}