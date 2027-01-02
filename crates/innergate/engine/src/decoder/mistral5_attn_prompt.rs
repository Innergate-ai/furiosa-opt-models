//! NemoChonk (Mistral 5)'s attention over prompts (innergate, 2026-12-30): 128 tokens of two users in three launches,
//! rows and users as `mistral5_gdp_prompt` has them.
//!
//! [`attn_prompt_front`] makes the queries, and the keys and values into the cache; [`attn_prompt_heads`] lets every
//! token attend to its user's entries, 16 heads each; [`attn_prompt_back`] is the output's projection.
//!
//! All heads of all tokens see the same keys, 8 of the 2,048 a slice, which stay in the registers. The queries lie as the
//! front makes them, 8 values of a head a slice, and one broadcast streams them past every slice's keys straight into the
//! contraction; no slice keeps them. They are BF16 here and FP32 in the decode step.

use super::mistral5_attn_block::{Attention, Cache, ENTRY, HEADS, HIDDEN, KEY, Positions, QUERY, ROOM, Room, own_pages};
use super::mistral5_attn_ends::{BackW, CacheW, QueryW};
use super::mistral5_gdp_block::{Times, alloc, le, timed, upload};
use super::mistral5_gdp_prompt::{Blk, Half, In, PromptRows, Quad, Spread, Sub, Tok, Two, random_rows, spread};
use super::mistral5_index_front as index;
use super::mistral5_index_prompt_front::indexfront256;
use super::mistral5_attn_prompt_wide::{Totals, WideEntries, WideMask, attn_prompt_heads4};
use super::mistral5_collect::{self as collect, collect_entries};
use super::mistral5_index_prompt_mask::{self as chosen, index_mask_cut};
use super::mistral5_pages::{self as pages, PAGE};
use super::mistral5_prompt_choice::{ChoiceRoom, WIDE};
use super::mistral5_layer::{halves, other, read};
use super::qwen4_arena::tensor;
use super::qwen4_attn::{D, G, Kv, P8, Ps};
use super::qwen4_kvcommit::convert;
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

axes![Eight = 8, Heads = 4096, Which = 2, Copy = 16, Ring = 16, Dozen = 12];

type Chip = m![1];
type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Quad, Sub], E>;

/// Both users' queries over 16, as the slices make them.
pub type PromptQueries = HbmTensor<bf16, Chip, m![Kv, G, D / 8, Two, Blk, Tok, D % 8]>;
/// One user's entries of a pool that a launch adds.
pub type Added = HbmTensor<f8e4m3, Chip, m![Blk, Tok, D]>;
/// One user's room in a pool.
pub type Entries = HbmTensor<f8e4m3, Chip, m![Ps, P8, D]>;
/// 0 where a token sees an entry, a large negative number elsewhere.
pub type Mask = HbmTensor<f32, Chip, m![Ps, Blk, Tok, P8]>;
/// What one user's heads gathered.
pub type Gathered = HbmTensor<bf16, Chip, m![Blk, Tok, Kv, G, D]>;
/// Both users'.
pub type BothGathered = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Heads]>;
/// `PromptRows` by the outputs' names.
pub type RowsOut = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Copy, Ring, Dozen]>;

/// FP8 weights as BF16, once for all the passes that read them: through the table a pass takes twice as long.
fn widened_queries(device: &mut Device, weights: &Dm<f8e4m3, m![Eight, In]>) -> Dm<bf16, m![Eight, In]> {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 32], m![In % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// Eight tokens' queries, and their keys and values.
#[allow(clippy::too_many_arguments)]
fn front_block(
    device: &mut Device,
    weights: &Dm<bf16, m![Eight, In]>,
    few: &Dm<bf16, m![In]>,
    rows: &Spread,
    q: &mut Dm<bf16, m![Two, Blk, Tok, Eight]>,
    kv: &mut Dm<bf16, m![Two, Blk, Tok]>,
    prompt: usize,
    block: usize,
) {
    let rows = rows
        .view()
        .tile::<m![Two], 1, m![1 # 2, Blk, Tok, In / 1024, In % 16]>(prompt)
        .tile::<m![Blk], 1, m![1 # 2, 1 # 16, Tok, In / 1024, In % 16]>(block);
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Tok], m![In]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, Sub], m![Tok, In / 1024, In / 16 % 64]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 16], m![In % 16]>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Eight, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Eight]>()
        .contract_lane::<m![Eight], m![Tok]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Eight, Tok / 4], m![Tok % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625f32 / 64.0)
        .vector_widen_concat::<m![Eight], m![Tok]>()
        .vector_final()
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Eight / 4, Tok], m![Eight % 4 # 16]>()
        .commit_trim::<m![Eight % 4]>()
        .commit_view(
            q.view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok, Eight]>(prompt)
                .tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok, Eight]>(block),
        );
    device
        .main
        .begin(few.view())
        .fetch::<m![In / 16], m![In % 16]>()
        .collect::<m![In / 16], m![In % 16]>()
        .contract_outer::<m![In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![1]>()
        .contract_lane::<m![1], m![Tok]>(LaneMode::Interleaved)
        .cast::<bf16, m![Tok # 16]>()
        .commit_trim::<m![Tok]>()
        .commit_view(
            kv.view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok]>(prompt)
                .tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok]>(block),
        );
}

/// A token's key or value a slice.
type Token<T> = DmTensor<T, Chip, m![1 # 2], m![Two, Blk, Tok], m![D]>;

/// The front of the attention for 256 rows.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_prompt_front(
    device: &mut Device,
    query_weights: &QueryW,
    cache_weights: &CacheW,
    rows: &PromptRows,
    queries: &mut PromptQueries,
    key0: &mut Added,
    key1: &mut Added,
    value0: &mut Added,
    value1: &mut Added,
) {
    let rows = spread(device, rows);
    let weights: DmTensor<f8e4m3, Chip, m![Kv], m![G, D / 8], m![D % 8, In]> = query_weights.to_dm(&mut device.tdma);
    // SAFETY: the same bytes under the slices' own names.
    let weights: Dm<f8e4m3, m![Eight, In]> = unsafe { weights.reshape() };
    let few: DmTensor<bf16, Chip, m![Which], m![D], m![In]> = cache_weights.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let few: Dm<bf16, m![In]> = unsafe { few.reshape() };
    let weights = widened_queries(device, &weights);
    let mut q: Dm<bf16, m![Two, Blk, Tok, Eight]> = DmTensor::new();
    let mut kv: Dm<bf16, m![Two, Blk, Tok]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        front_block(device, &weights, &few, &rows, &mut q, &mut kv, 0, block);
    }
    #[unroll]
    for block in 0..16 {
        front_block(device, &weights, &few, &rows, &mut q, &mut kv, 1, block);
    }
    // SAFETY (both): back to the names of the outputs.
    let q: DmTensor<bf16, Chip, m![Kv], m![G, D / 8], m![Two, Blk, Tok, D % 8]> = unsafe { q.reshape() };
    let kv: DmTensor<bf16, Chip, m![Which], m![D], m![Two, Blk, Tok]> = unsafe { kv.reshape() };
    q.view().to_hbm_view(&mut device.tdma, queries.view_mut());
    // The transfer to a token a slice moves 8 bytes at least: every slice of eight gets the eight's values first.
    let kv: DmTensor<bf16, Chip, m![Which], m![D / 8, Eight], m![Two, Blk, Tok, D % 8]> = device
        .main
        .begin(kv.view())
        .fetch::<m![Two, Blk], m![Tok]>()
        .switch::<m![D / 8, Eight], m![Two, Blk, D % 8]>(SwitchConfig::Broadcast01 { slice1: 8, slice0: 1, time0: 1 })
        .collect::<m![Two, Blk, D % 8], m![Tok # 16]>()
        .transpose::<m![Two, Blk, D % 8 / 4, Tok], m![D % 4 # 16]>()
        .commit_trim::<m![D % 4]>()
        .commit();
    // SAFETY: the eight hold the same; the first is read.
    let kv: DmTensor<bf16, Chip, m![Which], m![D / 8, 1 # 8], m![Two, Blk, Tok, D % 8]> = unsafe { kv.reshape() };
    let mut keys: Token<bf16> = DmTensor::new();
    let mut values: Token<bf16> = DmTensor::new();
    kv.view().cluster_tile::<m![Which], 1, m![1 # 2]>(0).to_dm_view(&mut device.tdma, keys.view_mut());
    kv.view().cluster_tile::<m![Which], 1, m![1 # 2]>(1).to_dm_view(&mut device.tdma, values.view_mut());
    let keys: Token<f8e4m3> = convert(device, keys);
    let values: Token<f8e4m3> = convert(device, values);
    let of = |both: &Token<f8e4m3>, out: &mut Added, user: usize, device: &mut Device| {
        both.view()
            .slice_tile::<m![Two], 1, m![1 # 2, Blk, Tok]>(user)
            .to_hbm_view(&mut device.tdma, out.view_mut());
    };
    of(&keys, key0, 0, device);
    of(&keys, key1, 1, device);
    of(&values, value0, 0, device);
    of(&values, value1, 1, device);
}

pub(super) type HeadDm<T, E> = DmTensor<T, Chip, m![Kv], m![Ps], E>;
pub(super) type HeadVrf<E> = VrfTensor<f32, Chip, m![Kv], m![Ps], E>;

/// The largest score, or the sum, of every head of every token over all entries, in every slice.
fn over_entries(
    device: &mut Device,
    x: &HeadDm<f32, m![Blk, Tok, P8, G]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> HeadVrf<m![Blk, Tok, G]> {
    let total: DmTensor<f32, Chip, m![Kv], m![1 # 256], m![Blk, Tok, G]> = device
        .main
        .begin(x.view())
        .fetch::<m![Blk, Tok, P8], m![G]>()
        .collect::<m![Blk, Tok, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, P8, G / 4], m![G % 4]>()
        .vector_intra_slice_reduce::<P8, m![Blk, Tok, G / 4], m![G % 4]>(op)
        .vector_widen_concat::<m![Blk, Tok], m![G]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Blk, Tok]>(across)
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's totals.
    let total: HeadDm<f32, m![Blk, Tok, G]> = unsafe { total.reshape() };
    device.sub.begin(total.view()).fetch::<m![Blk, Tok], m![G]>().collect::<m![Blk, Tok], m![G]>().to_vrf()
}

pub(super) type HeadsOut = DmTensor<bf16, Chip, m![Kv], m![Blk, Tok, G / 4], m![G % 4, D]>;

/// One user's 128 tokens over all its entries, which hold their own already.
fn attend(
    device: &mut Device,
    queries: &PromptQueries,
    keys: &Entries,
    values: &Entries,
    mask: &Mask,
    user: usize,
) -> HeadsOut {
    let keys: HeadDm<f8e4m3, m![P8, D]> = keys.to_dm(&mut device.tdma);
    let q: DmTensor<bf16, Chip, m![Kv], m![G, D / 8], m![Blk, Tok, D % 8]> = queries
        .view()
        .tile::<m![Two], 1, m![Kv, G, D / 8, 1 # 2, Blk, Tok, D % 8]>(user)
        .to_dm(&mut device.tdma);
    let mask: HeadDm<f32, m![Blk, Tok, P8]> = mask.to_dm(&mut device.tdma);
    let keys: HeadDm<bf16, m![P8, D]> = Convert::<bf16>::default().forward(device, keys);
    let values: HeadDm<f8e4m3, m![P8, D]> = values.to_dm(&mut device.tdma);
    let keys: TrfTensor<bf16, Chip, m![Kv], m![Ps], m![P8], m![D / 8, D % 8 # 16]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![P8, D / 8], m![D % 8]>()
        .collect::<m![P8, D / 8], m![D % 8 # 16]>()
        .to_trf();
    let mask: HeadVrf<m![Blk, Tok, P8]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Blk, Tok], m![P8]>()
        .collect::<m![Blk, Tok], m![P8]>()
        .to_vrf();
    let scores: HeadDm<f32, m![Blk, Tok, P8, G]> = device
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
        .commit();
    drop(mask);
    let largest = over_entries(device, &scores, IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max);
    let shares: HeadDm<f32, m![Blk, Tok, P8, G]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Blk, Tok, P8], m![G]>()
        .collect::<m![Blk, Tok, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, P8, G / 4], m![G % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &largest)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk, Tok, P8], m![G]>()
        .vector_final()
        .commit_trim::<m![G]>()
        .commit();
    drop(largest);
    let sum = over_entries(device, &shares, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
    let shares: HeadDm<bf16, m![Blk, Tok, G, P8]> = device
        .main
        .begin(shares.view())
        .fetch::<m![Blk, Tok, P8], m![G]>()
        .collect::<m![Blk, Tok, P8], m![G]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Tok, P8, G / 4], m![G % 4]>()
        .vector_fp_div(&sum)
        .vector_widen_concat::<m![Blk, Tok, P8], m![G]>()
        .vector_final()
        .cast::<bf16, m![G # 16]>()
        .transpose::<m![Blk, Tok, P8 / 4, G], m![P8 % 4 # 16]>()
        .commit_trim::<m![P8 % 4]>()
        .commit();
    let values: HeadDm<bf16, m![P8, D]> = Convert::<bf16>::default().forward(device, values);
    let turned: HeadDm<bf16, m![D, P8]> = device
        .main
        .begin(values.view())
        .fetch::<m![D / 8, P8], m![D % 8]>()
        .collect::<m![D / 8, P8], m![D % 8 # 16]>()
        .transpose::<m![D / 8, P8 / 4, D % 8], m![P8 % 4 # 16]>()
        .commit_trim::<m![P8 % 4]>()
        .commit();
    let values: TrfTensor<bf16, Chip, m![Kv], m![Ps], m![D % 8], m![D / 8, P8 # 16]> = device
        .sub
        .begin(turned.view())
        .fetch::<m![D % 8, D / 8], m![P8]>()
        .collect::<m![D % 8, D / 8], m![P8 # 16]>()
        .to_trf();
    device
        .main
        .begin(shares.view())
        .fetch::<m![Blk, Tok, G, D / 8, 1], m![P8]>()
        .collect::<m![Blk, Tok, G, D / 8, 1], m![P8 # 16]>()
        .contract_outer::<m![Blk, Tok, G, D / 8, 1, 1], m![1, P8 # 16], _, _, _>(&values)
        .contract_packet::<m![1]>()
        .contract_time::<m![Blk, Tok, G, D / 8, 1]>()
        .contract_lane::<m![Blk, Tok, G, D / 8, 1], m![D % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Blk, Tok, G / 4], m![G % 4, D / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// The heads of both users.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_prompt_heads(
    device: &mut Device,
    queries: &PromptQueries,
    key0: &Entries,
    value0: &Entries,
    key1: &Entries,
    value1: &Entries,
    mask0: &Mask,
    mask1: &Mask,
    out0: &mut Gathered,
    out1: &mut Gathered,
) {
    let gathered0 = attend(device, queries, key0, value0, mask0, 0);
    let gathered1 = attend(device, queries, key1, value1, mask1, 1);
    gathered0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    gathered1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
}

/// Twelve neighbouring outputs a slice, a user a cluster.
type Back<E, T = bf16> = DmTensor<T, Chip, m![Two], m![Copy, Ring], E>;
type BackRows = DmTensor<bf16, Chip, m![Two], m![Copy, Heads / 16 % 16], m![Blk, Tok, Heads / 256, Heads % 16]>;

/// FP8 weights as BF16, once for all the passes that read them: through the table a pass takes twice as long.
fn widened_back(device: &mut Device, weights: &Back<m![Dozen, Heads], f8e4m3>) -> Back<m![Dozen, Heads]> {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Heads / 32], m![Heads % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Dozen, Heads / 16], m![Heads % 16]>()
        .commit_trim::<m![Heads % 16]>()
        .commit()
}

fn back_block(
    device: &mut Device,
    weights: &Back<m![Dozen, Heads]>,
    rows: &BackRows,
    out: &mut Back<m![Blk, Tok, Dozen]>,
    block: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![Two], m![Copy, Ring], m![Tok], m![Heads]> = device
        .sub
        .begin(rows.view().tile::<m![Blk], 1, m![1 # 16, Tok, Heads / 256, Heads % 16]>(block))
        .fetch::<m![Tok, Heads / 256], m![Heads % 16]>()
        .switch::<m![Copy, Ring], m![Tok, Heads / 256, Heads / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, Heads / 16], m![Heads % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Heads / 16], m![Heads % 16]>()
        .collect::<m![Dozen, Heads / 16], m![Heads % 16]>()
        .contract_outer::<m![Dozen, Heads / 32], m![Heads % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Dozen]>()
        .contract_lane::<m![Dozen], m![Tok]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dozen, Tok / 4], m![Tok % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32 / 64.0)
        .vector_widen_concat::<m![Dozen], m![Tok]>()
        .vector_final()
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Dozen / 4, Tok], m![Dozen % 4 # 16]>()
        .commit_trim::<m![Dozen % 4]>()
        .commit_view(out.view_mut().tile::<m![Blk], 1, m![1 #{!} 16, Tok, Dozen]>(block));
}

/// The back of the attention for 256 rows.
#[device(chip = 1)]
pub fn attn_prompt_back(device: &mut Device, gathered: &BothGathered, weights: &BackW, out: &mut RowsOut) {
    // SAFETY: 3,072 outputs are 16 x 16 x 12 in order.
    let weights = unsafe { weights.view().reshape::<Chip, m![Copy, Ring, Dozen, Heads]>() };
    let weights: Back<m![Dozen, Heads], f8e4m3> = weights.to_dm(&mut device.tdma);
    let once: DmTensor<bf16, Chip, m![Two], m![Blk, Heads / 16 % 16], m![Tok, Heads / 256, Heads % 16]> =
        gathered.to_dm(&mut device.tdma);
    let rows: BackRows = device
        .main
        .begin(once.view())
        .fetch::<m![Tok, Heads / 256], m![Heads % 16]>()
        .switch::<m![Copy, Heads / 16 % 16], m![Tok, Heads / 256, Blk]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Tok, Heads / 256, Blk], m![Heads % 16]>()
        .commit_trim::<m![Heads % 16]>()
        .commit();
    let weights = widened_back(device, &weights);
    let mut y: Back<m![Blk, Tok, Dozen]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        back_block(device, &weights, &rows, &mut y, block);
    }
    let mut whole: DmTensor<bf16, Chip, m![Two], m![Blk, Tok, 1 # 2], m![Copy, Ring, Dozen]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The rows of a launch, and a user's.
const ROWS: usize = 256;
const TOKENS: usize = ROWS / 2;
const SEEN: usize = ROOM / ENTRY;

/// What goes from kernel to kernel, and the masks; every block of a chip uses the same.
pub(super) struct PromptRoom {
    queries: HbmBuffer,
    gathered: HbmBuffer,
    /// Of the first 128 tokens of a room, the next, and so on.
    masks: Vec<HbmBuffer>,
    /// What the indexer's front hands on: the queries, and the heads' weights.
    index: (HbmBuffer, HbmBuffer),
    /// For texts longer than [`SEEN`] tokens.
    pub(super) long: LongRoom,
}

/// What the attention over chosen entries hands from kernel to kernel.
pub(super) struct LongRoom {
    pub(super) choice: ChoiceRoom,
    /// The keys and values of a window's entries, both users'.
    entries: [HbmBuffer; 2],
    masks: [HbmBuffer; 2],
    /// The softmax so far, each twice for the turns: the largest score, the sum, the heads; `[user]`.
    carried: [[HbmBuffer; 3]; 2],
    /// The same before the first window: an entry of value 0 that no real score is below, so that filling, which sees
    /// nothing, gets 0.
    none: [HbmBuffer; 3],
}

/// The bytes of a user's largest scores, or sums.
const CARRY: usize = 2 * TOKENS * 8 * 4;

impl PromptRoom {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let mut masks = Vec::new();
        for first in (0..SEEN).step_by(TOKENS) {
            masks.push(upload(device, mask(first)).await?);
        }
        let size = ROWS * HEADS * 2;
        let index = (alloc(device, ROWS * QUERY * 2)?, alloc(device, ROWS * 32 * 4)?);
        let mut carried = Vec::new();
        for _ in 0..2 {
            carried.push([alloc(device, 2 * CARRY)?, alloc(device, 2 * CARRY)?, alloc(device, size)?]);
        }
        let long = LongRoom {
            choice: ChoiceRoom::new(device).await?,
            entries: [alloc(device, 2 * WIDE * ENTRY)?, alloc(device, 2 * WIDE * ENTRY)?],
            masks: [alloc(device, TOKENS * WIDE * 4)?, alloc(device, TOKENS * WIDE * 4)?],
            carried: carried.try_into().map_err(|_| io::Error::other("two turns"))?,
            none: [
                upload(device, le(vec![-1e20; 2 * CARRY / 4])).await?,
                upload(device, le(vec![1.0; 2 * CARRY / 4])).await?,
                upload(device, vec![0; size]).await?,
            ],
        };
        Ok(Self { queries: alloc(device, size)?, gathered: alloc(device, size)?, masks, index, long })
    }

    /// Both users' masks for their entries from `firsts[user]` on, a multiple of 128; none past [`SEEN`], where the rows
    /// choose what they see.
    pub(super) fn masks(&self, firsts: [usize; 2]) -> io::Result<Option<[HbmBuffer; 2]>> {
        if firsts.iter().all(|&first| first % TOKENS == 0 && first >= SEEN) {
            return Ok(None);
        }
        let mut both = Vec::new();
        for first in firsts {
            let held = (first % TOKENS == 0).then(|| self.masks.get(first / TOKENS)).flatten();
            let held = held.ok_or_else(|| io::Error::other(format!("128 tokens from {first} on do not fit the attention")))?;
            both.push(held.alias(..).map_err(other)?);
        }
        both.try_into().map(Some).map_err(|_| io::Error::other("two masks"))
    }
}

/// `[slice, token, entry of the slice]`: 128 tokens from entry `first` on see what came before them, so nobody sees the
/// filling behind a prompt.
fn mask(first: usize) -> Vec<u8> {
    let sees = |at: usize, entry: usize| entry <= at;
    let sees = (0..SEEN / 8)
        .flat_map(|slice| (0..TOKENS).flat_map(move |token| (0..8).map(move |entry| sees(first + token, slice * 8 + entry))));
    le(sees.map(|sees| if sees { 0f32 } else { -1e30 }))
}

impl Attention {
    /// 128 tokens of the users who hold the pages `held`, from their `firsts[user]`th on, multiples of 128: `rows`
    /// `[user, token, value]` to `out`, their keys and values cached; `masks` are the room's for these
    /// tokens, of which those from entry `stops[user]` on are filling. Both may be the same user, the second place
    /// having its tokens after the first's: the entries of all are cached before any looks.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read(
        &self,
        device: &mut Device,
        room: &mut PromptRoom,
        cache: &Cache,
        held: [&[u32]; 2],
        firsts: [usize; 2],
        (masks, stops): (&Option<[HbmBuffer; 2]>, [usize; 2]),
        rows: &HbmBuffer,
        out: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let added = |pool: &HbmBuffer, at: usize| -> io::Result<Added> {
            let from = pages::entry(held[at], firsts[at]) * ENTRY;
            tensor(&pool.alias(from..from + TOKENS * ENTRY).map_err(other)?)
        };
        let (wq, wkv, a): (QueryW, CacheW, PromptRows) = (tensor(&self.query)?, tensor(&self.cache)?, tensor(rows)?);
        let mut q: PromptQueries = tensor(&room.queries)?;
        let (mut k0, mut k1) = (added(&cache.keys, 0)?, added(&cache.keys, 1)?);
        let (mut v0, mut v1) = (added(&cache.values, 0)?, added(&cache.values, 1)?);
        let args = (&mut *device, &wq, &wkv, &a, &mut q, &mut k0, &mut k1, &mut v0, &mut v1);
        timed!(times, "attention front", attn_prompt_front, args);

        if let Some(indexer) = &self.indexer {
            let (queries, weights) = &room.index;
            let (p, a): (index::Proj, PromptRows) = (tensor(&indexer.weights)?, tensor(rows)?);
            let [c0, c1] = &indexer.query_norm;
            let [kw, kb] = &indexer.key_norm;
            let (c0, c1): (index::Coef, index::Coef) = (tensor(c0)?, tensor(c1)?);
            let (kw, kb): (index::KeyCoef, index::KeyCoef) = (tensor(kw)?, tensor(kb)?);
            let added = |at: usize| {
                let from = pages::entry(held[at], firsts[at]) * KEY;
                cache.index.alias(from..from + TOKENS * KEY).map_err(other)
            };
            let (mut q, mut w) = (tensor(queries)?, tensor(weights)?);
            let (mut k0, mut k1) = (tensor(&added(0)?)?, tensor(&added(1)?)?);
            let args = (&mut *device, &p, &a, &c0, &c1, &kw, &kb, &mut q, &mut w, &mut k0, &mut k1);
            timed!(times, "indexer front", indexfront256, args);
        }

        let Some(masks) = masks else {
            let Some(_) = &self.indexer else {
                return Err(io::Error::other("a long text without an indexer"));
            };
            let gathered = self.read_chosen(device, room, cache, held, firsts, stops, times).await?;
            let (o, wo): (BothGathered, BackW) = (tensor(&room.long.carried[gathered][2])?, tensor(&self.back)?);
            let mut y: RowsOut = tensor(out)?;
            timed!(times, "attention back", attn_prompt_back, (&mut *device, &o, &wo, &mut y));
            return Ok(());
        };
        let gathered = |at: usize| -> io::Result<Gathered> {
            let size = TOKENS * HEADS * 2;
            tensor(&room.gathered.alias(at * size..(at + 1) * size).map_err(other)?)
        };
        let q: PromptQueries = tensor(&room.queries)?;
        let (mut o0, mut o1) = (gathered(0)?, gathered(1)?);
        let (m0, m1): (Mask, Mask) = (tensor(&masks[0])?, tensor(&masks[1])?);
        let entries = |pool: &HbmBuffer, at: usize| -> io::Result<Entries> {
            let from = held[at][0] as usize * PAGE * ENTRY;
            tensor(&pool.alias(from..from + ROOM).map_err(other)?)
        };
        let ((k0, v0), (k1, v1)) = (
            (entries(&cache.keys, 0)?, entries(&cache.values, 0)?),
            (entries(&cache.keys, 1)?, entries(&cache.values, 1)?),
        );
        let args = (&mut *device, &q, &k0, &v0, &k1, &v1, &m0, &m1, &mut o0, &mut o1);
        timed!(times, "attention heads", attn_prompt_heads, args);

        let (o, wo): (BothGathered, BackW) = (tensor(&room.gathered)?, tensor(&self.back)?);
        let mut y: RowsOut = tensor(out)?;
        timed!(times, "attention back", attn_prompt_back, (&mut *device, &o, &wo, &mut y));
        Ok(())
    }

    /// The heads over what each row chooses from its whole text, one softmax over all windows; says which turn of
    /// `carried` has them.
    #[allow(clippy::too_many_arguments)]
    async fn read_chosen(
        &self,
        device: &mut Device,
        room: &mut PromptRoom,
        cache: &Cache,
        held: [&[u32]; 2],
        firsts: [usize; 2],
        stops: [usize; 2],
        times: &mut Times,
    ) -> io::Result<usize> {
        let PromptRoom { queries, index, long, .. } = room;
        let LongRoom { choice, entries: [keys, values], masks, carried, none } = long;
        let chosen_by = choice.choose(device, &cache.index, held, firsts, stops, (&index.0, &index.1), times).await?;
        let (index_keys, choice) = (&choice.keys, chosen_by);
        let (iq, iw): (chosen::Queries, chosen::Weights) = (tensor(&index.0)?, tensor(&index.1)?);
        let (last, cut): (chosen::Last, chosen::Cut) = (tensor(&choice.last)?, tensor(&choice.cut)?);
        let half = |of: &HbmBuffer, size: usize, user: usize| {
            of.alias(user * size..(user + 1) * size).map_err(other)
        };
        let q: PromptQueries = tensor(queries)?;
        for (at, window) in choice.windows.iter().enumerate() {
            let (from, places): (collect::Tables, chosen::Places) = (tensor(&window.entries)?, tensor(&window.places)?);
            let mut all: collect::Entries = tensor(keys)?;
            timed!(times, "collect the keys", collect_entries, (&mut *device, &cache.keys, &from, &mut all));
            let mut all: collect::Entries = tensor(values)?;
            timed!(times, "collect the values", collect_entries, (&mut *device, &cache.values, &from, &mut all));

            let index_keys = index_keys.alias(at * 2 * WIDE * KEY..(at + 1) * 2 * WIDE * KEY).map_err(other)?;
            let (k0, k1): (chosen::Keys, chosen::Keys) = (tensor(&half(&index_keys, WIDE * KEY, 0)?)?, tensor(&half(&index_keys, WIDE * KEY, 1)?)?);
            let (mut m0, mut m1): (chosen::Mask, chosen::Mask) = (tensor(&masks[0])?, tensor(&masks[1])?);
            let args = (&mut *device, &k0, &k1, &iq, &iw, &last, &places, &cut, &mut m0, &mut m1);
            timed!(times, "masks of the chosen", index_mask_cut, args);

            let (k0, k1): (WideEntries, WideEntries) = (tensor(&half(keys, WIDE * ENTRY, 0)?)?, tensor(&half(keys, WIDE * ENTRY, 1)?)?);
            let (v0, v1): (WideEntries, WideEntries) = (tensor(&half(values, WIDE * ENTRY, 0)?)?, tensor(&half(values, WIDE * ENTRY, 1)?)?);
            let (m0, m1): (WideMask, WideMask) = (tensor(&masks[0])?, tensor(&masks[1])?);
            let before = if at == 0 { &*none } else { &carried[(at + 1) % 2] };
            let after = &carried[at % 2];
            let of = |turn: &[HbmBuffer; 3], user: usize| -> io::Result<(Totals, Totals, Gathered)> {
                let (largest, sum) = (half(&turn[0], CARRY, user)?, half(&turn[1], CARRY, user)?);
                Ok((tensor(&largest)?, tensor(&sum)?, tensor(&half(&turn[2], TOKENS * HEADS * 2, user)?)?))
            };
            let ((bm0, bs0, bo0), (bm1, bs1, bo1)) = (of(before, 0)?, of(before, 1)?);
            let ((mut am0, mut as0, mut ao0), (mut am1, mut as1, mut ao1)) = (of(after, 0)?, of(after, 1)?);
            let args = (
                &mut *device, &q, &k0, &v0, &k1, &v1, &m0, &m1, &bm0, &bs0, &bo0, &bm1, &bs1, &bo1, &mut am0, &mut as0,
                &mut ao0, &mut am1, &mut as1, &mut ao1,
            );
            timed!(times, "heads over a window", attn_prompt_heads4, args);
        }
        Ok((choice.windows.len() - 1) % 2)
    }
}

/// Two prompts of 256 random rows over real weights (NEMO_ATTN) as users 6 and 7, in two rounds of 128 tokens, against
/// the decode step's kernels taking 16 tokens at a time: the rows out and the cache.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const PAIR: usize = 3;
    const ROUNDS: usize = 2;
    let attention = Attention::load(device, &super::mistral5_attn_block::bytes, None).await?;
    let (mut step_room, room) = (Room::new(device, 16).await?, PromptRoom::new(device).await?);
    let mut room = room;
    let (mut slow, fast) = (Cache::empty(device, 16).await?, Cache::empty(device, 16).await?);
    let held = own_pages();
    let run = HIDDEN * 2;
    let all = random_rows(ROUNDS * ROWS);
    let out = alloc(device, ROWS * run)?;
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let mut spans: Vec<Vec<f64>> = vec![Vec::new(); 4];
    for round in 0..ROUNDS {
        let rows = upload(device, all[round * ROWS * run..][..ROWS * run].to_vec()).await?;
        for at in 0..ROWS / 16 {
            let (user, token) = (2 * PAIR + at / 8, round * TOKENS + at % 8 * 16);
            let positions = Positions::prompt(device, &held[user], token).await?;
            let part = |of: &HbmBuffer| of.alias(at * 16 * run..(at + 1) * 16 * run).map_err(other);
            let (rows, out) = (part(&rows)?, part(&out)?);
            attention.run(device, &mut step_room, &mut slow, &positions, &rows, &out, &mut Times::new()).await?;
        }
        want.extend(halves(&read(device, &out).await?));
        let masks = room.masks([round * TOKENS; 2])?;
        for time in 0..5 {
            let mut times = Times::new();
            attention.read(device, &mut room, &fast, [&held[2 * PAIR], &held[2 * PAIR + 1]], [round * TOKENS; 2], (&masks, [0; 2]), &rows, &out, &mut times).await?;
            if time > 0 {
                spans.iter_mut().zip(&times.spans).for_each(|(all, (_, us))| all.push(*us));
                spans[3].push(times.spans.iter().map(|(_, us)| us).sum());
            }
        }
        got.extend(halves(&read(device, &out).await?));
    }

    let mut report = Vec::new();
    let error = |got: &[bf16], want: &[bf16]| -> f64 {
        let (mut off, mut all) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
            (off, all) = (off + (g - w) * (g - w), all + w * w);
        }
        let error = (off / all).sqrt();
        if error.is_nan() { f64::INFINITY } else { error }
    };
    for part in 0..ROUNDS * 2 {
        let of = |all: &[bf16]| all[part * TOKENS * HIDDEN..][..TOKENS * HIDDEN].to_vec();
        let (got, want) = (of(&got), of(&want));
        let worst = got.chunks_exact(HIDDEN).zip(want.chunks_exact(HIDDEN)).map(|(g, w)| error(g, w)).fold(0f64, f64::max);
        let name = format!("prompt attention, round {}, user {}", part / 2, part % 2);
        report.push((format!("{name}: rms error over rms"), error(&got, &want)));
        report.push((format!("{name}: the worst token's"), worst));
        report.push((format!("{name}: control, the next token's rows (must be large)"), error(&got[HIDDEN..], &want)));
    }
    for (name, slow, fast) in [("keys", &slow.keys, &fast.keys), ("values", &slow.values, &fast.values)] {
        let (slow, fast) = (read(device, slow).await?, read(device, fast).await?);
        report.push((format!("prompt attention, {name}: bytes of the cache that differ"), slow.iter().zip(&fast).filter(|(a, b)| a != b).count() as f64));
        report.push((format!("prompt attention, {name}: bytes that are not 0"), fast.iter().filter(|&&b| b != 0).count() as f64));
    }
    for (name, mut us) in ["front", "heads", "back", "together"].into_iter().zip(spans) {
        us.sort_by(f64::total_cmp);
        report.push((format!("prompt attention {name} us, 2 x 128 tokens"), us[us.len() / 2]));
    }
    Ok(report)
}
