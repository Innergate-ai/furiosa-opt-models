//! NemoChonk (Mistral 5)'s cached decode attention, four users with their loads woven into the
//! passes and ONE softmax for all four: [`super::mistral5_attend::attend_mqa4_blocks`]'s faster
//! sibling, with exactly the same parameters and the same result bit for bit.
//!
//! A load (`to_dm`, a gather) runs beside only the ONE pass queued just before it, and every pass
//! queued after a load waits until that load is done, so the order of the calls is the whole point.
//! [`super::mistral5_attend::attend_mqa4_blocks`] queues each user's four loads and then its
//! passes, so only its last pass overlaps the next user's loads. This kernel instead:
//!
//! - loads user 0's query pieces, bias and keys (NOT the values);
//! - for each user in turn, spreads its query, converts its keys, runs `bias_vrf`, `query4` and
//!   `scores4` for the first four heads, then queues the NEXT user's pieces, bias and keys (for the
//!   last user, user 0's values instead), then `query4` and `scores4` for the last four heads. Each
//!   load therefore runs beside the `scores4` queued before it;
//! - runs the softmax over all four users in shared passes -- `total8` (Max), `exponent8`,
//!   `total8` (Add) and `weights8` -- with the `Users` axis in front of `G` in every fetch,
//!   collect, reduce and commit, so each is ONE pass for four users and not four. The weights stay
//!   in DM; loading all four users' weights into the VRF at once would fill it;
//! - for each user, converts its values, loads that user's weights from DM into the VRF (the `.sub`
//!   pass at the end of `weights8`, from a view tiled by `Users`), runs `weighted8`, and right
//!   after it queues the next user's values;
//! - stores the four outputs.
//!
//! The arithmetic is [`super::qwen4_kvattn_decode::e2::attend_groups`]'s, pass for pass, over the
//! same `e2` layouts, so every value equals [`super::mistral5_attend::attend_mqa4_blocks`]'s. The
//! four users are written out (a loop over differently typed tiles does not compile in device
//! code); the scores of all four live in ONE tensor `s` with the `Users` axis in front, each user's
//! part written through a view of it tiled by `Users` and then by the query halves.

use super::mistral5_attend::{spread_pass, Pieces, Table2Kv};
use super::qwen4_attn::{AttendedRows, D, G, Kv, Ps, Query};
use super::qwen4_kvattn_decode::e2::{bias_vrf, weighted8, Keys, Values};
use super::qwen4_kvattn_decode::{query4, B4, Bias2, P8};
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_models::Op;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Users = 4];

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![Ps];
type One = m![1 # 8];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type Reduced<E> = DmTensor<f32, Chip, Cl, m![1 # 256], E>;
/// The query's groups split into two halves of four, as [`super::qwen4_kvattn_decode::query4`] tiles them.
type Halves = m![G / 4];
/// The blocks kernel's gather payload: four positions in a row of the one KV head, 1,024 bytes, no
/// `Kv` axis.
type MqaPayload = m![B4, D];

/// One user's query pieces, bias and keys, without the values: [`super::mistral5_attend::query_pieces`]'s
/// load and the bias, then the key gather. The values are gathered separately, later, so they run
/// beside a `weighted8` instead of holding the DM.
fn load_query_keys(
    device: &mut Device,
    key_pool: &HbmBuffer,
    table: &Table2Kv,
    query: &Query,
    bias: &Bias2,
) -> (Pieces, Dm<m![P8]>, Keys<f8e4m3>) {
    let pieces: Pieces = query.to_dm(&mut device.tdma);
    let bias = bias.to_dm(&mut device.tdma);
    let keys: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, MqaPayload>::gather_buffer(key_pool)
        .by_byte_offsets(table)
        .to_dm(&mut device.tdma);
    (pieces, bias, keys)
}

/// One user's value gather, on its own so it can be queued beside a `weighted8`.
fn load_values(device: &mut Device, value_pool: &HbmBuffer, table: &Table2Kv) -> Values<f8e4m3> {
    HbmTensorView::<f8e4m3, Chip, MqaPayload>::gather_buffer(value_pool)
        .by_byte_offsets(table)
        .to_dm(&mut device.tdma)
}

/// [`super::qwen4_kvattn_decode::e2::attend_groups`]'s key conversion: the gathered FP8 keys to
/// BF16, relabelled to the `e2` `m![P8, D]` layout.
fn convert_keys(device: &mut Device, keys: Keys<f8e4m3>) -> DmTensor<bf16, Chip, Cl, Sl, m![P8, D]> {
    let gathered = Convert::<bf16>::default().forward(device, keys);
    // SAFETY: the gathered blocks define every one of the slice's positions.
    unsafe { gathered.reshape() }
}

/// [`super::qwen4_kvattn_decode::e2::attend_groups`]'s value conversion: the gathered FP8 values to
/// BF16, relabelled to the `e2` `m![D / 32, P8, D % 32]` layout.
fn convert_values(
    device: &mut Device,
    values: Values<f8e4m3>,
) -> DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P8, D % 32]> {
    let gathered = Convert::<bf16>::default().forward(device, values);
    // SAFETY: the panel and position labels retain the gather's physical element mapping.
    unsafe { gathered.reshape() }
}

/// [`super::qwen4_kvattn_decode::e2::scores4`]'s arithmetic, writing user `u`'s half `h` of the
/// scores into the one tensor `s` of all four users: the view of `s` tiled by `Users` at `u`, then
/// by the query halves at `h`. The cells outside the tile are down padding, so the commit writes
/// only this user's, this half's scores.
#[allow(clippy::too_many_arguments)]
fn scores4_users(
    device: &mut Device,
    k: &DmTensor<bf16, Chip, Cl, Sl, m![P8, D]>,
    q: &Vrf<m![G % 4, D]>,
    bias: &Vrf<m![P8 / 4, P8 % 4 # 8]>,
    out: &mut Dm<m![Users, G, P8, 1 # 8]>,
    u: usize,
    h: usize,
) {
    device
        .main
        .begin(k.view())
        .fetch::<m![G % 4, P8, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G % 4, P8, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G % 4, P8, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_intra_slice_reduce::<D, m![G % 4, P8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit_view(
            out.view_mut()
                .tile::<m![Users], 1, m![1 #{!} 4, G, P8, 1 # 8]>(u)
                .tile::<Halves, 1, m![1 #{!} 4, 1 #{!} 2, G % 4, P8, 1 # 8]>(h),
        );
}

/// [`super::qwen4_kvattn_decode::e2::total8`] over all four users at once: the `Users` axis in
/// front of `G` in the fetch, the collect, the intra- and inter-slice reduces and the commit, so
/// one pass reduces every user's scores over the positions and the slices.
fn total8_users(
    device: &mut Device,
    x: &Dm<m![Users, G, P8, 1 # 8]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> Vrf<m![Users, G, 1 # 8]> {
    let reduced: Reduced<m![Users, G, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Users, G, P8], One>()
        .collect::<m![Users, G, P8], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P8, m![Users, G], m![1 # 4]>(op)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Users, G]>(across)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's totals.
    let reduced: Dm<m![Users, G, 1 # 8]> = unsafe { reduced.reshape() };
    device
        .sub
        .begin(reduced.view())
        .fetch::<m![Users, G], One>()
        .collect::<m![Users, G], One>()
        .to_vrf()
}

/// [`super::qwen4_kvattn_decode::e2::exponent8`] over all four users at once: `exp(x - m)` with the
/// `Users` axis in front of `G`, one pass for the four users' scores.
fn exponent8_users(
    device: &mut Device,
    x: &Dm<m![Users, G, P8, 1 # 8]>,
    m: &Vrf<m![Users, G, 1 # 8]>,
) -> Dm<m![Users, G, P8, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Users, G, P8], One>()
        .collect::<m![Users, G, P8], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, m)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// [`super::qwen4_kvattn_decode::e2::weights8`]'s division over all four users at once, with the
/// `Users` axis in front of `G`: `e / l` left in DM as `m![Users, G, P8, 1 # 8]`. The pass that
/// loads a user's weights into the VRF is [`weights_vrf`], run per user, because all four users'
/// weights together would fill the VRF.
fn weights8_users(
    device: &mut Device,
    e: &Dm<m![Users, G, P8, 1 # 8]>,
    l: &Vrf<m![Users, G, 1 # 8]>,
) -> Dm<m![Users, G, P8, 1 # 8]> {
    device
        .main
        .begin(e.view())
        .fetch::<m![Users, G, P8], One>()
        .collect::<m![Users, G, P8], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(l)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The `.sub` pass at the end of [`super::qwen4_kvattn_decode::e2::weights8`], for one user: that
/// user's weights read from the DM tensor `w`'s view tiled by `Users` at `u` into the VRF.
fn weights_vrf(device: &mut Device, w: &Dm<m![Users, G, P8, 1 # 8]>, u: usize) -> Vrf<m![G, P8, 1 # 8]> {
    device
        .sub
        .begin(w.view().tile::<m![Users], 1, m![1 # 4, G, P8, 1 # 8]>(u))
        .fetch::<m![G, P8], One>()
        .collect::<m![G, P8], One>()
        .to_vrf()
}

/// [`super::mistral5_attend::attend_mqa4_blocks`]'s parameters, in the same order, with the loads
/// woven into the passes and one softmax for the four users.
#[device(chip = 1)]
pub fn attend_mqa4_together(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &Table2Kv,
    query0: &Query,
    bias0: &Bias2,
    table1: &Table2Kv,
    query1: &Query,
    bias1: &Bias2,
    table2: &Table2Kv,
    query2: &Query,
    bias2: &Bias2,
    table3: &Table2Kv,
    query3: &Query,
    bias3: &Bias2,
    out0: &mut AttendedRows,
    out1: &mut AttendedRows,
    out2: &mut AttendedRows,
    out3: &mut AttendedRows,
) {
    // The scores of all four users in one tensor, each user's part written through a tiled view.
    let mut s: Dm<m![Users, G, P8, 1 # 8]> = DmTensor::new();

    // 1. User 0's query pieces, bias and keys, not the values.
    let (pieces0, bias0_dm, keys0) = load_query_keys(device, key_pool, table0, query0, bias0);

    // 2. Each user's scores; the next user's pieces, bias and keys (user 0's values for the last)
    //    are queued between the two head halves, so each load runs beside the scores4 before it.
    let query0 = spread_pass(device, &pieces0);
    let keys0 = convert_keys(device, keys0);
    let bias0 = bias_vrf(device, &bias0_dm);
    let q = query4(device, &query0, 0);
    scores4_users(device, &keys0, &q, &bias0, &mut s, 0, 0);
    drop(q);
    let (pieces1, bias1_dm, keys1) = load_query_keys(device, key_pool, table1, query1, bias1);
    let q = query4(device, &query0, 1);
    scores4_users(device, &keys0, &q, &bias0, &mut s, 0, 1);
    drop(q);
    drop(bias0);

    let query1 = spread_pass(device, &pieces1);
    let keys1 = convert_keys(device, keys1);
    let bias1 = bias_vrf(device, &bias1_dm);
    let q = query4(device, &query1, 0);
    scores4_users(device, &keys1, &q, &bias1, &mut s, 1, 0);
    drop(q);
    let (pieces2, bias2_dm, keys2) = load_query_keys(device, key_pool, table2, query2, bias2);
    let q = query4(device, &query1, 1);
    scores4_users(device, &keys1, &q, &bias1, &mut s, 1, 1);
    drop(q);
    drop(bias1);

    let query2 = spread_pass(device, &pieces2);
    let keys2 = convert_keys(device, keys2);
    let bias2 = bias_vrf(device, &bias2_dm);
    let q = query4(device, &query2, 0);
    scores4_users(device, &keys2, &q, &bias2, &mut s, 2, 0);
    drop(q);
    let (pieces3, bias3_dm, keys3) = load_query_keys(device, key_pool, table3, query3, bias3);
    let q = query4(device, &query2, 1);
    scores4_users(device, &keys2, &q, &bias2, &mut s, 2, 1);
    drop(q);
    drop(bias2);

    let query3 = spread_pass(device, &pieces3);
    let keys3 = convert_keys(device, keys3);
    let bias3 = bias_vrf(device, &bias3_dm);
    let q = query4(device, &query3, 0);
    scores4_users(device, &keys3, &q, &bias3, &mut s, 3, 0);
    drop(q);
    // The last user has no next: user 0's values are gathered here instead, beside this scores4.
    let values0 = load_values(device, value_pool, table0);
    let q = query4(device, &query3, 1);
    scores4_users(device, &keys3, &q, &bias3, &mut s, 3, 1);
    drop(q);
    drop(bias3);

    // 3. The softmax of all four users in shared passes, the Users axis in front of G.
    let m = total8_users(device, &s, IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max);
    let e = exponent8_users(device, &s, &m);
    drop(m);
    let l = total8_users(device, &e, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
    // The weights stay in DM; each user's are loaded into the VRF below, one at a time.
    let w = weights8_users(device, &e, &l);
    drop(l);

    // 4. Each user's values and weighted sum; the next user's values are gathered right after the
    //    weighted8, so the gather runs beside it.
    let values0 = convert_values(device, values0);
    let w0 = weights_vrf(device, &w, 0);
    let o0 = weighted8(device, &values0, &w0);
    drop(w0);
    let values1 = load_values(device, value_pool, table1);

    let values1 = convert_values(device, values1);
    let w1 = weights_vrf(device, &w, 1);
    let o1 = weighted8(device, &values1, &w1);
    drop(w1);
    let values2 = load_values(device, value_pool, table2);

    let values2 = convert_values(device, values2);
    let w2 = weights_vrf(device, &w, 2);
    let o2 = weighted8(device, &values2, &w2);
    drop(w2);
    let values3 = load_values(device, value_pool, table3);

    let values3 = convert_values(device, values3);
    let w3 = weights_vrf(device, &w, 3);
    let o3 = weighted8(device, &values3, &w3);
    drop(w3);

    // 5. The four stores.
    o0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    o1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    o2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    o3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
}