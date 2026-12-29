//! NemoChonk (Mistral 5)'s gated delta-product recurrence step, the 16 users' tokens of one decode
//! step in one launch (innergate, 2026-12-28). [`super::mistral5_gdp::gdp_step`] updates one user
//! in a launch: 30,688 cycles by the compiler, 56% of them waiting for the HBM transfers alone.
//! Here the 16 users go as 8 rounds of two: the `Two` axis is the user beside the user on the
//! slices. A round's state and key loads issue while the round before still computes, as
//! [`super::qwen4_head8::lm_head8`] pipelines its weight chunks.
//!
//! The arithmetic of a user is exactly [`super::mistral5_gdp::gdp_step`]'s: the same helpers over
//! the same operations in the same order, FP32, so the results are bit-equal to 16 launches of
//! `gdp_step` on the same numbers. The state stays FP32 and updates in place; user `u = 2r + t`
//! runs round `r`, side `t`, on the slots `[r, t]` of the `[Round, Two, ...]` tensors, so the
//! rounds never touch each other's state.
//!
//! Two departures from a plain per-round copy of `gdp_step`, both for the transfer count rather
//! than the arithmetic, which the compiler's schedule rewards: the eight channel tensors (the
//! three values, the gate, the three betas, kq) load whole once before the rounds and each round
//! reads its 8 channels out of the DM tile at `r` ([`vrf_channels_r`], [`channels_r`]), and the
//! eight rounds' outputs accumulate in one DM tensor and go to HBM in a single store after the
//! last round. The small 32 B-a-slice transfers each carry a large fixed cost (a channel load is
//! ~810 cycles for 12 KB, an output store ~6,700), so moving them out of the round loop cuts the
//! launch from 279,451 cycles (per-round channels and stores, the design's literal order) to
//! 227,699. It stays transfer-bound: the compiler runs the transfer queue beside the pass queue
//! only lightly for this shape (13,189 of the 161,595 transfer cycles overlap a pass), so the
//! launches' HBM movement, not the passes, sets the makespan -- 8 x 30,688 = 245,504 for sixteen
//! `gdp_step` launches would be 16 x 20,030 of transfer alone.
//!
//! Layout: cluster = the head group within its 12 (`h / 12`, two clusters), slice = (user beside
//! the user `t`, head within its cluster `h % 12`, value chunk `vc`), 2 x 12 x 8 = 192 of each
//! cluster's 256 slices used, the rest top padding; a slice holds `S[:, its 8 channels]` as
//! [128 key, 8 value] FP32 (4 KB). One round loads the state with one transfer, the slice's 4 KB
//! in one piece.

use super::mistral5_gdp::{Hg, Hh, Kd, Side, Vc, Vr};
use furiosa_opt_std::prelude::*;
use std::io;

axes![Round = 8, Two = 2];

pub(crate) type Chip = m![1];
/// The head group, as [`super::mistral5_gdp::Cl`].
pub(crate) type Cl = m![Hg];
/// (User beside the user, head within its cluster, value chunk): `t`, `h % 12` and `vc`, 192 a
/// cluster, padded to 256.
/// An axis with a factor of 3 inside another slice axis is laid out wrongly
/// on the chip (compiler g7c347e1a, 2026-12-29; the CPU emulation is right), so 12 heads take
/// the room of 16.
pub(crate) type Sl = m![Two, Hh # 16, Vc];
pub(crate) type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
pub(crate) type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
/// The state, every round's every slice's [Kd, Vr] in turn.
pub type State = HbmTensor<f32, Chip, m![Round, Two, Hg, Hh, Vc, Kd, Vr]>;
/// A key-length vector per slice: the slice's head's Kd values, replicated over the value chunks.
pub type KeyRows = HbmTensor<f32, Chip, m![Round, Two, Hg, Hh, Vc, Kd]>;
/// Eight values per slice: the slice's 8 channels, or a head scalar held in all 8.
pub type Channels = HbmTensor<f32, Chip, m![Round, Two, Hg, Hh, Vc, Vr]>;

pub(crate) fn vrf_channels(device: &mut Device, x: &Dm<m![Vr]>) -> Vrf<m![Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .to_vrf()
}

fn vrf_key(device: &mut Device, x: &Dm<m![Kd]>) -> Vrf<m![Kd]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// `S^T x` of each slice's 8 channels: sum over the key axis of `S[k, c] x[k]`.
pub(crate) fn state_dot(device: &mut Device, s: &Dm<m![Kd, Vr]>, x: &Vrf<m![Kd]>) -> Dm<m![Vr]> {
    device
        .main
        .begin(s.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Kd, m![Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x op y` over a slice's 8 channels.
fn channels(device: &mut Device, x: &Dm<m![Vr]>, op: FpBinaryOp, y: &Vrf<m![Vr]>) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// [`vrf_channels`] over round `r` of a whole-tensor channel DM tensor: the eight rounds' channel
/// tensors load once, and each round reads its 8 channels out of the DM tile at `r`. The values
/// are the same the per-round HBM tile would bring, so the arithmetic is unchanged.
fn vrf_channels_r(device: &mut Device, x: &Dm<m![Round, Vr]>, r: usize) -> Vrf<m![Vr]> {
    device
        .sub
        .begin(x.view().tile::<m![Round], 1, m![1 # 8, Vr]>(r))
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .to_vrf()
}

/// [`channels`] over round `r` of a whole-tensor channel DM tensor.
fn channels_r(
    device: &mut Device,
    x: &Dm<m![Round, Vr]>,
    op: FpBinaryOp,
    y: &Vrf<m![Vr]>,
    r: usize,
) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view().tile::<m![Round], 1, m![1 # 8, Vr]>(r))
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x[k, c] y[c]` over a slice's [Kd, Vr].
fn by_channel(device: &mut Device, x: &Dm<m![Kd, Vr]>, y: &Vrf<m![Vr]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x + y` over a slice's [Kd, Vr].
pub(crate) fn sum(device: &mut Device, x: &Dm<m![Kd, Vr]>, y: &Dm<m![Kd, Vr]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `k (x) delta`: delta read again for every key channel, times k.
pub(crate) fn outer(device: &mut Device, delta: &Dm<m![Vr]>, k: &Vrf<m![Kd]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin(delta.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), k)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// One round's HBM tensors, read by [`load`].
struct Inputs<'a> {
    state: &'a State,
    query: &'a KeyRows,
    keys: (&'a KeyRows, &'a KeyRows, &'a KeyRows),
    values: (&'a Channels, &'a Channels, &'a Channels),
    gate: &'a Channels,
    betas: (&'a Channels, &'a Channels, &'a Channels),
    kq: &'a Channels,
}

/// One round's tensors in DM: the state and the token's q and three keys. The eight channel
/// tensors (the three values, the gate, the three betas and kq) load once for all rounds in
/// [`preload`], so a round's small 32 B-a-slice channel loads do not each pay a transfer's fixed
/// cost.
struct Loaded {
    s: Dm<m![Kd, Vr]>,
    q: Dm<m![Kd]>,
    k0: Dm<m![Kd]>,
    k1: Dm<m![Kd]>,
    k2: Dm<m![Kd]>,
}

/// The token's eight channel tensors for all 8 rounds, each whole in DM: `[Round, Two, Hg, Hh,
/// Vc, Vr]` loads as one transfer a tensor, the round's 8 channels read out of the DM tile at `r`
/// by [`vrf_channels_r`] and [`channels_r`].
struct Token {
    v0: Dm<m![Round, Vr]>,
    v1: Dm<m![Round, Vr]>,
    v2: Dm<m![Round, Vr]>,
    g: Dm<m![Round, Vr]>,
    b0: Dm<m![Round, Vr]>,
    b1: Dm<m![Round, Vr]>,
    b2: Dm<m![Round, Vr]>,
    kq: Dm<m![Round, Vr]>,
}

/// The eight channel tensors whole into DM, before the rounds.
fn preload(device: &mut Device, inputs: &Inputs) -> Token {
    Token {
        v0: inputs.values.0.view().to_dm(&mut device.tdma),
        v1: inputs.values.1.view().to_dm(&mut device.tdma),
        v2: inputs.values.2.view().to_dm(&mut device.tdma),
        g: inputs.gate.view().to_dm(&mut device.tdma),
        b0: inputs.betas.0.view().to_dm(&mut device.tdma),
        b1: inputs.betas.1.view().to_dm(&mut device.tdma),
        b2: inputs.betas.2.view().to_dm(&mut device.tdma),
        kq: inputs.kq.view().to_dm(&mut device.tdma),
    }
}

/// Round `r`'s HBM -> DM transfers: the state in one transfer a round (the slice's 4 KB in one
/// piece) and the token's q and three keys, each a tile at `r`.
fn load(device: &mut Device, inputs: &Inputs, r: usize) -> Loaded {
    Loaded {
        s: inputs
            .state
            .view()
            .tile::<m![Round], 1, m![1 # 8, Two, Hg, Hh, Vc, Kd, Vr]>(r)
            .to_dm(&mut device.tdma),
        q: inputs
            .query
            .view()
            .tile::<m![Round], 1, m![1 # 8, Two, Hg, Hh, Vc, Kd]>(r)
            .to_dm(&mut device.tdma),
        k0: inputs
            .keys
            .0
            .view()
            .tile::<m![Round], 1, m![1 # 8, Two, Hg, Hh, Vc, Kd]>(r)
            .to_dm(&mut device.tdma),
        k1: inputs
            .keys
            .1
            .view()
            .tile::<m![Round], 1, m![1 # 8, Two, Hg, Hh, Vc, Kd]>(r)
            .to_dm(&mut device.tdma),
        k2: inputs
            .keys
            .2
            .view()
            .tile::<m![Round], 1, m![1 # 8, Two, Hg, Hh, Vc, Kd]>(r)
            .to_dm(&mut device.tdma),
    }
}

/// One round's three sub-steps, [`super::mistral5_gdp::gdp_step`]'s body over the new slice type,
/// returning the updated state and committing the output `o` per slice's 8 channels into round
/// `r`'s slot of `out`: the eight rounds' outputs then go to HBM in one store after the last
/// round, instead of one small 32 B-a-slice store a round.
fn compute(
    device: &mut Device,
    token: &Token,
    r: usize,
    loaded: Loaded,
    out: &mut Dm<m![Round, Vr]>,
) -> Dm<m![Kd, Vr]> {
    let Loaded { s, q, k0, k1, k2 } = loaded;
    let q = vrf_key(device, &q);
    let k0 = vrf_key(device, &k0);
    let k1 = vrf_key(device, &k1);
    let k2 = vrf_key(device, &k2);
    let g = vrf_channels_r(device, &token.g, r);
    let b0 = vrf_channels_r(device, &token.b0, r);
    let b1 = vrf_channels_r(device, &token.b1, r);
    let b2 = vrf_channels_r(device, &token.b2, r);
    let kq = vrf_channels_r(device, &token.kq, r);

    // j = 0: delta0 = beta0 (v0 - gate S^T k0); S = gate S + k0 (x) delta0.
    let sk = state_dot(device, &s, &k0);
    let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels_r(device, &token.v0, FpBinaryOp::SubF, &gsk, r);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b0);
    let decayed = by_channel(device, &s, &g);
    let rank_one = outer(device, &delta, &k0);
    let s = sum(device, &decayed, &rank_one);

    // j = 1: delta1 = beta1 (v1 - S^T k1); S = S + k1 (x) delta1.
    let sk = state_dot(device, &s, &k1);
    let sk = vrf_channels(device, &sk);
    let residual = channels_r(device, &token.v1, FpBinaryOp::SubF, &sk, r);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b1);
    let rank_one = outer(device, &delta, &k1);
    let s = sum(device, &s, &rank_one);

    // j = 2: o = S^T q + kq delta2 with delta2 = beta2 (v2 - S^T k2); S = S + k2 (x) delta2.
    let sk = state_dot(device, &s, &k2);
    let sk = vrf_channels(device, &sk);
    let sq = state_dot(device, &s, &q);
    let residual = channels_r(device, &token.v2, FpBinaryOp::SubF, &sk, r);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b2);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    device
        .main
        .begin(sq.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &dkq)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![Round], 1, m![1 #{!} 8, Vr]>(r));
    let rank_one = outer(device, &delta, &k2);
    let s = sum(device, &s, &rank_one);

    s
}

/// Round `r`'s DM -> HBM store: the state into its slot `[r]` of `state`. The outputs wait in
/// `out`'s DM and go to HBM in one store after the last round.
fn store(device: &mut Device, s: Dm<m![Kd, Vr]>, r: usize, state: &mut State) {
    s.view().to_hbm_view(
        &mut device.tdma,
        state
            .view_mut()
            .tile::<m![Round], 1, m![1 #{!} 8, Two, Hg, Hh, Vc, Kd, Vr]>(r),
    );
}

/// One token of each of the 16 users: the 8 rounds' loads, passes and stores in the pipelined
/// order -- round `r + 1`'s transfers first, then round `r`'s passes, then round `r`'s stores --
/// so a round's HBM transfers run beside the round before's passes. User `u = 2r + t` updates the
/// slots `[r, t]` of `state` in place and its `o` waits in `out`'s DM until the one output store
/// after the last round; every value is computed by [`super::mistral5_gdp::gdp_step`]'s own
/// operations in its own order.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_step16(
    device: &mut Device,
    state: &mut State,
    query: &KeyRows,
    keys: (&KeyRows, &KeyRows, &KeyRows),
    values: (&Channels, &Channels, &Channels),
    gate: &Channels,
    betas: (&Channels, &Channels, &Channels),
    kq: &Channels,
    output: &mut Channels,
) {
    let mut out_full: Dm<m![Round, Vr]> = DmTensor::new();
    let token = preload(
        device,
        &Inputs { state, query, keys, values, gate, betas, kq },
    );
    let l0 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 0);
    let l1 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 1);
    let s0 = compute(device, &token, 0, l0, &mut out_full);
    store(device, s0, 0, state);
    let l2 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 2);
    let s1 = compute(device, &token, 1, l1, &mut out_full);
    store(device, s1, 1, state);
    let l3 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 3);
    let s2 = compute(device, &token, 2, l2, &mut out_full);
    store(device, s2, 2, state);
    let l4 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 4);
    let s3 = compute(device, &token, 3, l3, &mut out_full);
    store(device, s3, 3, state);
    let l5 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 5);
    let s4 = compute(device, &token, 4, l4, &mut out_full);
    store(device, s4, 4, state);
    let l6 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 6);
    let s5 = compute(device, &token, 5, l5, &mut out_full);
    store(device, s5, 5, state);
    let l7 = load(device, &Inputs { state, query, keys, values, gate, betas, kq }, 7);
    let s6 = compute(device, &token, 6, l6, &mut out_full);
    store(device, s6, 6, state);
    let s7 = compute(device, &token, 7, l7, &mut out_full);
    store(device, s7, 7, state);
    out_full.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

/// One of the 16 users' tensors uploaded to HBM, as the checks' uploads do.
async fn put16_state(device: &mut Device, vals: Vec<f32>) -> io::Result<State> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Kd, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One of the 16 users' key-row tensors uploaded to HBM.
async fn put16_key(device: &mut Device, vals: Vec<f32>) -> io::Result<KeyRows> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Kd]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One of the 16 users' channel tensors uploaded to HBM.
async fn put16_chan(device: &mut Device, vals: Vec<f32>) -> io::Result<Channels> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One user's state uploaded to HBM for a [`super::mistral5_gdp::gdp_step`] launch.
async fn put_state(device: &mut Device, vals: Vec<f32>) -> io::Result<super::mistral5_gdp::State> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Hg, Hh, Vc, Kd, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One user's key-row tensor uploaded to HBM for a [`super::mistral5_gdp::gdp_step`] launch.
async fn put_key(device: &mut Device, vals: Vec<f32>) -> io::Result<super::mistral5_gdp::KeyRows> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Hg, Hh, Vc, Kd]>::from_vec(vals)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One user's channel tensor uploaded to HBM for a [`super::mistral5_gdp::gdp_step`] launch.
async fn put_chan(
    device: &mut Device,
    vals: Vec<f32>,
) -> io::Result<super::mistral5_gdp::Channels> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// [`gdp_step16`] against 16 launches of [`super::mistral5_gdp::gdp_step`] on the same numbers
/// and an f64 reference of the same recurrence, over 16 users' random tokens: the count of the
/// state's and the output's values whose bits differ (zero, the arithmetic being `gdp_step`'s
/// own), the largest relative error against the f64 reference, then the microseconds a second
/// launch takes. Run on the chip; a person judges the numbers, there are no thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
    let nv = nvc * nvr;
    let nuser = Round::SIZE * Two::SIZE;
    let n_state = nh * nvc * nkd * nvr;
    let n_key = nh * nvc * nkd;
    let n_chan = nh * nvc * nvr;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    macro_rules! unit {
        () => {{
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        }};
    }

    // Every user's own numbers, drawn from one continuing stream, so no two users share a value.
    let mut state_vec = vec![vec![0f32; n_state]; nuser];
    let mut key_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_key], vec![0f32; n_key], vec![0f32; n_key]])
        .collect();
    let mut query_vec = vec![vec![0f32; n_key]; nuser];
    let mut val_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_chan], vec![0f32; n_chan], vec![0f32; n_chan]])
        .collect();
    let mut gate_vec = vec![vec![0f32; n_chan]; nuser];
    let mut beta_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_chan], vec![0f32; n_chan], vec![0f32; n_chan]])
        .collect();
    let mut kq_vec = vec![vec![0f32; n_chan]; nuser];

    for u in 0..nuser {
        // The state in [-0.5, 0.5].
        for x in state_vec[u].iter_mut() {
            *x = 0.5 * (2.0 * unit!() - 1.0);
        }
        for h in 0..nh {
            // The three keys, random then L2-normalized per head, replicated over the value chunks.
            for j in 0..3usize {
                let raw: Vec<f64> = (0..nkd).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
                let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                for k in 0..nkd {
                    let kv = (raw[k] / norm) as f32;
                    for ci in 0..nvc {
                        key_arr[u][j][(h * nvc + ci) * nkd + k] = kv;
                    }
                }
            }
            // q random, L2-normalized, times 128^-0.5.
            let raw: Vec<f64> = (0..nkd).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
            let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
            let scale = 1.0 / (nkd as f64).sqrt();
            for k in 0..nkd {
                let qv = (raw[k] / norm * scale) as f32;
                for ci in 0..nvc {
                    query_vec[u][(h * nvc + ci) * nkd + k] = qv;
                }
            }
            // The three values in [-1, 1].
            for j in 0..3usize {
                for ci in 0..nvc {
                    for ri in 0..nvr {
                        val_arr[u][j][(h * nvc + ci) * nvr + ri] =
                            (2.0 * (unit!() as f64) - 1.0) as f32;
                    }
                }
            }
            // The gate in [0.5, 1.0], the betas in [0, 1], each the head's in all 8.
            let gate_h = (0.75 + 0.25 * (2.0 * (unit!() as f64) - 1.0)) as f32;
            for ci in 0..nvc {
                for ri in 0..nvr {
                    gate_vec[u][(h * nvc + ci) * nvr + ri] = gate_h;
                }
            }
            for j in 0..3usize {
                let beta_j = unit!() as f64;
                for ci in 0..nvc {
                    for ri in 0..nvr {
                        beta_arr[u][j][(h * nvc + ci) * nvr + ri] = beta_j as f32;
                    }
                }
            }
            // kq = k2 . q on the host, the head's in all 8.
            let kq_h: f64 = (0..nkd)
                .map(|k| {
                    key_arr[u][2][(h * nvc) * nkd + k] as f64 * query_vec[u][(h * nvc) * nkd + k]
                        as f64
                })
                .sum();
            for ci in 0..nvc {
                for ri in 0..nvr {
                    kq_vec[u][(h * nvc + ci) * nvr + ri] = kq_h as f32;
                }
            }
        }
    }

    // The f64 reference over the same inputs, per user and per head.
    let mut o_ref = vec![vec![vec![0f64; nv]; nh]; nuser];
    let mut s_ref = vec![vec![vec![vec![0f64; nv]; nkd]; nh]; nuser];
    for u in 0..nuser {
        for h in 0..nh {
            let mut s_h: Vec<Vec<f64>> = (0..nkd).map(|_| vec![0f64; nv]).collect();
            for k in 0..nkd {
                for c in 0..nv {
                    s_h[k][c] = state_vec[u][((h * nvc + c / nvr) * nkd + k) * nvr + c % nvr]
                        as f64;
                }
            }
            let k0: Vec<f64> =
                (0..nkd).map(|k| key_arr[u][0][(h * nvc) * nkd + k] as f64).collect();
            let k1: Vec<f64> =
                (0..nkd).map(|k| key_arr[u][1][(h * nvc) * nkd + k] as f64).collect();
            let k2: Vec<f64> =
                (0..nkd).map(|k| key_arr[u][2][(h * nvc) * nkd + k] as f64).collect();
            let q: Vec<f64> =
                (0..nkd).map(|k| query_vec[u][(h * nvc) * nkd + k] as f64).collect();
            let v0: Vec<f64> = (0..nv)
                .map(|c| val_arr[u][0][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
                .collect();
            let v1: Vec<f64> = (0..nv)
                .map(|c| val_arr[u][1][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
                .collect();
            let v2: Vec<f64> = (0..nv)
                .map(|c| val_arr[u][2][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
                .collect();
            let gate = gate_vec[u][(h * nvc) * nvr] as f64;
            let beta0 = beta_arr[u][0][(h * nvc) * nvr] as f64;
            let beta1 = beta_arr[u][1][(h * nvc) * nvr] as f64;
            let beta2 = beta_arr[u][2][(h * nvc) * nvr] as f64;
            let kq_h = kq_vec[u][(h * nvc) * nvr] as f64;

            let sk0: Vec<f64> = (0..nv)
                .map(|c| (0..nkd).map(|k| s_h[k][c] * k0[k]).sum::<f64>())
                .collect();
            let delta0: Vec<f64> =
                (0..nv).map(|c| beta0 * (v0[c] - gate * sk0[c])).collect();
            for k in 0..nkd {
                for c in 0..nv {
                    s_h[k][c] = gate * s_h[k][c] + k0[k] * delta0[c];
                }
            }
            let sk1: Vec<f64> = (0..nv)
                .map(|c| (0..nkd).map(|k| s_h[k][c] * k1[k]).sum::<f64>())
                .collect();
            let delta1: Vec<f64> = (0..nv).map(|c| beta1 * (v1[c] - sk1[c])).collect();
            for k in 0..nkd {
                for c in 0..nv {
                    s_h[k][c] += k1[k] * delta1[c];
                }
            }
            let sk2: Vec<f64> = (0..nv)
                .map(|c| (0..nkd).map(|k| s_h[k][c] * k2[k]).sum::<f64>())
                .collect();
            let sq: Vec<f64> = (0..nv)
                .map(|c| (0..nkd).map(|k| s_h[k][c] * q[k]).sum::<f64>())
                .collect();
            let delta2: Vec<f64> = (0..nv).map(|c| beta2 * (v2[c] - sk2[c])).collect();
            for c in 0..nv {
                o_ref[u][h][c] = sq[c] + kq_h * delta2[c];
            }
            for k in 0..nkd {
                for c in 0..nv {
                    s_h[k][c] += k2[k] * delta2[c];
                }
            }
            s_ref[u][h] = s_h;
        }
    }

    // The 16 users' tensors, the users in order: `[Round, Two, ...]`'s wire order is user `u =
    // 2r + t`'s own `[Hg, Hh, Vc, ...]` block in turn.
    let state16 = |vals: &Vec<Vec<f32>>| -> Vec<f32> {
        let mut out = vec![0f32; nuser * vals[0].len()];
        for (u, v) in vals.iter().enumerate() {
            out[u * vals[0].len()..(u + 1) * vals[0].len()].copy_from_slice(v);
        }
        out
    };
    let state16_vec = state16(&state_vec);
    let query16_vec = state16(&query_vec);
    let k016_vec = state16(&key_arr.iter().map(|k| k[0].clone()).collect::<Vec<_>>());
    let k116_vec = state16(&key_arr.iter().map(|k| k[1].clone()).collect::<Vec<_>>());
    let k216_vec = state16(&key_arr.iter().map(|k| k[2].clone()).collect::<Vec<_>>());
    let v016_vec = state16(&val_arr.iter().map(|v| v[0].clone()).collect::<Vec<_>>());
    let v116_vec = state16(&val_arr.iter().map(|v| v[1].clone()).collect::<Vec<_>>());
    let v216_vec = state16(&val_arr.iter().map(|v| v[2].clone()).collect::<Vec<_>>());
    let gate16_vec = state16(&gate_vec);
    let b016_vec = state16(&beta_arr.iter().map(|b| b[0].clone()).collect::<Vec<_>>());
    let b116_vec = state16(&beta_arr.iter().map(|b| b[1].clone()).collect::<Vec<_>>());
    let b216_vec = state16(&beta_arr.iter().map(|b| b[2].clone()).collect::<Vec<_>>());
    let kq16_vec = state16(&kq_vec);

    let mut state_t: State = put16_state(device, state16_vec).await?;
    let mut o_t: Channels = put16_chan(device, vec![0f32; nuser * n_chan]).await?;
    let query_t: KeyRows = put16_key(device, query16_vec).await?;
    let k0_t: KeyRows = put16_key(device, k016_vec).await?;
    let k1_t: KeyRows = put16_key(device, k116_vec).await?;
    let k2_t: KeyRows = put16_key(device, k216_vec).await?;
    let v0_t: Channels = put16_chan(device, v016_vec).await?;
    let v1_t: Channels = put16_chan(device, v116_vec).await?;
    let v2_t: Channels = put16_chan(device, v216_vec).await?;
    let gate_t: Channels = put16_chan(device, gate16_vec).await?;
    let b0_t: Channels = put16_chan(device, b016_vec).await?;
    let b1_t: Channels = put16_chan(device, b116_vec).await?;
    let b2_t: Channels = put16_chan(device, b216_vec).await?;
    let kq_t: Channels = put16_chan(device, kq16_vec).await?;

    // The first launch of `gdp_step16`, then the 16 launches of `gdp_step` on the same numbers,
    // one user a set of tensors of its own.
    launch(
        gdp_step16,
        (
            &mut *device,
            &mut state_t,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_t,
        ),
    )
    .await
    .map_err(other)?;

    /// One user's tensors for a [`super::mistral5_gdp::gdp_step`] launch and their read-back.
    struct UserTensors {
        state: super::mistral5_gdp::State,
        query: super::mistral5_gdp::KeyRows,
        keys: (
            super::mistral5_gdp::KeyRows,
            super::mistral5_gdp::KeyRows,
            super::mistral5_gdp::KeyRows,
        ),
        values: (
            super::mistral5_gdp::Channels,
            super::mistral5_gdp::Channels,
            super::mistral5_gdp::Channels,
        ),
        gate: super::mistral5_gdp::Channels,
        betas: (
            super::mistral5_gdp::Channels,
            super::mistral5_gdp::Channels,
            super::mistral5_gdp::Channels,
        ),
        kq: super::mistral5_gdp::Channels,
    }
    struct UserOut {
        state: Vec<f32>,
        o: Vec<f32>,
    }
    let mut users: Vec<UserTensors> = Vec::new();
    for u in 0..nuser {
        users.push(UserTensors {
            state: put_state(device, state_vec[u].clone()).await?,
            query: put_key(device, query_vec[u].clone()).await?,
            keys: (
                put_key(device, key_arr[u][0].clone()).await?,
                put_key(device, key_arr[u][1].clone()).await?,
                put_key(device, key_arr[u][2].clone()).await?,
            ),
            values: (
                put_chan(device, val_arr[u][0].clone()).await?,
                put_chan(device, val_arr[u][1].clone()).await?,
                put_chan(device, val_arr[u][2].clone()).await?,
            ),
            gate: put_chan(device, gate_vec[u].clone()).await?,
            betas: (
                put_chan(device, beta_arr[u][0].clone()).await?,
                put_chan(device, beta_arr[u][1].clone()).await?,
                put_chan(device, beta_arr[u][2].clone()).await?,
            ),
            kq: put_chan(device, kq_vec[u].clone()).await?,
        });
    }
    let mut user_out: Vec<UserOut> = Vec::new();
    for u in 0..nuser {
        let ut = &mut users[u];
        let o_u: super::mistral5_gdp::Channels = launch(
            super::mistral5_gdp::gdp_step,
            (
                &mut *device,
                &mut ut.state,
                &ut.query,
                (&ut.keys.0, &ut.keys.1, &ut.keys.2),
                (&ut.values.0, &ut.values.1, &ut.values.2),
                &ut.gate,
                (&ut.betas.0, &ut.betas.1, &ut.betas.2),
                &ut.kq,
            ),
        )
        .await
        .map_err(other)?;
        let o_vec = o_u
            .to_host::<m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let s_vec = ut
            .state
            .to_host::<m![Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        user_out.push(UserOut { state: s_vec, o: o_vec });
    }

    let state16_out = state_t
        .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o16_out = o_t
        .to_host::<m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    // The bits of the 16 users' states and outputs against the 16 `gdp_step` launches'.
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .zip(b.iter().map(|x| x.to_bits()))
            .filter(|&(x, y)| x != y)
            .count()
    };
    let mut state_differ = 0usize;
    let mut o_differ = 0usize;
    for u in 0..nuser {
        state_differ += differ(
            &state16_out[u * n_state..(u + 1) * n_state],
            &user_out[u].state,
        );
        o_differ += differ(&o16_out[u * n_chan..(u + 1) * n_chan], &user_out[u].o);
    }

    // The largest relative error against the f64 reference.
    let mut o_max_abs = 0f64;
    let mut o_max_rel = 0f64;
    let mut s_max_abs = 0f64;
    let mut s_max_rel = 0f64;
    for u in 0..nuser {
        for h in 0..nh {
            for ci in 0..nvc {
                for ri in 0..nvr {
                    let c = ci * nvr + ri;
                    let idx = u * n_chan + (h * nvc + ci) * nvr + ri;
                    let diff = (o16_out[idx] as f64 - o_ref[u][h][c]).abs();
                    o_max_abs = o_max_abs.max(diff);
                    o_max_rel = o_max_rel.max(diff / o_ref[u][h][c].abs().max(1e-6));
                }
            }
            for ci in 0..nvc {
                for k in 0..nkd {
                    for ri in 0..nvr {
                        let c = ci * nvr + ri;
                        let idx = u * n_state + ((h * nvc + ci) * nkd + k) * nvr + ri;
                        let diff = (state16_out[idx] as f64 - s_ref[u][h][k][c]).abs();
                        s_max_abs = s_max_abs.max(diff);
                        s_max_rel = s_max_rel.max(diff / s_ref[u][h][k][c].abs().max(1e-6));
                    }
                }
            }
        }
    }

    // The microseconds of a second launch.
    let t0 = Instant::now();
    launch(
        gdp_step16,
        (
            &mut *device,
            &mut state_t,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_t,
        ),
    )
    .await
    .map_err(other)?;
    let step16_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(vec![
        (
            format!("gdp_step16 state differ of {}", nuser * n_state),
            state_differ as f64,
        ),
        (
            format!("gdp_step16 output differ of {}", nuser * n_chan),
            o_differ as f64,
        ),
        ("o.max_abs".to_string(), o_max_abs),
        ("o.max_rel".to_string(), o_max_rel),
        ("state.max_abs".to_string(), s_max_abs),
        ("state.max_rel".to_string(), s_max_rel),
        ("step16.us".to_string(), step16_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed.
    #[test]
    fn mistral5_gdp16_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            for (name, value) in check(&mut device).await? {
                println!("{name}: {value:.6e}");
            }
            Ok(())
        })
    }
}
