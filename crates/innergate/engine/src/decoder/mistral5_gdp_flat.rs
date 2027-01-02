//! NemoChonk's gated delta-product recurrence step, all 16 users in ONE round (innergate,
//! 2026-12-29). [`super::mistral5_gdp16::gdp_step16`] runs 8 rounds of two users; its schedule
//! shows a round is a chain of ~60 small passes that each carry only 8 or 1,024 values, so a
//! pass's fixed cost is paid 8 times. Here the 8 `Round`s ride one pass's TIME axis: a slice
//! holds its state as `Dm<m![Round, Kd, Vr]>` (32 KB), a key as `Dm<m![Round, Kd]>`, the channel
//! tensors as `Dm<m![Round, Vr]>`, each loaded by one `to_dm` of the whole HBM tensor. Every
//! helper takes the `Round` axis outermost in its time axis, so a pass carries all 8 rounds at
//! once and the launch is a single round.
//!
//! The arithmetic is exactly [`super::mistral5_gdp16::gdp_step16`]'s: the same operations in the
//! same order, FP32, so the results are bit-equal. The rounds are the 16 users' `u = 2r + t`
//! batched on the time axis (the `Two` side `t` stays a slice axis), and a round's three
//! sub-steps stay sequential because each reads the state the last left; the users never touch
//! each other's state, so batching them changes no value.
//!
//! The VRF holds 8 KB a slice and a key is 4 KB (`Vrf<m![Round, Kd]>`), so a key goes into the
//! VRF just before its use and drops after its last use; never two keys at once. The one state
//! store and the one output store sit at the end.
//!
//! [`gdp_flat4x4`] is the same recurrence for speculative decoding: four users' four consecutive
//! tokens each, in order, the state kept after every token. The `Round` axis of the input and
//! output tensors reads as `[Turn, Duo]`, row 2 * (2v + p) + t being token v of user 2p + t; each
//! user's start is gathered from the state pool by the places [`places`] names, the three sub-steps
//! run a token at a time on the `Duo` axis, each turn's state is stored under the next turn's
//! passes, and the four turns' outputs go to HBM in the one store at the end. The arithmetic is
//! [`flat`]'s, so the bits match four launches of [`gdp_flat16`] a token at a time.

use super::mistral5_gdp::{Hg, Hh, Kd, Side, Vc, Vr};
use super::mistral5_gdp16::{Channels, Chip, Dm, KeyRows, Round, State, Two, Vrf};
use furiosa_opt_std::prelude::*;
use std::io;

// The design's `Pair` axis is `Duo` here: the name `Pair` is the mapping combinator `m![...]`
// expands to, and an axis of that name would shadow it.
axes![Four = 4, Many = 8, Turn = 4, Duo = 2];

/// The rounds' channel values into the VRF: `[R, Vr]`, over any round axis `R`.
pub(crate) fn vrf_channels<R: AxisName>(
    device: &mut Device,
    x: &Dm<m![R, Vr]>,
) -> Vrf<m![R, Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![R], m![Vr]>()
        .collect::<m![R], m![Vr]>()
        .to_vrf()
}

/// `S^T x` of every round's 8 channels: sum over the key axis of `S[r, k, c] x[r, k]`, reducing
/// only `Kd` and leaving `[R, Vr]`, over any round axis `R`.
pub(crate) fn state_dot<R: AxisName>(
    device: &mut Device,
    s: &Dm<m![R, Kd, Vr]>,
    x: &Vrf<m![R, Kd]>,
) -> Dm<m![R, Vr]> {
    device
        .main
        .begin(s.view())
        .fetch::<m![R, Kd], m![Vr]>()
        .collect::<m![R, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Kd, m![R, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![R], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x op y` over every round's 8 channels: `[R, Vr]`, over any round axis `R`.
pub(crate) fn channels<R: AxisName>(
    device: &mut Device,
    x: &Dm<m![R, Vr]>,
    op: FpBinaryOp,
    y: &Vrf<m![R, Vr]>,
) -> Dm<m![R, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R], m![Vr]>()
        .collect::<m![R], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![R], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x + y` over every round's `[Kd, Vr]`, over any round axis `R`.
pub(crate) fn sum<R: AxisName>(
    device: &mut Device,
    x: &Dm<m![R, Kd, Vr]>,
    y: &Dm<m![R, Kd, Vr]>,
) -> Dm<m![R, Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![R, Kd, Side], m![Vr]>()
        .collect::<m![R, Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![R, Kd]>()
        .vector_narrow_split::<m![R, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![R, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `k (x) delta`: delta read again for every key channel, times k, over `[R, Kd, Vr]`, over any
/// round axis `R`.
pub(crate) fn outer<R: AxisName>(
    device: &mut Device,
    delta: &Dm<m![R, Vr]>,
    k: &Vrf<m![R, Kd]>,
) -> Dm<m![R, Kd, Vr]> {
    device
        .main
        .begin(delta.view())
        .fetch::<m![R, Kd], m![Vr]>()
        .collect::<m![R, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), k)
        .vector_widen_concat::<m![R, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// The key-length inputs of a launch, `q k0 k1 k2` side by side in a slice, so one load brings all four.
pub type KeysAll = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Four, Round, Kd]>;
/// The channel inputs, `v0 v1 v2 gate beta0 beta1 beta2 kq`, a slice's 2 KB in one run.
pub type ChannelsAll = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Many, Round, Vr]>;
/// The output, a slice's rounds in one run of 256 bytes: runs of 32 bytes took 46,000 cycles to store.
pub type OutputAll = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Round, Vr]>;

/// Key `i` of the four into the VRF.
fn key(device: &mut Device, x: &Dm<m![Four, Round, Kd]>, i: usize) -> Vrf<m![Round, Kd]> {
    device
        .sub
        .begin(x.view().tile::<m![Four], 1, m![1 # 4, Round, Kd]>(i))
        .fetch::<m![Round, Kd / 8], m![Kd % 8]>()
        .collect::<m![Round, Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// Channel input `i` of the eight into the VRF.
fn channel(device: &mut Device, x: &Dm<m![Many, Round, Vr]>, i: usize) -> Vrf<m![Round, Vr]> {
    device
        .sub
        .begin(x.view().tile::<m![Many], 1, m![1 # 8, Round, Vr]>(i))
        .fetch::<m![Round], m![Vr]>()
        .collect::<m![Round], m![Vr]>()
        .to_vrf()
}

/// `beta (v - x)`, or `beta (v - gate x)`: a sub-step's delta, in one pass, over any round axis
/// `R`.
fn delta<R: AxisName>(
    device: &mut Device,
    x: &Dm<m![R, Vr]>,
    v: &Vrf<m![R, Vr]>,
    beta: &Vrf<m![R, Vr]>,
) -> Dm<m![R, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R], m![Vr]>()
        .collect::<m![R], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, v)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), beta)
        .vector_widen_concat::<m![R], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `gate x + y` over every round's `[Kd, Vr]`, over any round axis `R`.
fn decayed_sum<R: AxisName>(
    device: &mut Device,
    x: &Dm<m![R, Kd, Vr]>,
    gate: &Vrf<m![R, Vr]>,
    y: &Dm<m![R, Kd, Vr]>,
) -> Dm<m![R, Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![R, Kd, Side], m![Vr]>()
        .collect::<m![R, Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![R, Kd]>()
        .vector_narrow_split::<m![R, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gate, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![R, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// One token of each of the 16 users in one round: [`super::mistral5_gdp16::gdp_step16`]'s operations in its order,
/// so the bits match. User `u = 2r + t` updates the slots `[r, t]` of `state` in place.
#[device(chip = 1)]
pub fn gdp_flat16(
    device: &mut Device,
    state: &mut State,
    keys: &KeysAll,
    inputs: &ChannelsAll,
    output: &mut OutputAll,
) {
    let inputs: Dm<m![Many, Round, Vr]> = inputs.to_dm(&mut device.tdma);
    let keys: Dm<m![Four, Round, Kd]> = keys.to_dm(&mut device.tdma);
    let s: Dm<m![Round, Kd, Vr]> = state.to_dm(&mut device.tdma);
    let (s, o) = flat(device, s, &keys, &inputs, |_, _| ());
    o.view().to_hbm_view(&mut device.tdma, output.view_mut());
    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// [`gdp_flat16`] between its loads and stores: the state after the token, and the output. `meanwhile` runs
/// after the second update (0), before the third (1) and before the last sum (2), after the first
/// update (3), in the second (4) and after the output's product (5), for loads under the passes.
pub(super) fn flat(
    device: &mut Device,
    mut s: Dm<m![Round, Kd, Vr]>,
    keys: &Dm<m![Four, Round, Kd]>,
    inputs: &Dm<m![Many, Round, Vr]>,
    mut meanwhile: impl FnMut(&mut Device, usize),
) -> (Dm<m![Round, Kd, Vr]>, Dm<m![Round, Vr]>) {
    let v0 = channel(device, inputs, 0);
    let v1 = channel(device, inputs, 1);
    let v2 = channel(device, inputs, 2);
    let g = channel(device, inputs, 3);
    let b0 = channel(device, inputs, 4);
    let b1 = channel(device, inputs, 5);
    let b2 = channel(device, inputs, 6);
    let kq = channel(device, inputs, 7);

    // delta0 = beta0 (v0 - gate S^T k0); S = gate S + k0 (x) delta0.
    {
        let k = key(device, keys, 1);
        let sk = state_dot(device, &s, &k);
        let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let delta = delta(device, &gsk, &v0, &b0);
        let rank_one = outer(device, &delta, &k);
        s = decayed_sum(device, &s, &g, &rank_one);
        meanwhile(device, 3);
    }
    // delta1 = beta1 (v1 - S^T k1); S = S + k1 (x) delta1.
    {
        let k = key(device, keys, 2);
        let sk = state_dot(device, &s, &k);
        meanwhile(device, 4);
        let delta = delta(device, &sk, &v1, &b1);
        let rank_one = outer(device, &delta, &k);
        s = sum(device, &s, &rank_one);
    }
    meanwhile(device, 0);
    // o = S^T q + kq delta2, delta2 = beta2 (v2 - S^T k2); S = S + k2 (x) delta2.
    let k = key(device, keys, 3);
    let sk = state_dot(device, &s, &k);
    let delta = delta(device, &sk, &v2, &b2);
    meanwhile(device, 1);
    let rank_one = outer(device, &delta, &k);
    drop(k);
    let sq = {
        let q = key(device, keys, 0);
        state_dot(device, &s, &q)
    };
    meanwhile(device, 5);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = channels(device, &sq, FpBinaryOp::AddF, &dkq);
    meanwhile(device, 2);
    s = sum(device, &s, &rank_one);
    (s, o)
}

/// [`gdp_flat4x4`]'s gather table: the byte offset of the [Kd, Vr] of the place each of the four
/// users starts from, one a (cluster, slice, pair). The table's axes are the gather's domain,
/// `[Hg, Two, Hh, Vc, Duo]`; entry (h, t, j, c, p) is user 2p + t's start place's bytes at
/// (h, j, c). A user's place may have another Two than its slice's, and the offset is simply
/// that place's bytes for the same (Hg, Hh, Vc).
pub type Places = HbmTensor<i32, Chip, m![Hg, Two, Hh, Vc, Duo]>;

/// [`Places`]' contents: user 2p + t starting at place `of[2p + t]` (0..16).
pub(super) fn places(of: &[usize; 4]) -> Vec<i32> {
    let per_place = Hg::SIZE * Hh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE;
    let per_block = Kd::SIZE * Vr::SIZE;
    let mut out = Vec::with_capacity(Hg::SIZE * Two::SIZE * Hh::SIZE * Vc::SIZE * Duo::SIZE);
    for h in 0..Hg::SIZE {
        for t in 0..Two::SIZE {
            for j in 0..Hh::SIZE {
                for c in 0..Vc::SIZE {
                    for p in 0..Duo::SIZE {
                        let block = ((h * Hh::SIZE + j) * Vc::SIZE + c) * per_block;
                        out.push(((of[2 * p + t] * per_place + block) * 4) as i32);
                    }
                }
            }
        }
    }
    out
}

/// Key `i` of the four at turn `v`, into the VRF.
fn key4(
    device: &mut Device,
    x: &Dm<m![Four, Turn, Duo, Kd]>,
    i: usize,
    v: usize,
) -> Vrf<m![Duo, Kd]> {
    device
        .sub
        .begin(
            x.view()
                .tile::<m![Four], 1, m![1 # 4, Turn, Duo, Kd]>(i)
                .tile::<m![Turn], 1, m![1 # 4, 1 # 4, Duo, Kd]>(v),
        )
        .fetch::<m![Duo, Kd / 8], m![Kd % 8]>()
        .collect::<m![Duo, Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// Channel input `i` of the eight at turn `v`, into the VRF.
fn channel4(
    device: &mut Device,
    x: &Dm<m![Many, Turn, Duo, Vr]>,
    i: usize,
    v: usize,
) -> Vrf<m![Duo, Vr]> {
    device
        .sub
        .begin(
            x.view()
                .tile::<m![Many], 1, m![1 # 8, Turn, Duo, Vr]>(i)
                .tile::<m![Turn], 1, m![1 # 8, 1 # 4, Duo, Vr]>(v),
        )
        .fetch::<m![Duo], m![Vr]>()
        .collect::<m![Duo], m![Vr]>()
        .to_vrf()
}

/// [`flat`]'s three sub-steps over the `Duo` axis at turn `v`: that turn's keys and channels out
/// of the whole tensors, the state after the token, and the output committed into turn `v`'s two
/// rows of `out` -- the eight rows go to HBM in the one store after the last turn. `meanwhile` runs
/// after the first update (3), in the second (4), before the third (0), after the third's delta (1),
/// after the output's product (5) and before the last sum (2), as [`flat`]'s does, for loads under
/// the passes.
pub(super) fn flat4(
    device: &mut Device,
    mut s: Dm<m![Duo, Kd, Vr]>,
    keys: &Dm<m![Four, Turn, Duo, Kd]>,
    inputs: &Dm<m![Many, Turn, Duo, Vr]>,
    v: usize,
    out: &mut Dm<m![Turn, Duo, Vr]>,
    mut meanwhile: impl FnMut(&mut Device, usize),
) -> Dm<m![Duo, Kd, Vr]> {
    let v0 = channel4(device, inputs, 0, v);
    let v1 = channel4(device, inputs, 1, v);
    let v2 = channel4(device, inputs, 2, v);
    let g = channel4(device, inputs, 3, v);
    let b0 = channel4(device, inputs, 4, v);
    let b1 = channel4(device, inputs, 5, v);
    let b2 = channel4(device, inputs, 6, v);
    let kq = channel4(device, inputs, 7, v);

    // delta0 = beta0 (v0 - gate S^T k0); S = gate S + k0 (x) delta0.
    {
        let k = key4(device, keys, 1, v);
        let sk = state_dot(device, &s, &k);
        let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let delta = delta(device, &gsk, &v0, &b0);
        let rank_one = outer(device, &delta, &k);
        s = decayed_sum(device, &s, &g, &rank_one);
        meanwhile(device, 3);
    }
    // delta1 = beta1 (v1 - S^T k1); S = S + k1 (x) delta1.
    {
        let k = key4(device, keys, 2, v);
        let sk = state_dot(device, &s, &k);
        meanwhile(device, 4);
        let delta = delta(device, &sk, &v1, &b1);
        let rank_one = outer(device, &delta, &k);
        s = sum(device, &s, &rank_one);
    }
    meanwhile(device, 0);
    // o = S^T q + kq delta2, delta2 = beta2 (v2 - S^T k2); S = S + k2 (x) delta2.
    let k = key4(device, keys, 3, v);
    let sk = state_dot(device, &s, &k);
    let delta = delta(device, &sk, &v2, &b2);
    meanwhile(device, 1);
    let rank_one = outer(device, &delta, &k);
    drop(k);
    let sq = {
        let q = key4(device, keys, 0, v);
        state_dot(device, &s, &q)
    };
    meanwhile(device, 5);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    device
        .main
        .begin(sq.view())
        .fetch::<m![Duo], m![Vr]>()
        .collect::<m![Duo], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Duo, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &dkq)
        .vector_widen_concat::<m![Duo], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![Turn], 1, m![1 #{!} 4, Duo, Vr]>(v));
    meanwhile(device, 2);
    s = sum(device, &s, &rank_one);
    s
}

/// Turn `v`'s state into place `v` of `after`: the pair's two rows at Round 2v, 2v + 1. The
/// place's Round reads as `[Turn, Duo]`, so the store names the source's `Duo` axis: turn `v`'s
/// tile is at Turn `v`, the pair's rows the Duo axis.
pub(super) fn store4(device: &mut Device, s: &Dm<m![Duo, Kd, Vr]>, v: usize, after: &mut State) {
    // SAFETY: Round's row 2v + p is turn v's pair p: regroup Round to (Turn, Duo), Turn outermost.
    let after: HbmTensorViewMut<'_, f32, Chip, m![Turn, Duo, Two, Hg, Hh, Vc, Kd, Vr]> =
        unsafe { after.view_mut().reshape() };
    s.view().to_hbm_view(
        &mut device.tdma,
        after.tile::<m![Turn], 1, m![1 #{!} 4, Duo, Two, Hg, Hh, Vc, Kd, Vr]>(v),
    );
}

/// Four users' four tokens each, in order, the state kept after every token: the `Round` axis of
/// the input and output tensors reads as `[Turn, Duo]`, row 2 * (2v + p) + t being token v of
/// user 2p + t. Each user's start is gathered from `before` at the place `from` names; the three
/// sub-steps run a token at a time on the `Duo` axis, the turns sequential and the pair beside
/// one another; each turn's state is stored under the next turn's passes; and the four turns'
/// outputs go to HBM in the one store at the end. The arithmetic is [`flat`]'s, so the bits match
/// four launches of [`gdp_flat16`] a token at a time.
#[device(chip = 1)]
pub fn gdp_flat4x4(
    device: &mut Device,
    before: &HbmBuffer,
    from: &Places,
    keys: &KeysAll,
    inputs: &ChannelsAll,
    after: &mut State,
    output: &mut OutputAll,
) {
    let s: Dm<m![Duo, Kd, Vr]> = HbmTensorView::<f32, Chip, m![Kd, Vr]>::gather_buffer(before)
        .by_byte_offsets(from)
        .to_dm(&mut device.tdma);
    let keys: Dm<m![Four, Round, Kd]> = keys.to_dm(&mut device.tdma);
    let inputs: Dm<m![Many, Round, Vr]> = inputs.to_dm(&mut device.tdma);
    // SAFETY: Round's row 2v + p is turn v's pair p: Turn outermost in Round, as the layout says.
    let keys: Dm<m![Four, Turn, Duo, Kd]> = unsafe { keys.reshape() };
    let inputs: Dm<m![Many, Turn, Duo, Vr]> = unsafe { inputs.reshape() };
    let mut out: Dm<m![Turn, Duo, Vr]> = DmTensor::new();
    let s = flat4(device, s, &keys, &inputs, 0, &mut out, |_, _| ());
    store4(device, &s, 0, after);
    let s = flat4(device, s, &keys, &inputs, 1, &mut out, |_, _| ());
    store4(device, &s, 1, after);
    let s = flat4(device, s, &keys, &inputs, 2, &mut out, |_, _| ());
    store4(device, &s, 2, after);
    let s = flat4(device, s, &keys, &inputs, 3, &mut out, |_, _| ());
    store4(device, &s, 3, after);
    // SAFETY: Round's row 2v + p is turn v's pair p: (Turn, Duo) regroups to Round, Turn outermost.
    let out: Dm<m![Round, Vr]> = unsafe { out.reshape() };
    out.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

async fn put<A: M>(device: &mut Device, values: Vec<f32>) -> io::Result<HbmTensor<f32, Chip, A>> {
    (HostTensor::<f32, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// One of the 16 users' state tensors uploaded to HBM, as [`super::mistral5_gdp16`]'s checks do.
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

/// Every user's own numbers, drawn from one continuing stream, so no two users share a value.
struct Randoms {
    state: Vec<Vec<f32>>,
    keys: Vec<[Vec<f32>; 3]>,
    query: Vec<Vec<f32>>,
    values: Vec<[Vec<f32>; 3]>,
    gate: Vec<Vec<f32>>,
    betas: Vec<[Vec<f32>; 3]>,
    kq: Vec<Vec<f32>>,
}

/// [`Randoms`]' draw: the state in [-0.5, 0.5], the three keys and the query (L2-normalized per
/// head, the query scaled by 128^-0.5, replicated over the value chunks), the three values in
/// [-1, 1], the gate in [0.5, 1.0], the betas in [0, 1] and kq = k2 . q, each the head's in all 8.
fn random_users(nuser: usize) -> Randoms {
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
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

    Randoms {
        state: state_vec,
        keys: key_arr,
        query: query_vec,
        values: val_arr,
        gate: gate_vec,
        betas: beta_arr,
        kq: kq_vec,
    }
}

/// The users' tensors in `[Round, Two, ...]`'s wire order: user `u = 2r + t`'s own
/// `[Hg, Hh, Vc, ...]` block in turn.
fn wire_order(vals: &[Vec<f32>]) -> Vec<f32> {
    let mut out = vec![0f32; vals.len() * vals[0].len()];
    for (u, v) in vals.iter().enumerate() {
        out[u * vals[0].len()..(u + 1) * vals[0].len()].copy_from_slice(v);
    }
    out
}

/// The read-only tensors' parts of `[Round, Two, slice, len]` as `[Two, slice, part, Round, len]`.
fn packed(parts: &[&Vec<f32>], len: usize) -> Vec<f32> {
    let slices = Hg::SIZE * Hh::SIZE * Vc::SIZE;
    let nuser = Round::SIZE * Two::SIZE;
    let mut out = Vec::with_capacity(parts.len() * nuser * slices * len);
    for t in 0..Two::SIZE {
        for slice in 0..slices {
            for part in parts {
                for r in 0..Round::SIZE {
                    let at = ((r * Two::SIZE + t) * slices + slice) * len;
                    out.extend_from_slice(&part[at..at + len]);
                }
            }
        }
    }
    out
}

/// [`super::mistral5_gdp16::gdp_step16`] against [`gdp_flat16`] on copies of the same 16 users'
/// random tokens: the count of the state's and of the output's values whose bits differ (zero, the
/// arithmetic being the same), then the microseconds a second launch of each takes. Run on the
/// chip; a person judges the numbers, there are no thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
    let nuser = Round::SIZE * Two::SIZE;
    let n_state = nh * nvc * nkd * nvr;
    let n_chan = nh * nvc * nvr;

    let Randoms {
        state: state_vec,
        keys: key_arr,
        query: query_vec,
        values: val_arr,
        gate: gate_vec,
        betas: beta_arr,
        kq: kq_vec,
    } = random_users(nuser);
    // The 16 users' tensors, the users in order.
    let state16_vec = wire_order(&state_vec);
    let query16_vec = wire_order(&query_vec);
    let k016_vec = wire_order(&key_arr.iter().map(|k| k[0].clone()).collect::<Vec<_>>());
    let k116_vec = wire_order(&key_arr.iter().map(|k| k[1].clone()).collect::<Vec<_>>());
    let k216_vec = wire_order(&key_arr.iter().map(|k| k[2].clone()).collect::<Vec<_>>());
    let v016_vec = wire_order(&val_arr.iter().map(|v| v[0].clone()).collect::<Vec<_>>());
    let v116_vec = wire_order(&val_arr.iter().map(|v| v[1].clone()).collect::<Vec<_>>());
    let v216_vec = wire_order(&val_arr.iter().map(|v| v[2].clone()).collect::<Vec<_>>());
    let gate16_vec = wire_order(&gate_vec);
    let b016_vec = wire_order(&beta_arr.iter().map(|b| b[0].clone()).collect::<Vec<_>>());
    let b116_vec = wire_order(&beta_arr.iter().map(|b| b[1].clone()).collect::<Vec<_>>());
    let b216_vec = wire_order(&beta_arr.iter().map(|b| b[2].clone()).collect::<Vec<_>>());
    let kq16_vec = wire_order(&kq_vec);

    // The read-only tensors are shared; the state and the output get a copy each, since both
    // launches update them in place.
    let mut state_a: State = put16_state(device, state16_vec.clone()).await?;
    let mut state_b: State = put16_state(device, state16_vec).await?;
    let mut o_a: Channels = put16_chan(device, vec![0f32; nuser * n_chan]).await?;
    // The same inputs in the one-round kernel's layouts.
    let keys_all = packed(&[&query16_vec, &k016_vec, &k116_vec, &k216_vec], nkd);
    let inputs_all = packed(
        &[&v016_vec, &v116_vec, &v216_vec, &gate16_vec, &b016_vec, &b116_vec, &b216_vec, &kq16_vec],
        nvr,
    );
    let keys_t: KeysAll = put(device, keys_all).await?;
    let inputs_t: ChannelsAll =
        put(device, inputs_all).await?;
    let mut o_b: OutputAll =
        put(device, vec![0f32; nuser * n_chan]).await?;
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

    // The first launch of each, on its own copy of the state.
    launch(
        super::mistral5_gdp16::gdp_step16,
        (
            &mut *device,
            &mut state_a,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_a,
        ),
    )
    .await
    .map_err(other)?;
    launch(
        gdp_flat16,
        (
            &mut *device,
            &mut state_b,
            &keys_t,
            &inputs_t,
            &mut o_b,
        ),
    )
    .await
    .map_err(other)?;

    let state_a_out = state_a
        .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let state_b_out = state_b
        .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o_a_out = o_a
        .to_host::<m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o_b_out = o_b
        .to_host::<m![Two, Hg, Hh, Vc, Round, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o_a_out = packed(&[&o_a_out], nvr);

    // The bits of the state and of the output the two launches leave.
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .zip(b.iter().map(|x| x.to_bits()))
            .filter(|&(x, y)| x != y)
            .count()
    };
    let state_differ = differ(&state_a_out, &state_b_out);
    let o_differ = differ(&o_a_out, &o_b_out);

    // The microseconds of a second launch of each.
    let t0 = Instant::now();
    launch(
        super::mistral5_gdp16::gdp_step16,
        (
            &mut *device,
            &mut state_a,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_a,
        ),
    )
    .await
    .map_err(other)?;
    let step16_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    launch(
        gdp_flat16,
        (
            &mut *device,
            &mut state_b,
            &keys_t,
            &inputs_t,
            &mut o_b,
        ),
    )
    .await
    .map_err(other)?;
    let flat16_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(vec![
        (
            format!("state differ of {}", nuser * n_state),
            state_differ as f64,
        ),
        (
            format!("output differ of {}", nuser * n_chan),
            o_differ as f64,
        ),
        ("step16.us".to_string(), step16_us),
        ("flat16.us".to_string(), flat16_us),
    ])
}

/// [`gdp_flat4x4`] against four launches of [`gdp_flat16`], token v at a time: a random pool of
/// 16 places, the four users' starts at places [5, 12, 3, 10]; the reference copies user 2p + t's
/// state into place 2p + t, the others zero, and runs a token at a time, the host copying each
/// turn's result to the next turn's place. The count of the output's and of every kept state's
/// values whose bits differ (zero, the arithmetic being [`flat`]'s), then the microseconds of the
/// third launch of each kernel. The outputs are NaN before every launch. Run on the chip; a
/// person judges the numbers, there are no thresholds here.
pub async fn check4x4(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
    let nuser = Round::SIZE * Two::SIZE;
    let n_state = nh * nvc * nkd * nvr;
    let n_chan = nh * nvc * nvr;
    // The four users' start places: user 2p + t at starts[2p + t].
    let starts = [5usize, 12, 3, 10];

    let Randoms {
        state: state_vec,
        keys: key_arr,
        query: query_vec,
        values: val_arr,
        gate: gate_vec,
        betas: beta_arr,
        kq: kq_vec,
    } = random_users(nuser);
    let state16_vec = wire_order(&state_vec);
    let query16_vec = wire_order(&query_vec);
    let k016_vec = wire_order(&key_arr.iter().map(|k| k[0].clone()).collect::<Vec<_>>());
    let k116_vec = wire_order(&key_arr.iter().map(|k| k[1].clone()).collect::<Vec<_>>());
    let k216_vec = wire_order(&key_arr.iter().map(|k| k[2].clone()).collect::<Vec<_>>());
    let v016_vec = wire_order(&val_arr.iter().map(|v| v[0].clone()).collect::<Vec<_>>());
    let v116_vec = wire_order(&val_arr.iter().map(|v| v[1].clone()).collect::<Vec<_>>());
    let v216_vec = wire_order(&val_arr.iter().map(|v| v[2].clone()).collect::<Vec<_>>());
    let gate16_vec = wire_order(&gate_vec);
    let b016_vec = wire_order(&beta_arr.iter().map(|b| b[0].clone()).collect::<Vec<_>>());
    let b116_vec = wire_order(&beta_arr.iter().map(|b| b[1].clone()).collect::<Vec<_>>());
    let b216_vec = wire_order(&beta_arr.iter().map(|b| b[2].clone()).collect::<Vec<_>>());
    let kq16_vec = wire_order(&kq_vec);
    let keys_t: KeysAll =
        put(device, packed(&[&query16_vec, &k016_vec, &k116_vec, &k216_vec], nkd)).await?;
    let inputs_t: ChannelsAll = put(
        device,
        packed(
            &[&v016_vec, &v116_vec, &v216_vec, &gate16_vec, &b016_vec, &b116_vec, &b216_vec, &kq16_vec],
            nvr,
        ),
    )
    .await?;

    // The pool of 16 places and the four users' start gathers.
    let pool = HbmBuffer::alloc(device, nuser * n_state * 4).map_err(other)?;
    {
        let mut pool_view = pool.alias(..).map_err(other)?;
        let target = pool_view.slice_mut(0, ..).map_err(other)?;
        let bytes = state16_vec
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>();
        device
            .pdma
            .to_hbm(vec![(bytes.as_slice(), target)])
            .await
            .map_err(other)?;
    }
    let from_t: Places = (HostTensor::<i32, m![Hg, Two, Hh, Vc, Duo]>::from_vec(places(&starts))
        .to_hbm::<Chip, m![Hg, Two, Hh, Vc, Duo]>(&mut device.pdma))
    .await
    .map_err(other)?;
    let mut after: State = put16_state(device, vec![0f32; nuser * n_state]).await?;

    // The reference: four launches of gdp_flat16, token v at a time. User 2p + t's state enters
    // turn v at place 4v + 2p + t -- the place of the token it takes -- the others zero; the host
    // copies each turn's result to the next turn's place.
    let mut cur: Vec<Vec<f32>> = (0..4)
        .map(|u| state16_vec[starts[u] * n_state..(starts[u] + 1) * n_state].to_vec())
        .collect();
    let mut ref_outs: Vec<Vec<f32>> = Vec::new();
    let mut ref_kept: Vec<Vec<f32>> = Vec::new();
    let mut third_flat16_us = 0.0;
    for v in 0..4 {
        let mut vals = vec![0f32; nuser * n_state];
        for u in 0..4 {
            let place = 4 * v + u;
            vals[place * n_state..(place + 1) * n_state].copy_from_slice(&cur[u]);
        }
        let mut state_t: State = put16_state(device, vals).await?;
        let mut out_t: OutputAll = put(device, vec![f32::NAN; nuser * n_chan]).await?;
        let t0 = Instant::now();
        launch(
            gdp_flat16,
            (
                &mut *device,
                &mut state_t,
                &keys_t,
                &inputs_t,
                &mut out_t,
            ),
        )
        .await
        .map_err(other)?;
        if v == 2 {
            third_flat16_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        let st = state_t
            .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let ot = out_t
            .to_host::<m![Two, Hg, Hh, Vc, Round, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        for u in 0..4 {
            let place = 4 * v + u;
            cur[u].copy_from_slice(&st[place * n_state..(place + 1) * n_state]);
        }
        ref_outs.push(ot);
        ref_kept.push(
            (0..4)
                .flat_map(|u| st[(4 * v + u) * n_state..(4 * v + u + 1) * n_state].to_vec())
                .collect(),
        );
    }

    // The four users' four tokens each: three launches, the third's microseconds.
    let mut third_4x4_us = 0.0;
    let mut after_vec = Vec::new();
    let mut out_vec = Vec::new();
    for i in 0..3 {
        let mut output: OutputAll = put(device, vec![f32::NAN; nuser * n_chan]).await?;
        let t0 = Instant::now();
        launch(
            gdp_flat4x4,
            (
                &mut *device,
                &pool,
                &from_t,
                &keys_t,
                &inputs_t,
                &mut after,
                &mut output,
            ),
        )
        .await
        .map_err(other)?;
        if i == 2 {
            third_4x4_us = t0.elapsed().as_secs_f64() * 1e6;
            out_vec = output
                .to_host::<m![Two, Hg, Hh, Vc, Round, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            after_vec = after
                .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
        }
    }

    // The bits of the kept states and of the outputs the two computations leave: turn v of user
    // 2p + t's state at place 4v + 2p + t, its output at side t's round 2v + p.
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .zip(b.iter().map(|x| x.to_bits()))
            .filter(|&(x, y)| x != y)
            .count()
    };
    let round_at = |out: &[f32], t: usize, r: usize| -> Vec<f32> {
        let mut vals = Vec::with_capacity(nh * nvc * nvr);
        for h in 0..Hg::SIZE {
            for j in 0..Hh::SIZE {
                for c in 0..Vc::SIZE {
                    let at =
                        (((t * Hg::SIZE + h) * Hh::SIZE + j) * Vc::SIZE + c) * Round::SIZE * nvr
                            + r * nvr;
                    vals.extend_from_slice(&out[at..at + nvr]);
                }
            }
        }
        vals
    };
    let mut o_differ = 0;
    let mut s_differ = 0;
    for v in 0..4 {
        for u in 0..4 {
            let (p, t) = (u / 2, u % 2);
            o_differ += differ(
                &round_at(&out_vec, t, 2 * v + p),
                &round_at(&ref_outs[v], t, 2 * v + p),
            );
            s_differ += differ(&after_vec[(4 * v + u) * n_state..], &ref_kept[v][u * n_state..]);
        }
    }

    Ok(vec![
        (
            format!("output differ of {}", nuser * n_chan),
            o_differ as f64,
        ),
        (
            format!("state differ of {}", 16 * n_state),
            s_differ as f64,
        ),
        ("flat16.third.us".to_string(), third_flat16_us),
        ("flat4x4.third.us".to_string(), third_4x4_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed; the state's and the output's bits
    /// must not differ at all.
    #[test]
    fn mistral5_gdp_flat_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let mut differ = 0f64;
            for (name, value) in check(&mut device).await? {
                println!("{name}: {value:.6e}");
                if name.contains("differ") {
                    differ += value;
                }
            }
            assert_eq!(differ, 0.0, "the state's or the output's bits differ");
            Ok(())
        })
    }

    /// [`places`]' formula: user 2p + t's entry is its start place's bytes for the (Hg, Hh, Vc),
    /// whatever the place's own Two is.
    #[test]
    fn the_places_formula() {
        let of = [5, 12, 3, 10];
        let table = places(&of);
        assert_eq!(
            table.len(),
            Hg::SIZE * Two::SIZE * Hh::SIZE * Vc::SIZE * Duo::SIZE
        );
        let at = |table: &Vec<i32>, h: usize, t: usize, j: usize, c: usize, p: usize| {
            table[(((h * Two::SIZE + t) * Hh::SIZE + j) * Vc::SIZE + c) * Duo::SIZE + p]
        };
        let per_place = (Hg::SIZE * Hh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE * 4) as i32;
        let per_block = (Kd::SIZE * Vr::SIZE * 4) as i32;
        // User 0 starts at place 5, user 1 at 12, user 2 at 3, user 3 at 10.
        assert_eq!(at(&table, 0, 0, 0, 0, 0), 5 * per_place);
        assert_eq!(at(&table, 0, 1, 0, 0, 0), 12 * per_place);
        assert_eq!(at(&table, 0, 0, 0, 0, 1), 3 * per_place);
        assert_eq!(at(&table, 0, 1, 0, 0, 1), 10 * per_place);
        // The (Hg, Hh, Vc) block inside the place: the last head's last chunk.
        assert_eq!(
            at(&table, 1, 1, 11, 7, 1),
            10 * per_place + ((Hh::SIZE + 11) * Vc::SIZE + 7) as i32 * per_block
        );
        // The place's own Two does not enter the offset: places 4 and 5 are one Round's two
        // sides, and a user starting at either has the same bytes for the same (Hg, Hh, Vc),
        // the two a whole place apart.
        let four = places(&[4, 4, 4, 4]);
        let five = places(&[5, 5, 5, 5]);
        assert_eq!(at(&four, 0, 0, 0, 0, 0), 4 * per_place);
        assert_eq!(at(&five, 1, 1, 11, 7, 1) - at(&four, 1, 1, 11, 7, 1), per_place);
    }

    /// [`check4x4`] on the CPU emulation, its numbers printed; the output's and every kept
    /// state's bits must not differ at all.
    #[test]
    fn mistral5_gdp_flat4x4_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let mut differ = 0f64;
            for (name, value) in check4x4(&mut device).await? {
                println!("{name}: {value:.6e}");
                if name.contains("differ") {
                    differ += value;
                }
            }
            assert_eq!(differ, 0.0, "the output's or a kept state's bits differ");
            Ok(())
        })
    }
}