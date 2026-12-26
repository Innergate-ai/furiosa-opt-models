//! Qwen4 MoE's gated delta-net recurrence on one chip, one token of one sequence a launch
//! (innergate, 2026-12-11). The host supplies the token's normalized q and k, v, the decay
//! `gate = exp(g)`, `beta` and `k . q`, already in this kernel's layout; the state stays FP32.
//!
//! Per value head (32, each sharing a key head with one other) with state `S` [128 key, 128 value]:
//! `S' = gate S + k (x) delta`, `delta = beta (v - gate S^T k)`, `o = S'^T q = gate S^T q + (k . q) delta`.
//!
//! Layout: cluster = the value head within its key head (2), slice = (key head 16, value chunk 16),
//! 8 value channels a slice; a slice holds `S[:, its 8 channels]` as [128 key, 8 value] FP32 (4 KB).
//! The dot products reduce over the key axis in time, leaving the 8 channels in the packet.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;

axes![
    Vg = 2,
    Kh = 16,
    Vc = 16,
    Kd = 128,
    Vr = 8,
    Side = 2,
    Tap = 4,
    Gab = 8
];

pub(crate) type Chip = m![1];
pub(crate) type Cl = m![Vg];
pub(crate) type Sl = m![Kh, Vc];
pub(crate) type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
pub(crate) type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
/// The state, every slice's [Kd, Vr] in turn.
pub type State = HbmTensor<f32, Chip, m![Vg, Kh, Vc, Kd, Vr]>;
/// A key-length vector per slice.
pub type KeyRows = HbmTensor<f32, Chip, m![Vg, Kh, Vc, Kd]>;
/// Eight values per slice.
pub type Channels = HbmTensor<f32, Chip, m![Vg, Kh, Vc, Vr]>;

fn vrf_channels(device: &mut Device, x: &Dm<m![Vr]>) -> Vrf<m![Vr]> {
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
fn state_dot(device: &mut Device, s: &Dm<m![Kd, Vr]>, x: &Vrf<m![Kd]>) -> Dm<m![Vr]> {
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
fn sum(device: &mut Device, x: &Dm<m![Kd, Vr]>, y: &Dm<m![Kd, Vr]>) -> Dm<m![Kd, Vr]> {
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

/// One token's step: updates `state` in place, returns `o` per slice's 8 channels. `key` and
/// `query` per slice hold the key head's normalized k and scaled q, `key_rows` k repeated over the
/// 8 channels; `gate`, `beta` and `kq` hold the value head's value in all 8.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_step(
    device: &mut Device,
    state: &mut State,
    key: &KeyRows,
    query: &KeyRows,
    key_rows: &State,
    value: &Channels,
    gate: &Channels,
    beta: &Channels,
    kq: &Channels,
) -> Channels {
    let s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let k: Dm<m![Kd]> = key.to_dm(&mut device.tdma);
    let q: Dm<m![Kd]> = query.to_dm(&mut device.tdma);
    let v: Dm<m![Vr]> = value.to_dm(&mut device.tdma);
    let g: Dm<m![Vr]> = gate.to_dm(&mut device.tdma);
    let b: Dm<m![Vr]> = beta.to_dm(&mut device.tdma);
    let kq: Dm<m![Vr]> = kq.to_dm(&mut device.tdma);
    let k = vrf_key(device, &k);
    let q = vrf_key(device, &q);
    let g = vrf_channels(device, &g);
    let b = vrf_channels(device, &b);
    let kq = vrf_channels(device, &kq);

    let sk = state_dot(device, &s, &k);
    let sq = state_dot(device, &s, &q);
    let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels(device, &v, FpBinaryOp::SubF, &gsk);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
    let gsq = channels(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = channels(device, &gsq, FpBinaryOp::AddF, &dkq);

    let delta = vrf_channels(device, &delta);
    let decayed = by_channel(device, &s, &g);
    let k_rows: Dm<m![Kd, Vr]> = key_rows.to_dm(&mut device.tdma);
    let outer = by_channel(device, &k_rows, &delta);
    let next = sum(device, &decayed, &outer);
    next.view().to_hbm_view(&mut device.tdma, state.view_mut());
    o.to_hbm(&mut device.tdma)
}

// ---------------------------------------------------------------------------------------------
// The whole token: causal convolution over four ring slots, SiLU, q/k L2 norms, the decay and beta
// gates, and the step, with no host work between the projections and the gated norm.
// ---------------------------------------------------------------------------------------------

/// A key head's q or k row as projected.
pub type KeyRow = HbmTensor<bf16, Chip, m![Kh, Kd]>;
/// The value row as projected: value head `2 kh + g`, channel `8 vc + vr`.
pub type ValueRow = HbmTensor<bf16, Chip, m![Kh, Vg, Vc, Vr]>;
/// Per value head `[a, b, 0 x 6]`, the 256-wide output of the a/b projection.
pub type GateInputs = HbmTensor<bf16, Chip, m![Kh, Vg, Gab]>;
/// A key head's four conv taps per channel, oldest first, grouped for the tap reduction.
pub type KeyTaps = HbmTensor<f32, Chip, m![Kh, Kd / 16, Tap, Kd % 16]>;
/// The value channels' four conv taps.
pub type ValueTaps = HbmTensor<f32, Chip, m![Kh, Vg, Vc, Tap, Vr]>;
/// Per value head and a/b slot, one constant of the gate formula.
pub type GateConstants = HbmTensor<f32, Chip, m![Kh, Vg, Gab]>;
/// The gated delta-net output, value-head major: o before the gated norm.
pub type Output = HbmTensor<bf16, Chip, m![Kh, Vg, Vc, Vr]>;

pub(crate) type One = m![1 # 8];
pub(crate) type KeyWindow = m![Kd / 16, Tap, Kd % 16];
/// A window of projected rows, a row after the other: each lands as one 256-byte piece a slice
/// (tap-interleaved rows went in 32-byte pieces). The conv reads it in [`KeyWindow`]'s order.
type RowWindow = m![Tap, Kd];

macro_rules! window_slot {
    ($device:expr, $window:expr, $slot:expr, $j:expr, $tile:ty) => {
        $slot.view().to_dm_view(
            &mut $device.tdma,
            $window.view_mut().tile::<m![Tap], 1, $tile>($j),
        )
    };
}

/// Each slice's key head's window of q or k: three history slots, then the current row.
fn key_window(
    device: &mut Device,
    oldest: &KeyRow,
    older: &KeyRow,
    old: &KeyRow,
    current: &KeyRow,
) -> DmTensor<bf16, Chip, Cl, Sl, RowWindow> {
    let mut window: DmTensor<bf16, Chip, Cl, Sl, RowWindow> = DmTensor::new();
    window_slot!(device, window, oldest, 0, m![1 #{!} 4, Kd]);
    window_slot!(device, window, older, 1, m![1 #{!} 4, Kd]);
    window_slot!(device, window, old, 2, m![1 #{!} 4, Kd]);
    window_slot!(device, window, current, 3, m![1 #{!} 4, Kd]);
    window
}

fn value_window(
    device: &mut Device,
    oldest: &ValueRow,
    older: &ValueRow,
    old: &ValueRow,
    current: &ValueRow,
) -> DmTensor<bf16, Chip, Cl, Sl, m![Tap, Vr]> {
    let mut window: DmTensor<bf16, Chip, Cl, Sl, m![Tap, Vr]> = DmTensor::new();
    window_slot!(device, window, oldest, 0, m![1 #{!} 4, Vr]);
    window_slot!(device, window, older, 1, m![1 #{!} 4, Vr]);
    window_slot!(device, window, old, 2, m![1 #{!} 4, Vr]);
    window_slot!(device, window, current, 3, m![1 #{!} 4, Vr]);
    window
}

/// The causal convolution of a key window: sum over the taps of `x w`.
fn key_conv(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, Sl, RowWindow>,
    taps: &Vrf<KeyWindow>,
) -> Dm<m![Kd]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![Kd / 16, Tap], m![Kd % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd / 16, Tap, Kd % 16 / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![Kd / 16, Kd % 16 / 4], m![Kd % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn value_conv(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, Sl, m![Tap, Vr]>,
    taps: &Vrf<m![Tap, Vr]>,
) -> Dm<m![Vr]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![1], m![Tap, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![Tap], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tap, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

fn key_silu(device: &mut Device, x: &Dm<m![Kd]>) -> Dm<m![Kd]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd / 4], m![Kd % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn value_silu(device: &mut Device, x: &Dm<m![Vr]>) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// Sum over the key axis of `x y`.
fn key_dot(device: &mut Device, x: &Dm<m![Kd]>, y: &Vrf<m![Kd]>) -> Dm<One> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
        .vector_intra_slice_reduce::<Kd, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// `scale / sqrt(x + 1e-6)`.
fn inverse_norm(device: &mut Device, x: &Dm<One>, scale: f32) -> Dm<One> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn vrf_one(device: &mut Device, x: &Dm<One>) -> Vrf<One> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// `x s` for the slice's scalar `s`.
fn key_scale(device: &mut Device, x: &Dm<m![Kd]>, s: &Vrf<One>) -> Dm<m![Kd]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s)
        .vector_widen_concat::<m![Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

/// `x / |x| scale`, the norm FP32 as the reference's.
fn l2_normalized(device: &mut Device, x: &Dm<m![Kd]>, scale: f32) -> Dm<m![Kd]> {
    let xv = vrf_key(device, x);
    let squares = key_dot(device, x, &xv);
    let inverse = inverse_norm(device, &squares, scale);
    let inverse = vrf_one(device, &inverse);
    key_scale(device, x, &inverse)
}

pub(crate) fn vrf_pair(device: &mut Device, x: &Dm<m![Gab]>) -> Vrf<m![Gab]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Gab]>()
        .collect::<m![1], m![Gab]>()
        .to_vrf()
}

/// `x op y` over the pair slots.
fn pair_op(device: &mut Device, x: &Dm<m![Gab]>, op: FpBinaryOp, y: &Vrf<m![Gab]>) -> Dm<m![Gab]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Gab]>()
        .collect::<m![1], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gab / 4], m![Gab % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![1], m![Gab]>()
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit()
}

/// gate = exp(-exp(A_log) softplus(a + dt_bias)) in slot 0 and beta = sigmoid(b) in slot 1, through
/// one formula, `exp(m log(1 + exp(s (x + c))))`, with (c, s, m) = (dt_bias, 1, -exp(A_log)) and
/// (0, -1, -1).
fn gates(
    device: &mut Device,
    inputs: &DmTensor<bf16, Chip, Cl, Sl, m![Gab]>,
    c: &Vrf<m![Gab]>,
    s: &Vrf<m![Gab]>,
    m: &Vrf<m![Gab]>,
) -> Dm<m![Gab]> {
    let shifted: Dm<m![Gab]> = device
        .main
        .begin(inputs.view())
        .fetch::<m![1], m![Gab]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gab / 4], m![Gab % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, c)
        .vector_widen_concat::<m![1], m![Gab]>()
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit();
    let lifted: Dm<m![Gab]> = device
        .main
        .begin(shifted.view())
        .fetch::<m![1], m![Gab]>()
        .collect::<m![1], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gab / 4], m![Gab % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![1], m![Gab]>()
        .vector_clip(ClipBinaryOpF32::Add, 1.0f32)
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit();
    device
        .main
        .begin(lifted.view())
        .fetch::<m![1], m![Gab]>()
        .collect::<m![1], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Gab / 4], m![Gab % 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), m)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![1], m![Gab]>()
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit()
}

/// Slot `which` of the pair as the slice's scalar.
fn pair_slot(device: &mut Device, pair: &Dm<m![Gab]>, which: usize) -> Vrf<One> {
    device
        .sub
        .begin(pair.view().tile::<m![Gab], 1, m![1 # 8]>(which))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// `x op s` over a slice's 8 channels, `s` its scalar.
fn channels_one(device: &mut Device, x: &Dm<m![Vr]>, op: FpBinaryOp, s: &Vrf<One>) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, s)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `S s` for the slice's scalar `s`.
fn state_scale(device: &mut Device, x: &Dm<m![Kd, Vr]>, s: &Vrf<One>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `k (x) delta`: delta read again for every key channel, times k.
fn outer(device: &mut Device, delta: &Dm<m![Vr]>, k: &Vrf<m![Kd]>) -> Dm<m![Kd, Vr]> {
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

/// `x + y` over a slice's 8 channels, rounded to BF16.
fn rounded_sum(
    device: &mut Device,
    x: &Dm<m![Vr]>,
    y: &Vrf<m![Vr]>,
) -> DmTensor<bf16, Chip, Cl, Sl, m![Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, y)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// One token of a gated delta-net layer, from its projections to o (before the gated norm).
/// `q`, `k`, `v` are the token's projected rows; `slots` the conv history, oldest first, three per
/// row, and `next` the slots that take this token's rows (the ring's oldest, now free).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_token(
    device: &mut Device,
    state: &mut State,
    q: &KeyRow,
    k: &KeyRow,
    v: &ValueRow,
    ab: &GateInputs,
    q0: &KeyRow,
    q1: &KeyRow,
    q2: &KeyRow,
    k0: &KeyRow,
    k1: &KeyRow,
    k2: &KeyRow,
    v0: &ValueRow,
    v1: &ValueRow,
    v2: &ValueRow,
    q_next: &mut KeyRow,
    k_next: &mut KeyRow,
    v_next: &mut ValueRow,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
) -> Output {
    // The convolutions, then SiLU.
    let window = key_window(device, q0, q1, q2, q);
    let taps: Dm<KeyWindow> = q_taps.to_dm(&mut device.tdma);
    let taps = device
        .sub
        .begin(taps.view())
        .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .to_vrf();
    let qc = key_conv(device, &window, &taps);
    let window = key_window(device, k0, k1, k2, k);
    let taps: Dm<KeyWindow> = k_taps.to_dm(&mut device.tdma);
    let taps = device
        .sub
        .begin(taps.view())
        .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .to_vrf();
    let kc = key_conv(device, &window, &taps);
    let window = value_window(device, v0, v1, v2, v);
    let taps: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    let taps = device
        .sub
        .begin(taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let vc = value_conv(device, &window, &taps);
    q.view().to_hbm_view(&mut device.tdma, q_next.view_mut());
    k.view().to_hbm_view(&mut device.tdma, k_next.view_mut());
    v.view().to_hbm_view(&mut device.tdma, v_next.view_mut());
    let qa = key_silu(device, &qc);
    let ka = key_silu(device, &kc);
    let value = value_silu(device, &vc);

    // q / |q| / sqrt(128), k / |k|, k . q.
    let qn = l2_normalized(device, &qa, 0.088_388_35);
    let kn = l2_normalized(device, &ka, 1.0);
    let k = vrf_key(device, &kn);
    let q = vrf_key(device, &qn);
    let kq = key_dot(device, &qn, &k);
    let kq = vrf_one(device, &kq);

    // The gates.
    let inputs: DmTensor<bf16, Chip, Cl, Sl, m![Gab]> = ab.to_dm(&mut device.tdma);
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let pair = gates(device, &inputs, &shift, &sign, &factor);
    let g = pair_slot(device, &pair, 0);
    let b = pair_slot(device, &pair, 1);

    // The step.
    let s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let sk = state_dot(device, &s, &k);
    let sq = state_dot(device, &s, &q);
    let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels(device, &value, FpBinaryOp::SubF, &gsk);
    let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
    let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = rounded_sum(device, &gsq, &dkq);

    let decayed = state_scale(device, &s, &g);
    let rank_one = outer(device, &delta, &k);
    let next = sum(device, &decayed, &rank_one);
    next.view().to_hbm_view(&mut device.tdma, state.view_mut());
    o.to_hbm(&mut device.tdma)
}

/// A token's window inputs: the three history rows, oldest first, then its own.
type KeyIn<'a> = (&'a KeyRow, &'a KeyRow, &'a KeyRow, &'a KeyRow);
type ValueIn<'a> = (&'a ValueRow, &'a ValueRow, &'a ValueRow, &'a ValueRow);
/// `q / |q| / sqrt(128)`, `k / |k|`, the value, `k . q` and the gates of a token.
type TokenIn = (Dm<m![Kd]>, Dm<m![Kd]>, Dm<m![Vr]>, Dm<One>, Dm<m![Gab]>);

/// [`gdn_token`] up to the state: the same passes in the same order.
fn token_inputs(
    device: &mut Device,
    (q, k, v): (KeyIn<'_>, KeyIn<'_>, ValueIn<'_>),
    ab: &GateInputs,
    (q_taps, k_taps, v_taps): (&Vrf<KeyWindow>, &Vrf<KeyWindow>, &Vrf<m![Tap, Vr]>),
    (shift, sign, factor): (&Vrf<m![Gab]>, &Vrf<m![Gab]>, &Vrf<m![Gab]>),
) -> TokenIn {
    let qw = key_window(device, q.0, q.1, q.2, q.3);
    let kw = key_window(device, k.0, k.1, k.2, k.3);
    let vw = value_window(device, v.0, v.1, v.2, v.3);
    let inputs: DmTensor<bf16, Chip, Cl, Sl, m![Gab]> = ab.to_dm(&mut device.tdma);
    let qc = key_conv(device, &qw, q_taps);
    let kc = key_conv(device, &kw, k_taps);
    let vc = value_conv(device, &vw, v_taps);
    let qa = key_silu(device, &qc);
    let ka = key_silu(device, &kc);
    let value = value_silu(device, &vc);
    let qn = l2_normalized(device, &qa, 0.088_388_35);
    let kn = l2_normalized(device, &ka, 1.0);
    let kv = vrf_key(device, &kn);
    let kq = key_dot(device, &qn, &kv);
    let pair = gates(device, &inputs, shift, sign, factor);
    (qn, kn, value, kq, pair)
}

/// [`gdn_token`]'s step on the state `s`: the output and the next state.
fn token_step(
    device: &mut Device,
    s: &Dm<m![Kd, Vr]>,
    (qn, kn, value, kq, pair): &TokenIn,
) -> (DmTensor<bf16, Chip, Cl, Sl, m![Vr]>, Dm<m![Kd, Vr]>) {
    let k = vrf_key(device, kn);
    let q = vrf_key(device, qn);
    let kq = vrf_one(device, kq);
    let g = pair_slot(device, pair, 0);
    let b = pair_slot(device, pair, 1);
    let sk = state_dot(device, s, &k);
    let sq = state_dot(device, s, &q);
    let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels(device, value, FpBinaryOp::SubF, &gsk);
    let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
    let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = rounded_sum(device, &gsq, &dkq);
    let decayed = state_scale(device, s, &g);
    let rank_one = outer(device, &delta, &k);
    let next = sum(device, &decayed, &rank_one);
    (o, next)
}

/// [`gdn_token`] for four sequences (innergate, 2026-12-23): the constants load once, a sequence's state loads
/// under the one before it, and the outputs land as rows `4 group..4 group + 4` of a slice-major chunk.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens4(
    device: &mut Device,
    group: &HbmScalar<usize>,
    states: (&mut State, &mut State, &mut State, &mut State),
    q: (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    k: (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    v: (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
    ab: (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
    q_next: (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    k_next: (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    v_next: (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let group = group.to_spm(&mut device.tdma);
    let q_taps: Dm<KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: Dm<KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: Dm<m![Tap, Vr]> = taps.2.to_dm(&mut device.tdma);
    let shift: Dm<m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let s0: Dm<m![Kd, Vr]> = states.0.to_dm(&mut device.tdma);
    let q_taps = taps_vrf(device, &q_taps);
    let k_taps = taps_vrf(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let taps = (&q_taps, &k_taps, &v_taps);
    let constants = (&shift, &sign, &factor);
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 4, Vr]> = DmTensor::new();
    let t0 = token_inputs(device, (q.0, k.0, v.0), ab.0, taps, constants);
    let s1: Dm<m![Kd, Vr]> = states.1.to_dm(&mut device.tdma);
    let (o, next0) = token_step(device, &s0, &t0);
    keep_row(device, &o, &mut rows, 0);
    next0.view().to_hbm_view(&mut device.tdma, states.0.view_mut());
    let t1 = token_inputs(device, (q.1, k.1, v.1), ab.1, taps, constants);
    let s2: Dm<m![Kd, Vr]> = states.2.to_dm(&mut device.tdma);
    let (o, next1) = token_step(device, &s1, &t1);
    keep_row(device, &o, &mut rows, 1);
    next1.view().to_hbm_view(&mut device.tdma, states.1.view_mut());
    let t2 = token_inputs(device, (q.2, k.2, v.2), ab.2, taps, constants);
    let s3: Dm<m![Kd, Vr]> = states.3.to_dm(&mut device.tdma);
    let (o, next2) = token_step(device, &s2, &t2);
    keep_row(device, &o, &mut rows, 2);
    next2.view().to_hbm_view(&mut device.tdma, states.2.view_mut());
    let t3 = token_inputs(device, (q.3, k.3, v.3), ab.3, taps, constants);
    let (o, next3) = token_step(device, &s3, &t3);
    keep_row(device, &o, &mut rows, 3);
    next3.view().to_hbm_view(&mut device.tdma, states.3.view_mut());
    q.0.3.view().to_hbm_view(&mut device.tdma, q_next.0.view_mut());
    k.0.3.view().to_hbm_view(&mut device.tdma, k_next.0.view_mut());
    v.0.3.view().to_hbm_view(&mut device.tdma, v_next.0.view_mut());
    q.1.3.view().to_hbm_view(&mut device.tdma, q_next.1.view_mut());
    k.1.3.view().to_hbm_view(&mut device.tdma, k_next.1.view_mut());
    v.1.3.view().to_hbm_view(&mut device.tdma, v_next.1.view_mut());
    q.2.3.view().to_hbm_view(&mut device.tdma, q_next.2.view_mut());
    k.2.3.view().to_hbm_view(&mut device.tdma, k_next.2.view_mut());
    v.2.3.view().to_hbm_view(&mut device.tdma, v_next.2.view_mut());
    q.3.3.view().to_hbm_view(&mut device.tdma, q_next.3.view_mut());
    k.3.3.view().to_hbm_view(&mut device.tdma, k_next.3.view_mut());
    v.3.3.view().to_hbm_view(&mut device.tdma, v_next.3.view_mut());
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 4], 1, m![Kh, Vg, Vc, Chunk / 4 = 1 #{!} 32, Chunk % 4, Vr]>(group),
    );
}

/// One user's inputs in DM for [`gdn_tokens4_p`]: the three conv windows, the gate inputs, the
/// state, each filled by [`token_load`] one stage at a time.
struct TokenLoads {
    qw: DmTensor<bf16, Chip, Cl, Sl, RowWindow>,
    kw: DmTensor<bf16, Chip, Cl, Sl, RowWindow>,
    vw: DmTensor<bf16, Chip, Cl, Sl, m![Tap, Vr]>,
    ab: DmTensor<bf16, Chip, Cl, Sl, m![Gab]>,
    state: Dm<m![Kd, Vr]>,
}

impl TokenLoads {
    fn new() -> Self {
        Self {
            qw: DmTensor::new(),
            kw: DmTensor::new(),
            vw: DmTensor::new(),
            ab: DmTensor::new(),
            state: DmTensor::new(),
        }
    }
}

/// One transfer of a stage of [`TokenLoads`], taken from the bodies of [`key_window`] and
/// [`value_window`]: 0 the state, 1 the gate inputs, 2..=5 the four rows of the k window, 6..=9
/// the four rows of the q window, 10..=13 the four rows of the v window.
#[allow(clippy::too_many_arguments)]
fn token_load(
    device: &mut Device,
    loads: &mut TokenLoads,
    (q, k, v): (KeyIn<'_>, KeyIn<'_>, ValueIn<'_>),
    ab: &GateInputs,
    state: &State,
    stage: usize,
) {
    match stage {
        0 => state.view().to_dm_view(&mut device.tdma, loads.state.view_mut()),
        1 => ab.view().to_dm_view(&mut device.tdma, loads.ab.view_mut()),
        2 => k
            .0
            .view()
            .to_dm_view(&mut device.tdma, loads.kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(0)),
        3 => k
            .1
            .view()
            .to_dm_view(&mut device.tdma, loads.kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(1)),
        4 => k
            .2
            .view()
            .to_dm_view(&mut device.tdma, loads.kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(2)),
        5 => k
            .3
            .view()
            .to_dm_view(&mut device.tdma, loads.kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(3)),
        6 => q
            .0
            .view()
            .to_dm_view(&mut device.tdma, loads.qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(0)),
        7 => q
            .1
            .view()
            .to_dm_view(&mut device.tdma, loads.qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(1)),
        8 => q
            .2
            .view()
            .to_dm_view(&mut device.tdma, loads.qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(2)),
        9 => q
            .3
            .view()
            .to_dm_view(&mut device.tdma, loads.qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(3)),
        10 => v
            .0
            .view()
            .to_dm_view(&mut device.tdma, loads.vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(0)),
        11 => v
            .1
            .view()
            .to_dm_view(&mut device.tdma, loads.vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(1)),
        12 => v
            .2
            .view()
            .to_dm_view(&mut device.tdma, loads.vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(2)),
        13 => v
            .3
            .view()
            .to_dm_view(&mut device.tdma, loads.vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(3)),
        _ => {}
    }
}

/// [`token_inputs`] then [`token_step`], the same passes in the same order, with the next user's
/// transfers issued between them: `prefetch(device, 0)` before the first pass, then about one call
/// for every two passes, in stage order. One transfer a call: a transfer queued behind another
/// holds back every pass after it.
#[allow(clippy::too_many_arguments)]
fn token_compute(
    device: &mut Device,
    loads: &TokenLoads,
    (q_taps, k_taps, v_taps): (&Vrf<KeyWindow>, &Vrf<KeyWindow>, &Vrf<m![Tap, Vr]>),
    (shift, sign, factor): (&Vrf<m![Gab]>, &Vrf<m![Gab]>, &Vrf<m![Gab]>),
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> (DmTensor<bf16, Chip, Cl, Sl, m![Vr]>, Dm<m![Kd, Vr]>) {
    prefetch(device, 0);
    let qc = key_conv(device, &loads.qw, q_taps);
    let kc = key_conv(device, &loads.kw, k_taps);
    let vc = value_conv(device, &loads.vw, v_taps);
    let qa = key_silu(device, &qc);
    let ka = key_silu(device, &kc);
    let value = value_silu(device, &vc);
    // The gate's 5020 cycles cover the two L2 norms; the state's 2277 the two convolutions and
    // the three SiLUs; each window row the one or two passes before the next call. A transfer
    // queued behind another holds back every pass after it, so no pass block may outlast the
    // load issued before it.
    prefetch(device, 1);
    let qn = l2_normalized(device, &qa, 0.088_388_35);
    let kn = l2_normalized(device, &ka, 1.0);
    let kv = vrf_key(device, &kn);
    let kq = key_dot(device, &qn, &kv);
    let pair = gates(device, &loads.ab, shift, sign, factor);
    prefetch(device, 2);
    let k = vrf_key(device, &kn);
    let q = vrf_key(device, &qn);
    prefetch(device, 3);
    let kq = vrf_one(device, &kq);
    let g = pair_slot(device, &pair, 0);
    prefetch(device, 4);
    let b = pair_slot(device, &pair, 1);
    let sk = state_dot(device, &loads.state, &k);
    prefetch(device, 5);
    let sq = state_dot(device, &loads.state, &q);
    prefetch(device, 6);
    let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    prefetch(device, 7);
    let residual = channels(device, &value, FpBinaryOp::SubF, &gsk);
    let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
    prefetch(device, 8);
    let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    prefetch(device, 9);
    let dkq = vrf_channels(device, &dkq);
    prefetch(device, 10);
    let o = rounded_sum(device, &gsq, &dkq);
    prefetch(device, 11);
    let decayed = state_scale(device, &loads.state, &g);
    prefetch(device, 12);
    let rank_one = outer(device, &delta, &k);
    prefetch(device, 13);
    let next = sum(device, &decayed, &rank_one);
    (o, next)
}

/// [`gdn_tokens4`] with the next user's loads under the current user's passes: user 0's 14 stages
/// up front, then each user's compute issues the next user's transfers one between its passes, so
/// the DMA engine never idles between users. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens4_p(
    device: &mut Device,
    group: &HbmScalar<usize>,
    states: (&mut State, &mut State, &mut State, &mut State),
    q: (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    k: (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    v: (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
    ab: (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
    q_next: (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    k_next: (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    v_next: (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let group = group.to_spm(&mut device.tdma);
    let q_taps: Dm<KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: Dm<KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: Dm<m![Tap, Vr]> = taps.2.to_dm(&mut device.tdma);
    let shift: Dm<m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf(device, &q_taps);
    let k_taps = taps_vrf(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let taps = (&q_taps, &k_taps, &v_taps);
    let constants = (&shift, &sign, &factor);
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 4, Vr]> = DmTensor::new();

    // User 0's loads up front: nothing runs before them.
    let mut loads0 = TokenLoads::new();
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 0);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 1);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 2);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 3);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 4);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 5);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 6);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 7);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 8);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 9);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 10);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 11);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 12);
    token_load(device, &mut loads0, (q.0, k.0, v.0), ab.0, &*states.0, 13);

    // Each user's passes run under the next user's loads; the state's store follows.
    let mut loads1 = TokenLoads::new();
    let (o, next0) = token_compute(device, &loads0, taps, constants, &mut |device: &mut Device, stage: usize| {
        token_load(device, &mut loads1, (q.1, k.1, v.1), ab.1, &*states.1, stage)
    });
    keep_row(device, &o, &mut rows, 0);
    next0.view().to_hbm_view(&mut device.tdma, states.0.view_mut());

    let mut loads2 = TokenLoads::new();
    let (o, next1) = token_compute(device, &loads1, taps, constants, &mut |device: &mut Device, stage: usize| {
        token_load(device, &mut loads2, (q.2, k.2, v.2), ab.2, &*states.2, stage)
    });
    keep_row(device, &o, &mut rows, 1);
    next1.view().to_hbm_view(&mut device.tdma, states.1.view_mut());

    let mut loads3 = TokenLoads::new();
    let (o, next2) = token_compute(device, &loads2, taps, constants, &mut |device: &mut Device, stage: usize| {
        token_load(device, &mut loads3, (q.3, k.3, v.3), ab.3, &*states.3, stage)
    });
    keep_row(device, &o, &mut rows, 2);
    next2.view().to_hbm_view(&mut device.tdma, states.2.view_mut());

    // The last user's passes run under the ring copies.
    let (o, next3) = token_compute(device, &loads3, taps, constants, &mut |device: &mut Device, stage: usize| {
        match stage {
            0 => q.0.3.view().to_hbm_view(&mut device.tdma, q_next.0.view_mut()),
            1 => k.0.3.view().to_hbm_view(&mut device.tdma, k_next.0.view_mut()),
            2 => v.0.3.view().to_hbm_view(&mut device.tdma, v_next.0.view_mut()),
            3 => q.1.3.view().to_hbm_view(&mut device.tdma, q_next.1.view_mut()),
            4 => k.1.3.view().to_hbm_view(&mut device.tdma, k_next.1.view_mut()),
            5 => v.1.3.view().to_hbm_view(&mut device.tdma, v_next.1.view_mut()),
            6 => q.2.3.view().to_hbm_view(&mut device.tdma, q_next.2.view_mut()),
            7 => k.2.3.view().to_hbm_view(&mut device.tdma, k_next.2.view_mut()),
            8 => v.2.3.view().to_hbm_view(&mut device.tdma, v_next.2.view_mut()),
            9 => q.3.3.view().to_hbm_view(&mut device.tdma, q_next.3.view_mut()),
            10 => k.3.3.view().to_hbm_view(&mut device.tdma, k_next.3.view_mut()),
            11 => v.3.3.view().to_hbm_view(&mut device.tdma, v_next.3.view_mut()),
            _ => {}
        }
    });
    keep_row(device, &o, &mut rows, 3);
    next3.view().to_hbm_view(&mut device.tdma, states.3.view_mut());
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 4], 1, m![Kh, Vg, Vc, Chunk / 4 = 1 #{!} 32, Chunk % 4, Vr]>(group),
    );
}
/// One user's block of [`gdn_tokens8_p`] and [`gdn_tokens16_p`]: the next user's loads are
/// created, this user's [`token_compute`] runs with the next user's transfers issued between its
/// passes, the output row is kept, the state is stored. `$ldn` stays alive for the next user's
/// block; `$ld` is dropped here so the compiler can reuse its DM memory. The users are written
/// out, not looped: a loop over a range runs on the chip and costs.
macro_rules! gdn_tok_step {
    (
        $device:expr, $taps:expr, $cons:expr, $rows:expr, $keep:ident, $u:literal,
        $ld:expr, $ldn:ident,
        ($qnext:expr, $knext:expr, $vnext:expr), $abnext:expr, $stnext:expr, $stcur:expr
    ) => {
        let mut $ldn = TokenLoads::new();
        let (o, next) = token_compute(
            $device,
            &$ld,
            $taps,
            $cons,
            &mut |device: &mut Device, stage: usize| {
                token_load(
                    device,
                    &mut $ldn,
                    ($qnext, $knext, $vnext),
                    $abnext,
                    &*$stnext,
                    stage,
                )
            },
        );
        drop($ld);
        $keep($device, &o, &mut $rows, $u);
        next.view().to_hbm_view(&mut $device.tdma, $stcur.view_mut());
    };
}

/// [`gdn_tokens4_p`] for eight users in one launch: two groups of four, the same pipelining (the
/// first user's 14 loads up front, every other user's loads under the user before it), the
/// outputs landing as rows `8 group..8 group + 8` of a slice-major chunk. The ring copies of
/// users 0 to 3 sit one and two at a time after the state stores of users 1 to 6; the copies of
/// users 4 to 7 run under the last user's passes. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens8_p(
    device: &mut Device,
    group: &HbmScalar<usize>,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    q: (
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    ),
    k: (
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    ),
    v: (
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
    ),
    ab: (
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
    ),
    q_next: (
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    ),
    k_next: (
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    ),
    v_next: (
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
    ),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let group = group.to_spm(&mut device.tdma);
    let q_taps: Dm<KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: Dm<KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: Dm<m![Tap, Vr]> = taps.2.to_dm(&mut device.tdma);
    let shift: Dm<m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf(device, &q_taps);
    let k_taps = taps_vrf(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let taps = (&q_taps, &k_taps, &v_taps);
    let constants = (&shift, &sign, &factor);
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 8, Vr]> = DmTensor::new();

    // User 0's loads up front: nothing runs before them.
    let mut loads0 = TokenLoads::new();
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 0);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 1);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 2);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 3);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 4);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 5);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 6);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 7);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 8);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 9);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 10);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 11);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 12);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 13);

    // Each user's passes run under the next user's loads; the state's store follows, then the
    // ring copies of the users before it, one and two at a time.
    gdn_tok_step!(device, taps, constants, rows, keep_row8, 0, loads0, loads1,
        (q.0.1, k.0.1, v.0.1), ab.0.1, states.0.1, states.0.0);

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 1, loads1, loads2,
        (q.0.2, k.0.2, v.0.2), ab.0.2, states.0.2, states.0.1);
    q.0.0.3.view().to_hbm_view(&mut device.tdma, q_next.0.0.view_mut());
    k.0.0.3.view().to_hbm_view(&mut device.tdma, k_next.0.0.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 2, loads2, loads3,
        (q.0.3, k.0.3, v.0.3), ab.0.3, states.0.3, states.0.2);
    v.0.0.3.view().to_hbm_view(&mut device.tdma, v_next.0.0.view_mut());
    q.0.1.3.view().to_hbm_view(&mut device.tdma, q_next.0.1.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 3, loads3, loads4,
        (q.1.0, k.1.0, v.1.0), ab.1.0, states.1.0, states.0.3);
    k.0.1.3.view().to_hbm_view(&mut device.tdma, k_next.0.1.view_mut());
    v.0.1.3.view().to_hbm_view(&mut device.tdma, v_next.0.1.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 4, loads4, loads5,
        (q.1.1, k.1.1, v.1.1), ab.1.1, states.1.1, states.1.0);
    q.0.2.3.view().to_hbm_view(&mut device.tdma, q_next.0.2.view_mut());
    k.0.2.3.view().to_hbm_view(&mut device.tdma, k_next.0.2.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 5, loads5, loads6,
        (q.1.2, k.1.2, v.1.2), ab.1.2, states.1.2, states.1.1);
    v.0.2.3.view().to_hbm_view(&mut device.tdma, v_next.0.2.view_mut());
    q.0.3.3.view().to_hbm_view(&mut device.tdma, q_next.0.3.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row8, 6, loads6, loads7,
        (q.1.3, k.1.3, v.1.3), ab.1.3, states.1.3, states.1.2);
    k.0.3.3.view().to_hbm_view(&mut device.tdma, k_next.0.3.view_mut());
    v.0.3.3.view().to_hbm_view(&mut device.tdma, v_next.0.3.view_mut());

    // The last user's passes run under the ring copies of users 4 to 7.
    let (o, next7) = token_compute(device, &loads7, taps, constants, &mut |device: &mut Device, stage: usize| {
        match stage {
            0 => q.1.0.3.view().to_hbm_view(&mut device.tdma, q_next.1.0.view_mut()),
            1 => k.1.0.3.view().to_hbm_view(&mut device.tdma, k_next.1.0.view_mut()),
            2 => v.1.0.3.view().to_hbm_view(&mut device.tdma, v_next.1.0.view_mut()),
            3 => q.1.1.3.view().to_hbm_view(&mut device.tdma, q_next.1.1.view_mut()),
            4 => k.1.1.3.view().to_hbm_view(&mut device.tdma, k_next.1.1.view_mut()),
            5 => v.1.1.3.view().to_hbm_view(&mut device.tdma, v_next.1.1.view_mut()),
            6 => q.1.2.3.view().to_hbm_view(&mut device.tdma, q_next.1.2.view_mut()),
            7 => k.1.2.3.view().to_hbm_view(&mut device.tdma, k_next.1.2.view_mut()),
            8 => v.1.2.3.view().to_hbm_view(&mut device.tdma, v_next.1.2.view_mut()),
            9 => q.1.3.3.view().to_hbm_view(&mut device.tdma, q_next.1.3.view_mut()),
            10 => k.1.3.3.view().to_hbm_view(&mut device.tdma, k_next.1.3.view_mut()),
            11 => v.1.3.3.view().to_hbm_view(&mut device.tdma, v_next.1.3.view_mut()),
            _ => {}
        }
    });
    drop(loads7);
    keep_row8(device, &o, &mut rows, 7);
    next7.view().to_hbm_view(&mut device.tdma, states.1.3.view_mut());
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 8], 1, m![Kh, Vg, Vc, Chunk / 8 = 1 #{!} 16, Chunk % 8, Vr]>(group),
    );
}

/// [`gdn_tokens4_p`] for sixteen users in one launch: four groups of four, the same pipelining
/// (the first user's 14 loads up front, every other user's loads under the user before it), the
/// outputs landing as rows `0..16` of a slice-major chunk, one store of 16 rows of 8 values,
/// 256 contiguous bytes a slice. The ring copies of users 0 to 11 sit after the state stores of
/// the later users 1 to 14, never all in one place; the copies of users 12 to 15 run under the
/// last user's passes. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens16_p(
    device: &mut Device,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    q: (
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    ),
    k: (
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
        (KeyIn<'_>, KeyIn<'_>, KeyIn<'_>, KeyIn<'_>),
    ),
    v: (
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
        (ValueIn<'_>, ValueIn<'_>, ValueIn<'_>, ValueIn<'_>),
    ),
    ab: (
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
        (&GateInputs, &GateInputs, &GateInputs, &GateInputs),
    ),
    q_next: (
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    ),
    k_next: (
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
        (&mut KeyRow, &mut KeyRow, &mut KeyRow, &mut KeyRow),
    ),
    v_next: (
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
        (&mut ValueRow, &mut ValueRow, &mut ValueRow, &mut ValueRow),
    ),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let q_taps: Dm<KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: Dm<KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: Dm<m![Tap, Vr]> = taps.2.to_dm(&mut device.tdma);
    let shift: Dm<m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf(device, &q_taps);
    let k_taps = taps_vrf(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let taps = (&q_taps, &k_taps, &v_taps);
    let constants = (&shift, &sign, &factor);
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 16, Vr]> = DmTensor::new();

    // User 0's loads up front: nothing runs before them.
    let mut loads0 = TokenLoads::new();
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 0);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 1);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 2);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 3);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 4);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 5);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 6);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 7);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 8);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 9);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 10);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 11);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 12);
    token_load(device, &mut loads0, (q.0.0, k.0.0, v.0.0), ab.0.0, &*states.0.0, 13);

    // Each user's passes run under the next user's loads; the state's store follows, then the
    // ring copies of the users before it, spread over the later users' stores.
    gdn_tok_step!(device, taps, constants, rows, keep_row16, 0, loads0, loads1,
        (q.0.1, k.0.1, v.0.1), ab.0.1, states.0.1, states.0.0);

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 1, loads1, loads2,
        (q.0.2, k.0.2, v.0.2), ab.0.2, states.0.2, states.0.1);
    q.0.0.3.view().to_hbm_view(&mut device.tdma, q_next.0.0.view_mut());
    k.0.0.3.view().to_hbm_view(&mut device.tdma, k_next.0.0.view_mut());
    v.0.0.3.view().to_hbm_view(&mut device.tdma, v_next.0.0.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 2, loads2, loads3,
        (q.0.3, k.0.3, v.0.3), ab.0.3, states.0.3, states.0.2);
    q.0.1.3.view().to_hbm_view(&mut device.tdma, q_next.0.1.view_mut());
    k.0.1.3.view().to_hbm_view(&mut device.tdma, k_next.0.1.view_mut());
    v.0.1.3.view().to_hbm_view(&mut device.tdma, v_next.0.1.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 3, loads3, loads4,
        (q.1.0, k.1.0, v.1.0), ab.1.0, states.1.0, states.0.3);
    q.0.2.3.view().to_hbm_view(&mut device.tdma, q_next.0.2.view_mut());
    k.0.2.3.view().to_hbm_view(&mut device.tdma, k_next.0.2.view_mut());
    v.0.2.3.view().to_hbm_view(&mut device.tdma, v_next.0.2.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 4, loads4, loads5,
        (q.1.1, k.1.1, v.1.1), ab.1.1, states.1.1, states.1.0);
    q.0.3.3.view().to_hbm_view(&mut device.tdma, q_next.0.3.view_mut());
    k.0.3.3.view().to_hbm_view(&mut device.tdma, k_next.0.3.view_mut());
    v.0.3.3.view().to_hbm_view(&mut device.tdma, v_next.0.3.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 5, loads5, loads6,
        (q.1.2, k.1.2, v.1.2), ab.1.2, states.1.2, states.1.1);
    q.1.0.3.view().to_hbm_view(&mut device.tdma, q_next.1.0.view_mut());
    k.1.0.3.view().to_hbm_view(&mut device.tdma, k_next.1.0.view_mut());
    v.1.0.3.view().to_hbm_view(&mut device.tdma, v_next.1.0.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 6, loads6, loads7,
        (q.1.3, k.1.3, v.1.3), ab.1.3, states.1.3, states.1.2);
    q.1.1.3.view().to_hbm_view(&mut device.tdma, q_next.1.1.view_mut());
    k.1.1.3.view().to_hbm_view(&mut device.tdma, k_next.1.1.view_mut());
    v.1.1.3.view().to_hbm_view(&mut device.tdma, v_next.1.1.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 7, loads7, loads8,
        (q.2.0, k.2.0, v.2.0), ab.2.0, states.2.0, states.1.3);
    q.1.2.3.view().to_hbm_view(&mut device.tdma, q_next.1.2.view_mut());
    k.1.2.3.view().to_hbm_view(&mut device.tdma, k_next.1.2.view_mut());
    v.1.2.3.view().to_hbm_view(&mut device.tdma, v_next.1.2.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 8, loads8, loads9,
        (q.2.1, k.2.1, v.2.1), ab.2.1, states.2.1, states.2.0);
    q.1.3.3.view().to_hbm_view(&mut device.tdma, q_next.1.3.view_mut());
    k.1.3.3.view().to_hbm_view(&mut device.tdma, k_next.1.3.view_mut());
    v.1.3.3.view().to_hbm_view(&mut device.tdma, v_next.1.3.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 9, loads9, loads10,
        (q.2.2, k.2.2, v.2.2), ab.2.2, states.2.2, states.2.1);
    q.2.0.3.view().to_hbm_view(&mut device.tdma, q_next.2.0.view_mut());
    k.2.0.3.view().to_hbm_view(&mut device.tdma, k_next.2.0.view_mut());
    v.2.0.3.view().to_hbm_view(&mut device.tdma, v_next.2.0.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 10, loads10, loads11,
        (q.2.3, k.2.3, v.2.3), ab.2.3, states.2.3, states.2.2);
    q.2.1.3.view().to_hbm_view(&mut device.tdma, q_next.2.1.view_mut());
    k.2.1.3.view().to_hbm_view(&mut device.tdma, k_next.2.1.view_mut());
    v.2.1.3.view().to_hbm_view(&mut device.tdma, v_next.2.1.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 11, loads11, loads12,
        (q.3.0, k.3.0, v.3.0), ab.3.0, states.3.0, states.2.3);
    q.2.2.3.view().to_hbm_view(&mut device.tdma, q_next.2.2.view_mut());
    k.2.2.3.view().to_hbm_view(&mut device.tdma, k_next.2.2.view_mut());
    v.2.2.3.view().to_hbm_view(&mut device.tdma, v_next.2.2.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 12, loads12, loads13,
        (q.3.1, k.3.1, v.3.1), ab.3.1, states.3.1, states.3.0);
    q.2.3.3.view().to_hbm_view(&mut device.tdma, q_next.2.3.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 13, loads13, loads14,
        (q.3.2, k.3.2, v.3.2), ab.3.2, states.3.2, states.3.1);
    k.2.3.3.view().to_hbm_view(&mut device.tdma, k_next.2.3.view_mut());

    gdn_tok_step!(device, taps, constants, rows, keep_row16, 14, loads14, loads15,
        (q.3.3, k.3.3, v.3.3), ab.3.3, states.3.3, states.3.2);
    v.2.3.3.view().to_hbm_view(&mut device.tdma, v_next.2.3.view_mut());

    // The last user's passes run under the ring copies of users 12 to 15.
    let (o, next15) = token_compute(device, &loads15, taps, constants, &mut |device: &mut Device, stage: usize| {
        match stage {
            0 => q.3.0.3.view().to_hbm_view(&mut device.tdma, q_next.3.0.view_mut()),
            1 => k.3.0.3.view().to_hbm_view(&mut device.tdma, k_next.3.0.view_mut()),
            2 => v.3.0.3.view().to_hbm_view(&mut device.tdma, v_next.3.0.view_mut()),
            3 => q.3.1.3.view().to_hbm_view(&mut device.tdma, q_next.3.1.view_mut()),
            4 => k.3.1.3.view().to_hbm_view(&mut device.tdma, k_next.3.1.view_mut()),
            5 => v.3.1.3.view().to_hbm_view(&mut device.tdma, v_next.3.1.view_mut()),
            6 => q.3.2.3.view().to_hbm_view(&mut device.tdma, q_next.3.2.view_mut()),
            7 => k.3.2.3.view().to_hbm_view(&mut device.tdma, k_next.3.2.view_mut()),
            8 => v.3.2.3.view().to_hbm_view(&mut device.tdma, v_next.3.2.view_mut()),
            9 => q.3.3.3.view().to_hbm_view(&mut device.tdma, q_next.3.3.view_mut()),
            10 => k.3.3.3.view().to_hbm_view(&mut device.tdma, k_next.3.3.view_mut()),
            11 => v.3.3.3.view().to_hbm_view(&mut device.tdma, v_next.3.3.view_mut()),
            _ => {}
        }
    });
    drop(loads15);
    keep_row16(device, &o, &mut rows, 15);
    next15.view().to_hbm_view(&mut device.tdma, states.3.3.view_mut());
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 16], 1, m![Kh, Vg, Vc, Chunk / 16 = 1 #{!} 8, Chunk % 16, Vr]>(0),
    );
}

fn taps_vrf(device: &mut Device, taps: &Dm<KeyWindow>) -> Vrf<KeyWindow> {
    device
        .sub
        .begin(taps.view())
        .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .to_vrf()
}

fn keep_row(
    device: &mut Device,
    o: &DmTensor<bf16, Chip, Cl, Sl, m![Vr]>,
    rows: &mut DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 4, Vr]>,
    u: usize,
) {
    device
        .main
        .begin(o.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit_view(rows.view_mut().tile::<m![Chunk % 4], 1, m![Chunk % 4 = 1 #{!} 4, Vr]>(u));
}

/// [`keep_row`] with the rows of eight users: row `u` of `Chunk % 8`.
fn keep_row8(
    device: &mut Device,
    o: &DmTensor<bf16, Chip, Cl, Sl, m![Vr]>,
    rows: &mut DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 8, Vr]>,
    u: usize,
) {
    device
        .main
        .begin(o.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit_view(rows.view_mut().tile::<m![Chunk % 8], 1, m![Chunk % 8 = 1 #{!} 8, Vr]>(u));
}

/// [`keep_row`] with the rows of sixteen users: row `u` of `Chunk % 16`.
fn keep_row16(
    device: &mut Device,
    o: &DmTensor<bf16, Chip, Cl, Sl, m![Vr]>,
    rows: &mut DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 16, Vr]>,
    u: usize,
) {
    device
        .main
        .begin(o.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit_view(rows.view_mut().tile::<m![Chunk % 16], 1, m![Chunk % 16 = 1 #{!} 16, Vr]>(u));
}

/// One gated delta-net layer's weights in the kernel's forms.
pub struct GdnWeights {
    pub q_taps: KeyTaps,
    pub k_taps: KeyTaps,
    pub v_taps: ValueTaps,
    /// The conv taps rotated for the four phases, for [`super::qwen4_prep8::gdn_prep_rows_b16_s9`];
    /// built from the taps above by [`super::qwen4_prep8::rotated_key_taps`] and
    /// [`super::qwen4_prep8::rotated_value_taps`].
    pub q_rtaps: super::qwen4_prep8::RotKeyTaps,
    pub k_rtaps: super::qwen4_prep8::RotKeyTaps,
    pub v_rtaps: super::qwen4_prep8::RotValueTaps,
    pub shift: GateConstants,
    pub sign: GateConstants,
    pub factor: GateConstants,
    /// The constant tables of the 32-token recurrence.
    pub masks: super::qwen4_gdn_block::BlockMasks,
}

/// One sequence's state for one gated delta-net layer: the recurrence and the conv ring.
pub struct GdnSequence {
    pub state: State,
    pub q: [KeyRow; 4],
    pub k: [KeyRow; 4],
    pub v: [ValueRow; 4],
    /// Tokens seen; the next token's rows go to slot `seen % 4`.
    pub seen: usize,
    groups: [HbmScalar<usize>; 4],
    /// The last chunk wrote its last three rows ahead of the next chunk's rows instead of into the ring, which is
    /// stale until a chunk without a next one: the next chunk must be the one it was told of.
    history_ahead: bool,
}

/// A copy of a [`GdnSequence`]'s device state on the host (checks only).
pub struct GdnSnapshot {
    state: Vec<f32>,
    q: Vec<Vec<bf16>>,
    k: Vec<Vec<bf16>>,
    v: Vec<Vec<bf16>>,
    seen: usize,
}

impl GdnSnapshot {
    pub fn state(&self) -> &[f32] {
        &self.state
    }
    pub fn state_bits(&self) -> Vec<u32> {
        self.state.iter().map(|x| x.to_bits()).collect()
    }
    pub fn ring_equal(&self, other: &Self) -> bool {
        let bits =
            |v: &Vec<Vec<bf16>>| -> Vec<u16> { v.iter().flatten().map(|x| x.to_bits()).collect() };
        bits(&self.q) == bits(&other.q)
            && bits(&self.k) == bits(&other.k)
            && bits(&self.v) == bits(&other.v)
            && self.seen == other.seen
    }
}

impl GdnSequence {
    /// The state, the conv ring and `seen`, copied to the host.
    pub async fn snapshot(&self, device: &mut Device) -> io::Result<GdnSnapshot> {
        let state = self
            .state
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec();
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for slot in 0..4 {
            q.push(
                self.q[slot]
                    .to_host::<m![Kh, Kd]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec(),
            );
            k.push(
                self.k[slot]
                    .to_host::<m![Kh, Kd]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec(),
            );
            v.push(
                self.v[slot]
                    .to_host::<m![Kh, Vg, Vc, Vr]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec(),
            );
        }
        Ok(GdnSnapshot {
            state,
            q,
            k,
            v,
            seen: self.seen,
        })
    }

    /// Puts a [`GdnSnapshot`] back.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub async fn restore(&mut self, device: &mut Device, snap: &GdnSnapshot) -> io::Result<()> {
        self.state = put_as(device, snap.state.clone()).await?;
        for slot in 0..4 {
            self.q[slot] = put_as(device, snap.q[slot].clone()).await?;
            self.k[slot] = put_as(device, snap.k[slot].clone()).await?;
            self.v[slot] = put_as(device, snap.v[slot].clone()).await?;
        }
        self.seen = snap.seen;
        self.history_ahead = false;
        Ok(())
    }
}

async fn put_as<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    if values.len() != A::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected {} values, not {}", A::SIZE, values.len()),
        ));
    }
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

impl GdnWeights {
    /// The weights from host values in the kernel's layouts: taps [Kh, Kd/16, Tap, Kd%16] (q, k),
    /// [Kh, Vg, Vc, Tap, Vr] (v); gate constants [Kh, Vg, Gab].
    pub async fn new(
        device: &mut Device,
        q_taps: Vec<f32>,
        k_taps: Vec<f32>,
        v_taps: Vec<f32>,
        shift: Vec<f32>,
        sign: Vec<f32>,
        factor: Vec<f32>,
    ) -> io::Result<Self> {
        let q_rtaps = super::qwen4_prep8::rotated_key_taps(&q_taps);
        let k_rtaps = super::qwen4_prep8::rotated_key_taps(&k_taps);
        let v_rtaps = super::qwen4_prep8::rotated_value_taps(&v_taps);
        Ok(Self {
            q_taps: put_as(device, q_taps).await?,
            k_taps: put_as(device, k_taps).await?,
            v_taps: put_as(device, v_taps).await?,
            q_rtaps: put_as(device, q_rtaps).await?,
            k_rtaps: put_as(device, k_rtaps).await?,
            v_rtaps: put_as(device, v_rtaps).await?,
            shift: put_as(device, shift).await?,
            sign: put_as(device, sign).await?,
            factor: put_as(device, factor).await?,
            masks: put_as(device, super::qwen4_gdn_block::block_masks()).await?,
        })
    }
}

impl GdnSequence {
    /// A fresh sequence: zero state and history.
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let mut arena = super::qwen4_arena::Arena::new(device, Self::BYTES)?;
        Self::new_in(device, &mut arena).await
    }

    /// The bytes [`Self::new_in`] takes of an arena.
    pub const BYTES: usize = 4 * (2048 * 2 + 2048 * 2 + 4096 * 2) + 2 * 16 * 16 * 128 * 8 * 4;

    /// A fresh sequence in ranges of `arena`.
    pub async fn new_in(
        device: &mut Device,
        arena: &mut super::qwen4_arena::Arena,
    ) -> io::Result<Self> {
        let zeros = |n| vec![bf16::from_f32(0.0); n];
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        for _ in 0..4 {
            q.push(arena.put::<bf16, m![Kh, Kd]>(device, zeros(2048)).await?);
            k.push(arena.put::<bf16, m![Kh, Kd]>(device, zeros(2048)).await?);
            v.push(
                arena
                    .put::<bf16, m![Kh, Vg, Vc, Vr]>(device, zeros(4096))
                    .await?,
            );
        }
        let state = arena
            .put(device, vec![0.0f32; 2 * 16 * 16 * 128 * 8])
            .await?;
        let mut groups = Vec::new();
        for group in 0..4 {
            groups.push(
                HbmScalar::from_host(group, &mut device.pdma)
                    .await
                    .map_err(io::Error::other)?,
            );
        }
        Ok(Self {
            state,
            q: as_array(q),
            k: as_array(k),
            v: as_array(v),
            seen: 0,
            groups: as_array(groups),
            history_ahead: false,
        })
    }

    /// The recurrent state, in the step's layout.
    pub async fn state(&self, device: &mut Device) -> io::Result<Vec<f32>> {
        let host = (self
            .state
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma))
        .await
        .map_err(io::Error::other)?;
        Ok(host.into_vec())
    }

    /// One token from its projected rows (BF16: q, k [Kh, Kd], v [Kh, Vg, Vc, Vr], a/b
    /// [Kh, Vg, Gab]); returns o in v's order.
    pub async fn token(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        q: Vec<bf16>,
        k: Vec<bf16>,
        v: Vec<bf16>,
        ab: Vec<bf16>,
    ) -> io::Result<Vec<bf16>> {
        let q: KeyRow = put_as(device, q).await?;
        let k: KeyRow = put_as(device, k).await?;
        let v: ValueRow = put_as(device, v).await?;
        let ab: GateInputs = put_as(device, ab).await?;
        let t = std::time::Instant::now();
        let o = self.launch(device, weights, &q, &k, &v, &ab).await?;
        super::qwen4_profile::record("gdn.launch", t);
        let host = (o.to_host::<m![Kh, Vg, Vc, Vr]>(&mut device.pdma))
            .await
            .map_err(io::Error::other)?;
        Ok(host.into_vec())
    }

    /// Submits the token whose projections are in HBM: `qkv` the `in_proj_qkv` row (q, k, v in
    /// this kernel's layouts, in order), `ab` the gate inputs, the output into `out`.
    pub fn submit_token(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        qkv: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let part = |range: std::ops::Range<usize>| qkv.alias(range).map_err(io::Error::other);
        let q: KeyRow = HbmTensor::try_from(part(0..4096)?).map_err(io::Error::other)?;
        let k: KeyRow = HbmTensor::try_from(part(4096..8192)?).map_err(io::Error::other)?;
        let v: ValueRow = HbmTensor::try_from(part(8192..16384)?).map_err(io::Error::other)?;
        let ab: GateInputs = super::qwen4_arena::tensor(ab)?;
        let mut o: Output = super::qwen4_arena::tensor(out)?;
        let at = self.seen % 4;
        let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
        let (q_next, q_hist) = split(&mut self.q, at, order);
        let (k_next, k_hist) = split(&mut self.k, at, order);
        let (v_next, v_hist) = split(&mut self.v, at, order);
        work.push(super::qwen4_arena::pending(
            launch(
                gdn_token,
                (
                    &mut *device,
                    &mut self.state,
                    &q,
                    &k,
                    &v,
                    &ab,
                    q_hist[0],
                    q_hist[1],
                    q_hist[2],
                    k_hist[0],
                    k_hist[1],
                    k_hist[2],
                    v_hist[0],
                    v_hist[1],
                    v_hist[2],
                    q_next,
                    k_next,
                    v_next,
                    &weights.q_taps,
                    &weights.k_taps,
                    &weights.v_taps,
                    &weights.shift,
                    &weights.sign,
                    &weights.factor,
                ),
            )
            .output(&mut o)
            .submit(),
        ));
        self.seen += 1;
        Ok(())
    }

    /// Submits [`copy_sequence`] from `src` into this sequence without waiting; the caller
    /// awaits the returned [`super::qwen4_arena::Pending`]. Sets `seen` to `src`'s.
    pub fn submit_copy_from(
        &mut self,
        device: &mut Device,
        src: &GdnSequence,
    ) -> io::Result<super::qwen4_arena::Pending> {
        if src.history_ahead {
            return Err(io::Error::other("the source's conv ring is stale: its last chunk was told of a next one"));
        }
        self.seen = src.seen;
        self.history_ahead = false;
        let [q0, q1, q2, q3] = &mut self.q;
        let [k0, k1, k2, k3] = &mut self.k;
        let [v0, v1, v2, v3] = &mut self.v;
        Ok(super::qwen4_arena::pending(
            launch(
                copy_sequence,
                (
                    &mut *device,
                    (
                        &src.state,
                        [&src.q[0], &src.q[1], &src.q[2], &src.q[3]],
                        [&src.k[0], &src.k[1], &src.k[2], &src.k[3]],
                        [&src.v[0], &src.v[1], &src.v[2], &src.v[3]],
                    ),
                    (
                        &mut self.state,
                        [q0, q1, q2, q3],
                        [k0, k1, k2, k3],
                        [v0, v1, v2, v3],
                    ),
                ),
            )
            .submit(),
        ))
    }

    /// The token whose projected rows are in HBM.
    pub async fn launch(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        q: &KeyRow,
        k: &KeyRow,
        v: &ValueRow,
        ab: &GateInputs,
    ) -> io::Result<Output> {
        let at = self.seen % 4;
        let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
        let (q_next, q_hist) = split(&mut self.q, at, order);
        let (k_next, k_hist) = split(&mut self.k, at, order);
        let (v_next, v_hist) = split(&mut self.v, at, order);
        let o = (launch(
            gdn_token,
            (
                &mut *device,
                &mut self.state,
                q,
                k,
                v,
                ab,
                q_hist[0],
                q_hist[1],
                q_hist[2],
                k_hist[0],
                k_hist[1],
                k_hist[2],
                v_hist[0],
                v_hist[1],
                v_hist[2],
                q_next,
                k_next,
                v_next,
                &weights.q_taps,
                &weights.k_taps,
                &weights.v_taps,
                &weights.shift,
                &weights.sign,
                &weights.factor,
            ),
        ))
        .await
        .map_err(io::Error::other)?;
        self.seen += 1;
        Ok(o)
    }
}

/// The batched decode step's GDN users: the four group indices [`gdn_tokens4`] writes its rows
/// against, and spare sequences that pad a group the batch does not fill.
pub struct GdnUsers {
    groups: [HbmScalar<usize>; 4],
    spares: [GdnSequence; 3],
}

impl GdnUsers {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let mut groups = Vec::new();
        for group in 0..4 {
            groups.push(
                HbmScalar::from_host(group, &mut device.pdma)
                    .await
                    .map_err(io::Error::other)?,
            );
        }
        let mut spares = Vec::new();
        for _ in 0..3 {
            spares.push(GdnSequence::new(device).await?);
        }
        Ok(Self {
            groups: as_array(groups),
            spares: spares.try_into().unwrap_or_else(|_| unreachable!("three spares")),
        })
    }
}

/// `QWEN4_TOKENS4P=0`: [`gdn_tokens4`] instead of [`gdn_tokens4_p`]. Read once.
fn tokens4_p() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_TOKENS4P").map_or(true, |v| v != "0"))
}

/// `QWEN4_TOKENS16P=0`: the wide kernels off, [`gdn_tokens4_p`] on. Read once.
fn tokens16p() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    *ON.get_or_init(|| std::env::var("QWEN4_TOKENS16P").map_or(true, |v| v != "0"))
}

/// The decode step's kernels. [`TokenKernels::Four`] runs [`gdn_tokens4`] per group of four,
/// [`TokenKernels::FourOverlapped`] [`gdn_tokens4_p`], and [`TokenKernels::Wide`] the widest of
/// [`gdn_tokens8_p`], [`gdn_tokens16_p`] and [`gdn_tokens4_p`] the batch's groups of four fill.
#[derive(Clone, Copy, PartialEq)]
pub enum TokenKernels {
    Four,
    FourOverlapped,
    Wide,
}

/// One user's inputs for a tokens kernel launch: the three history rows of its q, k and v rings,
/// oldest first, the next ring slot of each, the projected rows and gate inputs (owners of their
/// bytes, from the row buffers), the state and `seen`, which the launch site advances by one
/// after its submit.
struct UserIn<'a> {
    q_hist: [&'a KeyRow; 3],
    k_hist: [&'a KeyRow; 3],
    v_hist: [&'a ValueRow; 3],
    q_next: &'a mut KeyRow,
    k_next: &'a mut KeyRow,
    v_next: &'a mut ValueRow,
    q: KeyRow,
    k: KeyRow,
    v: ValueRow,
    ab: GateInputs,
    state: &'a mut State,
    seen: &'a mut usize,
}

/// One user as a [`UserIn`]: the ring split the batched submit does per sequence, the current
/// rows from the row buffers.
fn prepare_user<'a>(
    sequence: &'a mut GdnSequence,
    (q, k, v): (KeyRow, KeyRow, ValueRow),
    ab: GateInputs,
) -> UserIn<'a> {
    let at = sequence.seen % 4;
    let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
    let (q_next, q_hist) = split(&mut sequence.q, at, order);
    let (k_next, k_hist) = split(&mut sequence.k, at, order);
    let (v_next, v_hist) = split(&mut sequence.v, at, order);
    UserIn {
        q_hist,
        k_hist,
        v_hist,
        q_next,
        k_next,
        v_next,
        q,
        k,
        v,
        ab,
        state: &mut sequence.state,
        seen: &mut sequence.seen,
    }
}

/// One decode step's tokens of 1 to 16 users (row `4 g + u` of `qkv` and `ab` is user
/// `4 g + u`'s, padding rows included), the outputs landing as rows `0..4 * groups` of `out`, the
/// whole [`OutputChunkT`], in the kernels [`submit_tokens4`] picks from the environment. A group
/// the batch does not fill takes distinct spares; every sequence used, spares included, advances
/// its `seen`.
#[allow(clippy::too_many_arguments)]
pub fn submit_tokens4(
    device: &mut Device,
    weights: &GdnWeights,
    users: &mut GdnUsers,
    sequences: &mut [&mut GdnSequence],
    qkv: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &furiosa_opt_std::runtime::HbmBuffer,
    out: &furiosa_opt_std::runtime::HbmBuffer,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    let kernels = if !tokens4_p() {
        TokenKernels::Four
    } else if !tokens16p() {
        TokenKernels::FourOverlapped
    } else {
        TokenKernels::Wide
    };
    submit_tokens4_with(kernels, device, weights, users, sequences, qkv, ab, out, work)
}

/// [`submit_tokens4`] with the kernels chosen. [`TokenKernels::Four`] runs [`gdn_tokens4`] and
/// [`TokenKernels::FourOverlapped`] [`gdn_tokens4_p`], which puts the next user's loads under the
/// current user's passes, per group of four. [`TokenKernels::Wide`] runs one launch per the
/// batch's groups of four: sixteen users one [`gdn_tokens16_p`], twelve a [`gdn_tokens8_p`] for
/// users 0 to 7 and a [`gdn_tokens4_p`] for users 8 to 11, eight one [`gdn_tokens8_p`], four one
/// [`gdn_tokens4_p`].
#[allow(clippy::too_many_arguments)]
fn submit_tokens4_with(
    kernels: TokenKernels,
    device: &mut Device,
    weights: &GdnWeights,
    users: &mut GdnUsers,
    sequences: &mut [&mut GdnSequence],
    qkv: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &furiosa_opt_std::runtime::HbmBuffer,
    out: &furiosa_opt_std::runtime::HbmBuffer,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    if sequences.is_empty() || sequences.len() > 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a batch is 1 to 16 users",
        ));
    }
    let mut o: OutputChunkT = super::qwen4_arena::tensor(out)?;
    let rows = |u: usize| -> io::Result<(KeyRow, KeyRow, ValueRow)> {
        let row = qkv.alias(u * QKV_ROW..(u + 1) * QKV_ROW).map_err(io::Error::other)?;
        let part = |range: std::ops::Range<usize>| row.alias(range).map_err(io::Error::other);
        Ok((
            HbmTensor::try_from(part(0..4096)?).map_err(io::Error::other)?,
            HbmTensor::try_from(part(4096..8192)?).map_err(io::Error::other)?,
            HbmTensor::try_from(part(8192..16384)?).map_err(io::Error::other)?,
        ))
    };
    let gates = |u: usize| -> io::Result<GateInputs> {
        let row = ab.alias(u * 512..(u + 1) * 512).map_err(io::Error::other)?;
        Ok(super::qwen4_arena::tensor(&row)?)
    };
    // Every row of every group of four: the batch's sequences from row 0, then distinct spares
    // (at most three are ever needed). One iterator over the sequences and the spares, so the
    // rows' sequences are borrowed one after the other and stay disjoint.
    let n_rows = sequences.len().div_ceil(4) * 4;
    let mut seqs = sequences
        .iter_mut()
        .map(|s| &mut **s)
        .chain(users.spares.iter_mut());
    let mut rest = Vec::with_capacity(n_rows);
    for u in 0..n_rows {
        let (q, k, v) = rows(u)?;
        let gate = gates(u)?;
        let sequence = seqs
            .next()
            .unwrap_or_else(|| unreachable!("the sequences and spares cover every row"));
        rest.push(prepare_user(sequence, (q, k, v), gate));
    }
    match kernels {
        TokenKernels::Four | TokenKernels::FourOverlapped => {
            for g in 0..n_rows / 4 {
                let [u0, u1, u2, u3] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    &users.groups[g],
                    (u0.state, u1.state, u2.state, u3.state),
                    (
                        (u0.q_hist[0], u0.q_hist[1], u0.q_hist[2], &u0.q),
                        (u1.q_hist[0], u1.q_hist[1], u1.q_hist[2], &u1.q),
                        (u2.q_hist[0], u2.q_hist[1], u2.q_hist[2], &u2.q),
                        (u3.q_hist[0], u3.q_hist[1], u3.q_hist[2], &u3.q),
                    ),
                    (
                        (u0.k_hist[0], u0.k_hist[1], u0.k_hist[2], &u0.k),
                        (u1.k_hist[0], u1.k_hist[1], u1.k_hist[2], &u1.k),
                        (u2.k_hist[0], u2.k_hist[1], u2.k_hist[2], &u2.k),
                        (u3.k_hist[0], u3.k_hist[1], u3.k_hist[2], &u3.k),
                    ),
                    (
                        (u0.v_hist[0], u0.v_hist[1], u0.v_hist[2], &u0.v),
                        (u1.v_hist[0], u1.v_hist[1], u1.v_hist[2], &u1.v),
                        (u2.v_hist[0], u2.v_hist[1], u2.v_hist[2], &u2.v),
                        (u3.v_hist[0], u3.v_hist[1], u3.v_hist[2], &u3.v),
                    ),
                    (&u0.ab, &u1.ab, &u2.ab, &u3.ab),
                    (u0.q_next, u1.q_next, u2.q_next, u3.q_next),
                    (u0.k_next, u1.k_next, u2.k_next, u3.k_next),
                    (u0.v_next, u1.v_next, u2.v_next, u3.v_next),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(
                    if kernels == TokenKernels::FourOverlapped {
                        launch(gdn_tokens4_p, args).submit()
                    } else {
                        launch(gdn_tokens4, args).submit()
                    },
                ));
                *u0.seen += 1;
                *u1.seen += 1;
                *u2.seen += 1;
                *u3.seen += 1;
            }
        }
        TokenKernels::Wide => match n_rows / 4 {
            // Sixteen users: one `gdn_tokens16_p`, rows 0 to 16.
            4 => {
                let [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    (
                        (u0.state, u1.state, u2.state, u3.state),
                        (u4.state, u5.state, u6.state, u7.state),
                        (u8.state, u9.state, u10.state, u11.state),
                        (u12.state, u13.state, u14.state, u15.state),
                    ),
                    (
                        (
                            (u0.q_hist[0], u0.q_hist[1], u0.q_hist[2], &u0.q),
                            (u1.q_hist[0], u1.q_hist[1], u1.q_hist[2], &u1.q),
                            (u2.q_hist[0], u2.q_hist[1], u2.q_hist[2], &u2.q),
                            (u3.q_hist[0], u3.q_hist[1], u3.q_hist[2], &u3.q),
                        ),
                        (
                            (u4.q_hist[0], u4.q_hist[1], u4.q_hist[2], &u4.q),
                            (u5.q_hist[0], u5.q_hist[1], u5.q_hist[2], &u5.q),
                            (u6.q_hist[0], u6.q_hist[1], u6.q_hist[2], &u6.q),
                            (u7.q_hist[0], u7.q_hist[1], u7.q_hist[2], &u7.q),
                        ),
                        (
                            (u8.q_hist[0], u8.q_hist[1], u8.q_hist[2], &u8.q),
                            (u9.q_hist[0], u9.q_hist[1], u9.q_hist[2], &u9.q),
                            (u10.q_hist[0], u10.q_hist[1], u10.q_hist[2], &u10.q),
                            (u11.q_hist[0], u11.q_hist[1], u11.q_hist[2], &u11.q),
                        ),
                        (
                            (u12.q_hist[0], u12.q_hist[1], u12.q_hist[2], &u12.q),
                            (u13.q_hist[0], u13.q_hist[1], u13.q_hist[2], &u13.q),
                            (u14.q_hist[0], u14.q_hist[1], u14.q_hist[2], &u14.q),
                            (u15.q_hist[0], u15.q_hist[1], u15.q_hist[2], &u15.q),
                        ),
                    ),
                    (
                        (
                            (u0.k_hist[0], u0.k_hist[1], u0.k_hist[2], &u0.k),
                            (u1.k_hist[0], u1.k_hist[1], u1.k_hist[2], &u1.k),
                            (u2.k_hist[0], u2.k_hist[1], u2.k_hist[2], &u2.k),
                            (u3.k_hist[0], u3.k_hist[1], u3.k_hist[2], &u3.k),
                        ),
                        (
                            (u4.k_hist[0], u4.k_hist[1], u4.k_hist[2], &u4.k),
                            (u5.k_hist[0], u5.k_hist[1], u5.k_hist[2], &u5.k),
                            (u6.k_hist[0], u6.k_hist[1], u6.k_hist[2], &u6.k),
                            (u7.k_hist[0], u7.k_hist[1], u7.k_hist[2], &u7.k),
                        ),
                        (
                            (u8.k_hist[0], u8.k_hist[1], u8.k_hist[2], &u8.k),
                            (u9.k_hist[0], u9.k_hist[1], u9.k_hist[2], &u9.k),
                            (u10.k_hist[0], u10.k_hist[1], u10.k_hist[2], &u10.k),
                            (u11.k_hist[0], u11.k_hist[1], u11.k_hist[2], &u11.k),
                        ),
                        (
                            (u12.k_hist[0], u12.k_hist[1], u12.k_hist[2], &u12.k),
                            (u13.k_hist[0], u13.k_hist[1], u13.k_hist[2], &u13.k),
                            (u14.k_hist[0], u14.k_hist[1], u14.k_hist[2], &u14.k),
                            (u15.k_hist[0], u15.k_hist[1], u15.k_hist[2], &u15.k),
                        ),
                    ),
                    (
                        (
                            (u0.v_hist[0], u0.v_hist[1], u0.v_hist[2], &u0.v),
                            (u1.v_hist[0], u1.v_hist[1], u1.v_hist[2], &u1.v),
                            (u2.v_hist[0], u2.v_hist[1], u2.v_hist[2], &u2.v),
                            (u3.v_hist[0], u3.v_hist[1], u3.v_hist[2], &u3.v),
                        ),
                        (
                            (u4.v_hist[0], u4.v_hist[1], u4.v_hist[2], &u4.v),
                            (u5.v_hist[0], u5.v_hist[1], u5.v_hist[2], &u5.v),
                            (u6.v_hist[0], u6.v_hist[1], u6.v_hist[2], &u6.v),
                            (u7.v_hist[0], u7.v_hist[1], u7.v_hist[2], &u7.v),
                        ),
                        (
                            (u8.v_hist[0], u8.v_hist[1], u8.v_hist[2], &u8.v),
                            (u9.v_hist[0], u9.v_hist[1], u9.v_hist[2], &u9.v),
                            (u10.v_hist[0], u10.v_hist[1], u10.v_hist[2], &u10.v),
                            (u11.v_hist[0], u11.v_hist[1], u11.v_hist[2], &u11.v),
                        ),
                        (
                            (u12.v_hist[0], u12.v_hist[1], u12.v_hist[2], &u12.v),
                            (u13.v_hist[0], u13.v_hist[1], u13.v_hist[2], &u13.v),
                            (u14.v_hist[0], u14.v_hist[1], u14.v_hist[2], &u14.v),
                            (u15.v_hist[0], u15.v_hist[1], u15.v_hist[2], &u15.v),
                        ),
                    ),
                    (
                        (&u0.ab, &u1.ab, &u2.ab, &u3.ab),
                        (&u4.ab, &u5.ab, &u6.ab, &u7.ab),
                        (&u8.ab, &u9.ab, &u10.ab, &u11.ab),
                        (&u12.ab, &u13.ab, &u14.ab, &u15.ab),
                    ),
                    (
                        (u0.q_next, u1.q_next, u2.q_next, u3.q_next),
                        (u4.q_next, u5.q_next, u6.q_next, u7.q_next),
                        (u8.q_next, u9.q_next, u10.q_next, u11.q_next),
                        (u12.q_next, u13.q_next, u14.q_next, u15.q_next),
                    ),
                    (
                        (u0.k_next, u1.k_next, u2.k_next, u3.k_next),
                        (u4.k_next, u5.k_next, u6.k_next, u7.k_next),
                        (u8.k_next, u9.k_next, u10.k_next, u11.k_next),
                        (u12.k_next, u13.k_next, u14.k_next, u15.k_next),
                    ),
                    (
                        (u0.v_next, u1.v_next, u2.v_next, u3.v_next),
                        (u4.v_next, u5.v_next, u6.v_next, u7.v_next),
                        (u8.v_next, u9.v_next, u10.v_next, u11.v_next),
                        (u12.v_next, u13.v_next, u14.v_next, u15.v_next),
                    ),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(launch(gdn_tokens16_p, args).submit()));
                *u0.seen += 1;
                *u1.seen += 1;
                *u2.seen += 1;
                *u3.seen += 1;
                *u4.seen += 1;
                *u5.seen += 1;
                *u6.seen += 1;
                *u7.seen += 1;
                *u8.seen += 1;
                *u9.seen += 1;
                *u10.seen += 1;
                *u11.seen += 1;
                *u12.seen += 1;
                *u13.seen += 1;
                *u14.seen += 1;
                *u15.seen += 1;
            }
            // Twelve users: users 0 to 7 in one `gdn_tokens8_p` (rows 0 to 8), users 8 to 11 in a
            // `gdn_tokens4_p` (rows 8 to 12, group 2).
            3 => {
                let [u0, u1, u2, u3, u4, u5, u6, u7] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    &users.groups[0],
                    (
                        (u0.state, u1.state, u2.state, u3.state),
                        (u4.state, u5.state, u6.state, u7.state),
                    ),
                    (
                        (
                            (u0.q_hist[0], u0.q_hist[1], u0.q_hist[2], &u0.q),
                            (u1.q_hist[0], u1.q_hist[1], u1.q_hist[2], &u1.q),
                            (u2.q_hist[0], u2.q_hist[1], u2.q_hist[2], &u2.q),
                            (u3.q_hist[0], u3.q_hist[1], u3.q_hist[2], &u3.q),
                        ),
                        (
                            (u4.q_hist[0], u4.q_hist[1], u4.q_hist[2], &u4.q),
                            (u5.q_hist[0], u5.q_hist[1], u5.q_hist[2], &u5.q),
                            (u6.q_hist[0], u6.q_hist[1], u6.q_hist[2], &u6.q),
                            (u7.q_hist[0], u7.q_hist[1], u7.q_hist[2], &u7.q),
                        ),
                    ),
                    (
                        (
                            (u0.k_hist[0], u0.k_hist[1], u0.k_hist[2], &u0.k),
                            (u1.k_hist[0], u1.k_hist[1], u1.k_hist[2], &u1.k),
                            (u2.k_hist[0], u2.k_hist[1], u2.k_hist[2], &u2.k),
                            (u3.k_hist[0], u3.k_hist[1], u3.k_hist[2], &u3.k),
                        ),
                        (
                            (u4.k_hist[0], u4.k_hist[1], u4.k_hist[2], &u4.k),
                            (u5.k_hist[0], u5.k_hist[1], u5.k_hist[2], &u5.k),
                            (u6.k_hist[0], u6.k_hist[1], u6.k_hist[2], &u6.k),
                            (u7.k_hist[0], u7.k_hist[1], u7.k_hist[2], &u7.k),
                        ),
                    ),
                    (
                        (
                            (u0.v_hist[0], u0.v_hist[1], u0.v_hist[2], &u0.v),
                            (u1.v_hist[0], u1.v_hist[1], u1.v_hist[2], &u1.v),
                            (u2.v_hist[0], u2.v_hist[1], u2.v_hist[2], &u2.v),
                            (u3.v_hist[0], u3.v_hist[1], u3.v_hist[2], &u3.v),
                        ),
                        (
                            (u4.v_hist[0], u4.v_hist[1], u4.v_hist[2], &u4.v),
                            (u5.v_hist[0], u5.v_hist[1], u5.v_hist[2], &u5.v),
                            (u6.v_hist[0], u6.v_hist[1], u6.v_hist[2], &u6.v),
                            (u7.v_hist[0], u7.v_hist[1], u7.v_hist[2], &u7.v),
                        ),
                    ),
                    (
                        (&u0.ab, &u1.ab, &u2.ab, &u3.ab),
                        (&u4.ab, &u5.ab, &u6.ab, &u7.ab),
                    ),
                    (
                        (u0.q_next, u1.q_next, u2.q_next, u3.q_next),
                        (u4.q_next, u5.q_next, u6.q_next, u7.q_next),
                    ),
                    (
                        (u0.k_next, u1.k_next, u2.k_next, u3.k_next),
                        (u4.k_next, u5.k_next, u6.k_next, u7.k_next),
                    ),
                    (
                        (u0.v_next, u1.v_next, u2.v_next, u3.v_next),
                        (u4.v_next, u5.v_next, u6.v_next, u7.v_next),
                    ),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(launch(gdn_tokens8_p, args).submit()));
                *u0.seen += 1;
                *u1.seen += 1;
                *u2.seen += 1;
                *u3.seen += 1;
                *u4.seen += 1;
                *u5.seen += 1;
                *u6.seen += 1;
                *u7.seen += 1;
                let [u8, u9, u10, u11] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    &users.groups[2],
                    (u8.state, u9.state, u10.state, u11.state),
                    (
                        (u8.q_hist[0], u8.q_hist[1], u8.q_hist[2], &u8.q),
                        (u9.q_hist[0], u9.q_hist[1], u9.q_hist[2], &u9.q),
                        (u10.q_hist[0], u10.q_hist[1], u10.q_hist[2], &u10.q),
                        (u11.q_hist[0], u11.q_hist[1], u11.q_hist[2], &u11.q),
                    ),
                    (
                        (u8.k_hist[0], u8.k_hist[1], u8.k_hist[2], &u8.k),
                        (u9.k_hist[0], u9.k_hist[1], u9.k_hist[2], &u9.k),
                        (u10.k_hist[0], u10.k_hist[1], u10.k_hist[2], &u10.k),
                        (u11.k_hist[0], u11.k_hist[1], u11.k_hist[2], &u11.k),
                    ),
                    (
                        (u8.v_hist[0], u8.v_hist[1], u8.v_hist[2], &u8.v),
                        (u9.v_hist[0], u9.v_hist[1], u9.v_hist[2], &u9.v),
                        (u10.v_hist[0], u10.v_hist[1], u10.v_hist[2], &u10.v),
                        (u11.v_hist[0], u11.v_hist[1], u11.v_hist[2], &u11.v),
                    ),
                    (&u8.ab, &u9.ab, &u10.ab, &u11.ab),
                    (u8.q_next, u9.q_next, u10.q_next, u11.q_next),
                    (u8.k_next, u9.k_next, u10.k_next, u11.k_next),
                    (u8.v_next, u9.v_next, u10.v_next, u11.v_next),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(launch(gdn_tokens4_p, args).submit()));
                *u8.seen += 1;
                *u9.seen += 1;
                *u10.seen += 1;
                *u11.seen += 1;
            }
            // Eight users: one `gdn_tokens8_p`, rows 0 to 8.
            2 => {
                let [u0, u1, u2, u3, u4, u5, u6, u7] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    &users.groups[0],
                    (
                        (u0.state, u1.state, u2.state, u3.state),
                        (u4.state, u5.state, u6.state, u7.state),
                    ),
                    (
                        (
                            (u0.q_hist[0], u0.q_hist[1], u0.q_hist[2], &u0.q),
                            (u1.q_hist[0], u1.q_hist[1], u1.q_hist[2], &u1.q),
                            (u2.q_hist[0], u2.q_hist[1], u2.q_hist[2], &u2.q),
                            (u3.q_hist[0], u3.q_hist[1], u3.q_hist[2], &u3.q),
                        ),
                        (
                            (u4.q_hist[0], u4.q_hist[1], u4.q_hist[2], &u4.q),
                            (u5.q_hist[0], u5.q_hist[1], u5.q_hist[2], &u5.q),
                            (u6.q_hist[0], u6.q_hist[1], u6.q_hist[2], &u6.q),
                            (u7.q_hist[0], u7.q_hist[1], u7.q_hist[2], &u7.q),
                        ),
                    ),
                    (
                        (
                            (u0.k_hist[0], u0.k_hist[1], u0.k_hist[2], &u0.k),
                            (u1.k_hist[0], u1.k_hist[1], u1.k_hist[2], &u1.k),
                            (u2.k_hist[0], u2.k_hist[1], u2.k_hist[2], &u2.k),
                            (u3.k_hist[0], u3.k_hist[1], u3.k_hist[2], &u3.k),
                        ),
                        (
                            (u4.k_hist[0], u4.k_hist[1], u4.k_hist[2], &u4.k),
                            (u5.k_hist[0], u5.k_hist[1], u5.k_hist[2], &u5.k),
                            (u6.k_hist[0], u6.k_hist[1], u6.k_hist[2], &u6.k),
                            (u7.k_hist[0], u7.k_hist[1], u7.k_hist[2], &u7.k),
                        ),
                    ),
                    (
                        (
                            (u0.v_hist[0], u0.v_hist[1], u0.v_hist[2], &u0.v),
                            (u1.v_hist[0], u1.v_hist[1], u1.v_hist[2], &u1.v),
                            (u2.v_hist[0], u2.v_hist[1], u2.v_hist[2], &u2.v),
                            (u3.v_hist[0], u3.v_hist[1], u3.v_hist[2], &u3.v),
                        ),
                        (
                            (u4.v_hist[0], u4.v_hist[1], u4.v_hist[2], &u4.v),
                            (u5.v_hist[0], u5.v_hist[1], u5.v_hist[2], &u5.v),
                            (u6.v_hist[0], u6.v_hist[1], u6.v_hist[2], &u6.v),
                            (u7.v_hist[0], u7.v_hist[1], u7.v_hist[2], &u7.v),
                        ),
                    ),
                    (
                        (&u0.ab, &u1.ab, &u2.ab, &u3.ab),
                        (&u4.ab, &u5.ab, &u6.ab, &u7.ab),
                    ),
                    (
                        (u0.q_next, u1.q_next, u2.q_next, u3.q_next),
                        (u4.q_next, u5.q_next, u6.q_next, u7.q_next),
                    ),
                    (
                        (u0.k_next, u1.k_next, u2.k_next, u3.k_next),
                        (u4.k_next, u5.k_next, u6.k_next, u7.k_next),
                    ),
                    (
                        (u0.v_next, u1.v_next, u2.v_next, u3.v_next),
                        (u4.v_next, u5.v_next, u6.v_next, u7.v_next),
                    ),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(launch(gdn_tokens8_p, args).submit()));
                *u0.seen += 1;
                *u1.seen += 1;
                *u2.seen += 1;
                *u3.seen += 1;
                *u4.seen += 1;
                *u5.seen += 1;
                *u6.seen += 1;
                *u7.seen += 1;
            }
            // Four users: one `gdn_tokens4_p`, rows 0 to 4.
            _ => {
                let [u0, u1, u2, u3] = [
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                    rest.remove(0),
                ];
                let args = (
                    &mut *device,
                    &users.groups[0],
                    (u0.state, u1.state, u2.state, u3.state),
                    (
                        (u0.q_hist[0], u0.q_hist[1], u0.q_hist[2], &u0.q),
                        (u1.q_hist[0], u1.q_hist[1], u1.q_hist[2], &u1.q),
                        (u2.q_hist[0], u2.q_hist[1], u2.q_hist[2], &u2.q),
                        (u3.q_hist[0], u3.q_hist[1], u3.q_hist[2], &u3.q),
                    ),
                    (
                        (u0.k_hist[0], u0.k_hist[1], u0.k_hist[2], &u0.k),
                        (u1.k_hist[0], u1.k_hist[1], u1.k_hist[2], &u1.k),
                        (u2.k_hist[0], u2.k_hist[1], u2.k_hist[2], &u2.k),
                        (u3.k_hist[0], u3.k_hist[1], u3.k_hist[2], &u3.k),
                    ),
                    (
                        (u0.v_hist[0], u0.v_hist[1], u0.v_hist[2], &u0.v),
                        (u1.v_hist[0], u1.v_hist[1], u1.v_hist[2], &u1.v),
                        (u2.v_hist[0], u2.v_hist[1], u2.v_hist[2], &u2.v),
                        (u3.v_hist[0], u3.v_hist[1], u3.v_hist[2], &u3.v),
                    ),
                    (&u0.ab, &u1.ab, &u2.ab, &u3.ab),
                    (u0.q_next, u1.q_next, u2.q_next, u3.q_next),
                    (u0.k_next, u1.k_next, u2.k_next, u3.k_next),
                    (u0.v_next, u1.v_next, u2.v_next, u3.v_next),
                    (&weights.q_taps, &weights.k_taps, &weights.v_taps),
                    (&weights.shift, &weights.sign, &weights.factor),
                    &mut o,
                );
                work.push(super::qwen4_arena::pending(launch(gdn_tokens4_p, args).submit()));
                *u0.seen += 1;
                *u1.seen += 1;
                *u2.seen += 1;
                *u3.seen += 1;
            }
        },
    }
    Ok(())
}

fn as_array<T>(rows: Vec<T>) -> [T; 4] {
    rows.try_into()
        .unwrap_or_else(|_| unreachable!("four slots"))
}

/// Slot `at` mutably and the slots `order` (none of them `at`) shared, oldest first.
fn split<T>(slots: &mut [T; 4], at: usize, order: [usize; 3]) -> (&mut T, [&T; 3]) {
    let (before, rest) = slots.split_at_mut(at);
    let (current, after) = rest
        .split_first_mut()
        .unwrap_or_else(|| unreachable!("four slots"));
    let (before, after): (&[T], &[T]) = (before, after);
    let pick = move |index: usize| -> &T {
        if index < at {
            &before[index]
        } else {
            &after[index - at - 1]
        }
    };
    (current, order.map(pick))
}

/// Copies a state (to clear one from zeros).
#[device(chip = 1)]
pub fn copy_state(device: &mut Device, src: &State, dst: &mut State) {
    src.view().to_hbm_view(&mut device.tdma, dst.view_mut());
}

/// Copies a q or k ring slot.
#[device(chip = 1)]
pub fn copy_key(device: &mut Device, src: &KeyRow, dst: &mut KeyRow) {
    src.view().to_hbm_view(&mut device.tdma, dst.view_mut());
}

/// Copies a v ring slot.
#[device(chip = 1)]
pub fn copy_value(device: &mut Device, src: &ValueRow, dst: &mut ValueRow) {
    src.view().to_hbm_view(&mut device.tdma, dst.view_mut());
}

/// Copies one sequence layer's state and conv ring in one launch (innergate, 2026-12-24): the
/// thirteen copies of [`copy_state`], [`copy_key`] and [`copy_value`], to clear, save or restore
/// it. Many launches may read one `src`; each writes only its own `dst`.
#[device(chip = 1)]
pub fn copy_sequence(
    device: &mut Device,
    src: (&State, [&KeyRow; 4], [&KeyRow; 4], [&ValueRow; 4]),
    dst: (&mut State, [&mut KeyRow; 4], [&mut KeyRow; 4], [&mut ValueRow; 4]),
) {
    src.0.view().to_hbm_view(&mut device.tdma, dst.0.view_mut());
    src.1[0].view().to_hbm_view(&mut device.tdma, dst.1[0].view_mut());
    src.1[1].view().to_hbm_view(&mut device.tdma, dst.1[1].view_mut());
    src.1[2].view().to_hbm_view(&mut device.tdma, dst.1[2].view_mut());
    src.1[3].view().to_hbm_view(&mut device.tdma, dst.1[3].view_mut());
    src.2[0].view().to_hbm_view(&mut device.tdma, dst.2[0].view_mut());
    src.2[1].view().to_hbm_view(&mut device.tdma, dst.2[1].view_mut());
    src.2[2].view().to_hbm_view(&mut device.tdma, dst.2[2].view_mut());
    src.2[3].view().to_hbm_view(&mut device.tdma, dst.2[3].view_mut());
    src.3[0].view().to_hbm_view(&mut device.tdma, dst.3[0].view_mut());
    src.3[1].view().to_hbm_view(&mut device.tdma, dst.3[1].view_mut());
    src.3[2].view().to_hbm_view(&mut device.tdma, dst.3[2].view_mut());
    src.3[3].view().to_hbm_view(&mut device.tdma, dst.3[3].view_mut());
}

/// Three history rows (q, k, v each) in one launch (innergate 2026-12-16): the nine copies of
/// [`copy_key`] / [`copy_value`] a chunk makes into or out of the ring.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn copy_rows3(
    device: &mut Device,
    q: (&KeyRow, &KeyRow, &KeyRow),
    k: (&KeyRow, &KeyRow, &KeyRow),
    v: (&ValueRow, &ValueRow, &ValueRow),
    dq: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dk: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dv: (&mut ValueRow, &mut ValueRow, &mut ValueRow),
) {
    q.0.view().to_hbm_view(&mut device.tdma, dq.0.view_mut());
    k.0.view().to_hbm_view(&mut device.tdma, dk.0.view_mut());
    v.0.view().to_hbm_view(&mut device.tdma, dv.0.view_mut());
    q.1.view().to_hbm_view(&mut device.tdma, dq.1.view_mut());
    k.1.view().to_hbm_view(&mut device.tdma, dk.1.view_mut());
    v.1.view().to_hbm_view(&mut device.tdma, dv.1.view_mut());
    q.2.view().to_hbm_view(&mut device.tdma, dq.2.view_mut());
    k.2.view().to_hbm_view(&mut device.tdma, dk.2.view_mut());
    v.2.view().to_hbm_view(&mut device.tdma, dv.2.view_mut());
}

// ---------------------------------------------------------------------------------------------
// Many rows a launch (innergate prefill, 2026-12-13): `gdn_token`'s passes for 32 consecutive rows
// with the state held in DM between them, the conv windows read from a buffer of projected rows
// that starts with the 3 history rows.
// ---------------------------------------------------------------------------------------------

axes![GRows = 32, Chunk = 128];
/// One projected row in the rows buffer: q [Kh, Kd], k [Kh, Kd], v [Kh, Vg, Vc, Vr], BF16.
pub const QKV_ROW: usize = 16384;
/// A launch's gate inputs, a row's `[Kh, Vg, Gab]` each.
pub type GateRows = HbmTensor<bf16, Chip, m![GRows, Kh, Vg, Gab]>;
/// A launch's outputs.
pub type OutputRows = HbmTensor<bf16, Chip, m![GRows, Kh, Vg, Vc, Vr]>;
/// The rows between a chunk's preparation and its recurrence. One set serves every chunk and layer: the chip runs
/// the launches in order, and a chunk's recurrence has read its set before the next preparation writes it.
pub struct PrepScratch {
    q: furiosa_opt_std::runtime::HbmBuffer,
    k: furiosa_opt_std::runtime::HbmBuffer,
    v: furiosa_opt_std::runtime::HbmBuffer,
    kq: furiosa_opt_std::runtime::HbmBuffer,
    gates: furiosa_opt_std::runtime::HbmBuffer,
    coefs: furiosa_opt_std::runtime::HbmBuffer,
}

impl PrepScratch {
    pub fn new(device: &mut Device) -> io::Result<Self> {
        let mut buffer = |bytes: usize| {
            furiosa_opt_std::runtime::HbmBuffer::alloc(device, bytes).map_err(|e| io::Error::other(e.to_string()))
        };
        Ok(Self {
            q: buffer(PreparedKeyChunk::size())?,
            k: buffer(PreparedKeyChunk::size())?,
            v: buffer(PreparedValueChunk::size())?,
            kq: buffer(PreparedDotChunk::size())?,
            gates: buffer(PreparedGateChunk::size())?,
            coefs: buffer(super::qwen4_gdn_block::BlockCoefs::size())?,
        })
    }
}

/// A chunk's outputs, with each slice's rows contiguous.
pub type OutputChunkT = HbmTensor<bf16, Chip, m![Kh, Vg, Vc, Chunk, Vr]>;

pub(super) fn output_chunk_group(
    out: &mut OutputChunkT,
    group: usize,
) -> HbmTensorViewMut<'_, bf16, Chip, m![Kh, Vg, Vc, GRows #{!} Chunk, Vr]> {
    let out = out
        .view_mut()
        .tile::<m![Chunk], 32, m![Kh, Vg, Vc, Chunk = 32 #{!} Chunk, Vr]>(group * GRows::SIZE);
    // SAFETY: the tile has 32 rows; only the row axis's name changes.
    unsafe { out.reshape() }
}

/// The gates of 32 rows at once (`gates` with the rows in time).
pub(crate) fn gates_rows<R: AxisName>(
    device: &mut Device,
    inputs: &DmTensor<bf16, Chip, Cl, Sl, m![R, Gab]>,
    c: &Vrf<m![Gab]>,
    s: &Vrf<m![Gab]>,
    m: &Vrf<m![Gab]>,
) -> Dm<m![R, Gab]> {
    let shifted: Dm<m![R, Gab]> = device
        .main
        .begin(inputs.view())
        .fetch::<m![R], m![Gab]>()
        .fetch_cast::<f32>()
        .collect::<m![R], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Gab / 4], m![Gab % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, c)
        .vector_widen_concat::<m![R], m![Gab]>()
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit();
    let lifted: Dm<m![R, Gab]> = device
        .main
        .begin(shifted.view())
        .fetch::<m![R], m![Gab]>()
        .collect::<m![R], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Gab / 4], m![Gab % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![R], m![Gab]>()
        .vector_clip(ClipBinaryOpF32::Add, 1.0f32)
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit();
    device
        .main
        .begin(lifted.view())
        .fetch::<m![R], m![Gab]>()
        .collect::<m![R], m![Gab]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Gab / 4], m![Gab % 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), m)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![R], m![Gab]>()
        .vector_final()
        .commit_trim::<m![Gab]>()
        .commit()
}

axes![GAll = 256];

/// Row `r`'s gate slot `which` as the slice's scalar.
fn row_slot(device: &mut Device, pairs: &Dm<m![GAll]>, r: usize, which: usize) -> Vrf<One> {
    device
        .sub
        .begin(pairs.view().tile::<m![GAll], 1, m![1 # 256]>(r * 8 + which))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// `bf16(x + y)` into row `r` of `out`.
fn rounded_sum_into(
    device: &mut Device,
    x: &Dm<m![Vr]>,
    y: &Vrf<m![Vr]>,
    out: &mut DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>,
    r: usize,
) {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, y)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, Vr]>(r));
}

/// 32 rows of a gated delta-net layer: row `r`'s window is rows `r..r + 4` of `ext` (byte
/// `QKV_ROW` apart), its gate inputs row `r` of `ab`; `state` advances over all 32. The windows are a
/// 4-slot ring in DM (one new row a step; the taps rotated to match), the gates of all 32 rows
/// one pass, the outputs stored once.
#[allow(clippy::too_many_arguments)]
fn gdn_rows_body(
    device: &mut Device,
    state: &mut State,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateRows,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
) -> DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]> {
    type KTap = m![Kd / 16, 1 # 4, Kd % 16];
    type KTapW = m![Kd / 16, 1 #{!} 4, Kd % 16];
    // Taps by ring phase p: slot s multiplies tap (s - p) mod 4.
    let qbase: Dm<KeyWindow> = q_taps.to_dm(&mut device.tdma);
    let kbase: Dm<KeyWindow> = k_taps.to_dm(&mut device.tdma);
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    macro_rules! rotated {
        ($p:expr) => {{
            let mut q: Dm<KeyWindow> = DmTensor::new();
            let mut k: Dm<KeyWindow> = DmTensor::new();
            let mut v: Dm<m![Tap, Vr]> = DmTensor::new();
            for slot in 0..4 {
                let tap = (slot + 4 - $p) % 4;
                qbase.view().tile::<m![Tap], 1, KTap>(tap).to_dm_view(
                    &mut device.tdma,
                    q.view_mut().tile::<m![Tap], 1, KTapW>(slot),
                );
                kbase.view().tile::<m![Tap], 1, KTap>(tap).to_dm_view(
                    &mut device.tdma,
                    k.view_mut().tile::<m![Tap], 1, KTapW>(slot),
                );
                vbase.view().tile::<m![Tap], 1, m![1 # 4, Vr]>(tap).to_dm_view(
                    &mut device.tdma,
                    v.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(slot),
                );
            }
            (q, k, v)
        }};
    }
    let (q0, k0, v0) = rotated!(0);
    let (q1, k1, v1) = rotated!(1);
    let (q2, k2, v2) = rotated!(2);
    let (q3, k3, v3) = rotated!(3);
    // The gates of all 32 rows.
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = ab.to_dm(&mut device.tdma);
    let pairs = gates_rows(device, &inputs, &shift, &sign, &factor);
    // SAFETY: [32, 8] is 256 values in order.
    let pairs: Dm<m![GAll]> = unsafe { pairs.reshape() };
    // The ring: rows 0-2 first.
    let mut qw: DmTensor<bf16, Chip, Cl, Sl, RowWindow> = DmTensor::new();
    let mut kw: DmTensor<bf16, Chip, Cl, Sl, RowWindow> = DmTensor::new();
    let mut vw: DmTensor<bf16, Chip, Cl, Sl, m![Tap, Vr]> = DmTensor::new();
    for j in 0..3 {
        let at = j * QKV_ROW;
        HbmTensorView::<bf16, Chip, m![Kh, Kd]>::new(ext, at)
            .to_dm_view(&mut device.tdma, qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(j));
        HbmTensorView::<bf16, Chip, m![Kh, Kd]>::new(ext, at + 4096)
            .to_dm_view(&mut device.tdma, kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(j));
        HbmTensorView::<bf16, Chip, m![Kh, Vg, Vc, Vr]>::new(ext, at + 8192).to_dm_view(
            &mut device.tdma,
            vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(j),
        );
    }
    let mut outs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]> = DmTensor::new();
    let mut s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    macro_rules! step {
        ($r4:expr, $p:expr, $qr:expr, $kr:expr, $vr:expr) => {{
            let r = $r4 * 4 + $p;
            let slot = ($p + 3) % 4;
            let at = (r + 3) * QKV_ROW;
            HbmTensorView::<bf16, Chip, m![Kh, Kd]>::new(ext, at)
                .to_dm_view(&mut device.tdma, qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(slot));
            HbmTensorView::<bf16, Chip, m![Kh, Kd]>::new(ext, at + 4096)
                .to_dm_view(&mut device.tdma, kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(slot));
            HbmTensorView::<bf16, Chip, m![Kh, Vg, Vc, Vr]>::new(ext, at + 8192).to_dm_view(
                &mut device.tdma,
                vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vr]>(slot),
            );
            let qt = device
                .sub
                .begin($qr.view())
                .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
                .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
                .to_vrf();
            let qc = key_conv(device, &qw, &qt);
            drop(qt);
            let kt = device
                .sub
                .begin($kr.view())
                .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
                .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
                .to_vrf();
            let kc = key_conv(device, &kw, &kt);
            drop(kt);
            let vt = device
                .sub
                .begin($vr.view())
                .fetch::<m![Tap], m![Vr]>()
                .collect::<m![Tap], m![Vr]>()
                .to_vrf();
            let vc = value_conv(device, &vw, &vt);
            drop(vt);
            let qa = key_silu(device, &qc);
            let ka = key_silu(device, &kc);
            let value = value_silu(device, &vc);
            let qn = l2_normalized(device, &qa, 0.088_388_35);
            let kn = l2_normalized(device, &ka, 1.0);
            let k = vrf_key(device, &kn);
            let q = vrf_key(device, &qn);
            let kq = key_dot(device, &qn, &k);
            let kq = vrf_one(device, &kq);
            let g = row_slot(device, &pairs, r, 0);
            let b = row_slot(device, &pairs, r, 1);
            let sk = state_dot(device, &s, &k);
            let sq = state_dot(device, &s, &q);
            let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
            let gsk = vrf_channels(device, &gsk);
            let residual = channels(device, &value, FpBinaryOp::SubF, &gsk);
            let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
            let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
            let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
            let dkq = vrf_channels(device, &dkq);
            rounded_sum_into(device, &gsq, &dkq, &mut outs, r);
            let decayed = state_scale(device, &s, &g);
            let rank_one = outer(device, &delta, &k);
            s = sum(device, &decayed, &rank_one);
        }};
    }
    for r4 in 0..8 {
        step!(r4, 0, q0, k0, v0);
        step!(r4, 1, q1, k1, v1);
        step!(r4, 2, q2, k2, v2);
        step!(r4, 3, q3, k3, v3);
    }
    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
    outs
}

/// [`gdn_rows_body`] with row-major output.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_rows(
    device: &mut Device,
    state: &mut State,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateRows,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    out: &mut OutputRows,
) {
    let outs = gdn_rows_body(
        device, state, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor,
    );
    outs.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// [`gdn_rows_body`] into rows `group * 32..group * 32 + 32` of slice-major output.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_rows_t(
    device: &mut Device,
    state: &mut State,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateRows,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    out: &mut OutputChunkT,
    group: &HbmScalar<usize>,
) {
    let outs = gdn_rows_body(
        device, state, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor,
    );
    let group = group.to_spm(&mut device.tdma);
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, group));
}

// ---------------------------------------------------------------------------------------------
// Split prefill: state-independent preparation over 16-row vector batches in one 128-row launch,
// then the state recurrence alone over 32-row groups. Every vector chain below is the
// corresponding chain above with the row axis added; the HBM round trip replaces DM residency only.
// ---------------------------------------------------------------------------------------------

axes![
    PRows = 128,
    BRows = 16,
    PPhase = 4,
    PGroups = 32,
    PGroup4 = 4,
    Qkv = 4,
    QkvHalf = 2,
    PHalf = 2,
    PLanes = 8
];

/// A chunk's normalized, scaled q or k rows by 32-row group and then slice-major: a slice stores and loads its
/// 32 rows as one run (innergate 2026-12-23; row-major before, in pieces of 512, 32 and 4 bytes).
pub type PreparedKeyChunk = HbmTensor<f32, Chip, m![PGroup4, Vg, Kh, GRows, Kd]>;
/// A chunk's activated values, laid out alike.
pub type PreparedValueChunk = HbmTensor<f32, Chip, m![PGroup4, Kh, Vg, Vc, GRows, Vr]>;
/// A chunk's k.q dots, laid out alike: lane 0 of eight, all eight stored (skipping the padding makes the
/// transfer one of 4-byte pieces).
pub type PreparedDotChunk = HbmTensor<f32, Chip, m![PGroup4, Vg, Kh, GRows, PLanes]>;
/// A chunk's gate pairs, still in the eight-lane gate layout, by 32-row group and then slice-major
/// (`[Kh, Vg, row, Gab]`): a slice stores and loads its 32 rows as one 1 KB run.
pub type PreparedGateChunk = HbmTensor<f32, Chip, m![PGroup4, Kh, Vg, GRows, Gab]>;
/// A chunk's BF16 gate inputs, as `gdn_front_rows_t` writes them: `[Kh, Vg, row, Gab]`.
pub type GateInputChunk = HbmTensor<bf16, Chip, m![Kh, Vg, PRows, Gab]>;
/// A padded chunk's gate caps, `[row, gate]`, as [`gate_caps`] fills them: every slice's row `r`
/// takes `min(inputs[r], caps[r])`, so the padding rows' inputs fall to the cap.
pub type GateCaps = HbmTensor<f32, Chip, m![PRows, Gab]>;

type PreparedKeyRows = HbmTensor<f32, Chip, m![Vg, Kh, GRows, Kd]>;
type PreparedValueRows = HbmTensor<f32, Chip, m![Kh, Vg, Vc, GRows, Vr]>;
type PreparedDotRows = HbmTensor<f32, Chip, m![Vg, Kh, GRows, PLanes]>;
type PreparedGateRows = HbmTensor<f32, Chip, m![Kh, Vg, GRows, Gab]>;

/// The caps of a chunk whose first `valid` rows are real, `[row, gate]`: `3.0e38` for the real rows
/// (a min leaves any gate input below it untouched) and `-60.0` for the padding.
pub fn gate_caps(valid: usize) -> Vec<f32> {
    (0..PRows::SIZE)
        .flat_map(|row| {
            std::iter::repeat(if row < valid { 3.0e38f32 } else { -60.0f32 }).take(Gab::SIZE)
        })
        .collect()
}

/// Caps a padded chunk's gate inputs in place, `ab[kh, vg, row, i] = min(ab[kh, vg, row, i],
/// cap[row, i])`, the padding rows' cap `-60.0` making the decay exactly 1 and beta ~1e-26 so those
/// rows leave the state as it is; the real rows' cap `3.0e38` leaves them bit for bit unchanged.
#[device(chip = 1)]
pub fn gdn_cap_rows(device: &mut Device, ab: &mut GateInputChunk, cap: &GateCaps) {
    for group in 0..4 {
        let first = group * GRows::SIZE;
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = ab
            .view()
            .tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = unsafe { inputs.reshape() };
        let caps: DmTensor<f32, Chip, Cl, Sl, m![PRows = 32, Gab]> = cap
            .view()
            .tile::<m![PRows], 32, m![PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let caps: Dm<m![GRows, Gab]> = unsafe { caps.reshape() };
        let cap_vrf: Vrf<m![GRows, Gab]> = device
            .sub
            .begin(caps.view())
            .fetch::<m![GRows], m![Gab]>()
            .collect::<m![GRows], m![Gab]>()
            .to_vrf();
        let capped: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = device
            .main
            .begin(inputs.view())
            .fetch::<m![GRows], m![Gab]>()
            .fetch_cast::<f32>()
            .collect::<m![GRows], m![Gab]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Min, &cap_vrf)
            .vector_final()
            .cast::<bf16, m![Gab # 16]>()
            .commit_trim::<m![Gab]>()
            .commit();
        // SAFETY: the tile's 32 rows are in order; the store's ab tile names the row axis PRows = 32.
        let capped: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = unsafe { capped.reshape() };
        capped
            .view()
            .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
            .to_hbm_view(
                &mut device.tdma,
                ab.view_mut().tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 #{!} PRows, Gab]>(first),
            );
    }
}

pub(crate) fn key_conv_rows<R: AxisName, S: M>(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, S, m![R, Tap, Kd]>,
    taps: &VrfTensor<f32, Chip, Cl, S, m![Tap, Kd]>,
) -> DmTensor<f32, Chip, Cl, S, m![R, Kd]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![R, Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R, Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd / 16, Tap, Kd % 16 / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![R, Kd / 16, Kd % 16 / 4], m![Kd % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn value_conv_rows<R: AxisName>(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, Sl, m![R, Tap, Vr]>,
    taps: &Vrf<m![Tap, Vr]>,
) -> Dm<m![R, Vr]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![R], m![Tap, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![R, Tap], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Tap, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![R, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![R], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

pub(crate) fn key_silu_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, Kd]>,
) -> DmTensor<f32, Chip, Cl, S, m![R, Kd]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R, Kd / 8], m![Kd % 8]>()
        .collect::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd / 4], m![Kd % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn value_silu_rows<R: AxisName>(device: &mut Device, x: &Dm<m![R, Vr]>) -> Dm<m![R, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R], m![Vr]>()
        .collect::<m![R], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![R], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

pub(crate) fn vrf_key_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, Kd]>,
) -> VrfTensor<f32, Chip, Cl, S, m![R, Kd]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![R, Kd / 8], m![Kd % 8]>()
        .collect::<m![R, Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

pub(crate) fn key_dot_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, Kd]>,
    y: &VrfTensor<f32, Chip, Cl, S, m![R, Kd]>,
) -> DmTensor<f32, Chip, Cl, S, m![R, { One }]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R, Kd / 8], m![Kd % 8]>()
        .collect::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
        .vector_intra_slice_reduce::<Kd, m![R], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

pub(crate) fn inverse_norm_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, { One }]>,
    scale: f32,
) -> DmTensor<f32, Chip, Cl, S, m![R, { One }]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R], One>()
        .collect::<m![R], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

pub(crate) fn vrf_one_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, { One }]>,
) -> VrfTensor<f32, Chip, Cl, S, m![R, { One }]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![R], One>()
        .collect::<m![R], One>()
        .to_vrf()
}

pub(crate) fn key_scale_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, Kd]>,
    s: &VrfTensor<f32, Chip, Cl, S, m![R, { One }]>,
) -> DmTensor<f32, Chip, Cl, S, m![R, Kd]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![R, Kd / 8], m![Kd % 8]>()
        .collect::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s)
        .vector_widen_concat::<m![R, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn l2_normalized_rows<R: AxisName, S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![R, Kd]>,
    scale: f32,
) -> DmTensor<f32, Chip, Cl, S, m![R, Kd]> {
    let xv = vrf_key_rows(device, x);
    let squares = key_dot_rows(device, x, &xv);
    let inverse = inverse_norm_rows(device, &squares, scale);
    let inverse = vrf_one_rows(device, &inverse);
    key_scale_rows(device, x, &inverse)
}

fn prep_key_phase(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    shift: usize,
    phase: usize,
    group: usize,
    part: usize,
) -> DmTensor<bf16, Chip, Cl, Sl, m![BRows, Kd]> {
    let rows = HbmTensorView::<bf16, Chip, m![PRows, Qkv, Kh, Kd]>::new(ext, shift * QKV_ROW);
    // SAFETY: 128 rows are 32 groups of four phases in row-major order.
    let rows: HbmTensorView<'_, bf16, Chip, m![PGroups, PPhase, Qkv, Kh, Kd]> =
        unsafe { rows.reshape() };
    let dm: DmTensor<bf16, Chip, Cl, Sl, m![PGroups = 16, Kd]> = rows
        .tile::<m![PPhase], 1, m![PGroups, PPhase = 1 # PPhase, Qkv, Kh, Kd]>(phase)
        .tile::<m![PGroups], 16, m![PGroups = 16 # PGroups, PPhase = 1 # PPhase, Qkv, Kh, Kd]>(
            group * BRows::SIZE,
        )
        .tile::<m![Qkv], 1, m![PGroups = 16 # PGroups, PPhase = 1 # PPhase, Qkv = 1 # Qkv, Kh, Kd]>(
            part,
        )
        .to_dm(&mut device.tdma);
    // SAFETY: the 16 selected phase rows retain their order.
    unsafe { dm.reshape() }
}

/// [`prep_key_phase`] straight into window slot `slot` of `window` (innergate 2026-12-16): ext rows
/// `shift + 64 group + 4 j + phase` for j in 0..16, the same rows, one DMA instead of a load and a DM copy.
fn prep_key_window<S: M>(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    (shift, phase, group, part): (usize, usize, usize, usize),
    window: &mut DmTensor<bf16, Chip, Cl, S, m![BRows, Tap, Kd]>,
    slot: usize,
) {
    let rows = HbmTensorView::<bf16, Chip, m![BRows, PPhase, Qkv, Kh, Kd]>::new(
        ext,
        (shift + group * BRows::SIZE * PPhase::SIZE) * QKV_ROW,
    );
    rows.tile::<m![PPhase], 1, m![BRows, PPhase = 1 # PPhase, Qkv, Kh, Kd]>(phase)
        .tile::<m![Qkv], 1, m![BRows, PPhase = 1 # PPhase, Qkv = 1 # Qkv, Kh, Kd]>(part)
        .to_dm_view(
            &mut device.tdma,
            window
                .view_mut()
                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Kd]>(slot),
        );
}

/// [`prep_value_phase`] straight into window slot `slot` of `window`, as [`prep_key_window`].
fn prep_value_window(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    (shift, phase, group): (usize, usize, usize),
    window: &mut DmTensor<bf16, Chip, Cl, Sl, m![BRows, Tap, Vr]>,
    slot: usize,
) {
    let rows = HbmTensorView::<bf16, Chip, m![BRows, PPhase, QkvHalf, Kh, Vg, Vc, Vr]>::new(
        ext,
        (shift + group * BRows::SIZE * PPhase::SIZE) * QKV_ROW,
    );
    rows.tile::<m![PPhase], 1, m![BRows, PPhase = 1 # PPhase, QkvHalf, Kh, Vg, Vc, Vr]>(phase)
        .tile::<m![QkvHalf], 1, m![BRows, PPhase = 1 # PPhase, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_dm_view(
            &mut device.tdma,
            window
                .view_mut()
                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Vr]>(slot),
        );
}

fn prep_value_phase(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    shift: usize,
    phase: usize,
    group: usize,
) -> DmTensor<bf16, Chip, Cl, Sl, m![BRows, Vr]> {
    let rows =
        HbmTensorView::<bf16, Chip, m![PRows, QkvHalf, Kh, Vg, Vc, Vr]>::new(ext, shift * QKV_ROW);
    // SAFETY: as above, with each row split into its q/k and value halves.
    let rows: HbmTensorView<'_, bf16, Chip, m![PGroups, PPhase, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.reshape() };
    let dm: DmTensor<bf16, Chip, Cl, Sl, m![PGroups = 16, Vr]> = rows
        .tile::<m![PPhase], 1, m![PGroups, PPhase = 1 # PPhase, QkvHalf, Kh, Vg, Vc, Vr]>(phase)
        .tile::<m![PGroups], 16, m![PGroups = 16 # PGroups, PPhase = 1 # PPhase, QkvHalf, Kh, Vg, Vc, Vr]>(
            group * BRows::SIZE,
        )
        .tile::<m![QkvHalf], 1, m![PGroups = 16 # PGroups, PPhase = 1 # PPhase, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_dm(&mut device.tdma);
    // SAFETY: as above.
    unsafe { dm.reshape() }
}

/// The 128 rows of a prepared output in DM, by 64-row half, batch row and phase: row order.
pub(crate) type PrepDm<S, E> = DmTensor<f32, Chip, Cl, S, m![PHalf, BRows, PPhase, { E }]>;
/// [`PrepDm`] with the rows rounded to BF16, as [`gdn_prep_rows_b16`] commits q and k.
type PrepDm16<S, E> = DmTensor<bf16, Chip, Cl, S, m![PHalf, BRows, PPhase, { E }]>;

/// A phase's 16 rows of `rows`' half `group`, to write.
macro_rules! prep_rows_mut {
    ($rows:expr, $phase:expr, $group:expr, $e:ty) => {
        $rows
            .view_mut()
            .tile::<m![PHalf], 1, m![1 #{!} 2, BRows, PPhase, { $e }]>($group)
            .tile::<m![PPhase], 1, m![1 #{!} 2, BRows, 1 #{!} 4, { $e }]>($phase)
    };
}

/// The same, to read.
macro_rules! prep_rows {
    ($rows:expr, $phase:expr, $group:expr, $e:ty) => {
        $rows
            .view()
            .tile::<m![PHalf], 1, m![1 # 2, BRows, PPhase, { $e }]>($group)
            .tile::<m![PPhase], 1, m![1 # 2, BRows, 1 # 4, { $e }]>($phase)
    };
}

/// Stores a chunk's prepared rows, each tensor in one transfer.
#[allow(clippy::too_many_arguments)]
fn store_prepared(
    device: &mut Device,
    q: PrepDm<KeySl, m![Kd]>,
    k: PrepDm<KeySl, m![Kd]>,
    v: PrepDm<Sl, m![Vr]>,
    kq: PrepDm<KeySl, One>,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
) {
    // SAFETY: 2 halves of 16 batch rows of 4 phases are 4 groups of 32 rows in order; a dot's padding lanes are
    // allocated.
    let q: KeyDm<m![PGroup4, GRows, Kd]> = unsafe { q.reshape() };
    let k: KeyDm<m![PGroup4, GRows, Kd]> = unsafe { k.reshape() };
    let v: Dm<m![PGroup4, GRows, Vr]> = unsafe { v.reshape() };
    let kq: KeyDm<m![PGroup4, GRows, PLanes]> = unsafe { kq.reshape() };
    q.view().to_hbm_view(&mut device.tdma, q_out.view_mut());
    k.view().to_hbm_view(&mut device.tdma, k_out.view_mut());
    v.view().to_hbm_view(&mut device.tdma, v_out.view_mut());
    kq.view().to_hbm_view(&mut device.tdma, kq_out.view_mut());
}

/// [`store_prepared`] with the q and k rows already BF16 and no dots.
fn store_prepared_b16(
    device: &mut Device,
    q: PrepDm16<KeySl, m![Kd]>,
    k: PrepDm16<KeySl, m![Kd]>,
    v: PrepDm<Sl, m![Vr]>,
    q_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    k_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    v_out: &mut PreparedValueChunk,
) {
    // SAFETY: 2 halves of 16 batch rows of 4 phases are 4 groups of 32 rows in order.
    let q: KeyDm16<m![PGroup4, GRows, Kd]> = unsafe { q.reshape() };
    let k: KeyDm16<m![PGroup4, GRows, Kd]> = unsafe { k.reshape() };
    let v: Dm<m![PGroup4, GRows, Vr]> = unsafe { v.reshape() };
    q.view().to_hbm_view(&mut device.tdma, q_out.view_mut());
    k.view().to_hbm_view(&mut device.tdma, k_out.view_mut());
    v.view().to_hbm_view(&mut device.tdma, v_out.view_mut());
}

/// [`l2_normalized_rows`] of 16 rows into phase `phase` of half `group` of `out`.
fn l2_normalized_into(
    device: &mut Device,
    x: &KeyDm<m![BRows, Kd]>,
    scale: f32,
    out: &mut PrepDm<KeySl, m![Kd]>,
    (phase, group): (usize, usize),
) {
    let xv = vrf_key_rows(device, x);
    let squares = key_dot_rows(device, x, &xv);
    let inverse = inverse_norm_rows(device, &squares, scale);
    let inverse = vrf_one_rows(device, &inverse);
    device
        .main
        .begin(x.view())
        .fetch::<m![BRows, Kd / 8], m![Kd % 8]>()
        .collect::<m![BRows, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BRows, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![BRows, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit_view(prep_rows_mut!(out, phase, group, m![Kd]));
}

/// [`l2_normalized_into`] with the rows rounded to BF16 as they commit: the normalized rows are
/// computed in FP32 exactly as before, and only `q_all` / `k_all` hold BF16.
fn l2_normalized_into_b16(
    device: &mut Device,
    x: &KeyDm<m![BRows, Kd]>,
    scale: f32,
    out: &mut PrepDm16<KeySl, m![Kd]>,
    (phase, group): (usize, usize),
) {
    let xv = vrf_key_rows(device, x);
    let squares = key_dot_rows(device, x, &xv);
    let inverse = inverse_norm_rows(device, &squares, scale);
    let inverse = vrf_one_rows(device, &inverse);
    device
        .main
        .begin(x.view())
        .fetch::<m![BRows, Kd / 8], m![Kd % 8]>()
        .collect::<m![BRows, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BRows, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![BRows, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .cast::<bf16, m![Kd % 8 # 16]>()
        .commit_trim::<m![Kd % 8]>()
        .commit_view(prep_rows_mut!(out, phase, group, m![Kd]));
}

/// [`key_dot_rows`] of a phase's prepared q and k rows into `out`.
fn prepared_dots_into(
    device: &mut Device,
    q: &PrepDm<KeySl, m![Kd]>,
    k: &PrepDm<KeySl, m![Kd]>,
    out: &mut PrepDm<KeySl, One>,
    (phase, group): (usize, usize),
) {
    let kv: VrfTensor<f32, Chip, Cl, KeySl, m![BRows, Kd]> = device
        .sub
        .begin(prep_rows!(k, phase, group, m![Kd]))
        .fetch::<m![BRows, Kd / 8], m![Kd % 8]>()
        .collect::<m![BRows, Kd / 8], m![Kd % 8]>()
        .to_vrf();
    device
        .main
        .begin(prep_rows!(q, phase, group, m![Kd]))
        .fetch::<m![BRows, Kd / 8], m![Kd % 8]>()
        .collect::<m![BRows, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BRows, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kv)
        .vector_intra_slice_reduce::<Kd, m![BRows], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit_view(prep_rows_mut!(out, phase, group, One));
}

/// [`value_silu_rows`] of 16 rows into `out`.
pub(crate) fn value_silu_into(
    device: &mut Device,
    x: &Dm<m![BRows, Vr]>,
    out: &mut PrepDm<Sl, m![Vr]>,
    (phase, group): (usize, usize),
) {
    device
        .main
        .begin(x.view())
        .fetch::<m![BRows], m![Vr]>()
        .collect::<m![BRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BRows, Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![BRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(prep_rows_mut!(out, phase, group, m![Vr]));
}

/// All state-independent work for 128 rows. Gates use the original 32-row chain; eight 16-row
/// batches keep a normalized key row set within the 8 KB VRF. Each phase's windows use the
/// original ring-slot order and its rotated taps, preserving the reduction order of `gdn_rows`.
///
/// The windows load straight from `ext` into their slots (`QWEN4_GDN_PREP_REF` / [`gdn_prep_rows_ref`]: through a
/// DM staging copy, as before).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    gdn_prep_body_once(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out, kq_out,
        gates_out,
    );
}

/// [`gdn_prep_rows`] with the value windows loaded by whole rows and transposed by the switch ([`value_rows4`]).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows_vt(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    gdn_prep_body_vt(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out, kq_out,
        gates_out,
    );
}

/// [`gdn_prep_rows_vt`] with the q and k rows committed as one BF16 part ([`KeyChunk16`]) and no
/// dots: nothing on the [`super::qwen4_gdn_mx`] path reads them, and the copies to HBM are half.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows_b16(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    k_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    v_out: &mut PreparedValueChunk,
    gates_out: &mut PreparedGateChunk,
) {
    gdn_prep_body_b16(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out, gates_out,
    );
}

/// [`gdn_prep_rows`] with the key windows broadcast to every value channel's slices, as before
/// (`QWEN4_GDN_PREP_BCAST`).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows_bcast(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    gdn_prep_body(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out, kq_out,
        gates_out, true,
    );
}

/// [`gdn_prep_rows`] with each window slot staged through DM, the original loads.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows_ref(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    gdn_prep_body(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out, kq_out,
        gates_out, false,
    );
}

#[allow(clippy::too_many_arguments)]
fn gdn_prep_body(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
    direct: bool,
) {
    let qbase: Dm<m![Tap, Kd]> = q_taps.to_dm(&mut device.tdma);
    let kbase: Dm<m![Tap, Kd]> = k_taps.to_dm(&mut device.tdma);
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    macro_rules! phase_taps {
        ($p:expr) => {{
            let mut q: Dm<m![Tap, Kd]> = DmTensor::new();
            let mut k: Dm<m![Tap, Kd]> = DmTensor::new();
            let mut v: Dm<m![Tap, Vr]> = DmTensor::new();
            for slot in 0..4 {
                let tap = (slot + 4 - $p) % 4;
                qbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    q.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                kbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    k.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                vbase.view().tile::<m![Tap], 1, m![1 # Tap, Vr]>(tap).to_dm_view(
                    &mut device.tdma,
                    v.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Vr]>(slot),
                );
            }
            (q, k, v)
        }};
    }
    let (q0, k0, v0) = phase_taps!(0);
    let (q1, k1, v1) = phase_taps!(1);
    let (q2, k2, v2) = phase_taps!(2);
    let (q3, k3, v3) = phase_taps!(3);
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    for group in 0..4 {
        let first = group * GRows::SIZE;
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = ab
            .view()
            .tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = unsafe { inputs.reshape() };
        let pairs = gates_rows(device, &inputs, &shift, &sign, &factor);
        pairs
            .view()
            .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
            .to_hbm_view(
                &mut device.tdma,
                gates_out
                    .view_mut()
                    .tile::<m![PGroup4], 1, m![PGroup4 = 1 #{!} 4, Kh, Vg, GRows, Gab]>(group),
            );
    }
    let mut q_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut k_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut v_all: PrepDm<Sl, m![Vr]> = DmTensor::new();
    let mut kq_all: PrepDm<KeySl, One> = DmTensor::new();
    macro_rules! prep_phase {
        ($phase:expr, $qr:ident, $kr:ident, $vr:ident) => {{
            let phase = $phase;
            for group in 0..2 {
                let mut qw: DmTensor<bf16, Chip, Cl, Sl, m![BRows, Tap, Kd]> = DmTensor::new();
                let mut kw: DmTensor<bf16, Chip, Cl, Sl, m![BRows, Tap, Kd]> = DmTensor::new();
                let mut vw: DmTensor<bf16, Chip, Cl, Sl, m![BRows, Tap, Vr]> = DmTensor::new();
                for slot in 0..4 {
                                        let shift = (slot + 4 - phase) % 4;
                    if direct {
                        prep_key_window(device, ext, (shift, phase, group, 0), &mut qw, slot);
                        prep_key_window(device, ext, (shift, phase, group, 1), &mut kw, slot);
                        prep_value_window(device, ext, (shift, phase, group), &mut vw, slot);
                    } else {
                    prep_key_phase(device, ext, shift, phase, group, 0)
                        .view()
                        .to_dm_view(
                            &mut device.tdma,
                            qw.view_mut()
                                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Kd]>(slot),
                        );
                    prep_key_phase(device, ext, shift, phase, group, 1)
                        .view()
                        .to_dm_view(
                            &mut device.tdma,
                            kw.view_mut()
                                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Kd]>(slot),
                        );
                    prep_value_phase(device, ext, shift, phase, group)
                        .view()
                        .to_dm_view(
                            &mut device.tdma,
                            vw.view_mut()
                                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Vr]>(slot),
                        );
                    }
                }
                let qt = device
                    .sub
                    .begin($qr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let qc = key_conv_rows(device, &qw, &qt);
                drop(qt);
                let kt = device
                    .sub
                    .begin($kr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let kc = key_conv_rows(device, &kw, &kt);
                drop(kt);
                let vt = device
                    .sub
                    .begin($vr.view())
                    .fetch::<m![Tap], m![Vr]>()
                    .collect::<m![Tap], m![Vr]>()
                    .to_vrf();
                let vc = value_conv_rows(device, &vw, &vt);
                drop(vt);
                let qa = key_silu_rows(device, &qc);
                let ka = key_silu_rows(device, &kc);
                let value = value_silu_rows(device, &vc);
                let qn = l2_normalized_rows(device, &qa, 0.088_388_35);
                let kn = l2_normalized_rows(device, &ka, 1.0);
                let k = vrf_key_rows(device, &kn);
                let kq = key_dot_rows(device, &qn, &k);

                qn.view()
                    .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
                    .to_dm_view(&mut device.tdma, prep_rows_mut!(q_all, phase, group, m![Kd]));
                kn.view()
                    .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
                    .to_dm_view(&mut device.tdma, prep_rows_mut!(k_all, phase, group, m![Kd]));
                value
                    .view()
                    .to_dm_view(&mut device.tdma, prep_rows_mut!(v_all, phase, group, m![Vr]));
                kq.view()
                    .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
                    .to_dm_view(&mut device.tdma, prep_rows_mut!(kq_all, phase, group, One));
            }
        }};
    }
    prep_phase!(0, q0, k0, v0);
    prep_phase!(1, q1, k1, v1);
    prep_phase!(2, q2, k2, v2);
    prep_phase!(3, q3, k3, v3);
    store_prepared(device, q_all, k_all, v_all, kq_all, q_out, k_out, v_out, kq_out);
}

/// The key path's slices: one per key head (value channel 0's), not all 16 value channels' (innergate
/// 2026-12-17). The window loads were a 16-way broadcast: 4.2k cycles a load against 1.4k.
pub(crate) type KeySl = m![Kh, 1 # Vc];
pub(crate) type KeyDm<E> = DmTensor<f32, Chip, Cl, KeySl, E>;
/// [`KeyDm`] in BF16, as [`gdn_prep_rows_b16`] stores its q and k.
pub(crate) type KeyDm16<E> = DmTensor<bf16, Chip, Cl, KeySl, E>;

/// [`gdn_prep_body`] with the direct window loads and the q/k path on [`KeySl`]: the same values.
#[allow(clippy::too_many_arguments)]
fn gdn_prep_body_once(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    let qbase: KeyDm<m![Tap, Kd]> = q_taps.to_dm(&mut device.tdma);
    let kbase: KeyDm<m![Tap, Kd]> = k_taps.to_dm(&mut device.tdma);
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    macro_rules! phase_taps {
        ($p:expr) => {{
            let mut q: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut k: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut v: Dm<m![Tap, Vr]> = DmTensor::new();
            for slot in 0..4 {
                let tap = (slot + 4 - $p) % 4;
                qbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    q.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                kbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    k.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                vbase.view().tile::<m![Tap], 1, m![1 # Tap, Vr]>(tap).to_dm_view(
                    &mut device.tdma,
                    v.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Vr]>(slot),
                );
            }
            (q, k, v)
        }};
    }
    let (q0, k0, v0) = phase_taps!(0);
    let (q1, k1, v1) = phase_taps!(1);
    let (q2, k2, v2) = phase_taps!(2);
    let (q3, k3, v3) = phase_taps!(3);
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    for group in 0..4 {
        let first = group * GRows::SIZE;
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = ab
            .view()
            .tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = unsafe { inputs.reshape() };
        let pairs = gates_rows(device, &inputs, &shift, &sign, &factor);
        pairs
            .view()
            .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
            .to_hbm_view(
                &mut device.tdma,
                gates_out
                    .view_mut()
                    .tile::<m![PGroup4], 1, m![PGroup4 = 1 #{!} 4, Kh, Vg, GRows, Gab]>(group),
            );
    }
    let mut q_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut k_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut v_all: PrepDm<Sl, m![Vr]> = DmTensor::new();
    let mut kq_all: PrepDm<KeySl, One> = DmTensor::new();
    macro_rules! prep_phase {
        ($phase:expr, $group:ident, [$($slot:expr),*], ($qw:ident, $kw:ident, $vw:ident), $qr:ident, $kr:ident, $vr:ident) => {{
            let phase = $phase;
            // Phase 0 fills all four slots; phase p >= 1 re-loads only slot p - 1, the one whose
            // row stepped forward while the other slots still hold phase p - 1's rows.
            $({
                let shift = ($slot + 4 - phase) % 4;
                prep_key_window(device, ext, (shift, phase, $group, 0), &mut $qw, $slot);
                prep_key_window(device, ext, (shift, phase, $group, 1), &mut $kw, $slot);
                prep_value_window(device, ext, (shift, phase, $group), &mut $vw, $slot);
            })*
                let qt = device
                    .sub
                    .begin($qr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let qc = key_conv_rows(device, &$qw, &qt);
                drop(qt);
                let kt = device
                    .sub
                    .begin($kr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let kc = key_conv_rows(device, &$kw, &kt);
                drop(kt);
                let vt = device
                    .sub
                    .begin($vr.view())
                    .fetch::<m![Tap], m![Vr]>()
                    .collect::<m![Tap], m![Vr]>()
                    .to_vrf();
                let vc = value_conv_rows(device, &$vw, &vt);
                drop(vt);
                let qa = key_silu_rows(device, &qc);
                let ka = key_silu_rows(device, &kc);
                let at = (phase, $group);
                value_silu_into(device, &vc, &mut v_all, at);
                l2_normalized_into(device, &qa, 0.088_388_35, &mut q_all, at);
                l2_normalized_into(device, &ka, 1.0, &mut k_all, at);
                prepared_dots_into(device, &q_all, &k_all, &mut kq_all, at);
        }};
    }
    for group in 0..2 {
        let mut qw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        let mut kw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        let mut vw: DmTensor<bf16, Chip, Cl, Sl, m![BRows, Tap, Vr]> = DmTensor::new();
        prep_phase!(0, group, [0, 1, 2, 3], (qw, kw, vw), q0, k0, v0);
        prep_phase!(1, group, [0], (qw, kw, vw), q1, k1, v1);
        prep_phase!(2, group, [1], (qw, kw, vw), q2, k2, v2);
        prep_phase!(3, group, [2], (qw, kw, vw), q3, k3, v3);
    }
    store_prepared(device, q_all, k_all, v_all, kq_all, q_out, k_out, v_out, kq_out);
}

/// Whether the prepared rows' value windows come by the switch (`QWEN4_GDN_PREP_VT=0`: a DMA a tap slot).
fn values_by_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_GDN_PREP_VT").map_or(true, |v| v != "0"))
}

/// A group's value windows in FP32: 16 rows of a phase, 4 taps each.
pub(crate) type ValueWindow = DmTensor<f32, Chip, Cl, Sl, m![BRows, Tap, Vr]>;

/// `value_rows4` / `value_rows3`: all, or the last three (a view from 4 rows on would end one row past `ext`), of
/// every 4 of the 64 value rows from ext row `first` on, tap slot by tap slot. The DMA writes long pieces
/// of a row, 16 rows over the slices of a key head, and one switch pass turns rows into channels
/// (`prep_value_window` writes 16 bytes a piece). By qwen4, 2026-12-24.
macro_rules! value_rows {
    ($name:ident, $n:tt, $at:tt) => {
        pub(crate) fn $name(
            device: &mut Device,
            ext: &furiosa_opt_std::runtime::HbmBuffer,
            first: usize,
            out: &mut ValueWindow,
        ) {
            let rows = HbmTensorView::<bf16, Chip, m![BRows, Tap, QkvHalf, Kh, Vg, Vc, Vr]>::new(ext, first * QKV_ROW);
            let whole: DmTensor<bf16, Chip, Cl, m![Kh, BRows], m![Tap = $n # 4, Vc, Vr]> = rows
                .tile::<m![Tap], $n, m![BRows, Tap = $n # 4, QkvHalf, Kh, Vg, Vc, Vr]>($at)
                .tile::<m![QkvHalf], 1, m![BRows, Tap = $n # 4, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
                .to_dm(&mut device.tdma);
            device
                .main
                .begin(whole.view())
                .fetch::<m![Tap = $n, Vc], m![Vr]>()
                .fetch_cast::<f32>()
                .switch::<Sl, m![Tap = $n, BRows]>(SwitchConfig::InterTranspose { slice1: 16, slice0: 1, time0: 1 })
                .collect::<m![Tap = $n, BRows], m![Vr]>()
                .commit_trim::<m![Vr]>()
                .commit_view(out.view_mut().tile::<m![Tap], $n, m![BRows, Tap = $n #{!} 4, Vr]>(0));
        }
    };
}
value_rows!(value_rows4, 4, 0);
value_rows!(value_rows3, 3, 1);

/// Slot `slot` of `from` into `window`, in the slice (a DMA of 32-byte pieces costs ~2.5k cycles).
pub(crate) fn value_slot(device: &mut Device, from: &ValueWindow, window: &mut ValueWindow, slot: usize) {
    device
        .main
        .begin(from.view().tile::<m![Tap], 1, m![BRows, 1 # Tap, Vr]>(slot))
        .fetch::<m![BRows], m![Vr]>()
        .collect::<m![BRows], m![Vr]>()
        .commit_trim::<m![Vr]>()
        .commit_view(window.view_mut().tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Vr]>(slot));
}

/// [`value_conv_rows`] over windows already in FP32.
pub(crate) fn value_conv_wide(device: &mut Device, window: &ValueWindow, taps: &Vrf<m![Tap, Vr]>) -> Dm<m![BRows, Vr]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![BRows, Tap], m![Vr]>()
        .collect::<m![BRows, Tap], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BRows, Tap, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![BRows, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![BRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

#[allow(clippy::too_many_arguments)]
fn gdn_prep_body_vt(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut PreparedKeyChunk,
    k_out: &mut PreparedKeyChunk,
    v_out: &mut PreparedValueChunk,
    kq_out: &mut PreparedDotChunk,
    gates_out: &mut PreparedGateChunk,
) {
    let qbase: KeyDm<m![Tap, Kd]> = q_taps.to_dm(&mut device.tdma);
    let kbase: KeyDm<m![Tap, Kd]> = k_taps.to_dm(&mut device.tdma);
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    macro_rules! phase_taps {
        ($p:expr) => {{
            let mut q: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut k: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut v: Dm<m![Tap, Vr]> = DmTensor::new();
            for slot in 0..4 {
                let tap = (slot + 4 - $p) % 4;
                qbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    q.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                kbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    k.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                vbase.view().tile::<m![Tap], 1, m![1 # Tap, Vr]>(tap).to_dm_view(
                    &mut device.tdma,
                    v.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Vr]>(slot),
                );
            }
            (q, k, v)
        }};
    }
    let (q0, k0, v0) = phase_taps!(0);
    let (q1, k1, v1) = phase_taps!(1);
    let (q2, k2, v2) = phase_taps!(2);
    let (q3, k3, v3) = phase_taps!(3);
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    for group in 0..4 {
        let first = group * GRows::SIZE;
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = ab
            .view()
            .tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = unsafe { inputs.reshape() };
        let pairs = gates_rows(device, &inputs, &shift, &sign, &factor);
        pairs
            .view()
            .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
            .to_hbm_view(
                &mut device.tdma,
                gates_out
                    .view_mut()
                    .tile::<m![PGroup4], 1, m![PGroup4 = 1 #{!} 4, Kh, Vg, GRows, Gab]>(group),
            );
    }
    let mut q_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut k_all: PrepDm<KeySl, m![Kd]> = DmTensor::new();
    let mut v_all: PrepDm<Sl, m![Vr]> = DmTensor::new();
    let mut kq_all: PrepDm<KeySl, One> = DmTensor::new();
    macro_rules! prep_phase {
        ($phase:expr, $group:ident, [$($slot:expr),*], ($qw:ident, $kw:ident, $vw:ident), $qr:ident, $kr:ident, $vr:ident) => {{
            let phase = $phase;
            // Phase 0 fills all four slots; phase p >= 1 re-loads only slot p - 1, the one whose
            // row stepped forward while the other slots still hold phase p - 1's rows.
            $({
                let shift = ($slot + 4 - phase) % 4;
                prep_key_window(device, ext, (shift, phase, $group, 0), &mut $qw, $slot);
                prep_key_window(device, ext, (shift, phase, $group, 1), &mut $kw, $slot);
            })*
                let qt = device
                    .sub
                    .begin($qr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let qc = key_conv_rows(device, &$qw, &qt);
                drop(qt);
                let kt = device
                    .sub
                    .begin($kr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let kc = key_conv_rows(device, &$kw, &kt);
                drop(kt);
                let vt = device
                    .sub
                    .begin($vr.view())
                    .fetch::<m![Tap], m![Vr]>()
                    .collect::<m![Tap], m![Vr]>()
                    .to_vrf();
                let vc = value_conv_wide(device, &$vw, &vt);
                drop(vt);
                let qa = key_silu_rows(device, &qc);
                let ka = key_silu_rows(device, &kc);
                let at = (phase, $group);
                value_silu_into(device, &vc, &mut v_all, at);
                l2_normalized_into(device, &qa, 0.088_388_35, &mut q_all, at);
                l2_normalized_into(device, &ka, 1.0, &mut k_all, at);
                prepared_dots_into(device, &q_all, &k_all, &mut kq_all, at);
        }};
    }
    for group in 0..2 {
        let mut qw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        let mut kw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        // Phase 0's windows are the group's 64 rows in order; phase p moves slot p - 1 four rows on.
        let mut vw: ValueWindow = DmTensor::new();
        value_rows4(device, ext, group * 64, &mut vw);
        let mut ahead: ValueWindow = DmTensor::new();
        value_rows3(device, ext, group * 64 + 3, &mut ahead);
        prep_phase!(0, group, [0, 1, 2, 3], (qw, kw, vw), q0, k0, v0);
        value_slot(device, &ahead, &mut vw, 0);
        prep_phase!(1, group, [0], (qw, kw, vw), q1, k1, v1);
        value_slot(device, &ahead, &mut vw, 1);
        prep_phase!(2, group, [1], (qw, kw, vw), q2, k2, v2);
        value_slot(device, &ahead, &mut vw, 2);
        prep_phase!(3, group, [2], (qw, kw, vw), q3, k3, v3);
    }
    store_prepared(device, q_all, k_all, v_all, kq_all, q_out, k_out, v_out, kq_out);
}

/// [`gdn_prep_body_vt`] with the q and k rows committed as BF16 and no dots. The value path, the
/// gates and every convolution are unchanged; only `q_all` / `k_all` hold BF16 and the store drops
/// the dots.
#[allow(clippy::too_many_arguments)]
fn gdn_prep_body_b16(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    ab: &GateInputChunk,
    q_taps: &KeyTaps,
    k_taps: &KeyTaps,
    v_taps: &ValueTaps,
    shift: &GateConstants,
    sign: &GateConstants,
    factor: &GateConstants,
    q_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    k_out: &mut super::qwen4_gdn_mx::KeyChunk16,
    v_out: &mut PreparedValueChunk,
    gates_out: &mut PreparedGateChunk,
) {
    let qbase: KeyDm<m![Tap, Kd]> = q_taps.to_dm(&mut device.tdma);
    let kbase: KeyDm<m![Tap, Kd]> = k_taps.to_dm(&mut device.tdma);
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    macro_rules! phase_taps {
        ($p:expr) => {{
            let mut q: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut k: KeyDm<m![Tap, Kd]> = DmTensor::new();
            let mut v: Dm<m![Tap, Vr]> = DmTensor::new();
            for slot in 0..4 {
                let tap = (slot + 4 - $p) % 4;
                qbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    q.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                kbase.view().tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap).to_dm_view(
                    &mut device.tdma,
                    k.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
                );
                vbase.view().tile::<m![Tap], 1, m![1 # Tap, Vr]>(tap).to_dm_view(
                    &mut device.tdma,
                    v.view_mut().tile::<m![Tap], 1, m![1 #{!} Tap, Vr]>(slot),
                );
            }
            (q, k, v)
        }};
    }
    let (q0, k0, v0) = phase_taps!(0);
    let (q1, k1, v1) = phase_taps!(1);
    let (q2, k2, v2) = phase_taps!(2);
    let (q3, k3, v3) = phase_taps!(3);
    let shift: Dm<m![Gab]> = shift.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = sign.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = factor.to_dm(&mut device.tdma);
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);
    for group in 0..4 {
        let first = group * GRows::SIZE;
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![PRows = 32, Gab]> = ab
            .view()
            .tile::<m![PRows], 32, m![Kh, Vg, PRows = 32 # PRows, Gab]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: the tile's 32 rows are in order.
        let inputs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Gab]> = unsafe { inputs.reshape() };
        let pairs = gates_rows(device, &inputs, &shift, &sign, &factor);
        pairs
            .view()
            .slice_tile::<m![Vc], 1, m![Kh, 1 # Vc]>(0)
            .to_hbm_view(
                &mut device.tdma,
                gates_out
                    .view_mut()
                    .tile::<m![PGroup4], 1, m![PGroup4 = 1 #{!} 4, Kh, Vg, GRows, Gab]>(group),
            );
    }
    let mut q_all: PrepDm16<KeySl, m![Kd]> = DmTensor::new();
    let mut k_all: PrepDm16<KeySl, m![Kd]> = DmTensor::new();
    let mut v_all: PrepDm<Sl, m![Vr]> = DmTensor::new();
    macro_rules! prep_phase {
        ($phase:expr, $group:ident, [$($slot:expr),*], ($qw:ident, $kw:ident, $vw:ident), $qr:ident, $kr:ident, $vr:ident) => {{
            let phase = $phase;
            // Phase 0 fills all four slots; phase p >= 1 re-loads only slot p - 1, the one whose
            // row stepped forward while the other slots still hold phase p - 1's rows.
            $({
                let shift = ($slot + 4 - phase) % 4;
                prep_key_window(device, ext, (shift, phase, $group, 0), &mut $qw, $slot);
                prep_key_window(device, ext, (shift, phase, $group, 1), &mut $kw, $slot);
            })*
                let qt = device
                    .sub
                    .begin($qr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let qc = key_conv_rows(device, &$qw, &qt);
                drop(qt);
                let kt = device
                    .sub
                    .begin($kr.view())
                    .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
                    .to_vrf();
                let kc = key_conv_rows(device, &$kw, &kt);
                drop(kt);
                let vt = device
                    .sub
                    .begin($vr.view())
                    .fetch::<m![Tap], m![Vr]>()
                    .collect::<m![Tap], m![Vr]>()
                    .to_vrf();
                let vc = value_conv_wide(device, &$vw, &vt);
                drop(vt);
                let qa = key_silu_rows(device, &qc);
                let ka = key_silu_rows(device, &kc);
                let at = (phase, $group);
                value_silu_into(device, &vc, &mut v_all, at);
                l2_normalized_into_b16(device, &qa, 0.088_388_35, &mut q_all, at);
                l2_normalized_into_b16(device, &ka, 1.0, &mut k_all, at);
        }};
    }
    for group in 0..2 {
        let mut qw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        let mut kw: DmTensor<bf16, Chip, Cl, KeySl, m![BRows, Tap, Kd]> = DmTensor::new();
        // Phase 0's windows are the group's 64 rows in order; phase p moves slot p - 1 four rows on.
        let mut vw: ValueWindow = DmTensor::new();
        value_rows4(device, ext, group * 64, &mut vw);
        let mut ahead: ValueWindow = DmTensor::new();
        value_rows3(device, ext, group * 64 + 3, &mut ahead);
        prep_phase!(0, group, [0, 1, 2, 3], (qw, kw, vw), q0, k0, v0);
        value_slot(device, &ahead, &mut vw, 0);
        prep_phase!(1, group, [0], (qw, kw, vw), q1, k1, v1);
        value_slot(device, &ahead, &mut vw, 1);
        prep_phase!(2, group, [1], (qw, kw, vw), q2, k2, v2);
        value_slot(device, &ahead, &mut vw, 2);
        prep_phase!(3, group, [2], (qw, kw, vw), q3, k3, v3);
    }
    store_prepared_b16(device, q_all, k_all, v_all, q_out, k_out, v_out);
}

/// The state recurrence of 32 prepared rows. All prepared inputs and outputs make one DMA each;
/// the state remains in DM between rows, with the original recurrence's vector chains unchanged.
fn gdn_recur_rows_body(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyRows,
    key: &PreparedKeyRows,
    value: &PreparedValueRows,
    kq: &PreparedDotRows,
    gates: &PreparedGateRows,
) -> DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]> {
    let queries: Dm<m![GRows, Kd]> = query.to_dm(&mut device.tdma);
    let keys: Dm<m![GRows, Kd]> = key.to_dm(&mut device.tdma);
    let values: Dm<m![GRows, Vr]> = value.to_dm(&mut device.tdma);
    let dots: Dm<m![GRows, PLanes]> = kq.to_dm(&mut device.tdma);
    // SAFETY: a dot is lane 0 of its eight.
    let dots: Dm<m![GRows, { One }]> = unsafe { dots.reshape() };
    let pairs: Dm<m![GRows, Gab]> = gates.to_dm(&mut device.tdma);
    // SAFETY: [32, 8] is 256 values in order.
    let pairs: Dm<m![GAll]> = unsafe { pairs.reshape() };
    let s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let (s, outs) = recur_rows(device, s, &queries, &keys, &values, &dots, &pairs);
    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
    outs
}

/// 32 rows of the recurrence from state `s`: the rows' outputs and the state after them.
fn recur_rows(
    device: &mut Device,
    mut s: Dm<m![Kd, Vr]>,
    queries: &Dm<m![GRows, Kd]>,
    keys: &Dm<m![GRows, Kd]>,
    values: &Dm<m![GRows, Vr]>,
    dots: &Dm<m![GRows, { One }]>,
    pairs: &Dm<m![GAll]>,
) -> (Dm<m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    let mut outs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]> = DmTensor::new();
    for r in 0..GRows::SIZE {
        let q = device
            .sub
            .begin(queries.view().tile::<m![GRows], 1, m![1 # GRows, Kd]>(r))
            .fetch::<m![Kd / 8], m![Kd % 8]>()
            .collect::<m![Kd / 8], m![Kd % 8]>()
            .to_vrf();
        let k = device
            .sub
            .begin(keys.view().tile::<m![GRows], 1, m![1 # GRows, Kd]>(r))
            .fetch::<m![Kd / 8], m![Kd % 8]>()
            .collect::<m![Kd / 8], m![Kd % 8]>()
            .to_vrf();
        let kq = device
            .sub
            .begin(dots.view().tile::<m![GRows], 1, m![1 # GRows, { One }]>(r))
            .fetch::<m![1], One>()
            .collect::<m![1], One>()
            .to_vrf();
        let g = row_slot(device, &pairs, r, 0);
        let b = row_slot(device, &pairs, r, 1);
        let sk = state_dot(device, &s, &k);
        let sq = state_dot(device, &s, &q);
        let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let gsk = vrf_channels(device, &gsk);
        let residual = device
            .main
            .begin(values.view().tile::<m![GRows], 1, m![1 # GRows, Vr]>(r))
            .fetch::<m![1], m![Vr]>()
            .collect::<m![1], m![Vr]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &gsk)
            .vector_widen_concat::<m![1], m![Vr]>()
            .vector_final()
            .commit_trim::<m![Vr]>()
            .commit();
        let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
        let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
        let dkq = vrf_channels(device, &dkq);
        rounded_sum_into(device, &gsq, &dkq, &mut outs, r);
        let decayed = state_scale(device, &s, &g);
        let rank_one = outer(device, &delta, &k);
        s = sum(device, &decayed, &rank_one);
    }
    (s, outs)
}

/// `b (v - g sk)` in one pass: `sk` streamed, `v` a VRF row (fuses `channels_one`, `vrf_channels`,
/// the residual and the beta product of [`recur_rows`]).
fn fused_delta(
    device: &mut Device,
    sk: &Dm<m![Vr]>,
    g: &Vrf<One>,
    v: &Vrf<m![Vr]>,
    b: &Vrf<One>,
) -> Dm<m![Vr]> {
    device
        .main
        .begin(sk.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), g)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, v)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), b)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `bf16(g sq + kq delta)` into row `r` of `out` in one pass over the interleaved pair (fuses two
/// `channels_one`, a `vrf_channels` and [`rounded_sum_into`]).
#[allow(clippy::too_many_arguments)]
fn fused_out_into(
    device: &mut Device,
    sq: &Dm<m![Vr]>,
    delta: &Dm<m![Vr]>,
    g: &Vrf<One>,
    kq: &Vrf<One>,
    out: &mut DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>,
    r: usize,
) {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(sq.view(), delta.view())
        .fetch::<m![Side], m![Vr]>()
        .collect::<m![Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![1]>()
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), g, kq)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, Vr]>(r));
}

/// `g s + rank_one` in one pass (fuses [`state_scale`] into [`sum`]).
fn decay_sum(
    device: &mut Device,
    s: &Dm<m![Kd, Vr]>,
    rank_one: &Dm<m![Kd, Vr]>,
    g: &Vrf<One>,
) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(s.view(), rank_one.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), g, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

type RowOperands = (Vrf<m![Kd]>, Vrf<m![Kd]>, Vrf<m![Vr]>, Vrf<One>, Vrf<One>, Vrf<One>);

/// Row `r`'s q, k, v, kq, gate and beta as VRF operands.
fn row_operands(
    device: &mut Device,
    queries: &Dm<m![GRows, Kd]>,
    keys: &Dm<m![GRows, Kd]>,
    values: &Dm<m![GRows, Vr]>,
    dots: &Dm<m![GRows, { One }]>,
    pairs: &Dm<m![GAll]>,
    r: usize,
) -> RowOperands {
    let q = device
        .sub
        .begin(queries.view().tile::<m![GRows], 1, m![1 # GRows, Kd]>(r))
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let k = device
        .sub
        .begin(keys.view().tile::<m![GRows], 1, m![1 # GRows, Kd]>(r))
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let v = device
        .sub
        .begin(values.view().tile::<m![GRows], 1, m![1 # GRows, Vr]>(r))
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .to_vrf();
    let kq = device
        .sub
        .begin(dots.view().tile::<m![GRows], 1, m![1 # GRows, { One }]>(r))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    let g = row_slot(device, pairs, r, 0);
    let b = row_slot(device, pairs, r, 1);
    (q, k, v, kq, g, b)
}

/// [`recur_rows`] with fused passes (default; QWEN4_GDN_FUSED=0 selects the old kernel): 8 main-engine passes a token instead of 11, and the next row's VRF operands prefetched.
/// The same products in the same f32 order except `g * sk` / `g * sq` and the final sums, which
/// round identically (one product, one add each).
fn recur_rows_fused(
    device: &mut Device,
    mut s: Dm<m![Kd, Vr]>,
    queries: &Dm<m![GRows, Kd]>,
    keys: &Dm<m![GRows, Kd]>,
    values: &Dm<m![GRows, Vr]>,
    dots: &Dm<m![GRows, { One }]>,
    pairs: &Dm<m![GAll]>,
) -> (Dm<m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    let mut outs: DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]> = DmTensor::new();
    // Row r + 1's VRF operands load while row r computes: none of them depend on the state.
    let mut cur = row_operands(device, queries, keys, values, dots, pairs, 0);
    for r in 0..GRows::SIZE {
        let (q, k, v, kq, g, b) = cur;
        let sk = state_dot(device, &s, &k);
        let sq = state_dot(device, &s, &q);
        cur = row_operands(device, queries, keys, values, dots, pairs, (r + 1) % GRows::SIZE);
        let delta = fused_delta(device, &sk, &g, &v, &b);
        let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
        let dkq = vrf_channels(device, &dkq);
        rounded_sum_into(device, &gsq, &dkq, &mut outs, r);
        let rank_one = outer(device, &delta, &k);
        s = decay_sum(device, &s, &rank_one, &g);
    }
    (s, outs)
}

/// [`gdn_recur_chunk_t`] over [`recur_rows_fused`] (default; QWEN4_GDN_FUSED=0 for the old kernel).
#[device(chip = 1)]
pub fn gdn_recur_chunk_f(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyChunk,
    key: &PreparedKeyChunk,
    value: &PreparedValueChunk,
    kq: &PreparedDotChunk,
    gates: &PreparedGateChunk,
    out: &mut OutputChunkT,
) {
    type Inputs = (
        Dm<m![GRows, Kd]>,
        Dm<m![GRows, Kd]>,
        Dm<m![GRows, Vr]>,
        Dm<m![GRows, { One }]>,
        Dm<m![GAll]>,
    );
    let load = |device: &mut Device, group: usize| -> Inputs {
        let gv = gates
            .view()
            .tile::<m![PGroup4], 1, m![PGroup4 = 1 # 4, Kh, Vg, GRows, Gab]>(group);
        let pairs: Dm<m![GRows, Gab]> = gv.to_dm(&mut device.tdma);
        let dots: Dm<m![GRows, PLanes]> = kq
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, PLanes]>(group)
            .to_dm(&mut device.tdma);
        let values: Dm<m![GRows, Vr]> = value
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Kh, Vg, Vc, GRows, Vr]>(group)
            .to_dm(&mut device.tdma);
        let queries: Dm<m![GRows, Kd]> = query
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(group)
            .to_dm(&mut device.tdma);
        let keys: Dm<m![GRows, Kd]> = key
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(group)
            .to_dm(&mut device.tdma);
        // SAFETY: a dot is lane 0 of its eight; [32, 8] gates are 256 values in order.
        unsafe { (queries, keys, values, dots.reshape(), pairs.reshape()) }
    };
    let mut s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = load(device, 0);
    #[unroll]
    for group in 0..3 {
        // The next group's inputs load while this group computes.
        let next = load(device, group + 1);
        let (queries, keys, values, dots, pairs) = &cur;
        let (after, outs) = recur_rows_fused(device, s, queries, keys, values, dots, pairs);
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, group));
        cur = next;
    }
    let (queries, keys, values, dots, pairs) = &cur;
    let (after, outs) = recur_rows_fused(device, s, queries, keys, values, dots, pairs);
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// [`gdn_recur_rows_body`] with row-major output.
#[device(chip = 1)]
pub fn gdn_recur_rows(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyRows,
    key: &PreparedKeyRows,
    value: &PreparedValueRows,
    kq: &PreparedDotRows,
    gates: &PreparedGateRows,
    out: &mut OutputRows,
) {
    let outs = gdn_recur_rows_body(device, state, query, key, value, kq, gates);
    outs.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// [`gdn_recur_rows_body`] into rows `group * 32..group * 32 + 32` of slice-major output.
#[device(chip = 1)]
pub fn gdn_recur_rows_t(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyRows,
    key: &PreparedKeyRows,
    value: &PreparedValueRows,
    kq: &PreparedDotRows,
    gates: &PreparedGateRows,
    out: &mut OutputChunkT,
    group: &HbmScalar<usize>,
) {
    let outs = gdn_recur_rows_body(device, state, query, key, value, kq, gates);
    let group = group.to_spm(&mut device.tdma);
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, group));
}

/// The chunk's 128 rows in one launch (innergate 2026-12-17): the state loaded and stored once instead of once
/// per 32 rows, and each group's inputs free to load while the group before it computes. The same arithmetic in
/// the same order as four [`gdn_recur_rows_t`] launches.
#[device(chip = 1)]
pub fn gdn_recur_chunk_t(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyChunk,
    key: &PreparedKeyChunk,
    value: &PreparedValueChunk,
    kq: &PreparedDotChunk,
    gates: &PreparedGateChunk,
    out: &mut OutputChunkT,
) {
    type Inputs = (
        Dm<m![GRows, Kd]>,
        Dm<m![GRows, Kd]>,
        Dm<m![GRows, Vr]>,
        Dm<m![GRows, { One }]>,
        Dm<m![GAll]>,
    );
    let load = |device: &mut Device, group: usize| -> Inputs {
        let gv = gates
            .view()
            .tile::<m![PGroup4], 1, m![PGroup4 = 1 # 4, Kh, Vg, GRows, Gab]>(group);
        let pairs: Dm<m![GRows, Gab]> = gv.to_dm(&mut device.tdma);
        let dots: Dm<m![GRows, PLanes]> = kq
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, PLanes]>(group)
            .to_dm(&mut device.tdma);
        let values: Dm<m![GRows, Vr]> = value
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Kh, Vg, Vc, GRows, Vr]>(group)
            .to_dm(&mut device.tdma);
        let queries: Dm<m![GRows, Kd]> = query
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(group)
            .to_dm(&mut device.tdma);
        let keys: Dm<m![GRows, Kd]> = key
            .view()
            .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(group)
            .to_dm(&mut device.tdma);
        // SAFETY: a dot is lane 0 of its eight; [32, 8] gates are 256 values in order.
        unsafe { (queries, keys, values, dots.reshape(), pairs.reshape()) }
    };
    let mut s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = load(device, 0);
    #[unroll]
    for group in 0..3 {
        // The next group's inputs load while this group computes.
        let next = load(device, group + 1);
        let (queries, keys, values, dots, pairs) = &cur;
        let (after, outs) = recur_rows(device, s, queries, keys, values, dots, pairs);
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, group));
        cur = next;
    }
    let (queries, keys, values, dots, pairs) = &cur;
    let (after, outs) = recur_rows(device, s, queries, keys, values, dots, pairs);
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

impl GdnSequence {
    /// 128 rows (innergate prefill): `ext` holds 3 + 128 projected rows of `QKV_ROW` bytes, the
    /// chunk's from row 3; this fills rows 0-2 from the conv ring, submits `gdn_rows` four times
    /// (gate inputs `ab`, 128 rows of 512 bytes; outputs into `out`, 128 rows of 8 KB), then puts
    /// the chunk's last 3 rows in the ring.
    pub fn submit_rows(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        self.submit_rows_impl(device, weights, ext, ab, out, work, false)
    }

    /// [`Self::submit_rows`] with the chunk's output in slice-major order.
    pub fn submit_rows_t(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        self.submit_rows_impl(device, weights, ext, ab, out, work, true)
    }

    fn submit_rows_impl(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
        transposed: bool,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let part = |row: usize, at: usize, bytes: usize| {
            ext.alias(row * QKV_ROW + at..row * QKV_ROW + at + bytes)
                .map_err(other)
        };
        let at = self.seen % 4;
        let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
        if std::env::var_os("QWEN4_GDN_RING_EACH").is_some() {
            for (j, &slot) in order.iter().enumerate() {
                let mut q: KeyRow = tensor(&part(j, 0, 4096)?)?;
                let mut k: KeyRow = tensor(&part(j, 4096, 4096)?)?;
                let mut v: ValueRow = tensor(&part(j, 8192, 8192)?)?;
                work.push(pending(
                    launch(copy_key, (&mut *device, &self.q[slot], &mut q)).submit(),
                ));
                work.push(pending(
                    launch(copy_key, (&mut *device, &self.k[slot], &mut k)).submit(),
                ));
                work.push(pending(
                    launch(copy_value, (&mut *device, &self.v[slot], &mut v)).submit(),
                ));
            }
        } else {
            let [a, b, c] = order;
            let (mut q0, mut q1, mut q2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(0, 0, 4096)?)?,
                tensor(&part(1, 0, 4096)?)?,
                tensor(&part(2, 0, 4096)?)?,
            );
            let (mut k0, mut k1, mut k2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(0, 4096, 4096)?)?,
                tensor(&part(1, 4096, 4096)?)?,
                tensor(&part(2, 4096, 4096)?)?,
            );
            let (mut v0, mut v1, mut v2): (ValueRow, ValueRow, ValueRow) = (
                tensor(&part(0, 8192, 8192)?)?,
                tensor(&part(1, 8192, 8192)?)?,
                tensor(&part(2, 8192, 8192)?)?,
            );
            work.push(pending(
                launch(
                    copy_rows3,
                    (
                        &mut *device,
                        (&self.q[a], &self.q[b], &self.q[c]),
                        (&self.k[a], &self.k[b], &self.k[c]),
                        (&self.v[a], &self.v[b], &self.v[c]),
                        (&mut q0, &mut q1, &mut q2),
                        (&mut k0, &mut k1, &mut k2),
                        (&mut v0, &mut v1, &mut v2),
                    ),
                )
                .submit(),
            ));
        }
        for l in 0..4 {
            let rows = ext.alias(l * 32 * QKV_ROW..).map_err(other)?;
            let g: GateRows = tensor(&ab.alias(l * 32 * 512..(l + 1) * 32 * 512).map_err(other)?)?;
            work.push(pending(if transposed {
                let mut o: OutputChunkT = tensor(out)?;
                launch(
                    gdn_rows_t,
                    (
                        &mut *device,
                        &mut self.state,
                        &rows,
                        &g,
                        &weights.q_taps,
                        &weights.k_taps,
                        &weights.v_taps,
                        &weights.shift,
                        &weights.sign,
                        &weights.factor,
                        &mut o,
                        &self.groups[l],
                    ),
                )
                .submit()
            } else {
                let mut o: OutputRows = tensor(
                    &out.alias(l * 32 * 8192..(l + 1) * 32 * 8192)
                        .map_err(other)?,
                )?;
                launch(
                    gdn_rows,
                    (
                        &mut *device,
                        &mut self.state,
                        &rows,
                        &g,
                        &weights.q_taps,
                        &weights.k_taps,
                        &weights.v_taps,
                        &weights.shift,
                        &weights.sign,
                        &weights.factor,
                        &mut o,
                    ),
                )
                .submit()
            }));
        }
        if std::env::var_os("QWEN4_GDN_RING_EACH").is_some() {
            for (j, &slot) in order.iter().enumerate() {
                let q: KeyRow = tensor(&part(128 + j, 0, 4096)?)?;
                let k: KeyRow = tensor(&part(128 + j, 4096, 4096)?)?;
                let v: ValueRow = tensor(&part(128 + j, 8192, 8192)?)?;
                work.push(pending(
                    launch(copy_key, (&mut *device, &q, &mut self.q[slot])).submit(),
                ));
                work.push(pending(
                    launch(copy_key, (&mut *device, &k, &mut self.k[slot])).submit(),
                ));
                work.push(pending(
                    launch(copy_value, (&mut *device, &v, &mut self.v[slot])).submit(),
                ));
            }
        } else {
            let (q0, q1, q2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(128, 0, 4096)?)?,
                tensor(&part(129, 0, 4096)?)?,
                tensor(&part(130, 0, 4096)?)?,
            );
            let (k0, k1, k2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(128, 4096, 4096)?)?,
                tensor(&part(129, 4096, 4096)?)?,
                tensor(&part(130, 4096, 4096)?)?,
            );
            let (v0, v1, v2): (ValueRow, ValueRow, ValueRow) = (
                tensor(&part(128, 8192, 8192)?)?,
                tensor(&part(129, 8192, 8192)?)?,
                tensor(&part(130, 8192, 8192)?)?,
            );
            let [dq0, dq1, dq2] = self.q.get_disjoint_mut(order).map_err(io::Error::other)?;
            let [dk0, dk1, dk2] = self.k.get_disjoint_mut(order).map_err(io::Error::other)?;
            let [dv0, dv1, dv2] = self.v.get_disjoint_mut(order).map_err(io::Error::other)?;
            work.push(pending(
                launch(
                    copy_rows3,
                    (
                        &mut *device,
                        (&q0, &q1, &q2),
                        (&k0, &k1, &k2),
                        (&v0, &v1, &v2),
                        (dq0, dq1, dq2),
                        (dk0, dk1, dk2),
                        (dv0, dv1, dv2),
                    ),
                )
                .submit(),
            ));
        }
        self.seen += 128;
        Ok(())
    }

    /// [`Self::submit_rows`] through one preparation launch and four recurrence launches. The
    /// preparation buffers live in the submitted work; the conv ring updates are identical.
    pub fn submit_rows_split(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        self.submit_rows_split_impl(device, weights, ext, ab, out, work, false, None, None, None)
    }

    /// [`Self::submit_rows_split`] with the chunk's output in slice-major order.
    pub fn submit_rows_split_t(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        self.submit_rows_split_impl(device, weights, ext, ab, out, work, true, None, None, None)
    }

    /// [`Self::submit_rows_split_t`] over a padded chunk: the first `valid` rows are real, the rest
    /// padding. The gate inputs are capped so the padding rows leave the state as it is, and the
    /// recurrence and the conv ring run over the real rows only. With `next_ext`, the rows buffer of the sequence's
    /// next chunk, the last three rows go there where the path allows, and that chunk takes no copy of its own.
    pub fn submit_rows_split_tail_t(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
        tail: Option<(usize, &furiosa_opt_std::runtime::HbmBuffer)>,
        prep: Option<&PrepScratch>,
        next_ext: Option<&furiosa_opt_std::runtime::HbmBuffer>,
    ) -> io::Result<()> {
        self.submit_rows_split_impl(device, weights, ext, ab, out, work, true, tail, prep, next_ext)
    }

    fn submit_rows_split_impl(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        ext: &furiosa_opt_std::runtime::HbmBuffer,
        ab: &furiosa_opt_std::runtime::HbmBuffer,
        out: &furiosa_opt_std::runtime::HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
        transposed: bool,
        tail: Option<(usize, &furiosa_opt_std::runtime::HbmBuffer)>,
        prep: Option<&PrepScratch>,
        next_ext: Option<&furiosa_opt_std::runtime::HbmBuffer>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        use furiosa_opt_std::runtime::HbmBuffer;
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let part = |row: usize, at: usize, bytes: usize| {
            ext.alias(row * QKV_ROW + at..row * QKV_ROW + at + bytes)
                .map_err(other)
        };
        let at = self.seen % 4;
        let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
        // A padded chunk's conv ring takes its last real rows (`ring`..) instead of the full
        // chunk's last three; `valid` a multiple of 4 keeps `order` right.
        let ring = match tail {
            Some((valid, _)) => {
                if valid % 4 != 0 || valid < 4 || valid >= 128 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a padded chunk's valid count is a multiple of 4 from 4 to 124",
                    ));
                }
                valid
            }
            None => 128,
        };
        // The coefficients, the recurrence and the last copy in one launch ([`super::qwen4_gdn_join`]),
        // on the b16 path.
        let join = super::qwen4_gdn_join::join_on()
            && std::env::var_os("QWEN4_GDN_RING_EACH").is_none();
        if std::mem::take(&mut self.history_ahead) {
            // The chunk before wrote the three history rows.
        } else if std::env::var_os("QWEN4_GDN_RING_EACH").is_some() {
            for (j, &slot) in order.iter().enumerate() {
                let mut q: KeyRow = tensor(&part(j, 0, 4096)?)?;
                let mut k: KeyRow = tensor(&part(j, 4096, 4096)?)?;
                let mut v: ValueRow = tensor(&part(j, 8192, 8192)?)?;
                work.push(pending(
                    launch(copy_key, (&mut *device, &self.q[slot], &mut q)).submit(),
                ));
                work.push(pending(
                    launch(copy_key, (&mut *device, &self.k[slot], &mut k)).submit(),
                ));
                work.push(pending(
                    launch(copy_value, (&mut *device, &self.v[slot], &mut v)).submit(),
                ));
            }
        } else {
            let [a, b, c] = order;
            let (mut q0, mut q1, mut q2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(0, 0, 4096)?)?,
                tensor(&part(1, 0, 4096)?)?,
                tensor(&part(2, 0, 4096)?)?,
            );
            let (mut k0, mut k1, mut k2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(0, 4096, 4096)?)?,
                tensor(&part(1, 4096, 4096)?)?,
                tensor(&part(2, 4096, 4096)?)?,
            );
            let (mut v0, mut v1, mut v2): (ValueRow, ValueRow, ValueRow) = (
                tensor(&part(0, 8192, 8192)?)?,
                tensor(&part(1, 8192, 8192)?)?,
                tensor(&part(2, 8192, 8192)?)?,
            );
            work.push(pending(
                launch(
                    copy_rows3,
                    (
                        &mut *device,
                        (&self.q[a], &self.q[b], &self.q[c]),
                        (&self.k[a], &self.k[b], &self.k[c]),
                        (&self.v[a], &self.v[b], &self.v[c]),
                        (&mut q0, &mut q1, &mut q2),
                        (&mut k0, &mut k1, &mut k2),
                        (&mut v0, &mut v1, &mut v2),
                    ),
                )
                .submit(),
            ));
        }

        // Allocating here held the queue ~90 us a chunk while the chip waited: the prefill passes buffers of its own.
        let own;
        let prep = match prep {
            Some(prep) => prep,
            None => {
                own = PrepScratch::new(device)?;
                &own
            }
        };
        let whole = |b: &HbmBuffer| b.alias(..).map_err(other);
        let (q_b, k_b, v_b) = (whole(&prep.q)?, whole(&prep.k)?, whole(&prep.v)?);
        let (kq_b, gates_b) = (whole(&prep.kq)?, whole(&prep.gates)?);
        let mut ab_rows: GateInputChunk = tensor(ab)?;
        if let Some((_, caps)) = tail {
            // Cap the padding rows' gate inputs before the prep reads them; the real rows' cap
            // leaves them bit for bit unchanged.
            let caps_rows: GateCaps = tensor(caps)?;
            work.push(pending(
                launch(gdn_cap_rows, (&mut *device, &mut ab_rows, &caps_rows)).submit(),
            ));
        }
        use super::qwen4_gdn_mx::KeyChunk16;
        let one_launch = transposed && std::env::var_os("QWEN4_GDN_RECUR_GROUPS").is_none();
        // 32 tokens at a time (innergate 2026-12-23; rounds in another order); QWEN4_GDN_BLOCKS=0: token by token.
        let blocks = one_launch
            && std::env::var_os("QWEN4_GDN_BLOCKS").as_deref() != Some(std::ffi::OsStr::new("0"));
        // The BF16 matrix-product path (QWEN4_GDN_MX): blocks, the switch on, no PREP_REF/PREP_BCAST,
        // values by the switch. The BF16 keys and queries live in the first half of prep.q / prep.k.
        let b16 = blocks
            && super::qwen4_gdn_mx::gdn_mx()
            && values_by_switch()
            && std::env::var_os("QWEN4_GDN_PREP_REF").is_none()
            && std::env::var_os("QWEN4_GDN_PREP_BCAST").is_none();
        let mut v_rows: PreparedValueChunk = tensor(&v_b)?;
        let mut gate_rows: PreparedGateChunk = tensor(&gates_b)?;
        if b16 {
            let mut q16_rows: KeyChunk16 = tensor(&q_b.alias(..KeyChunk16::size())?)?;
            let mut k16_rows: KeyChunk16 = tensor(&k_b.alias(..KeyChunk16::size())?)?;
            // Each `#[device]` kernel is its own type, so the choice branches the launch, not the fn.
            // `QWEN4_PREP9=0`: `gdn_prep_rows_b16_s8`; `QWEN4_PREP8=0` as well: the old kernel.
            if super::qwen4_prep8::prep9() && super::qwen4_prep8::prep8() {
                let args = (
                    &mut *device,
                    ext,
                    &ab_rows,
                    &weights.q_rtaps,
                    &weights.k_rtaps,
                    &weights.v_rtaps,
                    &weights.shift,
                    &weights.sign,
                    &weights.factor,
                    &mut q16_rows,
                    &mut k16_rows,
                    &mut v_rows,
                    &mut gate_rows,
                );
                work.push(pending(
                    launch(super::qwen4_prep8::gdn_prep_rows_b16_s9, args).submit(),
                ));
            } else if super::qwen4_prep8::prep8() {
                let args = (
                    &mut *device,
                    ext,
                    &ab_rows,
                    &weights.q_taps,
                    &weights.k_taps,
                    &weights.v_taps,
                    &weights.shift,
                    &weights.sign,
                    &weights.factor,
                    &mut q16_rows,
                    &mut k16_rows,
                    &mut v_rows,
                    &mut gate_rows,
                );
                work.push(pending(
                    launch(super::qwen4_prep8::gdn_prep_rows_b16_s8, args).submit(),
                ));
            } else {
                let args = (
                    &mut *device,
                    ext,
                    &ab_rows,
                    &weights.q_taps,
                    &weights.k_taps,
                    &weights.v_taps,
                    &weights.shift,
                    &weights.sign,
                    &weights.factor,
                    &mut q16_rows,
                    &mut k16_rows,
                    &mut v_rows,
                    &mut gate_rows,
                );
                work.push(pending(launch(gdn_prep_rows_b16, args).submit()));
            }
        } else {
            let mut q_rows: PreparedKeyChunk = tensor(&q_b)?;
            let mut k_rows: PreparedKeyChunk = tensor(&k_b)?;
            let mut kq_rows: PreparedDotChunk = tensor(&kq_b)?;
            let args = (
                &mut *device,
                ext,
                &ab_rows,
                &weights.q_taps,
                &weights.k_taps,
                &weights.v_taps,
                &weights.shift,
                &weights.sign,
                &weights.factor,
                &mut q_rows,
                &mut k_rows,
                &mut v_rows,
                &mut kq_rows,
                &mut gate_rows,
            );
            work.push(pending(
                if std::env::var_os("QWEN4_GDN_PREP_REF").is_some() {
                    launch(gdn_prep_rows_ref, args).submit()
                } else if std::env::var_os("QWEN4_GDN_PREP_BCAST").is_some() {
                    launch(gdn_prep_rows_bcast, args).submit()
                } else {
                    if values_by_switch() { launch(gdn_prep_rows_vt, args).submit() } else { launch(gdn_prep_rows, args).submit() }
                },
            ));
        }
        if blocks {
            use super::qwen4_gdn_block::BlockCoefs;
            if b16 {
                use super::qwen4_gdn_mx::{gdn_block_coefs_b16, gdn_recur_blocks_mx};
                let q16: KeyChunk16 = tensor(&q_b.alias(..KeyChunk16::size())?)?;
                let k16: KeyChunk16 = tensor(&k_b.alias(..KeyChunk16::size())?)?;
                let v: PreparedValueChunk = tensor(&v_b)?;
                let gates: PreparedGateChunk = tensor(&gates_b)?;
                let coefs_b = whole(&prep.coefs)?;
                let mut coefs: BlockCoefs = tensor(&coefs_b)?;
                let mut o: OutputChunkT = tensor(out)?;
                if join {
                    // Coefficients, recurrence and the last copy in one launch. The last copy
                    // reads `ext` rows (separate tensor arguments; the launch never writes `ext`) into the
                    // ring slots; `coefs` is one `&mut BlockCoefs`, written by the coefficients part
                    // and read by the recurrence.
                    let (q0, q1, q2): (KeyRow, KeyRow, KeyRow) = (
                        tensor(&part(ring, 0, 4096)?)?,
                        tensor(&part(ring + 1, 0, 4096)?)?,
                        tensor(&part(ring + 2, 0, 4096)?)?,
                    );
                    let (k0, k1, k2): (KeyRow, KeyRow, KeyRow) = (
                        tensor(&part(ring, 4096, 4096)?)?,
                        tensor(&part(ring + 1, 4096, 4096)?)?,
                        tensor(&part(ring + 2, 4096, 4096)?)?,
                    );
                    let (v0, v1, v2): (ValueRow, ValueRow, ValueRow) = (
                        tensor(&part(ring, 8192, 8192)?)?,
                        tensor(&part(ring + 1, 8192, 8192)?)?,
                        tensor(&part(ring + 2, 8192, 8192)?)?,
                    );
                    // Into the next chunk's rows 0-2, or into the ring.
                    let next_ext = next_ext.filter(|_| tail.is_none());
                    let (mut nq, mut nk, mut nv): ([KeyRow; 3], [KeyRow; 3], [ValueRow; 3]);
                    let ([dq0, dq1, dq2], [dk0, dk1, dk2], [dv0, dv1, dv2]) = if let Some(next) = next_ext {
                        let at = |row: usize, at: usize, bytes: usize| {
                            next.alias(row * QKV_ROW + at..row * QKV_ROW + at + bytes)
                                .map_err(other)
                        };
                        nq = [tensor(&at(0, 0, 4096)?)?, tensor(&at(1, 0, 4096)?)?, tensor(&at(2, 0, 4096)?)?];
                        nk = [tensor(&at(0, 4096, 4096)?)?, tensor(&at(1, 4096, 4096)?)?, tensor(&at(2, 4096, 4096)?)?];
                        nv = [tensor(&at(0, 8192, 8192)?)?, tensor(&at(1, 8192, 8192)?)?, tensor(&at(2, 8192, 8192)?)?];
                        self.history_ahead = true;
                        (nq.each_mut(), nk.each_mut(), nv.each_mut())
                    } else {
                        (
                            self.q.get_disjoint_mut(order).map_err(io::Error::other)?,
                            self.k.get_disjoint_mut(order).map_err(io::Error::other)?,
                            self.v.get_disjoint_mut(order).map_err(io::Error::other)?,
                        )
                    };
                    work.push(pending(
                        launch(
                            super::qwen4_gdn_join::gdn_recur_joined,
                            (
                                &mut *device,
                                &mut self.state,
                                &q16,
                                &k16,
                                &v,
                                &gates,
                                &weights.masks,
                                &mut coefs,
                                &mut o,
                                (&q0, &q1, &q2),
                                (&k0, &k1, &k2),
                                (&v0, &v1, &v2),
                                (dq0, dq1, dq2),
                                (dk0, dk1, dk2),
                                (dv0, dv1, dv2),
                            ),
                        )
                        .submit(),
                    ));
                } else {
                    work.push(pending(
                        launch(gdn_block_coefs_b16, (&mut *device, &q16, &k16, &gates, &weights.masks, &mut coefs)).submit(),
                    ));
                    work.push(pending(
                        launch(gdn_recur_blocks_mx, (&mut *device, &mut self.state, &q16, &k16, &v, &coefs, &mut o)).submit(),
                    ));
                }
            } else {
                use super::qwen4_gdn_block::{gdn_block_coefs, gdn_recur_blocks};
                let q: PreparedKeyChunk = tensor(&q_b)?;
                let k: PreparedKeyChunk = tensor(&k_b)?;
                let v: PreparedValueChunk = tensor(&v_b)?;
                let gates: PreparedGateChunk = tensor(&gates_b)?;
                let coefs_b = whole(&prep.coefs)?;
                let mut coefs: BlockCoefs = tensor(&coefs_b)?;
                let mut o: OutputChunkT = tensor(out)?;
                work.push(pending(
                    launch(gdn_block_coefs, (&mut *device, &q, &k, &gates, &weights.masks, &mut coefs)).submit(),
                ));
                work.push(pending(
                    launch(gdn_recur_blocks, (&mut *device, &mut self.state, &q, &k, &v, &coefs, &mut o)).submit(),
                ));
            }
        } else if one_launch {
            let q: PreparedKeyChunk = tensor(&q_b)?;
            let k: PreparedKeyChunk = tensor(&k_b)?;
            let v: PreparedValueChunk = tensor(&v_b)?;
            let kq: PreparedDotChunk = tensor(&kq_b)?;
            let gates: PreparedGateChunk = tensor(&gates_b)?;
            let mut o: OutputChunkT = tensor(out)?;
            work.push(pending(
                if std::env::var_os("QWEN4_GDN_FUSED").as_deref() != Some(std::ffi::OsStr::new("0")) {
                    launch(
                        gdn_recur_chunk_f,
                        (&mut *device, &mut self.state, &q, &k, &v, &kq, &gates, &mut o),
                    )
                    .submit()
                } else {
                    launch(
                        gdn_recur_chunk_t,
                        (&mut *device, &mut self.state, &q, &k, &v, &kq, &gates, &mut o),
                    )
                    .submit()
                },
            ));
        }
        for l in 0..if one_launch { 0 } else { 4 } {
            let group = |buffer: &HbmBuffer, bytes: usize| {
                buffer
                    .alias(l * bytes / 4..(l + 1) * bytes / 4)
                    .map_err(other)
            };
            let q: PreparedKeyRows = tensor(&group(&q_b, PreparedKeyChunk::size())?)?;
            let k: PreparedKeyRows = tensor(&group(&k_b, PreparedKeyChunk::size())?)?;
            let v: PreparedValueRows = tensor(&group(&v_b, PreparedValueChunk::size())?)?;
            let kq: PreparedDotRows = tensor(&group(&kq_b, PreparedDotChunk::size())?)?;
            let gates: PreparedGateRows = tensor(&group(&gates_b, PreparedGateChunk::size())?)?;
            work.push(pending(if transposed {
                let mut o: OutputChunkT = tensor(out)?;
                launch(
                    gdn_recur_rows_t,
                    (
                        &mut *device,
                        &mut self.state,
                        &q,
                        &k,
                        &v,
                        &kq,
                        &gates,
                        &mut o,
                        &self.groups[l],
                    ),
                )
                .submit()
            } else {
                let mut o: OutputRows = tensor(
                    &out.alias(l * 32 * 8192..(l + 1) * 32 * 8192)
                        .map_err(other)?,
                )?;
                launch(
                    gdn_recur_rows,
                    (
                        &mut *device,
                        &mut self.state,
                        &q,
                        &k,
                        &v,
                        &kq,
                        &gates,
                        &mut o,
                    ),
                )
                .submit()
            }));
        }
        if std::env::var_os("QWEN4_GDN_RING_EACH").is_some() {
            for (j, &slot) in order.iter().enumerate() {
                let q: KeyRow = tensor(&part(ring + j, 0, 4096)?)?;
                let k: KeyRow = tensor(&part(ring + j, 4096, 4096)?)?;
                let v: ValueRow = tensor(&part(ring + j, 8192, 8192)?)?;
                work.push(pending(
                    launch(copy_key, (&mut *device, &q, &mut self.q[slot])).submit(),
                ));
                work.push(pending(
                    launch(copy_key, (&mut *device, &k, &mut self.k[slot])).submit(),
                ));
                work.push(pending(
                    launch(copy_value, (&mut *device, &v, &mut self.v[slot])).submit(),
                ));
            }
        } else if !(join && b16) {
            let (q0, q1, q2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(ring, 0, 4096)?)?,
                tensor(&part(ring + 1, 0, 4096)?)?,
                tensor(&part(ring + 2, 0, 4096)?)?,
            );
            let (k0, k1, k2): (KeyRow, KeyRow, KeyRow) = (
                tensor(&part(ring, 4096, 4096)?)?,
                tensor(&part(ring + 1, 4096, 4096)?)?,
                tensor(&part(ring + 2, 4096, 4096)?)?,
            );
            let (v0, v1, v2): (ValueRow, ValueRow, ValueRow) = (
                tensor(&part(ring, 8192, 8192)?)?,
                tensor(&part(ring + 1, 8192, 8192)?)?,
                tensor(&part(ring + 2, 8192, 8192)?)?,
            );
            let [dq0, dq1, dq2] = self.q.get_disjoint_mut(order).map_err(io::Error::other)?;
            let [dk0, dk1, dk2] = self.k.get_disjoint_mut(order).map_err(io::Error::other)?;
            let [dv0, dv1, dv2] = self.v.get_disjoint_mut(order).map_err(io::Error::other)?;
            work.push(pending(
                launch(
                    copy_rows3,
                    (
                        &mut *device,
                        (&q0, &q1, &q2),
                        (&k0, &k1, &k2),
                        (&v0, &v1, &v2),
                        (dq0, dq1, dq2),
                        (dk0, dk1, dk2),
                        (dv0, dv1, dv2),
                    ),
                )
                .submit(),
            ));
        }
        self.seen += ring;
        Ok(())
    }
}

/// One path's (old or new) buffers for [`tokens4_check`]: the batch's sequences, the group
/// indices and spares, and the chunk's output.
struct Tokens4Set {
    sequences: Vec<GdnSequence>,
    users: GdnUsers,
    out: furiosa_opt_std::runtime::HbmBuffer,
}

/// Two decode-step kernels on the same random content (innergate): two sets of sequences that
/// start from the same random state and ring, five tokens in a row with the same `qkv` and `ab`
/// for both kernels, the output's rows `0..users` of the chunk and, after the fifth, every user's
/// snapshot compared in bits, for every user count of `users` under the report's `label`. Then,
/// for 16 users, microseconds a `submit_tokens4_with` call over `n` calls queued back to back,
/// the old and the new alternating twice each.
pub async fn tokens_check(
    device: &mut Device,
    n: usize,
    old: TokenKernels,
    new: TokenKernels,
    label: &str,
    users: &[usize],
) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0xa447_7c15_9e37_79b9u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
    async fn upload(
        device: &mut Device,
        bytes: Vec<u8>,
    ) -> io::Result<furiosa_opt_std::runtime::HbmBuffer> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let host = HostBuffer::from_vec(bytes);
        host.slice(..)
            .map_err(other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)
    }
    let bf16_bytes = |v: &[bf16]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    let differ_u16 = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();

    // The weights, random in the host layouts `GdnWeights::new` takes, in join_check's ranges.
    let n_key_taps = Kh::SIZE * (Kd::SIZE / 16) * Tap::SIZE * 16;
    let n_val_taps = Kh::SIZE * Vg::SIZE * Vc::SIZE * Tap::SIZE * Vr::SIZE;
    let q_taps: Vec<f32> = (0..n_key_taps).map(|_| 0.5 * unit(next()) - 0.25).collect();
    let k_taps: Vec<f32> = (0..n_key_taps).map(|_| 0.5 * unit(next()) - 0.25).collect();
    let v_taps: Vec<f32> = (0..n_val_taps).map(|_| 0.5 * unit(next()) - 0.25).collect();
    let (mut shift_v, mut sign_v, mut factor_v) =
        (vec![0f32; 256], vec![0f32; 256], vec![0f32; 256]);
    for head in 0..32 {
        shift_v[head * 8] = 2.0 * unit(next());
        sign_v[head * 8] = 1.0;
        sign_v[head * 8 + 1] = -1.0;
        factor_v[head * 8] = -(4.0 * unit(next())).exp();
        factor_v[head * 8 + 1] = -1.0;
    }
    let weights =
        GdnWeights::new(device, q_taps, k_taps, v_taps, shift_v, sign_v, factor_v).await?;

    let n_state = Vg::SIZE * Kh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE;
    let n_key_row = Kh::SIZE * Kd::SIZE;
    let n_val_row = Kh::SIZE * Vg::SIZE * Vc::SIZE * Vr::SIZE;
    let n_ab = Kh::SIZE * Vg::SIZE * Gab::SIZE;
    let ring_bits = |s: &GdnSnapshot| -> Vec<u16> {
        let mut v = Vec::new();
        for slot in 0..4 {
            v.extend(s.q[slot].iter().map(|x| x.to_bits()));
            v.extend(s.k[slot].iter().map(|x| x.to_bits()));
            v.extend(s.v[slot].iter().map(|x| x.to_bits()));
        }
        v
    };

    let mut report = Vec::new();
    let mut sixteen: Option<(Tokens4Set, Tokens4Set)> = None;
    for &users in users {
        // The shared random content: every sequence's state and ring rows, `seen` the user's
        // index so that one group of four sees all four ring phases.
        let snaps: Vec<GdnSnapshot> = (0..users)
            .map(|u| GdnSnapshot {
                state: (0..n_state).map(|_| 0.2 * unit(next()) - 0.1).collect(),
                q: (0..4)
                    .map(|_| {
                        (0..n_key_row)
                            .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                            .collect()
                    })
                    .collect(),
                k: (0..4)
                    .map(|_| {
                        (0..n_key_row)
                            .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                            .collect()
                    })
                    .collect(),
                v: (0..4)
                    .map(|_| {
                        (0..n_val_row)
                            .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                            .collect()
                    })
                    .collect(),
                seen: u,
            })
            .collect();
        // The two sets, from the same content; the outputs start filled so a row a kernel does
        // not write shows.
        let mut sets = Vec::new();
        for fill in [0x7fu8, 0xffu8] {
            let mut sequences = Vec::new();
            for snap in &snaps {
                let mut sequence = GdnSequence::new(device).await?;
                sequence.restore(device, snap).await?;
                sequences.push(sequence);
            }
            sets.push(Tokens4Set {
                sequences,
                users: GdnUsers::new(device).await?,
                out: upload(device, vec![fill; OutputChunkT::size()]).await?,
            });
        }
        let mut set_o = sets.remove(0);
        let mut set_n = sets.remove(0);
        // A kernel image's first launch in a process may miscompute: one uncounted token each, then the content again.
        {
            let zeros = upload(device, vec![0u8; 16 * QKV_ROW]).await?;
            let scratch = upload(device, vec![0u8; OutputChunkT::size()]).await?;
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for (kernels, set) in [(old, &mut set_o), (new, &mut set_n)] {
                let mut seqs: Vec<&mut GdnSequence> = set.sequences.iter_mut().collect();
                submit_tokens4_with(kernels, device, &weights, &mut set.users, &mut seqs, &zeros, &zeros, &scratch, &mut work)?;
            }
            for w in work {
                w.await?;
            }
            for set in [&mut set_o, &mut set_n] {
                for (sequence, snap) in set.sequences.iter_mut().zip(&snaps) {
                    sequence.restore(device, snap).await?;
                }
            }
        }

        // Five tokens in a row, the same `qkv` and `ab` for both kernels.
        for t in 0..5 {
            let qkv_vals: Vec<bf16> = (0..16 * QKV_ROW / 2)
                .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                .collect();
            let ab_vals: Vec<bf16> = (0..16 * n_ab)
                .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                .collect();
            let qkv = upload(device, bf16_bytes(&qkv_vals)).await?;
            let ab = upload(device, bf16_bytes(&ab_vals)).await?;
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            {
                let mut seqs: Vec<&mut GdnSequence> = set_o.sequences.iter_mut().collect();
                submit_tokens4_with(
                    old,
                    device,
                    &weights,
                    &mut set_o.users,
                    &mut seqs,
                    &qkv,
                    &ab,
                    &set_o.out,
                    &mut work,
                )?;
            }
            {
                let mut seqs: Vec<&mut GdnSequence> = set_n.sequences.iter_mut().collect();
                submit_tokens4_with(
                    new,
                    device,
                    &weights,
                    &mut set_n.users,
                    &mut seqs,
                    &qkv,
                    &ab,
                    &set_n.out,
                    &mut work,
                )?;
            }
            for w in work {
                w.await?;
            }
            // The written output rows of the batch's users, in bits. The `Chunk` axis is the row;
            // `Vr` is the fastest axis, so the row of flat index `i` is `(i / Vr) % Chunk`.
            let out_o: OutputChunkT = super::qwen4_arena::tensor(&set_o.out)?;
            let out_n: OutputChunkT = super::qwen4_arena::tensor(&set_n.out)?;
            let vals_o = out_o
                .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let vals_n = out_n
                .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let in_rows = |i: usize| (i / Vr::SIZE) % Chunk::SIZE < users;
            let out_o_bits: Vec<u16> = vals_o
                .iter()
                .enumerate()
                .filter(|(i, _)| in_rows(*i))
                .map(|(_, x)| x.to_bits())
                .collect();
            let out_n_bits: Vec<u16> = vals_n
                .iter()
                .enumerate()
                .filter(|(i, _)| in_rows(*i))
                .map(|(_, x)| x.to_bits())
                .collect();
            report.push((
                format!("{label} {users} token {t} out differ of {}", out_o_bits.len()),
                differ_u16(&out_o_bits, &out_n_bits) as f64,
            ));
            if t == 4 {
                // After the fifth: every user's snapshot, state bits and all four ring slots.
                let mut nonfinite = 0usize;
                let mut largest = 0f32;
                for (i, x) in vals_n.iter().enumerate() {
                    if in_rows(i) {
                        let f = x.to_f32();
                        if !f.is_finite() {
                            nonfinite += 1;
                        }
                        largest = largest.max(f.abs());
                    }
                }
                let mut state_differ = 0usize;
                let mut state_total = 0usize;
                let mut ring_differ = 0usize;
                let mut ring_total = 0usize;
                for u in 0..users {
                    let snap_o = set_o.sequences[u].snapshot(device).await?;
                    let snap_n = set_n.sequences[u].snapshot(device).await?;
                    let st_o = snap_o.state_bits();
                    let st_n = snap_n.state_bits();
                    state_total += st_o.len();
                    state_differ += st_o.iter().zip(&st_n).filter(|(a, b)| a != b).count();
                    nonfinite += snap_n.state().iter().filter(|x| !x.is_finite()).count();
                    let ro = ring_bits(&snap_o);
                    let rn = ring_bits(&snap_n);
                    ring_total += ro.len();
                    ring_differ += differ_u16(&ro, &rn);
                }
                report.push((
                    format!("{label} {users} state differ of {state_total}"),
                    state_differ as f64,
                ));
                report.push((
                    format!("{label} {users} ring differ of {ring_total}"),
                    ring_differ as f64,
                ));
                report.push((format!("{label} {users} non-finite"), nonfinite as f64));
                report.push((
                    format!("{label} {users} largest output"),
                    f64::from(largest),
                ));
            }
        }
        if users == 16 {
            sixteen = Some((set_o, set_n));
        }
    }

    // The timing, for 16 users: n calls queued back to back, the clock before the first submit
    // and after the last await, the old and the new alternating twice each.
    if let Some((mut set_o, mut set_n)) = sixteen {
        let qkv_t = upload(
            device,
            bf16_bytes(
                &(0..16 * QKV_ROW / 2)
                    .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                    .collect::<Vec<bf16>>(),
            ),
        )
        .await?;
        let ab_t = upload(
            device,
            bf16_bytes(
                &(0..16 * n_ab)
                    .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
                    .collect::<Vec<bf16>>(),
            ),
        )
        .await?;
        for _ in 0..2 {
            let t0 = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                let mut seqs: Vec<&mut GdnSequence> = set_o.sequences.iter_mut().collect();
                submit_tokens4_with(
                    old,
                    device,
                    &weights,
                    &mut set_o.users,
                    &mut seqs,
                    &qkv_t,
                    &ab_t,
                    &set_o.out,
                    &mut work,
                )?;
            }
            for w in work {
                w.await?;
            }
            report.push(("old us".into(), t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
            let t0 = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                let mut seqs: Vec<&mut GdnSequence> = set_n.sequences.iter_mut().collect();
                submit_tokens4_with(
                    new,
                    device,
                    &weights,
                    &mut set_n.users,
                    &mut seqs,
                    &qkv_t,
                    &ab_t,
                    &set_n.out,
                    &mut work,
                )?;
            }
            for w in work {
                w.await?;
            }
            report.push(("new us".into(), t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }
    }
    Ok(report)
}

/// [`gdn_tokens4`] against [`gdn_tokens4_p`] (innergate): [`tokens_check`] with the fixed pair,
/// so its output does not change.
pub async fn tokens4_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    tokens_check(
        device,
        n,
        TokenKernels::Four,
        TokenKernels::FourOverlapped,
        "tokens4p",
        &[16, 5],
    )
    .await
}

/// [`gdn_tokens4_p`] against [`TokenKernels::Wide`] (innergate): [`tokens_check`] over the user
/// counts the wide path mixes [`gdn_tokens16_p`], [`gdn_tokens8_p`] and [`gdn_tokens4_p`] for.
pub async fn tokens16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    tokens_check(
        device,
        n,
        TokenKernels::FourOverlapped,
        TokenKernels::Wide,
        "tokens16p",
        &[16, 14, 12, 8, 6, 3],
    )
    .await
}
