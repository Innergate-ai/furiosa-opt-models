//! [`super::qwen4_gdn::gdn_tokens16_p`] with the conv windows loaded once a user instead of once
//! a user's key head (innergate): every q and k row of the sixteen users goes into the DM on the
//! user's own slices, `m![Kh, U16]`, instead of into all 16 value chunks of its key head, so a row
//! is written twice (once a cluster) instead of 32 times; the convolutions, SiLUs, norms and dot
//! then run once a user on those slices, and one switch pass a result spreads the sixteen users
//! back over the value chunks. The step over the states is `token_step`'s operations in its order,
//! each user's inputs read from the row the spread left for them.
//!
//! The floating-point sums run in the same order and grouping as in `gdn_tokens16_p`: the conv,
//! SiLU, norm and dot passes are the ones of `qwen4_gdn` over the same per-user values, the spread
//! moves values without touching them, and the step is `token_step` with the same operands.

use furiosa_opt_std::prelude::*;

use super::qwen4_bank::U16;
use super::qwen4_gdn::{
    state_dot, channels_one, outer, rounded_sum, state_scale, sum, vrf_channels,
    value_conv_rows, value_silu_rows, Chunk, Chip, Cl, Gab, GateConstants, GateInputs,
    Kd, KeyRow, KeyTaps, KeyWindow, Kh, One, OutputChunkT, Qkv, QkvHalf, Sl, State, Tap,
    ValueRow, ValueTaps, Vg, Vc, Vr, keep_row16,
};

/// The users in place of the value chunks: one user's window per slice.
type USl = m![Kh, U16];

/// The value chunks' slices with FP32 data and vector operands, as `qwen4_gdn`'s private `Dm`
/// and `Vrf` (the same mapping types, so the same types).
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;

/// A window of projected rows, a row after the other: the conv reads it in this order
/// (the same mapping as `qwen4_gdn`'s private `RowWindow`).
type RowWindow = m![Tap, Kd];

/// A token's window inputs: the three history rows, oldest first, then its own.
type KeyIn4<'a> = (&'a KeyRow, &'a KeyRow, &'a KeyRow, &'a KeyRow);

/// One user's window rows into the user's slices, row `j` into tap slot `j`, as `key_window` does
/// per user: a row lands once a cluster, on the slices of its key head and the user.
fn window_user(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    (w0, w1, w2, w3): KeyIn4<'_>,
    u: usize,
) {
    w0.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(0),
    );
    w1.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(1),
    );
    w2.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(2),
    );
    w3.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(3),
    );
}

/// All sixteen users' windows, one transfer a row.
fn windows16(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    wins: &(
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
    ),
) {
    window_user(device, window, wins.0.0, 0);
    window_user(device, window, wins.0.1, 1);
    window_user(device, window, wins.0.2, 2);
    window_user(device, window, wins.0.3, 3);
    window_user(device, window, wins.1.0, 4);
    window_user(device, window, wins.1.1, 5);
    window_user(device, window, wins.1.2, 6);
    window_user(device, window, wins.1.3, 7);
    window_user(device, window, wins.2.0, 8);
    window_user(device, window, wins.2.1, 9);
    window_user(device, window, wins.2.2, 10);
    window_user(device, window, wins.2.3, 11);
    window_user(device, window, wins.3.0, 12);
    window_user(device, window, wins.3.1, 13);
    window_user(device, window, wins.3.2, 14);
    window_user(device, window, wins.3.3, 15);
}

/// One user's value window rows into the value chunks' slices, row `j` into tap slot `j`, as
/// `value_window` does per user: the rows match the slices' own axes, so each lands once, 16
/// values a slice as in `value_window`.
fn value_window_user(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, Sl, m![U16, Tap, Vr]>,
    (w0, w1, w2, w3): (&ValueRow, &ValueRow, &ValueRow, &ValueRow),
    u: usize,
) {
    w0.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .tile::<m![U16], 1, m![U16 = 1 #{!} 16, Tap, Vr]>(u)
            .tile::<m![Tap], 1, m![U16 = 1 #{!} 16, 1 #{!} 4, Vr]>(0),
    );
    w1.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .tile::<m![U16], 1, m![U16 = 1 #{!} 16, Tap, Vr]>(u)
            .tile::<m![Tap], 1, m![U16 = 1 #{!} 16, 1 #{!} 4, Vr]>(1),
    );
    w2.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .tile::<m![U16], 1, m![U16 = 1 #{!} 16, Tap, Vr]>(u)
            .tile::<m![Tap], 1, m![U16 = 1 #{!} 16, 1 #{!} 4, Vr]>(2),
    );
    w3.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .tile::<m![U16], 1, m![U16 = 1 #{!} 16, Tap, Vr]>(u)
            .tile::<m![Tap], 1, m![U16 = 1 #{!} 16, 1 #{!} 4, Vr]>(3),
    );
}

/// All sixteen users' value windows.
fn value_windows16(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, Sl, m![U16, Tap, Vr]>,
    wins: &Quad4<(&ValueRow, &ValueRow, &ValueRow, &ValueRow)>,
) {
    value_window_user(device, window, wins.0.0, 0);
    value_window_user(device, window, wins.0.1, 1);
    value_window_user(device, window, wins.0.2, 2);
    value_window_user(device, window, wins.0.3, 3);
    value_window_user(device, window, wins.1.0, 4);
    value_window_user(device, window, wins.1.1, 5);
    value_window_user(device, window, wins.1.2, 6);
    value_window_user(device, window, wins.1.3, 7);
    value_window_user(device, window, wins.2.0, 8);
    value_window_user(device, window, wins.2.1, 9);
    value_window_user(device, window, wins.2.2, 10);
    value_window_user(device, window, wins.2.3, 11);
    value_window_user(device, window, wins.3.0, 12);
    value_window_user(device, window, wins.3.1, 13);
    value_window_user(device, window, wins.3.2, 14);
    value_window_user(device, window, wins.3.3, 15);
}

/// One user's gate inputs into its own slices, 16 bytes once a key head and cluster (into every value
/// chunk's slice it took 16 times the writes, ~2 us a user on the chip).
fn ab_user(
    device: &mut Device,
    inputs: &mut DmTensor<bf16, Chip, Cl, USl, m![Gab]>,
    ab: &GateInputs,
    u: usize,
) {
    ab.view().to_dm_view(
        &mut device.tdma,
        inputs.view_mut().slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u),
    );
}

/// All sixteen users' gate inputs.
fn ab16(
    device: &mut Device,
    inputs: &mut DmTensor<bf16, Chip, Cl, USl, m![Gab]>,
    abs: &Quad4<&GateInputs>,
) {
    ab_user(device, inputs, abs.0.0, 0);
    ab_user(device, inputs, abs.0.1, 1);
    ab_user(device, inputs, abs.0.2, 2);
    ab_user(device, inputs, abs.0.3, 3);
    ab_user(device, inputs, abs.1.0, 4);
    ab_user(device, inputs, abs.1.1, 5);
    ab_user(device, inputs, abs.1.2, 6);
    ab_user(device, inputs, abs.1.3, 7);
    ab_user(device, inputs, abs.2.0, 8);
    ab_user(device, inputs, abs.2.1, 9);
    ab_user(device, inputs, abs.2.2, 10);
    ab_user(device, inputs, abs.2.3, 11);
    ab_user(device, inputs, abs.3.0, 12);
    ab_user(device, inputs, abs.3.1, 13);
    ab_user(device, inputs, abs.3.2, 14);
    ab_user(device, inputs, abs.3.3, 15);
}

/// The four groups of four users as the kernels take them.
type Quad4<T> = (
    (T, T, T, T),
    (T, T, T, T),
    (T, T, T, T),
    (T, T, T, T),
);

type ValueIn4<'a> = (&'a ValueRow, &'a ValueRow, &'a ValueRow, &'a ValueRow);

/// All of part 1: the windows of all sixteen users, the convolutions, SiLUs, norms and dot on the
/// users' slices, the spread of the three over the value chunks, the values' convolution and
/// SiLU, and the gates, `U16` an outer time axis of the value chunks' slices. The operations are
/// `token_inputs`' and `token_compute`'s in their order, each over the same per-user values.
#[allow(clippy::too_many_arguments)]
fn part1(
    device: &mut Device,
    q: &Quad4<KeyIn4<'_>>,
    k: &Quad4<KeyIn4<'_>>,
    v: &Quad4<ValueIn4<'_>>,
    ab: &Quad4<&GateInputs>,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
) -> (
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, 1 # 8]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Vr]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Gab]>,
) {
    // The taps and the gate constants, once a launch as in `gdn_tokens16_p`: the key taps on the
    // users' slices (the same for every user), the value taps and the constants on the value
    // chunks' slices.
    let q_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: Dm<m![Tap, Vr]> = taps.2.to_dm(&mut device.tdma);
    let shift: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf_on(device, &q_taps);
    let k_taps = taps_vrf_on(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair_on(device, &shift);
    let sign = vrf_pair_on(device, &sign);
    let factor = vrf_pair_on(device, &factor);

    // The windows of all sixteen users: q and k on the users' slices, the values and the gate
    // inputs on the value chunks' slices with the user an outer time axis.
    let mut qw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    windows16(device, &mut qw, q);
    let mut kw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    windows16(device, &mut kw, k);
    let mut vw: DmTensor<bf16, Chip, Cl, Sl, m![U16, Tap, Vr]> = DmTensor::new();
    value_windows16(device, &mut vw, v);
    let mut inputs: DmTensor<bf16, Chip, Cl, USl, m![Gab]> = DmTensor::new();
    ab16(device, &mut inputs, ab);

    // The key paths, one pass a user's slices: the convolution, the SiLU, the L2 norm and the
    // dot, as `token_inputs` runs them.
    let qc = key_conv_on(device, &qw, &q_taps);
    let kc = key_conv_on(device, &kw, &k_taps);
    let qa = key_silu_on(device, &qc);
    let ka = key_silu_on(device, &kc);
    let qn = l2_normalized_on(device, &qa, 0.088_388_35);
    let kn = l2_normalized_on(device, &ka, 1.0);
    let kv = vrf_key_on(device, &kn);
    let kq = key_dot_on(device, &qn, &kv);
    drop(qw);
    drop(kw);
    drop(qc);
    drop(kc);
    drop(qa);
    drop(ka);

    // The spread: every value chunk's slice takes all sixteen users.
    let qn_all = spread_key(device, &qn);
    let kn_all = spread_key(device, &kn);
    let kq_all = spread_dot(device, &kq);
    drop(qn);
    drop(kn);
    drop(kq);

    // The values and the gates, `U16` an outer time axis of the value chunks' slices.
    let vc = value_conv_rows(device, &vw, &v_taps);
    drop(vw);
    let value = value_silu_rows(device, &vc);
    drop(vc);
    let gates = gates_on(device, &inputs, &shift, &sign, &factor);
    drop(inputs);
    let pair = spread_pair(device, &gates);
    (qn_all, kn_all, kq_all, value, pair)
}

/// [`super::qwen4_gdn::taps_vrf`] over the user's slices: the taps are the same for every user,
/// loaded into the slices of the key head and the user alike.
fn taps_vrf_on<S: M>(
    device: &mut Device,
    taps: &DmTensor<f32, Chip, Cl, S, KeyWindow>,
) -> VrfTensor<f32, Chip, Cl, S, KeyWindow> {
    device
        .sub
        .begin(taps.view())
        .fetch::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .collect::<m![Kd / 16, Tap, Kd % 16 / 8], m![Kd % 8]>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `key_conv`] over the slices `S`: the same passes in the same
/// order over the same per-slice values.
fn key_conv_on<S: M>(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, S, RowWindow>,
    taps: &VrfTensor<f32, Chip, Cl, S, KeyWindow>,
) -> DmTensor<f32, Chip, Cl, S, m![Kd]> {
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

/// [`super::qwen4_gdn`'s private `key_silu`] over the slices `S`.
fn key_silu_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![Kd]>,
) -> DmTensor<f32, Chip, Cl, S, m![Kd]> {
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

/// [`super::qwen4_gdn`'s private `vrf_key`] over the slices `S`.
fn vrf_key_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![Kd]>,
) -> VrfTensor<f32, Chip, Cl, S, m![Kd]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `key_dot`] over the slices `S`.
fn key_dot_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![Kd]>,
    y: &VrfTensor<f32, Chip, Cl, S, m![Kd]>,
) -> DmTensor<f32, Chip, Cl, S, One> {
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

/// [`super::qwen4_gdn`'s private `inverse_norm`] over the slices `S`.
fn inverse_norm_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, One>,
    scale: f32,
) -> DmTensor<f32, Chip, Cl, S, One> {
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

/// [`super::qwen4_gdn`'s private `vrf_one`] over the slices `S`.
fn vrf_one_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, One>,
) -> VrfTensor<f32, Chip, Cl, S, One> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `key_scale`] over the slices `S`.
fn key_scale_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![Kd]>,
    s: &VrfTensor<f32, Chip, Cl, S, One>,
) -> DmTensor<f32, Chip, Cl, S, m![Kd]> {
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

/// [`super::qwen4_gdn`'s private `l2_normalized`] over the slices `S`, the same passes in the
/// same order.
fn l2_normalized_on<S: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, S, m![Kd]>,
    scale: f32,
) -> DmTensor<f32, Chip, Cl, S, m![Kd]> {
    let xv = vrf_key_on(device, x);
    let squares = key_dot_on(device, x, &xv);
    let inverse = inverse_norm_on(device, &squares, scale);
    let inverse = vrf_one_on(device, &inverse);
    key_scale_on(device, x, &inverse)
}

/// One switch pass gathering the ring of the sixteen users of a key head: every value chunk's
/// slice takes all sixteen users, `m![U16, Kd]`, as `CustomBroadcast` over the innermost ring of
/// `U16` slices. The values move untouched, so the bits are `key_dot_on`'s and `l2_normalized_on`'s.
fn spread_key(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, USl, m![Kd]>,
) -> DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Kd]>()
        .switch::<Sl, m![1, U16]>(SwitchConfig::CustomBroadcast { ring_size: 16 })
        .collect::<m![1, U16, Kd / 8], m![Kd % 8]>()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

/// [`spread_key`] for the dot's single value per user, the eight-lane dot of `key_dot`.
fn spread_dot(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, USl, One>,
) -> DmTensor<f32, Chip, Cl, Sl, m![U16, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], One>()
        .switch::<Sl, m![1, U16]>(SwitchConfig::CustomBroadcast { ring_size: 16 })
        .collect::<m![1, U16], One>()
        .commit_trim::<One>()
        .commit()
}

/// [`spread_key`] for the gates.
fn spread_pair(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, USl, m![Gab]>,
) -> DmTensor<f32, Chip, Cl, Sl, m![U16, Gab]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Gab]>()
        .switch::<Sl, m![1, U16]>(SwitchConfig::CustomBroadcast { ring_size: 16 })
        .collect::<m![1, U16], m![Gab]>()
        .commit_trim::<m![Gab]>()
        .commit()
}

/// [`super::qwen4_gdn::vrf_pair`] over the slices `S`.
fn vrf_pair_on<S: M>(device: &mut Device, x: &DmTensor<f32, Chip, Cl, S, m![Gab]>) -> VrfTensor<f32, Chip, Cl, S, m![Gab]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Gab]>()
        .collect::<m![1], m![Gab]>()
        .to_vrf()
}

/// `super::qwen4_gdn::gates` over the slices `S`.
fn gates_on<S: M>(
    device: &mut Device,
    inputs: &DmTensor<bf16, Chip, Cl, S, m![Gab]>,
    c: &VrfTensor<f32, Chip, Cl, S, m![Gab]>,
    s: &VrfTensor<f32, Chip, Cl, S, m![Gab]>,
    m: &VrfTensor<f32, Chip, Cl, S, m![Gab]>,
) -> DmTensor<f32, Chip, Cl, S, m![Gab]> {
    let shifted: DmTensor<f32, Chip, Cl, S, m![Gab]> = device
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
    let lifted: DmTensor<f32, Chip, Cl, S, m![Gab]> = device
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

/// [`super::qwen4_gdn`'s private `vrf_key`] of user `u`'s row of the spread normalized q or k:
/// the tile view holds the same values the tensor held per user before the spread, and the fetch
/// is the one `vrf_key` runs.
fn vrf_key_u16(device: &mut Device, x: &Dm<m![U16, Kd]>, u: usize) -> Vrf<m![Kd]> {
    device
        .sub
        .begin(x.view().tile::<m![U16], 1, m![U16 = 1 # 16, Kd]>(u))
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `vrf_one`] of user `u`'s dot.
fn vrf_one_u16(device: &mut Device, x: &Dm<m![U16, 1 # 8]>, u: usize) -> Vrf<One> {
    device
        .sub
        .begin(x.view().tile::<m![U16], 1, m![U16 = 1 # 16, 1 # 8]>(u))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `pair_slot`] of user `u`'s gate slot: the user's pair row, then
/// the slot, as `pair_slot` tiles the slot.
fn pair_slot_u16(device: &mut Device, pair: &Dm<m![U16, Gab]>, u: usize, which: usize) -> Vrf<One> {
    device
        .sub
        .begin(
            pair.view()
                .tile::<m![U16], 1, m![U16 = 1 # 16, Gab]>(u)
                .tile::<m![Gab], 1, m![U16 = 1 # 16, 1 # 8]>(which),
        )
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// [`super::qwen4_gdn`'s private `channels`] of user `u`'s value.
fn channels_u16(
    device: &mut Device,
    x: &Dm<m![U16, Vr]>,
    u: usize,
    op: FpBinaryOp,
    y: &Vrf<m![Vr]>,
) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view().tile::<m![U16], 1, m![U16 = 1 # 16, Vr]>(u))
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

/// [`super::qwen4_gdn::token_step`] for user `u`, the same passes in the same order: the state
/// `s`, the user's normalized q and k, the user's dot and value and gate pair, each read from the
/// row the spread and the time axes left for them. `ring` issues the three ring copies of the
/// user's current row, one between the passes that outlast them.
#[allow(clippy::too_many_arguments)]
fn token_step_u(
    device: &mut Device,
    s: &Dm<m![Kd, Vr]>,
    qn: &Dm<m![U16, Kd]>,
    kn: &Dm<m![U16, Kd]>,
    kq: &Dm<m![U16, 1 # 8]>,
    value: &Dm<m![U16, Vr]>,
    pair: &Dm<m![U16, Gab]>,
    u: usize,
    ring: &mut impl FnMut(&mut Device, usize),
) -> (DmTensor<bf16, Chip, Cl, Sl, m![Vr]>, Dm<m![Kd, Vr]>) {
    let k = vrf_key_u16(device, kn, u);
    let q = vrf_key_u16(device, qn, u);
    let kq = vrf_one_u16(device, kq, u);
    let g = pair_slot_u16(device, pair, u, 0);
    let b = pair_slot_u16(device, pair, u, 1);
    ring(device, 0);
    let sk = state_dot(device, s, &k);
    let sq = state_dot(device, s, &q);
    ring(device, 1);
    let gsk = channels_one(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels_u16(device, value, u, FpBinaryOp::SubF, &gsk);
    let delta = channels_one(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b);
    ring(device, 2);
    let gsq = channels_one(device, &sq, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let dkq = channels_one(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = rounded_sum(device, &gsq, &dkq);
    let decayed = state_scale(device, s, &g);
    let rank_one = outer(device, &delta, &k);
    let next = sum(device, &decayed, &rank_one);
    (o, next)
}

/// [`super::qwen4_gdn::gdn_tokens16_p`] with the windows loaded once a user on the user's own
/// slices and the step reading the spread results (innergate): the same arguments in the same
/// order, so a drop-in. Part 1 loads and computes every user's inputs in one pass each over the
/// users' slices and spreads them over the value chunks; part 2 runs `token_step` for the sixteen
/// users, written out, each user's state loaded under the user before it, the ring copies one a
/// time under the passes of the user they copy. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens16_j(
    device: &mut Device,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    q: Quad4<KeyIn4<'_>>,
    k: Quad4<KeyIn4<'_>>,
    v: Quad4<ValueIn4<'_>>,
    ab: Quad4<&GateInputs>,
    q_next: Quad4<&mut KeyRow>,
    k_next: Quad4<&mut KeyRow>,
    v_next: Quad4<&mut ValueRow>,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 16, Vr]> = DmTensor::new();

    // User 0's state loads during part 1; part 1 loads every user's windows and computes every
    // user's inputs; user 1's state loads before the first pass of user 0's step, and each later
    // user's state before the first pass of the step before it.
    let s0: Dm<m![Kd, Vr]> = states.0.0.to_dm(&mut device.tdma);
    let (qn_all, kn_all, kq_all, value, pair) = part1(device, &q, &k, &v, &ab, taps, gate_constants);
    let s1: Dm<m![Kd, Vr]> = states.0.1.to_dm(&mut device.tdma);

    let (o, next0) = token_step_u(device, &s0, &qn_all, &kn_all, &kq_all, &value, &pair, 0,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.0.0.3.view().to_hbm_view(&mut device.tdma, q_next.0.0.view_mut()),
            1 => k.0.0.3.view().to_hbm_view(&mut device.tdma, k_next.0.0.view_mut()),
            2 => v.0.0.3.view().to_hbm_view(&mut device.tdma, v_next.0.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 0);
    next0.view().to_hbm_view(&mut device.tdma, states.0.0.view_mut());
    drop(next0);
    drop(s0);

    let s2: Dm<m![Kd, Vr]> = states.0.2.to_dm(&mut device.tdma);
    let (o, next1) = token_step_u(device, &s1, &qn_all, &kn_all, &kq_all, &value, &pair, 1,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.0.1.3.view().to_hbm_view(&mut device.tdma, q_next.0.1.view_mut()),
            1 => k.0.1.3.view().to_hbm_view(&mut device.tdma, k_next.0.1.view_mut()),
            2 => v.0.1.3.view().to_hbm_view(&mut device.tdma, v_next.0.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 1);
    next1.view().to_hbm_view(&mut device.tdma, states.0.1.view_mut());
    drop(next1);
    drop(s1);

    let s3: Dm<m![Kd, Vr]> = states.0.3.to_dm(&mut device.tdma);
    let (o, next2) = token_step_u(device, &s2, &qn_all, &kn_all, &kq_all, &value, &pair, 2,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.0.2.3.view().to_hbm_view(&mut device.tdma, q_next.0.2.view_mut()),
            1 => k.0.2.3.view().to_hbm_view(&mut device.tdma, k_next.0.2.view_mut()),
            2 => v.0.2.3.view().to_hbm_view(&mut device.tdma, v_next.0.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 2);
    next2.view().to_hbm_view(&mut device.tdma, states.0.2.view_mut());
    drop(next2);
    drop(s2);

    let s4: Dm<m![Kd, Vr]> = states.1.0.to_dm(&mut device.tdma);
    let (o, next3) = token_step_u(device, &s3, &qn_all, &kn_all, &kq_all, &value, &pair, 3,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.0.3.3.view().to_hbm_view(&mut device.tdma, q_next.0.3.view_mut()),
            1 => k.0.3.3.view().to_hbm_view(&mut device.tdma, k_next.0.3.view_mut()),
            2 => v.0.3.3.view().to_hbm_view(&mut device.tdma, v_next.0.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 3);
    next3.view().to_hbm_view(&mut device.tdma, states.0.3.view_mut());
    drop(next3);
    drop(s3);

    let s5: Dm<m![Kd, Vr]> = states.1.1.to_dm(&mut device.tdma);
    let (o, next4) = token_step_u(device, &s4, &qn_all, &kn_all, &kq_all, &value, &pair, 4,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.1.0.3.view().to_hbm_view(&mut device.tdma, q_next.1.0.view_mut()),
            1 => k.1.0.3.view().to_hbm_view(&mut device.tdma, k_next.1.0.view_mut()),
            2 => v.1.0.3.view().to_hbm_view(&mut device.tdma, v_next.1.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 4);
    next4.view().to_hbm_view(&mut device.tdma, states.1.0.view_mut());
    drop(next4);
    drop(s4);

    let s6: Dm<m![Kd, Vr]> = states.1.2.to_dm(&mut device.tdma);
    let (o, next5) = token_step_u(device, &s5, &qn_all, &kn_all, &kq_all, &value, &pair, 5,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.1.1.3.view().to_hbm_view(&mut device.tdma, q_next.1.1.view_mut()),
            1 => k.1.1.3.view().to_hbm_view(&mut device.tdma, k_next.1.1.view_mut()),
            2 => v.1.1.3.view().to_hbm_view(&mut device.tdma, v_next.1.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 5);
    next5.view().to_hbm_view(&mut device.tdma, states.1.1.view_mut());
    drop(next5);
    drop(s5);

    let s7: Dm<m![Kd, Vr]> = states.1.3.to_dm(&mut device.tdma);
    let (o, next6) = token_step_u(device, &s6, &qn_all, &kn_all, &kq_all, &value, &pair, 6,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.1.2.3.view().to_hbm_view(&mut device.tdma, q_next.1.2.view_mut()),
            1 => k.1.2.3.view().to_hbm_view(&mut device.tdma, k_next.1.2.view_mut()),
            2 => v.1.2.3.view().to_hbm_view(&mut device.tdma, v_next.1.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 6);
    next6.view().to_hbm_view(&mut device.tdma, states.1.2.view_mut());
    drop(next6);
    drop(s6);

    let s8: Dm<m![Kd, Vr]> = states.2.0.to_dm(&mut device.tdma);
    let (o, next7) = token_step_u(device, &s7, &qn_all, &kn_all, &kq_all, &value, &pair, 7,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.1.3.3.view().to_hbm_view(&mut device.tdma, q_next.1.3.view_mut()),
            1 => k.1.3.3.view().to_hbm_view(&mut device.tdma, k_next.1.3.view_mut()),
            2 => v.1.3.3.view().to_hbm_view(&mut device.tdma, v_next.1.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 7);
    next7.view().to_hbm_view(&mut device.tdma, states.1.3.view_mut());
    drop(next7);
    drop(s7);

    let s9: Dm<m![Kd, Vr]> = states.2.1.to_dm(&mut device.tdma);
    let (o, next8) = token_step_u(device, &s8, &qn_all, &kn_all, &kq_all, &value, &pair, 8,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.2.0.3.view().to_hbm_view(&mut device.tdma, q_next.2.0.view_mut()),
            1 => k.2.0.3.view().to_hbm_view(&mut device.tdma, k_next.2.0.view_mut()),
            2 => v.2.0.3.view().to_hbm_view(&mut device.tdma, v_next.2.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 8);
    next8.view().to_hbm_view(&mut device.tdma, states.2.0.view_mut());
    drop(next8);
    drop(s8);

    let s10: Dm<m![Kd, Vr]> = states.2.2.to_dm(&mut device.tdma);
    let (o, next9) = token_step_u(device, &s9, &qn_all, &kn_all, &kq_all, &value, &pair, 9,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.2.1.3.view().to_hbm_view(&mut device.tdma, q_next.2.1.view_mut()),
            1 => k.2.1.3.view().to_hbm_view(&mut device.tdma, k_next.2.1.view_mut()),
            2 => v.2.1.3.view().to_hbm_view(&mut device.tdma, v_next.2.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 9);
    next9.view().to_hbm_view(&mut device.tdma, states.2.1.view_mut());
    drop(next9);
    drop(s9);

    let s11: Dm<m![Kd, Vr]> = states.2.3.to_dm(&mut device.tdma);
    let (o, next10) = token_step_u(device, &s10, &qn_all, &kn_all, &kq_all, &value, &pair, 10,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.2.2.3.view().to_hbm_view(&mut device.tdma, q_next.2.2.view_mut()),
            1 => k.2.2.3.view().to_hbm_view(&mut device.tdma, k_next.2.2.view_mut()),
            2 => v.2.2.3.view().to_hbm_view(&mut device.tdma, v_next.2.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 10);
    next10.view().to_hbm_view(&mut device.tdma, states.2.2.view_mut());
    drop(next10);
    drop(s10);

    let s12: Dm<m![Kd, Vr]> = states.3.0.to_dm(&mut device.tdma);
    let (o, next11) = token_step_u(device, &s11, &qn_all, &kn_all, &kq_all, &value, &pair, 11,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.2.3.3.view().to_hbm_view(&mut device.tdma, q_next.2.3.view_mut()),
            1 => k.2.3.3.view().to_hbm_view(&mut device.tdma, k_next.2.3.view_mut()),
            2 => v.2.3.3.view().to_hbm_view(&mut device.tdma, v_next.2.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 11);
    next11.view().to_hbm_view(&mut device.tdma, states.2.3.view_mut());
    drop(next11);
    drop(s11);

    let s13: Dm<m![Kd, Vr]> = states.3.1.to_dm(&mut device.tdma);
    let (o, next12) = token_step_u(device, &s12, &qn_all, &kn_all, &kq_all, &value, &pair, 12,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.3.0.3.view().to_hbm_view(&mut device.tdma, q_next.3.0.view_mut()),
            1 => k.3.0.3.view().to_hbm_view(&mut device.tdma, k_next.3.0.view_mut()),
            2 => v.3.0.3.view().to_hbm_view(&mut device.tdma, v_next.3.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 12);
    next12.view().to_hbm_view(&mut device.tdma, states.3.0.view_mut());
    drop(next12);
    drop(s12);

    let s14: Dm<m![Kd, Vr]> = states.3.2.to_dm(&mut device.tdma);
    let (o, next13) = token_step_u(device, &s13, &qn_all, &kn_all, &kq_all, &value, &pair, 13,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.3.1.3.view().to_hbm_view(&mut device.tdma, q_next.3.1.view_mut()),
            1 => k.3.1.3.view().to_hbm_view(&mut device.tdma, k_next.3.1.view_mut()),
            2 => v.3.1.3.view().to_hbm_view(&mut device.tdma, v_next.3.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 13);
    next13.view().to_hbm_view(&mut device.tdma, states.3.1.view_mut());
    drop(next13);
    drop(s13);

    let s15: Dm<m![Kd, Vr]> = states.3.3.to_dm(&mut device.tdma);
    let (o, next14) = token_step_u(device, &s14, &qn_all, &kn_all, &kq_all, &value, &pair, 14,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.3.2.3.view().to_hbm_view(&mut device.tdma, q_next.3.2.view_mut()),
            1 => k.3.2.3.view().to_hbm_view(&mut device.tdma, k_next.3.2.view_mut()),
            2 => v.3.2.3.view().to_hbm_view(&mut device.tdma, v_next.3.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 14);
    next14.view().to_hbm_view(&mut device.tdma, states.3.2.view_mut());
    drop(next14);
    drop(s14);

    let (o, next15) = token_step_u(device, &s15, &qn_all, &kn_all, &kq_all, &value, &pair, 15,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q.3.3.3.view().to_hbm_view(&mut device.tdma, q_next.3.3.view_mut()),
            1 => k.3.3.3.view().to_hbm_view(&mut device.tdma, k_next.3.3.view_mut()),
            2 => v.3.3.3.view().to_hbm_view(&mut device.tdma, v_next.3.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 15);
    next15.view().to_hbm_view(&mut device.tdma, states.3.3.view_mut());
    drop(s15);
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 16], 1, m![Kh, Vg, Vc, Chunk / 16 = 1 #{!} 8, Chunk % 16, Vr]>(0),
    );
}

// ---------------------------------------------------------------------------------------------
// [`gdn_tokens16_j`]'s transfers, fewer and larger (innergate): a chip trace of the launch has
// its first 134 us of transfers with no pass running, the 128 q and k window rows at 0.43 us a
// row, the 64 v window rows at 0.83 us (they land in 16-byte pieces), the 16 gate inputs at
// 0.67 us; a transfer costs about 0.4 us however small, so fewer and larger transfers help. Here
// the newest q, k and v rows of all sixteen users come as one tensor `qkv` a transfer each, and
// the gate inputs as one tensor `ab` a transfer; the history rows stay one transfer each. The
// results are the same bit for bit: the windows hold the same values in the same slots and every
// pass after them is `part1`'s and `token_step_u`'s unchanged.
// ---------------------------------------------------------------------------------------------

/// The newest rows of all sixteen users in one tensor: row `u` is user `u`'s q, k and v of the
/// step, `[Qkv, Kh, Kd]` with the v part spanning the last two `Qkv` slots (innergate).
pub type StepRows = HbmTensor<bf16, Chip, m![U16, Qkv, Kh, Kd]>;
/// All sixteen users' gate inputs in one tensor, 512 bytes a user (innergate).
pub type StepGates = HbmTensor<bf16, Chip, m![U16, Kh, Vg, Gab]>;

/// A user's three history rows, oldest first, as the step kernel's q, k and v arguments take them.
type KeyIn3<'a> = (&'a KeyRow, &'a KeyRow, &'a KeyRow);
type ValueIn3<'a> = (&'a ValueRow, &'a ValueRow, &'a ValueRow);

/// One user's three history q or k rows into the user's slices, row `j` into tap slot `j`, as
/// `window_user` does with its first three rows; the newest row comes from the `qkv` tensor.
fn key_hist_user(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    (w0, w1, w2): KeyIn3<'_>,
    u: usize,
) {
    w0.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(0),
    );
    w1.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(1),
    );
    w2.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(2),
    );
}

/// All sixteen users' q or k history rows, one transfer a row.
fn key_hist16(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    hist: &Quad4<KeyIn3<'_>>,
) {
    key_hist_user(device, window, hist.0.0, 0);
    key_hist_user(device, window, hist.0.1, 1);
    key_hist_user(device, window, hist.0.2, 2);
    key_hist_user(device, window, hist.0.3, 3);
    key_hist_user(device, window, hist.1.0, 4);
    key_hist_user(device, window, hist.1.1, 5);
    key_hist_user(device, window, hist.1.2, 6);
    key_hist_user(device, window, hist.1.3, 7);
    key_hist_user(device, window, hist.2.0, 8);
    key_hist_user(device, window, hist.2.1, 9);
    key_hist_user(device, window, hist.2.2, 10);
    key_hist_user(device, window, hist.2.3, 11);
    key_hist_user(device, window, hist.3.0, 12);
    key_hist_user(device, window, hist.3.1, 13);
    key_hist_user(device, window, hist.3.2, 14);
    key_hist_user(device, window, hist.3.3, 15);
}

/// One user's three history value rows into the user's slices, row `j` into tap slot `j`, as
/// `key_hist_user` does: the values land on the user's own slices, 256 bytes a slice as a q row's
/// does, not in the 16-byte pieces the value chunks' slices took.
fn value_hist_user(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]>,
    (w0, w1, w2): ValueIn3<'_>,
    u: usize,
) {
    w0.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Vc, Vr]>(0),
    );
    w1.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Vc, Vr]>(1),
    );
    w2.view().to_dm_view(
        &mut device.tdma,
        window
            .view_mut()
            .slice_tile::<m![U16], 1, m![Kh, 1 #{!} U16]>(u)
            .tile::<m![Tap], 1, m![1 #{!} 4, Vc, Vr]>(2),
    );
}

/// All sixteen users' value history rows.
fn value_hist16(
    device: &mut Device,
    window: &mut DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]>,
    hist: &Quad4<ValueIn3<'_>>,
) {
    value_hist_user(device, window, hist.0.0, 0);
    value_hist_user(device, window, hist.0.1, 1);
    value_hist_user(device, window, hist.0.2, 2);
    value_hist_user(device, window, hist.0.3, 3);
    value_hist_user(device, window, hist.1.0, 4);
    value_hist_user(device, window, hist.1.1, 5);
    value_hist_user(device, window, hist.1.2, 6);
    value_hist_user(device, window, hist.1.3, 7);
    value_hist_user(device, window, hist.2.0, 8);
    value_hist_user(device, window, hist.2.1, 9);
    value_hist_user(device, window, hist.2.2, 10);
    value_hist_user(device, window, hist.2.3, 11);
    value_hist_user(device, window, hist.3.0, 12);
    value_hist_user(device, window, hist.3.1, 13);
    value_hist_user(device, window, hist.3.2, 14);
    value_hist_user(device, window, hist.3.3, 15);
}

/// The newest rows of all sixteen users: one transfer of q into tap 3 of the q window on the
/// users' slices, one of k, one of v, from the step's `qkv` tensor.
fn newest16(
    device: &mut Device,
    qw: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    kw: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    vw: &mut DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]>,
    qkv: &StepRows,
) {
    qkv.view()
        .tile::<m![Qkv], 1, m![U16, Qkv = 1 # Qkv, Kh, Kd]>(0)
        .to_dm_view(
            &mut device.tdma,
            qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(3),
        );
    qkv.view()
        .tile::<m![Qkv], 1, m![U16, Qkv = 1 # Qkv, Kh, Kd]>(1)
        .to_dm_view(
            &mut device.tdma,
            kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(3),
        );
    // SAFETY: a row's two QkvHalf are its q and k together, then its v, as `prep_value_phase`
    // reads them; half 1 is the v part, [Kh, Vg, Vc, Vr].
    let rows: HbmTensorView<'_, bf16, Chip, m![U16, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { qkv.view().reshape() };
    rows.tile::<m![QkvHalf], 1, m![U16, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_dm_view(
            &mut device.tdma,
            vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vc, Vr]>(3),
        );
}

/// User `u`'s newest q row in the step's `qkv` tensor, as the ring copies read it.
fn q_row<'a>(
    qkv: &'a StepRows,
    u: usize,
) -> HbmTensorView<'a, bf16, Chip, m![U16 = 1 # U16, Qkv = 1 # Qkv, Kh, Kd]> {
    qkv.view()
        .tile::<m![U16], 1, m![U16 = 1 # U16, Qkv, Kh, Kd]>(u)
        .tile::<m![Qkv], 1, m![U16 = 1 # U16, Qkv = 1 # Qkv, Kh, Kd]>(0)
}

/// User `u`'s newest k row in the step's `qkv` tensor.
fn k_row<'a>(
    qkv: &'a StepRows,
    u: usize,
) -> HbmTensorView<'a, bf16, Chip, m![U16 = 1 # U16, Qkv = 1 # Qkv, Kh, Kd]> {
    qkv.view()
        .tile::<m![U16], 1, m![U16 = 1 # U16, Qkv, Kh, Kd]>(u)
        .tile::<m![Qkv], 1, m![U16 = 1 # U16, Qkv = 1 # Qkv, Kh, Kd]>(1)
}

/// User `u`'s newest v row in the step's `qkv` tensor.
fn v_row<'a>(
    qkv: &'a StepRows,
    u: usize,
) -> HbmTensorView<'a, bf16, Chip, m![U16 = 1 # U16, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]> {
    // SAFETY: as in [`newest16`], half 1 of a row is its v part.
    let rows: HbmTensorView<'a, bf16, Chip, m![U16, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { qkv.view().reshape() };
    rows.tile::<m![U16], 1, m![U16 = 1 # U16, QkvHalf, Kh, Vg, Vc, Vr]>(u)
        .tile::<m![QkvHalf], 1, m![U16 = 1 # U16, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
}

/// [`taps_vrf_on`] for the value taps on the users' slices, grouped like [`KeyWindow`]: the 128
/// channels `m![Vc, Vr]` take the place of `Kd`, so `[Vc / 2, Tap, Vc % 2, Vr]` takes the place of
/// `[Kd / 16, Tap, Kd % 16]`.
fn v_taps_vrf_on<S: M>(
    device: &mut Device,
    taps: &DmTensor<f32, Chip, Cl, S, m![Vc / 2, Tap, Vc % 2, Vr]>,
) -> VrfTensor<f32, Chip, Cl, S, m![Vc / 2, Tap, Vc % 2, Vr]> {
    device
        .sub
        .begin(taps.view())
        .fetch::<m![Vc / 2, Tap, Vc % 2], m![Vr]>()
        .collect::<m![Vc / 2, Tap, Vc % 2], m![Vr]>()
        .to_vrf()
}

/// [`key_conv_on`] for the value channels: the 128 channels `m![Vc, Vr]` take the place of `Kd`,
/// the taps `[Vc / 2, Tap, Vc % 2, Vr]` of [`KeyWindow`]'s `[Kd / 16, Tap, Kd % 16]`. Every
/// channel's four taps are one `vector_intra_slice_reduce` Add over `Tap`, the operation
/// `value_conv_rows` runs per channel, so each sum runs in the same order and the bits are its;
/// the channels' grouping into packets differs, which moves no value between channels.
fn value_conv_on(
    device: &mut Device,
    window: &DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]>,
    taps: &VrfTensor<f32, Chip, Cl, USl, m![Vc / 2, Tap, Vc % 2, Vr]>,
) -> DmTensor<f32, Chip, Cl, USl, m![Vc, Vr]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![Vc / 2, Tap], m![Vc % 2, Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![Vc / 2, Tap, Vc % 2], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vc / 2, Tap, Vc % 2, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![Vc / 2, Vc % 2, Vr / 4], m![Vr % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Vc], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// [`value_silu_rows`] over the users' slices for the 128 value channels, `Vc` in the place of
/// the row axis: the same passes in the same order.
fn value_silu_on(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, USl, m![Vc, Vr]>,
) -> DmTensor<f32, Chip, Cl, USl, m![Vc, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Vc], m![Vr]>()
        .collect::<m![Vc], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vc, Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![Vc], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// The values turned over the ring of the sixteen users, as [`all_scales_turned`] in
/// `qwen4_bank8h` turns its scales: the conv and the SiLU leave every user's 128 channels on the
/// user's own slices, `m![Kh, U16]`; one `SwitchConfig::InterTranspose` pass over the ring of 16
/// users of a key head moves them to the value chunks' slices, `m![Kh, Vc]`, the user an outer
/// time axis, as `value_silu_rows` left them. The switch moves the values untouched, so the bits
/// are `value_silu_on`'s.
fn turn_value(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, USl, m![Vc, Vr]>,
) -> DmTensor<f32, Chip, Cl, Sl, m![U16, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1, Vc, 1], m![Vr]>()
        .switch::<Sl, m![1, 1, U16]>(SwitchConfig::InterTranspose {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![1, 1, U16], m![Vr]>()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// All of [`part1`] with the newest rows and the gate inputs as one transfer each: the history
/// rows one a row, the three newest transfers from `qkv`, the gate inputs one from `ab`. The
/// passes are `part1`'s in their order over the same per-user values.
#[allow(clippy::too_many_arguments)]
fn part1_s(
    device: &mut Device,
    q: &Quad4<KeyIn3<'_>>,
    k: &Quad4<KeyIn3<'_>>,
    v: &Quad4<ValueIn3<'_>>,
    qkv: &StepRows,
    ab: &StepGates,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
) -> (
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, 1 # 8]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Vr]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Gab]>,
) {
    // The taps and the gate constants, once a launch as in `part1`: the key taps on the users'
    // slices, the value taps grouped like them and replicated over the users, the constants on
    // the users' slices.
    let q_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: DmTensor<f32, Chip, Cl, USl, m![Vc / 2, Tap, Vc % 2, Vr]> =
        taps.2.to_dm(&mut device.tdma);
    let shift: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf_on(device, &q_taps);
    let k_taps = taps_vrf_on(device, &k_taps);
    let v_taps = v_taps_vrf_on(device, &v_taps);
    let shift = vrf_pair_on(device, &shift);
    let sign = vrf_pair_on(device, &sign);
    let factor = vrf_pair_on(device, &factor);

    // The windows of all sixteen users: the history rows one transfer each, the newest rows one
    // transfer of all sixteen users each, the gate inputs one transfer.
    let mut qw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    key_hist16(device, &mut qw, q);
    let mut kw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    key_hist16(device, &mut kw, k);
    let mut vw: DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]> = DmTensor::new();
    value_hist16(device, &mut vw, v);
    newest16(device, &mut qw, &mut kw, &mut vw, qkv);
    let mut inputs: DmTensor<bf16, Chip, Cl, USl, m![Gab]> = DmTensor::new();
    ab.view().to_dm_view(&mut device.tdma, inputs.view_mut());

    // The key paths, the spread, the values and the gates, as `part1` runs them.
    let qc = key_conv_on(device, &qw, &q_taps);
    let kc = key_conv_on(device, &kw, &k_taps);
    let qa = key_silu_on(device, &qc);
    let ka = key_silu_on(device, &kc);
    let qn = l2_normalized_on(device, &qa, 0.088_388_35);
    let kn = l2_normalized_on(device, &ka, 1.0);
    let kv = vrf_key_on(device, &kn);
    let kq = key_dot_on(device, &qn, &kv);
    drop(qw);
    drop(kw);
    drop(qc);
    drop(kc);
    drop(qa);
    drop(ka);

    let qn_all = spread_key(device, &qn);
    let kn_all = spread_key(device, &kn);
    let kq_all = spread_dot(device, &kq);
    drop(qn);
    drop(kn);
    drop(kq);

    let vc = value_conv_on(device, &vw, &v_taps);
    drop(vw);
    let vs = value_silu_on(device, &vc);
    drop(vc);
    let value = turn_value(device, &vs);
    drop(vs);
    let gates = gates_on(device, &inputs, &shift, &sign, &factor);
    drop(inputs);
    let pair = spread_pair(device, &gates);
    (qn_all, kn_all, kq_all, value, pair)
}

/// [`gdn_tokens16_j`] with the newest rows and the gate inputs as one tensor a transfer each
/// (innergate): the same arguments in the same order but for `q`, `k` and `v` carrying only the
/// three history rows and the step tensors `qkv` and `ab` beside them. Part 1 loads and computes
/// as `part1_s`; part 2 runs `token_step` for the sixteen users as [`gdn_tokens16_j`] does, the
/// ring copies taking user `u`'s newest rows from `qkv`. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens16_s(
    device: &mut Device,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    q: Quad4<KeyIn3<'_>>,
    k: Quad4<KeyIn3<'_>>,
    v: Quad4<ValueIn3<'_>>,
    qkv: &StepRows,
    ab: &StepGates,
    q_next: Quad4<&mut KeyRow>,
    k_next: Quad4<&mut KeyRow>,
    v_next: Quad4<&mut ValueRow>,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let mut rows: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 16, Vr]> = DmTensor::new();

    // User 0's state loads during part 1; part 1 loads every user's windows and computes every
    // user's inputs; user 1's state loads before the first pass of user 0's step, and each later
    // user's state before the first pass of the step before it.
    let s0: Dm<m![Kd, Vr]> = states.0.0.to_dm(&mut device.tdma);
    let (qn_all, kn_all, kq_all, value, pair) = part1_s(device, &q, &k, &v, qkv, ab, taps, gate_constants);
    let s1: Dm<m![Kd, Vr]> = states.0.1.to_dm(&mut device.tdma);

    let (o, next0) = token_step_u(device, &s0, &qn_all, &kn_all, &kq_all, &value, &pair, 0,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 0).to_hbm_view(&mut device.tdma, q_next.0.0.view_mut()),
            1 => k_row(qkv, 0).to_hbm_view(&mut device.tdma, k_next.0.0.view_mut()),
            2 => v_row(qkv, 0).to_hbm_view(&mut device.tdma, v_next.0.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 0);
    next0.view().to_hbm_view(&mut device.tdma, states.0.0.view_mut());
    drop(next0);
    drop(s0);

    let s2: Dm<m![Kd, Vr]> = states.0.2.to_dm(&mut device.tdma);
    let (o, next1) = token_step_u(device, &s1, &qn_all, &kn_all, &kq_all, &value, &pair, 1,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 1).to_hbm_view(&mut device.tdma, q_next.0.1.view_mut()),
            1 => k_row(qkv, 1).to_hbm_view(&mut device.tdma, k_next.0.1.view_mut()),
            2 => v_row(qkv, 1).to_hbm_view(&mut device.tdma, v_next.0.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 1);
    next1.view().to_hbm_view(&mut device.tdma, states.0.1.view_mut());
    drop(next1);
    drop(s1);

    let s3: Dm<m![Kd, Vr]> = states.0.3.to_dm(&mut device.tdma);
    let (o, next2) = token_step_u(device, &s2, &qn_all, &kn_all, &kq_all, &value, &pair, 2,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 2).to_hbm_view(&mut device.tdma, q_next.0.2.view_mut()),
            1 => k_row(qkv, 2).to_hbm_view(&mut device.tdma, k_next.0.2.view_mut()),
            2 => v_row(qkv, 2).to_hbm_view(&mut device.tdma, v_next.0.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 2);
    next2.view().to_hbm_view(&mut device.tdma, states.0.2.view_mut());
    drop(next2);
    drop(s2);

    let s4: Dm<m![Kd, Vr]> = states.1.0.to_dm(&mut device.tdma);
    let (o, next3) = token_step_u(device, &s3, &qn_all, &kn_all, &kq_all, &value, &pair, 3,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 3).to_hbm_view(&mut device.tdma, q_next.0.3.view_mut()),
            1 => k_row(qkv, 3).to_hbm_view(&mut device.tdma, k_next.0.3.view_mut()),
            2 => v_row(qkv, 3).to_hbm_view(&mut device.tdma, v_next.0.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 3);
    next3.view().to_hbm_view(&mut device.tdma, states.0.3.view_mut());
    drop(next3);
    drop(s3);

    let s5: Dm<m![Kd, Vr]> = states.1.1.to_dm(&mut device.tdma);
    let (o, next4) = token_step_u(device, &s4, &qn_all, &kn_all, &kq_all, &value, &pair, 4,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 4).to_hbm_view(&mut device.tdma, q_next.1.0.view_mut()),
            1 => k_row(qkv, 4).to_hbm_view(&mut device.tdma, k_next.1.0.view_mut()),
            2 => v_row(qkv, 4).to_hbm_view(&mut device.tdma, v_next.1.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 4);
    next4.view().to_hbm_view(&mut device.tdma, states.1.0.view_mut());
    drop(next4);
    drop(s4);

    let s6: Dm<m![Kd, Vr]> = states.1.2.to_dm(&mut device.tdma);
    let (o, next5) = token_step_u(device, &s5, &qn_all, &kn_all, &kq_all, &value, &pair, 5,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 5).to_hbm_view(&mut device.tdma, q_next.1.1.view_mut()),
            1 => k_row(qkv, 5).to_hbm_view(&mut device.tdma, k_next.1.1.view_mut()),
            2 => v_row(qkv, 5).to_hbm_view(&mut device.tdma, v_next.1.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 5);
    next5.view().to_hbm_view(&mut device.tdma, states.1.1.view_mut());
    drop(next5);
    drop(s5);

    let s7: Dm<m![Kd, Vr]> = states.1.3.to_dm(&mut device.tdma);
    let (o, next6) = token_step_u(device, &s6, &qn_all, &kn_all, &kq_all, &value, &pair, 6,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 6).to_hbm_view(&mut device.tdma, q_next.1.2.view_mut()),
            1 => k_row(qkv, 6).to_hbm_view(&mut device.tdma, k_next.1.2.view_mut()),
            2 => v_row(qkv, 6).to_hbm_view(&mut device.tdma, v_next.1.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 6);
    next6.view().to_hbm_view(&mut device.tdma, states.1.2.view_mut());
    drop(next6);
    drop(s6);

    let s8: Dm<m![Kd, Vr]> = states.2.0.to_dm(&mut device.tdma);
    let (o, next7) = token_step_u(device, &s7, &qn_all, &kn_all, &kq_all, &value, &pair, 7,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 7).to_hbm_view(&mut device.tdma, q_next.1.3.view_mut()),
            1 => k_row(qkv, 7).to_hbm_view(&mut device.tdma, k_next.1.3.view_mut()),
            2 => v_row(qkv, 7).to_hbm_view(&mut device.tdma, v_next.1.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 7);
    next7.view().to_hbm_view(&mut device.tdma, states.1.3.view_mut());
    drop(next7);
    drop(s7);

    let s9: Dm<m![Kd, Vr]> = states.2.1.to_dm(&mut device.tdma);
    let (o, next8) = token_step_u(device, &s8, &qn_all, &kn_all, &kq_all, &value, &pair, 8,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 8).to_hbm_view(&mut device.tdma, q_next.2.0.view_mut()),
            1 => k_row(qkv, 8).to_hbm_view(&mut device.tdma, k_next.2.0.view_mut()),
            2 => v_row(qkv, 8).to_hbm_view(&mut device.tdma, v_next.2.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 8);
    next8.view().to_hbm_view(&mut device.tdma, states.2.0.view_mut());
    drop(next8);
    drop(s8);

    let s10: Dm<m![Kd, Vr]> = states.2.2.to_dm(&mut device.tdma);
    let (o, next9) = token_step_u(device, &s9, &qn_all, &kn_all, &kq_all, &value, &pair, 9,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 9).to_hbm_view(&mut device.tdma, q_next.2.1.view_mut()),
            1 => k_row(qkv, 9).to_hbm_view(&mut device.tdma, k_next.2.1.view_mut()),
            2 => v_row(qkv, 9).to_hbm_view(&mut device.tdma, v_next.2.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 9);
    next9.view().to_hbm_view(&mut device.tdma, states.2.1.view_mut());
    drop(next9);
    drop(s9);

    let s11: Dm<m![Kd, Vr]> = states.2.3.to_dm(&mut device.tdma);
    let (o, next10) = token_step_u(device, &s10, &qn_all, &kn_all, &kq_all, &value, &pair, 10,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 10).to_hbm_view(&mut device.tdma, q_next.2.2.view_mut()),
            1 => k_row(qkv, 10).to_hbm_view(&mut device.tdma, k_next.2.2.view_mut()),
            2 => v_row(qkv, 10).to_hbm_view(&mut device.tdma, v_next.2.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 10);
    next10.view().to_hbm_view(&mut device.tdma, states.2.2.view_mut());
    drop(next10);
    drop(s10);

    let s12: Dm<m![Kd, Vr]> = states.3.0.to_dm(&mut device.tdma);
    let (o, next11) = token_step_u(device, &s11, &qn_all, &kn_all, &kq_all, &value, &pair, 11,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 11).to_hbm_view(&mut device.tdma, q_next.2.3.view_mut()),
            1 => k_row(qkv, 11).to_hbm_view(&mut device.tdma, k_next.2.3.view_mut()),
            2 => v_row(qkv, 11).to_hbm_view(&mut device.tdma, v_next.2.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 11);
    next11.view().to_hbm_view(&mut device.tdma, states.2.3.view_mut());
    drop(next11);
    drop(s11);

    let s13: Dm<m![Kd, Vr]> = states.3.1.to_dm(&mut device.tdma);
    let (o, next12) = token_step_u(device, &s12, &qn_all, &kn_all, &kq_all, &value, &pair, 12,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 12).to_hbm_view(&mut device.tdma, q_next.3.0.view_mut()),
            1 => k_row(qkv, 12).to_hbm_view(&mut device.tdma, k_next.3.0.view_mut()),
            2 => v_row(qkv, 12).to_hbm_view(&mut device.tdma, v_next.3.0.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 12);
    next12.view().to_hbm_view(&mut device.tdma, states.3.0.view_mut());
    drop(next12);
    drop(s12);

    let s14: Dm<m![Kd, Vr]> = states.3.2.to_dm(&mut device.tdma);
    let (o, next13) = token_step_u(device, &s13, &qn_all, &kn_all, &kq_all, &value, &pair, 13,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 13).to_hbm_view(&mut device.tdma, q_next.3.1.view_mut()),
            1 => k_row(qkv, 13).to_hbm_view(&mut device.tdma, k_next.3.1.view_mut()),
            2 => v_row(qkv, 13).to_hbm_view(&mut device.tdma, v_next.3.1.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 13);
    next13.view().to_hbm_view(&mut device.tdma, states.3.1.view_mut());
    drop(next13);
    drop(s13);

    let s15: Dm<m![Kd, Vr]> = states.3.3.to_dm(&mut device.tdma);
    let (o, next14) = token_step_u(device, &s14, &qn_all, &kn_all, &kq_all, &value, &pair, 14,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 14).to_hbm_view(&mut device.tdma, q_next.3.2.view_mut()),
            1 => k_row(qkv, 14).to_hbm_view(&mut device.tdma, k_next.3.2.view_mut()),
            2 => v_row(qkv, 14).to_hbm_view(&mut device.tdma, v_next.3.2.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 14);
    next14.view().to_hbm_view(&mut device.tdma, states.3.2.view_mut());
    drop(next14);
    drop(s14);

    let (o, next15) = token_step_u(device, &s15, &qn_all, &kn_all, &kq_all, &value, &pair, 15,
        &mut |device: &mut Device, stage: usize| match stage {
            0 => q_row(qkv, 15).to_hbm_view(&mut device.tdma, q_next.3.3.view_mut()),
            1 => k_row(qkv, 15).to_hbm_view(&mut device.tdma, k_next.3.3.view_mut()),
            2 => v_row(qkv, 15).to_hbm_view(&mut device.tdma, v_next.3.3.view_mut()),
            _ => {}
        });
    keep_row16(device, &o, &mut rows, 15);
    next15.view().to_hbm_view(&mut device.tdma, states.3.3.view_mut());
    drop(s15);
    rows.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 16], 1, m![Kh, Vg, Vc, Chunk / 16 = 1 #{!} 8, Chunk % 16, Vr]>(0),
    );
}
// ---------------------------------------------------------------------------------------------
// [`gdn_tokens16_r`] (innergate): the history of the sixteen users comes from the step buffers
// themselves. A decode step leaves every user's q, k and v rows in its `StepRows` buffer, so the
// last four steps' buffers ARE the four taps of the conv windows, already side by side: tap `j` of
// all sixteen users' q, k and v windows is one transfer each from `rows.j`, twelve transfers in
// all, instead of the 144 history-row transfers and the three newest transfers of [`gdn_tokens16_s`].
// The results are the same bit for bit: the windows hold the same values in the same slots and
// every pass after them is `part1_s`'s and `token_step_u`'s unchanged, with no ring copies.
// ---------------------------------------------------------------------------------------------

/// The q, k and v of tap `j` of all sixteen users from the step buffer `rows`, one transfer each,
/// as [`newest16`] does its three for the newest tap: the tap the windows' `Tap` axis, the source
/// the step buffer's own `Qkv` slots (q and k) and its `v` part (the two last `Qkv` slots, read as
/// `QkvHalf` 1). The values land in the same slots and the same per-user layout `key_hist16`,
/// `value_hist16` and `newest16` leave them, so the bits are theirs.
fn step_tap16(
    device: &mut Device,
    qw: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    kw: &mut DmTensor<bf16, Chip, Cl, USl, RowWindow>,
    vw: &mut DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]>,
    rows: &StepRows,
    j: usize,
) {
    rows.view()
        .tile::<m![Qkv], 1, m![U16, Qkv = 1 # Qkv, Kh, Kd]>(0)
        .to_dm_view(
            &mut device.tdma,
            qw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(j),
        );
    rows.view()
        .tile::<m![Qkv], 1, m![U16, Qkv = 1 # Qkv, Kh, Kd]>(1)
        .to_dm_view(
            &mut device.tdma,
            kw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Kd]>(j),
        );
    // SAFETY: as in [`newest16`], half 1 of a row is its v part, [Kh, Vg, Vc, Vr].
    let v_rows: HbmTensorView<'_, bf16, Chip, m![U16, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.view().reshape() };
    v_rows
        .tile::<m![QkvHalf], 1, m![U16, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_dm_view(
            &mut device.tdma,
            vw.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Vc, Vr]>(j),
        );
}

/// All of [`part1_s`] with the four taps of the three windows from the four step buffers instead of
/// the history tensors and the newest `qkv`: [`step_tap16`] once a step, the gate inputs one
/// transfer from `ab`. The passes are `part1_s`'s in their order over the same per-user values.
#[allow(clippy::too_many_arguments)]
fn part1_r(
    device: &mut Device,
    rows: (&StepRows, &StepRows, &StepRows, &StepRows),
    ab: &StepGates,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
) -> (
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Kd]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, 1 # 8]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Vr]>,
    DmTensor<f32, Chip, Cl, Sl, m![U16, Gab]>,
) {
    // The taps and the gate constants, once a launch as in `part1_s`: the key taps on the users'
    // slices, the value taps grouped like them and replicated over the users, the constants on
    // the users' slices.
    let q_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.0.to_dm(&mut device.tdma);
    let k_taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = taps.1.to_dm(&mut device.tdma);
    let v_taps: DmTensor<f32, Chip, Cl, USl, m![Vc / 2, Tap, Vc % 2, Vr]> =
        taps.2.to_dm(&mut device.tdma);
    let shift: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: DmTensor<f32, Chip, Cl, USl, m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf_on(device, &q_taps);
    let k_taps = taps_vrf_on(device, &k_taps);
    let v_taps = v_taps_vrf_on(device, &v_taps);
    let shift = vrf_pair_on(device, &shift);
    let sign = vrf_pair_on(device, &sign);
    let factor = vrf_pair_on(device, &factor);

    // The windows of all sixteen users: the four taps of q, k and v from the four step buffers,
    // one transfer each, the gate inputs one transfer.
    let mut qw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    let mut kw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    let mut vw: DmTensor<bf16, Chip, Cl, USl, m![Tap, Vc, Vr]> = DmTensor::new();
    step_tap16(device, &mut qw, &mut kw, &mut vw, rows.0, 0);
    step_tap16(device, &mut qw, &mut kw, &mut vw, rows.1, 1);
    step_tap16(device, &mut qw, &mut kw, &mut vw, rows.2, 2);
    step_tap16(device, &mut qw, &mut kw, &mut vw, rows.3, 3);
    let mut inputs: DmTensor<bf16, Chip, Cl, USl, m![Gab]> = DmTensor::new();
    ab.view().to_dm_view(&mut device.tdma, inputs.view_mut());

    // The key paths, the spread, the values and the gates, as `part1_s` runs them.
    let qc = key_conv_on(device, &qw, &q_taps);
    let kc = key_conv_on(device, &kw, &k_taps);
    let qa = key_silu_on(device, &qc);
    let ka = key_silu_on(device, &kc);
    let qn = l2_normalized_on(device, &qa, 0.088_388_35);
    let kn = l2_normalized_on(device, &ka, 1.0);
    let kv = vrf_key_on(device, &kn);
    let kq = key_dot_on(device, &qn, &kv);
    drop(qw);
    drop(kw);
    drop(qc);
    drop(kc);
    drop(qa);
    drop(ka);

    let qn_all = spread_key(device, &qn);
    let kn_all = spread_key(device, &kn);
    let kq_all = spread_dot(device, &kq);
    drop(qn);
    drop(kn);
    drop(kq);

    let vc = value_conv_on(device, &vw, &v_taps);
    drop(vw);
    let vs = value_silu_on(device, &vc);
    drop(vc);
    let value = turn_value(device, &vs);
    drop(vs);
    let gates = gates_on(device, &inputs, &shift, &sign, &factor);
    drop(inputs);
    let pair = spread_pair(device, &gates);
    (qn_all, kn_all, kq_all, value, pair)
}

/// [`gdn_tokens16_s`] with the history read from the four step buffers (innergate): `rows` the
/// four steps' `StepRows`, oldest first and the newest last, tap `j` of the three windows from
/// `rows.j`. There are no q, k or v user tensors and no `q_next`, `k_next` or `v_next`: part 2 runs
/// `token_step_u` for the sixteen users as [`gdn_tokens16_s`] does, with an empty ring closure, so
/// no row is copied anywhere. Same operations, same order, same bits.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tokens16_r(
    device: &mut Device,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    rows: (&StepRows, &StepRows, &StepRows, &StepRows),
    ab: &StepGates,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    gdn_tokens16_r_body(device, states, rows, ab, taps, gate_constants, out)
}

/// The body of [`gdn_tokens16_r`], verbatim, so [`super::qwen4_gdn_layer16`] runs it inside one
/// joined launch: the same statements in the same order.
pub(super) fn gdn_tokens16_r_body(
    device: &mut Device,
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    rows: (&StepRows, &StepRows, &StepRows, &StepRows),
    ab: &StepGates,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    out: &mut OutputChunkT,
) {
    let mut rows_out: DmTensor<bf16, Chip, Cl, Sl, m![Chunk % 16, Vr]> = DmTensor::new();

    // User 0's state loads during part 1; part 1 loads every user's windows and computes every
    // user's inputs; user 1's state loads before the first pass of user 0's step, and each later
    // user's state before the first pass of the step before it.
    let s0: Dm<m![Kd, Vr]> = states.0.0.to_dm(&mut device.tdma);
    let (qn_all, kn_all, kq_all, value, pair) = part1_r(device, rows, ab, taps, gate_constants);
    let s1: Dm<m![Kd, Vr]> = states.0.1.to_dm(&mut device.tdma);

    let (o, next0) = token_step_u(device, &s0, &qn_all, &kn_all, &kq_all, &value, &pair, 0,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 0);
    next0.view().to_hbm_view(&mut device.tdma, states.0.0.view_mut());
    drop(next0);
    drop(s0);

    let s2: Dm<m![Kd, Vr]> = states.0.2.to_dm(&mut device.tdma);
    let (o, next1) = token_step_u(device, &s1, &qn_all, &kn_all, &kq_all, &value, &pair, 1,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 1);
    next1.view().to_hbm_view(&mut device.tdma, states.0.1.view_mut());
    drop(next1);
    drop(s1);

    let s3: Dm<m![Kd, Vr]> = states.0.3.to_dm(&mut device.tdma);
    let (o, next2) = token_step_u(device, &s2, &qn_all, &kn_all, &kq_all, &value, &pair, 2,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 2);
    next2.view().to_hbm_view(&mut device.tdma, states.0.2.view_mut());
    drop(next2);
    drop(s2);

    let s4: Dm<m![Kd, Vr]> = states.1.0.to_dm(&mut device.tdma);
    let (o, next3) = token_step_u(device, &s3, &qn_all, &kn_all, &kq_all, &value, &pair, 3,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 3);
    next3.view().to_hbm_view(&mut device.tdma, states.0.3.view_mut());
    drop(next3);
    drop(s3);

    let s5: Dm<m![Kd, Vr]> = states.1.1.to_dm(&mut device.tdma);
    let (o, next4) = token_step_u(device, &s4, &qn_all, &kn_all, &kq_all, &value, &pair, 4,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 4);
    next4.view().to_hbm_view(&mut device.tdma, states.1.0.view_mut());
    drop(next4);
    drop(s4);

    let s6: Dm<m![Kd, Vr]> = states.1.2.to_dm(&mut device.tdma);
    let (o, next5) = token_step_u(device, &s5, &qn_all, &kn_all, &kq_all, &value, &pair, 5,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 5);
    next5.view().to_hbm_view(&mut device.tdma, states.1.1.view_mut());
    drop(next5);
    drop(s5);

    let s7: Dm<m![Kd, Vr]> = states.1.3.to_dm(&mut device.tdma);
    let (o, next6) = token_step_u(device, &s6, &qn_all, &kn_all, &kq_all, &value, &pair, 6,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 6);
    next6.view().to_hbm_view(&mut device.tdma, states.1.2.view_mut());
    drop(next6);
    drop(s6);

    let s8: Dm<m![Kd, Vr]> = states.2.0.to_dm(&mut device.tdma);
    let (o, next7) = token_step_u(device, &s7, &qn_all, &kn_all, &kq_all, &value, &pair, 7,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 7);
    next7.view().to_hbm_view(&mut device.tdma, states.1.3.view_mut());
    drop(next7);
    drop(s7);

    let s9: Dm<m![Kd, Vr]> = states.2.1.to_dm(&mut device.tdma);
    let (o, next8) = token_step_u(device, &s8, &qn_all, &kn_all, &kq_all, &value, &pair, 8,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 8);
    next8.view().to_hbm_view(&mut device.tdma, states.2.0.view_mut());
    drop(next8);
    drop(s8);

    let s10: Dm<m![Kd, Vr]> = states.2.2.to_dm(&mut device.tdma);
    let (o, next9) = token_step_u(device, &s9, &qn_all, &kn_all, &kq_all, &value, &pair, 9,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 9);
    next9.view().to_hbm_view(&mut device.tdma, states.2.1.view_mut());
    drop(next9);
    drop(s9);

    let s11: Dm<m![Kd, Vr]> = states.2.3.to_dm(&mut device.tdma);
    let (o, next10) = token_step_u(device, &s10, &qn_all, &kn_all, &kq_all, &value, &pair, 10,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 10);
    next10.view().to_hbm_view(&mut device.tdma, states.2.2.view_mut());
    drop(next10);
    drop(s10);

    let s12: Dm<m![Kd, Vr]> = states.3.0.to_dm(&mut device.tdma);
    let (o, next11) = token_step_u(device, &s11, &qn_all, &kn_all, &kq_all, &value, &pair, 11,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 11);
    next11.view().to_hbm_view(&mut device.tdma, states.2.3.view_mut());
    drop(next11);
    drop(s11);

    let s13: Dm<m![Kd, Vr]> = states.3.1.to_dm(&mut device.tdma);
    let (o, next12) = token_step_u(device, &s12, &qn_all, &kn_all, &kq_all, &value, &pair, 12,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 12);
    next12.view().to_hbm_view(&mut device.tdma, states.3.0.view_mut());
    drop(next12);
    drop(s12);

    let s14: Dm<m![Kd, Vr]> = states.3.2.to_dm(&mut device.tdma);
    let (o, next13) = token_step_u(device, &s13, &qn_all, &kn_all, &kq_all, &value, &pair, 13,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 13);
    next13.view().to_hbm_view(&mut device.tdma, states.3.1.view_mut());
    drop(next13);
    drop(s13);

    let s15: Dm<m![Kd, Vr]> = states.3.3.to_dm(&mut device.tdma);
    let (o, next14) = token_step_u(device, &s14, &qn_all, &kn_all, &kq_all, &value, &pair, 14,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 14);
    next14.view().to_hbm_view(&mut device.tdma, states.3.2.view_mut());
    drop(next14);
    drop(s14);

    let (o, next15) = token_step_u(device, &s15, &qn_all, &kn_all, &kq_all, &value, &pair, 15,
        &mut |_device: &mut Device, _stage: usize| {});
    keep_row16(device, &o, &mut rows_out, 15);
    next15.view().to_hbm_view(&mut device.tdma, states.3.3.view_mut());
    drop(s15);
    rows_out.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Chunk / 16], 1, m![Kh, Vg, Vc, Chunk / 16 = 1 #{!} 8, Chunk % 16, Vr]>(0),
    );
}

// ---------------------------------------------------------------------------------------------
// [`tokens16r_check`], the host check for [`gdn_tokens16_r`] (innergate).
// ---------------------------------------------------------------------------------------------

use furiosa_opt_std::runtime::{launch, HbmBuffer};
use super::qwen4_arena::{pending, tensor, Pending};
use super::qwen4_gdn::{split, GdnSequence, GdnSnapshot, GdnWeights, QKV_ROW};
use std::io;

/// Four users' inputs for a [`gdn_tokens16_s`] launch, pulled from four [`GdnSequence`]s: the
/// states, the three history rows of q, k and v (oldest first) and the ring slots the newest rows
/// go to. Each sequence's `seen` advances by one, as `Quad::next` in `qwen4_gdn` does.
struct OldGroup<'a> {
    states: (&'a mut State, &'a mut State, &'a mut State, &'a mut State),
    q: (KeyIn3<'a>, KeyIn3<'a>, KeyIn3<'a>, KeyIn3<'a>),
    k: (KeyIn3<'a>, KeyIn3<'a>, KeyIn3<'a>, KeyIn3<'a>),
    v: (ValueIn3<'a>, ValueIn3<'a>, ValueIn3<'a>, ValueIn3<'a>),
    q_next: (&'a mut KeyRow, &'a mut KeyRow, &'a mut KeyRow, &'a mut KeyRow),
    k_next: (&'a mut KeyRow, &'a mut KeyRow, &'a mut KeyRow, &'a mut KeyRow),
    v_next: (&'a mut ValueRow, &'a mut ValueRow, &'a mut ValueRow, &'a mut ValueRow),
}

/// One group of four users of [`gdn_tokens16_s`] from the next four sequences.
fn old_group<'a>(
    sequences: &mut impl Iterator<Item = &'a mut GdnSequence>,
) -> OldGroup<'a> {
    let mut one = || {
        let GdnSequence {
            state,
            q: q_ring,
            k: k_ring,
            v: v_ring,
            seen,
            ..
        } = sequences.next().expect("sixteen sequences");
        let at = *seen % 4;
        *seen += 1;
        let order = [(at + 1) % 4, (at + 2) % 4, (at + 3) % 4];
        let (q_next, qh) = split(q_ring, at, order);
        let (k_next, kh) = split(k_ring, at, order);
        let (v_next, vh) = split(v_ring, at, order);
        (
            state,
            (qh[0], qh[1], qh[2]),
            (kh[0], kh[1], kh[2]),
            (vh[0], vh[1], vh[2]),
            q_next,
            k_next,
            v_next,
        )
    };
    let (a, b, c, d) = (one(), one(), one(), one());
    OldGroup {
        states: (a.0, b.0, c.0, d.0),
        q: (a.1, b.1, c.1, d.1),
        k: (a.2, b.2, c.2, d.2),
        v: (a.3, b.3, c.3, d.3),
        q_next: (a.4, b.4, c.4, d.4),
        k_next: (a.5, b.5, c.5, d.5),
        v_next: (a.6, b.6, c.6, d.6),
    }
}

/// One group of four users' states for a [`gdn_tokens16_r`] launch, from the next four sequences
/// (the new kernel has no ring, so `seen` is not touched).
fn states_group<'a>(
    sequences: &mut impl Iterator<Item = &'a mut GdnSequence>,
) -> (&'a mut State, &'a mut State, &'a mut State, &'a mut State) {
    let mut one = || {
        let GdnSequence { state, .. } = sequences.next().expect("sixteen sequences");
        state
    };
    (one(), one(), one(), one())
}

/// [`super::qwen4_gdn::gdn_tokens16_s`] against [`gdn_tokens16_r`] (innergate): the sixteen users'
/// history read from the four step buffers instead of the user tensors and the ring copies, on
/// their own copies of everything, six tokens in a row, compared in bits. Every user has its own
/// random state and its own three random history rows for q, k and v; the old kernel gets them as
/// the user tensors, the new one as rows of three step buffers built on the host from the same
/// values, the newest token's rows rotating the four step buffers on the host side. After the six
/// tokens, every user's state is compared in bits and the new kernel's output counted for non-finite
/// values; then a control exchanges users 0 and 1 in the oldest step buffer and shows the output
/// changes; then `n` launches of each are timed back to back, the two alternating.
pub async fn tokens16r_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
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

    // The weights, random in the host layouts `GdnWeights::new` takes, in tokens_check's ranges.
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

    // Every user's own random state and its own three random history rows for q, k and v.
    let mut states_host: Vec<Vec<f32>> = Vec::new();
    let mut hist_q: Vec<Vec<Vec<bf16>>> = Vec::new();
    let mut hist_k: Vec<Vec<Vec<bf16>>> = Vec::new();
    let mut hist_v: Vec<Vec<Vec<bf16>>> = Vec::new();
    for _u in 0..16 {
        states_host.push((0..n_state).map(|_| 0.2 * unit(next()) - 0.1).collect());
        hist_q.push(
            (0..3)
                .map(|_| (0..n_key_row).map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0)).collect())
                .collect(),
        );
        hist_k.push(
            (0..3)
                .map(|_| (0..n_key_row).map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0)).collect())
                .collect(),
        );
        hist_v.push(
            (0..3)
                .map(|_| (0..n_val_row).map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0)).collect())
                .collect(),
        );
    }

    // The old kernel's snapshots: the three history rows in ring slots 1 to 3 (slot 0 is the next
    // token's, overwritten), so `Quad::next`'s order reads them oldest first.
    let snaps: Vec<GdnSnapshot> = (0..16)
        .map(|u| {
            let mut q_slots = vec![vec![bf16::from_f32(0.0); n_key_row]; 4];
            let mut k_slots = vec![vec![bf16::from_f32(0.0); n_key_row]; 4];
            let mut v_slots = vec![vec![bf16::from_f32(0.0); n_val_row]; 4];
            for j in 0..3 {
                q_slots[j + 1] = hist_q[u][j].clone();
                k_slots[j + 1] = hist_k[u][j].clone();
                v_slots[j + 1] = hist_v[u][j].clone();
            }
            GdnSnapshot {
                state: states_host[u].clone(),
                q: q_slots,
                k: k_slots,
                v: v_slots,
                seen: 0,
            }
        })
        .collect();

    // The two sets, from the same content; the outputs start filled so a row a kernel does not
    // write shows.
    let mut seqs_o = Vec::new();
    let mut seqs_n = Vec::new();
    for snap in &snaps {
        let mut so = GdnSequence::new(device).await?;
        so.restore(device, snap).await?;
        seqs_o.push(so);
        let mut sn = GdnSequence::new(device).await?;
        sn.restore(device, snap).await?;
        seqs_n.push(sn);
    }
    let out_o = upload(device, vec![0x7fu8; OutputChunkT::size()]).await?;
    let out_n = upload(device, vec![0xffu8; OutputChunkT::size()]).await?;
    let mut out_o_t: OutputChunkT = tensor(&out_o)?;
    let mut out_n_t: OutputChunkT = tensor(&out_n)?;

    // The four step buffers: the three history rows as step buffers (row `u` of buffer `j` is user
    // `u`'s history row `j`, its q, k and v packed as `StepRows` documents), and a placeholder for
    // the newest. `rot` is the oldest-first index into them.
    let mut bufs: Vec<HbmBuffer> = Vec::new();
    for j in 0..3 {
        let mut bytes = Vec::with_capacity(16 * QKV_ROW);
        for u in 0..16 {
            bytes.extend(bf16_bytes(&hist_q[u][j]));
            bytes.extend(bf16_bytes(&hist_k[u][j]));
            bytes.extend(bf16_bytes(&hist_v[u][j]));
        }
        bufs.push(upload(device, bytes).await?);
    }
    bufs.push(upload(device, vec![0u8; 16 * QKV_ROW]).await?);
    let ab_buf = upload(device, vec![0u8; 16 * 512]).await?;
    let mut step_views: Vec<StepRows> = Vec::new();
    for b in &bufs {
        step_views.push(tensor(b)?);
    }
    let ab_s: StepGates = tensor(&ab_buf)?;
    let mut rot = 0usize;

    let taps = (&weights.q_taps, &weights.k_taps, &weights.v_taps);
    let constants = (&weights.shift, &weights.sign, &weights.factor);
    let mut report = Vec::new();

    // A kernel image's first launch in a process may miscompute: one uncounted token each, then the
    // content again.
    {
        let scratch = upload(device, vec![0u8; OutputChunkT::size()]).await?;
        let mut scratch_t: OutputChunkT = tensor(&scratch)?;
        let mut work: Vec<Pending> = Vec::new();
        {
            let mut it_o = seqs_o.iter_mut();
            let (g0, g1, g2, g3) = (
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
            );
            let args = (
                &mut *device,
                (g0.states, g1.states, g2.states, g3.states),
                (g0.q, g1.q, g2.q, g3.q),
                (g0.k, g1.k, g2.k, g3.k),
                (g0.v, g1.v, g2.v, g3.v),
                &step_views[3],
                &ab_s,
                (g0.q_next, g1.q_next, g2.q_next, g3.q_next),
                (g0.k_next, g1.k_next, g2.k_next, g3.k_next),
                (g0.v_next, g1.v_next, g2.v_next, g3.v_next),
                taps,
                constants,
                &mut scratch_t,
            );
            work.push(pending(launch(gdn_tokens16_s, args).submit()));
        }
        {
            let mut it_n = seqs_n.iter_mut();
            let (s0, s1, s2, s3) = (
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
            );
            let args = (
                &mut *device,
                (s0, s1, s2, s3),
                (&step_views[0], &step_views[1], &step_views[2], &step_views[3]),
                &ab_s,
                taps,
                constants,
                &mut scratch_t,
            );
            work.push(pending(launch(gdn_tokens16_r, args).submit()));
        }
        for w in work {
            w.await?;
        }
    }
    for (seq, snap) in seqs_o.iter_mut().zip(&snaps) {
        seq.restore(device, snap).await?;
    }
    for (seq, snap) in seqs_n.iter_mut().zip(&snaps) {
        seq.restore(device, snap).await?;
    }

    // Six tokens in a row, the same `qkv` and `ab` for both kernels.
    for t in 0..6 {
        let qkv_vals: Vec<bf16> = (0..16 * QKV_ROW / 2)
            .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
            .collect();
        let qkv_bytes = bf16_bytes(&qkv_vals);
        let ab_vals: Vec<bf16> = (0..16 * n_ab)
            .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
            .collect();
        let ab_bytes = bf16_bytes(&ab_vals);
        // The newest rows go into the step buffer that will be `rows.3`; the gate inputs into their
        // own buffer. Both kernels read them.
        {
            let mut tb = bufs[(rot + 3) % 4].alias(..).map_err(other)?;
            let tgt = tb.slice_mut(0, ..).map_err(other)?;
            device
                .pdma
                .to_hbm(vec![(qkv_bytes.as_slice(), tgt)])
                .await
                .map_err(other)?;
        }
        {
            let mut tb = ab_buf.alias(..).map_err(other)?;
            let tgt = tb.slice_mut(0, ..).map_err(other)?;
            device
                .pdma
                .to_hbm(vec![(ab_bytes.as_slice(), tgt)])
                .await
                .map_err(other)?;
        }

        let mut work: Vec<Pending> = Vec::new();
        {
            let mut it_o = seqs_o.iter_mut();
            let (g0, g1, g2, g3) = (
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
            );
            let args = (
                &mut *device,
                (g0.states, g1.states, g2.states, g3.states),
                (g0.q, g1.q, g2.q, g3.q),
                (g0.k, g1.k, g2.k, g3.k),
                (g0.v, g1.v, g2.v, g3.v),
                &step_views[(rot + 3) % 4],
                &ab_s,
                (g0.q_next, g1.q_next, g2.q_next, g3.q_next),
                (g0.k_next, g1.k_next, g2.k_next, g3.k_next),
                (g0.v_next, g1.v_next, g2.v_next, g3.v_next),
                taps,
                constants,
                &mut out_o_t,
            );
            work.push(pending(launch(gdn_tokens16_s, args).submit()));
        }
        {
            let mut it_n = seqs_n.iter_mut();
            let (s0, s1, s2, s3) = (
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
            );
            let args = (
                &mut *device,
                (s0, s1, s2, s3),
                (
                    &step_views[rot],
                    &step_views[(rot + 1) % 4],
                    &step_views[(rot + 2) % 4],
                    &step_views[(rot + 3) % 4],
                ),
                &ab_s,
                taps,
                constants,
                &mut out_n_t,
            );
            work.push(pending(launch(gdn_tokens16_r, args).submit()));
        }
        for w in work {
            w.await?;
        }

        // The written output rows of the sixteen users, in bits. The `Chunk` axis is the row;
        // `Vr` is the fastest axis, so the row of flat index `i` is `(i / Vr) % Chunk`.
        let vals_o = out_o_t
            .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let vals_n = out_n_t
            .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let in_rows = |i: usize| (i / Vr::SIZE) % Chunk::SIZE < 16;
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
            format!("16r token {t} out differ of {}", out_o_bits.len()),
            differ_u16(&out_o_bits, &out_n_bits) as f64,
        ));

        // The old kernel's history advanced by its ring copies (its `seen` did in `old_group`);
        // the new one's by rotating the four step buffers, no copies.
        if t < 5 {
            rot = (rot + 1) % 4;
        }
    }

    // After the six: every user's state in bits, and the new kernel's output and states counted for
    // non-finite values.
    let vals_n = out_n_t
        .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let in_rows = |i: usize| (i / Vr::SIZE) % Chunk::SIZE < 16;
    let mut nonfinite = 0usize;
    let mut out_checked = 0usize;
    for (i, x) in vals_n.iter().enumerate() {
        if in_rows(i) {
            out_checked += 1;
            if !x.to_f32().is_finite() {
                nonfinite += 1;
            }
        }
    }
    let mut state_differ = 0usize;
    let mut state_total = 0usize;
    for u in 0..16 {
        let st_o = seqs_o[u]
            .state
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let st_n = seqs_n[u]
            .state
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        state_total += st_o.len();
        state_differ += st_o
            .iter()
            .map(|x| x.to_bits())
            .zip(st_n.iter().map(|x| x.to_bits()))
            .filter(|(a, b)| a != b)
            .count();
        nonfinite += st_n.iter().filter(|x| !x.is_finite()).count();
    }
    report.push((
        format!("16r state differ of {state_total}"),
        state_differ as f64,
    ));
    report.push((
        format!("16r of {} values non-finite", out_checked + state_total),
        nonfinite as f64,
    ));

    // The control, which must be large: users 0 and 1 exchanged in the oldest step buffer change the
    // output, on states put back to a known snapshot.
    let mut snap_n = Vec::new();
    for seq in seqs_n.iter() {
        snap_n.push(seq.snapshot(device).await?);
    }
    let scratch = upload(device, vec![0u8; OutputChunkT::size()]).await?;
    let mut scratch_t: OutputChunkT = tensor(&scratch)?;
    let scratch2 = upload(device, vec![0u8; 16 * QKV_ROW]).await?;
    let scratch2_view: StepRows = tensor(&scratch2)?;
    // The launch without the exchange.
    {
        let mut it_n = seqs_n.iter_mut();
        let (s0, s1, s2, s3) = (
            states_group(&mut it_n),
            states_group(&mut it_n),
            states_group(&mut it_n),
            states_group(&mut it_n),
        );
        let args = (
            &mut *device,
            (s0, s1, s2, s3),
            (
                &step_views[rot],
                &step_views[(rot + 1) % 4],
                &step_views[(rot + 2) % 4],
                &step_views[(rot + 3) % 4],
            ),
            &ab_s,
            taps,
            constants,
            &mut scratch_t,
        );
        pending(launch(gdn_tokens16_r, args).submit()).await?;
    }
    let out_a = scratch_t
        .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    for (seq, snap) in seqs_n.iter_mut().zip(&snap_n) {
        seq.restore(device, snap).await?;
    }
    // The oldest step buffer with users 0 and 1 exchanged.
    let mut host = vec![0u8; 16 * QKV_ROW];
    {
        let slice = bufs[rot].slice(0, ..).map_err(other)?;
        device
            .pdma
            .to_host(vec![(slice, host.as_mut_slice())])
            .await
            .map_err(other)?;
    }
    {
        let (u0, rest) = host.split_at_mut(QKV_ROW);
        let (u1, _) = rest.split_at_mut(QKV_ROW);
        u0.swap_with_slice(u1);
    }
    {
        let mut tb = scratch2.alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(host.as_slice(), tgt)])
            .await
            .map_err(other)?;
    }
    // The launch with the exchange, on the states put back.
    {
        let mut it_n = seqs_n.iter_mut();
        let (s0, s1, s2, s3) = (
            states_group(&mut it_n),
            states_group(&mut it_n),
            states_group(&mut it_n),
            states_group(&mut it_n),
        );
        let args = (
            &mut *device,
            (s0, s1, s2, s3),
            (
                &scratch2_view,
                &step_views[(rot + 1) % 4],
                &step_views[(rot + 2) % 4],
                &step_views[(rot + 3) % 4],
            ),
            &ab_s,
            taps,
            constants,
            &mut scratch_t,
        );
        pending(launch(gdn_tokens16_r, args).submit()).await?;
    }
    let out_b = scratch_t
        .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let in_rows = |i: usize| (i / Vr::SIZE) % Chunk::SIZE < 16;
    let out_a_bits: Vec<u16> = out_a
        .iter()
        .enumerate()
        .filter(|(i, _)| in_rows(*i))
        .map(|(_, x)| x.to_bits())
        .collect();
    let out_b_bits: Vec<u16> = out_b
        .iter()
        .enumerate()
        .filter(|(i, _)| in_rows(*i))
        .map(|(_, x)| x.to_bits())
        .collect();
    report.push((
        format!(
            "16r control, users 0 and 1 swapped in one history buffer, out unlike of {}",
            out_a_bits.len()
        ),
        differ_u16(&out_a_bits, &out_b_bits) as f64,
    ));

    // The timing: n launches of each queued back to back, the old and the new alternating twice
    // each.
    for _ in 0..2 {
        let t0 = std::time::Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            let mut it_o = seqs_o.iter_mut();
            let (g0, g1, g2, g3) = (
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
                old_group(&mut it_o),
            );
            let args = (
                &mut *device,
                (g0.states, g1.states, g2.states, g3.states),
                (g0.q, g1.q, g2.q, g3.q),
                (g0.k, g1.k, g2.k, g3.k),
                (g0.v, g1.v, g2.v, g3.v),
                &step_views[(rot + 3) % 4],
                &ab_s,
                (g0.q_next, g1.q_next, g2.q_next, g3.q_next),
                (g0.k_next, g1.k_next, g2.k_next, g3.k_next),
                (g0.v_next, g1.v_next, g2.v_next, g3.v_next),
                taps,
                constants,
                &mut out_o_t,
            );
            work.push(pending(launch(gdn_tokens16_s, args).submit()));
        }
        for w in work {
            w.await?;
        }
        report.push((
            "old us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
        let t0 = std::time::Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            let mut it_n = seqs_n.iter_mut();
            let (s0, s1, s2, s3) = (
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
                states_group(&mut it_n),
            );
            let args = (
                &mut *device,
                (s0, s1, s2, s3),
                (
                    &step_views[rot],
                    &step_views[(rot + 1) % 4],
                    &step_views[(rot + 2) % 4],
                    &step_views[(rot + 3) % 4],
                ),
                &ab_s,
                taps,
                constants,
                &mut out_n_t,
            );
            work.push(pending(launch(gdn_tokens16_r, args).submit()));
        }
        for w in work {
            w.await?;
        }
        report.push((
            "new us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
    }
    Ok(report)
}