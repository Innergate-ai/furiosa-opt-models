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
    gates_rows, state_dot, channels_one, outer, rounded_sum, state_scale, sum, vrf_channels,
    vrf_pair, value_conv_rows, value_silu_rows, Chunk, Chip, Cl, Gab, GateConstants, GateInputs,
    Kd, KeyRow, KeyTaps, KeyWindow, Kh, One, OutputChunkT, PLanes, Sl, State, Tap, ValueRow,
    ValueTaps, Vg, Vc, Vr, keep_row16,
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

/// One user's gate inputs into row `u`, as `gdn_token` loads `ab` per user: the inputs match the
/// slices' own axes, so they land once, 16 values a slice.
fn ab_user(
    device: &mut Device,
    inputs: &mut DmTensor<bf16, Chip, Cl, Sl, m![U16, Gab]>,
    ab: &GateInputs,
    u: usize,
) {
    ab.view().to_dm_view(
        &mut device.tdma,
        inputs.view_mut().tile::<m![U16], 1, m![U16 = 1 #{!} 16, Gab]>(u),
    );
}

/// All sixteen users' gate inputs.
fn ab16(
    device: &mut Device,
    inputs: &mut DmTensor<bf16, Chip, Cl, Sl, m![U16, Gab]>,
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
    let shift: Dm<m![Gab]> = gate_constants.0.to_dm(&mut device.tdma);
    let sign: Dm<m![Gab]> = gate_constants.1.to_dm(&mut device.tdma);
    let factor: Dm<m![Gab]> = gate_constants.2.to_dm(&mut device.tdma);
    let q_taps = taps_vrf_on(device, &q_taps);
    let k_taps = taps_vrf_on(device, &k_taps);
    let v_taps = device
        .sub
        .begin(v_taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let shift = vrf_pair(device, &shift);
    let sign = vrf_pair(device, &sign);
    let factor = vrf_pair(device, &factor);

    // The windows of all sixteen users: q and k on the users' slices, the values and the gate
    // inputs on the value chunks' slices with the user an outer time axis.
    let mut qw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    windows16(device, &mut qw, q);
    let mut kw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    windows16(device, &mut kw, k);
    let mut vw: DmTensor<bf16, Chip, Cl, Sl, m![U16, Tap, Vr]> = DmTensor::new();
    value_windows16(device, &mut vw, v);
    let mut inputs: DmTensor<bf16, Chip, Cl, Sl, m![U16, Gab]> = DmTensor::new();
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
    let pair = gates_rows(device, &inputs, &shift, &sign, &factor);
    drop(inputs);
    (qn_all, kn_all, kq_all, value, pair)
}

/// Step 2 of the design: all of part 1, the results stored so the work is kept. The stores are
/// for the count only; in the final kernel the step reads the tensors from DM.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_tok16_p1(
    device: &mut Device,
    q: &Quad4<KeyIn4<'_>>,
    k: &Quad4<KeyIn4<'_>>,
    v: &Quad4<ValueIn4<'_>>,
    ab: &Quad4<&GateInputs>,
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    q_out: &mut HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, Kd]>,
    k_out: &mut HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, Kd]>,
    v_out: &mut HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, Vr]>,
    pair_out: &mut HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, Gab]>,
) {
    let (qn_all, kn_all, kq_all, value, pair) = part1(device, q, k, v, ab, taps, gate_constants);
    qn_all.view().to_hbm_view(&mut device.tdma, q_out.view_mut());
    kn_all.view().to_hbm_view(&mut device.tdma, k_out.view_mut());
    // SAFETY: the same slots a slice holds, in the same order; the dot's padding lanes are
    // allocated.
    let kq_all: DmTensor<f32, Chip, Cl, Sl, m![U16, PLanes]> = unsafe { kq_all.reshape() };
    let _kq: HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, PLanes]> = kq_all.to_hbm(&mut device.tdma);
    value.view().to_hbm_view(&mut device.tdma, v_out.view_mut());
    pair.view().to_hbm_view(&mut device.tdma, pair_out.view_mut());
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

/// Step 1 of the design: the q windows of all sixteen users, their convolutions, SiLUs, norms and
/// dot on the users' slices, and the spread over the value chunks. Counted on its own; the store
/// at the end keeps the work from being dropped.
#[device(chip = 1)]
pub fn gdn_tok16_q(
    device: &mut Device,
    q: (
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
        (KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>, KeyIn4<'_>),
    ),
    q_taps: &KeyTaps,
    out: &mut HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, Kd]>,
) {
    let taps: DmTensor<f32, Chip, Cl, USl, KeyWindow> = q_taps.to_dm(&mut device.tdma);
    let taps = taps_vrf_on(device, &taps);
    let mut qw: DmTensor<bf16, Chip, Cl, USl, RowWindow> = DmTensor::new();
    windows16(device, &mut qw, &q);
    let qc = key_conv_on(device, &qw, &taps);
    let qa = key_silu_on(device, &qc);
    let qn = l2_normalized_on(device, &qa, 0.088_388_35);
    let kv = vrf_key_on(device, &qn);
    let kq = key_dot_on(device, &qn, &kv);
    let qn_all = spread_key(device, &qn);
    let kq_all = spread_dot(device, &kq);
    qn_all.view().to_hbm_view(&mut device.tdma, out.view_mut());
    // SAFETY: the same 128 slots a slice holds, in the same order; the dot's padding lanes are
    // allocated, and this store is only here to keep the work from being dropped.
    let kq_all: DmTensor<f32, Chip, Cl, Sl, m![U16, PLanes]> = unsafe { kq_all.reshape() };
    let _kq: HbmTensor<f32, Chip, m![Vg, Kh, Vc, U16, PLanes]> = kq_all.to_hbm(&mut device.tdma);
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
