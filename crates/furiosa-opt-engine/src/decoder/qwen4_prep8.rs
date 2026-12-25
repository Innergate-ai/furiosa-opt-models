//! `gdn_prep_rows_b16` with the eight 16-row batches side by side in the key slices (innergate).
//!
//! The old kernel ran the eight batches (2 halves `PHalf` x 4 phases `PPhase`, row
//! `r = half*64 + b*4 + phase`) one after another on the 16 key-head slices `KeySl`, the other 15
//! `Vc` slots of each key head idle; every batch loaded its own conv windows and ran its own conv,
//! silu, dots, inverse norm and normalize for q and for k (~80 main passes). This puts the eight
//! batches on 128 slices, [`PrepSl`], so each step is one pass for all 128 rows of q and one for k.
//! The value path and the gates path are unchanged. Same operations, same order, same bits.

use super::qwen4_gdn::{
    // axes
    BRows, Gab, GRows, Kh, Kd, PPhase, PGroup4, PHalf, PRows, Qkv, Tap, Vg, Vc, Vr,
    // types
    Chip, Cl, Dm, PrepDm, Sl, ValueWindow, Vrf,
    // tensors and constants
    GateConstants, GateInputChunk, KeyTaps, PreparedGateChunk, PreparedValueChunk, QKV_ROW,
    ValueTaps,
    // helpers
    gates_rows, inverse_norm_rows, key_conv_rows, key_dot_rows, key_silu_rows, value_conv_wide,
    value_rows3, value_rows4, value_slot, value_silu_into, vrf_key_rows, vrf_one_rows, vrf_pair,
};
use furiosa_opt_std::prelude::*;
use std::io;

/// `QWEN4_PREP8=0`: the old per-batch [`super::qwen4_gdn::gdn_prep_rows_b16`].
pub(crate) fn prep8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PREP8").map_or(true, |v| v != "0"))
}

/// The eight batches (2 halves x 4 phases) by 16 key heads, side by side: `Vc`'s 16 slots stand for
/// `[PHalf 2][PPhase 4][2 unused]`, the last factor padded to a full cluster. One slice holds the
/// 16 rows of one batch.
pub(crate) type PrepSl = m![Kh, PHalf, PPhase, 1 # 2];
/// One batch's conv window: 16 rows, 4 taps, 128 dims, BF16.
type PrepWin16 = DmTensor<bf16, Chip, Cl, PrepSl, m![BRows, Tap, Kd]>;
/// The conv taps on [`PrepSl`], each phase's slices rotated its own way.
type PrepTaps = DmTensor<f32, Chip, Cl, PrepSl, m![Tap, Kd]>;
/// The prepared q or k rows on [`PrepSl`]: one batch's 16 rows, BF16.
type PrepOut16 = DmTensor<bf16, Chip, Cl, PrepSl, m![BRows, Kd]>;
/// The output view of a [`PrepOut16`] store: [`super::qwen4_gdn_mx::KeyChunk16`] regrouped.
type KeyOutView<'l> =
    HbmTensorViewMut<'l, bf16, Chip, m![PHalf, BRows / 8, Vg, Kh, BRows % 8, PPhase, Kd]>;

/// [`super::qwen4_gdn::prep_key_window`] for [`PrepSl`]: slot `slot` of every phase's slices, both
/// halves at once. HBM view `m![PHalf, BRows, PPhase, Qkv, Kh, Kd]` at offset `shift * QKV_ROW`,
/// tiled to one `PPhase` and one `Qkv`, into the slices of that phase.
fn prep_key_window8(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    (shift, phase, part): (usize, usize, usize),
    window: &mut PrepWin16,
    slot: usize,
) {
    let rows =
        HbmTensorView::<bf16, Chip, m![PHalf, BRows, PPhase, Qkv, Kh, Kd]>::new(ext, shift * QKV_ROW);
    rows.tile::<m![PPhase], 1, m![PHalf, BRows, PPhase = 1 # PPhase, Qkv, Kh, Kd]>(phase)
        .tile::<m![Qkv], 1, m![PHalf, BRows, PPhase = 1 # PPhase, Qkv = 1 # Qkv, Kh, Kd]>(part)
        .to_dm_view(
            &mut device.tdma,
            window
                .view_mut()
                .tile::<m![Tap], 1, m![BRows, 1 #{!} Tap, Kd]>(slot)
                .slice_tile::<m![PPhase], 1, m![Kh, PHalf, 1 #{!} 4, 1 # 2]>(phase),
        );
}

/// `phase`'s slices of `out` get `base`'s taps rotated its own way: slot `s` holds tap
/// `(s + 4 - phase) % 4`, as `super::qwen4_gdn`'s `phase_taps` does for one phase.
fn rotate_taps_phase(device: &mut Device, base: &PrepTaps, out: &mut PrepTaps, phase: usize) {
    for slot in 0..4 {
        let tap = (slot + 4 - phase) % 4;
        base.view()
            .slice_tile::<m![PPhase], 1, m![Kh, PHalf, 1 # 4, 1 # 2]>(phase)
            .tile::<m![Tap], 1, m![1 # Tap, Kd]>(tap)
            .to_dm_view(
                &mut device.tdma,
                out.view_mut()
                    .slice_tile::<m![PPhase], 1, m![Kh, PHalf, 1 #{!} 4, 1 # 2]>(phase)
                    .tile::<m![Tap], 1, m![1 #{!} Tap, Kd]>(slot),
            );
    }
}

/// [`super::qwen4_gdn::l2_normalized_into_b16`] over the whole [`PrepSl`] tensor: the same
/// operations in the same order, committing `[BRows, Kd]` BF16.
fn l2_normalized_into_b16_preps(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cl, PrepSl, m![BRows, Kd]>,
    scale: f32,
    out: &mut PrepOut16,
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
        .commit_view(out.view_mut());
}

/// One of q or k over [`PrepSl`]: the base taps broadcast and rotated, the windows loaded, then one
/// conv, silu and normalize for all 128 rows. `part` picks the q (0) or k (1) half of `ext`.
fn key_batch_path(
    device: &mut Device,
    ext: &furiosa_opt_std::runtime::HbmBuffer,
    taps: &KeyTaps,
    part: usize,
    scale: f32,
    out: &mut PrepOut16,
) {
    let base: PrepTaps = taps.to_dm(&mut device.tdma);
    let mut rot: PrepTaps = DmTensor::new();
    rotate_taps_phase(device, &base, &mut rot, 0);
    rotate_taps_phase(device, &base, &mut rot, 1);
    rotate_taps_phase(device, &base, &mut rot, 2);
    rotate_taps_phase(device, &base, &mut rot, 3);

    let mut win: PrepWin16 = DmTensor::new();
    for slot in 0..4 {
        for phase in 0..4 {
            let shift = (slot + 4 - phase) % 4;
            prep_key_window8(device, ext, (shift, phase, part), &mut win, slot);
        }
    }

    let tv: VrfTensor<f32, Chip, Cl, PrepSl, m![Tap, Kd]> = device
        .sub
        .begin(rot.view())
        .fetch::<m![Tap, Kd / 8], m![Kd % 8]>()
        .collect::<m![Tap, Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let c = key_conv_rows(device, &win, &tv);
    drop(tv);
    let a = key_silu_rows(device, &c);
    l2_normalized_into_b16_preps(device, &a, scale, out);
}

/// [`super::qwen4_gdn::store_prepared_b16`]'s q or k half: the [`PrepOut16`] rows in one transfer.
fn store_key16(device: &mut Device, rows: PrepOut16, out: &mut super::qwen4_gdn_mx::KeyChunk16) {
    // SAFETY: `PGroup4 = PHalf*2 + BRows/8` and `GRows = BRows%8*4 + PPhase` regroup in order, so
    // this view holds the bytes of `KeyChunk16`; the store skips the padded slice axis.
    let view: KeyOutView = unsafe { out.view_mut().reshape() };
    rows.view().to_hbm_view(&mut device.tdma, view);
}

/// [`super::qwen4_gdn::gdn_prep_body_b16`] with the q and k batches side by side. The gates and the
/// value path are the old ones, unchanged.
#[allow(clippy::too_many_arguments)]
fn gdn_prep_body_b16_s8(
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
    // The value taps, rotated per phase as `phase_taps` does (the value path is on `Sl`).
    let vbase: Dm<m![Tap, Vr]> = v_taps.to_dm(&mut device.tdma);
    let mut v0: Dm<m![Tap, Vr]> = DmTensor::new();
    let mut v1: Dm<m![Tap, Vr]> = DmTensor::new();
    let mut v2: Dm<m![Tap, Vr]> = DmTensor::new();
    let mut v3: Dm<m![Tap, Vr]> = DmTensor::new();
    rotate_value_taps(device, &vbase, &mut v0, 0);
    rotate_value_taps(device, &vbase, &mut v1, 1);
    rotate_value_taps(device, &vbase, &mut v2, 2);
    rotate_value_taps(device, &vbase, &mut v3, 3);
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

    let mut q_all: PrepOut16 = DmTensor::new();
    let mut k_all: PrepOut16 = DmTensor::new();
    key_batch_path(device, ext, q_taps, 0, 0.088_388_35, &mut q_all);
    key_batch_path(device, ext, k_taps, 1, 1.0, &mut k_all);

    // The value path, unchanged: two groups of 64 rows, the window rotated a phase at a time.
    let mut v_all: PrepDm<Sl, m![Vr]> = DmTensor::new();
    for group in 0..2 {
        let mut vw: ValueWindow = DmTensor::new();
        value_rows4(device, ext, group * 64, &mut vw);
        let mut ahead: ValueWindow = DmTensor::new();
        value_rows3(device, ext, group * 64 + 3, &mut ahead);
        value_phase(device, &v0, &vw, &mut v_all, 0, group);
        value_slot(device, &ahead, &mut vw, 0);
        value_phase(device, &v1, &vw, &mut v_all, 1, group);
        value_slot(device, &ahead, &mut vw, 1);
        value_phase(device, &v2, &vw, &mut v_all, 2, group);
        value_slot(device, &ahead, &mut vw, 2);
        value_phase(device, &v3, &vw, &mut v_all, 3, group);
    }

    store_key16(device, q_all, q_out);
    store_key16(device, k_all, k_out);
    // SAFETY: 2 halves of 16 batch rows of 4 phases are 4 groups of 32 rows in order.
    let v: Dm<m![PGroup4, GRows, Vr]> = unsafe { v_all.reshape() };
    v.view().to_hbm_view(&mut device.tdma, v_out.view_mut());
}

/// One phase's value convolution and activation into `v_all`, as `prep_phase`'s value part.
fn value_phase(
    device: &mut Device,
    taps: &Dm<m![Tap, Vr]>,
    window: &ValueWindow,
    out: &mut PrepDm<Sl, m![Vr]>,
    phase: usize,
    group: usize,
) {
    let vt: Vrf<m![Tap, Vr]> = device
        .sub
        .begin(taps.view())
        .fetch::<m![Tap], m![Vr]>()
        .collect::<m![Tap], m![Vr]>()
        .to_vrf();
    let vc = value_conv_wide(device, window, &vt);
    drop(vt);
    value_silu_into(device, &vc, out, (phase, group));
}

/// `phase`'s value taps: slot `s` holds tap `(s + 4 - phase) % 4`, on `Sl` (no phase in slices).
fn rotate_value_taps(
    device: &mut Device,
    base: &Dm<m![Tap, Vr]>,
    out: &mut Dm<m![Tap, Vr]>,
    phase: usize,
) {
    for slot in 0..4 {
        let tap = (slot + 4 - phase) % 4;
        base.view()
            .tile::<m![Tap], 1, m![1 # Tap, Vr]>(tap)
            .to_dm_view(
                &mut device.tdma,
                out.view_mut()
                    .tile::<m![Tap], 1, m![1 #{!} Tap, Vr]>(slot),
            );
    }
}

/// [`super::qwen4_gdn::gdn_prep_rows_b16`] with the q and k batches side by side.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_prep_rows_b16_s8(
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
    gdn_prep_body_b16_s8(
        device, ext, ab, q_taps, k_taps, v_taps, shift, sign, factor, q_out, k_out, v_out,
        gates_out,
    );
}

/// `gdn_prep_rows_b16_s8` against `gdn_prep_rows_b16` on random inputs of the normal size, both
/// kernels on the same inputs: values whose bits differ (of the byte count), non-finite values and
/// the largest magnitude of the old q, then microseconds a launch of each over `n` launches
/// submitted together. Every output buffer starts as `0xff` bytes, so a kernel that writes nothing
/// shows. As `bank8_check` is the form.
pub async fn prep8_check(
    device: &mut Device,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{pending, tensor};
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0xa447_7c15_9e37_79b9u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;

    async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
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
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();

    // The inputs: ext rows BF16 in about -4..4 (the highest row read is 127 + 3 plus the value
    // windows, so 160 rows cover both kernels), the gate inputs, the conv taps and the gate
    // constants in the real weights' forms and ranges.
    const EXT_ROWS: usize = 160;
    let ext_vals: Vec<bf16> = (0..EXT_ROWS * (QKV_ROW / 2))
        .map(|_| bf16::from_f32(8.0 * unit(next()) - 4.0))
        .collect();
    let ext = upload(device, bf16_bytes(&ext_vals)).await?;
    let ab_vals: Vec<bf16> = (0..16 * 2 * 128 * 8)
        .map(|_| bf16::from_f32(4.0 * unit(next()) - 2.0))
        .collect();
    let ab: GateInputChunk = tensor(&upload(device, bf16_bytes(&ab_vals)).await?)?;
    let mut key_taps = || -> Vec<f32> {
        (0..16 * 8 * 4 * 16).map(|_| 0.5 * unit(next()) - 0.25).collect()
    };
    let q_taps: KeyTaps = tensor(&upload(device, f32_bytes(&key_taps())).await?)?;
    let k_taps: KeyTaps = tensor(&upload(device, f32_bytes(&key_taps())).await?)?;
    let v_taps_vals: Vec<f32> = (0..16 * 2 * 16 * 4 * 8)
        .map(|_| 0.5 * unit(next()) - 0.25)
        .collect();
    let v_taps: ValueTaps = tensor(&upload(device, f32_bytes(&v_taps_vals)).await?)?;
    let (mut shift_v, mut sign_v, mut factor_v) =
        (vec![0f32; 256], vec![0f32; 256], vec![0f32; 256]);
    for head in 0..32 {
        shift_v[head * 8] = 2.0 * unit(next());
        sign_v[head * 8] = 1.0;
        sign_v[head * 8 + 1] = -1.0;
        factor_v[head * 8] = -(4.0 * unit(next())).exp();
        factor_v[head * 8 + 1] = -1.0;
    }
    let shift: GateConstants = tensor(&upload(device, f32_bytes(&shift_v)).await?)?;
    let sign: GateConstants = tensor(&upload(device, f32_bytes(&sign_v)).await?)?;
    let factor: GateConstants = tensor(&upload(device, f32_bytes(&factor_v)).await?)?;

    let mut report = Vec::new();
    // The old kernel on fresh `0xff` outputs is the reference.
    let (mut q, mut k, mut v, mut g) = alloc_filled(device).await?;
    launch(
        super::qwen4_gdn::gdn_prep_rows_b16,
        (
            &mut *device,
            &ext,
            &ab,
            &q_taps,
            &k_taps,
            &v_taps,
            &shift,
            &sign,
            &factor,
            &mut q,
            &mut k,
            &mut v,
            &mut g,
        ),
    )
    .await
    .map_err(other)?;
    let (q_ref, k_ref, v_ref, g_ref, q_ref_vals) = read_outputs(device, &q, &k, &v, &g).await?;
    // Twice: a launch that differs from its repeat is a race, not a formula.
    for _ in 0..2 {
        let (mut qn, mut kn, mut vn, mut gn) = alloc_filled(device).await?;
        launch(
            gdn_prep_rows_b16_s8,
            (
                &mut *device,
                &ext,
                &ab,
                &q_taps,
                &k_taps,
                &v_taps,
                &shift,
                &sign,
                &factor,
                &mut qn,
                &mut kn,
                &mut vn,
                &mut gn,
            ),
        )
        .await
        .map_err(other)?;
        let (q, k, v, g, _) = read_outputs(device, &qn, &kn, &vn, &gn).await?;
        report.push((format!("prep8 q bytes differ of {}", q_ref.len()), differ(&q_ref, &q) as f64));
        report.push((format!("prep8 k bytes differ of {}", k_ref.len()), differ(&k_ref, &k) as f64));
        report.push((format!("prep8 v bytes differ of {}", v_ref.len()), differ(&v_ref, &v) as f64));
        report.push((
            format!("prep8 gates bytes differ of {}", g_ref.len()),
            differ(&g_ref, &g) as f64,
        ));
    }
    report.push((
        "prep8 q non-finite".into(),
        q_ref_vals.iter().filter(|x| !x.to_f32().is_finite()).count() as f64,
    ));
    report.push((
        "prep8 q largest".into(),
        f64::from(q_ref_vals.iter().fold(0f32, |m, x| m.max(x.to_f32().abs()))),
    ));

    // n launches of each, awaited together.
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    let (mut q_t, mut k_t, mut v_t, mut g_t) = alloc_filled(device).await?;
    let t = Instant::now();
    for _ in 0..n {
        work.push(pending(
            launch(
                super::qwen4_gdn::gdn_prep_rows_b16,
                (
                    &mut *device,
                    &ext,
                    &ab,
                    &q_taps,
                    &k_taps,
                    &v_taps,
                    &shift,
                    &sign,
                    &factor,
                    &mut q_t,
                    &mut k_t,
                    &mut v_t,
                    &mut g_t,
                ),
            )
            .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));

    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    let t = Instant::now();
    for _ in 0..n {
        work.push(pending(
            launch(
                gdn_prep_rows_b16_s8,
                (
                    &mut *device,
                    &ext,
                    &ab,
                    &q_taps,
                    &k_taps,
                    &v_taps,
                    &shift,
                    &sign,
                    &factor,
                    &mut q_t,
                    &mut k_t,
                    &mut v_t,
                    &mut g_t,
                ),
            )
            .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}

fn bf16_bytes_static(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn f32_bytes_static(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

async fn upload_q(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let host = HostBuffer::from_vec(bytes);
    host.slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)
}

/// The four outputs, each a fresh buffer of `0xff` bytes, so a kernel that writes nothing shows.
async fn alloc_filled(
    device: &mut Device,
) -> io::Result<(
    super::qwen4_gdn_mx::KeyChunk16,
    super::qwen4_gdn_mx::KeyChunk16,
    PreparedValueChunk,
    PreparedGateChunk,
)> {
    use super::qwen4_arena::tensor;
    use super::qwen4_gdn_mx::KeyChunk16;
    let q: KeyChunk16 = tensor(&upload_q(device, vec![0xff; KeyChunk16::size()]).await?)?;
    let k: KeyChunk16 = tensor(&upload_q(device, vec![0xff; KeyChunk16::size()]).await?)?;
    let v: PreparedValueChunk = tensor(&upload_q(device, vec![0xff; PreparedValueChunk::size()]).await?)?;
    let g: PreparedGateChunk = tensor(&upload_q(device, vec![0xff; PreparedGateChunk::size()]).await?)?;
    Ok((q, k, v, g))
}

/// The four outputs as host bytes (q and k kept also as BF16 values, for the non-finite and largest
/// reports).
async fn read_outputs(
    device: &mut Device,
    q: &super::qwen4_gdn_mx::KeyChunk16,
    k: &super::qwen4_gdn_mx::KeyChunk16,
    v: &PreparedValueChunk,
    g: &PreparedGateChunk,
) -> io::Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<bf16>)> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let qb = q
        .to_host::<m![PGroup4, Vg, Kh, GRows, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let kb = k
        .to_host::<m![PGroup4, Vg, Kh, GRows, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let vb = v
        .to_host::<m![PGroup4, Kh, Vg, Vc, GRows, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let gb = g
        .to_host::<m![PGroup4, Kh, Vg, GRows, Gab]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    Ok((
        bf16_bytes_static(&qb),
        bf16_bytes_static(&kb),
        f32_bytes_static(&vb),
        f32_bytes_static(&gb),
        qb,
    ))
}