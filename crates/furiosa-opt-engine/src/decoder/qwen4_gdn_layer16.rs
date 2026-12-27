//! One launch per decode recurrence layer (innergate): the four launches of a decode step's
//! GDN layer -- [`super::qwen4_front16_lap::gdn_front_rows16_lap`],
//! [`super::qwen4_head16::wide16`], [`super::qwen4_gdn_tok::gdn_tokens16_r`] and
//! [`super::qwen4_back16::gdn_back_rows16_t`] -- with their bodies one after the other in a
//! single `#[device]` function. The chip stands idle 8 to 12 us before each launch, 30 layers a
//! step, and one kernel can never load what the next one needs; the join removes the three gaps
//! and lets later parts' loads issue while earlier parts run.
//!
//! The same passes in the same order, the results still going through HBM
//! between them exactly as today. `x`, `gates`, `z`, `ab`, the newest rows and `o` stay arguments
//! (`&mut`), written by one part and read by the next through HBM. The newest rows are one
//! argument, written as `WideRows` by part 2 and read as `StepRows` by part 3 through an unsafe
//! view alias: `WideRows` is `[2, 8, 8192]` bf16 and `StepRows` is `[16, 4, 16, 128]` bf16, both
//! 16 users of 8192 values in the same wire order (user-major, row-major features), so the alias
//! relabels the bytes without moving them. The same holds for `x` (`[16, 2048]` as
//! `[2, 8, 2048]` for the head) and `ab` (`[16, 256]` as `[16, 16, 2, 8]` for the gate inputs).
//! `h` is read by part 1 and written by part 4 as the one argument, as in the decode step today.
//!
//! The four bodies are the old kernels' own, moved verbatim into `pub(super) fn NAME_body` in
//! their modules, so every value is computed by the same operations in the same order.

use super::qwen4_arena::{pending, tensor, Pending};
use super::qwen4_bank::U16;
use super::qwen4_front16::{Chunk as Chunk16, Lines as Lines16, Rows, StreamRows};
use super::qwen4_gdn::{
    Chunk as Chunk128, GateConstants, GdnWeights, Kh, Kd, KeyTaps, OutputChunkT, QKV_ROW, Qkv,
    State, ValueTaps, Vc, Vg, Vr,
};
use super::qwen4_gdn_tok::{StepGates, StepRows};
use super::qwen4_gemv8::{WIDE8Codes, WIDE8Scales};
use super::qwen4_head16::{HeadRows, WideRows};
use super::qwen4_hc::{Gates, Rank};
use super::qwen4_project::{Dense, Experts, Half, Hidden, Row, Wide};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{launch, HbmBuffer};
use std::io;
use std::time::Instant;

/// The four launches of one decode recurrence layer in one launch: the
/// front's body, then `wide16`'s, then the recurrence's, then the back's, each verbatim, the
/// results through HBM between them as today.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_layer16(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wz, wab): (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    wide: (&WIDE8Codes, &WIDE8Scales),
    states: (
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
        (&mut State, &mut State, &mut State, &mut State),
    ),
    rows: (&StepRows, &StepRows, &StepRows),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    gate_constants: (&GateConstants, &GateConstants, &GateConstants),
    back: (&Row<Half>, &Dense<Half, Hidden>),
    h: &mut StreamRows,
    (x, gates, z, ab): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Half>,
        &mut Rows<Experts>,
    ),
    newest: &mut WideRows,
    o: &mut OutputChunkT,
) {
    // Part 1, the front: it reads the streams `h` and writes `x`, `gates`, `z` and `ab`.
    super::qwen4_front16_lap::gdn_front_rows16_lap_body(
        device,
        offsets,
        mixer,
        (wz, wab),
        &*h,
        (&mut *x, &mut *gates),
        (&mut *z, &mut *ab),
    );
    // Part 2, the q, k and v projection: `x` under the head's name, the newest rows as its output.
    // SAFETY: `Rows<Hidden>` is 16 rows of 2048 in order and `[2, 8, 2048]` the same bytes in
    // the same order (users in order), so the alias relabels without moving.
    let xhead: HeadRows = unsafe { x.view().alias() };
    super::qwen4_head16::wide16_body(device, wide.0, wide.1, &xhead, newest);
    // Part 3, the recurrence: the newest rows under the step buffer's name, `ab` under the gate
    // inputs' name.
    // SAFETY: as above: `WideRows` and `StepRows` are 16 users of 8192 values in the same wire
    // order (`Qkv x Kh x Kd` is 4 x 16 x 128 = 8192 per user).
    let newest_rows: StepRows = unsafe { newest.view().alias() };
    // SAFETY: `Rows<Experts>` is 16 rows of 256 in order and `[16, 16, 2, 8]` the same bytes.
    let ab_s: StepGates = unsafe { ab.view().alias() };
    super::qwen4_gdn_tok::gdn_tokens16_r_body(
        device,
        states,
        (rows.0, rows.1, rows.2, &newest_rows),
        &ab_s,
        taps,
        gate_constants,
        o,
    );
    // Part 4, the back: `o` (what part 3 wrote), `z` and `gates` (what part 1 wrote) and the
    // streams, into `h`.
    super::qwen4_back16::gdn_back_rows16_t_body(device, back.0, (o, z), back.1, gates, h);
}

// ---------------------------------------------------------------------------------------------
// [`gdn_layer16_check`], the host check (innergate).
// ---------------------------------------------------------------------------------------------

/// One unit in `[0, 1)`, as the other checks' generators do.
fn unit_of(r: u64) -> f32 {
    (r >> 40) as f32 / (1u64 << 24) as f32
}

fn rand_bf16(rand: &mut impl FnMut() -> u64, count: usize, scale: f32) -> Vec<bf16> {
    (0..count)
        .map(|_| bf16::from_f32(scale * (2.0 * unit_of(rand()) - 1.0)))
        .collect()
}

fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn differ_u16(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// `bytes` as one HBM buffer.
async fn upload_bytes(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let host = HostBuffer::from_vec(bytes);
    host.slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)
}

/// One path's (old or joined) buffers: the streams, the front's outputs, the four step buffers
/// and the states, each over its own HBM allocation, plus every tensor view the launches take.
struct LayerSet {
    h: HbmBuffer,
    x: HbmBuffer,
    gates: HbmBuffer,
    z: HbmBuffer,
    ab: HbmBuffer,
    o: HbmBuffer,
    steps: [HbmBuffer; 4],
    states: [HbmBuffer; 16],
    // The tensor views, made once so no launch pays an alias's address table.
    h_t: StreamRows,
    x_rows: Rows<Hidden>,
    x_head: HeadRows,
    gates_t: Rows<Gates>,
    z_t: Rows<Half>,
    ab_rows: Rows<Experts>,
    ab_s: StepGates,
    o_t: OutputChunkT,
    step_t: [StepRows; 4],
    wide_t: [WideRows; 4],
    state_t: [State; 16],
}

/// The initial bytes of every buffer of a path, for the restore after the warm-up launches.
struct LayerInit {
    h: Vec<u8>,
    fill: u8,
    steps: [Vec<u8>; 4],
    states: [Vec<u8>; 16],
}

/// One path's buffers: the streams random, the front's outputs and `o` filled with `fill` (so a
/// row a kernel does not write shows), the three history step buffers random and the newest zero,
/// the states random, as [`super::qwen4_gdn_tok::tokens16r_check`] builds them.
async fn upload_layer(
    device: &mut Device,
    rand: &mut impl FnMut() -> u64,
    fill: u8,
) -> io::Result<(LayerSet, LayerInit)> {
    let n_step = U16::SIZE * Qkv::SIZE * Kh::SIZE * Kd::SIZE;
    let n_state = Vg::SIZE * Kh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE;
    let h_bytes = bf16_bytes(&rand_bf16(rand, Lines16::SIZE * Hidden::SIZE, 1.0));
    let (h, x, gates, z, ab, o) = (
        upload_bytes(device, h_bytes.clone()).await?,
        upload_bytes(device, vec![fill; Rows::<Hidden>::size()]).await?,
        upload_bytes(device, vec![fill; Rows::<Gates>::size()]).await?,
        upload_bytes(device, vec![fill; Rows::<Half>::size()]).await?,
        upload_bytes(device, vec![fill; Rows::<Experts>::size()]).await?,
        upload_bytes(device, vec![fill; OutputChunkT::size()]).await?,
    );
    let mut steps: Vec<HbmBuffer> = Vec::new();
    let mut step_bytes: Vec<Vec<u8>> = Vec::new();
    for _ in 0..3 {
        let bytes = bf16_bytes(&rand_bf16(rand, n_step, 1.0));
        step_bytes.push(bytes.clone());
        steps.push(upload_bytes(device, bytes).await?);
    }
    step_bytes.push(vec![0u8; StepRows::size()]);
    steps.push(upload_bytes(device, vec![0u8; StepRows::size()]).await?);
    let steps: [HbmBuffer; 4] =
        steps.try_into().map_err(|_| io::Error::other("four step buffers"))?;
    let step_bytes: [Vec<u8>; 4] =
        step_bytes.try_into().map_err(|_| io::Error::other("four step buffers"))?;
    let mut state_bufs: Vec<HbmBuffer> = Vec::new();
    let mut state_bytes: Vec<Vec<u8>> = Vec::new();
    for _u in 0..16 {
        let vals: Vec<f32> = (0..n_state).map(|_| 0.2 * unit_of(rand()) - 0.1).collect();
        let bytes = f32_bytes(&vals);
        state_bytes.push(bytes.clone());
        state_bufs.push(upload_bytes(device, bytes).await?);
    }
    let state_bufs: [HbmBuffer; 16] =
        state_bufs.try_into().map_err(|_| io::Error::other("sixteen states"))?;
    let state_bytes: [Vec<u8>; 16] =
        state_bytes.try_into().map_err(|_| io::Error::other("sixteen states"))?;
    let mut step_t: Vec<StepRows> = Vec::new();
    let mut wide_t: Vec<WideRows> = Vec::new();
    for b in &steps {
        step_t.push(tensor(b)?);
        wide_t.push(tensor(b)?);
    }
    let mut state_t: Vec<State> = Vec::new();
    for b in &state_bufs {
        state_t.push(tensor(b)?);
    }
    let set = LayerSet {
        h_t: tensor(&h)?,
        x_rows: tensor(&x)?,
        x_head: tensor(&x)?,
        gates_t: tensor(&gates)?,
        z_t: tensor(&z)?,
        ab_rows: tensor(&ab)?,
        ab_s: tensor(&ab)?,
        o_t: tensor(&o)?,
        step_t: step_t
            .try_into()
            .map_err(|_| io::Error::other("four step tensors"))?,
        wide_t: wide_t
            .try_into()
            .map_err(|_| io::Error::other("four wide tensors"))?,
        state_t: state_t
            .try_into()
            .map_err(|_| io::Error::other("sixteen state tensors"))?,
        h,
        x,
        gates,
        z,
        ab,
        o,
        steps,
        states: state_bufs,
    };
    let init = LayerInit {
        h: h_bytes,
        fill,
        steps: step_bytes,
        states: state_bytes,
    };
    Ok((set, init))
}

/// Every buffer of a path put back to its initial bytes.
async fn restore(device: &mut Device, set: &LayerSet, init: &LayerInit) -> io::Result<()> {
    async fn put_back(
        device: &mut Device,
        buf: &HbmBuffer,
        bytes: &[u8],
    ) -> io::Result<()> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let mut tb = buf.alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(bytes, tgt)])
            .await
            .map_err(other)?;
        Ok(())
    }
    put_back(device, &set.h, &init.h).await?;
    put_back(device, &set.x, &vec![init.fill; Rows::<Hidden>::size()]).await?;
    put_back(device, &set.gates, &vec![init.fill; Rows::<Gates>::size()]).await?;
    put_back(device, &set.z, &vec![init.fill; Rows::<Half>::size()]).await?;
    put_back(device, &set.ab, &vec![init.fill; Rows::<Experts>::size()]).await?;
    put_back(device, &set.o, &vec![init.fill; OutputChunkT::size()]).await?;
    for j in 0..4 {
        put_back(device, &set.steps[j], &init.steps[j]).await?;
    }
    for u in 0..16 {
        put_back(device, &set.states[u], &init.states[u]).await?;
    }
    Ok(())
}

/// The sixteen states as the recurrence's nested argument, four users a group.
fn states_group<'a>(
    states: &'a mut [State; 16],
) -> (
    (&'a mut State, &'a mut State, &'a mut State, &'a mut State),
    (&'a mut State, &'a mut State, &'a mut State, &'a mut State),
    (&'a mut State, &'a mut State, &'a mut State, &'a mut State),
    (&'a mut State, &'a mut State, &'a mut State, &'a mut State),
) {
    let [s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15] =
        states.each_mut();
    (
        (s0, s1, s2, s3),
        (s4, s5, s6, s7),
        (s8, s9, s10, s11),
        (s12, s13, s14, s15),
    )
}

/// The old path's four launches of one step, submitted into `work` back to back, as
/// [`super::qwen4_prefill::gdn_half_body`] queues them: the front, `wide16`, the recurrence and
/// the back, `rot` the oldest-first index into the four step buffers.
#[allow(clippy::too_many_arguments)]
fn old_step_launches(
    device: &mut Device,
    set: &mut LayerSet,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    wz_wab: (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    wide: (&WIDE8Codes, &WIDE8Scales),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    constants: (&GateConstants, &GateConstants, &GateConstants),
    back: (&Row<Half>, &Dense<Half, Hidden>),
    rot: usize,
    work: &mut Vec<Pending>,
) {
    let newest = (rot + 3) % 4;
    work.push(pending(
        launch(
            super::qwen4_front16_lap::gdn_front_rows16_lap,
            (
                &mut *device,
                offsets,
                mixer,
                wz_wab,
                &set.h_t,
                (&mut set.x_rows, &mut set.gates_t),
                (&mut set.z_t, &mut set.ab_rows),
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_head16::wide16,
            (
                &mut *device,
                wide.0,
                wide.1,
                &set.x_head,
                &mut set.wide_t[newest],
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_gdn_tok::gdn_tokens16_r,
            (
                &mut *device,
                states_group(&mut set.state_t),
                (
                    &set.step_t[rot],
                    &set.step_t[(rot + 1) % 4],
                    &set.step_t[(rot + 2) % 4],
                    &set.step_t[newest],
                ),
                &set.ab_s,
                taps,
                constants,
                &mut set.o_t,
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_back16::gdn_back_rows16_t,
            (
                &mut *device,
                back.0,
                (&set.o_t, &set.z_t),
                back.1,
                &set.gates_t,
                &mut set.h_t,
            ),
        )
        .submit(),
    ));
}

/// The joined path's one launch of one step, submitted into `work`.
#[allow(clippy::too_many_arguments)]
fn joined_launch(
    device: &mut Device,
    set: &mut LayerSet,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    wz_wab: (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    wide: (&WIDE8Codes, &WIDE8Scales),
    taps: (&KeyTaps, &KeyTaps, &ValueTaps),
    constants: (&GateConstants, &GateConstants, &GateConstants),
    back: (&Row<Half>, &Dense<Half, Hidden>),
    rot: usize,
    work: &mut Vec<Pending>,
) {
    let newest = (rot + 3) % 4;
    work.push(pending(
        launch(
            gdn_layer16,
            (
                &mut *device,
                offsets,
                mixer,
                wz_wab,
                wide,
                states_group(&mut set.state_t),
                (
                    &set.step_t[rot],
                    &set.step_t[(rot + 1) % 4],
                    &set.step_t[(rot + 2) % 4],
                ),
                taps,
                constants,
                back,
                &mut set.h_t,
                (
                    &mut set.x_rows,
                    &mut set.gates_t,
                    &mut set.z_t,
                    &mut set.ab_rows,
                ),
                &mut set.wide_t[newest],
                &mut set.o_t,
            ),
        )
        .submit(),
    ));
}

/// [`gdn_layer16`] against the four launches it joins, on two full sets of buffers with the
/// same contents and outputs prefilled with different bytes, six tokens in a row with new random
/// streams and the step buffers rotating as in [`super::qwen4_gdn_tok::tokens16r_check`], every
/// image launched once before anything counts and every buffer put back after it, then a control
/// that exchanges one user's rows of the step before with another's, then `n` rounds of the four launches
/// queued back to back against `n` joined launches, twice alternating.
pub async fn gdn_layer16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x5d21_9f0a_c3e7_1b45u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let bits = |v: &[bf16]| -> Vec<u16> { v.iter().map(|x| x.to_bits()).collect() };

    // The weights, random in the ranges of the existing checks.
    let offsets: Rows<Wide> = HostTensor::<bf16, m![Chunk16, Wide]>::from_vec(rand_bf16(
        &mut next,
        Chunk16::SIZE * Wide::SIZE,
        0.1,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let down: Dense<Wide, Rank> = HostTensor::<bf16, m![Rank, Wide]>::from_vec(rand_bf16(
        &mut next,
        Rank::SIZE * Wide::SIZE,
        0.03,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let up_w: Dense<Rank, Wide> = HostTensor::<bf16, m![Wide, Rank]>::from_vec(rand_bf16(
        &mut next,
        Wide::SIZE * Rank::SIZE,
        0.1,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let inject: Dense<Wide, Gates> = HostTensor::<bf16, m![Gates, Wide]>::from_vec(rand_bf16(
        &mut next,
        Gates::SIZE * Wide::SIZE,
        0.03,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let wz: Dense<Hidden, Half> = HostTensor::<bf16, m![Half, Hidden]>::from_vec(rand_bf16(
        &mut next,
        Half::SIZE * Hidden::SIZE,
        0.05,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let wab: Dense<Hidden, Experts> = HostTensor::<bf16, m![Experts, Hidden]>::from_vec(
        rand_bf16(&mut next, Experts::SIZE * Hidden::SIZE, 0.05),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    // The q projection's block-FP8 pair for `wide16`: codes without E4M3's two NaN patterns and
    // small positive scales, as [`super::qwen4_head16::check`] builds them.
    let mut codes = vec![0u8; WIDE8Codes::size()];
    for eight in codes.chunks_exact_mut(8) {
        let mut v = next().to_le_bytes();
        for b in &mut v {
            if *b & 0x7f == 0x7f {
                *b ^= 1;
            }
        }
        eight.copy_from_slice(&v);
    }
    let codes: WIDE8Codes = tensor(&upload_bytes(device, codes).await?)?;
    let scales: WIDE8Scales = tensor(&upload_bytes(
        device,
        f32_bytes(
            &(0..WIDE8Scales::size() / 4)
                .map(|_| (next() % 1000 + 1) as f32 * 1e-6)
                .collect::<Vec<f32>>(),
        ),
    )
    .await?)?;
    // The recurrence's taps and gate constants, as [`super::qwen4_gdn_tok::tokens16r_check`]
    // builds them.
    let n_key_taps = Kh::SIZE * (Kd::SIZE / 16) * 4 * 16;
    let n_val_taps = Kh::SIZE * Vg::SIZE * Vc::SIZE * 4 * Vr::SIZE;
    let q_taps: Vec<f32> = (0..n_key_taps).map(|_| 0.5 * unit_of(next()) - 0.25).collect();
    let k_taps: Vec<f32> = (0..n_key_taps).map(|_| 0.5 * unit_of(next()) - 0.25).collect();
    let v_taps: Vec<f32> = (0..n_val_taps).map(|_| 0.5 * unit_of(next()) - 0.25).collect();
    let (mut shift_v, mut sign_v, mut factor_v) =
        (vec![0f32; 256], vec![0f32; 256], vec![0f32; 256]);
    for head in 0..32 {
        shift_v[head * 8] = 2.0 * unit_of(next());
        sign_v[head * 8] = 1.0;
        sign_v[head * 8 + 1] = -1.0;
        factor_v[head * 8] = -(4.0 * unit_of(next())).exp();
        factor_v[head * 8 + 1] = -1.0;
    }
    let weights = GdnWeights::new(device, q_taps, k_taps, v_taps, shift_v, sign_v, factor_v).await?;
    // The back's weights.
    let back_w: Row<Half> =
        HostTensor::<bf16, m![Half]>::from_vec(rand_bf16(&mut next, Half::SIZE, 0.05))
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
    let back_out: Dense<Half, Hidden> = HostTensor::<bf16, m![Hidden, Half]>::from_vec(
        rand_bf16(&mut next, Hidden::SIZE * Half::SIZE, 0.03),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;

    let taps = (&weights.q_taps, &weights.k_taps, &weights.v_taps);
    let constants = (&weights.shift, &weights.sign, &weights.factor);
    let mixer = (&down, &up_w, &inject);
    let wz_wab = (&wz, &wab);
    let wide = (&codes, &scales);
    let back = (&back_w, &back_out);

    // The two sets of buffers, from the same content; the outputs start filled with different
    // bytes on the two sides.
    let (mut old_set, old_init) = upload_layer(device, &mut next, 0x7f).await?;
    let (mut new_set, mut new_init) = upload_layer(device, &mut next, 0xff).await?;
    // The second set drew other random values: the first one's contents instead.
    new_init.h = old_init.h.clone();
    new_init.steps = old_init.steps.clone();
    new_init.states = old_init.states.clone();

    let mut report: Vec<(String, f64)> = Vec::new();

    // One launch of every image before anything counts, then every buffer put back.
    {
        let mut work: Vec<Pending> = Vec::new();
        old_step_launches(
            device,
            &mut old_set,
            &offsets,
            mixer,
            wz_wab,
            wide,
            taps,
            constants,
            back,
            0,
            &mut work,
        );
        joined_launch(
            device,
            &mut new_set,
            &offsets,
            mixer,
            wz_wab,
            wide,
            taps,
            constants,
            back,
            0,
            &mut work,
        );
        for w in work {
            w.await?;
        }
    }
    restore(device, &old_set, &old_init).await?;
    restore(device, &new_set, &new_init).await?;

    // Six tokens in a row, new random streams each, the step buffers rotating.
    let mut rot = 0usize;
    let mut h_last: Vec<u8> = Vec::new();
    let in_rows = |i: usize| (i / Vr::SIZE) % Chunk128::SIZE < 16;
    for t in 0..6 {
        let h_bytes = bf16_bytes(&rand_bf16(&mut next, Lines16::SIZE * Hidden::SIZE, 1.0));
        h_last = h_bytes.clone();
        {
            let mut tb = old_set.h.alias(..).map_err(other)?;
            let tgt = tb.slice_mut(0, ..).map_err(other)?;
            device
                .pdma
                .to_hbm(vec![(h_bytes.as_slice(), tgt)])
                .await
                .map_err(other)?;
        }
        {
            let mut tb = new_set.h.alias(..).map_err(other)?;
            let tgt = tb.slice_mut(0, ..).map_err(other)?;
            device
                .pdma
                .to_hbm(vec![(h_bytes.as_slice(), tgt)])
                .await
                .map_err(other)?;
        }
        let mut work: Vec<Pending> = Vec::new();
        old_step_launches(
            device,
            &mut old_set,
            &offsets,
            mixer,
            wz_wab,
            wide,
            taps,
            constants,
            back,
            rot,
            &mut work,
        );
        joined_launch(
            device,
            &mut new_set,
            &offsets,
            mixer,
            wz_wab,
            wide,
            taps,
            constants,
            back,
            rot,
            &mut work,
        );
        for w in work {
            w.await?;
        }
        // The written values of both sides, in bits.
        let newest = (rot + 3) % 4;
        let pairs: [(&str, Vec<bf16>, Vec<bf16>); 5] = [
            (
                "h",
                old_set
                    .h_t
                    .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
                new_set
                    .h_t
                    .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            ),
            (
                "x",
                old_set
                    .x_rows
                    .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
                new_set
                    .x_rows
                    .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            ),
            (
                "gates",
                old_set
                    .gates_t
                    .to_host::<m![Chunk16, Gates]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
                new_set
                    .gates_t
                    .to_host::<m![Chunk16, Gates]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            ),
            (
                "z",
                old_set
                    .z_t
                    .to_host::<m![Chunk16, Half]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
                new_set
                    .z_t
                    .to_host::<m![Chunk16, Half]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            ),
            (
                "ab",
                old_set
                    .ab_rows
                    .to_host::<m![Chunk16, Experts]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
                new_set
                    .ab_rows
                    .to_host::<m![Chunk16, Experts]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            ),
        ];
        for (name, a, b) in pairs {
            let n = a.len();
            report.push((
                format!("layer16 token {t} {name} differ of {n}"),
                differ_u16(&bits(&a), &bits(&b)) as f64,
            ));
        }
        // `o`, its first 16 rows only: the `Chunk` axis is the row, `Vr` the fastest.
        let o_a = old_set
            .o_t
            .to_host::<m![Kh, Vg, Vc, Chunk128, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let o_b = new_set
            .o_t
            .to_host::<m![Kh, Vg, Vc, Chunk128, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let o_a_bits: Vec<u16> = o_a
            .iter()
            .enumerate()
            .filter(|(i, _)| in_rows(*i))
            .map(|(_, x)| x.to_bits())
            .collect();
        let o_b_bits: Vec<u16> = o_b
            .iter()
            .enumerate()
            .filter(|(i, _)| in_rows(*i))
            .map(|(_, x)| x.to_bits())
            .collect();
        report.push((
            format!("layer16 token {t} o differ of {}", o_a_bits.len()),
            differ_u16(&o_a_bits, &o_b_bits) as f64,
        ));
        // The newest rows, what `wide16` wrote and the recurrence read.
        let n_a = old_set
            .step_t[newest]
            .to_host::<m![U16, Qkv, Kh, Kd]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let n_b = new_set
            .step_t[newest]
            .to_host::<m![U16, Qkv, Kh, Kd]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        report.push((
            format!("layer16 token {t} newest differ of {}", n_a.len()),
            differ_u16(&bits(&n_a), &bits(&n_b)) as f64,
        ));
        if t < 5 {
            rot = (rot + 1) % 4;
        }
    }

    // After the six: every user's state in bits, and the joined side counted for non-finite
    // values.
    let mut state_differ = 0usize;
    let mut state_total = 0usize;
    let mut nonfinite = 0usize;
    let mut checked = 0usize;
    for u in 0..16 {
        let st_a = old_set
            .state_t[u]
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let st_b = new_set
            .state_t[u]
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        state_total += st_a.len();
        state_differ += st_a
            .iter()
            .map(|x| x.to_bits())
            .zip(st_b.iter().map(|x| x.to_bits()))
            .filter(|(a, b)| a != b)
            .count();
        nonfinite += st_b.iter().filter(|x| !x.is_finite()).count();
        checked += st_b.len();
    }
    report.push((
        format!("layer16 states differ of {state_total}"),
        state_differ as f64,
    ));
    // The last token's values of the joined side, for the non-finite count.
    let newest = (rot + 3) % 4;
    let ends: [Vec<bf16>; 6] = [
        new_set
            .h_t
            .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
        new_set
            .x_rows
            .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
        new_set
            .gates_t
            .to_host::<m![Chunk16, Gates]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
        new_set
            .z_t
            .to_host::<m![Chunk16, Half]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
        new_set
            .ab_rows
            .to_host::<m![Chunk16, Experts]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
        new_set
            .step_t[newest]
            .to_host::<m![U16, Qkv, Kh, Kd]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec(),
    ];
    for v in &ends {
        checked += v.len();
        nonfinite += v.iter().filter(|x| !x.to_f32().is_finite()).count();
    }
    let o_b = new_set
        .o_t
        .to_host::<m![Kh, Vg, Vc, Chunk128, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    for (i, x) in o_b.iter().enumerate() {
        if in_rows(i) {
            checked += 1;
            if !x.to_f32().is_finite() {
                nonfinite += 1;
            }
        }
    }
    report.push((
        format!("layer16 of {checked} values non-finite"),
        nonfinite as f64,
    ));

    // The control, which must be large: users 0 and 1 exchanged in the step before's buffer change
    // the streams, on the states put back to a known snapshot.
    let mut snap_b: Vec<Vec<u8>> = Vec::new();
    for u in 0..16 {
        let st = new_set
            .state_t[u]
            .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        snap_b.push(f32_bytes(&st));
    }
    // The launch without the exchange.
    {
        let mut tb = new_set.h.alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(h_last.as_slice(), tgt)])
            .await
            .map_err(other)?;
    }
    let mut work: Vec<Pending> = Vec::new();
    joined_launch(
        device,
        &mut new_set,
        &offsets,
        mixer,
        wz_wab,
        wide,
        taps,
        constants,
        back,
        rot,
        &mut work,
    );
    for w in work {
        w.await?;
    }
    let h_plain = new_set
        .h_t
        .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    for (u, bytes) in snap_b.iter().enumerate() {
        let mut tb = new_set.states[u].alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(bytes.as_slice(), tgt)])
            .await
            .map_err(other)?;
    }
    // The step before's buffer with users 0 and 1 exchanged (the newest is written by the launch).
    let mut host = vec![0u8; StepRows::size()];
    {
        let slice = new_set.steps[(rot + 2) % 4].slice(0, ..).map_err(other)?;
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
        let mut tb = new_set.steps[(rot + 2) % 4].alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(host.as_slice(), tgt)])
            .await
            .map_err(other)?;
    }
    // The launch with the exchange, on the states put back.
    {
        let mut tb = new_set.h.alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(h_last.as_slice(), tgt)])
            .await
            .map_err(other)?;
    }
    let mut work: Vec<Pending> = Vec::new();
    joined_launch(
        device,
        &mut new_set,
        &offsets,
        mixer,
        wz_wab,
        wide,
        taps,
        constants,
        back,
        rot,
        &mut work,
    );
    for w in work {
        w.await?;
    }
    let h_swap = new_set
        .h_t
        .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    report.push((
        format!("layer16 control, h unlike of {}", h_plain.len()),
        differ_u16(&bits(&h_plain), &bits(&h_swap)) as f64,
    ));

    // The timing: n rounds of the four launches queued back to back against n joined launches,
    // the two alternating twice.
    for _ in 0..2 {
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            old_step_launches(
                device,
                &mut old_set,
                &offsets,
                mixer,
                wz_wab,
                wide,
                taps,
                constants,
                back,
                rot,
                &mut work,
            );
        }
        for w in work {
            w.await?;
        }
        report.push((
            "layer16 old us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            joined_launch(
                device,
                &mut new_set,
                &offsets,
                mixer,
                wz_wab,
                wide,
                taps,
                constants,
                back,
                rot,
                &mut work,
            );
        }
        for w in work {
            w.await?;
        }
        report.push((
            "layer16 new us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
    }
    Ok(report)
}