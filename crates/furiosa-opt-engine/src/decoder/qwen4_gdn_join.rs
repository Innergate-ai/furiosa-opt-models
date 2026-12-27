//! The recurrent layers' prefill: the coefficients, the recurrence and the copy of the last three rows into the conv ring
//! in one launch instead of three (innergate, 2026-12-25; the chip idles 9-13 us between launches).
//!
//! The chunk's other two launches, the copy of the ring's rows into `ext` and the preparation that reads them, cannot be
//! joined: the copies through mutable views of the `ext` buffer argument lose all but one store (eight of nine were
//! dropped by the compiler, and the ninth was not ordered before the preparation's loads); through tensor arguments of
//! their own nothing orders them either. Nor can all five: the last copy writes ring slots the first one reads.

use super::qwen4_arena::{pending, tensor, Pending};
use super::qwen4_gdn::{
    copy_rows3, Chunk, GateConstants, GateInputChunk, Kh, Kd, Vr, Vg, Vc, KeyRow, OutputChunkT,
    PreparedGateChunk, PreparedValueChunk, QKV_ROW, State, ValueRow, output_chunk_group,
};
use super::qwen4_gdn_block::{block_masks, BlockCoefs, BlockMasks};
use super::qwen4_gdn_mx::{
    gdn_block_coefs_b16, gdn_recur_blocks_mx, KeyChunk16, Sl, Tf, Block_mx,
    gdn_block_coefs_b16_body, gdn_block_coefs_b16_with, load_masks, run_block_mx, run_block_mx_with,
};
use super::qwen4_prep8::{
    block_values, load_gates, gdn_prep_rows_b16_s9, load_keys, prep_gates, prep_keys, PrepValues, rotated_key_taps, rotated_value_taps, RotKeyTaps, RotValueTaps,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{launch, HbmBuffer};
use std::io;
use std::time::Instant;

/// `QWEN4_GDN_JOIN=0`: three launches. Read once.
pub(crate) fn join_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_GDN_JOIN").map_or(true, |v| v != "0"))
}

/// [`super::qwen4_gdn_mx::gdn_block_coefs_b16`], [`super::qwen4_gdn_mx::gdn_recur_blocks_mx`] and
/// [`super::qwen4_gdn::copy_rows3`]'s last copy in one launch. `coefs` is one `&mut BlockCoefs`:
/// the coefficients part writes it and the recurrence reads it, the same argument, so the compiler
/// orders the reads after the writes. The last copy reads `ext` rows (separate tensor arguments;
/// this launch never writes `ext`) into the ring slots.
///
/// The recurrence's `#[unroll]` loop is copied from `gdn_recur_blocks_mx`, not shared: `#[unroll]`
/// only works inside a `#[device]` function.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_recur_joined(
    device: &mut Device,
    state: &mut State,
    query: &KeyChunk16,
    key: &KeyChunk16,
    value: &PreparedValueChunk,
    gates: &PreparedGateChunk,
    masks: &BlockMasks,
    coefs: &mut BlockCoefs,
    out: &mut OutputChunkT,
    rq: (&KeyRow, &KeyRow, &KeyRow),
    rk: (&KeyRow, &KeyRow, &KeyRow),
    rv: (&ValueRow, &ValueRow, &ValueRow),
    dq: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dk: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dv: (&mut ValueRow, &mut ValueRow, &mut ValueRow),
) {
    // What the first block needs besides the coefficients loads while they are computed.
    let mut s: Tf<Sl, m![Kd, Vr]> = DmTensor::new();
    let mut cur = Block_mx::new();
    gdn_block_coefs_b16_body(device, query, key, gates, masks, coefs, |device, stage| match stage {
        0 => state.view().to_dm_view(&mut device.tdma, s.view_mut()),
        1 => cur.load_rows(device, (query, key, value), 0, 3),
        2 => cur.load_rows(device, (query, key, value), 0, 1),
        _ => cur.load_rows(device, (query, key, value), 0, 0),
    });
    let inputs = (query, key, value, &*coefs);
    cur.load(device, inputs, 0, 2);
    #[unroll]
    for block in 0..3 {
        let mut next = Block_mx::new();
        let (after, outs) =
            run_block_mx(device, s, &cur, |device, piece| next.load(device, inputs, block + 1, piece));
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, block));
        cur = next;
    }
    let (after, outs) = run_block_mx(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
    rq.0.view().to_hbm_view(&mut device.tdma, dq.0.view_mut());
    rk.0.view().to_hbm_view(&mut device.tdma, dk.0.view_mut());
    rv.0.view().to_hbm_view(&mut device.tdma, dv.0.view_mut());
    rq.1.view().to_hbm_view(&mut device.tdma, dq.1.view_mut());
    rk.1.view().to_hbm_view(&mut device.tdma, dk.1.view_mut());
    rv.1.view().to_hbm_view(&mut device.tdma, dv.1.view_mut());
    rq.2.view().to_hbm_view(&mut device.tdma, dq.2.view_mut());
    rk.2.view().to_hbm_view(&mut device.tdma, dk.2.view_mut());
    rv.2.view().to_hbm_view(&mut device.tdma, dv.2.view_mut());
}

/// `QWEN4_CHUNK_JOIN=0`: the preparation in a launch of its own. Read once.
pub(crate) fn chunk_join() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_CHUNK_JOIN").map_or(true, |v| v != "0"))
}

/// [`super::qwen4_prep8::gdn_prep_rows_b16_s9`] and [`gdn_recur_joined`] in one launch: a chunk's
/// preparation, coefficients, recurrence and last copy, the same passes. What the preparation
/// writes (`query`, `key`, `gates`) are the arguments the rest reads, so the compiler orders the
/// reads after the writes. The values, which the coefficients do not need, are prepared under the
/// coefficients' passes and stay in the slices, where the recurrence reads them. `ext` is only read here: the last copy writes the
/// ring or the NEXT chunk's rows, never this chunk's.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunk_joined(
    device: &mut Device,
    ext: &HbmBuffer,
    ab: &GateInputChunk,
    rtaps: (&RotKeyTaps, &RotKeyTaps, &RotValueTaps),
    constants: (&GateConstants, &GateConstants, &GateConstants),
    state: &mut State,
    query: &mut KeyChunk16,
    key: &mut KeyChunk16,
    gates: &mut PreparedGateChunk,
    masks: &BlockMasks,
    coefs: &mut BlockCoefs,
    out: &mut OutputChunkT,
    rq: (&KeyRow, &KeyRow, &KeyRow),
    rk: (&KeyRow, &KeyRow, &KeyRow),
    rv: (&ValueRow, &ValueRow, &ValueRow),
    dq: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dk: (&mut KeyRow, &mut KeyRow, &mut KeyRow),
    dv: (&mut ValueRow, &mut ValueRow, &mut ValueRow),
) {
    // Every load is asked for ahead of the passes that hide it.
    let gate_inputs = load_gates(device, ab, constants);
    let queries = load_keys(device, ext, rtaps.0, 0);
    prep_gates(device, gate_inputs, gates);
    let keys = load_keys(device, ext, rtaps.1, 1);
    prep_keys(device, queries, 0.088_388_35, query);
    let loaded = load_masks(device, masks);
    let mut values = PrepValues::new();
    values.taps(device, rtaps.2);
    prep_keys(device, keys, 1.0, key);
    values.load(device, ext, 0);
    values.phases(device, 0);
    values.load(device, ext, 1);
    values.phases(device, 1);
    let mut s: Tf<Sl, m![Kd, Vr]> = DmTensor::new();
    let mut cur = Block_mx::new();
    gdn_block_coefs_b16_with(device, &*query, &*key, &*gates, |_| loaded, coefs, |device, stage| match stage {
        0 => state.view().to_dm_view(&mut device.tdma, s.view_mut()),
        1 => cur.load_qk(device, (&*query, &*key), 0, 1),
        2 => cur.load_qk(device, (&*query, &*key), 0, 0),
        _ => {}
    });
    let values = values.finish();
    let rows = (&*query, &*key, &*coefs);
    cur.load_kept(device, rows, 0, 2);
    #[unroll]
    for block in 0..3 {
        let mut next = Block_mx::new();
        let (after, outs) = run_block_mx_with(
            device,
            s,
            &cur,
            |device| block_values(device, &values, block),
            |device, piece| next.load_kept(device, rows, block + 1, piece),
        );
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, block));
        cur = next;
    }
    let (after, outs) = run_block_mx_with(
        device,
        s,
        &cur,
        |device| block_values(device, &values, 3),
        |device, piece| match piece {
            0 => {
                rq.0.view().to_hbm_view(&mut device.tdma, dq.0.view_mut());
                rk.0.view().to_hbm_view(&mut device.tdma, dk.0.view_mut());
                rv.0.view().to_hbm_view(&mut device.tdma, dv.0.view_mut());
            }
            1 => {
                rq.1.view().to_hbm_view(&mut device.tdma, dq.1.view_mut());
                rk.1.view().to_hbm_view(&mut device.tdma, dk.1.view_mut());
                rv.1.view().to_hbm_view(&mut device.tdma, dv.1.view_mut());
            }
            2 => {
                rq.2.view().to_hbm_view(&mut device.tdma, dq.2.view_mut());
                rk.2.view().to_hbm_view(&mut device.tdma, dk.2.view_mut());
                rv.2.view().to_hbm_view(&mut device.tdma, dv.2.view_mut());
            }
            _ => {}
        },
    );
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// One path's (old or new) buffers for [`join_check`]: the projected rows, the conv ring, the
/// state, the preparation's outputs and the chunk's output.
struct JoinSet {
    ext: HbmBuffer,
    q: [KeyRow; 4],
    k: [KeyRow; 4],
    v: [ValueRow; 4],
    state: State,
    q16: KeyChunk16,
    k16: KeyChunk16,
    val: PreparedValueChunk,
    gates: PreparedGateChunk,
    coefs: BlockCoefs,
    out: OutputChunkT,
}

/// A path's buffers: `ext`, the conv ring and the state from the given values; the preparation's
/// outputs and the chunk's output start as `0xff` bytes, so a kernel that writes nothing shows.
async fn alloc_join_set(
    device: &mut Device,
    ext_vals: &[bf16],
    ring_q: &[bf16],
    ring_k: &[bf16],
    ring_v: &[bf16],
    state_vals: &[f32],
) -> io::Result<JoinSet> {
    async fn up(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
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
    let ext = up(device, bf16_bytes(ext_vals)).await?;
    let mut q: Vec<KeyRow> = Vec::new();
    for i in 0..4 {
        let slot: KeyRow = tensor(&up(device, bf16_bytes(&ring_q[i * 2048..(i + 1) * 2048])).await?)?;
        q.push(slot);
    }
    let mut k: Vec<KeyRow> = Vec::new();
    for i in 0..4 {
        let slot: KeyRow = tensor(&up(device, bf16_bytes(&ring_k[i * 2048..(i + 1) * 2048])).await?)?;
        k.push(slot);
    }
    let mut v: Vec<ValueRow> = Vec::new();
    for i in 0..4 {
        let slot: ValueRow = tensor(&up(device, bf16_bytes(&ring_v[i * 4096..(i + 1) * 4096])).await?)?;
        v.push(slot);
    }
    let state: State = tensor(&up(device, f32_bytes(state_vals)).await?)?;
    let q16: KeyChunk16 = tensor(&up(device, vec![0xff; KeyChunk16::size()]).await?)?;
    let k16: KeyChunk16 = tensor(&up(device, vec![0xff; KeyChunk16::size()]).await?)?;
    let val: PreparedValueChunk =
        tensor(&up(device, vec![0xff; PreparedValueChunk::size()]).await?)?;
    let gates: PreparedGateChunk =
        tensor(&up(device, vec![0xff; PreparedGateChunk::size()]).await?)?;
    let coefs: BlockCoefs = tensor(&up(device, vec![0xff; BlockCoefs::size()]).await?)?;
    let out: OutputChunkT = tensor(&up(device, vec![0xff; OutputChunkT::size()]).await?)?;
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "the conv ring did not fill four slots");
    let q: [KeyRow; 4] = q.try_into().map_err(|_| bad())?;
    let k: [KeyRow; 4] = k.try_into().map_err(|_| bad())?;
    let v: [ValueRow; 4] = v.try_into().map_err(|_| bad())?;
    Ok(JoinSet {
        ext,
        q,
        k,
        v,
        state,
        q16,
        k16,
        val,
        gates,
        coefs,
        out,
    })
}

/// The read-only inputs every launch takes: the gate inputs, the rotated conv taps, the gate
/// constants and the masks.
struct JoinShared<'a> {
    ab: &'a GateInputChunk,
    q_rtaps: &'a RotKeyTaps,
    k_rtaps: &'a RotKeyTaps,
    v_rtaps: &'a RotValueTaps,
    shift: &'a GateConstants,
    sign: &'a GateConstants,
    factor: &'a GateConstants,
    masks: &'a BlockMasks,
}

/// `ext` rows `row..row + 1`'s piece at `at`, a mutable owner of those bytes.
fn ext_part(ext: &HbmBuffer, row: usize, at: usize, bytes: usize) -> io::Result<HbmBuffer> {
    ext.alias(row * QKV_ROW + at..row * QKV_ROW + at + bytes)
        .map_err(|e| io::Error::other(e.to_string()))
}

/// A chunk's first copy, from the ring slots `read`, and its preparation unless `prep` is off.
#[allow(clippy::too_many_arguments)]
fn first_part(
    device: &mut Device,
    set: &mut JoinSet,
    read: [usize; 3],
    s: &JoinShared<'_>,
    prep: bool,
    work: &mut Vec<Pending>,
) -> io::Result<()> {
    let [a, b, c] = read;
    let (mut q0, mut q1, mut q2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 0, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 1, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 2, 0, 4096)?)?,
    );
    let (mut k0, mut k1, mut k2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 0, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 1, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 2, 4096, 4096)?)?,
    );
    let (mut v0, mut v1, mut v2): (ValueRow, ValueRow, ValueRow) = (
        tensor(&ext_part(&set.ext, 0, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 1, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 2, 8192, 8192)?)?,
    );
    work.push(pending(
        launch(
            copy_rows3,
            (
                &mut *device,
                (&set.q[a], &set.q[b], &set.q[c]),
                (&set.k[a], &set.k[b], &set.k[c]),
                (&set.v[a], &set.v[b], &set.v[c]),
                (&mut q0, &mut q1, &mut q2),
                (&mut k0, &mut k1, &mut k2),
                (&mut v0, &mut v1, &mut v2),
            ),
        )
        .submit(),
    ));
    if !prep {
        return Ok(());
    }
    work.push(pending(
        launch(
            gdn_prep_rows_b16_s9,
            (
                &mut *device,
                &set.ext,
                s.ab,
                s.q_rtaps,
                s.k_rtaps,
                s.v_rtaps,
                s.shift,
                s.sign,
                s.factor,
                &mut set.q16,
                &mut set.k16,
                &mut set.val,
                &mut set.gates,
            ),
        )
        .submit(),
    ));
    Ok(())
}

/// The old five launches of one chunk on `set`; the last copy writes the ring slots `write`.
#[allow(clippy::too_many_arguments)]
fn old_chunk(
    device: &mut Device,
    set: &mut JoinSet,
    read: [usize; 3],
    write: [usize; 3],
    s: &JoinShared<'_>,
    work: &mut Vec<Pending>,
) -> io::Result<()> {
    first_part(device, set, read, s, true, work)?;
    work.push(pending(
        launch(
            gdn_block_coefs_b16,
            (&mut *device, &set.q16, &set.k16, &set.gates, s.masks, &mut set.coefs),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            gdn_recur_blocks_mx,
            (
                &mut *device,
                &mut set.state,
                &set.q16,
                &set.k16,
                &set.val,
                &set.coefs,
                &mut set.out,
            ),
        )
        .submit(),
    ));
    let (q0, q1, q2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 128, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 129, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 130, 0, 4096)?)?,
    );
    let (k0, k1, k2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 128, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 129, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 130, 4096, 4096)?)?,
    );
    let (v0, v1, v2): (ValueRow, ValueRow, ValueRow) = (
        tensor(&ext_part(&set.ext, 128, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 129, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 130, 8192, 8192)?)?,
    );
    let [dq0, dq1, dq2] = set.q.get_disjoint_mut(write).map_err(io::Error::other)?;
    let [dk0, dk1, dk2] = set.k.get_disjoint_mut(write).map_err(io::Error::other)?;
    let [dv0, dv1, dv2] = set.v.get_disjoint_mut(write).map_err(io::Error::other)?;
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
    Ok(())
}

/// The same chunk with [`gdn_chunk_joined`], two launches, or (`QWEN4_CHUNK_JOIN=0`) with
/// [`gdn_recur_joined`], three.
#[allow(clippy::too_many_arguments)]
fn new_chunk(
    device: &mut Device,
    set: &mut JoinSet,
    read: [usize; 3],
    write: [usize; 3],
    s: &JoinShared<'_>,
    work: &mut Vec<Pending>,
) -> io::Result<()> {
    first_part(device, set, read, s, !chunk_join(), work)?;
    let (q0, q1, q2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 128, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 129, 0, 4096)?)?,
        tensor(&ext_part(&set.ext, 130, 0, 4096)?)?,
    );
    let (k0, k1, k2): (KeyRow, KeyRow, KeyRow) = (
        tensor(&ext_part(&set.ext, 128, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 129, 4096, 4096)?)?,
        tensor(&ext_part(&set.ext, 130, 4096, 4096)?)?,
    );
    let (v0, v1, v2): (ValueRow, ValueRow, ValueRow) = (
        tensor(&ext_part(&set.ext, 128, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 129, 8192, 8192)?)?,
        tensor(&ext_part(&set.ext, 130, 8192, 8192)?)?,
    );
    let [dq0, dq1, dq2] = set.q.get_disjoint_mut(write).map_err(io::Error::other)?;
    let [dk0, dk1, dk2] = set.k.get_disjoint_mut(write).map_err(io::Error::other)?;
    let [dv0, dv1, dv2] = set.v.get_disjoint_mut(write).map_err(io::Error::other)?;
    if chunk_join() {
        work.push(pending(
            launch(
                gdn_chunk_joined,
                (
                    &mut *device,
                    &set.ext,
                    s.ab,
                    (s.q_rtaps, s.k_rtaps, s.v_rtaps),
                    (s.shift, s.sign, s.factor),
                    &mut set.state,
                    &mut set.q16,
                    &mut set.k16,
                    &mut set.gates,
                    s.masks,
                    &mut set.coefs,
                    &mut set.out,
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
        return Ok(());
    }
    work.push(pending(
        launch(
            gdn_recur_joined,
            (
                &mut *device,
                &mut set.state,
                &set.q16,
                &set.k16,
                &set.val,
                &set.gates,
                s.masks,
                &mut set.coefs,
                &mut set.out,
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
    Ok(())
}

/// The five launches against the three with [`gdn_recur_joined`], on their own copies of everything, three chunks
/// in a row so the history and the state carry over, compared in bits after each chunk: the output,
/// the state, all ring slots and the first 3 rows of `ext`. Case 1 keeps the ring slots in order;
/// case 2 permutes them so the last copy writes slots the first copy read. Every output buffer
/// starts as `0xff` bytes. Then microseconds a chunk of the five-launch path ("five us") and the
/// three-launch path ("three us") over `n` chunks submitted together.
pub async fn join_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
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

    // The shared, read-only inputs, as prep8_check builds them.
    let ab_vals: Vec<bf16> = (0..16 * 2 * 128 * 8)
        .map(|_| bf16::from_f32(4.0 * unit(next()) - 2.0))
        .collect();
    let ab: GateInputChunk = tensor(&upload(device, bf16_bytes(&ab_vals)).await?)?;
    let mut key_taps = || -> Vec<f32> {
        (0..16 * 8 * 4 * 16).map(|_| 0.5 * unit(next()) - 0.25).collect()
    };
    let q_taps_vals = key_taps();
    let k_taps_vals = key_taps();
    let v_taps_vals: Vec<f32> = (0..16 * 2 * 16 * 4 * 8)
        .map(|_| 0.5 * unit(next()) - 0.25)
        .collect();
    let q_rt_vals = rotated_key_taps(&q_taps_vals);
    let k_rt_vals = rotated_key_taps(&k_taps_vals);
    let v_rt_vals = rotated_value_taps(&v_taps_vals);
    let q_rtaps: RotKeyTaps = tensor(&upload(device, f32_bytes(&q_rt_vals)).await?)?;
    let k_rtaps: RotKeyTaps = tensor(&upload(device, f32_bytes(&k_rt_vals)).await?)?;
    let v_rtaps: RotValueTaps = tensor(&upload(device, f32_bytes(&v_rt_vals)).await?)?;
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
    let masks: BlockMasks = tensor(&upload(device, f32_bytes(&block_masks())).await?)?;
    let shared = JoinShared {
        ab: &ab,
        q_rtaps: &q_rtaps,
        k_rtaps: &k_rtaps,
        v_rtaps: &v_rtaps,
        shift: &shift,
        sign: &sign,
        factor: &factor,
        masks: &masks,
    };

    // The per-path values, generated once so the old and the new path start identical.
    const EXT_ROWS: usize = 160;
    let ext_vals: Vec<bf16> = (0..EXT_ROWS * (QKV_ROW / 2))
        .map(|_| bf16::from_f32(8.0 * unit(next()) - 4.0))
        .collect();
    let ring_q_vals: Vec<bf16> = (0..4 * 2048)
        .map(|_| bf16::from_f32(4.0 * unit(next()) - 2.0))
        .collect();
    let ring_k_vals: Vec<bf16> = (0..4 * 2048)
        .map(|_| bf16::from_f32(4.0 * unit(next()) - 2.0))
        .collect();
    let ring_v_vals: Vec<bf16> = (0..4 * 4096)
        .map(|_| bf16::from_f32(4.0 * unit(next()) - 2.0))
        .collect();
    let state_vals: Vec<f32> = (0..2 * 16 * 16 * 128 * 8)
        .map(|_| 2.0 * unit(next()) - 1.0)
        .collect();

    let mut report = Vec::new();
    for (case, read, write) in [
        (1u32, [1usize, 2, 3], [1usize, 2, 3]),
        (2, [1, 2, 3], [2, 3, 1]),
    ] {
        let mut set_o =
            alloc_join_set(device, &ext_vals, &ring_q_vals, &ring_k_vals, &ring_v_vals, &state_vals)
                .await?;
        let mut set_n =
            alloc_join_set(device, &ext_vals, &ring_q_vals, &ring_k_vals, &ring_v_vals, &state_vals)
                .await?;
        let mut case_nonfinite = 0usize;
        let mut case_largest = 0f32;
        for chunk in 0..3 {
            let mut work: Vec<Pending> = Vec::new();
            old_chunk(device, &mut set_o, read, write, &shared, &mut work)?;
            new_chunk(device, &mut set_n, read, write, &shared, &mut work)?;
            for w in work {
                w.await?;
            }
            let out_o = set_o
                .out
                .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let out_n = set_n
                .out
                .to_host::<m![Kh, Vg, Vc, Chunk, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let state_o = set_o
                .state
                .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let state_n = set_n
                .state
                .to_host::<m![Vg, Kh, Vc, Kd, Vr]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let mut ring_o: Vec<u16> = Vec::new();
            let mut ring_n: Vec<u16> = Vec::new();
            for slot in 0..4 {
                ring_o.extend(
                    set_o.q[slot]
                        .to_host::<m![Kh, Kd]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
                ring_o.extend(
                    set_o.k[slot]
                        .to_host::<m![Kh, Kd]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
                ring_o.extend(
                    set_o.v[slot]
                        .to_host::<m![Kh, Vg, Vc, Vr]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
                ring_n.extend(
                    set_n.q[slot]
                        .to_host::<m![Kh, Kd]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
                ring_n.extend(
                    set_n.k[slot]
                        .to_host::<m![Kh, Kd]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
                ring_n.extend(
                    set_n.v[slot]
                        .to_host::<m![Kh, Vg, Vc, Vr]>(&mut device.pdma)
                        .await
                        .map_err(other)?
                        .into_vec()
                        .iter()
                        .map(|x| x.to_bits()),
                );
            }
            let ext3_o = {
                let b = set_o.ext.alias(0..3 * QKV_ROW).map_err(other)?;
                b.to_host(&mut device.pdma).await.map_err(other)?
            };
            let ext3_n = {
                let b = set_n.ext.alias(0..3 * QKV_ROW).map_err(other)?;
                b.to_host(&mut device.pdma).await.map_err(other)?
            };
            let out_o_bits: Vec<u16> = out_o.iter().map(|x| x.to_bits()).collect();
            let out_n_bits: Vec<u16> = out_n.iter().map(|x| x.to_bits()).collect();
            let state_o_bits: Vec<u32> = state_o.iter().map(|x| x.to_bits()).collect();
            let state_n_bits: Vec<u32> = state_n.iter().map(|x| x.to_bits()).collect();
            let differ_u16 = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            let differ_u32 = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            report.push((
                format!("join {case} chunk {chunk} out differ of {}", out_o_bits.len()),
                differ_u16(&out_o_bits, &out_n_bits) as f64,
            ));
            report.push((
                format!("join {case} chunk {chunk} state differ of {}", state_o_bits.len()),
                differ_u32(&state_o_bits, &state_n_bits) as f64,
            ));
            report.push((
                format!("join {case} chunk {chunk} ring differ of {}", ring_o.len()),
                differ_u16(&ring_o, &ring_n) as f64,
            ));
            report.push((
                format!("join {case} chunk {chunk} ext differ of {}", ext3_o.len()),
                differ(&ext3_o, &ext3_n) as f64,
            ));
            case_nonfinite += out_n.iter().filter(|x| !x.to_f32().is_finite()).count();
            case_largest = case_largest.max(out_n.iter().fold(0f32, |m, x| m.max(x.to_f32().abs())));
        }
        report.push((format!("join {case} non-finite"), case_nonfinite as f64));
        report.push((format!("join {case} largest"), f64::from(case_largest)));
    }

    // The five-launch path, n chunks submitted together.
    let mut set_t =
        alloc_join_set(device, &ext_vals, &ring_q_vals, &ring_k_vals, &ring_v_vals, &state_vals)
            .await?;
    let t = Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        old_chunk(device, &mut set_t, [1, 2, 3], [1, 2, 3], &shared, &mut work)?;
    }
    for w in work {
        w.await?;
    }
    report.push(("five us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));

    // The three-launch path, n chunks submitted together.
    let mut set_t2 =
        alloc_join_set(device, &ext_vals, &ring_q_vals, &ring_k_vals, &ring_v_vals, &state_vals)
            .await?;
    let t = Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        new_chunk(device, &mut set_t2, [1, 2, 3], [1, 2, 3], &shared, &mut work)?;
    }
    for w in work {
        w.await?;
    }
    report.push(("three us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}