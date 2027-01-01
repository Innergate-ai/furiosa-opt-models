//! NemoChonk (Mistral 5)'s cached decode attention: sixteen query heads over ONE key/value head
//! (MQA), four users in one chip launch, two load forms.
//!
//! NemoChonk's attention has 16 query heads of 256 over a single key/value head of 256, no
//! positions, scale 1/16 folded into the query by the caller, at most 2,048 positions a query.
//! [`super::qwen4_kvattn_decode`]'s two-block decode attention already computes exactly that: its
//! `Kv, G` axes count 2 x 8 = 16 query heads and its 8 positions a slice x 256 slices hold 2,048,
//! so [`super::qwen4_kvattn_decode::e2::attend_groups`] runs unchanged. Only the loads differ.
//!
//! Qwen4 has two key/value heads, one a cluster, and its gather payload `m![B4, Kv, D]` carries the
//! `Kv` axis that fills the output's cluster. NemoChonk has ONE key/value head, so every cluster
//! must hold the SAME keys and values: the gather payload has no `Kv` axis (`m![B4, D]`, four
//! positions in a row, 1,024 bytes) and the loads below give both clusters the same data. The query
//! arrives FP32 `[Kv, G, D]` already divided by 16, and the bias is [`super::qwen4_kvattn_decode::Bias2`]:
//! 0 for a visible position, the large negative the existing decode code uses for a hidden one, so a
//! hidden position's softmax weight is exactly zero and its (finite, readable) filler value drops out.
//!
//! Two load forms, each for four users in one launch with user i+1's loads queued after user i's
//! passes and all stores at the end, as [`super::qwen4_attend_users::attend_users4_e2`] does:
//!
//! - [`attend_mqa4_blocks`] gathers a block at a time: the payload is `m![B4, D]` (four positions
//!   in a row, 1,024 bytes) and the table is `m![Kv, Ps, E2]` byte offsets of four-position blocks,
//!   the same offsets in both cluster rows, so both KV clusters gather the same keys and values.
//!   The gather fills [`Keys`] directly. (A payload with no `Kv` axis and a table with no `Kv` axis
//!   leave the gather's `m![Kv]` output cluster unwritten, which the gather validator refuses, so
//!   the cluster axis goes in front of the table instead.)
//! - [`attend_mqa4_picked`] gathers a position at a time: the table is `m![Kv, Ps, P8]` byte offsets of
//!   single positions (2,048 of them, any order), the payload `m![D]`, and the gathered tensors are
//!   relabelled to [`Keys`] / [`Values`] with a reshape before the same passes.
//!
//! [`check`] runs both against an f64 host reference on random FP8-exact pools, on the chip only: the CPU
//! emulation has no gather from a whole buffer, and `attend_groups` counts on the chip's copy of a reduced
//! value in every slice, which the emulation does not make.

use super::qwen4_attn::{AttendedRows, D, G, Kv, Ps, Query};
use super::qwen4_kvattn_decode::e2::{attend_groups, Keys, Values};
use super::qwen4_kvattn_decode::{B4, Bias2, E2, P8};
use super::mistral5_attend_together::attend_mqa4_together;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![Ps];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
/// A user's query pieces: [`super::qwen4_attend_users::query_pieces`]'s load before its switch
/// pass, the type [`super::qwen4_attend_users::spread_pass`] takes.
pub(super) type Pieces = DmTensor<f32, Chip, Cl, m![G, D / 8], m![D % 8]>;
/// The blocks kernel's gather payload: four positions in a row of the one KV head, 1,024 bytes, no
/// `Kv` axis.
type MqaPayload = m![B4, D];
/// The picked kernel's gather payload: one position of the one KV head, 256 bytes.
type PosPayload = m![D];
/// The picked kernel's table of per-position byte offsets, the same in both cluster rows.
pub type PickedTable = HbmTensor<i32, Chip, m![Kv, Ps, P8]>;
/// The blocks kernel's `[Kv, Ps, E2]` table of block byte offsets: the payload `m![B4, D]` has no
/// `Kv` axis, so the cluster axis goes in front of the table and holds the same offsets in both
/// cluster rows, giving both KV clusters the same keys and values.
pub type Table2Kv = HbmTensor<i32, Chip, m![Kv, Ps, E2]>;
/// Gathered keys and values before their eight positions are relabelled as `e2`'s two blocks of four.
type PickedKeys<T> = DmTensor<T, Chip, Cl, Sl, m![P8, D]>;
type PickedValues<T> = DmTensor<T, Chip, Cl, Sl, m![D / 32, P8, D % 32]>;

/// [`super::qwen4_attend_users::query_pieces`]: the query's pieces into DM, split from its switch
/// pass so the load queues under the previous user's passes.
fn query_pieces(device: &mut Device, query: &Query) -> Pieces {
    query.to_dm(&mut device.tdma)
}

/// [`super::qwen4_attend_users::spread_pass`]: the query to every slice.
pub(in crate::decoder) fn spread_pass(device: &mut Device, pieces: &Pieces) -> Dm<m![G, D]> {
    device
        .main
        .begin(pieces.view())
        .fetch::<m![1], m![D % 8]>()
        .switch::<Sl, m![G, D / 8]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![G, D / 8], m![D % 8]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// One user's loads for [`attend_mqa4_blocks`]: the query pieces, the bias and the two block
/// gathers. The payload `m![B4, D]` has no `Kv` axis; the table's `Kv` axis holds the same offsets
/// in both rows, so both clusters gather the same keys and values. The offsets are bytes
/// into the whole pool, of any size.
fn load_mqa4_blocks(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table2Kv,
    query: &Query,
    bias: &Bias2,
) -> (Pieces, Dm<m![P8]>, Keys<f8e4m3>, Values<f8e4m3>) {
    let pieces = query_pieces(device, query);
    let bias = bias.to_dm(&mut device.tdma);
    let keys: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, MqaPayload>::gather_buffer(key_pool)
        .by_byte_offsets(table)
        .to_dm(&mut device.tdma);
    let values: Values<f8e4m3> = HbmTensorView::<f8e4m3, Chip, MqaPayload>::gather_buffer(value_pool)
        .by_byte_offsets(table)
        .to_dm(&mut device.tdma);
    (pieces, bias, keys, values)
}

/// [`super::qwen4_attend_users::attend_users4_e2`] for NemoChonk's MQA cache, block loads: the
/// same passes (`e2::attend_groups`) over four users' separate tables, queries and biases, user
/// i+1's loads after user i's passes, all stores at the end.
#[device(chip = 1)]
pub fn attend_mqa4_blocks(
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
    let (pieces0, bias0_dm, keys0, values0) =
        load_mqa4_blocks(device, key_pool, value_pool, table0, query0, bias0);
    let query0 = spread_pass(device, &pieces0);
    let o0 = attend_groups(device, keys0, values0, query0, bias0_dm);
    let (pieces1, bias1_dm, keys1, values1) =
        load_mqa4_blocks(device, key_pool, value_pool, table1, query1, bias1);
    let query1 = spread_pass(device, &pieces1);
    let o1 = attend_groups(device, keys1, values1, query1, bias1_dm);
    let (pieces2, bias2_dm, keys2, values2) =
        load_mqa4_blocks(device, key_pool, value_pool, table2, query2, bias2);
    let query2 = spread_pass(device, &pieces2);
    let o2 = attend_groups(device, keys2, values2, query2, bias2_dm);
    let (pieces3, bias3_dm, keys3, values3) =
        load_mqa4_blocks(device, key_pool, value_pool, table3, query3, bias3);
    let query3 = spread_pass(device, &pieces3);
    let o3 = attend_groups(device, keys3, values3, query3, bias3_dm);
    o0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    o1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    o2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    o3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
}

/// One user's loads for [`attend_mqa4_picked`]: the query pieces, the bias and the two position
/// gathers. Each gather reads one position (payload `m![D]`) per table offset, then is relabelled to `e2`'s `Keys` / `Values`.
fn load_mqa4_picked(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &PickedTable,
    query: &Query,
    bias: &Bias2,
) -> (Pieces, Dm<m![P8]>, Keys<f8e4m3>, Values<f8e4m3>) {
    let pieces = query_pieces(device, query);
    let bias = bias.to_dm(&mut device.tdma);
    let keys: PickedKeys<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, PosPayload>::gather_buffer(key_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    // SAFETY: eight positions in order are two blocks of four in order; the bytes stay where they are.
    let keys: Keys<f8e4m3> = unsafe { keys.reshape() };
    let values: PickedValues<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, PosPayload>::gather_buffer(value_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    // SAFETY: as above for the values.
    let values: Values<f8e4m3> = unsafe { values.reshape() };
    (pieces, bias, keys, values)
}

/// [`attend_mqa4_blocks`] with position loads: the table holds one byte offset a position
/// (`m![Kv, Ps, P8]`, 2,048 offsets in any order, the same for both clusters), the payload is `m![D]`, and the gathered tensors are
/// relabelled to `e2`'s `Keys` / `Values` before the same passes.
#[device(chip = 1)]
pub fn attend_mqa4_picked(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &PickedTable,
    query0: &Query,
    bias0: &Bias2,
    table1: &PickedTable,
    query1: &Query,
    bias1: &Bias2,
    table2: &PickedTable,
    query2: &Query,
    bias2: &Bias2,
    table3: &PickedTable,
    query3: &Query,
    bias3: &Bias2,
    out0: &mut AttendedRows,
    out1: &mut AttendedRows,
    out2: &mut AttendedRows,
    out3: &mut AttendedRows,
) {
    let (pieces0, bias0_dm, keys0, values0) =
        load_mqa4_picked(device, key_pool, value_pool, table0, query0, bias0);
    let query0 = spread_pass(device, &pieces0);
    let o0 = attend_groups(device, keys0, values0, query0, bias0_dm);
    let (pieces1, bias1_dm, keys1, values1) =
        load_mqa4_picked(device, key_pool, value_pool, table1, query1, bias1);
    let query1 = spread_pass(device, &pieces1);
    let o1 = attend_groups(device, keys1, values1, query1, bias1_dm);
    let (pieces2, bias2_dm, keys2, values2) =
        load_mqa4_picked(device, key_pool, value_pool, table2, query2, bias2);
    let query2 = spread_pass(device, &pieces2);
    let o2 = attend_groups(device, keys2, values2, query2, bias2_dm);
    let (pieces3, bias3_dm, keys3, values3) =
        load_mqa4_picked(device, key_pool, value_pool, table3, query3, bias3);
    let query3 = spread_pass(device, &pieces3);
    let o3 = attend_groups(device, keys3, values3, query3, bias3_dm);
    o0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    o1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    o2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    o3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
}

/// Uploads a host-filled tensor to HBM, as the other decode checks do.
async fn upload<D: MaterializableScalar, A: M>(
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

/// The large negative the existing decode code puts under a hidden position's bias
/// ([`super::qwen4_kvattn_decode`]'s `host::HIDDEN`), so the position's softmax weight is zero.
const HIDDEN: f32 = -1e30;
/// Positions per user region and bytes per position of the one KV head.
const POSITIONS: usize = 2048;
const POSITION_BYTES: usize = 256;
/// One user's cache region: 2,048 positions x 256 bytes.
pub(super) const REGION: usize = POSITIONS * POSITION_BYTES;
/// The four users' visible-position counts: 1, 7, 1,000 and 2,048.
const LENGTHS: [usize; 4] = [1, 7, 1_000, 2_048];

/// Decodes one FP8 E4M3FN byte exactly into f64, as the reference does.
fn fp8_e4m3_f64(byte: u8) -> f64 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = (byte >> 3) & 0xf;
    let mantissa = byte & 7;
    if exponent == 0xf && mantissa == 7 {
        f64::NAN
    } else if exponent == 0 {
        sign * mantissa as f64 * 2f64.powi(-9)
    } else {
        sign * (1.0 + mantissa as f64 / 8.0) * 2f64.powi(exponent as i32 - 7)
    }
}

/// [`attend_mqa4_blocks`], [`attend_mqa4_picked`] and [`attend_mqa4_together`] against an f64 host
/// reference (innergate check): four users with different caches, queries and lengths (1, 7, 1,000
/// and 2,048 visible positions), random FP8-exact keys and values of small magnitude. The report
/// carries, for each kernel, the largest absolute error over the reference's largest magnitude; the
/// count of values that differ between the kernels when their tables list the same positions in the
/// same places (must be 0, a hidden position's weight is exactly zero so its filler never shows),
/// the blocks and together kernels against each other included; and the microseconds of the blocks
/// and together kernels' fastest of launches 2 to 5 and the picked kernel's second launch (the
/// first launch of an image can miscompute).
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f64 / (1u64 << 24) as f64;

    // The four users' caches, one region each, FP8-exact of magnitude 2^-3 to 2 (as
    // qwen4_attend_users's check).
    let pool_bytes = LENGTHS.len() * REGION;
    let key_pool = HbmBuffer::alloc(device, pool_bytes).map_err(other)?;
    let value_pool = HbmBuffer::alloc(device, pool_bytes).map_err(other)?;
    let mut fp8 = || -> u8 {
        let r = next() >> 32;
        (0x20 + (r % 0x21) as u8) | ((r >> 20) as u8 & 0x80)
    };
    let keys: Vec<u8> = (0..pool_bytes).map(|_| fp8()).collect();
    let values: Vec<u8> = (0..pool_bytes).map(|_| fp8()).collect();
    {
        let mut key = key_pool.alias(..).map_err(other)?;
        let mut value = value_pool.alias(..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![
                (keys.as_slice(), key.slice_mut(0, ..).map_err(other)?),
                (values.as_slice(), value.slice_mut(0, ..).map_err(other)?),
            ])
            .await
            .map_err(other)?;
    }

    let heads = Kv::SIZE * G::SIZE;
    let mut references: Vec<Vec<f64>> = Vec::new();
    let mut queries: Vec<Query> = Vec::new();
    let mut biases: Vec<Bias2> = Vec::new();
    let mut block_tables: Vec<Table2Kv> = Vec::new();
    let mut picked_tables: Vec<PickedTable> = Vec::new();
    for (user, &length) in LENGTHS.iter().enumerate() {
        let region = user * REGION;
        // The blocks table [Kv, Ps, E2], both cluster rows the same: slice s gathers blocks 2s and 2s + 1. A
        // hidden block points at its own place: many reads of one block stall the memory (451 us instead of
        // the real time), so a server must spread its fillers too.
        let mut blocks = vec![0i32; Kv::SIZE * Ps::SIZE * 2];
        for cluster in 0..Kv::SIZE {
            for slice in 0..Ps::SIZE {
                for entry in 0..2 {
                    let block = 2 * slice + entry;
                    blocks[(cluster * Ps::SIZE + slice) * 2 + entry] =
                        (region + block * B4::SIZE * POSITION_BYTES) as i32;
                }
            }
        }
        // The picked table [Kv, Ps, P8], both cluster rows the same: slot j of slice s is position 8s + j, the same place the blocks
        // kernel puts it, so the two kernels' outputs are comparable bit for bit.
        let mut picked = vec![0i32; Ps::SIZE * P8::SIZE];
        // The bias [Ps, P8]: 0 for a visible position, HIDDEN for a hidden one.
        let mut bias = vec![0f32; Ps::SIZE * P8::SIZE];
        for slice in 0..Ps::SIZE {
            for slot in 0..P8::SIZE {
                let position = P8::SIZE * slice + slot;
                picked[slice * P8::SIZE + slot] = (region + position * POSITION_BYTES) as i32;
                bias[slice * P8::SIZE + slot] = if position < length {
                    0.0
                } else {
                    HIDDEN
                };
            }
        }
        // The query, FP32 [Kv, G, D], the caller's 1/16 already folded in.
        let query: Vec<f32> = (0..heads * D::SIZE)
            .map(|_| (0.4 * unit(next()) - 0.2) as f32)
            .collect();

        // The host reference in f64: decode the user's visible keys and values once, then per head
        // a stable softmax over q.k and the weighted sum of v.
        let decoded_keys: Vec<f64> = (0..length * POSITION_BYTES)
            .map(|at| fp8_e4m3_f64(keys[region + at]))
            .collect();
        let decoded_values: Vec<f64> = (0..length * POSITION_BYTES)
            .map(|at| fp8_e4m3_f64(values[region + at]))
            .collect();
        let mut reference = vec![0f64; heads * D::SIZE];
        for kv in 0..Kv::SIZE {
            for group in 0..G::SIZE {
                let head = kv * G::SIZE + group;
                let q = &query[head * D::SIZE..(head + 1) * D::SIZE];
                let mut scores = vec![0f64; length];
                for position in 0..length {
                    let mut score = 0.0;
                    for d in 0..D::SIZE {
                        score += f64::from(q[d]) * decoded_keys[position * D::SIZE + d];
                    }
                    scores[position] = score;
                }
                let peak = scores
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut mass = 0.0;
                let mut weights = vec![0f64; length];
                for position in 0..length {
                    weights[position] = (scores[position] - peak).exp();
                    mass += weights[position];
                }
                for position in 0..length {
                    let weight = weights[position] / mass;
                    for d in 0..D::SIZE {
                        reference[head * D::SIZE + d] +=
                            weight * decoded_values[position * D::SIZE + d];
                    }
                }
            }
        }
        references.push(reference);
        queries.push(upload(device, query).await?);
        picked.extend_from_within(..);
        biases.push(upload(device, bias).await?);
        block_tables.push(upload(device, blocks).await?);
        picked_tables.push(upload(device, picked).await?);
    }

    // Four named outputs a kernel: the launch takes all four at once, and only separate places can
    // be borrowed together.
    let mut b0: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut b1: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut b2: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut b3: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut p0: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut p1: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut p2: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut p3: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut t0: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut t1: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut t2: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut t3: AttendedRows = HbmTensor::alloc(device).map_err(other)?;
    let mut launch_blocks = |device: &mut Device| {
        launch(
            attend_mqa4_blocks,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &block_tables[0], &queries[0], &biases[0],
                &block_tables[1], &queries[1], &biases[1],
                &block_tables[2], &queries[2], &biases[2],
                &block_tables[3], &queries[3], &biases[3],
                &mut b0, &mut b1, &mut b2, &mut b3,
            ),
        )
        .submit()
    };
    let mut launch_picked = |device: &mut Device| {
        launch(
            attend_mqa4_picked,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &picked_tables[0], &queries[0], &biases[0],
                &picked_tables[1], &queries[1], &biases[1],
                &picked_tables[2], &queries[2], &biases[2],
                &picked_tables[3], &queries[3], &biases[3],
                &mut p0, &mut p1, &mut p2, &mut p3,
            ),
        )
        .submit()
    };
    let mut launch_together = |device: &mut Device| {
        launch(
            attend_mqa4_together,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &block_tables[0], &queries[0], &biases[0],
                &block_tables[1], &queries[1], &biases[1],
                &block_tables[2], &queries[2], &biases[2],
                &block_tables[3], &queries[3], &biases[3],
                &mut t0, &mut t1, &mut t2, &mut t3,
            ),
        )
        .submit()
    };
    // A first (warm-up) launch of each: the first launch of an image can miscompute. The blocks and
    // together kernels are then timed as the fastest of launches 2 to 5; the picked kernel as before.
    launch_blocks(device).await.map_err(other)?;
    launch_picked(device).await.map_err(other)?;
    launch_together(device).await.map_err(other)?;
    let mut blocks_us = f64::INFINITY;
    let mut together_us = f64::INFINITY;
    for _ in 1..5 {
        let t = Instant::now();
        launch_blocks(device).await.map_err(other)?;
        blocks_us = blocks_us.min(t.elapsed().as_secs_f64() * 1e6);
        let t = Instant::now();
        launch_together(device).await.map_err(other)?;
        together_us = together_us.min(t.elapsed().as_secs_f64() * 1e6);
    }
    let t = Instant::now();
    launch_picked(device).await.map_err(other)?;
    let picked_us = t.elapsed().as_secs_f64() * 1e6;

    let mut by_kernel: Vec<Vec<bf16>> = Vec::new();
    for out in [&mut b0, &mut b1, &mut b2, &mut b3] {
        by_kernel.push(out.to_host::<m![Kv, G, D]>(&mut device.pdma).await.map_err(other)?.into_vec());
    }
    let mut by_picked: Vec<Vec<bf16>> = Vec::new();
    for out in [&mut p0, &mut p1, &mut p2, &mut p3] {
        by_picked.push(out.to_host::<m![Kv, G, D]>(&mut device.pdma).await.map_err(other)?.into_vec());
    }
    let mut by_together: Vec<Vec<bf16>> = Vec::new();
    for out in [&mut t0, &mut t1, &mut t2, &mut t3] {
        by_together.push(out.to_host::<m![Kv, G, D]>(&mut device.pdma).await.map_err(other)?.into_vec());
    }

    let mut worst_blocks = 0f64;
    let mut worst_picked = 0f64;
    let mut differing = 0f64;
    let mut together_differing = 0f64;
    for user in 0..LENGTHS.len() {
        let reference = &references[user];
        let largest = reference
            .iter()
            .fold(0f64, |largest, &v| largest.max(v.abs()));
        let mut error_blocks = 0f64;
        let mut error_picked = 0f64;
        for (at, &value) in by_kernel[user].iter().enumerate() {
            let error = (f64::from(value.to_f32()) - reference[at]).abs();
            error_blocks = error_blocks.max(error);
        }
        for (at, &value) in by_picked[user].iter().enumerate() {
            let error = (f64::from(value.to_f32()) - reference[at]).abs();
            error_picked = error_picked.max(error);
        }
        worst_blocks = worst_blocks.max(error_blocks / largest);
        worst_picked = worst_picked.max(error_picked / largest);
        let mut user_diff = 0f64;
        let mut user_together_diff = 0f64;
        for (at, &value) in by_kernel[user].iter().enumerate() {
            if value.to_bits() != by_picked[user][at].to_bits() {
                user_diff += 1.0;
            }
            if value.to_bits() != by_together[user][at].to_bits() {
                user_together_diff += 1.0;
            }
        }
        differing += user_diff;
        together_differing += user_together_diff;
    }

    Ok(vec![
        (
            "blocks largest error / reference magnitude".into(),
            worst_blocks,
        ),
        (
            "picked largest error / reference magnitude".into(),
            worst_picked,
        ),
        ("blocks vs picked differing values".into(), differing),
        ("together vs blocks differing values".into(), together_differing),
        ("blocks fastest launch us".into(), blocks_us),
        ("together fastest launch us".into(), together_us),
        ("picked second launch us".into(), picked_us),
    ])
}
