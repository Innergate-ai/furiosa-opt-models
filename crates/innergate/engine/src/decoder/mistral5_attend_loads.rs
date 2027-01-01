//! Timing probe (innergate): how much of [`super::mistral5_attend::attend_mqa4_blocks`]'s time is
//! its loads. The kernel counts about 98k cycles in the compiler but takes about 172 us on the
//! chip; these kernels run the same loads and none of the arithmetic, so the gap between a kernel
//! here and the full kernel is the loads' share.
//!
//! Each kernel loads for four users, each its own [`Table2Kv`] table, in the order and the form
//! [`super::mistral5_attend::load_mqa4_blocks`] uses, and stores at the end one small tile of every
//! loaded tensor — cluster 0, slice 0's element — so the compiler keeps the loads; the same store
//! for the same tensor in every kernel. [`check`] runs each kernel five times and reports the
//! fastest of launches 2 to 5, and for the kernels that gather, the stored key and value bytes
//! that differ from what the host expects.

use super::mistral5_attend::{Pieces, Table2Kv, REGION};
use super::qwen4_attn::{D, G, Kv, Ps, Query};
use super::qwen4_kvattn_decode::e2::{Keys, Values};
use super::qwen4_kvattn_decode::{B4, Bias2, E2, P8};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![User = 4];

type Chip = m![1];
/// One user's gathered keys' stored tile: cluster 0, slice 0's element, `m![E2, B4, D]`.
pub type ProbeKeys = HbmTensor<f8e4m3, Chip, m![User, E2, B4, D]>;
/// One user's gathered values' stored tile: cluster 0, slice 0's element, the values' layout
/// `m![D / 32, E2, B4, D % 32]`.
pub type ProbeValues = HbmTensor<f8e4m3, Chip, m![User, D / 32, E2, B4, D % 32]>;
/// One user's query pieces' stored tile: cluster 0, slice (0, 0)'s element, `m![D % 8]`.
pub type ProbePieces = HbmTensor<f32, Chip, m![User, D % 8]>;
/// One user's bias' stored tile: cluster 0, slice 0's element, `m![P8]`.
pub type ProbeBias = HbmTensor<f32, Chip, m![User, P8]>;

/// One user's gathered keys' small tile, as [`loads_both4`] and [`loads_all4`] store it: cluster 0,
/// slice 0's whole element. The same store in every kernel that loads the keys.
fn keep_keys(device: &mut Device, keys: &Keys<f8e4m3>, out: &mut ProbeKeys, user: usize) {
    keys.view()
        .cluster_tile::<m![Kv], 1, m![Kv = 1 # 2]>(0)
        .slice_tile::<m![Ps], 1, m![Ps = 1 # 256]>(0)
        .to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![User], 1, m![User = 1 #{!} 4, E2, B4, D]>(user),
        );
}

/// One user's gathered values' small tile, as [`loads_both4`] and [`loads_all4`] store it: cluster
/// 0, slice 0's whole element. The same store in every kernel that loads the values.
fn keep_values(device: &mut Device, values: &Values<f8e4m3>, out: &mut ProbeValues, user: usize) {
    values.view()
        .cluster_tile::<m![Kv], 1, m![Kv = 1 # 2]>(0)
        .slice_tile::<m![Ps], 1, m![Ps = 1 # 256]>(0)
        .to_hbm_view(
            &mut device.tdma,
            out
                .view_mut()
                .tile::<m![User], 1, m![User = 1 #{!} 4, D / 32, E2, B4, D % 32]>(user),
        );
}

/// One user's query pieces' small tile, as [`loads_small4`] and [`loads_all4`] store it: cluster 0,
/// slice (0, 0)'s whole element. The VISA translator tiles one axis at a time, so the slice's two
/// axes go in turn.
fn keep_pieces(device: &mut Device, pieces: &Pieces, out: &mut ProbePieces, user: usize) {
    pieces.view()
        .cluster_tile::<m![Kv], 1, m![Kv = 1 # 2]>(0)
        .slice_tile::<m![G], 1, m![G = 1 # 8, D / 8]>(0)
        .slice_tile::<m![D / 8], 1, m![G = 1 # 8, D / 8 = 1 # 32]>(0)
        .to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![User], 1, m![User = 1 #{!} 4, D % 8]>(user),
        );
}

/// One user's bias' small tile, as [`loads_small4`] and [`loads_all4`] store it: cluster 0, slice
/// 0's whole element.
fn keep_bias(
    device: &mut Device,
    bias: &DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]>,
    out: &mut ProbeBias,
    user: usize,
) {
    bias.view()
        .cluster_tile::<m![Kv], 1, m![Kv = 1 # 2]>(0)
        .slice_tile::<m![Ps], 1, m![Ps = 1 # 256]>(0)
        .to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![User], 1, m![User = 1 #{!} 4, P8]>(user),
        );
}

/// The four users' key and value gathers, each user's keys then values, exactly as
/// [`super::mistral5_attend::load_mqa4_blocks`] loads them, and none of its arithmetic.
#[device(chip = 1)]
pub fn loads_both4(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &Table2Kv,
    table1: &Table2Kv,
    table2: &Table2Kv,
    table3: &Table2Kv,
    keys_out: &mut ProbeKeys,
    values_out: &mut ProbeValues,
) {
    let keys0: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table0)
        .to_dm(&mut device.tdma);
    let values0: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table0)
            .to_dm(&mut device.tdma);
    let keys1: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table1)
        .to_dm(&mut device.tdma);
    let values1: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table1)
            .to_dm(&mut device.tdma);
    let keys2: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table2)
        .to_dm(&mut device.tdma);
    let values2: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table2)
            .to_dm(&mut device.tdma);
    let keys3: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table3)
        .to_dm(&mut device.tdma);
    let values3: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table3)
            .to_dm(&mut device.tdma);
    keep_keys(device, &keys0, keys_out, 0);
    keep_keys(device, &keys1, keys_out, 1);
    keep_keys(device, &keys2, keys_out, 2);
    keep_keys(device, &keys3, keys_out, 3);
    keep_values(device, &values0, values_out, 0);
    keep_values(device, &values1, values_out, 1);
    keep_values(device, &values2, values_out, 2);
    keep_values(device, &values3, values_out, 3);
}

/// The four users' key gathers only, in [`loads_both4`]'s order.
#[device(chip = 1)]
pub fn loads_keys4(
    device: &mut Device,
    key_pool: &HbmBuffer,
    table0: &Table2Kv,
    table1: &Table2Kv,
    table2: &Table2Kv,
    table3: &Table2Kv,
    keys_out: &mut ProbeKeys,
) {
    let keys0: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table0)
        .to_dm(&mut device.tdma);
    let keys1: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table1)
        .to_dm(&mut device.tdma);
    let keys2: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table2)
        .to_dm(&mut device.tdma);
    let keys3: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table3)
        .to_dm(&mut device.tdma);
    keep_keys(device, &keys0, keys_out, 0);
    keep_keys(device, &keys1, keys_out, 1);
    keep_keys(device, &keys2, keys_out, 2);
    keep_keys(device, &keys3, keys_out, 3);
}

/// The four users' query and bias loads only, each user's pieces then bias, as
/// [`super::mistral5_attend::load_mqa4_blocks`] loads them.
#[device(chip = 1)]
pub fn loads_small4(
    device: &mut Device,
    query0: &Query,
    query1: &Query,
    query2: &Query,
    query3: &Query,
    bias0: &Bias2,
    bias1: &Bias2,
    bias2: &Bias2,
    bias3: &Bias2,
    pieces_out: &mut ProbePieces,
    bias_out: &mut ProbeBias,
) {
    let pieces0: Pieces = query0.to_dm(&mut device.tdma);
    let bias0_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias0.to_dm(&mut device.tdma);
    let pieces1: Pieces = query1.to_dm(&mut device.tdma);
    let bias1_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias1.to_dm(&mut device.tdma);
    let pieces2: Pieces = query2.to_dm(&mut device.tdma);
    let bias2_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias2.to_dm(&mut device.tdma);
    let pieces3: Pieces = query3.to_dm(&mut device.tdma);
    let bias3_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias3.to_dm(&mut device.tdma);
    keep_pieces(device, &pieces0, pieces_out, 0);
    keep_pieces(device, &pieces1, pieces_out, 1);
    keep_pieces(device, &pieces2, pieces_out, 2);
    keep_pieces(device, &pieces3, pieces_out, 3);
    keep_bias(device, &bias0_dm, bias_out, 0);
    keep_bias(device, &bias1_dm, bias_out, 1);
    keep_bias(device, &bias2_dm, bias_out, 2);
    keep_bias(device, &bias3_dm, bias_out, 3);
}

/// All four loads of every user, each user's pieces, bias, keys and values in
/// [`super::mistral5_attend::load_mqa4_blocks`]'s order, and none of its arithmetic.
#[device(chip = 1)]
pub fn loads_all4(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &Table2Kv,
    table1: &Table2Kv,
    table2: &Table2Kv,
    table3: &Table2Kv,
    query0: &Query,
    query1: &Query,
    query2: &Query,
    query3: &Query,
    bias0: &Bias2,
    bias1: &Bias2,
    bias2: &Bias2,
    bias3: &Bias2,
    keys_out: &mut ProbeKeys,
    values_out: &mut ProbeValues,
    pieces_out: &mut ProbePieces,
    bias_out: &mut ProbeBias,
) {
    let pieces0: Pieces = query0.to_dm(&mut device.tdma);
    let bias0_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias0.to_dm(&mut device.tdma);
    let keys0: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table0)
        .to_dm(&mut device.tdma);
    let values0: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table0)
            .to_dm(&mut device.tdma);
    let pieces1: Pieces = query1.to_dm(&mut device.tdma);
    let bias1_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias1.to_dm(&mut device.tdma);
    let keys1: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table1)
        .to_dm(&mut device.tdma);
    let values1: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table1)
            .to_dm(&mut device.tdma);
    let pieces2: Pieces = query2.to_dm(&mut device.tdma);
    let bias2_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias2.to_dm(&mut device.tdma);
    let keys2: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table2)
        .to_dm(&mut device.tdma);
    let values2: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table2)
            .to_dm(&mut device.tdma);
    let pieces3: Pieces = query3.to_dm(&mut device.tdma);
    let bias3_dm: DmTensor<f32, Chip, m![Kv], m![Ps], m![P8]> = bias3.to_dm(&mut device.tdma);
    let keys3: Keys<f8e4m3> = HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(key_pool)
        .by_byte_offsets(table3)
        .to_dm(&mut device.tdma);
    let values3: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, m![B4, D]>::gather_buffer(value_pool)
            .by_byte_offsets(table3)
            .to_dm(&mut device.tdma);
    keep_keys(device, &keys0, keys_out, 0);
    keep_keys(device, &keys1, keys_out, 1);
    keep_keys(device, &keys2, keys_out, 2);
    keep_keys(device, &keys3, keys_out, 3);
    keep_values(device, &values0, values_out, 0);
    keep_values(device, &values1, values_out, 1);
    keep_values(device, &values2, values_out, 2);
    keep_values(device, &values3, values_out, 3);
    keep_pieces(device, &pieces0, pieces_out, 0);
    keep_pieces(device, &pieces1, pieces_out, 1);
    keep_pieces(device, &pieces2, pieces_out, 2);
    keep_pieces(device, &pieces3, pieces_out, 3);
    keep_bias(device, &bias0_dm, bias_out, 0);
    keep_bias(device, &bias1_dm, bias_out, 1);
    keep_bias(device, &bias2_dm, bias_out, 2);
    keep_bias(device, &bias3_dm, bias_out, 3);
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

/// The probes' loads against random pools and four users with a region each (innergate check): the
/// microseconds of each kernel's fastest of launches 2 to 5 (the first launch of an image can
/// miscompute), and for the kernels that gather, the stored key and value bytes that differ from
/// what the host expects.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f64 / (1u64 << 24) as f64;

    // The four users' caches, one region each, random bytes: the probes load them and compute
    // nothing, so no byte needs to be a number.
    let pool_bytes = User::SIZE * REGION;
    let key_pool = HbmBuffer::alloc(device, pool_bytes).map_err(other)?;
    let value_pool = HbmBuffer::alloc(device, pool_bytes).map_err(other)?;
    let keys: Vec<u8> = (0..pool_bytes).map(|_| (next() >> 32) as u8).collect();
    let values: Vec<u8> = (0..pool_bytes).map(|_| (next() >> 32) as u8).collect();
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

    // Each user's table [Kv, Ps, E2], both cluster rows the same: slice s gathers blocks 2s and
    // 2s + 1, a hidden block pointing at its own place, as super::mistral5_attend's check builds
    // them (many reads of one block stall the memory).
    let mut tables = Vec::new();
    for user in 0..User::SIZE {
        let region = user * REGION;
        let mut blocks = vec![0i32; Kv::SIZE * Ps::SIZE * E2::SIZE];
        for cluster in 0..Kv::SIZE {
            for slice in 0..Ps::SIZE {
                for entry in 0..E2::SIZE {
                    let block = E2::SIZE * slice + entry;
                    blocks[(cluster * Ps::SIZE + slice) * E2::SIZE + entry] =
                        (region + block * B4::SIZE * D::SIZE) as i32;
                }
            }
        }
        tables.push(upload(device, blocks).await?);
    }
    let mut queries = Vec::new();
    let mut biases = Vec::new();
    for _ in 0..User::SIZE {
        let query: Vec<f32> = (0..Kv::SIZE * G::SIZE * D::SIZE)
            .map(|_| (0.4 * unit(next()) - 0.2) as f32)
            .collect();
        queries.push(upload(device, query).await?);
        biases.push(upload(device, vec![0f32; Ps::SIZE * P8::SIZE]).await?);
    }

    // The bytes a stored tile must hold. The tiles are cluster 0, slice 0's elements: a user's
    // keys' are its region's first two blocks in order (the table's slice 0 names blocks 0 and 1),
    // and a user's values' are those blocks' bytes in the values' 32-byte-strip layout. The strip
    // is `m![D % 32]`'s 32 bytes and the strip count `m![D / 32]`'s 8; `D::SIZE % 32` in Rust is
    // 0, not the axis.
    const STRIP: usize = <m![D % 32]>::SIZE;
    let mut expected_keys = Vec::with_capacity(User::SIZE * E2::SIZE * B4::SIZE * D::SIZE);
    let mut expected_values =
        Vec::with_capacity(User::SIZE * <m![D / 32]>::SIZE * E2::SIZE * B4::SIZE * STRIP);
    for user in 0..User::SIZE {
        let region = user * REGION;
        for at in 0..E2::SIZE * B4::SIZE * D::SIZE {
            expected_keys.push(f8e4m3::from_le_bytes(&[keys[region + at]]));
        }
        for panel in 0..<m![D / 32]>::SIZE {
            for block in 0..E2::SIZE {
                for place in 0..B4::SIZE {
                    for byte in 0..STRIP {
                        expected_values.push(f8e4m3::from_le_bytes(&[values[
                            region
                                + block * B4::SIZE * D::SIZE
                                + place * D::SIZE
                                + panel * STRIP
                                + byte
                        ]]));
                    }
                }
            }
        }
    }

    let mut keys_out: ProbeKeys = HbmTensor::alloc(device).map_err(other)?;
    let mut values_out: ProbeValues = HbmTensor::alloc(device).map_err(other)?;
    let mut pieces_out: ProbePieces = HbmTensor::alloc(device).map_err(other)?;
    let mut bias_out: ProbeBias = HbmTensor::alloc(device).map_err(other)?;

    let mut report = Vec::new();
    /// Runs a kernel five times and reports the fastest of launches 2 to 5.
    macro_rules! time_kernel {
        ($name:expr, $launch:expr) => {{
            let mut us = f64::INFINITY;
            for round in 0..5 {
                let started = Instant::now();
                $launch.await.map_err(other)?;
                if round > 0 {
                    us = us.min(started.elapsed().as_secs_f64() * 1e6);
                }
            }
            report.push((format!("{} us", $name), us));
        }};
    }
    /// Counts the stored key and value bytes that differ from what the host expects.
    macro_rules! report_stored {
        ($name:expr) => {{
            let got_keys = keys_out
                .to_host::<m![User, E2, B4, D]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let got_values = values_out
                .to_host::<m![User, D / 32, E2, B4, D % 32]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let keys_wrong = got_keys
                .iter()
                .zip(&expected_keys)
                .filter(|(a, b)| a != b)
                .count();
            let values_wrong = got_values
                .iter()
                .zip(&expected_values)
                .filter(|(a, b)| a != b)
                .count();
            report.push((format!("{} keys wrong", $name), keys_wrong as f64));
            report.push((format!("{} values wrong", $name), values_wrong as f64));
        }};
    }

    time_kernel!(
        "loads_both4",
        launch(
            loads_both4,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &tables[0], &tables[1], &tables[2], &tables[3],
                &mut keys_out, &mut values_out,
            ),
        )
    );
    report_stored!("loads_both4");
    time_kernel!(
        "loads_keys4",
        launch(
            loads_keys4,
            (
                &mut *device,
                &key_pool,
                &tables[0], &tables[1], &tables[2], &tables[3],
                &mut keys_out,
            ),
        )
    );
    time_kernel!(
        "loads_small4",
        launch(
            loads_small4,
            (
                &mut *device,
                &queries[0], &queries[1], &queries[2], &queries[3],
                &biases[0], &biases[1], &biases[2], &biases[3],
                &mut pieces_out, &mut bias_out,
            ),
        )
    );
    time_kernel!(
        "loads_all4",
        launch(
            loads_all4,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &tables[0], &tables[1], &tables[2], &tables[3],
                &queries[0], &queries[1], &queries[2], &queries[3],
                &biases[0], &biases[1], &biases[2], &biases[3],
                &mut keys_out, &mut values_out, &mut pieces_out, &mut bias_out,
            ),
        )
    );
    report_stored!("loads_all4");
    Ok(report)
}