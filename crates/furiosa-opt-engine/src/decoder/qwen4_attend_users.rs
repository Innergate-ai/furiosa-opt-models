//! Four users' two- and three-block decode attention in one launch (innergate).
//!
//! [`super::qwen4_kvattn_decode::attend_rows_e2`] and [`super::qwen4_kvattn_decode::attend_rows_e3`]
//! run one query row a launch: 160 launches a step of 16 users, of which 5 us a launch is the gap
//! between them. This takes the same kernels' [`super::qwen4_kvattn_decode::e2::attend_groups`] and
//! [`super::qwen4_kvattn_decode::e3::attend_groups`] passes over four users' separate buffers in
//! one launch, with user i+1's loads after user i's passes, so their transfers run under user i's
//! passes. The values equal four one-user launches of the matching kernel: the passes and their
//! order are `attend_groups`'s, and [`attend_users_check`] checks the bits.

use super::qwen4_attn::{AttendedRows, D, G, Kv, Ps, Query};
use super::qwen4_kvpool::{ENTRIES, PAGE_BYTES, PICKED, QSA_BLOCK};
use super::qwen4_kvattn_decode::e2::{attend_groups, Keys, Values};
use super::qwen4_kvattn_decode::e3::{
    attend_groups as attend_groups3, Keys as Keys3, Values as Values3,
};
use super::qwen4_kvattn_decode::{B4, BlockPayload, Bias2, Bias3, P8, P12, Table2, Table3};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::sync::OnceLock;

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![Ps];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
/// A user's query pieces: [`super::qwen4_kvattn_decode::spread_query`]'s load before its switch
/// pass, the type its [`super::qwen4_kvattn_decode::spread_pieces`] takes.
type Pieces = DmTensor<f32, Chip, Cl, m![G, D / 8], m![D % 8]>;

/// Whether four users whose blocks fit two a slice take one launch ([`attend_users4_e2`]) instead
/// of one a user. `QWEN4_ATTEND_USERS=0` keeps the one-user launches. Read once, as
/// [`super::qwen4_scores_lap::scores_lap`] does.
pub fn attend_users() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_ATTEND_USERS").map_or(true, |v| v != "0"))
}

/// Whether users whose blocks fit three a slice also take one launch ([`attend_users4_e3`]) on
/// top of the two-block groups of [`attend_users`]: `QWEN4_ATTEND_USERS=2` keeps the two-block
/// groups only, as before the three-block group, `QWEN4_ATTEND_USERS=0` the one-user launches of
/// [`attend_users`], and the default (unset or any other value) the three-block group too, so one
/// build compares the two. Read once, as [`attend_users`] does.
pub fn attend_users3() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("QWEN4_ATTEND_USERS").map_or(true, |v| v != "0" && v != "2")
    })
}

/// [`super::qwen4_kvattn_decode::spread_query`]'s load: the query's pieces into DM. Split from its
/// switch pass so the pieces load queues under the previous user's passes.
fn query_pieces(device: &mut Device, query: &Query) -> Pieces {
    query.to_dm(&mut device.tdma)
}

/// [`super::qwen4_kvattn_decode::spread_query`]'s pass: the query to every slice, the same
/// operations as its [`super::qwen4_kvattn_decode::spread_pieces`].
fn spread_pass(device: &mut Device, pieces: &Pieces) -> Dm<m![G, D]> {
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

/// One user's loads, as [`super::qwen4_kvattn_decode::attend_rows_e2`] does them: the query
/// pieces, the bias and the two gathers. Written after the previous user's passes, so their
/// transfers run under those passes; each user's keys and values are consumed by their
/// `attend_groups` before the next user's loads, so one user's sits in DM at a time.
fn load_user(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table2,
    query: &Query,
    bias: &Bias2,
) -> (Pieces, Dm<m![P8]>, Keys<f8e4m3>, Values<f8e4m3>) {
    let pieces = query_pieces(device, query);
    let bias = bias.to_dm(&mut device.tdma);
    let keys: Keys<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    let values: Values<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    (pieces, bias, keys, values)
}

/// [`load_user`] for the three-block kernel: the same loads in the same order over the e3 module's
/// `Table3`, `Bias3`, `Keys` and `Values`, three blocks a slice.
fn load_user_e3(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table3,
    query: &Query,
    bias: &Bias3,
) -> (Pieces, Dm<m![P12]>, Keys3<f8e4m3>, Values3<f8e4m3>) {
    let pieces = query_pieces(device, query);
    let bias = bias.to_dm(&mut device.tdma);
    let keys: Keys3<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    let values: Values3<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    (pieces, bias, keys, values)
}

/// [`super::qwen4_kvattn_decode::attend_rows_e2`] for four users with separate buffers: user i+1's
/// loads after user i's passes, so their gathers run under user i's last pass (a gather runs
/// beside only the one pass queued before it, and a pass waits for every DMA written before it);
/// the stores after every pass, so no store (a computed DMA) holds back a load in the in-order
/// DMA queue. The passes are [`super::qwen4_kvattn_decode::e2::attend_groups`]'s in their order,
/// so every value equals the one-user kernel's.
#[device(chip = 1)]
pub fn attend_users4_e2(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &Table2,
    query0: &Query,
    bias0: &Bias2,
    table1: &Table2,
    query1: &Query,
    bias1: &Bias2,
    table2: &Table2,
    query2: &Query,
    bias2: &Bias2,
    table3: &Table2,
    query3: &Query,
    bias3: &Bias2,
    out0: &mut AttendedRows,
    out1: &mut AttendedRows,
    out2: &mut AttendedRows,
    out3: &mut AttendedRows,
) {
    let (pieces0, bias0_dm, keys0, values0) =
        load_user(device, key_pool, value_pool, table0, query0, bias0);
    let query0 = spread_pass(device, &pieces0);
    let o0 = attend_groups(device, keys0, values0, query0, bias0_dm);
    let (pieces1, bias1_dm, keys1, values1) =
        load_user(device, key_pool, value_pool, table1, query1, bias1);
    let query1 = spread_pass(device, &pieces1);
    let o1 = attend_groups(device, keys1, values1, query1, bias1_dm);
    let (pieces2, bias2_dm, keys2, values2) =
        load_user(device, key_pool, value_pool, table2, query2, bias2);
    let query2 = spread_pass(device, &pieces2);
    let o2 = attend_groups(device, keys2, values2, query2, bias2_dm);
    let (pieces3, bias3_dm, keys3, values3) =
        load_user(device, key_pool, value_pool, table3, query3, bias3);
    let query3 = spread_pass(device, &pieces3);
    let o3 = attend_groups(device, keys3, values3, query3, bias3_dm);
    o0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    o1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    o2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    o3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
}

/// [`attend_users4_e2`] for users whose blocks fit three a slice ([`attend_users3`] groups them):
/// the same statements in the same order over [`super::qwen4_kvattn_decode::e3::attend_groups`],
/// so every value equals the one-user [`super::qwen4_kvattn_decode::attend_rows_e3`] launch's,
/// and [`attend_users_check`] checks the bits beside the two-block rows.
#[device(chip = 1)]
pub fn attend_users4_e3(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table0: &Table3,
    query0: &Query,
    bias0: &Bias3,
    table1: &Table3,
    query1: &Query,
    bias1: &Bias3,
    table2: &Table3,
    query2: &Query,
    bias2: &Bias3,
    table3: &Table3,
    query3: &Query,
    bias3: &Bias3,
    out0: &mut AttendedRows,
    out1: &mut AttendedRows,
    out2: &mut AttendedRows,
    out3: &mut AttendedRows,
) {
    let (pieces0, bias0_dm, keys0, values0) =
        load_user_e3(device, key_pool, value_pool, table0, query0, bias0);
    let query0 = spread_pass(device, &pieces0);
    let o0 = attend_groups3(device, keys0, values0, query0, bias0_dm);
    let (pieces1, bias1_dm, keys1, values1) =
        load_user_e3(device, key_pool, value_pool, table1, query1, bias1);
    let query1 = spread_pass(device, &pieces1);
    let o1 = attend_groups3(device, keys1, values1, query1, bias1_dm);
    let (pieces2, bias2_dm, keys2, values2) =
        load_user_e3(device, key_pool, value_pool, table2, query2, bias2);
    let query2 = spread_pass(device, &pieces2);
    let o2 = attend_groups3(device, keys2, values2, query2, bias2_dm);
    let (pieces3, bias3_dm, keys3, values3) =
        load_user_e3(device, key_pool, value_pool, table3, query3, bias3);
    let query3 = spread_pass(device, &pieces3);
    let o3 = attend_groups3(device, keys3, values3, query3, bias3_dm);
    o0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    o1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    o2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    o3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
}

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

/// [`attend_users4_e2`]'s four outputs against four [`super::qwen4_kvattn_decode::attend_rows_e2`]
/// launches on random pools, in the form of [`super::qwen4_kvattn_decode::attn23_check`]: four
/// users with different queries, tables and biases at 5, 100, 300 and 511 complete blocks, every
/// output starting as 0xff bytes, every kernel run twice as its `rows_of!` does (the first launch
/// of an image can miscompute). The report carries, per user, the values that differ of the row's
/// count, the non-finite count of the four new outputs, the equal values of user 0's new output
/// against user 1's old one (small: the users' queries differ, so few values coincide), and the
/// microseconds a group of four `attend_rows_e2` launches and the one `attend_users4_e2` launch
/// take (n groups submitted together and awaited, the first launch of each not timed).
pub async fn attend_users_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
    // 16,384 blocks: a user's cache at 64k tokens, as in attn23_check.
    const PAGES: usize = 16384 * BlockPayload::SIZE / PAGE_BYTES;
    let key_pool = HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?;
    let value_pool = HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?;
    let mut pool = || -> Vec<u8> {
        (0..PAGES * PAGE_BYTES)
            // E4M3 of either sign and magnitude 2^-3 to 2.
            .map(|_| {
                let r = next() >> 32;
                (0x20 + (r % 0x21) as u8) | ((r >> 20) as u8 & 0x80)
            })
            .collect()
    };
    let (keys, values) = (pool(), pool());
    {
        let mut key = key_pool.alias(..).map_err(io::Error::other)?;
        let mut value = value_pool.alias(..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![
                (keys.as_slice(), key.slice_mut(0, ..).map_err(io::Error::other)?),
                (values.as_slice(), value.slice_mut(0, ..).map_err(io::Error::other)?),
            ])
            .await
            .map_err(io::Error::other)?;
    }

    // The dense rows' entries and biases, by qwen4_kvpool's dense_entries and dense_bias rules
    // over the pool's blocks in order, as attn23_check's `dense_form`.
    let dense_form = |position: usize| -> ([i32; ENTRIES], Vec<f32>) {
        let complete = (position + 1) / QSA_BLOCK;
        let mut entries: [i32; ENTRIES] =
            std::array::from_fn(|at| ((at % complete) * BlockPayload::SIZE) as i32);
        entries[PICKED] = ((position / QSA_BLOCK) * BlockPayload::SIZE) as i32;
        let mut bias = vec![-1e30f32; ENTRIES * B4::SIZE];
        bias[..complete * B4::SIZE].fill(0.0);
        if (position + 1) % B4::SIZE != 0 {
            let own = position % B4::SIZE;
            bias[PICKED * B4::SIZE..PICKED * B4::SIZE + own + 1].fill(0.0);
        }
        (entries, bias)
    };

    let total = Kv::SIZE * G::SIZE * D::SIZE;
    // Four users: 5, 100, 300 and 511 complete blocks, each with its own query.
    let mut users = Vec::new();
    for position in [21, 399, 1199, 2045] {
        let (entries, bias) = dense_form(position);
        let query: Vec<f32> = (0..total).map(|_| 0.4 * unit(next()) - 0.2).collect();
        users.push((
            upload(device, super::qwen4_kvattn_decode::decode_table2(&entries)).await?,
            upload(device, query).await?,
            upload(device, super::qwen4_kvattn_decode::decode_bias2(&bias)).await?,
        ));
    }

    let bits = |a: &[bf16], b: &[bf16]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let equal = |a: &[bf16], b: &[bf16]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() == y.to_bits())
            .count()
    };
    let nonfinite = |rows: &[bf16]| {
        rows.iter().filter(|v| !v.to_f32().is_finite()).count()
    };
    let filler = || -> HostTensor<bf16, m![Kv, G, D]> {
        HostTensor::from_vec(vec![bf16::from_bits(0xffff); Kv::SIZE * G::SIZE * D::SIZE])
    };

    // The old kernel, one user a launch, twice a user.
    let mut old: Vec<Vec<bf16>> = Vec::new();
    for (table, query, bias) in &users {
        let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
        for _ in 0..2 {
            filler()
                .to_hbm::<Chip, m![Kv, G, D]>(&mut device.pdma)
                .output(&mut out)
                .await
                .map_err(io::Error::other)?;
            launch(
                super::qwen4_kvattn_decode::attend_rows_e2,
                (&mut *device, &key_pool, &value_pool, table, query, bias, &mut out),
            )
            .await
            .map_err(io::Error::other)?;
        }
        old.push(
            out.to_host::<m![Kv, G, D]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec(),
        );
    }
    // The new kernel, four users a launch, twice. Four named outputs: the launch takes all four
    // at once, and only separate places can be borrowed together.
    let mut out0: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out1: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out2: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out3: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
    for _ in 0..2 {
        for out in [&mut out0, &mut out1, &mut out2, &mut out3] {
            filler()
                .to_hbm::<Chip, m![Kv, G, D]>(&mut device.pdma)
                .output(out)
                .await
                .map_err(io::Error::other)?;
        }
        launch(
            attend_users4_e2,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &users[0].0, &users[0].1, &users[0].2,
                &users[1].0, &users[1].1, &users[1].2,
                &users[2].0, &users[2].1, &users[2].2,
                &users[3].0, &users[3].1, &users[3].2,
                &mut out0, &mut out1, &mut out2, &mut out3,
            ),
        )
        .await
        .map_err(io::Error::other)?;
    }
    let mut new: Vec<Vec<bf16>> = Vec::new();
    for out in [&out0, &out1, &out2, &out3] {
        new.push(
            out.to_host::<m![Kv, G, D]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec(),
        );
    }

    let mut report = Vec::new();
    for (u, (got, want)) in new.iter().zip(&old).enumerate() {
        report.push((
            format!("user {u} values that differ of {total}"),
            bits(got, want) as f64,
        ));
    }
    report.push((
        "non-finite".to_string(),
        new.iter().map(|rows| nonfinite(rows) as f64).sum::<f64>(),
    ));
    // The check must be able to fail: user 0's new output against user 1's old one shares few
    // values, the users' queries differing.
    report.push((
        "users 0 and 1 equal values".to_string(),
        equal(&new[0], &old[1]) as f64,
    ));

    // A group of four `attend_rows_e2` launches: one group not timed, then n groups submitted
    // together and awaited, as attn23_check times.
    let mut old_outs: Vec<AttendedRows> = Vec::new();
    for _ in 0..4 {
        old_outs.push(HbmTensor::alloc(device).map_err(io::Error::other)?);
    }
    let mut group = |device: &mut Device| {
        let mut submitted = Vec::with_capacity(4);
        for (u, (table, query, bias)) in users.iter().enumerate() {
            submitted.push(
                launch(
                    super::qwen4_kvattn_decode::attend_rows_e2,
                    (&mut *device, &key_pool, &value_pool, table, query, bias, &mut old_outs[u]),
                )
                .submit(),
            );
        }
        submitted
    };
    for work in group(device) {
        work.await.map_err(io::Error::other)?;
    }
    let t = Instant::now();
    let mut submitted = Vec::with_capacity(4 * n);
    for _ in 0..n {
        submitted.extend(group(device));
    }
    for work in submitted {
        work.await.map_err(io::Error::other)?;
    }
    report.push((
        "four attend_rows_e2 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    // The one `attend_users4_e2` launch: its first not timed.
    let mut timed = |device: &mut Device| {
        launch(
            attend_users4_e2,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &users[0].0, &users[0].1, &users[0].2,
                &users[1].0, &users[1].1, &users[1].2,
                &users[2].0, &users[2].1, &users[2].2,
                &users[3].0, &users[3].1, &users[3].2,
                &mut out0, &mut out1, &mut out2, &mut out3,
            ),
        )
        .submit()
    };
    timed(device).await.map_err(io::Error::other)?;
    let t = Instant::now();
    let mut submitted = Vec::with_capacity(n);
    for _ in 0..n {
        submitted.push(timed(device));
    }
    for work in submitted {
        work.await.map_err(io::Error::other)?;
    }
    report.push((
        "attend_users4_e2 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    // ---- The three-block kernel, the same lines prefixed "e3 ": four users of different forms,
    // two full sparse rows (512 scattered picks and a tail, as attn23_check's "full") and two
    // dense rows past the two-block bound, against four attend_rows_e3 launches.
    let blocks = PAGES * PAGE_BYTES / BlockPayload::SIZE;
    // One full sparse row: 513 scattered blocks and a tail, the last block's two last tokens
    // hidden, as attn23_check scatters; a second call scatters the second row's blocks.
    let mut full_form = || -> ([i32; ENTRIES], Vec<f32>) {
        let mut order: Vec<i32> = (0..blocks as i32).collect();
        for i in (1..blocks).rev() {
            order.swap(i, next() as usize % (i + 1));
        }
        let entries: [i32; ENTRIES] = order[..ENTRIES]
            .iter()
            .map(|b| b * BlockPayload::SIZE as i32)
            .collect::<Vec<_>>()
            .try_into()
            .expect("entries");
        let mut bias = vec![0f32; ENTRIES * B4::SIZE];
        bias[ENTRIES * B4::SIZE - 2..].fill(-1e30);
        (entries, bias)
    };
    // Two dense rows past the two-block bound: 512 complete blocks, one with a full tail, one
    // with two visible tail tokens.
    let (full0_entries, full0_bias) = full_form();
    let (full1_entries, full1_bias) = full_form();
    let (dense512_entries, dense512_bias) = dense_form(2047);
    let (dense2_entries, dense2_bias) = dense_form(2050);
    let mut users3 = Vec::new();
    for (entries, bias) in [
        (&full0_entries, &full0_bias),
        (&full1_entries, &full1_bias),
        (&dense512_entries, &dense512_bias),
        (&dense2_entries, &dense2_bias),
    ] {
        let query: Vec<f32> = (0..total).map(|_| 0.4 * unit(next()) - 0.2).collect();
        users3.push((
            upload(device, super::qwen4_kvattn_decode::decode_table3(entries)).await?,
            upload(device, query).await?,
            upload(device, super::qwen4_kvattn_decode::decode_bias3(bias)).await?,
        ));
    }

    // The old kernel, one user a launch, twice a user.
    let mut old3: Vec<Vec<bf16>> = Vec::new();
    for (table, query, bias) in &users3 {
        let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
        for _ in 0..2 {
            filler()
                .to_hbm::<Chip, m![Kv, G, D]>(&mut device.pdma)
                .output(&mut out)
                .await
                .map_err(io::Error::other)?;
            launch(
                super::qwen4_kvattn_decode::attend_rows_e3,
                (&mut *device, &key_pool, &value_pool, table, query, bias, &mut out),
            )
            .await
            .map_err(io::Error::other)?;
        }
        old3.push(
            out.to_host::<m![Kv, G, D]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec(),
        );
    }
    // The new kernel, four users a launch, twice, into the four outputs the e2 rows used.
    for _ in 0..2 {
        for out in [&mut out0, &mut out1, &mut out2, &mut out3] {
            filler()
                .to_hbm::<Chip, m![Kv, G, D]>(&mut device.pdma)
                .output(out)
                .await
                .map_err(io::Error::other)?;
        }
        launch(
            attend_users4_e3,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &users3[0].0, &users3[0].1, &users3[0].2,
                &users3[1].0, &users3[1].1, &users3[1].2,
                &users3[2].0, &users3[2].1, &users3[2].2,
                &users3[3].0, &users3[3].1, &users3[3].2,
                &mut out0, &mut out1, &mut out2, &mut out3,
            ),
        )
        .await
        .map_err(io::Error::other)?;
    }
    let mut new3: Vec<Vec<bf16>> = Vec::new();
    for out in [&out0, &out1, &out2, &out3] {
        new3.push(
            out.to_host::<m![Kv, G, D]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec(),
        );
    }

    for (u, (got, want)) in new3.iter().zip(&old3).enumerate() {
        report.push((
            format!("e3 user {u} values that differ of {total}"),
            bits(got, want) as f64,
        ));
    }
    report.push((
        "e3 non-finite".to_string(),
        new3.iter().map(|rows| nonfinite(rows) as f64).sum::<f64>(),
    ));
    report.push((
        "e3 users 0 and 1 equal values".to_string(),
        equal(&new3[0], &old3[1]) as f64,
    ));

    // A group of four `attend_rows_e3` launches, as the e2 rows time.
    let mut old3_outs: Vec<AttendedRows> = Vec::new();
    for _ in 0..4 {
        old3_outs.push(HbmTensor::alloc(device).map_err(io::Error::other)?);
    }
    let mut group3 = |device: &mut Device| {
        let mut submitted = Vec::with_capacity(4);
        for (u, (table, query, bias)) in users3.iter().enumerate() {
            submitted.push(
                launch(
                    super::qwen4_kvattn_decode::attend_rows_e3,
                    (&mut *device, &key_pool, &value_pool, table, query, bias, &mut old3_outs[u]),
                )
                .submit(),
            );
        }
        submitted
    };
    for work in group3(device) {
        work.await.map_err(io::Error::other)?;
    }
    let t = Instant::now();
    let mut submitted = Vec::with_capacity(4 * n);
    for _ in 0..n {
        submitted.extend(group3(device));
    }
    for work in submitted {
        work.await.map_err(io::Error::other)?;
    }
    report.push((
        "e3 four attend_rows_e3 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    // The one `attend_users4_e3` launch: its first not timed.
    let mut timed3 = |device: &mut Device| {
        launch(
            attend_users4_e3,
            (
                &mut *device,
                &key_pool,
                &value_pool,
                &users3[0].0, &users3[0].1, &users3[0].2,
                &users3[1].0, &users3[1].1, &users3[1].2,
                &users3[2].0, &users3[2].1, &users3[2].2,
                &users3[3].0, &users3[3].1, &users3[3].2,
                &mut out0, &mut out1, &mut out2, &mut out3,
            ),
        )
        .submit()
    };
    timed3(device).await.map_err(io::Error::other)?;
    let t = Instant::now();
    let mut submitted = Vec::with_capacity(n);
    for _ in 0..n {
        submitted.push(timed3(device));
    }
    for work in submitted {
        work.await.map_err(io::Error::other)?;
    }
    report.push((
        "e3 attend_users4_e3 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    Ok(report)
}