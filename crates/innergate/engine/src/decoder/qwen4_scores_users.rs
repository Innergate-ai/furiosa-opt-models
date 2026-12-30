//! Four users' one-row decode indexer scores in one launch (innergate).
//!
//! [`super::qwen4_index_score::index_scores1`] scores one user's tile of 1,024 block keys a
//! launch: 24.4 us each, about 75% of it transfers, and 4.5 us between launches; a step of 16
//! users with two tiles a user is 32 launches. This takes the same kernel's operations over four
//! users' separate buffers in one launch, with user i+1's gather and query load written after
//! user i's passes, so their transfers run under user i's last passes, and the stores after every
//! pass, so no store (a computed DMA) holds back a load in the in-order DMA queue.
//!
//! Every value equals four one-user [`super::qwen4_index_score::index_scores1`] launches: the
//! gather, the query load, the four heads' ReLU'd dot products summed and the division are
//! `index_scores1`'s, in their order (the helpers are `index_scores1`'s own), and only their
//! placement across the four users moves. [`scores_users_check`] checks the bits.

use super::qwen4_index_score::{
    add, index_scores1, positive, query1, BLOCK_SCALE, Chip, Cl, Dim, Dots, Gathered, GatherSlices,
    Heads, One, PageBlocks, PageOffsets, PagePayload, Queries, R1, Scores1, TilePages,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::sync::OnceLock;

/// Whether four users' score tiles take one launch ([`index_scores1x4`]) instead of one a user.
/// `QWEN4_SCORES_USERS=0` keeps the one-user launches. Read once, as
/// [`super::qwen4_attend_users::attend_users`] does.
pub fn scores_users() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SCORES_USERS").map_or(true, |v| v != "0"))
}

/// One user's keys gathered to DM, as [`super::qwen4_index_score::index_scores1`]'s first
/// statement.
fn gather_user(device: &mut Device, pool: &HbmBuffer, offsets: &PageOffsets) -> Gathered {
    HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma)
}

/// One user's query to DM, as [`super::qwen4_index_score::index_scores1`]'s second statement.
fn query_user(
    device: &mut Device,
    query: &Queries<R1>,
) -> DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]> {
    query
        .view()
        .tile::<m![R1], 1, m![R1 = 1 # 1, Heads, Dim]>(0)
        .to_dm(&mut device.tdma)
}

/// One user's loads, as [`super::qwen4_index_score::index_scores1`]'s first two statements: the
/// tile's keys gathered to DM and the one-row query to DM. Written after the previous user's
/// passes, so their transfers run under those passes; the keys are consumed by this user's
/// [`score_passes`] before the next user's loads, so one user's sits in DM at a time.
fn load_user(
    device: &mut Device,
    pool: &HbmBuffer,
    offsets: &PageOffsets,
    query: &Queries<R1>,
) -> (Gathered, DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]>) {
    let gathered = gather_user(device, pool, offsets);
    let queries = query_user(device, query);
    (gathered, queries)
}

/// One user's passes: the four heads' ReLU'd dot products summed and divided by `BLOCK_SCALE`,
/// exactly [`super::qwen4_index_score::index_scores1`]'s passes after its two loads, in their
/// order (its own [`query1`], [`positive`] and [`add`]). The store is left to the caller, so the
/// result stays in DM for the next user's loads to run under.
fn score_passes(
    device: &mut Device,
    gathered: &Gathered,
    queries: &DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]>,
) -> Dots {
    let q0 = query1(device, queries, 0);
    let mut sum = positive(device, gathered, &q0);
    let q1 = query1(device, queries, 1);
    let term = positive(device, gathered, &q1);
    sum = add(device, &sum, &term);
    let q2 = query1(device, queries, 2);
    let term = positive(device, gathered, &q2);
    sum = add(device, &sum, &term);
    let q3 = query1(device, queries, 3);
    let term = positive(device, gathered, &q3);
    sum = add(device, &sum, &term);
    let scaled: Dots = device
        .main
        .begin(sum.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    scaled
}

/// [`super::qwen4_index_score::index_scores1`] for four users with separate buffers: user i+1's
/// gather and query load after user i's passes, so their transfers run under user i's last pass
/// (a gather runs beside only the one pass queued before it, and a pass waits for every DMA
/// written before it); the stores after every pass, so no store holds back a load in the in-order
/// DMA queue. The operations are `index_scores1`'s in their order, so every value equals the
/// one-user kernel's.
#[allow(clippy::too_many_arguments)]
#[device(chip = 1)]
pub fn index_scores1x4(
    device: &mut Device,
    pool: &HbmBuffer,
    query0: &Queries<R1>,
    offsets0: &PageOffsets,
    query1: &Queries<R1>,
    offsets1: &PageOffsets,
    query2: &Queries<R1>,
    offsets2: &PageOffsets,
    query3: &Queries<R1>,
    offsets3: &PageOffsets,
    out0: &mut Scores1,
    out1: &mut Scores1,
    out2: &mut Scores1,
    out3: &mut Scores1,
) {
    let (gathered0, queries0) = load_user(device, pool, offsets0, query0);
    let scaled0 = score_passes(device, &gathered0, &queries0);
    let (gathered1, queries1) = load_user(device, pool, offsets1, query1);
    let scaled1 = score_passes(device, &gathered1, &queries1);
    let (gathered2, queries2) = load_user(device, pool, offsets2, query2);
    let scaled2 = score_passes(device, &gathered2, &queries2);
    let (gathered3, queries3) = load_user(device, pool, offsets3, query3);
    let scaled3 = score_passes(device, &gathered3, &queries3);
    scaled0.view().to_hbm_view(&mut device.tdma, out0.view_mut());
    scaled1.view().to_hbm_view(&mut device.tdma, out1.view_mut());
    scaled2.view().to_hbm_view(&mut device.tdma, out2.view_mut());
    scaled3.view().to_hbm_view(&mut device.tdma, out3.view_mut());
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

/// [`index_scores1x4`] against four [`super::qwen4_index_score::index_scores1`] launches on random
/// keys, four different queries and page tables, every output prefilled with 0xff bytes and every
/// kernel run twice (the first launch of an image can miscompute). The report carries, per user,
/// the score values that differ of the 1024 — the first of each block's eight padded values; the
/// padding is the kernel's and the host ignores it (as [`super::qwen4_index_score::IndexScores::run`
/// does with its `step_by(8)`), so it is not compared — the non-finite count, the equal values of
/// user 0's new output against user 1's old one (small: the users' queries and tables differ, so
/// few values coincide), and the microseconds a group of four `index_scores1` launches and the one
/// `index_scores1x4` launch take (n submitted together and awaited, the first launch of each not
/// timed).
pub async fn scores_users_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
    // 1024 pages of random BF16 block keys, as scores16_check's pool; every offset below stays
    // inside it.
    const PAGES: usize = 1024;
    const PAGE_BYTES: usize = PageBlocks::SIZE * Dim::SIZE * 2;
    let pool = HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?;
    let block_keys: Vec<u8> = (0..PAGES * PageBlocks::SIZE * Dim::SIZE)
        .map(|_| bf16::from_f32(2.0 * unit(next()) - 1.0))
        .flat_map(|k| k.to_bits().to_le_bytes())
        .collect();
    {
        let mut pool_view = pool.alias(..).map_err(io::Error::other)?;
        let target = pool_view.slice_mut(0, ..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![(block_keys.as_slice(), target)])
            .await
            .map_err(io::Error::other)?;
    }
    // Four different queries and four different page tables.
    let mut users = Vec::new();
    for _ in 0..4 {
        let query: Vec<f32> = (0..Heads::SIZE * Dim::SIZE)
            .map(|_| 0.4 * unit(next()) - 0.2)
            .collect();
        let offsets: Vec<i32> = (0..TilePages::SIZE)
            .map(|_| (next() as usize % PAGES) as i32 * PAGE_BYTES as i32)
            .collect();
        let query: Queries<R1> = upload(device, query).await?;
        let offsets: PageOffsets = upload(device, offsets).await?;
        users.push((query, offsets));
    }

    let bits = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let equal = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() == y.to_bits())
            .count()
    };
    let nonfinite = |rows: &[f32]| rows.iter().filter(|v| !v.is_finite()).count();
    let filler = || -> HostTensor<f32, m![TilePages, PageBlocks, 1 # 8]> {
        HostTensor::from_vec(vec![
            f32::from_bits(0xffff_ffff);
            TilePages::SIZE * PageBlocks::SIZE * 8
        ])
    };

    // The old kernel, one user a launch, twice a user, into four outputs.
    let mut old_outs: Vec<Scores1> = Vec::new();
    for _ in 0..4 {
        old_outs.push(HbmTensor::alloc(device).map_err(io::Error::other)?);
    }
    let mut old: Vec<Vec<f32>> = Vec::new();
    for (u, (query, offsets)) in users.iter().enumerate() {
        for _ in 0..2 {
            filler()
                .to_hbm::<Chip, m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                .output(&mut old_outs[u])
                .await
                .map_err(io::Error::other)?;
            launch(index_scores1, (&mut *device, query, &pool, offsets))
                .output(&mut old_outs[u])
                .await
                .map_err(io::Error::other)?;
        }
        old.push(
            old_outs[u]
                .to_host::<m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
                .into_iter()
                .step_by(8)
                .collect(),
        );
    }
    // The new kernel, four users a launch, twice, into four named outputs: the launch takes all
    // four at once, and only separate places can be borrowed together.
    let mut out0: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out1: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out2: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut out3: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
    for _ in 0..2 {
        for out in [&mut out0, &mut out1, &mut out2, &mut out3] {
            filler()
                .to_hbm::<Chip, m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                .output(out)
                .await
                .map_err(io::Error::other)?;
        }
        launch(
            index_scores1x4,
            (
                &mut *device,
                &pool,
                &users[0].0, &users[0].1,
                &users[1].0, &users[1].1,
                &users[2].0, &users[2].1,
                &users[3].0, &users[3].1,
                &mut out0, &mut out1, &mut out2, &mut out3,
            ),
        )
        .await
        .map_err(io::Error::other)?;
    }
    let mut new: Vec<Vec<f32>> = Vec::new();
    for out in [&out0, &out1, &out2, &out3] {
        new.push(
            out.to_host::<m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
                .into_iter()
                .step_by(8)
                .collect(),
        );
    }

    let mut report = Vec::new();
    for (u, (got, want)) in new.iter().zip(&old).enumerate() {
        report.push((
            format!("user {u} values that differ of {}", got.len()),
            bits(got, want) as f64,
        ));
    }
    report.push((
        "non-finite".to_string(),
        new.iter().map(|rows| nonfinite(rows) as f64).sum::<f64>(),
    ));
    // The check must be able to fail: user 0's new output against user 1's old one shares few
    // values, the users' queries and tables differing.
    report.push((
        "users 0 and 1 equal values".to_string(),
        equal(&new[0], &old[1]) as f64,
    ));

    // A group of four `index_scores1` launches, as the rows time: one group not timed, then n
    // groups submitted together and awaited.
    let mut group = |device: &mut Device| {
        let mut submitted = Vec::with_capacity(4);
        for (u, (query, offsets)) in users.iter().enumerate() {
            submitted.push(
                launch(index_scores1, (&mut *device, query, &pool, offsets))
                    .output(&mut old_outs[u])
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
        "four index_scores1 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    // The one `index_scores1x4` launch: its first not timed.
    let mut timed = |device: &mut Device| {
        launch(
            index_scores1x4,
            (
                &mut *device,
                &pool,
                &users[0].0, &users[0].1,
                &users[1].0, &users[1].1,
                &users[2].0, &users[2].1,
                &users[3].0, &users[3].1,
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
        "index_scores1x4 us".to_string(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    Ok(report)
}