//! NemoChonk (Mistral 5)'s attention on real weights (innergate, 2026-12-29): front with the cache's append, the
//! heads over the cache, and back, chained for 16 users of 17 to 32 tokens, against the reference with an FP8 cache.
//!
//! The case comes from `furiosa/nemochonk/tools/attn_case.py` of our kernels repository, in the folder NEMO_ATTN.

use super::mistral5_attend::{PickedTable, Table2Kv, attend_mqa4_blocks, attend_mqa4_picked};
use super::mistral5_attn_ends::{self as ends, attn_back16, attn_front16};
use super::mistral5_engine::fetch;
use super::mistral5_gdp_block::{Read, Times, alloc, le, timed, upload};
use super::mistral5_index_front::{self as index, indexfront};
use super::mistral5_index_scores::{self as scores, index_scores16};
use super::mistral5_layer::{compare, floats, halves, other, read};
use super::mistral5_pick::Picker;
pub(super) use super::mistral5_pick::SEEN;
use super::mistral5_shared::RowsIn;
use super::qwen4_arena::tensor;
use super::qwen4_attn::{AttendedRows, Query};
use super::qwen4_hugebuf::HugeBuf;
use super::qwen4_kvattn_decode::Bias2;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use rayon::prelude::*;
use std::io;

const ROWS: usize = 16;
pub(super) const HIDDEN: usize = 3072;
pub(super) const HEADS: usize = 4096;
/// The first user's token; user `u`'s is `FIRST + u`.
const FIRST: usize = 16;
/// A cached key's or value's bytes, and those of the entries that a token attends to at most.
pub(super) const ENTRY: usize = 256;
pub(super) const ROOM: usize = SEEN * ENTRY;
/// An indexer key's bytes, its query's values, and the tokens of a user that a launch scores.
pub(super) const KEY: usize = 128;
pub(super) const QUERY: usize = 512;
const TILE: usize = 8192;
/// The users of a launch of the heads.
const TOGETHER: usize = 4;

pub(super) fn bytes(name: &str) -> io::Result<Vec<u8>> {
    let folder = std::env::var("NEMO_ATTN").map_err(|_| io::Error::other("NEMO_ATTN names no folder"))?;
    let path = std::path::Path::new(&folder).join(name);
    std::fs::read(&path).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}

/// Every user's cached entries before its token, from the file's row of entries.
fn pool(file: &[u8]) -> Vec<u8> {
    let mut pool = vec![0u8; ROWS * ROOM];
    for user in 0..ROWS {
        let cached = (FIRST + user) * ENTRY;
        pool[user * ROOM..][..cached].copy_from_slice(&file[..cached]);
    }
    pool
}

/// A block's weights on the chip.
pub(super) struct Attention {
    pub(super) query: HbmBuffer,
    pub(super) cache: HbmBuffer,
    pub(super) back: HbmBuffer,
    /// Chooses among more than [`SEEN`] tokens; `None` where a user has no room for more.
    pub(super) indexer: Option<Indexer>,
}

/// The indexer's weights as `indexfront` takes them.
pub(super) struct Indexer {
    pub(super) weights: HbmBuffer,
    pub(super) query_norm: [HbmBuffer; 2],
    pub(super) key_norm: [HbmBuffer; 2],
}

impl Indexer {
    async fn load(device: &mut Device, bytes: Read<'_>) -> io::Result<Self> {
        let values = |name: &str| -> io::Result<Vec<f32>> {
            Ok(halves(&bytes(name)?).into_iter().map(bf16::to_f32).collect())
        };
        let (scale, shift) = (values("indexer.q_input_norm.weight")?, values("indexer.q_input_norm.bias")?);
        let wide = values("indexer.wq_b.weight")?;
        // The queries' rows take the norm's scale; its shift and the mean's share become a sum a row.
        let mut rows: Vec<bf16> = Vec::with_capacity(1024 * HIDDEN);
        for row in wide.chunks_exact(HIDDEN) {
            rows.extend(row.iter().zip(&scale).map(|(w, s)| bf16::from_f32(w * s)));
        }
        let c0 = wide.chunks_exact(HIDDEN).map(|row| row.iter().zip(&shift).map(|(w, b)| f64::from(*w) * f64::from(*b)).sum::<f64>());
        let c0 = upload(device, le(c0.map(|c| c as f32))).await?;
        let c1 = rows.chunks_exact(HIDDEN).map(|row| row.iter().map(|w| f64::from(w.to_f32())).sum::<f64>() as f32);
        let c1 = upload(device, le(c1)).await?;
        rows.extend(halves(&bytes("indexer.wk.weight")?));
        for head in halves(&bytes("indexer.weights_proj.weight")?).chunks_exact(HIDDEN) {
            (0..8).for_each(|_| rows.extend_from_slice(head));
        }
        rows.resize(1024 * HIDDEN, bf16::from_f32(0.0));
        let rows = rows.into_iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
        let (kw, kb) = (values("indexer.k_norm.weight")?, values("indexer.k_norm.bias")?);
        Ok(Self {
            weights: upload(device, rows).await?,
            query_norm: [c0, c1],
            key_norm: [upload(device, le(kw)).await?, upload(device, le(kb)).await?],
        })
    }
}

/// What goes from kernel to kernel, and the tables of the users' fixed rooms; every block of a chip uses the same.
pub(super) struct Room {
    queries: HbmBuffer,
    attended: HbmBuffer,
    tables: Vec<Table2Kv>,
    pub(super) index: Option<IndexRoom>,
}

/// What the indexer's kernels hand on, and the host's work on their scores.
pub(super) struct IndexRoom {
    queries: HbmBuffer,
    weights: HbmBuffer,
    /// Where every tile's keys lie.
    tiles: Vec<scores::Tables>,
    /// The tiles' scores one after the other, [`SCORES`] bytes each.
    scores: HbmBuffer,
    /// Every row's list of entries, twice: a list a cluster.
    lists: HbmBuffer,
    /// The host's side of `scores` and of `lists`.
    moved: (HugeBuf, HugeBuf),
    pickers: Vec<(Picker, Vec<f32>, Vec<u32>)>,
    /// The first row's choices, block by block, for a check that wants them.
    pub(super) chosen: Option<Vec<Vec<u32>>>,
}

/// The bytes of a tile's scores, and of a row's lists.
const SCORES: usize = ROWS * TILE * 4;
const LISTS: usize = 2 * SEEN * 4;

impl Room {
    /// For users with room for `room` tokens each: [`SEEN`], or a multiple of [`TILE`].
    pub(super) async fn new(device: &mut Device, room: usize) -> io::Result<Self> {
        if room != SEEN && (room == 0 || room % TILE != 0 || ROWS * room * ENTRY > i32::MAX as usize + 1) {
            return Err(io::Error::other(format!("no room of {room} tokens a user: {SEEN}, or some {TILE}s up to 524288")));
        }
        let mut tables = Vec::new();
        for user in 0..ROWS {
            // [Kv, Ps, E2]: slice s takes blocks 2 s and 2 s + 1 of four entries, the same in both clusters.
            let table = (0..2).flat_map(|_| (0..512).map(|block| (user * room * ENTRY + block * 4 * ENTRY) as i32));
            tables.push(tensor(&upload(device, table.flat_map(i32::to_le_bytes).collect()).await?)?);
        }
        let mut index = None;
        if room > SEEN {
            let mut tiles = Vec::new();
            for first in (0..room).step_by(TILE) {
                // [a slice's 16 tokens, user]
                let table = (0..TILE / 16).flat_map(|run| (0..ROWS).map(move |user| ((user * room + first + run * 16) * KEY) as i32));
                tiles.push(tensor(&upload(device, table.flat_map(i32::to_le_bytes).collect()).await?)?);
            }
            index = Some(IndexRoom {
                queries: alloc(device, ROWS * QUERY * 2)?,
                weights: alloc(device, ROWS * 32 * 4)?,
                scores: alloc(device, tiles.len() * SCORES)?,
                lists: alloc(device, ROWS * LISTS)?,
                moved: (HugeBuf::new(tiles.len() * SCORES), HugeBuf::new(ROWS * LISTS)),
                tiles,
                pickers: (0..ROWS).map(|_| Default::default()).collect(),
                chosen: None,
            });
        }
        Ok(Self { queries: alloc(device, ROWS * HEADS * 4)?, attended: alloc(device, ROWS * HEADS * 2)?, tables, index })
    }
}

/// Where a step's tokens stand: every block of a chip uses the same.
pub(super) struct Positions {
    offsets: HbmBuffer,
    biases: Vec<Bias2>,
    /// The user whose tokens all 16 rows are; `None`: a row each of 16 users.
    user: Option<usize>,
    /// Every row's entries, the first and its own.
    entries: Vec<(usize, usize)>,
    /// Where the indexer's keys go.
    keys: HbmBuffer,
    /// A row's text is longer than its attention sees: all rows attend to a list of entries, `biases` go by the list.
    listed: bool,
}

impl Positions {
    /// User `u`'s token takes the entry `at[u]`, counted from 0, and sees the entries from `from[u]` up to its own.
    pub(super) async fn new(device: &mut Device, at: &[usize; ROWS], from: &[usize; ROWS], room: usize) -> io::Result<Self> {
        Self::of(device, at, from, None, room).await
    }

    /// Sixteen tokens of `user` from its `first`th on. The kernels treat them as 16 users' tokens: all are cached before
    /// any attends, and each sees the entries up to its own.
    pub(super) async fn prompt(device: &mut Device, user: usize, first: usize, room: usize) -> io::Result<Self> {
        Self::of(device, &std::array::from_fn(|row| first + row), &[0; ROWS], Some(user), room).await
    }

    async fn of(
        device: &mut Device,
        at: &[usize; ROWS],
        from: &[usize; ROWS],
        user: Option<usize>,
        room: usize,
    ) -> io::Result<Self> {
        if let Some(at) = at.iter().find(|&&at| at >= room) {
            return Err(io::Error::other(format!("token {at} is beyond a user's room of {room}")));
        }
        let listed = at.iter().any(|&at| at >= SEEN);
        let offsets = |size: usize| -> Vec<u8> {
            (at.iter().enumerate()).flat_map(|(row, at)| (((user.unwrap_or(row) * room + at) * size) as i32).to_le_bytes()).collect()
        };
        let (keys, offsets) = (upload(device, offsets(KEY)).await?, upload(device, offsets(ENTRY)).await?);
        let sees = |from: usize, at: usize, entry: usize| {
            let seen = if listed { entry <= at - from } else { (from..=at).contains(&entry) };
            if seen { 0f32 } else { -1e30 }
        };
        let visible = at.iter().zip(from).flat_map(|(&at, &from)| (0..2048).map(move |entry| sees(from, at, entry)));
        let all = upload(device, visible.flat_map(f32::to_le_bytes).collect()).await?;
        let mut biases = Vec::new();
        for row in 0..ROWS {
            biases.push(tensor(&all.alias(row * 2048 * 4..(row + 1) * 2048 * 4).map_err(other)?)?);
        }
        let entries = from.iter().copied().zip(at.iter().copied()).collect();
        Ok(Self { offsets, biases, user, entries, keys, listed })
    }
}

/// A block's cache of 16 users.
pub(super) struct Cache {
    pub(super) keys: HbmBuffer,
    pub(super) values: HbmBuffer,
    /// The indexer's keys, where a user has room for more than [`SEEN`] tokens.
    pub(super) index: Option<HbmBuffer>,
    /// The tokens a user has room for.
    pub(super) room: usize,
}

impl Cache {
    pub(super) async fn empty(device: &mut Device, room: usize) -> io::Result<Self> {
        let keys = upload(device, vec![0; ROWS * room * ENTRY]).await?;
        let values = upload(device, vec![0; ROWS * room * ENTRY]).await?;
        let index = if room > SEEN { Some(upload(device, vec![0; ROWS * room * KEY]).await?) } else { None };
        Ok(Self { keys, values, index, room })
    }
}

impl Attention {
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>, room: usize) -> io::Result<Self> {
        let indexer = if room > SEEN { Some(Indexer::load(device, bytes).await?) } else { None };
        let mut cache = bytes("wk.bf16")?;
        cache.extend(bytes("wv.bf16")?);
        Ok(Self {
            query: upload(device, bytes("wq.bf16")?).await?,
            cache: upload(device, cache).await?,
            back: upload(device, bytes("wo.bf16")?).await?,
            indexer,
        })
    }

    /// One token of each user: the normed rows to the block's result, their keys and values cached.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run(
        &self,
        device: &mut Device,
        room: &mut Room,
        cache: &mut Cache,
        positions: &Positions,
        rows: &HbmBuffer,
        out: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (wq, wkv): (ends::QueryW, ends::CacheW) = (tensor(&self.query)?, tensor(&self.cache)?);
        let (a, at): (RowsIn, ends::Offsets) = (tensor(rows)?, tensor(&positions.offsets)?);
        let mut q: ends::Queries = tensor(&room.queries)?;
        let args = (&mut *device, &wq, &wkv, &a, &at, &mut q, &mut cache.keys, &mut cache.values);
        timed!(times, "attention front", attn_front16, args);
        let picked = self.choose(device, room, cache, positions, rows, times).await?;

        for first in (0..ROWS).step_by(TOGETHER) {
            let (mut q, mut o): (Vec<Query>, Vec<AttendedRows>) = (Vec::new(), Vec::new());
            for user in first..first + TOGETHER {
                q.push(tensor(&room.queries.alias(user * HEADS * 4..(user + 1) * HEADS * 4).map_err(other)?)?);
                o.push(tensor(&room.attended.alias(user * HEADS * 2..(user + 1) * HEADS * 2).map_err(other)?)?);
            }
            let b = &positions.biases[first..];
            let [o0, o1, o2, o3] = &mut o[..] else { unreachable!() };
            if let Some(picked) = &picked {
                let t = &picked[first..];
                let args = (
                    &mut *device, &cache.keys, &cache.values, &t[0], &q[0], &b[0], &t[1], &q[1], &b[1], &t[2], &q[2],
                    &b[2], &t[3], &q[3], &b[3], o0, o1, o2, o3,
                );
                timed!(times, "attention heads, picked", attend_mqa4_picked, args);
                continue;
            }
            let t = |row: usize| &room.tables[positions.user.unwrap_or(first + row)];
            let args = (
                &mut *device, &cache.keys, &cache.values, t(0), &q[0], &b[0], t(1), &q[1], &b[1], t(2), &q[2], &b[2],
                t(3), &q[3], &b[3], o0, o1, o2, o3,
            );
            timed!(times, "attention heads", attend_mqa4_blocks, args);
        }

        let (o, wo): (ends::Attended, ends::BackW) = (tensor(&room.attended)?, tensor(&self.back)?);
        let mut y: ends::RowsOut = tensor(out)?;
        timed!(times, "attention back", attn_back16, (&mut *device, &o, &wo, &mut y));
        Ok(())
    }

    /// Caches the rows' indexer keys and, where a text is longer than [`SEEN`] tokens, every row's list of the entries it
    /// attends to: the best by the indexer's scores, its own among those scored.
    async fn choose(
        &self,
        device: &mut Device,
        room: &mut Room,
        cache: &mut Cache,
        positions: &Positions,
        rows: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<Option<Vec<PickedTable>>> {
        let (Some(indexer), Some(index), Some(keys)) = (&self.indexer, &mut room.index, &mut cache.index) else {
            return Ok(None);
        };
        let (p, a): (index::Proj, index::RowsIn) = (tensor(&indexer.weights)?, tensor(rows)?);
        let [c0, c1] = &indexer.query_norm;
        let [kw, kb] = &indexer.key_norm;
        let (c0, c1): (index::Coef, index::Coef) = (tensor(c0)?, tensor(c1)?);
        let (kw, kb): (index::KeyCoef, index::KeyCoef) = (tensor(kw)?, tensor(kb)?);
        let at: index::Offsets = tensor(&positions.keys)?;
        let (mut q, mut w): (index::Query, index::HeadWeights) = (tensor(&index.queries)?, tensor(&index.weights)?);
        timed!(times, "indexer front", indexfront, (&mut *device, &p, &a, &c0, &c1, &kw, &kb, &at, &mut q, &mut w, &mut *keys));
        if !positions.listed {
            return Ok(None);
        }

        let last = positions.entries.iter().map(|&(_, at)| at).max().unwrap_or(0);
        let tiles = &index.tiles[..=last / TILE];
        let (q, w): (scores::Queries, scores::Weights) = (tensor(&index.queries)?, tensor(&index.weights)?);
        for (at, table) in tiles.iter().enumerate() {
            let mut out: scores::Scores = tensor(&index.scores.alias(at * SCORES..(at + 1) * SCORES).map_err(other)?)?;
            timed!(times, "indexer scores", index_scores16, (&mut *device, &*keys, table, &q, &w, &mut out));
        }
        times.finish().await?;
        let started = std::time::Instant::now();
        let size = tiles.len() * SCORES;
        let (found, lists) = &mut index.moved;
        fetch(device, vec![(&index.scores, 0..size)], &mut found[..size]).await?;
        // SAFETY: any bits are an `f32`; the memory is a page's start or a `Vec`'s, and what is not aligned is refused.
        let (before, found, _) = unsafe { found[..size].align_to::<f32>() };
        if !before.is_empty() {
            return Err(io::Error::other("the scores' memory is not aligned"));
        }
        times.push(("indexer scores to the host", started.elapsed().as_secs_f64() * 1e6));
        let started = std::time::Instant::now();
        (lists.par_chunks_exact_mut(LISTS).zip(&mut index.pickers).zip(&positions.entries).enumerate()).for_each(
            |(row, ((lists, (picker, scores, places)), &(from, at)))| {
                // [tile, a slice's 16 tokens, row, token]
                scores.clear();
                for run in 0..=at / 16 {
                    let of = &found[(run * ROWS + row) * 16..][..16];
                    scores.extend_from_slice(of);
                }
                picker.pick(&[&scores[from..=at]], places);
                let base = positions.user.unwrap_or(row) * cache.room;
                let (one, other) = lists.split_at_mut(LISTS / 2);
                for (i, to) in one.chunks_exact_mut(4).enumerate() {
                    // The rest of a short list is hidden, and must be readable.
                    let place = places.get(i).map_or(0, |&place| from + place as usize);
                    to.copy_from_slice(&(((base + place) * ENTRY) as i32).to_le_bytes());
                }
                other.copy_from_slice(one);
            },
        );
        times.push(("host's choice of entries", started.elapsed().as_secs_f64() * 1e6));
        if let Some(chosen) = &mut index.chosen {
            chosen.push(index.pickers[0].2.clone());
        }
        let started = std::time::Instant::now();
        // The launches that read the last block's lists are done: `finish` awaited them.
        device.pdma.to_hbm(vec![(&lists[..], index.lists.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
        let tables = (0..ROWS).map(|row| tensor(&index.lists.alias(row * LISTS..(row + 1) * LISTS).map_err(other)?));
        let tables = tables.collect::<io::Result<_>>()?;
        times.push(("lists to the chip", started.elapsed().as_secs_f64() * 1e6));
        Ok(Some(tables))
    }
}

/// The attention ten times from the same cache: the last time's values and the median microseconds of times 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let attention = Attention::load(device, &bytes, SEEN).await?;
    let rows = upload(device, bytes("a.bf16")?).await?;
    let positions = Positions::new(device, &std::array::from_fn(|user| FIRST + user), &[0; ROWS], SEEN).await?;
    let (keys, values) = (bytes("keys.f8")?, bytes("values.f8")?);
    let mut room = Room::new(device, SEEN).await?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let mut us: [Vec<f64>; 3] = Default::default();
    let mut cache = Cache::empty(device, SEEN).await?;
    for _ in 0..10 {
        cache = Cache { keys: upload(device, pool(&keys)).await?, values: upload(device, pool(&values)).await?, ..cache };
        let mut times = Times::new();
        attention.run(device, &mut room, &mut cache, &positions, &rows, &out, &mut times).await?;
        let times = times.spans;
        us[0].push(times[0].1);
        us[1].push(times[1..5].iter().map(|(_, time)| time).sum());
        us[2].push(times[5].1);
    }
    let pools = [("keys", cache.keys), ("values", cache.values)];
    let (queries, attended) = (&room.queries, &room.attended);

    let mut report = Vec::new();
    let want = |name: &str| bytes(name).map(|b| floats(&b));
    let wide = |b: Vec<u8>| halves(&b).into_iter().map(bf16::to_f32).collect::<Vec<f32>>();
    compare(&mut report, "queries", &floats(&read(device, queries).await?), &want("want_q")?, HEADS);
    for ((name, got), file) in pools.iter().zip([&keys, &values]) {
        let got = read(device, got).await?;
        // The entry each user added, and all others, which must stay as they were.
        let (mut own, mut others) = (0, 0);
        for (user, (got, before)) in got.chunks_exact(ROOM).zip(pool(file).chunks_exact(ROOM)).enumerate() {
            let at = (FIRST + user) * ENTRY;
            own += got[at..at + ENTRY].iter().zip(&file[at..at + ENTRY]).filter(|(g, w)| g != w).count();
            others += got.iter().zip(before).enumerate().filter(|(i, (g, w))| i / ENTRY != at / ENTRY && g != w).count();
        }
        report.push((format!("{name} added that differ (of 4096)"), own as f64));
        report.push((format!("{name} beside them changed"), others as f64));
    }
    compare(&mut report, "heads' output", &wide(read(device, attended).await?), &want("want_o")?, HEADS);
    compare(&mut report, "result", &wide(read(device, &out).await?), &want("want_y")?, HIDDEN);
    for (what, times) in ["front", "heads, 4 launches", "back"].iter().zip(&mut us) {
        times.remove(0);
        times.sort_by(f64::total_cmp);
        report.push((format!("us, {what}"), times[times.len() / 2]));
    }
    Ok(report)
}
