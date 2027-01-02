//! NemoChonk (Mistral 5)'s attention on real weights (innergate, 2026-12-29): front with the cache's append, the
//! heads over the cache, and back, chained for 16 users of 17 to 32 tokens, against the reference with an FP8 cache.
//!
//! The case comes from `furiosa/nemochonk/tools/attn_case.py` of our kernels repository, in the folder NEMO_ATTN.

use super::mistral5_attend::{PickedTable, Table2Kv, attend_mqa4_picked};
use super::mistral5_attend_together::attend_mqa4_together;
use super::mistral5_attn_ends::{self as ends, attn_back16, attn_front16};
use super::mistral5_engine::fetch;
use super::mistral5_gdp_block::{Read, Times, alloc, le, sixty_fourths, timed, upload};
use super::mistral5_index_front::{self as index, indexfront};
use super::mistral5_attn_turn::attn_turn16;
use super::mistral5_gdp_block::Ends;
use super::mistral5_wide::{RowsHidden, RowsWide, Written};
use super::mistral5_index_scores::{self as scores, index_scores_slots};
use super::mistral5_layer::{compare, floats, halves, other, read};
use super::mistral5_pages::{self as pages, PAGE};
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
/// How many of the latest tokens a row sees in a ring, its own among them: the rest of the page may be written over
/// by the other 15 rows of a launch.
#[allow(dead_code)]
pub(super) const RING: usize = PAGE - ROWS; // 2032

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
    /// Chooses among more than [`SEEN`] tokens; a check of short texts has none.
    pub(super) indexer: Option<Indexer>,
}

/// The indexer's weights as `indexfront` takes them.
pub(super) struct Indexer {
    pub(super) weights: HbmBuffer,
    pub(super) query_norm: [HbmBuffer; 2],
    pub(super) key_norm: [HbmBuffer; 2],
}

impl Indexer {
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>) -> io::Result<Self> {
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

/// What goes from kernel to kernel, and every page's table; every block of a chip uses the same.
pub(super) struct Room {
    queries: HbmBuffer,
    attended: HbmBuffer,
    /// The rows that are somebody's: the heads run for these alone, four a launch whichever they are. The others'
    /// `attended` is 0, what [`Room::only`] sees to.
    pub(super) live: [bool; ROWS],
    /// Where the heads' launch of fewer than four live rows leaves the others' results.
    waste: HbmBuffer,
    tables: Vec<Table2Kv>,
    pub(super) index: IndexRoom,
}

/// What the indexer's kernels hand on, and the host's work on their scores.
pub(super) struct IndexRoom {
    queries: HbmBuffer,
    weights: HbmBuffer,
    /// Of every group the launches of the scores: a launch's tiles, and the tables that say so.
    tiles: Vec<Vec<(Vec<Tile>, scores::Tables, scores::QueryTable, scores::WeightTable)>>,
    /// The launches' scores one after the other, [`SCORES`] bytes each; as many as were wanted at most.
    scores: HbmBuffer,
    /// Every row's list of entries, twice: a list a cluster.
    lists: HbmBuffer,
    /// The host's side of `scores` and of `lists`.
    moved: (HugeBuf, HugeBuf),
    pickers: Vec<(Picker, Vec<f32>, Vec<u32>)>,
    /// The first row's choices, block by block, for a check that wants them.
    pub(super) chosen: Option<Vec<Vec<u32>>>,
}

/// A row's tile of keys by the pages it lies in.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tile {
    row: usize,
    pages: [u32; TILE / PAGE],
}

/// The tiles of the rows whose texts are longer than they see, one row's after the other, [`ROWS`] to a launch: what a
/// launch takes does not depend on whose tiles they are. And the number of every row's first.
fn tiles(held: &[Vec<u32>], entries: &[(usize, usize)]) -> (Vec<Vec<Tile>>, Vec<usize>) {
    let (mut all, mut firsts) = (Vec::new(), Vec::new());
    for (row, (held, &(from, at))) in held.iter().zip(entries).enumerate() {
        firsts.push(all.len());
        if at + 1 > from + SEEN {
            // Page 0 where a row has no more: its scores are not looked at.
            let page = |tile: usize, i: usize| held.get(tile * (TILE / PAGE) + i).copied().unwrap_or(0);
            all.extend((0..=at / TILE).map(|tile| Tile { row, pages: std::array::from_fn(|i| page(tile, i)) }));
        }
    }
    (all.chunks(ROWS).map(<[Tile]>::to_vec).collect(), firsts)
}

/// The bytes of a launch's scores, and of a row's lists.
const SCORES: usize = ROWS * TILE * 4;
const LISTS: usize = 2 * SEEN * 4;
/// Pages of a pool at most: a gather's offsets are bytes in 32 bits.
const MOST_PAGES: usize = (i32::MAX as usize + 1) / (PAGE * ENTRY);

impl IndexRoom {
    /// Makes the tables and the room for a group's launches.
    async fn ready(&mut self, device: &mut Device, group: usize, launches: &[Vec<Tile>]) -> io::Result<()> {
        if self.tiles.len() <= group {
            self.tiles.resize_with(group + 1, Vec::new);
        }
        for (at, of) in launches.iter().enumerate() {
            if self.tiles[group].get(at).is_some_and(|known| known.0 == *of) {
                continue;
            }
            let of = |slot: usize| of.get(slot).copied().unwrap_or_default();
            // [a slice's 16 tokens, slot]
            let mut table = Vec::with_capacity(TILE / 16 * ROWS * 4);
            for first in (0..TILE).step_by(16) {
                for slot in 0..ROWS {
                    let entry = of(slot).pages[first / PAGE] as usize * PAGE + first % PAGE;
                    table.extend_from_slice(&((entry * KEY) as i32).to_le_bytes());
                }
            }
            let bytes = |values: Vec<i32>| values.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<u8>>();
            let (queries, weights) = scores::slot_tables(&std::array::from_fn(|slot| of(slot).row));
            let (keys, queries) = (tensor(&upload(device, table).await?)?, tensor(&upload(device, bytes(queries)).await?)?);
            let table = (launches[at].clone(), keys, queries, tensor(&upload(device, bytes(weights)).await?)?);
            if at < self.tiles[group].len() {
                self.tiles[group][at] = table;
            } else {
                self.tiles[group].push(table);
            }
        }
        let count = launches.len();
        if self.moved.0.len() < count * SCORES {
            let size = (count * SCORES).next_power_of_two();
            (self.scores, self.moved.0) = (alloc(device, size)?, HugeBuf::new(size));
        }
        Ok(())
    }
}

impl Room {
    /// For pools of `count` pages.
    pub(super) async fn new(device: &mut Device, count: usize) -> io::Result<Self> {
        if count == 0 || count > MOST_PAGES {
            return Err(io::Error::other(format!("a pool of {count} pages: 1 to {MOST_PAGES} have offsets of 32 bits")));
        }
        let mut tables = Vec::new();
        for page in 0..count {
            // [Kv, Ps, E2]: slice s takes blocks 2 s and 2 s + 1 of four entries, the same in both clusters.
            let table = (0..2).flat_map(|_| (0..512).map(|block| ((page * PAGE + block * 4) * ENTRY) as i32));
            tables.push(tensor(&upload(device, table.flat_map(i32::to_le_bytes).collect()).await?)?);
        }
        let index = IndexRoom {
            queries: alloc(device, ROWS * QUERY * 2)?,
            weights: alloc(device, ROWS * 32 * 4)?,
            scores: alloc(device, SCORES)?,
            lists: alloc(device, ROWS * LISTS)?,
            moved: (HugeBuf::new(SCORES), HugeBuf::new(ROWS * LISTS)),
            tiles: Vec::new(),
            pickers: (0..ROWS).map(|_| Default::default()).collect(),
            chosen: None,
        };
        Ok(Self {
            queries: alloc(device, ROWS * HEADS * 4)?,
            attended: alloc(device, ROWS * HEADS * 2)?,
            live: [true; ROWS],
            waste: alloc(device, (TOGETHER - 1) * HEADS * 2)?,
            tables,
            index,
        })
    }

    /// From here on only the `live` rows are somebody's. No launch may be under way that uses the room.
    pub(super) async fn only(&mut self, device: &mut Device, live: &[bool; ROWS]) -> io::Result<()> {
        let zeros = [0u8; HEADS * 2];
        for row in (0..ROWS).filter(|&row| self.live[row] && !live[row]) {
            let mut to = self.attended.alias(row * HEADS * 2..(row + 1) * HEADS * 2).map_err(other)?;
            device.pdma.to_hbm(vec![(&zeros[..], to.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
        }
        self.live = *live;
        Ok(())
    }

    /// The heads' launches: a live row at each place, and where its result goes, `None` for the waste.
    fn launches(&self) -> Vec<[(usize, Option<usize>); TOGETHER]> {
        launches(&self.live)
    }
}

/// The live rows by [`TOGETHER`]; the places after the last take its row again and give their results to nobody.
fn launches(live: &[bool; ROWS]) -> Vec<[(usize, Option<usize>); TOGETHER]> {
    let rows: Vec<usize> = (0..ROWS).filter(|&row| live[row]).collect();
    let place = |rows: &[usize], at: usize| rows.get(at).map_or((rows[rows.len() - 1], None), |&row| (row, Some(row)));
    rows.chunks(TOGETHER).map(|rows| std::array::from_fn(|at| place(rows, at))).collect()
}

/// Where a step's tokens stand: every block of a chip uses the same.
pub(super) struct Positions {
    offsets: HbmBuffer,
    biases: Vec<Bias2>,
    /// Every row's user's pages, and the group that they are.
    held: Vec<Vec<u32>>,
    group: usize,
    /// Every row's entries, the first and its own.
    entries: Vec<(usize, usize)>,
    /// Where the indexer's keys go.
    keys: HbmBuffer,
    /// A row's text is longer than its attention sees: all rows attend to a list of entries, `biases` go by the list.
    listed: bool,
}

/// The biases of what the attention sees, as they go to the chip: ROWS rows of 2048 FP32 values, little endian,
/// 0.0 where an entry is seen and -1e30 elsewhere. Seen: with `listed`, entry `at - from` or before; else `from` to `at`.
fn masks(at: &[usize; ROWS], from: &[usize; ROWS], listed: bool) -> Vec<u8> {
    let mut all = (-1e30f32).to_le_bytes().repeat(ROWS * 2048);
    for (row, (&at, &from)) in at.iter().zip(from).enumerate() {
        // The entries seen, within what a row holds: `listed` counts back from the token, else from `from`.
        let (first, last) = if listed { (0, at.saturating_sub(from)) } else { (from, at) };
        let last = last.min(2047);
        if first <= last {
            all[row * 2048 * 4 + first * 4..][..(last - first + 1) * 4].fill(0);
        }
    }
    all
}

/// The biases of a ring of the user's latest tokens: as [`masks`]'s, but a row sees the tokens `max(0, at + 1 - RING)`
/// to `at`, its own among them, and token `n` lies in entry `n % PAGE`: 0.0 there and -1e30 elsewhere.
#[allow(dead_code)]
fn ring_masks(at: &[usize; ROWS]) -> Vec<u8> {
    let mut all = (-1e30f32).to_le_bytes().repeat(ROWS * 2048);
    for (row, &at) in at.iter().enumerate() {
        // The window's tokens, each in its entry; a large at only wraps the entries.
        for n in at.saturating_add(1).saturating_sub(RING)..=at {
            all[row * 2048 * 4 + (n % PAGE) * 4..][..4].fill(0);
        }
    }
    all
}

impl Positions {
    /// Sixteen tokens of the user with `pages` from its `first`th on. The kernels treat them as 16 users' tokens: all are
    /// cached before any attends, and each sees the entries up to its own.
    pub(super) async fn prompt(device: &mut Device, pages: &[u32], first: usize) -> io::Result<Self> {
        Self::new(device, &std::array::from_fn(|row| first + row), &[0; ROWS], vec![pages.to_vec(); ROWS], 0).await
    }

    /// Row `u`'s token takes the entry `at[u]` of the pages `held[u]`, counted from 0, and sees the entries from `from[u]`
    /// up to its own. `group` tells the callers with other pages apart.
    pub(super) async fn new(
        device: &mut Device,
        at: &[usize; ROWS],
        from: &[usize; ROWS],
        held: Vec<Vec<u32>>,
        group: usize,
    ) -> io::Result<Self> {
        if let Some(row) = (0..ROWS).find(|&row| at[row] >= held[row].len() * PAGE) {
            return Err(io::Error::other(format!("entry {} of row {row} is beyond its {} pages", at[row], held[row].len())));
        }
        let listed = at.iter().any(|&at| at >= SEEN);
        let offsets = |size: usize| -> Vec<u8> {
            at.iter().zip(&held).flat_map(|(&at, held)| ((pages::entry(held, at) * size) as i32).to_le_bytes()).collect()
        };
        let (key_bytes, offset_bytes, all_bytes) = (offsets(KEY), offsets(ENTRY), masks(at, from, listed));
        let (keys, offsets, biases) = place(device, &key_bytes, &offset_bytes, &all_bytes).await?;
        let entries = from.iter().copied().zip(at.iter().copied()).collect();
        Ok(Self { offsets, biases, held, group, entries, keys, listed })
    }

    /// Row `r`'s token is its user's `at[r]`th, counted from 0, and goes to entry `at[r] % PAGE` of the single page
    /// `page[r]`: the attention has no position encoding, so the order of the entries in the page does not matter, and
    /// the page is a ring of the user's latest [`RING`] tokens. A large `at` is no error: the entry wraps.
    #[allow(dead_code)]
    pub(super) async fn ring(device: &mut Device, at: &[usize; ROWS], page: &[u32; ROWS]) -> io::Result<Self> {
        let held: Vec<Vec<u32>> = page.iter().map(|&p| vec![p]).collect();
        let offsets = |size: usize| -> Vec<u8> {
            held.iter().zip(at).flat_map(|(held, &at)| ((pages::entry(held, at % PAGE) * size) as i32).to_le_bytes()).collect()
        };
        let (key_bytes, offset_bytes, all_bytes) = (offsets(KEY), offsets(ENTRY), ring_masks(at));
        let (keys, offsets, biases) = place(device, &key_bytes, &offset_bytes, &all_bytes).await?;
        let entries = at.iter().map(|&at| (0, at % PAGE)).collect();
        Ok(Self { offsets, biases, held, group: 0, entries, keys, listed: false })
    }
}

/// The offsets and the biases on the chip: the keys' and the offsets' buffers, and one tensor of 2048 biases per row.
async fn place(
    device: &mut Device,
    key_bytes: &[u8],
    offset_bytes: &[u8],
    all_bytes: &[u8],
) -> io::Result<(HbmBuffer, HbmBuffer, Vec<Bias2>)> {
    let (mut keys, mut offsets, mut all) = (
        alloc(device, key_bytes.len())?,
        alloc(device, offset_bytes.len())?,
        alloc(device, all_bytes.len())?,
    );
    let pairs = vec![
        (key_bytes, keys.slice_mut(0, ..).map_err(other)?),
        (offset_bytes, offsets.slice_mut(0, ..).map_err(other)?),
        (all_bytes, all.slice_mut(0, ..).map_err(other)?),
    ];
    device.pdma.to_hbm(pairs).await.map_err(other)?;
    let mut biases = Vec::new();
    for row in 0..ROWS {
        biases.push(tensor(&all.alias(row * 2048 * 4..(row + 1) * 2048 * 4).map_err(other)?)?);
    }
    Ok((keys, offsets, biases))
}

/// A block's pools of pages, which [`super::mistral5_pages`] gives to the users.
pub(super) struct Cache {
    pub(super) keys: HbmBuffer,
    pub(super) values: HbmBuffer,
    /// The indexer's keys.
    pub(super) index: HbmBuffer,
}

impl Cache {
    /// Zeros: what a kernel reads and hides must still be numbers.
    pub(super) async fn empty(device: &mut Device, count: usize) -> io::Result<Self> {
        let keys = upload(device, vec![0; count * PAGE * ENTRY]).await?;
        let values = upload(device, vec![0; count * PAGE * ENTRY]).await?;
        Ok(Self { keys, values, index: upload(device, vec![0; count * PAGE * KEY]).await? })
    }
}

impl Attention {
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>, indexer: Option<Indexer>) -> io::Result<Self> {
        let mut cache = bytes("wk.bf16")?;
        cache.extend(bytes("wv.bf16")?);
        Ok(Self {
            query: upload(device, sixty_fourths(&bytes("wq.bf16")?)?).await?,
            cache: upload(device, cache).await?,
            back: upload(device, sixty_fourths(&bytes("wo.bf16")?)?).await?,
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
        self.heads(device, room, cache, positions, rows, times).await?;
        let (o, wo): (ends::Attended, ends::BackW) = (tensor(&room.attended)?, tensor(&self.back)?);
        let mut y: ends::RowsOut = tensor(out)?;
        timed!(times, "attention back", attn_back16, (&mut *device, &o, &wo, &mut y));
        Ok(())
    }

    /// [`Attn::run`]'s last launch after [`Attn::heads`], with the write of its result into the streams `from`, to `to`,
    /// and the read after it, into `rows`: `ends` has what both take.
    pub(super) async fn turn(
        &self,
        device: &mut Device,
        room: &Room,
        ends: &Ends<'_>,
        (from, to): (&HbmBuffer, &HbmBuffer),
        rows: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (coef, norm) = ends.next.ok_or_else(|| io::Error::other("an attention's turn without a read after it"))?;
        let (o, wo): (ends::Attended, ends::BackW) = (tensor(&room.attended)?, tensor(&self.back)?);
        let (keep, put, coef): (RowsWide, RowsWide, RowsWide) = (tensor(ends.keep)?, tensor(ends.put)?, tensor(coef)?);
        let (norm, from): (RowsHidden, RowsWide) = (tensor(norm)?, tensor(from)?);
        let (mut to, mut rows): (Written, RowsHidden) = (tensor(to)?, tensor(rows)?);
        let args = (&mut *device, &o, &wo, &keep, &put, &coef, &norm, &from, &mut to, &mut rows);
        timed!(times, "attention's turn", attn_turn16, args);
        Ok(())
    }

    /// The attention up to what its heads gathered.
    pub(super) async fn heads(
        &self,
        device: &mut Device,
        room: &mut Room,
        cache: &mut Cache,
        positions: &Positions,
        rows: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (wq, wkv): (ends::QueryW, ends::CacheW) = (tensor(&self.query)?, tensor(&self.cache)?);
        let (a, at): (RowsIn, ends::Offsets) = (tensor(rows)?, tensor(&positions.offsets)?);
        let mut q: ends::Queries = tensor(&room.queries)?;
        let args = (&mut *device, &wq, &wkv, &a, &at, &mut q, &mut cache.keys, &mut cache.values);
        timed!(times, "attention front", attn_front16, args);
        let picked = self.choose(device, room, cache, positions, rows, times).await?;

        for launch in room.launches() {
            let (mut q, mut o): (Vec<Query>, Vec<AttendedRows>) = (Vec::new(), Vec::new());
            for (at, &(row, to)) in launch.iter().enumerate() {
                q.push(tensor(&room.queries.alias(row * HEADS * 4..(row + 1) * HEADS * 4).map_err(other)?)?);
                // The first place is always somebody's.
                let (to, row) = to.map_or((&room.waste, at.saturating_sub(1)), |row| (&room.attended, row));
                o.push(tensor(&to.alias(row * HEADS * 2..(row + 1) * HEADS * 2).map_err(other)?)?);
            }
            let b = launch.map(|(row, _)| &positions.biases[row]);
            let [o0, o1, o2, o3] = &mut o[..] else { unreachable!() };
            if let Some(picked) = &picked {
                let t = launch.map(|(row, _)| &picked[row]);
                let args = (
                    &mut *device, &cache.keys, &cache.values, t[0], &q[0], b[0], t[1], &q[1], b[1], t[2], &q[2], b[2],
                    t[3], &q[3], b[3], o0, o1, o2, o3,
                );
                timed!(times, "attention heads, picked", attend_mqa4_picked, args);
                continue;
            }
            let t = launch.map(|(row, _)| &room.tables[positions.held[row][0] as usize]);
            let args = (
                &mut *device, &cache.keys, &cache.values, t[0], &q[0], b[0], t[1], &q[1], b[1], t[2], &q[2], b[2],
                t[3], &q[3], b[3], o0, o1, o2, o3,
            );
            timed!(times, "attention heads", attend_mqa4_together, args);
        }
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
        let Some(indexer) = &self.indexer else {
            return if positions.listed { Err(io::Error::other("a long text without an indexer")) } else { Ok(None) };
        };
        let (index, keys) = (&mut room.index, &mut cache.index);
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

        let started = std::time::Instant::now();
        let (launches, firsts) = tiles(&positions.held, &positions.entries);
        index.ready(device, positions.group, &launches).await?;
        times.push(("tables of the tiles", started.elapsed().as_secs_f64() * 1e6));
        let tiles = &index.tiles[positions.group][..launches.len()];
        for (at, (_, table, queries, weights)) in tiles.iter().enumerate() {
            let mut out: scores::Scores = tensor(&index.scores.alias(at * SCORES..(at + 1) * SCORES).map_err(other)?)?;
            timed!(times, "indexer scores", index_scores_slots, (&mut *device, &*keys, table, &index.queries, queries, &index.weights, weights, &mut out));
        }
        let started = std::time::Instant::now();
        times.finish().await?;
        times.push(("wait for the indexer", started.elapsed().as_secs_f64() * 1e6));
        let started = std::time::Instant::now();
        let size = tiles.len() * SCORES;
        let (found, lists) = &mut index.moved;
        if size > 0 {
            fetch(device, vec![(&index.scores, 0..size)], &mut found[..size]).await?;
        }
        // SAFETY: any bits are an `f32`; the memory is a page's start or a `Vec`'s, and what is not aligned is refused.
        let (before, found, _) = unsafe { found[..size].align_to::<f32>() };
        if !before.is_empty() {
            return Err(io::Error::other("the scores' memory is not aligned"));
        }
        times.push(("indexer scores to the host", started.elapsed().as_secs_f64() * 1e6));
        let started = std::time::Instant::now();
        (lists.par_chunks_exact_mut(LISTS).zip(&mut index.pickers).zip(&positions.entries).enumerate()).for_each(
            |(row, ((lists, (picker, scores, places)), &(from, at)))| {
                // [launch, a slice's 16 tokens, slot, token]
                scores.clear();
                if at + 1 > from + SEEN {
                    for run in 0..=at / 16 {
                        let tile = firsts[row] + run / (TILE / 16);
                        scores.extend_from_slice(&found[((tile / ROWS * (TILE / 16) + run % (TILE / 16)) * ROWS + tile % ROWS) * 16..][..16]);
                    }
                } else {
                    // It sees them all, whatever their scores.
                    scores.resize(at + 1, 0.0);
                }
                picker.pick(&[&scores[from..=at]], places);
                let held = &positions.held[row];
                let (one, other) = lists.split_at_mut(LISTS / 2);
                for (i, to) in one.chunks_exact_mut(4).enumerate() {
                    // The rest of a short list is hidden, and must be readable: the first page, for one entry over and over
                    // reads far slower than many.
                    let place = places.get(i).map_or(i % PAGE, |&place| from + place as usize);
                    let place = pages::entry(held, place);
                    to.copy_from_slice(&((place * ENTRY) as i32).to_le_bytes());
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

/// For checks: user `u` has page `u`.
pub(super) fn own_pages() -> Vec<Vec<u32>> {
    (0..ROWS as u32).map(|user| vec![user]).collect()
}

/// The attention ten times from the same cache: the last time's values and the median microseconds of times 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let attention = Attention::load(device, &bytes, None).await?;
    let rows = upload(device, bytes("a.bf16")?).await?;
    let positions = Positions::new(device, &std::array::from_fn(|user| FIRST + user), &[0; ROWS], own_pages(), 0).await?;
    let (keys, values) = (bytes("keys.f8")?, bytes("values.f8")?);
    let mut room = Room::new(device, ROWS).await?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let mut us: [Vec<f64>; 3] = Default::default();
    let mut cache = Cache::empty(device, ROWS).await?;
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

#[cfg(test)]
mod tests {
    #[test]
    fn every_live_row_has_one_place() {
        for bits in 0..1usize << ROWS {
            let live: [bool; ROWS] = std::array::from_fn(|row| bits >> row & 1 == 1);
            let all = launches(&live);
            assert_eq!(all.len(), live.iter().filter(|&&live| live).count().div_ceil(TOGETHER));
            let to: Vec<usize> = all.iter().flatten().filter_map(|&(row, to)| to.inspect(|&to| assert_eq!(to, row))).collect();
            assert_eq!(to, (0..ROWS).filter(|&row| live[row]).collect::<Vec<_>>());
            assert!(all.iter().all(|launch| launch[0].1.is_some()) && all.iter().flatten().all(|&(row, _)| live[row]));
        }
    }

    #[test]
    fn mistral5_tiles_of_long_rows_only() {
        // Row 1 has three tiles, row 3 sees all it has, row 4 begins late, row 5 has as many tokens as it sees and one.
        let held: Vec<Vec<u32>> = (0..ROWS as u32).map(|row| (0..12).map(|page| 100 * row + page).collect()).collect();
        let mut entries = vec![(0, 0); ROWS];
        (entries[1], entries[3], entries[4], entries[5]) = ((0, 2 * TILE + 5), (0, SEEN - 1), (TILE, TILE + SEEN - 1), (0, SEEN));
        let (launches, firsts) = tiles(&held, &entries);
        assert_eq!((launches.len(), &firsts[..7]), (1, &[0, 0, 3, 3, 3, 3, 4][..]));
        let rows: Vec<usize> = launches[0].iter().map(|tile| tile.row).collect();
        assert_eq!(rows, [1, 1, 1, 5]);
        assert_eq!((launches[0][2].pages, launches[0][3].pages), ([108, 109, 110, 111], [500, 501, 502, 503]));
        // Everybody long: as many launches as tiles of one.
        let (launches, firsts) = tiles(&held, &vec![(0, 3 * TILE - 1); ROWS]);
        assert_eq!((launches.len(), launches[2].len(), firsts[15]), (3, ROWS, 45));
    }

    use super::{masks, ROWS};

    /// The way the biases were built before: value by value, seen or not.
    fn old(at: &[usize; ROWS], from: &[usize; ROWS], listed: bool) -> Vec<u8> {
        let sees = |from: usize, at: usize, entry: usize| {
            let seen = if listed { entry <= at - from } else { (from..=at).contains(&entry) };
            if seen { 0f32 } else { -1e30 }
        };
        at.iter()
            .zip(from)
            .flat_map(|(&at, &from)| (0..2048).map(move |entry| sees(from, at, entry)))
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    #[test]
    fn mistral5_masks_are_as_before() {
        let ats = [0, 1, 2047, 2048, 5000];
        for &listed in &[false, true] {
            for &at in &ats {
                let mut froms = vec![0, 1, at, 2048];
                froms.sort_unstable();
                froms.dedup();
                for &from in froms.iter().filter(|&&from| from <= at) {
                    let (one_at, one_from) = ([at; ROWS], [from; ROWS]);
                    assert_eq!(
                        masks(&one_at, &one_from, listed),
                        old(&one_at, &one_from, listed),
                        "listed {listed}, at {at}, from {from}"
                    );
                }
            }
            // Rows mixed over the same entries.
            let at = std::array::from_fn(|row| ats[row % ats.len()]);
            let from = std::array::from_fn(|row| (row * 7919) % (at[row] + 1));
            assert_eq!(masks(&at, &from, listed), old(&at, &from, listed), "listed {listed}, mixed rows");
        }
    }

    use super::{PAGE, RING, ring_masks};

    /// The entries the window's tokens lie in, each once, in entry order: token `n` in entry `n % PAGE`.
    fn ring_sees(first: usize, at: usize) -> Vec<usize> {
        let mut sees: Vec<usize> = (first..=at).map(|n| n % PAGE).collect();
        sees.sort_unstable();
        sees
    }

    /// The entries a row's mask shows as seen: those whose bias is 0.0.
    fn mask_entries(mask: &[u8], row: usize) -> Vec<usize> {
        (0..PAGE).filter(|&e| mask[row * PAGE * 4 + e * 4..][..4] == 0f32.to_le_bytes()).collect()
    }

    #[test]
    fn mistral5_ring_masks() {
        // At 0 the window is the token alone.
        let mask = ring_masks(&[0; ROWS]);
        assert_eq!(mask.len(), ROWS * PAGE * 4);
        for row in 0..ROWS {
            assert_eq!(mask_entries(&mask, row), vec![0]);
        }
        // At 2031 the row sees all its 2032 tokens; at 2032 the first one leaves the window.
        for (at, first) in [(2031, 0), (2032, 1)] {
            let mask = ring_masks(&[at; ROWS]);
            assert_eq!(mask_entries(&mask, 0), ring_sees(first, at), "at {at}");
        }
        // At 5000 the window is tokens 5000 - 2032 + 1 = 2969 up to 5000: 2969 % 2048 = 921 up to the page's end,
        // then 0 up to 5000 % 2048 = 904. The 16 entries 905..920, in which no token of the window lies, are dark.
        let mask = ring_masks(&[5000; ROWS]);
        assert_eq!(mask_entries(&mask, 0), (0..=904).chain(921..=2047).collect::<Vec<_>>());
    }

    #[test]
    fn mistral5_ring_launches() {
        // One user's tokens, written 16 at a time to a ring of PAGE entries, as the launches of a chip write them.
        let mut ring = [usize::MAX; PAGE];
        let mut next = 0;
        for _ in 0..400 {
            let at = std::array::from_fn(|row| next + row);
            for row in 0..ROWS {
                ring[at[row] % PAGE] = at[row];
            }
            let mask = ring_masks(&at);
            for row in 0..ROWS {
                let first = at[row].saturating_add(1).saturating_sub(RING);
                // The row's visible entries are exactly the window's tokens, each once, and the ring holds it there.
                assert_eq!(mask_entries(&mask, row), ring_sees(first, at[row]), "launch, row {row}, at {}", at[row]);
                for n in first..=at[row] {
                    assert_eq!(ring[n % PAGE], n);
                }
            }
            next += ROWS;
        }
    }
}
