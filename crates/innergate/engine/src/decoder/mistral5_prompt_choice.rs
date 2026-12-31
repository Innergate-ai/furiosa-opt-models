//! What a prompt's rows attend to in a text of any length (innergate, 2026-12-30): 128 rows of two users find their
//! cut-offs ([`super::mistral5_cut`]), mark the entries that any of them chooses, and the host lists these in windows of
//! 8,192 for the attention. The kernels are `mistral5_index_scan`'s.
//!
//! A long text is scanned once: a sample gives cut-offs that leave a few entries too many, these are marked, and only the
//! marked ones are counted for the exact cut-offs.

use super::mistral5_attn_block::{ENTRY, KEY};
use super::mistral5_collect::{self as collect, collect_keys};
use super::mistral5_board::WINDOW;
use super::mistral5_cut::{CUTS, LOOK, SAMPLED, Search, launches};
use super::mistral5_engine::fetch;
use super::mistral5_gdp_block::{Times, alloc, le, timed, upload};
use super::mistral5_layer::other;
use super::qwen4_arena::tensor;
use super::mistral5_index_scan::{self as scan, ENTRIES, index_count, index_count_all, index_mark, index_mark_all};
use super::mistral5_pages::{self as pages, PAGE};
use super::qwen4_hugebuf::HugeBuf;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io;
use std::time::Instant;

/// Rows of a user.
const ROWS: usize = 128;
const SLICES: usize = 256;
/// Windows of 2,048 entries in a launch of the scan.
const WINDOWS: usize = ENTRIES / PAGE;
/// The number of an entry that nobody may see: later than any.
const NOBODY: f32 = 1e8;
/// The entries of a user in a launch of the attention.
pub(super) const WIDE: usize = 8192;
const COUNTS: usize = 2 * ROWS * CUTS * 32;
const MARKS: usize = 2 * ENTRIES * 4;
/// Launches of the scan whose marks move at once.
const MARKED: usize = 32;
/// Rounds of the search over a whole text at most.
const ROUNDS: usize = 5;

/// A launch's entries of both users.
struct Tile {
    pages: Vec<u32>,
    /// The first entries of each user that are filling.
    fill: [usize; 2],
    tables: scan::Tables,
    places: HbmBuffer,
}

/// What the search and the marks need besides the pools; every block of a chip uses the same.
pub(super) struct ChoiceRoom {
    tiles: Vec<Tile>,
    /// Where the last rows' cut-offs were, by the block's pool: `[user]`.
    looks: HashMap<usize, [(f32, f32); 2]>,
    results: Results,
    /// The indexer's keys of every window's entries, `[window, user, entry]`.
    pub(super) keys: HbmBuffer,
    /// For a check: how many entries the last launch's windows had, a user.
    pub(super) listed: [usize; 2],
    /// Rounds of counting over whole texts, and how often a text was read.
    pub(super) rounds: (usize, usize),
    /// `NEMO_CHOICE`: count now and then what the rough marks missed.
    check: bool,
}

/// Launches of the scan: their entries, and these' numbers unless a user's rows see all of them or none, which the host
/// knows.
type Over<'a> = Vec<(&'a scan::Tables, Option<&'a HbmBuffer>)>;
/// The rows' queries, heads' weights and last entries.
type Asked<'a> = (&'a HbmBuffer, &'a HbmBuffer, &'a HbmBuffer);

/// Where the scan's results wait and how they get to the host.
struct Results {
    counts: HbmBuffer,
    marks: HbmBuffer,
    moved: HugeBuf,
}

/// A window of the attention, both users' entries.
pub(super) struct Window {
    /// Where the entries' keys and values start in the pools, and the indexer's keys.
    pub(super) entries: HbmBuffer,
    keys: HbmBuffer,
    /// Their numbers.
    pub(super) places: HbmBuffer,
}

/// The rows' cut-offs, and the windows over all that they chose.
pub(super) struct Choice {
    pub(super) last: HbmBuffer,
    pub(super) cut: HbmBuffer,
    pub(super) windows: Vec<Window>,
}

fn offsets(values: impl IntoIterator<Item = usize>) -> Vec<u8> {
    values.into_iter().flat_map(|value| (value as i32).to_le_bytes()).collect()
}

/// The eight-fold rows that the kernels read.
fn eightfold(values: &[f32]) -> Vec<u8> {
    le(values.iter().flat_map(|&value| [value; 8]))
}

impl ChoiceRoom {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            tiles: Vec::new(),
            looks: HashMap::new(),
            results: Results {
                counts: alloc(device, MARKED * COUNTS)?,
                marks: alloc(device, MARKED * MARKS)?,
                moved: HugeBuf::new(MARKED * MARKS.max(COUNTS)),
            },
            keys: alloc(device, WINDOW * 2 * KEY)?,
            listed: [0; 2],
            rounds: (0, 0),
            check: std::env::var_os("NEMO_CHOICE").is_some(),
        })
    }

    /// Has the tables of the first `count` launches over the users' entries.
    async fn ready(&mut self, device: &mut Device, held: [&[u32]; 2], fill: [usize; 2], count: usize) -> io::Result<()> {
        for at in 0..count {
            let first = at * ENTRIES;
            let fill = fill.map(|fill| fill.clamp(first, first + ENTRIES) - first);
            // Page 0 where a user has no more: no row sees so far.
            let page = |user: usize, window: usize| held[user].get(at * WINDOWS + window).copied().unwrap_or(0);
            let of: Vec<u32> = (0..2).flat_map(|user| (0..WINDOWS).map(move |window| page(user, window))).collect();
            if self.tiles.get(at).is_some_and(|tile| tile.pages == of && tile.fill == fill) {
                continue;
            }
            let mut tables = Vec::with_capacity(2 * SLICES * WINDOWS);
            let mut places = Vec::with_capacity(2 * ENTRIES);
            for user in 0..2 {
                for slice in 0..SLICES {
                    for window in 0..WINDOWS {
                        tables.push((of[user * WINDOWS + window] as usize * PAGE + slice * 8) * KEY);
                        let entry = window * PAGE + slice * 8;
                        let place = |entry: usize| if entry < fill[user] { NOBODY } else { (first + entry) as f32 };
                        places.extend((entry..entry + 8).map(place));
                    }
                }
            }
            let tables = tensor(&upload(device, offsets(tables)).await?)?;
            let tile = Tile { pages: of, fill, tables, places: upload(device, le(places)).await? };
            if at < self.tiles.len() {
                self.tiles[at] = tile;
            } else {
                self.tiles.push(tile);
            }
        }
        Ok(())
    }

    /// The choice of the 128 rows from entry `first` on of the users who hold the pages `held`, whose first `fill`
    /// entries are filling. `asked`: the rows' queries and heads' weights for the indexer, whose keys are in `pool`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn choose(
        &mut self,
        device: &mut Device,
        pool: &HbmBuffer,
        held: [&[u32]; 2],
        first: usize,
        fill: [usize; 2],
        asked: (&HbmBuffer, &HbmBuffer),
        times: &mut Times,
    ) -> io::Result<Choice> {
        let end = first + ROWS;
        let tiles = end.div_ceil(ENTRIES);
        let started = Instant::now();
        self.ready(device, held, fill, tiles).await?;
        let last: Vec<f32> = (0..2 * ROWS).map(|row| (first + row % ROWS) as f32 + 0.5).collect();
        let last = upload(device, eightfold(&last)).await?;
        times.push(("tables to the chip", started.elapsed().as_secs_f64() * 1e6));
        let asked = (asked.0, asked.1, &last);
        let whole: Over<'_> = (self.tiles[..tiles].iter().enumerate())
            .map(|(at, tile)| {
                let open = (at + 1) * ENTRIES <= first && tile.fill.iter().all(|&fill| fill == 0 || fill == ENTRIES);
                (&tile.tables, (!open).then_some(&tile.places))
            })
            .collect();
        // The choice itself never goes by the rough scores of the marks without places.
        let exact: Over<'_> = self.tiles[..tiles].iter().map(|tile| (&tile.tables, Some(&tile.places))).collect();
        // Marks of a user who has nothing there count for nothing.
        let from = fill.map(|fill| fill / ENTRIES * ENTRIES);

        // What a row may see: its user's entries up to its own.
        let sees = (0..2 * ROWS).map(|row| (first + row % ROWS + 1).saturating_sub(fill[row / ROWS]));
        let mut search = Search::new(sees);
        self.rounds.1 += 1;
        let past = fill.map(|fill| first.saturating_sub(fill));
        if past.iter().any(|&past| past > ENTRIES) {
            let size = launches(tiles);
            let sample = sample(device, held, first, past, size).await?;
            let over = sample.iter().map(|tables| (tables, None)).collect();
            let pool_at = std::ptr::from_ref(pool) as usize;
            search.sample(size * ENTRIES, self.looks.get(&pool_at).copied().unwrap_or([LOOK; 2]));
            for _ in 0..SAMPLED {
                if search.settled() {
                    break;
                }
                let cuts = search.next();
                let above = self.results.count(device, pool, asked, &over, &cuts, times).await?;
                search.sampled(&cuts, &above);
            }
            let cuts = search.whole();
            // Lower, for the marks go by rough scores: without it a row lost up to 198 of its 2,048.
            let low: Vec<f32> = cuts.chunks_exact(CUTS).map(|cuts| cuts[0] - (cuts[CUTS - 1] - cuts[0]) / 4.0).collect();
            let low = upload(device, eightfold(&low)).await?;
            let lists = self.results.marked(device, pool, asked, &low, (&whole, from), times).await?;
            self.listed = [lists[0].len(), lists[1].len()];
            let windows = gathered(device, pool, &self.keys, held, &lists, times).await?;
            let listed = listed(device, &lists, windows.len()).await?;
            let over = listed.iter().map(|(tables, places)| (tables, Some(places))).collect();
            let above = self.results.count(device, &self.keys, asked, &over, &cuts, times).await?;
            search.counted(&cuts, &above);
            if let Some(cut) = search.between(&cuts, &above) {
                if self.check && self.rounds.1 % 61 == 1 {
                    let cuts: Vec<f32> = cut.iter().flat_map(|&cut| [cut; CUTS]).collect();
                    let kept = self.results.count(device, &self.keys, asked, &over, &cuts, times).await?;
                    let all = self.results.count(device, pool, asked, &exact, &cuts, times).await?;
                    let missed = all.iter().zip(&kept).step_by(CUTS).map(|(all, kept)| all - kept);
                    let (most, sum) = missed.fold((0f64, 0f64), |(most, sum), missed| (most.max(missed), sum + missed));
                    let chosen: f64 = all.iter().step_by(CUTS).sum();
                    eprintln!(
                        "nemochonk: choice at {first}, {:?} marked, the rough marks missed {sum} of {chosen} chosen, {most} at most a row",
                        self.listed
                    );
                }
                let look = |user: usize| {
                    let of = cut[user * ROWS..(user + 1) * ROWS].iter().filter(|&&cut| cut > LOOK.0);
                    let (low, high) = of.fold((f32::MAX, f32::MIN), |(low, high), &cut| (low.min(cut), high.max(cut)));
                    // Wider: the cut-offs rise with the text, and rows differ.
                    let more = 1.0 + (high - low) / 4.0;
                    if low <= high { (low - more, high + more) } else { LOOK }
                };
                self.looks.insert(pool_at, [look(0), look(1)]);
                return Ok(Choice { last, cut: upload(device, eightfold(&cut)).await?, windows });
            }
            if self.check {
                eprintln!("nemochonk: choice at {first}, {:?} marked, counted again over the whole text", self.listed);
            }
        }
        for _ in 0..ROUNDS {
            if search.done() {
                break;
            }
            let cuts = search.next();
            let above = self.results.count(device, pool, asked, &exact, &cuts, times).await?;
            search.counted(&cuts, &above);
            self.rounds.0 += 1;
        }
        let cut = upload(device, eightfold(&search.cuts())).await?;
        let lists = if end <= WIDE {
            fill.map(|fill| (fill.min(end) as u32..end as u32).collect())
        } else {
            self.results.marked(device, pool, asked, &cut, (&exact, from), times).await?
        };
        self.listed = [lists[0].len(), lists[1].len()];
        let windows = gathered(device, pool, &self.keys, held, &lists, times).await?;
        Ok(Choice { last, cut, windows })
    }
}

impl Results {
    /// How many entries of the launches `over` lie above each of `cuts`: `[user, row, cut]`.
    async fn count(
        &mut self,
        device: &mut Device,
        pool: &HbmBuffer,
        asked: Asked<'_>,
        over: &Over<'_>,
        cuts: &[f32],
        times: &mut Times,
    ) -> io::Result<Vec<f64>> {
        let (q, w, last): (scan::Queries, scan::Weights, scan::Last) = (tensor(asked.0)?, tensor(asked.1)?, tensor(asked.2)?);
        let cuts: scan::CutOffs = tensor(&upload(device, eightfold(cuts)).await?)?;
        let mut above = vec![0f64; 2 * ROWS * CUTS];
        for over in over.chunks(MARKED) {
            let some = over.len();
            for (at, &(tables, places)) in over.iter().enumerate() {
                let mut out: scan::Counts = tensor(&self.counts.alias(at * COUNTS..(at + 1) * COUNTS).map_err(other)?)?;
                let Some(places) = places else {
                    let args = (&mut *device, pool, tables, &q, &w, &cuts, &mut out);
                    timed!(times, "count above the cut-offs", index_count_all, args);
                    continue;
                };
                let places: scan::Places = tensor(places)?;
                let args = (&mut *device, pool, tables, &q, &w, &last, &places, &cuts, &mut out);
                timed!(times, "count above the cut-offs", index_count, args);
            }
            times.finish().await?;
            let started = Instant::now();
            fetch(device, vec![(&self.counts, 0..some * COUNTS)], &mut self.moved[..some * COUNTS]).await?;
            for counts in self.moved[..some * COUNTS].chunks_exact(COUNTS) {
                // [user, two cut-offs, row, cut-off, 8 of which the first counts]
                for (i, value) in counts.chunks_exact(32).enumerate() {
                    let (user, part, row, cut) = (i / (ROWS * CUTS), i / (ROWS * 2) % (CUTS / 2), i / 2 % ROWS, i % 2);
                    let more = f32::from_le_bytes([value[0], value[1], value[2], value[3]]);
                    above[(user * ROWS + row) * CUTS + part * 2 + cut] += (f64::from(more) + ENTRIES as f64) / 2.0;
                }
            }
            times.push(("counts to the host", started.elapsed().as_secs_f64() * 1e6));
        }
        Ok(above)
    }

    /// The entries of each user that any row chooses, in order.
    async fn marked(
        &mut self,
        device: &mut Device,
        pool: &HbmBuffer,
        asked: Asked<'_>,
        cut: &HbmBuffer,
        (over, from): (&Over<'_>, [usize; 2]),
        times: &mut Times,
    ) -> io::Result<[Vec<u32>; 2]> {
        let (q, w, last): (scan::Queries, scan::Weights, scan::Last) = (tensor(asked.0)?, tensor(asked.1)?, tensor(asked.2)?);
        let cut: scan::Cut = tensor(cut)?;
        let mut lists = [Vec::new(), Vec::new()];
        for (part, over) in over.chunks(MARKED).enumerate() {
            let (first, some) = (part * MARKED, over.len());
            for (at, &(tables, places)) in over.iter().enumerate() {
                let mut out: scan::Marks = tensor(&self.marks.alias(at * MARKS..(at + 1) * MARKS).map_err(other)?)?;
                let Some(places) = places else {
                    let args = (&mut *device, pool, tables, &q, &w, &cut, &mut out);
                    timed!(times, "mark the chosen", index_mark_all, args);
                    continue;
                };
                let places: scan::Places = tensor(places)?;
                let args = (&mut *device, pool, tables, &q, &w, &last, &places, &cut, &mut out);
                timed!(times, "mark the chosen", index_mark, args);
            }
            times.finish().await?;
            let started = Instant::now();
            fetch(device, vec![(&self.marks, 0..some * MARKS)], &mut self.moved[..some * MARKS]).await?;
            // [launch, user, slice, window, eight entries]
            let found = &self.moved[..some * MARKS];
            let of = |at: usize| -> Vec<u32> {
                let (tile, user) = (at / 2, at % 2);
                let marks = &found[(tile * 2 + user) * ENTRIES * 4..][..ENTRIES * 4];
                let mut list = Vec::new();
                if (first + tile) * ENTRIES < from[user] {
                    return list;
                }
                for window in 0..WINDOWS {
                    for slice in 0..SLICES {
                        for (i, mark) in marks[(slice * WINDOWS + window) * 32..][..32].chunks_exact(4).enumerate() {
                            if f32::from_le_bytes([mark[0], mark[1], mark[2], mark[3]]) > 0.0 {
                                list.push(((first + tile) * ENTRIES + window * PAGE + slice * 8 + i) as u32);
                            }
                        }
                    }
                }
                list
            };
            let found: Vec<Vec<u32>> = (0..some * 2).into_par_iter().map(of).collect();
            found.into_iter().enumerate().for_each(|(at, found)| lists[at % 2].extend(found));
            times.push(("list of the chosen", started.elapsed().as_secs_f64() * 1e6));
        }
        Ok(lists)
    }}

/// The tables of a sample of `size` launches: runs of eight spread over what lies before all the rows.
async fn sample(
    device: &mut Device,
    held: [&[u32]; 2],
    first: usize,
    past: [usize; 2],
    size: usize,
) -> io::Result<Vec<scan::Tables>> {
    let mut sample = Vec::with_capacity(size);
    for launch in 0..size {
        let mut tables = Vec::with_capacity(2 * SLICES * WINDOWS);
        for user in 0..2 {
            let runs = (past[user] / 8).max(1);
            for run in 0..SLICES * WINDOWS {
                let at = (run * size + launch) * runs / (SLICES * WINDOWS * size);
                let entry = if past[user] < 8 { 0 } else { first - past[user] / 8 * 8 + at * 8 };
                tables.push(pages::entry(held[user], entry) * KEY);
            }
        }
        sample.push(tensor(&upload(device, offsets(tables)).await?)?);
    }
    Ok(sample)
}

/// The windows over `lists`, their entries' keys for the indexer side by side in `keys`.
async fn gathered(
    device: &mut Device,
    pool: &HbmBuffer,
    keys: &HbmBuffer,
    held: [&[u32]; 2],
    lists: &[Vec<u32>; 2],
    times: &mut Times,
) -> io::Result<Vec<Window>> {
    let started = Instant::now();
    let windows = windows(device, held, lists).await?;
    times.push(("windows to the chip", started.elapsed().as_secs_f64() * 1e6));
    for (at, window) in windows.iter().enumerate() {
        let part = keys.alias(at * 2 * WIDE * KEY..(at + 1) * 2 * WIDE * KEY).map_err(other)?;
        let (from, mut all): (collect::Tables, collect::Keys) = (tensor(&window.keys)?, tensor(&part)?);
        timed!(times, "collect the indexer's keys", collect_keys, (&mut *device, pool, &from, &mut all));
    }
    Ok(windows)
}

/// The launches of the scan over what [`gathered`] put side by side.
async fn listed(device: &mut Device, lists: &[Vec<u32>; 2], windows: usize) -> io::Result<Vec<(scan::Tables, HbmBuffer)>> {
    let mut launches = Vec::with_capacity(windows.div_ceil(ENTRIES / WIDE));
    for first in (0..windows).step_by(ENTRIES / WIDE) {
        let (mut from, mut places) = (Vec::with_capacity(2 * SLICES * WINDOWS), Vec::with_capacity(2 * ENTRIES));
        for user in 0..2 {
            for slice in 0..SLICES {
                for part in 0..WINDOWS {
                    let entry = part * PAGE + slice * 8;
                    let (window, place) = (first + entry / WIDE, entry % WIDE);
                    // Nobody sees what lies past the last window, but it must be readable.
                    let window = if window < windows { window } else { first };
                    from.push(((window * 2 + user) * WIDE + place) * KEY);
                    let number = |i: usize| lists[user].get(first * WIDE + entry + i).map_or(NOBODY, |&entry| entry as f32);
                    places.extend((0..8).map(number));
                }
            }
        }
        launches.push((tensor(&upload(device, offsets(from)).await?)?, upload(device, le(places)).await?));
    }
    Ok(launches)
}

async fn windows(device: &mut Device, held: [&[u32]; 2], lists: &[Vec<u32>; 2]) -> io::Result<Vec<Window>> {
    let count = lists.iter().map(Vec::len).max().unwrap_or(0).div_ceil(WIDE).max(1);
    let mut windows = Vec::with_capacity(count);
    for at in 0..count {
        let (mut from, mut places) = (Vec::with_capacity(2 * WIDE), Vec::with_capacity(2 * WIDE));
        for user in 0..2 {
            for slice in 0..SLICES {
                for place in (0..4).flat_map(|window| (0..8).map(move |i| window * PAGE + slice * 8 + i)) {
                    let entry = lists[user].get(at * WIDE + place).copied();
                    // The rest of the last window is seen by nobody, and must be readable: the first page, for one entry over
                    // and over reads far slower than many.
                    from.push(pages::entry(held[user], entry.map_or(place % PAGE, |entry| entry as usize)));
                    places.push(entry.map_or(NOBODY, |entry| entry as f32));
                }
            }
        }
        windows.push(Window {
            entries: upload(device, offsets(from.iter().map(|entry| entry * ENTRY))).await?,
            keys: upload(device, offsets(from.iter().map(|entry| entry * KEY))).await?,
            places: upload(device, le(places)).await?,
        });
    }
    Ok(windows)
}
