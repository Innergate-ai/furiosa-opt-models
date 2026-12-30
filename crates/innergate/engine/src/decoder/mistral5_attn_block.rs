//! NemoChonk (Mistral 5)'s attention on real weights (innergate, 2026-12-29): front with the cache's append, the
//! heads over the cache, and back, chained for 16 users of 17 to 32 tokens, against the reference with an FP8 cache.
//!
//! The case comes from `furiosa/nemochonk/tools/attn_case.py` of our kernels repository, in the folder NEMO_ATTN.

use super::mistral5_attend::{Table2Kv, attend_mqa4_blocks};
use super::mistral5_attn_ends::{self as ends, attn_back16, attn_front16};
use super::mistral5_gdp_block::{Read, Times, alloc, timed, upload};
use super::mistral5_layer::{compare, floats, halves, other, read};
use super::mistral5_shared::RowsIn;
use super::qwen4_arena::tensor;
use super::qwen4_attn::{AttendedRows, Query};
use super::qwen4_kvattn_decode::Bias2;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

const ROWS: usize = 16;
pub(super) const HIDDEN: usize = 3072;
pub(super) const HEADS: usize = 4096;
/// The first user's token; user `u`'s is `FIRST + u`.
const FIRST: usize = 16;
/// A cached key's or value's bytes, and a user's room in a pool.
pub(super) const ENTRY: usize = 256;
pub(super) const ROOM: usize = 2048 * ENTRY;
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
}

/// What goes from kernel to kernel, and the tables of the users' fixed rooms; every block of a chip uses the same.
pub(super) struct Room {
    queries: HbmBuffer,
    attended: HbmBuffer,
    tables: Vec<Table2Kv>,
}

impl Room {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let mut tables = Vec::new();
        for user in 0..ROWS {
            // [Kv, Ps, E2]: slice s takes blocks 2 s and 2 s + 1 of four entries, the same in both clusters.
            let table = (0..2).flat_map(|_| (0..512).map(|block| (user * ROOM + block * 4 * ENTRY) as i32));
            tables.push(tensor(&upload(device, table.flat_map(i32::to_le_bytes).collect()).await?)?);
        }
        Ok(Self { queries: alloc(device, ROWS * HEADS * 4)?, attended: alloc(device, ROWS * HEADS * 2)?, tables })
    }
}

/// Where a step's tokens stand: every block of a chip uses the same.
pub(super) struct Positions {
    offsets: HbmBuffer,
    biases: Vec<Bias2>,
    /// The user whose tokens all 16 rows are; `None`: a row each of 16 users.
    user: Option<usize>,
}

impl Positions {
    /// User `u`'s token takes the entry `at[u]`, counted from 0, and sees the entries from `from[u]` up to its own.
    pub(super) async fn new(device: &mut Device, at: &[usize; ROWS], from: &[usize; ROWS]) -> io::Result<Self> {
        Self::of(device, at, from, None).await
    }

    /// Sixteen tokens of `user` from its `first`th on. The kernels treat them as 16 users' tokens: all are cached before
    /// any attends, and each sees the entries up to its own.
    pub(super) async fn prompt(device: &mut Device, user: usize, first: usize) -> io::Result<Self> {
        Self::of(device, &std::array::from_fn(|row| first + row), &[0; ROWS], Some(user)).await
    }

    async fn of(device: &mut Device, at: &[usize; ROWS], from: &[usize; ROWS], user: Option<usize>) -> io::Result<Self> {
        if let Some(at) = at.iter().find(|&&at| at >= ROOM / ENTRY) {
            return Err(io::Error::other(format!("token {at} is beyond the {} an attention block reads", ROOM / ENTRY)));
        }
        let offsets = at.iter().enumerate().flat_map(|(row, at)| ((user.unwrap_or(row) * ROOM + at * ENTRY) as i32).to_le_bytes());
        let offsets = upload(device, offsets.collect()).await?;
        let sees = |from: usize, at: usize, entry: usize| if (from..=at).contains(&entry) { 0f32 } else { -1e30 };
        let visible = at.iter().zip(from).flat_map(|(&at, &from)| (0..2048).map(move |entry| sees(from, at, entry)));
        let all = upload(device, visible.flat_map(f32::to_le_bytes).collect()).await?;
        let mut biases = Vec::new();
        for row in 0..ROWS {
            biases.push(tensor(&all.alias(row * 2048 * 4..(row + 1) * 2048 * 4).map_err(other)?)?);
        }
        Ok(Self { offsets, biases, user })
    }
}

/// A block's cache of 16 users.
pub(super) struct Cache {
    pub(super) keys: HbmBuffer,
    pub(super) values: HbmBuffer,
}

impl Cache {
    pub(super) async fn empty(device: &mut Device) -> io::Result<Self> {
        let keys = upload(device, vec![0; ROWS * ROOM]).await?;
        Ok(Self { keys, values: upload(device, vec![0; ROWS * ROOM]).await? })
    }
}

impl Attention {
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>) -> io::Result<Self> {
        let mut cache = bytes("wk.bf16")?;
        cache.extend(bytes("wv.bf16")?);
        Ok(Self {
            query: upload(device, bytes("wq.bf16")?).await?,
            cache: upload(device, cache).await?,
            back: upload(device, bytes("wo.bf16")?).await?,
        })
    }

    /// One token of each user: the normed rows to the block's result, their keys and values cached.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run(
        &self,
        device: &mut Device,
        room: &Room,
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

        for first in (0..ROWS).step_by(TOGETHER) {
            let (mut q, mut o): (Vec<Query>, Vec<AttendedRows>) = (Vec::new(), Vec::new());
            for user in first..first + TOGETHER {
                q.push(tensor(&room.queries.alias(user * HEADS * 4..(user + 1) * HEADS * 4).map_err(other)?)?);
                o.push(tensor(&room.attended.alias(user * HEADS * 2..(user + 1) * HEADS * 2).map_err(other)?)?);
            }
            let t = |row: usize| &room.tables[positions.user.unwrap_or(first + row)];
            let b = &positions.biases[first..];
            let [o0, o1, o2, o3] = &mut o[..] else { unreachable!() };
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
}

/// The attention ten times from the same cache: the last time's values and the median microseconds of times 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let attention = Attention::load(device, &bytes).await?;
    let rows = upload(device, bytes("a.bf16")?).await?;
    let positions = Positions::new(device, &std::array::from_fn(|user| FIRST + user), &[0; ROWS]).await?;
    let (keys, values) = (bytes("keys.f8")?, bytes("values.f8")?);
    let room = Room::new(device).await?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let mut us: [Vec<f64>; 3] = Default::default();
    let mut cache = Cache::empty(device).await?;
    for _ in 0..10 {
        cache = Cache { keys: upload(device, pool(&keys)).await?, values: upload(device, pool(&values)).await? };
        let mut times = Times::new();
        attention.run(device, &room, &mut cache, &positions, &rows, &out, &mut times).await?;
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
