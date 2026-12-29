//! NemoChonk (Mistral 5)'s attention on real weights (innergate, 2026-12-29): front with the cache's append, the
//! heads over the cache, and back, chained for 16 users of 17 to 32 tokens, against the reference with an FP8 cache.
//!
//! The case comes from `furiosa/nemochonk/tools/attn_case.py` of our kernels repository, in the folder NEMO_ATTN.

use super::mistral5_attend::{Table2Kv, attend_mqa4_blocks};
use super::mistral5_attn_ends::{self as ends, attn_back16, attn_front16};
use super::mistral5_layer::{compare, floats, halves, other, read};
use super::mistral5_shared::RowsIn;
use super::qwen4_arena::tensor;
use super::qwen4_attn::{AttendedRows, Query};
use super::qwen4_kvattn_decode::Bias2;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};
use std::io;
use std::time::Instant;

const ROWS: usize = 16;
const HIDDEN: usize = 3072;
const HEADS: usize = 4096;
/// The first user's token; user `u`'s is `FIRST + u`.
const FIRST: usize = 16;
/// A cached key's or value's bytes, and a user's room in a pool.
const ENTRY: usize = 256;
const ROOM: usize = 2048 * ENTRY;
/// The users of a launch of the heads.
const TOGETHER: usize = 4;

fn bytes(name: &str) -> io::Result<Vec<u8>> {
    let folder = std::env::var("NEMO_ATTN").map_err(|_| io::Error::other("NEMO_ATTN names no folder"))?;
    let path = std::path::Path::new(&folder).join(name);
    std::fs::read(&path).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}

async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    HostBuffer::from_vec(bytes).slice(..).map_err(other)?.to_hbm(&mut device.pdma).await.map_err(other)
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

/// The attention ten times from the same cache: the last time's values and the median microseconds of times 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let query_weights = upload(device, bytes("wq.bf16")?).await?;
    let mut cache_weights = bytes("wk.bf16")?;
    cache_weights.extend(bytes("wv.bf16")?);
    let cache_weights = upload(device, cache_weights).await?;
    let back_weights = upload(device, bytes("wo.bf16")?).await?;
    let rows = upload(device, bytes("a.bf16")?).await?;
    let le = |values: Vec<usize>| -> Vec<u8> { values.into_iter().flat_map(|v| (v as i32).to_le_bytes()).collect() };
    let offsets = upload(device, le((0..ROWS).map(|u| u * ROOM + (FIRST + u) * ENTRY).collect())).await?;
    let (mut tables, mut biases) = (Vec::new(), Vec::new());
    for user in 0..ROWS {
        // [Kv, Ps, E2]: slice s takes blocks 2 s and 2 s + 1 of four entries, the same in both clusters.
        let table = (0..2).flat_map(|_| (0..512).map(|block| user * ROOM + block * 4 * ENTRY)).collect();
        tables.push(tensor::<i32, _>(&upload(device, le(table)).await?)?);
        let bias = (0..2048).map(|at| if at <= FIRST + user { 0f32 } else { -1e30 });
        biases.push(tensor::<f32, _>(&upload(device, bias.flat_map(f32::to_le_bytes).collect()).await?)?);
    }
    let (tables, biases): (Vec<Table2Kv>, Vec<Bias2>) = (tables, biases);
    let (keys, values) = (bytes("keys.f8")?, bytes("values.f8")?);

    let alloc = |device: &mut Device, size: usize| HbmBuffer::alloc(device, size).map_err(other);
    let queries = alloc(device, ROWS * HEADS * 4)?;
    let attended = alloc(device, ROWS * HEADS * 2)?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let mut us: [Vec<f64>; 3] = Default::default();
    let mut pools = Vec::new();
    for _ in 0..10 {
        let (mut key_pool, mut value_pool) = (upload(device, pool(&keys)).await?, upload(device, pool(&values)).await?);

        let started = Instant::now();
        let (wq, wkv): (ends::QueryW, ends::CacheW) = (tensor(&query_weights)?, tensor(&cache_weights)?);
        let (a, at): (RowsIn, ends::Offsets) = (tensor(&rows)?, tensor(&offsets)?);
        let mut q: ends::Queries = tensor(&queries)?;
        let args = (&mut *device, &wq, &wkv, &a, &at, &mut q, &mut key_pool, &mut value_pool);
        launch(attn_front16, args).await.map_err(other)?;
        us[0].push(started.elapsed().as_secs_f64() * 1e6);

        let started = Instant::now();
        for first in (0..ROWS).step_by(TOGETHER) {
            let (mut q, mut o): (Vec<Query>, Vec<AttendedRows>) = (Vec::new(), Vec::new());
            for user in first..first + TOGETHER {
                q.push(tensor(&queries.alias(user * HEADS * 4..(user + 1) * HEADS * 4).map_err(other)?)?);
                o.push(tensor(&attended.alias(user * HEADS * 2..(user + 1) * HEADS * 2).map_err(other)?)?);
            }
            let (t, b) = (&tables[first..], &biases[first..]);
            let [o0, o1, o2, o3] = &mut o[..] else { unreachable!() };
            launch(
                attend_mqa4_blocks,
                (
                    &mut *device, &key_pool, &value_pool, &t[0], &q[0], &b[0], &t[1], &q[1], &b[1], &t[2], &q[2], &b[2],
                    &t[3], &q[3], &b[3], o0, o1, o2, o3,
                ),
            )
            .await
            .map_err(other)?;
        }
        us[1].push(started.elapsed().as_secs_f64() * 1e6);

        let started = Instant::now();
        let (o, wo): (ends::Attended, ends::BackW) = (tensor(&attended)?, tensor(&back_weights)?);
        let mut y: ends::RowsOut = tensor(&out)?;
        launch(attn_back16, (&mut *device, &o, &wo, &mut y)).await.map_err(other)?;
        us[2].push(started.elapsed().as_secs_f64() * 1e6);
        pools = vec![("keys", key_pool), ("values", value_pool)];
    }

    let mut report = Vec::new();
    let want = |name: &str| bytes(name).map(|b| floats(&b));
    let wide = |b: Vec<u8>| halves(&b).into_iter().map(bf16::to_f32).collect::<Vec<f32>>();
    compare(&mut report, "queries", &floats(&read(device, &queries).await?), &want("want_q")?, HEADS);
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
    compare(&mut report, "heads' output", &wide(read(device, &attended).await?), &want("want_o")?, HEADS);
    compare(&mut report, "result", &wide(read(device, &out).await?), &want("want_y")?, HIDDEN);
    for (what, times) in ["front", "heads, 4 launches", "back"].iter().zip(&mut us) {
        times.remove(0);
        times.sort_by(f64::total_cmp);
        report.push((format!("us, {what}"), times[times.len() / 2]));
    }
    Ok(report)
}
