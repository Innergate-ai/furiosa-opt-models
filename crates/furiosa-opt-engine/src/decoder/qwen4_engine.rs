//! Qwen4 MoE served by the engine, version 1 (innergate, 2026-12-11): correct first. A call steps
//! each request's rows in order, one row through the 40 layers at a time; the weight-heavy ops run
//! on the chip as one launch each (projections, hyper-connection mixers, the gated delta-net token,
//! full attention), the small ones on the host in this file, rounding to BF16 where Transformers'
//! BF16 model rounds, so the reference it is checked against is that model.
//!
//! - A sequence's recurrent and attention state lives in one of `SLOTS` slots on the chip, held
//!   from load (vLLM schedules against the shared pool's fixed capacity). A slot is keyed by the request's
//!   first block of the first delta-net group, which vLLM keeps for the request's life; a request
//!   with nothing cached clears its slot. Attention reads the shared paged FP8 cache.
//! - Dense attention: below the QSA indexer's 2048 budget the sparse attention attends every key.

use super::qwen4_arena;
use super::qwen4_attend_users;
use super::qwen4_attn;
use super::qwen4_dense8::{self, Dense8Layer};
use super::qwen4_fused;
use super::qwen4_gdn::{self, GdnSequence, GdnWeights};
use super::qwen4_gemv;
use super::qwen4_gemv8;
use super::qwen4_hc::Gates;
use super::qwen4_hc::Streams as HcStreams;
use super::qwen4_hc::{HcScratch, HyperConnections};
use super::qwen4_head8;
use super::qwen4_indexer::{self, IndexSlot, IndexerWeights};
use super::qwen4_kvattn_decode;
use super::qwen4_kvcommit::KvPool;
use super::qwen4_kvpool;
use super::qwen4_moe::{BLOCK as CACHE_BLOCK, cache_with_blocks};
use super::qwen4_prefill::Lines as PfLines;
use super::qwen4_profile as profile;
use super::qwen4_project::{self, Projections};
use super::qwen4_project::{Half, Hidden, IndexPadded, Row, Wide};
use super::qwen4_rope;
use super::qwen4_route;
use super::qwen4_tail::{self, Rows16};
use super::{Batch, Decoder, Limits, Output, Rows};
use crate::residency::block_on;
use furiosa_opt_models::load::{Checkpoint, Context, Held, Load, LoadError};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use safetensors::Dtype;
use std::collections::HashMap;
use std::convert::Infallible;
use std::io;
use std::time::Instant;

/// Submits fused kernel `$k`, or `$exact` under QWEN4_EXACT_MIXER, on `$args`.
macro_rules! fused_launch {
    ($k:ident, $exact:ident, $args:expr) => {
        if exact_mixer() {
            launch(qwen4_fused::$exact, $args).submit()
        } else {
            launch(qwen4_fused::$k, $args).submit()
        }
    };
}

static TOKENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Batched decode steps, their users and their milliseconds, for the 64-step report.
static BATCHED_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BATCHED_USERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BATCHED_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The token after the one being run, for `QWEN4_LOGITS_LOG` to score; -1 for none.
static SCORE_TARGET: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
/// Batched steps the `QWEN4_ROWS_CHECK` front comparison has run on (the check runs at most 4).
static ROWS_CHECK_STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

const P: &str = "model.language_model";
const LAYERS: usize = 40;
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const WIDE: usize = HIDDEN * STREAMS;
const EPS: f32 = 1e-6;
const EOS: i64 = 248_044;
const VOCABULARY: usize = 248_320;
/// Sequences the chip holds state for at once.
pub const SLOTS: usize = 16;
/// The layer the n-gram embedding is added before.
const PLE_LAYER: usize = 1;

/// Whether active users share a decode step ([`Qwen4::step_batch`]); on unless `QWEN4_STEP_BATCH=0`.
/// The row kernels round differently from the one-user ones, so a text can vary with the load.
fn step_batching() -> bool {
    !std::env::var("QWEN4_STEP_BATCH").is_ok_and(|v| v == "0")
}

/// Counts a batched step of `users` that began at `t0`; every 64 steps, prints the counters.
fn note_step(users: usize, t0: Instant) {
    let steps = BATCHED_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    BATCHED_USERS.fetch_add(users as u64, std::sync::atomic::Ordering::Relaxed);
    BATCHED_MS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    if steps % 64 == 0 {
        eprintln!(
            "qwen4 step batch: {} users, {:.1} ms",
            BATCHED_USERS.load(std::sync::atomic::Ordering::Relaxed),
            BATCHED_MS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
        );
        profile::report(64);
    }
}

/// The layer `QWEN4_SPLIT_LAYER` splits the model at, if it is inside the model.
fn split_layer() -> Option<usize> {
    std::env::var("QWEN4_SPLIT_LAYER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&at| at > 0 && at < LAYERS)
}

const NGRAM: usize = 3;
const NGRAM_HEADS: usize = 16;
const NGRAM_ROW: usize = 128;
const CONV_TAPS: usize = 4;

// Rows one call runs at most: up to 16 prompt chunks of 128 batch-prefill together.
// Rows of a call: a whole prefill batch (qwen4_prefill::BATCH_CHUNKS * 128). A longer step is cut there, inside a chunk.
axes![Calls = 4096];
const _: () = assert!(Calls::SIZE == super::qwen4_prefill::BATCH_CHUNKS * 128);

fn is_attention(layer: usize) -> bool {
    layer % 4 == 3
}

fn r(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `values` as little-endian bytes into `bytes`, two a value.
/// When the last prefill batch left its last layer: from there to the next batch's start are the head and the
/// scheduler (`between` in the prefill log).
static BATCH_ENDED: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);

/// Bytes of a decode call's token buffer: up to 64 kept rows.
const TOKEN_BYTES: usize = 256;

fn write_bf16(values: &[bf16], bytes: &mut [u8]) {
    for (value, to) in values.iter().zip(bytes.chunks_exact_mut(2)) {
        to.copy_from_slice(&value.to_bits().to_le_bytes());
    }
}

fn to_bf16(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn from_bf16(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|v| v.to_f32()).collect()
}

fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

fn sparse_context<T, E: std::fmt::Display>(site: &str, result: Result<T, E>) -> io::Result<T> {
    result.map_err(|error| io::Error::other(format!("{site}: {error}")))
}

/// Physical pages in the shared pool, including its sink page.
fn kv_pages(device: &Device) -> io::Result<usize> {
    const MARGIN: usize = 512 << 20;
    if let Some(value) = std::env::var_os("QWEN4_KV_PAGES") {
        let pages = value
            .into_string()
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|&pages| pages > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "QWEN4_KV_PAGES is not a positive page count",
                )
            })?;
        eprintln!(
            "qwen4: KV pool {pages} pages, {} tokens (QWEN4_KV_PAGES)",
            (pages - 1) * qwen4_kvpool::PAGE_TOKENS,
        );
        return Ok(pages);
    }
    let available = device.memory().usage().available;
    let bytes = available.checked_sub(MARGIN).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("Qwen4 KV pool needs a 512 MiB reserve; only {available} HBM bytes are free"),
        )
    })?;
    let pages = (bytes / qwen4_kvpool::PAGE_COST).min(qwen4_kvpool::MAX_PAGES);
    if pages < 2 {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("Qwen4 KV pool needs two pages after its reserve; {bytes} HBM bytes remain"),
        ));
    }
    eprintln!(
        "qwen4: KV pool {pages} pages, {} tokens, {} MiB of {available} free HBM bytes (512 MiB reserve)",
        (pages - 1) * qwen4_kvpool::PAGE_TOKENS,
        pages * qwen4_kvpool::PAGE_COST / (1 << 20),
    );
    Ok(pages)
}

fn invalid(name: &str, reason: impl Into<String>) -> LoadError {
    LoadError::InvalidData {
        name: name.into(),
        reason: reason.into(),
    }
}

/// The `QWEN4_PREFIX_SAVES` count of fresh recurrent states for the prefix index, each in its own
/// arena as a slot's in the constructor, allocated before the pool measures the free HBM. The
/// default, 32, applies only on one chip (no second chip, no split layer) and with
/// `QWEN4_PREFILL_BATCH` above 0; absent and off those conditions, or 0, none are allocated.
async fn prefix_saves(
    device: &mut Device,
    layers: usize,
) -> io::Result<Vec<super::qwen4_kvcommit::SavedState>> {
    let default = split_layer().is_none()
        && std::env::var("QWEN4_SECOND_CHIP").is_err()
        && std::env::var("QWEN4_PREFILL_BATCH")
            .is_ok_and(|v| v.parse::<usize>().is_ok_and(|v| v > 0));
    let count = match std::env::var("QWEN4_PREFIX_SAVES") {
        Ok(value) => value
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "QWEN4_PREFIX_SAVES is not a count"))?,
        Err(_) if default => 32,
        Err(_) => 0,
    };
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = layers * GdnSequence::BYTES.next_multiple_of(512);
    let mut saves = Vec::with_capacity(count);
    for _ in 0..count {
        // One allocation a state, as a slot's: thousands of small ones would slow every later
        // allocation.
        let mut arena = qwen4_arena::Arena::new(device, bytes)?;
        let mut deltas = Vec::with_capacity(layers);
        for _ in 0..layers {
            deltas.push(GdnSequence::new_in(device, &mut arena).await?);
        }
        saves.push(super::qwen4_kvcommit::SavedState {
            deltas,
            context: [EOS; 2],
            conv: vec![vec![0.0; WIDE]; (CONV_TAPS - 1) * NGRAM],
        });
    }
    eprintln!(
        "qwen4: prefix saves {count}, {} MiB (QWEN4_PREFIX_SAVES)",
        count * bytes / (1 << 20),
    );
    Ok(saves)
}

/// E4M3 bits as a float.
fn e4m3(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = (bits >> 3) & 0xf;
    let mantissa = (bits & 7) as f32;
    if exponent == 0 {
        sign * mantissa / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent as i32 - 7)
    }
}

/// A checkpoint tensor's values as floats (BF16 or F32).
fn floats(checkpoint: &Checkpoint, name: &str) -> Result<Vec<f32>, LoadError> {
    let held = hold(checkpoint, name)?;
    match held.dtype {
        Dtype::BF16 => Ok((held.bytes().chunks_exact(2))
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()),
        Dtype::F32 => Ok((held.bytes().chunks_exact(4))
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        other => Err(invalid(name, format!("{other:?} is not BF16 or F32"))),
    }
}

fn integers(checkpoint: &Checkpoint, name: &str) -> Result<Vec<i64>, LoadError> {
    let held = hold(checkpoint, name)?;
    match held.dtype {
        Dtype::I64 => Ok((held.bytes().chunks_exact(8))
            .map(|b| i64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect()),
        other => Err(invalid(name, format!("{other:?} is not I64"))),
    }
}

fn hold(checkpoint: &Checkpoint, name: &str) -> Result<Held, LoadError> {
    checkpoint
        .hold(name)
        .ok_or_else(|| LoadError::missing([name.to_owned()]))
}

/// Row `row` of a BF16 matrix of `width` columns.
fn bf16_row(held: &Held, row: usize, width: usize) -> Vec<f32> {
    let bytes = &held.bytes()[row * width * 2..(row + 1) * width * 2];
    (bytes.chunks_exact(2))
        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect()
}

/// `W x` of a row-major [out, in] matrix, FP32 sums rounded to BF16 (Transformers' CPU BF16 linear).
fn linear(weight: &[f32], x: &[f32]) -> Vec<f32> {
    let width = x.len();
    (weight.chunks_exact(width))
        .map(|row| r(row.iter().zip(x).map(|(w, v)| w * v).sum()))
        .collect()
}

/// Qwen4's RMS norm, `x / rms(x) * (1 + w)`, in FP32 over groups of `group`, rounded to BF16.
fn rms_offset(x: &[f32], weight: &[f32], group: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (chunk, w) in x.chunks_exact(group).zip(weight.chunks_exact(group)) {
        let mean = chunk.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let scale = 1.0 / (mean + EPS).sqrt();
        out.extend(chunk.iter().zip(w).map(|(v, w)| r(v * scale * (1.0 + w))));
    }
    out
}

/// One gated delta-net layer's host weights.
struct DeltaHost {
    a: Vec<f32>,
    b: Vec<f32>,
    norm: Vec<f32>,
    /// The gated norm's 128 weights tiled over the 32 heads, on the chip.
    tiled: Row<Half>,
    weights: GdnWeights,
}

/// One attention layer's host weights.
struct AttentionHost {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// `1 + w` of each norm tiled over its heads, on the chip.
    q_rows: qwen4_rope::NormRows<qwen4_rope::Qh>,
    k_rows: qwen4_rope::NormRows<qwen4_rope::Kh>,
    index: IndexerWeights,
    /// `index_qk_proj`, zero-padded from 640 to 1,024 outputs for the projection kernels.
    index_weight: qwen4_project::Dense<Hidden, IndexPadded>,
}

/// The n-gram embedding's table, shared with the thread that builds a batch's rows.
struct NgramTable {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    shards: Vec<Held>,
    shard_rows: usize,
    scale: f32,
}

impl NgramTable {
    /// The n-gram embedding of `token` after `older`, `old`.
    fn row(&self, older: i64, old: i64, token: i64) -> Vec<f32> {
        let shifted = [token, old, if old == EOS { EOS } else { older }];
        let mut embedding = Vec::with_capacity(HIDDEN);
        for head in 0..NGRAM_HEADS {
            let n = head / 8 + 2;
            let mixed = (0..n).fold(0i64, |acc, s| {
                acc ^ shifted[s].wrapping_mul(self.multipliers[s])
            });
            let row = (mixed.rem_euclid(self.sizes[head]) + self.offsets[head]) as usize;
            let shard = &self.shards[row / self.shard_rows];
            let at = row % self.shard_rows * NGRAM_ROW;
            embedding.extend(
                shard.bytes()[at..at + NGRAM_ROW]
                    .iter()
                    .map(|&b| r(e4m3(b) * self.scale)),
            );
        }
        embedding
    }

    /// The BF16 n-gram rows of `tokens` after `context` (the last two tokens), 128 rows a chunk, built on
    /// several threads; and the context after them.
    fn batch_rows(&self, context: [i64; 2], tokens: &[i64]) -> (Vec<Vec<bf16>>, [i64; 2]) {
        let [mut older, mut old] = context;
        let mut contexts = Vec::with_capacity(tokens.len());
        for &token in tokens {
            contexts.push((older, old));
            older = old;
            old = token;
        }
        let threads = std::thread::available_parallelism()
            .map_or(8, |n| n.get())
            .clamp(1, 64);
        let per = tokens.len().div_ceil(threads).max(1);
        let parts: Vec<Vec<bf16>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..tokens.len())
                .step_by(per)
                .map(|first| {
                    let end = (first + per).min(tokens.len());
                    let local_contexts = &contexts[first..end];
                    let local_tokens = &tokens[first..end];
                    scope.spawn(move || {
                        local_contexts
                            .iter()
                            .zip(local_tokens)
                            .flat_map(|((older, old), token)| {
                                to_bf16(&self.row(*older, *old, *token))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("ngram thread"))
                .collect()
        });
        let flat: Vec<bf16> = parts.into_iter().flatten().collect();
        (
            flat.chunks(128 * HIDDEN).map(|c| c.to_vec()).collect(),
            [older, old],
        )
    }
}

/// The n-gram embedding's tables and weights.
struct PleHost {
    ngram: std::sync::Arc<NgramTable>,
    conv: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    device: super::qwen4_ple::PleWeights,
}

impl PleHost {
    /// The PLE injection of a row from its projected key and value rows and the conv `history`,
    /// without touching the slot: the injection and the normalized row the conv would store.
    fn ple_injection(
        &self,
        history: &[Vec<f32>],
        key: &[bf16],
        value: &[bf16],
        h: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let key = rms_offset(&from_bf16(key), &self.norm_key, HIDDEN);
        let value = from_bf16(value);
        let query = rms_offset(h, &self.norm_query, HIDDEN);
        let mut gated = Vec::with_capacity(WIDE);
        for stream in 0..STREAMS {
            let range = stream * HIDDEN..(stream + 1) * HIDDEN;
            let dot: f32 = key[range.clone()]
                .iter()
                .zip(&query[range])
                .map(|(k, q)| r(k * q))
                .sum();
            let g = r(r(dot) / (HIDDEN as f32).sqrt());
            let g = r(g.abs().max(1e-6).sqrt()) * g.signum() * if g == 0.0 { 0.0 } else { 1.0 };
            let s = r(sigmoid(g));
            gated.extend(value.iter().map(|v| r(s * v)));
        }
        let normed = rms_offset(&gated, &self.norm_conv, HIDDEN);
        // Dilated causal conv: taps at t-9, t-6, t-3, t (tap 3 the current row), SiLU.
        let mut out = Vec::with_capacity(WIDE);
        for c in 0..WIDE {
            let w = &self.conv[c * CONV_TAPS..(c + 1) * CONV_TAPS];
            let x = [history[0][c], history[3][c], history[6][c], normed[c]];
            let sum: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
            out.push(r(gated[c] + r(silu(r(sum)))));
        }
        (out, normed)
    }
}

/// A sequence's state on the chip and host.
struct Slot {
    key: Option<u32>,
    used: u64,
    position: usize,
    /// All prompt tokens sent so far, run or not; None once the prompt has ended.
    prompt: Option<Vec<i64>>,
    /// How many of them are collected but not run: `position + behind` is always the tokens sent.
    behind: usize,
    /// How many of its tokens a stored prefix gave (QWEN4_PREFIX_LOG).
    reused: usize,
    /// The branch point: the last multiple of 128 before the prompt departs from a stored entry;
    /// 0 for none. A batch covering it saves the state there; once stored, 0 again.
    branch: usize,
    deltas: Vec<GdnSequence>,
    /// QSA state in attention-layer order (checkpoint layers 3, 7, .., 39).
    index: Vec<IndexSlot>,
    /// Decode rows through this slot, for `QWEN4_INDEX_CHECK`'s 64-row cadence.
    index_decode: usize,
    /// The last two tokens, oldest first.
    context: [i64; 2],
    /// The PLE convolution's input rows at t-3, t-6, t-9 and those between: the last 9, oldest first.
    conv: Vec<Vec<f32>>,
    /// `conv` is behind: a batched step left the rows on the chip; [`Qwen4Engine::conv_home`] brings them back.
    conv_away: bool,
}

/// One sequence's chunks in a prefill batch: `at` is its slot, `tokens` its whole 128-token
/// chunks, `valid` its count of real rows.
struct Run<'a> {
    at: usize,
    slot: &'a mut Slot,
    tokens: Vec<i64>,
    valid: usize,
    /// Each state after the run's first `.0` tokens goes into `.1`; the counts ascend, are
    /// distinct, and each is a multiple of 128, above 0 and at most `valid`.
    /// Launches run on the device in submission order, so a copy submitted after one chunk's
    /// launches and before the next chunk's sees exactly the state between them.
    saves: Vec<(usize, super::qwen4_kvcommit::SavedState)>,
}

/// A prefill batch's chunk: its run's index, its start, and its count of real rows when it is the
/// run's padded last chunk.
#[derive(Clone, Copy)]
struct RunChunk {
    run: usize,
    start: usize,
    tail: usize,
}

/// Whether several users' prompt chunks past the dense window (`qwen4_attn::POSITIONS`) share a
/// batch. Their attention runs a chunk at a time, on the chunk's own slot, without the pipeline that
/// overlaps one sequence's selections; the other kernels take them all together.
/// `QWEN4_PREFILL_SPARSE_USERS=0`: only chunks inside the window, a batch a user past it.
fn sparse_users() -> bool {
    std::env::var("QWEN4_PREFILL_SPARSE_USERS").map_or(true, |v| v != "0")
}

/// The most chunks a prefill batch may hold: QWEN4_PREFILL_BATCH's, the room left in the served
/// context's and BATCH_CHUNKS' — and, a batch of more than 16, the dense window's end, so it never
/// mixes dense and sparse chunks.
fn prefill_cap(batch: usize, position: usize, positions: usize) -> usize {
    let room = positions.saturating_sub(position) / 128;
    let mut cap = batch.min(room).min(super::qwen4_prefill::BATCH_CHUNKS);
    if batch > 16 && position < qwen4_attn::POSITIONS {
        cap = cap.min((qwen4_attn::POSITIONS - position) / 128);
    }
    cap
}

/// Takes the saves a batch of `valid` rows starting at `start` wants, in ascending count: the
/// slot's `branch` when the batch covers it and nothing holds it — in any call, not just the
/// prompt's last — and the text's prefix's end `p` in the call holding the text's end. Points
/// already held, or equal to each other, count once. Each comes back as `(point - start, state)`,
/// from a spare or an evicted entry's state; empty when no save is due.
fn take_batch_save(
    pool: &mut KvPool,
    text: Option<&[i64]>,
    prompt: Option<&[i64]>,
    branch: usize,
    start: usize,
    valid: usize,
    prefix_min: usize,
) -> Vec<(usize, super::qwen4_kvcommit::SavedState)> {
    let mut saves = Vec::new();
    // The branch: its tokens in the call's end text, else the slot's prompt, whichever holds them.
    if branch > 0 && branch >= prefix_min {
        let due = text
            .or(prompt)
            .is_some_and(|all| {
                all.len() >= branch
                    && branch > start
                    && branch <= start + valid
                    && !pool.holds(&all[..branch])
            });
        if due {
            if let Some(state) = pool.take_save() {
                saves.push((branch - start, state));
            }
        }
    }
    // The text's prefix's end, in the call holding the text's end; a point equal to the branch's
    // counts once.
    if let Some(all) = text {
        let p = all.len() / 128 * 128;
        if p >= prefix_min
            && p != branch
            && p > start
            && p <= start + valid
            && !pool.holds(&all[..p])
        {
            if let Some(state) = pool.take_save() {
                saves.push((p - start, state));
            }
        }
    }
    saves
}

/// Stores one state taken for a batch at its point (`point`, a whole token count): the call's end
/// text, else the slot's prompt, whichever holds the point's tokens. A stored branch clears the
/// slot's `branch` and logs it under QWEN4_PREFIX_LOG; a stored text's prefix's end sets the log's
/// flag. A state no text holds, and one an error store refuses, go back to the pool.
fn store_save(
    pool: &mut KvPool,
    at: usize,
    branch: &mut usize,
    ended: Option<&mut (Vec<i64>, bool)>,
    prompt: Option<&[i64]>,
    point: usize,
    state: super::qwen4_kvcommit::SavedState,
    log: bool,
) {
    let tokens = if ended.as_ref().is_some_and(|(text, _)| text.len() >= point) {
        ended.as_ref().map(|(text, _)| text.as_slice())
    } else {
        prompt.filter(|prompt| prompt.len() >= point)
    };
    let Some(tokens) = tokens else {
        pool.give_save(state);
        return;
    };
    if !pool.store_prefix(at, &tokens[..point], state).is_ok() {
        // An error store_prefix gives the state back itself.
        return;
    }
    if point == *branch {
        *branch = 0;
        if log {
            eprintln!("prefix: slot {at}, shared start saved at {point}");
        }
    }
    if let Some((text, flag)) = ended {
        if text.len() / 128 * 128 == point {
            *flag = true;
        }
    }
}

/// Zeros to clear a slot's delta-net state with.
struct Zeros {
    state: qwen4_gdn::State,
    key: qwen4_gdn::KeyRow,
    value: qwen4_gdn::ValueRow,
}

struct Slots {
    slots: Vec<Slot>,
    clock: u64,
    /// Shared with every slot so reservation and release can borrow the allocator and slot together.
    pool: KvPool,
}

/// Tensors the chunk prefill makes once: mixer offsets repeated over 128 rows, padded shared gates.
#[derive(Default)]
struct PrefillCache {
    offsets: HashMap<String, std::sync::Arc<super::qwen4_prefill::Rows<Wide>>>,
    gate16: HashMap<usize, std::sync::Arc<super::qwen4_prefill::GateRows16>>,
}

/// Qwen4 MoE's text model, version 1 of the engine's call.
pub struct Qwen4 {
    /// Chunk-prefill tensors made on first use (`prefill_chunk`).
    prefill_cache: std::sync::Mutex<PrefillCache>,
    prefill: tokio::sync::Mutex<super::qwen4_prefill::PrefillWorkspace>,
    projections: Projections,
    greedy: qwen4_project::Greedy,
    /// Our LM head (`qwen4_gemv::lm_head`) and its tail fill, unless QWEN4_FOM_HEAD.
    head: Option<(qwen4_gemv::HeadWeight, qwen4_gemv::HeadFixRow)>,
    /// The block-FP8 LM head (`qwen4_head8::lm_head8`) under QWEN4_FP8_HEAD, in place of `head`.
    /// Layer 0's qkv, z and out in block FP8 (QWEN4_GEMV8_CHECK), to check `qwen4_gemv8` against
    /// the BF16 GEMVs on real rows.
    gemv8_probe: Option<(
        (qwen4_gemv8::WIDE8Codes, qwen4_gemv8::WIDE8Scales),
        (qwen4_gemv8::HALF8Codes, qwen4_gemv8::HALF8Scales),
        (qwen4_gemv8::FROM_HALF8Codes, qwen4_gemv8::FROM_HALF8Scales),
    )>,
    /// Each layer's qkv (GDN) or q (attention) projection in block FP8, under QWEN4_FP8_DENSE.
    dense8: HashMap<usize, Dense8Layer>,
    head8: Option<(
        qwen4_head8::HeadCodes,
        qwen4_head8::HeadScales,
        qwen4_gemv::HeadFixRow,
    )>,
    /// fom's top-8 router and each layer's shared-expert gate row on the chip.
    router: qwen4_route::Router,
    gate_rows: Vec<Row<Hidden>>,
    hyper: HyperConnections,
    embed: Held,
    deltas: HashMap<usize, DeltaHost>,
    attentions: HashMap<usize, AttentionHost>,
    shared_gates: Vec<Vec<f32>>,
    ple: PleHost,
    rotary: Vec<f32>,
    positions: usize,
    cache_blocks: std::sync::atomic::AtomicUsize,
    zeros: Zeros,
    slots: tokio::sync::Mutex<Slots>,
    scratch: Scratch,
    /// The residual streams of a batched decode step, made on first use (`step_batch`).
    batch_streams: tokio::sync::Mutex<Option<HbmBuffer>>,
    /// Host staging of `batch_streams` in huge pages, taken for a step's transfers and put back. The
    /// rows past [`SLOTS`] are always zero.
    batch_staging: std::sync::Mutex<Option<super::qwen4_hugebuf::HugeBuf>>,
    /// The next call's token buffer, allocated while the chip still runs a step.
    token_spare: std::sync::Mutex<Option<HbmBuffer>>,
    /// The batched step's n-gram history on the chip, made at its first use.
    ple_ring: tokio::sync::Mutex<Option<super::qwen4_ple16::PleRing>>,
    /// The users' row buffers of a batched step's attention layers.
    batch_attn: tokio::sync::Mutex<Option<super::qwen4_prefill::UserRows>>,
    /// The batched step's per-user sparse score regions, made by the warm-up.
    batch_scores: tokio::sync::Mutex<Option<super::qwen4_index_score::UserScores>>,
    /// The batched step's GDN group indices and spare sequences, made on first use.
    batch_gdn: tokio::sync::Mutex<Option<super::qwen4_gdn::GdnUsers>>,
    /// The batched decode step's MoE scratch and routing tables, made on first use.
    batch_moe: tokio::sync::Mutex<
        Option<(
            super::qwen4_prefill::MoeUsersScratch,
            (super::qwen4_rows16::RowsRanks, super::qwen4_rows16::RowsShifts),
        )>,
    >,
    /// The batched step's head buffers, made at its first use.
    batch_head: tokio::sync::Mutex<Option<super::qwen4_head16::HeadUsers>>,
    /// The final mixer's offsets repeated for the batched head's rows, made at the load as the
    /// layers' are.
    final_offsets: super::qwen4_prefill::Rows<Wide>,
    /// The chip that runs the upper layers, if this one runs only the lower ones.
    second: Option<SecondChip>,
    /// What the joint launches of two chips use, and which of the two this engine is.
    share: Option<(std::sync::Arc<super::qwen4_share::Share>, usize)>,
    /// The engine on the pair's other chip, if this one is the server's.
    partner: Option<Partner>,
    /// The RMS norm (no weight, epsilon `EPS`) the gated norm kernel applies.
    tail_norm: qwen4_tail::Norm,
}

/// The QSA index's words of `slot`'s `position`: the ring slot, the block key's offset (the sink's unless the position
/// completes a block) and the token's offset in the pools.
fn index_control(pool: &KvPool, slot: usize, position: usize) -> io::Result<[i32; 3]> {
    const BLOCK: usize = qwen4_kvpool::QSA_BLOCK;
    let table = pool.table(slot)?;
    let complete = position % BLOCK == BLOCK - 1;
    let block_key = if complete { table.block_key_offset(position / BLOCK) } else { pool.block_key_sink_offset() };
    Ok([(position % BLOCK) as i32, block_key, table.token_offset(position)])
}

/// The buffers the host writes once per position: the position's pooled decode table and bias, its
/// rotary angles, and the QSA index's angles and control; [`Scratch::places`] holds one a slot.
struct Place {
    decode_table: HbmBuffer,
    decode_bias: HbmBuffer,
    /// The position's rotary angles: query cos, sin ([16, 32] FP32 each), key cos, sin ([2, 32]).
    angles: HbmBuffer,
    /// The QSA index projection's query/key angles, ring slot and pool offset.
    index_angles: HbmBuffer,
    index_control: HbmBuffer,
}

impl Place {
    fn new(arena: &mut qwen4_arena::Arena, decode_table: HbmBuffer, index_angles: HbmBuffer) -> io::Result<Self> {
        Ok(Self {
            decode_table,
            decode_bias: arena.take(qwen4_kvattn_decode::Bias::size())?,
            angles: arena.take(2 * (16 + 2) * 32 * 4)?,
            index_angles,
            index_control: arena.take(3 * 4)?,
        })
    }
}

/// Device rows one token's chained launches write, reused by every token (calls run one at a time).
struct Scratch {
    hc: HcScratch,
    qkv: HbmBuffer,
    z: HbmBuffer,
    q: HbmBuffer,
    k: HbmBuffer,
    v: HbmBuffer,
    logits: HbmBuffer,
    lm: HbmBuffer,
    ab: HbmBuffer,
    o: HbmBuffer,
    /// The input of `out_proj` / `o_proj`, [Half] BF16.
    core: HbmBuffer,
    /// A branch's output row, [Hidden] BF16.
    y: HbmBuffer,
    /// The experts' rows, [16, Hidden] BF16, and their weights, [16] BF16.
    rows: HbmBuffer,
    weights: HbmBuffer,
    /// Attention's scaled query, [2 KV heads, 8 groups, 256] FP32.
    staged: HbmBuffer,
    /// The key and value rows the prologue writes before their pool commit.
    key: HbmBuffer,
    value: HbmBuffer,
    /// Attention's attended rows, [16 heads, 256] BF16.
    attended: HbmBuffer,
    /// The shared expert's output row, [Hidden] BF16.
    shared: HbmBuffer,
    /// The greedy token, [1 # 4] i32.
    token: HbmBuffer,
    /// The chip's routing: picked experts ([8, 1 # 2] i32), weights ([8, 1 # 8] FP32), the shared gate.
    picked: HbmBuffer,
    pick_weights: HbmBuffer,
    shared_gate: HbmBuffer,
    /// The QSA index projection ([640] BF16), written by the index launch.
    index_projected: HbmBuffer,
    /// One [`Place`] a slot: the five buffers the host writes per position.
    places: Vec<Place>,
    /// The same positions as `index_commit16` takes them; its rows of angles are the places'.
    index16: super::qwen4_index16::Positions,
    /// The places' decode tables side by side.
    tables: HbmBuffer,
    qsa: super::qwen4_index_score::ScoreScratch,
    qsa_next: super::qwen4_index_score::ScoreScratch,
    /// The scores of the chunks in flight in [`super::qwen4_prefill::AttnAhead`].
    qsa_ahead: Vec<super::qwen4_index_score::ScoreScratch>,
}

impl Scratch {
    async fn new(device: &mut Device, positions: usize) -> io::Result<Self> {
        // ~1.2 MiB: the shared rows, the LM head's logits and 16 places a slot.
        let mut arena = qwen4_arena::Arena::new(device, 4 << 20)?;
        let index16 = super::qwen4_index16::Positions::new(&mut arena)?;
        const ANGLES: usize = 2 * (4 + 1) * 32 * 4;
        let tables = arena.take(SLOTS * super::qwen4_index_score::TABLE)?;
        Ok(Self {
            hc: HcScratch::new(&mut arena)?,
            qkv: arena.take(8192 * 2)?,
            z: arena.take(4096 * 2)?,
            q: arena.take(8192 * 2)?,
            k: arena.take(512 * 2)?,
            v: arena.take(512 * 2)?,
            logits: arena.take(256 * 2)?,
            lm: arena.take(qwen4_project::Padded::SIZE * 2)?,
            ab: arena.take(256 * 2)?,
            o: arena.take(4096 * 2)?,
            core: arena.take(4096 * 2)?,
            y: arena.take(HIDDEN * 2)?,
            rows: arena.take(16 * HIDDEN * 2)?,
            weights: arena.take(16 * 2)?,
            staged: arena.take(2 * 8 * 256 * 4)?,
            key: arena.take(qwen4_attn::Row::size())?,
            value: arena.take(qwen4_attn::Row::size())?,
            attended: arena.take(16 * 256 * 2)?,
            shared: arena.take(HIDDEN * 2)?,
            token: arena.take(16)?,
            picked: arena.take(64)?,
            pick_weights: arena.take(256)?,
            shared_gate: arena.take(8)?,
            index_projected: arena.take(IndexPadded::SIZE * 2)?,
            places: (0..SLOTS)
                .map(|u| {
                    let angles = index16.angles.alias(u * ANGLES..(u + 1) * ANGLES).map_err(other)?;
                    const TABLE: usize = super::qwen4_index_score::TABLE;
                    let table = tables.alias(u * TABLE..u * TABLE + qwen4_kvattn_decode::Table::size());
                    Place::new(&mut arena, table.map_err(other)?, angles)
                })
                .collect::<io::Result<_>>()?,
            index16,
            tables,
            qsa: super::qwen4_index_score::ScoreScratch::new(device, positions).await?,
            qsa_next: super::qwen4_index_score::ScoreScratch::new(device, positions).await?,
            qsa_ahead: {
                let count = if super::qwen4_prefill::qsa_ahead() { 2 * super::qwen4_prefill::AHEAD } else { 0 };
                let mut scratch = Vec::with_capacity(count);
                for _ in 0..count {
                    scratch.push(super::qwen4_index_score::ScoreScratch::new(device, positions.min(super::qwen4_prefill::AHEAD_POSITIONS)).await?);
                }
                scratch
            },
        })
    }
}

impl Implements for Qwen4 {
    const SIZE: &'static str = "35B-A3B";
    const CLASS: Class = Class {
        family: "qwen4_moe",
        name: "ForConditionalGeneration",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <furiosa_opt_models::models::decoder::hybrid::qwen4_moe::Weights as Implements>::scope(
            source,
        )
    }
}

impl<'a> Load<&'a Checkpoint> for Qwen4 {
    /// With `QWEN4_SECOND_CHIP=N`, chip N loads the model too, at the same time, and runs the layers
    /// from `QWEN4_SPLIT_LAYER` (default: the middle) and the head for this one ([`SecondChip`]).
    fn load(context: &mut Context<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        profile::trace_start();
        if super::qwen4_share::sharing() {
            return Self::load_pair(context, checkpoint);
        }
        let Some(chip) = std::env::var("QWEN4_SECOND_CHIP").ok() else {
            return Self::load_one(context, checkpoint);
        };
        let chip: u8 = (chip.parse()).map_err(|_| invalid("QWEN4_SECOND_CHIP", "expected a chip index"))?;
        let split = split_layer().unwrap_or(LAYERS / 2);
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(move || -> Result<(Device, Self), LoadError> {
                let placement = furiosa_opt_std::Placement { chips: vec![chip], pes: 0..8 };
                let mut device = Device::new(placement)
                    .map_err(|e| invalid("QWEN4_SECOND_CHIP", e.to_string()))?;
                let engine = Self::load_one(&mut Context::new(&mut device), checkpoint)?;
                Ok((device, engine))
            });
            (Self::load_one(context, checkpoint), second.join().expect("the second chip's load"))
        });
        let (mut first, (device, second)) = (first?, second?);
        use std::sync::atomic::Ordering::Relaxed;
        first.cache_blocks.fetch_min(second.cache_blocks.load(Relaxed), Relaxed);
        eprintln!("qwen4: layers {split}..{LAYERS} and the head on chip {chip}");
        first.second = Some(SecondChip::start(device, second, split)?);
        Ok(first)
    }
}

impl Qwen4 {
    /// Two engines, one on each chip of `FURIOSA_PAIR`, whose decode steps share one run of the experts
    /// ([`super::qwen4_share`]). This one is the server's; the other runs on its own thread ([`Partner`]).
    fn load_pair(context: &mut Context<'_>, checkpoint: &Checkpoint) -> Result<Self, LoadError> {
        let fail = |error: io::Error| invalid("QWEN4_SHARE", error.to_string());
        let pair = std::env::var("FURIOSA_PAIR").unwrap_or_default();
        let chips: Vec<u8> = pair.split(',').filter_map(|chip| chip.trim().parse().ok()).collect();
        let own = context.device().placement().chips[0];
        let &[first, other] = chips.as_slice() else {
            return Err(invalid("QWEN4_SHARE", "FURIOSA_PAIR names the two chips, as 4,5"));
        };
        if first != own {
            return Err(invalid("QWEN4_SHARE", format!("the server runs on chip {own}, not on FURIOSA_PAIR's first")));
        }
        let (engine, partner) = std::thread::scope(|scope| {
            let partner = scope.spawn(move || -> Result<(Device, Self), LoadError> {
                let placement = furiosa_opt_std::Placement { chips: vec![other], pes: 0..8 };
                let mut device = Device::new(placement).map_err(|e| invalid("QWEN4_SHARE", e.to_string()))?;
                let engine = Self::load_one(&mut Context::new(&mut device), checkpoint)?;
                Ok((device, engine))
            });
            (Self::load_one(context, checkpoint), partner.join().expect("the partner's load"))
        });
        let (mut engine, (mut device, mut partner)) = (engine?, partner?);
        use std::sync::atomic::Ordering::Relaxed;
        // Users go to either chip, so a request may count only on what one chip holds.
        engine.cache_blocks.fetch_min(partner.cache_blocks.load(Relaxed), Relaxed);
        let banks = (engine.projections.banks().iter().zip(partner.projections.banks()))
            .map(|(a, b)| [a, b])
            .collect();
        let weights = |layer: usize| -> io::Result<super::qwen4_share_weights::Ordered> {
            let mut scales: [Vec<f32>; 3] = Default::default();
            for (gate, up, down) in expert_scales(checkpoint, layer).map_err(other_debug)? {
                for (all, one) in scales.iter_mut().zip([gate, up, down]) {
                    all.extend(one);
                }
            }
            let read = |name: &str| -> io::Result<Vec<u8>> {
                let held = hold(checkpoint, &format!("{P}.layers.{layer}.mlp.{name}")).map_err(other_debug)?;
                if held.dtype != Dtype::BF16 {
                    return Err(io::Error::other(format!("{name} is not BF16")));
                }
                Ok(held.bytes().to_vec())
            };
            super::qwen4_share::weights(read, scales)
        };
        let share = block_on(super::qwen4_share::Share::load([context.device(), &device], banks, weights));
        let share = std::sync::Arc::new(share.map_err(fail)?);
        engine.share = Some((share.clone(), 0));
        partner.share = Some((share, 1));
        block_on(engine.warm_share(context.device())).map_err(fail)?;
        block_on(partner.warm_share(&mut device)).map_err(fail)?;
        eprintln!("qwen4: chips {own} and {other} share their experts, {} users", 2 * SLOTS);
        engine.partner = Some(Partner::start(device, partner)?);
        Ok(engine)
    }

    /// The first runs of the images that only a shared step launches.
    async fn warm_share(&self, device: &mut Device) -> io::Result<()> {
        let mut work = Vec::new();
        let buffer = HbmBuffer::alloc(device, super::qwen4_prefill::StreamRows::size()).map_err(other)?;
        let mut rows = qwen4_arena::tensor(&buffer)?;
        for _ in 0..3 {
            self.share_mix(device, 0, &mut rows, &mut work).await?;
            self.share_back(device, 0, &mut rows, &mut work).await?;
        }
        qwen4_arena::finish(device, work, &[]).await.map(drop)
    }

    /// The batched step's buffers of a MoE half, made at its first use.
    async fn moe_scratch(&self, device: &mut Device) -> io::Result<tokio::sync::MappedMutexGuard<'_, MoeBuffers>> {
        let mut moe = self.batch_moe.lock().await;
        if moe.is_none() {
            let scratch = super::qwen4_prefill::MoeUsersScratch::new(device).await?;
            let tables = super::qwen4_rows16::tables(device).await?;
            *moe = Some((scratch, tables));
        }
        Ok(tokio::sync::MutexGuard::map(moe, |moe| moe.as_mut().expect("just made")))
    }

    /// Mixes the step's streams into this chip's rows of the joint launch.
    async fn share_mix(
        &self,
        device: &mut Device,
        layer: usize,
        rows: &mut super::qwen4_prefill::StreamRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_front16::first;
        let (share, side) = self.share.as_ref().expect("a shared step has a partner");
        let mixer = format!("{P}.layers.{layer}.mlp_hyper_connection");
        let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
        let inject = inject.ok_or_else(|| io::Error::other(format!("{mixer} has no inject")))?;
        let offsets = first(&*self.prefill_offsets(device, &mixer, offset).await?)?;
        let moe = self.moe_scratch(device).await?;
        let (mut x, _) = share.rows(*side)?;
        let mut gates = moe.0.gates16()?;
        let args = (&mut *device, &offsets, (down, up, inject), &first(&*rows)?, (&mut x, &mut gates));
        work.push(qwen4_arena::pending(launch(super::qwen4_front16_lap::moe_mix_rows16, args).submit()));
        Ok(())
    }

    /// Adds this chip's rows of the joint launch to the step's streams.
    async fn share_back(
        &self,
        device: &mut Device,
        _layer: usize,
        rows: &mut super::qwen4_prefill::StreamRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_front16::first;
        let (share, side) = self.share.as_ref().expect("a shared step has a partner");
        let moe = self.moe_scratch(device).await?;
        let (_, y) = share.rows(*side)?;
        let gates = moe.0.gates16()?;
        let args = (&mut *device, &mut first(&*rows)?, &y, &gates);
        work.push(qwen4_arena::pending(launch(super::qwen4_share::share_back16, args).submit()));
        Ok(())
    }
}

/// The scales of layer `layer`'s experts: 64 blocks each of gate, up and down.
fn expert_scales(checkpoint: &Checkpoint, layer: usize) -> Result<Vec<([f32; 64], [f32; 64], [f32; 64])>, LoadError> {
    (0..256)
        .map(|e| {
            let block = |part: &str| -> Result<[f32; 64], LoadError> {
                let at = format!("{P}.layers.{layer}.mlp.experts.{e}.{part}");
                let v = floats(checkpoint, &format!("{at}.weight_scale_inv"))
                    .or_else(|_| floats(checkpoint, &format!("{at}.weight_scale")))?;
                v.try_into().map_err(|_| invalid(&at, "expected 64 block scales"))
            };
            Ok((block("gate_proj")?, block("up_proj")?, block("down_proj")?))
        })
        .collect()
}

fn other_debug(error: LoadError) -> io::Error {
    io::Error::other(format!("{error:?}"))
}

type MoeBuffers = (
    super::qwen4_prefill::MoeUsersScratch,
    (super::qwen4_rows16::RowsRanks, super::qwen4_rows16::RowsShifts),
);

/// One request of a call with its tokens on the host.
struct Given {
    tokens: Vec<i64>,
    rows: std::ops::Range<usize>,
    cached: usize,
    blocks: Vec<Vec<u32>>,
}

impl Given {
    /// The block that names the user for as long as it runs.
    fn key(&self) -> io::Result<u32> {
        (self.blocks.get(1).and_then(|ids| ids.first()).copied())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a request holds a delta-net block"))
    }
}

/// The partner's part of a call: its number, whether the server's chip has a part too, the kept rows and the requests.
type Part = (u64, bool, Vec<usize>, Vec<Given>);
type PartReply = tokio::sync::oneshot::Sender<io::Result<Vec<i32>>>;

/// The engine on the pair's other chip, on a thread that owns its device, and which chip runs which user.
struct Partner {
    /// `None` once dropped.
    jobs: Option<std::sync::mpsc::SyncSender<(Part, PartReply)>>,
    /// Each user's chip, the last call that had it, and whether that call left it inside its prompt.
    chips: std::sync::Mutex<HashMap<u32, (usize, u64, bool)>>,
    calls: std::sync::atomic::AtomicU64,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Partner {
    /// A user no call had for this many surely gave its slot up.
    const GONE: u64 = 64;
    /// A user inside its prompt may wait for its turn longer; after this many calls it was cancelled.
    const WAITS: u64 = 4096;

    fn start(mut device: Device, engine: Qwen4) -> Result<Self, LoadError> {
        let (jobs, queue) = std::sync::mpsc::sync_channel::<(Part, PartReply)>(1);
        let work = move || {
            for ((call, paired, kept, sequences), reply) in queue {
                let turn = engine.turn(call, paired);
                // The server's side may have failed and gone: nobody to tell.
                let _ = reply.send(block_on(engine.run(&mut device, &kept, sequences, turn)));
            }
        };
        let worker = std::thread::Builder::new().name("qwen4-partner".into()).spawn(work);
        Ok(Self {
            jobs: Some(jobs),
            chips: Default::default(),
            calls: std::sync::atomic::AtomicU64::new(1),
            worker: Some(worker.map_err(|e| invalid("QWEN4_SHARE", e.to_string()))?),
        })
    }

    /// Each request's chip: a known user's own, a new one the chip with fewer users. Every running user is in every call
    /// but those that wait inside their prompt, so a user that this call does not have ended: counted on, it would send
    /// the next prompts all to one chip. Only a chip that might still hold 16 is passed over.
    fn route(&self, call: u64, kept: &[usize], sequences: &[Given]) -> io::Result<Vec<usize>> {
        let mut chips = self.chips.lock().map_err(other)?;
        let mut sides = vec![0; sequences.len()];
        let inside = |s: &Given| !kept.iter().any(|row| s.rows.contains(row));
        // The known first: they count when the new ones choose.
        for (sequence, side) in sequences.iter().zip(&mut sides) {
            let key = sequence.key()?;
            if sequence.cached == 0 {
                chips.remove(&key);
                continue;
            }
            let user = chips.get_mut(&key).ok_or_else(|| io::Error::other("a continued user runs on no chip"))?;
            (user.1, user.2) = (call, inside(sequence));
            *side = user.0;
        }
        let mut tokens = [0; 2];
        for (sequence, &side) in sequences.iter().zip(&sides).filter(|(s, _)| s.cached > 0) {
            tokens[side] += sequence.tokens.len();
        }
        for (sequence, side) in sequences.iter().zip(&mut sides).filter(|(s, _)| s.cached == 0) {
            let load = |chip: usize| {
                let waits = |user: &&(usize, u64, bool)| user.2 && call - user.1 < Self::WAITS;
                let here = || chips.values().filter(move |user| user.0 == chip);
                let users = here().filter(|user| user.1 == call || waits(user)).count();
                let recent = here().filter(|user| call - user.1 < Self::GONE || waits(user)).count();
                (recent >= SLOTS, users, tokens[chip])
            };
            *side = usize::from(load(1) < load(0));
            tokens[*side] += sequence.tokens.len();
            chips.insert(sequence.key()?, (*side, call, inside(sequence)));
        }
        Ok(sides)
    }

    /// Runs a call on both chips at once: the tokens of `kept`, in order.
    async fn call(
        &self,
        engine: &Qwen4,
        device: &mut Device,
        kept: &[usize],
        sequences: Vec<Given>,
    ) -> io::Result<Vec<i32>> {
        let gone = || io::Error::other("the partner's thread ended");
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sides = self.route(call, kept, &sequences)?;
        let mut parts: [Vec<Given>; 2] = Default::default();
        for (sequence, side) in sequences.into_iter().zip(sides) {
            parts[side].push(sequence);
        }
        let of = |part: &[Given]| -> Vec<usize> {
            (kept.iter().copied()).filter(|row| part.iter().any(|s| s.rows.contains(row))).collect()
        };
        let rows = [of(&parts[0]), of(&parts[1])];
        let log = std::env::var_os("QWEN4_SHARE_LOG").map(|_| {
            let part = |p: &[Given]| (p.len(), p.iter().map(|s| s.tokens.len()).sum::<usize>());
            (Instant::now(), part(&parts[0]), part(&parts[1]))
        });
        let [own, theirs] = parts;
        let paired = !own.is_empty() && !theirs.is_empty();
        let answer = if theirs.is_empty() {
            None
        } else {
            let (reply, answer) = tokio::sync::oneshot::channel();
            let part = (call, paired, rows[1].clone(), theirs);
            self.jobs.as_ref().ok_or_else(gone)?.send((part, reply)).map_err(|_| gone())?;
            Some(answer)
        };
        let own = match own.is_empty() {
            true => Ok(Vec::new()),
            false => engine.run(device, &rows[0], own, engine.turn(call, paired)).await,
        };
        let alone = log.as_ref().map(|(start, ..)| start.elapsed());
        // The partner ends its part before an error of this chip goes out: the next call finds it idle.
        let theirs = match answer {
            Some(answer) => answer.await.map_err(|_| gone())?,
            None => Ok(Vec::new()),
        };
        if let (Some((start, a, b)), Some(alone)) = (log, alone) {
            eprintln!("share: call {call}, users and tokens {a:?} {b:?}, own part {alone:.1?}, both {:.1?}", start.elapsed());
        }
        let mut tokens = vec![0; kept.len()];
        for (rows, part) in rows.iter().zip([own?, theirs?]) {
            for (row, token) in rows.iter().zip(part) {
                tokens[kept.iter().position(|k| k == row).expect("a kept row")] = token;
            }
        }
        Ok(tokens)
    }
}

impl Drop for Partner {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The part of a call the second chip runs: the layers from the split on, for the slots the first chip
/// names, over the residual streams its layers left. `position` is the slot's before the job; the
/// two chips must agree on it.
enum Upper {
    Clear(usize),
    Batch { at: usize, position: usize, tokens: Vec<i64>, streams: StreamImage, keep: bool },
    Chunk { at: usize, position: usize, tokens: Vec<i64>, streams: Vec<bf16>, keep: bool },
    Step { at: usize, position: usize, token: i64, stream: Vec<bf16>, keep: bool },
    /// Every user's `(slot index, position, token)` of a batched step.
    Users { users: Vec<(usize, usize, i64)>, streams: Vec<bf16> },
}

/// A prompt batch's residual streams on the host, chunk after chunk, in hugepage memory that pdma reads
/// and writes in place. Buffers are recycled: at most the few batches on their way exist.
struct StreamImage {
    /// `None` once dropped.
    bytes: Option<super::qwen4_hugebuf::HugeBuf>,
    chunks: usize,
}

static FREE_STREAMS: std::sync::Mutex<Vec<super::qwen4_hugebuf::HugeBuf>> =
    std::sync::Mutex::new(Vec::new());

impl StreamImage {
    /// Bytes of one 128-token chunk's streams.
    const CHUNK: usize = 128 * WIDE * 2;

    /// Reads `rows` in one transfer, once the launches that write them ended.
    async fn fetch(
        device: &mut Device,
        rows: Vec<super::qwen4_prefill::StreamRows>,
    ) -> io::Result<Self> {
        let free = FREE_STREAMS.lock().unwrap().pop();
        let mut image = Self {
            bytes: Some(free.unwrap_or_else(|| super::qwen4_hugebuf::HugeBuf::new(16 * Self::CHUNK))),
            chunks: rows.len(),
        };
        let buffers: Vec<HbmBuffer> = rows.into_iter().map(HbmTensor::into_buffer).collect();
        let bytes = image.bytes.as_mut().expect("held until dropped");
        let pairs = (buffers.iter().zip(bytes.chunks_exact_mut(Self::CHUNK)))
            .map(|(rows, bytes)| Ok((rows.slice(0, ..).map_err(other)?, bytes)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_host(pairs).await.map_err(other)?;
        Ok(image)
    }

    /// Writes the chunks into `outputs`, in one transfer.
    async fn upload(
        self,
        device: &mut Device,
        outputs: &[HbmBuffer],
    ) -> io::Result<Vec<super::qwen4_prefill::StreamRows>> {
        let outputs = &outputs[..self.chunks];
        let mut places = (outputs.iter())
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        let bytes = self.bytes.as_ref().expect("held until dropped");
        let pairs = (bytes.chunks_exact(Self::CHUNK).zip(places.iter_mut()))
            .map(|(bytes, place)| Ok((bytes, place.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        outputs.iter().map(qwen4_arena::tensor).collect()
    }
}

impl Drop for StreamImage {
    fn drop(&mut self) {
        if let Some(bytes) = self.bytes.take() {
            FREE_STREAMS.lock().unwrap().push(bytes);
        }
    }
}

/// The tokens a job selects: none unless it keeps its last row, one a user for a batched step.
type UpperReply = io::Result<Vec<i32>>;

/// The second chip: a thread that owns its device and a whole engine, and runs [`Upper`] jobs in the
/// order they come. The first chip goes on while a job whose tokens nobody needs runs, so
/// consecutive prompt batches overlap.
struct SecondChip {
    split: usize,
    /// `None` once dropped. Two jobs may wait, each up to 32 MB of streams.
    jobs: Option<std::sync::mpsc::SyncSender<(Upper, tokio::sync::oneshot::Sender<UpperReply>)>>,
    /// Replies of jobs nobody awaited yet, oldest first: they carry only failures.
    waiting: std::sync::Mutex<Vec<tokio::sync::oneshot::Receiver<UpperReply>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SecondChip {
    fn start(mut device: Device, engine: Qwen4, split: usize) -> Result<Self, LoadError> {
        let (jobs, queue) = std::sync::mpsc::sync_channel::<(
            Upper,
            tokio::sync::oneshot::Sender<UpperReply>,
        )>(2);
        let worker = std::thread::Builder::new()
            .name("qwen4-second-chip".into())
            .spawn(move || {
                for (job, reply) in queue {
                    // The first chip may have failed and gone: nobody to tell.
                    let _ = reply.send(block_on(engine.upper(&mut device, split, job)));
                }
            })
            .map_err(|e| invalid("QWEN4_SECOND_CHIP", e.to_string()))?;
        Ok(Self {
            split,
            jobs: Some(jobs),
            waiting: Default::default(),
            worker: Some(worker),
        })
    }

    /// Queues `job`; with `wait`, returns its tokens once it and every job before it ended. Without, a
    /// failure shows at a later call.
    async fn run(&self, job: Upper, wait: bool) -> UpperReply {
        let gone = || io::Error::other("the second chip's thread ended");
        let (reply, answer) = tokio::sync::oneshot::channel();
        let t = Instant::now();
        (self.jobs.as_ref().ok_or_else(gone)?)
            .send((job, reply))
            .map_err(|_| gone())?;
        profile::record("second.queue", t);
        let before = std::mem::take(&mut *self.waiting.lock().unwrap());
        let mut running = Vec::new();
        for mut answer in before {
            if wait {
                answer.await.map_err(|_| gone())??;
                continue;
            }
            match answer.try_recv() {
                Ok(ended) => drop(ended?),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => running.push(answer),
                Err(_) => return Err(gone()),
            }
        }
        if wait {
            let tokens = answer.await.map_err(|_| gone())?;
            profile::record("second.wait", t);
            return tokens;
        }
        running.push(answer);
        *self.waiting.lock().unwrap() = running;
        Ok(Vec::new())
    }
}

impl Drop for SecondChip {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Qwen4 {
    fn load_one(context: &mut Context<'_>, checkpoint: &Checkpoint) -> Result<Self, LoadError> {
        let device = context.device();
        let mut projections = Projections::load(device, checkpoint, |layer| {
            eprintln!("qwen4: layer {layer} projections loaded")
        })?;
        let fail = |error: io::Error| invalid("qwen4 load", error.to_string());
        for layer in 0..LAYERS {
            let blocks = expert_scales(checkpoint, layer)?;
            let tables = super::qwen4_batch::scale_tables(&blocks);
            let wide = super::qwen4_experts_wide::scale_tables(&blocks);
            block_on(projections.push_scale_tables(device, tables, wide)).map_err(fail)?;
        }
        let mut hyper = block_on(HyperConnections::new(device, EPS)).map_err(fail)?;
        let raw = |v: Vec<f32>| to_bf16(&v);
        let mut mixer =
            |device: &mut Device, name: String, inject: bool| -> Result<(), LoadError> {
                let offset = floats(checkpoint, &format!("{name}.hc_norm.weight"))?;
                let down: Vec<f32> =
                    floats(checkpoint, &format!("{name}.input_mix_weight_down.weight"))?
                        .iter()
                        .map(|v| v / STREAMS as f32)
                        .collect();
                let up = floats(checkpoint, &format!("{name}.input_mix_weight_up.weight"))?;
                let inject = match inject {
                    true => {
                        let mut w: Vec<f32> =
                            floats(checkpoint, &format!("{name}.block_inject_weight.weight"))?
                                .iter()
                                .map(|v| v / STREAMS as f32)
                                .collect();
                        w.resize(Gates::SIZE * WIDE, 0.0);
                        Some(raw(w))
                    }
                    false => None,
                };
                block_on(hyper.add(device, name, raw(offset), raw(down), raw(up), inject))
                    .map_err(fail)
            };
        for layer in 0..LAYERS {
            for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
                mixer(device, format!("{P}.layers.{layer}.{part}"), true)?;
            }
        }
        mixer(device, format!("{P}.hyper_connection_mixer"), false)?;
        // The final mixer's offsets repeated for the batched head's rows, as the layers' are,
        // made once.
        let final_offsets = {
            let (_, offset, _, _, _) = hyper
                .parts(&format!("{P}.hyper_connection_mixer"))
                .map_err(fail)?;
            block_on(super::qwen4_prefill::row_offsets(device, offset)).map_err(fail)?
        };

        let mut deltas = HashMap::new();
        let mut attentions = HashMap::new();
        let mut shared_gates = Vec::new();
        for layer in 0..LAYERS {
            let at = format!("{P}.layers.{layer}");
            shared_gates.push(floats(
                checkpoint,
                &format!("{at}.mlp.shared_expert_gate.weight"),
            )?);
            if is_attention(layer) {
                let q_norm = floats(checkpoint, &format!("{at}.self_attn.q_norm.weight"))?;
                let k_norm = floats(checkpoint, &format!("{at}.self_attn.k_norm.weight"))?;
                let tiled = |w: &[f32], heads: usize| -> Vec<f32> {
                    (0..heads).flat_map(|_| w.iter().map(|v| 1.0 + v)).collect()
                };
                let q_rows = block_on(put(device, tiled(&q_norm, 16))).map_err(fail)?;
                let k_rows = block_on(put(device, tiled(&k_norm, 2))).map_err(fail)?;
                let index_q = floats(
                    checkpoint,
                    &format!("{at}.self_attn.indexer.q_layernorm.weight"),
                )?;
                let index_k = floats(
                    checkpoint,
                    &format!("{at}.self_attn.indexer.k_layernorm.weight"),
                )?;
                let index = block_on(IndexerWeights::new(device, raw(index_q), raw(index_k)))
                    .map_err(fail)?;
                let index_name = format!("{at}.self_attn.indexer.index_qk_proj.weight");
                let held = hold(checkpoint, &index_name)?;
                if held.shape != [640, HIDDEN] || held.dtype != Dtype::BF16 {
                    return Err(invalid(&index_name, "expected [640, 2048] BF16"));
                }
                let mut index_weight: Vec<bf16> = held
                    .bytes()
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                index_weight.resize(IndexPadded::SIZE * HIDDEN, bf16::from_bits(0));
                let index_weight = block_on(put(device, index_weight)).map_err(fail)?;
                attentions.insert(
                    layer,
                    AttentionHost {
                        q_norm,
                        k_norm,
                        q_rows,
                        k_rows,
                        index,
                        index_weight,
                    },
                );
                continue;
            }
            let at = format!("{at}.linear_attn");
            // conv1d [8192, 1, 4], tap 0 oldest, into the kernel's layouts.
            let w = floats(checkpoint, &format!("{at}.conv1d.weight"))?;
            let tap = |channel: usize, t: usize| w[channel * CONV_TAPS + t];
            let mut q_taps = Vec::with_capacity(2048 * 4);
            let mut k_taps = Vec::with_capacity(2048 * 4);
            for (base, taps) in [(0, &mut q_taps), (2048, &mut k_taps)] {
                // [Kh 16, Kd/16 8, Tap 4, Kd%16 16]
                for kh in 0..16 {
                    for kd in 0..8 {
                        for t in 0..4 {
                            for lane in 0..16 {
                                taps.push(tap(base + kh * 128 + kd * 16 + lane, t));
                            }
                        }
                    }
                }
            }
            // [Kh 16, Vg 2, Vc 16, Tap 4, Vr 8]
            let mut v_taps = Vec::with_capacity(4096 * 4);
            for kh in 0..16 {
                for vg in 0..2 {
                    for vc in 0..16 {
                        for t in 0..4 {
                            for vr in 0..8 {
                                v_taps.push(tap(4096 + kh * 256 + vg * 128 + vc * 8 + vr, t));
                            }
                        }
                    }
                }
            }
            let dt_bias = floats(checkpoint, &format!("{at}.dt_bias"))?;
            let a_log = floats(checkpoint, &format!("{at}.A_log"))?;
            let (mut shift, mut sign, mut factor) =
                (vec![0f32; 256], vec![0f32; 256], vec![0f32; 256]);
            for head in 0..32 {
                shift[head * 8] = dt_bias[head];
                sign[head * 8] = 1.0;
                sign[head * 8 + 1] = -1.0;
                factor[head * 8] = -a_log[head].exp();
                factor[head * 8 + 1] = -1.0;
            }
            let weights = block_on(GdnWeights::new(
                device, q_taps, k_taps, v_taps, shift, sign, factor,
            ))
            .map_err(fail)?;
            let (a, b) = (
                floats(checkpoint, &format!("{at}.in_proj_a.weight"))?,
                floats(checkpoint, &format!("{at}.in_proj_b.weight"))?,
            );
            // The gate inputs as one projection in the kernel's [head, 8] layout: a, b, then zeros.
            let mut ab = vec![bf16::from_bits(0); 256 * HIDDEN];
            for head in 0..32 {
                for i in 0..HIDDEN {
                    ab[(head * 8) * HIDDEN + i] = bf16::from_f32(a[head * HIDDEN + i]);
                    ab[(head * 8 + 1) * HIDDEN + i] = bf16::from_f32(b[head * HIDDEN + i]);
                }
            }
            block_on(projections.insert_router_shaped(device, format!("{at}.in_proj_ab"), ab))
                .map_err(fail)?;
            let norm = floats(checkpoint, &format!("{at}.norm.weight"))?;
            let tiled = (0..4096).map(|i| bf16::from_f32(norm[i % 128])).collect();
            let tiled = block_on(put::<bf16, m![Half]>(device, tiled)).map_err(fail)?;
            deltas.insert(
                layer,
                DeltaHost {
                    a,
                    b,
                    norm,
                    tiled,
                    weights,
                },
            );
        }

        let at = format!("{P}.layers.{PLE_LAYER}.ple");
        let table = format!("{at}.ple_embedding");
        let shards: Vec<Held> = (0..)
            .map_while(|i| checkpoint.hold(&format!("{table}.ngram_embedding.shard_{i}.weight")))
            .collect();
        let shard_rows = shards.first().map_or(0, |s| s.shape[0]);
        if shards.is_empty()
            || shards
                .iter()
                .any(|s| s.shape != [shard_rows, NGRAM_ROW] || s.dtype != Dtype::F8_E4M3)
        {
            return Err(invalid(
                &table,
                "the n-gram table is E4M3 shards of equal rows of 128",
            ));
        }
        let conv = floats(checkpoint, &format!("{at}.conv1d.weight"))?;
        let norm_key = floats(checkpoint, &format!("{at}.norm_key.weight"))?;
        let norm_query = floats(checkpoint, &format!("{at}.norm_query.weight"))?;
        let norm_conv = floats(checkpoint, &format!("{at}.norm_conv.weight"))?;
        let device_weights = block_on(super::qwen4_ple::PleWeights::new(
            device,
            &norm_key,
            &norm_query,
            &norm_conv,
            &conv,
        ))
        .map_err(fail)?;
        let ngram = NgramTable {
            multipliers: integers(checkpoint, &format!("{table}.layer_multipliers"))?,
            sizes: integers(checkpoint, &format!("{table}.ngram_heads_vocab_sizes"))?,
            offsets: integers(checkpoint, &format!("{table}.ngram_heads_offsets"))?,
            scale: floats(checkpoint, &format!("{table}.ngram_embedding.weight_scale"))?[0],
            shards,
            shard_rows,
        };
        if ngram.multipliers.len() != NGRAM
            || ngram.sizes.len() != NGRAM_HEADS
            || ngram.offsets.len() != NGRAM_HEADS
        {
            return Err(invalid(&table, "3 multipliers, 16 head sizes and offsets"));
        }
        let ple = PleHost {
            ngram: std::sync::Arc::new(ngram),
            conv,
            norm_key,
            norm_query,
            norm_conv,
            device: device_weights,
        };

        // inv_freq over the 64 rotated coordinates, theta 1e7, as Transformers computes it in FP32.
        let rotary = (0..32)
            .map(|i| 1.0 / 1e7f32.powf((2 * i) as f32 / 64.0))
            .collect();

        let zeros = Zeros {
            state: block_on(put(device, vec![0f32; 2 * 16 * 16 * 128 * 8])).map_err(fail)?,
            key: block_on(put(device, vec![bf16::from_f32(0.0); 2048])).map_err(fail)?,
            value: block_on(put(device, vec![bf16::from_f32(0.0); 4096])).map_err(fail)?,
        };
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            // One allocation a slot: thousands of small ones would slow every later allocation.
            let index_bytes = qwen4_indexer::RawKeyRing::size().next_multiple_of(512)
                + qwen4_indexer::QueryChunk::size().next_multiple_of(512);
            let bytes = deltas.len() * GdnSequence::BYTES.next_multiple_of(512)
                + attentions.len() * index_bytes;
            let mut arena = qwen4_arena::Arena::new(device, bytes).map_err(fail)?;
            let mut sequences = Vec::new();
            for _ in 0..deltas.len() {
                sequences.push(block_on(GdnSequence::new_in(device, &mut arena)).map_err(fail)?);
            }
            let index = (0..attentions.len())
                .map(|_| IndexSlot::new(&mut arena))
                .collect::<io::Result<Vec<_>>>()
                .map_err(fail)?;
            slots.push(Slot {
                key: None,
                used: 0,
                position: 0,
                prompt: Some(Vec::new()),
                behind: 0,
                reused: 0,
                branch: 0,
                deltas: sequences,
                index,
                index_decode: 0,
                context: [EOS; 2],
                conv: vec![vec![0.0; WIDE]; (CONV_TAPS - 1) * NGRAM],
                conv_away: false,
            });
        }
        let positions = qwen4_attn::max_positions().map_err(fail)?;
        let scratch = block_on(Scratch::new(device, positions)).map_err(fail)?;
        let greedy =
            qwen4_project::Greedy::load(&mut Context::new(&mut *device), &Checkpoint::default())?;
        let router =
            qwen4_route::Router::load(&mut Context::new(&mut *device), &Checkpoint::default())?;
        let gemv8_probe = if std::env::var_os("QWEN4_GEMV8_CHECK").is_some() {
            let at = format!("{P}.layers.0.linear_attn");
            let q =
                |name: &str, cols: usize, r: usize| -> Result<(Vec<f8e4m3>, Vec<f32>), LoadError> {
                    Ok(qwen4_gemv8::quantize_host(
                        hold(checkpoint, &format!("{at}.{name}.weight"))?.bytes(),
                        cols,
                        r,
                    ))
                };
            let (wc, ws) = q("in_proj_qkv", 2048, 16)?;
            let (hc, hs) = q("in_proj_z", 2048, 8)?;
            let (oc, os) = q("out_proj", 4096, 4)?;
            Some((
                (
                    block_on(put(device, wc)).map_err(fail)?,
                    block_on(put(device, ws)).map_err(fail)?,
                ),
                (
                    block_on(put(device, hc)).map_err(fail)?,
                    block_on(put(device, hs)).map_err(fail)?,
                ),
                (
                    block_on(put(device, oc)).map_err(fail)?,
                    block_on(put(device, os)).map_err(fail)?,
                ),
            ))
        } else {
            None
        };
        let mut dense8 = HashMap::new();
        if std::env::var_os("QWEN4_FP8_DENSE").is_some() {
            // Quantized on the host, a thread a layer, then uploaded in order.
            // The codes tensor is shared between prefill and decode; the two paths keep their
            // own small scale tensors.
            let names: Vec<String> = (0..LAYERS)
                .map(|layer| match is_attention(layer) {
                    true => format!("{P}.layers.{layer}.self_attn.q_proj.weight"),
                    false => format!("{P}.layers.{layer}.linear_attn.in_proj_qkv.weight"),
                })
                .collect();
            let held = names
                .iter()
                .map(|n| hold(checkpoint, n))
                .collect::<Result<Vec<_>, _>>()?;
            let quantized: Vec<(Vec<f8e4m3>, Vec<f32>, Vec<f32>)> = std::thread::scope(|scope| {
                let jobs: Vec<_> = held
                    .iter()
                    .map(|h| {
                        scope.spawn(move || {
                            qwen4_dense8::quantize_host_dual(h.bytes(), 8192, 2048)
                        })
                    })
                    .collect();
                jobs.into_iter()
                    .map(|j| j.join().expect("quantize"))
                    .collect()
            });
            for (layer, (codes, prefill_scales, decode_scales)) in quantized.into_iter().enumerate()
            {
                let codes = block_on(put(device, codes)).map_err(fail)?;
                // The prefill scales go up in the front's tile-consumption order.
                let prefill_scales = qwen4_dense8::front_tile_scales(&prefill_scales, 8192, 2048);
                let prefill_scales = block_on(put(device, prefill_scales)).map_err(fail)?;
                let decode_scales = block_on(put(device, decode_scales)).map_err(fail)?;
                dense8.insert(
                    layer,
                    Dense8Layer {
                        codes,
                        prefill_scales,
                        decode_scales,
                    },
                );
            }
        }
        let fp8_head = std::env::var_os("QWEN4_FP8_HEAD").is_some();
        let head8 = if fp8_head {
            let held = hold(checkpoint, "lm_head.weight")?;
            let (codes, scales) = qwen4_head8::quantize_host(held.bytes());
            let codes = block_on(put(device, codes)).map_err(fail)?;
            let scales = block_on(put(device, scales)).map_err(fail)?;
            let fill = vec![bf16::from_bits(0xFF7F); 31 * 8192 - VOCABULARY];
            let fill = block_on(put(device, fill)).map_err(fail)?;
            Some((codes, scales, fill))
        } else {
            None
        };
        let head = if !fp8_head && std::env::var_os("QWEN4_FOM_HEAD").is_none() {
            // lm_head [248320, 2048] padded with zero rows to [32, 8192, 2048].
            let held = hold(checkpoint, "lm_head.weight")?;
            let bytes = held.bytes();
            let mut w: Vec<bf16> = Vec::with_capacity(qwen4_project::Padded::SIZE * Hidden::SIZE);
            w.extend(
                bytes
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))),
            );
            w.resize(
                qwen4_project::Padded::SIZE * Hidden::SIZE,
                bf16::from_bits(0),
            );
            let weight = block_on(put(device, w)).map_err(fail)?;
            let fill = vec![bf16::from_bits(0xFF7F); 31 * 8192 - VOCABULARY];
            let fill = block_on(put(device, fill)).map_err(fail)?;
            Some((weight, fill))
        } else {
            None
        };
        let mut gate_rows = Vec::with_capacity(shared_gates.len());
        for row in &shared_gates {
            gate_rows.push(block_on(put::<bf16, m![Hidden]>(device, to_bf16(row))).map_err(fail)?);
        }
        {
            // The padded logits' tail: the lowest finite BF16, written once; lm_head writes the head.
            let tail = qwen4_project::Padded::SIZE - VOCABULARY;
            let bytes: Vec<u8> = std::iter::repeat_n(0xFF7Fu16.to_le_bytes(), tail)
                .flatten()
                .collect();
            let mut lm = scratch
                .lm
                .alias(VOCABULARY * 2..)
                .map_err(other)
                .map_err(fail)?;
            let pairs = vec![(
                bytes.as_slice(),
                lm.slice_mut(0, ..).map_err(other).map_err(fail)?,
            )];
            block_on(async { device.pdma.to_hbm(pairs).await })
                .map_err(other)
                .map_err(fail)?;
        }
        let epsilon = block_on(put::<f32, m![1 # 8]>(
            device,
            std::iter::once(EPS).chain([0.0; 7]).collect(),
        ))
        .map_err(fail)?;
        let tail_norm = qwen4_tail::Norm::new((), epsilon);
        let prefill =
            block_on(super::qwen4_prefill::PrefillWorkspace::new(device)).map_err(fail)?;
        let pool = block_on(KvPool::new(
            device,
            4096 / qwen4_kvpool::PAGE_TOKENS + 1,
            SLOTS,
        ))
        .map_err(fail)?;
        eprintln!("qwen4: {SLOTS} sequence slots on the chip");
        // Every checkpoint name not read through the context: the load reads what it serves.
        context.ignore("");
        let engine = Self {
            prefill_cache: Default::default(),
            prefill: tokio::sync::Mutex::new(prefill),
            projections,
            greedy,
            head,
            head8,
            gemv8_probe,
            dense8,
            router,
            gate_rows,
            hyper,
            final_offsets,
            embed: hold(checkpoint, &format!("{P}.embed_tokens.weight"))?,
            deltas,
            attentions,
            shared_gates,
            ple,
            rotary,
            positions,
            cache_blocks: std::sync::atomic::AtomicUsize::new(0),
            zeros,
            slots: tokio::sync::Mutex::new(Slots {
                slots,
                clock: 0,
                pool,
            }),
            scratch,
            batch_streams: tokio::sync::Mutex::new(None),
            batch_staging: std::sync::Mutex::new(None),
            token_spare: std::sync::Mutex::new(None),
            ple_ring: tokio::sync::Mutex::new(None),
            batch_attn: Default::default(),
            batch_scores: tokio::sync::Mutex::new(None),
            batch_gdn: Default::default(),
            batch_moe: tokio::sync::Mutex::new(None),
            batch_head: tokio::sync::Mutex::new(None),
            second: None,
            share: None,
            partner: None,
            tail_norm,
        };
        block_on(engine.warm(context.device())).map_err(fail)?;
        block_on(engine.install_pool(context.device())).map_err(fail)?;
        Ok(engine)
    }
}

async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, m![1], A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<m![1], A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

/// Whether batched GDN steps take the qkv projection in the one-user kernel's arithmetic
/// (`QWEN4_GDN_WIDE16=0` keeps the prefill projection).
fn batch_wide16() -> bool {
    std::env::var("QWEN4_GDN_WIDE16").map_or(true, |v| v != "0")
}

/// Whether the batched step picks its sparse users' blocks in two halves, so the chip works while
/// the host picks (`QWEN4_PICK_HALVES=0`: all users together, the chip waits). Read once.
fn pick_halves() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PICK_HALVES").map_or(true, |v| v != "0"))
}

/// The batched step's attention grouping, shared by its two batched loops: users whose blocks fit
/// two (group 0) or three (group 1, [`qwen4_attend_users::attend_users3`]) a slice fill a group of
/// four; a full group launches whole ([`Qwen4::submit_attention_users4`] and
/// [`Qwen4::submit_attention_users4_e3`]) and the leftovers one at a time
/// ([`Qwen4::submit_attention_row_user`]). `QWEN4_ATTEND_USERS=0` groups nobody, `=2` the
/// two-block group only, the default both.
struct AttentionGroups {
    users: [[usize; 4]; 2],
    counts: [usize; 2],
}

/// What to launch once a user joined [`AttentionGroups`].
enum Joined {
    /// The user has no group: a launch of its own.
    Alone,
    /// Nothing yet: its group is not full, and [`AttentionGroups::leftovers`] gives it if it never is.
    Waits,
    /// Four two-block users.
    Two([usize; 4]),
    /// Four three-block users.
    Three([usize; 4]),
}

impl AttentionGroups {
    fn new() -> Self {
        Self {
            users: [[0; 4]; 2],
            counts: [0; 2],
        }
    }

    /// The group a user at `position` joins, or `None` for the one-user launch.
    fn of(position: usize) -> Option<usize> {
        if !qwen4_attend_users::attend_users() {
            return None;
        }
        match qwen4_kvattn_decode::blocks_a_slice(position) {
            2 => Some(0),
            3 if qwen4_attend_users::attend_users3() => Some(1),
            _ => None,
        }
    }

    /// Puts the user into its group, if it has one.
    fn push(&mut self, u: usize, position: usize) -> Joined {
        let Some(k) = Self::of(position) else {
            return Joined::Alone;
        };
        self.users[k][self.counts[k]] = u;
        self.counts[k] += 1;
        if self.counts[k] < 4 {
            return Joined::Waits;
        }
        self.counts[k] = 0;
        if k == 0 { Joined::Two(self.users[k]) } else { Joined::Three(self.users[k]) }
    }

    /// The groups' leftovers, one user a launch, the two-block group first.
    fn leftovers(&self) -> impl Iterator<Item = usize> + '_ {
        (0..2).flat_map(|k| self.users[k][..self.counts[k]].iter().copied())
    }
}

impl Qwen4 {
    async fn project(&self, device: &mut Device, name: &str, x: &[f32]) -> io::Result<Vec<f32>> {
        Ok(from_bf16(
            &self.projections.project(device, name, to_bf16(x)).await?,
        ))
    }

    /// Hyper-connection `name` of the streams `h`: the mixed row and the 4 injection weights.
    /// Mixer `name` of `h`, then each projection of `then` of its mixed row into its buffer, all
    /// on the device: the mixed row, the gates (the first 4, doubled; none for the final mixer)
    /// and every projection, from one read.
    async fn mix_then(
        &self,
        device: &mut Device,
        name: &str,
        h: &[f32],
        then: &[(&str, &HbmBuffer)],
    ) -> io::Result<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
        let (work, gated) = self.mix_submit(device, name, h, then).await?;
        let outputs: Vec<&HbmBuffer> = then.iter().map(|(_, output)| *output).collect();
        self.mix_finish(device, work, gated, &outputs).await
    }

    /// Submits mixer `name` of `h` and each projection of `then` of its mixed row: the work, and
    /// whether the mixer has gates.
    async fn mix_submit(
        &self,
        device: &mut Device,
        name: &str,
        h: &[f32],
        then: &[(&str, &HbmBuffer)],
    ) -> io::Result<(Vec<qwen4_arena::Pending>, bool)> {
        let mut work = Vec::new();
        let gated = self
            .hyper
            .submit(device, name, to_bf16(h), &self.scratch.hc, &mut work)
            .await?;
        let x: Row<Hidden> = qwen4_arena::tensor(&self.scratch.hc.x)?;
        for (projection, output) in then {
            self.projections
                .submit_into(device, projection, &x, output, &mut work)?;
        }
        Ok((work, gated))
    }

    /// Awaits `work` and reads the mixed row, the gates (the first 4, doubled) and `outputs`.
    async fn mix_finish(
        &self,
        device: &mut Device,
        work: Vec<qwen4_arena::Pending>,
        gated: bool,
        outputs: &[&HbmBuffer],
    ) -> io::Result<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
        let mut reads = vec![&self.scratch.hc.x];
        if gated {
            reads.push(&self.scratch.hc.gates);
        }
        reads.extend(outputs.iter().copied());
        let mut rows = qwen4_arena::finish(device, work, &reads).await?.into_iter();
        let x = from_bf16(&rows.next().expect("the mixed row"));
        let gates = match gated {
            true => from_bf16(&rows.next().expect("the gates")[..STREAMS])
                .iter()
                .map(|v| 2.0 * v)
                .collect(),
            false => Vec::new(),
        };
        Ok((x, gates, rows.map(|row| from_bf16(&row)).collect()))
    }

    #[allow(dead_code)]
    async fn mix(
        &self,
        device: &mut Device,
        name: &str,
        h: &[f32],
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let (mixed, gates) = self.hyper.forward(device, name, to_bf16(h)).await?;
        let gates = gates.map(|g| from_bf16(&g[..STREAMS]).iter().map(|v| 2.0 * v).collect());
        Ok((from_bf16(&mixed), gates.unwrap_or_default()))
    }

    /// `h + y (x) gates`, BF16 as Transformers.
    #[allow(dead_code)]
    fn inject_host(h: &mut [f32], y: &[f32], gates: &[f32]) {
        for (stream, gate) in gates.iter().enumerate() {
            for (at, v) in y.iter().enumerate() {
                let i = stream * HIDDEN + at;
                h[i] = r(h[i] + r(v * gate));
            }
        }
    }

    /// Exercises every serving path through a small temporary pool and discards all outputs and state.
    async fn warm(&self, device: &mut Device) -> io::Result<()> {
        eprintln!(
            "qwen4: {} free HBM bytes before warming",
            device.memory().usage().available
        );
        let mut slots = self.slots.lock().await;
        let Slots { slots, pool, .. } = &mut *slots;
        let slot = &mut slots[0];
        self.clear(device, pool, 0, slot).await?;
        for token in [0, 1] {
            sparse_context(
                "warm dense decode",
                self.step_inner(device, pool, 0, slot, token, true).await,
            )?;
        }
        sparse_context(
            "warm clear after decode",
            self.clear(device, pool, 0, slot).await,
        )?;
        if self.second.is_none() {
            // The 16-chunk batch leaves some kernels unused that a small or padded batch runs.
            // The padded call leaves the position off a chunk boundary, so it warms here, around
            // clears, before the chunk steps below run.
            sparse_context(
                "warm clear",
                self.clear(device, pool, 0, slot).await,
            )?;
            sparse_context(
                "warm 3-chunk prefill batch",
                self.prefill_batch(device, pool, 0, slot, &[0; 384], 384, false, Vec::new())
                    .await,
            )?;
            sparse_context(
                "warm padded 3-chunk prefill batch",
                self.prefill_batch(device, pool, 0, slot, &[0; 384], 272, true, Vec::new())
                    .await,
            )?;
            sparse_context(
                "warm clear",
                self.clear(device, pool, 0, slot).await,
            )?;
        }

        sparse_context(
            "warm dense prefill chunk",
            self.prefill_chunk(device, pool, 0, slot, &[0; 128], 128, false)
                .await,
        )?;
        sparse_context(
            "warm 16-chunk prefill batch",
            self.prefill_batch(device, pool, 0, slot, &[0; 2048], 2048, false, Vec::new())
                .await,
        )?;
        sparse_context(
            "warm sparse per-row prefill chunk",
            self.prefill_chunk(device, pool, 0, slot, &[0; 128], 128, false)
                .await,
        )?;
        if self.second.is_none() {
            // A padded last chunk: its row-major GDN back is no other default path's kernel.
            sparse_context(
                "warm padded prefill chunk",
                self.prefill_chunk(device, pool, 0, slot, &[0; 128], 16, true)
                    .await,
            )?;
        }
        sparse_context(
            "warm sparse decode",
            self.step_inner(device, pool, 0, slot, 0, false).await,
        )?;
        sparse_context("warm final clear", self.clear(device, pool, 0, slot).await)?;
        // Every warm-up decode row is short (positions 0-15), so they take the two-block kernel
        // only; the three-block kernel must load its image before a request can use it, or its
        // first launch inside a request loads it with the serving pool in place. Into buffers no
        // request reads: the warm pool is zeroed, so the launch computes finite values.
        {
            let entries: [i32; qwen4_kvpool::ENTRIES] =
                std::array::from_fn(|at| ((at % 4) * qwen4_kvpool::BLOCK_BYTES) as i32);
            let table: qwen4_kvattn_decode::Table3 =
                put(device, qwen4_kvattn_decode::decode_table3(&entries)).await?;
            let bias: qwen4_kvattn_decode::Bias3 = put(
                device,
                qwen4_kvattn_decode::decode_bias3(&vec![
                    0.0;
                    qwen4_kvpool::ENTRIES * qwen4_kvpool::QSA_BLOCK
                ]),
            )
            .await?;
            let query: qwen4_attn::Query =
                put(device, vec![0.0; qwen4_attn::Query::size() / 4]).await?;
            let mut out: qwen4_attn::AttendedRows =
                HbmTensor::alloc(device).map_err(io::Error::other)?;
            launch(
                qwen4_kvattn_decode::attend_rows_e3,
                (
                    &mut *device,
                    pool.key_pool(0)?,
                    pool.value_pool(0)?,
                    &table,
                    &query,
                    &bias,
                    &mut out,
                ),
            )
            .await
            .map_err(io::Error::other)?;
        }
        if step_batching() {
            // Before the serving pool takes the free HBM.
            *self.batch_scores.lock().await =
                Some(super::qwen4_index_score::UserScores::new(device, self.positions).await?);
            // attend_users4_e2 loads its image here, as attend_rows_e3 does above: its first
            // launch inside a request would load it with the serving pool in place. Four rows of
            // the warm pool's zeroed blocks, one table, bias and query for all four.
            {
                let entries: [i32; qwen4_kvpool::ENTRIES] =
                    std::array::from_fn(|at| ((at % 4) * qwen4_kvpool::BLOCK_BYTES) as i32);
                let table: qwen4_kvattn_decode::Table2 =
                    put(device, qwen4_kvattn_decode::decode_table2(&entries)).await?;
                let bias: qwen4_kvattn_decode::Bias2 = put(
                    device,
                    qwen4_kvattn_decode::decode_bias2(&vec![
                        0.0;
                        qwen4_kvpool::ENTRIES * qwen4_kvpool::QSA_BLOCK
                    ]),
                )
                .await?;
                let query: qwen4_attn::Query =
                    put(device, vec![0.0; qwen4_attn::Query::size() / 4]).await?;
                let mut out0: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out1: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out2: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out3: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                launch(
                    qwen4_attend_users::attend_users4_e2,
                    (
                        &mut *device,
                        pool.key_pool(0)?,
                        pool.value_pool(0)?,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &mut out0, &mut out1, &mut out2, &mut out3,
                    ),
                )
                .await
                .map_err(io::Error::other)?;
            }
            // attend_users4_e3 loads its image here, as attend_users4_e2 does above: its first
            // launch inside a request would load it with the serving pool in place.
            {
                let entries: [i32; qwen4_kvpool::ENTRIES] =
                    std::array::from_fn(|at| ((at % 4) * qwen4_kvpool::BLOCK_BYTES) as i32);
                let table: qwen4_kvattn_decode::Table3 =
                    put(device, qwen4_kvattn_decode::decode_table3(&entries)).await?;
                let bias: qwen4_kvattn_decode::Bias3 = put(
                    device,
                    qwen4_kvattn_decode::decode_bias3(&vec![
                        0.0;
                        qwen4_kvpool::ENTRIES * qwen4_kvpool::QSA_BLOCK
                    ]),
                )
                .await?;
                let query: qwen4_attn::Query =
                    put(device, vec![0.0; qwen4_attn::Query::size() / 4]).await?;
                let mut out0: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out1: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out2: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out3: qwen4_attn::AttendedRows =
                    HbmTensor::alloc(device).map_err(io::Error::other)?;
                launch(
                    qwen4_attend_users::attend_users4_e3,
                    (
                        &mut *device,
                        pool.key_pool(0)?,
                        pool.value_pool(0)?,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &table, &query, &bias,
                        &mut out0, &mut out1, &mut out2, &mut out3,
                    ),
                )
                .await
                .map_err(io::Error::other)?;
            }
            // index_scores1x4 loads its image here, as attend_users4_e3 does above: its first
            // launch inside a request would load it with the serving pool in place. Four zeroed
            // queries and page offsets into the zeroed block-key pool, four discarded outputs.
            {
                use super::qwen4_index_score::{PageOffsets, Queries, R1, Scores1, TilePages};
                let query: Queries<R1> =
                    put(device, vec![0.0; Queries::<R1>::size() / 4]).await?;
                let offsets: PageOffsets =
                    put(device, vec![0i32; TilePages::SIZE]).await?;
                let mut out0: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out1: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out2: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
                let mut out3: Scores1 = HbmTensor::alloc(device).map_err(io::Error::other)?;
                launch(
                    super::qwen4_scores_users::index_scores1x4,
                    (
                        &mut *device,
                        pool.block_key_pool(0)?,
                        &query, &offsets,
                        &query, &offsets,
                        &query, &offsets,
                        &query, &offsets,
                        &mut out0, &mut out1, &mut out2, &mut out3,
                    ),
                )
                .await
                .map_err(io::Error::other)?;
            }
            // A kernel image's first launch in a process can miscompute: run the row kernels here.
            for (at, slot) in slots.iter_mut().enumerate() {
                self.clear(device, pool, at, slot).await?;
            }
            for _ in 0..2 {
                let mut users: Vec<(usize, &mut Slot, i64)> = (slots.iter_mut().enumerate())
                    .map(|(at, slot)| (at, slot, at as i64))
                    .collect();
                sparse_context(
                    "warm batched decode",
                    self.step_batch(device, pool, &mut users, None).await,
                )?;
            }
            // The experts' kernel depends on the number of users (`qwen4_bank8::submit`; `bank_rows8` without it): the
            // first launch of each in a process can miscompute too.
            // Everybody's recurrence rows go home before each: of 16 users by fours, of 14 the last two one by one, and
            // 14 users load theirs the same way, so all four copies of `qwen4_gdn_ring` run here.
            for count in [2, 4, 6, 8, 10, 12, 14] {
                self.rows_home(device, slots, &[]).await?;
                for _ in 0..2 {
                    let mut users: Vec<(usize, &mut Slot, i64)> = (slots.iter_mut().take(count).enumerate())
                        .map(|(at, slot)| (at, slot, at as i64))
                        .collect();
                    sparse_context(
                        "warm batched decode of fewer users",
                        self.step_batch(device, pool, &mut users, None).await,
                    )?;
                }
            }
            self.rows_home(device, slots, &[]).await?;
            for (at, slot) in slots.iter_mut().enumerate() {
                self.clear(device, pool, at, slot).await?;
            }
        }
        eprintln!(
            "qwen4: {} free HBM bytes after warming",
            device.memory().usage().available
        );
        Ok(())
    }

    /// Drops the temporary pool, measures the remaining HBM, and installs the serving pool.
    async fn install_pool(&self, device: &mut Device) -> io::Result<()> {
        let temporary = {
            let mut slots = self.slots.lock().await;
            std::mem::replace(&mut slots.pool, KvPool::empty(SLOTS))
        };
        drop(temporary);
        // The prefix saves take HBM before the pool measures it; the second chip runs its own load,
        // so the setting belongs to this chip's engine only.
        let saves = if std::env::var("QWEN4_SECOND_CHIP").is_err() {
            prefix_saves(device, self.deltas.len()).await?
        } else {
            Vec::new()
        };
        let pages = kv_pages(device)?;
        let tokens = (pages - 1) * qwen4_kvpool::PAGE_TOKENS;
        self.cache_blocks
            .store(tokens / CACHE_BLOCK, std::sync::atomic::Ordering::Relaxed);
        let mut pool = KvPool::new(device, pages, SLOTS).await?;
        pool.set_saves(saves);
        self.slots.lock().await.pool = pool;
        Ok(())
    }

    async fn clear(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
    ) -> io::Result<()> {
        let t = Instant::now();
        if let Some(second) = &self.second {
            second.run(Upper::Clear(slot_index), false).await?;
        }
        pool.release(slot_index)?;
        if std::env::var("QWEN4_CLEAR_ONE").as_deref() == Ok("0") {
            // QWEN4_CLEAR_ONE=0: one launch a copy, the way it was before `copy_sequence`.
            for sequence in &mut slot.deltas {
                launch(
                    qwen4_gdn::copy_state,
                    (&mut *device, &self.zeros.state, &mut sequence.state),
                )
                .await
                .map_err(other)?;
                for at in 0..4 {
                    launch(
                        qwen4_gdn::copy_key,
                        (&mut *device, &self.zeros.key, &mut sequence.q[at]),
                    )
                    .await
                    .map_err(other)?;
                    launch(
                        qwen4_gdn::copy_key,
                        (&mut *device, &self.zeros.key, &mut sequence.k[at]),
                    )
                    .await
                    .map_err(other)?;
                    launch(
                        qwen4_gdn::copy_value,
                        (&mut *device, &self.zeros.value, &mut sequence.v[at]),
                    )
                    .await
                    .map_err(other)?;
                }
                sequence.seen = 0;
                sequence.away = None;
            }
        } else {
            // One launch a layer copies the whole sequence from the zeros: every launch reads the
            // same zero state, key row and value row, and each writes only its own layer's
            // sequence, so they all run at once and `finish` waits for them together.
            let mut work: Vec<qwen4_arena::Pending> = Vec::with_capacity(slot.deltas.len());
            for sequence in &mut slot.deltas {
                let [q0, q1, q2, q3] = &mut sequence.q;
                let [k0, k1, k2, k3] = &mut sequence.k;
                let [v0, v1, v2, v3] = &mut sequence.v;
                work.push(qwen4_arena::pending(
                    launch(
                        qwen4_gdn::copy_sequence,
                        (
                            &mut *device,
                            (
                                &self.zeros.state,
                                [&self.zeros.key; 4],
                                [&self.zeros.key; 4],
                                [&self.zeros.value; 4],
                            ),
                            (
                                &mut sequence.state,
                                [q0, q1, q2, q3],
                                [k0, k1, k2, k3],
                                [v0, v1, v2, v3],
                            ),
                        ),
                    )
                    .submit(),
                ));
                sequence.seen = 0;
                sequence.away = None;
            }
            qwen4_arena::finish(device, work, &[]).await?;
        }
        profile::record("slot.clear", t);
        use qwen4_indexer::{Block, Hd};
        for index in &mut slot.index {
            index.check.get_mut().unwrap().clear();
            let mut ring: qwen4_indexer::RawKeyRing = qwen4_arena::tensor(&index.ring)?;
            (HostTensor::<bf16, m![Block, Hd]>::from_vec(vec![bf16::from_bits(0); 4 * 128])
                .to_hbm::<m![1], m![Block, Hd]>(&mut device.pdma))
            .output(&mut ring)
            .await
            .map_err(other)?;
        }
        slot.position = 0;
        slot.prompt = Some(Vec::new());
        slot.behind = 0;
        slot.reused = 0;
        slot.branch = 0;
        slot.index_decode = 0;
        slot.context = [EOS; 2];
        slot.conv = vec![vec![0.0; WIDE]; (CONV_TAPS - 1) * NGRAM];
        slot.conv_away = false;
        Ok(())
    }

    /// The recurrence rows of every slot but `keep`'s back from the batch's step buffers
    /// (`qwen4_gdn_ring`): before a batch without them overwrites the buffers, and before anything
    /// but a batch reads the slots.
    async fn rows_home(&self, device: &mut Device, slots: &mut [Slot], keep: &[usize]) -> io::Result<()> {
        let mut rings = self.batch_gdn.lock().await;
        let Some(rings) = rings.as_mut() else { return Ok(()) };
        let mut work = Vec::new();
        for delta in 0..self.deltas.len() {
            let left = (slots.iter_mut().enumerate())
                .filter(|(at, _)| !keep.contains(at))
                .map(|(_, slot)| &mut slot.deltas[delta]);
            rings.rows_home(device, delta, left, &mut work)?;
        }
        if !work.is_empty() {
            let t = Instant::now();
            qwen4_arena::finish(device, work, &[]).await?;
            profile::record("slot.rows_home", t);
        }
        Ok(())
    }

    /// Slot `at`'s n-gram history back with the slot, if a batched step left it on the chip: before anything on
    /// the host reads or replaces `slot.conv`.
    async fn conv_home(&self, device: &mut Device, at: usize, slot: &mut Slot) -> io::Result<()> {
        if slot.conv_away {
            let mut ring = self.ple_ring.lock().await;
            let ring = ring.as_mut().ok_or_else(|| io::Error::other("an n-gram history away without a ring"))?;
            slot.conv = ring.take(device, at).await?;
            slot.conv_away = false;
        }
        Ok(())
    }

    /// The n-gram injection of every user's token into the first rows of `h`, on the chip and queued into `work`: the
    /// history stays there from step to step while the batch keeps its users.
    async fn ple_users_on_chip(
        &self,
        device: &mut Device,
        users: &mut [(usize, &mut Slot, i64)],
        h: &mut super::qwen4_prefill::StreamRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_ple16::PleRing;
        let at = format!("{P}.layers.{PLE_LAYER}.ple");
        let key_w = self.projections.wide(&format!("{at}.key_proj"))?;
        let value_w = self.projections.square(&format!("{at}.value_proj"))?;
        let ats: Vec<usize> = users.iter().map(|(at, _, _)| *at).collect();
        let held = users.iter().all(|(_, slot, _)| slot.conv_away)
            && self.ple_ring.lock().await.as_ref().is_some_and(|ring| ring.holds(&ats));
        if !held {
            let t = Instant::now();
            for (at, slot, _) in users.iter_mut() {
                self.conv_home(device, *at, slot).await?;
            }
            let mut ring = self.ple_ring.lock().await;
            if ring.is_none() {
                *ring = Some(PleRing::new(device)?);
            }
            let ring = ring.as_mut().expect("just made");
            ring.retire(device, &ats).await?;
            let histories: Vec<&super::qwen4_ple16::History> = users.iter().map(|(_, slot, _)| &slot.conv).collect();
            ring.fill(device, ats, &histories).await?;
            for (_, slot, _) in users.iter_mut() {
                slot.conv_away = true;
            }
            profile::record("ple.ring", t);
        }
        let embeddings: Vec<Vec<bf16>> = users
            .iter_mut()
            .map(|(_, slot, token)| to_bf16(&self.ngram_embedding(slot, *token)))
            .collect();
        let mut rows = super::qwen4_front16::first(&*h)?;
        let mut ring = self.ple_ring.lock().await;
        let ring = ring.as_mut().expect("filled above");
        ring.step(device, (key_w, value_w), &self.ple.device, &embeddings, &mut rows, work).await
    }

    /// The n-gram injection of token `token` into the streams `h`.
    async fn ple(
        &self,
        device: &mut Device,
        slot: &mut Slot,
        token: i64,
        h: &[f32],
    ) -> io::Result<Vec<f32>> {
        let embedding = self.ngram_embedding(slot, token);
        let at = format!("{P}.layers.{PLE_LAYER}.ple");
        let (key_name, value_name) = (format!("{at}.key_proj"), format!("{at}.value_proj"));
        let rows = self
            .projections
            .project_many(device, &[&key_name, &value_name], to_bf16(&embedding))
            .await?;
        Ok(self.ple_tail(slot, &rows[0], &rows[1], h))
    }

    /// The n-gram embedding of `token` after the context `[older, old]`.
    fn ngram_row(&self, older: i64, old: i64, token: i64) -> Vec<f32> {
        self.ple.ngram.row(older, old, token)
    }

    /// The n-gram embedding of `token` after the slot's context, which it advances.
    fn ngram_embedding(&self, slot: &mut Slot, token: i64) -> Vec<f32> {
        let [older, old] = slot.context;
        let e = self.ngram_row(older, old, token);
        slot.context = [old, token];
        e
    }

    /// The PLE injection of a row from its projected key and value rows; advances the conv history.
    fn ple_tail(&self, slot: &mut Slot, key: &[bf16], value: &[bf16], h: &[f32]) -> Vec<f32> {
        let (out, normed) = self.ple.ple_injection(&slot.conv, key, value, h);
        slot.conv.remove(0);
        slot.conv.push(normed);
        out
    }

    /// Every user's projected n-gram key and value, in one batch: each user's embedding (which
    /// advances the slot's context), then one `ple_users` launch of `ple_proj_rows` over all users'
    /// rows. QWEN4_PLE_ROWS=0 falls back to `project_many_rows` (a launch per user and projection);
    /// the batch runs from `QWEN4_PLE_ROWS_MIN` users on (default 2; accuracy runs set 1);
    /// QWEN4_PLE_ROWS_CHECK also computes the fallback and reports how the rows differ.
    async fn ple_project_users(
        &self,
        device: &mut Device,
        users: &mut [(usize, &mut Slot, i64)],
    ) -> io::Result<Vec<Vec<Vec<bf16>>>> {
        use super::qwen4_prefill as pf;
        let at = format!("{P}.layers.{PLE_LAYER}.ple");
        let (key_name, value_name) = (format!("{at}.key_proj"), format!("{at}.value_proj"));
        let mut inputs = Vec::with_capacity(users.len());
        for (_, slot, token) in users.iter_mut() {
            inputs.push(to_bf16(&self.ngram_embedding(slot, *token)));
        }
        let ple_min = std::env::var("QWEN4_PLE_ROWS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        if std::env::var("QWEN4_PLE_ROWS").as_deref() != Ok("0")
            && users.len() >= ple_min
            && let (Ok(key_w), Ok(value_w)) = (
                self.projections.wide(&key_name),
                self.projections.square(&value_name),
            )
        {
            let workspace = self.prefill.lock().await;
            let rows = pf::ple_users(device, key_w, value_w, &inputs, &workspace.ple).await?;
            drop(workspace);
            if std::env::var_os("QWEN4_PLE_ROWS_CHECK").is_some() {
                let old = self
                    .projections
                    .project_many_rows(device, &[&key_name, &value_name], inputs)
                    .await?;
                let cmp = |a: &[bf16], b: &[bf16]| {
                    let (mut n, mut worst, mut scale) = (0usize, 0f32, 0f32);
                    for (x, y) in a.iter().zip(b) {
                        let (x, y) = (x.to_f32(), y.to_f32());
                        n += usize::from(x != y);
                        worst = worst.max((x - y).abs());
                        scale = scale.max(y.abs());
                    }
                    (n, a.len(), worst, scale)
                };
                let (mut kn, mut kt, mut kw, mut ks) = (0usize, 0usize, 0f32, 0f32);
                let (mut vn, mut vt, mut vw, mut vs) = (0usize, 0usize, 0f32, 0f32);
                for (new, old) in rows.iter().zip(&old) {
                    let (n, t, w, s) = cmp(&new[0], &old[0]);
                    kn += n;
                    kt += t;
                    kw = kw.max(w);
                    ks = ks.max(s);
                    let (n, t, w, s) = cmp(&new[1], &old[1]);
                    vn += n;
                    vt += t;
                    vw = vw.max(w);
                    vs = vs.max(s);
                }
                eprintln!(
                    "qwen4 ple rows check: key {kn} of {kt} differ, worst {kw:.3e} (max {ks:.3e}); value {vn} of {vt} differ, worst {vw:.3e} (max {vs:.3e})"
                );
            }
            return Ok(rows);
        }
        self.projections
            .project_many_rows(device, &[&key_name, &value_name], inputs)
            .await
    }

    /// The n-gram injection of every user's token into their streams from
    /// [`Self::ple_project_users`]' rows: the injection and addition per user on its own thread, then
    /// each slot's conv history advanced and the rows written into `all` at
    /// `u * WIDE..(u + 1) * WIDE`.
    fn ple_inject_users(
        &self,
        users: &mut [(usize, &mut Slot, i64)],
        rows: &[Vec<Vec<bf16>>],
        all: &mut [bf16],
    ) {
        let ple = &self.ple;
        let parts: Vec<(Vec<bf16>, Vec<f32>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = users
                .iter()
                .enumerate()
                .map(|(u, (_, slot, _))| {
                    let row = &all[u * WIDE..(u + 1) * WIDE];
                    let (key, value) = (&rows[u][0], &rows[u][1]);
                    let history = &slot.conv;
                    scope.spawn(move || {
                        let mut h = from_bf16(row);
                        let (injection, normed) = ple.ple_injection(history, key, value, &h);
                        for (v, p) in h.iter_mut().zip(injection) {
                            *v = r(*v + p);
                        }
                        (to_bf16(&h), normed)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("ple thread"))
                .collect()
        });
        for ((u, (_, slot, _)), (row, normed)) in users.iter_mut().enumerate().zip(parts) {
            slot.conv.remove(0);
            slot.conv.push(normed);
            all[u * WIDE..(u + 1) * WIDE].copy_from_slice(&row);
        }
    }

    /// [`Self::ple_tail`] over all `h` rows (`WIDE` each) on every host core, and each row's injection
    /// added to it: the same bits as row by row. `keys` and `values` are the rows' projections.
    fn ple_tails(&self, slot: &mut Slot, keys: &[bf16], values: &[bf16], h: &[bf16]) -> Vec<bf16> {
        let ple = &self.ple;
        let rows = h.len() / WIDE;
        let threads = std::thread::available_parallelism()
            .map_or(8, |n| n.get())
            .clamp(1, 32);
        let per = rows.div_ceil(threads).max(1);
        // The gated values and their normalized form, independent row by row.
        let gate = |row: usize| -> (Vec<f32>, Vec<f32>) {
            let key = rms_offset(
                &from_bf16(&keys[row * WIDE..(row + 1) * WIDE]),
                &ple.norm_key,
                HIDDEN,
            );
            let value = from_bf16(&values[row * HIDDEN..(row + 1) * HIDDEN]);
            let query = rms_offset(
                &from_bf16(&h[row * WIDE..(row + 1) * WIDE]),
                &ple.norm_query,
                HIDDEN,
            );
            let mut gated = Vec::with_capacity(WIDE);
            for stream in 0..STREAMS {
                let range = stream * HIDDEN..(stream + 1) * HIDDEN;
                let dot: f32 = key[range.clone()]
                    .iter()
                    .zip(&query[range])
                    .map(|(k, q)| r(k * q))
                    .sum();
                let g = r(r(dot) / (HIDDEN as f32).sqrt());
                let g = r(g.abs().max(1e-6).sqrt()) * g.signum() * if g == 0.0 { 0.0 } else { 1.0 };
                let s = r(sigmoid(g));
                gated.extend(value.iter().map(|v| r(s * v)));
            }
            let normed = rms_offset(&gated, &ple.norm_conv, HIDDEN);
            (gated, normed)
        };
        let parts: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..rows)
                .step_by(per)
                .map(|first| {
                    let gate = &gate;
                    scope.spawn(move || {
                        (first..(first + per).min(rows))
                            .map(gate)
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("ple thread"))
                .collect()
        });
        let history = slot.conv.clone();
        let taps = history.len() as isize;
        let normed_at = |t: isize| -> &[f32] {
            if t < 0 {
                &history[(taps + t) as usize]
            } else {
                &parts[t as usize].1
            }
        };
        // Dilated causal conv: taps at t-9, t-6, t-3, t (tap 3 the current row), SiLU.
        let inject = |row: usize| -> Vec<bf16> {
            let t = row as isize;
            let (a, b, c3, d) = (
                normed_at(t - 9),
                normed_at(t - 6),
                normed_at(t - 3),
                normed_at(t),
            );
            let gated = &parts[row].0;
            let mut hr = from_bf16(&h[row * WIDE..(row + 1) * WIDE]);
            for c in 0..WIDE {
                let w = &ple.conv[c * CONV_TAPS..(c + 1) * CONV_TAPS];
                let x = [a[c], b[c], c3[c], d[c]];
                let sum: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
                let q = r(gated[c] + r(silu(r(sum))));
                hr[c] = r(hr[c] + q);
            }
            to_bf16(&hr)
        };
        let out: Vec<bf16> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..rows)
                .step_by(per)
                .map(|first| {
                    let inject = &inject;
                    scope.spawn(move || {
                        (first..(first + per).min(rows))
                            .flat_map(inject)
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("ple thread"))
                .collect()
        });
        let mut conv: Vec<Vec<f32>> = (rows as isize - taps..rows as isize)
            .map(|t| normed_at(t).to_vec())
            .collect();
        std::mem::swap(&mut slot.conv, &mut conv);
        out
    }

    /// The scaled, normalized, rotated query rows, the gate rows, and the normalized, rotated keys
    /// of attention layer `layer`.
    fn attention_inputs(
        &self,
        slot: &Slot,
        layer: usize,
        qg: &[f32],
        k: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let host = &self.attentions[&layer];
        let position = slot.position as f32;
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..64)
            .map(|i| {
                let angle = position * self.rotary[i % 32];
                (r(angle.cos()), r(angle.sin()))
            })
            .unzip();
        let rotate = |head: &[f32]| -> Vec<f32> {
            let mut out = head.to_vec();
            for i in 0..64 {
                let half = if i < 32 { -head[i + 32] } else { head[i - 32] };
                out[i] = r(r(head[i] * cos[i]) + r(half * sin[i]));
            }
            out
        };
        let mut q = Vec::with_capacity(16 * 256);
        let mut gate = Vec::with_capacity(16 * 256);
        for head in 0..16 {
            let row = &qg[head * 512..(head + 1) * 512];
            q.extend(
                rotate(&rms_offset(&row[..256], &host.q_norm, 256))
                    .iter()
                    .map(|v| v / 16.0),
            );
            gate.extend_from_slice(&row[256..]);
        }
        let mut keys = Vec::with_capacity(512);
        for head in 0..2 {
            keys.extend(rotate(&rms_offset(
                &k[head * 256..(head + 1) * 256],
                &host.k_norm,
                256,
            )));
        }
        (q, gate, keys)
    }

    /// Writes a host-prepared query and its key and value into the row staging buffers.
    async fn stage_attention_row(
        &self,
        device: &mut Device,
        q: &[f32],
        k: &[bf16],
        v: &[bf16],
    ) -> io::Result<()> {
        let s = &self.scratch;
        if q.len() != 4096 || k.len() != 512 || v.len() != 512 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "attention query, key or value row out of range",
            ));
        }
        let halves = |x: &[bf16]| {
            x.iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let query = q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let (key, value) = (halves(k), halves(v));
        let (mut query_place, mut key_place, mut value_place) = (
            s.staged.alias(..).map_err(other)?,
            s.key.alias(..).map_err(other)?,
            s.value.alias(..).map_err(other)?,
        );
        let pairs = vec![
            (
                query.as_slice(),
                query_place.slice_mut(0, ..).map_err(other)?,
            ),
            (key.as_slice(), key_place.slice_mut(0, ..).map_err(other)?),
            (
                value.as_slice(),
                value_place.slice_mut(0, ..).map_err(other)?,
            ),
        ];
        device.pdma.to_hbm(pairs).await.map_err(other)
    }

    /// Submits pooled decode attention with the current row's shared table and bias, with the
    /// kernel [`qwen4_kvattn_decode::blocks_a_slice`] gives the row's `position`: the two- and
    /// three-block kernels read their smaller table and bias at the front of the row's `place`
    /// buffers, as [`Self::position_parts`] and [`Self::sparse_position`] wrote them.
    fn submit_attention(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        place: &Place,
        position: usize,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let s = &self.scratch;
        self.submit_attention_row(
            device,
            pool,
            layer,
            place,
            position,
            (&s.staged, &s.attended),
            work,
        )
    }

    /// [`Self::submit_attention`] from the scaled query `staged` into `attended`. The `position` is
    /// the row's, the same one its table and bias were built for; it does not advance between the
    /// two (a step advances `slot.position` only after its last layer).
    fn submit_attention_row(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        place: &Place,
        position: usize,
        (staged, attended): (&HbmBuffer, &HbmBuffer),
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let query: qwen4_attn::Query = qwen4_arena::tensor(staged)?;
        let mut out: qwen4_attn::AttendedRows = qwen4_arena::tensor(attended)?;
        let (key_pool, value_pool) = (pool.key_pool(layer)?, pool.value_pool(layer)?);
        let submitted = match qwen4_kvattn_decode::blocks_a_slice(position) {
            2 => {
                let table: qwen4_kvattn_decode::Table2 =
                    qwen4_kvattn_decode::prefix_tensor(&place.decode_table)?;
                let bias: qwen4_kvattn_decode::Bias2 =
                    qwen4_kvattn_decode::prefix_tensor(&place.decode_bias)?;
                launch(
                    qwen4_kvattn_decode::attend_rows_e2,
                    (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out),
                )
                .submit()
            }
            3 => {
                let table: qwen4_kvattn_decode::Table3 =
                    qwen4_kvattn_decode::prefix_tensor(&place.decode_table)?;
                let bias: qwen4_kvattn_decode::Bias3 =
                    qwen4_kvattn_decode::prefix_tensor(&place.decode_bias)?;
                launch(
                    qwen4_kvattn_decode::attend_rows_e3,
                    (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out),
                )
                .submit()
            }
            _ => {
                let table: qwen4_kvattn_decode::Table = qwen4_arena::tensor(&place.decode_table)?;
                let bias: qwen4_kvattn_decode::Bias = qwen4_arena::tensor(&place.decode_bias)?;
                launch(
                    qwen4_kvattn_decode::attend_rows_g8,
                    (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out),
                )
                .submit()
            }
        };
        work.push(qwen4_arena::pending(submitted));
        Ok(())
    }

    /// [`qwen4_attend_users::attend_users4_e2`]: the four users' two-block decode attention in one
    /// launch. Each user's table and bias are read at the front of its place buffers, its query
    /// from its staged row and its output into its attended row, as [`Self::submit_attention_row`]
    /// does for one user.
    fn submit_attention_users4(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        group: [usize; 4],
        b: &super::qwen4_prefill::UserRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let (key_pool, value_pool) = (pool.key_pool(layer)?, pool.value_pool(layer)?);
        let user = |u: usize| -> io::Result<(
            qwen4_attn::Query,
            qwen4_attn::AttendedRows,
            qwen4_kvattn_decode::Table2,
            qwen4_kvattn_decode::Bias2,
        )> {
            let query: qwen4_attn::Query =
                qwen4_arena::tensor(&super::qwen4_prefill::UserRows::row(&b.queries, u, 16384)?)?;
            let mut out: qwen4_attn::AttendedRows =
                qwen4_arena::tensor(&super::qwen4_prefill::UserRows::row(&b.attended, u, 8192)?)?;
            let table: qwen4_kvattn_decode::Table2 =
                qwen4_kvattn_decode::prefix_tensor(&self.scratch.places[u].decode_table)?;
            let bias: qwen4_kvattn_decode::Bias2 =
                qwen4_kvattn_decode::prefix_tensor(&self.scratch.places[u].decode_bias)?;
            Ok((query, out, table, bias))
        };
        let (q0, mut o0, t0, b0) = user(group[0])?;
        let (q1, mut o1, t1, b1) = user(group[1])?;
        let (q2, mut o2, t2, b2) = user(group[2])?;
        let (q3, mut o3, t3, b3) = user(group[3])?;
        let submitted = launch(
            qwen4_attend_users::attend_users4_e2,
            (
                &mut *device,
                key_pool,
                value_pool,
                &t0, &q0, &b0,
                &t1, &q1, &b1,
                &t2, &q2, &b2,
                &t3, &q3, &b3,
                &mut o0, &mut o1, &mut o2, &mut o3,
            ),
        )
        .submit();
        work.push(qwen4_arena::pending(submitted));
        Ok(())
    }

    /// [`qwen4_attend_users::attend_users4_e3`]: the four users' three-block decode attention in
    /// one launch, as [`Self::submit_attention_users4`] does for the two-block users.
    fn submit_attention_users4_e3(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        group: [usize; 4],
        b: &super::qwen4_prefill::UserRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let (key_pool, value_pool) = (pool.key_pool(layer)?, pool.value_pool(layer)?);
        let user = |u: usize| -> io::Result<(
            qwen4_attn::Query,
            qwen4_attn::AttendedRows,
            qwen4_kvattn_decode::Table3,
            qwen4_kvattn_decode::Bias3,
        )> {
            let query: qwen4_attn::Query =
                qwen4_arena::tensor(&super::qwen4_prefill::UserRows::row(&b.queries, u, 16384)?)?;
            let out: qwen4_attn::AttendedRows =
                qwen4_arena::tensor(&super::qwen4_prefill::UserRows::row(&b.attended, u, 8192)?)?;
            let table: qwen4_kvattn_decode::Table3 =
                qwen4_kvattn_decode::prefix_tensor(&self.scratch.places[u].decode_table)?;
            let bias: qwen4_kvattn_decode::Bias3 =
                qwen4_kvattn_decode::prefix_tensor(&self.scratch.places[u].decode_bias)?;
            Ok((query, out, table, bias))
        };
        let (q0, mut o0, t0, b0) = user(group[0])?;
        let (q1, mut o1, t1, b1) = user(group[1])?;
        let (q2, mut o2, t2, b2) = user(group[2])?;
        let (q3, mut o3, t3, b3) = user(group[3])?;
        let submitted = launch(
            qwen4_attend_users::attend_users4_e3,
            (
                &mut *device,
                key_pool,
                value_pool,
                &t0, &q0, &b0,
                &t1, &q1, &b1,
                &t2, &q2, &b2,
                &t3, &q3, &b3,
                &mut o0, &mut o1, &mut o2, &mut o3,
            ),
        )
        .submit();
        work.push(qwen4_arena::pending(submitted));
        Ok(())
    }

    /// Puts batched user `u` into its attention group and queues what that completes: a launch of
    /// its own, a full group's, or nothing yet ([`AttentionGroups::leftovers`] has those).
    #[allow(clippy::too_many_arguments)]
    fn submit_attention_joined(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        groups: &mut AttentionGroups,
        u: usize,
        position: usize,
        b: &super::qwen4_prefill::UserRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        match groups.push(u, position) {
            Joined::Two(group) => self.submit_attention_users4(device, pool, layer, group, b, work),
            Joined::Three(group) => {
                self.submit_attention_users4_e3(device, pool, layer, group, b, work)
            }
            Joined::Waits => Ok(()),
            Joined::Alone => {
                self.submit_attention_row_user(device, pool, layer, u, position, b, work)
            }
        }
    }

    /// A user's one-user attention launch in the batched step: its place, staged query and
    /// attended row, as the grouping loops' `else` branch did.
    fn submit_attention_row_user(
        &self,
        device: &mut Device,
        pool: &KvPool,
        layer: usize,
        u: usize,
        position: usize,
        b: &super::qwen4_prefill::UserRows,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let place = &self.scratch.places[u];
        let staged = super::qwen4_prefill::UserRows::row(&b.queries, u, 16384)?;
        let attended = super::qwen4_prefill::UserRows::row(&b.attended, u, 8192)?;
        self.submit_attention_row(device, pool, layer, place, position, (&staged, &attended), work)
    }

    /// Attention layer `layer` of the row on the chip: the host normalizes and rotates the query
    /// and key, writes them and the value into staging, then commits and attends from the pool.
    async fn attention_submit(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &Slot,
        layer: usize,
        qg: &[f32],
        k: &[f32],
        v: &[f32],
        place: &Place,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let s = &self.scratch;
        let (q, _, keys) = self.attention_inputs(slot, layer, qg, k);
        let index = layer / 4;
        self.stage_attention_row(device, &q, &to_bf16(&keys), &to_bf16(v))
            .await?;
        let (key, value) = (qwen4_arena::tensor(&s.key)?, qwen4_arena::tensor(&s.value)?);
        work.push(
            pool.submit_commit_row(device, index, slot_index, slot.position, &key, &value)
                .await?,
        );
        self.sparse_position(device, pool, slot_index, slot, layer, place, work)
            .await?;
        self.submit_attention(device, pool, index, place, slot.position, work)?;
        let attended: qwen4_tail::QHeadRows = qwen4_arena::tensor(&s.attended)?;
        let rows: qwen4_tail::QRows = qwen4_arena::tensor(&s.q)?;
        let mut core: qwen4_tail::QHeadRows = qwen4_arena::tensor(&s.core)?;
        work.push(qwen4_arena::pending(
            launch(
                qwen4_tail::gate_out,
                (&mut *device, &attended, &rows, &mut core),
            )
            .submit(),
        ));
        Ok(())
    }

    /// Writes position `position`'s pooled decode table, bias and rotary angles once for every
    /// attention layer of the row.
    async fn write_position(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot: usize,
        position: usize,
        place: &Place,
    ) -> io::Result<()> {
        let mut parts = self.position_parts(pool, slot, position, place)?;
        let mut pairs = Vec::with_capacity(parts.len());
        for (bytes, buffer) in parts.iter_mut() {
            pairs.push((bytes.as_slice(), buffer.slice_mut(0, ..).map_err(other)?));
        }
        device.pdma.to_hbm(pairs).await.map_err(other)
    }

    /// What [`Self::write_position`] sends: each buffer of `place` with its bytes, so that a batched
    /// step can send every user's in one transfer.
    fn position_parts(
        &self,
        pool: &KvPool,
        slot: usize,
        position: usize,
        place: &Place,
    ) -> io::Result<Vec<(Vec<u8>, HbmBuffer)>> {
        let row = |values: &[f32]| super::qwen4_kvattn_decode::le_bytes(values, |v| v.to_le_bytes());
        let listed = (position + 1) / qwen4_kvpool::QSA_BLOCK;
        let (table, bias) = if listed <= qwen4_kvpool::PICKED {
            let entries = qwen4_kvpool::dense_entries(pool.table(slot)?, position);
            let table = qwen4_kvattn_decode::table_bytes(position, &entries);
            let bias = qwen4_kvattn_decode::bias_bytes(
                position,
                &qwen4_kvpool::dense_bias(position, listed),
            );
            (table, bias)
        } else {
            (Vec::new(), Vec::new())
        };
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..32)
            .map(|i| {
                let angle = position as f32 * self.rotary[i];
                (r(angle.cos()), r(angle.sin()))
            })
            .unzip();
        let mut angles = Vec::with_capacity(2 * 18 * 32 * 4);
        for (table, heads) in [(&cos, 16), (&sin, 16), (&cos, 2), (&sin, 2)] {
            angles.extend_from_slice(&row(table).repeat(heads));
        }
        let block_position = position / qwen4_kvpool::QSA_BLOCK * qwen4_kvpool::QSA_BLOCK;
        let (block_cos, block_sin): (Vec<f32>, Vec<f32>) = (0..32)
            .map(|i| {
                let angle = block_position as f32 * self.rotary[i];
                (r(angle.cos()), r(angle.sin()))
            })
            .unzip();
        let mut index_angles = Vec::with_capacity(2 * 5 * 32 * 4);
        for (table, heads) in [(&cos, 4), (&sin, 4), (&block_cos, 1), (&block_sin, 1)] {
            index_angles.extend_from_slice(&row(table).repeat(heads));
        }
        let control = index_control(pool, slot, position)?.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
        let whole = |buffer: &HbmBuffer| buffer.alias(..).map_err(other);
        let mut parts = Vec::with_capacity(5);
        if listed <= qwen4_kvpool::PICKED {
            // The two- and three-block layouts are shorter than the buffers: alias their bytes.
            let table_place = place.decode_table.alias(..table.len()).map_err(other)?;
            let bias_place = place.decode_bias.alias(..bias.len()).map_err(other)?;
            parts.push((table, table_place));
            parts.push((bias, bias_place));
        }
        parts.push((angles, whole(&place.angles)?));
        parts.push((index_angles, whole(&place.index_angles)?));
        parts.push((control, whole(&place.index_control)?));
        Ok(parts)
    }

    /// Scores and selects a sparse row's blocks, then writes its pooled attention table and bias.
    async fn sparse_position(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &Slot,
        layer: usize,
        place: &Place,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let complete = (slot.position + 1) / qwen4_kvpool::QSA_BLOCK;
        if complete <= qwen4_kvpool::PICKED {
            return Ok(());
        }
        sparse_context(
            "sparse decode pre-score wait",
            qwen4_arena::finish(device, std::mem::take(work), &[]).await,
        )?;
        let mut scoring = Vec::new();
        self.scratch
            .qsa
            .score1(
                device,
                pool,
                slot_index,
                layer / 4,
                &slot.index[layer / 4].query,
                complete,
                &mut scoring,
            )
            .await
            .map_err(|error| {
                io::Error::other(format!("sparse decode score submission: {error}"))
            })?;
        let check = layer == 3
            && std::env::var_os("QWEN4_QSA_CHECK").as_deref() == Some(std::ffi::OsStr::new("1"));
        let selected = self
            .scratch
            .qsa
            .select1(device, scoring, complete, check)
            .await
            .map_err(|error| io::Error::other(format!("sparse decode score selection: {error}")))?;
        if check {
            let query = sparse_context(
                "sparse decode QSA query view",
                slot.index[0].query.alias(..4 * 128 * 4),
            )?;
            let query = sparse_context(
                "sparse decode QSA query download",
                qwen4_indexer::read_f32(device, &query).await,
            )?;
            let keys = sparse_context(
                "sparse decode QSA block-key download",
                pool.read_block_keys(device, 0, slot_index, complete).await,
            )?;
            super::qwen4_index_score::qsa_check(
                &format!("decode {}", slot.position),
                &query,
                &keys,
                &selected,
            );
        }
        let entries = qwen4_kvpool::sparse_entries(
            sparse_context("sparse decode table page lookup", pool.table(slot_index))?,
            &selected.picked,
            slot.position,
        );
        let table = qwen4_kvattn_decode::table_bytes(slot.position, &entries);
        let bias = qwen4_kvattn_decode::bias_bytes(
            slot.position,
            &qwen4_kvpool::sparse_bias(slot.position),
        );
        let (mut table_place, mut bias_place) = (
            sparse_context(
                "sparse decode table upload view",
                place.decode_table.alias(..table.len()),
            )?,
            sparse_context(
                "sparse decode bias upload view",
                place.decode_bias.alias(..bias.len()),
            )?,
        );
        let table_target = sparse_context(
            "sparse decode table target slice",
            table_place.slice_mut(0, ..),
        )?;
        let bias_target = sparse_context(
            "sparse decode bias target slice",
            bias_place.slice_mut(0, ..),
        )?;
        sparse_context(
            "sparse decode table and bias upload",
            device
                .pdma
                .to_hbm(vec![
                    (table.as_slice(), table_target),
                    (bias.as_slice(), bias_target),
                ])
                .await,
        )
    }

    /// Projects the attention input into the QSA indexer's four queries and raw key, then prepares
    /// them in the same ordered work list. The query scratch is per slot and attention layer.
    async fn index_row(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &mut Slot,
        layer: usize,
        place: &Place,
        hc: &HcScratch,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use qwen4_arena::{pending, tensor};
        let s = &self.scratch;
        let x: Row<Hidden> = tensor(&hc.x)?;
        let mut projected: Row<IndexPadded> = tensor(&s.index_projected)?;
        work.push(pending(
            launch(
                qwen4_project::index,
                (&mut *device, &self.attentions[&layer].index_weight, &x),
            )
            .output(&mut projected)
            .submit(),
        ));
        self.index_prep(device, pool, slot, layer, place, &s.index_projected, work)?;
        if layer == 3
            && std::env::var_os("QWEN4_INDEX_CHECK").as_deref() == Some(std::ffi::OsStr::new("1"))
        {
            let position = slot.position;
            let decode = slot.index_decode;
            slot.index_decode += 1;
            qwen4_arena::finish(device, std::mem::take(work), &[]).await?;
            let input = qwen4_indexer::read_bf16(device, &hc.x).await?;
            let projected = s.index_projected.alias(..1280).map_err(other)?;
            let projected = qwen4_indexer::read_bf16(device, &projected).await?;
            let (q_norm, k_norm) = self.attentions[&layer].index.download(device).await?;
            let expected =
                slot.index[0]
                    .check
                    .get_mut()
                    .unwrap()
                    .row(position, &projected, &q_norm, &k_norm, &self.rotary)?;
            if decode % 64 == 0 {
                let context = format!("decode {decode} (position {position})");
                // SAFETY: the alias keeps the padded weight's mapping and lives through the transfer.
                let weight: qwen4_project::Dense<Hidden, IndexPadded> =
                    unsafe { self.attentions[&layer].index_weight.view().alias() };
                let mut weight = weight
                    .to_host::<m![IndexPadded, Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec();
                weight.truncate(640 * HIDDEN);
                qwen4_indexer::check_projection(&context, &input, &weight, &projected, 640);
                let query = slot.index[0].query.alias(..4 * 128 * 4).map_err(other)?;
                let query = qwen4_indexer::read_f32(device, &query).await?;
                qwen4_indexer::check_queries(&context, &query, &expected);
                let keys = pool
                    .read_block_keys(device, 0, slot_index, (position + 1) / 4)
                    .await?;
                qwen4_indexer::check_keys(&context, &keys, slot.index[0].check.get_mut().unwrap().keys());
            }
        }
        Ok(())
    }
    /// The indexer's prep of the row whose index projection is `projected`: its queries, ring entry and block key.
    #[allow(clippy::too_many_arguments)]
    fn index_prep(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot: &mut Slot,
        layer: usize,
        place: &Place,
        projected: &HbmBuffer,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use qwen4_arena::{pending, tensor};
        let at =
            |buffer: &HbmBuffer, range: std::ops::Range<usize>| buffer.alias(range).map_err(other);
        let q: qwen4_indexer::QueryRow = tensor(&at(projected, 0..1024)?)?;
        let raw_k: qwen4_indexer::RawKeyRow = tensor(&at(projected, 1024..1280)?)?;
        let q_cos: qwen4_indexer::Angles<qwen4_indexer::Ih> =
            tensor(&at(&place.index_angles, 0..512)?)?;
        let q_sin: qwen4_indexer::Angles<qwen4_indexer::Ih> =
            tensor(&at(&place.index_angles, 512..1024)?)?;
        let k_cos: qwen4_indexer::Angles<qwen4_indexer::Kh> =
            tensor(&at(&place.index_angles, 1024..1152)?)?;
        let k_sin: qwen4_indexer::Angles<qwen4_indexer::Kh> =
            tensor(&at(&place.index_angles, 1152..1280)?)?;
        let ring_slot: qwen4_indexer::RingSlot = tensor(&at(&place.index_control, 0..4)?)?;
        let block_key_offset: qwen4_indexer::BlockKeyOffset =
            tensor(&at(&place.index_control, 4..8)?)?;
        let state = &mut slot.index[layer / 4];
        let mut ring: qwen4_indexer::RawKeyRing = tensor(&state.ring)?;
        let mut query: qwen4_indexer::IndexQuery = tensor(&at(&state.query, 0..4 * 128 * 4)?)?;
        let weights = &self.attentions[&layer].index;
        let prep = {
            let mut block_key_pool = pool.block_key_writer(layer / 4)?;
            pending(
            launch(
                qwen4_indexer::index_prep_row,
                (
                    &mut *device,
                    &q,
                    &raw_k,
                    weights.q_norm(),
                    weights.k_norm(),
                    &q_cos,
                    &q_sin,
                    &k_cos,
                    &k_sin,
                    &ring_slot,
                    &mut ring,
                    &block_key_offset,
                    &mut query,
                    &mut *block_key_pool,
                ),
            )
            .submit(),
            )
        };
        work.push(prep);
        Ok(())
    }

    /// Attention layer `layer` on the chip after its projections: the prologue writes staging,
    /// the commit fills the pool, then pooled decode attention and its gate run.
    async fn attention_device(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &Slot,
        layer: usize,
        gate: bool,
        place: &Place,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use qwen4_arena::{pending, tensor};
        let s = &self.scratch;
        let host = &self.attentions[&layer];
        let index = layer / 4;
        let q: qwen4_rope::QRows = tensor(&s.q)?;
        let k: qwen4_rope::KRows = tensor(&s.k)?;
        let v: qwen4_attn::Row = tensor(&s.v)?;
        let a = |range: std::ops::Range<usize>| -> io::Result<HbmBuffer> {
            place.angles.alias(range).map_err(other)
        };
        let q_cos: qwen4_rope::Angles<qwen4_rope::Qh> = tensor(&a(0..2048)?)?;
        let q_sin: qwen4_rope::Angles<qwen4_rope::Qh> = tensor(&a(2048..4096)?)?;
        let k_cos: qwen4_rope::Angles<qwen4_rope::Kh> = tensor(&a(4096..4352)?)?;
        let k_sin: qwen4_rope::Angles<qwen4_rope::Kh> = tensor(&a(4352..4608)?)?;
        let mut query: qwen4_attn::Query = tensor(&s.staged)?;
        let (mut key, mut value): (qwen4_attn::Row, qwen4_attn::Row) =
            (tensor(&s.key)?, tensor(&s.value)?);
        work.push(pending(
            launch(
                qwen4_rope::prologue,
                (
                    &mut *device,
                    &q,
                    &k,
                    &v,
                    &host.q_rows,
                    &host.k_rows,
                    (&q_cos, &q_sin),
                    (&k_cos, &k_sin),
                    &mut query,
                    &mut key,
                    &mut value,
                ),
            )
            .submit(),
        ));
        // `write_position` put the row's cache offset behind the index controls.
        let offset = place.index_control.alias(8..12).map_err(other)?;
        work.push(pool.submit_commit_row_at(device, index, &offset, &key, &value)?);
        self.sparse_position(device, pool, slot_index, slot, layer, place, work)
            .await?;
        self.submit_attention(device, pool, index, place, slot.position, work)?;
        if !gate {
            return Ok(());
        }
        let attended: qwen4_tail::QHeadRows = tensor(&s.attended)?;
        let rows: qwen4_tail::QRows = tensor(&s.q)?;
        let mut core: qwen4_tail::QHeadRows = tensor(&s.core)?;
        work.push(pending(
            launch(
                qwen4_tail::gate_out,
                (&mut *device, &attended, &rows, &mut core),
            )
            .submit(),
        ));
        Ok(())
    }

    /// Attention layer `layer` of the row whose projections are `qg`, `k`, `v`, on the host
    /// between launches (`QWEN4_HOST_ATTN`).
    async fn attention(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &mut Slot,
        layer: usize,
        qg: &[f32],
        k: &[f32],
        v: &[f32],
        place: &Place,
    ) -> io::Result<Vec<f32>> {
        let (q, gate, keys) = self.attention_inputs(slot, layer, qg, k);
        let index = layer / 4;
        self.stage_attention_row(device, &q, &to_bf16(&keys), &to_bf16(v))
            .await?;
        let (key, value) = (
            qwen4_arena::tensor(&self.scratch.key)?,
            qwen4_arena::tensor(&self.scratch.value)?,
        );
        let mut work = vec![
            pool.submit_commit_row(device, index, slot_index, slot.position, &key, &value)
                .await?,
        ];
        self.sparse_position(device, pool, slot_index, slot, layer, place, &mut work)
            .await?;
        self.submit_attention(device, pool, index, place, slot.position, &mut work)?;
        let attended = qwen4_arena::finish(device, work, &[&self.scratch.attended])
            .await?
            .into_iter()
            .next()
            .expect("attended row");
        // Head order is kv * 8 + g, gated by sigmoid(gate).
        let mut o = vec![0f32; 16 * 256];
        for g in 0..8 {
            for kv in 0..2 {
                for d in 0..256 {
                    let head = kv * 8 + g;
                    let value = r(attended[head * 256 + d].to_f32());
                    o[head * 256 + d] = r(value * r(sigmoid(gate[head * 256 + d])));
                }
            }
        }
        Ok(o)
    }

    /// The gated RMS norm of GDN layer `layer`'s output `o` by `z`, then its `out_proj`.
    async fn gated_out(
        &self,
        device: &mut Device,
        layer: usize,
        z: &[f32],
        o: &[f32],
    ) -> io::Result<Vec<f32>> {
        let at = format!("{P}.layers.{layer}.linear_attn");
        let core = self.gated_core(layer, z, o);
        self.project(device, &format!("{at}.out_proj"), &core).await
    }

    /// GDN layer `layer`'s gated RMS norm of `o` by `z`, per head of 128.
    fn gated_core(&self, layer: usize, z: &[f32], o: &[f32]) -> Vec<f32> {
        let host = &self.deltas[&layer];
        // Gated RMS norm per head of 128: w * bf16(norm(o)) * sigmoid(z).
        let mut core = Vec::with_capacity(4096);
        for head in 0..32 {
            let x = &o[head * 128..(head + 1) * 128];
            let mean = x.iter().map(|v| v * v).sum::<f32>() / 128.0;
            let scale = 1.0 / (mean + EPS).sqrt();
            for d in 0..128 {
                let normed = r(r(x[d] * scale) * host.norm[d]);
                core.push(r(normed * sigmoid(z[head * 128 + d])));
            }
        }
        core
    }

    /// MoE layer `layer` of the mixed row `x`, also on the device in the scratch, its router `logits`.
    /// Layer `layer`'s routing of the mixed row `x` with router `logits`: the top 8 experts in
    /// ascending order, then their BF16 weights and the shared expert's gate after them.
    fn route(&self, layer: usize, x: &[f32], logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let top = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
        let total: f32 = exp.iter().sum();
        let mut order: Vec<usize> = (0..exp.len()).collect();
        order.sort_by(|&i, &j| {
            exp[j]
                .partial_cmp(&exp[i])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(i.cmp(&j))
        });
        let mut chosen: Vec<(usize, f32)> =
            order[..8].iter().map(|&e| (e, exp[e] / total)).collect();
        let sum: f32 = chosen.iter().map(|(_, p)| p).sum();
        for (_, p) in &mut chosen {
            *p = r(*p / sum);
        }
        chosen.sort_by_key(|(e, _)| *e);
        let mut weights: Vec<f32> = chosen.iter().map(|(_, p)| *p).collect();
        weights.push(r(sigmoid(linear(&self.shared_gates[layer], x)[0])));
        (chosen.iter().map(|(e, _)| *e).collect(), weights)
    }

    /// The layer's qkv/q projection for prefill: the shared FP8 codes when QWEN4_FP8_DENSE
    /// loaded them in place of the BF16 leaf, else the BF16 leaf itself.
    fn wide_weight(&self, layer: usize, name: &str) -> io::Result<super::qwen4_prefill::WideWeight<'_>> {
        match self.dense8.get(&layer) {
            Some(d8) => Ok(super::qwen4_prefill::WideWeight::Fp8(&d8.codes, &d8.prefill_scales)),
            None => Ok(super::qwen4_prefill::WideWeight::Bf16(
                self.projections.wide(name)?,
            )),
        }
    }

    /// Submits layer `layer`'s mixer half fused: the read and input projections, the GDN token or
    /// the attention, then the output projection and inject (`qwen4_fused`).
    async fn mixer_half(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &mut Slot,
        layer: usize,
        mixer: &str,
        place: &Place,
        hc: &HcScratch,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use qwen4_arena::{pending, tensor};
        let s = &self.scratch;
        let p = &self.projections;
        let at = format!("{P}.layers.{layer}");
        let (norm, offset, down, up, inject) = self.hyper.parts(mixer)?;
        let inject = inject.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
        })?;
        let h: qwen4_tail::Streamed = tensor(hc.h())?;
        let mut x: Row<Hidden> = tensor(&hc.x)?;
        let mut gates: Row<Gates> = tensor(&hc.gates)?;
        if is_attention(layer) {
            let a = format!("{at}.self_attn");
            let (wk, wv) = (
                p.narrow(&format!("{a}.k_proj"))?,
                p.narrow(&format!("{a}.v_proj"))?,
            );
            let mut q: Row<qwen4_project::Wide> = tensor(&s.q)?;
            let mut k: Row<qwen4_project::Narrow> = tensor(&s.k)?;
            let mut v: Row<qwen4_project::Narrow> = tensor(&s.v)?;
            work.push(pending(if let Some(d8) = self.dense8.get(&layer) {
                // SAFETY: `d8.codes` holds this layer's q projection in block-FP8, row-major
                // [Wide, Hidden] — the same bytes in the same order `WIDE8Codes`
                // (m![Wide, B16, G], Hidden == B16 * G) describes. The alias views `d8.codes`' buffer, and `d8`
                // (in `self.dense8`) outlives the launch.
                let c8 = d8.decode_codes();
                launch(
                    qwen4_fused::attn_front8,
                    (
                        &mut *device,
                        (norm, offset),
                        (down, up, inject),
                        ((&c8, &d8.decode_scales), wk, wv),
                        &h,
                        (&mut x, &mut gates),
                        (&mut q, &mut k, &mut v),
                    ),
                )
                .submit()
            } else {
                let wq = p.wide(&format!("{a}.q_proj"))?;
                fused_launch!(
                    attn_front,
                    attn_front_exact,
                    (
                        &mut *device,
                        (norm, offset),
                        (down, up, inject),
                        (wq, wk, wv),
                        &h,
                        (&mut x, &mut gates),
                        (&mut q, &mut k, &mut v)
                    )
                )
            }));
            self.index_row(device, pool, slot_index, slot, layer, place, hc, work)
                .await?;
            self.attention_device(device, pool, slot_index, slot, layer, false, place, work)
                .await?;
            let attended: qwen4_tail::QHeadRows = tensor(&s.attended)?;
            let rows: qwen4_tail::QRows = tensor(&s.q)?;
            let out = p.from_half(&format!("{a}.o_proj"))?;
            let gates: Row<Gates> = tensor(&hc.gates)?;
            let mut h: qwen4_tail::Streamed = tensor(hc.h())?;
            work.push(pending(fused_launch!(
                attn_back,
                attn_back_exact,
                (&mut *device, &attended, &rows, out, &gates, &mut h)
            )));
        } else {
            let l = format!("{at}.linear_attn");
            let (wz, wab) = (
                p.half(&format!("{l}.in_proj_z"))?,
                p.experts_leaf(&format!("{l}.in_proj_ab"))?,
            );
            let mut qkv: Row<qwen4_project::Wide> = tensor(&s.qkv)?;
            let mut z: Row<Half> = tensor(&s.z)?;
            let mut ab: Row<qwen4_project::Experts> = tensor(&s.ab)?;
            work.push(pending(if let Some(d8) = self.dense8.get(&layer) {
                // SAFETY: `d8.codes` holds this layer's in_proj_qkv in block-FP8, row-major
                // [Wide, Hidden] — the same bytes in the same order `WIDE8Codes`
                // (m![Wide, B16, G], Hidden == B16 * G) describes. The alias views `d8.codes`' buffer, and `d8`
                // (in `self.dense8`) outlives the launch.
                let c8 = d8.decode_codes();
                launch(
                    qwen4_fused::gdn_front8,
                    (
                        &mut *device,
                        (norm, offset),
                        (down, up, inject),
                        ((&c8, &d8.decode_scales), wz, wab),
                        &h,
                        (&mut x, &mut gates),
                        (&mut qkv, &mut z, &mut ab),
                    ),
                )
                .submit()
            } else {
                let wqkv = p.wide(&format!("{l}.in_proj_qkv"))?;
                fused_launch!(
                    gdn_front,
                    gdn_front_exact,
                    (
                        &mut *device,
                        (norm, offset),
                        (down, up, inject),
                        (wqkv, wz, wab),
                        &h,
                        (&mut x, &mut gates),
                        (&mut qkv, &mut z, &mut ab)
                    )
                )
            }));
            let host = &self.deltas[&layer];
            slot.deltas[layer - layer / 4].submit_token(
                device,
                &host.weights,
                &s.qkv,
                &s.ab,
                &s.o,
                work,
            )?;
            let o: qwen4_tail::HeadRows = tensor(&s.o)?;
            let z: Row<Half> = tensor(&s.z)?;
            let out = p.from_half(&format!("{l}.out_proj"))?;
            let gates: Row<Gates> = tensor(&hc.gates)?;
            let mut h: qwen4_tail::Streamed = tensor(hc.h())?;
            work.push(pending(fused_launch!(
                gdn_back,
                gdn_back_exact,
                (
                    &mut *device,
                    (&self.tail_norm, &host.tiled),
                    (&o, &z),
                    out,
                    &gates,
                    &mut h
                )
            )));
        }
        Ok(())
    }

    /// 128 prompt tokens through the model at once (innergate, `QWEN4_PREFILL`): the residual
    /// streams of all 128 rows stay on the chip through every layer's chunk kernels
    /// (`qwen4_prefill`); PLE runs on the host a row at a time; the last row's streams go through
    /// the LM head if `keep`.
    /// `QWEN4_SPLIT_LAYER=<at>` runs layers `0..at` and `at..LAYERS` as two calls, reading the
    /// residual streams back to the host between them. The chunk is 128 rows of `tokens`, of which
    /// only the first `valid` (a multiple of 4) are real; the rest are padding.
    #[allow(clippy::too_many_arguments)]
    async fn prefill_chunk(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        tokens: &[i64],
        valid: usize,
        keep: bool,
    ) -> io::Result<Option<i32>> {
        use super::qwen4_prefill as pf;
        let t0 = Instant::now();
        if let Some(second) = &self.second {
            let rows = self
                .prefill_chunk_layers(
                    device,
                    pool,
                    slot_index,
                    slot,
                    tokens,
                    valid,
                    None,
                    0..second.split,
                )
                .await?;
            let job = Upper::Chunk {
                at: slot_index,
                position: slot.position,
                tokens: tokens.to_vec(),
                streams: pf::fetch(device, rows).await?,
                keep,
            };
            slot.position += valid;
            pf::note_chunk(t0);
            return Ok(second.run(job, keep).await?.first().copied());
        }
        let rows = match split_layer() {
            Some(at) => {
                let first = self
                    .prefill_chunk_layers(
                        device,
                        pool,
                        slot_index,
                        slot,
                        tokens,
                        valid,
                        None,
                        0..at,
                    )
                    .await?;
                let t = Instant::now();
                let host = pf::fetch(device, first).await?;
                profile::record("prefill.split_fetch", t);
                self.prefill_chunk_layers(
                    device,
                    pool,
                    slot_index,
                    slot,
                    tokens,
                    valid,
                    Some(host),
                    at..LAYERS,
                )
                .await?
            }
            None => {
                self.prefill_chunk_layers(
                    device,
                    pool,
                    slot_index,
                    slot,
                    tokens,
                    valid,
                    None,
                    0..LAYERS,
                )
                .await?
            }
        };
        slot.position += valid;
        pf::note_chunk(t0);
        let next = if keep {
            self.last_row_token(device, rows, valid - 1).await?
        } else {
            None
        };
        Ok(next)
    }

    /// Layers `layers` of [`Self::prefill_chunk`] over one 128-token chunk: from their embeddings, or
    /// from the residual streams `streams` (one host vector) that the layers before left. Returns the
    /// chunk's streams, resident in the workspace's rows. Leaves `slot.position` to the caller.
    #[allow(clippy::too_many_arguments)]
    async fn prefill_chunk_layers(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        tokens: &[i64],
        valid: usize,
        streams: Option<Vec<bf16>>,
        layers: std::ops::Range<usize>,
    ) -> io::Result<super::qwen4_prefill::StreamRows> {
        use super::qwen4_prefill as pf;
        self.conv_home(device, slot_index, slot).await?;
        if tokens.len() != 128 || tokens.iter().any(|&t| t < 0 || t as usize >= VOCABULARY) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a chunk is 128 valid tokens",
            ));
        }
        if valid == 0 || valid > 128 || valid % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a chunk's valid rows are 1 to 128, a multiple of 4",
            ));
        }
        if layers.is_empty() || layers.end > LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a layer range is non-empty and within the model's layers",
            ));
        }
        pool.reserve(slot_index, slot.position + 128)?;
        let start = slot.position;
        let mut workspace = self.prefill.lock().await;
        workspace
            .attn
            .update(device, pool, &[(slot_index, start, 1)], &self.rotary)
            .await?;
        let h = match streams {
            Some(streams) => {
                if streams.len() != 128 * WIDE {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "the residual streams are one 128-token chunk wide",
                    ));
                }
                streams
            }
            None => {
                let mut h: Vec<bf16> = Vec::with_capacity(128 * STREAMS * HIDDEN);
                for &token in tokens {
                    let embedding = to_bf16(&bf16_row(&self.embed, token as usize, HIDDEN));
                    for _ in 0..STREAMS {
                        h.extend_from_slice(&embedding);
                    }
                }
                h
            }
        };
        let mut rows = pf::upload_rows(device, vec![h], &workspace.rows)
            .await?
            .remove(0);
        let p = &self.projections;
        for layer in layers.clone() {
            if layer == PLE_LAYER {
                let t = Instant::now();
                let all = pf::fetch(device, rows).await?;
                let mut embeddings = Vec::with_capacity(128 * HIDDEN);
                for (row, &token) in tokens.iter().enumerate() {
                    if row < valid {
                        embeddings.extend(to_bf16(&self.ngram_embedding(slot, token)));
                    } else {
                        // A padding row takes no n-gram context: a zero embedding row.
                        embeddings.extend(vec![bf16::from_bits(0); HIDDEN]);
                    }
                }
                let at = format!("{P}.layers.{PLE_LAYER}.ple");
                let (keys, values) = pf::ple_rows(
                    device,
                    p.wide(&format!("{at}.key_proj"))?,
                    p.square(&format!("{at}.value_proj"))?,
                    embeddings.clone(),
                    &workspace.ple,
                )
                .await?;
                if std::env::var_os("QWEN4_PLE_CHECK").is_some() {
                    let (kn, vn) = (format!("{at}.key_proj"), format!("{at}.value_proj"));
                    for row in [0usize, 1, 64, 127] {
                        let e = embeddings[row * HIDDEN..(row + 1) * HIDDEN].to_vec();
                        let one = self
                            .projections
                            .project_many(device, &[&kn, &vn], e)
                            .await?;
                        let cmp = |a: &[bf16], b: &[bf16]| {
                            let (mut n, mut worst, mut scale) = (0usize, 0f32, 0f32);
                            for (x, y) in a.iter().zip(b) {
                                let (x, y) = (x.to_f32(), y.to_f32());
                                n += usize::from(x != y);
                                worst = worst.max((x - y).abs());
                                scale = scale.max(y.abs());
                            }
                            format!(
                                "{n} of {} differ, worst {worst:.3e} (max {scale:.3e})",
                                b.len()
                            )
                        };
                        eprintln!(
                            "qwen4 ple check row {row}: key {}; value {}",
                            cmp(&keys[row * WIDE..(row + 1) * WIDE], &one[0]),
                            cmp(&values[row * HIDDEN..(row + 1) * HIDDEN], &one[1])
                        );
                    }
                }
                let mut out = Vec::with_capacity(all.len());
                for row in 0..tokens.len() {
                    let mut hr = from_bf16(&all[row * WIDE..(row + 1) * WIDE]);
                    if row < valid {
                        let injected = self.ple_tail(
                            slot,
                            &keys[row * WIDE..(row + 1) * WIDE],
                            &values[row * HIDDEN..(row + 1) * HIDDEN],
                            &hr,
                        );
                        for (v, q) in hr.iter_mut().zip(injected) {
                            *v = r(*v + q);
                        }
                    }
                    out.extend(to_bf16(&hr));
                }
                rows = pf::upload_rows(device, vec![out], &workspace.rows)
                    .await?
                    .remove(0);
                profile::note(
                    "prefill.ple",
                    format!("{:.1} ms", t.elapsed().as_secs_f64() * 1e3),
                );
                profile::record("prefill.ple", t);
            }
            let at = format!("{P}.layers.{layer}");
            let t = Instant::now();
            let mixer = format!("{at}.attn_hyper_connection");
            let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
            let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
            let offsets = self.prefill_offsets(device, &mixer, offset).await?;
            if is_attention(layer) {
                let a = format!("{at}.self_attn");
                let host = &self.attentions[&layer];
                let parts = pf::AttnParts {
                    offset,
                    mixer: (down, up, inject),
                    inputs: (
                        self.wide_weight(layer, &format!("{a}.q_proj"))?,
                        p.narrow(&format!("{a}.k_proj"))?,
                        p.narrow(&format!("{a}.v_proj"))?,
                    ),
                    index: &host.index_weight,
                    index_norms: &host.index,
                    q_norm: &host.q_rows,
                    k_norm: &host.k_rows,
                    rotary: &self.rotary,
                    out: p.from_half(&format!("{a}.o_proj"))?,
                };
                pf::attn_half(
                    device,
                    &parts,
                    pool,
                    slot_index,
                    layer / 4,
                    start,
                    (start / 128) % pf::BATCH_CHUNKS,
                    &slot.index[layer / 4],
                    &self.scratch.qsa,
                    &offsets,
                    &mut rows,
                    Some(&workspace.attn),
                    None,
                    None,
                    None,
                    None,
                )
                .await?;
                profile::record("prefill.attn", t);
            } else {
                let l = format!("{at}.linear_attn");
                let host = &self.deltas[&layer];
                let parts = pf::GdnParts {
                    offset,
                    mixer: (down, up, inject),
                    inputs: (
                        self.wide_weight(layer, &format!("{l}.in_proj_qkv"))?,
                        p.half(&format!("{l}.in_proj_z"))?,
                        p.experts_leaf(&format!("{l}.in_proj_ab"))?,
                    ),
                    conv: &host.weights,
                    tiled: &host.tiled,
                    out: p.from_half(&format!("{l}.out_proj"))?,
                    wide16: None,
                };
                let seq = &mut slot.deltas[layer - layer / 4];
                if valid == 128 {
                    pf::gdn_half(
                        device,
                        &parts,
                        seq,
                        &offsets,
                        &mut rows,
                        &workspace.gdn,
                        None,
                        false,
                        None,
                        None,
                    )
                    .await?;
                } else {
                    // The padded chunk's recurrence stops at `valid` rows; wait for the work before
                    // the next layer reads the rows.
                    let mut work = Vec::new();
                    pf::gdn_half_tail(
                        device,
                        &parts,
                        seq,
                        valid,
                        &offsets,
                        &mut rows,
                        &workspace.gdn,
                        &mut work,
                    )?;
                    qwen4_arena::finish(device, work, &[]).await?;
                }
                profile::record("prefill.gdn", t);
            }
            let t = Instant::now();
            let mixer = format!("{at}.mlp_hyper_connection");
            let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
            let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
            let offsets = self.prefill_offsets(device, &mixer, offset).await?;
            let (router_weight, (sg, su, sd), bank) = p.moe_parts(layer)?;
            let gate16 = self.prefill_gate16(device, layer).await?;
            let parts = pf::MoeParts2 {
                offset,
                mixer: (down, up, inject),
                router: router_weight,
                gate16: &gate16,
                shared: (sg, su, sd),
                bank,
                tables: self.projections.scale_tables(layer),
                wide: self.projections.wide_tables(layer),
            };
            pf::moe_half_rows2(device, &parts, &offsets, &mut rows, &workspace.moe).await?;
            profile::record("prefill.moe", t);
        }
        Ok(rows)
    }

    /// Layers `layers` of [`Self::prefill_batch`] over every run's `tokens`: from their embeddings,
    /// or from the residual streams `streams` that the layers before left. Returns every
    /// chunk's streams, resident in the workspace's rows. Leaves each run's `slot.position` to the
    /// caller. `tokens` is whole chunks of 128; only a run's last chunk's rows past its `valid`
    /// are 0 padding.
    #[allow(clippy::too_many_arguments)]
    async fn prefill_layers(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        runs: &mut [Run<'_>],
        streams: Option<StreamImage>,
        layers: std::ops::Range<usize>,
    ) -> io::Result<Vec<super::qwen4_prefill::StreamRows>> {
        use super::qwen4_prefill as pf;
        for run in runs.iter_mut() {
            self.conv_home(device, run.at, run.slot).await?;
        }
        let chunks: usize = runs.iter().map(|r| r.tokens.len() / 128).sum();
        if runs.is_empty() || chunks == 0 || chunks > pf::BATCH_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a batch is 1 to {} chunks of 128 tokens, its valid count a multiple of 4 past all but the last chunk",
                    pf::BATCH_CHUNKS
                ),
            ));
        }
        for run in runs.iter() {
            let (tokens, valid) = (&run.tokens, run.valid);
            if tokens.len() % 128 != 0
                || tokens.len() / 128 > pf::BATCH_CHUNKS
                || valid % 4 != 0
                || valid > tokens.len()
                || valid <= tokens.len().saturating_sub(128)
                || tokens.iter().any(|&t| t < 0 || t as usize >= VOCABULARY)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "a batch is 1 to {} chunks of 128 tokens, its valid count a multiple of 4 past all but the last chunk",
                        pf::BATCH_CHUNKS
                    ),
                ));
            }
        }
        for (i, run) in runs.iter().enumerate() {
            if runs[i + 1..].iter().any(|other| other.at == run.at) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a batch's runs hold distinct slots",
                ));
            }
        }
        // More than one run holds dense sequences only: no second chip, no split layer, no check.
        let multi = runs.len() > 1;
        if multi
            && (runs.iter().any(|r| {
                r.slot.position % 128 != 0
                    || (!sparse_users() && r.slot.position + r.tokens.len() > qwen4_attn::POSITIONS)
            }) || self.second.is_some()
                || split_layer().is_some()
                || std::env::vars_os().any(|(k, _)| {
                    let k = k.to_string_lossy();
                    k.starts_with("QWEN4_") && k.ends_with("_CHECK")
                }))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "more than one run starts on a chunk boundary, without the second chip, a split layer or a check",
            ));
        }
        // Only the PLE device tail and the GDN tail run a padded last chunk; the host tail, the
        // per-chunk PLE path and the checks read every row as real.
        let padded = runs.iter().any(|r| r.valid < r.tokens.len());
        if padded
            && [
                "QWEN4_PLE_HOST",
                "QWEN4_PLE_PER_CHUNK",
                "QWEN4_PLE_DEVICE_CHECK",
                "QWEN4_PLE_BATCH_CHECK",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a padded batch runs the PLE device tail only",
            ));
        }
        if multi
            && ["QWEN4_PLE_HOST", "QWEN4_PLE_PER_CHUNK"]
                .iter()
                .any(|name| std::env::var_os(name).is_some())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the PLE host tail and per-chunk paths hold one run",
            ));
        }
        if layers.is_empty() || layers.end > LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a layer range is non-empty and within the model's layers",
            ));
        }
        // A save's count is the run's first tokens' count: a multiple of 128, above 0 and at most
        // its valid rows, ascending and distinct. The host tail and the checks hold no copies: a
        // save runs the device tail.
        for run in runs.iter() {
            let mut last = 0;
            for (count, _) in &run.saves {
                if *count <= last || *count % 128 != 0 || *count > run.valid {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a save's count is a multiple of 128, above 0 and at most the run's valid rows, ascending and distinct",
                    ));
                }
                last = *count;
            }
        }
        if runs.iter().any(|r| !r.saves.is_empty())
            && [
                "QWEN4_PLE_HOST",
                "QWEN4_PLE_PER_CHUNK",
                "QWEN4_PLE_DEVICE_CHECK",
                "QWEN4_PLE_BATCH_CHECK",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a save runs the PLE device tail only",
            ));
        }
        // A save is allocated whole at load: the pool holds the rest of the HBM while serving.
        if runs.iter().any(|r| {
            r.saves
                .iter()
                .any(|(_, saved)| saved.deltas.len() != r.slot.deltas.len())
        }) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a save holds one state per delta-net layer",
            ));
        }
        let entered = Instant::now();
        for run in runs.iter() {
            pool.reserve(run.at, run.slot.position + run.tokens.len())?;
        }
        // Every chunk of every run in order: its run, its start, and its count of real rows when it
        // is the run's padded last chunk.
        let batch_chunks: Vec<RunChunk> = runs
            .iter()
            .enumerate()
            .flat_map(|(ri, r)| {
                let n = r.tokens.len() / 128;
                (0..n).map(move |c| RunChunk {
                    run: ri,
                    start: r.slot.position + c * 128,
                    tail: if c == n - 1 && r.valid < r.tokens.len() {
                        r.valid - (n - 1) * 128
                    } else {
                        0
                    },
                })
            })
            .collect();
        // Each run's first chunk's index in `batch_chunks`, for a chunk's index within its run.
        let run_first: Vec<usize> = runs
            .iter()
            .scan(0, |at, r| {
                let first = *at;
                *at += r.tokens.len() / 128;
                Some(first)
            })
            .collect();
        // The n-gram rows depend only on the tokens: built on the host while layer 0 runs
        // (QWEN4_NGRAM_LATE=1: at the PLE layer), every run's rows in one thread.
        let mut ngram_early = (layers.contains(&PLE_LAYER)
            && std::env::var_os("QWEN4_NGRAM_LATE").is_none()
            && std::env::var_os("QWEN4_PLE_PER_CHUNK").is_none())
        .then(|| {
            let table = self.ple.ngram.clone();
            let owned: Vec<([i64; 2], Vec<i64>)> = runs
                .iter()
                .map(|r| (r.slot.context, r.tokens.clone()))
                .collect();
            std::thread::spawn(move || {
                owned
                    .into_iter()
                    .map(|(context, tokens)| table.batch_rows(context, &tokens))
                    .collect::<Vec<_>>()
            })
        });

        let mut workspace = self.prefill.lock().await;
        let attn_runs: Vec<(usize, usize, usize)> = runs
            .iter()
            .map(|r| (r.at, r.slot.position, r.tokens.len() / 128))
            .collect();
        workspace
            .attn
            .update(device, pool, &attn_runs, &self.rotary)
            .await?;
        if std::env::var_os("QWEN4_ANGLES_PER_LAYER").is_none() {
            workspace.attn.add_angles(device, &self.rotary).await?;
        }
        profile::record("prefill.batch_tables", entered);
        let tables_ms = entered.elapsed().as_secs_f64() * 1e3;
        let scratch = &workspace.batch;
        let mut all_rows: Vec<pf::StreamRows> = Vec::with_capacity(chunks);
        // The last MoE half's combines, pending until the next host read (QWEN4_MOE_WAIT=1: awaited in the half).
        let carry_moe = std::env::var_os("QWEN4_MOE_WAIT").is_none()
            && std::env::var_os("QWEN4_BATCH_MOE_CHECK").is_none();
        let mut carry: Vec<qwen4_arena::Pending> = Vec::new();
        let expand = std::env::var_os("QWEN4_UPLOAD_STREAMS").is_none();
        if let Some(rows) = streams {
            if rows.chunks != chunks {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "one residual stream per 128-token chunk",
                ));
            }
            all_rows.extend(rows.upload(device, &workspace.rows).await?);
        } else if expand && pf::batch_reuse() {
            use rayon::prelude::*;
            // The embeddings' own bytes, into one kept huge-page buffer.
            const ROW: usize = HIDDEN * 2;
            let tokens: Vec<i64> = runs.iter().flat_map(|r| r.tokens.iter().copied()).collect();
            let mut host = scratch.host_buffer(2, pf::BATCH_CHUNKS * 128 * ROW);
            let bytes = &mut host[..tokens.len() * ROW];
            super::qwen4_union_attn::host_pool().install(|| {
                (bytes.par_chunks_mut(128 * ROW).zip(tokens.par_chunks(128))).for_each(
                    |(rows, tokens)| {
                        for (row, &token) in rows.chunks_exact_mut(ROW).zip(tokens) {
                            let at = token as usize * ROW;
                            row.copy_from_slice(&self.embed.bytes()[at..at + ROW]);
                        }
                    },
                )
            });
            all_rows.extend(
                pf::upload_embedding_bytes(
                    device,
                    bytes,
                    &mut carry,
                    &workspace.ple,
                    &workspace.rows,
                )
                .await?,
            );
            scratch.keep_host_buffer(2, host);
        } else {
            let mut first_rows = Vec::with_capacity(chunks);
            for run in runs.iter() {
                for chunk in run.tokens.chunks(128) {
                    let mut h: Vec<bf16> =
                        Vec::with_capacity(128 * if expand { 1 } else { STREAMS } * HIDDEN);
                    for &token in chunk {
                        let embedding = to_bf16(&bf16_row(&self.embed, token as usize, HIDDEN));
                        for _ in 0..if expand { 1 } else { STREAMS } {
                            h.extend_from_slice(&embedding);
                        }
                    }
                    first_rows.push(h);
                }
            }
            // Every chunk's rows in one transfer: the embeddings, copied into the four streams on the device
            // (QWEN4_UPLOAD_STREAMS=1: the streams themselves).
            if expand {
                all_rows.extend(
                    pf::upload_embeddings(
                        device,
                        first_rows,
                        &mut carry,
                        &workspace.ple,
                        &workspace.rows,
                    )
                    .await?,
                );
            } else {
                all_rows.extend(pf::upload_rows(device, first_rows, &workspace.rows).await?);
            }
        }
        // The checks read rows back on the host before layer 0's MoE half awaits the copies.
        if std::env::vars_os().any(|(k, _)| {
            k.to_string_lossy().starts_with("QWEN4_") && k.to_string_lossy().ends_with("_CHECK")
        }) {
            for w in std::mem::take(&mut carry) {
                w.await?;
            }
        }
        let between = BATCH_ENDED.lock().unwrap().map_or(0.0, |t| (entered - t).as_secs_f64() * 1e3);
        profile::note(
            "prefill.start",
            format!(
                "batch {chunks} between {between:.2} tables {tables_ms:.2} embed {:.2} ms",
                entered.elapsed().as_secs_f64() * 1e3 - tables_ms
            ),
        );
        // QWEN4_GDN_TAIL_BLOCKS=0 keeps today's per-token GDN tail; the default runs a padded
        // chunk's recurrence through the full chunk's fast path, its padding capped so it changes
        // nothing.
        let tail_blocks = std::env::var_os("QWEN4_GDN_TAIL_BLOCKS").as_deref()
            != Some(std::ffi::OsStr::new("0"));
        if tail_blocks && batch_chunks.iter().any(|m| m.tail != 0) {
            // The padded chunks' gate caps, one host->device write into the workspace's cap buffers.
            let tails: Vec<(usize, usize)> = batch_chunks
                .iter()
                .enumerate()
                .filter(|(_, m)| m.tail != 0)
                .map(|(c, m)| (c, m.tail))
                .collect();
            pf::write_gdn_caps(device, &tails, &workspace.gdn_caps).await?;
        }
        let p = &self.projections;
        for layer in layers.clone() {
            if layer == PLE_LAYER {
                for w in std::mem::take(&mut carry) {
                    w.await?;
                }
            }
            if layer == PLE_LAYER && std::env::var_os("QWEN4_PLE_PER_CHUNK").is_none() {
                // All chunks at once: the same values as chunk by chunk (n-gram rows and tails are
                // row-wise; the dilated conv reads the normalized rows before it, across chunks too).
                let t = Instant::now();
                let embeds: Vec<(Vec<Vec<bf16>>, [i64; 2])> = match ngram_early.take() {
                    Some(handle) => handle.join().expect("n-gram rows thread"),
                    None => runs
                        .iter()
                        .map(|r| self.ple.ngram.batch_rows(r.slot.context, &r.tokens))
                        .collect(),
                };
                for (ri, (_, context)) in embeds.iter().enumerate() {
                    let run = &mut runs[ri];
                    run.slot.context = *context;
                    if run.valid < run.tokens.len() {
                        // The padded rows' context is padding; the slot keeps the last two real tokens.
                        run.slot.context = [run.tokens[run.valid - 2], run.tokens[run.valid - 1]];
                    }
                }
                let t_embed = t.elapsed();
                let at = format!("{P}.layers.{PLE_LAYER}.ple");
                // The device tail is the default (accepted 2026-12-17: not bit-exact with the host tail, ~0.02% of
                // values one BF16 step apart); QWEN4_PLE_HOST=1 runs the host tail.
                let device_selected = std::env::var_os("QWEN4_PLE_HOST").is_none();
                let device_check = std::env::var_os("QWEN4_PLE_DEVICE_CHECK").is_some();
                if device_selected && !device_check {
                    let key_w = p.wide(&format!("{at}.key_proj"))?;
                    let value_w = p.square(&format!("{at}.value_proj"))?;
                    if pf::ple_runs_together() {
                        // Every run's chunks in one upload, one round of launches and one
                        // read-back; the same values as the per-run calls below.
                        // A save's conv ends at its count's last token: the nine rows before it.
                        let mids: Vec<Vec<usize>> = runs
                            .iter()
                            .map(|r| r.saves.iter().map(|(count, _)| *count).collect())
                            .collect();
                        let mut ple_runs: Vec<pf::PleRun> = Vec::with_capacity(runs.len());
                        let mut rest: &mut [pf::StreamRows] = &mut all_rows;
                        for (ri, (embeddings, _)) in embeds.iter().enumerate() {
                            let run = &runs[ri];
                            let (run_rows, tail) = rest.split_at_mut(run.tokens.len() / 128);
                            rest = tail;
                            ple_runs.push(pf::PleRun {
                                embeddings,
                                valid: run.valid,
                                mids: &mids[ri],
                                rows: run_rows,
                                history_init: &run.slot.conv,
                            });
                        }
                        let results = pf::ple_device_runs(
                            device,
                            &self.ple.device,
                            key_w,
                            value_w,
                            &mut ple_runs,
                            &mut workspace.ple,
                        )
                        .await?;
                        for (ri, (conv, mid_convs)) in results.into_iter().enumerate() {
                            let run = &mut runs[ri];
                            run.slot.conv = conv;
                            for ((count, saved), conv) in run.saves.iter_mut().zip(mid_convs) {
                                saved.context = [run.tokens[*count - 2], run.tokens[*count - 1]];
                                saved.conv = conv;
                            }
                        }
                    } else {
                        let mut rows_at = 0;
                        for (ri, (embeddings, _)) in embeds.iter().enumerate() {
                            let run = &mut runs[ri];
                            let n = run.tokens.len() / 128;
                            let run_rows = &mut all_rows[rows_at..rows_at + n];
                            // A save's conv ends at its count's last token: the nine rows before it.
                            let mids: Vec<usize> =
                                run.saves.iter().map(|(count, _)| *count).collect();
                            let (conv, mid_convs) = pf::ple_device(
                                device,
                                &self.ple.device,
                                key_w,
                                value_w,
                                embeddings,
                                run.valid,
                                &mids,
                                run_rows,
                                &run.slot.conv,
                                &workspace.ple,
                            )
                            .await?;
                            run.slot.conv = conv;
                            for ((count, saved), conv) in run.saves.iter_mut().zip(mid_convs) {
                                saved.context = [run.tokens[*count - 2], run.tokens[*count - 1]];
                                saved.conv = conv;
                            }
                            rows_at += n;
                        }
                    }
                    profile::note(
                        "prefill.ple.batch",
                        format!(
                            "device tail {:.1} ms ({} chunks)",
                            t.elapsed().as_secs_f64() * 1e3,
                            chunks
                        ),
                    );
                    profile::record("prefill.ple", t);
                } else {
                    // The host tail and the device check hold one run.
                    let run = &mut runs[0];
                    let embeddings = &embeds[0].0;
                    let valid = run.valid;
                    let mut device_rows = if device_check {
                        let mut cloned = Vec::with_capacity(all_rows.len());
                        for row in &mut all_rows {
                            let buffer = std::mem::replace(
                                row,
                                HbmTensor::alloc(device).map_err(io::Error::other)?,
                            )
                            .into_buffer();
                            let copy: pf::StreamRows = qwen4_arena::tensor(&buffer)?;
                            *row = qwen4_arena::tensor(&buffer)?;
                            cloned.push(copy);
                        }
                        Some(cloned)
                    } else {
                        None
                    };
                    let rows_in: Vec<pf::StreamRows> = std::mem::take(&mut all_rows);
                    let got = pf::ple_batch(
                        device,
                        p.wide(&format!("{at}.key_proj"))?,
                        p.square(&format!("{at}.value_proj"))?,
                        embeddings,
                        rows_in,
                        &workspace.ple,
                    )
                    .await?;
                    let t_io = t.elapsed();
                    let (mut hs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
                    for (h, k, v) in got {
                        hs.extend(h);
                        ks.extend(k);
                        vs.extend(v);
                    }
                    let conv_before = run.slot.conv.clone();
                    let out = self.ple_tails(run.slot, &ks, &vs, &hs);
                    let t_tail = t.elapsed();
                    if std::env::var_os("QWEN4_PLE_BATCH_CHECK").is_some() {
                        // Chunk by chunk from the same history, as the per-chunk path runs it.
                        let conv_batch = std::mem::replace(&mut run.slot.conv, conv_before.clone());
                        let mut serial = Vec::with_capacity(out.len());
                        for c in 0..embeddings.len() {
                            let (hr, kr, vr) = (
                                &hs[c * 128 * WIDE..(c + 1) * 128 * WIDE],
                                &ks[c * 128 * WIDE..(c + 1) * 128 * WIDE],
                                &vs[c * 128 * HIDDEN..(c + 1) * 128 * HIDDEN],
                            );
                            serial.extend(self.ple_tails(run.slot, kr, vr, hr));
                        }
                        let differ = out
                            .iter()
                            .zip(&serial)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        eprintln!(
                            "qwen4 ple batch check: {differ} of {} differ, conv equal {}",
                            out.len(),
                            run.slot.conv == conv_batch
                        );
                        run.slot.conv = conv_batch;
                    }
                    if device_check {
                        let mut device_rows = device_rows.take().expect("device rows");
                        let (device_conv, _) = pf::ple_device(
                            device,
                            &self.ple.device,
                            p.wide(&format!("{at}.key_proj"))?,
                            p.square(&format!("{at}.value_proj"))?,
                            embeddings,
                            valid,
                            &[],
                            &mut device_rows,
                            &conv_before,
                            &workspace.ple,
                        )
                        .await?;
                        let mut device_out = Vec::with_capacity(out.len());
                        for row in &mut device_rows {
                            let row = std::mem::replace(
                                row,
                                HbmTensor::alloc(device).map_err(io::Error::other)?,
                            );
                            device_out.extend(pf::fetch(device, row).await?);
                        }
                        let mut differ = 0usize;
                        let mut max_abs = 0.0f32;
                        for (host, device) in out.iter().zip(&device_out) {
                            differ += usize::from(host.to_bits() != device.to_bits());
                            max_abs = max_abs.max((host.to_f32() - device.to_f32()).abs());
                        }
                        let conv_differ = run
                            .slot
                            .conv
                            .iter()
                            .flatten()
                            .zip(device_conv.iter().flatten())
                            .filter(|(host, device)| host.to_bits() != device.to_bits())
                            .count();
                        eprintln!(
                            "qwen4 ple device check: {differ} of {} differ, max abs {max_abs}, conv differ {conv_differ}",
                            out.len()
                        );
                        if device_selected {
                            run.slot.conv = device_conv;
                            all_rows = device_rows;
                        }
                    }
                    if !device_selected {
                        let chunks_out: Vec<Vec<bf16>> =
                            out.chunks(128 * WIDE).map(|c| c.to_vec()).collect();
                        all_rows = pf::upload_rows(device, chunks_out, &workspace.rows).await?;
                    }
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                    profile::note(
                        "prefill.ple.batch",
                        format!(
                            "embed {:.1} transfers+proj {:.1} tail {:.1} upload {:.1} ms ({} chunks)",
                            ms(t_embed),
                            ms(t_io - t_embed),
                            ms(t_tail - t_io),
                            ms(t.elapsed() - t_tail),
                            embeddings.len()
                        ),
                    );
                    profile::record("prefill.ple", t);
                }
            } else if layer == PLE_LAYER {
                // The per-chunk path holds one run.
                let run = &mut runs[0];
                for (c, rows) in all_rows.iter_mut().enumerate() {
                    let tokens = &run.tokens[c * 128..(c + 1) * 128];
                    // SAFETY: the read-only alias retains the resident stream row's mapping.
                    let rows_in: pf::StreamRows = unsafe { rows.view().alias() };
                    let t = Instant::now();
                    let all = pf::fetch(device, rows_in).await?;
                    let t_fetch = t.elapsed();
                    let [mut older, mut old] = run.slot.context;
                    let mut contexts = Vec::with_capacity(tokens.len());
                    for &token in tokens {
                        contexts.push((older, old));
                        older = old;
                        old = token;
                    }
                    run.slot.context = [older, old];

                    let nrows = tokens.len();
                    let threads = 16;
                    let per = nrows.div_ceil(threads).max(1);
                    let parts: Vec<Vec<bf16>> = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..nrows)
                            .step_by(per)
                            .map(|first| {
                                let end = (first + per).min(nrows);
                                let local_contexts = &contexts[first..end];
                                let local_tokens = &tokens[first..end];
                                scope.spawn(move || {
                                    local_contexts
                                        .iter()
                                        .zip(local_tokens)
                                        .flat_map(|((older, old), token)| {
                                            to_bf16(&self.ngram_row(*older, *old, *token))
                                        })
                                        .collect::<Vec<_>>()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("ngram thread"))
                            .collect()
                    });
                    let mut embeddings = Vec::with_capacity(128 * HIDDEN);
                    for part in parts {
                        embeddings.extend(part);
                    }
                    let t_embed = t.elapsed();
                    let at = format!("{P}.layers.{PLE_LAYER}.ple");
                    let (keys, values) = pf::ple_rows(
                        device,
                        p.wide(&format!("{at}.key_proj"))?,
                        p.square(&format!("{at}.value_proj"))?,
                        embeddings.clone(),
                        &workspace.ple,
                    )
                    .await?;
                    if std::env::var_os("QWEN4_PLE_CHECK").is_some() {
                        let (kn, vn) = (format!("{at}.key_proj"), format!("{at}.value_proj"));
                        for row in [0usize, 1, 64, 127] {
                            let e = embeddings[row * HIDDEN..(row + 1) * HIDDEN].to_vec();
                            let one = self
                                .projections
                                .project_many(device, &[&kn, &vn], e)
                                .await?;
                            let cmp = |a: &[bf16], b: &[bf16]| {
                                let (mut n, mut worst, mut scale) = (0usize, 0f32, 0f32);
                                for (x, y) in a.iter().zip(b) {
                                    let (x, y) = (x.to_f32(), y.to_f32());
                                    n += usize::from(x != y);
                                    worst = worst.max((x - y).abs());
                                    scale = scale.max(y.abs());
                                }
                                format!(
                                    "{n} of {} differ, worst {worst:.3e} (max {scale:.3e})",
                                    b.len()
                                )
                            };
                            eprintln!(
                                "qwen4 ple check row {row}: key {}; value {}",
                                cmp(&keys[row * WIDE..(row + 1) * WIDE], &one[0]),
                                cmp(&values[row * HIDDEN..(row + 1) * HIDDEN], &one[1])
                            );
                        }
                    }
                    let t_proj = t.elapsed();
                    let conv_before = run.slot.conv.clone();
                    let out = self.ple_tails(run.slot, &keys, &values, &all);
                    if std::env::var_os("QWEN4_PLE_CHECK").is_some() {
                        let conv_after = std::mem::replace(&mut run.slot.conv, conv_before);
                        let mut serial = Vec::with_capacity(all.len());
                        for row in 0..tokens.len() {
                            let mut hr = from_bf16(&all[row * WIDE..(row + 1) * WIDE]);
                            let injected = self.ple_tail(
                                run.slot,
                                &keys[row * WIDE..(row + 1) * WIDE],
                                &values[row * HIDDEN..(row + 1) * HIDDEN],
                                &hr,
                            );
                            for (v, q) in hr.iter_mut().zip(injected) {
                                *v = r(*v + q);
                            }
                            serial.extend(to_bf16(&hr));
                        }
                        let differ = out
                            .iter()
                            .zip(&serial)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        eprintln!(
                            "qwen4 ple tails check chunk {c}: {differ} of {} differ, conv equal {}",
                            out.len(),
                            run.slot.conv == conv_after
                        );
                    }
                    let t_tail = t.elapsed();
                    *rows = pf::upload_rows(device, vec![out], &workspace.rows[c..c + 1])
                        .await?
                        .remove(0);
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                    profile::note(
                        "prefill.ple.parts",
                        format!(
                            "fetch {:.1} embed {:.1} proj {:.1} tail {:.1} upload {:.1} ms",
                            ms(t_fetch),
                            ms(t_embed - t_fetch),
                            ms(t_proj - t_embed),
                            ms(t_tail - t_proj),
                            ms(t.elapsed() - t_tail)
                        ),
                    );
                    profile::note(
                        "prefill.ple",
                        format!("{:.1} ms", t.elapsed().as_secs_f64() * 1e3),
                    );
                    profile::record("prefill.ple", t);
                }
            }
            // The PLE branch above took `workspace.ple` mutably; the rest of the layer reads the
            // batch scratch through this binding, which the one before the batch left for the
            // embeddings' upload.
            let scratch = &workspace.batch;
            let at = format!("{P}.layers.{layer}");
            let t = Instant::now();
            let mixer = format!("{at}.attn_hyper_connection");
            let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
            let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
            let offsets = self.prefill_offsets(device, &mixer, offset).await?;
            // GDN chunks queue behind each other and are awaited once after the last (QWEN4_GDN_WAIT_CHUNK=1:
            // one wait a chunk).
            let mut defer: Option<Vec<qwen4_arena::Pending>> =
                std::env::var_os("QWEN4_GDN_WAIT_CHUNK")
                    .is_none()
                    .then(Vec::new);
            let qsa_pipelines = is_attention(layer)
                // On by default (2026-12-19: long forced set 42/42 equal with and without it);
                // QWEN4_QSA_PIPELINE=0 turns it off.
                && std::env::var_os("QWEN4_QSA_PIPELINE").as_deref()
                    != Some(std::ffi::OsStr::new("0"))
                && std::env::vars_os().any(|(key, _)| {
                    key.to_string_lossy().starts_with("QWEN4_")
                        && key.to_string_lossy().ends_with("_CHECK")
                })
                == false
                && [
                    "QWEN4_ANGLES_PER_LAYER",
                    "QWEN4_UNION_AWAIT_EACH",
                    "QWEN4_ATTN_SPLIT",
                ]
                .iter()
                .all(|name| std::env::var_os(name).is_none());
            let mut qsa_pipeline_state = pf::AttnPipeline::default();
            // Stretches of chunks that select blocks: whole groups' selections run ahead of their attention.
            let ahead = if qsa_pipelines
                && pf::qsa_ahead()
                && ["QWEN4_QSA_EAGER_DECODE", "QWEN4_ATTN_PER_ROW", "QWEN4_ATTN_WAIT_CHUNK"]
                    .iter()
                    .all(|name| std::env::var_os(name).is_none())
            {
                let a = format!("{at}.self_attn");
                let host = &self.attentions[&layer];
                let parts = pf::AttnParts {
                    offset,
                    mixer: (down, up, inject),
                    inputs: (
                        self.wide_weight(layer, &format!("{a}.q_proj"))?,
                        p.narrow(&format!("{a}.k_proj"))?,
                        p.narrow(&format!("{a}.v_proj"))?,
                    ),
                    index: &host.index_weight,
                    index_norms: &host.index,
                    q_norm: &host.q_rows,
                    k_norm: &host.k_rows,
                    rotary: &self.rotary,
                    out: p.from_half(&format!("{a}.o_proj"))?,
                };
                pf::attn_fronts4_on(&parts).then_some(parts)
            } else {
                None
            };
            let in_ahead = |m: &RunChunk| {
                ahead.is_some()
                    && m.start >= qwen4_attn::POSITIONS
                    && m.start + 128 <= pf::AHEAD_POSITIONS
            };
            let qsa_pipeline = qsa_pipelines
                && runs.len() == 1
                && runs[0].slot.position >= qwen4_attn::POSITIONS;
            // The same for an attention layer's chunks (QWEN4_ATTN_WAIT_CHUNK=1: waits within each chunk).
            let mut attn_defer: Option<Vec<qwen4_arena::Pending>> =
                (!qsa_pipeline && std::env::var_os("QWEN4_ATTN_WAIT_CHUNK").is_none())
                    .then(Vec::new);
            let mut next = 0;
            while next < chunks {
                let c = next;
                let chunk = batch_chunks[c];
                if let (Some(parts), true) = (ahead, in_ahead(&chunk)) {
                    let end = c + batch_chunks[c..].iter().take_while(|&m| in_ahead(m)).count();
                    next = end;
                    // The windows of an earlier stretch's last chunk are free once it has run.
                    for work in qsa_pipeline_state.take_tail() {
                        work.await?;
                    }
                    let places = (batch_chunks[c..end].iter().enumerate())
                        .map(|(i, chunk)| {
                            let run = &runs[chunk.run];
                            pf::AheadChunk {
                                slot: run.at,
                                state: &run.slot.index[layer / 4],
                                start: chunk.start,
                                place: if multi { c + i } else { (chunk.start / 128) % pf::BATCH_CHUNKS },
                            }
                        })
                        .collect();
                    let mut ahead = pf::AttnAhead::new(
                        parts,
                        (pool, layer / 4),
                        &offsets,
                        &workspace.attn,
                        &self.scratch.qsa_ahead,
                        places,
                    );
                    ahead.start(device, &all_rows[c..end]).await?;
                    for i in 0..end - c {
                        ahead.take(&mut qsa_pipeline_state)?;
                        let (current, later) = all_rows[c..end].split_at_mut(i + 1);
                        let (slot, state) = (ahead.chunks[i].slot, ahead.chunks[i].state);
                        let (start, place) = (ahead.chunks[i].start, ahead.chunks[i].place);
                        let qsa = &self.scratch.qsa_ahead[pf::AttnAhead::at(i)];
                        let parts = ahead.parts;
                        let mut step = pf::AheadStep { ahead: &mut ahead, c: i, later: &*later };
                        pf::attn_half(
                            device,
                            &parts,
                            pool,
                            slot,
                            layer / 4,
                            start,
                            place,
                            state,
                            qsa,
                            &offsets,
                            &mut current[i],
                            Some(&workspace.attn),
                            None,
                            Some((None, qsa, &mut qsa_pipeline_state)),
                            Some(pf::AttnAhead::at(i)),
                            Some(&mut step),
                        )
                        .await?;
                        profile::record("prefill.attn", t);
                    }
                    continue;
                }
                next += 1;
                // One control buffer per chunk of a multi-run batch: the page offsets in it are one
                // slot's, and two runs at the same start must not overwrite each other's.
                let place = if multi { c } else { (chunk.start / 128) % pf::BATCH_CHUNKS };
                if is_attention(layer) {
                    let run = &mut runs[chunk.run];
                    let a = format!("{at}.self_attn");
                    let host = &self.attentions[&layer];
                    let parts = pf::AttnParts {
                        offset,
                        mixer: (down, up, inject),
                        inputs: (
                            self.wide_weight(layer, &format!("{a}.q_proj"))?,
                            p.narrow(&format!("{a}.k_proj"))?,
                            p.narrow(&format!("{a}.v_proj"))?,
                        ),
                        index: &host.index_weight,
                        index_norms: &host.index,
                        q_norm: &host.q_rows,
                        k_norm: &host.k_rows,
                        rotary: &self.rotary,
                        out: p.from_half(&format!("{a}.o_proj"))?,
                    };
                    let (qsa, qsa_next) = if qsa_pipeline {
                        if c % 2 == 0 {
                            (&self.scratch.qsa, &self.scratch.qsa_next)
                        } else {
                            (&self.scratch.qsa_next, &self.scratch.qsa)
                        }
                    } else {
                        (&self.scratch.qsa, &self.scratch.qsa)
                    };
                    // Whole groups of four chunks take their stateless fronts in one launch, ahead of the
                    // group's first.
                    let in_four = c / 4 * 4 + 4 <= chunks
                        && !batch_chunks[c / 4 * 4..c / 4 * 4 + 4].iter().any(in_ahead)
                        && attn_defer.is_some()
                        && pf::attn_fronts4_on(&parts);
                    if let (true, 0, Some(queue)) = (in_four, c % 4, attn_defer.as_mut()) {
                        let inputs = &all_rows[c..c + 4];
                        queue.push(pf::attn_fronts4(device, &parts, &offsets, inputs, &workspace.attn, 0)?);
                    }
                    let (current, later) = all_rows.split_at_mut(c + 1);
                    let rows = &mut current[c];
                    let next_rows = later.first_mut();
                    pf::attn_half(
                        device,
                        &parts,
                        pool,
                        run.at,
                        layer / 4,
                        chunk.start,
                        place,
                        &run.slot.index[layer / 4],
                        qsa,
                        &offsets,
                        rows,
                        Some(&workspace.attn),
                        attn_defer.as_mut(),
                        qsa_pipeline.then_some((
                            next_rows,
                            qsa_next,
                            &mut qsa_pipeline_state,
                        )),
                        in_four.then_some(c % 4),
                        None,
                    )
                    .await?;
                    profile::record("prefill.attn", t);
                } else {
                    let l = format!("{at}.linear_attn");
                    let host = &self.deltas[&layer];
                    let parts = pf::GdnParts {
                        offset,
                        mixer: (down, up, inject),
                        inputs: (
                            self.wide_weight(layer, &format!("{l}.in_proj_qkv"))?,
                            p.half(&format!("{l}.in_proj_z"))?,
                            p.experts_leaf(&format!("{l}.in_proj_ab"))?,
                        ),
                        conv: &host.weights,
                        tiled: &host.tiled,
                        out: p.from_half(&format!("{l}.out_proj"))?,
                        wide16: None,
                    };
                    // Whole groups of four chunks take their fronts in one launch, ahead of the group's
                    // first. The fronts are stateless, so a group may hold padded chunks or chunks of
                    // more than one run; QWEN4_GDN_TAIL_BLOCKS=0 keeps the per-token tail, whose front
                    // outputs use another layout, excluding both.
                    let in_four = if tail_blocks {
                        c / 4 * 4 + 4 <= chunks && defer.is_some() && pf::gdn_fronts4_on(&parts)
                    } else {
                        c / 4 * 4 + 4 <= chunks
                            && batch_chunks[c / 4 * 4..c / 4 * 4 + 4]
                                .iter()
                                .all(|m| m.tail == 0 && m.run == chunk.run)
                            && defer.is_some()
                            && pf::gdn_fronts4_on(&parts)
                    };
                    if let (true, 0, Some(queue)) = (in_four, c % 4, defer.as_mut()) {
                        let inputs = &all_rows[c..c + 4];
                        queue.push(pf::gdn_fronts4(device, &parts, &offsets, inputs, &workspace.gdn4)?);
                    }
                    let run = &mut runs[chunk.run];
                    let seq = &mut run.slot.deltas[layer - layer / 4];
                    // The chunk after this one, if it is the run's and nothing reads the conv ring in between: a
                    // save at this chunk copies it.
                    let next = (pf::gdn_chain_on()
                        && tail_blocks
                        && in_four
                        && chunk.tail == 0
                        && (c + 1) / 4 * 4 + 4 <= chunks
                        && batch_chunks[c + 1].run == chunk.run
                        && !run.saves.iter().any(|(count, _)| c - run_first[chunk.run] + 1 == *count / 128))
                    .then(|| &workspace.gdn4[(c + 1) % 4]);
                    if tail_blocks {
                        // The padded chunk's gate inputs are capped and its recurrence runs the full
                        // chunk's fast path; a full chunk's tail is None.
                        pf::gdn_half(
                            device,
                            &parts,
                            seq,
                            &offsets,
                            &mut all_rows[c],
                            if in_four { &workspace.gdn4[c % 4] } else { &workspace.gdn },
                            defer.as_mut(),
                            in_four,
                            if chunk.tail != 0 {
                                Some((chunk.tail, &workspace.gdn_caps[c]))
                            } else {
                                None
                            },
                            next,
                        )
                        .await?;
                    } else if chunk.tail != 0 {
                        // The padded chunk's recurrence stops at its `last` real rows; its front and
                        // back still cover all 128, the padding's outputs never read.
                        let last = chunk.tail;
                        match defer.as_mut() {
                            Some(queue) => pf::gdn_half_tail(
                                device,
                                &parts,
                                seq,
                                last,
                                &offsets,
                                &mut all_rows[c],
                                &workspace.gdn,
                                queue,
                            )?,
                            None => {
                                let mut work = Vec::new();
                                pf::gdn_half_tail(
                                    device,
                                    &parts,
                                    seq,
                                    last,
                                    &offsets,
                                    &mut all_rows[c],
                                    &workspace.gdn,
                                    &mut work,
                                )?;
                                qwen4_arena::finish(device, work, &[]).await?;
                            }
                        }
                    } else {
                        pf::gdn_half(
                            device,
                            &parts,
                            seq,
                            &offsets,
                            &mut all_rows[c],
                            if in_four { &workspace.gdn4[c % 4] } else { &workspace.gdn },
                            defer.as_mut(),
                            in_four,
                            None,
                            None,
                        )
                        .await?;
                    }
                    // The group's four backs together, after its last recurrence.
                    if let (true, 3, Some(queue)) = (in_four && pf::gdn_backs4_on(), c % 4, defer.as_mut()) {
                        queue.push(pf::gdn_backs4(device, &parts, &mut all_rows[c - 3..=c], &workspace.gdn4)?);
                    }
                    // The copy of this layer's state for each save whose count ends at this chunk:
                    // the chunk's launches ran in submission order, so this copy sees exactly the
                    // state between this chunk and the next. `gdn_half` and `gdn_half_tail`
                    // advanced `seq.seen` by now, which `submit_copy_from` copies over.
                    for (count, saved) in run.saves.iter_mut() {
                        if c - run_first[chunk.run] + 1 == *count / 128 {
                            let target = &mut saved.deltas[layer - layer / 4];
                            match defer.as_mut() {
                                Some(queue) => queue.push(target.submit_copy_from(device, seq)?),
                                None => {
                                    let pending = target.submit_copy_from(device, seq)?;
                                    qwen4_arena::finish(device, vec![pending], &[]).await?;
                                }
                            }
                        }
                    }
                    profile::record("prefill.gdn", t);
                }
            }
            // Awaited by the MoE half once its fronts are queued behind them.
            let mut mixer_work = std::mem::take(&mut carry);
            mixer_work.extend(defer.take().unwrap_or_default());
            mixer_work.extend(attn_defer.take().unwrap_or_default());
            mixer_work.extend(qsa_pipeline_state.take_tail());
            let t = Instant::now();
            let mixer = format!("{at}.mlp_hyper_connection");
            let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
            let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
            let offsets = self.prefill_offsets(device, &mixer, offset).await?;
            let (router_weight, (sg, su, sd), bank) = p.moe_parts(layer)?;
            let gate16 = self.prefill_gate16(device, layer).await?;
            let parts = pf::MoeParts2 {
                offset,
                mixer: (down, up, inject),
                router: router_weight,
                gate16: &gate16,
                shared: (sg, su, sd),
                bank,
                tables: self.projections.scale_tables(layer),
                wide: self.projections.wide_tables(layer),
            };
            let check = std::env::var_os("QWEN4_BATCH_MOE_CHECK").is_some();
            let mut before = Vec::new();
            if check {
                for w in std::mem::take(&mut mixer_work) {
                    w.await?;
                }
                for r in all_rows.iter_mut() {
                    let taken =
                        std::mem::replace(r, HbmTensor::alloc(device).map_err(io::Error::other)?);
                    let host = pf::fetch(device, taken).await?;
                    *r = pf::upload::<m![PfLines, Hidden]>(device, host.clone()).await?;
                    before.push(host);
                }
            }
            pf::moe_half_batch(
                device,
                &parts,
                &offsets,
                &mut all_rows,
                &scratch,
                mixer_work,
                carry_moe.then_some(&mut carry),
            )
            .await?;
            if check {
                for (c, host) in before.into_iter().enumerate() {
                    let taken = std::mem::replace(
                        &mut all_rows[c],
                        HbmTensor::alloc(device).map_err(io::Error::other)?,
                    );
                    let got = pf::fetch(device, taken).await?;
                    all_rows[c] = pf::upload::<m![PfLines, Hidden]>(device, got.clone()).await?;
                    let mut reference = pf::upload::<m![PfLines, Hidden]>(device, host).await?;
                    pf::moe_half_rows2(device, &parts, &offsets, &mut reference, &workspace.moe)
                        .await?;
                    let want = pf::fetch(device, reference).await?;
                    let (mut n, mut worst, mut rows_hit) =
                        (0usize, 0f32, std::collections::BTreeSet::new());
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        let (a, b) = (a.to_f32(), b.to_f32());
                        if a.to_bits() != b.to_bits() {
                            n += 1;
                            worst = worst.max((a - b).abs() / b.abs().max(1e-2));
                            rows_hit.insert(i / (STREAMS * HIDDEN));
                        }
                    }
                    eprintln!(
                        "qwen4 batch moe check layer {layer} chunk {c}: {n} of {} differ in {} rows, worst rel {worst:.4}",
                        want.len(),
                        rows_hit.len()
                    );
                }
            }
            profile::record("prefill.moe", t);
        }
        for w in carry {
            w.await?;
        }
        *BATCH_ENDED.lock().unwrap() = Some(Instant::now());
        Ok(all_rows)
    }

    /// Prefills a batch of `tokens` through every layer, returning the next token when `keep`.
    /// `QWEN4_SPLIT_LAYER=<at>` runs layers `0..at` and `at..LAYERS` as two calls, reading the residual
    /// streams back to the host between them. `tokens` is whole chunks of 128; only the last chunk's
    /// rows past `valid` are 0 padding, and the second-chip and split-layer paths take full chunks only.
    #[allow(clippy::too_many_arguments)]
    async fn prefill_batch(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        tokens: &[i64],
        valid: usize,
        keep: bool,
        saves: Vec<(usize, super::qwen4_kvcommit::SavedState)>,
    ) -> io::Result<(Option<i32>, Vec<(usize, super::qwen4_kvcommit::SavedState)>)> {
        use super::qwen4_prefill as pf;
        let t0 = Instant::now();
        if valid % 4 != 0
            || valid > tokens.len()
            || valid <= tokens.len().saturating_sub(128)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batch's valid count is a multiple of 4, past all but its last chunk, up to its end",
            ));
        }
        if let Some(second) = &self.second {
            if valid < tokens.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the second chip takes full chunks only",
                ));
            }
            let rows = {
                let run = Run {
                    at: slot_index,
                    slot: &mut *slot,
                    tokens: tokens.to_vec(),
                    valid,
                    saves: Vec::new(),
                };
                self.prefill_layers(device, pool, &mut [run], None, 0..second.split)
                    .await?
            };
            let t = Instant::now();
            let streams = StreamImage::fetch(device, rows).await?;
            profile::record("prefill.split_fetch", t);
            let job = Upper::Batch {
                at: slot_index,
                position: slot.position,
                tokens: tokens.to_vec(),
                streams,
                keep,
            };
            slot.position += tokens.len();
            pf::note_rows(t0, tokens.len());
            // The second chip's batch holds no save: the taken ones go back unused.
            return Ok((second.run(job, keep).await?.first().copied(), saves));
        }
        let split_at = split_layer();
        if split_at.is_some() && valid < tokens.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the split-layer path takes full chunks only",
            ));
        }
        let (mut all_rows, saved) = match split_at {
            Some(at) => {
                let first = {
                    let run = Run {
                        at: slot_index,
                        slot: &mut *slot,
                        tokens: tokens.to_vec(),
                        valid,
                        saves: Vec::new(),
                    };
                    self.prefill_layers(device, pool, &mut [run], None, 0..at)
                        .await?
                };
                let t = Instant::now();
                let host = StreamImage::fetch(device, first).await?;
                profile::record("prefill.split_fetch", t);
                let run = Run {
                    at: slot_index,
                    slot: &mut *slot,
                    tokens: tokens.to_vec(),
                    valid,
                    saves: Vec::new(),
                };
                self.prefill_layers(device, pool, &mut [run], Some(host), at..LAYERS)
                    .await
                    .map(|rows| (rows, saves))?
            }
            None => {
                let mut runs = [Run {
                    at: slot_index,
                    slot: &mut *slot,
                    tokens: tokens.to_vec(),
                    valid,
                    saves,
                }];
                let result = self
                    .prefill_layers(device, pool, &mut runs, None, 0..LAYERS)
                    .await;
                let saved = std::mem::take(&mut runs[0].saves);
                match result {
                    Ok(rows) => (rows, saved),
                    Err(error) => {
                        // A state taken but not stored always goes back.
                        for (_, state) in saved {
                            pool.give_save(state);
                        }
                        return Err(error);
                    }
                }
            }
        };
        slot.position += valid;
        pf::note_rows(t0, valid);
        let next = if keep {
            self.last_row_token(device, all_rows.pop().expect("a chunk"), (valid - 1) % 128)
                .await?
        } else {
            None
        };
        Ok((next, saved))
    }

    /// Gives a sequence its slot as the request loop does: the clock, `found`, the least recently
    /// used slot when `cached == 0`, `clear` when `cached == 0`, and the position check. `hold`
    /// refuses a slot: one taken in this group or keyed to a sequence of this call that has not
    /// run yet, so a group never gives two sequences one slot.
    async fn assign_slot(
        &self,
        device: &mut Device,
        slots: &mut Slots,
        key: u32,
        cached: usize,
        hold: impl Fn(usize, &Slot) -> bool,
    ) -> io::Result<usize> {
        slots.clock += 1;
        let clock = slots.clock;
        let found = slots
            .slots
            .iter()
            .position(|slot| slot.key == Some(key))
            .filter(|&at| !hold(at, &slots.slots[at]));
        let at = match (found, cached) {
            (Some(at), _) => at,
            (None, 0) => (0..SLOTS)
                .filter(|&at| !hold(at, &slots.slots[at]))
                .min_by_key(|&at| (slots.slots[at].key.is_some(), slots.slots[at].used))
                // Every slot held by another sequence of the call: take the least recently used,
                // as the loop alone would.
                .or_else(|| {
                    (0..SLOTS)
                        .min_by_key(|&at| (slots.slots[at].key.is_some(), slots.slots[at].used))
                })
                .expect("slots"),
            (None, _) => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "a continued sequence has no slot",
                ));
            }
        };
        let Slots { slots: all, pool, .. } = slots;
        let slot = &mut all[at];
        slot.key = Some(key);
        slot.used = clock;
        if cached == 0 {
            self.clear(device, pool, at, slot).await?;
        }
        if slot.position + slot.behind != cached {
            return Err(io::Error::other(format!(
                "sequence holds {} tokens, the request {}",
                slot.position + slot.behind, cached
            )));
        }
        Ok(at)
    }

    /// Prefills every run's chunks through every layer, advancing each run's `slot.position` past
    /// its valid rows, and returns each run's next token where its `keep` entry is true: the token
    /// the head selects for the run's last chunk at row `(valid - 1) % 128`.
    async fn prefill_runs(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        runs: &mut [Run<'_>],
        keep: &[bool],
    ) -> io::Result<Vec<Option<i32>>> {
        if keep.len() != runs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "one keep entry per run",
            ));
        }
        let mut all_rows = self.prefill_layers(device, pool, runs, None, 0..LAYERS).await?;
        let mut next = Vec::with_capacity(runs.len());
        let mut at = 0;
        for (run, &keep) in runs.iter_mut().zip(keep) {
            let n = run.tokens.len() / 128;
            run.slot.position += run.valid;
            let last = all_rows.remove(at + n - 1);
            next.push(if keep {
                self.last_row_token(device, last, (run.valid - 1) % 128)
                    .await?
            } else {
                None
            });
            at += n - 1;
        }
        Ok(next)
    }

    /// A mixer's offsets repeated for 128 rows, made once.
    async fn prefill_offsets(
        &self,
        device: &mut Device,
        mixer: &str,
        offset: &Row<Wide>,
    ) -> io::Result<std::sync::Arc<super::qwen4_prefill::Rows<Wide>>> {
        if let Some(t) = self.prefill_cache.lock().unwrap().offsets.get(mixer) {
            return Ok(t.clone());
        }
        let t = std::sync::Arc::new(super::qwen4_prefill::row_offsets(device, offset).await?);
        self.prefill_cache
            .lock()
            .unwrap()
            .offsets
            .insert(mixer.to_string(), t.clone());
        Ok(t)
    }

    /// Layer `layer`'s shared gate as `GateRows16`, made once.
    async fn prefill_gate16(
        &self,
        device: &mut Device,
        layer: usize,
    ) -> io::Result<std::sync::Arc<super::qwen4_prefill::GateRows16>> {
        if let Some(t) = self.prefill_cache.lock().unwrap().gate16.get(&layer) {
            return Ok(t.clone());
        }
        let t = std::sync::Arc::new(
            super::qwen4_prefill::gate_rows16(device, &self.gate_rows[layer]).await?,
        );
        self.prefill_cache
            .lock()
            .unwrap()
            .gate16
            .insert(layer, t.clone());
        Ok(t)
    }

    /// `QWEN4_PREFILL_CHECK` for a GDN layer's mixer half (innergate): records the streams
    /// before and after each of a sequence's first 128 tokens, then runs them as one chunk from a
    /// fresh recurrence and compares.
    async fn gdn_rows_check(
        &self,
        device: &mut Device,
        pool: &KvPool,
        slot_index: usize,
        slot: &Slot,
        layer: usize,
        before: Vec<bf16>,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let position = slot.position;
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        qwen4_arena::finish(device, std::mem::take(work), &[]).await?;
        let h: qwen4_tail::Streamed = qwen4_arena::tensor(self.scratch.hc.h())?;
        let after: Vec<bf16> = h
            .to_host::<m![HcStreams, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let full = {
            let mut all = super::qwen4_prefill::RECORD.lock().unwrap();
            let r = all.entry(1000 + layer).or_default();
            if position == 0 {
                r.clear();
            }
            r.push((before, after));
            if r.len() == 128 {
                Some(std::mem::take(r))
            } else {
                None
            }
        };
        let Some(rows) = full else { return Ok(()) };
        let at = format!("{P}.layers.{layer}");
        let (_, offset, down, up, inject) =
            self.hyper.parts(&format!("{at}.attn_hyper_connection"))?;
        let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
        let p = &self.projections;
        let want: Vec<bf16> = rows.iter().flat_map(|r| r.1.clone()).collect();
        if is_attention(layer) {
            let a = format!("{at}.self_attn");
            let host = &self.attentions[&layer];
            let parts = super::qwen4_prefill::AttnParts {
                offset,
                mixer: (down, up, inject),
                inputs: (
                    self.wide_weight(layer, &format!("{a}.q_proj"))?,
                    p.narrow(&format!("{a}.k_proj"))?,
                    p.narrow(&format!("{a}.v_proj"))?,
                ),
                index: &host.index_weight,
                index_norms: &host.index,
                q_norm: &host.q_rows,
                k_norm: &host.k_rows,
                rotary: &self.rotary,
                out: p.from_half(&format!("{a}.o_proj"))?,
            };
            let t = Instant::now();
            let got = super::qwen4_prefill::attn_half_rows(
                device,
                &parts,
                pool,
                slot_index,
                layer / 4,
                0,
                &self.scratch.qsa,
                rows.iter().flat_map(|r| r.0.clone()).collect(),
            )
            .await?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            eprint!("(attn half) ");
            super::qwen4_prefill::report(layer, ms, &rows, &got, &want);
            return Ok(());
        }
        let l = format!("{at}.linear_attn");
        let host = &self.deltas[&layer];
        let parts = super::qwen4_prefill::GdnParts {
            offset,
            mixer: (down, up, inject),
            inputs: (
                self.wide_weight(layer, &format!("{l}.in_proj_qkv"))?,
                p.half(&format!("{l}.in_proj_z"))?,
                p.experts_leaf(&format!("{l}.in_proj_ab"))?,
            ),
            conv: &host.weights,
            tiled: &host.tiled,
            out: p.from_half(&format!("{l}.out_proj"))?,
            wide16: None,
        };
        let mut seq = qwen4_gdn::GdnSequence::new(device).await?;
        let t = Instant::now();
        let got = super::qwen4_prefill::gdn_half_rows(
            device,
            &parts,
            &mut seq,
            rows.iter().flat_map(|r| r.0.clone()).collect(),
        )
        .await?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        eprint!("(gdn half) ");
        super::qwen4_prefill::report(layer, ms, &rows, &got, &want);
        Ok(())
    }

    /// Submits the branch row in `scratch.y` into the residual streams, weighted by the gates.
    fn inject(&self, device: &mut Device, work: &mut Vec<qwen4_arena::Pending>) -> io::Result<()> {
        let s = &self.scratch;
        let mut h: qwen4_tail::Streamed = qwen4_arena::tensor(s.hc.h())?;
        let y: Row<Hidden> = qwen4_arena::tensor(&s.y)?;
        let gates: HbmTensor<bf16, m![1], m![Gates]> = qwen4_arena::tensor(&s.hc.gates)?;
        work.push(qwen4_arena::pending(
            launch(qwen4_tail::inject, (&mut *device, &mut h, &y, &gates)).submit(),
        ));
        Ok(())
    }

    /// One row of a sequence: its token through the model; the next token if `keep`.
    async fn step(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        token: i64,
        keep: bool,
    ) -> io::Result<Option<i32>> {
        let start = Instant::now();
        let result = self
            .step_inner(device, pool, slot_index, slot, token, keep)
            .await;
        profile::record("token", start);
        let tokens = TOKENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if tokens % 64 == 0 {
            profile::report(64);
        }
        result
    }

    async fn step_inner(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        token: i64,
        keep: bool,
    ) -> io::Result<Option<i32>> {
        if let Some(second) = &self.second {
            let work = self
                .step_layers(device, pool, slot_index, slot, token, None, 0..second.split)
                .await?;
            let mut read = qwen4_arena::finish(device, work, &[self.scratch.hc.h()]).await?;
            let job = Upper::Step {
                at: slot_index,
                position: slot.position,
                token,
                stream: read.remove(0),
                keep,
            };
            slot.position += 1;
            return Ok(second.run(job, keep).await?.first().copied());
        }
        let work = match split_layer() {
            Some(at) => {
                let work = self
                    .step_layers(device, pool, slot_index, slot, token, None, 0..at)
                    .await?;
                let mut read = qwen4_arena::finish(device, work, &[self.scratch.hc.h()]).await?;
                self.step_layers(
                    device,
                    pool,
                    slot_index,
                    slot,
                    token,
                    Some(read.remove(0)),
                    at..LAYERS,
                )
                .await?
            }
            None => {
                self.step_layers(device, pool, slot_index, slot, token, None, 0..LAYERS)
                    .await?
            }
        };
        let s = &self.scratch;
        slot.position += 1;
        let next = if keep {
            self.head_tail(device, &s.hc, work).await?
        } else {
            qwen4_arena::finish(device, work, &[]).await?;
            None
        };
        Ok(next)
    }

    /// Layers `layers` of [`Self::step_inner`] on one token: from the embedding streams, or from
    /// `stream` (the residual streams the layers before left) uploaded to the scratch. Returns the
    /// work still pending; the streams stay in `self.scratch.hc`. Leaves `slot.position` to the caller.
    #[allow(clippy::too_many_arguments)]
    async fn step_layers(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        slot_index: usize,
        slot: &mut Slot,
        token: i64,
        stream: Option<Vec<bf16>>,
        layers: std::ops::Range<usize>,
    ) -> io::Result<Vec<qwen4_arena::Pending>> {
        self.conv_home(device, slot_index, slot).await?;
        if token < 0 || token as usize >= VOCABULARY || slot.position >= self.positions {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "token or position out of range",
            ));
        }
        if layers.is_empty() || layers.end > LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a layer range is non-empty and within the model's layers",
            ));
        }
        pool.reserve(slot_index, slot.position + 1)?;
        let s = &self.scratch;
        let place = &s.places[0];
        match stream {
            Some(stream) => {
                if stream.len() != WIDE {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "the residual stream is one row wide",
                    ));
                }
                HyperConnections::upload(device, stream, &s.hc).await?;
            }
            None => {
                let embedding = bf16_row(&self.embed, token as usize, HIDDEN);
                let h: Vec<f32> = (0..STREAMS)
                    .flat_map(|_| embedding.iter().copied())
                    .collect();
                HyperConnections::upload(device, to_bf16(&h), &s.hc).await?;
            }
        }
        self.write_position(device, pool, slot_index, slot.position, place)
            .await?;
        // QWEN4_CHAIN_ATTN / QWEN4_HOST_ATTN: the host normalizes and rotates (and gates).
        let device_attn = std::env::var_os("QWEN4_CHAIN_ATTN").is_none()
            && std::env::var_os("QWEN4_HOST_ATTN").is_none();
        // The residual streams stay on the chip; the host waits only where it computes.
        let mut work: Vec<qwen4_arena::Pending> = Vec::new();
        let rows_of = |buffer: &HbmBuffer| -> io::Result<HbmTensor<bf16, m![1], m![Half]>> {
            qwen4_arena::tensor(buffer)
        };
        for layer in layers.clone() {
            if layer == PLE_LAYER {
                let t = Instant::now();
                let read =
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[s.hc.h()]).await?;
                let mut h = from_bf16(&read[0]);
                let injected = self.ple(device, slot, token, &h).await?;
                for (v, p) in h.iter_mut().zip(injected) {
                    *v = r(*v + p);
                }
                HyperConnections::upload(device, to_bf16(&h), &s.hc).await?;
                profile::record("layer.ple", t);
            }
            let at = format!("{P}.layers.{layer}");
            let t = Instant::now();
            let mixer = format!("{at}.attn_hyper_connection");
            let x: Row<Hidden> = qwen4_arena::tensor(&s.hc.x)?;
            if fused() {
                let gdn_check = std::env::var("QWEN4_PREFILL_CHECK")
                    .ok()
                    .is_some_and(|v| v.split(',').any(|l| l.parse::<usize>().ok() == Some(layer)));
                let mut before: Option<Vec<bf16>> = None;
                if gdn_check {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let h: qwen4_tail::Streamed = qwen4_arena::tensor(s.hc.h())?;
                    before = Some(
                        h.to_host::<m![HcStreams, Hidden]>(&mut device.pdma)
                            .await
                            .map_err(|e| io::Error::other(e.to_string()))?
                            .into_vec(),
                    );
                }
                self.mixer_half(
                    device, pool, slot_index, slot, layer, &mixer, place, &s.hc, &mut work,
                )
                .await?;
                profile::record("layer.mixer_submit", t);
                if let Some(before) = before {
                    self.gdn_rows_check(device, pool, slot_index, slot, layer, before, &mut work)
                        .await?;
                }
            } else {
                self.hyper
                    .submit_resident(device, &mixer, &s.hc, &mut work)?;
                if std::env::var_os("QWEN4_MIX_CHECK").is_some() {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let name = &mixer;
                    let (count, worst, first) = self.hyper.mix_check(device, name, &s.hc).await?;
                    eprintln!(
                        "qwen4 mix check {name}: {count} of 2048 differ, worst {worst:e}, first {first:?}"
                    );
                    if std::env::var_os("QWEN4_NORM_CHECK").is_some() {
                        let (norm, inject) =
                            self.hyper.norm_inject_check(device, name, &s.hc).await?;
                        eprintln!(
                            "qwen4 norm check {name}: {norm} of 8192 differ; inject {inject:?}"
                        );
                    }
                    if std::env::var_os("QWEN4_HCROWS_CHECK").is_some() {
                        let [x, g] = self.hyper.rows_check(device, name, &s.hc).await?;
                        eprintln!("qwen4 hc rows check {name}: x {x:?} gates {g:?}");
                    }
                    let (ours, fom) = self.hyper.gates_check(device, name, &s.hc).await?;
                    eprintln!(
                        "qwen4 gates check {name}: {} ours {ours:?} fom {fom:?}",
                        if ours == fom { "equal" } else { "DIFFER" }
                    );
                }
                let output = match is_attention(layer) {
                    true => {
                        for (name, buffer) in [("q_proj", &s.q), ("k_proj", &s.k), ("v_proj", &s.v)]
                        {
                            self.projections.submit_into(
                                device,
                                &format!("{at}.self_attn.{name}"),
                                &x,
                                buffer,
                                &mut work,
                            )?;
                        }
                        self.index_row(device, pool, slot_index, slot, layer, place, &s.hc, &mut work)
                            .await?;
                        if device_attn {
                            self.attention_device(
                                device, pool, slot_index, slot, layer, true, place, &mut work,
                            )
                            .await?;
                            profile::record("layer.attention", t);
                            format!("{at}.self_attn.o_proj")
                        } else {
                            let rows = qwen4_arena::finish(
                                device,
                                std::mem::take(&mut work),
                                &[&s.q, &s.k, &s.v],
                            )
                            .await?;
                            profile::record("layer.attn_sync", t);
                            let t = Instant::now();
                            let (q, k, v) = (
                                from_bf16(&rows[0]),
                                from_bf16(&rows[1]),
                                from_bf16(&rows[2]),
                            );
                            if std::env::var_os("QWEN4_HOST_ATTN").is_some() {
                                let o = self
                                    .attention(device, pool, slot_index, slot, layer, &q, &k, &v, place)
                                    .await?;
                                let mut core = rows_of(&s.core)?;
                                (HostTensor::<bf16, m![Half]>::from_vec(to_bf16(&o))
                                    .to_hbm::<m![1], m![Half]>(&mut device.pdma))
                                .output(&mut core)
                                .await
                                .map_err(io::Error::other)?;
                            } else {
                                self.attention_submit(
                                    device, pool, slot_index, slot, layer, &q, &k, &v, place, &mut work,
                                )
                                .await?;
                            }
                            profile::record("layer.attention", t);
                            format!("{at}.self_attn.o_proj")
                        }
                    }
                    false => {
                        for (name, buffer) in [
                            ("in_proj_qkv", &s.qkv),
                            ("in_proj_z", &s.z),
                            ("in_proj_ab", &s.ab),
                        ] {
                            self.projections.submit_into(
                                device,
                                &format!("{at}.linear_attn.{name}"),
                                &x,
                                buffer,
                                &mut work,
                            )?;
                        }
                        let host = &self.deltas[&layer];
                        slot.deltas[layer - layer / 4].submit_token(
                            device,
                            &host.weights,
                            &s.qkv,
                            &s.ab,
                            &s.o,
                            &mut work,
                        )?;
                        let mut core = rows_of(&s.core)?;
                        // QWEN4_HOST_NORM: the gated norm on the host, as Transformers rounds it exactly; the
                        // chip's FP32 scale is a little low and flips ~1e-5 of values by one BF16 ulp.
                        if std::env::var_os("QWEN4_HOST_NORM").is_some() {
                            let read = qwen4_arena::finish(
                                device,
                                std::mem::take(&mut work),
                                &[&s.z, &s.o],
                            )
                            .await?;
                            let values =
                                self.gated_core(layer, &from_bf16(&read[0]), &from_bf16(&read[1]));
                            (HostTensor::<bf16, m![Half]>::from_vec(to_bf16(&values))
                                .to_hbm::<m![1], m![Half]>(&mut device.pdma))
                            .output(&mut core)
                            .await
                            .map_err(io::Error::other)?;
                        } else {
                            let o: qwen4_tail::HeadRows = qwen4_arena::tensor(&s.o)?;
                            let z = rows_of(&s.z)?;
                            work.push(qwen4_arena::pending(
                                launch(
                                    qwen4_tail::gated_norm,
                                    (
                                        &mut *device,
                                        &self.tail_norm,
                                        &host.tiled,
                                        &o,
                                        &z,
                                        &mut core,
                                    ),
                                )
                                .submit(),
                            ));
                        }
                        format!("{at}.linear_attn.out_proj")
                    }
                };
                let core = rows_of(&s.core)?;
                self.projections
                    .submit_half(device, &output, &core, &s.y, &mut work)?;
                self.inject(device, &mut work)?;
            }
            let t = Instant::now();
            let router = format!("{at}.mlp.gate");
            let prefill_check = std::env::var("QWEN4_PREFILL_CHECK")
                .ok()
                .is_some_and(|v| v.split(',').any(|l| l.parse::<usize>().ok() == Some(layer)));
            let mut before: Option<Vec<bf16>> = None;
            if prefill_check {
                qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                let h: qwen4_tail::Streamed = qwen4_arena::tensor(s.hc.h())?;
                before = Some(
                    h.to_host::<m![HcStreams, Hidden]>(&mut device.pdma)
                        .await
                        .map_err(|e| io::Error::other(e.to_string()))?
                        .into_vec(),
                );
            }
            if fused() {
                // One launch for the MLP half (QWEN4_UNFUSED: nine).
                let mixer = format!("{at}.mlp_hyper_connection");
                let (norm, offset, down, up, inject) = self.hyper.parts(&mixer)?;
                let inject = inject.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
                })?;
                let (router_weight, (sg, su, sd), bank) = self.projections.moe_parts(layer)?;
                let mut h: qwen4_tail::Streamed = qwen4_arena::tensor(s.hc.h())?;
                if std::env::var_os("QWEN4_EXACT_MOE").is_none()
                    && qwen4_project::batched()
                    && std::env::var_os("QWEN4_MOE_SERIAL").is_none()
                {
                    self.moe_half_overlap(device, layer, &mut h, &mut work)?;
                } else {
                    work.push(qwen4_arena::pending(
                        if std::env::var_os("QWEN4_EXACT_MOE").is_some() {
                            launch(
                                qwen4_fused::moe_half_exact,
                                (
                                    &mut *device,
                                    norm,
                                    offset,
                                    down,
                                    up,
                                    inject,
                                    router_weight,
                                    &self.router,
                                    &self.gate_rows[layer],
                                    sg,
                                    su,
                                    sd,
                                    bank,
                                    &mut h,
                                ),
                            )
                            .submit()
                        } else if qwen4_project::batched() {
                            launch(
                                qwen4_fused::moe_half_batched,
                                (
                                    &mut *device,
                                    norm,
                                    offset,
                                    down,
                                    up,
                                    inject,
                                    router_weight,
                                    &self.router,
                                    &self.gate_rows[layer],
                                    sg,
                                    su,
                                    sd,
                                    bank,
                                    &mut h,
                                ),
                            )
                            .submit()
                        } else {
                            launch(
                                qwen4_fused::moe_half,
                                (
                                    &mut *device,
                                    norm,
                                    offset,
                                    down,
                                    up,
                                    inject,
                                    router_weight,
                                    &self.router,
                                    &self.gate_rows[layer],
                                    sg,
                                    su,
                                    sd,
                                    bank,
                                    &mut h,
                                ),
                            )
                            .submit()
                        },
                    ));
                }
                profile::record("layer.moe_submit", t);
                if let Some(before) = before {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let h: qwen4_tail::Streamed = qwen4_arena::tensor(s.hc.h())?;
                    let after: Vec<bf16> = h
                        .to_host::<m![HcStreams, Hidden]>(&mut device.pdma)
                        .await
                        .map_err(|e| io::Error::other(e.to_string()))?
                        .into_vec();
                    let full = {
                        let mut all = super::qwen4_prefill::RECORD.lock().unwrap();
                        let r = all.entry(layer).or_default();
                        r.push((before, after));
                        if r.len() == 128 {
                            Some(std::mem::take(r))
                        } else {
                            None
                        }
                    };
                    if let Some(rows) = full {
                        let gate_row: Vec<f32> = self.gate_rows[layer]
                            .to_host::<m![Hidden]>(&mut device.pdma)
                            .await
                            .map_err(|e| io::Error::other(e.to_string()))?
                            .into_vec()
                            .iter()
                            .map(|v| v.to_f32())
                            .collect();
                        let _ = gate_row;
                        let gate16 =
                            super::qwen4_prefill::gate_rows16(device, &self.gate_rows[layer])
                                .await?;
                        let parts = super::qwen4_prefill::MoeParts2 {
                            offset,
                            mixer: (down, up, inject),
                            router: router_weight,
                            gate16: &gate16,
                            shared: (sg, su, sd),
                            bank,
                            tables: self.projections.scale_tables(layer),
                            wide: self.projections.wide_tables(layer),
                        };
                        let t = Instant::now();
                        let got = super::qwen4_prefill::moe_half_rows2_host(
                            device,
                            &parts,
                            rows.iter().flat_map(|r| r.0.clone()).collect(),
                        )
                        .await?;
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        let want: Vec<bf16> = rows.iter().flat_map(|r| r.1.clone()).collect();
                        super::qwen4_prefill::report(layer, ms, &rows, &got, &want);
                    }
                }
                continue;
            }
            self.hyper.submit_resident(
                device,
                &format!("{at}.mlp_hyper_connection"),
                &s.hc,
                &mut work,
            )?;
            if std::env::var_os("QWEN4_MIX_CHECK").is_some() {
                qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                let name = &format!("{at}.mlp_hyper_connection");
                let (count, worst, first) = self.hyper.mix_check(device, name, &s.hc).await?;
                eprintln!(
                    "qwen4 mix check {name}: {count} of 2048 differ, worst {worst:e}, first {first:?}"
                );
                if std::env::var_os("QWEN4_NORM_CHECK").is_some() {
                    let (norm, inject) = self.hyper.norm_inject_check(device, name, &s.hc).await?;
                    eprintln!("qwen4 norm check {name}: {norm} of 8192 differ; inject {inject:?}");
                }
                let (ours, fom) = self.hyper.gates_check(device, name, &s.hc).await?;
                eprintln!(
                    "qwen4 gates check {name}: {} ours {ours:?} fom {fom:?}",
                    if ours == fom { "equal" } else { "DIFFER" }
                );
            }
            self.projections
                .submit_into(device, &router, &x, &s.logits, &mut work)?;
            if std::env::var_os("QWEN4_HOST_ROUTE").is_none()
                && std::env::var_os("QWEN4_MOE_UNFUSED").is_none()
            {
                // The chip routes: top-8, weights and the shared gate, then the experts it picked.
                let logits: qwen4_route::Logits = qwen4_arena::tensor(&s.logits)?;
                let mut picked: qwen4_route::Picked = qwen4_arena::tensor(&s.picked)?;
                let mut weights: qwen4_route::PickWeights = qwen4_arena::tensor(&s.pick_weights)?;
                let mut gate: qwen4_route::SharedGate = qwen4_arena::tensor(&s.shared_gate)?;
                work.push(qwen4_arena::pending(
                    launch(
                        qwen4_route::route,
                        (
                            &mut *device,
                            &self.router,
                            &logits,
                            &self.gate_rows[layer],
                            &x,
                            &mut picked,
                            &mut weights,
                            &mut gate,
                        ),
                    )
                    .submit(),
                ));
                if std::env::var_os("QWEN4_LOAD_PROBE").is_some() {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    self.projections
                        .load_probe(device, layer, &s.picked)
                        .await?;
                }
                if let (0, Some(((wc, ws), (hc, hs), (oc, os)))) = (layer, &self.gemv8_probe) {
                    // BF16 and FP8 GEMVs of layer 0's GDN projections on this MLP row (z's output
                    // feeds out_proj): relative L2 error and worst gap a pair.
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
                    let at = format!("{P}.layers.0.linear_attn");
                    let p = &self.projections;
                    let compare = |name: &str, a: &[bf16], b: &[bf16]| {
                        let (mut d2, mut n2, mut worst) = (0.0f64, 0.0f64, 0.0f32);
                        for (x, y) in a.iter().zip(b) {
                            let (x, y) = (x.to_f32(), y.to_f32());
                            d2 += ((x - y) as f64).powi(2);
                            n2 += (x as f64).powi(2);
                            worst = worst.max((x - y).abs());
                        }
                        eprintln!(
                            "qwen4 gemv8 check {name}: relative error {:.4e}, worst {worst}",
                            (d2 / n2).sqrt()
                        );
                    };
                    let w = p.wide(&format!("{at}.in_proj_qkv"))?;
                    let a = launch(qwen4_gemv::gemv_wide, (&mut *device, w, &x))
                        .await
                        .map_err(other)?;
                    let b = launch(qwen4_gemv8::wide8, (&mut *device, wc, ws, &x))
                        .await
                        .map_err(other)?;
                    let (a, b) = (
                        qwen4_project::download(device, a).await?,
                        qwen4_project::download(device, b).await?,
                    );
                    compare("qkv", &a, &b);
                    let w = p.half(&format!("{at}.in_proj_z"))?;
                    let z = launch(qwen4_gemv::gemv_to_half, (&mut *device, w, &x))
                        .await
                        .map_err(other)?;
                    let b = launch(qwen4_gemv8::half8, (&mut *device, hc, hs, &x))
                        .await
                        .map_err(other)?;
                    let w = p.from_half(&format!("{at}.out_proj"))?;
                    let c = launch(qwen4_gemv::gemv_from_half, (&mut *device, w, &z))
                        .await
                        .map_err(other)?;
                    let d = launch(qwen4_gemv8::from_half8, (&mut *device, oc, os, &z))
                        .await
                        .map_err(other)?;
                    let (z, b) = (
                        qwen4_project::download(device, z).await?,
                        qwen4_project::download(device, b).await?,
                    );
                    compare("z", &z, &b);
                    let (c, d) = (
                        qwen4_project::download(device, c).await?,
                        qwen4_project::download(device, d).await?,
                    );
                    compare("out", &c, &d);
                }
                if std::env::var_os("QWEN4_OP_PROBE").is_some() && layer == 0 {
                    // Device cost of N dependent tiny passes / small DMAs (read in the trace).
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
                    let mut out: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
                    for _ in 0..3 {
                        launch(super::qwen4_hc::probe_vec10, (&mut *device, &x, &mut out))
                            .await
                            .map_err(other)?;
                        launch(super::qwen4_hc::probe_vec40, (&mut *device, &x, &mut out))
                            .await
                            .map_err(other)?;
                        launch(super::qwen4_hc::probe_dma10, (&mut *device, &x, &mut out))
                            .await
                            .map_err(other)?;
                        launch(super::qwen4_hc::probe_dma40, (&mut *device, &x, &mut out))
                            .await
                            .map_err(other)?;
                    }
                }
                if std::env::var_os("QWEN4_ROUTER_CHECK").is_some() {
                    // fom's `dense` and `qwen4_gemv::router` on this row: differing logits, and
                    // whether the top 8 (the picked experts) agree as a set.
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
                    let (w, _, _) = self.projections.moe_parts(layer)?;
                    let a = launch(qwen4_project::dense, (&mut *device, w, &x))
                        .await
                        .map_err(other)?;
                    let b = launch(qwen4_gemv::router, (&mut *device, w, &x))
                        .await
                        .map_err(other)?;
                    let a = from_bf16(&qwen4_project::download(device, a).await?);
                    // `route` on these logits against `route_dm` (router and routing in one).
                    use qwen4_route::{Picks, Single};
                    let logits: qwen4_route::Logits = unsafe { b.reshape() };
                    let mut runs = Vec::new();
                    for dm in [false, true] {
                        let mut p: qwen4_route::Picked = HbmTensor::alloc(device).map_err(other)?;
                        let mut wt: qwen4_route::PickWeights =
                            HbmTensor::alloc(device).map_err(other)?;
                        let mut g: qwen4_route::SharedGate =
                            HbmTensor::alloc(device).map_err(other)?;
                        let gw = &self.gate_rows[layer];
                        if dm {
                            launch(
                                qwen4_route::route_dm,
                                (
                                    &mut *device,
                                    &self.router,
                                    w,
                                    gw,
                                    &x,
                                    &mut p,
                                    &mut wt,
                                    &mut g,
                                ),
                            )
                            .await
                            .map_err(other)?;
                        } else {
                            launch(
                                qwen4_route::route,
                                (
                                    &mut *device,
                                    &self.router,
                                    &logits,
                                    gw,
                                    &x,
                                    &mut p,
                                    &mut wt,
                                    &mut g,
                                ),
                            )
                            .await
                            .map_err(other)?;
                        }
                        let p = p
                            .to_host::<m![Single, Picks, 1 # 2]>(&mut device.pdma)
                            .await
                            .map_err(other)?
                            .into_vec();
                        let wt = wt
                            .to_host::<m![Picks, 1 # 8]>(&mut device.pdma)
                            .await
                            .map_err(other)?
                            .into_vec();
                        let g = g
                            .to_host::<m![1 # 4]>(&mut device.pdma)
                            .await
                            .map_err(other)?
                            .into_vec();
                        runs.push((
                            p,
                            wt.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                            g.iter().map(|v| v.to_bits()).collect::<Vec<u16>>(),
                        ));
                    }
                    eprintln!(
                        "qwen4 route_dm check layer {layer}: picks {} weights {} gate {}",
                        if runs[0].0 == runs[1].0 {
                            "same"
                        } else {
                            "DIFFER"
                        },
                        if runs[0].1 == runs[1].1 {
                            "same"
                        } else {
                            "DIFFER"
                        },
                        if runs[0].2 == runs[1].2 {
                            "same"
                        } else {
                            "DIFFER"
                        },
                    );
                    let b = launch(qwen4_gemv::router, (&mut *device, w, &x))
                        .await
                        .map_err(other)?;
                    let b = from_bf16(&qwen4_project::download(device, b).await?);
                    let top = |v: &[f32]| {
                        let mut i: Vec<usize> = (0..v.len()).collect();
                        i.sort_by(|&p, &q| v[q].total_cmp(&v[p]).then(p.cmp(&q)));
                        let mut t = i[..8].to_vec();
                        t.sort();
                        t
                    };
                    let differ = a.iter().zip(&b).filter(|(p, q)| p != q).count();
                    let worst = a
                        .iter()
                        .zip(&b)
                        .map(|(p, q)| (p - q).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!(
                        "qwen4 router check layer {layer}: {differ} of 256 differ, worst {worst}, top8 {}",
                        if top(&a) == top(&b) { "same" } else { "DIFFER" }
                    );
                }
                if std::env::var_os("QWEN4_SHARED_CHECK").is_some() {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let (count, ulps, first) =
                        self.projections.shared_compare(device, layer, &x).await?;
                    eprintln!(
                        "qwen4 shared check layer {layer}: {count} of 2048 differ, max {ulps} ulp, first {first:?}"
                    );
                }
                if std::env::var_os("QWEN4_ROWS8_CHECK").is_some() {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let [(count, first), (terms, tfirst)] = self
                        .projections
                        .rows8_check(device, layer, &x, &s.picked, &s.pick_weights)
                        .await?;
                    eprintln!(
                        "qwen4 rows8 check layer {layer}: {count} of 8192 differ, first {first:?}; terms {terms} of 16384 differ, first {tfirst:?}"
                    );
                }
                if std::env::var_os("QWEN4_BANK_CHECK").is_some() {
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let (count, first) = self
                        .projections
                        .bank_check(device, layer, &x, &s.picked)
                        .await?;
                    eprintln!(
                        "qwen4 bank check layer {layer}: {count} of 1024 differ, first {first:?}"
                    );
                    self.projections
                        .shared_submit(device, layer, &x, &s.shared, &mut work)?;
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let [first, out] = self
                        .projections
                        .bank_compare(
                            device,
                            layer,
                            &x,
                            (&s.picked, &s.pick_weights),
                            (&s.shared, &s.shared_gate),
                        )
                        .await?;
                    eprintln!("qwen4 bank compare layer {layer}: partial {first:?} out {out:?}");
                }
                if std::env::var_os("QWEN4_ROUTE_CHECK").is_some() {
                    let read = qwen4_arena::finish(
                        device,
                        std::mem::take(&mut work),
                        &[
                            &s.hc.x,
                            &s.logits,
                            &s.picked,
                            &s.pick_weights,
                            &s.shared_gate,
                        ],
                    )
                    .await?;
                    let (experts, weights) =
                        self.route(layer, &from_bf16(&read[0]), &from_bf16(&read[1]));
                    let word = |row: &[bf16], i: usize| {
                        (row[2 * i].to_bits() as u32) | ((row[2 * i + 1].to_bits() as u32) << 16)
                    };
                    let picks: Vec<usize> =
                        (0..8).map(|k| word(&read[2], 2 * k) as usize).collect();
                    let chip: Vec<f32> = (0..8)
                        .map(|k| f32::from_bits(word(&read[3], 8 * k)))
                        .collect();
                    let mut sorted = picks.clone();
                    sorted.sort();
                    let host: Vec<f32> = picks
                        .iter()
                        .map(|e| {
                            experts
                                .iter()
                                .position(|x| x == e)
                                .map_or(f32::NAN, |i| weights[i])
                        })
                        .collect();
                    let worst = chip
                        .iter()
                        .zip(&host)
                        .map(|(a, b)| ((a - b) / b).abs())
                        .fold(0f32, f32::max);
                    let gate = read[4][0].to_f32();
                    if sorted != experts || worst > 1e-2 || gate != weights[8] {
                        eprintln!(
                            "qwen4 route check layer {layer}: chip {picks:?} {chip:?} gate {gate}; host {experts:?} {:?}",
                            weights
                        );
                    } else {
                        eprintln!(
                            "qwen4 route check layer {layer}: ok, worst relative weight {worst:e}"
                        );
                    }
                }
                self.projections
                    .shared_submit(device, layer, &x, &s.shared, &mut work)?;
                let partial = s.rows.alias(..HIDDEN * 2).map_err(other)?;
                self.projections.moe_bank_submit(
                    device,
                    layer,
                    &x,
                    (&s.picked, &s.pick_weights),
                    (&s.shared, &s.shared_gate),
                    &partial,
                    &s.y,
                    &mut work,
                )?;
                self.inject(device, &mut work)?;
                profile::record("layer.moe_submit", t);
                continue;
            }
            // The shared expert runs while the host routes: submitted after the router, awaited later.
            let mut ahead = Vec::with_capacity(1);
            let fused = std::env::var_os("QWEN4_MOE_UNFUSED").is_none();
            if fused {
                self.projections
                    .shared_submit(device, layer, &x, &s.shared, &mut ahead)?;
            }
            let rows =
                qwen4_arena::finish(device, std::mem::take(&mut work), &[&s.hc.x, &s.logits])
                    .await?;
            work.extend(ahead);
            profile::record("layer.router_sync", t);
            let t = Instant::now();
            let (x_host, logits) = (from_bf16(&rows[0]), from_bf16(&rows[1]));
            let (experts, weights) = self.route(layer, &x_host, &logits);
            let mut on_chip: qwen4_tail::RowWeights = qwen4_arena::tensor(&s.weights)?;
            let mut padded = to_bf16(&weights);
            padded.resize(16, bf16::from_bits(0));
            (HostTensor::<bf16, m![Rows16]>::from_vec(padded)
                .to_hbm::<m![1], m![Rows16]>(&mut device.pdma))
            .output(&mut on_chip)
            .await
            .map_err(io::Error::other)?;
            if !fused {
                self.projections
                    .experts_submit(device, layer, &experts, &x, &s.rows, &mut work)?;
                let rows: qwen4_tail::ExpertRows = qwen4_arena::tensor(&s.rows)?;
                let mut y: Row<Hidden> = qwen4_arena::tensor(&s.y)?;
                work.push(qwen4_arena::pending(
                    launch(qwen4_tail::combine, (&mut *device, &rows, &on_chip, &mut y)).submit(),
                ));
            } else {
                let partial = s.rows.alias(..HIDDEN * 2).map_err(other)?;
                self.projections.moe_submit(
                    device, layer, &experts, &x, &on_chip, &s.shared, &partial, &s.y, &mut work,
                )?;
            }
            self.inject(device, &mut work)?;
            profile::record("layer.moe_submit", t);
        }
        Ok(work)
    }

    /// `QWEN4_ROWS_CHECK` on a GDN layer: the batched front (`gdn_front_rows8`) against the
    /// one-user front (`qwen4_fused::gdn_front8`) on the same rows, compared bit for bit. It only
    /// reads the rows; `rows` and every user's state are left untouched.
    async fn gdn_front_check(
        &self,
        device: &mut Device,
        layer: usize,
        mixer: &str,
        n: usize,
        rows_b: &HbmBuffer,
        rows: &mut super::qwen4_prefill::StreamRows,
        offsets: &super::qwen4_prefill::Rows<Wide>,
        parts: &super::qwen4_prefill::GdnParts<'_>,
        scratch: &super::qwen4_prefill::GdnScratch,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        // The earlier layers' work is done first: the check reads `rows`, so nothing may write it.
        qwen4_arena::finish(device, std::mem::take(work), &[]).await?;
        // The one-user front, one user at a time, launched exactly as `mixer_half` launches it.
        let (norm, offset, down, up, inject) = self.hyper.parts(mixer)?;
        let inject = inject.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
        })?;
        let d8 = self.dense8.get(&layer).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("QWEN4_ROWS_CHECK needs layer {layer}'s qkv in block FP8"),
            )
        })?;
        let l = format!("{P}.layers.{layer}.linear_attn");
        let (wz, wab) = (
            self.projections.half(&format!("{l}.in_proj_z"))?,
            self.projections.experts_leaf(&format!("{l}.in_proj_ab"))?,
        );
        let c8 = d8.decode_codes();
        let mut one: Vec<Vec<bf16>> = Vec::with_capacity(4 * n);
        for u in 0..n {
            let hc = self
                .scratch
                .hc
                .with_streams(rows_b.alias(u * WIDE * 2..(u + 1) * WIDE * 2).map_err(other)?)?;
            let h: qwen4_tail::Streamed = qwen4_arena::tensor(hc.h())?;
            let mut x: Row<Hidden> = qwen4_arena::tensor(&hc.x)?;
            let mut gates: Row<Gates> = qwen4_arena::tensor(&hc.gates)?;
            let mut qkv: Row<Wide> = qwen4_arena::tensor(&self.scratch.qkv)?;
            let mut z: Row<Half> = qwen4_arena::tensor(&self.scratch.z)?;
            let mut ab: Row<qwen4_project::Experts> = qwen4_arena::tensor(&self.scratch.ab)?;
            work.push(qwen4_arena::pending(
                launch(
                    qwen4_fused::gdn_front8,
                    (
                        &mut *device,
                        (norm, offset),
                        (down, up, inject),
                        ((&c8, &d8.decode_scales), wz, wab),
                        &h,
                        (&mut x, &mut gates),
                        (&mut qkv, &mut z, &mut ab),
                    ),
                )
                .submit(),
            ));
            // The four rows of this user, as BF16.
            one.extend(qwen4_arena::finish(
                device,
                std::mem::take(work),
                &[&hc.gates, &self.scratch.qkv, &self.scratch.z, &self.scratch.ab],
            )
            .await?);
        }
        // The batched front alone, on `rows`, into the prefill scratch.
        let (gates_b, qkv_b, z_b, ab_b) = super::qwen4_prefill::gdn_front_rows8_check(
            device,
            parts,
            offsets,
            rows,
            scratch,
            work,
        )?;
        let batched = qwen4_arena::finish(
            device,
            std::mem::take(work),
            &[&gates_b, &qkv_b, &z_b, &ab_b],
        )
        .await?;
        // Bit for bit, one user's row against the batched row `u`.
        let sizes = [Gates::SIZE, Wide::SIZE, Half::SIZE, qwen4_project::Experts::SIZE];
        for (i, name) in ["gates", "qkv", "z", "ab"].into_iter().enumerate() {
            let size = sizes[i];
            let (mut differ, mut total, mut largest, mut sq_diff, mut sq_a) =
                (0usize, 0usize, 0f32, 0f64, 0f64);
            for u in 0..n {
                let a = &one[u * 4 + i];
                let b = &batched[i][u * size..(u + 1) * size];
                // A gates row holds 4 values and padding.
                let live = if name == "gates" { 4 } else { size };
                for (x, y) in a.iter().zip(b).take(live) {
                    total += 1;
                    if x.to_bits() != y.to_bits() {
                        differ += 1;
                    }
                    let (av, bv) = (x.to_f32(), y.to_f32());
                    largest = largest.max((av - bv).abs());
                    sq_diff += f64::from((av - bv) * (av - bv));
                    sq_a += f64::from(av * av);
                }
            }
            let rms = if sq_a > 0.0 { (sq_diff / sq_a).sqrt() } else { f64::NAN };
            eprintln!(
                "qwen4 rows check layer {layer} {name}: {differ} of {total} values differ, \
largest difference {largest:e}, relative rms {rms:e}"
            );
        }
        Ok(())
    }

    /// One token through the model for up to 16 users at once (innergate, `QWEN4_STEP_BATCH`):
    /// the layers run with the users inside, so a heavy kernel takes every user's row in one
    /// launch. Each user is its `(slot index, slot, token)`; the result is every user's next
    /// token, in order. User `u` runs on row `u` of the streams and on `places[u]`.
    /// `QWEN4_SPLIT_LAYER=<at>` runs layers `0..at` and `at..LAYERS` as two calls, reading the
    /// residual streams back to the host between them.
    async fn step_batch(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        users: &mut [(usize, &mut Slot, i64)],
        turn: Option<&mut super::qwen4_share::Turn<'_>>,
    ) -> io::Result<Vec<i32>> {
        let t0 = Instant::now();
        if let Some(second) = &self.second {
            let work = self
                .step_batch_layers(device, pool, users, None, 0..second.split, None)
                .await?;
            let streams = {
                let guard = self.batch_streams.lock().await;
                let mut read =
                    qwen4_arena::finish(device, work, &[guard.as_ref().unwrap()]).await?;
                read.remove(0)
            };
            let job = Upper::Users {
                users: (users.iter()).map(|(at, slot, token)| (*at, slot.position, *token)).collect(),
                streams,
            };
            for (_, slot, _) in users.iter_mut() {
                slot.position += 1;
            }
            let next = second.run(job, true).await?;
            note_step(users.len(), t0);
            return Ok(next);
        }
        let work = match split_layer() {
            Some(at) => {
                let work = self
                    .step_batch_layers(device, pool, users, None, 0..at, None)
                    .await?;
                let streams = {
                    let guard = self.batch_streams.lock().await;
                    let rows_b: &HbmBuffer = guard.as_ref().unwrap();
                    let mut read = qwen4_arena::finish(device, work, &[rows_b]).await?;
                    read.remove(0)
                };
                self.step_batch_layers(device, pool, users, Some(streams), at..LAYERS, None)
                    .await?
            }
            None => {
                self.step_batch_layers(device, pool, users, None, 0..LAYERS, turn)
                    .await?
            }
        };
        for (_, slot, _) in users.iter_mut() {
            slot.position += 1;
        }
        let next = self.users_head(device, users.len(), work).await?;
        note_step(users.len(), t0);
        Ok(next)
    }

    /// The final mixer, the LM head and the greedy token of the first `users` rows of the batched
    /// step's streams, once `work` ended.
    async fn users_head(
        &self,
        device: &mut Device,
        users: usize,
        mut work: Vec<qwen4_arena::Pending>,
    ) -> io::Result<Vec<i32>> {
        let streams = self.batch_streams.lock().await;
        let rows_b: &HbmBuffer = streams.as_ref().unwrap();
        let row_of = |u: usize| -> io::Result<HbmBuffer> {
            rows_b.alias(u * WIDE * 2..(u + 1) * WIDE * 2).map_err(other)
        };
        // The final mixer, the LM head and the greedy token of every user.
        // From `head_min` users the head runs once for all (its weight loads are ~85% of a row's).
        let head_min = std::env::var("QWEN4_HEAD_ROWS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let mut next = Vec::with_capacity(users);
        let together = self.head8.as_ref().filter(|_| {
            users >= head_min
                && ["QWEN4_LOGITS_LOG", "QWEN4_HEAD_CHECK", "QWEN4_HOST_ARGMAX"]
                    .iter()
                    .all(|k| std::env::var_os(k).is_none())
        });
        if let Some((codes, scales, fill)) = together {
            let t = Instant::now();
            // Allocated here, the step's last kernels hide the time it takes.
            if self.token_spare.lock().unwrap().is_none() {
                let spare = HbmBuffer::alloc(device, TOKEN_BYTES).map_err(other)?;
                *self.token_spare.lock().unwrap() = Some(spare);
            }
            profile::record("head.spare", t);
            let mut head = self.batch_head.lock().await;
            if head.is_none() {
                *head = Some(super::qwen4_head16::HeadUsers::new(device).await?);
            }
            let head = head.as_ref().unwrap();
            if super::qwen4_final_mix::final_mix() {
                // One launch for every user's rows: the final mixer's norm and mix over the
                // step's 16 rows, into the head's rows buffer (the same bytes as `Rows<Hidden>`,
                // see `HeadUsers::rows`). Rows without a user hold old stream values: their
                // mixed rows are computed and not read, and the kernel mixes each row alone, so
                // no value of one reaches another's row.
                let (_, _, down, up, _) =
                    self.hyper.parts(&format!("{P}.hyper_connection_mixer"))?;
                let rows: super::qwen4_prefill::StreamRows = qwen4_arena::tensor(rows_b)?;
                let input: super::qwen4_front16::StreamRows =
                    super::qwen4_front16::first(&rows)?;
                let offsets: super::qwen4_front16::Rows<Wide> =
                    super::qwen4_front16::first(&self.final_offsets)?;
                let mut x: super::qwen4_front16::Rows<Hidden> = head.rows()?;
                work.push(qwen4_arena::pending(
                    launch(
                        super::qwen4_final_mix::final_mix_rows16,
                        (&mut *device, &offsets, down, up, &input, &mut x),
                    )
                    .submit(),
                ));
            } else {
                for u in 0..users {
                    let hc = self.scratch.hc.with_row(row_of(u)?, head.row(u)?)?;
                    self.hyper.submit_resident(
                        device,
                        &format!("{P}.hyper_connection_mixer"),
                        &hc,
                        &mut work,
                    )?;
                }
            }
            next = head
                .tokens(
                    device,
                    (codes, scales, fill),
                    &self.greedy,
                    users,
                    std::mem::take(&mut work),
                )
                .await?;
            profile::record("head.users", t);
        } else {
            for u in 0..users {
                let hc = self.scratch.hc.with_streams(row_of(u)?)?;
                let token = self
                    .head_tail(device, &hc, std::mem::take(&mut work))
                    .await?
                    .expect("a batched step keeps every user's row");
                next.push(token);
            }
        }
        Ok(next)
    }

    /// The token the head selects for row `row` of a chunk's streams.
    async fn last_row_token(
        &self,
        device: &mut Device,
        rows: super::qwen4_prefill::StreamRows,
        row: usize,
    ) -> io::Result<Option<i32>> {
        let all = super::qwen4_prefill::fetch(device, rows).await?;
        HyperConnections::upload(
            device,
            all[row * WIDE..(row + 1) * WIDE].to_vec(),
            &self.scratch.hc,
        )
        .await?;
        self.head_tail(device, &self.scratch.hc, Vec::new()).await
    }

    /// Runs `job` as the second chip: this engine's layers from `split` on, and the head.
    async fn upper(&self, device: &mut Device, split: usize, job: Upper) -> UpperReply {
        let mut slots = self.slots.lock().await;
        let Slots { slots, pool, .. } = &mut *slots;
        let agree = |slot: &Slot, position: usize| {
            (slot.position == position).then_some(()).ok_or_else(|| {
                io::Error::other(format!(
                    "the second chip's sequence holds {} positions, the first's {position}",
                    slot.position
                ))
            })
        };
        let token = match job {
            Upper::Clear(at) => {
                self.clear(device, pool, at, &mut slots[at]).await?;
                None
            }
            Upper::Batch { at, position, tokens, streams, keep } => {
                let slot = &mut slots[at];
                agree(slot, position)?;
                let len = tokens.len();
                let mut rows = {
                    let run = Run {
                        at,
                        slot: &mut *slot,
                        tokens,
                        valid: len,
                        saves: Vec::new(),
                    };
                    self.prefill_layers(device, pool, &mut [run], Some(streams), split..LAYERS)
                        .await?
                };
                slot.position += len;
                match keep {
                    true => self.last_row_token(device, rows.pop().expect("a chunk"), 127).await?,
                    false => None,
                }
            }
            Upper::Chunk { at, position, tokens, streams, keep } => {
                let slot = &mut slots[at];
                agree(slot, position)?;
                let rows = self
                    .prefill_chunk_layers(device, pool, at, slot, &tokens, 128, Some(streams), split..LAYERS)
                    .await?;
                slot.position += tokens.len();
                match keep {
                    true => self.last_row_token(device, rows, 127).await?,
                    false => None,
                }
            }
            Upper::Step { at, position, token, stream, keep } => {
                let slot = &mut slots[at];
                agree(slot, position)?;
                let work = self
                    .step_layers(device, pool, at, slot, token, Some(stream), split..LAYERS)
                    .await?;
                slot.position += 1;
                match keep {
                    true => self.head_tail(device, &self.scratch.hc, work).await?,
                    false => {
                        qwen4_arena::finish(device, work, &[]).await?;
                        None
                    }
                }
            }
            Upper::Users { users, streams } => {
                // In the first chip's order: a user's row is its place there.
                let mut held: Vec<Option<&mut Slot>> = slots.iter_mut().map(Some).collect();
                let mut rows = Vec::with_capacity(users.len());
                for (at, position, token) in users {
                    let slot = held[at].take().expect("a slot runs once a step");
                    agree(slot, position)?;
                    rows.push((at, slot, token));
                }
                let work = self
                    .step_batch_layers(device, pool, &mut rows, Some(streams), split..LAYERS, None)
                    .await?;
                for (_, slot, _) in rows.iter_mut() {
                    slot.position += 1;
                }
                return self.users_head(device, rows.len(), work).await;
            }
        };
        Ok(token.into_iter().collect())
    }

    /// Layers `layers` of [`Self::step_batch`] for every user: from the embeddings uploaded in one
    /// transfer with every user's position, or from the residual streams `streams` that the layers
    /// before left. Returns the work still pending; the streams stay in `batch_streams`. Leaves every
    /// `slot.position` to the caller.
    async fn step_batch_layers(
        &self,
        device: &mut Device,
        pool: &mut KvPool,
        users: &mut [(usize, &mut Slot, i64)],
        streams: Option<Vec<bf16>>,
        layers: std::ops::Range<usize>,
        mut turn: Option<&mut super::qwen4_share::Turn<'_>>,
    ) -> io::Result<Vec<qwen4_arena::Pending>> {
        let t0 = Instant::now();
        // Whether this step's experts run in joint launches, once asked.
        let mut shared: Option<bool> = None;
        if users.is_empty() || users.len() > SLOTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batch is 1 to 16 users",
            ));
        }
        for (at, slot, token) in users.iter() {
            if *token < 0 || *token as usize >= VOCABULARY || slot.position >= self.positions {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "token or position out of range",
                ));
            }
            pool.reserve(*at, slot.position + 1)?;
        }
        if layers.is_empty() || layers.end > LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a layer range is non-empty and within the model's layers",
            ));
        }
        // Attention's front, prologue and back once for all users from this many (QWEN4_ATTN_ROWS_MIN).
        let attn_min = std::env::var("QWEN4_ATTN_ROWS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let mut batch_attn = self.batch_attn.lock().await;
        if batch_attn.is_none() {
            let workspace = self.prefill.lock().await;
            *batch_attn = Some(super::qwen4_prefill::UserRows::new(device, &workspace.attn)?);
        }
        let attn_rows = batch_attn
            .as_ref()
            .filter(|_| users.len() >= attn_min && !self.dense8.is_empty());
        let gdn_min = std::env::var("QWEN4_GDN_ROWS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let moe_min = std::env::var("QWEN4_MOE_ROWS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            // Default 2 with a kernel for every even number of users (`qwen4_bank8::submit`). Without it 5:
            // `bank_rows8` covers at most 8 users; 8 when that is switched off.
            .unwrap_or(if std::env::var("QWEN4_BANK_ROWS8").as_deref() == Ok("0") {
                8
            } else if super::qwen4_bank8::bank8() {
                2
            } else {
                5
            });
        // The streams of every user's row, in one persistent buffer; rows of absent users stay zero.
        let mut batch_streams = self.batch_streams.lock().await;
        if batch_streams.is_none() {
            *batch_streams = Some(
                HbmBuffer::alloc(device, super::qwen4_prefill::StreamRows::size())
                    .map_err(other)?,
            );
        }
        let rows_b: &HbmBuffer = batch_streams.as_ref().unwrap();
        let mut rows: super::qwen4_prefill::StreamRows = qwen4_arena::tensor(rows_b)?;
        // The streams go through one huge-page buffer, of which a step writes its users' rows only
        // (QWEN4_STEP_STAGING=0: a new vector of every row a transfer).
        let staged = layers.contains(&PLE_LAYER)
            && std::env::var("QWEN4_STEP_STAGING").as_deref() != Ok("0");
        let mut staging = staged.then(|| {
            let kept = self.batch_staging.lock().unwrap().take();
            kept.unwrap_or_else(|| super::qwen4_hugebuf::HugeBuf::new(PfLines::SIZE * HIDDEN * 2))
        });
        let staged_start = streams.is_none() && staging.is_some();
        let h: Vec<bf16> = match streams {
            None if staged_start => {
                let bytes = staging.as_mut().expect("the staging buffer");
                bytes[users.len() * WIDE * 2..SLOTS * WIDE * 2].fill(0);
                for (u, (_, _, token)) in users.iter().enumerate() {
                    let at = *token as usize * HIDDEN * 2;
                    let embedding = &self.embed.bytes()[at..at + HIDDEN * 2];
                    let row = &mut bytes[u * WIDE * 2..(u + 1) * WIDE * 2];
                    for stream in row.chunks_exact_mut(HIDDEN * 2) {
                        stream.copy_from_slice(embedding);
                    }
                }
                Vec::new()
            }
            Some(streams) => {
                if streams.len() != PfLines::SIZE * HIDDEN {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "the residual streams are every user's rows wide",
                    ));
                }
                streams
            }
            None => {
                let mut h: Vec<bf16> = vec![bf16::from_f32(0.0); PfLines::SIZE * HIDDEN];
                for (u, (_, _, token)) in users.iter().enumerate() {
                    let embedding = bf16_row(&self.embed, *token as usize, HIDDEN);
                    let mut row = Vec::with_capacity(WIDE);
                    for _ in 0..STREAMS {
                        row.extend(embedding.iter().copied());
                    }
                    h[u * WIDE..(u + 1) * WIDE].copy_from_slice(&to_bf16(&row));
                }
                h
            }
        };
        // The streams and every user's position in one transfer: the device idles through each.
        profile::record("step.embed", t0);
        profile::lap("gap.6 embeddings");
        {
            let mut parts = Vec::new();
            if !staged_start {
                let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                parts.push((bytes, rows_b.alias(..).map_err(other)?));
            }
            let mut rows_place = rows_b.alias(..).map_err(other)?;
            for (u, (at, slot, _)) in users.iter().enumerate() {
                parts.extend(self.position_parts(
                    pool,
                    *at,
                    slot.position,
                    &self.scratch.places[u],
                )?);
            }
            if attn_rows.is_some() && users.len() == SLOTS && super::qwen4_index16::index16() {
                let mut controls = [[0; 3]; SLOTS];
                for (control, (at, slot, _)) in controls.iter_mut().zip(users.iter()) {
                    *control = index_control(pool, *at, slot.position)?;
                }
                parts.extend(self.scratch.index16.parts(&controls)?);
            }
            if let Some(b) = attn_rows {
                let tables = super::qwen4_prefill::row_angles(
                    users.iter().map(|(_, slot, _)| slot.position),
                    &self.rotary,
                );
                for (bytes, buffer) in tables.into_iter().zip(&b.angles) {
                    let place = buffer.alias(..bytes.len()).map_err(other)?;
                    parts.push((bytes, place));
                }
            }
            profile::record("step.parts", t0);
            profile::lap("gap.7 positions");
            let mut pairs = Vec::with_capacity(parts.len() + 1);
            if let (true, Some(bytes)) = (staged_start, staging.as_ref()) {
                // The step's user rows only; its kernels take no line past them.
                let used = SLOTS * WIDE * 2;
                pairs.push((&bytes[..used], rows_place.slice_mut(0, ..used).map_err(other)?));
            }
            for (bytes, buffer) in parts.iter_mut() {
                pairs.push((bytes.as_slice(), buffer.slice_mut(0, ..).map_err(other)?));
            }
            device.pdma.to_hbm(pairs).await.map_err(other)?;
        }
        profile::record("step.positions", t0);
        profile::lap("gap.8 upload");
        // The residual streams stay on the chip; the host waits only where it computes.
        let mut work: Vec<qwen4_arena::Pending> = Vec::new();
        let row_of = |u: usize| -> io::Result<HbmBuffer> {
            rows_b.alias(u * WIDE * 2..(u + 1) * WIDE * 2).map_err(other)
        };
        // The step's first attention layer: where the batched sparse offsets and biases upload once.
        let first_attention = layers.clone().find(|layer| is_attention(*layer));
        for layer in layers.clone() {
            if layer == PLE_LAYER {
                let t = Instant::now();
                if super::qwen4_ple16::ple16() {
                    self.ple_users_on_chip(device, users, &mut rows, &mut work).await?;
                    profile::record("layer.ple", t);
                } else {
                for (at, slot, _) in users.iter_mut() {
                    self.conv_home(device, *at, slot).await?;
                }
                // The projections need the tokens only: the host looks the n-grams up while the
                // device still runs the layers before.
                let projected = self.ple_project_users(device, users).await?;
                profile::record("ple.project", t);
                if let Some(bytes) = staging.as_mut() {
                    // The users' rows only: the others stay on the chip as they are.
                    let bytes = &mut bytes[..users.len() * WIDE * 2];
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
                    let mut place = rows_b.alias(..bytes.len()).map_err(other)?;
                    let source = place.slice(0, ..).map_err(other)?;
                    device.pdma.to_host(vec![(source, &mut *bytes)]).await.map_err(other)?;
                    profile::record("ple.read", t);
                    let mut all: Vec<bf16> = bytes
                        .chunks_exact(2)
                        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect();
                    self.ple_inject_users(users, &projected, &mut all);
                    write_bf16(&all, bytes);
                    profile::record("ple.inject", t);
                    let target = place.slice_mut(0, ..).map_err(other)?;
                    device.pdma.to_hbm(vec![(&*bytes, target)]).await.map_err(other)?;
                    profile::record("layer.ple", t);
                } else {
                let read =
                    qwen4_arena::finish(device, std::mem::take(&mut work), &[rows_b]).await?;
                let mut all = read.into_iter().next().expect("the streams");
                self.ple_inject_users(users, &projected, &mut all);
                (HostTensor::<bf16, m![PfLines, Hidden]>::from_vec(all)
                    .to_hbm::<m![1], m![PfLines, Hidden]>(&mut device.pdma))
                    .output(&mut rows)
                    .await
                    .map_err(other)?;
                profile::record("layer.ple", t);
                }
                }
                // The step's last use of the staging buffer.
                if let Some(bytes) = staging.take() {
                    *self.batch_staging.lock().unwrap() = Some(bytes);
                }
            }
            let at = format!("{P}.layers.{layer}");
            let mixer = format!("{at}.attn_hyper_connection");
            if let (true, Some(b)) = (is_attention(layer), attn_rows) {
                use super::qwen4_prefill::{self as pf, UserRows};
                let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
                let inject = inject.ok_or_else(|| io::Error::other("no inject"))?;
                let offsets = self.prefill_offsets(device, &mixer, offset).await?;
                let a = format!("{at}.self_attn");
                let host = &self.attentions[&layer];
                let p = &self.projections;
                let parts = pf::AttnParts {
                    offset,
                    mixer: (down, up, inject),
                    inputs: (
                        self.wide_weight(layer, &format!("{a}.q_proj"))?,
                        p.narrow(&format!("{a}.k_proj"))?,
                        p.narrow(&format!("{a}.v_proj"))?,
                    ),
                    index: &host.index_weight,
                    index_norms: &host.index,
                    q_norm: &host.q_rows,
                    k_norm: &host.k_rows,
                    rotary: &self.rotary,
                    out: p.from_half(&format!("{a}.o_proj"))?,
                };
                let wide16 = self
                    .dense8
                    .get(&layer)
                    .filter(|_| super::qwen4_front16::attn16())
                    .map(|d8| (d8.decode_codes(), &d8.decode_scales));
                pf::attn_users_front(device, &parts, &offsets, &rows, b, wide16, &mut work)?;
                // QWEN4_SPARSE_USERS=0 or QWEN4_QSA_CHECK keeps the per-user sparse loop; else the
                // users' score tiles, selections and tables go together: one wait a layer.
                if std::env::var("QWEN4_SPARSE_USERS").as_deref() != Ok("0")
                    && std::env::var_os("QWEN4_QSA_CHECK").is_none()
                {
                    // Four users a launch (QWEN4_INDEX4=0: two launches a user).
                    let mut fours = if super::qwen4_index4::index4() { users.len() / 4 * 4 } else { 0 };
                    // All sixteen in one.
                    let sixteen = users.len() == SLOTS && super::qwen4_index16::index16();
                    if sixteen {
                        let slots = users.iter().map(|(_, slot, _)| &slot.index[layer / 4]).collect::<Vec<_>>();
                        let norms = &self.attentions[&layer].index;
                        work.push(pool.submit_index_commit16(
                            device,
                            layer / 4,
                            (norms.q_norm(), norms.k_norm()),
                            &self.scratch.index16,
                            (&b.index, &b.keys, &b.values),
                            &slots,
                        )?);
                        fours = SLOTS;
                    }
                    for first in (0..if sixteen { 0 } else { fours }).step_by(4) {
                        let group = users[first..first + 4].iter().enumerate().map(|(i, (_, slot, _))| {
                            let (u, place) = (first + i, &self.scratch.places[first + i]);
                            super::qwen4_index4::User::new(
                                &UserRows::row(&b.index, u, 2048)?,
                                (&place.index_angles, &place.index_control),
                                &slot.index[layer / 4],
                                (&UserRows::row(&b.keys, u, 1024)?, &UserRows::row(&b.values, u, 1024)?),
                            )
                        });
                        let group = group.collect::<io::Result<Vec<_>>>()?;
                        let norms = &self.attentions[&layer].index;
                        work.push(pool.submit_index_commit4(device, layer / 4, (norms.q_norm(), norms.k_norm()), group)?);
                    }
                    for (u, (_, slot, _)) in users.iter_mut().enumerate().skip(fours) {
                        let place = &self.scratch.places[u];
                        let projected = UserRows::row(&b.index, u, 2048)?;
                        self.index_prep(device, pool, slot, layer, place, &projected, &mut work)?;
                        let key: qwen4_attn::Row = qwen4_arena::tensor(&UserRows::row(&b.keys, u, 1024)?)?;
                        let value: qwen4_attn::Row = qwen4_arena::tensor(&UserRows::row(&b.values, u, 1024)?)?;
                        let offset = place.index_control.alias(8..12).map_err(other)?;
                        work.push(pool.submit_commit_row_at(device, layer / 4, &offset, &key, &value)?);
                    }
                    // Sparse users: past the dense bound, their scores, selections and tables go
                    // together; dense users keep the table and bias `position_parts` uploaded.
                    let sparse: Vec<(usize, usize, usize, usize)> = users
                        .iter()
                        .enumerate()
                        .filter_map(|(u, (at, slot, _))| {
                            let complete = (slot.position + 1) / qwen4_kvpool::QSA_BLOCK;
                            (complete > qwen4_kvpool::PICKED)
                                .then_some((u, *at, slot.position, complete))
                        })
                        .collect();
                    // Four users whose blocks fit two (or three, the default;
                    // `QWEN4_ATTEND_USERS=2` two only, `=0` none) a slice take one launch
                    // (`qwen4_attend_users::attend_users`), the rest and the groups' leftovers
                    // the one-user launches. `joined`: every user has joined its group already.
                    let mut groups = AttentionGroups::new();
                    let mut joined = false;
                    if !sparse.is_empty() {
                        let batch_scores = self.batch_scores.lock().await;
                        let batch_scores = batch_scores
                            .as_ref()
                            .ok_or_else(|| other("the warm-up makes the users' score regions"))?;
                        if first_attention == Some(layer) {
                            // The offsets and biases depend only on the slot and position, not the
                            // layer: upload every sparse user's once, at the step's first attention
                            // layer.
                            sparse_context(
                                "batched sparse pre-offset wait",
                                qwen4_arena::finish(device, std::mem::take(&mut work), &[])
                                    .await,
                            )?;
                            batch_scores
                                .upload_offsets(
                                    device,
                                    pool,
                                    &sparse
                                        .iter()
                                        .map(|(u, at, _, complete)| (*u, *at, *complete))
                                        .collect::<Vec<_>>(),
                                )
                                .await
                                .map_err(|error| {
                                    other(format!("batched sparse offsets: {error}"))
                                })?;
                            let mut parts = Vec::with_capacity(sparse.len());
                            for (u, _, position, _) in &sparse {
                                let bias = qwen4_kvattn_decode::bias_bytes(
                                    *position,
                                    &qwen4_kvpool::sparse_bias(*position),
                                );
                                let target = self.scratch.places[*u]
                                    .decode_bias
                                    .alias(..bias.len())
                                    .map_err(other)?;
                                parts.push((bias, target));
                            }
                            let mut pairs = Vec::with_capacity(parts.len());
                            for (bytes, buffer) in parts.iter_mut() {
                                pairs.push((bytes.as_slice(), buffer.slice_mut(0, ..).map_err(other)?));
                            }
                            sparse_context(
                                "batched sparse bias upload",
                                device.pdma.to_hbm(pairs).await,
                            )?;
                        }
                        // The users in two halves (`QWEN4_PICK_HALVES=0`: all together): every
                        // score launch is queued, the first half's first, then the dense users'
                        // attention, which needs no picks. While the host picks the first half's
                        // blocks the chip scores the second half; while it picks the second
                        // half's, the chip attends the first.
                        let halves = pick_halves() && sparse.len() >= 8;
                        let first = if halves { (sparse.len() / 2).next_multiple_of(4) } else { sparse.len() };
                        let (first, second) = sparse.split_at(first);
                        // Four (user, tile) pairs in one launch (`qwen4_scores_users`), the rest
                        // one a launch; `QWEN4_SCORES_USERS=0` keeps the one-user launches.
                        let mut scoring = Vec::with_capacity(2);
                        for part in [first, second].into_iter().filter(|part| !part.is_empty()) {
                            let queries: Vec<(usize, &HbmBuffer, usize)> = part
                                .iter()
                                .map(|(u, _, _, complete)| {
                                    (*u, &users[*u].1.index[layer / 4].query, *complete)
                                })
                                .collect();
                            batch_scores
                                .submit_users(device, pool, layer / 4, &queries, &mut work)
                                .map_err(|error| {
                                    other(format!("batched sparse score submission: {error}"))
                                })?;
                            scoring.push((part, std::mem::take(&mut work)));
                        }
                        // `work` is empty here and takes the attention launches from now on.
                        if halves {
                            for (u, (_, slot, _)) in users.iter().enumerate() {
                                if !sparse.iter().any(|&(sparse, ..)| sparse == u) {
                                    self.submit_attention_joined(
                                        device, pool, layer / 4, &mut groups, u, slot.position, b,
                                        &mut work,
                                    )?;
                                }
                            }
                        }
                        for (part, launched) in scoring {
                            sparse_context(
                                "batched sparse score wait",
                                qwen4_arena::finish(device, launched, &[]).await,
                            )?;
                            let picked = batch_scores
                                .select(
                                    device,
                                    &part
                                        .iter()
                                        .map(|(u, _, _, complete)| (*u, *complete))
                                        .collect::<Vec<_>>(),
                                )
                                .await
                                .map_err(|error| {
                                    other(format!("batched sparse score selection: {error}"))
                                })?;
                            let mut tables = Vec::with_capacity(part.len());
                            for ((u, at, position, _), row) in part.iter().zip(&picked) {
                                let entries =
                                    qwen4_kvpool::sparse_entries(pool.table(*at)?, row, *position);
                                tables.push((*u, qwen4_kvattn_decode::table_bytes(*position, &entries)));
                            }
                            let start = Instant::now();
                            if super::qwen4_index_score::one_piece() {
                                batch_scores
                                    .upload_tables(device, &self.scratch.tables, &tables)
                                    .await
                                    .map_err(|error| other(format!("batched sparse tables: {error}")))?;
                            } else {
                                let mut parts = Vec::with_capacity(tables.len());
                                for (u, table) in &tables {
                                    let target = self.scratch.places[*u]
                                        .decode_table
                                        .alias(..table.len())
                                        .map_err(other)?;
                                    parts.push((table, target));
                                }
                                let mut pairs = Vec::with_capacity(parts.len());
                                for (bytes, buffer) in parts.iter_mut() {
                                    pairs.push((bytes.as_slice(), buffer.slice_mut(0, ..).map_err(other)?));
                                }
                                sparse_context(
                                    "batched sparse table upload",
                                    device.pdma.to_hbm(pairs).await,
                                )?;
                            }
                            profile::record("sparse.tables_up", start);
                            if halves {
                                for (u, _, position, _) in part {
                                    self.submit_attention_joined(
                                        device, pool, layer / 4, &mut groups, *u, *position, b,
                                        &mut work,
                                    )?;
                                }
                            }
                        }
                        joined = halves;
                    }
                    if !joined {
                        for (u, (_, slot, _)) in users.iter().enumerate() {
                            self.submit_attention_joined(
                                device, pool, layer / 4, &mut groups, u, slot.position, b, &mut work,
                            )?;
                        }
                    }
                    for u in groups.leftovers() {
                        self.submit_attention_row_user(
                            device,
                            pool,
                            layer / 4,
                            u,
                            users[u].1.position,
                            b,
                            &mut work,
                        )?;
                    }
                } else {
                    // As in the batched branch: four two-block (or three-block) users a launch,
                    // the rest as today.
                    let mut groups = AttentionGroups::new();
                    for (u, (at, slot, _)) in users.iter_mut().enumerate() {
                        let place = &self.scratch.places[u];
                        let projected = UserRows::row(&b.index, u, 2048)?;
                        self.index_prep(device, pool, slot, layer, place, &projected, &mut work)?;
                        let key: qwen4_attn::Row = qwen4_arena::tensor(&UserRows::row(&b.keys, u, 1024)?)?;
                        let value: qwen4_attn::Row = qwen4_arena::tensor(&UserRows::row(&b.values, u, 1024)?)?;
                        let offset = place.index_control.alias(8..12).map_err(other)?;
                        work.push(pool.submit_commit_row_at(device, layer / 4, &offset, &key, &value)?);
                        self.sparse_position(device, pool, *at, slot, layer, place, &mut work)
                            .await?;
                        let position = slot.position;
                        match groups.push(u, position) {
                            Joined::Two(group) => {
                                self.submit_attention_users4(
                                    device, pool, layer / 4, group, b, &mut work,
                                )?;
                            }
                            Joined::Three(group) => {
                                self.submit_attention_users4_e3(
                                    device, pool, layer / 4, group, b, &mut work,
                                )?;
                            }
                            Joined::Waits => {}
                            Joined::Alone => {
                                self.submit_attention_row_user(
                                    device, pool, layer / 4, u, position, b, &mut work,
                                )?;
                            }
                        }
                    }
                    for u in groups.leftovers() {
                        self.submit_attention_row_user(
                            device,
                            pool,
                            layer / 4,
                            u,
                            users[u].1.position,
                            b,
                            &mut work,
                        )?;
                    }
                }
                pf::attn_users_back(device, &parts, &mut rows, b, &mut work)?;
            } else if is_attention(layer) {
                // One user's mixer half at a time, on its row's streams and its place.
                for (u, entry) in users.iter_mut().enumerate() {
                    let hc = self.scratch.hc.with_streams(row_of(u)?)?;
                    self.mixer_half(
                        device,
                        pool,
                        entry.0,
                        &mut entry.1,
                        layer,
                        &mixer,
                        &self.scratch.places[u],
                        &hc,
                        &mut work,
                    )
                    .await?;
                }
            } else {
                let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
                let inject = inject.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
                })?;
                let l = format!("{at}.linear_attn");
                // 13 to 16 users' rows stay in the layer's step buffers (`qwen4_gdn_ring`); for any
                // other batch the rows of its users go home first. One chip only: the second's
                // engine does not see who left.
                let delta = layer - layer / 4;
                let ring = (users.len() > 12
                    && users.len() >= gdn_min
                    && super::qwen4_gdn::step_buffers()
                    && batch_wide16()
                    && self.dense8.contains_key(&layer)
                    && self.second.is_none()
                    && std::env::var_os("QWEN4_SECOND_CHIP").is_none()
                    && std::env::var("QWEN4_GDN_TOKENS4").as_deref() != Ok("0"))
                .then_some(delta);
                if ring.is_none() {
                    if let Some(rings) = self.batch_gdn.lock().await.as_mut() {
                        let sequences = users.iter_mut().map(|(_, slot, _)| &mut slot.deltas[delta]);
                        rings.rows_home(device, delta, sequences, &mut work)?;
                    }
                }
                if users.len() >= gdn_min {
                    let workspace = self.prefill.lock().await;
                    let offsets = self.prefill_offsets(device, &mixer, offset).await?;
                    let host = &self.deltas[&layer];
                    let p = &self.projections;
                    let parts = super::qwen4_prefill::GdnParts {
                        offset,
                        mixer: (down, up, inject),
                        inputs: (
                            self.wide_weight(layer, &format!("{l}.in_proj_qkv"))?,
                            p.half(&format!("{l}.in_proj_z"))?,
                            p.experts_leaf(&format!("{l}.in_proj_ab"))?,
                        ),
                        conv: &host.weights,
                        tiled: &host.tiled,
                        out: p.from_half(&format!("{l}.out_proj"))?,
                        wide16: self
                            .dense8
                            .get(&layer)
                            .filter(|_| batch_wide16())
                            .map(|d8| (d8.decode_codes(), &d8.decode_scales)),
                    };
                    // QWEN4_ROWS_CHECK: the batched front against the one-user front, in bits, on
                    // the first four non-warming batched steps of this layer.
                    let rows_check = std::env::var("QWEN4_ROWS_CHECK").ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        == Some(layer)
                        && !users.iter().all(|(_, slot, _)| slot.position == 0);
                    if rows_check
                        && ROWS_CHECK_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4
                    {
                        self.gdn_front_check(
                            device,
                            layer,
                            &mixer,
                            users.len(),
                            rows_b,
                            &mut rows,
                            &offsets,
                            &parts,
                            &workspace.gdn,
                            &mut work,
                        )
                        .await?;
                    }
                    let mut seqs: Vec<&mut GdnSequence> = users
                        .iter_mut()
                        .map(|(_, slot, _)| &mut slot.deltas[layer - layer / 4])
                        .collect();
                    // QWEN4_GDN_TOKENS4=0 keeps the per-user gdn_token loop; else gdn_tokens4 does four users a launch.
                    let mut batch_gdn = self.batch_gdn.lock().await;
                    if batch_gdn.is_none() {
                        *batch_gdn = Some(super::qwen4_gdn::GdnUsers::new(device).await?);
                    }
                    let together = match std::env::var("QWEN4_GDN_TOKENS4").as_deref() {
                        Ok("0") => None,
                        _ => batch_gdn.as_mut(),
                    };
                    super::qwen4_prefill::gdn_half_users(
                        device,
                        &parts,
                        &mut seqs,
                        &offsets,
                        &mut rows,
                        &workspace.gdn,
                        &mut work,
                        together,
                        ring,
                    )?;
                } else {
                    for (u, entry) in users.iter_mut().enumerate() {
                        let hc = self.scratch.hc.with_streams(row_of(u)?)?;
                        self.mixer_half(
                            device,
                            pool,
                            entry.0,
                            &mut entry.1,
                            layer,
                            &mixer,
                            &self.scratch.places[u],
                            &hc,
                            &mut work,
                        )
                        .await?;
                    }
                }
            }
            let t = Instant::now();
            // Asked at the first MoE half: this chip has work queued while it waits for the partner's answer.
            let together = match (&mut turn, shared) {
                (_, Some(known)) => known,
                (Some(turn), None) => turn.decodes()?,
                (None, None) => false,
            };
            shared = Some(together);
            if let (true, Some(turn)) = (together, &turn) {
                self.share_mix(device, layer, &mut rows, &mut work).await?;
                let (share, _) = self.share.as_ref().expect("a turn has a partner");
                share.layer(turn, layer, &mut work)?;
                self.share_back(device, layer, &mut rows, &mut work).await?;
                profile::record("layer.moe_shared", t);
                continue;
            }
            let mixer = format!("{at}.mlp_hyper_connection");
            let (_, offset, down, up, inject) = self.hyper.parts(&mixer)?;
            let inject = inject.ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
            })?;
            if users.len() >= moe_min {
                let offsets = self.prefill_offsets(device, &mixer, offset).await?;
                let (router_weight, (sg, su, sd), bank) = self.projections.moe_parts(layer)?;
                let gate16 = self.prefill_gate16(device, layer).await?;
                let parts = super::qwen4_prefill::MoeParts2 {
                    offset,
                    mixer: (down, up, inject),
                    router: router_weight,
                    gate16: &gate16,
                    shared: (sg, su, sd),
                    bank,
                    tables: self.projections.scale_tables(layer),
                    wide: self.projections.wide_tables(layer),
                };
                let mut moe = self.batch_moe.lock().await;
                if moe.is_none() {
                    let scratch = super::qwen4_prefill::MoeUsersScratch::new(device).await?;
                    let tables = super::qwen4_rows16::tables(device).await?;
                    *moe = Some((scratch, tables));
                }
                let (moe_users, tables) = moe.as_mut().unwrap();
                super::qwen4_prefill::moe_half_users(
                    device,
                    &parts,
                    tables,
                    &offsets,
                    &mut rows,
                    moe_users,
                    users.len(),
                    &mut work,
                )?;
                if let Some(path) = std::env::var_os("QWEN4_PICK_LOG") {
                    moe_users.log_picks(device, &path, layer, users.len()).await?;
                }
            } else {
                for u in 0..users.len() {
                    let mut h: qwen4_tail::Streamed = qwen4_arena::tensor(&row_of(u)?)?;
                    self.moe_half_overlap(device, layer, &mut h, &mut work)?;
                }
            }
            profile::record("layer.moe_submit", t);
        }
        Ok(work)
    }

    /// One user's MoE half as a single launch (the overlap variant) on the streams `h`.
    fn moe_half_overlap(
        &self,
        device: &mut Device,
        layer: usize,
        h: &mut qwen4_tail::Streamed,
        work: &mut Vec<qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let mixer = format!("{P}.layers.{layer}.mlp_hyper_connection");
        let (norm, offset, down, up, inject) = self.hyper.parts(&mixer)?;
        let inject = inject.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("{mixer} has no inject"))
        })?;
        let (router_weight, (sg, su, sd), bank) = self.projections.moe_parts(layer)?;
        work.push(qwen4_arena::pending(
            launch(
                qwen4_fused::moe_half_overlap,
                (
                    &mut *device,
                    norm,
                    offset,
                    down,
                    up,
                    inject,
                    router_weight,
                    &self.router,
                    &self.gate_rows[layer],
                    sg,
                    su,
                    sd,
                    bank,
                    h,
                ),
            )
            .submit(),
        ));
        Ok(())
    }

    /// The final mixer, the LM head and the greedy token of the streams in `hc`.
    async fn head_tail(
        &self,
        device: &mut Device,
        hc: &HcScratch,
        mut work: Vec<qwen4_arena::Pending>,
    ) -> io::Result<Option<i32>> {
        let t = Instant::now();
        let s = &self.scratch;
        self.hyper.submit_resident(
            device,
            &format!("{P}.hyper_connection_mixer"),
            hc,
            &mut work,
        )?;
        let x: Row<Hidden> = qwen4_arena::tensor(&hc.x)?;
        let head = s.lm.alias(..VOCABULARY * 2).map_err(other)?;
        if let Some((codes, scales, fill)) = &self.head8 {
            let mut logits: Row<qwen4_project::Padded> = qwen4_arena::tensor(&s.lm)?;
            work.push(qwen4_arena::pending(
                launch(
                    qwen4_head8::lm_head8,
                    (&mut *device, codes, scales, &x, &mut logits, fill),
                )
                .submit(),
            ));
        } else if let Some((weight, fill)) = &self.head {
            let mut logits: Row<qwen4_project::Padded> = qwen4_arena::tensor(&s.lm)?;
            work.push(qwen4_arena::pending(
                launch(
                    qwen4_gemv::lm_head,
                    (&mut *device, weight, &x, &mut logits, fill),
                )
                .submit(),
            ));
        } else {
            self.projections
                .submit_into(device, "lm_head", &x, &head, &mut work)?;
        }
        if (self.head.is_some() || self.head8.is_some())
            && std::env::var_os("QWEN4_HEAD_CHECK").is_some()
        {
            // Ours against fom's `dense` on the same row: differing logits, worst gap, argmaxes.
            let ours = qwen4_arena::finish(device, std::mem::take(&mut work), &[&head]).await?;
            self.projections
                .submit_into(device, "lm_head", &x, &head, &mut work)?;
            let fom = qwen4_arena::finish(device, std::mem::take(&mut work), &[&head]).await?;
            let (a, b) = (from_bf16(&ours[0]), from_bf16(&fom[0]));
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let top =
                |v: &[f32]| (0..v.len()).fold(0, |best, i| if v[i] > v[best] { i } else { best });
            eprintln!(
                "qwen4 head check: {differ} of {} differ, worst {worst}, argmax ours {} fom {}",
                a.len(),
                top(&a),
                top(&b)
            );
        }
        // QWEN4_LOGITS_LOG=path (accuracy runs): the 8 largest logits of every head call, a line each.
        if let Some(path) = std::env::var_os("QWEN4_LOGITS_LOG") {
            use std::io::Write;
            let all = qwen4_arena::finish(device, std::mem::take(&mut work), &[&head]).await?;
            let logits = from_bf16(&all[0]);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.select_nth_unstable_by(8, |&a, &b| logits[b].total_cmp(&logits[a]));
            order.truncate(8);
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let mut line: Vec<String> =
                order.iter().map(|&t| format!("{t}:{}", logits[t])).collect();
            // The prompt's own next token (`QWEN4_STEP_BATCH=all`): its natural log-probability.
            let target = SCORE_TARGET.swap(-1, std::sync::atomic::Ordering::Relaxed);
            if let Some(&own) = usize::try_from(target).ok().and_then(|t| logits.get(t)) {
                let top = f64::from(logits[order[0]]);
                let sum: f64 = logits.iter().map(|&v| (f64::from(v) - top).exp()).sum();
                line.push(format!("next={target}:{:.6}", f64::from(own) - top - sum.ln()));
            }
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{}", line.join(" "))?;
        }
        if std::env::var_os("QWEN4_HOST_ARGMAX").is_none() {
            let logits: Row<qwen4_project::Padded> = qwen4_arena::tensor(&s.lm)?;
            let mut token: qwen4_project::Token = qwen4_arena::tensor(&s.token)?;
            work.push(qwen4_arena::pending(
                launch(
                    qwen4_project::greedy,
                    (&mut *device, &self.greedy, &logits, &mut token),
                )
                .submit(),
            ));
            let rows = qwen4_arena::finish(device, work, &[&s.token]).await?;
            profile::record("head", t);
            let bits = |i: usize| rows[0][i].to_bits() as u32;
            return Ok(Some((bits(0) | bits(1) << 16) as i32));
        }
        let rows = qwen4_arena::finish(device, work, &[&head]).await?;
        let logits = from_bf16(&rows[0]);
        profile::record("head", t);
        let mut best = 0;
        for (at, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = at;
            }
        }
        Ok(Some(best as i32))
    }
}

/// fom's gates and dense projections in the mixer kernels (QWEN4_EXACT_MIXER), a bisection aid.
fn exact_mixer() -> bool {
    std::env::var_os("QWEN4_EXACT_MIXER").is_some()
}

/// Each layer as four or five launches (`qwen4_fused`), unless QWEN4_UNFUSED, a fallback path or
/// a check needs the separate kernels and their scratch rows.
fn fused() -> bool {
    let set = |k: &str| std::env::var_os(k).is_some();
    ![
        "QWEN4_UNFUSED",
        "QWEN4_HOST_ROUTE",
        "QWEN4_CHAIN_ATTN",
        "QWEN4_HOST_ATTN",
        "QWEN4_HOST_NORM",
        "QWEN4_FOM_DENSE",
        "QWEN4_MOE_UNFUSED",
        "QWEN4_FOM_BANK",
        "QWEN4_FOM_MIX",
        "QWEN4_MIX_CHECK",
        "QWEN4_NORM_CHECK",
        "QWEN4_BANK_CHECK",
        "QWEN4_ROWS8_CHECK",
        "QWEN4_SHARED_CHECK",
        "QWEN4_GEMV8_CHECK",
        "QWEN4_ROUTER_CHECK",
        "QWEN4_OP_PROBE",
        "QWEN4_ROUTE_CHECK",
        "QWEN4_LOAD_PROBE",
    ]
    .iter()
    .any(|k| set(k))
}

impl Qwen4 {
    /// This engine's part in call `call` of a pair's server.
    fn turn(&self, call: u64, paired: bool) -> Option<super::qwen4_share::Turn<'_>> {
        (self.share.as_ref()).map(|(share, side)| super::qwen4_share::Turn::new(share, *side, call, paired))
    }

    /// Runs `sequences` on this engine's chip: the tokens of the call rows `kept`, in order.
    async fn run(
        &self,
        device: &mut Device,
        kept: &[usize],
        sequences: Vec<Given>,
        mut turn: Option<super::qwen4_share::Turn<'_>>,
    ) -> io::Result<Vec<i32>> {
        let mut tokens_out = vec![0i32; Calls::SIZE];
        let mut slots = self.slots.lock().await;
        // Unless QWEN4_STEP_BATCH=0: one-token continuations of found slots at their position, kept,
        // run through step_batch in groups of up to 16 distinct slots; the rest follow below.
        let mut done = vec![false; sequences.len()];
        // The slots of the last batch: their recurrence rows may stay in the step buffers.
        let mut stepped: Vec<usize> = Vec::new();
        if step_batching() {
            let mut candidates: Vec<(usize, usize)> = Vec::new();
            for (si, sequence) in sequences.iter().enumerate() {
                if sequence.tokens.len() != 1 || sequence.cached == 0 {
                    continue;
                }
                let key = match sequence
                    .blocks
                    .get(1)
                    .and_then(|ids| ids.first())
                    .copied()
                {
                    Some(key) => key,
                    None => continue,
                };
                let at =
                    match slots.slots.iter().position(|slot| slot.key == Some(key)) {
                        Some(at) => at,
                        None => continue,
                    };
                if slots.slots[at].position != sequence.cached
                    || !kept.contains(&sequence.rows.start)
                {
                    continue;
                }
                candidates.push((si, at));
            }
            // A slot two candidates hold would run twice in a row; leave both to the loop.
            let mut held = [0usize; SLOTS];
            for &(_, at) in &candidates {
                held[at] += 1;
            }
            candidates.retain(|&(_, at)| held[at] == 1);
            if candidates.len() >= 2 {
                // The candidates' single tokens, and their slots as used now, as the single loop
                // below does.
                let mut picked: Vec<(usize, usize, i64)> =
                    Vec::with_capacity(candidates.len());
                for &(si, at) in &candidates {
                    let token = sequences[si].tokens[0];
                    slots.clock += 1;
                    let clock = slots.clock;
                    let key = sequences[si]
                        .blocks
                        .get(1)
                        .and_then(|ids| ids.first())
                        .copied()
                        .expect("a candidate holds a delta-net block");
                    slots.slots[at].key = Some(key);
                    slots.slots[at].used = clock;
                    picked.push((si, at, token));
                }
                let mut groups: Vec<Vec<(usize, usize, i64)>> = Vec::new();
                for candidate in picked {
                    match groups.last_mut() {
                        Some(group)
                            if group.len() < SLOTS
                                && !group.iter().any(|&(_, at, _)| at == candidate.1) =>
                        {
                            group.push(candidate);
                        }
                        _ => groups.push(vec![candidate]),
                    }
                }
                for group in groups {
                    let Slots {
                        slots,
                        pool,
                        ..
                    } = &mut *slots;
                    let keep: Vec<usize> = group.iter().map(|&(_, at, _)| at).collect();
                    self.rows_home(device, slots, &keep).await?;
                    let mut users: Vec<(usize, &mut Slot, i64)> =
                        Vec::with_capacity(group.len());
                    for (at, slot) in slots.iter_mut().enumerate() {
                        if let Some(&(_, _, token)) =
                            group.iter().find(|&&(_, a, _)| a == at)
                        {
                            users.push((at, slot, token));
                        }
                    }
                    // Who stays in the recurrence's step buffers keeps its row.
                    let mut users = super::qwen4_gdn_ring::keep_rows(users, |(_, slot, _)| {
                        slot.deltas.first().and_then(|delta| delta.away).map(|away| away.row())
                    });
                    let next = self.step_batch(device, pool, &mut users, turn.as_mut()).await?;
                    if let Some(turn) = &mut turn {
                        turn.stepped();
                    }
                    for &(si, at, _) in &group {
                        let u = users
                            .iter()
                            .position(|&(a, _, _)| a == at)
                            .expect("the group's slot");
                        let place = kept
                            .iter()
                            .position(|&k| k == sequences[si].rows.start)
                            .expect("a candidate's row");
                        tokens_out[place] = next[u];
                        done[si] = true;
                    }
                    stepped = keep;
                }
            }
        }
        // The partner need not wait for this chip's prompts to learn that it decodes nothing more in this call.
        if let Some(turn) = &mut turn {
            turn.stepped();
        }
        // What is left runs without the batch's step buffers.
        if done.iter().any(|done| !done) {
            self.rows_home(device, &mut slots.slots, &stepped).await?;
        }
        // QWEN4_PREFIX_SAVES: the pool's saves. Sequences whose prompt is the start of a stored
        // entry skip provisionally below and restore it on a later call; with no saves none of
        // this runs and every sequence takes the old path.
        let mut begun = vec![0usize; sequences.len()];
        // A prompt's end text and whether its prefix saved, for QWEN4_PREFIX_LOG.
        let mut texts: Vec<Option<(Vec<i64>, bool)>> = vec![None; sequences.len()];
        // The slots the prefix pass gave, so the groups and the loop do not assign again.
        let mut placed: Vec<Option<usize>> = vec![None; sequences.len()];
        // Each prompt's end: its slot, the tokens reused of the text's, and the text's length.
        let mut ended: Vec<Option<(usize, usize, usize)>> = vec![None; sequences.len()];
        let prefix_min: usize = std::env::var("QWEN4_PREFIX_MIN")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(512);
        let log_prefix = std::env::var("QWEN4_PREFIX_LOG").is_ok_and(|value| value == "1");
        // A save runs the PLE device tail only, on the one-chip path.
        let saveable = self.second.is_none()
            && split_layer().is_none()
            && ![
                "QWEN4_PLE_HOST",
                "QWEN4_PLE_PER_CHUNK",
                "QWEN4_PLE_DEVICE_CHECK",
                "QWEN4_PLE_BATCH_CHECK",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some());
        let saves = self.second.is_none()
            && split_layer().is_none()
            && {
                let Slots { pool, .. } = &*slots;
                pool.has_saves()
            }
            // Collected tokens run through prefill_batch.
            && std::env::var("QWEN4_PREFILL_BATCH")
                .is_ok_and(|v| v.parse::<usize>().is_ok_and(|v| v > 0));
        if saves {
            // The pass's sequences: not done, and continuations only on a slot whose prompt
            // holds exactly the request's cache.
            let mut active: Vec<usize> = Vec::new();
            for (si, sequence) in sequences.iter().enumerate() {
                if done[si] {
                    continue;
                }
                if sequence.cached == 0 {
                    active.push(si);
                    continue;
                }
                let matched = sequence
                    .blocks
                    .get(1)
                    .and_then(|ids| ids.first())
                    .copied()
                    .is_some_and(|key| {
                        slots
                            .slots
                            .iter()
                            .position(|slot| slot.key == Some(key))
                            .is_some_and(|at| {
                                slots.slots[at]
                                    .prompt
                                    .as_ref()
                                    .is_some_and(|prompt| prompt.len() == sequence.cached)
                            })
                    });
                if matched {
                    active.push(si);
                }
            }
            if !active.is_empty() {
                // The keys of the call's sequences that have not run yet: a slot keyed to one
                // must not go to another sequence.
                let pending: Vec<u32> = sequences
                    .iter()
                    .enumerate()
                    .filter(|(si, _)| !done[*si])
                    .filter_map(|(_, sequence)| {
                        sequence.blocks.get(1).and_then(|ids| ids.first()).copied()
                    })
                    .collect();
                let mut taken: Vec<usize> = Vec::new();
                for &si in &active {
                    let sequence = &sequences[si];
                    let key = sequence
                        .blocks
                        .get(1)
                        .and_then(|ids| ids.first())
                        .copied()
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "a request holds a delta-net block",
                            )
                        })?;
                    // The slot now, as the groups give it; the groups and the loop use
                    // placed[si] from now, for a second assign_slot would clear the slot.
                    let at = if sequence.cached == 0 {
                        let at = self
                            .assign_slot(
                                device,
                                &mut *slots,
                                key,
                                0,
                                |at, slot| {
                                    taken.contains(&at)
                                        || slot.key
                                            .is_some_and(|k| k != key && pending.contains(&k))
                                },
                            )
                            .await?;
                        taken.push(at);
                        placed[si] = Some(at);
                        at
                    } else {
                        slots
                            .slots
                            .iter()
                            .position(|slot| slot.key == Some(key))
                            .expect("the match checked")
                    };
                    // The prompt sent so far and this call's tokens.
                    let all: Vec<i64> = {
                        let Slots { slots, .. } = &*slots;
                        let mut all = slots[at].prompt.clone().unwrap_or_default();
                        all.extend(&sequence.tokens);
                        all
                    };
                    let total = all.len();
                    let ends = (0..sequence.tokens.len())
                        .any(|j| kept.contains(&(sequence.rows.start + j)));
                    let Slots { slots, pool, .. } = &mut *slots;
                    let slot = &mut slots[at];
                    // While everything sent so far is the start of a stored entry, collect
                    // only: a later call restores the entry and runs the rest.
                    if !ends && slot.position == 0 && total % 128 == 0 && pool.covers(&all) {
                        slot.prompt = Some(all);
                        slot.behind = total;
                        done[si] = true;
                        continue;
                    }
                    // The branch: the last multiple of 128 before the text departs from a
                    // stored entry; taken before the restore, kept once the text is known to
                    // depart or to end in this call.
                    let b = pool.shared(&all);
                    // Otherwise restore the longest stored prefix and run what the request
                    // already sent past it.
                    if slot.position == 0 {
                        if let Some((count, context, conv)) =
                            pool.restore_prefix(device, at, &all, &mut slot.deltas).await?
                        {
                            slot.position = count;
                            slot.reused = count;
                            slot.context = context;
                            slot.conv = conv;
                            slot.conv_away = false;
                        }
                    }
                    if b >= prefix_min
                        && b > slot.position
                        && !pool.holds(&all[..b])
                        && (b < total / 128 * 128 || ends)
                    {
                        slot.branch = b;
                    }
                    if slot.position < sequence.cached {
                        let cached = sequence.cached;
                        let batch: usize = std::env::var("QWEN4_PREFILL_BATCH")
                            .ok()
                            .and_then(|value| value.parse().ok())
                            .unwrap_or(0);
                        let mut i = slot.position;
                        while i < cached {
                            let full = (cached - i) / 128;
                            let cap = prefill_cap(batch, slot.position, self.positions);
                            let valid = full.min(cap) * 128;
                            // The catch-up saves the branch when a batch covers it.
                            let saves = if saveable {
                                take_batch_save(
                                    pool,
                                    None,
                                    Some(&all),
                                    slot.branch,
                                    i,
                                    valid,
                                    prefix_min,
                                )
                            } else {
                                Vec::new()
                            };
                            let (_, saved) = self
                                .prefill_batch(
                                    device,
                                    pool,
                                    at,
                                    slot,
                                    &all[i..i + valid],
                                    valid,
                                    false,
                                    saves,
                                )
                                .await?;
                            for (count, state) in saved {
                                let point = i + count;
                                store_save(
                                    pool,
                                    at,
                                    &mut slot.branch,
                                    None,
                                    Some(&all),
                                    point,
                                    state,
                                    log_prefix,
                                );
                            }
                            i += valid;
                        }
                    } else if slot.position > sequence.cached {
                        begun[si] = slot.position - sequence.cached;
                    }
                    slot.behind = 0;
                    // The prompt's end: the text goes to the saving; otherwise the prompt
                    // stays for the next call.
                    if ends {
                        slot.prompt = None;
                        texts[si] = Some((all, false));
                        ended[si] = Some((at, slot.reused, total));
                    } else {
                        slot.prompt = Some(all);
                    }
                    // The slot already stands at the prefix's end: its state is the save,
                    // without a batch.
                    if saveable {
                        if let Some((text, _)) = &texts[si] {
                            let p = text.len() / 128 * 128;
                            if p >= prefix_min && !pool.holds(&text[..p]) && slot.position == p
                            {
                                if let Some(mut state) = pool.take_save() {
                                    let mut work: Vec<qwen4_arena::Pending> =
                                        Vec::with_capacity(state.deltas.len());
                                    for (target, source) in
                                        state.deltas.iter_mut().zip(slot.deltas.iter())
                                    {
                                        work.push(target.submit_copy_from(device, source)?);
                                    }
                                    qwen4_arena::finish(device, work, &[]).await?;
                                    self.conv_home(device, at, slot).await?;
                                    state.context = slot.context;
                                    state.conv = slot.conv.clone();
                                    if pool.store_prefix(at, &text[..p], state).is_ok() {
                                        if let Some(entry) = &mut texts[si] {
                                            entry.1 = true;
                                        }
                                    }
                                    // An error store_prefix gives the state back itself.
                                }
                            }
                        }
                    }
                }
            }
        }
        // QWEN4_PREFILL_USERS=0 off: the call's users' prompt chunks run, several sequences at
        // a time, in groups of at most min(QWEN4_PREFILL_BATCH, 32) chunks through one
        // prefill_runs batch each; the pass's sequences continue below from begun[si].
        let batched = std::env::var("QWEN4_PREFILL_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if std::env::var("QWEN4_PREFILL_USERS").map_or(true, |v| v != "0")
            && std::env::var_os("QWEN4_PREFILL").is_some()
            && batched >= 2
            && std::env::var("QWEN4_PREFILL_TAIL").map_or(true, |v| v != "0")
            && self.second.is_none()
            && split_layer().is_none()
            && !["QWEN4_PLE_HOST", "QWEN4_PLE_PER_CHUNK", "QWEN4_ATTN_PER_ROW"]
                .iter()
                .any(|name| std::env::var_os(name).is_some())
            && !std::env::vars_os().any(|(k, _)| {
                let k = k.to_string_lossy();
                k.starts_with("QWEN4_") && k.ends_with("_CHECK")
            })
            && std::env::var("QWEN4_STEP_BATCH").map_or(true, |v| v != "all")
        {
            // Candidates: their prompt a whole number of 128-token chunks plus a tail of at
            // least 8 rows, starting on a chunk boundary within the window, with no kept row
            // but the last.
            let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
            for (si, sequence) in sequences.iter().enumerate() {
                if done[si] {
                    continue;
                }
                // The prefix pass may have run the prompt's start: the candidate begins at
                // begun[si].
                let start = sequence.cached + begun[si];
                let len = sequence.tokens.len() - begun[si];
                let full = len / 128;
                let rest = (len % 128) / 4 * 4;
                let tail = rest >= 8;
                let chunks = full + tail as usize;
                let valid = full * 128 + if tail { rest } else { 0 };
                if chunks < 1
                    || sequence.cached % 128 != 0
                    || (!sparse_users() && start + chunks * 128 > qwen4_attn::POSITIONS)
                    || start + chunks * 128 > self.positions
                    || (0..valid - 1)
                        .any(|j| kept.contains(&(sequence.rows.start + begun[si] + j)))
                {
                    continue;
                }
                candidates.push((si, valid, chunks));
            }
            // Greedy groups of at most min(QWEN4_PREFILL_BATCH, BATCH_CHUNKS) chunks; a group
            // of one candidate is left to the loop below.
            let cap = batched.min(super::qwen4_prefill::BATCH_CHUNKS);
            let mut groups: Vec<Vec<(usize, usize, usize)>> = Vec::new();
            let mut group: Vec<(usize, usize, usize)> = Vec::new();
            let mut chunks = 0;
            for candidate in candidates {
                if !group.is_empty() && chunks + candidate.2 > cap {
                    groups.push(std::mem::take(&mut group));
                    chunks = 0;
                }
                group.push(candidate);
                chunks += candidate.2;
            }
            if !group.is_empty() {
                groups.push(group);
            }
            groups.retain(|group| group.len() > 1);
            // The keys of the call's sequences that have not run yet: the least recently used
            // choice must not take their slots.
            let pending: Vec<u32> = sequences
                .iter()
                .enumerate()
                .filter(|(si, _)| !done[*si])
                .filter_map(|(_, sequence)| {
                    sequence.blocks.get(1).and_then(|ids| ids.first()).copied()
                })
                .collect();
            for group in groups {
                // Every sequence of the group its slot, as the loop below gives it; no slot
                // twice in a group.
                let mut picks: Vec<(usize, usize, usize, usize)> =
                    Vec::with_capacity(group.len());
                let mut taken: Vec<usize> = Vec::with_capacity(group.len());
                for (si, valid, chunks) in group {
                    let key = sequences[si]
                        .blocks
                        .get(1)
                        .and_then(|ids| ids.first())
                        .copied()
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "a request holds a delta-net block",
                            )
                        })?;
                    let at = match placed[si] {
                        Some(at) => at,
                        None => self
                            .assign_slot(
                                device,
                                &mut *slots,
                                key,
                                sequences[si].cached + begun[si],
                                |at, slot| {
                                    taken.contains(&at)
                                        || slot.key
                                            .is_some_and(|k| k != key && pending.contains(&k))
                                },
                            )
                            .await?,
                    };
                    taken.push(at);
                    picks.push((si, at, valid, chunks));
                }
                // The runs go in slot order, as prefill_runs zips them with their keep.
                picks.sort_by_key(|&(_, at, _, _)| at);
                // One run per sequence: its real rows padded with zeros to its whole chunks.
                let mut run_tokens: Vec<Vec<i64>> = Vec::with_capacity(picks.len());
                for &(si, _, valid, chunks) in &picks {
                    let mut tokens = sequences[si].tokens[begun[si]..begun[si] + valid].to_vec();
                    tokens.resize(chunks * 128, 0);
                    run_tokens.push(tokens);
                }
                let keep: Vec<bool> = picks
                    .iter()
                    .map(|&(si, _, valid, _)| {
                        kept.contains(&(sequences[si].rows.start + begun[si] + valid - 1))
                    })
                    .collect();
                let Slots {
                    slots: all,
                    pool,
                    ..
                } = &mut *slots;
                let mut runs: Vec<Run<'_>> = Vec::with_capacity(picks.len());
                for (at, slot) in all.iter_mut().enumerate() {
                    if let Some(i) = picks.iter().position(|&(_, a, _, _)| a == at) {
                        let (si, _, valid, _) = picks[i];
                        // The batch that ends the text's prefix saves its state, and any batch
                        // covering the slot's branch saves it too.
                        let saves = if saveable {
                            take_batch_save(
                                pool,
                                texts[si].as_ref().map(|(text, _)| text.as_slice()),
                                slot.prompt.as_deref(),
                                slot.branch,
                                slot.position,
                                valid,
                                prefix_min,
                            )
                        } else {
                            Vec::new()
                        };
                        runs.push(Run {
                            at,
                            slot,
                            tokens: std::mem::take(&mut run_tokens[i]),
                            valid,
                            saves,
                        });
                    }
                }
                let next = match self.prefill_runs(device, pool, &mut runs, &keep).await {
                    Ok(next) => next,
                    Err(error) => {
                        // A state taken but not stored always goes back.
                        for run in runs.iter_mut() {
                            for (_, state) in run.saves.drain(..) {
                                pool.give_save(state);
                            }
                        }
                        return Err(error);
                    }
                };
                // The runs' saves out: the branch first, its count at or below the text's
                // prefix's end, each stored at its own point's tokens.
                for run in runs.iter_mut() {
                    let at = run.at;
                    let i = picks
                        .iter()
                        .position(|&(_, a, _, _)| a == at)
                        .expect("the group's pick");
                    let (si, ..) = picks[i];
                    let start = run.slot.position - run.valid;
                    for (count, state) in run.saves.drain(..) {
                        let point = start + count;
                        let prompt = run.slot.prompt.as_deref();
                        store_save(
                            pool,
                            at,
                            &mut run.slot.branch,
                            texts[si].as_mut(),
                            prompt,
                            point,
                            state,
                            log_prefix,
                        );
                    }
                }
                for &(si, at, valid, _) in &picks {
                    let u = runs.iter().position(|r| r.at == at).expect("the group's run");
                    let start = begun[si];
                    begun[si] += valid;
                    if let Some(token) = next[u] {
                        let place = kept
                            .iter()
                            .position(|&k| k == sequences[si].rows.start + start + valid - 1)
                            .expect("a kept row");
                        tokens_out[place] = token;
                    }
                }
            }
        }
        for (si, sequence) in sequences.iter().enumerate() {
            if done[si] || begun[si] == sequence.tokens.len() {
                continue;
            }
            let key = (sequence.blocks.get(1).and_then(|ids| ids.first()).copied())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a request holds a delta-net block",
                    )
                })?;
            let tokens = &sequence.tokens;
            let at = match placed[si] {
                Some(at) => at,
                None => self
                    .assign_slot(
                        device,
                        &mut *slots,
                        key,
                        sequence.cached + begun[si],
                        |_, _| false,
                    )
                    .await?,
            };
            let Slots {
                slots: sequences,
                pool,
                ..
            } = &mut *slots;
            let slot = &mut sequences[at];
            let mut i = begun[si];
            while i < tokens.len() {
                let row = sequence.rows.start + i;
                // QWEN4_PREFILL_BATCH=K: up to K chunks of 128 at once — the prompt's full
                // chunks and, when the device paths allow, its padded last chunk — the MoE half
                // over all of them, when no row but the last is kept.
                let batch: usize = std::env::var("QWEN4_PREFILL_BATCH")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let left = tokens.len() - i;
                let full = left / 128;
                let cap = prefill_cap(batch, slot.position, self.positions);
                let n = full.min(cap);
                let rest = (left % 128) / 4 * 4;
                // The padded last chunk joins the batch only where its rows run the device PLE
                // tail and the GDN tail; QWEN4_PREFILL_TAIL=0 turns it off.
                let tail = n == full
                    && full < cap
                    && rest >= 8
                    && std::env::var("QWEN4_PREFILL_TAIL").map_or(true, |v| v != "0")
                    && self.second.is_none()
                    && split_layer().is_none()
                    && [
                        "QWEN4_PLE_HOST",
                        "QWEN4_PLE_PER_CHUNK",
                        "QWEN4_PLE_DEVICE_CHECK",
                        "QWEN4_PLE_BATCH_CHECK",
                    ]
                    .iter()
                    .all(|name| std::env::var_os(name).is_none());
                let chunks = if tail { n + 1 } else { n };
                let valid = if tail { n * 128 + rest } else { n * 128 };
                // A chunk starts on a chunk boundary: its cache pages and block keys are written whole.
                // A request cut elsewhere takes single steps up to the next one.
                let boundary = slot.position % 128 == 0;
                if boundary && chunks >= 1 && (0..valid - 1).all(|j| !kept.contains(&(row + j))) {
                    let mut padded = tokens[i..i + valid].to_vec();
                    padded.resize(chunks * 128, 0);
                    let place = kept.iter().position(|&k| k == row + valid - 1);
                    // The batch that ends the text's prefix saves its state, and any batch
                    // covering the slot's branch saves it too.
                    let saves = if saveable {
                        take_batch_save(
                            pool,
                            texts[si].as_ref().map(|(text, _)| text.as_slice()),
                            slot.prompt.as_deref(),
                            slot.branch,
                            slot.position,
                            valid,
                            prefix_min,
                        )
                    } else {
                        Vec::new()
                    };
                    let start = slot.position;
                    let (next, saved) = self
                        .prefill_batch(
                            device,
                            pool,
                            at,
                            slot,
                            &padded,
                            valid,
                            place.is_some(),
                            saves,
                        )
                        .await?;
                    for (count, state) in saved {
                        let point = start + count;
                        let prompt = slot.prompt.as_deref();
                        store_save(
                            pool,
                            at,
                            &mut slot.branch,
                            texts[si].as_mut(),
                            prompt,
                            point,
                            state,
                            log_prefix,
                        );
                    }
                    if let Some(next) = next {
                        tokens_out[place.expect("kept")] = next;
                    }
                    i += valid;
                    continue;
                }
                // QWEN4_PREFILL: 128 prompt tokens at once when no row but the last is kept.
                if std::env::var_os("QWEN4_PREFILL").is_some()
                    && boundary
                    && i + 128 <= tokens.len()
                    && slot.position + 128 <= self.positions
                    && (0..127).all(|j| !kept.contains(&(row + j)))
                {
                    let place = kept.iter().position(|&k| k == row + 127);
                    let next = self
                        .prefill_chunk(
                            device,
                            pool,
                            at,
                            slot,
                            &tokens[i..i + 128],
                            128,
                            place.is_some(),
                        )
                        .await?;
                    if let Some(next) = next {
                        tokens_out[place.expect("kept")] = next;
                    }
                    i += 128;
                    continue;
                }
                // The last partial chunk through the 128-row kernels as one padded chunk of
                // `valid` rows; QWEN4_PREFILL_TAIL=0 turns it off.
                let left = tokens.len() - i;
                let valid = left / 4 * 4;
                if std::env::var_os("QWEN4_PREFILL").is_some()
                    && std::env::var("QWEN4_PREFILL_TAIL").map_or(true, |v| v != "0")
                    && boundary
                    && left < 128
                    && valid >= 16
                    && slot.position + 128 <= self.positions
                    && self.second.is_none()
                    && split_layer().is_none()
                    && (0..valid - 1).all(|j| !kept.contains(&(row + j)))
                {
                    let mut padded = tokens[i..i + valid].to_vec();
                    padded.resize(128, 0);
                    let place = kept.iter().position(|&k| k == row + valid - 1);
                    let next = self
                        .prefill_chunk(device, pool, at, slot, &padded, valid, place.is_some())
                        .await?;
                    if let Some(next) = next {
                        tokens_out[place.expect("kept")] = next;
                    }
                    i += valid;
                    continue;
                }
                let place = kept.iter().position(|&k| k == row);
                // QWEN4_STEP_BATCH=all (accuracy runs): single prompt tokens through the batched
                // step too, so a forced prompt judges its kernels.
                if std::env::var("QWEN4_STEP_BATCH").is_ok_and(|v| v == "all") {
                    SCORE_TARGET.store(
                        tokens.get(i + 1).copied().unwrap_or(-1),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    let next = self
                        .step_batch(device, pool, &mut [(at, &mut *slot, tokens[i])], turn.as_mut())
                        .await?;
                    if let Some(place) = place {
                        tokens_out[place] = next[0];
                    }
                    i += 1;
                    continue;
                }
                if let Some(next) = self
                    .step(device, pool, at, slot, tokens[i], place.is_some())
                    .await?
                {
                    tokens_out[place.expect("kept")] = next;
                }
                i += 1;
            }
        }
        if log_prefix {
            for (si, entry) in ended.iter().enumerate() {
                let Some((at, reused, total)) = entry else {
                    continue;
                };
                let saved = texts[si].as_ref().is_some_and(|(_, saved)| *saved);
                let p = texts[si]
                    .as_ref()
                    .map_or(0, |(text, _)| text.len() / 128 * 128);
                eprintln!(
                    "prefix: slot {at}, {reused} of {total} tokens reused, saved {}",
                    if saved { p } else { 0 }
                );
            }
        }
        tokens_out.truncate(kept.len());
        Ok(tokens_out)
    }
}

impl Decoder for Qwen4 {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Vec<HbmBuffer>;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        Limits {
            window: self.positions,
            rows: Calls::SIZE,
            prompt_slots: None,
            cache: cache_with_blocks(self.cache_blocks.load(std::sync::atomic::Ordering::Relaxed)),
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        (storage.iter())
            .map(|layer| layer.alias(..).map_err(io::Error::other))
            .collect()
    }

    fn call(
        &self,
        device: &mut Device,
        _: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        _: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let kept = batch.kept().to_vec();
        let sequences = batch.sequences().to_vec();
        async move {
            // Every token of the call in one transfer: the device idles through each.
            let t = Instant::now();
            profile::lap("gap.4 caller");
            let mut read: Vec<Vec<u8>> = sequences.iter().map(|s| vec![0u8; s.tokens.len() * 4]).collect();
            let mut pairs = Vec::with_capacity(read.len());
            for (sequence, bytes) in sequences.iter().zip(&mut read) {
                pairs.push((sequence.tokens.buffer().slice(0, ..).map_err(other)?, bytes.as_mut_slice()));
            }
            device.pdma.to_host(pairs).await.map_err(other)?;
            profile::record("step.tokens", t);
            profile::lap("gap.5 tokens to host");
            let sequences = (sequences.into_iter().zip(read))
                .map(|(sequence, bytes)| Given {
                    tokens: (bytes.chunks_exact(4))
                        .map(|b| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                        .collect(),
                    rows: sequence.rows,
                    cached: sequence.cached,
                    blocks: sequence.blocks,
                })
                .collect();
            let tokens_out = match &self.partner {
                Some(partner) => partner.call(self, device, &kept, sequences).await?,
                None => self.run(device, &kept, sequences, None).await?,
            };
            // A fresh buffer per call: the caller reads the returned rows after later calls have
            // run, so a reused scratch buffer would hand it a later call's tokens.
            profile::lap("gap.2 end of call");
            // Only the kept rows' tokens go out (all 4,096 took 0.7 ms a decode step).
            let mut bytes = vec![0u8; (kept.len() * 4).next_multiple_of(TOKEN_BYTES).max(TOKEN_BYTES)];
            for (token, to) in tokens_out[..kept.len()].iter().zip(bytes.chunks_exact_mut(4)) {
                to.copy_from_slice(&token.to_le_bytes());
            }
            let spare = self.token_spare.lock().unwrap().take();
            let mut out = match spare.filter(|spare| spare.size() == bytes.len()) {
                Some(spare) => spare,
                None => HbmBuffer::alloc(device, bytes.len()).map_err(other)?,
            };
            profile::lap("gap.3 allocation");
            let whole = out.slice_mut(0, ..).map_err(other)?;
            device.pdma.to_hbm(vec![(&bytes[..], whole)]).await.map_err(other)?;
            profile::lap("gap.3 tokens to chip");
            Rows::new(&out, 0..kept.len())
        }
    }
}
