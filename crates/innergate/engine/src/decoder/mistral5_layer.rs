//! NemoChonk (Mistral 5)'s MoE block on real weights (innergate, 2026-12-29): router front, choice, experts, shared
//! expert and end of the layer chained for 16 users, every step against the original model's saved values.
//!
//! The case comes from `furiosa/nemochonk/tools/layer_case.py` of our kernels repository, in the folder NEMO_LAYER.

use super::mistral5_blocks::{self, BLOCK_ROWS, Blocks, EXPERTS, LAUNCH_BLOCKS, MAX_BLOCKS, PICKS, ROWS};
use super::mistral5_experts::{self as experts, experts16x1, experts16x2, experts16x4, offsets, put};
use super::mistral5_front::{self as front, front16};
use super::mistral5_gdp_block::{Read, Times, alloc, sixty_fourths, timed, upload};
use super::mistral5_join::{self as join, join16};
use super::mistral5_experts_prompt::{self as many, experts_prompt16x4};
use super::mistral5_experts_sum::{self as summed, experts_sum512};
use super::mistral5_prompt_blocks as sorted;
use super::mistral5_prompt_dense::{self as router, router256};
use super::mistral5_prompt_rows::{self as wide, join256, shared256};
use super::mistral5_route::{self as route, route10_rows16};
use super::mistral5_shared::{self as shared, shared16};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use rayon::prelude::*;
use std::io;
use std::time::Instant;

pub(super) const HIDDEN: usize = 3072;
pub(super) const LATENT: usize = 768;
pub(super) const MID: usize = 4096;
/// An expert's slices, and its middle values a slice.
const PARTS: usize = 32;
const PIECE: usize = MID / PARTS * LATENT;
/// Blocks a pass, passes a launch.
const PASS_BLOCKS: usize = 16;
const PASSES: usize = LAUNCH_BLOCKS / PASS_BLOCKS;
const PLACES: usize = PASSES * BLOCK_ROWS;

/// The bytes of 16 rows' picks, one value in 8.
pub(super) const CHOICE: usize = ROWS * PICKS * 32;
/// A pass's tables: the offsets of its codes, scales, gains (a slice each) and rows, 256-byte steps; then a launch's:
/// four passes and the weights of the places.
const PASS_TABLES: usize = 256 + 256 + PASS_BLOCKS * PARTS * 4 + PASS_BLOCKS * BLOCK_ROWS * 4;
const LAUNCH_TABLES: usize = PASSES * PASS_TABLES + PASS_BLOCKS * ROWS * PLACES * 2;

/// The tables of every launch, for one transfer.
fn tables(blocks: &Blocks, shares: &[f32], out: &mut Vec<u8>) {
    out.clear();
    out.resize(blocks.launches * LAUNCH_TABLES, 0);
    let codes = PARTS * PIECE / 2;
    let mut put = |at: usize, value: usize| out[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for i in 0..blocks.launches * LAUNCH_BLOCKS {
        let (l, p, b) = (i / LAUNCH_BLOCKS, i % LAUNCH_BLOCKS / PASS_BLOCKS, i % PASS_BLOCKS);
        let at = l * LAUNCH_TABLES + p * PASS_TABLES;
        let e = usize::from(blocks.expert[i]);
        put(at + b * 4, e * codes);
        put(at + 256 + b * 4, e * codes / 16);
        (0..PARTS).for_each(|part| put(at + 512 + (b * PARTS + part) * 4, e * 64));
        for (place, &row) in blocks.row[i].iter().enumerate() {
            let at = at + 512 + PASS_BLOCKS * PARTS * 4 + (b * BLOCK_ROWS + place) * 4;
            put(at, usize::from(row) * LATENT * 2);
        }
    }
    for (row, places) in blocks.place.iter().enumerate() {
        for (pick, &place) in places.iter().enumerate() {
            let (i, inside) = (usize::from(place) / BLOCK_ROWS, usize::from(place) % BLOCK_ROWS);
            let inside = i % LAUNCH_BLOCKS / PASS_BLOCKS * BLOCK_ROWS + inside;
            let at = i / LAUNCH_BLOCKS * LAUNCH_TABLES
                + PASSES * PASS_TABLES
                + ((i % PASS_BLOCKS * ROWS + row) * PLACES + inside) * 2;
            out[at..at + 2].copy_from_slice(&bf16::from_f32(shares[row * PICKS + pick]).to_bits().to_le_bytes());
        }
    }
}

pub(super) fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

pub(super) fn bytes(name: &str) -> io::Result<Vec<u8>> {
    let folder = std::env::var("NEMO_LAYER").map_err(|_| io::Error::other("NEMO_LAYER names no folder"))?;
    let path = std::path::Path::new(&folder).join(name);
    std::fs::read(&path).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}
pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}
pub(super) fn ints(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}
pub(super) fn halves(bytes: &[u8]) -> Vec<bf16> {
    bytes.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect()
}

/// A layer's experts as the chip holds them: both matrices' codes and scales, and the gains.
pub(super) struct Bank {
    codes: [Vec<u8>; 2],
    scales: [Vec<u8>; 2],
    gains: Vec<f32>,
}

/// The runs of a part's codes in the bank, in bytes, matrix by matrix; its scales are one.
const CODE_RUNS: [usize; 2] = [8 * LATENT / 2, 64 * MID / PARTS / 2];

impl Bank {
    /// `fill(e, matrix)` gives expert `e`'s codes, two a byte, its E4M3 scales, one for 32 codes, both as [part, ...],
    /// and its gain; `None` leaves the expert 0.
    pub(super) fn new(
        fill: impl Fn(usize, usize) -> io::Result<Option<(Vec<u8>, Vec<u8>, f32)>> + Sync,
    ) -> io::Result<Self> {
        Self::share(0..PARTS, fill)
    }

    /// As [`Bank::new`], but only the experts' `parts`: a chip's half for `mistral5_experts_half`.
    pub(super) fn share(
        parts: std::ops::Range<usize>,
        fill: impl Fn(usize, usize) -> io::Result<Option<(Vec<u8>, Vec<u8>, f32)>> + Sync,
    ) -> io::Result<Self> {
        let size = parts.len() * PIECE;
        let first = parts.start * PIECE;
        let mut bank = Self {
            codes: std::array::from_fn(|_| vec![0; EXPERTS * size / 2]),
            scales: std::array::from_fn(|_| vec![0; EXPERTS * size / 32]),
            gains: vec![0.0; EXPERTS * 16],
        };
        for m in 0..2 {
            let gains: Vec<f32> = (bank.codes[m].par_chunks_exact_mut(size / 2))
                .zip(bank.scales[m].par_chunks_exact_mut(size / 32))
                .enumerate()
                .map(|(e, (codes, scales))| {
                    let Some((c, s, gain)) = fill(e, m)? else { return Ok(0.0) };
                    // [part, piece] as [run, part, run's codes].
                    let c = &c[first / 2..][..size / 2];
                    let runs = (0..PIECE / 2).step_by(CODE_RUNS[m]);
                    let runs = runs.flat_map(|at| c.chunks_exact(PIECE / 2).map(move |part| &part[at..at + CODE_RUNS[m]]));
                    codes.chunks_exact_mut(CODE_RUNS[m]).zip(runs).for_each(|(to, run)| to.copy_from_slice(run));
                    scales.copy_from_slice(&s[first / 32..][..size / 32]);
                    Ok(gain)
                })
                .collect::<io::Result<_>>()?;
            gains.iter().enumerate().for_each(|(e, &gain)| bank.gains[e * 16 + m * 8..][..8].fill(gain));
        }
        Ok(bank)
    }
}

/// The case's bank: the picked experts at their places, the others 0.
pub(super) fn case_bank(parts: std::ops::Range<usize>) -> io::Result<Bank> {
    let picked = ints(&bytes("experts.i32")?);
    let files = [(bytes("c1.f4")?, bytes("s1.f8")?), (bytes("c2.f4")?, bytes("s2.f8")?)];
    let gains = floats(&bytes("gains.f32")?);
    let size = PARTS * PIECE;
    Bank::share(parts, |e, m| {
        Ok(picked.iter().position(|&p| p as usize == e).map(|at| {
            let part = |file: &[u8], size: usize| file[at * size..][..size].to_vec();
            // The file has every scale twice, for 16 codes each.
            let scales = part(&files[m].1, size / 16).into_iter().step_by(2).collect();
            (part(&files[m].0, size / 2), scales, gains[at * 2 + m])
        }))
    })
}

pub(super) async fn read(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0u8; buffer.size()];
    buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
    Ok(bytes)
}

/// The error of `got` against `want`, rows of `width`: a row's root mean square error over its root mean square, and
/// its largest error over the same; the worst row of each.
pub(super) fn compare(report: &mut Vec<(String, f64)>, name: &str, got: &[f32], want: &[f32], width: usize) {
    assert_eq!(got.len(), want.len(), "{name}");
    let (mut worst, mut largest) = (0f64, 0f64);
    for (got, want) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let mean = |sum: f64| (sum / width as f64).sqrt();
        let rms = mean(want.iter().map(|&w| f64::from(w).powi(2)).sum());
        let errors = || got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs());
        // A NaN counts as wrong.
        let whole = mean(errors().map(|e| e * e).sum()) / rms;
        worst = if whole.is_nan() { f64::INFINITY } else { worst.max(whole) };
        largest = errors().fold(largest, |a, e| if e.is_nan() { f64::INFINITY } else { a.max(e / rms) });
    }
    report.push((format!("layer {name}: worst user's rms error over rms"), worst));
    report.push((format!("layer {name}: largest error over rms"), largest));
}

/// A block's weights on the chip.
pub(super) struct Moe {
    pub(super) gate: HbmBuffer,
    pub(super) down: HbmBuffer,
    pub(super) bias: HbmBuffer,
    pub(super) codes: [HbmBuffer; 2],
    pub(super) scales: [HbmBuffer; 2],
    pub(super) gains: HbmBuffer,
    pub(super) shared: [HbmBuffer; 2],
    pub(super) norm: HbmBuffer,
    pub(super) up: HbmBuffer,
    /// The router's three as [`router256`] takes them.
    pub(super) prompt: [HbmBuffer; 3],
}

/// What goes from kernel to kernel, and the constants; every block of a chip uses the same.
pub(super) struct Room {
    pub(super) ranks: HbmBuffer,
    pub(super) logits: HbmBuffer,
    pub(super) latent: HbmBuffer,
    /// The picks and their weights behind each other: one read.
    pub(super) choice: HbmBuffer,
    pub(super) shared_out: HbmBuffer,
    pub(super) scratch: HbmBuffer,
    /// Every launch's sums; a launch that is not needed counts as `zeros`.
    pub(super) parts: Vec<HbmBuffer>,
    pub(super) zeros: join::Partial,
    pub(super) at_places: experts::GainOffsets,
}

impl Room {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let ranks = (0..ROWS).flat_map(|_| (0..EXPERTS as i32).rev()).flat_map(i32::to_le_bytes).collect();
        let partial = PASS_BLOCKS * ROWS * LATENT;
        let places: Vec<usize> = (0..PASS_BLOCKS).collect();
        Ok(Self {
            ranks: upload(device, ranks).await?,
            logits: alloc(device, ROWS * EXPERTS * 4)?,
            latent: alloc(device, ROWS * LATENT * 2)?,
            choice: alloc(device, 2 * CHOICE)?,
            shared_out: alloc(device, ROWS * HIDDEN * 4)?,
            scratch: alloc(device, 2 * ROWS * HIDDEN * 4)?,
            parts: (0..MAX_BLOCKS / LAUNCH_BLOCKS).map(|_| alloc(device, partial * 4)).collect::<io::Result<_>>()?,
            zeros: put(device, vec![0f32; partial]).await?,
            at_places: offsets(device, &places, ROWS * PLACES * 2, PARTS).await?,
        })
    }
}

/// The `at`th `size` bytes of `buffer`.
pub(super) fn part(buffer: &HbmBuffer, at: usize, size: usize) -> io::Result<HbmBuffer> {
    buffer.alias(at * size..(at + 1) * size).map_err(other)
}

/// The rows of a launch that takes a prompt's rows one by one, and their bytes.
pub(super) const WIDE: usize = 256;
pub(super) const WIDE_BYTES: usize = WIDE * HIDDEN * 2;
/// The rows of a launch of the experts' sums.
pub(super) const SUMMED: usize = 512;
/// Every row an expert launch makes.
const MADE: usize = sorted::LAUNCH_BLOCKS * sorted::BLOCK_ROWS * sorted::ROW_BYTES;

/// [`Room`] for up to `mistral5_prompt_blocks::TOKENS` rows of prompts.
pub(super) struct PromptRoom {
    pub(super) ranks: HbmBuffer,
    pub(super) latent: HbmBuffer,
    /// The picks of all rows, and their weights.
    pub(super) picks: HbmBuffer,
    pub(super) weights: HbmBuffer,
    /// Every expert launch's rows, launch by launch.
    pub(super) pool: HbmBuffer,
    pub(super) normed: HbmBuffer,
    pub(super) halves: HbmBuffer,
}

impl PromptRoom {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let ranks: Vec<u8> = (0..EXPERTS as i32).rev().flat_map(i32::to_le_bytes).collect();
        let choice = sorted::TOKENS / ROWS * CHOICE;
        Ok(Self {
            ranks: upload(device, ranks.repeat(WIDE)).await?,
            latent: alloc(device, sorted::TOKENS * LATENT * 2)?,
            picks: alloc(device, choice)?,
            weights: alloc(device, choice)?,
            pool: alloc(device, sorted::MAX_LAUNCHES * MADE)?,
            normed: alloc(device, sorted::TOKENS * LATENT * 2)?,
            halves: alloc(device, 2 * WIDE * HIDDEN * 4)?,
        })
    }
}

/// What a step chose: every user's experts, their weights, and the blocks they made.
pub(super) struct Choice {
    chosen: [[i32; PICKS]; ROWS],
    shares: Vec<f32>,
    blocks: Blocks,
}

fn as_bytes(values: impl IntoIterator<Item = bf16>) -> Vec<u8> {
    values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
}

impl Moe {
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>, bank: Bank) -> io::Result<Self> {
        // [out, mid] in the file, [mid / 8, out, mid % 8] on the chip.
        let file = bytes("w2.bf16")?;
        let mut grouped = Vec::with_capacity(file.len());
        for m in (0..MID * 2).step_by(16) {
            file.chunks_exact(MID * 2).for_each(|out| grouped.extend_from_slice(&out[m..m + 16]));
        }
        let Bank { codes: [c1, c2], scales: [s1, s2], gains } = bank;
        Ok(Self {
            gate: upload(device, as_bytes(front::lay(&halves(&bytes("gate.bf16")?), 16))).await?,
            down: upload(device, as_bytes(front::lay(&halves(&bytes("down.bf16")?), 24))).await?,
            bias: upload(device, bytes("bias.f32")?.repeat(ROWS)).await?,
            codes: [upload(device, c1).await?, upload(device, c2).await?],
            scales: [upload(device, s1).await?, upload(device, s2).await?],
            gains: upload(device, gains.into_iter().flat_map(f32::to_le_bytes).collect()).await?,
            shared: [upload(device, sixty_fourths(&bytes("w1.bf16")?)?).await?, upload(device, sixty_fourths(&grouped)?).await?],
            norm: upload(device, bytes("norm.bf16")?.repeat(ROWS)).await?,
            up: upload(device, bytes("up.bf16")?).await?,
            prompt: [
                upload(device, bytes("gate.bf16")?).await?,
                upload(device, bytes("down.bf16")?).await?,
                upload(device, bytes("bias.f32")?.repeat(WIDE)).await?,
            ],
        })
    }

    /// The router's rows `r` to every user's choice in `room`. It needs nothing of the mixer beside it, so it goes
    /// first, and the host sorts the choice while the mixer runs.
    pub(super) async fn route(
        &self,
        device: &mut Device,
        room: &Room,
        r: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (gate, down): (front::GateW, front::DownW) = (tensor(&self.gate)?, tensor(&self.down)?);
        let r: front::RowsIn = tensor(r)?;
        let (mut logits, mut latent): (front::Logits, front::LatentOut) = (tensor(&room.logits)?, tensor(&room.latent)?);
        timed!(times, "router front", front16, (&mut *device, &gate, &down, &r, &mut logits, &mut latent));

        let logits: route::RouteLogits = tensor(&room.logits)?;
        let (bias, ranks): (route::RouteBias, route::RouteRanks) = (tensor(&self.bias)?, tensor(&room.ranks)?);
        let mut picks: route::RoutePicked = tensor(&room.choice.alias(..CHOICE).map_err(other)?)?;
        let mut weights: route::RouteWeights = tensor(&room.choice.alias(CHOICE..).map_err(other)?)?;
        timed!(times, "choice", route10_rows16, (&mut *device, &logits, &bias, &ranks, &mut picks, &mut weights));
        Ok(())
    }

    /// A prompt's `rows` rows `routed`, a multiple of [`WIDE`], to their choices and the experts' rows in `prompt`.
    pub(super) async fn route_rows(
        &self,
        device: &mut Device,
        prompt: &PromptRoom,
        routed: &HbmBuffer,
        rows: usize,
        times: &mut Times,
    ) -> io::Result<()> {
        assert!(rows % WIDE == 0 && rows <= sorted::TOKENS, "{rows} rows");
        let [gate, down, bias] = &self.prompt;
        let (gate, down): (router::Gate, router::Down) = (tensor(gate)?, tensor(down)?);
        let (bias, ranks): (router::Bias, router::Ranks) = (tensor(bias)?, tensor(&prompt.ranks)?);
        for at in 0..rows / WIDE {
            let r: super::mistral5_gdp_prompt::PromptRows = tensor(&part(routed, at, WIDE_BYTES)?)?;
            let mut latent: router::LatentOut = tensor(&part(&prompt.latent, at, WIDE * LATENT * 2)?)?;
            let mut picks: router::Picked = tensor(&part(&prompt.picks, at, WIDE / ROWS * CHOICE)?)?;
            let mut weights: router::Weights = tensor(&part(&prompt.weights, at, WIDE / ROWS * CHOICE)?)?;
            let args = (&mut *device, &gate, &down, &bias, &ranks, &r, &mut latent, &mut picks, &mut weights);
            timed!(times, "router", router256, args);
        }
        Ok(())
    }

    /// The rows `f` through the shared expert, and the experts' normed sums of `prompt`, to the block's result.
    pub(super) async fn end_rows(
        &self,
        device: &mut Device,
        prompt: &PromptRoom,
        (f, out): (&HbmBuffer, &HbmBuffer),
        rows: usize,
        times: &mut Times,
    ) -> io::Result<()> {
        let (shared_w1, shared_w2): (wide::W1, wide::W2) = (tensor(&self.shared[0])?, tensor(&self.shared[1])?);
        let up: wide::UpWeights = tensor(&self.up)?;
        for at in 0..rows / WIDE {
            let f: super::mistral5_gdp_prompt::PromptRows = tensor(&part(f, at, WIDE_BYTES)?)?;
            let mut halves: wide::Halves = tensor(&prompt.halves)?;
            timed!(times, "shared expert", shared256, (&mut *device, &shared_w1, &shared_w2, &f, &mut halves));
            let halves: wide::Halves = tensor(&prompt.halves)?;
            let normed: wide::Latents = tensor(&part(&prompt.normed, at, WIDE * LATENT * 2)?)?;
            let mut u: wide::Joined = tensor(&part(out, at, WIDE_BYTES)?)?;
            timed!(times, "end of the experts", join256, (&mut *device, &normed, &up, &halves, &mut u));
        }
        Ok(())
    }

    /// A prompt's rows `f` to the block's result, after [`Moe::route_rows`].
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read(
        &self,
        device: &mut Device,
        prompt: &PromptRoom,
        (f, out): (&HbmBuffer, &HbmBuffer),
        fill: &[bool],
        times: &mut Times,
    ) -> io::Result<()> {
        let rows = fill.len();
        let started = Instant::now();
        let fetched = read(device, &prompt.picks.alias(..rows / ROWS * CHOICE).map_err(other)?).await?;
        let waited = started.elapsed().as_secs_f64() * 1e6;
        let picks: Vec<i32> = ints(&fetched).into_iter().step_by(8).collect();
        let mut bytes = Vec::new();
        let launches = sorted::tables(&picks, fill, &mut bytes).map_err(io::Error::other)?;
        let uploaded = upload(device, bytes).await?;
        times.push(("reading the picks", waited));
        times.push(("host's choice of blocks", started.elapsed().as_secs_f64() * 1e6 - waited));

        let (w1, w2): (experts::W1Codes, experts::W2Codes) = (tensor(&self.codes[0])?, tensor(&self.codes[1])?);
        let (s1, s2): (experts::W1Scales, experts::W2Scales) = (tensor(&self.scales[0])?, tensor(&self.scales[1])?);
        let gains: experts::Gains = tensor(&self.gains)?;
        let latent: many::PromptLatent = tensor(&prompt.latent)?;
        for l in 0..launches {
            let mut passes = Vec::new();
            for p in 0..sorted::PASSES {
                let base = l * sorted::LAUNCH_TABLES + p * sorted::PASS_TABLES;
                let of = |at: usize, size: usize| uploaded.alias(base + at..base + at + size).map_err(other);
                let gains = PASS_BLOCKS * PARTS * 4;
                let codes: experts::Offsets = tensor(&of(0, PASS_BLOCKS * 4)?)?;
                let scales: experts::Offsets = tensor(&of(256, PASS_BLOCKS * 4)?)?;
                let of_gains: experts::GainOffsets = tensor(&of(512, gains)?)?;
                let rows: many::PromptRowOffsets =
                    tensor(&of(512 + gains, PASS_BLOCKS * sorted::BLOCK_ROWS * 4)?)?;
                passes.push((codes, scales, of_gains, rows));
            }
            let pass = |p: usize| {
                let (codes, scales, gains, rows) = &passes[p];
                (codes, scales, codes, scales, gains, rows)
            };
            let mut made: many::RowsOut = tensor(&part(&prompt.pool, l, MADE)?)?;
            let args = (
                &mut *device, &w1, &s1, &w2, &s2, &gains, &latent, pass(0), pass(1), pass(2), pass(3), &mut made,
            );
            timed!(times, "experts", experts_prompt16x4, args);
        }

        let pool: summed::Pool = tensor(&prompt.pool)?;
        let norm: summed::Norm = tensor(&self.norm.alias(..LATENT * 2).map_err(other)?)?;
        let places = launches * sorted::LAUNCH_TABLES;
        for at in 0..rows.div_ceil(SUMMED) {
            let size = SUMMED * PICKS * 4;
            let offsets: summed::At = tensor(&uploaded.alias(places + at * size..places + (at + 1) * size).map_err(other)?)?;
            let weights: summed::Weights = tensor(&part(&prompt.weights, at, SUMMED / ROWS * CHOICE)?)?;
            let mut normed: summed::Normed = tensor(&part(&prompt.normed, at, SUMMED * LATENT * 2)?)?;
            timed!(times, "sums", experts_sum512, (&mut *device, &pool, &offsets, &weights, &norm, &mut normed));
        }
        self.end_rows(device, prompt, (f, out), rows, times).await
    }

    /// The experts' rows `f` to the block's result, after [`Moe::route`]: one token of each user.
    pub(super) async fn run(
        &self,
        device: &mut Device,
        room: &Room,
        f: &HbmBuffer,
        out: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<Choice> {
        let started = Instant::now();
        // One value in 8 a pick.
        let fetched = read(device, &room.choice).await?;
        let mut chosen = [[0i32; PICKS]; ROWS];
        for (row, fetched) in chosen.iter_mut().zip(ints(&fetched[..CHOICE]).chunks_exact(PICKS * 8)) {
            row.iter_mut().zip(fetched.iter().step_by(8)).for_each(|(pick, &e)| *pick = e);
        }
        if let Some(e) = chosen.iter().flatten().find(|&&e| !(0..EXPERTS as i32).contains(&e)) {
            return Err(io::Error::other(format!("the router chose expert {e}")));
        }
        let shares = floats(&fetched[CHOICE..]).into_iter().step_by(8).collect::<Vec<f32>>();
        let mut blocks = Blocks::empty();
        mistral5_blocks::sort(&chosen, ROWS, &mut blocks);
        let mut bytes = Vec::new();
        tables(&blocks, &shares, &mut bytes);
        let uploaded = upload(device, bytes).await?;
        times.push(("host's choice of blocks", started.elapsed().as_secs_f64() * 1e6));

        let (w1, w2): (experts::W1Codes, experts::W2Codes) = (tensor(&self.codes[0])?, tensor(&self.codes[1])?);
        let (s1, s2): (experts::W1Scales, experts::W2Scales) = (tensor(&self.scales[0])?, tensor(&self.scales[1])?);
        let gains: experts::Gains = tensor(&self.gains)?;
        let at_places = &room.at_places;
        let latent_in: experts::Latent = tensor(&room.latent)?;
        for (l, part) in room.parts[..blocks.launches].iter().enumerate() {
            let base = l * LAUNCH_TABLES;
            let part_of = |at: usize, size: usize| uploaded.alias(base + at..base + at + size).map_err(other);
            let mut passes = Vec::new();
            for p in 0..PASSES {
                let at = p * PASS_TABLES;
                let gains = PASS_BLOCKS * PARTS * 4;
                let codes: experts::Offsets = tensor(&part_of(at, PASS_BLOCKS * 4)?)?;
                let scales: experts::Offsets = tensor(&part_of(at + 256, PASS_BLOCKS * 4)?)?;
                let of_gains: experts::GainOffsets = tensor(&part_of(at + 512, gains)?)?;
                let rows: experts::RowOffsets = tensor(&part_of(at + 512 + gains, PASS_BLOCKS * BLOCK_ROWS * 4)?)?;
                passes.push((codes, scales, of_gains, rows));
            }
            let taken: experts::PlaceWeights =
                tensor(&part_of(PASSES * PASS_TABLES, PASS_BLOCKS * ROWS * PLACES * 2)?)?;
            let pass = |p: usize| {
                let (codes, scales, gains, rows) = &passes[p];
                (codes, scales, codes, scales, gains, rows)
            };
            let mut sums: experts::Partial = tensor(part)?;
            // The last launch may hold few blocks.
            let device = &mut *device;
            match blocks.live - l * LAUNCH_BLOCKS {
                0..=16 => {
                    let args = (device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), &taken, at_places, &mut sums);
                    timed!(times, "experts", experts16x1, args);
                }
                17..=32 => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), pass(1), &taken, at_places, &mut sums,
                    );
                    timed!(times, "experts", experts16x2, args);
                }
                _ => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), pass(1), pass(2), pass(3), &taken,
                        at_places, &mut sums,
                    );
                    timed!(times, "experts", experts16x4, args);
                }
            }
        }

        let (shared_w1, shared_w2): (shared::W1, shared::W2) = (tensor(&self.shared[0])?, tensor(&self.shared[1])?);
        let f: shared::RowsIn = tensor(f)?;
        let (mut scratch, mut sums): (shared::Scratch, shared::RowsOut) = (tensor(&room.scratch)?, tensor(&room.shared_out)?);
        timed!(times, "shared expert", shared16, (&mut *device, &shared_w1, &shared_w2, &f, &mut scratch, &mut sums));

        let sums = (room.parts[..blocks.launches].iter()).map(tensor).collect::<io::Result<Vec<join::Partial>>>()?;
        let part = |l: usize| sums.get(l).unwrap_or(&room.zeros);
        let shared_in: join::Shared = tensor(&room.shared_out)?;
        let (norm, up): (join::Norm, join::UpWeights) = (tensor(&self.norm)?, tensor(&self.up)?);
        let mut u: join::Out = tensor(out)?;
        timed!(times, "end of the experts", join16, (&mut *device, part(0), part(1), part(2), &norm, &up, &shared_in, &mut u));
        Ok(Choice { chosen, shares, blocks })
    }
}

/// The layer twice; the second time's values and microseconds.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let moe = Moe::load(device, &bytes, case_bank(0..PARTS)?).await?;
    let (r, f) = (upload(device, bytes("r.bf16")?).await?, upload(device, bytes("f.bf16")?).await?);
    let room = Room::new(device).await?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    moe.route(device, &room, &r, &mut Times::new()).await?;
    moe.run(device, &room, &f, &out, &mut Times::new()).await?;
    let mut us = Times::new();
    moe.route(device, &room, &r, &mut us).await?;
    let Choice { chosen, shares, blocks } = moe.run(device, &room, &f, &out, &mut us).await?;
    let (logits, latent, parts, shared_out) = (&room.logits, &room.latent, &room.parts, &room.shared_out);

    // --- against the original model's values ---
    let mut report = Vec::new();
    let want = |name: &str| bytes(name).map(|b| floats(&b));
    let wide = |values: Vec<bf16>| values.into_iter().map(|v| v.to_f32()).collect::<Vec<f32>>();
    compare(&mut report, "router scores", &floats(&read(device, logits).await?), &want("want_logits")?, EXPERTS);
    compare(&mut report, "experts' input", &wide(halves(&read(device, latent).await?)), &want("want_x")?, LATENT);
    let want_picks = ints(&bytes("want_pick")?);
    let (mut missed, mut share) = (0usize, 0f64);
    let want_shares = want("want_w")?;
    for (row, chosen) in chosen.iter().enumerate() {
        for (pick, e) in want_picks[row * PICKS..][..PICKS].iter().enumerate() {
            match chosen.iter().position(|c| c == e) {
                None => missed += 1,
                Some(at) => {
                    let error = f64::from(shares[row * PICKS + at]) - f64::from(want_shares[row * PICKS + pick]);
                    share = if error.is_nan() { f64::INFINITY } else { share.max(error.abs()) };
                }
            }
        }
    }
    report.push(("layer picks missed (of 160)".into(), missed as f64));
    report.push(("layer picks' largest weight error".into(), share));
    let mut z = vec![0f32; ROWS * LATENT];
    for part in &parts[..blocks.launches] {
        for (at, value) in floats(&read(device, part).await?).into_iter().enumerate() {
            // [block, latent % 256 / 8, user, latent / 256, latent % 8]
            let (user, o) = (at / 24 % ROWS, at / (24 * ROWS) % 32 * 8 + at / 8 % 3 * 256 + at % 8);
            z[user * LATENT + o] += value;
        }
    }
    compare(&mut report, "experts' sum", &z, &want("want_z")?, LATENT);
    let mut y = vec![0f32; ROWS * HIDDEN];
    for (at, value) in floats(&read(device, shared_out).await?).into_iter().enumerate() {
        // [out / 12, row / 8, out % 12, row % 8]
        let (row, o) = (at / 96 % 2 * 8 + at % 8, at / 192 * 12 + at / 8 % 12);
        y[row * HIDDEN + o] = value;
    }
    compare(&mut report, "shared expert", &y, &want("want_shared")?, HIDDEN);
    compare(&mut report, "result", &wide(halves(&read(device, &out).await?)), &want("want_u")?, HIDDEN);
    report.push(("layer expert blocks".into(), blocks.live as f64));
    report.push(("layer expert launches".into(), blocks.launches as f64));
    for (what, time) in us.spans {
        report.push((format!("layer us, {what}"), time));
    }
    Ok(report)
}
