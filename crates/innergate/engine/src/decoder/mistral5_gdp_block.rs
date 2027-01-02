//! NemoChonk (Mistral 5)'s recurrence on real weights (innergate, 2026-12-29): both halves of its front, the core and
//! its back chained for 16 users, every step against the original model's values.
//!
//! The case comes from `furiosa/nemochonk/tools/gdp_case.py` of our kernels repository, in the folder NEMO_GDP.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp_back::{self as back, gdp_back16};
use super::mistral5_gdp_flat::{ChannelsAll, KeysAll, Many, OutputAll, Places, gdp_flat16};
use super::mistral5_gdp_front::{self as front, gdp_front16};
use super::mistral5_gdp_front4::{Froms, Runs};
use super::mistral5_gdp_move::{self as home, state_home16, tail_home16, tail_out16};
use super::mistral5_gdp_one::{gdp_block_next16, gdp_block16};
use super::mistral5_gdp_one4::{gdp_block_next4x4, gdp_block4x4};
use super::mistral5_gdp_prep::{self as prep, gdp_prep16};
use super::mistral5_gdp16::{Round, State, Two};
use super::mistral5_layer::{compare, floats, halves, other, read};
use super::mistral5_wide::{RowsHidden, RowsWide, Written, wide_read_rows16, wide_write_rows16};
use super::qwen4_arena::{Pending, tensor};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer};
use rayon::prelude::*;
use std::io;
use std::sync::OnceLock;

const ROWS: usize = 16;
const HIDDEN: usize = 3072;
const HEADS: usize = 24;
const KEY: usize = 128;
const VALUE: usize = 64;
/// q, k and v of all heads: what the convolution takes.
const MIXED: usize = HEADS * 4 * KEY + HEADS * 3 * VALUE;
/// The slices of both clusters, and a slice's outputs.
const PARTS: usize = 512;
const COLS: usize = 40;
/// Slices a head has of a cluster's first 192, and slices four heads have of its last 64.
const PIECES: usize = 16;

/// One of the six projections, in the order of the outputs: `[q, k, v]`, then z, d and b.
#[derive(Clone, Copy)]
enum Output {
    Mixed(usize),
    Gate(usize),
    Decay(usize),
    Beta(usize),
}

/// The output a slice's column holds, as `mistral5_gdp_prep` describes; `None` where nothing lies.
fn output(part: usize, col: usize) -> Option<Output> {
    let (cluster, slice, block, lane) = (part / 256, part % 256, col / 8, col % 8);
    let first = cluster * 12;
    let value = |step: usize, head: usize, chunk: usize| {
        Output::Mixed(HEADS * 4 * KEY + (head * 3 + step) * VALUE + chunk * 8 + lane)
    };
    if slice < 12 * PIECES {
        let (head, piece) = (first + slice / PIECES, slice % PIECES);
        if block == 4 {
            return Some(value(piece / 8, head, piece % 8));
        }
        let inside = piece % 4 * 32 + block * 8 + lane;
        return Some(Output::Mixed(match piece / 4 {
            0 => head * KEY + inside,
            step => HEADS * KEY + (head * 3 + step - 1) * KEY + inside,
        }));
    }
    let slice = slice - 12 * PIECES;
    if slice >= 48 {
        return None;
    }
    if block == 4 {
        let head = first + slice / 4;
        return Some(match slice % 4 {
            0 => Output::Decay(head),
            step => Output::Beta(head * 3 + step - 1),
        });
    }
    let (head, chunk) = (first + slice / PIECES * 4 + block, slice % 8);
    Some(match slice / 8 % 2 {
        0 => value(2, head, chunk),
        _ => Output::Gate(head * VALUE + chunk * 8 + lane),
    })
}

pub(super) fn bytes(name: &str) -> io::Result<Vec<u8>> {
    let folder = std::env::var("NEMO_GDP").map_err(|_| io::Error::other("NEMO_GDP names no folder"))?;
    let path = std::path::Path::new(&folder).join(name);
    std::fs::read(&path).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}

/// Reads a block's file by the name `gdp_case.py` gives it.
pub(super) type Read<'a> = &'a (dyn Fn(&str) -> io::Result<Vec<u8>> + Sync);
/// What a run took, by kernel and by the host's parts; or, queued, the kernels still to come.
pub(super) struct Times {
    pub(super) spans: Vec<(&'static str, f64)>,
    /// `None`: every launch is awaited and timed. Otherwise the launches follow each other on the chip, the runtime
    /// keeping those that share memory in order, and [`Times::finish`] awaits them.
    queue: Option<Vec<Pending>>,
    /// Launches, and the microseconds their submissions took the host.
    pub(super) submitted: (usize, f64),
}

impl Times {
    pub(super) fn new() -> Self {
        Self { spans: Vec::new(), queue: None, submitted: (0, 0.0) }
    }

    pub(super) fn queued() -> Self {
        Self { spans: Vec::new(), queue: Some(Vec::new()), submitted: (0, 0.0) }
    }

    pub(super) fn queues(&self) -> bool {
        self.queue.is_some()
    }

    pub(super) fn push(&mut self, span: (&'static str, f64)) {
        self.spans.push(span);
    }

    /// Whether `work` was taken into the queue; it comes back when it must be awaited.
    pub(super) fn enqueue(&mut self, work: Pending) -> Option<Pending> {
        match &mut self.queue {
            Some(queue) => {
                queue.push(work);
                None
            }
            None => Some(work),
        }
    }

    pub(super) async fn finish(&mut self) -> io::Result<()> {
        for work in self.queue.iter_mut().flat_map(|queue| queue.drain(..)) {
            work.await?;
        }
        Ok(())
    }
}

pub(super) async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    HostBuffer::from_vec(bytes).slice(..).map_err(other)?.to_hbm(&mut device.pdma).await.map_err(other)
}

pub(super) fn le(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn code(value: f32) -> u8 {
    // SAFETY: the type is its one byte; this version of the crate gives no way to read it.
    unsafe { std::mem::transmute::<f8e4m3, u8>(f8e4m3::from_f32(value)) }
}

/// The FP8 code of `2^power` times every BF16 value, by its bits: value by value a layer took 9 s, the server's start 5 minutes.
fn table(power: usize) -> &'static [u8] {
    static TABLES: [OnceLock<Vec<u8>>; 64] = [const { OnceLock::new() }; 64];
    let times = (power as f32).exp2();
    TABLES[power].get_or_init(|| (0..=u16::MAX).map(|bits| code(bf16::from_bits(bits).to_f32() * times)).collect())
}

fn by_table(values: &[u8], power: usize) -> Vec<u8> {
    let table = table(power);
    values.par_chunks_exact(2).with_min_len(1 << 16).map(|b| table[usize::from(u16::from_le_bytes([b[0], b[1]]))]).collect()
}

/// BF16 values as FP8 codes, and the power of two that they stand for a multiple of: the one that brings the largest
/// value to 448 at most, E4M3's largest.
pub(super) fn eights(values: &[u8]) -> (Vec<u8>, f32) {
    let most = most_of(values);
    let power = if most == 0.0 { 0.0 } else { -(most / 448.0).log2().ceil() };
    if (0.0..64.0).contains(&power) {
        return (by_table(values, power as usize), (-power).exp2());
    }
    let scale = (-power).exp2();
    (floats_of(values).into_iter().map(|value| code(value / scale)).collect(), scale)
}

/// BF16 values as FP8 codes of 64 times each: what the weights trained in FP8 take, whose largest is 5.7 of 7 at most.
/// A scale a matrix loses nothing against the checkpoint's of every 32 inputs (rms error 0.028 of the values' by either).
pub(super) fn sixty_fourths(values: &[u8]) -> io::Result<Vec<u8>> {
    if !(most_of(values) <= 7.0) {
        return Err(io::Error::other("a weight over 7, or none: FP8 codes of 64 times it do not reach"));
    }
    Ok(by_table(values, 6))
}

/// The largest BF16 value without its sign, by its bits, which order as the values do; not a number is above them all.
fn most_of(values: &[u8]) -> f32 {
    let bits = values.par_chunks_exact(2).with_min_len(1 << 16).map(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7fff).max();
    bf16::from_bits(bits.unwrap_or(0)).to_f32()
}

/// The same of values, for the checks.
pub(super) fn codes(values: &[bf16]) -> Vec<f8e4m3> {
    values.iter().map(|value| f8e4m3::from_f32(value.to_f32() * 64.0)).collect()
}

/// For the checks: the values that [`sixty_fourths`]'s codes stand for.
pub(super) fn on_the_grid(value: bf16) -> bf16 {
    bf16::from_f32(f32::from(f8e4m3::from_f32(value.to_f32() * 64.0)) / 64.0)
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()).collect()
}

/// The projections' weights, the taps and the last three tokens as `gdp_front16` reads them. The weights are FP8 with a
/// power of two a row, which the taps carry: projections and tails are the real ones over it, exactly.
pub(super) fn front_tables(bytes: Read<'_>) -> io::Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut mixed = bytes("wq.bf16")?;
    mixed.extend(bytes("wk.bf16")?);
    mixed.extend(bytes("wv.bf16")?);
    let (gate, decay, beta) = (bytes("wo_gate.bf16")?, bytes("w_decay.bf16")?, bytes("w_beta.bf16")?);
    let (taps, tail) = (floats(&bytes("taps.f32")?), bytes("tail.bf16")?);
    let run = HIDDEN * 2;
    let mut weights = vec![0u8; PARTS * COLS * HIDDEN];
    let mut all_taps = vec![0f32; PARTS * 4 * COLS * 8];
    let mut window = vec![0u8; PARTS * 3 * ROWS * COLS * 2];
    for part in 0..PARTS {
        for col in 0..COLS {
            let found = output(part, col);
            let (matrix, row) = match found {
                None => continue,
                Some(Output::Mixed(row)) => (&mixed, row),
                Some(Output::Gate(row)) => (&gate, row),
                Some(Output::Decay(row)) => (&decay, row),
                Some(Output::Beta(row)) => (&beta, row),
            };
            let (codes, scale) = eights(&matrix[row * run..][..run]);
            weights[(part * COLS + col) * HIDDEN..][..HIDDEN].copy_from_slice(&codes);
            for tap in 0..4 {
                let value = match found {
                    Some(Output::Mixed(row)) => taps[row * 4 + tap],
                    _ => f32::from(u8::from(tap == 3)),
                };
                all_taps[((part * 4 + tap) * COLS + col) * 8..][..8].fill(value * scale);
            }
            if let Some(Output::Mixed(row)) = found {
                for (tap, user) in (0..3).flat_map(|tap| (0..ROWS).map(move |user| (tap, user))) {
                    // [Part, Tap, Grp, Col, Row]
                    let at = (((part * 3 + tap) * 2 + user / 8) * COLS + col) * 8 + user % 8;
                    let from = (user * 3 + tap) * MIXED + row;
                    let value = bf16::from_bits(u16::from_le_bytes([tail[from * 2], tail[from * 2 + 1]])).to_f32();
                    window[at * 2..][..2].copy_from_slice(&bf16::from_f32(value / scale).to_bits().to_le_bytes());
                }
            }
        }
    }
    Ok((weights, le(all_taps), window))
}

pub(super) fn alloc(device: &mut Device, size: usize) -> io::Result<HbmBuffer> {
    HbmBuffer::alloc(device, size).map_err(other)
}

/// One launch, its microseconds noted.
macro_rules! timed {
    ($times:expr, $name:expr, $kernel:expr, $args:expr) => {{
        let started = std::time::Instant::now();
        let work = super::qwen4_arena::pending(furiosa_opt_std::runtime::launch($kernel, $args).submit());
        $times.submitted.0 += 1;
        $times.submitted.1 += started.elapsed().as_secs_f64() * 1e6;
        if let Some(work) = $times.enqueue(work) {
            work.await?;
            $times.push(($name, started.elapsed().as_secs_f64() * 1e6));
        }
    }};
}
pub(super) use timed;

/// A block's weights on the chip.
pub(super) struct Gdp {
    pub(super) weights: HbmBuffer,
    pub(super) taps: HbmBuffer,
    /// The taps once each, for the prompt kernels.
    pub(super) prompt_taps: HbmBuffer,
    pub(super) scales: HbmBuffer,
    pub(super) decays: HbmBuffer,
    pub(super) norm: HbmBuffer,
    pub(super) wo: HbmBuffer,
    /// For steps with guessed tokens.
    pub(super) pools: Option<Pools>,
}

/// The bytes of 16 users' states, of their last three projections, and of the runs a step with guessed tokens leaves.
const STATES: usize = ROWS * HEADS * VALUE * KEY * 4;
const OLDS: usize = PARTS * ROWS * 3 * COLS * 2;
const RUNS: usize = PARTS * 4 * 8 * COLS * 2;

/// Where a step with guessed tokens finds and leaves the users' states and projections, as [`super::mistral5_guess`]
/// numbers them: a part that these steps write, the normal step's, and another that they write in turn with the first.
pub(super) struct Pools {
    states: HbmBuffer,
    olds: HbmBuffer,
}

/// Where its four users start in the [`Pools`], the same for every block, and the part that it writes.
pub(super) struct Starts {
    pub(super) second: bool,
    pub(super) states: HbmBuffer,
    pub(super) olds: HbmBuffer,
}

impl Pools {
    /// Empty, the first states in the place of `memory`'s, which must be before its first token too.
    pub(super) async fn new(device: &mut Device, memory: &mut Memory) -> io::Result<Self> {
        let states = upload(device, vec![0; 3 * STATES]).await?;
        memory.state = states.alias(STATES..2 * STATES).map_err(other)?;
        Ok(Self { states, olds: upload(device, vec![0; OLDS + 2 * RUNS]).await? })
    }

    /// What a step reads that writes the part `second` or the other, and the part that it writes: states, and projections.
    fn parts(&self, second: bool) -> io::Result<[(HbmBuffer, HbmBuffer); 2]> {
        let of = |all: &HbmBuffer, run: usize, own: usize| -> io::Result<(HbmBuffer, HbmBuffer)> {
            let (from, to) = if second { (0..run + own, run + own..2 * run + own) } else { (run..2 * run + own, 0..run) };
            Ok((all.alias(from).map_err(other)?, all.alias(to).map_err(other)?))
        };
        Ok([of(&self.states, STATES, STATES)?, of(&self.olds, RUNS, OLDS)?])
    }

    /// The normal step's projections to where the other step finds them.
    pub(super) async fn out(&self, device: &mut Device, memory: &Memory, times: &mut Times) -> io::Result<()> {
        let (tail, mut olds): (front::Tail, home::Olds) = (tensor(&memory.tail)?, tensor(&self.olds.alias(RUNS..RUNS + OLDS).map_err(other)?)?);
        timed!(times, "projections out", tail_out16, (&mut *device, &tail, &mut olds));
        Ok(())
    }

    /// Every user's state and projections to the normal step's places, from where the tables of bytes say, in what the next
    /// step reads, which writes `second`. That part takes the states on their way, and `straight` is the table from there.
    pub(super) async fn home(
        &self,
        device: &mut Device,
        memory: &Memory,
        second: bool,
        (states, straight, olds): (&HbmBuffer, &HbmBuffer, &HbmBuffer),
        times: &mut Times,
    ) -> io::Result<()> {
        // Of the users that did not leave, the newest projections are still the normal step's.
        self.out(device, memory, times).await?;
        let [(pool, between), (runs, _)] = self.parts(second)?;
        let (states, straight): (home::StatePlaces, home::StatePlaces) = (tensor(states)?, tensor(straight)?);
        let olds: home::OldPlaces = tensor(olds)?;
        let (mut way, mut state, mut tail): (State, State, front::Tail) = (tensor(&between)?, tensor(&memory.state)?, tensor(&memory.tail)?);
        timed!(times, "states home", state_home16, (&mut *device, &pool, &states, &mut way));
        timed!(times, "states home", state_home16, (&mut *device, &between, &straight, &mut state));
        timed!(times, "projections home", tail_home16, (&mut *device, &runs, &olds, &mut tail));
        Ok(())
    }
}

/// What goes from kernel to kernel; every block of a chip uses the same.
pub(super) struct Room {
    pub(super) activated: HbmBuffer,
    pub(super) plain: HbmBuffer,
    pub(super) keys: HbmBuffer,
    pub(super) channels: HbmBuffer,
    pub(super) gate: HbmBuffer,
    pub(super) o: HbmBuffer,
}

impl Room {
    pub(super) fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            activated: alloc(device, PARTS * ROWS * COLS * 4)?,
            plain: alloc(device, PARTS * ROWS * 8 * 4)?,
            keys: alloc(device, ROWS * HEADS * 8 * 4 * KEY * 4)?,
            channels: alloc(device, ROWS * HEADS * 8 * Many::SIZE * 8 * 4)?,
            gate: alloc(device, ROWS * HEADS * VALUE * 4)?,
            o: alloc(device, ROWS * HEADS * VALUE * 4)?,
        })
    }
}

/// A block's memory of 16 users.
pub(super) struct Memory {
    pub(super) state: HbmBuffer,
    pub(super) tail: HbmBuffer,
}

impl Memory {
    /// Before the first token.
    pub(super) async fn empty(device: &mut Device) -> io::Result<Self> {
        let state = upload(device, vec![0; ROWS * HEADS * VALUE * KEY * 4]).await?;
        Ok(Self { state, tail: upload(device, vec![0; PARTS * 3 * ROWS * COLS * 2]).await? })
    }
}

impl Gdp {
    /// The block's weights, and the last three tokens' rows of `tail.bf16` as the chip holds them.
    pub(super) async fn load(device: &mut Device, bytes: Read<'_>) -> io::Result<(Self, Vec<u8>)> {
        let (weights, taps, window) = front_tables(bytes)?;
        // [Hg, Two, Hh # 16, Round, ...]: the same for every user.
        let users = 2 * 2 * 16 * 8;
        let scales = (0..users).flat_map(|_| [KEY as f32, 1.0, 1.0, 1.0]).flat_map(|v| [v; 8]);
        let (bias, rate) = (floats(&bytes("bias.f32")?), floats(&bytes("rate.f32")?));
        let of = |values: &[f32], at: usize| if at / 8 % 16 < 12 { values[at / 256 * 12 + at / 8 % 16] } else { 0.0 };
        let decays = (0..users).flat_map(|at| [of(&bias, at), of(&rate, at)]).flat_map(|v| [v; 8]);
        // [Hg, Two, Hh # 16, Vc, Vr]
        // `wo` is FP8 with one power of two, which the norm's weights carry: what goes into it is multiplied, exactly.
        let (wo, scale) = eights(&bytes("wo.bf16")?);
        let file: Vec<u8> =
            floats_of(&bytes("norm.bf16")?).into_iter().flat_map(|v| bf16::from_f32(v * scale).to_bits().to_le_bytes()).collect();
        let mut norm = vec![0u8; 2 * 2 * 16 * VALUE * 2];
        for (at, run) in norm.chunks_exact_mut(VALUE * 2).enumerate().filter(|(at, _)| at % 16 < 12) {
            run.copy_from_slice(&file[(at / 32 * 12 + at % 16) * VALUE * 2..][..VALUE * 2]);
        }
        let gdp = Self {
            weights: upload(device, weights).await?,
            prompt_taps: upload(device, le(floats(&taps).into_iter().step_by(8))).await?,
            taps: upload(device, taps).await?,
            scales: upload(device, le(scales)).await?,
            decays: upload(device, le(decays)).await?,
            norm: upload(device, norm).await?,
            wo: upload(device, wo).await?,
            pools: None,
        };
        Ok((gdp, window))
    }

    /// One token of each user: the normed rows to the block's result, `memory` brought forward.
    pub(super) async fn run(
        &self,
        device: &mut Device,
        room: &Room,
        memory: &Memory,
        rows: &HbmBuffer,
        out: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let mut tail: front::Tail = tensor(&memory.tail)?;
        let (mut a, mut p): (front::Activated, front::Plain) = (tensor(&room.activated)?, tensor(&room.plain)?);
        let (weights, taps): (front::Weights, front::Taps) = (tensor(&self.weights)?, tensor(&self.taps)?);
        let rows: front::RowsIn = tensor(rows)?;
        timed!(times, "gdp front 1", gdp_front16, (&mut *device, &weights, &taps, &rows, &mut tail, &mut a, &mut p));

        let (heads, rest): (prep::Heads, prep::Rest) = (tensor(&room.activated)?, tensor(&room.activated)?);
        let p: prep::Scalars = tensor(&room.plain)?;
        let (scales, decays): (prep::Scales, prep::Decays) = (tensor(&self.scales)?, tensor(&self.decays)?);
        let (mut k, mut c): (KeysAll, ChannelsAll) = (tensor(&room.keys)?, tensor(&room.channels)?);
        let mut z: OutputAll = tensor(&room.gate)?;
        let args = (&mut *device, &heads, &rest, &p, &scales, &decays, &mut k, &mut c, &mut z);
        timed!(times, "gdp front 2", gdp_prep16, args);

        let (mut s, mut o): (State, OutputAll) = (tensor(&memory.state)?, tensor(&room.o)?);
        timed!(times, "gdp core", gdp_flat16, (&mut *device, &mut s, &k, &c, &mut o));

        let (norm, wo): (back::Norm, back::Weights) = (tensor(&self.norm)?, tensor(&self.wo)?);
        let mut y: back::RowsOut = tensor(out)?;
        timed!(times, "gdp back", gdp_back16, (&mut *device, &o, &z, &norm, &wo, &mut y));
        Ok(())
    }
}

/// What a block reads its three streams with and writes them with, and what the read after that write takes.
pub(super) struct Ends<'a> {
    pub(super) coef: &'a HbmBuffer,
    pub(super) norm: &'a HbmBuffer,
    pub(super) keep: &'a HbmBuffer,
    pub(super) put: &'a HbmBuffer,
    pub(super) next: Option<(&'a HbmBuffer, &'a HbmBuffer)>,
}

impl Gdp {
    /// [`Gdp::run`] with the block's read of the streams `from` and its write into `to`, in one launch; with `next`
    /// also the read that follows, into `rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn block(
        &self,
        device: &mut Device,
        ends: &Ends<'_>,
        memory: &Memory,
        from: &HbmBuffer,
        to: &HbmBuffer,
        rows: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let (coef, norm): (RowsWide, RowsHidden) = (tensor(ends.coef)?, tensor(ends.norm)?);
        let (keep, put): (RowsWide, RowsWide) = (tensor(ends.keep)?, tensor(ends.put)?);
        let (weights, taps): (front::Weights, front::Taps) = (tensor(&self.weights)?, tensor(&self.taps)?);
        let (scales, decays): (prep::Scales, prep::Decays) = (tensor(&self.scales)?, tensor(&self.decays)?);
        let (by, wo): (back::Norm, back::Weights) = (tensor(&self.norm)?, tensor(&self.wo)?);
        let (from, mut to): (RowsWide, Written) = (tensor(from)?, tensor(to)?);
        let (mut tail, mut state): (front::Tail, State) = (tensor(&memory.tail)?, tensor(&memory.state)?);
        let Some((next, after)) = ends.next else {
            let args = (
                &mut *device, &coef, &norm, &keep, &put, &weights, &taps, &scales, &decays, &by, &wo, &from, &mut tail,
                &mut state, &mut to,
            );
            timed!(times, "recurrence", gdp_block16, args);
            return Ok(());
        };
        let (next, after, mut rows): (RowsWide, RowsHidden, RowsHidden) = (tensor(next)?, tensor(after)?, tensor(rows)?);
        let args = (
            &mut *device, &coef, &norm, &keep, &put, &weights, &taps, &scales, &decays, &by, &wo, &next, &after, &from,
            &mut tail, &mut state, &mut to, &mut rows,
        );
        timed!(times, "recurrence", gdp_block_next16, args);
        Ok(())
    }
}

impl Gdp {
    /// [`Gdp::block`] for four tokens of each of four users, token `v` of user `u` in row `4 v + u`, from `starts`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn block4(
        &self,
        device: &mut Device,
        ends: &Ends<'_>,
        starts: &Starts,
        from: &HbmBuffer,
        to: &HbmBuffer,
        rows: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let pools = self.pools.as_ref().ok_or_else(|| io::Error::other("a recurrence without room for guesses"))?;
        let [(pool, after), (before, runs)] = pools.parts(starts.second)?;
        let (mut after, mut runs): (State, Runs) = (tensor(&after)?, tensor(&runs)?);
        let (at, olds): (Places, Froms) = (tensor(&starts.states)?, tensor(&starts.olds)?);
        let (coef, norm): (RowsWide, RowsHidden) = (tensor(ends.coef)?, tensor(ends.norm)?);
        let (keep, put): (RowsWide, RowsWide) = (tensor(ends.keep)?, tensor(ends.put)?);
        let (weights, taps): (front::Weights, front::Taps) = (tensor(&self.weights)?, tensor(&self.taps)?);
        let (scales, decays): (prep::Scales, prep::Decays) = (tensor(&self.scales)?, tensor(&self.decays)?);
        let (by, wo): (back::Norm, back::Weights) = (tensor(&self.norm)?, tensor(&self.wo)?);
        let (from, mut to): (RowsWide, Written) = (tensor(from)?, tensor(to)?);
        let Some((next, last)) = ends.next else {
            let args = (
                &mut *device, &coef, &norm, &keep, &put, &weights, &taps, &scales, &decays, &by, &wo, &from, &before,
                &olds, &mut runs, &pool, &at, &mut after, &mut to,
            );
            timed!(times, "recurrence, guesses", gdp_block4x4, args);
            return Ok(());
        };
        let (next, last, mut rows): (RowsWide, RowsHidden, RowsHidden) = (tensor(next)?, tensor(last)?, tensor(rows)?);
        let args = (
            &mut *device, &coef, &norm, &keep, &put, &weights, &taps, &scales, &decays, &by, &wo, &next, &last, &from,
            &before, &olds, &mut runs, &pool, &at, &mut after, &mut to, &mut rows,
        );
        timed!(times, "recurrence, guesses", gdp_block_next4x4, args);
        Ok(())
    }
}

/// [`Gdp::block`] with and without the read after it, against the launches it took the place of: from the real state
/// and streams made of real rows, how many bytes differ of all it leaves behind, and the median microseconds of both.
pub async fn check_block(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let (gdp, window) = Gdp::load(device, &bytes).await?;
    let rows = halves(&bytes("a.bf16")?);
    let start = bytes("state.f32")?;
    let made = |f: &dyn Fn(usize, usize, usize) -> f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(ROWS * 3 * HIDDEN * 2);
        for (user, stream) in (0..ROWS).flat_map(|user| (0..3).map(move |stream| (user, stream))) {
            out.extend((0..HIDDEN).flat_map(|at| bf16::from_f32(f(user, stream, at)).to_bits().to_le_bytes()));
        }
        out
    };
    // Other rows and factors a stream, so that a stream or user in another's place shows.
    let held = made(&|user, stream, at| {
        rows[(user + 5 * stream) % ROWS * HIDDEN + (at + 7 * stream) % HIDDEN].to_f32() * (1.0 + stream as f32)
    });
    let factors = |by: f32| made(&move |_, stream, _| by * (0.4 + 0.3 * stream as f32));
    let norm = |by: f32| -> Vec<u8> {
        let row: Vec<u8> =
            (0..HIDDEN).flat_map(|at| bf16::from_f32(by + (at % 97) as f32 / 97.0).to_bits().to_le_bytes()).collect();
        row.repeat(ROWS)
    };
    let mut tables = Vec::new();
    for bytes in [factors(0.7), norm(0.5), factors(1.1), factors(0.3), factors(0.9), norm(0.8)] {
        tables.push(upload(device, bytes).await?);
    }
    let from = upload(device, held).await?;
    let room = Room::new(device)?;
    let (size, wide) = (ROWS * HIDDEN * 2, ROWS * 3 * HIDDEN * 2);
    let (read_rows, u) = (alloc(device, size)?, alloc(device, size)?);
    let mut left: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut report = Vec::new();
    for way in 0..3 {
        let mut us = Vec::new();
        let (to, after) = (upload(device, vec![0; wide]).await?, upload(device, vec![0; size]).await?);
        let mut memory = Memory::empty(device).await?;
        for _ in 0..10 {
            memory = Memory { state: upload(device, start.clone()).await?, tail: upload(device, window.clone()).await? };
            let mut times = Times::new();
            // Three tokens in a row, so that the second reads the state and tail that the first left.
            for _ in 0..3 {
                if way > 0 {
                    let next = (way == 2).then_some((&tables[4], &tables[5]));
                    let ends = Ends { coef: &tables[0], norm: &tables[1], keep: &tables[2], put: &tables[3], next };
                    gdp.block(device, &ends, &memory, &from, &to, &after, &mut times).await?;
                    continue;
                }
                let (coef, by): (RowsWide, RowsHidden) = (tensor(&tables[0])?, tensor(&tables[1])?);
                let (streams, mut out): (RowsWide, RowsHidden) = (tensor(&from)?, tensor(&read_rows)?);
                timed!(times, "read", wide_read_rows16, (&mut *device, &coef, &by, &streams, &mut out));
                gdp.run(device, &room, &memory, &read_rows, &u, &mut times).await?;
                let (keep, put): (RowsWide, RowsWide) = (tensor(&tables[2])?, tensor(&tables[3])?);
                let (streams, u, mut out): (RowsWide, RowsHidden, Written) = (tensor(&from)?, tensor(&u)?, tensor(&to)?);
                timed!(times, "write", wide_write_rows16, (&mut *device, &keep, &put, &streams, &u, &mut out));
                let (coef, by): (RowsWide, RowsHidden) = (tensor(&tables[4])?, tensor(&tables[5])?);
                let (streams, mut out): (RowsWide, RowsHidden) = (tensor(&to)?, tensor(&after)?);
                timed!(times, "read", wide_read_rows16, (&mut *device, &coef, &by, &streams, &mut out));
            }
            us.push(times.spans.iter().map(|(_, us)| us).sum::<f64>() / 3.0);
        }
        us.sort_by(f64::total_cmp);
        let name = ["seven launches", "one launch", "one launch with the next read"][way];
        report.push((format!("us, {name}"), us[us.len() / 2]));
        let mut all = Vec::new();
        for buffer in [&to, &memory.state, &memory.tail, &after] {
            all.push(read(device, buffer).await?);
        }
        left.push(all);
    }
    for (way, name) in [(1, "one launch"), (2, "with the next read")] {
        // Without it the next read's rows stay zero.
        for (what, at) in [("streams", 0), ("state", 1), ("tail", 2), ("next rows", 3)].into_iter().take(way + 2) {
            let (a, b) = (&left[0][at], &left[way][at]);
            report.push((format!("{name}, {what}: bytes that differ"), a.iter().zip(b).filter(|(a, b)| a != b).count() as f64));
            report.push((format!("{name}, {what}: bytes that are not 0"), b.iter().filter(|&&b| b != 0).count() as f64));
        }
    }
    Ok(report)
}

/// The recurrence ten times from the same state: the last time's values, the first time's result, and the median
/// microseconds of times 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let (gdp, window) = Gdp::load(device, &bytes).await?;
    let rows = upload(device, bytes("a.bf16")?).await?;
    // The state: [user, head, value, key] in the file, [user, head, value / 8, key, value % 8] on the chip.
    let file = floats(&bytes("state.f32")?);
    let mut start = Vec::with_capacity(file.len() * 4);
    for chunk in file.chunks_exact(8 * KEY) {
        start.extend((0..8 * KEY).flat_map(|at| chunk[at % 8 * KEY + at / 8].to_le_bytes()));
    }
    let room = Room::new(device)?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let mut us: [Vec<f64>; 4] = Default::default();
    let mut first = Vec::new();
    let mut memory = Memory::empty(device).await?;
    for time in 0..10 {
        memory = Memory { state: upload(device, start.clone()).await?, tail: upload(device, window.clone()).await? };
        let mut times = Times::new();
        gdp.run(device, &room, &memory, &rows, &out, &mut times).await?;
        us.iter_mut().zip(times.spans).for_each(|(us, (_, time))| us.push(time));
        if time == 0 {
            first = read(device, &out).await?;
        }
    }
    let (keys, channels, o, state) = (&room.keys, &room.channels, &room.o, &memory.state);

    // --- against the original model's values ---
    let mut report = Vec::new();
    let want = |name: &str| bytes(name).map(|b| floats(&b));
    let slices = HEADS * Vc::SIZE;
    // Part `part` of `parts` of [Two, slice, part, Round, len] as [user, slice, len].
    let part = |all: &[f32], parts: usize, part: usize, len: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(ROWS * slices * len);
        for user in 0..ROWS {
            for slice in 0..slices {
                let at = (((user % 2 * slices + slice) * parts + part) * 8 + user / 2) * len;
                out.extend_from_slice(&all[at..at + len]);
            }
        }
        out
    };
    let every = |all: Vec<f32>, step: usize, len: usize| -> Vec<f32> {
        all.chunks_exact(step).flat_map(|c| c[..len].to_vec()).collect()
    };
    let k = floats(&read(device, keys).await?);
    compare(&mut report, "q", &every(part(&k, 4, 0, KEY), 8 * KEY, KEY), &want("want_q")?, KEY);
    // [user, head, step, ...] of the file, one step.
    let step = |file: &[f32], step: usize, len: usize| -> Vec<f32> {
        file.chunks_exact(3 * len).flat_map(|c| c[step * len..][..len].to_vec()).collect()
    };
    let c = floats(&read(device, channels).await?);
    let (want_k, want_v, want_beta) = (want("want_k")?, want("want_v")?, want("want_beta")?);
    for s in 0..3 {
        let got = every(part(&k, 4, 1 + s, KEY), 8 * KEY, KEY);
        compare(&mut report, &format!("k{s}"), &got, &step(&want_k, s, KEY), KEY);
        compare(&mut report, &format!("v{s}"), &part(&c, 8, s, 8), &step(&want_v, s, VALUE), VALUE);
        let got = every(part(&c, 8, 4 + s, 8), VALUE, 1);
        compare(&mut report, &format!("beta{s}"), &got, &step(&want_beta, s, 1), HEADS);
    }
    compare(&mut report, "gate", &every(part(&c, 8, 3, 8), VALUE, 1), &want("want_gate")?, HEADS);
    compare(&mut report, "o", &part(&floats(&read(device, o).await?), 1, 0, 8), &want("want_o")?, HEADS * VALUE);
    let got = floats(&read(device, state).await?);
    let mut plainly = Vec::with_capacity(got.len());
    for chunk in got.chunks_exact(8 * KEY) {
        plainly.extend((0..8 * KEY).map(|at| chunk[at % KEY * 8 + at / KEY]));
    }
    compare(&mut report, "state", &plainly, &want("want_state")?, HEADS * VALUE * KEY);
    let last = read(device, &out).await?;
    let got: Vec<f32> = halves(&last).into_iter().map(bf16::to_f32).collect();
    compare(&mut report, "result", &got, &want("want_y")?, HIDDEN);
    let differ = first.chunks_exact(2).zip(last.chunks_exact(2)).filter(|(a, b)| a != b).count();
    report.push(("values of the first result that differ from the last".into(), differ as f64));
    for (what, times) in ["front 1", "front 2", "core", "back"].iter().zip(&mut us) {
        times.remove(0);
        times.sort_by(f64::total_cmp);
        report.push((format!("us, {what}"), times[times.len() / 2]));
    }
    debug_assert_eq!((Hg::SIZE * Hh::SIZE, Round::SIZE * Two::SIZE, Kd::SIZE, Vr::SIZE), (HEADS, ROWS, KEY, 8));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every output lies in exactly one place, d and b in eight.
    #[test]
    fn mistral5_gdp_block_outputs_lie_once() {
        let mut seen = [vec![0; MIXED], vec![0; HEADS * VALUE], vec![0; HEADS], vec![0; HEADS * 3]];
        for at in 0..PARTS * COLS {
            match output(at / COLS, at % COLS) {
                None => (),
                Some(Output::Mixed(i)) => seen[0][i] += 1,
                Some(Output::Gate(i)) => seen[1][i] += 1,
                Some(Output::Decay(i)) => seen[2][i] += 1,
                Some(Output::Beta(i)) => seen[3][i] += 1,
            }
        }
        for (seen, times) in seen.iter().zip([1, 1, 8, 8]) {
            assert!(seen.iter().all(|&n| n == times));
        }
    }
}

#[cfg(test)]
mod eight_tests {
    use super::*;

    #[test]
    fn tables_code_as_value_by_value() {
        for most in [5.7f32, 0.9, 0.013, 1e-5] {
            let values: Vec<u8> = (0..40_000)
                .map(|at| bf16::from_f32(((at * 7919 % 40_009) as f32 / 20_000.0 - 1.0) * most))
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect();
            let (codes, scale) = eights(&values);
            let one_by_one: Vec<u8> = floats_of(&values).into_iter().map(|value| code(value / scale)).collect();
            assert!(codes == one_by_one && most / scale <= 449.0 && most / scale > 223.0, "{most}");
            let plain: Vec<u8> = floats_of(&values).into_iter().map(|value| code(value * 64.0)).collect();
            assert!(sixty_fourths(&values).unwrap() == plain, "{most}");
        }
        let over = [7.5f32, f32::NAN, f32::INFINITY, -8.0];
        assert!(over.iter().all(|value| sixty_fourths(&bf16::from_f32(*value).to_bits().to_le_bytes()).is_err()));
    }
}
