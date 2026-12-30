//! What the server loads for NemoChonk (Mistral 5) Nano (innergate, 2026-12-30): the model's halves on the two chips of
//! `FURIOSA_PAIR`, up to 32 users in two groups of 16, one group on either chip at a time.
//!
//! A call of the scheduler runs nothing. The first chip's thread ([`first`]) decides what is next, a step of a group, a
//! chunk of two prompts or a user's move to its place, and hands every job on to the second chip's ([`second`]), which
//! does the same jobs in the same order. A step's token is the next step's input (greedy only), so the chips step ahead of
//! the calls by a few tokens a user. As with Qwen4's pair ([`super::qwen4_server`]), a call has only users whose token is
//! made ([`ready`]), and a prompt comes without its last token, which follows once the prompt is read.
//!
//! [`super::mistral5_board`] knows who is where and decides.

use super::mistral5_board::{Board, GROUPS, PAIRS, Place, ROWS, Turn, USERS, WINDOW};
use super::mistral5_engine::{self as engine, CHUNK, Checkpoint as Files, Reading, Stage, block_on, embed, embed_chunk, embed_prompts, filling};
use super::mistral5_gdp_block::Times;
use super::qwen4_engine::{Given, TOKEN_BYTES};
use super::{Batch, CacheSpec, Decoder, Group, Kind, Limits, Output, Pool, Rows};
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::convert::Infallible;
use std::io;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Rows of a call.
const CALL_ROWS: usize = 4096;
/// Tokens a prompt's rows come in groups of.
const TOKENS: usize = 128;
const _: () = assert!(CHUNK == 2 * ROWS && USERS == engine::USERS && GROUPS == engine::GROUPS);

/// What the scheduler counts, in place of the memory, which the chips' threads hold: a page of an attention's pool, or a
/// user's state of a recurrence, rounded up. The bytes are what vLLM makes of the config, a key and a value of 256 in BF16
/// a token, and must be the same; the pools hold them in FP8, with a key of 128 for the indexer.
const BLOCK: usize = 2048;
const PAGE: usize = BLOCK * 256 * 2 * 2;
const ATTENTION: usize = 8;
const RECURRENCES: usize = 32;
/// The pages of an attention's pool, for all users together, 5 MiB a chip each: six texts of the model's length. With 0.5 GiB
/// of pages the chips had 20 and 18.5 GiB left (2026-12-30); these take 15.6.
const PAGES: usize = 3200;
/// What the scheduler may give out: not the filling's page, nor one for every place that steps with nobody in it. A user
/// may take a page more than the scheduler counts, its filling being no whole pages; the blocks for its recurrences, which
/// take none, make up for it.
const BLOCKS: usize = PAGES - 1 - GROUPS * USERS;

fn cache() -> CacheSpec {
    let group = |pool, first: usize, kind| Group { pool, layers: first..first + ATTENTION, kind, window: None };
    let mut groups = vec![group(0, 0, Kind::Paged)];
    groups.extend((1..=RECURRENCES / ATTENTION).map(|at| group(1, at * ATTENTION, Kind::State)));
    let pool = Pool { block: BLOCK, bytes: PAGE };
    CacheSpec { pools: vec![pool; 2], groups, blocks: Some(BLOCKS) }
}

fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

/// The board, and a bell for its changes.
#[derive(Default)]
struct Shared {
    board: Mutex<Board>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Board> {
        self.board.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until `ready` answers.
    fn wait<T>(&self, mut ready: impl FnMut(&mut Board) -> Option<T>) -> io::Result<T> {
        let mut board = self.lock();
        loop {
            if let Some(why) = &board.failed {
                return Err(other(why));
            }
            if let Some(answer) = ready(&mut board) {
                return Ok(answer);
            }
            board = self.changed.wait(board).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn fail(&self, why: String) {
        self.lock().failed.get_or_insert(why);
        self.changed.notify_all();
    }
}

/// The open server, for the scheduler.
static OPEN: Mutex<Option<Arc<Shared>>> = Mutex::new(None);

/// Whether each of the users `keys` can be in a call that does not wait. With none ready, waits up to `patience` for the
/// first. `keys` are all the users the scheduler runs: the others are dropped. `last`: those of whose prompt one token is
/// missing.
pub fn ready(keys: &[u32], last: &[bool], patience: Duration) -> Vec<bool> {
    let Some(shared) = OPEN.lock().unwrap_or_else(PoisonError::into_inner).clone() else {
        return vec![true; keys.len()];
    };
    let end = Instant::now() + patience;
    let mut board = shared.lock();
    let ended: Vec<u32> = board.users.keys().copied().filter(|key| !keys.contains(key)).collect();
    ended.into_iter().for_each(|key| board.leave(key));
    let mut told = false;
    loop {
        let ready: Vec<bool> = keys.iter().zip(last).map(|(&key, &last)| board.ready(key, last)).collect();
        if !told {
            // Places are free, or prompts whole.
            shared.changed.notify_all();
            told = true;
        }
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() || ready.contains(&true) {
            return ready;
        }
        board = shared.changed.wait_timeout(board, left).unwrap_or_else(PoisonError::into_inner).0;
    }
}

/// A job as the second chip gets it, the streams as the first chip left them.
enum Job {
    Admit { from: Option<(usize, usize)>, group: usize, row: usize },
    Step { group: usize, at: [usize; USERS], streams: Vec<u8> },
    Begin { pair: usize, fill: [usize; 2] },
    Chunk { pair: usize, streams: Vec<u8> },
    Free(Place),
}

/// A chip's half of the model and its pairs of prompts.
struct Half {
    device: Device,
    stage: Stage,
    readings: [Option<Reading>; PAIRS],
    /// Every so many chunks one runs a launch at a time and prints where its time went, and so does every so manieth
    /// step (`NEMO_SPANS`); 0: none.
    spans: usize,
    chunks: usize,
    steps: usize,
}

/// How often everything was done and how long it took, the longest first.
fn sums(times: Times) -> String {
    let mut sums: Vec<(&str, usize, f64)> = Vec::new();
    for (name, us) in times.spans {
        match sums.iter_mut().find(|sum| sum.0 == name) {
            Some(sum) => (sum.1, sum.2) = (sum.1 + 1, sum.2 + us),
            None => sums.push((name, 1, us)),
        }
    }
    sums.sort_by(|a, b| b.2.total_cmp(&a.2));
    sums.iter().map(|(name, times, us)| format!("{name} {times}x {:.1}", us / 1e3)).collect::<Vec<_>>().join(", ")
}

impl Half {
    fn admit(&mut self, from: Option<(usize, usize)>, group: usize, row: usize) -> io::Result<()> {
        let reading = match from {
            Some((pair, which)) => {
                Some((self.readings[pair].as_ref().ok_or_else(|| other("a prompt that nobody read"))?, which))
            }
            None => None,
        };
        block_on(self.stage.admit(&mut self.device, reading, group, row))
    }

    fn begin(&mut self, pair: usize, fill: [usize; 2]) -> io::Result<()> {
        self.readings[pair] = Some(block_on(self.stage.begin_waiting(&mut self.device, pair, fill))?);
        Ok(())
    }

    fn free(&mut self, place: Place) {
        match place {
            Place::Row { group, row } => self.stage.free(group, row),
            Place::Pair(pair) => (0..2).for_each(|which| self.stage.free(engine::WAITING, 2 * pair + which)),
        }
    }

    fn chunk(&mut self, pair: usize, streams: Vec<u8>) -> io::Result<Vec<u8>> {
        let reading = self.readings[pair].as_mut().ok_or_else(|| other("a chunk of no prompt"))?;
        self.chunks += 1;
        if self.spans == 0 || self.chunks % self.spans != 0 {
            return block_on(self.stage.read(&mut self.device, reading, streams, &mut Times::queued()));
        }
        let (started, mut times) = (Instant::now(), Times::new());
        let out = block_on(self.stage.read(&mut self.device, reading, streams, &mut times))?;
        eprintln!("nemochonk: chunk {} of a chip, {:.1?} a launch at a time, ms: {}", self.chunks, started.elapsed(), sums(times));
        Ok(out)
    }

    fn step(&mut self, group: usize, at: &[usize; USERS], streams: Vec<u8>) -> io::Result<Vec<u8>> {
        self.steps += 1;
        // The launches stay queued: only the host's work and its waits have times.
        let (started, mut times) = (Instant::now(), Times::queued());
        let out = block_on(self.stage.run(&mut self.device, group, streams, at, &mut times, None))?;
        if self.spans != 0 && self.steps % self.spans == 0 {
            eprintln!("nemochonk: step {} of a chip, {:.1?}, on the host, ms: {}", self.steps, started.elapsed(), sums(times));
        }
        Ok(out)
    }

    /// The first runs of every kernel, whose results nobody uses.
    fn warm(&mut self, streams: Vec<u8>, step: Vec<u8>) -> io::Result<(Vec<u8>, Vec<u8>)> {
        self.begin(0, [0; 2])?;
        let streams = self.chunk(0, streams)?;
        self.admit(Some((0, 0)), 0, 0)?;
        let step = self.step(0, &[0; USERS], step)?;
        self.free(Place::Row { group: 0, row: 0 });
        self.free(Place::Pair(0));
        Ok((streams, step))
    }

    /// The same as if in the middle of long texts: what chooses among their tokens.
    fn warm_long(&mut self, streams: Vec<u8>, step: Vec<u8>) -> io::Result<(Vec<u8>, Vec<u8>)> {
        // More than a launch's entries of any kernel.
        const FAR: usize = 20 * BLOCK;
        self.begin(0, [0; 2])?;
        if let Some(reading) = &mut self.readings[0] {
            reading.done = FAR;
        }
        let streams = self.chunk(0, streams)?;
        self.admit(Some((0, 0)), 0, 0)?;
        let mut at = [0; USERS];
        at[0] = FAR + TOKENS;
        let step = self.step(0, &at, step)?;
        (0..USERS).for_each(|row| self.free(Place::Row { group: 0, row }));
        self.free(Place::Pair(0));
        Ok((streams, step))
    }
}

/// Fails the server when a chip's thread ends, however it does.
struct Ending(Arc<Shared>);

impl Drop for Ending {
    fn drop(&mut self) {
        self.0.fail("a chip's thread ended".into());
    }
}

/// What the first chip did, for `NEMO_LOG`.
#[derive(Default)]
struct Tally {
    steps: (u32, usize, Duration),
    chunks: (u32, usize, Duration),
    moves: (u32, Duration),
    waits: Duration,
    /// The first chip's wait for room among the second's jobs.
    handing: Duration,
}

/// The first chip's thread.
fn first(mut half: Half, files: &Files, shared: &Arc<Shared>, jobs: &SyncSender<Job>) -> io::Result<()> {
    let log = std::env::var_os("NEMO_LOG").is_some();
    let (mut tally, mut shown) = (Tally::default(), Instant::now());
    // The prompts of the pairs that are being read, and their next rows.
    let mut prompts: [([Vec<usize>; 2], usize); PAIRS] = Default::default();
    let gone = |_| other("the second chip's thread has ended");
    shared.lock().patient = true;
    loop {
        let started = Instant::now();
        let turn = {
            let mut board = shared.lock();
            loop {
                if board.closing || board.failed.is_some() {
                    return Ok(());
                }
                if let Some(turn) = board.turn() {
                    break turn;
                }
                board = match board.waits {
                    Some(end) => {
                        let left = end.saturating_duration_since(Instant::now());
                        shared.changed.wait_timeout(board, left).unwrap_or_else(PoisonError::into_inner).0
                    }
                    None => shared.changed.wait(board).unwrap_or_else(PoisonError::into_inner),
                };
            }
        };
        tally.waits += started.elapsed();
        let started = Instant::now();
        let mut read = |half: &mut Half, (prompts, next): &mut ([Vec<usize>; 2], usize), pair: usize| -> io::Result<()> {
            let streams = embed_chunk(files, [&prompts[0], &prompts[1]], *next, CHUNK / 2 / TOKENS)?;
            *next += ROWS;
            let rows = streams.len();
            let streams = half.chunk(pair, streams)?;
            tally.chunks = (tally.chunks.0 + 1, tally.chunks.1 + rows, tally.chunks.2 + started.elapsed());
            let handing = Instant::now();
            jobs.send(Job::Chunk { pair, streams }).map_err(gone)?;
            tally.handing += handing.elapsed();
            shared.changed.notify_all();
            Ok(())
        };
        match turn {
            Turn::Admit { from, group, row } => {
                half.admit(from, group, row)?;
                jobs.send(Job::Admit { from, group, row }).map_err(gone)?;
                tally.moves = (tally.moves.0 + 1, tally.moves.1 + started.elapsed());
            }
            Turn::Step { group, tokens, at } => {
                let streams = half.step(group, &at, embed(files, &tokens)?)?;
                tally.steps = (tally.steps.0 + 1, tally.steps.1 + USERS, tally.steps.2 + started.elapsed());
                let handing = Instant::now();
                jobs.send(Job::Step { group, at, streams }).map_err(gone)?;
                tally.handing += handing.elapsed();
            }
            Turn::Begin { pair, prompts: new } => {
                let fill = filling([new[0].len(), new[1].len()]);
                prompts[pair] = (new, 0);
                half.begin(pair, fill)?;
                jobs.send(Job::Begin { pair, fill }).map_err(gone)?;
                read(&mut half, &mut prompts[pair], pair)?;
            }
            Turn::Chunk { pair } => read(&mut half, &mut prompts[pair], pair)?,
            Turn::Free(place) => {
                half.free(place);
                jobs.send(Job::Free(place)).map_err(gone)?;
            }
        }
        if log {
            tally.show("first", &mut shown);
        }
    }
}

impl Tally {
    /// Prints it every five seconds, and starts anew.
    fn show(&mut self, chip: &str, shown: &mut Instant) {
        if shown.elapsed() > Duration::from_secs(5) {
            let t = std::mem::take(self);
            eprintln!(
                "nemochonk: {chip} chip in {:.1?}: {} steps in {:.1?}, {} chunks of {} rows in {:.1?}, {} moves in {:.1?}, waited {:.1?}, for the other chip {:.1?}",
                shown.elapsed(), t.steps.0, t.steps.2, t.chunks.0, t.chunks.1 / ROW, t.chunks.2, t.moves.0, t.moves.1, t.waits, t.handing
            );
            *shown = Instant::now();
        }
    }
}

/// The bytes of a token's three streams.
const ROW: usize = 3 * 3072 * 2;

/// The second chip's thread.
fn second(mut half: Half, shared: &Shared, jobs: Receiver<Job>) -> io::Result<()> {
    let log = std::env::var_os("NEMO_LOG").is_some();
    let (mut tally, mut shown, mut ended) = (Tally::default(), Instant::now(), Instant::now());
    for job in jobs {
        let started = Instant::now();
        tally.waits += started - ended;
        match job {
            Job::Admit { from, group, row } => {
                half.admit(from, group, row)?;
                tally.moves = (tally.moves.0 + 1, tally.moves.1 + started.elapsed());
            }
            Job::Begin { pair, fill } => half.begin(pair, fill)?,
            Job::Free(place) => half.free(place),
            Job::Chunk { pair, streams } => {
                let size = streams.len();
                half.chunk(pair, streams)?;
                shared.lock().chunked();
                shared.changed.notify_all();
                tally.chunks = (tally.chunks.0 + 1, tally.chunks.1 + size, tally.chunks.2 + started.elapsed());
            }
            Job::Step { group, at, streams } => {
                half.step(group, &at, streams)?;
                let tokens = block_on(half.stage.best(&mut half.device, &mut Times::queued()))?;
                shared.lock().stepped(group, &tokens);
                shared.changed.notify_all();
                tally.steps = (tally.steps.0 + 1, tally.steps.1 + USERS, tally.steps.2 + started.elapsed());
            }
        }
        ended = Instant::now();
        if log {
            tally.show("second", &mut shown);
        }
    }
    Ok(())
}

pub struct Server {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Implements for Server {
    const SIZE: &'static str = "95B-A7B";
    const CLASS: Class = Class { family: "mistral5", name: "ForCausalLM" };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        let config = source.config();
        for (name, value) in [("hidden_size", 3072), ("num_hidden_layers", ATTENTION + RECURRENCES), ("vocab_size", 262_144)] {
            if config[name].as_u64() != Some(value as u64) {
                let reason = format!("{}, and only {value} is served", config[name]);
                return Err(LoadError::Unsupported { name: format!("config.json:{name}"), reason });
            }
        }
        Ok("")
    }
}

impl<'a> Load<&'a Checkpoint> for Server {
    fn load(context: &mut Context<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        let folder = checkpoint.directory().to_path_buf();
        Self::start(context.device(), &folder).map_err(|error| LoadError::InvalidData {
            name: folder.display().to_string(),
            reason: error.to_string(),
        })
    }
}

impl Server {
    fn start(device: &mut Device, folder: &std::path::Path) -> io::Result<Self> {
        let files = Files::open(folder)?;
        let pair = std::env::var("FURIOSA_PAIR").unwrap_or_default();
        let chips: Vec<u8> = pair.split(',').filter_map(|chip| chip.trim().parse().ok()).collect();
        let own = device.placement().clone();
        let &[one, two] = chips.as_slice() else {
            return Err(other("FURIOSA_PAIR must name the two chips, as 4,5"));
        };
        if own.chips != [one] {
            return Err(other(format!("the server runs on {:?}, not on FURIOSA_PAIR's first chip", own.chips)));
        }
        let count = files.blocks()?;
        if count != ATTENTION + RECURRENCES {
            return Err(other(format!("the checkpoint has {count} blocks")));
        }
        let half = |mut device: Device, range| -> io::Result<Half> {
            let stage = block_on(Stage::load(&mut device, &files, range, PAGES))?;
            let spans = std::env::var("NEMO_SPANS").ok().and_then(|spans| spans.parse().ok()).unwrap_or(0);
            Ok(Half { device, stage, readings: Default::default(), spans, chunks: 0, steps: 0 })
        };
        let open = |placement| Device::new(placement).map_err(other);
        // Another handle of the caller's device, for the thread.
        let device = furiosa_opt_rt::twin(|| open(own))?;
        let (lower, upper) = std::thread::scope(|scope| {
            let upper = scope.spawn(|| {
                half(open(furiosa_opt_std::Placement { chips: vec![two], pes: 0..8 })?, count / 2..count)
            });
            let lower = half(device, 0..count / 2);
            (lower, upper.join().unwrap_or_else(|_| Err(other("the second chip's load panicked"))))
        });
        let (mut lower, mut upper) = (lower?, upper?);
        // A process may get a kernel's first run wrong.
        let started = Instant::now();
        for _ in 0..2 {
            let (streams, step) = lower.warm(embed(&files, &[1; 2 * TOKENS])?, embed(&files, &[1; USERS])?)?;
            upper.warm(streams, step)?;
            block_on(upper.stage.best(&mut upper.device, &mut Times::queued()))?;
            let (streams, step) = lower.warm_long(embed(&files, &[1; 2 * TOKENS])?, embed(&files, &[1; USERS])?)?;
            upper.warm_long(streams, step)?;
            block_on(upper.stage.best(&mut upper.device, &mut Times::queued()))?;
        }
        eprintln!("nemochonk: chips {one} and {two}, {} users, warm in {:.1?}", GROUPS * USERS, started.elapsed());

        let shared = Arc::new(Shared::default());
        // Never full: the board gives out few chunks and steps ahead of the second chip, and a user moves once. With room for
        // two jobs, two moves behind a chunk held up the first chip until the second had read it.
        let (jobs, to_do) = sync_channel(256);
        let (one, two) = (shared.clone(), shared.clone());
        let named = |name: &str| std::thread::Builder::new().name(name.into());
        let threads = vec![
            named("nemo-chip-1").spawn(move || {
                let _ending = Ending(one.clone());
                if let Err(error) = first(lower, &files, &one, &jobs) {
                    eprintln!("nemochonk: the first chip failed: {error}");
                    one.fail(error.to_string());
                }
            })?,
            named("nemo-chip-2").spawn(move || {
                let _ending = Ending(two.clone());
                if let Err(error) = second(upper, &two, to_do) {
                    eprintln!("nemochonk: the second chip failed: {error}");
                    two.fail(error.to_string());
                }
            })?,
        ];
        *OPEN.lock().unwrap_or_else(PoisonError::into_inner) = Some(shared.clone());
        Ok(Self { shared, threads })
    }

    /// Hands the tokens of a call to the chips and takes its users' new ones: one for every row of `kept`, in order.
    fn call_tokens(&self, kept: &[usize], sequences: &[Given]) -> io::Result<Vec<i32>> {
        let mut wanted = Vec::with_capacity(kept.len());
        {
            let mut board = self.shared.lock();
            for given in sequences {
                let keep = match kept.iter().filter(|row| given.rows.contains(row)).collect::<Vec<_>>()[..] {
                    [] => false,
                    [&row] if row + 1 == given.rows.end => true,
                    _ => return Err(other("a call takes a token after a request's last row only")),
                };
                let key = given.key()?;
                board.take(key, &given.tokens, given.cached, keep)?;
                if keep {
                    wanted.push((given.rows.end - 1, key));
                }
            }
        }
        self.shared.changed.notify_all();
        let mut tokens = vec![0; kept.len()];
        for (row, key) in wanted {
            let token = self.shared.wait(|board| board.token(key))?;
            tokens[kept.iter().position(|&kept| kept == row).expect("a kept row")] = token;
        }
        // Room for more tokens ahead.
        self.shared.changed.notify_all();
        Ok(tokens)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        *OPEN.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.shared.lock().closing = true;
        self.shared.changed.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

impl Decoder for Server {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Vec<HbmBuffer>;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        Limits { window: WINDOW, rows: CALL_ROWS, prompt_slots: None, cache: cache(), adapters: 0 }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        storage.iter().map(|layer| layer.alias(..).map_err(other)).collect()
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
            let mut read: Vec<Vec<u8>> = sequences.iter().map(|s| vec![0u8; s.tokens.len() * 4]).collect();
            let mut pairs = Vec::with_capacity(read.len());
            for (sequence, bytes) in sequences.iter().zip(&mut read) {
                pairs.push((sequence.tokens.buffer().slice(0, ..).map_err(other)?, bytes.as_mut_slice()));
            }
            device.pdma.to_host(pairs).await.map_err(other)?;
            let token = |b: &[u8]| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            let given: Vec<Given> = (sequences.into_iter().zip(read))
                .map(|(sequence, bytes)| Given {
                    tokens: bytes.chunks_exact(4).map(token).collect(),
                    rows: sequence.rows,
                    cached: sequence.cached,
                    blocks: sequence.blocks,
                })
                .collect();
            let tokens = self.call_tokens(&kept, &given)?;
            // A buffer of its own: the caller reads the rows after later calls have run.
            let mut bytes: Vec<u8> = tokens.iter().flat_map(|token| token.to_le_bytes()).collect();
            bytes.resize(bytes.len().next_multiple_of(TOKEN_BYTES).max(TOKEN_BYTES), 0);
            let mut out = HbmBuffer::alloc(device, bytes.len()).map_err(other)?;
            let whole = out.slice_mut(0, ..).map_err(other)?;
            device.pdma.to_hbm(vec![(&bytes[..], whole)]).await.map_err(other)?;
            Rows::new(&out, 0..kept.len())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_cache_pages_what_the_model_holds() {
        const STATE: usize = 24 * 64 * 128 * 4 + 3 * (24 * 4 * 128 + 24 * 3 * 64) * 4;
        assert!(STATE <= PAGE);
        let cache = cache();
        assert_eq!(cache.slots(), Some(ATTENTION));
        // A text of the model's length fits.
        assert!(BLOCKS >= WINDOW / BLOCK + RECURRENCES / ATTENTION);
    }
}
