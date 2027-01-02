//! What the server loads for NemoChonk (Mistral 5) Nano (innergate, 2026-12-31): the model on the two chips of
//! `FURIOSA_PAIR` side by side ([`super::mistral5_engine::pair`]), 16 users on either.
//!
//! A call of the scheduler runs nothing. The first chip's thread ([`first`]) decides what is next, a step of all users, a
//! chunk of a pair of prompts on either chip or a user's move to its place, and hands every job to the second chip's
//! ([`second`]) before it does its own part: both do all jobs in the same order, since the chips share the experts. A
//! step's token is the next step's input (greedy only), so the chips step ahead of the calls by a few tokens a user. As
//! with Qwen4's pair ([`super::qwen4_server`]), a call has only users whose token is made ([`ready`]), and a prompt comes
//! without its last token, which follows once the prompt is read.
//!
//! [`super::mistral5_board`] knows who is where and decides.

use super::mistral5_board::{Begin, Board, CHIPS, From, LEAP, PAIRS, Part, Place, ROWS, Turn, USERS, WINDOW, lone};
use super::mistral5_engine::draft::Fed;
use super::mistral5_engine::pair::{Common, Half, Twins, mailed};
use super::mistral5_guess::{DEPTH, SEATS};
use super::mistral5_guide::{Asker, Guide, Guided};
use super::mistral5_prefix::Keep;
use super::mistral5_sample::Sampling;
use super::mistral5_engine::{self as engine, CHUNK, Checkpoint as Files, Reading, block_on, embed, embed_chunk, filling};
use super::mistral5_pair::{Pair, heard};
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
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Rows of a call.
const CALL_ROWS: usize = 4096;
/// How much longer than a normal step one with 1, 2 or 3 guesses takes: 38, 42 and 46 ms against 29 after short prompts, 47, 52
/// and 57 against 39 after 84,000 tokens (2027-01-02). Between the two.
const GUESS_WORTH: [f32; DEPTH - 1] = [1.25, 1.4, 1.53];
/// Tokens of the vocabulary.
const VOCAB: usize = 262_144;
/// Tokens a prompt's rows come in groups of.
const TOKENS: usize = 128;
const _: () = assert!(CHUNK == 2 * ROWS && USERS == engine::USERS && LEAP == DEPTH);

/// What the scheduler counts, in place of the memory, which the chips' threads hold: a page of an attention's pool, or a
/// user's state of a recurrence, rounded up. The bytes are what vLLM makes of the config, a key and a value of 256 in BF16
/// a token, and must be the same; the pools hold them in FP8, with a key of 128 for the indexer.
const BLOCK: usize = 2048;
const PAGE: usize = BLOCK * 256 * 2 * 2;
const ATTENTION: usize = 8;
const RECURRENCES: usize = 32;
/// The pages of an attention's pool, for a chip's users together, 10 MiB for all attentions: two texts of the model's
/// length. The weights take the rest of a chip; the server prints what is free. `NEMO_PAGES` sets another number.
const PAGES: usize = 1100;
/// The pages that are not the scheduler's. It counts all users together, and they may all be long on one chip: so it gets
/// no more than one chip has. Not the filling's page, nor one for every place that steps with nobody in
/// it. A user may take a page more than the scheduler counts, its filling being no whole pages; the blocks for its
/// recurrences, which take none, make up for it.
const KEPT: usize = 1 + CHIPS * USERS;

fn pages() -> usize {
    let least = KEPT + WINDOW / BLOCK + RECURRENCES / ATTENTION;
    std::env::var("NEMO_PAGES").ok().and_then(|pages| pages.parse().ok()).unwrap_or(PAGES).max(least)
}

fn cache() -> CacheSpec {
    let group = |pool, first: usize, kind| Group { pool, layers: first..first + ATTENTION, kind, window: None };
    let mut groups = vec![group(0, 0, Kind::Paged)];
    groups.extend((1..=RECURRENCES / ATTENTION).map(|at| group(1, at * ATTENTION, Kind::State)));
    let pool = Pool { block: BLOCK, bytes: PAGE };
    CacheSpec { pools: vec![pool; 2], groups, blocks: Some(pages() - KEPT) }
}

fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

/// The board, and a bell for its changes.
#[derive(Default)]
struct Shared {
    board: Mutex<Board>,
    changed: Condvar,
    /// Asks the users' grammars.
    asker: OnceLock<Asker>,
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

/// Tells of a new user, or one that starts anew, whose first call brings only what follows `prompt`; see [`Board::introduce`].
/// `guide`: what lets only some tokens come for it, if any.
pub fn introduce(key: u32, prompt: Vec<usize>, how: Option<Sampling>, guide: Option<Box<dyn Guide>>, owner: u64) {
    if let Some(shared) = OPEN.lock().unwrap_or_else(PoisonError::into_inner).clone() {
        let guide = guide.map(Guided::new);
        if let (Some(guide), Some(asker)) = (&guide, shared.asker.get()) {
            asker.ask(guide, None);
        }
        let mut board = shared.lock();
        board.introduce(key, prompt, how, guide);
        board.own(key, owner);
    }
}

/// The scheduler's block numbers for a user's pages, and for the states after them; see [`Board::numbers`].
pub fn numbers(key: u32, pages: &[u32], states: &[u32], every: usize) {
    if let Some(shared) = OPEN.lock().unwrap_or_else(PoisonError::into_inner).clone() {
        shared.lock().numbers(key, pages, states, every);
    }
}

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

/// What came of guesses since the last time somebody asked, for vLLM's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Guessed {
    /// Users' steps that had guesses, and the guesses.
    pub steps: usize,
    pub guesses: usize,
    /// How many of them held, by their place after the step's token.
    pub held: [usize; DEPTH - 1],
}

impl Guessed {
    /// A user's step: of `guesses` the first `held` were right.
    fn note(&mut self, guesses: usize, held: usize) {
        if guesses > 0 {
            (self.steps, self.guesses) = (self.steps + 1, self.guesses + guesses);
            self.held[..held].iter_mut().for_each(|of| *of += 1);
        }
    }
}

static GUESSED: Mutex<Guessed> = Mutex::new(Guessed { steps: 0, guesses: 0, held: [0; DEPTH - 1] });

/// [`Guessed`] of both chips since the last call.
pub fn guessed() -> Guessed {
    std::mem::take(&mut *GUESSED.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The place of a chip's group of users that steps; the prompts' is [`engine::WAITING`].
const STEPS: usize = 0;

/// The users who decode get a step at least so often while prompts are read: between two blocks of a chunk, which takes
/// seconds. `NEMO_STEP_MS` sets other milliseconds.
const STEP_EVERY: Duration = Duration::from_millis(100);

/// A short prompt waits at most so long for others to be read with, while users decode; see [`Board::gathers`]. The user's
/// choice; `NEMO_GATHER_MS` sets other milliseconds, 0 none.
const GATHER: Duration = Duration::from_millis(500);

/// The first chip's thread says at every block whether both step there.
enum Aside {
    Tells(Sender<Option<Arc<Turn>>>),
    Hears(Receiver<Option<Arc<Turn>>>),
}

/// What a step needs besides the chip's part of the model, which a chunk that it interrupts has.
struct Stepper {
    files: Arc<Files>,
    common: Arc<Common>,
    /// Every so many chunks one runs a launch at a time and prints where its time went; every so manieth step prints the
    /// host's work and its waits (`NEMO_SPANS`); 0: none. Both chips must count alike.
    spans: usize,
    tally: Tally,
    aside: Aside,
    /// When the last step began, and how long a chunk may go on after it.
    last: Instant,
    every: Duration,
    /// Guesses at the tokens after the next of each place's user, from its last step with guesses.
    guesses: [Option<[usize; DEPTH - 1]>; USERS],
    /// How many of them are made.
    count: usize,
}

impl Stepper {
    fn step(&mut self, half: &mut Half, tokens: &[usize; USERS], at: &[usize; USERS]) -> io::Result<[usize; USERS]> {
        self.tally.count += 1;
        // The launches stay queued: only the host's work and its waits have times.
        let (started, mut times) = (Instant::now(), Times::queued());
        self.last = started;
        // Whoever stepped with guesses goes back to its place.
        self.guesses = [None; USERS];
        block_on(half.rise(&mut times))?;
        let streams = embed(&self.files, tokens)?;
        let next = block_on(half.step(&self.common, STEPS, streams, at, &mut times, None))?;
        if self.spans != 0 && self.tally.count % self.spans == 0 {
            eprintln!("nemochonk: a step of chip {}, {:.1?}, on the host, ms: {}", half.seat.side, started.elapsed(), sums(times));
        }
        self.tally.steps = (self.tally.steps.0 + 1, self.tally.steps.1 + started.elapsed());
        Ok(next)
    }

    /// A step with guesses for the users in the places that are `here`, and everybody's new tokens.
    fn leap(&mut self, half: &mut Half, tokens: &[usize; USERS], at: &[usize; USERS], here: &[bool; USERS]) -> io::Result<[Vec<usize>; USERS]> {
        self.tally.count += 1;
        let (started, mut times) = (Instant::now(), Times::queued());
        self.last = started;
        let places: Vec<usize> = (0..USERS).filter(|&place| here[place]).collect();
        let fed: Vec<Fed> = places.iter().map(|&place| {
            let guesses = self.guesses[place];
            let mut own = [tokens[place]; DEPTH];
            own[1..].copy_from_slice(&guesses.unwrap_or([tokens[place]; DEPTH - 1]));
            Fed { place, at: at[place], tokens: own, guesses: if guesses.is_some() { self.count } else { 0 }, most: DEPTH }
        }).collect();
        // Who sits and does not step has reached the end of its window.
        half.only(&places);
        let files = self.files.clone();
        // What comes after an end token is the scheduler's to drop, as in the normal step.
        let gained = block_on(half.leap(&self.common, &|tokens| embed(&files, tokens), &fed, |_| false, &mut times))?;
        let mut all: [Vec<usize>; USERS] = Default::default();
        self.guesses = [None; USERS];
        {
            let mut guessed = GUESSED.lock().unwrap_or_else(PoisonError::into_inner);
            fed.iter().zip(&gained).for_each(|(fed, gained)| guessed.note(fed.guesses, gained.tokens.len().saturating_sub(1)));
        }
        for (place, gained) in places.into_iter().zip(gained) {
            self.tally.guessed.1 += gained.tokens.len();
            self.guesses[place] = Some(gained.guesses);
            all[place] = gained.tokens;
        }
        if self.spans != 0 && self.tally.count % self.spans == 0 {
            eprintln!("nemochonk: a step with guesses of chip {}, {:.1?}, on the host, ms: {}", half.seat.side, started.elapsed(), sums(times));
        }
        self.tally.guessed = (self.tally.guessed.0 + 1, self.tally.guessed.1, self.tally.guessed.2 + started.elapsed());
        Ok(all)
    }

    /// Between two blocks of a chunk: users come and go, and all step if it is time. `readings`: of all pairs but the chunk's.
    fn between(&mut self, half: &mut Half, readings: &[Option<Reading>; PAIRS], shared: &Shared) -> io::Result<()> {
        loop {
            let turn = match &self.aside {
                Aside::Tells(to) => {
                    let turn = shared.lock().between(self.last.elapsed() >= self.every).map(Arc::new);
                    to.send(turn.clone()).map_err(|_| other("the second chip's thread has ended"))?;
                    turn
                }
                Aside::Hears(from) => heard(from)?,
            };
            let Some(turn) = turn else { return Ok(()) };
            self.tally.between += u32::from(matches!(*turn, Turn::Step { .. }));
            self.users(half, readings, &turn, shared)?;
        }
    }

    /// Does this chip's part of a `turn` that reads no prompt.
    fn users(&mut self, half: &mut Half, readings: &[Option<Reading>; PAIRS], turn: &Turn, shared: &Shared) -> io::Result<()> {
        let side = half.seat.side;
        match turn {
            Turn::Admit { chip, from, row } if *chip == side => {
                let started = Instant::now();
                self.guesses[*row] = None;
                admit(half, readings, *from, *row)?;
                self.tally.moves = (self.tally.moves.0 + 1, self.tally.moves.1 + started.elapsed());
            }
            Turn::Free(place @ (Place::Row { chip, .. } | Place::Pair { chip, .. })) if *chip == side => {
                if let Place::Row { row, .. } = place {
                    self.guesses[*row] = None;
                }
                free(half, *place);
            }
            Turn::Admit { .. } | Turn::Free(_) | Turn::Drop { .. } | Turn::Read(_) | Turn::Wave { .. } => (),
            Turn::Step { tokens, at, how, guides, here, guess } => {
                (half.stage.how, half.stage.guides) = (how[side], guides[side].clone());
                half.stage.live = here[side];
                if *guess {
                    let all = self.leap(half, &tokens[side], &at[side], &here[side])?;
                    shared.lock().stepped(side, &all);
                    shared.changed.notify_all();
                    return Ok(());
                }
                let next = self.step(half, &tokens[side], &at[side])?;
                if let Some(asker) = shared.asker.get() {
                    guides[side].iter().zip(next).for_each(|(guide, token)| guide.iter().for_each(|guide| asker.ask(guide, Some(token))));
                }
                shared.lock().stepped(side, &next.map(|token| vec![token]));
                shared.changed.notify_all();
            }
        }
        Ok(())
    }
}

/// Gives a user its place among those who step: from its place in a pair, or with no token read.
fn admit(half: &mut Half, readings: &[Option<Reading>; PAIRS], from: Option<(usize, usize)>, row: usize) -> io::Result<()> {
    let reading = match from {
        Some((pair, which)) => Some((readings[pair].as_ref().ok_or_else(|| other("a prompt that nobody read"))?, which)),
        None => None,
    };
    block_on(half.stage.admit(&mut half.seat.chip, reading, STEPS, row))
}

fn free(half: &mut Half, place: Place) {
    match place {
        Place::Row { row, .. } => half.stage.free(STEPS, row),
        Place::Pair { pair, .. } => (0..2).for_each(|which| half.stage.free(engine::WAITING, 2 * pair + which)),
    }
}

/// A chip's part of the model, for its thread, and its pairs of prompts.
struct Side {
    half: Half,
    own: Stepper,
    readings: [Option<Reading>; PAIRS],
    /// The prompts of the pairs that are being read, and their next rows.
    prompts: [([Vec<usize>; 2], usize); PAIRS],
    /// What stays of them.
    keep: [[Keep; 2]; PAIRS],
    log: bool,
    shown: Instant,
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

impl Side {
    fn begin(&mut self, pair: usize, begin: Begin) -> io::Result<()> {
        let Begin { prompts, from, keep } = begin;
        let started = Instant::now();
        let Half { seat, stage } = &mut self.half;
        let mut reading = block_on(stage.begin_waiting(&mut seat.chip, pair, filling([prompts[0].len(), prompts[1].len()])))?;
        let mut next = 0;
        if let Some(From { rows, pages, texts, state }) = from {
            // The board says so, and the chip has done all its jobs before.
            if stage.pages.found(&pages, &texts) != pages.len() {
                return Err(other(format!("chip {} lacks pages of a text that it should have", seat.side)));
            }
            // The other chip may still be about to save it.
            let state = state.wait(Duration::from_secs(60)).ok_or_else(|| other("a text's state did not come"))?;
            next = rows;
            block_on(stage.resume(&mut seat.chip, &mut reading, 0, next, &state, &pages))?;
            if self.log {
                eprintln!("nemochonk: chip {} goes on after {next} of {} tokens, {:.1?}", seat.side, prompts[0].len(), started.elapsed());
            }
        }
        reading.marks = keep.iter().enumerate().flat_map(|(which, keep)| keep.states.iter().map(move |state| (which, state.0))).collect();
        (self.prompts[pair], self.keep[pair]) = ((prompts, next), keep);
        self.readings[pair] = Some(reading);
        Ok(())
    }

    /// Two prompts of which nothing stays, from their start.
    fn begin_new(&mut self, pair: usize, prompts: [Vec<usize>; 2]) -> io::Result<()> {
        self.begin(pair, Begin { prompts, from: None, keep: Default::default() })
    }

    /// Keeps what the board counts on of the rows of `pair` after the first `from`, which have just been read; as a wave with
    /// `ahead`, whose chunks' states lie on the host.
    fn stays(&mut self, pair: usize, from: usize, ahead: Option<usize>) -> io::Result<()> {
        let Some(reading) = &self.readings[pair] else { return Ok(()) };
        let side = self.half.seat.side;
        let mut fills = Vec::new();
        for (which, keep) in self.keep[pair].iter().enumerate() {
            let end = reading.done_of(which);
            let within = |rows: usize| (from + 1..=end).contains(&rows);
            for &(end, number, text) in keep.pages.iter().filter(|page| within(page.0)) {
                self.half.stage.pages.keep(engine::WAITING * USERS + 2 * pair + which, (end - 1) / BLOCK, number, text);
            }
            fills.extend(keep.states.iter().filter(|state| within(state.0)).map(|&(rows, .., ref slot)| (which, rows, rows == end, slot)));
        }
        for (which, rows, last, slot) in fills {
            match ahead {
                Some(ahead) if ahead != side => (),
                Some(ahead) => slot.fill(mailed(&self.half, &self.own.common, if rows == from + CHUNK { ahead } else { 1 - ahead })?),
                None if !last => slot.fill(reading.marked(which, rows).ok_or_else(|| other("a chunk went by where a state was wanted"))?),
                None => slot.fill(block_on(self.half.stage.save(&mut self.half.seat.chip, reading, which))?),
            }
        }
        Ok(())
    }

    /// The next rows of `pair`, or only this chip's half of the experts for the other's.
    /// Users decode in between if `shared` has them.
    fn chunk(&mut self, pair: Option<usize>, shared: Option<&Shared>) -> io::Result<()> {
        let (started, stepped) = (Instant::now(), self.own.tally.steps.1 + self.own.tally.moves.1);
        self.own.tally.count += 1;
        let (mut own, mut from) = (None, 0);
        if let Some(pair) = pair {
            let (prompts, next) = &mut self.prompts[pair];
            from = *next;
            let streams = embed_chunk(&self.own.files, [&prompts[0], &prompts[1]], *next, CHUNK / 2 / TOKENS)?;
            let lengths = [prompts[0].len(), prompts[1].len()];
            let end = *next + if lone(lengths) { 2 * ROWS } else { ROWS };
            // The prompts' own tokens, neither filling nor places without a prompt.
            self.own.tally.tokens += lengths.map(|length| end.min(length) - length.min(*next)).iter().sum::<usize>();
            *next = end;
            own = Some((self.readings[pair].take().ok_or_else(|| other("a chunk of no prompt"))?, streams));
        }
        let alone = self.own.spans != 0 && self.own.tally.count % self.own.spans == 0;
        let mut times = if alone { Times::new() } else { Times::queued() };
        let common = self.own.common.clone();
        let mut between = |half: &mut Half, _: &Common| shared.map_or(Ok(()), |shared| self.own.between(half, &self.readings, shared));
        let now = own.as_mut().map(|(reading, streams)| (reading, std::mem::take(streams)));
        block_on(self.half.read(&common, now, false, &mut between, &mut times))?;
        if let (Some(pair), Some((reading, _))) = (pair, own) {
            self.readings[pair] = Some(reading);
            self.stays(pair, from, None)?;
        }
        if alone {
            eprintln!("nemochonk: a chunk of chip {}, {:.1?} a launch at a time, ms: {}", self.half.seat.side, started.elapsed(), sums(times));
        }
        self.own.tally.chunks = (self.own.tally.chunks.0 + 1, self.own.tally.chunks.1 + started.elapsed().saturating_sub(self.own.tally.steps.1 + self.own.tally.moves.1 - stepped));
        Ok(())
    }

    /// This chip's of two chunks of the lone prompt in `pair`: the next, or the one after it unless this chip is ahead.
    fn wave(&mut self, pair: usize, ahead: usize, shared: Option<&Shared>) -> io::Result<()> {
        let (started, stepped) = (Instant::now(), self.own.tally.steps.1 + self.own.tally.moves.1);
        self.own.tally.count += 1;
        let (prompts, next) = &mut self.prompts[pair];
        let (from, end) = (*next, filling([prompts[0].len(), 0]).rows);
        let counts = [CHUNK.min(end - from), CHUNK.min(end.saturating_sub(from + CHUNK))];
        let first = from + if self.half.seat.side == ahead { 0 } else { CHUNK };
        let streams = embed_chunk(&self.own.files, [&prompts[0], &[]], first, CHUNK / 2 / TOKENS)?;
        *next += counts[0] + counts[1];
        let own = CHUNK.min(end.saturating_sub(first));
        self.own.tally.tokens += own.min(prompts[0].len().saturating_sub(first));
        let alone = self.own.spans != 0 && self.own.tally.count % self.own.spans == 0;
        let mut times = if alone { Times::new() } else { Times::queued() };
        let mut reading = self.readings[pair].take().ok_or_else(|| other("a chunk of no prompt"))?;
        let common = self.own.common.clone();
        let mut between = |half: &mut Half, _: &Common| shared.map_or(Ok(()), |shared| self.own.between(half, &self.readings, shared));
        block_on(self.half.wave(&common, &mut reading, streams, ahead, counts, false, &mut between, &mut times))?;
        self.readings[pair] = Some(reading);
        self.stays(pair, from, Some(ahead))?;
        if alone {
            eprintln!("nemochonk: two chunks of a text, chip {}, {:.1?} a launch at a time, ms: {}", self.half.seat.side, started.elapsed(), sums(times));
        }
        self.own.tally.chunks = (self.own.tally.chunks.0 + 1, self.own.tally.chunks.1 + started.elapsed().saturating_sub(self.own.tally.steps.1 + self.own.tally.moves.1 - stepped));
        Ok(())
    }

    /// Does this chip's part of `turn`.
    fn act(&mut self, turn: &Turn, shared: &Shared) -> io::Result<()> {
        let side = self.half.seat.side;
        match turn {
            Turn::Read(parts) => {
                if let Some(Part { pair, begin: Some(begin) }) = &parts[side] {
                    self.begin(*pair, begin.clone())?;
                }
                self.chunk(parts[side].as_ref().map(|part| part.pair), Some(shared))?;
            }
            Turn::Wave { ahead, pairs, begin } => {
                if let Some(begin) = begin {
                    self.begin(pairs[side], begin.clone())?;
                }
                self.wave(pairs[side], *ahead, Some(shared))?;
            }
            Turn::Drop { chip, number } => {
                if *chip == side {
                    self.half.stage.pages.forget(*number);
                }
            }
            _ => self.own.users(&mut self.half, &self.readings, turn, shared)?,
        }
        if self.log {
            self.own.tally.show(side, self.half.seat.chip.memory().usage().available >> 20, &mut self.shown);
        }
        Ok(())
    }

    /// The first runs of every kernel, whose results nobody uses: both chips must do the same.
    fn warm(&mut self) -> io::Result<()> {
        // More than a launch's entries of any kernel.
        const FAR: usize = 20 * BLOCK;
        for far in [0, FAR] {
            self.begin_new(0, [vec![1; TOKENS], vec![1; TOKENS]])?;
            if let Some(reading) = &mut self.readings[0] {
                // As if in the middle of long texts: what chooses among their tokens.
                reading.skip(far);
            }
            self.chunk(Some(0), None)?;
            admit(&mut self.half, &self.readings, Some((0, 0)), 0)?;
            let mut at = [0; USERS];
            at[0] = if far == 0 { 0 } else { far + TOKENS };
            self.own.step(&mut self.half, &[1; USERS], &at)?;
            if self.half.stage.drafts() {
                // Into both parts of the pools, with and without guesses, and home again; then from home, one user and four.
                for users in [1, SEATS] {
                    let here = std::array::from_fn(|row| row < users);
                    for turn in 1..=3 {
                        let at = at.map(|at| at + turn * DEPTH);
                        self.own.leap(&mut self.half, &[1; USERS], &at, &here)?;
                    }
                    block_on(self.half.rise(&mut Times::queued()))?;
                }
            }
            (0..USERS).for_each(|row| free(&mut self.half, Place::Row { chip: 0, row }));
            free(&mut self.half, Place::Pair { chip: 0, pair: 0 });
        }
        // Either chip alone.
        for side in 0..CHIPS {
            let own = side == self.half.seat.side;
            if own {
                self.begin_new(0, [vec![1; 2 * TOKENS], vec![]])?;
            }
            self.chunk(own.then_some(0), None)?;
            free(&mut self.half, Place::Pair { chip: side, pair: 0 });
        }
        // Both chips with one text, as if from its start and from the middle of a long one.
        for far in [0, FAR] {
            self.begin_new(0, [vec![1; 2 * CHUNK], vec![]])?;
            if let Some(reading) = &mut self.readings[0] {
                reading.skip(far);
            }
            self.wave(0, 0, None)?;
            free(&mut self.half, Place::Pair { chip: 0, pair: 0 });
        }
        Ok(())
    }
}

/// Fails the server when a chip's thread ends, however it does.
struct Ending(Arc<Shared>);

impl Drop for Ending {
    fn drop(&mut self) {
        self.0.fail("a chip's thread ended".into());
    }
}

/// What a chip did, for `NEMO_LOG`.
#[derive(Default)]
struct Tally {
    steps: (u32, Duration),
    /// Steps with guesses, and the tokens of them.
    guessed: (u32, usize, Duration),
    chunks: (u32, Duration),
    /// Of the prompts in the chunks.
    tokens: usize,
    /// Of the steps, those in the middle of a chunk.
    between: u32,
    moves: (u32, Duration),
    waits: Duration,
    /// Steps and chunks since the start.
    count: usize,
}

impl Tally {
    /// Prints it every five seconds, and starts anew.
    fn show(&mut self, side: usize, free: usize, shown: &mut Instant) {
        if shown.elapsed() > Duration::from_secs(5) {
            let t = std::mem::replace(self, Self { count: self.count, ..Self::default() });
            eprintln!(
                "nemochonk: chip {side} in {:.1?}: {} steps in {:.1?} ({} within chunks), {} with guesses of {} tokens in {:.1?}, {} chunks of {} tokens in {:.1?}, {} moves in {:.1?}, waited {:.1?}, {free} MiB free",
                shown.elapsed(), t.steps.0, t.steps.1, t.between, t.guessed.0, t.guessed.1, t.guessed.2, t.chunks.0, t.tokens, t.chunks.1, t.moves.0, t.moves.1, t.waits
            );
            *shown = Instant::now();
        }
    }
}

/// The first chip's thread.
fn first(mut side: Side, shared: &Arc<Shared>, jobs: &Sender<Arc<Turn>>) -> io::Result<()> {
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
                board = match board.gathers() {
                    // Time passing is a change too.
                    Some(rest) => shared.changed.wait_timeout(board, rest).unwrap_or_else(PoisonError::into_inner).0,
                    None => shared.changed.wait(board).unwrap_or_else(PoisonError::into_inner),
                };
            }
        };
        side.own.tally.waits += started.elapsed();
        let turn = Arc::new(turn);
        jobs.send(turn.clone()).map_err(|_| other("the second chip's thread has ended"))?;
        side.act(&turn, shared)?;
        if matches!(*turn, Turn::Read(_) | Turn::Wave { .. }) {
            // Prompts may be whole.
            shared.changed.notify_all();
        }
    }
}

/// The second chip's thread.
fn second(mut side: Side, shared: &Shared, jobs: &Receiver<Arc<Turn>>) -> io::Result<()> {
    loop {
        let started = Instant::now();
        let Ok(turn) = jobs.recv() else { return Ok(()) };
        side.own.tally.waits += started.elapsed();
        side.act(&turn, shared)?;
    }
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
        // How many tokens a step guesses for the next one; 0: no draft layer. The plugin sets it from vLLM's
        // `--speculative-config` (innergate_opt_vllm.mistral5_config.guess_ahead).
        let count = std::env::var("NEMO_GUESS_TOKENS").ok().and_then(|count| count.parse().ok()).unwrap_or(0).min(DEPTH - 1);
        let mut twins = Twins::load_on(Pair::beside(device, [one, two])?, &files, pages())?;
        if count > 0 {
            twins.load_draft(&files, count)?;
        }
        let spans = std::env::var("NEMO_SPANS").ok().and_then(|spans| spans.parse().ok()).unwrap_or(0);
        let (halves, common) = twins.split();
        let (files, common) = (Arc::new(files), Arc::new(common));
        let every = std::env::var("NEMO_STEP_MS").ok().and_then(|ms| ms.parse().ok()).map_or(STEP_EVERY, Duration::from_millis);
        let (tells, hears) = channel();
        let mut asides = [Aside::Tells(tells), Aside::Hears(hears)].into_iter();
        let side = |half| Side {
            half,
            own: Stepper {
                files: files.clone(),
                common: common.clone(),
                spans,
                tally: Tally::default(),
                aside: asides.next().expect("one a chip"),
                last: Instant::now(),
                every,
                guesses: [None; USERS],
                count,
            },
            readings: Default::default(),
            prompts: Default::default(),
            keep: Default::default(),
            log: std::env::var_os("NEMO_LOG").is_some(),
            shown: Instant::now(),
        };
        let mut sides = halves.map(side);
        let free = |sides: &[Side; CHIPS]| {
            sides.each_ref().map(|side| side.half.seat.chip.memory().usage()).map(|free| (free.available >> 20, free.largest >> 20))
        };
        eprintln!("nemochonk: {} pages a chip; free on the chips, and in one piece, MiB: {:?}", pages(), free(&sides));
        // A process may get a kernel's first run wrong.
        let started = Instant::now();
        let warm = |side: &mut Side| (0..2).try_for_each(|_| side.warm());
        let [first_side, second_side] = &mut sides;
        std::thread::scope(|scope| {
            let second = scope.spawn(|| warm(second_side));
            warm(first_side).and(second.join().unwrap_or_else(|_| Err(other("the second chip's first runs panicked"))))
        })?;
        eprintln!("nemochonk: chips {one} and {two} side by side, {} users, warm in {:.1?}, free {:?}", CHIPS * USERS, started.elapsed(), free(&sides));

        // The first runs' were nobody's.
        guessed();
        let shared = Arc::new(Shared::default());
        shared.lock().pages = pages();
        shared.lock().guesses = if count > 0 { SEATS } else { 0 };
        // What a step with guesses must bring a user to take less time than normal steps: `NEMO_GUESS_WORTH`, 0 for always.
        let worth = std::env::var("NEMO_GUESS_WORTH").ok().and_then(|worth| worth.parse().ok());
        shared.lock().worth = worth.unwrap_or(GUESS_WORTH[count.max(1) - 1]);
        shared.lock().ends = std::env::var("NEMO_ENDS").map_or(true, |ends| ends != "0");
        let gather = std::env::var("NEMO_GATHER_MS").ok().and_then(|ms| ms.parse().ok());
        shared.lock().gather = gather.map_or(GATHER, Duration::from_millis);
        // A weak one: the thread ends with the server.
        let bell = Arc::downgrade(&shared);
        let asker = Asker::start(VOCAB, move || {
            if let Some(shared) = bell.upgrade() {
                // Whoever looks at the board now will see the answer, or hear the bell.
                drop(shared.lock());
                shared.changed.notify_all();
            }
        })?;
        let _ = shared.asker.set(asker);
        let (jobs, to_do) = channel();
        let (one, two) = (shared.clone(), shared.clone());
        let [first_side, second_side] = sides;
        let named = |name: &str| std::thread::Builder::new().name(name.into());
        let threads = vec![
            named("nemo-chip-1").spawn(move || {
                let _ending = Ending(one.clone());
                if let Err(error) = first(first_side, &one, &jobs) {
                    eprintln!("nemochonk: the first chip failed: {error}");
                    one.fail(error.to_string());
                }
            })?,
            named("nemo-chip-2").spawn(move || {
                let _ending = Ending(two.clone());
                if let Err(error) = second(second_side, &two, &to_do) {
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
        assert!(PAGES - KEPT >= WINDOW / BLOCK + RECURRENCES / ATTENTION);
    }
}
