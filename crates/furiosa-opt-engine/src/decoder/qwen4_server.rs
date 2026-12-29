//! What the server loads for Qwen4 (innergate): one engine on one chip, or with `QWEN4_SHARE=1` one on each chip of
//! `FURIOSA_PAIR`, whose decode steps share one run of the experts ([`super::qwen4_share`]).
//!
//! With two chips a call of the scheduler does not run anything. Each chip has a thread that steps its own users and
//! runs its own prompts ([`work`]), and a call queues its prompts and takes its users' tokens. A step's token is the
//! next step's input (the server decodes greedily only), so a chip steps on while the scheduler waits for the other
//! chip's prompt: it keeps up to [`FARTHEST`] tokens a user that no call has asked for yet. The tokens a call brings
//! back are checked against the ones it was given.

use super::qwen4_engine::{Given, Qwen4, TOKEN_BYTES};
use super::qwen4_moe::cache_with_blocks;
use super::qwen4_profile as profile;
use super::qwen4_share::{Phase, Share, Turn};
use super::{Batch, Decoder, Limits, Output, Rows};
use crate::residency::block_on;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const SLOTS: usize = super::qwen4_engine::SLOTS;
/// A chip steps while one of its users has fewer tokens than this that no call asked for.
const AHEAD: usize = 24;
/// Users with this many wait for the others.
const FARTHEST: usize = 96;
/// A user who waits inside its prompt for more calls than this was cancelled.
const WAITS: u64 = 4096;
/// Prompt tokens a chip runs between two decode steps.
const PROMPT: usize = 2048;

fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

pub struct Server(Kind);

enum Kind {
    One(Box<Qwen4>),
    Pair(Pair),
}

impl Implements for Server {
    const SIZE: &'static str = "35B-A3B";
    const CLASS: Class = Class { family: "qwen4_moe", name: "ForConditionalGeneration" };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <furiosa_opt_models::models::decoder::hybrid::qwen4_moe::Weights as Implements>::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for Server {
    fn load(context: &mut Context<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        Ok(Self(match super::qwen4_share::sharing() {
            true => Kind::Pair(Pair::start(Qwen4::load_pair(context, checkpoint)?).map_err(|error| {
                LoadError::InvalidData { name: "QWEN4_SHARE".into(), reason: error.to_string() }
            })?),
            false => Kind::One(Box::new(Qwen4::load(context, checkpoint)?)),
        }))
    }
}

/// A user on a chip.
struct User {
    /// Tells a user from the one that had its key before.
    number: u64,
    /// The last token made, the next step's input, and where it goes; `None` while the prompt runs.
    next: Option<(i32, usize)>,
    /// Tokens no call has asked for yet.
    made: VecDeque<i32>,
    /// The last token a call took, and the position a call brings it back with.
    taken: (i32, usize),
    /// Whether the last call had the user.
    live: bool,
    /// The last call that had it.
    seen: u64,
}

/// A piece of a prompt.
struct Piece {
    call: u64,
    user: u64,
    /// Whether the call takes the token after it.
    keep: bool,
    given: Given,
}

#[derive(Default)]
struct State {
    users: HashMap<u32, User>,
    pieces: VecDeque<Piece>,
    /// The calls of the pieces that run now.
    running: Vec<u64>,
    failed: Option<String>,
    closing: bool,
}

#[derive(Default)]
struct Side {
    state: Mutex<State>,
    changed: Condvar,
}

impl Side {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits on `state` until `ready` answers.
    fn wait<T>(&self, mut ready: impl FnMut(&mut State) -> Option<T>) -> io::Result<T> {
        let mut state = self.lock();
        loop {
            if let Some(why) = &state.failed {
                return Err(other(why));
            }
            if let Some(answer) = ready(&mut state) {
                return Ok(answer);
            }
            state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct Pair {
    sides: [Arc<Side>; 2],
    /// Each user's chip.
    chips: Mutex<HashMap<u32, usize>>,
    /// Calls and users so far.
    counts: Mutex<(u64, u64)>,
    threads: Vec<std::thread::JoinHandle<()>>,
    window: usize,
    blocks: usize,
}

impl Pair {
    fn start(engines: [(Device, Qwen4); 2]) -> io::Result<Self> {
        let window = engines[0].1.window();
        // A chip runs ahead of what the scheduler counts, by less than a block a user.
        let blocks = engines.iter().map(|(_, engine)| engine.blocks()).min().expect("two") - 2 * SLOTS;
        let sides: [Arc<Side>; 2] = Default::default();
        let mut threads = Vec::new();
        for (side, (device, engine)) in engines.into_iter().enumerate() {
            let states = sides.clone();
            let run = move || work(side, device, engine, &states);
            threads.push(std::thread::Builder::new().name(format!("qwen4-chip-{side}")).spawn(run)?);
        }
        Ok(Self { sides, chips: Default::default(), counts: Default::default(), threads, window, blocks })
    }

    /// The chip of a new user: the one with fewer users, then the one with fewer prompt tokens to run. A user the last
    /// call did not have ended, unless it waits inside its prompt.
    fn emptier(&self, call: u64) -> usize {
        let load = |side: &Side| {
            let state = side.lock();
            let users = state.users.values().filter(|user| {
                user.live || user.next.is_none() && call - user.seen < WAITS
            }).count();
            (users, state.pieces.iter().map(|piece| piece.given.tokens.len()).sum::<usize>())
        };
        usize::from(load(&self.sides[1]) < load(&self.sides[0]))
    }

    /// Queues the prompts of a call and takes its users' tokens: one for every row of `kept`, in order.
    fn call(&self, kept: &[usize], sequences: Vec<Given>) -> io::Result<Vec<i32>> {
        let mut counts = self.counts.lock().unwrap_or_else(PoisonError::into_inner);
        let mut chips = self.chips.lock().unwrap_or_else(PoisonError::into_inner);
        counts.0 += 1;
        let call = counts.0;
        let mut wanted = Vec::with_capacity(sequences.len());
        for side in &self.sides {
            side.lock().users.values_mut().for_each(|user| user.live = false);
        }
        // The known users first: they count when the new ones choose a chip.
        let (new, known): (Vec<_>, Vec<_>) = sequences.into_iter().partition(|given| given.cached == 0);
        for given in known.into_iter().chain(new) {
            let key = given.key()?;
            let rows = given.rows.clone();
            let keep = match kept.iter().filter(|row| rows.contains(row)).collect::<Vec<_>>()[..] {
                [] => false,
                [&row] if row + 1 == rows.end => true,
                _ => return Err(other("a call takes a token after a request's last row only")),
            };
            if given.cached == 0 {
                for side in &self.sides {
                    let mut state = side.lock();
                    state.users.remove(&key);
                    state.pieces.retain(|piece| !piece.given.key().is_ok_and(|other| other == key));
                }
                let side = self.emptier(call);
                chips.insert(key, side);
                counts.1 += 1;
                let user =
                    User { number: counts.1, next: None, made: VecDeque::new(), taken: (0, 0), live: true, seen: call };
                self.sides[side].lock().users.insert(key, user);
            }
            let side = *chips.get(&key).ok_or_else(|| other("a continued user runs on no chip"))?;
            let mut state = self.sides[side].lock();
            let user = state.users.get_mut(&key).ok_or_else(|| other("a continued user has left its chip"))?;
            (user.live, user.seen) = (true, call);
            if user.next.is_some() {
                let brought = (given.tokens[0] as i32, given.cached);
                if given.tokens.len() != 1 || !keep || brought != user.taken {
                    return Err(other(format!("a user goes on with {brought:?}, not with {:?}", user.taken)));
                }
            } else {
                let user = user.number;
                state.pieces.push_back(Piece { call, user, keep, given });
            }
            drop(state);
            if keep {
                wanted.push((rows.end - 1, side, key));
            }
        }
        self.sides.iter().for_each(|side| side.changed.notify_all());
        // A long prompt's pieces come a call each: the next call waits for the last one's, so the users get their tokens
        // between them.
        for side in &self.sides {
            side.wait(|state| {
                let calls = state.pieces.iter().map(|piece| piece.call).chain(state.running.iter().copied());
                (calls.min().is_none_or(|oldest| oldest >= call)).then_some(())
            })?;
        }
        let mut tokens = vec![0; kept.len()];
        for (row, side, key) in wanted {
            let token = self.sides[side].wait(|state| {
                let user = state.users.get_mut(&key)?;
                let token = user.made.pop_front()?;
                user.taken = (token, user.taken.1 + 1);
                Some(token)
            })?;
            tokens[kept.iter().position(|&k| k == row).expect("a kept row")] = token;
        }
        // Room for more tokens ahead.
        self.sides.iter().for_each(|side| side.changed.notify_all());
        Ok(tokens)
    }
}

impl Drop for Pair {
    fn drop(&mut self) {
        for side in &self.sides {
            side.lock().closing = true;
            side.changed.notify_all();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Tells the calls and the other chip that a chip's thread ended, however it did.
struct Ending<'a> {
    share: &'a Share,
    side: usize,
    state: &'a Side,
}

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        self.share.enter(self.side, Phase::Away);
        self.state.lock().failed.get_or_insert_with(|| "a chip's thread ended".into());
        self.state.changed.notify_all();
    }
}

/// What a chip did, for `QWEN4_SHARE_LOG`.
#[derive(Default)]
struct Tally {
    together: (u32, Duration),
    alone: (u32, Duration),
    prompts: (u32, Duration),
    meeting: Duration,
    idle: Duration,
}

/// A chip's thread: a decode step of its users, then a batch of its prompts, for as long as there are any.
fn work(side: usize, mut device: Device, engine: Qwen4, sides: &[Arc<Side>; 2]) {
    let share = engine.share().expect("a pair's engine shares").clone();
    let own = &sides[side];
    let _ending = Ending { share: &share, side, state: own };
    let log = std::env::var_os("QWEN4_SHARE_LOG").is_some();
    let mut tally = Tally::default();
    let mut shown = Instant::now();
    loop {
        match turn(side, &mut device, &engine, &share, sides, &mut tally) {
            Ok(true) => {}
            Ok(false) => return,
            Err(error) => {
                eprintln!("qwen4: chip {side} of the pair failed: {error}");
                own.lock().failed = Some(error.to_string());
                return;
            }
        }
        if log && shown.elapsed() > Duration::from_secs(5) {
            let t = std::mem::take(&mut tally);
            eprintln!(
                "share: chip {side} in {:.1?}: together {} in {:.1?}, alone {} in {:.1?}, prompts {} in {:.1?}, waited to meet {:.1?}, idle {:.1?}",
                shown.elapsed(), t.together.0, t.together.1, t.alone.0, t.alone.1, t.prompts.0, t.prompts.1, t.meeting, t.idle
            );
            shown = Instant::now();
        }
    }
}

/// One round of [`work`]; `false` once the server closes.
fn turn(
    side: usize,
    device: &mut Device,
    engine: &Qwen4,
    share: &Share,
    sides: &[Arc<Side>; 2],
    tally: &mut Tally,
) -> io::Result<bool> {
    let own = &sides[side];
    let started = Instant::now();
    // The users that step now, with their next input.
    let users: Vec<(u32, u64, i32, usize)> = {
        let mut state = own.lock();
        loop {
            if state.closing {
                return Ok(false);
            }
            let may = |user: &&User| {
                user.live && user.next.is_some_and(|(_, at)| at + 1 < engine.window()) && user.made.len() < FARTHEST
            };
            let step = state.users.values().filter(may).any(|user| user.made.len() < AHEAD);
            if step || !state.pieces.is_empty() {
                let users = state.users.iter().filter(|(_, user)| step && may(user));
                break users.map(|(&key, user)| {
                    let (token, at) = user.next.expect("checked");
                    (key, user.number, token, at)
                }).collect();
            }
            share.enter(side, Phase::Away);
            state = own.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    };
    tally.idle += started.elapsed();
    if !users.is_empty() {
        let started = Instant::now();
        // Meeting the other chip saves both a fourth of a step, waiting for it costs up to one: not with a prompt near.
        let prompts = sides.iter().any(|side| !side.lock().pieces.is_empty());
        let round = if users.len() >= 2 { share.meet(side, !prompts) } else { share.enter(side, Phase::Alone); None };
        tally.meeting += started.elapsed();
        let started = Instant::now();
        let kept: Vec<usize> = (0..users.len()).collect();
        let given = users.iter().enumerate().map(|(row, &(key, _, token, at))| Given {
            tokens: vec![i64::from(token)],
            rows: row..row + 1,
            cached: at,
            blocks: vec![Vec::new(), vec![key]],
        });
        let tokens = block_on(engine.run(device, &kept, given.collect(), Some(Turn::new(share, side, round))));
        share.enter(side, Phase::Between);
        let tokens = tokens?;
        let tallied = if round.is_some() { &mut tally.together } else { &mut tally.alone };
        *tallied = (tallied.0 + 1, tallied.1 + started.elapsed());
        let mut state = own.lock();
        for ((key, number, _, at), token) in users.into_iter().zip(tokens) {
            if let Some(user) = state.users.get_mut(&key).filter(|user| user.number == number) {
                user.next = Some((token, at + 1));
                user.made.push_back(token);
            }
        }
        drop(state);
        own.changed.notify_all();
    }
    let (pieces, gone) = {
        let mut state = own.lock();
        let pieces = batch(&mut state.pieces);
        state.running = pieces.iter().map(|piece| piece.call).collect();
        // The slots of the users that ended are free for the new ones.
        let gone: HashSet<u32> = match pieces.is_empty() {
            true => HashSet::new(),
            false => state.users.iter().filter(|(_, u)| !u.live && u.next.is_some()).map(|(&key, _)| key).collect(),
        };
        state.users.retain(|key, _| !gone.contains(key));
        (pieces, gone)
    };
    if pieces.is_empty() {
        return Ok(true);
    }
    let started = Instant::now();
    share.enter(side, Phase::Prompt);
    let (mut kept, mut row) = (Vec::new(), 0);
    let mut after = Vec::new();
    let mut given = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut one = piece.given;
        one.rows = row..row + one.tokens.len();
        row = one.rows.end;
        if piece.keep {
            kept.push(row - 1);
            after.push((one.key()?, piece.user, one.cached + one.tokens.len()));
        }
        given.push(one);
    }
    let tokens = block_on(async {
        engine.forget(&gone).await;
        engine.run(device, &kept, given, Some(Turn::new(share, side, None))).await
    });
    share.enter(side, Phase::Between);
    let tokens = tokens?;
    tally.prompts = (tally.prompts.0 + 1, tally.prompts.1 + started.elapsed());
    let mut state = own.lock();
    state.running.clear();
    for ((key, number, at), token) in after.into_iter().zip(tokens) {
        if let Some(user) = state.users.get_mut(&key).filter(|user| user.number == number) {
            user.next = Some((token, at));
            user.made.push_back(token);
            // Taking the token moves on to `at`.
            user.taken = (token, at - 1);
        }
    }
    drop(state);
    own.changed.notify_all();
    Ok(true)
}

/// The next pieces to run together: up to [`PROMPT`] tokens, one piece a user. A longer piece is cut.
fn batch(pieces: &mut VecDeque<Piece>) -> Vec<Piece> {
    let mut taken: Vec<Piece> = Vec::new();
    let mut room = PROMPT;
    let mut at = 0;
    while at < pieces.len() {
        let piece = &mut pieces[at];
        let size = piece.given.tokens.len();
        let known = taken.iter().any(|other| other.user == piece.user);
        // Prompts run in chunks of 128 tokens.
        let chunks = size.next_multiple_of(128);
        if !known && chunks <= room {
            room -= chunks;
            taken.extend(pieces.remove(at));
            continue;
        }
        if taken.is_empty() {
            let rest = piece.given.tokens.split_off(PROMPT);
            let given = Given {
                tokens: std::mem::replace(&mut piece.given.tokens, rest),
                rows: 0..0,
                cached: piece.given.cached,
                blocks: piece.given.blocks.clone(),
            };
            piece.given.cached += PROMPT;
            return vec![Piece { call: piece.call, user: piece.user, keep: false, given }];
        }
        at += 1;
    }
    taken
}

impl Decoder for Server {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Vec<HbmBuffer>;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        let (window, blocks) = match &self.0 {
            Kind::One(engine) => (engine.window(), engine.blocks()),
            Kind::Pair(pair) => (pair.window, pair.blocks),
        };
        Limits {
            window,
            rows: super::qwen4_engine::CALL_ROWS,
            prompt_slots: None,
            cache: cache_with_blocks(blocks),
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        (storage.iter()).map(|layer| layer.alias(..).map_err(other)).collect()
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
            let (tokens_out, spare) = match &self.0 {
                Kind::One(engine) => {
                    (engine.run(device, &kept, sequences, None).await?, engine.token_spare.lock().unwrap().take())
                }
                Kind::Pair(pair) => (pair.call(&kept, sequences)?, None),
            };
            // A fresh buffer per call: the caller reads the returned rows after later calls have
            // run, so a reused scratch buffer would hand it a later call's tokens.
            profile::lap("gap.2 end of call");
            // Only the kept rows' tokens go out (all 4,096 took 0.7 ms a decode step).
            let mut bytes = vec![0u8; (kept.len() * 4).next_multiple_of(TOKEN_BYTES).max(TOKEN_BYTES)];
            for (token, to) in tokens_out[..kept.len()].iter().zip(bytes.chunks_exact_mut(4)) {
                to.copy_from_slice(&token.to_le_bytes());
            }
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
