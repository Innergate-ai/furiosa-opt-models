//! What the server loads for Qwen4 (innergate): one engine on one chip, or with `QWEN4_SHARE=1` one on each chip of
//! `FURIOSA_PAIR`, whose decode steps share one run of the experts ([`super::qwen4_share`]).
//!
//! With two chips a call of the scheduler does not run anything. Each chip has a thread that steps its own users and
//! runs its own prompts ([`work`]), and a call queues its prompts and takes its users' tokens. A step's token is the
//! next step's input (the server decodes greedily only), so a chip steps ahead of the calls, by a few tokens a user.
//! The tokens a call brings back are checked against the ones it was given.
//!
//! The scheduler has only those users in a call whose token is made ([`ready`]), and hands over a prompt without its
//! last token, which comes as a step's input once the prompt ran: so no call waits for a prompt, and neither chip for
//! the other's.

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
/// A chip steps while one of its users has fewer tokens than this that no call asked for. What a user has when it ends
/// was made for nothing.
const AHEAD: usize = 3;
/// Users with this many wait for the others.
const FARTHEST: usize = 6;
/// How long a chip waits after a prompt for its last token. It comes with the scheduler's next call; missed, it waits for
/// the whole next run, and the call with it.
const LAST: Duration = Duration::from_millis(10);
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
    /// The next step's input and where it goes; `None` while the prompt runs or its last token is missing.
    next: Option<(i32, usize)>,
    /// The prompt's tokens after `next`, which go in as steps do: a prompt's end is too short for a run of its own.
    rest: VecDeque<i32>,
    /// Whether a call takes the token after `rest`: not before the prompt's last.
    keeps: bool,
    /// Whether a call waits for the token of the prompt's last, with everyone in it.
    urgent: bool,
    /// Tokens no call has asked for yet.
    made: VecDeque<i32>,
    /// The last token a call took, and the position a call brings it back with.
    taken: (i32, usize),
}

impl User {
    /// Whether the chip has a step for it, `most` tokens ahead of the calls at most.
    fn steps(&self, window: usize, most: usize) -> bool {
        let open = !self.rest.is_empty() || !self.keeps || self.made.len() < most;
        open && self.next.is_some_and(|(_, at)| at + 1 < window)
    }

    /// Goes on with `tokens` from position `at`, the ends of a prompt: steps, of which the last one's token is the
    /// user's first if `keeps`.
    fn go_on(&mut self, tokens: &[i64], at: usize, keeps: bool) {
        let mut tokens = tokens.iter().map(|&token| token as i32);
        self.next = tokens.next().map(|token| (token, at));
        self.rest = tokens.collect();
        self.keeps = keeps;
        self.taken = (0, at + self.rest.len());
    }

    /// Takes the token a step made.
    fn stepped(&mut self, token: i32, at: usize) {
        self.urgent = false;
        self.next = match self.rest.pop_front() {
            Some(given) => Some((given, at + 1)),
            None if self.keeps => {
                self.made.push_back(token);
                Some((token, at + 1))
            }
            None => None,
        };
    }
}

/// A piece of a prompt.
struct Piece {
    user: u64,
    /// Whether the call takes the token after it.
    keep: bool,
    given: Given,
}

#[derive(Default)]
struct State {
    users: HashMap<u32, User>,
    pieces: VecDeque<Piece>,
    /// The users of the pieces that run now.
    running: Vec<u64>,
    /// Users that left whose slots the engine still holds.
    left: HashSet<u32>,
    failed: Option<String>,
    closing: bool,
}

#[derive(Default)]
struct Side {
    state: Mutex<State>,
    changed: Condvar,
}

impl State {
    /// Whether a call can have the user `key` without waiting: `None` for one this chip does not have. `last`: the call
    /// would bring its prompt's last token, whose step cannot start while the chip runs prompts.
    fn ready(&self, key: u32, last: bool) -> Option<bool> {
        let user = self.users.get(&key)?;
        Some(self.failed.is_some() || match user.next {
            Some(_) => user.keeps && !user.made.is_empty(),
            None => !self.busy(user.number) && !(last && !self.running.is_empty()),
        })
    }

    /// Drops the user `key`, which left; the engine gives up its slot before the next prompts.
    fn leave(&mut self, key: u32) {
        if self.users.remove(&key).is_some() {
            self.left.insert(key);
        }
        self.pieces.retain(|piece| !piece.given.key().is_ok_and(|other| other == key));
    }

    /// Whether a piece of the user's prompt waits or runs.
    fn busy(&self, user: u64) -> bool {
        self.running.contains(&user) || self.pieces.iter().any(|piece| piece.user == user)
    }
}

/// The chips of the open pair, for the scheduler.
static OPEN: Mutex<Option<[Arc<Side>; 2]>> = Mutex::new(None);
/// Rung when a user may have become ready.
static BELL: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Whether each of the users `keys` (its delta-net block) can be in a call that does not wait. With none ready, waits up
/// to `patience` for the first. A user no chip has is ready: it is new. `keys` are all the users the scheduler runs: the
/// others the chips have ended, however they did, and are dropped. `last`: those of whose prompt one token is missing.
pub fn ready(keys: &[u32], last: &[bool], patience: Duration) -> Vec<bool> {
    let Some(sides) = OPEN.lock().unwrap_or_else(PoisonError::into_inner).clone() else {
        return vec![true; keys.len()];
    };
    for side in &sides {
        let mut state = side.lock();
        let ended: Vec<u32> = state.users.keys().copied().filter(|key| !keys.contains(key)).collect();
        ended.into_iter().for_each(|key| state.leave(key));
    }
    let end = Instant::now() + patience;
    let mut bell = BELL.0.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        let states = sides.each_ref().map(|side| side.lock());
        let ready: Vec<bool> = (keys.iter().zip(last))
            .map(|(&key, &last)| states.iter().find_map(|state| state.ready(key, last)).unwrap_or(true))
            .collect();
        drop(states);
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() || ready.contains(&true) {
            return ready;
        }
        bell = BELL.1.wait_timeout(bell, left).unwrap_or_else(PoisonError::into_inner).0;
    }
}

impl Side {
    /// Tells the calls and the scheduler that the chip's users moved on.
    fn tell(&self) {
        self.changed.notify_all();
        drop(BELL.0.lock().unwrap_or_else(PoisonError::into_inner));
        BELL.1.notify_all();
    }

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
    /// Users so far.
    count: Mutex<u64>,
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
        *OPEN.lock().unwrap_or_else(PoisonError::into_inner) = Some(sides.clone());
        Ok(Self { sides, chips: Default::default(), count: Default::default(), threads, window, blocks })
    }

    /// The chip of a new user: the one with fewer users, then the one with fewer prompt tokens to run.
    fn emptier(&self) -> usize {
        let load = |side: &Side| {
            let state = side.lock();
            (state.users.len(), state.pieces.iter().map(|piece| piece.given.tokens.len()).sum::<usize>())
        };
        usize::from(load(&self.sides[1]) < load(&self.sides[0]))
    }

    /// Queues the prompts of a call and takes its users' tokens: one for every row of `kept`, in order.
    fn call(&self, kept: &[usize], sequences: Vec<Given>) -> io::Result<Vec<i32>> {
        let mut count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        let mut chips = self.chips.lock().unwrap_or_else(PoisonError::into_inner);
        let mut wanted = Vec::with_capacity(sequences.len());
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
                self.sides.iter().for_each(|side| side.lock().leave(key));
                let side = self.emptier();
                chips.insert(key, side);
                *count += 1;
                let user = User {
                    number: *count,
                    next: None,
                    rest: VecDeque::new(),
                    keeps: false,
                    urgent: false,
                    made: VecDeque::new(),
                    taken: (0, 0),
                };
                self.sides[side].lock().users.insert(key, user);
            }
            let side = *chips.get(&key).ok_or_else(|| other("a continued user runs on no chip"))?;
            let mut state = self.sides[side].lock();
            let number = state.users.get(&key).ok_or_else(|| other("a continued user has left its chip"))?.number;
            let busy = state.busy(number);
            let user = state.users.get_mut(&key).expect("just seen");
            if user.next.is_some() && user.keeps {
                let brought = (given.tokens[0] as i32, given.cached);
                if given.tokens.len() != 1 || !keep || brought != user.taken {
                    return Err(other(format!("a user goes on with {brought:?}, not with {:?}", user.taken)));
                }
            } else if given.cached > 0 && given.tokens.len() == 1 && keep && !busy && user.next.is_none() {
                // The prompt's last token.
                user.go_on(&given.tokens, given.cached, true);
                user.urgent = true;
            } else {
                state.pieces.push_back(Piece { user: number, keep, given });
            }
            drop(state);
            if keep {
                wanted.push((rows.end - 1, side, key));
            }
        }
        self.sides.iter().for_each(|side| side.changed.notify_all());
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
        *OPEN.lock().unwrap_or_else(PoisonError::into_inner) = None;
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
        self.state.tell();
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
    // The users that step now, with their next input, and those that left since the last step.
    let (users, gone): (Vec<(u32, u64, i32, usize)>, _) = {
        let mut state = own.lock();
        loop {
            if state.closing {
                return Ok(false);
            }
            let left = LAST.saturating_sub(started.elapsed());
            let waits = |state: &State| state.users.values().any(|user| user.next.is_none() && !state.busy(user.number));
            if !left.is_zero() && waits(&state) {
                state = own.changed.wait_timeout(state, left).unwrap_or_else(PoisonError::into_inner).0;
                continue;
            }
            let window = engine.window();
            let step = state.users.values().any(|user| user.steps(window, AHEAD));
            if step || !state.pieces.is_empty() {
                let users = state.users.iter().filter(|(_, user)| step && user.steps(window, FARTHEST));
                let users = users.map(|(&key, user)| {
                    let (token, at) = user.next.expect("checked");
                    (key, user.number, token, at)
                }).collect();
                break (users, std::mem::take(&mut state.left));
            }
            share.enter(side, Phase::Away);
            state = own.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    };
    tally.idle += started.elapsed();
    // Before the steps: they may need the pages.
    block_on(engine.forget(&gone))?;
    if !users.is_empty() {
        let started = Instant::now();
        // Meeting the other chip saves both a fourth of a step, waiting for it costs up to one: not with a prompt near.
        let prompts = sides.iter().any(|side| !side.lock().pieces.is_empty());
        let round = if users.len() >= 2 { share.meet(side, !prompts) } else { share.enter(side, Phase::Alone); None };
        tally.meeting += started.elapsed();
        let started = Instant::now();
        if score_steps() > 0 {
            let state = own.lock();
            let target = |key| state.users.get(key).and_then(|user| user.rest.front()).map_or(-1, |&token| i64::from(token));
            let rows = users.iter().map(|(key, number, _, at)| (target(key), format!("user={side}-{number} at={at}"))).collect();
            super::qwen4_engine::SCORE_ROWS.set(rows);
        }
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
                user.stepped(token, at);
            }
        }
        drop(state);
        own.tell();
    }
    let (pieces, gone) = {
        let mut state = own.lock();
        if state.users.values().any(|user| user.urgent) {
            // It came during the step: another step first, or its call waits for the whole prompt run.
            return Ok(true);
        }
        let pieces = batch(&mut state.pieces);
        state.running = pieces.iter().map(|piece| piece.user).collect();
        // The new users need the slots of those that left.
        let gone = if pieces.is_empty() { HashSet::new() } else { std::mem::take(&mut state.left) };
        (pieces, gone)
    };
    if pieces.is_empty() {
        return Ok(true);
    }
    let started = Instant::now();
    share.enter(side, Phase::Prompt);
    let (mut kept, mut row) = (Vec::new(), 0);
    // What each piece's user does next: its position after the run, and either the rest of the piece as steps or the
    // run's token.
    let mut after = Vec::with_capacity(pieces.len());
    let mut given = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let mut one = piece.given;
        let rest = one.tokens.split_off(runs(one.tokens.len(), one.cached));
        let at = one.cached + one.tokens.len();
        after.push((one.key()?, piece.user, at, rest, piece.keep));
        if one.tokens.is_empty() {
            continue;
        }
        one.rows = row..row + one.tokens.len();
        row = one.rows.end;
        if piece.keep && after.last().is_some_and(|(_, _, _, rest, _)| rest.is_empty()) {
            kept.push(row - 1);
        }
        given.push(one);
    }
    let tokens = block_on(async {
        engine.forget(&gone).await?;
        if given.is_empty() {
            return Ok(Vec::new());
        }
        engine.run(device, &kept, given, Some(Turn::new(share, side, None))).await
    });
    share.enter(side, Phase::Between);
    let tokens = tokens?;
    tally.prompts = (tally.prompts.0 + 1, tally.prompts.1 + started.elapsed());
    let mut state = own.lock();
    state.running.clear();
    let mut tokens = tokens.into_iter();
    for (key, number, at, rest, keep) in after {
        let token = if keep && rest.is_empty() { tokens.next() } else { None };
        let Some(user) = state.users.get_mut(&key).filter(|user| user.number == number) else { continue };
        if !rest.is_empty() {
            user.go_on(&rest, at, keep);
        } else if let Some(token) = token {
            (user.next, user.keeps) = (Some((token, at)), true);
            user.made.push_back(token);
            // Taking the token moves on to `at`.
            user.taken = (token, at - 1);
        }
    }
    drop(state);
    own.tell();
    Ok(true)
}

/// `QWEN4_SCORE_STEPS=N` (accuracy runs, with `QWEN4_LOGITS_LOG`): the last N tokens of every prompt go in as steps beside
/// the other users', and the log has each one's loss: real text at full load through the pair's shared steps.
fn score_steps() -> usize {
    static STEPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STEPS.get_or_init(|| std::env::var("QWEN4_SCORE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// How many of a piece's `size` tokens from position `cached` a prompt run takes; the others go in as steps, beside the
/// other users'. A run ends on a multiple of four rows and has at least 16 in its last chunk; a user's first has to run.
fn runs(size: usize, cached: usize) -> usize {
    let size = if size > score_steps() + 128 { size - score_steps() } else { size };
    let end = size % 128;
    let end = if end < 16 { 0 } else { end / 4 * 4 };
    match size / 128 * 128 + end {
        0 if cached == 0 => size,
        run => run,
    }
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
            return vec![Piece { user: piece.user, keep: false, given }];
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
