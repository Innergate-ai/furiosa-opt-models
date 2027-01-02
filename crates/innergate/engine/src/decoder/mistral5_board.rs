//! Who is where on the chips of NemoChonk Nano's server ([`super::mistral5_server`]), and what comes next (innergate,
//! 2026-12-31). A user stays on the chip that reads its prompt; both step at once, and read a chunk of a pair each at
//! once. It touches no chip, and needs nothing but `std`: `rustc --test` runs its tests alone.

use super::mistral5_pages::texts_of;
use super::mistral5_prefix::{Keep, Prefixes, Slot};
use super::mistral5_guide::Guided;
use super::mistral5_sample::Sampling;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::io;

/// Users of a chip, and a prompt's tokens a chunk, as the engine has them.
pub(super) const USERS: usize = 16;
pub(super) const CHIPS: usize = 2;
pub(super) const ROWS: usize = 1024;
/// Tokens of a user, its prompt and its answer together.
pub(super) const WINDOW: usize = 1 << 20;
/// The chips step while a user has fewer tokens than this that no call took.
const AHEAD: usize = 3;
/// They wait for a user with this many: nobody can sit out a step, which moves every user on.
const FARTHEST: usize = 6;
/// The most tokens a user gets of a step with guesses.
pub(super) const LEAP: usize = 4;
/// A chip's pairs of prompts that are read or wait for their users' last tokens.
pub(super) const PAIRS: usize = USERS / 2;
/// A pair with more chunks to come than this lets others in between: a text of a million tokens takes minutes.
const LONG: usize = 8;
/// Entries of a page.
const PAGE: usize = 2048;
/// Tokens a prompt's rows come in groups of.
const TOKENS: usize = 128;
/// A prompt's end is kept to so many tokens: what follows begins with a lone prompt's group of its chunk.
const GRAIN: usize = 2 * TOKENS;

/// Where a user is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Phase {
    /// Its prompt comes in, or waits to be read.
    Prompt,
    /// Its prompt, one of the two of a pair, is being read.
    Reads { chip: usize, pair: usize, which: usize },
    /// Its prompt is read; its place waits for the last token.
    Read { chip: usize, pair: usize, which: usize },
    /// It is in place `row` of `chip`.
    Steps { chip: usize, row: usize },
}

impl Phase {
    fn chip(self) -> Option<usize> {
        match self {
            Self::Prompt => None,
            Self::Reads { chip, .. } | Self::Read { chip, .. } | Self::Steps { chip, .. } => Some(chip),
        }
    }
}

pub(super) struct User {
    /// Tells a user from the one that had its key before.
    number: u64,
    phase: Phase,
    /// The prompt but its last token.
    prompt: Vec<usize>,
    /// Whether `prompt` has all of it.
    whole: bool,
    /// The next step's input and where it goes, once the prompt's last token is here.
    next: Option<(usize, usize)>,
    /// Tokens no call has taken yet.
    made: VecDeque<i32>,
    /// The last token a call took, and the position a call brings it back with.
    taken: (i32, usize),
    /// Told by [`Board::introduce`], and no call has come yet.
    introduced: bool,
    /// How it draws its tokens; without, it takes the best.
    how: Option<Sampling>,
    /// What lets only some tokens come.
    guide: Option<Arc<Guided>>,
    /// Whose cache the prompt goes on from and is kept in, 0 for everybody's.
    owner: u64,
    /// Whether the scheduler keeps the prompt's pages.
    kept: bool,
    /// [`Prefixes::names`] of the prompt's pages and of the states after them.
    pages: Vec<u32>,
    states: Vec<u32>,
    /// [`texts`] of the whole prompt, once it waits.
    texts: Vec<u64>,
    /// [`texts_by`] of it, every [`GRAIN`], if ends are kept.
    ends: Vec<u64>,
    came: Instant,
}

impl User {
    /// Whether its prompt waits to be read.
    fn waits(&self) -> bool {
        self.phase == Phase::Prompt && self.whole && !self.prompt.is_empty()
    }
}

/// A place that nobody needs any more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Place {
    Row { chip: usize, row: usize },
    Pair { chip: usize, pair: usize },
}

/// What a chip reads of a chunk: the next rows of a pair, its first with the prompts, of which the second may be empty.
#[derive(Debug, PartialEq)]
pub(super) struct Part {
    pub(super) pair: usize,
    pub(super) begin: Option<Begin>,
}

/// How a pair begins: its prompts, the second perhaps empty, where a lone one goes on from, and what stays of each.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Begin {
    pub(super) prompts: [Vec<usize>; 2],
    pub(super) from: Option<From>,
    pub(super) keep: [Keep; 2],
}

/// Pages that a chip has, by their numbers and with their texts' hashes, and the state after the last. Of a last page that
/// these `rows` do not fill the prompt gets a copy.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct From {
    pub(super) rows: usize,
    pub(super) pages: Vec<u32>,
    pub(super) texts: Vec<u64>,
    pub(super) state: Slot,
}

/// What the chips do next.
#[derive(Debug, PartialEq)]
pub(super) enum Turn {
    /// Moves a user to its place on its chip: from its place in a pair, or with no token read.
    Admit { chip: usize, from: Option<(usize, usize)>, row: usize },
    /// A step of both: every place's token and position, and how it draws the next. `here`: the places whose user takes
    /// part. `guess`: the step has guesses, and every user of it gets up to [`LEAP`] tokens at once.
    Step { tokens: [[usize; USERS]; CHIPS], at: [[usize; USERS]; CHIPS], how: [[Option<Sampling>; USERS]; CHIPS], guides: [[Option<Arc<Guided>>; USERS]; CHIPS], here: [[bool; USERS]; CHIPS], guess: bool },
    /// A chunk of both; one of them may have nothing to read.
    Read([Option<Part>; CHIPS]),
    /// Two chunks of one lone prompt, the first by the chip `ahead`, the next by the other: each has a pair for it. With the
    /// prompt first. Afterwards both chips have all of it so far.
    Wave { ahead: usize, pairs: [usize; CHIPS], begin: Option<Begin> },
    /// Gives back the memory of a place.
    Free(Place),
    /// A chip lets go of the page it keeps under the scheduler's number.
    Drop { chip: usize, number: u32 },
}

/// A pair of prompts.
#[derive(Default)]
struct Pair {
    /// The users that still need it.
    users: [Option<u64>; 2],
    /// Its prompts' lengths, the rows read of either, and those of a chunk: the chips read on when one of two has left.
    lengths: [usize; 2],
    done: usize,
    rows: usize,
    keep: [Keep; 2],
}

/// A lone prompt that both chips read.
struct Wave {
    user: u64,
    /// The chip that its user stays on.
    home: usize,
    pairs: [usize; CHIPS],
    /// Chunks to come.
    left: usize,
}

/// Whether the steps with guesses pay for themselves, and when the board rests from them. A step costs about 1.6 times
/// a normal one, so it pays only if the users get enough tokens of it.
#[derive(Default)]
struct Trial {
    /// Steps counted in this trial.
    counted: usize,
    /// Normal steps still to come before the next trial.
    rest: usize,
    /// The length of the last rest.
    pause: usize,
    /// The last step was one with guesses.
    warm: bool,
    /// Tokens that came of these steps, and how many users' steps they were.
    sum: usize,
    users: usize,
    /// Chips that told of the step under way.
    reported: usize,
    /// Whether the step under way is counted.
    counts: bool,
}

impl Trial {
    /// Steps of a trial before its verdict.
    const TRIAL: usize = 16;
    /// The first rest when the guesses do not pay.
    const REST: usize = 32;
    /// The longest rest.
    const LONGEST: usize = 256;

    /// One chip told of the step under way: `sum` tokens for `took` users. A trial of [`Self::TRIAL`] steps has its verdict by
    /// the mean of all its users' steps: guesses that do not pay bring a rest, twice as long as the one before.
    fn told(&mut self, sum: usize, took: usize, worth: f32) {
        (self.sum, self.users, self.reported) = (self.sum + sum, self.users + took, self.reported + 1);
        if self.reported < CHIPS {
            return;
        }
        (self.counts, self.counted) = (false, self.counted + 1);
        if self.counted < Self::TRIAL {
            return;
        }
        if (self.sum as f32) < worth * self.users as f32 {
            self.pause = (self.pause * 2).clamp(Self::REST, Self::LONGEST);
            self.rest = self.pause;
        } else {
            self.pause = 0;
        }
        (self.counted, self.sum, self.users) = (0, 0, 0);
    }
}

/// The users and what the chips do for them.
#[derive(Default)]
pub(super) struct Board {
    pub(super) users: HashMap<u32, User>,
    /// Users so far.
    count: u64,
    pairs: [[Pair; PAIRS]; CHIPS],
    /// What the chips keep of texts that were read.
    prefixes: Prefixes,
    /// The state after every so many pages of a prompt is kept too; 0: none but where prompts part and end.
    every: usize,
    /// Whether the state where a prompt ends is kept too, and the page it ends in.
    pub(super) ends: bool,
    /// Places whose users have left.
    left: VecDeque<Place>,
    /// A chip's pairs being read and their chunks to come, the next first.
    reads: [VecDeque<(usize, usize)>; CHIPS],
    /// The users of the step a chip has under way, by place.
    under_way: [Option<[u64; USERS]>; CHIPS],
    /// Whether the chips stepped since the last chunk.
    stepped: bool,
    /// Never one that nobody else's long prompt could have the other chip for.
    wave: Option<Wave>,
    /// Whether the last chunk was the wave's.
    waved: bool,
    /// The pairs of the chunk under way, by chip.
    current: [Option<usize>; CHIPS],
    /// Pages of entries that a chip has, if it is not 0: both chips read a prompt only if its copy leaves some.
    pub(super) pages: usize,
    /// How long a short prompt waits for others to be read with, while users step.
    pub(super) gather: Duration,
    /// The most users of a chip with whom a step may have guesses. 0: never, then everything is as today.
    pub(super) guesses: usize,
    /// The tokens a user must get of a step with guesses on average. 0.0 (Default): always guess where the rules allow it.
    pub(super) worth: f32,
    /// Whether the steps with guesses pay, and when the board rests from them.
    trial: Trial,
    pub(super) failed: Option<String>,
    pub(super) closing: bool,
}

/// Whether the first of two prompts has the places of both in a chunk: there is no second, and one place takes two launches.
pub(super) fn lone(lengths: [usize; 2]) -> bool {
    lengths[1] == 0 && lengths[0] > TOKENS
}

/// The chunks that prompts of these lengths take together.
fn chunks(lengths: [usize; 2]) -> usize {
    lengths[0].max(lengths[1]).div_ceil(if lone(lengths) { 2 * ROWS } else { ROWS })
}

/// [`chunks`] of prompts whose first, then a lone one, goes on after `start` rows.
fn to_come(lengths: [usize; 2], start: usize) -> usize {
    if start == 0 { chunks(lengths) } else { (lengths[0] - start).div_ceil(2 * ROWS) }
}

impl Board {
    /// Takes tokens of a call: `keep` if the last of them is a prompt's last or the user's newest.
    pub(super) fn take(&mut self, key: u32, tokens: &[i64], cached: usize, keep: bool) -> io::Result<()> {
        let introduced = self.users.get_mut(&key).is_some_and(|user| std::mem::take(&mut user.introduced));
        if cached == 0 && !introduced {
            self.introduce(key, Vec::new(), None, None);
            self.users.entry(key).and_modify(|user| user.introduced = false);
        }
        let user = self.users.get_mut(&key).ok_or_else(|| io::Error::other("a continued user has left the chips"))?;
        if user.next.is_some() {
            let brought = (tokens[0] as i32, cached);
            if tokens.len() != 1 || !keep || brought != user.taken {
                return Err(io::Error::other(format!("a user goes on with {brought:?}, not with {:?}", user.taken)));
            }
            return Ok(());
        }
        if cached != user.prompt.len() || (user.whole && !(keep && tokens.len() == 1)) {
            return Err(io::Error::other(format!("a prompt of {} tokens goes on at {cached}", user.prompt.len())));
        }
        let mut tokens: Vec<usize> = tokens.iter().map(|&token| token as usize).collect();
        let last = if keep { tokens.pop() } else { None };
        user.prompt.extend(tokens);
        if let Some(last) = last {
            let at = user.prompt.len();
            (user.whole, user.next, user.taken) = (true, Some((last, at)), (0, at));
        }
        Ok(())
    }

    /// A new user, or one that starts anew, whose first call brings only what follows `prompt`: the scheduler has found
    /// that much in its cache.
    pub(super) fn introduce(&mut self, key: u32, prompt: Vec<usize>, how: Option<Sampling>, guide: Option<Arc<Guided>>) {
        self.leave(key);
        self.count += 1;
        let user = User {
            number: self.count,
            phase: Phase::Prompt,
            prompt,
            whole: false,
            next: None,
            made: VecDeque::new(),
            taken: (0, 0),
            introduced: true,
            how,
            guide,
            owner: 0,
            pages: Vec::new(),
            states: Vec::new(),
            texts: Vec::new(),
            ends: Vec::new(),
            kept: false,
            came: Instant::now(),
        };
        self.users.insert(key, user);
    }

    /// The introduced user shares what the chips keep only with others of the same `owner`.
    pub(super) fn own(&mut self, key: u32, owner: u64) {
        self.users.entry(key).and_modify(|user| user.owner = owner);
    }

    /// The scheduler keeps a user's pages: so do we, under numbers of our own ([`Prefixes::names`]).
    /// `every`: so many pages the scheduler looks for a state to have been kept, besides where prompts part and end.
    pub(super) fn numbers(&mut self, key: u32, pages: &[u32], _states: &[u32], every: usize) {
        self.every = every;
        if let Some(user) = self.users.get_mut(&key) {
            user.kept |= !pages.is_empty();
        }
    }

    /// A user's oldest token that no call took.
    pub(super) fn token(&mut self, key: u32) -> Option<i32> {
        let user = self.users.get_mut(&key)?;
        let token = user.made.pop_front()?;
        user.taken = (token, user.taken.1 + 1);
        Some(token)
    }

    /// Drops the user `key`: its place is free at once, since the chips keep the order of the jobs.
    pub(super) fn leave(&mut self, key: u32) {
        if let Some(user) = self.users.remove(&key) {
            if let Phase::Steps { chip, row } = user.phase {
                self.left.push_back(Place::Row { chip, row });
            }
            self.release(user.number);
        }
    }

    fn release(&mut self, number: u64) {
        for (at, pair) in self.pairs.as_flattened_mut().iter_mut().enumerate() {
            if pair.users.contains(&Some(number)) {
                pair.users = pair.users.map(|user| user.filter(|&other| other != number));
                if pair.users == [None; 2] {
                    self.left.push_back(Place::Pair { chip: at / PAIRS, pair: at % PAIRS });
                }
            }
        }
    }

    /// Whether a call can have the user without waiting. `last`: all of its prompt but one token has come, and the call
    /// would bring that one.
    pub(super) fn ready(&mut self, key: u32, last: bool) -> bool {
        // A user the chips do not have is new.
        let Some(user) = self.users.get_mut(&key) else { return true };
        if self.failed.is_some() {
            return true;
        }
        if user.next.is_some() {
            return !user.made.is_empty();
        }
        user.whole |= last;
        // Its last chunk is done: a call would wait for the rest of it, and all the call's other users with it.
        !user.whole || matches!(user.phase, Phase::Read { chip, pair, .. } if self.current[chip] != Some(pair))
    }

    /// The users in places that step.
    fn placed(&self) -> impl Iterator<Item = (usize, usize, &User)> {
        self.users.values().filter_map(|user| match user.phase {
            Phase::Steps { chip, row } => Some((chip, row, user)),
            _ => None,
        })
    }

    /// The users that `chip` has, or reads.
    fn count_on(&self, chip: usize) -> usize {
        self.users.values().filter(|user| user.phase.chip() == Some(chip)).count()
    }

    /// The chips, the one with the fewest users first.
    fn emptiest(&self) -> [usize; CHIPS] {
        let mut chips = std::array::from_fn(|chip| chip);
        chips.sort_by_key(|&chip| self.count_on(chip));
        chips
    }

    /// Whether the chips can step now. For a user without a token always: a call may wait for that one, and takes nobody's
    /// tokens meanwhile, so the others would stay as far ahead as they may be.
    fn steps(&self) -> bool {
        let wants = |user: &User| user.made.len() < AHEAD && user.next.is_some_and(|(_, at)| at < WINDOW);
        self.under_way.iter().all(Option::is_none)
            && self.placed().any(|(.., user)| wants(user))
            && (self.placed().all(|(.., user)| user.made.len() < FARTHEST)
                || self.placed().any(|(.., user)| user.made.is_empty() && wants(user)))
    }

    /// The chips' next job, noted as done: `None` to wait for a change.
    pub(super) fn turn(&mut self) -> Option<Turn> {
        // The chunk before is done.
        self.current = [None; CHIPS];
        let turn = self.next_turn();
        self.current = match &turn {
            Some(Turn::Read(parts)) => std::array::from_fn(|chip| parts[chip].as_ref().map(|part| part.pair)),
            Some(Turn::Wave { pairs, .. }) => pairs.map(Some),
            _ => self.current,
        };
        turn
    }

    fn next_turn(&mut self) -> Option<Turn> {
        if self.users.values().any(|user| user.waits() && user.prompt.len() > LONG * ROWS) {
            self.part();
        }
        // Before anybody else gets the place.
        if let Some(place) = self.left.pop_front() {
            return Some(Turn::Free(place));
        }
        self.make_room();
        if let Some((chip, number)) = self.prefixes.drops() {
            return Some(Turn::Drop { chip, number });
        }
        if let Some(turn) = self.admit() {
            return Some(turn);
        }
        // The chips step once between two chunks.
        let steps = self.steps();
        if (!steps || self.stepped) && self.gathers().is_none() {
            if let Some(turn) = self.read() {
                self.stepped = false;
                return Some(turn);
            }
        }
        if !steps {
            return None;
        }
        self.stepped = true;
        Some(self.step())
    }

    /// How much longer the prompts that wait are kept for others to come: a chunk takes nearly as long for one as for one in
    /// each of its four places. Not if nobody steps, if a prompt fills its place, or if the chips read anyway.
    pub(super) fn gathers(&self) -> Option<Duration> {
        if self.gather.is_zero() || self.wave.is_some() || self.reads.iter().any(|reads| !reads.is_empty()) || self.placed().next().is_none() {
            return None;
        }
        let waiting: Vec<&User> = self.users.values().filter(|user| user.waits()).collect();
        let fills = |user: &&User| user.prompt.len() - self.starts(user).into_iter().max().unwrap_or(0) >= ROWS;
        if waiting.len() >= 2 * CHIPS || waiting.iter().any(fills) {
            return None;
        }
        let longest = waiting.iter().map(|user| user.came.elapsed()).max()?;
        self.gather.checked_sub(longest).filter(|rest| !rest.is_zero())
    }

    /// What the chips do in the middle of a chunk: users leave and come as between chunks, but for the prompts being read, and
    /// all step if it is time (`due`).
    pub(super) fn between(&mut self, due: bool) -> Option<Turn> {
        let current = self.current;
        let read = |place: &Place| matches!(*place, Place::Pair { chip, pair } if current[chip] == Some(pair));
        if let Some(at) = self.left.iter().position(|place| !read(place)) {
            return self.left.remove(at).map(Turn::Free);
        }
        if let Some(turn) = self.admit() {
            return Some(turn);
        }
        (due && self.steps()).then(|| self.step())
    }

    /// The step of all who are in their places, noted as under way. A step with guesses ([`Board::guessing`]) gives
    /// every user of it up to [`LEAP`] tokens at once.
    fn step(&mut self) -> Turn {
        let (mut tokens, mut at, mut numbers, mut here) = ([[0; USERS]; CHIPS], [[0; USERS]; CHIPS], [[0; USERS]; CHIPS], [[false; USERS]; CHIPS]);
        let mut how = [[None; USERS]; CHIPS];
        let mut guides: [[Option<Arc<Guided>>; USERS]; CHIPS] = Default::default();
        let could = self.guesses > 0 && self.guessing();
        let guess = could && self.trial.rest == 0;
        if could && self.trial.rest > 0 {
            // A normal step that would have been one with guesses; only these shorten the rest.
            self.trial.rest -= 1;
        }
        let trial = &mut self.trial;
        // A step after a normal one has no guesses to check, and always gives one token.
        (trial.counts, trial.warm, trial.reported) = (guess && trial.warm, guess, 0);
        for (chip, row, user) in self.placed() {
            how[chip][row] = user.how;
            if let Some(next) = user.next.filter(|&(_, at)| at < WINDOW) {
                ((tokens[chip][row], at[chip][row]), (numbers[chip][row], here[chip][row])) = (next, (user.number, true));
                guides[chip][row] = user.guide.clone();
            }
        }
        self.under_way = numbers.map(Some);
        Turn::Step { tokens, at, how, guides, here, guess }
    }

    /// Whether all the places that step can have guesses: at most [`Board::guesses`] of them a chip, none with a guide,
    /// and each with room for [`LEAP`] tokens after its next.
    fn guessing(&self) -> bool {
        let mut on = [0; CHIPS];
        self.placed().all(|(chip, _, user)| {
            let steps = user.next.is_some_and(|(_, at)| at < WINDOW);
            on[chip] += usize::from(steps);
            !steps || (user.guide.is_none() && user.next.is_some_and(|(_, at)| at + LEAP <= WINDOW))
        }) && on.iter().all(|&on| on <= self.guesses)
    }

    /// A place for a user whose first step is due, the oldest first.
    fn admit(&mut self) -> Option<Turn> {
        // Nor before its grammar is made: all users step together, and would wait for it.
        let due = self.users.values().filter(|user| user.next.is_some() && user.guide.as_ref().is_none_or(|guide| guide.ready()));
        let mut due: Vec<(u64, Phase)> = due
            .filter(|user| matches!(user.phase, Phase::Read { chip, pair, .. } if self.current[chip] != Some(pair)) || user.phase == Phase::Prompt && user.prompt.is_empty())
            .map(|user| (user.number, user.phase))
            .collect();
        due.sort_by_key(|&(number, _)| number);
        let (number, chip, from) = due.into_iter().find_map(|(number, phase)| match phase {
            // Its chip has a place: it takes no more users than it has places.
            Phase::Read { chip, pair, which } => Some((number, chip, Some((pair, which)))),
            _ => {
                let chip = self.emptiest()[0];
                (self.count_on(chip) < USERS).then_some((number, chip, None))
            }
        })?;
        let row = (0..USERS).find(|&row| self.placed().all(|(other, taken, _)| (other, taken) != (chip, row)))?;
        self.users.values_mut().filter(|user| user.number == number).for_each(|user| user.phase = Phase::Steps { chip, row });
        // The rest was for the texts of others: a new one may be easy to guess.
        (self.trial.rest, self.trial.pause) = (0, 0);
        self.release(number);
        Some(Turn::Admit { chip, from, row })
    }

    /// A wave ends: its user's chip reads what is left alone, and the other forgets the prompt.
    fn part(&mut self) {
        let Some(Wave { user, home, pairs, left }) = self.wave.take() else { return };
        let other = 1 - home;
        // Neither is anybody's any more if the user has left.
        if self.pairs[other][pairs[other]].users == [Some(user), None] {
            self.pairs[other][pairs[other]].users = [None; 2];
            self.left.push_back(Place::Pair { chip: other, pair: pairs[other] });
            if left == 0 {
                self.read_through(home, pairs[home]);
            } else {
                self.reads[home].push_back((pairs[home], left));
            }
        }
    }

    /// The most pages that the users of `chip` have, a new one for each included; those they share count for each.
    fn paged(&self, chip: usize) -> usize {
        let steps = self.placed().filter(|&(on, ..)| on == chip);
        let steps = steps.map(|(.., user)| user.prompt.len().max(user.next.map_or(0, |(_, at)| at)) / PAGE + 1);
        let read = self.pairs[chip].iter().filter(|pair| pair.users != [None; 2]);
        steps.sum::<usize>() + read.flat_map(|pair| pair.lengths).map(|length| length / PAGE + 1).sum::<usize>()
    }

    /// Hashes the prompts that wait, and lets the chips keep only what leaves room for the users and any of these prompts:
    /// before anybody asks what they keep.
    fn make_room(&mut self) {
        let mut most = 0;
        for user in self.users.values_mut().filter(|user| user.waits()) {
            if user.texts.len() != user.prompt.len() / PAGE {
                user.texts = texts_of(user.owner, &user.prompt, PAGE);
                if user.kept {
                    user.pages = self.prefixes.names(&user.texts);
                    user.states.clone_from(&user.pages);
                }
            }
            if self.ends && user.kept && user.ends.len() != user.prompt.len() / GRAIN {
                user.ends = texts_of(user.owner, &user.prompt, GRAIN);
            }
            most = most.max(user.prompt.len() / PAGE + 2);
        }
        if self.pages > 0 {
            for chip in 0..CHIPS {
                // The filling's page, and for users who come between two blocks or step into a new page.
                let used = 1 + 2 * USERS + most + self.paged(chip);
                self.prefixes.fit(chip, self.pages.saturating_sub(used));
            }
        }
    }

    /// After how many rows either chip can go on with a prompt.
    fn starts(&self, user: &User) -> [usize; CHIPS] {
        self.prefixes.furthest(user.prompt.len(), PAGE, GRAIN, &user.texts, &user.pages, &user.states, &user.ends)
    }

    /// The same after whole pages only.
    fn whole_starts(&self, user: &User) -> [usize; CHIPS] {
        self.prefixes.start(user.prompt.len(), PAGE, &user.texts, &user.pages, &user.states).map(|pages| pages * PAGE)
    }

    /// Notes how `users` begin in `pairs`, and what the chips are told: a lone one goes on after `start` rows.
    fn begins(&mut self, pairs: &[(usize, usize)], users: [Option<u64>; 2], start: usize) -> Begin {
        let found = users.map(|number| self.users.values().find(|user| number == Some(user.number)));
        let from = found[0].filter(|_| start > 0).and_then(|user| {
            let whole = start / PAGE;
            let (mut pages, mut texts) = (user.pages[..whole].to_vec(), user.texts[..whole].to_vec());
            if start % PAGE != 0 {
                texts.push(user.ends[start / GRAIN - 1]);
                pages.extend(self.prefixes.names(&texts[whole..]));
            }
            let state = self.prefixes.state(*pages.last()?, *texts.last()?)?.clone();
            Some(From { rows: start, pages, texts, state })
        });
        let keep = found.map(|user| user.map_or_else(Keep::default, |user| {
            let whole = user.texts.len();
            let number = |numbers: &[u32], at: usize| numbers.get(at).copied().filter(|&number| number != 0);
            let mut pages: Vec<_> = (start / PAGE..whole).filter_map(|at| Some(((at + 1) * PAGE, number(&user.pages, at)?, user.texts[at]))).collect();
            // Where the same prompt with another end goes on, where this one parts from what others have read, and every so
            // often, for the first that will part from it.
            let parts = self.prefixes.here(&user.texts, &user.pages).into_iter().max().unwrap_or(0);
            let mut ends: Vec<usize> = (1..whole).filter(|end| self.every > 0 && end % self.every == 0).chain([parts, whole]).collect();
            ends.sort_unstable();
            ends.dedup();
            let state = |end: usize| Some((end * PAGE, number(&user.states, end.checked_sub(1)?)?, user.texts[end - 1], Slot::default()));
            let mut states: Vec<_> = ends.into_iter().filter(|&end| end * PAGE > start).filter_map(state).collect();
            // Where the prompt ends: its next turn goes on there. Not if both chips read the last chunks: neither has the
            // state then that is between two of their letters.
            let last = (user.prompt.len() - 1) / GRAIN;
            let both = pairs.len() > 1 && to_come([user.prompt.len(), 0], start) % 2 == 0;
            if !user.ends.is_empty() && last * GRAIN > start && last * GRAIN % PAGE != 0 && !both {
                let text = user.ends[last - 1];
                let number = self.prefixes.names(&[text])[0];
                pages.push((last * GRAIN, number, text));
                states.push((last * GRAIN, number, text, Slot::default()));
            }
            Keep { pages, states }
        }));
        let prompts = found.map(|user| user.map_or_else(Vec::new, |user| user.prompt.clone()));
        let lengths = [prompts[0].len(), prompts[1].len()];
        if let Some(from) = &from {
            self.prefixes.used(&from.pages);
        }
        for &(chip, pair) in pairs {
            let rows = if lone(lengths) { 2 * ROWS } else { ROWS };
            self.pairs[chip][pair] = Pair { users, lengths, done: start, rows, keep: keep.clone() };
        }
        Begin { prompts, from, keep }
    }

    /// The chips of `pairs` read `chunks` chunks of the same prompts: what they keep of them from then on.
    fn progress(&mut self, pairs: &[(usize, usize)], chunks: usize) {
        let Some(&(chip, pair)) = pairs.first() else { return };
        let Pair { done, rows, ref mut keep, .. } = self.pairs[chip][pair];
        let (keep, end) = (std::mem::take(keep), done + chunks * rows);
        let now = |rows: usize| (done + 1..=end).contains(&rows);
        let on = std::array::from_fn(|chip| pairs.iter().any(|&(own, _)| own == chip));
        for keep in &keep {
            for &(end, number, text) in keep.pages.iter().filter(|page| now(page.0)) {
                self.prefixes.read(on, (end - 1) / PAGE, number, text);
            }
            for (_, number, text, slot) in keep.states.iter().filter(|state| now(state.0)) {
                self.prefixes.saved(*number, *text, slot.clone());
            }
        }
        for &(chip, pair) in pairs {
            self.pairs[chip][pair].done = end;
        }
        self.pairs[chip][pair].keep = keep;
    }

    /// Two chunks of the prompt that both chips read, or of one that begins now: the only one that waits, with nothing else
    /// to read on either chip.
    fn wave(&mut self) -> Option<Turn> {
        let mut begin = None;
        if self.wave.is_none() {
            let mut waiting = self.users.values().filter(|user| user.waits());
            let user = waiting.next().filter(|_| waiting.next().is_none())?;
            let (number, length, starts, whole) = (user.number, user.prompt.len(), self.starts(user), self.whole_starts(user));
            // Both go on from where both can, the end of a page, unless one alone is sooner done from where it can: two chips take about 0.63
            // of the time of one.
            let start = whole[0].min(whole[1]);
            let (alone, both) = (length - starts[0].max(starts[1]), length - start);
            let left = to_come([length, 0], start);
            let home = self.emptiest()[0];
            let room = self.pages == 0 || self.paged(1 - home) + length / PAGE + 1 <= self.pages * 3 / 4;
            if left < 2 || alone * 100 < both * 63 || !room || self.count_on(home) == USERS || self.reads.iter().any(|reads| !reads.is_empty()) {
                return None;
            }
            let free = |chip: usize| self.pairs[chip].iter().position(|pair| pair.users == [None; 2]);
            let pairs = [free(0)?, free(1)?];
            begin = Some(self.begins(&[(0, pairs[0]), (1, pairs[1])], [Some(number), None], start));
            for user in self.users.values_mut().filter(|user| user.number == number) {
                user.phase = Phase::Reads { chip: home, pair: pairs[home], which: 0 };
            }
            self.wave = Some(Wave { user: number, home, pairs, left });
        }
        let wave = self.wave.as_mut()?;
        wave.left -= 2;
        let (ahead, pairs, left) = (wave.home, wave.pairs, wave.left);
        self.waved = true;
        self.progress(&[(ahead, pairs[ahead]), (1 - ahead, pairs[1 - ahead])], 2);
        // A last chunk is one chip's.
        if left < 2 {
            self.part();
        }
        Some(Turn::Wave { ahead, pairs, begin })
    }

    /// The next job for the prompts: the wave's takes turns with all others.
    fn read(&mut self) -> Option<Turn> {
        if self.wave.as_ref().is_some_and(|wave| self.users.values().all(|user| user.number != wave.user)) {
            self.wave = None;
        }
        for (chip, reads) in self.reads.iter_mut().enumerate() {
            reads.retain(|&(pair, _)| self.pairs[chip][pair].users != [None; 2]);
        }
        if self.wave.is_none() || !self.waved {
            if let Some(turn) = self.wave() {
                return Some(turn);
            }
        }
        self.waved = false;
        let turn = self.read_apart();
        if turn.is_none() && self.wave.is_some() { self.wave() } else { turn }
    }

    /// A chunk on each chip that has a prompt of its own.
    fn read_apart(&mut self) -> Option<Turn> {
        let mut parts = [None, None];
        for chip in self.emptiest() {
            parts[chip] = self.read_on(chip);
        }
        parts.iter().any(Option::is_some).then_some(Turn::Read(parts))
    }

    /// What `chip` reads next.
    fn read_on(&mut self, chip: usize) -> Option<Part> {
        let Self { reads, pairs, .. } = self;
        reads[chip].retain(|&(pair, _)| pairs[chip][pair].users != [None; 2]);
        // Long ones take turns with all that come after them.
        if self.reads[chip].iter().all(|&(_, left)| left > LONG) {
            if let Some(part) = self.begin(chip) {
                return Some(part);
            }
        }
        let (pair, left) = self.reads[chip].pop_front()?;
        self.goes_on(chip, pair, left);
        Some(Part { pair, begin: None })
    }

    /// Notes the first of the `left` chunks of `chip`'s `pair` as done.
    fn goes_on(&mut self, chip: usize, pair: usize, left: usize) {
        self.progress(&[(chip, pair)], 1);
        if left == 1 {
            self.read_through(chip, pair);
        } else {
            self.reads[chip].push_back((pair, left - 1));
        }
    }

    /// The user whose prompt is read with `oldest`'s: of the others that wait the one that is nearest to it in length, if
    /// it is near, for the shorter one waits for the longer.
    fn partner(&self, oldest: &User) -> Option<u64> {
        let groups = |user: &User| user.prompt.len().div_ceil(TOKENS);
        let near = |user: &&User| {
            let (a, b) = (user.prompt.len().div_ceil(ROWS), oldest.prompt.len().div_ceil(ROWS));
            a.abs_diff(b) <= LONG.max(a.min(b) / 4)
        };
        let others = self.users.values().filter(|user| user.waits() && user.number != oldest.number && self.starts(user) == [0; CHIPS]);
        others.filter(near).min_by_key(|user| (groups(user).abs_diff(groups(oldest)), user.number)).map(|user| user.number)
    }

    /// Whether `chip` could begin a prompt at once and has none to read.
    fn idle(&self, chip: usize) -> bool {
        let free = |pair: &Pair| pair.users == [None; 2];
        self.reads[chip].is_empty() && self.count_on(chip) < USERS && self.pairs[chip].iter().any(free)
    }

    /// Begins to read the prompt that waits longest, if `chip` has a place for its user. A long one goes alone while the
    /// other chip has nothing to do: that one takes the next.
    fn begin(&mut self, chip: usize) -> Option<Part> {
        let pair = self.pairs[chip].iter().position(|pair| pair.users == [None; 2])?;
        let places = USERS.checked_sub(self.count_on(chip)).filter(|&places| places > 0)?;
        // The other chip may have more of a prompt, and a place for its user.
        let other = 1 - chip;
        let open = self.count_on(other) < USERS && self.pairs[other].iter().any(|pair| pair.users == [None; 2]);
        let mine = |user: &&User| {
            let starts = self.starts(user);
            !open || starts[chip] >= starts[other]
        };
        let oldest = self.users.values().filter(|user| user.waits()).filter(mine).min_by_key(|user| user.number)?;
        let start = self.starts(oldest)[chip];
        let alone = places == 1 || start > 0 || (oldest.prompt.len().div_ceil(ROWS) > LONG && self.idle(1 - chip));
        let second = self.partner(oldest).filter(|_| !alone);
        let oldest = oldest.number;
        let users = [Some(oldest), second];
        for user in self.users.values_mut() {
            if let Some(which) = users.iter().position(|&number| number == Some(user.number)) {
                user.phase = Phase::Reads { chip, pair, which };
            }
        }
        let begin = self.begins(&[(chip, pair)], users, start);
        let left = to_come([begin.prompts[0].len(), begin.prompts[1].len()], start);
        self.goes_on(chip, pair, left);
        Some(Part { pair, begin: Some(begin) })
    }

    /// The last chunk of `pair` goes out: whatever comes after it finds the prompts read.
    fn read_through(&mut self, chip: usize, pair: usize) {
        for user in self.users.values_mut() {
            if let Phase::Reads { chip: on, pair: own, which } = user.phase {
                if (on, own) == (chip, pair) {
                    user.phase = Phase::Read { chip, pair, which };
                }
            }
        }
    }

    /// The tokens of the step `chip` had under way: every token of a place that took part goes to its user in order, and
    /// its next goes on after the last. An empty list changes nothing.
    pub(super) fn stepped(&mut self, chip: usize, tokens: &[Vec<usize>; USERS]) {
        let Some(numbers) = self.under_way[chip].take() else { return };
        let (mut sum, mut took) = (0, 0);
        for user in self.users.values_mut() {
            if let Phase::Steps { chip: own, row } = user.phase {
                if let Some((_, at)) = user.next.filter(|_| own == chip && numbers[row] == user.number) {
                    user.made.extend(tokens[row].iter().map(|&token| token as i32));
                    if let Some(&last) = tokens[row].last() {
                        user.next = Some((last, at + tokens[row].len()));
                    }
                    if !tokens[row].is_empty() {
                        (sum, took) = (sum + tokens[row].len(), took + 1);
                    }
                }
            }
        }
        if self.trial.counts {
            self.trial.told(sum, took, self.worth);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(begin: &Begin) -> String {
        begin.from.as_ref().map_or(String::new(), |from| if from.rows % PAGE == 0 { format!(" after {}", from.rows / PAGE) } else { format!(" after {} and {}", from.rows / PAGE, from.rows % PAGE) })
    }

    /// Runs the board's jobs as the chips would, a step's tokens at once: the jobs, in short.
    fn run(board: &mut Board, most: usize) -> Vec<String> {
        let mut told = Vec::new();
        while let Some(turn) = (told.len() < most).then(|| board.turn()).flatten() {
            told.push(match turn {
                // Has a test of its own.
                Turn::Free(_) | Turn::Drop { .. } => continue,
                Turn::Wave { ahead, pairs: [one, two], begin } => {
                    format!("wave {ahead} {one} {two}{}", begin.map_or(String::new(), |begin| format!("={}{}", begin.prompts[0].len(), after(&begin))))
                }
                Turn::Admit { chip, from, row } => format!("admit {from:?} {chip}.{row}"),
                Turn::Read(parts) => {
                    let part = |part: Option<Part>| match part {
                        None => "-".to_string(),
                        Some(Part { pair, begin: None }) => format!("{pair}"),
                        Some(Part { pair, begin: Some(begin) }) => format!("{pair}={}+{}{}", begin.prompts[0].len(), begin.prompts[1].len(), after(&begin)),
                    };
                    let [one, two] = parts.map(part);
                    format!("read {one} {two}")
                }
                Turn::Step { at, tokens, .. } => {
                    (0..CHIPS).for_each(|chip| board.stepped(chip, &tokens[chip].map(|token| vec![token + 1])));
                    format!("step at {} {} | {} {}", at[0][0], at[0][1], at[1][0], at[1][1])
                }
            });
        }
        told
    }

    fn comes(board: &mut Board, key: u32, tokens: usize) {
        board.take(key, &vec![5; tokens], 0, false).unwrap();
        assert!(!board.ready(key, true));
    }

    #[test]
    fn mistral5_board_reads_moves_and_steps() {
        let mut board = Board::default();
        board.take(7, &[5; 300], 0, false).unwrap();
        board.take(8, &[5; 2000], 0, false).unwrap();
        // Nobody knows yet that these are whole.
        assert!(run(&mut board, 9).is_empty());
        assert!(!board.ready(7, true) && !board.ready(8, true));
        // A pair goes to one chip; the other only lends its experts.
        assert_eq!(run(&mut board, 9), ["read 0=300+2000 -", "read 0 -"]);
        assert!(board.ready(7, true) && board.ready(8, true));
        board.take(7, &[40], 300, true).unwrap();
        assert!(!board.ready(7, false));
        assert_eq!(run(&mut board, 9), ["admit Some((0, 0)) 0.0", "step at 300 0 | 0 0", "step at 301 0 | 0 0", "step at 302 0 | 0 0"]);
        assert_eq!(board.token(7), Some(41));
        board.take(7, &[41], 301, true).unwrap();
        assert_eq!(board.token(7), Some(42));
        assert!(board.take(7, &[41], 302, true).is_err());
        // A new prompt goes to the chip with fewer users. The chips have stepped since the last chunk.
        comes(&mut board, 9, 10);
        assert_eq!(run(&mut board, 2), ["read - 0=10+0", "step at 303 0 | 0 0"]);
        // The second user's place is on the chip that read it, and its first step goes with the other's.
        board.take(8, &[50], 2000, true).unwrap();
        board.take(9, &[60], 10, true).unwrap();
        let told = run(&mut board, 3);
        assert_eq!(told, ["admit Some((0, 1)) 0.1", "admit Some((0, 0)) 1.0", "step at 304 2000 | 10 0"]);
        assert_eq!((board.token(8), board.token(9)), (Some(51), Some(61)));
    }

    #[test]
    fn mistral5_board_gathers_short_prompts_while_others_step() {
        let hour = Duration::from_secs(3600);
        let mut board = Board { gather: hour, ..Board::default() };
        // Nobody steps: it is read at once.
        comes(&mut board, 1, 10);
        assert_eq!(run(&mut board, 9), ["read 0=10+0 -"]);
        assert!(board.ready(1, true));
        board.take(1, &[40], 10, true).unwrap();
        assert_eq!(run(&mut board, 2), ["admit Some((0, 0)) 0.0", "step at 10 0 | 0 0"]);
        // Three wait, whether or not there is a step to do, and the fourth starts them all.
        for key in 2..5 {
            comes(&mut board, key, 10 * key as usize);
            assert!(run(&mut board, 9).iter().all(|told| told.starts_with("step")));
            assert!(board.gathers().is_some_and(|rest| rest < hour));
        }
        comes(&mut board, 5, 50);
        assert!(board.gathers().is_none());
        assert_eq!(run(&mut board, 1), ["read 0=40+50 0=20+30"]);
        (2..6).for_each(|key| board.leave(key));
        run(&mut board, 9);
        // One that fills its place does not wait.
        comes(&mut board, 6, ROWS + 1);
        assert!(run(&mut board, 9).iter().any(|told| told.starts_with("read")));
        board.leave(6);
        run(&mut board, 9);
        // Nor does one whose time is up, or that nobody steps beside any more.
        comes(&mut board, 7, 10);
        assert!(run(&mut board, 9).iter().all(|told| told.starts_with("step")));
        board.gather = Duration::from_millis(1);
        std::thread::sleep(Duration::from_millis(2));
        assert!(run(&mut board, 9).iter().any(|told| told.starts_with("read")));
        board.leave(7);
        board.gather = hour;
        comes(&mut board, 8, 10);
        assert!(!run(&mut board, 9).iter().any(|told| told.starts_with("read")));
        board.leave(1);
        assert!(run(&mut board, 9).iter().any(|told| told.starts_with("read")));
    }

    #[test]
    fn mistral5_board_drops_users() {
        let mut board = Board::default();
        // A prompt of one token has nothing to read.
        board.take(1, &[9], 0, true).unwrap();
        assert_eq!(run(&mut board, 2), ["admit None 0.0", "step at 0 0 | 0 0"]);
        // A user that leaves during its step frees its place; the step's token is nobody's.
        assert!(matches!(board.turn(), Some(Turn::Step { .. })));
        board.leave(1);
        board.take(1, &[3], 0, true).unwrap();
        assert_eq!(board.turn(), Some(Turn::Free(Place::Row { chip: 0, row: 0 })));
        assert_eq!(board.turn(), Some(Turn::Admit { chip: 0, from: None, row: 0 }));
        // Nobody steps before both chips have told.
        board.stepped(0, &std::array::from_fn(|_| vec![77]));
        assert_eq!((board.token(1), board.turn()), (None, None));
        board.stepped(1, &std::array::from_fn(|_| vec![77]));
        run(&mut board, 1);
        assert_eq!(board.token(1), Some(4));
        // Prompts whose users left are read no further.
        comes(&mut board, 2, 2000);
        assert!(matches!(board.read(), Some(Turn::Read([None, Some(Part { pair: 0, begin: Some(_) })]))));
        board.leave(2);
        assert_eq!(board.read(), None);
    }

    #[test]
    fn mistral5_board_shares_users_between_the_chips() {
        let mut board = Board::default();
        for key in 0..31 {
            board.take(key, &[1], 0, true).unwrap();
        }
        let told = run(&mut board, 31);
        assert_eq!((told[0].as_str(), told[1].as_str(), told[30].as_str()), ("admit None 0.0", "admit None 1.0", "admit None 0.15"));
        // One place is left, on the second chip: one of two prompts gets it, and the other waits for a user to leave.
        comes(&mut board, 40, 4090);
        comes(&mut board, 41, 4090);
        assert_eq!(run(&mut board, 4), ["step at 0 0 | 0 0", "read - 0=4090+0", "step at 1 1 | 1 1", "read - 0"]);
        assert_eq!(run(&mut board, 1), ["step at 2 2 | 2 2"]);
        board.leave(4);
        assert_eq!(run(&mut board, 1), ["wave 0 0 1=4090"]);
        // A user too far ahead holds everybody who has a token.
        run(&mut board, 9);
        for user in board.users.values_mut() {
            user.made = [0].into();
        }
        board.users.get_mut(&3).unwrap().made.extend([0; FARTHEST]);
        assert!(run(&mut board, 1).is_empty());
    }

    #[test]
    fn mistral5_board_never_overfills_a_chip() {
        let mut board = Board::default();
        for key in 0..60 {
            comes(&mut board, key, 100 + 40 * key as usize % 3000);
        }
        run(&mut board, 200);
        assert_eq!([0, 1].map(|chip| board.count_on(chip)), [USERS; 2]);
        // Users leave in any order; those that wait take their places, on either chip.
        for key in (0..60).rev() {
            board.leave(key);
            run(&mut board, 200);
            assert!((0..CHIPS).all(|chip| board.count_on(chip) <= USERS));
        }
        assert!(board.users.is_empty() && board.pairs.as_flattened().iter().all(|pair| pair.users == [None; 2]));
    }

    #[test]
    fn mistral5_board_reads_on_both_chips_at_once() {
        let mut board = Board::default();
        (0..6).for_each(|key| comes(&mut board, key, 1000));
        assert_eq!(run(&mut board, 9), ["read 0=1000+1000 0=1000+1000", "read 1=1000+1000 -"]);
    }

    #[test]
    fn mistral5_board_reads_short_prompts_beside_a_long_one() {
        let mut board = Board::default();
        // Two long ones, a chip each.
        comes(&mut board, 1, 40 * ROWS);
        comes(&mut board, 2, 40 * ROWS);
        assert_eq!(run(&mut board, 2), [format!("read 0={0}+0 0={0}+0", 40 * ROWS), "read 0 0".into()]);
        // Either takes turns with what comes to its chip.
        (3..7).for_each(|key| comes(&mut board, key, 2 * ROWS));
        assert_eq!(run(&mut board, 4), ["read 1=2048+2048 1=2048+2048", "read 0 0", "read 1 1", "read 0 0"]);
    }

    #[test]
    fn mistral5_board_steps_within_a_chunk() {
        let step = |board: &mut Board| (0..CHIPS).for_each(|chip| board.stepped(chip, &std::array::from_fn(|_| vec![7])));
        let mut board = Board::default();
        assert_eq!(board.between(true), None);
        board.take(1, &[9], 0, true).unwrap();
        assert_eq!(run(&mut board, 2), ["admit None 0.0", "step at 0 0 | 0 0"]);
        comes(&mut board, 2, 100 * ROWS);
        assert!(matches!(board.turn(), Some(Turn::Wave { .. })));
        assert_eq!(board.between(false), None);
        assert!(matches!(board.between(true), Some(Turn::Step { at, .. }) if at[0][0] == 1));
        // The next step waits for both chips' last; one that comes meanwhile gets its place at once.
        assert_eq!(board.between(true), None);
        board.take(3, &[9], 0, true).unwrap();
        assert!(matches!(board.between(false), Some(Turn::Admit { chip: 0, from: None, row: 1 })));
        step(&mut board);
        assert!(matches!(board.between(true), Some(Turn::Step { at, .. }) if at[0][..2] == [2, 0]));
        step(&mut board);
        // Those who leave free their places, but the prompt being read only after the chunk.
        board.leave(2);
        board.leave(1);
        assert_eq!(board.between(false), Some(Turn::Free(Place::Row { chip: 0, row: 0 })));
        assert_eq!(board.between(false), None);
        assert!(matches!(board.turn(), Some(Turn::Free(Place::Pair { .. }))));
    }

    /// One step of the board, as the chips would do it, and whether it had guesses.
    fn guess(board: &mut Board) -> bool {
        let turn = board.turn().expect("a step was due");
        let Turn::Step { guess, tokens, .. } = turn else { panic!("not a step: {turn:?}") };
        (0..CHIPS).for_each(|chip| board.stepped(chip, &tokens[chip].map(|token| vec![token + 1])));
        guess
    }

    /// A user in its place on a chip, as if it had been admitted.
    fn seat(board: &mut Board, key: u32, chip: usize, row: usize) {
        board.take(key, &[9], 0, true).unwrap();
        board.users.get_mut(&key).unwrap().phase = Phase::Steps { chip, row };
    }

    /// One step of the board, as the chips would do it, every user getting `got` tokens and taking them back so that the
    /// board goes on, and whether the step had guesses. Jobs that are no steps on the way pass by.
    fn step_with(board: &mut Board, got: usize) -> bool {
        loop {
            let turn = board.turn().expect("a step was due");
            if let Turn::Step { guess, tokens, .. } = turn {
                (0..CHIPS).for_each(|chip| board.stepped(chip, &tokens[chip].map(|token| vec![token + 1; got])));
                for key in board.users.keys().copied().collect::<Vec<_>>() {
                    while board.token(key).is_some() {}
                }
                return guess;
            }
        }
    }

    /// With no guesses allowed, no step has any, however the users step.
    #[test]
    fn mistral5_board_never_guesses_without_a_number() {
        let mut board = Board::default();
        board.take(1, &[9], 0, true).unwrap();
        board.take(2, &[8], 0, true).unwrap();
        let mut steps = 0;
        while steps < 6 {
            match board.turn() {
                Some(Turn::Admit { .. } | Turn::Free(_) | Turn::Drop { .. }) => (),
                Some(Turn::Step { guess, tokens, .. }) => {
                    assert!(!guess, "a step with guesses without a number");
                    steps += 1;
                    (0..CHIPS).for_each(|chip| board.stepped(chip, &tokens[chip].map(|token| vec![token + 1])));
                    (1..3).for_each(|key| { board.token(key); });
                }
                other => panic!("expected a step: {other:?}"),
            }
        }
        assert_eq!(steps, 6);
    }

    /// A step with guesses needs every place: at most [`Board::guesses`] of them a chip, and then they all step with it.
    #[test]
    fn mistral5_board_guesses_need_every_place() {
        let mut board = Board { guesses: LEAP, ..Board::default() };
        let place = |board: &mut Board, key: u32, chip: usize, row: usize| {
            board.take(key, &[9], 0, true).unwrap();
            board.users.get_mut(&key).unwrap().phase = Phase::Steps { chip, row };
        };
        (1..5).for_each(|key| place(&mut board, key, 0, key as usize - 1));
        place(&mut board, 5, 1, 0);
        // Four on one chip and one on the other: a step with guesses.
        assert!(guess(&mut board));
        // A fifth on the first chip: more than the guesses allow.
        place(&mut board, 6, 0, 4);
        assert!(!guess(&mut board));
        // It leaves: its place goes back first, and then the guesses come again.
        board.leave(6);
        assert!(matches!(board.turn(), Some(Turn::Free(Place::Row { chip: 0, row: 4 }))));
        assert!(guess(&mut board));
    }

    /// A user with a guide takes part in no step with guesses.
    #[test]
    fn mistral5_board_a_guide_keeps_a_step_from_guessing() {
        use super::super::mistral5_guide::{Asker, Guide, Guided};
        struct Any;
        impl Guide for Any {
            fn first(&mut self) -> io::Result<Option<Vec<u8>>> {
                Ok(None)
            }
            fn after(&mut self, _: usize) -> io::Result<Option<Vec<u8>>> {
                Ok(None)
            }
        }
        let guide = Guided::new(Box::new(Any));
        Asker::start(64, || ()).unwrap().ask(&guide, None);
        guide.allowed().unwrap();
        let mut board = Board { guesses: LEAP, ..Board::default() };
        board.introduce(1, Vec::new(), None, Some(guide));
        board.take(1, &[9], 0, true).unwrap();
        board.users.get_mut(&1).unwrap().phase = Phase::Steps { chip: 0, row: 0 };
        board.take(2, &[8], 0, true).unwrap();
        board.users.get_mut(&2).unwrap().phase = Phase::Steps { chip: 0, row: 1 };
        assert!(!guess(&mut board));
        // Without the guide, the step guesses again.
        board.users.get_mut(&1).unwrap().guide = None;
        assert!(guess(&mut board));
    }

    /// A step that gives a user three tokens at once goes as three steps that give it one apiece.
    #[test]
    fn mistral5_board_guesses_give_every_token_at_once() {
        let none = || -> [Vec<usize>; USERS] { std::array::from_fn(|_| Vec::new()) };
        let mut board = Board { guesses: LEAP, ..Board::default() };
        board.take(1, &[9], 0, true).unwrap();
        assert!(matches!(board.turn(), Some(Turn::Admit { .. })));
        assert!(matches!(board.turn(), Some(Turn::Step { .. })));
        let mut tokens = none();
        tokens[0] = vec![5, 6, 7];
        board.stepped(0, &tokens);
        board.stepped(1, &none());
        // The tokens come one after the other, and the next step goes on with the last, three on.
        assert_eq!((board.token(1), board.token(1), board.token(1)), (Some(5), Some(6), Some(7)));
        assert!(matches!(board.turn(), Some(Turn::Step { tokens, at, .. }) if tokens[0][0] == 7 && at[0][0] == 3));
        board.stepped(0, &none());
        board.stepped(1, &none());
        assert!(board.take(1, &[7], 3, true).is_ok());
        // The same in three steps of one token.
        let mut other = Board { guesses: LEAP, ..Board::default() };
        other.take(1, &[9], 0, true).unwrap();
        assert!(matches!(other.turn(), Some(Turn::Admit { .. })));
        for token in [5, 6, 7] {
            assert!(matches!(other.turn(), Some(Turn::Step { .. })));
            let mut one = none();
            one[0] = vec![token];
            other.stepped(0, &one);
            other.stepped(1, &none());
        }
        assert_eq!((other.token(1), other.token(1), other.token(1)), (Some(5), Some(6), Some(7)));
        assert!(matches!(other.turn(), Some(Turn::Step { tokens, at, .. }) if tokens[0][0] == 7 && at[0][0] == 3));
        other.stepped(0, &none());
        other.stepped(1, &none());
        assert!(other.take(1, &[7], 3, true).is_ok());
        // Both boards end alike.
        assert_eq!(board.users[&1].next, other.users[&1].next);
        assert_eq!(board.users[&1].made, other.users[&1].made);
        assert_eq!(board.users[&1].taken, other.users[&1].taken);
    }

    /// A user at the end of its window, without room for [`LEAP`] tokens, keeps the step from having guesses.
    #[test]
    fn mistral5_board_a_user_near_the_end_of_its_window_does_not_guess() {
        let mut board = Board { guesses: LEAP, ..Board::default() };
        let place = |board: &mut Board, key: u32, chip: usize, row: usize| {
            board.take(key, &[9], 0, true).unwrap();
            board.users.get_mut(&key).unwrap().phase = Phase::Steps { chip, row };
        };
        place(&mut board, 1, 0, 0);
        place(&mut board, 2, 0, 1);
        // Both with room: a step with guesses.
        assert!(guess(&mut board));
        // One at the end of its window: none.
        board.users.get_mut(&2).unwrap().next = Some((9, WINDOW - 1));
        assert!(!guess(&mut board));
        // With room for exactly LEAP tokens: guesses again.
        board.users.get_mut(&2).unwrap().next = Some((9, WINDOW - LEAP));
        assert!(guess(&mut board));
    }

    /// With nothing that the guesses must pay for, every step has guesses, however the users do.
    #[test]
    fn mistral5_board_guesses_always_when_nothing_is_worth() {
        let mut board = Board { guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        for _ in 0..100 {
            assert!(step_with(&mut board, 1));
        }
    }

    /// Guesses that pay for themselves bring no rest, however long the users step.
    #[test]
    fn mistral5_board_guesses_that_pay_never_rest() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        for _ in 0..200 {
            assert!(step_with(&mut board, 3));
        }
    }

    /// Guesses that do not pay rest the board, and each rest that follows a bad one is twice as long, to 256.
    #[test]
    fn mistral5_board_guesses_that_do_not_pay_rest_longer_each_time() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        // The first step has no guesses to check, and the 16 after it tell the board that the guesses do not pay.
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
        for rest in [32, 64, 128, 256, 256] {
            for _ in 0..rest {
                assert!(!step_with(&mut board, 1));
            }
            for _ in 0..17 {
                assert!(step_with(&mut board, 1));
            }
        }
    }

    /// After a rest, users that get more tokens make the guesses pay again, and the guessing goes on; when they get
    /// fewer tokens again, the first rest is 32 as it was the first time.
    #[test]
    fn mistral5_board_guesses_that_pay_again_go_on_and_that_turn_bad_rest_32() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
        // The rest goes on with 3 tokens to every user.
        for _ in 0..32 {
            assert!(!step_with(&mut board, 3));
        }
        // The trial after the rest finds that they pay: the guessing goes on.
        for _ in 0..17 + 16 {
            assert!(step_with(&mut board, 3));
        }
        // When the users get 1 token again, the guesses turn bad, and the first rest is 32 as it was.
        for _ in 0..16 {
            assert!(step_with(&mut board, 1));
        }
        for _ in 0..32 {
            assert!(!step_with(&mut board, 1));
        }
    }

    /// Steps that could not have guesses at all do not shorten the rest: a fifth user on a chip keeps them away.
    #[test]
    fn mistral5_board_a_rest_goes_on_while_no_step_could_guess() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        (1..5).for_each(|key| seat(&mut board, key, 0, key as usize - 1));
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
        for _ in 0..10 {
            assert!(!step_with(&mut board, 1));
        }
        // A fifth on the chip: more than the guesses allow, so no step could guess, and the rest goes on untouched.
        seat(&mut board, 5, 0, 4);
        for _ in 0..50 {
            assert!(!step_with(&mut board, 1));
        }
        board.leave(5);
        // The rest goes on where it was: 22 more normal steps, then the trial.
        for _ in 0..22 {
            assert!(!step_with(&mut board, 1));
        }
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
    }

    /// A rest ends when a user joins: what the others write says nothing of its text.
    #[test]
    fn mistral5_board_a_new_user_ends_the_rest() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
        assert!(!step_with(&mut board, 1));
        assert!(board.trial.rest > 0);
        board.take(2, &[8], 0, true).unwrap();
        step_with(&mut board, 3);
        assert!(matches!(board.users[&2].phase, Phase::Steps { .. }));
        assert!(step_with(&mut board, 3));
    }

    /// Users that get 1 and 2 tokens have 1.5 on average, not 1.
    #[test]
    fn mistral5_board_guesses_pay_by_the_mean_of_all() {
        for (worth, pays) in [(1.45, true), (1.55, false)] {
            let mut board = Board { worth, guesses: LEAP, ..Board::default() };
            (1..5).for_each(|key| seat(&mut board, key, (key as usize - 1) / 2, (key as usize - 1) % 2));
            let mut all = true;
            for _ in 0..40 {
                let Some(Turn::Step { guess, .. }) = board.turn() else { panic!("a step was due") };
                all &= guess;
                (0..CHIPS).for_each(|chip| board.stepped(chip, &std::array::from_fn(|row| vec![7; 1 + row % 2])));
                (1..5).for_each(|key| while board.token(key).is_some() {});
            }
            assert_eq!(all, pays, "worth {worth}");
        }
    }

    /// One chip has no user: the means come from the users of the other chip alone.
    #[test]
    fn mistral5_board_the_mean_comes_from_the_chip_that_has_users() {
        let mut board = Board { worth: 1.5, guesses: LEAP, ..Board::default() };
        seat(&mut board, 1, 0, 0);
        for _ in 0..17 {
            assert!(step_with(&mut board, 1));
        }
        // The mean of the one user is below what the guesses must pay: the board rests 32.
        for _ in 0..32 {
            assert!(!step_with(&mut board, 1));
        }
    }

    /// A user that leaves during its step gives its tokens to nobody, and the one that takes its place keeps what it had.
    #[test]
    fn mistral5_board_a_user_that_leaves_during_its_step_gives_its_tokens_to_nobody() {
        let mut board = Board::default();
        board.take(1, &[9], 0, true).unwrap();
        assert!(matches!(board.turn(), Some(Turn::Admit { .. })));
        assert!(matches!(board.turn(), Some(Turn::Step { .. })));
        // The user leaves during its step, and another takes its place.
        board.leave(1);
        board.take(2, &[3], 0, true).unwrap();
        assert!(matches!(board.turn(), Some(Turn::Free(Place::Row { chip: 0, row: 0 }))));
        assert!(matches!(board.turn(), Some(Turn::Admit { chip: 0, from: None, row: 0 })));
        // The step's tokens are nobody's: the one that left is gone, and the one in its place keeps what it had.
        board.stepped(0, &std::array::from_fn(|_| vec![77]));
        board.stepped(1, &std::array::from_fn(|_| vec![77]));
        assert!(!board.users.contains_key(&1));
        assert!(board.users[&2].made.is_empty() && board.users[&2].next == Some((3, 0)));
    }

    /// A scheduler whose calls wait for all their tokens, and chips whose chunks have places to step in, in random order:
    /// everybody gets all tokens, whatever comes when.
    #[test]
    fn mistral5_board_never_stands_still() {
        for seed in 1..400u64 {
            let mut state = seed * 0x9E37_79B9_7F4A_7C15;
            let mut random = |below: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 16) % below
            };
            let mut board = Board::default();
            // Users to come, and those who run: their key, prompt and tokens to go.
            let mut coming: Vec<(u32, usize, usize)> = (0..40)
                .map(|key| {
                    let long = [300, 300, 3000, 30_000][random(4) as usize];
                    (key, 2 + random(long) as usize, 1 + random(40) as usize)
                })
                .collect();
            let mut running: Vec<(u32, usize, usize)> = Vec::new();
            let mut wanted: VecDeque<u32> = VecDeque::new();
            // Places to step in that the chunk under way still has, and the chips whose step is not done.
            let (mut places, mut steps) = (0, [false; CHIPS]);
            let mut idle = 0;
            while !(coming.is_empty() && running.is_empty()) {
                idle += 1;
                assert!(idle < 2000, "seed {seed}: {running:?} stand still, a call waits for {wanted:?}");
                if random(3) == 0 {
                    // The scheduler: in a call that waits, or at the next.
                    while let Some(&key) = wanted.front() {
                        if board.token(key).is_none() {
                            break;
                        }
                        wanted.pop_front();
                        idle = 0;
                        let user = running.iter_mut().find(|user| user.0 == key).unwrap();
                        user.2 -= 1;
                    }
                    if !wanted.is_empty() {
                        continue;
                    }
                    running.retain(|user| user.2 > 0);
                    let gone: Vec<u32> = board.users.keys().copied().filter(|key| running.iter().all(|user| user.0 != *key)).collect();
                    gone.into_iter().for_each(|key| board.leave(key));
                    for &(key, prompt, _) in &running {
                        let user = &board.users[&key];
                        let (last, cached, token) = (user.next.is_none(), user.taken.1, user.taken.0);
                        if board.ready(key, last) {
                            let (cached, token) = if last { (prompt - 1, 5) } else { (cached, token) };
                            board.take(key, &[token.into()], cached, true).unwrap();
                            wanted.push_back(key);
                        }
                    }
                    if running.len() < 32 && random(4) == 0 {
                        if let Some(user) = coming.pop() {
                            board.take(user.0, &vec![5; user.1 - 1], 0, false).unwrap();
                            running.push(user);
                        }
                    }
                } else if let Some(chip) = steps.iter().position(|&step| step).filter(|_| random(2) == 0) {
                    steps[chip] = false;
                    board.stepped(chip, &std::array::from_fn(|_| vec![7]));
                } else {
                    let turn = if places > 0 {
                        places -= 1;
                        board.between(random(3) == 0)
                    } else {
                        board.turn()
                    };
                    match turn {
                        Some(Turn::Step { .. }) => steps = [true; CHIPS],
                        Some(Turn::Read(_) | Turn::Wave { .. }) => (places, idle) = (45, 0),
                        _ => (),
                    }
                }
            }
        }
    }

    /// A call waits for the first token of a user while the others are as far ahead as they may be.
    #[test]
    fn mistral5_board_steps_for_a_newcomer_whatever_the_others_have() {
        let mut board = Board::default();
        board.take(1, &[9], 0, true).unwrap();
        run(&mut board, 2);
        comes(&mut board, 2, 100);
        assert!(!board.ready(2, true));
        assert!(matches!(board.turn(), Some(Turn::Read(_))));
        // Its prompt is being read: a call would wait.
        assert!(!board.ready(2, true));
        board.users.get_mut(&1).unwrap().made = [7; FARTHEST].into();
        assert_eq!(board.between(true), None);
        assert_eq!(board.turn(), None);
        assert!(board.ready(2, true));
        board.take(2, &[9], 100, true).unwrap();
        assert!(matches!(board.turn(), Some(Turn::Admit { .. })));
        assert!(matches!(board.turn(), Some(Turn::Free(Place::Pair { .. }))));
        assert!(matches!(board.turn(), Some(Turn::Step { .. })));
    }

    #[test]
    fn mistral5_board_reads_one_prompt_on_both_chips() {
        let mut board = Board::default();
        comes(&mut board, 1, 9 * ROWS);
        assert_eq!(run(&mut board, 1), ["wave 0 0 0=9216"]);
        // A short one gets in between; the last of five chunks is one chip's, and the other's place is free before.
        comes(&mut board, 2, 300);
        assert_eq!(run(&mut board, 2), ["read - 1=300+0", "wave 0 0 0"]);
        assert_eq!(board.turn(), Some(Turn::Free(Place::Pair { chip: 1, pair: 0 })));
        assert_eq!(run(&mut board, 9), ["read 0 -"]);
        assert!(board.ready(1, true) && board.ready(2, true));
        // A long one gets a chip: the other goes on alone from what it has.
        let mut board = Board::default();
        comes(&mut board, 1, 100 * ROWS);
        assert_eq!(run(&mut board, 2), ["wave 0 0 0=102400", "wave 0 0 0"]);
        comes(&mut board, 2, 100 * ROWS);
        assert_eq!(board.turn(), Some(Turn::Free(Place::Pair { chip: 1, pair: 0 })));
        assert_eq!(run(&mut board, 2), ["read 0 0=102400+0", "read 0 0"]);
        assert_eq!((board.reads[0][0], board.reads[1][0]), ((0, 44), (0, 48)));
        // Without room for a copy one chip reads.
        let mut board = Board { pages: 1100, ..Board::default() };
        comes(&mut board, 1, WINDOW - 1);
        assert_eq!(run(&mut board, 1), [format!("wave 0 0 0={}", WINDOW - 1)]);
        let mut board = Board { pages: 600, ..Board::default() };
        comes(&mut board, 1, WINDOW - 1);
        assert_eq!(run(&mut board, 1), [format!("read 0={}+0 -", WINDOW - 1)]);
    }

    #[test]
    fn mistral5_board_frees_places_before_others_get_them() {
        let mut board = Board::default();
        board.take(1, &[5; 301], 0, true).unwrap();
        run(&mut board, 3);
        // Its place in the pair went back when it had moved; its row does when it leaves, before the next user's.
        assert_eq!(board.users[&1].phase, Phase::Steps { chip: 0, row: 0 });
        board.leave(1);
        board.take(3, &[7], 0, true).unwrap();
        assert_eq!(board.turn(), Some(Turn::Free(Place::Row { chip: 0, row: 0 })));
        assert_eq!(board.turn(), Some(Turn::Admit { chip: 0, from: None, row: 0 }));
        // One that leaves while it is read.
        board.take(4, &vec![5; 5 * ROWS], 0, true).unwrap();
        assert!((0..9).any(|_| matches!(board.turn(), Some(Turn::Wave { .. }))));
        board.leave(4);
        assert_eq!(board.turn(), Some(Turn::Free(Place::Pair { chip: 0, pair: 0 })));
        assert_eq!(board.turn(), Some(Turn::Free(Place::Pair { chip: 1, pair: 0 })));
        assert!((0..9).all(|_| board.turn().is_none_or(|turn| !matches!(turn, Turn::Read(_) | Turn::Wave { .. }))));
    }

    #[test]
    fn mistral5_board_reads_a_long_prompt_alone_while_a_chip_is_idle() {
        let mut board = Board::default();
        comes(&mut board, 1, 200_000);
        comes(&mut board, 2, 190_000);
        assert_eq!(run(&mut board, 2), ["read 0=200000+0 0=190000+0", "read 0 0"]);
        // With both at work two go together.
        comes(&mut board, 3, 200_000);
        comes(&mut board, 4, 190_000);
        assert_eq!(run(&mut board, 1), ["read 1=200000+190000 0"]);
        // A lone prompt has all 2,048 rows of a chunk; with a second each has half.
        assert_eq!((chunks([4096, 0]), chunks([4097, 0]), chunks([4096, 1]), chunks([100, 0])), (2, 3, 4, 1));
    }

    /// A conversation's next turn goes on where the last prompt ended, on the chip or chips that read it.
    #[test]
    fn mistral5_board_goes_on_after_what_was_read() {
        let mut board = Board::default();
        let mut turn = |board: &mut Board, key: u32, found: usize, length: usize| {
            board.introduce(key, vec![5; found], None, None);
            let numbers = |first: u32| -> Vec<u32> { (0..(length / PAGE) as u32).map(|at| first + at).collect() };
            board.numbers(key, &numbers(100), &numbers(200), 0);
            board.take(key, &vec![5; length - found], found, false).unwrap();
            assert!(!board.ready(key, true));
            let told = run(board, 9);
            board.leave(key);
            told
        };
        assert_eq!(turn(&mut board, 1, 0, 5 * PAGE + 9), ["wave 0 0 0=10249", "wave 0 0 0", "wave 0 0 0"]);
        assert_eq!(turn(&mut board, 2, 5 * PAGE, 6 * PAGE + 9), ["wave 0 0 0=12297 after 5"]);
        assert_eq!(turn(&mut board, 3, 6 * PAGE, 6 * PAGE + 700), ["read 0=12988+0 after 6 -"]);
        // One chip has read further: it goes on alone.
        assert_eq!(turn(&mut board, 4, 6 * PAGE, 7 * PAGE + 1), ["wave 0 0 0=14337 after 6"]);
        assert_eq!(turn(&mut board, 5, 7 * PAGE, 7 * PAGE + 1), ["read 0=14337+0 after 7 -"]);
        // The scheduler's numbers do not count: after an answer that ran into a new page it offers that page, which no chip
        // has read, and of the states only the last.
        board.introduce(7, vec![5; 7 * PAGE], None, None);
        board.numbers(7, &(900..907).collect::<Vec<_>>(), &[0, 0, 0, 0, 0, 0, 950], 0);
        board.take(7, &[5; 1], 7 * PAGE, false).unwrap();
        assert!(!board.ready(7, true));
        assert_eq!(run(&mut board, 1), ["read 0=14337+0 after 7 -"]);
        board.leave(7);
        // Another text under the same numbers is read from its start, whatever the scheduler found.
        board.introduce(6, vec![6; 7 * PAGE], None, None);
        board.numbers(6, &(100..107).collect::<Vec<_>>(), &(200..207).collect::<Vec<_>>(), 0);
        board.take(6, &[6; 10], 7 * PAGE, false).unwrap();
        assert!(!board.ready(6, true));
        assert_eq!(run(&mut board, 1), ["wave 0 0 0=14346"]);
    }

    /// Turns of a talk go on where the prompt before ended, to 256 tokens, also in the middle of a page.
    #[test]
    fn mistral5_board_goes_on_where_a_prompt_ended() {
        let mut board = Board { ends: true, ..Board::default() };
        let mut turn = |board: &mut Board, key: u32, prompt: &[usize]| {
            board.introduce(key, prompt[..prompt.len() - 1].to_vec(), None, None);
            board.numbers(key, &[1; 9], &[1; 9], 0);
            board.take(key, &[prompt[prompt.len() - 1] as i64], prompt.len() - 1, false).unwrap();
            assert!(!board.ready(key, true));
            let told = run(board, 9);
            board.leave(key);
            told
        };
        let mut talk = vec![5; 2 * PAGE + 700];
        // Three chunks, the last one chip's alone.
        assert_eq!(turn(&mut board, 1, &talk), ["wave 0 0 0=4796", "read 0 -"]);
        talk.extend(vec![6; 1000]);
        assert_eq!(turn(&mut board, 2, &talk), ["read 0=5796+0 after 2 and 512 -"]);
        // A page filled meanwhile, and one begun.
        talk.extend(vec![7; 900]);
        assert_eq!(turn(&mut board, 3, &talk), ["read 0=6696+0 after 2 and 1536 -"]);
        talk.extend(vec![8; 30]);
        assert_eq!(turn(&mut board, 4, &talk), ["read 0=6726+0 after 3 and 512 -"]);
        // It parts from the second turn: what the first left still does.
        let mut other = talk[..2 * PAGE + 800].to_vec();
        other.extend([9; 50]);
        assert_eq!(turn(&mut board, 5, &other), ["read 0=4946+0 after 2 and 512 -"]);
        // A short one, which fills no page.
        assert_eq!(turn(&mut board, 6, &[3; 600]), ["read 0=600+0 -"]);
        assert_eq!(turn(&mut board, 7, &[3; 601]), ["read 0=601+0 after 0 and 512 -"]);
        assert_eq!(turn(&mut board, 8, &[3; 512]), ["read 0=512+0 -"]);
    }

    /// Conversations that grow and branch, a scheduler that gives numbers away again, and chips that do the board's jobs
    /// later, each at its own pace: pages and states are there when a chip comes to them, and no pool runs out.
    /// A user whose grammar is not made yet gets no place, and those who came later step meanwhile.
    #[test]
    fn mistral5_board_waits_for_a_grammar() {
        use super::super::mistral5_guide::{Asker, Guide, Guided};
        struct Any;
        impl Guide for Any {
            fn first(&mut self) -> io::Result<Option<Vec<u8>>> {
                Ok(None)
            }
            fn after(&mut self, _: usize) -> io::Result<Option<Vec<u8>>> {
                Ok(None)
            }
        }
        let guide = Guided::new(Box::new(Any));
        let mut board = Board::default();
        board.introduce(1, Vec::new(), None, Some(guide.clone()));
        board.introduce(2, Vec::new(), None, None);
        for key in [1, 2] {
            board.take(key, &[5], 0, true).unwrap();
        }
        assert!(matches!(board.turn(), Some(Turn::Admit { .. })));
        assert!(matches!(board.turn(), Some(Turn::Step { ref guides, .. }) if guides.as_flattened().iter().all(Option::is_none)));
        assert!(board.users[&1].phase == Phase::Prompt && matches!(board.users[&2].phase, Phase::Steps { .. }));
        Asker::start(64, || ()).unwrap().ask(&guide, None);
        guide.allowed().unwrap();
        (0..CHIPS).for_each(|chip| board.stepped(chip, &std::array::from_fn(|_| vec![7])));
        assert!(matches!(board.turn(), Some(Turn::Admit { .. })));
        assert!(matches!(board.turn(), Some(Turn::Step { ref guides, .. }) if guides.as_flattened().iter().flatten().count() == 1));
    }

    /// Equal prompts of two owners have no name in common, for whole pages nor for the ends between; of one owner all.
    #[test]
    fn mistral5_board_owners_share_nothing() {
        let mut board = Board { pages: 90, ends: true, ..Board::default() };
        for (key, owner) in [(1, 0), (2, 7), (3, 8), (4, 7)] {
            board.introduce(key, Vec::new(), None, None);
            board.own(key, owner);
            board.numbers(key, &[1, 2, 3], &[1, 2, 3], 1);
            board.take(key, &vec![5; 3 * PAGE + 1], 0, true).unwrap();
        }
        board.make_room();
        let names = |key: u32| (&board.users[&key].texts, &board.users[&key].ends, &board.users[&key].pages);
        assert_eq!((names(2).0.len(), names(2).1.len(), names(2).2.len()), (3, 3 * PAGE / GRAIN, 3));
        assert_eq!(names(2), names(4));
        for (one, other) in [(1, 2), (1, 3), (2, 3)] {
            let (one, other) = (names(one), names(other));
            assert!(one.0.iter().all(|name| !other.0.contains(name)));
            assert!(one.1.iter().all(|name| !other.1.contains(name)));
            assert!(one.2.iter().all(|name| !other.2.contains(name)));
        }
    }

    #[test]
    fn mistral5_board_keeps_what_the_chips_have() {
        use super::super::mistral5_pages::{texts, texts_by, Pages};
        use std::sync::Arc;
        const POOL: usize = 90;
        let (mut reused, mut read, mut dropped, mut parted, mut least) = (0, 0, 0, 0, POOL);
        for seed in 1..30u64 {
            let mut state = seed * 0x9E37_79B9_7F4A_7C15;
            let mut random = |below: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 16) as usize % below
            };
            let mut board = Board { pages: POOL, ends: seed % 2 == 1, ..Board::default() };
            // What lies in every page: the text up to the end of each grain.
            let mut lies = [[[0u64; PAGE / GRAIN]; POOL]; CHIPS];
            // A chip's places: rows, then pairs; and what it reads in each pair.
            let mut chips: Vec<Pages> = (0..CHIPS).map(|_| Pages::new(POOL, USERS + 2 * PAIRS)).collect();
            let mut reads: Vec<Vec<Option<(Begin, usize)>>> = (0..CHIPS).map(|_| (0..PAIRS).map(|_| None).collect()).collect();
            let mut jobs: [VecDeque<Arc<Turn>>; CHIPS] = Default::default();
            // The scheduler: a number for every text it has seen, the oldest given to the next.
            let mut numbers: VecDeque<(u64, u32)> = (1..220).map(|number| (0, number)).collect();
            let mut number = |text: u64| {
                let at = numbers.iter().position(|&(own, _)| own == text).unwrap_or(0);
                let (_, number) = numbers.remove(at).unwrap();
                numbers.push_back((text, number));
                number
            };
            let mut talks: Vec<Vec<usize>> = (0..6).map(|talk| vec![talk % 2; 3 * PAGE]).collect();
            let mut running: Vec<(u32, usize)> = Vec::new();
            for key in 0..4000u32 {
                if running.len() < 6 && random(4) == 0 {
                    let talk = &mut talks[random(6)];
                    talk.extend(vec![2 + random(3); random(2 * PAGE)]);
                    if talk.len() > 12 * PAGE {
                        talk.truncate(random(12) * PAGE + 100);
                    }
                    let hashes = texts(talk);
                    let given: [Vec<u32>; 2] = [1, 2].map(|kind| hashes.iter().map(|&text| number(text.wrapping_mul(kind) | 1)).collect());
                    let found = random(hashes.len() + 1) * PAGE;
                    board.introduce(key, talk[..found].to_vec(), None, None);
                    board.numbers(key, &given[0], &given[1], [0, 1, 4][seed as usize % 3]);
                    let rest: Vec<i64> = talk[found..].iter().map(|&token| token as i64).collect();
                    if rest.is_empty() {
                        board.leave(key);
                        continue;
                    }
                    board.take(key, &rest, found, false).unwrap();
                    board.ready(key, true);
                    running.push((key, 40 + random(200)));
                }
                running.iter_mut().for_each(|user| user.1 -= 1);
                running.iter().filter(|user| user.1 == 0).for_each(|user| board.leave(user.0));
                running.retain(|user| user.1 > 0);
                for _ in 0..random(4) {
                    let Some(turn) = board.turn() else { break };
                    let turn = Arc::new(turn);
                    jobs.iter_mut().for_each(|jobs| jobs.push_back(turn.clone()));
                }
                // Chip 0 may be ahead of chip 1 or behind it, but both do a chunk together.
                for chip in 0..CHIPS {
                    for _ in 0..random(5) {
                        let Some(turn) = jobs[chip].pop_front() else { break };
                        let (pages, lies) = (&mut chips[chip], &mut lies[chip]);
                        let mut chunk = |pair: usize, begin: Option<&Begin>, rows: Option<usize>, saves: bool| {
                            let place = USERS + 2 * pair;
                            if let Some(begin) = begin {
                                (0..2).for_each(|which| pages.release(place + which));
                                let mut done = 0;
                                if let Some(From { rows, pages: blocks, texts, state }) = &begin.from {
                                    assert_eq!(pages.found(blocks, texts), blocks.len(), "seed {seed}, key {key}, chip {chip}");
                                    // Both chips are at the same chunk in truth: the other's state may come a little later.
                                    if let Some(state) = state.wait(std::time::Duration::ZERO) {
                                        assert_eq!(state[..], texts.last().unwrap().to_le_bytes());
                                    }
                                    pages.share(place, &blocks[..rows / PAGE]);
                                    if rows % PAGE != 0 {
                                        let (from, to) = pages.part(place, blocks[rows / PAGE]).unwrap();
                                        let own = rows % PAGE / GRAIN;
                                        let copy = lies[from as usize];
                                        lies[to as usize][..own].copy_from_slice(&copy[..own]);
                                        parted += 1;
                                    }
                                    for (at, text) in texts_by(&begin.prompts[0][..*rows], GRAIN).into_iter().enumerate() {
                                        assert_eq!(lies[pages.of(place)[at * GRAIN / PAGE] as usize][at % (PAGE / GRAIN)], text, "seed {seed}, key {key}, chip {chip}, grain {at}");
                                    }
                                    done = *rows;
                                    reused += blocks.len();
                                }
                                reads[chip][pair] = Some((begin.clone(), done));
                            }
                            let (begin, done) = reads[chip][pair].as_mut().unwrap();
                            let lengths = [begin.prompts[0].len(), begin.prompts[1].len()];
                            let (from, end) = (*done, *done + rows.unwrap_or(if lone(lengths) { 2 * ROWS } else { ROWS }));
                            *done = end;
                            for (which, keep) in begin.keep.iter().enumerate() {
                                let length = begin.prompts[which].len();
                                if length > 0 {
                                    pages.ensure(place + which, length, end).unwrap();
                                    let own = pages.of(place + which);
                                    let texts = texts_by(&begin.prompts[which], GRAIN);
                                    for at in from / GRAIN..end.min(length) / GRAIN {
                                        lies[own[at * GRAIN / PAGE] as usize][at % (PAGE / GRAIN)] = texts[at];
                                    }
                                    // The user's answer goes behind its prompt, over what lay there.
                                    if end >= length && length % PAGE != 0 {
                                        lies[own[length / PAGE] as usize][length % PAGE / GRAIN..].fill(1);
                                    }
                                }
                                for &(last, number, text) in keep.pages.iter().filter(|page| (from + 1..=end).contains(&page.0)) {
                                    pages.keep(place + which, (last - 1) / PAGE, number, text);
                                    read += 1;
                                }
                                for (_, _, text, slot) in keep.states.iter().filter(|state| saves && (from + 1..=end).contains(&state.0)) {
                                    slot.fill(text.to_le_bytes().to_vec());
                                }
                            }
                        };
                        match &*turn {
                            Turn::Read(parts) => {
                                if let Some(Part { pair, begin }) = &parts[chip] {
                                    chunk(*pair, begin.as_ref(), None, true);
                                }
                            }
                            Turn::Wave { ahead, pairs, begin } => chunk(pairs[chip], begin.as_ref(), Some(4 * ROWS), chip == *ahead),
                            Turn::Drop { chip: own, number } if *own == chip => {
                                pages.forget(*number);
                                dropped += 1;
                            }
                            Turn::Free(Place::Pair { chip: own, pair }) if *own == chip => {
                                (0..2).for_each(|which| pages.release(USERS + 2 * pair + which));
                            }
                            _ => (),
                        }
                        least = least.min(chips[chip].spare());
                        assert_eq!(chips[chip].evicted, 0, "seed {seed}, key {key}: chip {chip} had to make room itself");
                    }
                }
            }
        }
        let told = format!("{reused} pages reused, {read} read, {dropped} dropped, {parted} went on in a page, never fewer than {least} free");
        println!("{told}");
        assert!(reused > 2000 && read > 2000 && dropped > 2000 && parted > 300 && least < POOL / 2, "{told}");
    }
}
