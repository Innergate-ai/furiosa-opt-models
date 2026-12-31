//! Who is where on the chips of NemoChonk Nano's server ([`super::mistral5_server`]), and what comes next (innergate,
//! 2026-12-31). A user stays on the chip that reads its prompt; both step at once, and read a chunk of a pair each at
//! once. It touches no chip, and needs nothing but `std`: `rustc --test` runs its tests alone.

use std::collections::{HashMap, VecDeque};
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
/// A chip's pairs of prompts that are read or wait for their users' last tokens.
pub(super) const PAIRS: usize = USERS / 2;
/// A pair with more chunks to come than this lets others in between: a text of a million tokens takes minutes.
const LONG: usize = 8;
/// Entries of a page.
const PAGE: usize = 2048;
/// Tokens a prompt's rows come in groups of.
const TOKENS: usize = 128;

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
    pub(super) begin: Option<[Vec<usize>; 2]>,
}

/// What the chips do next.
#[derive(Debug, PartialEq)]
pub(super) enum Turn {
    /// Moves a user to its place on its chip: from its place in a pair, or with no token read.
    Admit { chip: usize, from: Option<(usize, usize)>, row: usize },
    /// A step of both: every place's token and position.
    Step { tokens: [[usize; USERS]; CHIPS], at: [[usize; USERS]; CHIPS] },
    /// A chunk of both; one of them may have nothing to read.
    Read([Option<Part>; CHIPS]),
    /// Two chunks of one lone prompt, the first by the chip `ahead`, the next by the other: each has a pair for it. With the
    /// prompt first. Afterwards both chips have all of it so far.
    Wave { ahead: usize, pairs: [usize; CHIPS], begin: Option<Vec<usize>> },
    /// Gives back the memory of a place.
    Free(Place),
}

/// A pair of prompts.
#[derive(Clone, Copy, Default)]
struct Pair {
    /// The users that still need it.
    users: [Option<u64>; 2],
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

/// The users and what the chips do for them.
#[derive(Default)]
pub(super) struct Board {
    pub(super) users: HashMap<u32, User>,
    /// Users so far.
    count: u64,
    pairs: [[Pair; PAIRS]; CHIPS],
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

impl Board {
    /// Takes tokens of a call: `keep` if the last of them is a prompt's last or the user's newest.
    pub(super) fn take(&mut self, key: u32, tokens: &[i64], cached: usize, keep: bool) -> io::Result<()> {
        if cached == 0 {
            self.leave(key);
            self.count += 1;
            let user = User {
                number: self.count,
                phase: Phase::Prompt,
                prompt: Vec::new(),
                whole: false,
                next: None,
                made: VecDeque::new(),
                taken: (0, 0),
            };
            self.users.insert(key, user);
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
        if let Some(turn) = self.admit() {
            return Some(turn);
        }
        // The chips step once between two chunks.
        let steps = self.steps();
        if !steps || self.stepped {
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

    /// The step of all who are in their places, noted as under way.
    fn step(&mut self) -> Turn {
        let (mut tokens, mut at, mut numbers) = ([[0; USERS]; CHIPS], [[0; USERS]; CHIPS], [[0; USERS]; CHIPS]);
        for (chip, row, user) in self.placed() {
            if let Some(next) = user.next.filter(|&(_, at)| at < WINDOW) {
                ((tokens[chip][row], at[chip][row]), numbers[chip][row]) = (next, user.number);
            }
        }
        self.under_way = numbers.map(Some);
        Turn::Step { tokens, at }
    }

    /// A place for a user whose first step is due, the oldest first.
    fn admit(&mut self) -> Option<Turn> {
        let due = self.users.values().filter(|user| user.next.is_some());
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

    /// The pages that the users of `chip` have, a new one for each included.
    fn paged(&self, chip: usize) -> usize {
        let on = self.users.values().filter(|user| user.phase.chip() == Some(chip));
        on.map(|user| user.prompt.len().max(user.next.map_or(0, |(_, at)| at)) / PAGE + 1).sum()
    }

    /// Two chunks of the prompt that both chips read, or of one that begins now: the only one that waits, with nothing else
    /// to read on either chip.
    fn wave(&mut self) -> Option<Turn> {
        let mut begin = None;
        if self.wave.is_none() {
            let mut waiting = self.users.values().filter(|user| user.waits());
            let user = waiting.next().filter(|_| waiting.next().is_none())?;
            let (number, prompt, left) = (user.number, &user.prompt, chunks([user.prompt.len(), 0]));
            let home = self.emptiest()[0];
            let room = self.pages == 0 || self.paged(1 - home) + prompt.len() / PAGE + 1 <= self.pages * 3 / 4;
            if left < 2 || !room || self.count_on(home) == USERS || self.reads.iter().any(|reads| !reads.is_empty()) {
                return None;
            }
            let free = |chip: usize| self.pairs[chip].iter().position(|pair| pair.users == [None; 2]);
            let pairs = [free(0)?, free(1)?];
            begin = Some(prompt.clone());
            (0..CHIPS).for_each(|chip| self.pairs[chip][pairs[chip]].users = [Some(number), None]);
            for user in self.users.values_mut().filter(|user| user.number == number) {
                user.phase = Phase::Reads { chip: home, pair: pairs[home], which: 0 };
            }
            self.wave = Some(Wave { user: number, home, pairs, left });
        }
        let wave = self.wave.as_mut()?;
        wave.left -= 2;
        let (ahead, pairs, left) = (wave.home, wave.pairs, wave.left);
        self.waved = true;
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
        let others = self.users.values().filter(|user| user.waits() && user.number != oldest.number);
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
        let oldest = self.users.values().filter(|user| user.waits()).min_by_key(|user| user.number)?;
        let alone = places == 1 || (oldest.prompt.len().div_ceil(ROWS) > LONG && self.idle(1 - chip));
        let second = self.partner(oldest).filter(|_| !alone);
        let oldest = oldest.number;
        let users = [Some(oldest), second];
        let prompts = users.map(|number| {
            let mut prompt = Vec::new();
            for user in self.users.values_mut().filter(|user| Some(user.number) == number) {
                let which = usize::from(Some(user.number) == users[1]);
                user.phase = Phase::Reads { chip, pair, which };
                prompt.clone_from(&user.prompt);
            }
            prompt
        });
        self.pairs[chip][pair].users = users;
        self.goes_on(chip, pair, chunks([prompts[0].len(), prompts[1].len()]));
        Some(Part { pair, begin: Some(prompts) })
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

    /// The tokens of the step `chip` had under way.
    pub(super) fn stepped(&mut self, chip: usize, tokens: &[usize; USERS]) {
        let Some(numbers) = self.under_way[chip].take() else { return };
        for user in self.users.values_mut() {
            if let Phase::Steps { chip: own, row } = user.phase {
                if let Some((_, at)) = user.next.filter(|_| own == chip && numbers[row] == user.number) {
                    user.made.push_back(tokens[row] as i32);
                    user.next = Some((tokens[row], at + 1));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the board's jobs as the chips would, a step's tokens at once: the jobs, in short.
    fn run(board: &mut Board, most: usize) -> Vec<String> {
        let mut told = Vec::new();
        while let Some(turn) = (told.len() < most).then(|| board.turn()).flatten() {
            told.push(match turn {
                // Has a test of its own.
                Turn::Free(_) => continue,
                Turn::Wave { ahead, pairs: [one, two], begin } => {
                    format!("wave {ahead} {one} {two}{}", begin.map_or(String::new(), |prompt| format!("={}", prompt.len())))
                }
                Turn::Admit { chip, from, row } => format!("admit {from:?} {chip}.{row}"),
                Turn::Read(parts) => {
                    let part = |part: Option<Part>| match part {
                        None => "-".to_string(),
                        Some(Part { pair, begin: None }) => format!("{pair}"),
                        Some(Part { pair, begin: Some([a, b]) }) => format!("{pair}={}+{}", a.len(), b.len()),
                    };
                    let [one, two] = parts.map(part);
                    format!("read {one} {two}")
                }
                Turn::Step { at, tokens } => {
                    (0..CHIPS).for_each(|chip| board.stepped(chip, &tokens[chip].map(|token| token + 1)));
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
        board.stepped(0, &[77; USERS]);
        assert_eq!((board.token(1), board.turn()), (None, None));
        board.stepped(1, &[77; USERS]);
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
        let step = |board: &mut Board| (0..CHIPS).for_each(|chip| board.stepped(chip, &[7; USERS]));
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
                    board.stepped(chip, &[7; USERS]);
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
}
