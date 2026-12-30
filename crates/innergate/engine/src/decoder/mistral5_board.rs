//! Who is where on the chips of NemoChonk Nano's server ([`super::mistral5_server`]), and what comes next (innergate,
//! 2026-12-30). It touches no chip, and needs nothing but `std`: `rustc --test` runs its tests alone.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::time::{Duration, Instant};

/// Users a step, groups of them that step in turn, and a prompt's tokens a chunk, as the engine has them.
pub(super) const USERS: usize = 16;
pub(super) const GROUPS: usize = 2;
pub(super) const ROWS: usize = 1024;
/// Tokens of a user, its prompt and its answer together.
pub(super) const WINDOW: usize = 1 << 20;
/// A group steps while one of its users has fewer tokens than this that no call took.
const AHEAD: usize = 3;
/// It waits for a user with this many: nobody can sit out a step, which moves every user of the group on.
const FARTHEST: usize = 6;
/// Chunks that the second chip has not done, the one at the first chip with them: one more waits for nothing but to delay
/// the steps behind it.
const BEHIND: usize = 2;
/// Pairs of prompts that are read or wait for their users' last tokens.
pub(super) const PAIRS: usize = USERS / 2;
/// A pair with more chunks to come than this lets others in between: a text of a million tokens takes minutes.
const LONG: usize = 8;
/// A prompt of more chunks waits for another, 1% of its own time, for a chunk takes as long with one text as with two.
const LONGER: usize = 32;
const PATIENCE: Duration = Duration::from_millis(10);
const MOST_PATIENCE: Duration = Duration::from_secs(2);
/// Tokens a prompt's rows come in groups of.
const TOKENS: usize = 128;

/// Where a user is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Phase {
    /// Its prompt comes in, or waits to be read.
    Prompt,
    /// Its prompt, one of the two of a pair, is on its way through the first chip.
    Reads { pair: usize, which: usize },
    /// Its prompt is read; its place waits for the last token.
    Read { pair: usize, which: usize },
    /// It is in place `row` of `group`.
    Steps { group: usize, row: usize },
}

pub(super) struct User {
    /// Tells a user from the one that had its key before.
    number: u64,
    phase: Phase,
    /// The prompt but its last token.
    prompt: Vec<usize>,
    /// Whether `prompt` has all of it.
    whole: bool,
    /// When the first chip first could have begun it.
    since: Option<Instant>,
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
    Row { group: usize, row: usize },
    Pair(usize),
}

/// What the first chip does next.
#[derive(Debug, PartialEq)]
pub(super) enum Turn {
    /// Moves a user to its place: from its place in a pair, or with no token read.
    Admit { from: Option<(usize, usize)>, group: usize, row: usize },
    /// A step: every place's token and position.
    Step { group: usize, tokens: [usize; USERS], at: [usize; USERS] },
    /// Begins to read a pair of prompts; the second may be empty.
    Begin { pair: usize, prompts: [Vec<usize>; 2] },
    /// The next chunk of the pair that is being read.
    Chunk { pair: usize },
    /// Gives back the memory of a place.
    Free(Place),
}

/// A pair of prompts.
#[derive(Clone, Copy, Default)]
struct Pair {
    /// The users that still need it.
    users: [Option<u64>; 2],
}

/// The users and what the chips do for them.
#[derive(Default)]
pub(super) struct Board {
    pub(super) users: HashMap<u32, User>,
    /// Users so far.
    count: u64,
    pairs: [Pair; PAIRS],
    /// Places whose users have left.
    left: VecDeque<Place>,
    /// The pairs being read and their chunks to come, the next first.
    reads: VecDeque<(usize, usize)>,
    /// The users of the step a group has under way, by place.
    under_way: [Option<[u64; USERS]>; GROUPS],
    /// Chunks given out that the second chip has not done.
    behind: usize,
    /// Whether a group stepped since the last chunk of a prompt.
    stepped: [bool; GROUPS],
    /// Whether a long prompt waits a little for another to be read with.
    pub(super) patient: bool,
    /// The end of such a wait.
    pub(super) waits: Option<Instant>,
    pub(super) failed: Option<String>,
    pub(super) closing: bool,
}

/// The chunks that prompts of these lengths take together.
fn chunks(lengths: [usize; 2]) -> usize {
    lengths[0].max(lengths[1]).div_ceil(ROWS)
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
                since: None,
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
            if let Phase::Steps { group, row } = user.phase {
                self.left.push_back(Place::Row { group, row });
            }
            self.release(user.number);
        }
    }

    fn release(&mut self, number: u64) {
        for (at, pair) in self.pairs.iter_mut().enumerate() {
            if pair.users.contains(&Some(number)) {
                pair.users = pair.users.map(|user| user.filter(|&other| other != number));
                if pair.users == [None; 2] {
                    self.left.push_back(Place::Pair(at));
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
        !user.whole || matches!(user.phase, Phase::Read { .. })
    }

    /// The users in `group`'s places.
    fn placed(&self, group: usize) -> impl Iterator<Item = (usize, &User)> {
        self.users.values().filter_map(move |user| match user.phase {
            Phase::Steps { group: own, row } if own == group => Some((row, user)),
            _ => None,
        })
    }

    /// Whether `group` can step now.
    fn steps(&self, group: usize) -> bool {
        let wants = |user: &User| user.made.len() < AHEAD && user.next.is_some_and(|(_, at)| at < WINDOW);
        self.under_way[group].is_none()
            && self.placed(group).any(|(_, user)| wants(user))
            && self.placed(group).all(|(_, user)| user.made.len() < FARTHEST)
    }

    /// The first free place, group by group: a group alone leaves the chips more time for prompts.
    fn free(&self) -> Option<(usize, usize)> {
        (0..GROUPS).flat_map(|group| (0..USERS).map(move |row| (group, row)))
            .find(|&(group, row)| self.placed(group).all(|(other, _)| other != row))
    }

    /// The first chip's next job, noted as done: `None` to wait for a change.
    pub(super) fn turn(&mut self) -> Option<Turn> {
        // Before anybody else gets the place.
        if let Some(place) = self.left.pop_front() {
            return Some(Turn::Free(place));
        }
        // Users whose first step is due, the oldest first.
        let due = self.users.values_mut().filter(|user| user.next.is_some());
        let due = due.filter(|user| match user.phase {
            Phase::Read { .. } => true,
            Phase::Prompt => user.prompt.is_empty(),
            _ => false,
        });
        if let Some(number) = due.map(|user| user.number).min() {
            if let Some((group, row)) = self.free() {
                let user = self.users.values_mut().find(|user| user.number == number).expect("just seen");
                let from = match user.phase {
                    Phase::Read { pair, which } => Some((pair, which)),
                    _ => None,
                };
                user.phase = Phase::Steps { group, row };
                self.release(number);
                return Some(Turn::Admit { from, group, row });
            }
        }
        // Every group that can steps once between two chunks.
        let group = (0..GROUPS).filter(|&group| self.steps(group)).min_by_key(|&group| self.stepped[group]);
        if group.is_none_or(|group| self.stepped[group]) {
            if let Some(turn) = (self.behind < BEHIND).then(|| self.read()).flatten() {
                self.behind += 1;
                self.stepped = [false; GROUPS];
                return Some(turn);
            }
        }
        let group = group?;
        self.stepped[group] = true;
        let (mut tokens, mut at, mut numbers) = ([0; USERS], [0; USERS], [0; USERS]);
        for (row, user) in self.placed(group) {
            if let Some(next) = user.next.filter(|&(_, at)| at < WINDOW) {
                ((tokens[row], at[row]), numbers[row]) = (next, user.number);
            }
        }
        self.under_way[group] = Some(numbers);
        Some(Turn::Step { group, tokens, at })
    }

    /// The next job for the prompts.
    fn read(&mut self) -> Option<Turn> {
        let Self { reads, pairs, .. } = self;
        reads.retain(|&(pair, _)| pairs[pair].users != [None; 2]);
        // Long ones take turns with all that come after them.
        if self.reads.iter().all(|&(_, left)| left > LONG) {
            if let Some(turn) = self.begin() {
                return Some(turn);
            }
        }
        let (pair, left) = self.reads.pop_front()?;
        self.goes_on(pair, left);
        Some(Turn::Chunk { pair })
    }

    /// Notes the first of the `left` chunks of `pair` as done.
    fn goes_on(&mut self, pair: usize, left: usize) {
        if left == 1 {
            self.read_through(pair);
        } else {
            self.reads.push_back((pair, left - 1));
        }
    }

    /// The user whose prompt is read with `oldest`'s: of the others that wait the one that is nearest to it in length, if
    /// it is near, for the shorter one waits for the longer.
    fn partner(&self, oldest: &User) -> Option<u64> {
        let groups = |user: &User| user.prompt.len().div_ceil(TOKENS);
        let near = |user: &&User| {
            let (a, b) = (chunks([user.prompt.len(), 0]), chunks([oldest.prompt.len(), 0]));
            a.abs_diff(b) <= LONG.max(a.min(b) / 4)
        };
        let others = self.users.values().filter(|user| user.waits() && user.number != oldest.number);
        others.filter(near).min_by_key(|user| (groups(user).abs_diff(groups(oldest)), user.number)).map(|user| user.number)
    }

    /// Begins to read the prompt that waits longest.
    fn begin(&mut self) -> Option<Turn> {
        let pair = self.pairs.iter().position(|pair| pair.users == [None; 2])?;
        let waits = |user: &&User| user.waits();
        let now = Instant::now();
        self.users.values_mut().filter(|user| waits(&&**user)).for_each(|user| _ = user.since.get_or_insert(now));
        let mut until: Option<Instant> = None;
        let mut turn: Vec<&User> = self.users.values().filter(waits).collect();
        turn.sort_by_key(|user| user.number);
        let found = turn.into_iter().find_map(|oldest| {
            let second = self.partner(oldest);
            let long = chunks([oldest.prompt.len(), 0]);
            if self.patient && second.is_none() && long > LONGER {
                let end = oldest.since? + (PATIENCE * long as u32).min(MOST_PATIENCE);
                if end > now {
                    until = Some(until.map_or(end, |other| other.min(end)));
                    return None;
                }
            }
            Some((oldest.number, second))
        });
        self.waits = until;
        let (oldest, second) = found?;
        let users = [Some(oldest), second];
        let prompts = users.map(|number| {
            let mut prompt = Vec::new();
            for user in self.users.values_mut().filter(|user| Some(user.number) == number) {
                let which = usize::from(Some(user.number) == users[1]);
                user.phase = Phase::Reads { pair, which };
                prompt.clone_from(&user.prompt);
            }
            prompt
        });
        self.pairs[pair].users = users;
        self.goes_on(pair, chunks([prompts[0].len(), prompts[1].len()]));
        Some(Turn::Begin { pair, prompts })
    }

    /// The last chunk of `pair` goes out: whatever comes after it finds the prompts read, on either chip.
    fn read_through(&mut self, pair: usize) {
        for user in self.users.values_mut() {
            if let Phase::Reads { pair: own, which } = user.phase {
                if own == pair {
                    user.phase = Phase::Read { pair, which };
                }
            }
        }
    }

    /// The second chip has done a chunk.
    pub(super) fn chunked(&mut self) {
        self.behind -= 1;
    }

    /// The tokens of the step `group` had under way.
    pub(super) fn stepped(&mut self, group: usize, tokens: &[usize; USERS]) {
        let Some(numbers) = self.under_way[group].take() else { return };
        for user in self.users.values_mut() {
            if let Phase::Steps { group: own, row } = user.phase {
                if let Some((_, at)) = user.next.filter(|_| own == group && numbers[row] == user.number) {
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
                Turn::Admit { from, group, row } => format!("admit {from:?} {group}.{row}"),
                Turn::Begin { pair, prompts } => {
                    board.chunked();
                    format!("begin {pair} {} {}", prompts[0].len(), prompts[1].len())
                }
                Turn::Chunk { pair } => {
                    board.chunked();
                    format!("chunk {pair}")
                }
                Turn::Step { group, at, tokens } => {
                    board.stepped(group, &tokens.map(|token| token + 1));
                    format!("step {group} at {} {}", at[0], at[1])
                }
            });
        }
        told
    }

    #[test]
    fn mistral5_board_reads_moves_and_steps() {
        let mut board = Board::default();
        board.take(7, &[5; 300], 0, false).unwrap();
        board.take(8, &[5; 2000], 0, false).unwrap();
        // Nobody knows yet that these are whole.
        assert!(run(&mut board, 9).is_empty());
        assert!(!board.ready(7, true) && !board.ready(8, true));
        assert_eq!(run(&mut board, 9), ["begin 0 300 2000", "chunk 0"]);
        assert!(board.ready(7, true) && board.ready(8, true));
        board.take(7, &[40], 300, true).unwrap();
        assert!(!board.ready(7, false));
        assert_eq!(run(&mut board, 9), ["admit Some((0, 0)) 0.0", "step 0 at 300 0", "step 0 at 301 0", "step 0 at 302 0"]);
        assert!(board.ready(7, false));
        assert_eq!(board.token(7), Some(41));
        board.take(7, &[41], 301, true).unwrap();
        assert_eq!(board.token(7), Some(42));
        assert!(board.take(7, &[41], 302, true).is_err());
        // The other of the pair is still needed: a new prompt takes the next pair.
        board.take(9, &[5; 10], 0, false).unwrap();
        board.ready(9, true);
        // The group has stepped since the last chunk.
        assert_eq!(run(&mut board, 2), ["begin 1 10 0", "step 0 at 303 0"]);
        // The second user's place is the next one, and its first step goes with the other's.
        board.take(8, &[50], 2000, true).unwrap();
        assert_eq!(run(&mut board, 2), ["admit Some((0, 1)) 0.1", "step 0 at 304 2000"]);
        assert_eq!(board.token(8), Some(51));
    }

    #[test]
    fn mistral5_board_drops_users() {
        let mut board = Board::default();
        // A prompt of one token has nothing to read.
        board.take(1, &[9], 0, true).unwrap();
        assert_eq!(run(&mut board, 2), ["admit None 0.0", "step 0 at 0 0"]);
        // A user that leaves during its step frees its place; the step's token is nobody's.
        let Some(Turn::Step { group, .. }) = board.turn() else { panic!("a step") };
        board.leave(1);
        board.take(1, &[3], 0, true).unwrap();
        assert_eq!(board.turn(), Some(Turn::Free(Place::Row { group: 0, row: 0 })));
        assert_eq!(board.turn(), Some(Turn::Admit { from: None, group: 0, row: 0 }));
        board.stepped(group, &[77; USERS]);
        assert_eq!(board.token(1), None);
        run(&mut board, 1);
        assert_eq!(board.token(1), Some(4));
        // Prompts whose users left are read no further.
        board.take(2, &[5; 2000], 0, false).unwrap();
        board.ready(2, true);
        assert_eq!(board.read(), Some(Turn::Begin { pair: 0, prompts: [vec![5; 2000], vec![]] }));
        board.leave(2);
        assert_eq!(board.read(), None);
    }

    #[test]
    fn mistral5_board_keeps_few_chunks_behind() {
        let mut board = Board::default();
        for key in 0..6 {
            board.take(key, &[5; 1000], 0, false).unwrap();
            board.ready(key, true);
        }
        let begun = |turn| matches!(turn, Some(Turn::Begin { .. }));
        assert!(begun(board.turn()) && begun(board.turn()));
        assert_eq!(board.turn(), None);
        board.chunked();
        assert!(begun(board.turn()));
        assert_eq!(board.turn(), None);
    }

    #[test]
    fn mistral5_board_fills_groups_and_shares_the_chips() {
        let mut board = Board::default();
        for key in 0..20 {
            board.take(key, &[1], 0, true).unwrap();
        }
        let told = run(&mut board, 20);
        assert_eq!((told[0].as_str(), told[19].as_str()), ("admit None 0.0", "admit None 1.3"));
        board.take(30, &[5; 2040], 0, false).unwrap();
        board.ready(30, true);
        assert_eq!(run(&mut board, 5), ["step 0 at 0 0", "step 1 at 0 0", "begin 0 2040 0", "step 0 at 1 1", "step 1 at 1 1"]);
        assert_eq!(run(&mut board, 1), ["chunk 0"]);
        // A user too far ahead holds its group.
        for user in board.users.values_mut().filter(|user| user.phase == (Phase::Steps { group: 0, row: 0 })) {
            user.made.extend([0; FARTHEST]);
        }
        assert_eq!(run(&mut board, 1), ["step 1 at 2 2"]);
    }

    #[test]
    fn mistral5_board_reads_short_prompts_beside_a_long_one() {
        let mut board = Board::default();
        board.take(1, &vec![1; 40 * ROWS + 1], 0, true).unwrap();
        assert_eq!(run(&mut board, 2), [format!("begin 0 {} 0", 40 * ROWS), "chunk 0".into()]);
        board.take(2, &vec![1; 2 * ROWS + 1], 0, true).unwrap();
        let told = run(&mut board, 6);
        let reads: Vec<&str> = told.iter().filter(|job| job.contains("chunk") || job.contains("begin")).map(String::as_str).collect();
        assert_eq!(reads[..4], ["begin 1 2048 0", "chunk 0", "chunk 1", "chunk 0"], "{told:?}");
    }

    #[test]
    fn mistral5_board_frees_places_before_others_get_them() {
        let mut board = Board::default();
        board.take(1, &[5; 301], 0, true).unwrap();
        board.take(2, &[5; 200], 0, false).unwrap();
        run(&mut board, 3);
        // Its place in the pair went back when it had moved; its row does when it leaves, before the next user's.
        assert!(matches!(board.users[&1].phase, Phase::Steps { group: 0, row: 0 }));
        board.leave(1);
        board.take(3, &[7], 0, true).unwrap();
        assert_eq!(board.turn(), Some(Turn::Free(Place::Row { group: 0, row: 0 })));
        assert_eq!(board.turn(), Some(Turn::Admit { from: None, group: 0, row: 0 }));
        // One that leaves while it is read.
        board.take(4, &vec![5; 3 * ROWS], 0, true).unwrap();
        while !matches!(board.turn(), Some(Turn::Begin { .. })) {}
        board.leave(4);
        assert_eq!(board.turn(), Some(Turn::Free(Place::Pair(0))));
        assert!(board.turn().is_none_or(|turn| !matches!(turn, Turn::Chunk { .. })));
    }

    #[test]
    fn mistral5_board_lets_a_long_prompt_wait_for_another() {
        let long = |tokens: usize| vec![5i64; tokens];
        let mut board = Board { patient: true, ..Board::default() };
        let mut comes = |board: &mut Board, key: u32, tokens: usize| {
            board.take(key, &long(tokens), 0, false).unwrap();
            assert!(!board.ready(key, true));
        };
        comes(&mut board, 1, 200_000);
        assert_eq!(board.turn(), None);
        assert!(board.waits.is_some());
        comes(&mut board, 2, 500);
        assert!(matches!(board.turn(), Some(Turn::Begin { prompts, .. }) if prompts[0].len() == 500 && prompts[1].is_empty()));
        comes(&mut board, 3, 190_000);
        assert!(matches!(board.turn(), Some(Turn::Begin { prompts, .. }) if prompts.each_ref().map(Vec::len) == [200_000, 190_000]));
        assert!(board.waits.is_none());
    }
}
