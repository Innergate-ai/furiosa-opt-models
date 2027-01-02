#![allow(dead_code)]
//! The host's bookkeeping of a guessing step (speculative decoding): who sits in the four seats of a step, where each
//! sitter's state and old projections lie, and what a step gave. A chip has 16 places for users in the normal step,
//! and the recurrence states of the guessing steps lie in a pool of 48 rooms: rooms 0..16 (A) are the normal step's
//! places, and 16..32 (B) and 32..48 (C) are written by guessing steps in turn. A guessing step has 4 seats; seat u
//! runs 4 consecutive tokens of one user, token v in row 4 v + u. Token 0 is certain, tokens 1 to 3 are guesses. It
//! reads each seat's start state from any room and writes the state after token v of seat u to room base + 4 v + u,
//! base = 16 or 32, never the one (B or C) that any seat starts from: so it takes the other than the last step's.
//! Old projections lie in a pool of bytes: first the part of A, [512 slices, 16 users, 3 projections] of 80 bytes
//! each, where user p's are at projections (slice * 16 + p) * 3 + 0..3; after it part B and then part C, each
//! [512 slices, 4 seats, 8 projections] of 80 bytes. After a step that kept tokens 0..=a of seat u the next step's
//! three old ones are projections a + 1, a + 2, a + 3 of the seat's 8 in the part that step wrote.
//!
//! Visibility: `pub(crate)` and not `pub(super)` as the design says, because this file must also compile alone with
//! `rustc --test`, where it is the crate root and `super` has no parent; `pub(crate)` compiles in both places.

/// Seats of a guessing step.
pub(crate) const SEATS: usize = 4;
/// Tokens a seat runs in one guessing step; token 0 is certain, the rest are guesses.
pub(crate) const DEPTH: usize = 4;

/// Slices of the projection pools.
const SLICES: usize = 512;
/// Places of the normal step, and rooms of part A.
const PLACES: usize = 16;
/// Bytes of one projection.
const PROJ: usize = 80;
/// Bytes of part A: [512 slices, 16 users, 3 projections] of 80 bytes.
const PART_A: usize = SLICES * PLACES * 3 * PROJ;
/// Bytes of part B or of part C: [512 slices, 4 seats, 8 projections] of 80 bytes.
const SEAT_PART: usize = SLICES * SEATS * 8 * PROJ;

/// Where a user's state and projections are: A's place, or B / C (second) after token `kept`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Home {
    /// The normal step's place: the state lies in room `place` of A.
    Place(usize),
    /// The state lies in part B (not `second`) or C (`second`), in the room after token `kept` of `seat`.
    Out { second: bool, seat: usize, kept: usize },
}

impl Home {
    /// The room the state lies in: A's place, or base + 4 * kept + seat with base 16 or 32.
    pub(crate) fn room(self) -> usize {
        match self {
            Home::Place(place) => place,
            Home::Out { second, seat, kept } => 16 + 16 * second as usize + 4 * kept + seat,
        }
    }

    /// The byte offsets of the three old projections of slice `slice`.
    ///
    /// A place has exactly three: (slice * 16 + p) * 3 + 0..3 of part A. A seat's three are the projections
    /// kept + 1, kept + 2, kept + 3 of its 8 in the part that step wrote.
    pub(crate) fn olds(self, slice: usize) -> [usize; 3] {
        match self {
            // (slice * 16 + p) * 3 + 0..3 of part A, of 80 bytes each.
            Home::Place(place) => {
                let at = (slice * PLACES + place) * 3;
                [at * PROJ, (at + 1) * PROJ, (at + 2) * PROJ]
            }
            // kept + 1, kept + 2, kept + 3 of the seat's 8 in the part that step wrote.
            Home::Out { second, seat, kept } => {
                let part = PART_A + SEAT_PART * second as usize;
                let at = (slice * SEATS + seat) * 8 + kept;
                [(at + 1) * PROJ + part, (at + 2) * PROJ + part, (at + 3) * PROJ + part]
            }
        }
    }
}

/// A launch may not take a buffer of which it writes a part, whatever it reads there. So the parts lie in memory as B, A, C,
/// and a step takes the two beside each other that it does not write. Room `room` counted from the first of these, when
/// the step writes C (`second`) or B.
pub(crate) fn seen_room(room: usize, second: bool) -> usize {
    match (room / PLACES, second) {
        (0, false) => room,
        (0, true) => room + PLACES,
        (1, true) | (2, false) => room - PLACES,
        _ => panic!("room {room} is in the part that the step writes"),
    }
}

/// The same of a byte of the projections.
pub(crate) fn seen_byte(byte: usize, second: bool) -> usize {
    match (byte < PART_A, byte < PART_A + SEAT_PART, second) {
        (true, _, false) => byte,
        (true, _, true) => byte + SEAT_PART,
        (false, true, true) => byte - PART_A,
        (false, false, false) => byte - SEAT_PART,
        _ => panic!("byte {byte} is in the part that the step writes"),
    }
}

/// Who sits where: for each seat an Option of (the place of the normal step, its Home), and which part the next step
/// writes.
pub(crate) struct Seats {
    /// For each seat: the place of the normal step and the home of the user that sits there; None when the seat is
    /// free. An empty seat's old step data is never read as a user's: starts() gives room 0 and old_offsets() uses
    /// Place(0) for it.
    seats: [Option<(usize, Home)>; SEATS],
    /// Which part the next step writes: false for B, true for C. A step writes the part no seat starts from, the
    /// other than the last step's.
    second: bool,
}

impl Seats {
    pub(crate) fn new() -> Self {
        Seats { seats: [None; SEATS], second: false }
    }

    /// A user of the normal step takes the first free seat, its home is Place(place); None if all are taken; panics
    /// if it sits already.
    pub(crate) fn sit(&mut self, place: usize) -> Option<usize> {
        for (seat, slot) in self.seats.iter().enumerate() {
            if let Some((sits, _)) = *slot {
                if sits == place {
                    panic!("place {place} already sits in seat {seat}");
                }
            }
        }
        for (seat, slot) in self.seats.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some((place, Home::Place(place)));
                return Some(seat);
            }
        }
        None
    }

    /// Frees the seat of `place` and says where the user's state is; None if no seat holds it.
    pub(crate) fn leave(&mut self, place: usize) -> Option<Home> {
        for slot in self.seats.iter_mut() {
            if let Some((sits, home)) = *slot {
                if sits == place {
                    *slot = None;
                    return Some(home);
                }
            }
        }
        None
    }

    /// The rooms the seats start from; an empty seat gives room 0.
    pub(crate) fn starts(&self) -> [usize; SEATS] {
        let mut rooms = [0; SEATS];
        for (seat, slot) in self.seats.iter().enumerate() {
            if let Some((_, home)) = *slot {
                rooms[seat] = home.room();
            }
        }
        rooms
    }

    /// The byte offsets of the old projections, [512 slices, SEATS, 3] in this order; an empty seat as Place(0).
    pub(crate) fn old_offsets(&self) -> Vec<i32> {
        let mut offs = Vec::with_capacity(SLICES * SEATS * 3);
        for slice in 0..SLICES {
            for seat in 0..SEATS {
                let home = self.seats[seat].map_or(Home::Place(0), |(_, home)| home);
                offs.extend(home.olds(slice).into_iter().map(|off| off as i32));
            }
        }
        offs
    }

    /// The part this step writes: false for B, true for C.
    pub(crate) fn writes_second(&self) -> bool {
        self.second
    }

    /// After a step: seat u kept tokens 0..=kept[u], kept[u] in 0..4; every taken seat's home is now in the part
    /// just written; the next step writes the other part.
    pub(crate) fn stepped(&mut self, kept: &[usize; SEATS]) {
        let second = self.second;
        for seat in 0..SEATS {
            if let Some((place, _)) = self.seats[seat] {
                self.seats[seat] = Some((place, Home::Out { second, seat, kept: kept[seat] }));
            }
        }
        self.second = !second;
    }

    /// Everybody leaves: where every place's user has its state and projections, the unseated at home.
    pub(crate) fn rise(&mut self) -> [Home; PLACES] {
        let mut homes = std::array::from_fn(Home::Place);
        for (place, home) in self.seats.iter_mut().filter_map(Option::take) {
            homes[place] = home;
        }
        homes
    }

    /// (seat, place) of every taken seat.
    pub(crate) fn seated(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.seats.iter().enumerate().filter_map(|(seat, slot)| slot.map(|(place, _)| (seat, place)))
    }
}

/// The tokens a seat's step gave. `fed` are its four tokens, the first certain; `picked[v]` is what the model chose
/// after row v. A guess fed[v + 1] holds if it equals picked[v] and all before it held.
///
/// `guesses` is how many of fed[1..] are real guesses (0..=3); `most` (>= 1) caps the new tokens; `last` says whether
/// a token is an end token, and none come after one: kept shrinks with them. Returns kept, the index of the last fed
/// token that is part of the text, and the new tokens picked[0..=kept].
pub(crate) fn settle(
    fed: &[usize; DEPTH],
    picked: &[usize; DEPTH],
    guesses: usize,
    most: usize,
    last: impl Fn(usize) -> bool,
) -> (usize, Vec<usize>) {
    let mut kept = 0;
    for v in 0..guesses {
        if fed[v + 1] != picked[v] {
            break;
        }
        kept = v + 1;
        if last(picked[v]) {
            kept = v; // the end token is the last new token, none after it
            break;
        }
    }
    if kept + 1 > most {
        kept = most.saturating_sub(1);
    }
    (kept, picked[..=kept].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn home_rooms() {
        // A place is its own room.
        assert_eq!(Home::Place(0).room(), 0);
        assert_eq!(Home::Place(5).room(), 5);
        assert_eq!(Home::Place(15).room(), 15);
        // B: 16 + 4 * kept + seat; C: 32 + 4 * kept + seat.
        assert_eq!(Home::Out { second: false, seat: 0, kept: 0 }.room(), 16);
        assert_eq!(Home::Out { second: false, seat: 3, kept: 3 }.room(), 31);
        assert_eq!(Home::Out { second: true, seat: 0, kept: 0 }.room(), 32);
        assert_eq!(Home::Out { second: true, seat: 3, kept: 3 }.room(), 47);
    }

    #[test]
    fn home_olds() {
        // Part A: (slice * 16 + p) * 3 + j, of 80 bytes each.
        // slice 0, user 0: projections 0, 1, 2 -> bytes 0, 80, 160.
        assert_eq!(Home::Place(0).olds(0), [0, 80, 160]);
        // slice 2, user 3: (2 * 16 + 3) * 3 = 105 -> bytes 8400, 8480, 8560.
        assert_eq!(Home::Place(3).olds(2), [8400, 8480, 8560]);
        // slice 511, user 15: (511 * 16 + 15) * 3 = 24573 -> bytes 1965840, 1965920, 1966000.
        assert_eq!(Home::Place(15).olds(511), [1965840, 1965920, 1966000]);
        // Part B starts at 512 * 16 * 3 * 80 = 1966080. Seat 1, slice 0, kept 2: (0 * 4 + 1) * 8 + 2 = 10,
        // the old ones at 3, 4, 5 of the seat -> 1966080 + 880, + 960, + 1040.
        assert_eq!(Home::Out { second: false, seat: 1, kept: 2 }.olds(0), [1966960, 1967040, 1967120]);
        // Part C starts at 1966080 + 512 * 4 * 8 * 80 = 3276800. Seat 3, slice 511, kept 3:
        // (511 * 4 + 3) * 8 + 3 = 16379, old ones at 16380, 16381, 16382 -> 3276800 + 1310400, + 80, + 80.
        assert_eq!(Home::Out { second: true, seat: 3, kept: 3 }.olds(511), [4587200, 4587280, 4587360]);
    }

    #[test]
    fn sit_takes_first_free_seat() {
        let mut seats = Seats::new();
        assert_eq!(seats.seated().count(), 0);
        assert_eq!(seats.sit(3), Some(0));
        assert_eq!(seats.sit(7), Some(1));
        assert_eq!(seats.sit(9), Some(2));
        assert_eq!(seats.sit(2), Some(3));
        assert_eq!(seats.sit(4), None); // all four taken
        assert_eq!(seats.seated().collect::<Vec<_>>(), [(0, 3), (1, 7), (2, 9), (3, 2)]);
    }

    #[test]
    #[should_panic]
    fn sit_twice_panics() {
        let mut seats = Seats::new();
        seats.sit(3);
        seats.sit(3);
    }

    #[test]
    fn leave_frees_and_returns_home() {
        let mut seats = Seats::new();
        seats.sit(3);
        seats.sit(7);
        assert_eq!(seats.leave(7), Some(Home::Place(7)));
        assert_eq!(seats.leave(7), None); // gone
        // The freed seat is taken by the next sitter, which starts from its Place again.
        assert_eq!(seats.sit(8), Some(1));
        assert_eq!(seats.leave(3), Some(Home::Place(3)));
        assert_eq!(seats.seated().collect::<Vec<_>>(), [(1, 8)]);
    }

    #[test]
    fn seen_parts_are_beside_each_other() {
        // In memory: B, A, C. The first byte and room of each part there.
        let (rooms, bytes) = ([16, 0, 32], [SEAT_PART, 0, SEAT_PART + PART_A]);
        for second in [false, true] {
            // What a step takes begins at A if it writes B, else at B.
            let first = if second { [0, 0] } else { [rooms[0], bytes[0]] };
            for room in (0..48).filter(|room| room / 16 != if second { 2 } else { 1 }) {
                let lies = match room / 16 { 0 => 16 + room, 1 => room - 16, _ => room };
                assert_eq!(seen_room(room, second) + first[0], lies);
                assert!(seen_room(room, second) < 32);
            }
            for byte in (0..PART_A + 2 * SEAT_PART).step_by(PROJ) {
                let part = if byte < PART_A { 0 } else { 1 + (byte - PART_A) / SEAT_PART };
                if part == if second { 2 } else { 1 } {
                    continue;
                }
                let lies = match part { 0 => SEAT_PART + byte, 1 => byte - PART_A, _ => byte };
                assert_eq!(seen_byte(byte, second) + first[1], lies);
            }
        }
    }

    #[test]
    fn rise_empties_the_seats() {
        let mut seats = Seats::new();
        seats.sit(5);
        seats.sit(9);
        seats.stepped(&[2, 0, 0, 0]);
        let homes = seats.rise();
        assert_eq!(homes[5], Home::Out { second: false, seat: 0, kept: 2 });
        assert_eq!(homes[9], Home::Out { second: false, seat: 1, kept: 0 });
        assert!((0..16).filter(|place| ![5, 9].contains(place)).all(|place| homes[place] == Home::Place(place)));
        assert_eq!(seats.seated().count(), 0);
    }

    #[test]
    fn starts_and_stepped() {
        let mut seats = Seats::new();
        assert_eq!(seats.starts(), [0, 0, 0, 0]); // empty seats give room 0
        seats.sit(2);
        assert_eq!(seats.starts(), [2, 0, 0, 0]); // Place(2) -> room 2
        assert!(!seats.writes_second()); // the first step writes B
        // A step that kept tokens 0..=1 of seat 0: its home is in B, room 16 + 4 * 1 + 0 = 20.
        seats.stepped(&[1, 0, 0, 0]);
        assert_eq!(seats.starts(), [20, 0, 0, 0]);
        assert!(seats.writes_second()); // the next step writes C
        // The next step writes C: kept 3 of seat 0 -> room 32 + 12 + 0 = 44.
        seats.stepped(&[3, 0, 0, 0]);
        assert_eq!(seats.starts(), [44, 0, 0, 0]);
        assert!(!seats.writes_second());
        // An empty seat stays empty and keeps giving room 0; B is written again: 16 + 0 + 0.
        seats.stepped(&[0, 0, 0, 0]);
        assert_eq!(seats.starts(), [16, 0, 0, 0]);
    }

    #[test]
    fn old_offsets_layout() {
        let mut seats = Seats::new();
        seats.sit(0); // seat 0, Place(0)
        seats.stepped(&[2, 0, 0, 0]); // seat 0's home: Out { second: false, seat: 0, kept: 2 }
        let offs = seats.old_offsets();
        assert_eq!(offs.len(), 512 * SEATS * 3);
        // [512 slices, SEATS, 3]: seat 0 of slice 0 comes first. Out { false, 0, 2 }: part B at 1966080,
        // (0 * 4 + 0) * 8 + 2 = 2, old ones at 3, 4, 5 -> 1966080 + 240, 320, 400.
        assert_eq!(offs[0..3], [1966320, 1966400, 1966480]);
        // Seat 1 is empty: as Place(0), slice 0 -> projections 0, 1, 2 -> bytes 0, 80, 160.
        assert_eq!(offs[3..6], [0, 80, 160]);
        // Seat 0 of slice 511: (511 * 4 + 0) * 8 + 2 = 16354, old ones at 16355..16357
        // -> 1966080 + 1308400, + 80, + 80 = 3274480, 3274560, 3274640.
        let last = (511 * SEATS + 0) * 3;
        assert_eq!(offs[last..last + 3], [3274480, 3274560, 3274640]);
    }

    #[test]
    fn settle_all_hold() {
        // fed = [7, 8, 9, 10], the model chose [8, 9, 10, 11] after each row: every guess holds.
        let fed = [7, 8, 9, 10];
        let picked = [8, 9, 10, 11];
        let (kept, toks) = settle(&fed, &picked, 3, 4, |_| false);
        assert_eq!(kept, 3);
        assert_eq!(toks, vec![8, 9, 10, 11]);
    }

    #[test]
    fn settle_guess_breaks() {
        // fed[2] = 5 but the model chose 9 after row 1: the guess at 2 fails, kept = 1, and the new tokens are
        // picked[0..=1] = [8, 9], the held guess and the model's correction.
        let fed = [7, 8, 5, 10];
        let picked = [8, 9, 10, 11];
        let (kept, toks) = settle(&fed, &picked, 3, 4, |_| false);
        assert_eq!(kept, 1);
        assert_eq!(toks, vec![8, 9]);
    }

    #[test]
    fn settle_first_guess_fails() {
        let fed = [7, 6, 9, 10];
        let picked = [8, 9, 10, 11];
        let (kept, toks) = settle(&fed, &picked, 3, 4, |_| false);
        assert_eq!(kept, 0);
        assert_eq!(toks, vec![8]); // only the model's correction
    }

    #[test]
    fn settle_guesses_count() {
        let fed = [7, 8, 5, 10];
        let picked = [8, 9, 10, 11];
        // Only fed[1] is a real guess; fed[2] = 5 would fail but is not checked.
        let (kept, toks) = settle(&fed, &picked, 1, 4, |_| false);
        assert_eq!(kept, 1);
        assert_eq!(toks, vec![8, 9]);
        // No guesses at all: kept = 0, the one new token is the model's choice.
        let (kept, toks) = settle(&fed, &picked, 0, 4, |_| false);
        assert_eq!(kept, 0);
        assert_eq!(toks, vec![8]);
    }

    #[test]
    fn settle_most_caps() {
        let fed = [7, 8, 9, 10];
        let picked = [8, 9, 10, 11];
        // All hold, but at most 2 new tokens.
        let (kept, toks) = settle(&fed, &picked, 3, 2, |_| false);
        assert_eq!(kept, 1);
        assert_eq!(toks, vec![8, 9]);
        // At most 1.
        let (kept, toks) = settle(&fed, &picked, 3, 1, |_| false);
        assert_eq!(kept, 0);
        assert_eq!(toks, vec![8]);
    }

    #[test]
    fn settle_end_token() {
        let fed = [7, 8, 9, 10];
        let picked = [8, 9, 10, 11];
        // 10 is an end token: it is the last one, none after it.
        let (kept, toks) = settle(&fed, &picked, 3, 4, |t| t == 10);
        assert_eq!(kept, 2);
        assert_eq!(toks, vec![8, 9, 10]);
        // The end token first: only it.
        let (kept, toks) = settle(&fed, &picked, 3, 4, |t| t == 8);
        assert_eq!(kept, 0);
        assert_eq!(toks, vec![8]);
        // The end token as the correction after a failed guess.
        let fed2 = [7, 6, 9, 10];
        let (kept, toks) = settle(&fed2, &picked, 3, 4, |t| t == 8);
        assert_eq!(kept, 0);
        assert_eq!(toks, vec![8]);
    }

    /// A small xorshift, so the test needs nothing from the crate.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    #[test]
    fn random_simulation() {
        let mut rng = Rng(0x243F_6A88_85A3_08D3);
        let mut seats = Seats::new();
        // The plain model of what each guessing step writes: the room -> (user, tokens seen) and the projection
        // offset -> (user, token number).
        let mut rooms: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut projs: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut tokens = [0usize; PLACES]; // the tokens each user has seen
        let slices = [0usize, SLICES - 1]; // the slices the old offsets are checked at

        for _step in 0..2000 {
            // Some users of the normal step sit; a user not in `taken` is not seated, so sit cannot panic.
            let taken: Vec<usize> = seats.seated().map(|(_, place)| place).collect();
            for place in 0..PLACES {
                if !taken.contains(&place) && rng.below(4) == 0 {
                    seats.sit(place); // None if all seats are taken; the user just does not sit
                }
            }
            // The step writes the part no seat starts from, the other than the last step's.
            let second = seats.writes_second();
            let base = 16 + 16 * second as usize;
            let part = PART_A + SEAT_PART * second as usize;
            let starts_before = seats.starts();
            let mut kept = [0usize; SEATS];
            for (seat, place) in seats.seated() {
                let k = rng.below(DEPTH); // kept tokens 0..=3
                kept[seat] = k;
                let seen = tokens[place];
                // The state after token v of the seat goes to room base + 4 v + seat.
                for v in 0..DEPTH {
                    rooms.insert(base + 4 * v + seat, (place, seen + v + 1));
                }
                // The seat's 8 projections, each numbered by the token it is for.
                for k8 in 0..8 {
                    for &slice in &slices {
                        projs.insert(part + ((slice * SEATS + seat) * 8 + k8) * PROJ, (place, seen + k8));
                    }
                }
                tokens[place] = seen + k + 1;
            }
            seats.stepped(&kept);
            // No step writes a room that a seat starts from.
            for seat in 0..SEATS {
                assert!(!(base..base + 16).contains(&starts_before[seat]), "a step writes a room a seat starts from");
            }
            // starts() and old_offsets() point at the sitter's own state after all its tokens and its own last
            // three projections.
            let starts = seats.starts();
            let offs = seats.old_offsets();
            for (seat, place) in seats.seated() {
                let k = kept[seat];
                let seen = tokens[place]; // the tokens after the step
                assert_eq!(starts[seat], base + 4 * k + seat);
                assert_eq!(rooms.get(&starts[seat]), Some(&(place, seen)));
                for &slice in &slices {
                    for d in 1..=3 {
                        let off = offs[(slice * SEATS + seat) * 3 + (d - 1)] as usize;
                        assert_eq!(projs.get(&off), Some(&(place, seen + d - 1)));
                    }
                }
            }
            // Some sitters leave.
            for place in taken {
                if rng.below(4) == 0 {
                    seats.leave(place);
                }
            }
        }
    }
}