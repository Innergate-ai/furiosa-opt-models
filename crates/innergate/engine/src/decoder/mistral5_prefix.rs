//! What the chips keep of texts that were read, for NemoChonk (Mistral 5)'s board (innergate, 2026-12-31). vLLM's prefix
//! cache decides which blocks a prompt goes on from; this says which of them a chip still has. The chips do the board's
//! jobs in order but not at the same time, so they never drop a page by themselves: the board tells them to, in the same
//! order as everything else, and what it finds here is there when the chip comes to it.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

const CHIPS: usize = 2;
/// The scheduler's number for no block.
const NONE: u32 = 0;

/// The recurrences' state after a text, for the chip that saves it and all that go on from it: it is promised before it is
/// there.
#[derive(Clone, Default)]
pub(super) struct Slot(Arc<(Mutex<Option<Arc<Vec<u8>>>>, Condvar)>);

impl Slot {
    pub(super) fn fill(&self, state: Vec<u8>) {
        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(state));
        self.0.1.notify_all();
    }

    /// The state, once it is there; none after `patience`.
    pub(super) fn wait(&self, patience: Duration) -> Option<Arc<Vec<u8>>> {
        let state = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        let waits = |state: &mut Option<Arc<Vec<u8>>>| state.is_none();
        self.0.1.wait_timeout_while(state, patience, waits).unwrap_or_else(PoisonError::into_inner).0.clone()
    }
}

impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Slot")
    }
}

/// What stays of a prompt that is read: its pages, the last perhaps not full, `(tokens up to its end, number, hash up to
/// there)`, and the states after some of them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Keep {
    pub(super) pages: Vec<(usize, u32, u64)>,
    pub(super) states: Vec<(usize, u32, u64, Slot)>,
}

/// A whole page of a text under the scheduler's number for it.
struct Page {
    /// Of all tokens up to its end.
    text: u64,
    /// The chips that have it.
    on: [bool; CHIPS],
    /// When it was last read or gone on from, and its number in the text: of one text the last page goes first.
    used: (u64, std::cmp::Reverse<usize>),
}

#[derive(Default)]
pub(super) struct Prefixes {
    pages: HashMap<u32, Page>,
    /// The texts after which the host has the recurrences' states, by the numbers for these, and when each was last used.
    states: HashMap<u32, (u64, Slot, u64)>,
    /// Our own numbers, one for a text for ever. The scheduler's will not do: once an answer runs into a new block it has a
    /// number for a page that no chip keeps, offers that one from then on, and names no state but the last. Prompts of 100,000
    /// tokens were read from their start for it.
    names: HashMap<u64, u32>,
    /// Pages for the chips to drop.
    dropped: VecDeque<(usize, u32)>,
    clock: u64,
}

/// So many states stay on the host, 36 MB each.
const STATES: usize = 1024;

impl Prefixes {
    /// The numbers of texts; none is [`NONE`] or 0.
    pub(super) fn names(&mut self, texts: &[u64]) -> Vec<u32> {
        texts.iter().map(|&text| { let next = self.names.len() as u32 + 1; *self.names.entry(text).or_insert(next) }).collect()
    }

    /// After how many of its first pages a prompt of `length` tokens can go on, on either chip: the pages are there, and the
    /// state after the last. At least one token is left to read. `pages` and `states`: the scheduler's numbers, page by
    /// page; `texts`: `mistral5_pages::texts` of the prompt.
    pub(super) fn start(&self, length: usize, page: usize, texts: &[u64], pages: &[u32], states: &[u32]) -> [usize; CHIPS] {
        let there = self.here(texts, pages);
        std::array::from_fn(|chip| {
            let there = there[chip].min(length.saturating_sub(1) / page);
            let state = |&count: &usize| states.get(count - 1).is_some_and(|&number| self.state(number, texts[count - 1]).is_some());
            (1..=there).rev().find(state).unwrap_or(0)
        })
    }

    /// After how many of its first tokens a prompt can go on: [`Prefixes::start`]'s whole pages, or further, where another
    /// prompt ended that this one goes on from. `ends`: `mistral5_pages::texts_by` of the prompt, every `grain` tokens.
    pub(super) fn furthest(&self, length: usize, page: usize, grain: usize, texts: &[u64], pages: &[u32], states: &[u32], ends: &[u64]) -> [usize; CHIPS] {
        let (whole, there) = (self.start(length, page, texts, pages, states), self.here(texts, pages));
        std::array::from_fn(|chip| {
            let most = (length.saturating_sub(1) / grain).min(ends.len()).min((there[chip] + 1) * page / grain - 1);
            let kept = |&count: &usize| {
                let (text, number) = (ends[count - 1], self.names.get(&ends[count - 1]));
                number.is_some_and(|&number| self.pages.get(&number).is_some_and(|page| page.text == text && page.on[chip]) && self.state(number, text).is_some())
            };
            (1..=most).rev().take_while(|count| count * grain > whole[chip] * page).find(kept).map_or(whole[chip] * page, |count| count * grain)
        })
    }

    /// How many of a text's first pages either chip has.
    pub(super) fn here(&self, texts: &[u64], pages: &[u32]) -> [usize; CHIPS] {
        std::array::from_fn(|chip| {
            let here = |(text, number): &(&u64, &u32)| self.pages.get(number).is_some_and(|page| page.text == **text && page.on[chip]);
            texts.iter().zip(pages).take_while(here).count()
        })
    }

    /// The state after `text` that the scheduler calls `number`.
    pub(super) fn state(&self, number: u32, text: u64) -> Option<&Slot> {
        self.states.get(&number).filter(|state| state.0 == text).map(|state| &state.1)
    }

    /// A prompt goes on from `pages` and the state after the last, which has the same number.
    pub(super) fn used(&mut self, pages: &[u32]) {
        self.clock += 1;
        for (at, number) in pages.iter().enumerate() {
            if let Some(page) = self.pages.get_mut(number) {
                page.used = (self.clock, std::cmp::Reverse(at));
            }
        }
        if let Some(state) = pages.last().and_then(|number| self.states.get_mut(number)) {
            state.2 = self.clock;
        }
    }

    /// The chips `on` have read page `at` of a text, whose hash up to its end is `text`, and keep it as `number`.
    pub(super) fn read(&mut self, on: [bool; CHIPS], at: usize, number: u32, text: u64) {
        if number == NONE {
            return;
        }
        // What a chip keeps under a number replaces what it had there: a drop that still waits would take the new page.
        self.dropped.retain(|&(chip, other)| other != number || !on[chip]);
        self.clock += 1;
        let used = (self.clock, std::cmp::Reverse(at));
        let page = self.pages.entry(number).or_insert(Page { text, on: [false; CHIPS], used });
        if page.text != text {
            // The scheduler has given the number away. A chip that keeps the new page drops the old one with that.
            let old = std::mem::replace(&mut page.on, [false; CHIPS]);
            self.dropped.extend((0..CHIPS).filter(|&chip| old[chip] && !on[chip]).map(|chip| (chip, number)));
            page.text = text;
        }
        (page.on, page.used) = (std::array::from_fn(|chip| page.on[chip] || on[chip]), used);
    }

    /// The host gets the state after a text as `number`.
    pub(super) fn saved(&mut self, number: u32, text: u64, slot: Slot) {
        if number != NONE {
            self.clock += 1;
            self.states.insert(number, (text, slot, self.clock));
            if self.states.len() > STATES {
                let oldest = self.states.iter().min_by_key(|(_, state)| state.2).map(|(&number, _)| number);
                oldest.and_then(|number| self.states.remove(&number));
            }
        }
    }

    /// Lets go of pages of `chip` until it keeps no more than `room`, those first that nobody has used for longest.
    /// Before [`Prefixes::start`], never between it and the prompt's beginning: that could drop what was just found.
    pub(super) fn fit(&mut self, chip: usize, room: usize) {
        let mut kept: Vec<_> = self.pages.iter().filter(|(_, page)| page.on[chip]).map(|(&number, page)| (page.used, number)).collect();
        if kept.len() <= room {
            return;
        }
        kept.sort_unstable();
        for (_, number) in &kept[..kept.len() - room] {
            if let Some(page) = self.pages.get_mut(number) {
                page.on[chip] = false;
                if page.on == [false; CHIPS] {
                    self.pages.remove(number);
                }
            }
            self.dropped.push_back((chip, *number));
        }
    }

    /// A page that a chip must drop before it does anything else.
    pub(super) fn drops(&mut self) -> Option<(usize, u32)> {
        self.dropped.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::super::mistral5_pages::Pages;
    use super::*;

    const PAGE: usize = super::super::mistral5_pages::PAGE;

    #[test]
    fn mistral5_prefix_names_texts_and_lets_old_states_go() {
        let mut kept = Prefixes::default();
        assert_eq!((kept.names(&[7, 8]), kept.names(&[7, 9, 8])), (vec![1, 2], vec![1, 3, 2]));
        (0..STATES as u32).for_each(|at| kept.saved(1 + at, u64::from(at), Slot::default()));
        kept.used(&[1]);
        kept.saved(5000, 1 << 40, Slot::default());
        assert!(kept.state(1, 0).is_some() && kept.state(2, 1).is_none() && kept.state(5000, 1 << 40).is_some());
    }

    #[test]
    fn mistral5_prefix_goes_on_where_pages_and_state_are() {
        let mut kept = Prefixes::default();
        let (texts, pages, states) = ([11, 12, 13], [1, 2, 3], [0, 5, 6]);
        let start = |kept: &Prefixes, length: usize| kept.start(length, PAGE, &texts[..length / PAGE], &pages, &states);
        for at in 0..3 {
            kept.read([true, at < 2], at, pages[at], texts[at]);
        }
        // Pages alone do not do.
        assert_eq!(start(&kept, 3 * PAGE + 1), [0, 0]);
        kept.saved(5, 12, Slot::default());
        kept.saved(6, 13, Slot::default());
        assert_eq!(start(&kept, 3 * PAGE + 1), [3, 2]);
        // A token must be left to read.
        assert_eq!(start(&kept, 3 * PAGE), [2, 2]);
        assert_eq!(start(&kept, 2 * PAGE), [0, 0]);
        // Another text under the same numbers.
        assert_eq!(kept.start(3 * PAGE + 1, PAGE, &[11, 99, 98], &pages, &states), [0, 0]);
        // The scheduler gives page 2 to another text, which chip 0 reads: chip 1 must drop the old one.
        kept.read([true, false], 0, 2, 77);
        assert_eq!((kept.drops(), kept.drops()), (Some((1, 2)), None));
        assert_eq!(start(&kept, 3 * PAGE + 1), [0, 0]);
        // Both chips read another text under a number, one after the other: neither drops it.
        kept.read([false, true], 0, 2, 55);
        kept.read([true, false], 0, 2, 55);
        assert_eq!((kept.drops(), kept.here(&[55], &[2])), (None, [1, 1]));
        kept.fit(1, 1);
        assert_eq!((kept.drops(), kept.drops()), (Some((1, 1)), None));
        // Without room the page goes that was used longest ago, of one text the last.
        kept.used(&[1, 3]);
        kept.fit(0, 1);
        assert_eq!([kept.drops(), kept.drops(), kept.drops()], [Some((0, 2)), Some((0, 3)), None]);
    }

    /// Conversations that grow and branch, on chips that are behind the board: what it finds is there when they come to
    /// it, and no chip runs out of pages.
    #[test]
    fn mistral5_prefix_at_random() {
        enum Job {
            Drop(u32),
            Begin { place: usize, blocks: Vec<u32>, texts: Vec<u64> },
            Read { place: usize, pages: usize, keep: Vec<(usize, u32, u64)> },
            Leave(usize),
        }
        const POOL: usize = 40;
        const LONGEST: usize = 6;
        const PLACES: usize = 4;
        let mut seed = 5u64;
        let mut next = move |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let mut kept = Prefixes::default();
        let mut chips: [(Pages, VecDeque<Job>); CHIPS] = std::array::from_fn(|_| (Pages::new(POOL, PLACES), VecDeque::new()));
        let (mut reused, mut dropped) = (0, 0);
        for turn in 0..60_000 {
            let (chip, place) = (next(CHIPS), next(PLACES));
            // One of a few conversations; its hashes, and the scheduler's numbers, which now and then change hands.
            let (talk, length) = (next(9) as u64, 1 + next(LONGEST));
            let texts: Vec<u64> = (0..length as u64).map(|at| 1000 * talk + at).collect();
            let numbers: Vec<u32> = (0..length as u32).map(|at| 1 + (talk as u32 * 5 + at + turn / 5000) % 50).collect();
            // Room for it first: no user has more pages than the longest text and one.
            kept.fit(chip, POOL - 1 - PLACES * (LONGEST + 1) - LONGEST);
            let start = kept.start(length * PAGE + 1, PAGE, &texts, &numbers, &numbers)[chip];
            kept.used(&numbers[..start]);
            reused += start;
            let begin = Job::Begin { place, blocks: numbers[..start].to_vec(), texts: texts[..start].to_vec() };
            let keep: Vec<_> = (start..length).map(|at| (at, numbers[at], texts[at])).collect();
            let mut tell = |kept: &mut Prefixes, chips: &mut [(Pages, VecDeque<Job>); CHIPS]| {
                while let Some((chip, number)) = kept.drops() {
                    chips[chip].1.push_back(Job::Drop(number));
                    dropped += 1;
                }
            };
            tell(&mut kept, &mut chips);
            chips[chip].1.push_back(begin);
            for &(at, number, text) in &keep {
                kept.read(std::array::from_fn(|own| own == chip), at, number, text);
                kept.saved(number, text, Slot::default());
            }
            chips[chip].1.push_back(Job::Read { place, pages: length + 1, keep });
            tell(&mut kept, &mut chips);
            if next(2) == 0 {
                chips[chip].1.push_back(Job::Leave(place));
            }
            // The chips do some of what they were told.
            for (pages, jobs) in &mut chips {
                for _ in 0..next(7) {
                    match jobs.pop_front() {
                        Some(Job::Drop(number)) => pages.forget(number),
                        Some(Job::Begin { place, blocks, texts }) => {
                            assert_eq!(pages.found(&blocks, &texts), blocks.len(), "turn {turn}");
                            pages.share(place, &blocks);
                        }
                        Some(Job::Read { place, pages: count, keep }) => {
                            pages.ensure(place, usize::MAX, count * PAGE).unwrap();
                            keep.into_iter().for_each(|(at, number, text)| pages.keep(place, at, number, text));
                        }
                        Some(Job::Leave(place)) => pages.release(place),
                        None => (),
                    }
                }
            }
        }
        assert!(reused > 5000 && dropped > 5000, "{reused} pages reused, {dropped} dropped");
    }
}
