//! Who holds which pages of the attentions' pools for NemoChonk (Mistral 5) (innergate, 2026-12-30): a user's entries
//! lie in pages of [`PAGE`] entries, any pages, and every attention block of a chip has its pool laid out the same. A
//! text of the model's full length and many short ones share a pool, and a user moves by handing over its list.
//! Users with the same beginning share its pages, and pages of texts that have ended are kept under the scheduler's block
//! numbers until it gives the number to another text or a user needs the room.

use std::collections::HashMap;
use std::io;

/// Where rows behind a prompt's end go, whose entries nobody sees: the same page for everybody, and never given out.
pub(super) const FILLING: u32 = 0;

/// Entries of a page: as many as a token attends to, so a short text's attention reads one page.
pub(super) const PAGE: usize = super::mistral5_pick::SEEN;

pub(super) struct Pages {
    /// The next page to give last.
    free: Vec<u32>,
    held: Vec<Vec<u32>>,
    /// How many hold a page: places, and the kept block.
    holders: Vec<u32>,
    kept: HashMap<u32, Kept>,
    clock: u64,
    /// Kept pages that went because a user needed the room: none, if the board makes room as it should.
    pub(super) evicted: usize,
}

/// A whole page of a text under the scheduler's number for it.
struct Kept {
    /// Of all tokens up to the page's end: the number alone does not say whose text it is.
    text: u64,
    page: u32,
    used: u64,
}

/// The hash of a text up to the end of each of its whole pages. It alone says whose pages a prompt goes on from, so it is
/// keyed, anew in every process: nobody can make a text that passes for another's.
pub(super) fn texts(tokens: &[usize]) -> Vec<u64> {
    texts_by(tokens, PAGE)
}

/// The same up to the end of every whole `size` tokens.
pub(super) fn texts_by(tokens: &[usize], size: usize) -> Vec<u64> {
    texts_of(0, tokens, size)
}

/// The same for the texts of one `owner`: nobody else's go on from them, equal as they may be. 0: everybody's.
pub(super) fn texts_of(owner: u64, tokens: &[usize], size: usize) -> Vec<u64> {
    use std::hash::{BuildHasher, Hasher, RandomState};
    static KEY: std::sync::OnceLock<RandomState> = std::sync::OnceLock::new();
    let page = |hash: &mut u64, page: &[usize]| {
        let mut hasher = KEY.get_or_init(RandomState::new).build_hasher();
        hasher.write_u64(*hash);
        page.iter().for_each(|&token| hasher.write_usize(token));
        *hash = hasher.finish();
        Some(*hash)
    };
    tokens.chunks_exact(size).scan(owner, page).collect()
}

impl Pages {
    /// Of a pool of `pages`, one of which is the filling's.
    pub(super) fn new(pages: usize, places: usize) -> Self {
        Self { free: (FILLING + 1..pages as u32).rev().collect(), held: vec![Vec::new(); places], holders: vec![0; pages], kept: HashMap::new(), clock: 0, evicted: 0 }
    }

    /// A page for one holder; if none is free, the one of the kept that nobody has used for longest.
    fn give(&mut self) -> Option<u32> {
        if self.free.is_empty() {
            let alone = self.kept.iter().filter(|(_, kept)| self.holders[kept.page as usize] == 1);
            let block = *alone.min_by_key(|(_, kept)| kept.used)?.0;
            self.forget(block);
            self.evicted += 1;
        }
        let page = self.free.pop()?;
        self.holders[page as usize] = 1;
        Some(page)
    }

    /// Pages that nobody holds.
    #[cfg(test)]
    pub(super) fn spare(&self) -> usize {
        self.free.len()
    }

    fn drop(&mut self, page: u32) {
        if page != FILLING {
            self.holders[page as usize] -= 1;
            if self.holders[page as usize] == 0 {
                self.free.push(page);
            }
        }
    }

    /// Keeps the whole page `at` of `place`, whose text up to its end is `text`, as the scheduler's `block`.
    pub(super) fn keep(&mut self, place: usize, at: usize, block: u32, text: u64) {
        let page = self.held[place][at];
        if page == FILLING {
            return;
        }
        self.clock += 1;
        if let Some(kept) = self.kept.get_mut(&block).filter(|kept| kept.text == text) {
            // Read twice: the first stays.
            kept.used = self.clock;
            return;
        }
        self.forget(block);
        self.holders[page as usize] += 1;
        self.kept.insert(block, Kept { text, page, used: self.clock });
    }

    /// Lets go of the page kept as `block`, if there is one.
    pub(super) fn forget(&mut self, block: u32) {
        if let Some(kept) = self.kept.remove(&block) {
            self.drop(kept.page);
        }
    }

    /// How many of a text's first pages are here, by the scheduler's `blocks` for them and the text's [`texts`].
    pub(super) fn found(&self, blocks: &[u32], texts: &[u64]) -> usize {
        let here = |(block, text): &(&u32, &u64)| self.kept.get(block).is_some_and(|kept| kept.text == **text);
        blocks.iter().zip(texts).take_while(here).count()
    }

    /// `place` gives up what it holds and begins with the pages of `blocks`, all of them [`Pages::found`].
    pub(super) fn share(&mut self, place: usize, blocks: &[u32]) {
        self.release(place);
        self.clock += 1;
        for block in blocks {
            let kept = self.kept.get_mut(block).expect("a block that was found");
            kept.used = self.clock;
            self.holders[kept.page as usize] += 1;
            self.held[place].push(kept.page);
        }
    }

    /// A page of its own for `place`, after those it shares, to go on in the one kept as `block`, which is not full: the
    /// two pages, for the caller to copy what the first has.
    pub(super) fn part(&mut self, place: usize, block: u32) -> io::Result<(u32, u32)> {
        self.clock += 1;
        let kept = self.kept.get_mut(&block).ok_or_else(|| io::Error::other("a part of a page that nobody keeps"))?;
        kept.used = self.clock;
        let from = kept.page;
        // Not to be given away for its own copy.
        self.holders[from as usize] += 1;
        let to = self.give();
        self.drop(from);
        let to = to.ok_or_else(|| io::Error::other("the attentions' memory has no free page"))?;
        self.held[place].push(to);
        Ok((from, to))
    }

    /// Gives `place` what it lacks for `entries` entries, of which those from `end` on are filling.
    pub(super) fn ensure(&mut self, place: usize, end: usize, entries: usize) -> io::Result<()> {
        while self.held[place].len() * PAGE < entries {
            let filling = self.held[place].len() * PAGE >= end;
            let page = if filling { Some(FILLING) } else { self.give() };
            self.held[place].push(page.ok_or_else(|| io::Error::other("the attentions' memory has no free page"))?);
        }
        Ok(())
    }

    pub(super) fn release(&mut self, place: usize) {
        let held = std::mem::take(&mut self.held[place]);
        held.into_iter().rev().for_each(|page| self.drop(page));
    }

    /// The prompt of `place` has ended: its steps' entries come where its filling was.
    pub(super) fn end(&mut self, place: usize) {
        while self.held[place].last() == Some(&FILLING) {
            self.held[place].pop();
        }
    }

    /// `to` gives up what it holds and gets what `from` holds, whose prompt has ended.
    pub(super) fn hand(&mut self, from: usize, to: usize) {
        self.release(to);
        self.end(from);
        self.held.swap(from, to);
    }

    pub(super) fn of(&self, place: usize) -> &[u32] {
        &self.held[place]
    }
}

/// Where `entry` of a user with `pages` lies in the pools.
pub(super) fn entry(pages: &[u32], entry: usize) -> usize {
    pages[entry / PAGE] as usize * PAGE + entry % PAGE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_pages_come_back() {
        let mut pages = Pages::new(5, 3);
        const ALL: usize = usize::MAX;
        pages.ensure(0, ALL, 1).unwrap();
        pages.ensure(1, ALL, PAGE + 1).unwrap();
        pages.ensure(0, ALL, PAGE + 1).unwrap();
        assert_eq!((pages.of(0), pages.of(1)), (&[1, 4][..], &[2, 3][..]));
        assert_eq!(entry(pages.of(0), PAGE + 5), 4 * PAGE + 5);
        assert!(pages.ensure(2, ALL, 1).is_err());
        pages.hand(1, 0);
        assert_eq!((pages.of(0), pages.of(1)), (&[2, 3][..], &[][..]));
        pages.ensure(2, ALL, 2 * PAGE).unwrap();
        assert_eq!(pages.of(2), &[1, 4]);
        pages.release(0);
        // The filling takes no page, and makes room when the prompt has ended.
        pages.ensure(1, PAGE + 1, 5 * PAGE).unwrap();
        assert_eq!(pages.of(1), &[2, 3, 0, 0, 0]);
        pages.hand(1, 0);
        assert_eq!(pages.of(0), &[2, 3]);
        assert!(pages.ensure(0, ALL, 2 * PAGE + 1).is_err());
        pages.release(0);
        pages.ensure(1, PAGE, 2 * PAGE).unwrap();
        assert_eq!(pages.of(1), &[2, 0]);
    }

    #[test]
    fn mistral5_pages_shared() {
        const ALL: usize = usize::MAX;
        let mut pages = Pages::new(6, 3);
        let mut text: Vec<usize> = (0..2 * PAGE + 7).collect();
        let hashes = texts(&text);
        assert_eq!(hashes.len(), 2);
        pages.ensure(0, ALL, text.len()).unwrap();
        (0..2).for_each(|at| pages.keep(0, at, 70 + at as u32, hashes[at]));
        assert_eq!(pages.found(&[70, 71], &hashes), 2);
        assert_eq!(pages.found(&[71, 70], &hashes), 0);
        // Another beginning changes every page's hash, another end only what follows it.
        text[PAGE] += 1;
        assert_eq!(pages.found(&[70, 71], &texts(&text)), 1);
        text[0] += 1;
        assert_eq!(pages.found(&[70, 71], &texts(&text)), 0);
        // Two hold the same pages, and go on in their own.
        pages.share(1, &[70, 71]);
        pages.ensure(1, ALL, 2 * PAGE + 1).unwrap();
        assert_eq!(pages.of(0)[..2], pages.of(1)[..2]);
        assert_ne!(pages.of(0)[2], pages.of(1)[2]);
        // What somebody holds is not given away, though it is kept too.
        pages.ensure(2, ALL, PAGE).unwrap();
        assert!(pages.ensure(2, ALL, 2 * PAGE).is_err());
        (0..3).for_each(|place| pages.release(place));
        // Kept pages outlast their users, until the room is needed: the one used last goes last.
        assert_eq!(pages.found(&[70, 71], &hashes), 2);
        pages.share(1, &[70]);
        pages.release(1);
        pages.ensure(0, ALL, 4 * PAGE).unwrap();
        assert_eq!((pages.found(&[70], &hashes), pages.found(&[71], &hashes[1..])), (1, 0));
        // A number that goes to another text.
        pages.release(0);
        pages.ensure(0, ALL, PAGE).unwrap();
        pages.keep(0, 0, 70, 5);
        assert_eq!((pages.found(&[70], &hashes), pages.found(&[70], &[5])), (0, 1));
    }

    #[test]
    fn mistral5_pages_go_on_in_a_copy() {
        let mut pages = Pages::new(4, 2);
        pages.ensure(0, usize::MAX, PAGE + 7).unwrap();
        pages.keep(0, 0, 70, 1);
        pages.keep(0, 1, 71, 2);
        pages.share(1, &[70]);
        assert_eq!(pages.part(1, 71).unwrap(), (2, 3));
        assert_eq!((pages.of(0), pages.of(1)), (&[1, 2][..], &[1, 3][..]));
        assert!(pages.part(1, 72).is_err() && pages.part(1, 71).is_err());
        // The page that is copied does not go for its copy, though nobody else holds it.
        (0..2).for_each(|place| pages.release(place));
        pages.share(1, &[]);
        pages.ensure(0, usize::MAX, PAGE).unwrap();
        assert_eq!(pages.part(1, 71).unwrap().0, 2);
        assert_eq!((pages.found(&[71], &[2]), pages.found(&[70], &[1]), pages.holders[2]), (1, 0, 1));
    }

    /// Users come, share, go on and leave at random: every page is somebody's, kept or free, and nobody writes a page
    /// that another holds.
    #[test]
    fn mistral5_pages_at_random() {
        let mut seed = 7u64;
        let mut next = move |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let mut pages = Pages::new(20, 6);
        let mut shared = 0;
        for _ in 0..200_000 {
            let place = next(6);
            match next(4) {
                0 => pages.release(place),
                1 => {
                    let blocks: Vec<u32> = (0..1 + next(4) as u32).map(|at| at + 8 * next(2) as u32).collect();
                    let hashes: Vec<u64> = blocks.iter().map(|&block| u64::from(block)).collect();
                    let found = pages.found(&blocks, &hashes);
                    pages.share(place, &blocks[..found]);
                    shared += found;
                }
                2 => {
                    let (had, more) = (pages.of(place).len(), next(3) * PAGE);
                    let _ = pages.ensure(place, usize::MAX, had * PAGE + more);
                    // New pages are the place's alone.
                    assert!(pages.of(place)[had..].iter().all(|&page| pages.holders[page as usize] == 1));
                }
                _ if !pages.of(place).is_empty() => {
                    let at = next(pages.of(place).len());
                    let block = at as u32 + 8 * next(2) as u32;
                    pages.keep(place, at, block, u64::from(block));
                }
                _ => (),
            }
            let mut holders = vec![0; 20];
            pages.held.iter().flatten().for_each(|&page| holders[page as usize] += 1);
            pages.kept.values().for_each(|kept| holders[kept.page as usize] += 1);
            assert_eq!(holders, pages.holders);
            assert_eq!(pages.free.len(), holders[1..].iter().filter(|&&holders| holders == 0).count());
        }
        assert!(shared > 1000, "{shared}");
    }
}
