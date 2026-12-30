//! Who holds which pages of the attentions' pools for NemoChonk (Mistral 5) (innergate, 2026-12-30): a user's entries
//! lie in pages of [`PAGE`] entries, any pages, and every attention block of a chip has its pool laid out the same. A
//! text of the model's full length and many short ones share a pool, and a user moves by handing over its list.

use std::io;

/// What a user has in place of a page of nothing but filling: every such page is the same, and never given out.
const FILLING: u32 = 0;

/// Entries of a page: as many as a token attends to, so a short text's attention reads one page.
pub(super) const PAGE: usize = super::mistral5_pick::SEEN;

pub(super) struct Pages {
    /// The next page to give last.
    free: Vec<u32>,
    held: Vec<Vec<u32>>,
}

impl Pages {
    /// Of a pool of `pages`, one of which is the filling's.
    pub(super) fn new(pages: usize, places: usize) -> Self {
        Self { free: (FILLING + 1..pages as u32).rev().collect(), held: vec![Vec::new(); places] }
    }

    /// Gives `place` what it lacks for `entries` entries, the first `fill` of them filling.
    pub(super) fn ensure(&mut self, place: usize, fill: usize, entries: usize) -> io::Result<()> {
        while self.held[place].len() * PAGE < entries {
            let filling = (self.held[place].len() + 1) * PAGE <= fill;
            let page = if filling { Some(FILLING) } else { self.free.pop() };
            self.held[place].push(page.ok_or_else(|| io::Error::other("the attentions' memory has no free page"))?);
        }
        Ok(())
    }

    pub(super) fn release(&mut self, place: usize) {
        let held = std::mem::take(&mut self.held[place]);
        self.free.extend(held.into_iter().rev().filter(|&page| page != FILLING));
    }

    /// `to` gives up what it holds and gets what `from` holds.
    pub(super) fn hand(&mut self, from: usize, to: usize) {
        self.release(to);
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
        pages.ensure(0, 0, 1).unwrap();
        pages.ensure(1, 0, PAGE + 1).unwrap();
        pages.ensure(0, 0, PAGE + 1).unwrap();
        assert_eq!((pages.of(0), pages.of(1)), (&[1, 4][..], &[2, 3][..]));
        assert_eq!(entry(pages.of(0), PAGE + 5), 4 * PAGE + 5);
        assert!(pages.ensure(2, 0, 1).is_err());
        pages.hand(1, 0);
        assert_eq!((pages.of(0), pages.of(1)), (&[2, 3][..], &[][..]));
        pages.ensure(2, 0, 2 * PAGE).unwrap();
        assert_eq!(pages.of(2), &[1, 4]);
        pages.release(0);
        // The filling takes no page.
        pages.ensure(1, 3 * PAGE + 1, 5 * PAGE).unwrap();
        assert_eq!(pages.of(1), &[0, 0, 0, 2, 3]);
        pages.release(1);
        pages.ensure(1, 0, 2 * PAGE).unwrap();
        assert_eq!(pages.of(1), &[2, 3]);
        assert!(pages.ensure(1, 0, 3 * PAGE).is_err());
    }
}
