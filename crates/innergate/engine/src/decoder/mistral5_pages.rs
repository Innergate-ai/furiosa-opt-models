//! Who holds which pages of the attentions' pools for NemoChonk (Mistral 5) (innergate, 2026-12-30): a user's entries
//! lie in pages of [`PAGE`] entries, any pages, and every attention block of a chip has its pool laid out the same. A
//! text of the model's full length and many short ones share a pool, and a user moves by handing over its list.

use std::io;

/// Entries of a page: as many as a token attends to, so a short text's attention reads one page.
pub(super) const PAGE: usize = super::mistral5_pick::SEEN;

pub(super) struct Pages {
    /// The next page to give last.
    free: Vec<u32>,
    held: Vec<Vec<u32>>,
}

impl Pages {
    pub(super) fn new(pages: usize, places: usize) -> Self {
        Self { free: (0..pages as u32).rev().collect(), held: vec![Vec::new(); places] }
    }

    /// Gives `place` what it lacks for `entries` entries.
    pub(super) fn ensure(&mut self, place: usize, entries: usize) -> io::Result<()> {
        while self.held[place].len() * PAGE < entries {
            let page = self.free.pop();
            self.held[place].push(page.ok_or_else(|| io::Error::other("the attentions' memory has no free page"))?);
        }
        Ok(())
    }

    pub(super) fn release(&mut self, place: usize) {
        let held = std::mem::take(&mut self.held[place]);
        self.free.extend(held.into_iter().rev());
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
        let mut pages = Pages::new(4, 3);
        pages.ensure(0, 1).unwrap();
        pages.ensure(1, PAGE + 1).unwrap();
        pages.ensure(0, PAGE + 1).unwrap();
        assert_eq!((pages.of(0), pages.of(1)), (&[0, 3][..], &[1, 2][..]));
        assert_eq!(entry(pages.of(0), PAGE + 5), 3 * PAGE + 5);
        assert!(pages.ensure(2, 1).is_err());
        pages.hand(1, 0);
        assert_eq!((pages.of(0), pages.of(1)), (&[1, 2][..], &[][..]));
        pages.ensure(2, 2 * PAGE).unwrap();
        assert_eq!(pages.of(2), &[0, 3]);
        pages.release(0);
        pages.ensure(1, 2 * PAGE).unwrap();
        assert_eq!(pages.of(1), &[1, 2]);
    }
}
