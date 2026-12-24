//! An index of known prompt prefixes, so sequences can share attention-cache pages.
//!
//! A conversation's next turn repeats the text of its earlier turns: the pages holding the shared
//! text's attention cache stay in the pool while the new turn runs, and only the new tokens take
//! fresh pages. The recurrent layers' state cannot be cut back, so it is saved at chunk boundaries
//! of 128 tokens, and an entry's token count is always a multiple of 128.
//!
//! The one rule callers rely on: a page in an entry is full and never written again.

use std::collections::HashMap;
use std::io;

use super::qwen4_kvpool::{PAGE_TOKENS, PagePool};

/// Tokens between saved states: an entry's token count is a nonzero multiple of this.
pub const CHUNK: usize = 128;

/// FNV-1a basis and prime: the rolling prefix hash. A collision may cost a hit, never cause a
/// false match, because `find` compares the tokens themselves.
const HASH_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0000_0100_0000_01b3;

fn hash(tokens: &[i64]) -> u64 {
    let mut hash = HASH_BASIS;
    for &token in tokens {
        hash = (hash ^ token as u64).wrapping_mul(HASH_PRIME);
    }
    hash
}

/// A known prefix: its tokens, the pages holding their cache, the recurrent state saved at the
/// end of them, and when the index last used them.
struct Entry<S> {
    tokens: Vec<i64>,
    pages: Vec<u32>,
    state: S,
    used: u64,
    /// Stored when a longer entry already continued it: a beginning saved because another sequence
    /// shares it, never an outdated turn.
    branch: bool,
}

/// At most `limit` known prefixes. When one is over, an outdated entry — one another entry
/// strictly extends and every entry extending it continues with the same 128 tokens — is evicted
/// first; else the least recently used.
pub struct PrefixIndex<S> {
    limit: usize,
    clock: u64,
    entries: Vec<Entry<S>>,
    // (hash of the tokens, token count) to the index in `entries`.
    by_hash: HashMap<(u64, usize), usize>,
}

fn key<S>(entry: &Entry<S>) -> (u64, usize) {
    (hash(&entry.tokens), entry.tokens.len())
}

impl<S> PrefixIndex<S> {
    /// An index holding at most `entries` prefixes.
    pub fn new(entries: usize) -> Self {
        Self {
            limit: entries,
            clock: 0,
            entries: Vec::new(),
            by_hash: HashMap::new(),
        }
    }

    /// Entries stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The most prefixes the index holds.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Whether no entry is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The next use stamp: uses are ordered by it, so the least recently used is the smallest.
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The entry to drop: the least recently used outdated one, else the least recently used;
    /// `None` when no entry is stored. An entry is outdated when another entry strictly extends it
    /// and all entries extending it continue it with the same 128 tokens: a beginning two entries
    /// continue differently is shared by several conversations and not outdated, nor is one stored
    /// after its continuation (`branch`): the second sequence sharing it is still running. Token counts are
    /// multiples of 128, so the chunk after an entry always exists in what extends it.
    fn victim(&self) -> Option<usize> {
        let outdated = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.branch)
            .filter(|(_, entry)| {
                let len = entry.tokens.len();
                let mut next: Option<&[i64]> = None;
                for other in &self.entries {
                    if other.tokens.len() <= len || !other.tokens.starts_with(&entry.tokens) {
                        continue;
                    }
                    let chunk = &other.tokens[len..len + CHUNK];
                    match next {
                        None => next = Some(chunk),
                        Some(first) if first == chunk => {}
                        Some(_) => return false,
                    }
                }
                next.is_some()
            })
            .min_by_key(|(_, entry)| entry.used)
            .map(|(at, _)| at);
        outdated.or_else(|| {
            self.entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(at, _)| at)
        })
    }

    /// Stores `tokens` and `state`, retaining `pages` (exactly `tokens.len() / 16` of them, each
    /// already held by a table). The same tokens stored: replaces the state, keeps the pages,
    /// refreshes the use and retains nothing. At the limit, evicts the victim — an outdated entry
    /// least recently used, else the least recently used — counting `tokens` as stored, so the
    /// earlier turn of this conversation can be the one evicted; with a limit of 0 nothing is
    /// stored. Refused, with nothing changed, unless the token count is a nonzero multiple of 128
    /// and the pages match it.
    ///
    /// The state that was displaced comes back for reuse: the old state of the same tokens, or the
    /// state of the entry evicted at the limit; with a limit of 0 the given `state` itself; else
    /// `None`.
    pub fn insert(
        &mut self,
        pool: &mut PagePool,
        tokens: &[i64],
        pages: &[u32],
        state: S,
    ) -> io::Result<Option<S>> {
        if tokens.is_empty()
            || tokens.len() % CHUNK != 0
            || pages.len() * PAGE_TOKENS != tokens.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} tokens need {} pages of {PAGE_TOKENS}, not {}",
                    tokens.len(),
                    tokens.len() / PAGE_TOKENS,
                    pages.len()
                ),
            ));
        }
        if let Some(at) = self.entries.iter().position(|entry| entry.tokens == tokens) {
            let used = self.tick();
            let old = std::mem::replace(&mut self.entries[at].state, state);
            self.entries[at].used = used;
            return Ok(Some(old));
        }
        if self.limit == 0 {
            return Ok(Some(state));
        }
        if self.entries.len() >= self.limit {
            // The new tokens count as stored while the victim is chosen: an earlier turn of this
            // conversation can be the entry dropped.
            self.push_entry(pool, tokens, pages, state);
            let at = self.victim().expect("non-empty");
            let displaced = self.drop_entry(pool, at);
            return Ok(Some(displaced));
        }
        self.push_entry(pool, tokens, pages, state);
        Ok(None)
    }

    /// Stores a new entry for `tokens`, `pages` and `state`, retaining the pages and refreshing
    /// the use.
    fn push_entry(&mut self, pool: &mut PagePool, tokens: &[i64], pages: &[u32], state: S) {
        pool.retain(pages);
        let used = self.tick();
        let branch = self
            .entries
            .iter()
            .any(|entry| entry.tokens.len() > tokens.len() && entry.tokens.starts_with(tokens));
        self.entries.push(Entry {
            tokens: tokens.to_vec(),
            pages: pages.to_vec(),
            state,
            used,
            branch,
        });
        let at = self.entries.len() - 1;
        self.by_hash.insert((hash(tokens), tokens.len()), at);
    }

    /// The entry with the longest `tokens` that is a strict prefix of the given tokens, so at
    /// least one token is left to run: refreshes its use and returns its token count, pages and
    /// state. The tokens themselves are always compared, so a hash collision cannot match two
    /// users' different texts.
    pub fn find(&mut self, tokens: &[i64]) -> Option<(usize, &[u32], &S)> {
        let mut rolling = HASH_BASIS;
        let mut best: Option<usize> = None;
        for (at, &token) in tokens.iter().enumerate() {
            rolling = (rolling ^ token as u64).wrapping_mul(HASH_PRIME);
            let len = at + 1;
            if len % CHUNK != 0 || len >= tokens.len() {
                continue;
            }
            let Some(&at_entry) = self.by_hash.get(&(rolling, len)) else {
                continue;
            };
            if self.entries[at_entry].tokens == tokens[..len] {
                best = Some(at_entry);
            }
        }
        let at = best?;
        let used = self.tick();
        self.entries[at].used = used;
        let entry = &self.entries[at];
        Some((entry.tokens.len(), &entry.pages, &entry.state))
    }

    /// Drops the victim — an outdated entry least recently used, else the least recently used —
    /// and its hold on the pages, which stay in use where a slot or another entry still holds
    /// them. The evicted entry's state comes back for reuse, `None` when the index is empty; the
    /// caller repeats it until enough pages are free.
    pub fn evict(&mut self, pool: &mut PagePool) -> Option<S> {
        let Some(at) = self.victim() else {
            return None;
        };
        Some(self.drop_entry(pool, at))
    }

    /// Whether a stored entry starts with `tokens` (or is them): a caller that knows more tokens
    /// follow can wait for them and restore the entry then. The tokens themselves are compared; empty `tokens`: some entry is
    /// stored.
    pub fn covers(&self, tokens: &[i64]) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.tokens.starts_with(tokens))
    }

    /// Whether a stored entry has exactly `tokens`.
    pub fn holds(&self, tokens: &[i64]) -> bool {
        self.entries.iter().any(|entry| entry.tokens == tokens)
    }

    /// The longest common beginning of `tokens` and any stored entry, rounded down to a multiple
    /// of 128; 0 when none. The tokens themselves are compared, stopping at the first difference.
    pub fn shared(&self, tokens: &[i64]) -> usize {
        self.entries
            .iter()
            .map(|entry| {
                entry
                    .tokens
                    .iter()
                    .zip(tokens)
                    .take_while(|&(a, b)| a == b)
                    .count()
            })
            .map(|common| common / CHUNK * CHUNK)
            .max()
            .unwrap_or(0)
    }

    /// Removes entry `at`, fixing up the hash index of whichever entry the swap moved into its
    /// place, gives its pages back and returns its state.
    fn drop_entry(&mut self, pool: &mut PagePool, at: usize) -> S {
        let entry = self.entries.swap_remove(at);
        if at < self.entries.len() {
            let moved = key(&self.entries[at]);
            self.by_hash.insert(moved, at);
        }
        self.by_hash.remove(&key(&entry));
        pool.drop_pages(&entry.pages);
        entry.state
    }
}

#[cfg(test)]
mod tests {
    use super::super::qwen4_kvpool::{PagePool, PageTable};
    use super::*;

    /// A pool of `pages` pages, two tables holding pages 0..16 and 16..32, and the token lists
    /// the tests share: `first` and `second` are disjoint 128-token texts.
    fn setup() -> (PagePool, PageTable, PageTable, Vec<i64>, Vec<i64>) {
        let mut pool = PagePool::new(32).unwrap();
        let mut a = PageTable::default();
        a.reserve(&mut pool, 256).unwrap();
        let mut b = PageTable::default();
        b.reserve(&mut pool, 256).unwrap();
        let first: Vec<i64> = (0..128).map(|at| at as i64).collect();
        let second: Vec<i64> = (1000..1128).map(|at| at as i64).collect();
        (pool, a, b, first, second)
    }

    #[test]
    fn the_longest_prefix_wins() {
        let (mut pool, a, _b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        index
            .insert(&mut pool, &longer, &a.pages()[..16], 2)
            .unwrap();
        let query = [longer, vec![7; 128]].concat();
        let (len, pages, state) = index.find(&query).unwrap();
        assert_eq!(len, 256);
        assert_eq!(pages, &a.pages()[..16]);
        assert_eq!(*state, 2);
    }

    #[test]
    fn an_exact_length_match_is_not_returned() {
        let (mut pool, a, _b, first, _second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        assert_eq!(index.find(&first), None);
        // One token past it: now a strict prefix.
        let query = [first.clone(), vec![7]].concat();
        let (len, _, state) = index.find(&query).unwrap();
        assert_eq!((len, *state), (128, 1));
    }

    #[test]
    fn different_tokens_of_the_same_length_do_not_match() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap();
        let query = [second.clone(), vec![7; 128]].concat();
        let (_, pages, state) = index.find(&query).unwrap();
        assert_eq!(pages, &b.pages()[..8]);
        assert_eq!(*state, 2);
        let query = [first.clone(), vec![7; 128]].concat();
        let (_, pages, state) = index.find(&query).unwrap();
        assert_eq!(pages, &a.pages()[..8]);
        assert_eq!(*state, 1);
    }

    #[test]
    fn eviction_follows_the_least_recently_used_and_find_refreshes() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(2);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap();
        // A find of `first` refreshes it, so `second` is now the least recently used.
        let query = [first.clone(), vec![7; 128]].concat();
        assert_eq!(index.find(&query).unwrap().2, &1);
        index
            .insert(&mut pool, &[3; 128], &a.pages()[8..16], 3)
            .unwrap();
        assert_eq!(index.len(), 2);
        // The evicted `second` no longer matches; the refreshed `first` still does.
        let query = [second.clone(), vec![7; 128]].concat();
        assert_eq!(index.find(&query), None);
        let query = [first.clone(), vec![7; 128]].concat();
        assert_eq!(index.find(&query).unwrap().2, &1);
        assert!(index.evict(&mut pool).is_some());
        assert!(index.evict(&mut pool).is_some());
        assert!(index.evict(&mut pool).is_none());
        assert!(index.is_empty());
    }

    #[test]
    fn shared_pages_survive_an_eviction_while_a_table_holds_them() {
        let (mut pool, mut a, mut b, first, _second) = setup();
        let pages = a.pages()[..8].to_vec();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &pages, 1).unwrap();
        assert!(index.evict(&mut pool).is_some());
        assert_eq!(pool.free(), 0, "table a still holds the pages");
        a.release(&mut pool);
        assert_eq!(pool.free(), 16, "table b still holds its pages");
        b.release(&mut pool);
        assert_eq!(pool.free(), 32);
    }

    #[test]
    fn reinsert_does_not_leak_references() {
        let (mut pool, mut a, mut b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &second, &a.pages()[8..16], 2).unwrap();
        // The same tokens again: replaces the state, retains nothing.
        index.insert(&mut pool, &first, &a.pages()[..8], 9).unwrap();
        index.insert(&mut pool, &second, &a.pages()[8..16], 9).unwrap();
        while index.evict(&mut pool).is_some() {}
        a.release(&mut pool);
        b.release(&mut pool);
        assert_eq!(pool.free(), pool.pages());
    }

    #[test]
    fn insert_refuses_bad_lengths_and_changes_nothing() {
        let (mut pool, a, _b, first, _second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        let err = index.insert(&mut pool, &[1; 127], &a.pages()[..8], 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        let err = index
            .insert(&mut pool, &[], &a.pages()[..8], 1)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        let err = index
            .insert(&mut pool, &first, &a.pages()[..7], 1)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(index.is_empty());
        assert_eq!(pool.free(), 0);
    }

    #[test]
    fn a_limit_of_zero_stores_nothing() {
        let (mut pool, a, _b, first, _second) = setup();
        let mut index = PrefixIndex::<u64>::new(0);
        assert_eq!(index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap(), Some(1));
        assert!(index.is_empty());
        assert_eq!(pool.free(), 0, "nothing was retained");
    }

    #[test]
    fn evict_returns_the_state_of_the_evicted_entry() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        assert_eq!(index.evict(&mut pool), None, "an empty index evicts nothing");
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap();
        assert_eq!(index.evict(&mut pool), Some(1), "the least recently used first");
        assert_eq!(index.evict(&mut pool), Some(2));
        assert_eq!(index.evict(&mut pool), None);
    }

    #[test]
    fn insert_returns_the_state_it_displaces() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        // A new entry displaces nothing.
        assert_eq!(index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap(), None);
        assert_eq!(index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap(), None);
        // The same tokens: the old state comes back.
        assert_eq!(index.insert(&mut pool, &first, &a.pages()[..8], 9).unwrap(), Some(1));
        // At the limit: the evicted least recently used entry's state comes back.
        let mut small = PrefixIndex::<u64>::new(1);
        assert_eq!(small.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap(), None);
        assert_eq!(small.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap(), Some(1));
        // A limit of 0: the given state itself comes back.
        let mut none = PrefixIndex::<u64>::new(0);
        assert_eq!(none.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap(), Some(1));
    }

    #[test]
    fn covers_and_holds_compare_the_tokens() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        assert!(!index.covers(&first));
        assert!(!index.holds(&first));
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        // The empty text: some entry is stored.
        assert!(index.covers(&[]));
        // The start of an entry and the entry itself are covered.
        assert!(index.covers(&first[..127]));
        assert!(index.covers(&first));
        assert!(!index.covers(&[first.clone(), vec![7]].concat()));
        assert!(!index.covers(&[7]));
        assert!(index.holds(&first));
        assert!(!index.holds(&first[..127]));
        assert!(!index.holds(&second));
        // A longer entry covers the shorter stored ones.
        index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 3).unwrap();
        assert!(index.covers(&first));
        assert!(!index.covers(&[9; 128]), "a text no entry starts with is not covered");
        assert!(index.holds(&longer));
    }

    #[test]
    fn shared_rounds_the_common_beginning_down() {
        let (mut pool, a, _b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        // No entries: 0.
        assert_eq!(index.shared(&first), 0);
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 1).unwrap();
        // Disjoint: 0.
        assert_eq!(index.shared(&[9; 256]), 0);
        // A departure inside a chunk: 100 of the entry's 256 shared rounds to 0.
        let query = [longer[..100].to_vec(), vec![9; 28]].concat();
        assert_eq!(index.shared(&query), 0);
        // A departure on a chunk boundary: exactly the 128 shared.
        let query = [longer[..128].to_vec(), vec![9; 64]].concat();
        assert_eq!(index.shared(&query), 128);
        // Tokens shorter than the entry: their common beginning, rounded down.
        assert_eq!(index.shared(&longer[..200]), 128);
        assert_eq!(index.shared(&longer[..127]), 0);
        // The whole entry: 256.
        assert_eq!(index.shared(&longer), 256);
    }

    #[test]
    fn shared_takes_the_best_of_several_entries() {
        let (mut pool, a, _b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 2).unwrap();
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        // The query matches the longer entry's 256 and the shorter's 128: the best wins.
        let query = [longer.clone(), vec![7; 128]].concat();
        assert_eq!(index.shared(&query), 256);
        // A query differing inside the longer entry's second chunk keeps the first chunk.
        let query = [longer[..200].to_vec(), vec![9; 56]].concat();
        assert_eq!(index.shared(&query), 128);
        // One matching only the shorter entry's whole length: 128.
        let query = [first.clone(), vec![9; 128]].concat();
        assert_eq!(index.shared(&query), 128);
    }

    #[test]
    fn an_outdated_turn_goes_before_an_older_entry_of_another_conversation() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(3);
        // Another conversation's entry, older: nothing extends it, so it is not outdated.
        index.insert(&mut pool, &second, &b.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &first, &a.pages()[..8], 2).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 3).unwrap();
        // `first` is outdated and goes, though `second` is older.
        assert_eq!(index.evict(&mut pool), Some(2));
        assert!(!index.holds(&first));
        assert!(index.holds(&second));
        assert!(index.holds(&longer));
    }

    #[test]
    fn a_beginning_shared_by_two_continuations_is_kept() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(5);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        let first_and_second = [first.clone(), second.clone()].concat();
        index
            .insert(&mut pool, &first_and_second, &a.pages()[..16], 2)
            .unwrap();
        // A second conversation continues the same beginning with different tokens.
        let third = vec![7; 128];
        let first_and_third = [first.clone(), third].concat();
        index
            .insert(&mut pool, &first_and_third, &b.pages()[..16], 3)
            .unwrap();
        // An outdated pair of another conversation, younger than the shared beginning.
        index.insert(&mut pool, &[9; 128], &b.pages()[..8], 4).unwrap();
        let extended = [[9; 128], [8; 128]].concat();
        index
            .insert(&mut pool, &extended, &b.pages()[..16], 5)
            .unwrap();
        // The outdated turn goes even though the shared beginning is older.
        assert_eq!(index.evict(&mut pool), Some(4));
        assert!(index.holds(&first), "the beginning shared by two continuations is kept");
        assert!(!index.holds(&[9; 128]));
    }

    #[test]
    fn storing_a_longer_turn_at_the_limit_drops_the_earlier_turn() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(2);
        // Another conversation's entry, older than this conversation's earlier turn.
        index.insert(&mut pool, &[9; 128], &b.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &first, &a.pages()[..8], 2).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        // At the limit: the earlier turn of the stored conversation is the victim.
        assert_eq!(
            index.insert(&mut pool, &longer, &a.pages()[..16], 3).unwrap(),
            Some(2)
        );
        assert!(!index.holds(&first));
        assert!(index.holds(&longer));
        assert!(index.holds(&[9; 128]), "the older entry of another conversation stays");
    }

    #[test]
    fn a_beginning_saved_after_its_continuation_is_not_outdated() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(2);
        index.insert(&mut pool, &[9; 128], &b.pages()[..8], 1).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 2).unwrap();
        // A second user shares `first` with `longer`: it is saved at the limit and stays.
        assert_eq!(
            index.insert(&mut pool, &first, &a.pages()[..8], 3).unwrap(),
            Some(1)
        );
        assert!(index.holds(&first));
        assert!(index.holds(&longer));
        // Nothing is outdated, so the least recently used goes next.
        assert_eq!(index.evict(&mut pool), Some(2));
        assert!(index.holds(&first));
    }

    #[test]
    fn with_no_outdated_entry_the_least_recently_used_goes() {
        let (mut pool, a, b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(2);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        index.insert(&mut pool, &second, &b.pages()[..8], 2).unwrap();
        // Nothing extends anything: the least recently used goes.
        assert_eq!(
            index.insert(&mut pool, &[3; 128], &a.pages()[8..16], 3).unwrap(),
            Some(1)
        );
        assert!(!index.holds(&first));
        assert!(index.holds(&second));
        assert_eq!(index.evict(&mut pool), Some(2));
        assert_eq!(index.evict(&mut pool), Some(3));
        assert!(index.is_empty());
    }

    #[test]
    fn evictions_leave_the_page_counts_right() {
        let (mut pool, mut a, mut b, first, second) = setup();
        let mut index = PrefixIndex::<u64>::new(4);
        index.insert(&mut pool, &first, &a.pages()[..8], 1).unwrap();
        let longer = [first.clone(), second.clone()].concat();
        index.insert(&mut pool, &longer, &a.pages()[..16], 2).unwrap();
        // The outdated `first` goes: its pages stay held by the longer entry and by table a.
        assert_eq!(index.evict(&mut pool), Some(1));
        assert_eq!(pool.free(), 0);
        a.release(&mut pool);
        assert_eq!(pool.free(), 0, "the longer entry still holds every page of a");
        assert_eq!(index.evict(&mut pool), Some(2));
        assert_eq!(pool.free(), 16, "the evicted entry gave its 16 pages back");
        b.release(&mut pool);
        assert_eq!(pool.free(), pool.pages());
    }

    /// A small LCG: the test's own source of randomness, no new crates.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }
    }

    /// One entry of the model: the tokens stored, their pages, the state, and the last use stamp.
    struct ModelEntry {
        tokens: Vec<i64>,
        pages: Vec<u32>,
        state: u64,
        used: u64,
    }

    /// 2,000 operations against a plain model: a Vec of token lists with the same semantics,
    /// compared after every operation, and at the end no page leaked.
    #[test]
    fn random_operations_against_a_model() {
        let mut rng = Lcg(0x5eed);
        let mut pool = PagePool::new(128).unwrap();
        let mut tables = vec![PageTable::default(), PageTable::default()];
        for table in &mut tables {
            table.reserve(&mut pool, 1024).unwrap();
        }
        let held: Vec<u32> = tables.iter().flat_map(|table| table.pages().iter().copied()).collect();
        let limit = 3 + rng.below(6);
        let mut index = PrefixIndex::<u64>::new(limit);
        let mut model: Vec<ModelEntry> = Vec::new();
        let mut clock = 0u64;
        let mut next_state = 1u64;

        // A random text of a random number of 128-token chunks, from the held tokens' alphabet.
        let text = |rng: &mut Lcg| -> Vec<i64> {
            let chunks = 1 + rng.below(4);
            (0..chunks * 128).map(|_| rng.below(1 << 20) as i64).collect()
        };
        let pages_for = |rng: &mut Lcg, len: usize| -> Vec<u32> {
            let need = len / 16;
            let mut pages = Vec::with_capacity(need);
            let mut seen = std::collections::HashSet::new();
            while pages.len() < need {
                let page = held[rng.below(held.len())];
                if seen.insert(page) {
                    pages.push(page);
                }
            }
            pages
        };

        for _ in 0..2000 {
            let roll = rng.below(10);
            if roll < 5 || model.is_empty() {
                // Insert a new text (or replace one already stored).
                let tokens = if !model.is_empty() && rng.below(3) == 0 {
                    model[rng.below(model.len())].tokens.clone()
                } else {
                    text(&mut rng)
                };
                let pages = pages_for(&mut rng, tokens.len());
                let state = next_state;
                next_state += 1;
                // The state the insert displaces: the old one of the same tokens, or the least
                // recently used entry's at the limit; else none.
                let expected = match model.iter().position(|entry| entry.tokens == tokens) {
                    Some(at) => Some(model[at].state),
                    None if model.len() >= limit => Some(
                        model
                            .iter()
                            .min_by_key(|entry| entry.used)
                            .map(|entry| entry.state)
                            .expect("non-empty"),
                    ),
                    None => None,
                };
                assert_eq!(
                    index.insert(&mut pool, &tokens, &pages, state).unwrap(),
                    expected
                );
                match model.iter_mut().find(|entry| entry.tokens == tokens) {
                    Some(entry) => {
                        entry.state = state;
                        clock += 1;
                        entry.used = clock;
                    }
                    None => {
                        if limit > 0 {
                            if model.len() >= limit {
                                let at = model
                                    .iter()
                                    .enumerate()
                                    .min_by_key(|(_, entry)| entry.used)
                                    .map(|(at, _)| at)
                                    .unwrap();
                                model.remove(at);
                            }
                            model.push(ModelEntry {
                                tokens: tokens.clone(),
                                pages,
                                state,
                                used: {
                                    clock += 1;
                                    clock
                                },
                            });
                        }
                    }
                }
            } else if roll < 9 {
                // A find: a stored text, or a random one, extended by random tokens.
                let base = if rng.below(2) == 0 {
                    model[rng.below(model.len())].tokens.clone()
                } else {
                    text(&mut rng)
                };
                let extra = rng.below(3) * 128;
                let query = [base, vec![42; extra]].concat();
                let best = model
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| entry.tokens.len() < query.len())
                    .filter(|(_, entry)| query.starts_with(&entry.tokens))
                    .max_by_key(|(_, entry)| entry.tokens.len())
                    .map(|(at, _)| at);
                let found = index.find(&query);
                match best {
                    Some(at) => {
                        clock += 1;
                        model[at].used = clock;
                        let (len, pages, state) = found.unwrap();
                        assert_eq!(len, model[at].tokens.len());
                        assert_eq!(pages, &model[at].pages[..]);
                        assert_eq!(*state, model[at].state);
                    }
                    None => assert!(found.is_none()),
                }
            } else {
                // An explicit evict.
                let evicted = index.evict(&mut pool);
                assert_eq!(evicted.is_some(), !model.is_empty());
                if let Some(at) = model
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.used)
                    .map(|(at, _)| at)
                {
                    assert_eq!(evicted, Some(model[at].state));
                    model.remove(at);
                }
            }
            assert_eq!(index.len(), model.len());
        }

        // Nothing leaked: evict every entry, give every table's pages back.
        while index.evict(&mut pool).is_some() {}
        for table in &mut tables {
            table.release(&mut pool);
        }
        assert_eq!(pool.free(), pool.pages());
    }
}