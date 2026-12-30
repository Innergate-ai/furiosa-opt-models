//! Qwen4's paged FP8 attention cache (innergate, 2026-12-17): the interface the long-context work
//! builds on.
//!
//! - Each of the 10 attention layers has a key pool and a value pool of 16-token pages, FP8 E4M3 at
//!   unit scale, saturated at +-448 (as vLLM's `--kv-cache-dtype fp8` without calibrated scales).
//!   A page is `[Block 16, Kv 2, D 256]`: token-major, both KV heads a token, 512 bytes a token,
//!   8 KiB a page. A QSA block (4 aligned tokens) is one contiguous 2 KiB run.
//! - Each attention layer also has a block-key pool for the QSA indexer: `[4, 128]` BF16 a page
//!   (the page's four block keys), 1 KiB a page, indexed by the same page id.
//! - A sequence slot owns a page table: logical page `n` (positions `16n..16n+16`) is physical page
//!   `table[n]`, in every layer's pools. Pages are taken from one free list shared by all slots and
//!   given back when the slot is cleared.
//! - Byte offsets are I32 (the DMA gather's offsets), so one pool buffer stays under 2 GiB:
//!   at most 262,144 pages (4M tokens) a layer.

use std::io;

/// Tokens a page holds.
pub const PAGE_TOKENS: usize = 16;
/// Tokens a QSA block holds (`indexer_compress_ratio`).
pub const QSA_BLOCK: usize = 4;
/// QSA blocks a page holds.
pub const PAGE_BLOCKS: usize = PAGE_TOKENS / QSA_BLOCK;
/// KV heads.
pub const KV_HEADS: usize = 2;
/// Head width.
pub const HEAD: usize = 256;
/// Bytes of one token's keys (or values), both heads, in FP8.
pub const TOKEN_BYTES: usize = KV_HEADS * HEAD;
/// Bytes of one page of keys (or values).
pub const PAGE_BYTES: usize = PAGE_TOKENS * TOKEN_BYTES;
/// Bytes of one QSA block of keys (or values).
pub const BLOCK_BYTES: usize = QSA_BLOCK * TOKEN_BYTES;
/// Indexer key width.
pub const INDEX_HEAD: usize = 128;
/// Bytes of one block key (BF16).
pub const BLOCK_KEY_BYTES: usize = INDEX_HEAD * 2;
/// Bytes of one page of block keys.
pub const PAGE_KEY_BYTES: usize = PAGE_BLOCKS * BLOCK_KEY_BYTES;
/// Attention layers with a cache.
pub const ATTN_LAYERS: usize = 10;
/// HBM bytes one page costs across every attention layer: keys, values and block keys.
pub const PAGE_COST: usize = ATTN_LAYERS * (2 * PAGE_BYTES + PAGE_KEY_BYTES);
/// Pages one pool buffer may hold with I32 byte offsets.
pub const MAX_PAGES: usize = (i32::MAX as usize + 1) / PAGE_BYTES;
/// QSA: the blocks a query picks past its tail (`indexer_budget / indexer_compress_ratio`).
pub const PICKED: usize = 512;
/// Entries of a row's attention table: the picked (or, below the bound, all complete) blocks,
/// then the tail block.
pub const ENTRIES: usize = PICKED + 1;

/// The physical pages of the pool, shared by every slot. Each page carries a reference count:
/// 0 while free, else how many tables and prefix entries hold it.
#[derive(Debug)]
pub struct PagePool {
    free: Vec<u32>,
    refs: Vec<u32>,
    pages: usize,
}

impl PagePool {
    /// A pool of `pages` free pages.
    pub fn new(pages: usize) -> io::Result<Self> {
        if pages == 0 || pages > MAX_PAGES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a pool holds 1 to {MAX_PAGES} pages, not {pages}"),
            ));
        }
        // Popped from the back: low page ids first.
        Ok(Self {
            free: (0..pages as u32).rev().collect(),
            refs: vec![0; pages],
            pages,
        })
    }

    /// Pages in the pool.
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Pages not held by any slot.
    pub fn free(&self) -> usize {
        self.free.len()
    }

    /// Raises each page's count by one. Panics on a free page.
    pub fn retain(&mut self, pages: &[u32]) {
        for &page in pages {
            assert!(self.refs[page as usize] != 0, "page {page} is free");
            self.refs[page as usize] += 1;
        }
    }

    /// Lowers each page's count by one, freeing those that reach 0, last logical page first, the
    /// order `release` gives them back. Panics on a free page.
    pub fn drop_pages(&mut self, pages: &[u32]) {
        for &page in pages.iter().rev() {
            assert!(self.refs[page as usize] != 0, "page {page} is free");
            self.refs[page as usize] -= 1;
            if self.refs[page as usize] == 0 {
                self.free.push(page);
            }
        }
    }
}

/// One slot's page table. A cloned non-empty table shares its pages with the original, so
/// releasing both drops each page twice: do not clone a non-empty table.
#[derive(Debug, Default, Clone)]
pub struct PageTable {
    pages: Vec<u32>,
}

impl PageTable {
    /// Positions the table can hold now.
    pub fn capacity(&self) -> usize {
        self.pages.len() * PAGE_TOKENS
    }

    /// The physical pages, in logical order.
    pub fn pages(&self) -> &[u32] {
        &self.pages
    }

    /// Takes pages from `pool` until positions `0..positions` are held. On failure nothing is taken.
    pub fn reserve(&mut self, pool: &mut PagePool, positions: usize) -> io::Result<()> {
        let need = positions
            .div_ceil(PAGE_TOKENS)
            .saturating_sub(self.pages.len());
        if need > pool.free.len() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("{need} cache pages needed, {} free", pool.free.len()),
            ));
        }
        for _ in 0..need {
            let page = pool.free.pop().expect("counted");
            pool.refs[page as usize] = 1;
            self.pages.push(page);
        }
        Ok(())
    }

    /// Gives every page back to `pool`.
    pub fn release(&mut self, pool: &mut PagePool) {
        let pages = std::mem::take(&mut self.pages);
        pool.drop_pages(&pages);
    }

    /// Makes `pages` the table's first logical pages, retaining each from `pool`. Refused, with
    /// nothing changed, while the table is not empty.
    pub fn adopt(&mut self, pool: &mut PagePool, pages: &[u32]) -> io::Result<()> {
        if !self.pages.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a table that already holds pages cannot adopt more",
            ));
        }
        pool.retain(pages);
        self.pages.extend_from_slice(pages);
        Ok(())
    }

    /// Byte offset, in a key or value pool, of the token at `position`.
    pub fn token_offset(&self, position: usize) -> i32 {
        let page = self.pages[position / PAGE_TOKENS] as usize;
        (page * PAGE_BYTES + position % PAGE_TOKENS * TOKEN_BYTES) as i32
    }

    /// Byte offset, in a key or value pool, of QSA block `block` (positions `4 block..4 block + 4`).
    pub fn block_offset(&self, block: usize) -> i32 {
        let page = self.pages[block / PAGE_BLOCKS] as usize;
        (page * PAGE_BYTES + block % PAGE_BLOCKS * BLOCK_BYTES) as i32
    }

    /// Byte offset, in a block-key pool, of QSA block `block`'s key.
    pub fn block_key_offset(&self, block: usize) -> i32 {
        let page = self.pages[block / PAGE_BLOCKS] as usize;
        (page * PAGE_KEY_BYTES + block % PAGE_BLOCKS * BLOCK_KEY_BYTES) as i32
    }

    /// Byte offset, in a key or value pool, of logical page `page`.
    pub fn page_offset(&self, page: usize) -> i32 {
        (self.pages[page] as usize * PAGE_BYTES) as i32
    }
}

/// The dense attention table of a row at `position` (below the QSA bound, or for a check): every
/// complete block before the row's own, then the tail block, which holds the row's own position.
/// Entries `0..complete` and `ENTRIES - 1` are block byte offsets; the rest cycle over the
/// row's blocks (one block read hundreds of times slows the gather) and are hidden by [`dense_bias`]. Panics past `ENTRIES - 1` complete blocks.
pub fn dense_entries(table: &PageTable, position: usize) -> [i32; ENTRIES] {
    let complete = (position + 1) / QSA_BLOCK;
    let tail = position / QSA_BLOCK;
    assert!(
        complete <= PICKED,
        "position {position} is past the dense bound"
    );
    let mut entries: [i32; ENTRIES] =
        std::array::from_fn(|at| table.block_offset(at % complete.max(1)));
    // With `position + 1` a multiple of 4 the row's block is complete: the tail entry is hidden.
    entries[ENTRIES - 1] = table.block_offset(tail);
    entries
}

/// The additive bias, `ENTRIES x 4` positions, of a row at `position` whose first `listed` entries
/// are real blocks and whose last entry is its tail block: 0 for a visible position, -1e30 otherwise.
pub fn dense_bias(position: usize, listed: usize) -> Vec<f32> {
    const HIDDEN: f32 = -1e30;
    let mut bias = vec![HIDDEN; ENTRIES * QSA_BLOCK];
    bias[..listed * QSA_BLOCK].fill(0.0);
    if (position + 1) % QSA_BLOCK != 0 {
        let own = position % QSA_BLOCK;
        bias[PICKED * QSA_BLOCK..PICKED * QSA_BLOCK + own + 1].fill(0.0);
    }
    bias
}

/// The sparse attention table of a row at `position`: its 512 picked blocks in `picked` order, then
/// its tail block. Every picked block must be complete and visible to the row.
pub fn sparse_entries(
    table: &PageTable,
    picked: &[usize; PICKED],
    position: usize,
) -> [i32; ENTRIES] {
    let complete = (position + 1) / QSA_BLOCK;
    assert!(
        complete > PICKED,
        "position {position} is below the sparse bound"
    );
    assert!(picked.iter().all(|&block| block < complete));
    let mut entries = [table.block_offset(0); ENTRIES];
    for (entry, &block) in entries.iter_mut().zip(picked) {
        *entry = table.block_offset(block);
    }
    entries[PICKED] = table.block_offset(position / QSA_BLOCK);
    entries
}

/// The sparse row's bias: every picked position visible, then the row's visible tail positions.
pub fn sparse_bias(position: usize) -> Vec<f32> {
    dense_bias(position, PICKED)
}

/// The 512 highest scores, returned in block order. Ties may select any of the equal blocks.
pub fn top_picked(scores: &[f32]) -> [usize; PICKED] {
    assert!(scores.len() > PICKED);
    let mut order: Vec<(f32, usize)> = scores.iter().copied().zip(0..).collect();
    order.select_nth_unstable_by(PICKED, |(a, _), (b, _)| b.total_cmp(a));
    let mut picked = [0; PICKED];
    for (to, &(_, block)) in picked.iter_mut().zip(&order[..PICKED]) {
        *to = block;
    }
    picked.sort_unstable();
    picked
}

/// E4M3 encoding of a BF16 bit pattern, the host model of the device's FP32-to-E4M3 cast.
pub(crate) fn fp8_e4m3_bits(x: u16) -> u8 {
    let value = f32::from_bits((x as u32) << 16);
    if value.is_nan() {
        return 0x7f;
    }
    let bits = value.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x7f_ffff;
    let magnitude = if exponent > 127 - 7 {
        let rounded = (bits >> 20) & 0x7ff;
        let value = if (bits & 0xf_ffff) + (rounded & 1) > 0x8_0000 {
            rounded + 1
        } else {
            rounded
        };
        if value >= (((127 + 8) << 3) | 0x6) {
            0x7e
        } else {
            value - ((127 - 7) << 3)
        }
    } else if exponent == 127 - 7 {
        if mantissa >= 0x70_0000 {
            8
        } else if mantissa > 0x50_0000 {
            7
        } else if mantissa >= 0x30_0000 {
            6
        } else if mantissa > 0x10_0000 {
            5
        } else {
            4
        }
    } else if exponent == 127 - 8 {
        if mantissa >= 0x60_0000 {
            4
        } else if mantissa > 0x20_0000 {
            3
        } else {
            2
        }
    } else if exponent == 127 - 9 {
        if mantissa >= 0x40_0000 { 2 } else { 1 }
    } else if exponent == 127 - 10 && mantissa != 0 {
        1
    } else {
        0
    };
    (((bits >> 31) << 7) | magnitude) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_and_go() {
        let mut pool = PagePool::new(8).unwrap();
        let mut a = PageTable::default();
        let mut b = PageTable::default();
        a.reserve(&mut pool, 33).unwrap();
        assert_eq!(a.pages(), &[0, 1, 2]);
        b.reserve(&mut pool, 16).unwrap();
        assert_eq!(b.pages(), &[3]);
        assert!(a.reserve(&mut pool, 16 * 8).is_err());
        assert_eq!(a.pages().len(), 3);
        a.release(&mut pool);
        assert_eq!(pool.free(), 7);
        b.reserve(&mut pool, 40).unwrap();
        assert_eq!(b.pages(), &[3, 0, 1]);
    }

    #[test]
    fn a_shared_page_is_freed_only_by_the_last_release() {
        let mut pool = PagePool::new(8).unwrap();
        let mut a = PageTable::default();
        a.reserve(&mut pool, 32).unwrap();
        assert_eq!(a.pages(), &[0, 1]);
        let mut b = PageTable::default();
        b.adopt(&mut pool, a.pages()).unwrap();
        assert_eq!(pool.free(), 6);
        a.release(&mut pool);
        assert_eq!(pool.free(), 6, "b still holds the pages");
        b.release(&mut pool);
        assert_eq!(pool.free(), 8);
    }

    #[test]
    fn adopt_then_reserve_appends_fresh_pages() {
        let mut pool = PagePool::new(8).unwrap();
        let mut src = PageTable::default();
        src.reserve(&mut pool, 32).unwrap();
        let mut t = PageTable::default();
        t.adopt(&mut pool, src.pages()).unwrap();
        t.reserve(&mut pool, 64).unwrap();
        assert_eq!(t.pages(), &[0, 1, 2, 3]);
        assert_eq!(pool.free(), 4);
    }

    #[test]
    fn adopt_into_a_non_empty_table_is_refused_and_changes_nothing() {
        let mut pool = PagePool::new(8).unwrap();
        let mut t = PageTable::default();
        t.reserve(&mut pool, 16).unwrap();
        let err = t.adopt(&mut pool, &[3, 4]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(t.pages(), &[0]);
        assert_eq!(pool.free(), 7);
        assert_eq!((pool.refs[3], pool.refs[4]), (0, 0));
    }

    #[test]
    #[should_panic(expected = "page 0 is free")]
    fn a_double_drop_panics() {
        let mut pool = PagePool::new(4).unwrap();
        let mut t = PageTable::default();
        t.reserve(&mut pool, 16).unwrap();
        pool.drop_pages(&[0]);
        pool.drop_pages(&[0]);
    }

    #[test]
    fn offsets() {
        let mut pool = PagePool::new(4).unwrap();
        let mut t = PageTable::default();
        t.reserve(&mut pool, 64).unwrap();
        t.pages.swap(0, 2);
        assert_eq!(t.token_offset(0), (2 * PAGE_BYTES) as i32);
        assert_eq!(t.token_offset(17), (PAGE_BYTES + TOKEN_BYTES) as i32);
        assert_eq!(t.block_offset(5), (PAGE_BYTES + BLOCK_BYTES) as i32);
        assert_eq!(
            t.block_key_offset(6),
            (PAGE_KEY_BYTES + 2 * BLOCK_KEY_BYTES) as i32
        );
    }

    #[test]
    fn sparse_rows_show_every_pick_and_the_tail() {
        let mut pool = PagePool::new(130).unwrap();
        let mut table = PageTable::default();
        table.reserve(&mut pool, 2053).unwrap();
        let picked = std::array::from_fn(|at| PICKED - 1 - at);
        let entries = sparse_entries(&table, &picked, 2051);
        for (at, block) in picked.into_iter().enumerate() {
            assert_eq!(entries[at], table.block_offset(block));
        }
        assert_eq!(entries[PICKED], table.block_offset(512));
        let bias = sparse_bias(2051);
        assert!(bias[..PICKED * QSA_BLOCK].iter().all(|&x| x == 0.0));
        assert!(bias[PICKED * QSA_BLOCK..].iter().all(|&x| x == -1e30));

        let entries = sparse_entries(&table, &picked, 2052);
        assert_eq!(entries[PICKED], table.block_offset(513));
        let bias = sparse_bias(2052);
        assert!(bias[..PICKED * QSA_BLOCK].iter().all(|&x| x == 0.0));
        assert_eq!(&bias[PICKED * QSA_BLOCK..], &[0.0, -1e30, -1e30, -1e30]);
    }

    #[test]
    fn top_picked_selects_the_largest_scores() {
        let scores = (0..600).map(|at| at as f32).collect::<Vec<_>>();
        let picked = top_picked(&scores);
        assert_eq!(picked, std::array::from_fn(|at| at + 88));
    }

    #[test]
    fn e4m3_encodings() {
        let cases = [
            (0x0000, 0x00), // +0
            (0x8000, 0x80), // -0
            (0x3f80, 0x38), // 1
            (0xc000, 0xc0), // -2
            (0x3f88, 0x38), // 1.0625: the halfway case rounds to even 1.0
            (0x3f98, 0x3a), // 1.1875: the halfway case rounds to even 1.25
            (0x3b00, 0x01), // 2^-9, the least subnormal
            (0x3a80, 0x00), // 2^-10, halfway to zero
            (0xba80, 0x80), // -2^-10, preserving the sign of zero
            (0x3b40, 0x02), // 3 * 2^-10, halfway to an even mantissa
            (0x43e0, 0x7e), // 448
            (0xc3e0, 0xfe), // -448
            (0x43f0, 0x7e), // 480 saturates
            (0x7f80, 0x7e), // infinity saturates
            (0x7fc0, 0x7f), // NaN canonicalizes
        ];
        for (input, expected) in cases {
            assert_eq!(fp8_e4m3_bits(input), expected, "BF16 0x{input:04x}");
        }
    }

    #[test]
    fn dense_rows() {
        let mut pool = PagePool::new(4).unwrap();
        let mut t = PageTable::default();
        t.reserve(&mut pool, 64).unwrap();
        // Position 5: block 0 complete, tail block 1 with positions 4 and 5 visible.
        let e = dense_entries(&t, 5);
        assert_eq!(e[0], t.block_offset(0));
        assert_eq!(e[ENTRIES - 1], t.block_offset(1));
        // Position 11: three complete blocks, listed first and then repeated in turn.
        let e = dense_entries(&t, 11);
        assert_eq!(e[..3], [0, 1, 2].map(|b| t.block_offset(b)));
        assert_eq!(e[3..6], e[..3]);
        let b = dense_bias(5, 1);
        assert!(b[..4].iter().all(|&x| x == 0.0));
        assert!(b[4..PICKED * 4].iter().all(|&x| x < -1e29));
        assert_eq!(&b[PICKED * 4..PICKED * 4 + 4], &[0.0, 0.0, -1e30, -1e30]);
        // Position 7: blocks 0 and 1 complete, the tail hidden.
        let b = dense_bias(7, 2);
        assert!(b[..8].iter().all(|&x| x == 0.0));
        assert!(b[PICKED * 4..].iter().all(|&x| x < -1e29));
    }
}
