//! The host's choice of a row's 512 best blocks from its downloaded scores, without a copy of them (innergate,
//! 2026-12-26): a sample of the scores gives a cut-off that about 1.5 x 512 of them reach, one scan collects those, and
//! the best 512 are selected among them. The same blocks as [`super::qwen4_kvpool::top_picked`], except which of several
//! equal scores at the 512th place are taken. 2.8 times faster at 32k blocks.

use super::qwen4_index_score::TILE_BLOCKS;
use super::qwen4_kvpool::PICKED;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Whether [`pick_row`] is used (not with QWEN4_FAST_PICK=0), and whether each choice is compared with the old one
/// (QWEN4_PICK_COMPARE set).
pub(super) fn mode() -> (bool, bool) {
    static MODE: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        (
            std::env::var("QWEN4_FAST_PICK").as_deref() != Ok("0"),
            std::env::var_os("QWEN4_PICK_COMPARE").is_some(),
        )
    })
}

/// Whether the 128-row scores leave the chip as 16-bit whole numbers of 1/512 (the default), halving the
/// download; QWEN4_SCORES16=0 keeps the FP32 path. Read once.
pub(super) fn scores16() -> bool {
    static SCORES16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SCORES16.get_or_init(|| std::env::var("QWEN4_SCORES16").as_deref() != Ok("0"))
}

#[derive(Default)]
struct Buffers {
    sample: Vec<i32>,
    kept: Vec<(i32, u32)>,
}

thread_local! {
    static BUFFERS: std::cell::RefCell<Buffers> = Default::default();
}

/// A little-endian f32 as an integer in the order of `f32::total_cmp`.
#[inline(always)]
fn key(bytes: &[u8]) -> i32 {
    let x = i32::from_le_bytes(bytes.try_into().expect("four score bytes"));
    x ^ (((x >> 31) as u32) >> 1) as i32
}

/// Row `row`'s first `blocks` scores as the kernel lays them out: tiles of 128 rows of TILE_BLOCKS scores.
fn row_tiles(bytes: &[u8], row: usize, blocks: usize) -> impl Iterator<Item = (usize, &[u8])> {
    (0..blocks.div_ceil(TILE_BLOCKS)).map(move |tile| {
        let from = (tile * 128 + row) * TILE_BLOCKS * 4;
        let len = (blocks - tile * TILE_BLOCKS).min(TILE_BLOCKS);
        (tile * TILE_BLOCKS, &bytes[from..from + len * 4])
    })
}

fn scan(bytes: &[u8], first: usize, cut: i32, kept: &mut Vec<(i32, u32)>) {
    for (i, score) in bytes.chunks_exact(4).enumerate() {
        let k = key(score);
        if k >= cut {
            kept.push((k, (first + i) as u32));
        }
    }
}

/// [`scan`], 16 scores at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn scan_wide(bytes: &[u8], first: usize, cut: i32, kept: &mut Vec<(i32, u32)>) {
    use std::arch::x86_64::*;
    let limit = _mm512_set1_epi32(cut);
    let mut lines = bytes.chunks_exact(64);
    let mut at = first;
    for line in &mut lines {
        // SAFETY: `line` holds 64 bytes, and the load needs no alignment.
        let x = unsafe { _mm512_loadu_si512(line.as_ptr().cast()) };
        let keys = _mm512_xor_si512(x, _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(x)));
        let mut mask = _mm512_cmpge_epi32_mask(keys, limit);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            kept.push((key(&line[j * 4..j * 4 + 4]), (at + j) as u32));
        }
        at += 16;
    }
    scan(lines.remainder(), at, cut, kept);
}

/// The 512 best of row `row`'s first `blocks` blocks, in ascending order.
pub(super) fn pick_row(bytes: &[u8], row: usize, blocks: usize) -> [usize; PICKED] {
    assert!(blocks > PICKED);
    BUFFERS.with_borrow_mut(|Buffers { sample, kept }| {
        let mut cut = i32::MIN;
        if blocks >= 4096 {
            sample.clear();
            for (_, tile) in row_tiles(bytes, row, blocks) {
                // One score of each 64-byte line, another place from line to line.
                sample.extend(tile.chunks_exact(64).enumerate().map(|(l, line)| key(&line[l * 7 % 16 * 4..][..4])));
            }
            let want = PICKED * sample.len() / blocks * 3 / 2 + 16;
            cut = *sample.select_nth_unstable_by(want, |a, b| b.cmp(a)).1;
        }
        loop {
            kept.clear();
            for (first, tile) in row_tiles(bytes, row, blocks) {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: the processor has AVX-512F.
                    unsafe { scan_wide(tile, first, cut, kept) };
                    continue;
                }
                scan(tile, first, cut, kept);
            }
            if kept.len() >= PICKED || cut == i32::MIN {
                break;
            }
            // The sample was not like the row: take every score.
            cut = i32::MIN;
        }
        if kept.len() > PICKED {
            kept.select_nth_unstable_by(PICKED, |a, b| b.0.cmp(&a.0));
        }
        let mut picked = [0; PICKED];
        for (to, &(_, block)) in picked.iter_mut().zip(&kept[..PICKED]) {
            *to = block as usize;
        }
        picked.sort_unstable();
        picked
    })
}

/// A little-endian i16 score as the `i32` key the scan compares. Scores are whole numbers >= 0, so
/// the i16 value is already in order; no total-order transform is needed.
#[inline(always)]
fn key16(bytes: &[u8]) -> i32 {
    i16::from_le_bytes(bytes.try_into().expect("two score bytes")) as i32
}

/// Row `row`'s first `blocks` 16-bit scores as the kernel lays them out: tiles of 128 rows of
/// TILE_BLOCKS scores, two bytes a score.
fn row_tiles16(bytes: &[u8], row: usize, blocks: usize) -> impl Iterator<Item = (usize, &[u8])> {
    (0..blocks.div_ceil(TILE_BLOCKS)).map(move |tile| {
        let from = (tile * 128 + row) * TILE_BLOCKS * 2;
        let len = (blocks - tile * TILE_BLOCKS).min(TILE_BLOCKS);
        (tile * TILE_BLOCKS, &bytes[from..from + len * 2])
    })
}

fn scan16(bytes: &[u8], first: usize, cut: i32, kept: &mut Vec<(i32, u32)>) {
    for (i, score) in bytes.chunks_exact(2).enumerate() {
        let k = key16(score);
        if k >= cut {
            kept.push((k, (first + i) as u32));
        }
    }
}

/// [`scan16`], 32 scores (one 64-byte line) at a time with AVX-512BW.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
fn scan_wide16(bytes: &[u8], first: usize, cut: i32, kept: &mut Vec<(i32, u32)>) {
    use std::arch::x86_64::*;
    // cut is a sample key (0..=32767) or i32::MIN; as i16 the sentinel becomes 0, and every score
    // is >= 0, so a 0 limit keeps the whole row exactly as cut = i32::MIN does in the plain scan.
    let limit = _mm512_set1_epi16(cut as i16);
    let mut lines = bytes.chunks_exact(64);
    let mut at = first;
    for line in &mut lines {
        // SAFETY: `line` holds 64 bytes, and the load needs no alignment.
        let x = unsafe { _mm512_loadu_si512(line.as_ptr().cast()) };
        let mut mask = _mm512_cmpge_epi16_mask(x, limit);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            kept.push((key16(&line[j * 2..j * 2 + 2]), (at + j) as u32));
        }
        at += 32;
    }
    scan16(lines.remainder(), at, cut, kept);
}

/// [`pick_row`], over the 16-bit whole numbers of 1/512 [`super::qwen4_pick::scores16`] downloads:
/// the same method, one score of each 64-byte line sampled (32 scores a line), and the wide scan
/// comparing 32 i16 at once. The 512 best of row `row`'s first `blocks` blocks, in ascending order.
pub(super) fn pick_row16(bytes: &[u8], row: usize, blocks: usize) -> [usize; PICKED] {
    assert!(blocks > PICKED);
    BUFFERS.with_borrow_mut(|Buffers { sample, kept }| {
        let mut cut = i32::MIN;
        if blocks >= 4096 {
            sample.clear();
            for (_, tile) in row_tiles16(bytes, row, blocks) {
                // One score of each 64-byte line, another place from line to line.
                sample.extend(
                    tile.chunks_exact(64)
                        .enumerate()
                        .map(|(l, line)| key16(&line[l * 7 % 32 * 2..][..2])),
                );
            }
            let want = PICKED * sample.len() / blocks * 3 / 2 + 16;
            cut = *sample.select_nth_unstable_by(want, |a, b| b.cmp(a)).1;
        }
        loop {
            kept.clear();
            for (first, tile) in row_tiles16(bytes, row, blocks) {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx512bw") {
                    // SAFETY: the processor has AVX-512BW.
                    unsafe { scan_wide16(tile, first, cut, kept) };
                    continue;
                }
                scan16(tile, first, cut, kept);
            }
            if kept.len() >= PICKED || cut == i32::MIN {
                break;
            }
            // The sample was not like the row: take every score.
            cut = i32::MIN;
        }
        if kept.len() > PICKED {
            kept.select_nth_unstable_by(PICKED, |a, b| b.0.cmp(&a.0));
        }
        let mut picked = [0; PICKED];
        for (to, &(_, block)) in picked.iter_mut().zip(&kept[..PICKED]) {
            *to = block as usize;
        }
        picked.sort_unstable();
        picked
    })
}

/// Counts the rows whose choices differ, and those that differ by more than equal scores; a line every 100,000 rows.
pub(super) fn compared(old: &[usize; PICKED], new: &[usize; PICKED], scores: &[f32]) {
    static ROWS: AtomicUsize = AtomicUsize::new(0);
    static DIFFER: AtomicUsize = AtomicUsize::new(0);
    static WRONG: AtomicUsize = AtomicUsize::new(0);
    if old != new {
        DIFFER.fetch_add(1, Relaxed);
        let sorted = |picked: &[usize; PICKED]| {
            let mut x = picked.map(|block| scores[block]);
            x.sort_unstable_by(f32::total_cmp);
            x.map(f32::to_bits)
        };
        if sorted(old) != sorted(new) {
            WRONG.fetch_add(1, Relaxed);
        }
    }
    let rows = ROWS.fetch_add(1, Relaxed) + 1;
    if rows % 100_000 == 0 {
        eprintln!(
            "qwen4 pick compare: {rows} rows, {} differ, {} by more than equal scores",
            DIFFER.load(Relaxed),
            WRONG.load(Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_as_top_picked() {
        let mut x = 88172645463325252u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for blocks in [513usize, 1024, 4095, 4096, 4097, 9000, 32768] {
            // All different; the third case puts the best scores where the sample does not look.
            for case in 0..3 {
                let mut bytes = vec![0; blocks.div_ceil(TILE_BLOCKS) * 128 * TILE_BLOCKS * 4];
                let row = 77;
                let mut scores = Vec::new();
                for block in 0..blocks {
                    let noise = (next() >> 32) as u32 as f32 / 1e9 + block as f32 * 1e-3;
                    let line = block % TILE_BLOCKS / 16;
                    let score = match case {
                        0 => noise,
                        1 => -noise,
                        _ if block % 16 == line * 7 % 16 => noise + 1e3,
                        _ => noise,
                    };
                    scores.push(score);
                    let at = ((block / TILE_BLOCKS * 128 + row) * TILE_BLOCKS + block % TILE_BLOCKS) * 4;
                    bytes[at..at + 4].copy_from_slice(&score.to_le_bytes());
                }
                let mut a = super::super::qwen4_kvpool::top_picked(&scores).map(|b| scores[b].to_bits());
                let mut b = pick_row(&bytes, row, blocks).map(|b| scores[b].to_bits());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "{blocks} blocks, case {case}");
            }
        }
    }

    #[test]
    fn picks_as_top_picked_i16() {
        let mut x = 88172645463325252u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for blocks in [513usize, 1024, 4095, 4096, 4097, 9000, 32768] {
            // Whole-number scores, all >= 0, with many equal scores; the third case puts the best
            // scores where the sample looks, as in the FP32 test. The multiset of picked scores is
            // compared, not the blocks, because equal scores at the 512th place may go either way.
            for case in 0..3 {
                let mut bytes = vec![0; blocks.div_ceil(TILE_BLOCKS) * 128 * TILE_BLOCKS * 2];
                let row = 77;
                let mut scores = Vec::new();
                for block in 0..blocks {
                    let noise = (next() >> 40) as u32 % 251;
                    let line = block % TILE_BLOCKS / 32;
                    let score = match case {
                        0 => noise as i32,
                        1 => 250 - (block % 251) as i32,
                        _ if block % 32 == line * 7 % 32 => noise as i32 + 1024,
                        _ => noise as i32,
                    };
                    scores.push(score as f32);
                    let at =
                        ((block / TILE_BLOCKS * 128 + row) * TILE_BLOCKS + block % TILE_BLOCKS) * 2;
                    bytes[at..at + 2].copy_from_slice(&(score as i16).to_le_bytes());
                }
                let mut a =
                    super::super::qwen4_kvpool::top_picked(&scores).map(|b| scores[b].to_bits());
                let mut b = pick_row16(&bytes, row, blocks).map(|b| scores[b].to_bits());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "{blocks} blocks, case {case}");
            }
        }
    }
}
