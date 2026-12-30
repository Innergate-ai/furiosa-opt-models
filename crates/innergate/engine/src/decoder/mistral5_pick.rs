//! The host's choice of the tokens that NemoChonk (Mistral 5)'s attention sees once a text is longer than 2,048 tokens
//! (innergate, 2026-12-30): the 2,048 best of a row's indexer scores, equal scores to the earlier token, as the
//! reference has it. `qwen4_pick`'s way: a sample of the scores gives a cut-off that somewhat more than enough reach,
//! one scan collects those, and the best are selected among them.

/// Tokens a row's attention sees at most.
pub(super) const SEEN: usize = 2048;

/// Buffers that a thread keeps from choice to choice.
#[derive(Default)]
pub(super) struct Picker {
    sample: Vec<i32>,
    kept: Vec<u64>,
}

/// A score as an integer in the order of `f32::total_cmp`; -0 counts as 0, since the reference holds them equal.
#[inline(always)]
fn key(score: f32) -> i32 {
    let bits = (score + 0.0).to_bits() as i32;
    bits ^ (((bits >> 31) as u32) >> 1) as i32
}

/// Orders by score, the best first, then by place, the earliest first: smaller is better.
#[inline(always)]
fn rank(key: i32, place: usize) -> u64 {
    ((!(key as u32 ^ 0x8000_0000)) as u64) << 32 | place as u64
}

fn scan(scores: &[f32], first: usize, cut: i32, kept: &mut Vec<u64>) {
    for (i, &score) in scores.iter().enumerate() {
        let key = key(score);
        if key >= cut {
            kept.push(rank(key, first + i));
        }
    }
}

/// [`scan`], 16 scores at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn scan_wide(scores: &[f32], first: usize, cut: i32, kept: &mut Vec<u64>) {
    use std::arch::x86_64::*;
    let limit = _mm512_set1_epi32(cut);
    let mut lines = scores.chunks_exact(16);
    let mut at = first;
    for line in &mut lines {
        // SAFETY: `line` holds 16 values, and the load needs no alignment.
        let x = unsafe { _mm512_loadu_ps(line.as_ptr()) };
        let x = _mm512_castps_si512(_mm512_add_ps(x, _mm512_setzero_ps()));
        let keys = _mm512_xor_si512(x, _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(x)));
        let mut mask = _mm512_cmpge_epi32_mask(keys, limit);
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            kept.push(rank(key(line[j]), at + j));
        }
        at += 16;
    }
    scan(lines.remainder(), at, cut, kept);
}

impl Picker {
    /// The places of the [`SEEN`] best of a row's scores, in rising order; `tiles` hold them one after the other. All
    /// places if there are no more than that.
    pub(super) fn pick(&mut self, tiles: &[&[f32]], out: &mut Vec<u32>) {
        out.clear();
        let count = tiles.iter().map(|tile| tile.len()).sum::<usize>();
        if count <= SEEN {
            out.extend(0..count as u32);
            return;
        }
        let Self { sample, kept } = self;
        let mut cut = i32::MIN;
        if count >= 4 * SEEN {
            sample.clear();
            for tile in tiles {
                // One score of each 16, another place from line to line.
                sample.extend(tile.chunks_exact(16).enumerate().map(|(l, line)| key(line[l * 7 % 16])));
            }
            let want = SEEN * sample.len() / count * 5 / 4 + 32;
            if want < sample.len() {
                cut = *sample.select_nth_unstable_by(want, |a, b| b.cmp(a)).1;
            }
        }
        loop {
            kept.clear();
            let mut first = 0;
            for tile in tiles {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: the processor has AVX-512F.
                    unsafe { scan_wide(tile, first, cut, kept) };
                    first += tile.len();
                    continue;
                }
                scan(tile, first, cut, kept);
                first += tile.len();
            }
            if kept.len() >= SEEN {
                break;
            }
            // The sample was not like the row: take every score.
            cut = i32::MIN;
        }
        if kept.len() > SEEN {
            kept.select_nth_unstable(SEEN);
        }
        out.extend(kept[..SEEN].iter().map(|&rank| rank as u32));
        out.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted(scores: &[f32]) -> Vec<u32> {
        let mut places: Vec<u32> = (0..scores.len() as u32).collect();
        places.sort_by(|&a, &b| scores[b as usize].partial_cmp(&scores[a as usize]).unwrap());
        places.truncate(SEEN);
        places.sort_unstable();
        places
    }

    #[test]
    fn as_a_stable_sort() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut picker, mut got) = (Picker::default(), Vec::new());
        for count in [1, 2047, 2048, 2049, 4096, 8191, 8192, 8193, 40_000, 131_072] {
            for kind in 0..6 {
                let scores: Vec<f32> = (0..count)
                    .map(|i| {
                        let x = (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                        match kind {
                            0 => x,
                            1 => (x * 8.0).round(),
                            2 => 0.0,
                            3 => if x < 0.0 { -0.0 } else { 0.0 },
                            4 => i as f32,
                            _ => if i % 16 == 3 { x } else { x - 100.0 },
                        }
                    })
                    .collect();
                let tiles: Vec<&[f32]> = scores.chunks(8192).collect();
                picker.pick(&tiles, &mut got);
                assert_eq!(got, sorted(&scores), "{count} scores of kind {kind}");
            }
        }
    }

    #[test]
    fn time() {
        let mut x = 1u32;
        let scores: Vec<f32> = (0..131_072).map(|_| { x = x.wrapping_mul(1664525).wrapping_add(1013904223); x as f32 }).collect();
        let tiles: Vec<&[f32]> = scores.chunks(8192).collect();
        let (mut picker, mut got) = (Picker::default(), Vec::new());
        for count in [1, 4, 16] {
            let start = std::time::Instant::now();
            for _ in 0..50 {
                picker.pick(&tiles[..count], &mut got);
            }
            println!("{} scores: {:.1} us", count * 8192, start.elapsed().as_secs_f64() * 1e6 / 50.0);
        }
    }
}
