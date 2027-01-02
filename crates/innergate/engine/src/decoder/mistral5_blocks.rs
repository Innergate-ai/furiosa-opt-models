//! Sort each row's expert picks into chip blocks: one expert applied to up to 8 rows.

pub const ROWS: usize = 16;
pub const PICKS: usize = 10;
pub const EXPERTS: usize = 512;
pub const BLOCK_ROWS: usize = 8;
pub const LAUNCH_BLOCKS: usize = 64;
pub const MAX_BLOCKS: usize = 192;

/// The picks of a row that is nobody's: it takes no place in a block, and its `place`s are 0, for weights of 0.
pub const NOBODY: [i32; PICKS] = [-1; PICKS];

/// The picks of `R` rows as blocks, at most `M`, in launches of `L`.
pub struct Blocks<const R: usize = ROWS, const M: usize = MAX_BLOCKS, const L: usize = LAUNCH_BLOCKS> {
    /// Launches of `L` blocks.
    pub launches: usize,
    /// Blocks that hold a row; the ones after them, to the end of the last launch, repeat them.
    pub live: usize,
    pub expert: [u16; M],
    /// The row at each place of a block; places without one repeat the first.
    pub row: [[u8; BLOCK_ROWS]; M],
    /// Where a row's pick is computed: block * `BLOCK_ROWS` + place.
    pub place: [[u16; PICKS]; R],
}

impl<const R: usize, const M: usize, const L: usize> Blocks<R, M, L> {
    pub fn empty() -> Self {
        Self { launches: 0, live: 0, expert: [0; M], row: [[0; BLOCK_ROWS]; M], place: [[0; PICKS]; R] }
    }
}

// inline(always): out-of-line codegen for this body is pathologically slow (rustc 1.96, ~165
// cycles per fill iteration); inlining at the call sites runs it in ~450 ns.
#[inline(always)]
pub fn sort<const R: usize, const M: usize, const L: usize>(picks: &[[i32; PICKS]; R], live: usize, out: &mut Blocks<R, M, L>) {
    const { assert!(R * PICKS <= M && M % L == 0 && R < u8::MAX as usize) };
    assert!(live <= R, "live rows {live} > {R}");

    let mut count = [0u8; EXPERTS];
    let nobody = |r: usize| picks[r] == NOBODY;
    for r in (0..live).filter(|&r| !nobody(r)) {
        for p in 0..PICKS {
            let e = picks[r][p];
            assert!(
                (0..EXPERTS as i32).contains(&e),
                "row {r} pick {p}: expert {e} outside 0..{EXPERTS}"
            );
            count[e as usize] += 1;
        }
    }

    // Prefix sum: start[e] = first block of expert e. Blocks per expert = ceil(count/8).
    let mut start = [0u16; EXPERTS];
    let mut acc = 0u16;
    for e in 0..EXPERTS {
        start[e] = acc;
        acc += ((count[e] as usize + BLOCK_ROWS - 1) / BLOCK_ROWS) as u16;
    }
    let nblocks = acc as usize; // at most ROWS * PICKS

    out.live = nblocks;
    out.launches = nblocks.div_ceil(L).max(1);
    for r in live..R {
        out.place[r] = [0; PICKS];
    }

    // Fill live blocks: rows of one expert in ascending order, 8 per block.
    for b in 0..nblocks {
        out.row[b] = [u8::MAX; BLOCK_ROWS]; // sentinel for unused places
    }
    let mut cursor = [0u16; EXPERTS]; // slots used within expert e
    let mut first = [u8::MAX; M];
    for r in 0..live {
        if nobody(r) {
            out.place[r] = [0; PICKS];
            continue;
        }
        for p in 0..PICKS {
            let e = picks[r][p] as usize;
            let slot = cursor[e];
            cursor[e] += 1;
            let b = start[e] as usize + slot as usize / BLOCK_ROWS;
            let place = slot as usize % BLOCK_ROWS;
            out.expert[b] = e as u16;
            out.row[b][place] = r as u8;
            out.place[r][p] = (b * BLOCK_ROWS + place) as u16;
            if place == 0 {
                first[b] = r as u8;
            }
        }
    }
    // Unused places repeat the block's first row.
    for b in 0..nblocks {
        for place in 0..BLOCK_ROWS {
            if out.row[b][place] == u8::MAX {
                out.row[b][place] = first[b];
            }
        }
    }

    // Filler blocks repeat live blocks so chip reads spread over places.
    let total = out.launches * L;
    if nblocks == 0 {
        for i in 0..total {
            out.expert[i] = (i % EXPERTS) as u16;
            out.row[i] = [0; BLOCK_ROWS];
        }
    } else {
        let mut src = 0usize; // (i - nblocks) % nblocks without a division
        for i in nblocks..total {
            out.expert[i] = out.expert[src];
            out.row[i] = out.row[src];
            src += 1;
            if src == nblocks {
                src = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Xorshift(u64);
    impl Xorshift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn fresh() -> Blocks {
        Blocks::empty()
    }

    /// Rows of nobody between the others change no more than their own places.
    #[test]
    fn rows_of_nobody_take_no_block() {
        let mut rng = Xorshift(0x9e3779b97f4a7c15);
        for it in 0..2000 {
            let chance = rng.next() % 9;
            let all: [[i32; PICKS]; 32] = std::array::from_fn(|_| {
                if rng.next() % 8 < chance {
                    return NOBODY;
                }
                let first = rng.next() as usize % EXPERTS;
                std::array::from_fn(|p| ((first + p * 37) % [60, EXPERTS][it % 2]) as i32)
            });
            let kept: Vec<usize> = (0..32).filter(|&r| all[r] != NOBODY).collect();
            let mut packed = [[0; PICKS]; 32];
            kept.iter().enumerate().for_each(|(at, &r)| packed[at] = all[r]);
            let (mut with, mut without) = (Blocks::<32, 384, 128>::empty(), Blocks::<32, 384, 128>::empty());
            sort(&all, 32, &mut with);
            sort(&packed, kept.len(), &mut without);
            assert_eq!((with.live, with.launches), (without.live, without.launches));
            assert_eq!(with.expert[..with.live], without.expert[..with.live]);
            for (at, &r) in kept.iter().enumerate() {
                assert_eq!(with.place[r], without.place[at]);
                for p in 0..PICKS {
                    let (b, place) = (with.place[r][p] as usize / BLOCK_ROWS, with.place[r][p] as usize % BLOCK_ROWS);
                    assert!(with.expert[b] as i32 == all[r][p] && with.row[b][place] as usize == r);
                }
            }
            assert!((0..32).filter(|r| !kept.contains(r)).all(|r| with.place[r] == [0; PICKS]));
        }
    }

    /// 32 rows in launches of 128: every pick finds its expert and its row, in as few blocks as there can be.
    #[test]
    fn wide_launches_hold_every_pick() {
        let mut rng = Xorshift(0x2545f4914f6cdd1d);
        let mut out = Blocks::<32, 384, 128>::empty();
        for it in 0..500 {
            // From few experts, many of which fill blocks, to all.
            let from = [12, 40, 200, 512][it % 4];
            let mut picks = [[0i32; PICKS]; 32];
            for row in &mut picks {
                for p in 0..PICKS {
                    row[p] = loop {
                        let e = (rng.next() % from) as i32;
                        if !row[..p].contains(&e) {
                            break e;
                        }
                    };
                }
            }
            sort(&picks, 32, &mut out);
            let mut count = [0usize; EXPERTS];
            for (r, picks) in picks.iter().enumerate() {
                for (p, &e) in picks.iter().enumerate() {
                    count[e as usize] += 1;
                    let place = usize::from(out.place[r][p]);
                    assert!(place / BLOCK_ROWS < out.live);
                    assert_eq!(i32::from(out.expert[place / BLOCK_ROWS]), e);
                    assert_eq!(usize::from(out.row[place / BLOCK_ROWS][place % BLOCK_ROWS]), r);
                }
            }
            assert_eq!(out.live, count.iter().map(|n| n.div_ceil(BLOCK_ROWS)).sum::<usize>());
            assert_eq!(out.launches, out.live.div_ceil(128));
        }
    }

    /// Independent re-derivation of the expected layout; verifies every rule.
    fn check(picks: &[[i32; PICKS]; ROWS], live: usize, out: &Blocks) {
        let total = out.launches * LAUNCH_BLOCKS;
        assert!(out.launches >= 1 && out.launches <= 3);
        assert!(total <= MAX_BLOCKS);

        let mut count = [0usize; EXPERTS];
        for r in 0..live {
            let mut seen = [false; EXPERTS];
            for p in 0..PICKS {
                let e = picks[r][p];
                assert!((0..EXPERTS as i32).contains(&e));
                assert!(!seen[e as usize], "row {r} duplicate expert");
                seen[e as usize] = true;
                count[e as usize] += 1;
            }
        }
        let mut expected = 0usize;
        let mut start = [0usize; EXPERTS];
        let mut acc = 0;
        for e in 0..EXPERTS {
            start[e] = acc;
            let n = (count[e] + BLOCK_ROWS - 1) / BLOCK_ROWS;
            acc += n;
            expected += n;
        }
        assert_eq!(out.live, expected);
        assert_eq!(out.launches, expected.div_ceil(LAUNCH_BLOCKS).max(1));

        // Expected placement: expert e's k-th row (ascending) -> block start+k/8, place k%8.
        let mut slot = [0usize; EXPERTS];
        let mut first_row = [u8::MAX; MAX_BLOCKS];
        let mut exp_expert = [u16::MAX; MAX_BLOCKS];
        let mut exp_row = [[u8::MAX; BLOCK_ROWS]; MAX_BLOCKS];
        for r in 0..live {
            for p in 0..PICKS {
                let e = picks[r][p] as usize;
                let k = slot[e];
                slot[e] += 1;
                let b = start[e] + k / BLOCK_ROWS;
                exp_expert[b] = e as u16;
                exp_row[b][k % BLOCK_ROWS] = r as u8;
                if k % BLOCK_ROWS == 0 {
                    first_row[b] = r as u8;
                }
                assert_eq!(
                    out.place[r][p] as usize,
                    b * BLOCK_ROWS + k % BLOCK_ROWS,
                    "row {r} pick {p}"
                );
            }
        }
        for r in live..ROWS {
            assert_eq!(out.place[r], [0; PICKS]);
        }
        for b in 0..expected {
            let f = first_row[b];
            for place in 0..BLOCK_ROWS {
                if exp_row[b][place] == u8::MAX {
                    exp_row[b][place] = f;
                }
            }
        }

        // Live blocks: expert, ascending rows in used places, unused places repeat the first row.
        for b in 0..expected {
            assert_eq!(out.expert[b], exp_expert[b], "block {b} expert");
            assert_eq!(out.row[b], exp_row[b], "block {b} rows");
            let f = first_row[b];
            assert_ne!(f, u8::MAX);
            let c = count[out.expert[b] as usize];
            let used = if b + 1 < expected && exp_expert[b] == exp_expert[b + 1] {
                BLOCK_ROWS
            } else if c % BLOCK_ROWS == 0 {
                BLOCK_ROWS
            } else {
                c % BLOCK_ROWS
            };
            let mut prev = u8::MIN;
            for place in 0..used {
                let r = out.row[b][place];
                assert!(r >= prev, "block {b} rows not ascending");
                prev = r;
                assert!(
                    picks[r as usize].contains(&(out.expert[b] as i32)),
                    "block {b} expert not picked by row {r}"
                );
            }
            for place in used..BLOCK_ROWS {
                assert_eq!(out.row[b][place], f, "block {b} unused place");
            }
        }

        // Filler blocks.
        if expected == 0 {
            assert_eq!(live, 0);
            for i in 0..total {
                assert_eq!(out.expert[i], (i % EXPERTS) as u16);
                assert_eq!(out.row[i], [0; BLOCK_ROWS]);
            }
        } else {
            for i in expected..total {
                let src = (i - expected) % expected;
                assert_eq!(out.expert[i], out.expert[src], "filler {i}");
                assert_eq!(out.row[i], out.row[src], "filler {i} rows");
            }
        }
    }

    #[test]
    fn random_inputs_match_brute_force() {
        let mut rng = Xorshift(0x853c49e6748fea9b);
        let mut picks = [[0i32; PICKS]; ROWS];
        let mut out = fresh();
        for it in 0..2000 {
            // every 4th input: many rows pick the same expert
            let hot = (rng.next() % EXPERTS as u64) as i32;
            let live = (rng.next() % (ROWS as u64 + 1)) as usize;
            for r in 0..live {
                let mut used = [false; EXPERTS];
                if it % 4 == 0 {
                    picks[r][0] = hot;
                    used[hot as usize] = true;
                }
                for p in (if it % 4 == 0 { 1 } else { 0 })..PICKS {
                    let mut e;
                    loop {
                        e = rng.next() % EXPERTS as u64;
                        if !used[e as usize] {
                            break;
                        }
                    }
                    used[e as usize] = true;
                    picks[r][p] = e as i32;
                }
            }
            sort(&picks, live, &mut out);
            check(&picks, live, &out);
        }
    }

    #[test]
    fn sixteen_rows_on_one_expert() {
        // all 16 rows pick expert 7 -> 2 blocks of 8
        let mut picks = [[0i32; PICKS]; ROWS];
        for r in 0..ROWS {
            picks[r][0] = 7;
            for p in 1..PICKS {
                picks[r][p] = (100 + r * PICKS + p) as i32; // distinct per row, none is 7
            }
        }
        let mut out = fresh();
        sort(&picks, ROWS, &mut out);
        check(&picks, ROWS, &out);
        assert_eq!(out.expert[0], 7);
        assert_eq!(out.expert[1], 7);
        assert_eq!(out.row[0], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(out.row[1], [8, 9, 10, 11, 12, 13, 14, 15]);
    }

    #[test]
    #[should_panic(expected = "row 3 pick 5: expert 512 outside 0..512")]
    fn bad_expert_panics_with_row_and_pick() {
        let mut picks = [[0i32; PICKS]; ROWS];
        picks[3][5] = EXPERTS as i32;
        let mut out = fresh();
        sort(&picks, ROWS, &mut out);
    }

    #[test]
    fn timing_ns_per_call() {
        let mut rng = Xorshift(12345);
        let mut picks = [[0i32; PICKS]; ROWS];
        for r in 0..ROWS {
            let mut used = [false; EXPERTS];
            for p in 0..PICKS {
                let mut e;
                loop {
                    e = rng.next() % EXPERTS as u64;
                    if !used[e as usize] {
                        break;
                    }
                }
                used[e as usize] = true;
                picks[r][p] = e as i32;
            }
        }
        let mut out = fresh();
        let n = 100_000;
        let t = std::time::Instant::now();
        for _ in 0..n {
            sort(&picks, 16, &mut out);
        }
        let ns = t.elapsed().as_nanos() as f64 / n as f64;
        println!("{ns:.1} ns per sort call");
        assert!(ns < 2000.0, "too slow: {ns:.1} ns");
    }
}