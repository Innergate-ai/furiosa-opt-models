//! Where a prompt's rows cut off their choice of entries (innergate, 2026-12-30): the host's half of
//! `mistral5_index_scan`. The chip counts the entries above [`CUTS`] cut-offs a row; this narrows them down until about
//! [`SEEN`] lie above, over a text of any length. For a text longer than a launch a sample says first where to look.
//!
//! A few entries more or fewer cost little: 2% off changes an attention's output by 0.1 to 0.25%, 5% off by 0.2 to 0.5%
//! (the reference's 4,096-token text), the keys' FP8 alone by 0.05 to 0.17%.

use super::mistral5_pick::SEEN;

/// Cut-offs a row in a launch.
pub(super) const CUTS: usize = 8;
/// Rounds of the search in a sample at most.
pub(super) const SAMPLED: usize = 6;
/// No score is as far from 0: real ones lie within +-400.
const FAR: f32 = 4096.0;
/// Counts this close around [`SEEN`] are close enough to go between them: the numbers of entries above a cut-off fall
/// about evenly in the logarithm.
const CLOSE: f64 = 512.0;
/// Scores this close are the same.
const SAME: f32 = 1e-2;

/// A row's cut-off lies between two of which one has at least `rank` entries above it, the other fewer.
#[derive(Clone, Copy, Debug)]
struct Between {
    low: (f32, f64),
    high: (f32, f64),
    rank: f64,
    /// Where to look first.
    look: (f32, f32),
}

/// Where scores are.
pub(super) const LOOK: (f32, f32) = (-512.0, 512.0);

impl Between {
    fn new(entries: usize, rank: f64) -> Self {
        let low = (-FAR, entries as f64);
        // All, where there are not more.
        Self { low, high: if entries as f64 <= rank { low } else { (FAR, 0.0) }, rank, look: LOOK }
    }

    /// `n` cut-offs to count next.
    fn next(&self, n: usize) -> impl Iterator<Item = f32> + use<> {
        let (low, high) = (self.low.0, self.high.0);
        // Nothing is known yet: closer where scores are.
        let (low, high) = if low == -FAR && high == FAR { self.look } else { (low, high) };
        (1..=n).map(move |i| low + (high - low) * i as f32 / (n + 1) as f32)
    }

    fn learn(&mut self, cut: f32, above: f64) {
        if above >= self.rank {
            if cut > self.low.0 {
                self.low = (cut, above);
            }
        } else if cut < self.high.0 {
            self.high = (cut, above);
        }
    }

    fn done(&self) -> bool {
        self.low.1 - self.high.1 <= CLOSE || self.high.0 - self.low.0 <= SAME
    }

    /// The cut-off with `rank` entries above it, by the logarithm's straight line between the two.
    fn cut(&self) -> f32 {
        let (low, high) = (self.low, self.high);
        if low.1 <= high.1 || low.1 - high.1 > CLOSE && high.0 - low.0 <= SAME {
            // All; or many entries of one score, and no room for all.
            return high.0;
        }
        let part = (low.1 / self.rank).ln() / (low.1 / high.1.max(1.0)).ln();
        low.0 + (high.0 - low.0) * part.clamp(0.0, 1.0) as f32
    }
}

/// Launches of a sample from a text of `tiles` launches: about 256 of a sample's entries are among the best.
pub(super) fn launches(tiles: usize) -> usize {
    (tiles / 8).clamp(1, 4)
}

/// The search of some rows.
pub(super) struct Search {
    /// How many entries every row sees.
    entries: Vec<usize>,
    /// The two ends of where every row's cut-off is by the sample.
    ends: Vec<[Between; 2]>,
    rows: Vec<Between>,
}

impl Search {
    pub(super) fn new(entries: impl Iterator<Item = usize>) -> Self {
        let entries: Vec<usize> = entries.collect();
        let rows = entries.iter().map(|&entries| Between::new(entries, SEEN as f64)).collect();
        Self { entries, ends: Vec::new(), rows }
    }

    /// Goes by a sample of `size` entries first. `look`: where each half of the rows most likely has its cut-offs.
    pub(super) fn sample(&mut self, size: usize, look: [(f32, f32); 2]) {
        let half = self.entries.len().div_ceil(2);
        let ends = self.entries.iter().enumerate().map(|(row, &entries)| {
            let look = look[row / half];
            let end = |rank: f64| Between {
                low: (-FAR, size as f64),
                high: (FAR, 0.0),
                rank: rank.clamp(1.0, size as f64),
                look,
            };
            let rank = SEEN as f64 * size as f64 / entries.max(SEEN) as f64;
            // Neighbours have similar scores: a run of eight counts for less than eight.
            let off = 8.0 + 3.0 * rank.sqrt();
            [end(rank + off), end(rank - off)]
        });
        self.ends = ends.collect();
    }

    /// The cut-offs to count next, [`CUTS`] a row.
    pub(super) fn next(&self) -> Vec<f32> {
        if self.ends.is_empty() {
            return self.rows.iter().flat_map(|row| row.next(CUTS)).collect();
        }
        let mut cuts = Vec::with_capacity(self.ends.len() * CUTS);
        for [a, b] in &self.ends {
            if (a.low.0, a.high.0) == (b.low.0, b.high.0) {
                cuts.extend(a.next(CUTS));
            } else {
                cuts.extend(a.next(CUTS / 2).chain(b.next(CUTS / 2)));
            }
        }
        cuts
    }

    /// What [`Self::next`]'s cut-offs have above them in the sample.
    pub(super) fn sampled(&mut self, cuts: &[f32], above: &[f64]) {
        for (ends, (cuts, above)) in self.ends.iter_mut().zip(cuts.chunks_exact(CUTS).zip(above.chunks_exact(CUTS))) {
            for end in ends {
                cuts.iter().zip(above).for_each(|(&cut, &above)| end.learn(cut, above));
            }
        }
    }

    /// Whether the sample can say no more about where the cut-offs are.
    pub(super) fn settled(&self) -> bool {
        self.ends.iter().zip(&self.entries).filter(|&(_, &entries)| entries > SEEN).flat_map(|(ends, _)| ends).all(|end| end.low.1 - end.high.1 <= 16.0 + end.rank / 4.0 || end.high.0 - end.low.0 <= SAME)
    }

    /// Ends the sample: [`CUTS`] cut-offs a row, of which the first most likely leaves more than [`SEEN`] entries above
    /// it, the last fewer.
    pub(super) fn whole(&mut self) -> Vec<f32> {
        let ends = std::mem::take(&mut self.ends);
        ends.iter()
            .zip(&self.entries)
            .flat_map(|([a, b], &entries)| {
                // A row that sees no more than it may choose takes all.
                // One that sees nothing takes none.
                let (low, high) = if entries == 0 { (FAR, FAR) } else if entries <= SEEN { (-FAR, -FAR) } else { (a.cut().max(-512.0), b.cut().min(512.0)) };
                (0..CUTS).map(move |i| low + (high - low) * i as f32 / (CUTS - 1) as f32)
            })
            .collect()
    }

    /// What some cut-offs have above them in the whole text.
    pub(super) fn counted(&mut self, cuts: &[f32], above: &[f64]) {
        for (row, (cuts, above)) in self.rows.iter_mut().zip(cuts.chunks_exact(CUTS).zip(above.chunks_exact(CUTS))) {
            cuts.iter().zip(above).for_each(|(&cut, &above)| row.learn(cut, above));
        }
    }

    /// The rows' cut-offs, if `cuts`, which [`Self::whole`] gave and [`Self::counted`] knows, have about [`SEEN`] entries
    /// between them.
    pub(super) fn between(&self, cuts: &[f32], above: &[f64]) -> Option<Vec<f32>> {
        const OFF: f64 = SEEN as f64 / 16.0;
        let rows = self.rows.iter().zip(&self.entries).zip(cuts.chunks_exact(CUTS).zip(above.chunks_exact(CUTS)));
        rows.map(|((row, &entries), (cuts, above))| {
            let (most, least) = (above[0], above[CUTS - 1]);
            if entries <= SEEN || (most - row.rank).abs() <= OFF && most < row.rank {
                Some(cuts[0])
            } else if least >= row.rank {
                (least - row.rank <= OFF).then_some(cuts[CUTS - 1])
            } else {
                (most >= row.rank).then(|| row.cut())
            }
        })
        .collect()
    }

    pub(super) fn done(&self) -> bool {
        self.rows.iter().all(Between::done)
    }

    pub(super) fn cuts(&self) -> Vec<f32> {
        self.rows.iter().zip(&self.entries).map(|(row, &entries)| if entries == 0 { FAR } else { row.cut() }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn above(scores: &[f32], cuts: &[f32]) -> Vec<f64> {
        cuts.iter().map(|&cut| scores.iter().filter(|&&score| score > cut).count() as f64).collect()
    }

    /// Scores that hang together in runs, as a text's do.
    fn scores(entries: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        };
        let mut run = 0.0;
        (0..entries)
            .map(|at| {
                if at % 40 == 0 {
                    run = random() * random() * 90.0;
                }
                run + random() * random() * random() * 60.0
            })
            .collect()
    }

    fn search_best(scores: &[f32]) -> f32 {
        let mut all = scores.to_vec();
        all.sort_by(|a, b| b.total_cmp(a));
        all[SEEN]
    }

    #[test]
    fn mistral5_cut_keeps_as_many_as_seen() {
        const LAUNCH: usize = 32768;
        for (entries, most) in [(2049, 5), (5000, 5), (32768, 5), (131_072, 1), (400_000, 1), (1 << 20, 1)] {
            let scores = scores(entries, entries as u64);
            let mut search = Search::new(std::iter::once(entries));
            if entries > LAUNCH {
                let size = launches(entries.div_ceil(LAUNCH)) * LAUNCH;
                let step = entries / size;
                let sample: Vec<f32> = scores.chunks(8 * step).flat_map(|run| run[..8].to_vec()).take(size).collect();
                // A right place to look, a wrong one, and none.
                let best = search_best(&scores);
                let look = [(best - 9.0, best + 7.0), (best + 40.0, best + 60.0), LOOK][entries / 7 % 3];
                search.sample(size, [look; 2]);
                let mut sampled = 0;
                while sampled < SAMPLED && !search.settled() {
                    let cuts = search.next();
                    search.sampled(&cuts, &above(&sample, &cuts));
                    sampled += 1;
                }
                let cuts = search.whole();
                // Only what lies above the first is counted.
                let some: Vec<f32> = scores.iter().copied().filter(|&score| score > cuts[0]).collect();
                let counts = above(&some, &cuts);
                search.counted(&cuts, &counts);
                if let Some(cut) = search.between(&cuts, &counts) {
                    let kept = above(&scores, &cut)[0];
                    println!("{entries}: {kept} of {} marked after {sampled} samples of {size}", some.len());
                    assert!((kept - SEEN as f64).abs() <= 128.0);
                    continue;
                }
                println!("{entries}: {} marked are not enough", some.len());
            }
            let mut rounds = 0;
            while !search.done() {
                let cuts = search.next();
                search.counted(&cuts, &above(&scores, &cuts));
                rounds += 1;
            }
            let kept = above(&scores, &search.cuts())[0];
            println!("{entries}: {kept} after {rounds} more");
            assert!(rounds <= most && (kept - SEEN as f64).abs() <= 64.0, "{entries}: {kept} after {rounds}");
        }
    }

    #[test]
    fn mistral5_cut_leaves_out_what_is_all_the_same() {
        let scores: Vec<f32> = (0..20000).map(|at| if at < 1500 { 1.0 + at as f32 / 100.0 } else { 0.0 }).collect();
        let mut search = Search::new(std::iter::once(scores.len()));
        while !search.done() {
            let cuts = search.next();
            search.counted(&cuts, &above(&scores, &cuts));
        }
        assert_eq!(above(&scores, &search.cuts())[0], 1500.0);
    }
}
