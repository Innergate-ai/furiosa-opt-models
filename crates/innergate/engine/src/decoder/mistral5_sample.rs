//! Draws a user's next token from its logits on the host, for NemoChonk (Mistral 5) (innergate, 2026-12-31). The chips step
//! ahead of vLLM, so its sampler never sees the logits: this does what it does, in its order: temperature, then min-p, then
//! top-k, then top-p of what is left. A draw depends on the request's seed and the token's position and on nothing else, so
//! a request that starts anew in the middle says the same.

/// How a request draws its tokens; one that takes the best has none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Above 0.
    pub temperature: f32,
    /// 1 for all.
    pub top_p: f32,
    /// 0 for all.
    pub top_k: usize,
    /// 0 for all.
    pub min_p: f32,
    pub seed: u64,
}

/// Tokens this far below the best, in units of the temperature, are never drawn: all of the vocabulary together there has
/// less than a hundred-thousandth of the best token's probability.
const NEVER: f32 = 24.0;

impl Sampling {
    /// The logit below which no token can be drawn, if `best` is the largest and `tops` are the largest of parts of the
    /// vocabulary: only parts above it need reading.
    pub(super) fn least(&self, best: f32, tops: &[f32]) -> f32 {
        let far = if self.min_p > 0.0 { NEVER.min(-self.min_p.ln()) } else { NEVER };
        let mut least = best - far * self.temperature;
        if (1..=tops.len()).contains(&self.top_k) {
            // At least as many tokens are at or above the k-th largest of the parts' largest.
            let mut tops = tops.to_vec();
            let (_, kth, _) = tops.select_nth_unstable_by(self.top_k - 1, |a, b| b.total_cmp(a));
            least = least.max(*kth);
        }
        least
    }

    /// The token at `position` out of `logits`, pairs of token and logit in any order that is the same every time; tokens
    /// below [`Sampling::least`] may be missing.
    pub(super) fn draw(&self, logits: &mut Vec<(u32, f32)>, position: usize) -> usize {
        let best = logits.iter().fold(f32::MIN, |best, &(_, logit)| best.max(logit));
        let far = if self.min_p > 0.0 { NEVER.min(-self.min_p.ln()) } else { NEVER };
        // From here on the second is the token's weight, the best one's being 1.
        logits.retain_mut(|(_, logit)| {
            let below = (*logit - best) / self.temperature;
            *logit = below.exp();
            below >= -far
        });
        // The heaviest first, the lower token of equals.
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k > 0 {
            if self.top_k < logits.len() {
                logits.select_nth_unstable_by(self.top_k - 1, order);
                logits.truncate(self.top_k);
            }
            // Also if there were no more: whether some are missing must not change the order, nor what is drawn.
            logits.sort_unstable_by(order);
        }
        let sum = |logits: &[(u32, f32)]| logits.iter().map(|&(_, weight)| f64::from(weight)).sum::<f64>();
        if self.top_p < 1.0 {
            let all = sum(logits);
            // Tokens lighter than this have less than the part to be left out even all together: only the others need sorting.
            let light = 0.999 * (1.0 - f64::from(self.top_p)) * all / logits.len() as f64;
            logits.retain(|&(_, weight)| f64::from(weight) >= light);
            logits.sort_unstable_by(order);
            let (enough, mut had) = (f64::from(self.top_p) * all, 0.0);
            let count = logits.iter().take_while(|&&(_, weight)| {
                let before = had;
                had += f64::from(weight);
                before < enough
            });
            let count = count.count();
            logits.truncate(count.max(1));
        }
        let mut left = uniform(self.seed, position) * sum(logits);
        let drawn = logits.iter().find(|&&(_, weight)| {
            left -= f64::from(weight);
            left < 0.0
        });
        drawn.or(logits.last()).map_or(0, |&(token, _)| token as usize)
    }
}

/// A number from 0 up to 1 for the token at `position`.
fn uniform(seed: u64, position: usize) -> f64 {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    };
    (mix(mix(seed) ^ position as u64) >> 11) as f64 / (1u64 << 53) as f64
}

/// Tokens of a run of logits, and the bits of a word of [`Allowed`].
const RUN: usize = 512;
const BITS: usize = 32;

/// The tokens that may come next, a bit each, the lowest token in the lowest bit of the first word.
#[derive(Debug, PartialEq)]
pub struct Allowed(Vec<u32>);

impl Allowed {
    /// From little-endian words; `None` if `bytes` is not one bit for each of `tokens` tokens exactly.
    pub fn new(bytes: &[u8], tokens: usize) -> Option<Self> {
        let words = || bytes.chunks_exact(4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
        (tokens % BITS == 0 && bytes.len() * 8 == tokens).then(|| Self(words()))
    }

    /// Whether `token` may come.
    pub fn has(&self, token: usize) -> bool {
        self.0.get(token / BITS).is_some_and(|word| word >> (token % BITS) & 1 == 1)
    }
}

/// The next token at `position`. `run(high)` gives the 512 little-endian FP32 logits of the tokens from `high * 512` on, for
/// `high` below `runs`. Without `how` the best allowed token, the lowest of equals; with it a draw among the allowed ones, as
/// [`Sampling::draw`]. If nothing is allowed, as if all were: the grammar has ended, and nobody reads on.
pub(super) fn choose<'a>(run: impl Fn(usize) -> &'a [u8], runs: usize, how: Option<&Sampling>, allowed: Option<&Allowed>, position: usize) -> usize {
    let value = |bytes: &[u8]| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    // Calls `each` with every allowed token of a run and its logit, in order. A mask is mostly empty or mostly full.
    let visit = |high: usize, each: &mut dyn FnMut(usize, f32)| {
        for (at, logits) in run(high).chunks_exact(4 * BITS).enumerate() {
            let first = high * RUN + at * BITS;
            let mut word = allowed.map_or(u32::MAX, |allowed| allowed.0.get(first / BITS).copied().unwrap_or(0));
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                each(first + bit, value(&logits[4 * bit..]));
                word &= word - 1;
            }
        }
    };
    let top = |high: usize| match allowed {
        None => run(high).chunks_exact(4).map(value).fold(f32::NEG_INFINITY, f32::max),
        Some(_) => {
            let mut top = f32::NEG_INFINITY;
            visit(high, &mut |_, logit| top = top.max(logit));
            top
        }
    };
    let tops: Vec<(usize, f32)> = (0..runs).map(|high| (high, top(high))).filter(|&(_, top)| top > f32::NEG_INFINITY).collect();
    let Some(best) = tops.iter().map(|&(_, top)| top).reduce(f32::max) else {
        return if allowed.is_some() { choose(run, runs, how, None, position) } else { 0 };
    };
    let least = how.map_or(best, |how| how.least(best, &tops.iter().map(|&(_, top)| top).collect::<Vec<_>>()));
    let mut near = Vec::with_capacity(if how.is_some() { 1 << 14 } else { 16 });
    for &(high, _) in tops.iter().filter(|&&(_, top)| top >= least) {
        visit(high, &mut |token, logit| {
            if logit >= least {
                near.push((token as u32, logit));
            }
        });
    }
    match how {
        Some(how) => how.draw(&mut near, position),
        None => near[0].0 as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Sampling = Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: 3 };

    fn logits(count: usize, spread: f32) -> Vec<(u32, f32)> {
        (0..count).map(|token| (token as u32, uniform(99, token) as f32 * spread)).collect()
    }

    /// The probabilities as vLLM's sampler makes them, step by step.
    fn wanted(logits: &[(u32, f32)], how: &Sampling) -> Vec<f64> {
        let soft = |values: &[f64]| {
            let best = values.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = values.iter().map(|value| (value - best).exp()).collect();
            let sum: f64 = weights.iter().sum();
            weights.into_iter().map(|weight| weight / sum).collect::<Vec<_>>()
        };
        let mut values: Vec<f64> = logits.iter().map(|&(_, logit)| f64::from(logit) / f64::from(how.temperature)).collect();
        let p = soft(&values);
        let most = p.iter().copied().fold(0.0, f64::max);
        values.iter_mut().zip(&p).filter(|(_, p)| **p < most * f64::from(how.min_p)).for_each(|(value, _)| *value = f64::MIN);
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        if how.top_k > 0 {
            order[how.top_k.min(values.len())..].iter().for_each(|&at| values[at] = f64::MIN);
        }
        let p = soft(&values);
        let mut had = 0.0;
        for at in order {
            if how.top_p < 1.0 && had >= f64::from(how.top_p) {
                values[at] = f64::MIN;
            }
            had += p[at];
        }
        soft(&values)
    }

    #[test]
    fn mistral5_sample_draws_as_vllm_does() {
        const DRAWS: usize = 200_000;
        for how in [
            ALL,
            Sampling { temperature: 0.3, ..ALL },
            Sampling { temperature: 2.0, top_p: 0.8, ..ALL },
            Sampling { top_k: 5, ..ALL },
            Sampling { min_p: 0.2, ..ALL },
            Sampling { temperature: 0.7, top_p: 0.9, top_k: 12, min_p: 0.02, seed: 8 },
            Sampling { top_p: 0.0001, ..ALL },
            Sampling { top_k: 1, temperature: 5.0, ..ALL },
        ] {
            let logits = logits(40, 6.0);
            let want = wanted(&logits, &how);
            let mut counts = vec![0usize; logits.len()];
            (0..DRAWS).for_each(|position| counts[how.draw(&mut logits.clone(), position)] += 1);
            for (&count, &p) in counts.iter().zip(&want) {
                let (mean, spread) = (DRAWS as f64 * p, (DRAWS as f64 * p * (1.0 - p)).sqrt());
                assert!((count as f64 - mean).abs() <= 4.5 * spread + 1e-6, "{how:?}: {count} draws, not {mean}");
            }
        }
    }

    /// Parts of the vocabulary that need no reading change no draw.
    #[test]
    fn mistral5_sample_needs_only_what_is_near() {
        let logits = logits(64 * 512, 40.0);
        let tops: Vec<f32> = logits.chunks(512).map(|part| part.iter().fold(f32::MIN, |top, &(_, logit)| top.max(logit))).collect();
        let best = tops.iter().copied().fold(f32::MIN, f32::max);
        for how in [ALL, Sampling { top_k: 20, ..ALL }, Sampling { min_p: 0.1, temperature: 0.5, ..ALL }, Sampling { top_p: 0.9, ..ALL }] {
            let least = how.least(best, &tops);
            for position in 0..300 {
                let mut near: Vec<_> = logits.iter().copied().filter(|&(token, _)| tops[token as usize / 512] >= least).collect();
                assert_eq!(how.draw(&mut near, position), how.draw(&mut logits.clone(), position), "{how:?}");
            }
        }
        // Few parts are near for the best 20 of 32,768.
        let near = |how: Sampling| tops.iter().filter(|&&top| top >= how.least(best, &tops)).count();
        assert!(near(Sampling { top_k: 20, ..ALL }) <= 20 && near(ALL) == 64);
    }

    #[test]
    fn mistral5_sample_depends_on_seed_and_position_alone() {
        let mut other = logits(1000, 3.0);
        let first: Vec<usize> = (0..50).map(|position| ALL.draw(&mut other.clone(), position)).collect();
        assert_eq!(first, (0..50).map(|position| ALL.draw(&mut other.clone(), position)).collect::<Vec<_>>());
        assert_ne!(first, (0..50).map(|position| Sampling { seed: 4, ..ALL }.draw(&mut other.clone(), position)).collect::<Vec<_>>());
        // The lower token of equals comes first.
        other.iter_mut().for_each(|(_, logit)| *logit = 1.0);
        assert_eq!(Sampling { top_k: 1, ..ALL }.draw(&mut other, 7), 0);
    }

    #[test]
    fn time() {
        for (spread, top_p) in [(40.0, 1.0), (40.0, 0.95), (12.0, 0.95)] {
            let (logits, how) = (logits(262_144, spread), Sampling { top_p, ..ALL });
            let mut copies = vec![logits; 20];
            let started = std::time::Instant::now();
            copies.iter_mut().enumerate().for_each(|(position, logits)| { std::hint::black_box(how.draw(logits, position)); });
            println!("a draw from 262,144 logits over {spread}, top-p {top_p}: {:.2} ms", started.elapsed().as_secs_f64() * 50.0);
        }
    }

    fn bytes(logits: &[(u32, f32)]) -> Vec<u8> {
        logits.iter().flat_map(|&(_, logit)| logit.to_le_bytes()).collect()
    }

    /// Masks of other densities, and none.
    fn masks(tokens: usize) -> Vec<Option<Allowed>> {
        let some = |part: f64, salt: u64| {
            let mut words = vec![0u32; tokens / BITS];
            (0..tokens).filter(|&token| uniform(salt, token) < part).for_each(|token| words[token / BITS] |= 1 << (token % BITS));
            words
        };
        let mut few = vec![0u32; tokens / BITS];
        few[tokens / BITS - 1] = 1 << 31;
        let one = Allowed(few.clone());
        (few[0], few[20]) = (1, 6);
        let mut all: Vec<_> = [one, Allowed(few)].into_iter().map(Some).collect();
        all.extend([0.001, 0.01, 0.5, 2.0].into_iter().zip(1..).map(|(part, salt)| Some(Allowed(some(part, salt)))));
        all.push(None);
        all
    }

    #[test]
    fn mistral5_choose_takes_the_best_or_draws_as_if_the_others_were_not_there() {
        const TOKENS: usize = 16 * RUN;
        for (round, allowed) in masks(TOKENS).iter().enumerate() {
            let mut logits = logits(TOKENS, 30.0);
            // Equals: the lowest of them wins.
            logits.iter_mut().filter(|(token, _)| token % 3 == 1).for_each(|(_, logit)| *logit = logit.round());
            let (raw, may) = (bytes(&logits), |token: usize| allowed.as_ref().is_none_or(|allowed| allowed.has(token)));
            let run = |high: usize| &raw[high * RUN * 4..][..RUN * 4];
            let rest: Vec<(u32, f32)> = logits.iter().copied().filter(|&(token, _)| may(token as usize)).collect();
            let best = rest.iter().copied().reduce(|best, other| if other.1 > best.1 { other } else { best }).unwrap();
            assert_eq!(choose(run, 16, None, allowed.as_ref(), 3), best.0 as usize, "round {round}");
            for how in [ALL, Sampling { top_k: 5, ..ALL }, Sampling { top_p: 0.9, ..ALL }, Sampling { min_p: 0.1, temperature: 3.0, ..ALL }] {
                for position in 0..100 {
                    let token = choose(run, 16, Some(&how), allowed.as_ref(), position);
                    assert!(may(token));
                    assert_eq!(token, how.draw(&mut rest.clone(), position), "{how:?}, round {round}");
                }
            }
        }
    }

    #[test]
    fn mistral5_choose_knows_its_masks() {
        let logits = logits(2 * RUN, 9.0);
        let raw = bytes(&logits);
        let run = |high: usize| &raw[high * RUN * 4..][..RUN * 4];
        let nothing = Allowed::new(&[0; 128], 2 * RUN).unwrap();
        assert_eq!(choose(run, 2, None, Some(&nothing), 0), choose(run, 2, None, None, 0));
        assert_eq!(choose(run, 2, Some(&ALL), Some(&nothing), 5), choose(run, 2, Some(&ALL), None, 5));
        assert!([0, 127, 129, 256].into_iter().all(|length| Allowed::new(&vec![0; length], 2 * RUN).is_none()));
        let mut ends = [0u8; 128];
        (ends[0], ends[127]) = (1, 0x80);
        let ends = Allowed::new(&ends, 2 * RUN).unwrap();
        assert!(ends.has(0) && ends.has(1023) && !ends.has(1) && !ends.has(1022) && !ends.has(1024));
    }
}
