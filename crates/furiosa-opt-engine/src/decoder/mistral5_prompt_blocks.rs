//! Sort a prompt's expert picks into chip blocks (innergate, 2026-12-30): one expert applied to up to 32 rows, for
//! `mistral5_experts_prompt`, and where every pick's row ends up, for `mistral5_experts_sum`.

/// The rows of a chunk at most.
pub const TOKENS: usize = 2048;
pub const PICKS: usize = 10;
pub const EXPERTS: usize = 512;
/// Rows of one expert in a block.
pub const BLOCK_ROWS: usize = 32;
pub const PASS_BLOCKS: usize = 16;
pub const PASSES: usize = 4;
pub const LAUNCH_BLOCKS: usize = PASS_BLOCKS * PASSES;
/// Every expert may leave one block nearly empty: at most (20,480 + 512 * 31) / 32 = 1,136 blocks.
pub const MAX_LAUNCHES: usize = 18;
const _: () = assert!((TOKENS * PICKS + EXPERTS * (BLOCK_ROWS - 1)) / BLOCK_ROWS <= MAX_LAUNCHES * LAUNCH_BLOCKS);
const PARTS: usize = 32;
/// The bytes of a row, and of an expert's codes in one of its matrices.
pub const ROW_BYTES: usize = 768 * 2;
const CODES: usize = 4096 * 768 / 2;
/// A pass's offsets of its codes, scales, gains (a slice each) and rows.
pub const PASS_TABLES: usize = 256 + 256 + PASS_BLOCKS * PARTS * 4 + PASS_BLOCKS * BLOCK_ROWS * 4;
pub const LAUNCH_TABLES: usize = PASSES * PASS_TABLES;

/// `picks` holds `PICKS` experts a row. Writes the tables of every launch, then the byte offsets of the picks' rows among
/// the launches' results, always for `TOKENS` rows; returns the launches. The rows `fill` marks all hold the same values
/// (`mistral5_engine::Reading`): only the first of them goes to its experts, and the others take its results.
pub fn tables(picks: &[i32], fill: &[bool], out: &mut Vec<u8>) -> Result<usize, String> {
    if picks.is_empty() || picks.len() % PICKS != 0 || picks.len() > TOKENS * PICKS || fill.len() * PICKS != picks.len() {
        return Err(format!("{} picks of {} rows", picks.len(), fill.len()));
    }
    let model = fill.iter().position(|&fill| fill);
    let copies = |row: usize| fill[row] && model != Some(row);
    let mut count = [0usize; EXPERTS];
    for (_, &e) in picks.iter().enumerate().filter(|(at, _)| !copies(at / PICKS)) {
        *usize::try_from(e).ok().and_then(|e| count.get_mut(e)).ok_or_else(|| format!("the router chose expert {e}"))? += 1;
    }
    // The next free place of every expert.
    let mut next = [0usize; EXPERTS];
    let mut expert = Vec::with_capacity(MAX_LAUNCHES * LAUNCH_BLOCKS);
    for (e, &count) in count.iter().enumerate() {
        next[e] = expert.len() * BLOCK_ROWS;
        expert.extend(std::iter::repeat_n(e, count.div_ceil(BLOCK_ROWS)));
    }
    let live = expert.len();
    let launches = live.div_ceil(LAUNCH_BLOCKS);
    out.clear();
    out.resize(launches * LAUNCH_TABLES + TOKENS * PICKS * 4, 0);
    let (blocks, places) = out.split_at_mut(launches * LAUNCH_TABLES);
    let mut rows = vec![usize::MAX; live * BLOCK_ROWS];
    for (at, (&e, to)) in picks.iter().zip(places.chunks_exact_mut(4)).enumerate() {
        if copies(at / PICKS) {
            continue;
        }
        let place = next[e as usize];
        next[e as usize] += 1;
        rows[place] = at / PICKS;
        to.copy_from_slice(&((place * ROW_BYTES) as i32).to_le_bytes());
    }
    if let Some(model) = model {
        let size = PICKS * 4;
        for row in (model + 1..fill.len()).filter(|&row| fill[row]) {
            places.copy_within(model * size..(model + 1) * size, row * size);
        }
    }
    let mut put = |at: usize, value: usize| blocks[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for i in 0..launches * LAUNCH_BLOCKS {
        let b = i % PASS_BLOCKS;
        let at = i / LAUNCH_BLOCKS * LAUNCH_TABLES + i % LAUNCH_BLOCKS / PASS_BLOCKS * PASS_TABLES;
        // The blocks after the last repeat the first ones, and a block's free places its first row.
        let e = expert[i % live];
        let rows = &rows[i % live * BLOCK_ROWS..][..BLOCK_ROWS];
        put(at + b * 4, e * CODES);
        put(at + 256 + b * 4, e * CODES / 16);
        (0..PARTS).for_each(|part| put(at + 512 + (b * PARTS + part) * 4, e * 64));
        for (place, &row) in rows.iter().enumerate() {
            let row = if row == usize::MAX { rows[0] } else { row };
            put(at + 512 + PASS_BLOCKS * PARTS * 4 + (b * BLOCK_ROWS + place) * 4, row * ROW_BYTES);
        }
    }
    Ok(launches)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picks(rows: usize, choose: impl Fn(usize, usize, usize) -> usize) -> Vec<i32> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut picks = Vec::new();
        for at in 0..rows * PICKS {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            picks.push(choose(at / PICKS, at % PICKS, (state >> 32) as usize) as i32);
        }
        picks
    }

    /// Reads the tables back: every pick finds its row in a block of its expert, alone in its place.
    fn check(picks: &[i32]) -> usize {
        let mut out = vec![1; 7];
        let launches = tables(picks, &vec![false; picks.len() / PICKS], &mut out).unwrap();
        assert!(launches <= MAX_LAUNCHES);
        assert_eq!(out.len(), launches * LAUNCH_TABLES + TOKENS * PICKS * 4);
        let get = |at: usize| i32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize;
        let mut taken = vec![false; launches * LAUNCH_BLOCKS * BLOCK_ROWS];
        for (at, &e) in picks.iter().enumerate() {
            let offset = get(launches * LAUNCH_TABLES + at * 4);
            assert_eq!(offset % 1536, 0);
            let place = offset / 1536;
            assert!(!std::mem::replace(&mut taken[place], true));
            let (launch, pass, b, inside) = (place / 2048, place / 512 % 4, place / 32 % 16, place % 32);
            let base = launch * LAUNCH_TABLES + pass * PASS_TABLES;
            assert_eq!(get(base + b * 4), e as usize * 1_572_864);
            assert_eq!(get(base + 256 + b * 4), e as usize * 98_304);
            (0..32).for_each(|part| assert_eq!(get(base + 512 + (b * 32 + part) * 4), e as usize * 64));
            assert_eq!(get(base + 2560 + (b * 32 + inside) * 4), at / PICKS * 1536);
        }
        // Free places too read what is there.
        for place in 0..taken.len() {
            let base = place / 2048 * LAUNCH_TABLES + place / 512 % 4 * PASS_TABLES;
            assert!(get(base + 2560 + place % 512 * 4) < picks.len() / PICKS * 1536);
            assert!(get(base + place / 32 % 16 * 4) < 512 * 1_572_864);
        }
        launches
    }

    #[test]
    fn mistral5_prompt_blocks_hold_every_pick() {
        for rows in [256, 512, 768, TOKENS] {
            check(&picks(rows, |_, pick, random| pick * 51 + random % 51));
            check(&picks(rows, |_, pick, _| pick * 3));
            check(&picks(rows, |_, pick, random| pick * 51 + (random % 51) * (random / 64 % 51) / 51));
        }
    }

    #[test]
    fn mistral5_prompt_blocks_at_most() {
        // 511 experts once more than whole blocks, one the rest.
        let all: Vec<i32> = (0..511).flat_map(|e| std::iter::repeat_n(e, 33)).collect();
        let rest = TOKENS * PICKS - all.len();
        let all: Vec<i32> = all.into_iter().chain(std::iter::repeat_n(511, rest)).collect();
        assert_eq!(check(&all), 18);
    }

    /// Rows of filling cost one row's experts, and every one of them reads that row's results.
    #[test]
    fn mistral5_prompt_blocks_fill_once() {
        let real = picks(512, |_, pick, random| pick * 51 + random % 51);
        let fill: Vec<bool> = (0..512).map(|row| row % 256 < 100).collect();
        let mut all = real.clone();
        for row in (0..512).filter(|&row| fill[row]) {
            (0..PICKS).for_each(|pick| all[row * PICKS + pick] = pick as i32 * 7);
        }
        let mut out = Vec::new();
        let launches = tables(&all, &fill, &mut out).unwrap();
        let get = |at: usize| i32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize;
        let place = |row: usize, pick: usize| get(launches * LAUNCH_TABLES + (row * PICKS + pick) * 4) / ROW_BYTES;
        let mut taken = std::collections::HashSet::new();
        for row in 0..512 {
            for pick in 0..PICKS {
                let place = place(row, pick);
                let base = place / 2048 * LAUNCH_TABLES + place / 512 % 4 * PASS_TABLES;
                assert_eq!(get(base + place / 32 % 16 * 4), all[row * PICKS + pick] as usize * CODES);
                let from = get(base + 2560 + place % 512 * 4) / ROW_BYTES;
                assert_eq!(from, if fill[row] { 0 } else { row });
                assert_eq!(taken.insert(place), !fill[row] || row == 0);
            }
        }
    }

    #[test]
    fn mistral5_prompt_blocks_refuse() {
        let mut out = Vec::new();
        assert!(tables(&[], &[], &mut out).is_err());
        assert!(tables(&[0; 11], &[false], &mut out).is_err());
        assert!(tables(&[0; 20], &[false], &mut out).is_err());
        assert!(tables(&[512; 10], &[false], &mut out).is_err());
        assert!(tables(&[-1; 10], &[false], &mut out).is_err());
    }

    #[test]
    #[ignore = "prints a time"]
    fn mistral5_prompt_blocks_time() {
        let picks = picks(TOKENS, |_, pick, random| pick * 51 + random % 51);
        let mut out = Vec::new();
        let mut us: Vec<f64> = (0..200)
            .map(|_| {
                let started = std::time::Instant::now();
                tables(&picks, &[false; TOKENS], &mut out).unwrap();
                started.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        us.sort_by(f64::total_cmp);
        println!("{} launches, {:.0} us", tables(&picks, &[false; TOKENS], &mut out).unwrap(), us[100]);
    }
}
