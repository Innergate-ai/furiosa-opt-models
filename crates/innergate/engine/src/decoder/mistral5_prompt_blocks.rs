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
pub const PASS_TABLES: usize = WHOLE.pass_tables();
pub const LAUNCH_TABLES: usize = PASSES * PASS_TABLES;

/// How a kernel cuts its experts: the blocks of a pass, an expert's slices, and its bytes of codes in a matrix.
#[derive(Clone, Copy)]
pub struct Cut {
    pub pass_blocks: usize,
    pub parts: usize,
    pub codes: usize,
}

/// `mistral5_experts_prompt`'s.
pub const WHOLE: Cut = Cut { pass_blocks: PASS_BLOCKS, parts: PARTS, codes: CODES };
/// `mistral5_experts_half_prompt`'s: half of every expert, twice the blocks.
pub const HALVES: Cut = Cut { pass_blocks: 2 * PASS_BLOCKS, parts: PARTS / 2, codes: CODES / 2 };
/// The launches of two chips' chunks at most: together, or at different layers, each its own.
pub const MAX_SHARED: usize = 18;
const _: () = assert!(2 * (TOKENS * PICKS + EXPERTS * (BLOCK_ROWS - 1)).div_ceil(PASSES * HALVES.pass_blocks * BLOCK_ROWS) <= MAX_SHARED);
const _: () = assert!(2 * TOKENS * PICKS + EXPERTS * (BLOCK_ROWS - 1) <= MAX_SHARED * PASSES * HALVES.pass_blocks * BLOCK_ROWS);

impl Cut {
    pub const fn pass_tables(self) -> usize {
        256 + 256 + self.pass_blocks * self.parts * 4 + self.pass_blocks * BLOCK_ROWS * 4
    }
}

/// Which expert every block has and which rows (`usize::MAX`: none), and the place of every pick's row.
struct Sorted {
    expert: Vec<usize>,
    rows: Vec<usize>,
    /// Chip by chip, a pick each.
    places: Vec<Vec<usize>>,
}

/// The picks and the filling of every chip that reads; a chip's rows count from `TOKENS` times its number.
fn sort(chips: &[(&[i32], &[bool])]) -> Result<Sorted, String> {
    let mut count = [0usize; EXPERTS];
    let model = |fill: &[bool]| fill.iter().position(|&fill| fill);
    for (picks, fill) in chips {
        if picks.len() % PICKS != 0 || picks.len() > TOKENS * PICKS || fill.len() * PICKS != picks.len() {
            return Err(format!("{} picks of {} rows", picks.len(), fill.len()));
        }
        let first = model(fill);
        for (_, picks) in picks.chunks_exact(PICKS).enumerate().filter(|&(row, _)| !fill[row] || first == Some(row)) {
            for &e in picks {
                *usize::try_from(e).ok().and_then(|e| count.get_mut(e)).ok_or_else(|| format!("the router chose expert {e}"))? += 1;
            }
        }
    }
    if count.iter().all(|&count| count == 0) {
        return Err("no picks".into());
    }
    // The next free place of every expert.
    let mut next = [0usize; EXPERTS];
    let mut expert = Vec::with_capacity(MAX_LAUNCHES * LAUNCH_BLOCKS);
    for (e, &count) in count.iter().enumerate() {
        next[e] = expert.len() * BLOCK_ROWS;
        expert.extend(std::iter::repeat_n(e, count.div_ceil(BLOCK_ROWS)));
    }
    let mut rows = vec![usize::MAX; expert.len() * BLOCK_ROWS];
    let mut all = Vec::with_capacity(chips.len());
    for (chip, (picks, fill)) in chips.iter().enumerate() {
        let first = model(fill);
        let mut places = Vec::with_capacity(picks.len());
        for (row, picks) in picks.chunks_exact(PICKS).enumerate() {
            match first {
                Some(first) if fill[row] && row != first => places.extend_from_within(first * PICKS..(first + 1) * PICKS),
                _ => places.extend(picks.iter().map(|&e| {
                    let place = next[e as usize];
                    next[e as usize] += 1;
                    rows[place] = chip * TOKENS + row;
                    place
                })),
            }
        }
        all.push(places);
    }
    Ok(Sorted { expert, rows, places: all })
}

/// Writes the launches' tables, their rows numbered by `own`, and returns how many there are.
fn write(sorted: &Sorted, cut: Cut, own: impl Fn(usize) -> usize, places: &[&[usize]], out: &mut Vec<u8>) -> usize {
    let (live, launch_blocks) = (sorted.expert.len(), PASSES * cut.pass_blocks);
    let launches = live.div_ceil(launch_blocks);
    out.clear();
    out.resize(launches * PASSES * cut.pass_tables() + places.len() * TOKENS * PICKS * 4, 0);
    let (blocks, after) = out.split_at_mut(launches * PASSES * cut.pass_tables());
    for (places, out) in places.iter().zip(after.chunks_exact_mut(TOKENS * PICKS * 4)) {
        let bytes = places.iter().zip(out.chunks_exact_mut(4));
        bytes.for_each(|(&place, to)| to.copy_from_slice(&((place * ROW_BYTES) as i32).to_le_bytes()));
    }
    let mut put = |at: usize, value: usize| blocks[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for i in 0..launches * launch_blocks {
        let b = i % cut.pass_blocks;
        let at = i / cut.pass_blocks * cut.pass_tables();
        // The blocks after the last repeat the first ones, and a block's free places its first row.
        let e = sorted.expert[i % live];
        let rows = &sorted.rows[i % live * BLOCK_ROWS..][..BLOCK_ROWS];
        put(at + b * 4, e * cut.codes);
        put(at + 256 + b * 4, e * cut.codes / 16);
        (0..cut.parts).for_each(|part| put(at + 512 + (b * cut.parts + part) * 4, e * 64));
        for (place, &row) in rows.iter().enumerate() {
            let row = own(if row == usize::MAX { rows[0] } else { row });
            put(at + 512 + cut.pass_blocks * cut.parts * 4 + (b * BLOCK_ROWS + place) * 4, row * ROW_BYTES);
        }
    }
    launches
}

/// For `mistral5_experts_half_prompt` and `mistral5_meet_prompt`: the tables of two chips that read a chunk each, of any
/// lengths, one of them perhaps none, as `chip` needs them. It finds its own rows first, the other's from row `TOKENS` on; behind the
/// launches' tables lie the byte offsets of its own picks' rows, then of the other's, always for `TOKENS` rows each.
pub fn shared_tables(picks: [&[i32]; 2], fill: [&[bool]; 2], chip: usize, out: &mut Vec<u8>) -> Result<usize, String> {
    let sorted = sort(&[(picks[0], fill[0]), (picks[1], fill[1])])?;
    let places: [&[usize]; 2] = [&sorted.places[chip], &sorted.places[1 - chip]];
    Ok(write(&sorted, HALVES, |row| row ^ (chip * TOKENS), &places, out))
}

/// [`shared_tables`] of two chips that are at different layers: the launches of chip 0's rows, whose number it returns too,
/// then those of chip 1's.
pub fn apart_tables(picks: [&[i32]; 2], fill: [&[bool]; 2], chip: usize, out: &mut Vec<u8>) -> Result<[usize; 2], String> {
    let (mut tables, mut places) = (Vec::new(), [Vec::new(), Vec::new()]);
    let mut launches = [0; 2];
    for of in (0..2).filter(|&of| !fill[of].is_empty()) {
        // The other chip's part of the sort stays empty, its rows keep their numbers.
        let (none, own) = ((&[][..], &[][..]), (picks[of], fill[of]));
        let sorted = sort(&if of == 0 { [own, none] } else { [none, own] })?;
        let mut part = Vec::new();
        launches[of] = write(&sorted, HALVES, |row| row ^ (chip * TOKENS), &[], &mut part);
        tables.extend(part);
        // Behind the results of the launches before.
        let before = if of == 1 { launches[0] * PASSES * HALVES.pass_blocks * BLOCK_ROWS } else { 0 };
        places[of] = sorted.places[of].iter().map(|place| before + place).collect();
    }
    out.clear();
    out.append(&mut tables);
    for places in [&places[chip], &places[1 - chip]] {
        let at = out.len();
        out.resize(at + TOKENS * PICKS * 4, 0);
        let bytes = places.iter().zip(out[at..].chunks_exact_mut(4));
        bytes.for_each(|(&place, to)| to.copy_from_slice(&((place * ROW_BYTES) as i32).to_le_bytes()));
    }
    Ok(launches)
}

/// `picks` holds `PICKS` experts a row. Writes the tables of every launch, then the byte offsets of the picks' rows among
/// the launches' results, always for `TOKENS` rows; returns the launches. The rows `fill` marks all hold the same values
/// (`mistral5_engine::Reading`): only the first of them goes to its experts, and the others take its results.
pub fn tables(picks: &[i32], fill: &[bool], out: &mut Vec<u8>) -> Result<usize, String> {
    let sorted = sort(&[(picks, fill)])?;
    Ok(write(&sorted, WHOLE, |row| row, &[&sorted.places[0]], out))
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

    /// Every pick of either chip lands in a block of its expert, alone, with its row as that chip counts it, and either
    /// chip finds it there.
    #[test]
    fn mistral5_shared_blocks_hold_every_pick() {
        for (rows, base) in [([2048, 2048], 51), ([512, 2048], 51), ([0, 768], 51), ([256, 0], 51), ([2048, 2048], 3)] {
            let one = picks(rows[0], |_, pick, random| pick * base + random % base);
            let two = picks(rows[1], |_, pick, random| pick * base + random / 7 % base);
            // Filling, whose rows all choose what the first of them does.
            let fill: [Vec<bool>; 2] = std::array::from_fn(|chip| (0..rows[chip]).map(|row| chip == 1 && row % 256 < 57).collect());
            let mut both = [one, two];
            for row in (0..rows[1]).filter(|row| row % 256 < 57) {
                both[1].copy_within(0..PICKS, row * PICKS);
            }
            let (mut a, mut b) = (vec![3; 5], Vec::new());
            for apart in [false, true] {
            let make = |chip: usize, out: &mut Vec<u8>| {
                let (picks, fill) = ([&both[0][..], &both[1][..]], [&fill[0][..], &fill[1][..]]);
                if apart { apart_tables(picks, fill, chip, out).unwrap() } else { [shared_tables(picks, fill, chip, out).unwrap(), 0] }
            };
            let [first, second] = make(0, &mut a);
            assert_eq!([first, second], make(1, &mut b));
            let launches = first + second;
            assert!(launches <= MAX_SHARED);
            let launch_tables = PASSES * HALVES.pass_tables();
            assert_eq!(HALVES.pass_tables(), 512 + 2048 + 4096);
            let mut found = [std::collections::HashMap::new(), std::collections::HashMap::new()];
            for (chip, out) in [&a, &b].into_iter().enumerate() {
                assert_eq!(out.len(), launches * launch_tables + 2 * TOKENS * PICKS * 4);
                let get = |at: usize| i32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize;
                for whose in 0..2 {
                    let of = chip ^ whose;
                    let mut taken = std::collections::HashSet::new();
                    for (at, &e) in both[of].iter().enumerate() {
                        let place = get(launches * launch_tables + (whose * TOKENS * PICKS + at) * 4) / ROW_BYTES;
                        // [pass, block, row], 32 blocks of 32 rows a pass
                        let base = place / 1024 * HALVES.pass_tables();
                        let b = place / 32 % 32;
                        assert_eq!(get(base + b * 4), e as usize * (2048 * 768 / 2));
                        assert_eq!(get(base + 256 + b * 4), e as usize * (2048 * 768 / 32));
                        (0..16).for_each(|part| assert_eq!(get(base + 512 + (b * 16 + part) * 4), e as usize * 64));
                        let row = if fill[of][at / PICKS] { 0 } else { at / PICKS };
                        assert_eq!(get(base + 2560 + (b * 32 + place % 32) * 4), (whose * TOKENS + row) * ROW_BYTES);
                        assert_eq!(taken.insert(place), !fill[of][at / PICKS] || at < PICKS);
                        assert_eq!(*found[chip].entry((of, at)).or_insert(place), place);
                        // At different layers either chip's rows have launches of their own.
                        assert!(!apart || (place / 4096 >= first) == (of == 1));
                    }
                }
            }
            // A row's place is the same on both chips: the halves of its sum meet.
            assert_eq!(found[0], found[1]);
            }
        }
        assert!(shared_tables([&[], &[]], [&[], &[]], 0, &mut Vec::new()).is_err());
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
