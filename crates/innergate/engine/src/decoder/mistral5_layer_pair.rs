//! NemoChonk (Mistral 5)'s MoE block for 32 users on two chips (innergate, 2026-12-31). Each chip has 16 of the users and
//! everything but the experts whole, as `mistral5_layer`; of every expert it has half (`mistral5_experts_half`). The rows of
//! all 32 users go through both halves, and the chips meet twice (`mistral5_meet`): for the experts' rows and for their sums.

use super::mistral5_blocks::{self, BLOCK_ROWS, Blocks, EXPERTS, PICKS, ROWS};
use super::mistral5_experts_half::{self as half, halves32x1, halves32x2, halves32x4};
use super::mistral5_gdp_block::{Times, alloc, timed, upload};
use super::mistral5_join::{self as join, join_total16};
use super::mistral5_layer::{CHOICE, HIDDEN, LATENT, MID, Moe, Room, bytes, case_bank, compare, floats, halves, ints, other, read};
use super::mistral5_meet::{self as exchange, gather32, meet32};
use super::mistral5_pair::{self as pairs, Both, Pair};
use super::mistral5_shared::{self as shared, shared16};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;
use std::time::Instant;

/// The users of both chips.
const ALL: usize = 2 * ROWS;
/// The slices an expert's half is cut into.
const PARTS: usize = 16;
const PASS_BLOCKS: usize = 32;
const PASSES: usize = 4;
const LAUNCH_BLOCKS: usize = PASSES * PASS_BLOCKS;
const LAUNCHES: usize = 3;
const PLACES: usize = PASSES * BLOCK_ROWS;
type AllBlocks = Blocks<ALL, { LAUNCHES * LAUNCH_BLOCKS }, LAUNCH_BLOCKS>;

/// A pass's tables: the offsets of its codes, scales, gains (a slice each) and rows; then a launch's: four passes and the
/// weights of the places.
const SCALES: usize = 256;
const GAINS: usize = 512;
const TAKEN: usize = GAINS + PASS_BLOCKS * PARTS * 4;
const PASS_TABLES: usize = TAKEN + PASS_BLOCKS * BLOCK_ROWS * 4;
const LAUNCH_TABLES: usize = PASSES * PASS_TABLES + PASS_BLOCKS * ALL * PLACES * 2;
const PARTIAL: usize = PASS_BLOCKS * ALL * LATENT * 4;

/// The tables of every launch for the chip `side`, which counts its own users first.
fn tables(blocks: &AllBlocks, shares: &[f32], side: usize) -> Vec<u8> {
    let mut out = vec![0; blocks.launches * LAUNCH_TABLES];
    let codes = MID / 2 * LATENT / 2;
    let own = |row: usize| row ^ (side * ROWS);
    let mut put = |at: usize, value: usize| out[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for i in 0..blocks.launches * LAUNCH_BLOCKS {
        let (l, p, b) = (i / LAUNCH_BLOCKS, i % LAUNCH_BLOCKS / PASS_BLOCKS, i % PASS_BLOCKS);
        let at = l * LAUNCH_TABLES + p * PASS_TABLES;
        let e = usize::from(blocks.expert[i]);
        put(at + b * 4, e * codes);
        put(at + SCALES + b * 4, e * codes / 16);
        (0..PARTS).for_each(|part| put(at + GAINS + (b * PARTS + part) * 4, e * 64));
        for (place, &row) in blocks.row[i].iter().enumerate() {
            put(at + TAKEN + (b * BLOCK_ROWS + place) * 4, own(usize::from(row)) * LATENT * 2);
        }
    }
    for (row, places) in blocks.place.iter().enumerate() {
        for (pick, &place) in places.iter().enumerate() {
            let (i, inside) = (usize::from(place) / BLOCK_ROWS, usize::from(place) % BLOCK_ROWS);
            let inside = i % LAUNCH_BLOCKS / PASS_BLOCKS * BLOCK_ROWS + inside;
            let at = i / LAUNCH_BLOCKS * LAUNCH_TABLES
                + PASSES * PASS_TABLES
                + ((i % PASS_BLOCKS * ALL + own(row)) * PLACES + inside) * 2;
            out[at..at + 2].copy_from_slice(&bf16::from_f32(shares[row * PICKS + pick]).to_bits().to_le_bytes());
        }
    }
    out
}

/// What goes between the chips; every block uses the same.
pub(super) struct PairRoom {
    latent: Both,
    all: Both,
    /// Every launch's sums; a launch that is not needed counts as `zeros`.
    parts: Vec<Both>,
    zeros: Both,
    total: Both,
    at_places: [HbmBuffer; 2],
}

impl PairRoom {
    /// The chips' `rooms` keep the router's latent rows in memory of both from here on.
    pub(super) async fn new(pair: &mut Pair<'_>, rooms: [&mut Room; 2]) -> io::Result<Self> {
        let latent = Both::new(pair, ROWS * LATENT * 2)?;
        for (room, side) in rooms.into_iter().zip(&latent.sides) {
            room.latent = side.alias(..).map_err(other)?;
        }
        let places = || (0..PASS_BLOCKS * PARTS).flat_map(|at| ((at / PARTS * ALL * PLACES * 2) as i32).to_le_bytes()).collect();
        let [one, two] = &mut pair.chips;
        let at_places = [upload(one, places()).await?, upload(two, places()).await?];
        let zeros = Both::new(pair, PARTIAL)?;
        for (chip, zeros) in pair.chips.iter_mut().zip(&zeros.sides) {
            let empty = vec![0u8; PARTIAL];
            let mut to = zeros.alias(..).map_err(other)?;
            chip.pdma.to_hbm(vec![(&empty[..], to.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
        }
        Ok(Self {
            latent,
            all: Both::new(pair, ALL * LATENT * 2)?,
            parts: (0..LAUNCHES).map(|_| Both::new(pair, PARTIAL)).collect::<io::Result<_>>()?,
            zeros,
            total: Both::new(pair, ROWS * LATENT * 4)?,
            at_places,
        })
    }
}

/// Both chips' rows `r` to every user's choice, as [`Moe::route`], and the experts' rows to both chips.
pub(super) async fn route(
    pair: &mut Pair<'_>,
    moes: [&Moe; 2],
    rooms: [&Room; 2],
    between: &PairRoom,
    r: [&HbmBuffer; 2],
    times: &mut Times,
) -> io::Result<()> {
    for side in 0..2 {
        moes[side].route(&mut pair.chips[side], rooms[side], r[side], times).await?;
    }
    let own: exchange::OwnRows = pairs::tensor(&between.latent.joint)?;
    let mut all: exchange::AllRows = pairs::tensor(&between.all.joint)?;
    timed!(times, "latents to both", gather32, (&mut *pair.joint, &own, &mut all));
    Ok(())
}

/// Both chips' rows `f` to the block's results, after [`route`]; how many blocks the experts took.
pub(super) async fn run(
    pair: &mut Pair<'_>,
    moes: [&Moe; 2],
    rooms: [&Room; 2],
    between: &PairRoom,
    f: [&HbmBuffer; 2],
    out: [&HbmBuffer; 2],
    times: &mut Times,
) -> io::Result<usize> {
    let started = Instant::now();
    let [one, two] = &mut pair.chips;
    let (first, second) = tokio::try_join!(read(one, &rooms[0].choice), read(two, &rooms[1].choice))?;
    // One value in 8 a pick.
    let mut chosen = [[0i32; PICKS]; ALL];
    let mut shares = Vec::with_capacity(ALL * PICKS);
    for (chosen, fetched) in chosen.chunks_exact_mut(ROWS).zip([first, second]) {
        let picks = ints(&fetched[..CHOICE]);
        for (row, picks) in chosen.iter_mut().zip(picks.chunks_exact(PICKS * 8)) {
            row.iter_mut().zip(picks.iter().step_by(8)).for_each(|(pick, &e)| *pick = e);
        }
        shares.extend(floats(&fetched[CHOICE..]).into_iter().step_by(8));
    }
    if let Some(e) = chosen.iter().flatten().find(|&&e| !(0..EXPERTS as i32).contains(&e)) {
        return Err(io::Error::other(format!("the router chose expert {e}")));
    }
    let mut blocks = AllBlocks::empty();
    mistral5_blocks::sort(&chosen, ALL, &mut blocks);
    let own = [tables(&blocks, &shares, 0), tables(&blocks, &shares, 1)];
    let [first, second] = own;
    let uploaded = tokio::try_join!(upload(one, first), upload(two, second))?;
    let uploaded = [uploaded.0, uploaded.1];
    times.push(("host's choice of blocks", started.elapsed().as_secs_f64() * 1e6));

    for side in 0..2 {
        let (moe, device, uploaded) = (moes[side], &mut pair.chips[side], &uploaded[side]);
        let (w1, w2): (half::W1Codes, half::W2Codes) = (tensor(&moe.codes[0])?, tensor(&moe.codes[1])?);
        let (s1, s2): (half::W1Scales, half::W2Scales) = (tensor(&moe.scales[0])?, tensor(&moe.scales[1])?);
        let gains: half::Gains = tensor(&moe.gains)?;
        let at_places: half::GainOffsets = tensor(&between.at_places[side])?;
        let latent: half::Latent = tensor(&between.all.sides[side])?;
        for l in 0..blocks.launches {
            let part_of = |at: usize, size: usize| uploaded.alias(l * LAUNCH_TABLES + at..l * LAUNCH_TABLES + at + size).map_err(other);
            let mut passes = Vec::new();
            for at in (0..PASSES).map(|p| p * PASS_TABLES) {
                let codes: half::Offsets = tensor(&part_of(at, PASS_BLOCKS * 4)?)?;
                let scales: half::Offsets = tensor(&part_of(at + SCALES, PASS_BLOCKS * 4)?)?;
                let of_gains: half::GainOffsets = tensor(&part_of(at + GAINS, PASS_BLOCKS * PARTS * 4)?)?;
                let rows: half::RowOffsets = tensor(&part_of(at + TAKEN, PASS_BLOCKS * BLOCK_ROWS * 4)?)?;
                passes.push((codes, scales, of_gains, rows));
            }
            let taken: half::PlaceWeights = tensor(&part_of(PASSES * PASS_TABLES, PASS_BLOCKS * ALL * PLACES * 2)?)?;
            let pass = |p: usize| {
                let (codes, scales, gains, rows) = &passes[p];
                (codes, scales, codes, scales, gains, rows)
            };
            let mut sums: half::Partial = tensor(&between.parts[l].sides[side])?;
            let device = &mut *device;
            // The last launch may hold few blocks.
            match blocks.live - l * LAUNCH_BLOCKS {
                0..=32 => {
                    let args = (device, &w1, &s1, &w2, &s2, &gains, &latent, pass(0), &taken, &at_places, &mut sums);
                    timed!(times, "experts, 1 pass", halves32x1, args);
                }
                33..=64 => {
                    let args = (device, &w1, &s1, &w2, &s2, &gains, &latent, pass(0), pass(1), &taken, &at_places, &mut sums);
                    timed!(times, "experts, 2 passes", halves32x2, args);
                }
                _ => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &gains, &latent, pass(0), pass(1), pass(2), pass(3), &taken, &at_places,
                        &mut sums,
                    );
                    timed!(times, "experts, 4 passes", halves32x4, args);
                }
            }
        }
        let (w1, w2): (shared::W1, shared::W2) = (tensor(&moe.shared[0])?, tensor(&moe.shared[1])?);
        let f: shared::RowsIn = tensor(f[side])?;
        let (mut scratch, mut sums): (shared::Scratch, shared::RowsOut) =
            (tensor(&rooms[side].scratch)?, tensor(&rooms[side].shared_out)?);
        timed!(times, "shared expert", shared16, (&mut *device, &w1, &w2, &f, &mut scratch, &mut sums));
    }

    let part = |l: usize| -> io::Result<exchange::Partials> {
        pairs::tensor(if l < blocks.launches { &between.parts[l].joint } else { &between.zeros.joint })
    };
    let (first, second, third) = (part(0)?, part(1)?, part(2)?);
    let mut total: exchange::Totals = pairs::tensor(&between.total.joint)?;
    timed!(times, "sums of both", meet32, (&mut *pair.joint, &first, &second, &third, &mut total));
    for side in 0..2 {
        let (moe, device) = (moes[side], &mut pair.chips[side]);
        let z: join::Total = tensor(&between.total.sides[side])?;
        let shared: join::Shared = tensor(&rooms[side].shared_out)?;
        let (norm, up): (join::Norm, join::UpWeights) = (tensor(&moe.norm)?, tensor(&moe.up)?);
        let mut u: join::Out = tensor(out[side])?;
        timed!(times, "end of the experts", join_total16, (&mut *device, &z, &norm, &up, &shared, &mut u));
    }
    Ok(blocks.live)
}

/// The case of `mistral5_layer` with its 16 users on the one chip and the same in another order on the other: the block's
/// results against the original model's, a third run's spans, and the whole's time when the launches follow each other.
/// Needs `FURIOSA_PAIR` and a device of both chips.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    /// The other chip's user `u` is the case's `u + TURN`.
    const TURN: usize = 5;
    let mut pair = Pair::open(device)?;
    let turned = |rows: &[u8], side: usize| {
        let row = rows.len() / ROWS;
        [&rows[side * TURN * row..], &rows[..side * TURN * row]].concat()
    };
    let (r, f) = (bytes("r.bf16")?, bytes("f.bf16")?);
    let (mut moes, mut rooms, mut rows) = (Vec::new(), Vec::new(), Vec::new());
    for (side, chip) in pair.chips.iter_mut().enumerate() {
        moes.push(Moe::load(chip, &bytes, case_bank(side * PARTS..(side + 1) * PARTS)?).await?);
        rooms.push(Room::new(chip).await?);
        let rows_in = [upload(chip, turned(&r, side)).await?, upload(chip, turned(&f, side)).await?];
        rows.push((rows_in, alloc(chip, ROWS * HIDDEN * 2)?));
    }
    let [one, two] = &mut rooms[..] else { unreachable!() };
    let between = PairRoom::new(&mut pair, [one, two]).await?;
    let (moes, rooms) = ([&moes[0], &moes[1]], [&rooms[0], &rooms[1]]);
    let (r, f, out) = ([&rows[0].0[0], &rows[1].0[0]], [&rows[0].0[1], &rows[1].0[1]], [&rows[0].1, &rows[1].1]);

    let mut report = Vec::new();
    let want = floats(&bytes("want_u")?);
    let turned_want = [want[TURN * HIDDEN..].to_vec(), want[..TURN * HIDDEN].to_vec()].concat();
    let mut whole = Vec::new();
    for run_at in 0..13 {
        let mut times = if run_at < 3 { Times::new() } else { Times::queued() };
        let started = Instant::now();
        route(&mut pair, moes, rooms, &between, r, &mut times).await?;
        let blocks = run(&mut pair, moes, rooms, &between, f, out, &mut times).await?;
        times.finish().await?;
        whole.push(started.elapsed().as_secs_f64() * 1e6);
        if run_at == 2 || run_at == 12 {
            for side in 0..2 {
                let got: Vec<f32> = halves(&read(&mut pair.chips[side], out[side]).await?).into_iter().map(|v| v.to_f32()).collect();
                let name = format!("pair, run {run_at}, chip {side}, result");
                compare(&mut report, &name, &got, if side == 0 { &want } else { &turned_want }, HIDDEN);
            }
        }
        if run_at == 2 {
            report.push(("pair, expert blocks".into(), blocks as f64));
            report.extend(times.spans.into_iter().map(|(what, us)| (format!("pair us, {what}"), us)));
        }
    }
    let mut queued = whole.split_off(3);
    queued.sort_by(f64::total_cmp);
    report.push(("pair us, the block queued, median of 10".into(), queued[5]));
    Ok(report)
}
