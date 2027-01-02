//! NemoChonk (Mistral 5)'s MoE block for 32 users on two chips (innergate, 2026-12-31). Each chip has 16 of the users and
//! everything but the experts whole, as `mistral5_layer`; of every expert it has half (`mistral5_experts_half`). The rows of
//! all 32 users go through both halves, and the chips meet twice (`mistral5_meet`): for the experts' rows and for their sums.

use super::mistral5_blocks::{self, BLOCK_ROWS, Blocks, EXPERTS, PICKS, ROWS};
use super::mistral5_experts_half::{self as half, halves32x1, halves32x2, halves32x4};
use super::mistral5_gdp_block::{Times, alloc, timed, upload};
use super::mistral5_join::{self as join, join_total16};
use super::mistral5_experts_half_prompt::{self as many, halves_prompt32x4};
use super::mistral5_layer::{
    CHOICE, HIDDEN, LATENT, MID, Moe, PromptRoom, Room, SUMMED, bytes, case_bank, compare, floats, halves, ints, other, part, read,
};
use super::mistral5_meet_prompt::{self as prompts, meet512, theirs512, theirs2048};
use super::mistral5_prompt_blocks::{self as sorted, HALVES, MAX_SHARED, ROW_BYTES, TOKENS};
use super::mistral5_meet::{self as exchange, gather32, meet32};
use super::mistral5_pair::{self as pairs, Both, Pair, Seat};
use super::mistral5_front as front;
use super::mistral5_route as route;
use super::mistral5_shared::{self as shared, shared16};
use super::mistral5_turn::turn16;
use super::mistral5_wide::{RowsHidden, RowsWide, Written};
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

/// How many passes each launch runs for `live` blocks: four, and for the rest no more than it needs. Three are a launch of two
/// and one of one: each pass loads 32 blocks whether they are needed or not.
fn passes(live: usize) -> Vec<usize> {
    let rest = live % LAUNCH_BLOCKS;
    let last: &[usize] = match rest.div_ceil(PASS_BLOCKS) {
        0 if live > 0 => &[],
        0 | 1 => &[1],
        2 => &[2],
        // Only if there is a place for its sums.
        3 if live / LAUNCH_BLOCKS + 2 <= LAUNCHES => &[2, 1],
        _ => &[4],
    };
    [vec![PASSES; live / LAUNCH_BLOCKS], last.to_vec()].concat()
}

/// The launch, its pass and the place in it of every block that [`passes`] has room for, in order.
fn seats(passes: &[usize]) -> Vec<(usize, usize, usize)> {
    let all = passes.iter().enumerate().flat_map(|(l, &count)| (0..count).map(move |p| (l, p)));
    all.flat_map(|(l, p)| (0..PASS_BLOCKS).map(move |b| (l, p, b))).collect()
}

/// The tables of every launch for the chip `side`, which counts its own users first.
fn tables(blocks: &AllBlocks, shares: &[f32], side: usize) -> Vec<u8> {
    let passes = passes(blocks.live);
    let seats = seats(&passes);
    let mut out = vec![0; passes.len() * LAUNCH_TABLES];
    let codes = MID / 2 * LATENT / 2;
    let own = |row: usize| row ^ (side * ROWS);
    let mut put = |at: usize, value: usize| out[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for (i, &(l, p, b)) in seats.iter().enumerate() {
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
            let (l, p, b) = seats[i];
            let inside = p * BLOCK_ROWS + inside;
            let at = l * LAUNCH_TABLES + PASSES * PASS_TABLES + ((b * ALL + own(row)) * PLACES + inside) * 2;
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
    pub(super) async fn new(pair: &mut Pair, rooms: [&mut Room; 2]) -> io::Result<Self> {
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

/// The experts' rows of either chip's [`Moe::route`] to both chips.
pub(super) async fn gather(seat: &mut Seat, between: &PairRoom, times: &mut Times) -> io::Result<()> {
    let launch = async |joint: &mut Device| {
        let own: exchange::OwnRows = pairs::tensor(&between.latent.joint)?;
        let mut all: exchange::AllRows = pairs::tensor(&between.all.joint)?;
        timed!(times, "latents to both", gather32, (&mut *joint, &own, &mut all));
        Ok(())
    };
    seat.together(launch).await
}

/// This chip's rows `f` through the experts, after [`gather`], up to the sums of both chips; how many blocks the experts took for both chips.
/// Only its `live` rows have any: the others' sums are 0.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run(
    seat: &mut Seat,
    moe: &Moe,
    room: &Room,
    between: &PairRoom,
    f: &HbmBuffer,
    live: &[bool; ROWS],
    times: &mut Times,
) -> io::Result<usize> {
    let started = Instant::now();
    let side = seat.side;
    let fetched = read(&mut seat.chip, &room.choice).await?;
    // One value in 8 a pick.
    let mut picks: Vec<i32> = ints(&fetched[..CHOICE]).into_iter().step_by(8).collect();
    let mut weights: Vec<f32> = floats(&fetched[CHOICE..]).into_iter().step_by(8).collect();
    if let Some(e) = picks.iter().find(|&&e| !(0..EXPERTS as i32).contains(&e)) {
        return Err(io::Error::other(format!("the router chose expert {e}")));
    }
    for row in (0..ROWS).filter(|&row| !live[row]) {
        picks[row * PICKS..][..PICKS].copy_from_slice(&mistral5_blocks::NOBODY);
        weights[row * PICKS..][..PICKS].fill(0.0);
    }
    let (picks2, weights2, _) = seat.trade(picks.clone(), weights.clone(), Vec::new())?;
    // The first chip's users first, on both chips: a row's place must be the same.
    let (picks, shares) = match side {
        0 => ([picks, picks2].concat(), [weights, weights2].concat()),
        _ => ([picks2, picks].concat(), [weights2, weights].concat()),
    };
    let mut chosen = [[0i32; PICKS]; ALL];
    chosen.as_flattened_mut().copy_from_slice(&picks);
    let mut blocks = AllBlocks::empty();
    mistral5_blocks::sort(&chosen, ALL, &mut blocks);
    let uploaded = upload(&mut seat.chip, tables(&blocks, &shares, side)).await?;
    times.push(("host's choice of blocks", started.elapsed().as_secs_f64() * 1e6));

    let device = &mut seat.chip;
    let (w1, w2): (half::W1Codes, half::W2Codes) = (tensor(&moe.codes[0])?, tensor(&moe.codes[1])?);
    let (s1, s2): (half::W1Scales, half::W2Scales) = (tensor(&moe.scales[0])?, tensor(&moe.scales[1])?);
    let gains: half::Gains = tensor(&moe.gains)?;
    let at_places: half::GainOffsets = tensor(&between.at_places[side])?;
    let latent: half::Latent = tensor(&between.all.sides[side])?;
    let counts = passes(blocks.live);
    for (l, &count) in counts.iter().enumerate() {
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
        match count {
            1 => {
                let args = (device, &w1, &s1, &w2, &s2, &gains, &latent, pass(0), &taken, &at_places, &mut sums);
                timed!(times, "experts, 1 pass", halves32x1, args);
            }
            2 => {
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
    let f: shared::RowsIn = tensor(f)?;
    let (mut scratch, mut sums): (shared::Scratch, shared::RowsOut) =
        (tensor(&room.scratch)?, tensor(&room.shared_out)?);
    timed!(times, "shared expert", shared16, (&mut *device, &w1, &w2, &f, &mut scratch, &mut sums));

    let sums = |l: usize| -> io::Result<exchange::Partials> {
        pairs::tensor(if l < counts.len() { &between.parts[l].joint } else { &between.zeros.joint })
    };
    let launch = async |joint: &mut Device| {
        let (first, second, third) = (sums(0)?, sums(1)?, sums(2)?);
        let mut total: exchange::Totals = pairs::tensor(&between.total.joint)?;
        timed!(times, "sums of both", meet32, (&mut *joint, &first, &second, &third, &mut total));
        Ok(())
    };
    seat.together(launch).await?;
    Ok(blocks.live)
}

/// The sums that [`run`] left to the block's result `out`.
pub(super) async fn end(
    seat: &mut Seat,
    moe: &Moe,
    room: &Room,
    between: &PairRoom,
    out: &HbmBuffer,
    times: &mut Times,
) -> io::Result<()> {
    let (z, shared): (join::Total, join::Shared) = (tensor(&between.total.sides[seat.side])?, tensor(&room.shared_out)?);
    let (norm, up): (join::Norm, join::UpWeights) = (tensor(&moe.norm)?, tensor(&moe.up)?);
    let mut u: join::Out = tensor(out)?;
    timed!(times, "end of the experts", join_total16, (&mut seat.chip, &z, &norm, &up, &shared, &mut u));
    Ok(())
}

/// What a block writes its streams with, and the next layer's router with what it reads them with.
pub(super) struct Turn<'a> {
    pub(super) keep: &'a HbmBuffer,
    pub(super) put: &'a HbmBuffer,
    pub(super) next: &'a Moe,
    pub(super) coef: &'a HbmBuffer,
    pub(super) norm: &'a HbmBuffer,
}

/// [`end`], the write of its result into the streams `from`, to `to`, and [`Moe::route`] of the next layer, in one launch.
#[allow(clippy::too_many_arguments)]
pub(super) async fn turn(
    seat: &mut Seat,
    moe: &Moe,
    room: &Room,
    between: &PairRoom,
    turn: &Turn<'_>,
    from: &HbmBuffer,
    to: &HbmBuffer,
    times: &mut Times,
) -> io::Result<()> {
    let (z, shared): (join::Total, join::Shared) = (tensor(&between.total.sides[seat.side])?, tensor(&room.shared_out)?);
    let (norm, up): (join::Norm, join::UpWeights) = (tensor(&moe.norm)?, tensor(&moe.up)?);
    let (keep, put, coef): (RowsWide, RowsWide, RowsWide) = (tensor(turn.keep)?, tensor(turn.put)?, tensor(turn.coef)?);
    let (by, from, mut to): (RowsHidden, RowsWide, Written) = (tensor(turn.norm)?, tensor(from)?, tensor(to)?);
    let (gate, down): (front::GateW, front::DownW) = (tensor(&turn.next.gate)?, tensor(&turn.next.down)?);
    let (bias, ranks): (route::RouteBias, route::RouteRanks) = (tensor(&turn.next.bias)?, tensor(&room.ranks)?);
    let mut latent: front::LatentOut = tensor(&room.latent)?;
    let mut picks: route::RoutePicked = tensor(&room.choice.alias(..CHOICE).map_err(other)?)?;
    let mut weights: route::RouteWeights = tensor(&room.choice.alias(CHOICE..).map_err(other)?)?;
    let args = (
        &mut seat.chip, &norm, &up, &keep, &put, &coef, &by, &gate, &down, &bias, &ranks, &z, &shared, &from, &mut to,
        &mut latent, &mut picks, &mut weights,
    );
    timed!(times, "end of the experts to the next choice", turn16, args);
    Ok(())
}

/// The rows a launch of the experts makes.
const MADE: usize = PASSES * HALVES.pass_blocks * sorted::BLOCK_ROWS * ROW_BYTES;
/// The offsets of a chip's picks' rows among them.
const PICKED: usize = TOKENS * PICKS * 4;

/// What goes between the chips while they read prompts.
pub(super) struct PairPromptRoom {
    /// The experts' rows of both: a chip's own, then the other's.
    latents: Both,
    weights: Both,
    pool: Both,
    /// Where a chip's own picks' rows are, then the other's.
    picked: Both,
    normed: Both,
}

impl PairPromptRoom {
    /// The chips' `rooms` keep what the launches of both need in memory of both from here on.
    pub(super) fn new(pair: &mut Pair, rooms: [&mut PromptRoom; 2]) -> io::Result<Self> {
        let room = Self {
            latents: Both::new(pair, 2 * TOKENS * ROW_BYTES)?,
            weights: Both::new(pair, TOKENS / ROWS * CHOICE)?,
            pool: Both::new(pair, MAX_SHARED * MADE)?,
            picked: Both::new(pair, 2 * PICKED)?,
            normed: Both::new(pair, TOKENS * ROW_BYTES)?,
        };
        for (side, own) in rooms.into_iter().enumerate() {
            own.latent = part(&room.latents.sides[side], 0, TOKENS * ROW_BYTES)?;
            own.weights = room.weights.sides[side].alias(..).map_err(other)?;
            own.normed = room.normed.sides[side].alias(..).map_err(other)?;
            own.pool = room.pool.sides[side].alias(..).map_err(other)?;
        }
        Ok(room)
    }
}

/// The experts' norms of a block for the rows of chip 0 and of one for chip 1's, in memory of both chips.
pub(super) async fn shared_norm(pair: &mut Pair, moes: [&Moe; 2]) -> io::Result<Both> {
    let both = Both::new(pair, ROW_BYTES)?;
    for ((chip, side), moe) in pair.chips.iter_mut().zip(&both.sides).zip(moes) {
        let norm = read(chip, &moe.norm.alias(..ROW_BYTES).map_err(other)?).await?;
        let mut to = side.alias(..).map_err(other)?;
        chip.pdma.to_hbm(vec![(&norm[..], to.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
    }
    Ok(both)
}

/// This chip's rows `f` to the block's results, after [`Moe::route_rows`]: `fill` marks the rows of filling, and its length
/// is the chip's rows, perhaps none. `norm` is the experts' norm in memory of both, on either chip that of its own rows.
/// `moes`: the experts of chip 0's rows and of chip 1's, which are at the same layer or not.
#[allow(clippy::too_many_arguments)]
pub(super) async fn read_rows(
    seat: &mut Seat,
    moes: [&Moe; 2],
    room: &PromptRoom,
    between: &PairPromptRoom,
    norm: &Both,
    (f, out): (&HbmBuffer, &HbmBuffer),
    fill: &[bool],
    times: &mut Times,
) -> io::Result<()> {
    let (side, rows) = (seat.side, fill.len());
    // The other chip's rows may be more than this one's.
    let launch = async |joint: &mut Device| {
        let half = |at: usize| part(&between.latents.joint, at, TOKENS * ROW_BYTES);
        let own: prompts::Rows<prompts::R2048> = pairs::tensor(&half(0)?)?;
        let mut theirs: prompts::Rows<prompts::R2048> = pairs::tensor(&half(1)?)?;
        timed!(times, "latents to both", theirs2048, (&mut *joint, &own, &mut theirs));
        Ok(())
    };
    seat.together(launch).await?;

    let started = Instant::now();
    let mut picks = Vec::new();
    if rows > 0 {
        let fetched = read(&mut seat.chip, &room.picks.alias(..rows / ROWS * CHOICE).map_err(other)?).await?;
        // One value in 8 a pick.
        picks = ints(&fetched).into_iter().step_by(8).collect();
    }
    let waited = started.elapsed().as_secs_f64() * 1e6;
    let (picks2, _, fill2) = seat.trade(picks.clone(), Vec::new(), fill.to_vec())?;
    let most = rows.max(fill2.len());
    let (all, fills): ([&[i32]; 2], [&[bool]; 2]) = match side {
        0 => ([&picks, &picks2], [fill, &fill2]),
        _ => ([&picks2, &picks], [&fill2, fill]),
    };
    let mut bytes = Vec::new();
    let first = if std::ptr::eq(moes[0], moes[1]) {
        [sorted::shared_tables(all, fills, side, &mut bytes).map_err(io::Error::other)?, 0]
    } else {
        sorted::apart_tables(all, fills, side, &mut bytes).map_err(io::Error::other)?
    };
    let launches = first[0] + first[1];
    let picked = bytes.split_off(launches * PASSES * HALVES.pass_tables());
    // Every launch that read the last layer's offsets on this chip came before the picks just read; a chip without rows
    // read them before it could send what the other chip's picks waited for.
    let mut to = between.picked.sides[side].alias(..).map_err(other)?;
    seat.chip.pdma.to_hbm(vec![(&picked[..], to.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
    let uploaded = upload(&mut seat.chip, bytes).await?;
    times.push(("reading the picks", waited));
    times.push(("host's choice of blocks", started.elapsed().as_secs_f64() * 1e6 - waited));

    let latents: many::PromptLatent = tensor(&between.latents.sides[side])?;
    for l in 0..launches {
        let moe = moes[usize::from(l >= first[0])];
        let (w1, w2): (half::W1Codes, half::W2Codes) = (tensor(&moe.codes[0])?, tensor(&moe.codes[1])?);
        let (s1, s2): (half::W1Scales, half::W2Scales) = (tensor(&moe.scales[0])?, tensor(&moe.scales[1])?);
        let gains: half::Gains = tensor(&moe.gains)?;
        let mut passes = Vec::new();
        for p in 0..PASSES {
            let base = (l * PASSES + p) * HALVES.pass_tables();
            let of = |at: usize, size: usize| uploaded.alias(base + at..base + at + size).map_err(other);
            let codes: half::Offsets = tensor(&of(0, PASS_BLOCKS * 4)?)?;
            let scales: half::Offsets = tensor(&of(SCALES, PASS_BLOCKS * 4)?)?;
            let of_gains: half::GainOffsets = tensor(&of(GAINS, PASS_BLOCKS * PARTS * 4)?)?;
            let rows: many::PromptRowOffsets = tensor(&of(TAKEN, PASS_BLOCKS * sorted::BLOCK_ROWS * 4)?)?;
            passes.push((codes, scales, of_gains, rows));
        }
        let pass = |p: usize| {
            let (codes, scales, gains, rows) = &passes[p];
            (codes, scales, codes, scales, gains, rows)
        };
        let mut made: many::RowsOut = tensor(&part(&between.pool.sides[side], l, MADE)?)?;
        let args =
            (&mut seat.chip, &w1, &s1, &w2, &s2, &gains, &latents, pass(0), pass(1), pass(2), pass(3), &mut made);
        timed!(times, "experts", halves_prompt32x4, args);
    }

    let launch = async |joint: &mut Device| {
        let pool: prompts::Pool = pairs::tensor(&between.pool.joint)?;
        let norm: prompts::Norm = pairs::tensor(&norm.joint)?;
        let offsets = |whose: usize, at: usize| -> io::Result<prompts::At> {
            let whose = part(&between.picked.joint, whose, PICKED)?;
            pairs::tensor(&part(&whose, at, SUMMED * PICKS * 4)?)
        };
        for at in 0..most.div_ceil(SUMMED) {
            let (own, theirs) = (offsets(0, at)?, offsets(1, at)?);
            let weights: prompts::Weights = pairs::tensor(&part(&between.weights.joint, at, SUMMED / ROWS * CHOICE)?)?;
            let mut normed: prompts::Normed = pairs::tensor(&part(&between.normed.joint, at, SUMMED * ROW_BYTES)?)?;
            timed!(times, "sums of both", meet512, (&mut *joint, &pool, &own, &theirs, &weights, &norm, &mut normed));
        }
        Ok(())
    };
    seat.together(launch).await?;
    moes[side].end_rows(&mut seat.chip, room, (f, out), rows, times).await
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
    let between = &PairRoom::new(&mut pair, [one, two]).await?;
    let mut report = Vec::new();
    let want = floats(&bytes("want_u")?);
    let turned_want = [want[TURN * HIDDEN..].to_vec(), want[..TURN * HIDDEN].to_vec()].concat();
    let made: Vec<io::Result<Vec<(String, f64)>>> = std::thread::scope(|scope| {
        let own = pair.seats().into_iter().zip(moes).zip(rooms).zip(rows);
        let chips: Vec<_> = own
            .map(|(((mut seat, moe), room), ([r, f], out))| {
                let want = if seat.side == 0 { &want } else { &turned_want };
                let mut work = async move || -> io::Result<Vec<(String, f64)>> {
                    let (mut report, mut whole, side) = (Vec::new(), Vec::new(), seat.side);
                    for run_at in 0..13 {
                        let mut times = if run_at < 3 { Times::new() } else { Times::queued() };
                        let started = Instant::now();
                        moe.route(&mut seat.chip, &room, &r, &mut times).await?;
                        gather(&mut seat, between, &mut times).await?;
                        let blocks = run(&mut seat, &moe, &room, between, &f, &[true; ROWS], &mut times).await?;
                        end(&mut seat, &moe, &room, between, &out, &mut times).await?;
                        times.finish().await?;
                        whole.push(started.elapsed().as_secs_f64() * 1e6);
                        if run_at == 2 || run_at == 12 {
                            let got: Vec<f32> = halves(&read(&mut seat.chip, &out).await?).into_iter().map(|v| v.to_f32()).collect();
                            compare(&mut report, &format!("pair, run {run_at}, chip {side}, result"), &got, want, HIDDEN);
                        }
                        if run_at == 2 {
                            report.push((format!("pair, chip {side}, expert blocks"), blocks as f64));
                            report.extend(times.spans.into_iter().map(|(what, us)| (format!("pair us, chip {side}, {what}"), us)));
                        }
                    }
                    let mut queued = whole.split_off(3);
                    queued.sort_by(f64::total_cmp);
                    report.push((format!("pair us, chip {side}, the block queued, median of 10"), queued[5]));
                    Ok(report)
                };
                scope.spawn(move || super::mistral5_engine::block_on(work()))
            })
            .collect();
        chips.into_iter().map(|chip| chip.join().unwrap_or_else(|_| Err(io::Error::other("a chip's thread panicked")))).collect()
    });
    for made in made {
        report.extend(made?);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pick must meet its expert and its row in the launch where its weight stands, in passes that run.
    #[test]
    fn mistral5_expert_tables_lead_every_pick_to_its_expert() {
        let mut seen = std::collections::BTreeSet::new();
        for spread in [1usize, 2, 3, 6, 8, 9, 12, 16, 20, 24, 30, 40, 64, 128, 256, 512] {
            for salt in 0..40usize {
                let mut random = (salt * 7919 + spread) as u64 + 1;
                let mut next = || {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (random >> 33) as usize
                };
                let mut chosen = [[0i32; PICKS]; ALL];
                for row in &mut chosen {
                    for p in 0..PICKS {
                        row[p] = loop {
                            let e = (next() % (spread * 10).min(EXPERTS)) as i32;
                            if !row[..p].contains(&e) {
                                break e;
                            }
                        };
                    }
                }
                let shares: Vec<f32> = (0..ALL * PICKS).map(|i| (i + 1) as f32 / 512.0).collect();
                let mut blocks = AllBlocks::empty();
                mistral5_blocks::sort(&chosen, ALL, &mut blocks);
                let passes = passes(blocks.live);
                let slots = passes.iter().sum::<usize>() * PASS_BLOCKS;
                assert!(passes.len() <= LAUNCHES && slots >= blocks.live, "{passes:?} for {}", blocks.live);
                assert!(slots < blocks.live + PASS_BLOCKS || blocks.live > 2 * LAUNCH_BLOCKS, "{passes:?} for {}", blocks.live);
                seen.insert(passes.clone());
                for side in 0..2 {
                    let tables = tables(&blocks, &shares, side);
                    let int = |at: usize| i32::from_le_bytes(tables[at..at + 4].try_into().unwrap()) as usize;
                    let mut found = vec![0; ALL * PICKS];
                    for (l, &count) in passes.iter().enumerate() {
                        for (b, row, place) in (0..PASS_BLOCKS * ALL * PLACES).map(|i| (i / PLACES / ALL, i / PLACES % ALL, i % PLACES)) {
                            let at = l * LAUNCH_TABLES + PASSES * PASS_TABLES + ((b * ALL + row) * PLACES + place) * 2;
                            let share = bf16::from_bits(u16::from_le_bytes(tables[at..at + 2].try_into().unwrap())).to_f32();
                            if share == 0.0 {
                                continue;
                            }
                            let (p, inside) = (place / BLOCK_ROWS, place % BLOCK_ROWS);
                            assert!(p < count, "a weight in pass {p} of {count}");
                            let table = l * LAUNCH_TABLES + p * PASS_TABLES;
                            let expert = int(table + b * 4) / (MID / 2 * LATENT / 2);
                            assert_eq!(int(table + SCALES + b * 4), expert * (MID / 2 * LATENT / 2) / 16);
                            assert_eq!(int(table + TAKEN + (b * BLOCK_ROWS + inside) * 4), row * LATENT * 2);
                            let user = row ^ (side * ROWS);
                            let pick = chosen[user].iter().position(|&e| e as usize == expert).expect("an expert that the row chose");
                            assert_eq!(share, bf16::from_f32(shares[user * PICKS + pick]).to_f32());
                            found[user * PICKS + pick] += 1;
                        }
                    }
                    assert!(found.iter().all(|&times| times == 1));
                }
            }
        }
        // Each way was met.
        for passes in [vec![2], vec![2, 1], vec![4], vec![4, 1], vec![4, 2], vec![4, 2, 1], vec![4, 4]] {
            assert!(seen.contains(&passes), "{passes:?} not in {seen:?}");
        }
    }
}
