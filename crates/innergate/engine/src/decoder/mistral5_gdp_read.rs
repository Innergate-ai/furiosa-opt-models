//! NemoChonk (Mistral 5)'s recurrence over a prompt (innergate, 2026-12-30): 128 tokens of two users in five launches,
//! `mistral5_gdp_prompt`, `_prep`, `mistral5_gdp_coefs`, `mistral5_gdp_blocks` and `mistral5_gdp_prompt_back`, and the
//! way from there to the decode step.
//!
//! The two are users `2 r` and `2 r + 1`: their states lie side by side in the decode step's memory as the blocks read
//! and write them, so a prompt's state is in its place when the last block ends. The convolution's last tokens lie
//! otherwise, and go through the host once at a prompt's end ([`decode_tail`]).

use super::mistral5_gdp_block::{self as block, Gdp, Memory, Times, alloc, le, timed, upload};
use super::mistral5_gdp_blocks::{self as blocks, gdp_recur_blocks};
use super::mistral5_gdp_coefs::{self as coefs, block_masks, gdp_block_coefs};
use super::mistral5_gdp_prompt::{self as front, gdp_prompt_front, random_rows};
use super::mistral5_gdp_prompt_back::{self as back, gdp_prompt_back};
use super::mistral5_gdp_prompt_prep::{self as prep, Prepared, gdp_prompt_prep};
use super::mistral5_layer::{floats, other, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

const HIDDEN: usize = 3072;
const HEADS: usize = 24;
/// The tokens of a launch, of each of its two prompts.
pub(super) const TOKENS: usize = 128;
/// A user's state.
pub(super) const STATE: usize = HEADS * 64 * 128 * 4;
/// A user pair's states.
const PAIR: usize = 2 * STATE;
const PARTS: usize = 512;
const COLS: usize = 40;
/// Two prompts' tails: `mistral5_gdp_prompt::PromptTail`.
pub(super) const TAIL: usize = PARTS * 2 * 4 * COLS * 4;

/// What goes from kernel to kernel, and the tables that are the same for every block of the model.
pub(super) struct Room {
    activated: HbmBuffer,
    plain: HbmBuffer,
    made: Prepared,
    coefs: HbmBuffer,
    o: HbmBuffer,
    units: HbmBuffer,
    masks: HbmBuffer,
}

impl Room {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let values = 2 * HEADS * TOKENS * 64 * 4;
        let unit = (0..64).map(|at| f32::from(u8::from(at / 8 == at % 8)));
        Ok(Self {
            activated: alloc(device, PARTS * 2 * TOKENS * COLS * 4)?,
            plain: alloc(device, PARTS * 2 * TOKENS * 8 * 4)?,
            made: Prepared {
                queries: alloc(device, 2 * HEADS * TOKENS * 128 * 4)?,
                keys: alloc(device, 2 * HEADS * TOKENS * 3 * 128 * 4)?,
                values: alloc(device, values * 3)?,
                gates: alloc(device, 2 * HEADS * 16 * 4 * 24 * 4)?,
                z: alloc(device, values)?,
            },
            coefs: alloc(device, 2 * HEADS * 16 * 36 * 24 * 4)?,
            o: alloc(device, values)?,
            units: upload(device, le(unit).repeat(PARTS)).await?,
            masks: upload(device, le(block_masks())).await?,
        })
    }
}

/// The tail before a prompt's first token.
pub(super) async fn empty_tail(device: &mut Device) -> io::Result<HbmBuffer> {
    upload(device, vec![0; TAIL]).await
}

/// The states of users `2 pair` and `2 pair + 1`.
fn pair_state(memory: &Memory, pair: usize) -> io::Result<HbmBuffer> {
    memory.state.alias(pair * PAIR..(pair + 1) * PAIR).map_err(other)
}

/// Writes the last three tokens of prompt `which` of two into `decode`, the decode step's tails
/// `[part, token, user / 8, output, user % 8]` in BF16, for `user`; zeros without a prompt. The convolution's window holds
/// BF16 values: nothing is rounded. The prompts' tails are as the chip has them, in FP32.
pub(super) fn decode_tail(prompt: Option<(&[u8], usize)>, decode: &mut [u8], user: usize) {
    for part in 0..PARTS {
        for (token, col) in (0..3).flat_map(|token| (0..COLS).map(move |col| (token, col))) {
            let value = prompt.map_or(0.0, |(prompt, which)| {
                let from = ((part * 2 + which) * 4 + token + 1) * COLS + col;
                f32::from_le_bytes(prompt[from * 4..][..4].try_into().expect("four bytes"))
            });
            let to = (((part * 3 + token) * 2 + user / 8) * COLS + col) * 8 + user % 8;
            decode[to * 2..][..2].copy_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
        }
    }
}

impl Gdp {
    /// 128 tokens of each of two users, after those before: `rows` `[prompt, token, value]` to `out`, the state in place.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read(
        &self,
        device: &mut Device,
        room: &Room,
        memory: &Memory,
        pair: usize,
        tail: &HbmBuffer,
        rows: &HbmBuffer,
        out: &HbmBuffer,
        times: &mut Times,
    ) -> io::Result<()> {
        let made = &room.made;
        let (w, t, r): (front::Weights, front::PromptTaps, front::PromptRows) =
            (tensor(&self.weights)?, tensor(&self.prompt_taps)?, tensor(rows)?);
        let mut tail: front::PromptTail = tensor(tail)?;
        let (mut a, mut p): (front::PromptActivated, front::PromptPlain) = (tensor(&room.activated)?, tensor(&room.plain)?);
        timed!(times, "prompt front", gdp_prompt_front, (&mut *device, &w, &t, &r, &mut tail, &mut a, &mut p));

        let (heads, rest, p): (prep::Heads, prep::Rest, prep::Scalars) =
            (tensor(&room.activated)?, tensor(&room.activated)?, tensor(&room.plain)?);
        let (scales, decays, units): (prep::Scales, prep::Decays, prep::Units) =
            (tensor(&self.scales)?, tensor(&self.decays)?, tensor(&room.units)?);
        let (mut q, mut k): (prep::BlockQueries, prep::BlockKeys) = (tensor(&made.queries)?, tensor(&made.keys)?);
        let (mut v, mut g): (prep::BlockValues, prep::BlockGates) = (tensor(&made.values)?, tensor(&made.gates)?);
        let mut z: prep::BlockZ = tensor(&made.z)?;
        let args = (&mut *device, &heads, &rest, &p, &scales, &decays, &units, &mut q, &mut k, &mut v, &mut g, &mut z);
        timed!(times, "prompt prep", gdp_prompt_prep, args);

        let (q, k): (coefs::BlockQueries, coefs::BlockKeys) = (tensor(&made.queries)?, tensor(&made.keys)?);
        let (g, masks): (coefs::BlockGates, coefs::BlockMasks) = (tensor(&made.gates)?, tensor(&room.masks)?);
        let mut c: coefs::BlockCoefs = tensor(&room.coefs)?;
        timed!(times, "prompt factors", gdp_block_coefs, (&mut *device, &q, &k, &g, &masks, &mut c));

        let (q, k): (blocks::BlockQueries, blocks::BlockKeys) = (tensor(&made.queries)?, tensor(&made.keys)?);
        let (v, c): (blocks::BlockValues, blocks::BlockCoefs) = (tensor(&made.values)?, tensor(&room.coefs)?);
        let mut s: blocks::PairState = tensor(&pair_state(memory, pair)?)?;
        let mut o: blocks::BlockOut = tensor(&room.o)?;
        timed!(times, "prompt recurrence", gdp_recur_blocks, (&mut *device, &mut s, &q, &k, &v, &c, &mut o));

        let (o, z): (back::BlockOut, back::BlockOut) = (tensor(&room.o)?, tensor(&made.z)?);
        let (norm, wo): (back::Norm, back::Weights) = (tensor(&self.norm)?, tensor(&self.wo)?);
        let mut y: back::PromptOut = tensor(out)?;
        timed!(times, "prompt back", gdp_prompt_back, (&mut *device, &o, &z, &norm, &wo, &mut y));
        Ok(())
    }
}

/// A block's 36 rows of factors (`mistral5_gdp_blocks::BlockCoefs`) from its 24 keys, its 8 queries, and its decays
/// followed by its betas.
fn factors(keys: &[f64], queries: &[f64], gates: &[f64]) -> Vec<[f64; 24]> {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let (key, (decays, betas)) = (|r: usize| &keys[r * 128..][..128], gates.split_at(24));
    // The decays after sub-step `j` up to `r`.
    let after = |r: usize, j: usize| -> f64 { decays[j + 1..=r].iter().product() };
    let mut rows = vec![[0f64; 24]; 36];
    for r in 0..24 {
        rows[r][r] = 1.0;
        for i in 0..r {
            let l = betas[r] * after(r, i) * dot(key(r), key(i));
            let above = rows[i];
            rows[r].iter_mut().zip(above).for_each(|(w, above)| *w -= l * above);
        }
        rows[32][r] = decays[..=r].iter().product();
        rows[33][r] = betas[r];
        rows[34][r] = after(23, r);
    }
    for t in 0..8 {
        let last = 3 * t + 2;
        for j in 0..=last {
            rows[24 + t][j] = after(last, j) * dot(&queries[t * 128..][..128], key(j));
        }
        rows[35][t] = rows[32][last];
    }
    rows
}

/// Two prompts of 256 random rows over block 0's real weights (NEMO_GDP) as users 6 and 7, in two rounds of 128 tokens,
/// against the decode step a token at a time: the rows out, the states, and then one more token by the decode step from
/// either memory.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const ALL: usize = 2 * TOKENS;
    const PAIR_AT: usize = 3;
    let run = HIDDEN * 2;
    let rows = random_rows(2 * ALL + 2);
    let row = |prompt: usize, token: usize| {
        // The last two rows are the prompts' tokens after the 256.
        let at = if token == ALL { 2 * ALL + prompt } else { prompt * ALL + token };
        &rows[at * run..][..run]
    };
    let to_floats = |bytes: &[u8]| -> Vec<f32> { bytes.chunks_exact(2).map(|b| bf16::from_le_bytes(b).to_f32()).collect() };
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let step_room = block::Room::new(device)?;
    let step_out = alloc(device, 16 * run)?;
    // The users' rows of a step, and the two users' of its result.
    let users = |token: usize| {
        let mut users = vec![0u8; 16 * run];
        (0..2).for_each(|p| users[(2 * PAIR_AT + p) * run..][..run].copy_from_slice(row(p, token)));
        users
    };
    let two = |bytes: &[u8]| -> [Vec<f32>; 2] { std::array::from_fn(|p| to_floats(&bytes[(2 * PAIR_AT + p) * run..][..run])) };

    let slow = Memory::empty(device).await?;
    let mut want: [Vec<f32>; 2] = Default::default();
    for token in 0..ALL {
        let users = upload(device, users(token)).await?;
        gdp.run(device, &step_room, &slow, &users, &step_out, &mut Times::new()).await?;
        let made = two(&read(device, &step_out).await?);
        want.iter_mut().zip(made).for_each(|(want, made)| want.extend(made));
    }

    let room = Room::new(device).await?;
    let mut fast = Memory::empty(device).await?;
    let out = alloc(device, 2 * TOKENS * run)?;
    let mut spans: Vec<(&str, Vec<f64>)> = Vec::new();
    let mut tail = empty_tail(device).await?;
    let mut got: [Vec<f32>; 2] = Default::default();
    // Once to warm the kernels and then five times from the start; the last one counts.
    for _ in 0..6 {
        fast = Memory::empty(device).await?;
        tail = empty_tail(device).await?;
        got = Default::default();
        for half in 0..ALL / TOKENS {
            let part: Vec<u8> = (0..2)
                .flat_map(|p| (0..TOKENS).map(move |t| (p, half * TOKENS + t)))
                .flat_map(|(p, t)| row(p, t))
                .copied()
                .collect();
            let part = upload(device, part).await?;
            let mut times = Times::new();
            gdp.read(device, &room, &fast, PAIR_AT, &tail, &part, &out, &mut times).await?;
            for (name, us) in &times.spans {
                match spans.iter_mut().find(|(known, _)| known == name) {
                    Some((_, all)) => all.push(*us),
                    None => spans.push((name, vec![*us])),
                }
            }
            let made = to_floats(&read(device, &out).await?);
            got.iter_mut().zip(made.chunks_exact(TOKENS * HIDDEN)).for_each(|(got, made)| got.extend_from_slice(made));
        }
    }

    // The largest error and the root mean square of the errors, both over the reference's root mean square.
    let far = |got: &[f32], want: &[f32]| -> (f64, f64) {
        assert_eq!(got.len(), want.len());
        let mean = |sum: f64| (sum / want.len() as f64).sqrt();
        let rms = mean(want.iter().map(|w| f64::from(*w).powi(2)).sum());
        let (mut worst, mut sum) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let off = (f64::from(*g) - f64::from(*w)).abs();
            worst = if off.is_nan() { f64::INFINITY } else { worst.max(off) };
            sum += off * off;
        }
        (worst / rms, mean(sum) / rms)
    };
    let mut report = Vec::new();
    for p in 0..2 {
        let (worst, mean) = far(&got[p], &want[p]);
        report.push((format!("prompt read, prompt {p}, rows out: largest error over rms"), worst));
        report.push((format!("prompt read, prompt {p}, rows out: rms error over rms"), mean));
        report.push((format!("prompt read, prompt {p}, rows out: control, rms (must be large)"), far(&got[p], &want[1 - p]).1));
        // The last 32 tokens alone: an error that grows with the tokens shows here.
        let last = (ALL - 32) * HIDDEN;
        report.push((format!("prompt read, prompt {p}, last 32 rows: rms error over rms"), far(&got[p][last..], &want[p][last..]).1));
    }
    let made = floats(&read(device, &pair_state(&fast, PAIR_AT)?).await?);
    let known = floats(&read(device, &pair_state(&slow, PAIR_AT)?).await?);
    let half = PAIR / 8;
    for p in 0..2 {
        let own = far(&made[p * half..][..half], &known[p * half..][..half]);
        report.push((format!("prompt read, prompt {p}, state: largest error over rms"), own.0));
        report.push((format!("prompt read, prompt {p}, state: rms error over rms"), own.1));
        let other = far(&made[p * half..][..half], &known[(1 - p) * half..][..half]);
        report.push((format!("prompt read, prompt {p}, state: control, rms (must be large)"), other.1));
    }

    // The factors of the last 128 tokens against the host's, from the keys, queries and gates on the chip.
    let of = |bytes: Vec<u8>| -> Vec<f64> { floats(&bytes).into_iter().map(f64::from).collect() };
    let (keys, queries) = (of(read(device, &room.made.keys).await?), of(read(device, &room.made.queries).await?));
    let (gates, made) = (of(read(device, &room.made.gates).await?), of(read(device, &room.coefs).await?));
    let names = ["the inverse", "X", "p", "b", "T of the last", "p of the tokens"];
    // Of the even and of the odd blocks.
    let mut worst = [[0f64; 6]; 2];
    for at in 0..2 * HEADS * 16 {
        let (k, q) = (&keys[at * 24 * 128..][..24 * 128], &queries[at * 8 * 128..][..8 * 128]);
        for (row, want) in factors(k, q, &gates[at * 4 * 24..][..48]).iter().enumerate() {
            let kind = [0, 1, 2, 3, 4, 5][if row < 24 { 0 } else if row < 32 { 1 } else { row - 30 }];
            // The last row counts for the eight tokens only.
            for (want, got) in want.iter().zip(&made[(at * 36 + row) * 24..]).take(if row == 35 { 8 } else { 24 }) {
                let off = (want - got).abs();
                worst[at % 2][kind] = if off.is_nan() { f64::INFINITY } else { worst[at % 2][kind].max(off) };
            }
        }
    }
    for (blocks, worst) in ["even", "odd"].iter().zip(worst) {
        for (name, worst) in names.iter().zip(worst) {
            report.push((format!("prompt factors, {blocks} blocks, {name}: largest error"), worst));
        }
    }

    // The next token by the decode step.
    let mut decode = read(device, &fast.tail).await?;
    let tail = read(device, &tail).await?;
    (0..2).for_each(|which| decode_tail(Some((&tail, which)), &mut decode, 2 * PAIR_AT + which));
    fast.tail = upload(device, decode).await?;
    let next = upload(device, users(ALL)).await?;
    let mut after = Vec::new();
    for memory in [&slow, &fast] {
        gdp.run(device, &step_room, memory, &next, &step_out, &mut Times::new()).await?;
        after.push(two(&read(device, &step_out).await?));
    }
    for p in 0..2 {
        let (worst, mean) = far(&after[1][p], &after[0][p]);
        report.push((format!("prompt read, prompt {p}, next token by the decode step: largest error over rms"), worst));
        report.push((format!("prompt read, prompt {p}, next token by the decode step: rms error over rms"), mean));
        report.push((format!("prompt read, prompt {p}, next token: control, rms (must be large)"), far(&after[1][p], &after[0][1 - p]).1));
    }
    let mut all = 0.0;
    for (name, us) in &mut spans {
        us.drain(..2);
        us.sort_by(f64::total_cmp);
        all += us[us.len() / 2];
        report.push((format!("{name} us, 2 x 128 tokens"), us[us.len() / 2]));
    }
    report.push(("the five together us, 2 x 128 tokens".to_string(), all));
    Ok(report)
}
