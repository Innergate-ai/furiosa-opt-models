//! NemoChonk (Mistral 5)'s recurrence over a prompt (innergate, 2026-12-30): 128 tokens of two users in five launches,
//! `mistral5_gdp_prompt`, `_prep`, `mistral5_gdp_coefs`, `mistral5_gdp_blocks` and `mistral5_gdp_prompt_back`, and the
//! way from there to the decode step.
//!
//! The two are users `2 r` and `2 r + 1`: their states lie side by side in the decode step's memory as the blocks read
//! and write them, so a prompt's state is in its place when the last block ends. The convolution's last tokens lie
//! otherwise, and go through the host once at a prompt's end ([`decode_tail`]).

use super::mistral5_engine::fetch;
use super::mistral5_gdp_block::{self as block, Gdp, Memory, Times, alloc, le, timed, upload};
use super::mistral5_gdp_blocks::{self as blocks, gdp_recur_blocks};
use super::mistral5_gdp_coefs::{self as coefs, block_masks, gdp_block_coefs};
use super::mistral5_gdp_prompt::{self as front, gdp_prompt_front, gdp_prompt_front_lone, random_rows};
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

/// What goes from kernel to kernel, and the tables that are the same for every block of the model. What the recurrence
/// takes and gives has room for a third prompt behind the two: [`Gdp::read_lone`]'s second launch begins at the second.
pub(super) struct Room {
    activated: HbmBuffer,
    plain: HbmBuffer,
    made: Prepared,
    coefs: HbmBuffer,
    o: HbmBuffer,
    units: HbmBuffer,
    masks: HbmBuffer,
    /// The last rows of prompts that end within a group, and the tail that they leave.
    last: HbmBuffer,
    ended: HbmBuffer,
}

impl Room {
    pub(super) async fn new(device: &mut Device) -> io::Result<Self> {
        let values = 2 * HEADS * TOKENS * 64 * 4;
        let unit = (0..64).map(|at| f32::from(u8::from(at / 8 == at % 8)));
        Ok(Self {
            activated: alloc(device, PARTS * 2 * TOKENS * COLS * 4)?,
            plain: alloc(device, PARTS * 2 * TOKENS * 8 * 4)?,
            made: Prepared {
                queries: third(device, 2 * HEADS * TOKENS * 128 * 4).await?,
                keys: third(device, 2 * HEADS * TOKENS * 3 * 128 * 4).await?,
                values: third(device, values * 3).await?,
                gates: alloc(device, 2 * HEADS * 16 * 4 * 24 * 4)?,
                z: alloc(device, values)?,
            },
            coefs: third(device, 2 * HEADS * 16 * 36 * 24 * 4).await?,
            o: third(device, values).await?,
            last: upload(device, vec![0; 2 * TOKENS * HIDDEN * 2]).await?,
            ended: empty_tail(device).await?,
            units: upload(device, le(unit).repeat(PARTS)).await?,
            masks: upload(device, le(block_masks())).await?,
        })
    }
}

/// A buffer of `size` bytes for two prompts, and zeros for a third.
async fn third(device: &mut Device, size: usize) -> io::Result<HbmBuffer> {
    upload(device, vec![0; size / 2 * 3]).await
}

/// Two prompts' part of [`third`]'s buffer from prompt `from` on.
fn two(buffer: &HbmBuffer, from: usize) -> io::Result<HbmBuffer> {
    let one = buffer.size() / 3;
    buffer.alias(from * one..(from + 2) * one).map_err(other)
}

/// The tail before a prompt's first token.
pub(super) async fn empty_tail(device: &mut Device) -> io::Result<HbmBuffer> {
    upload(device, vec![0; TAIL]).await
}

/// The bytes of one prompt's tail among two's.
pub(super) const ONE: usize = TAIL / 2;

/// The tail of prompt `which` of two, end to end.
pub(super) fn one_tail(tails: &[u8], which: usize) -> Vec<u8> {
    let part = ONE / PARTS;
    tails.chunks_exact(2 * part).flat_map(|both| &both[which * part..][..part]).copied().collect()
}

/// [`one_tail`]'s bytes as the first of two, zeros the second.
pub(super) fn first_tail(one: &[u8]) -> Vec<u8> {
    let part = ONE / PARTS;
    one.chunks_exact(part).flat_map(|one| one.iter().copied().chain(std::iter::repeat_n(0, part))).collect()
}

/// Puts prompt `which`'s [`one_tail`] bytes into two prompts' tails, leaving the other prompt's as they are.
pub(super) fn put_tail(buffer: &mut [u8], one: &[u8], which: usize) {
    let part = ONE / PARTS;
    assert!(buffer.len() == 2 * one.len(), "two's tails of {} bytes for one of {}", buffer.len(), one.len());
    buffer.chunks_exact_mut(2 * part).zip(one.chunks_exact(part)).for_each(|(both, one)| both[which * part..][..part].copy_from_slice(one));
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
    /// 256 tokens of one text, user `2 pair`'s, after those before, as two times [`Gdp::read`] gives them: only the
    /// recurrence itself takes them one 128 after the other, the second from the second place on. What the other place of
    /// both of its launches makes is overwritten, or stays behind the two; so does the state of user `2 pair + 1`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read_lone(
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
        let (w, t, r): (front::Weights, front::PromptTaps, front::PromptRows) =
            (tensor(&self.weights)?, tensor(&self.prompt_taps)?, tensor(rows)?);
        let mut tail: front::PromptTail = tensor(tail)?;
        let (mut a, mut p): (front::PromptActivated, front::PromptPlain) = (tensor(&room.activated)?, tensor(&room.plain)?);
        timed!(times, "prompt front", gdp_prompt_front_lone, (&mut *device, &w, &t, &r, &mut tail, &mut a, &mut p));
        self.prepare(device, room, [TOKENS; 2], times).await?;
        self.recur(device, room, memory, pair, 0, times).await?;
        self.recur(device, room, memory, pair, 1, times).await?;
        self.back(device, room, out, times).await
    }

    /// From the front's outputs to what the recurrence takes, of prompts that end after `ends` of their tokens here.
    async fn prepare(&self, device: &mut Device, room: &Room, ends: [usize; 2], times: &mut Times) -> io::Result<()> {
        let made = &room.made;
        let (heads, rest, p): (prep::Heads, prep::Rest, prep::Scalars) =
            (tensor(&room.activated)?, tensor(&room.activated)?, tensor(&room.plain)?);
        let (scales, decays, units): (prep::Scales, prep::Decays, prep::Units) =
            (tensor(&self.scales)?, tensor(&self.decays)?, tensor(&room.units)?);
        let (queries, keys) = (two(&made.queries, 0)?, two(&made.keys, 0)?);
        let (mut q, mut k): (prep::BlockQueries, prep::BlockKeys) = (tensor(&queries)?, tensor(&keys)?);
        let (mut v, mut g): (prep::BlockValues, prep::BlockGates) = (tensor(&two(&made.values, 0)?)?, tensor(&made.gates)?);
        let mut z: prep::BlockZ = tensor(&made.z)?;
        let args = (&mut *device, &heads, &rest, &p, &scales, &decays, &units, &mut q, &mut k, &mut v, &mut g, &mut z);
        timed!(times, "prompt prep", gdp_prompt_prep, args);
        if ends != [TOKENS; 2] {
            stand_still(device, &made.gates, ends).await?;
        }
        let (q, k): (coefs::BlockQueries, coefs::BlockKeys) = (tensor(&queries)?, tensor(&keys)?);
        let (g, masks): (coefs::BlockGates, coefs::BlockMasks) = (tensor(&made.gates)?, tensor(&room.masks)?);
        let mut c: coefs::BlockCoefs = tensor(&two(&room.coefs, 0)?)?;
        timed!(times, "prompt factors", gdp_block_coefs, (&mut *device, &q, &k, &g, &masks, &mut c));
        Ok(())
    }

    /// The recurrence of the two prompts in the places from `from` on, over the states of users `2 pair` and `2 pair + 1`.
    async fn recur(&self, device: &mut Device, room: &Room, memory: &Memory, pair: usize, from: usize, times: &mut Times) -> io::Result<()> {
        let made = &room.made;
        let (q, k): (blocks::BlockQueries, blocks::BlockKeys) = (tensor(&two(&made.queries, from)?)?, tensor(&two(&made.keys, from)?)?);
        let (v, c): (blocks::BlockValues, blocks::BlockCoefs) = (tensor(&two(&made.values, from)?)?, tensor(&two(&room.coefs, from)?)?);
        let mut s: blocks::PairState = tensor(&pair_state(memory, pair)?)?;
        let mut o: blocks::BlockOut = tensor(&two(&room.o, from)?)?;
        timed!(times, "prompt recurrence", gdp_recur_blocks, (&mut *device, &mut s, &q, &k, &v, &c, &mut o));
        Ok(())
    }

    /// From the recurrence's outputs to the rows that the streams take.
    async fn back(&self, device: &mut Device, room: &Room, out: &HbmBuffer, times: &mut Times) -> io::Result<()> {
        let (o, z): (back::BlockOut, back::BlockOut) = (tensor(&two(&room.o, 0)?)?, tensor(&room.made.z)?);
        let (norm, wo): (back::Norm, back::Weights) = (tensor(&self.norm)?, tensor(&self.wo)?);
        let mut y: back::PromptOut = tensor(out)?;
        timed!(times, "prompt back", gdp_prompt_back, (&mut *device, &o, &z, &norm, &wo, &mut y));
        Ok(())
    }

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
        self.read_until(device, room, memory, pair, tail, rows, out, [TOKENS; 2], times).await.map(|_| ())
    }

    /// [`Gdp::read`] of prompts that end after `ends` of these tokens: the rows behind, whatever they hold, leave the state
    /// as it is. The tail of a prompt that ends within the group, as [`decode_tail`] takes it: in `tail` it is lost.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read_until(
        &self,
        device: &mut Device,
        room: &Room,
        memory: &Memory,
        pair: usize,
        tail: &HbmBuffer,
        rows: &HbmBuffer,
        out: &HbmBuffer,
        ends: [usize; 2],
        times: &mut Times,
    ) -> io::Result<Option<Vec<u8>>> {
        let within = |end: usize| (1..TOKENS).contains(&end);
        // A prompt of fewer tokens here than a tail has keeps some of the tail before.
        let before = if ends.iter().any(|end| (1..WINDOW).contains(end)) { read(device, tail).await? } else { Vec::new() };
        let (w, t, r): (front::Weights, front::PromptTaps, front::PromptRows) =
            (tensor(&self.weights)?, tensor(&self.prompt_taps)?, tensor(rows)?);
        let mut tail: front::PromptTail = tensor(tail)?;
        let (mut a, mut p): (front::PromptActivated, front::PromptPlain) = (tensor(&room.activated)?, tensor(&room.plain)?);
        timed!(times, "prompt front", gdp_prompt_front, (&mut *device, &w, &t, &r, &mut tail, &mut a, &mut p));

        self.prepare(device, room, ends, times).await?;
        self.recur(device, room, memory, pair, 0, times).await?;
        self.back(device, room, out, times).await?;
        if !ends.into_iter().any(within) {
            return Ok(None);
        }

        // The front once more, with the prompts' last tokens where a tail comes from: the last of the 128.
        const ROW: usize = HIDDEN * 2;
        let ending = || (0..2).filter(|&p| within(ends[p]));
        // Of prompt `p`: its rows here among its last four, and where they go.
        let spans = |p: usize| (ends[p].saturating_sub(WINDOW), ends[p].min(WINDOW));
        let mut moved = vec![0u8; ending().map(|p| spans(p).1 * ROW).sum()];
        let from = ending().map(|p| (rows, (p * TOKENS + spans(p).0) * ROW..(p * TOKENS + ends[p]) * ROW)).collect();
        fetch(device, from, &mut moved).await?;
        let (mut left, mut parts) = (&moved[..], Vec::new());
        for p in ending() {
            let (own, rest) = left.split_at(spans(p).1 * ROW);
            parts.push(((p + 1) * TOKENS * ROW - own.len(), own));
            left = rest;
        }
        put(device, &room.last, &parts).await?;
        let r: front::PromptRows = tensor(&room.last)?;
        let mut ended: front::PromptTail = tensor(&room.ended)?;
        let (mut a, mut p): (front::PromptActivated, front::PromptPlain) = (tensor(&room.activated)?, tensor(&room.plain)?);
        timed!(times, "prompt end", gdp_prompt_front, (&mut *device, &w, &t, &r, &mut ended, &mut a, &mut p));
        let mut ended = read(device, &room.ended).await?;
        for p in ending().filter(|&p| ends[p] < WINDOW) {
            for part in 0..PARTS {
                let at = |token: usize| ((part * 2 + p) * WINDOW + token) * COLS * 4;
                let kept = WINDOW - ends[p];
                ended[at(0)..at(kept)].copy_from_slice(&before[at(ends[p])..at(WINDOW)]);
            }
        }
        Ok(Some(ended))
    }
}

/// Tokens of a tail.
const WINDOW: usize = 4;

/// Writes `parts`, each from its byte on, into `buffer`.
pub(super) async fn put(device: &mut Device, buffer: &HbmBuffer, parts: &[(usize, &[u8])]) -> io::Result<()> {
    let places = parts.iter().map(|&(at, bytes)| buffer.alias(at..at + bytes.len()).map_err(other));
    let mut places = places.collect::<io::Result<Vec<_>>>()?;
    let mut pairs = Vec::with_capacity(parts.len());
    for (place, (_, bytes)) in places.iter_mut().zip(parts) {
        pairs.push((*bytes, place.slice_mut(0, ..).map_err(other)?));
    }
    device.pdma.to_hbm(pairs).await.map_err(other)
}

/// Sets the gates of all tokens from `ends` on so that they leave the state as it is: decays of 1 and betas of 0.
async fn stand_still(device: &mut Device, gates: &HbmBuffer, ends: [usize; 2]) -> io::Result<()> {
    // `[prompt, head, block of 8 tokens, row, sub-step]`: row 0 the decays, row 1 the betas, two that nobody reads; three
    // sub-steps a token.
    const STEPS: usize = 24;
    const ROW: usize = STEPS * 4;
    const BLOCKS: usize = TOKENS / 8;
    let block: Vec<u8> = le((0..4 * STEPS).map(|at| if at < STEPS { 1f32 } else { 0.0 }));
    let still = block.repeat(HEADS * BLOCKS);
    let mut parts = Vec::new();
    for (prompt, end) in ends.into_iter().enumerate().filter(|&(_, end)| end < TOKENS) {
        let at = |head: usize, block: usize| ((prompt * HEADS + head) * BLOCKS + block) * 4 * ROW;
        if end == 0 {
            parts.push((at(0, 0), &still[..]));
            continue;
        }
        // The block it ends in, from its next sub-step on, and those behind.
        let (partial, first) = (end / 8, 3 * (end % 8) * 4);
        for head in 0..HEADS {
            for row in [0, ROW] {
                parts.push((at(head, partial) + row + first, &still[row + first..row + ROW]));
            }
            if partial + 1 < BLOCKS {
                parts.push((at(head, partial + 1), &still[..(BLOCKS - 1 - partial) * 4 * ROW]));
            }
        }
    }
    put(device, gates, &parts).await
}

/// One text's 512 tokens (NEMO_GDP), 128 at a time as [`Gdp::read`] takes them and 256 at a time as [`Gdp::read_lone`],
/// from a state and tail of 256 tokens before: the rows, the state and the tail. The control: with other first tokens.
pub async fn check_lone(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const PAIR_AT: usize = 3;
    const HALF: usize = TOKENS * HIDDEN * 2;
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let room = Room::new(device).await?;
    // Six times 128 rows of the text; then four that stand in the second place, and one for the control.
    let rows = random_rows(11 * TOKENS);
    let half = |at: usize| &rows[at * HALF..][..HALF];
    let (mut left, mut report) = (Vec::new(), Vec::new());
    for way in 0..3 {
        let memory = Memory::empty(device).await?;
        let (tail, out) = (empty_tail(device).await?, alloc(device, 2 * HALF)?);
        let (mut got, mut us) = (Vec::new(), 0.0);
        for at in 0..2 {
            let first = if way == 2 && at == 0 { 10 } else { at };
            let part = upload(device, [half(first), half(6 + at)].concat()).await?;
            gdp.read(device, &room, &memory, PAIR_AT, &tail, &part, &out, &mut Times::new()).await?;
        }
        for group in 0..2 {
            let mut times = Times::new();
            if way == 0 {
                for at in [2 + 2 * group, 3 + 2 * group] {
                    let part = upload(device, [half(at), half(4 + at)].concat()).await?;
                    gdp.read(device, &room, &memory, PAIR_AT, &tail, &part, &out, &mut times).await?;
                    got.extend_from_slice(&read(device, &out).await?[..HALF]);
                }
            } else {
                let part = upload(device, [half(2 + 2 * group), half(3 + 2 * group)].concat()).await?;
                gdp.read_lone(device, &room, &memory, PAIR_AT, &tail, &part, &out, &mut times).await?;
                got.extend(read(device, &out).await?);
            }
            us = times.spans.iter().map(|(_, us)| us).sum();
        }
        let state = read(device, &pair_state(&memory, PAIR_AT)?).await?[..STATE].to_vec();
        left.push([got, state, one_tail(&read(device, &tail).await?, 0)]);
        report.push((format!("us for 256 tokens, {}", ["128 at a time", "at once", "at once, control"][way]), us));
    }
    for (what, at) in [("rows", 0), ("state", 1), ("tail", 2)] {
        let differ = |way: usize| left[0][at].iter().zip(&left[way][at]).filter(|(a, b)| a != b).count() as f64;
        report.push((format!("{what}: bytes that differ"), differ(1)));
        report.push((format!("{what}: bytes that are not 0"), left[1][at].iter().filter(|&&byte| byte != 0).count() as f64));
        report.push((format!("{what}: control, bytes that differ (the tail none, the others many)"), differ(2)));
    }
    Ok(report)
}

/// Prompts that end within a group (NEMO_GDP): 128 random rows and then `ends` more, behind them other random rows, against
/// the decode step a token at a time: the states, the next token, and the states with other rows behind.
pub async fn check_ends(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const PAIR_AT: usize = 3;
    let run = HIDDEN * 2;
    let rows = random_rows(6 * TOKENS);
    // Of prompt `p`: its tokens, 256; then two times 128 rows to stand behind either.
    let row = |p: usize, token: usize| &rows[(p * 2 * TOKENS + token) * run..][..run];
    let other_rows = |which: usize, at: usize| &rows[((4 + which) * TOKENS + at) * run..][..run];
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let (step_room, room) = (block::Room::new(device)?, Room::new(device).await?);
    let (step_out, out) = (alloc(device, 16 * run)?, alloc(device, 2 * TOKENS * run)?);
    let to_floats = |bytes: &[u8]| -> Vec<f32> { bytes.chunks_exact(2).map(|b| bf16::from_le_bytes(b).to_f32()).collect() };
    let rms = |got: &[f32], want: &[f32]| -> f64 {
        let sum = |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>();
        let off = sum(&mut got.iter().zip(want).map(|(got, want)| f64::from(*got) - f64::from(*want)));
        (off / sum(&mut want.iter().map(|want| f64::from(*want)))).sqrt()
    };
    let mut report = Vec::new();
    for ends in [[57, 3], [1, 128], [127, 0], [8, 2], [64, 121]] {
        // A step of the prompts whose token `at` it is.
        let users = |at: [Option<usize>; 2]| {
            let mut users = vec![0u8; 16 * run];
            for (p, token) in at.into_iter().enumerate() {
                if let Some(token) = token {
                    users[(2 * PAIR_AT + p) * run..][..run].copy_from_slice(row(p, token));
                }
            }
            users
        };
        // Each prompt alone, since a step moves everybody: its state after its last token, and its next token's row.
        let mut want = Vec::new();
        for p in 0..2 {
            let slow = Memory::empty(device).await?;
            let mut state = Vec::new();
            for token in 0..=TOKENS + ends[p] {
                if token == TOKENS + ends[p] {
                    state = floats(&read(device, &pair_state(&slow, PAIR_AT)?).await?)[p * PAIR / 8..][..PAIR / 8].to_vec();
                }
                let mut at = [None; 2];
                at[p] = Some(if token == TOKENS + ends[p] { 2 * TOKENS - 1 } else { token });
                let users = upload(device, users(at)).await?;
                gdp.run(device, &step_room, &slow, &users, &step_out, &mut Times::new()).await?;
            }
            let next = to_floats(&read(device, &step_out).await?)[(2 * PAIR_AT + p) * HIDDEN..][..HIDDEN].to_vec();
            want.push((state, next));
        }
        let mut states = Vec::new();
        for behind in 0..2 {
            let mut fast = Memory::empty(device).await?;
            let tail = empty_tail(device).await?;
            let mut ended = None;
            for (group, ends) in [[TOKENS; 2], ends].into_iter().enumerate() {
                let mut part = Vec::new();
                for (p, t) in (0..2).flat_map(|p| (0..TOKENS).map(move |t| (p, t))) {
                    part.extend_from_slice(if t < ends[p] { row(p, group * TOKENS + t) } else { other_rows(behind, t) });
                }
                let part = upload(device, part).await?;
                if group == 1 && ends.contains(&0) {
                    // The caller's: a prompt that ended with the group before has its tail from then.
                    ended = Some(read(device, &tail).await?);
                }
                let own = gdp.read_until(device, &room, &fast, PAIR_AT, &tail, &part, &out, ends, &mut Times::queued()).await?;
                let left = read(device, &tail).await?;
                if group == 1 {
                    let mut decode = read(device, &fast.tail).await?;
                    for (p, end) in ends.into_iter().enumerate() {
                        let from = match end {
                            0 => ended.as_ref(),
                            TOKENS => Some(&left),
                            _ => own.as_ref(),
                        };
                        let from = from.ok_or_else(|| io::Error::other("no tail"))?;
                        decode_tail(Some((from, p)), &mut decode, 2 * PAIR_AT + p);
                    }
                    fast.tail = upload(device, decode).await?;
                }
            }
            let state = read(device, &pair_state(&fast, PAIR_AT)?).await?;
            let both = floats(&state);
            states.push(state);
            let next = upload(device, users([Some(2 * TOKENS - 1); 2])).await?;
            gdp.run(device, &step_room, &fast, &next, &step_out, &mut Times::new()).await?;
            let next = to_floats(&read(device, &step_out).await?);
            for p in 0..2 {
                let what = format!("ends {ends:?}, rows behind {behind}, prompt {p}");
                report.push((format!("{what}: state, rms error over rms"), rms(&both[p * PAIR / 8..][..PAIR / 8], &want[p].0)));
                report.push((format!("{what}: next token, rms error over rms"), rms(&next[(2 * PAIR_AT + p) * HIDDEN..][..HIDDEN], &want[p].1)));
            }
        }
        let differ = states[0].iter().zip(&states[1]).filter(|(a, b)| a != b).count();
        report.push((format!("ends {ends:?}: bytes of the states that the rows behind change"), differ as f64));
        report.push((format!("ends {ends:?}: control, prompt 0 against prompt 1 (must be large)"), rms(&want[0].1, &want[1].1)));
    }
    Ok(report)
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
    let (keys, queries) = (of(read(device, &self::two(&room.made.keys, 0)?).await?), of(read(device, &self::two(&room.made.queries, 0)?).await?));
    let (gates, made) = (of(read(device, &room.made.gates).await?), of(read(device, &self::two(&room.coefs, 0)?).await?));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Pseudo-random bytes, the same on every run.
    fn random(bytes: usize) -> Vec<u8> {
        let mut seed = 0x5855_5f53_4352_4544u64;
        (0..bytes).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed as u8 }).collect()
    }

    #[test]
    fn put_tail_leaves_the_other_prompt() {
        let tails = random(TAIL);
        for which in 0..2 {
            let (one, other) = (one_tail(&tails, which), one_tail(&tails, 1 - which));
            let mut both = tails.clone();
            put_tail(&mut both, &one, which);
            assert_eq!(one_tail(&both, which), one);
            assert_eq!(one_tail(&both, 1 - which), other);
        }
        let one = random(ONE);
        let mut zeros = vec![0; TAIL];
        put_tail(&mut zeros, &one, 0);
        assert_eq!(first_tail(&one), zeros);
    }
}
