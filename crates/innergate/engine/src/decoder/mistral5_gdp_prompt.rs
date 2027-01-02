//! NemoChonk (Mistral 5)'s front of the recurrence for prompts (innergate, 2026-12-30): `mistral5_gdp_front` for 128
//! tokens of two prompts in one launch, over the same weights.
//!
//! Eight outputs' weights a slice wait in the registers while all 256 rows stream past (`mistral5_stream.rs`), five times
//! for a slice's 40 outputs, the next eight outputs' weights loading meanwhile. A slice's outputs of all tokens lie token by token
//! behind the four before them, 160 bytes a token, so a tap of the convolution is a pass over the same memory from
//! another token on.

use super::mistral5_gdp_block::{Times, alloc, front_tables, le, timed, upload};
use super::mistral5_gdp_front::{self as front, gdp_front16};
use super::mistral5_layer::{floats, read};
use super::qwen4_arena::tensor;
use super::mistral5_stream::{Lane, Lanes, lanes_of_eights, Once, rounded};
use furiosa_opt_std::prelude::*;
use std::io;

axes![Half = 2, Quad = 4, Sub = 64, Col = 40, In = 3072, Two = 2, Blk = 16, Tok = 8, Tap = 4, Win = 132, Side = 2, Fifth = 5];

type Chip = m![1];
type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Quad, Sub], E>;
type Lines = Dm<f32, m![Two, Blk, Tok, Col]>;

/// [`front::Weights`].
pub type Weights = HbmTensor<f8e4m3, Chip, m![Half, Quad, Sub, Col, In]>;
/// A head group's weights, and the rows of two pairs of prompts.
pub type HalfWeights = HbmTensor<f8e4m3, Chip, m![Quad, Sub, Col, In]>;
pub type FourPrompts = HbmTensor<bf16, Chip, m![Half, Two, Blk, Tok, In]>;
/// The convolution's taps, tap 3 for the current token.
pub type PromptTaps = HbmTensor<f32, Chip, m![Half, Quad, Sub, Tap, Col]>;
/// The normed rows, 128 tokens of a prompt, then of the other.
pub type PromptRows = HbmTensor<bf16, Chip, m![Two, Blk, Tok, In]>;
/// The outputs before the convolution of the four tokens before these; the first is not used, but the compiler splits
/// four from the 132 of a window, not three.
pub type PromptTail = HbmTensor<f32, Chip, m![Half, Quad, Sub, Two, Win = 4, Col]>;
/// Every output after SiLU.
pub type PromptActivated = HbmTensor<f32, Chip, m![Half, Quad, Sub, Two, Blk, Tok, Col]>;
/// The last block without SiLU: d and b.
pub type PromptPlain = HbmTensor<f32, Chip, m![Half, Quad, Sub, Two, Blk, Tok, Col % 8]>;

/// Where the rows wait: 24 KB a slice.
pub(super) type Spread = DmTensor<bf16, Chip, m![Half], m![Quad, In / 16 % 64], m![Two, Blk, Tok, In / 1024, In % 16]>;

/// Every row over 64 slices, once each quarter of a cluster. The load brings each row to a cluster once, a slice taking
/// one of four blocks; copies made by the load read the memory again for every slice, 158k cycles.
pub(super) fn spread(device: &mut Device, rows: &PromptRows) -> Spread {
    let once: DmTensor<bf16, Chip, m![Half], m![Blk % 4, In / 16 % 64], m![Two, Blk / 4, Tok, In / 1024, In % 16]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(once.view())
        .fetch::<m![Two, Blk / 4, Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, In / 16 % 64], m![Two, Blk / 4, Tok, In / 1024, Blk % 4]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 64,
        })
        .collect::<m![Two, Blk / 4, Tok, In / 1024, Blk % 4], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// Every slice's weights of its outputs `8 part ..`.
fn eight_weights(device: &mut Device, weights: &Weights, part: usize) -> Dm<f8e4m3, m![Col % 8, In]> {
    weights
        .view()
        .tile::<m![Col / 8], 1, m![Half, Quad, Sub, 1 # 5, Col % 8, In]>(part)
        .to_dm(&mut device.tdma)
}

/// The same of a head group's weights, for both clusters.
fn eight_of_half(device: &mut Device, weights: &HalfWeights, part: usize) -> Dm<f8e4m3, m![Col % 8, In]> {
    weights.view().tile::<m![Col / 8], 1, m![Quad, Sub, 1 # 5, Col % 8, In]>(part).to_dm(&mut device.tdma)
}

/// They go into the registers. The axis changes its name here and not at the load: commands go out in order, and a new
/// name waits for the load, so the pass between them would too.
fn hold(device: &mut Device, weights: &Dm<f8e4m3, m![Col % 8, In]>) -> Lanes {
    // SAFETY: eight outputs are eight lanes.
    lanes_of_eights(device, unsafe { weights.view().reshape::<Chip, m![Half], m![Quad, Sub], m![Lane, In]>() })
}

/// Eight of every token's outputs behind the four tokens before them.
fn behind(
    device: &mut Device,
    x: &Dm<bf16, m![Two, Blk, Tok, Lane]>,
    window: &mut Dm<f32, m![Two, Win, Col]>,
    part: usize,
) {
    let after = window.view_mut().tile::<m![Win], 128, m![Two, Win = 128 #{!} 132, Col]>(4);
    // SAFETY: 128 tokens are 16 blocks of 8 in order, and eight outputs eight lanes.
    let after = unsafe { after.reshape::<Chip, m![Half], m![Quad, Sub], m![Two, (Blk, Tok) #{!} 132, Fifth, Lane]>() };
    device
        .main
        .begin(x.view())
        .fetch::<m![Two, Blk, Tok], m![Lane]>()
        .fetch_cast::<f32>()
        .collect::<m![Two, Blk, Tok], m![Lane]>()
        .commit_trim::<m![Lane]>()
        .commit_view(after.tile::<m![Fifth], 1, m![Two, (Blk, Tok) #{!} 132, 1 #{!} 5, Lane]>(part));
}

/// Taps `tap` and `tap + 1` of every token.
fn two_taps(
    device: &mut Device,
    window: &Dm<f32, m![Two, Win, Col]>,
    taps: &Dm<f32, m![Tap, Col]>,
    tap: usize,
) -> Lines {
    // SAFETY: two of the taps take the names of the pass's two sides.
    let taps = unsafe {
        taps.view()
            .tile::<m![Tap], 2, m![Tap = 2 # 4, Col]>(tap)
            .reshape::<Chip, m![Half], m![Quad, Sub], m![Side # 4, Col]>()
    };
    let taps: VrfTensor<f32, Chip, m![Half], m![Quad, Sub], m![Side, Col]> = device
        .sub
        .begin(taps)
        .fetch::<m![Side, Col / 8], m![Col % 8]>()
        .collect::<m![Side, Col / 8], m![Col % 8]>()
        .to_vrf();
    let from = |at: usize| window.view().tile::<m![Win], 128, m![Two, Win = 128 # 132, Col]>(at);
    let sum: Dm<f32, m![Two, Win = 128, Col]> = device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(from(tap + 1), from(tap + 2))
        .fetch::<m![Two, Win = 128, Col / 8, Side], m![Col % 8]>()
        .collect::<m![Two, Win = 128, Col / 8, Side], m![Col % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Two, Win = 128, Col / 8, Side, Col % 8 / 4], m![Col % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &taps)
        .vector_intra_slice_reduce::<Side, m![Two, Win = 128, Col / 4], m![Col % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Two, Win = 128, Col / 8], m![Col % 8]>()
        .vector_final()
        .commit_trim::<m![Col % 8]>()
        .commit();
    // SAFETY: 128 tokens are 16 blocks of 8 in order.
    unsafe { sum.reshape() }
}

/// The last four tokens of the first place, as those before the second's: for one text whose next 128 tokens stand there.
fn follow(device: &mut Device, window: &mut Dm<f32, m![Two, Win, Col]>) {
    let last: Dm<f32, m![Win = 4, Col]> = device
        .main
        .begin(window.view().tile::<m![Two], 1, m![1 # 2, Win, Col]>(0).tile::<m![Win], 4, m![1 # 2, Win = 4 # 132, Col]>(128))
        .fetch::<m![Win = 4, Col / 8], m![Col % 8]>()
        .collect::<m![Win = 4, Col / 8], m![Col % 8]>()
        .commit_trim::<m![Col % 8]>()
        .commit();
    device
        .main
        .begin(last.view())
        .fetch::<m![Win = 4, Col / 8], m![Col % 8]>()
        .collect::<m![Win = 4, Col / 8], m![Col % 8]>()
        .commit_trim::<m![Col % 8]>()
        .commit_view(
            window
                .view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Win, Col]>(1)
                .tile::<m![Win], 4, m![1 #{!} 2, Win = 4 #{!} 132, Col]>(0),
        );
}

/// What every form of the front does; `$eight` loads eight outputs' weights. `$lone`: whether the second place goes on
/// where the first ends.
macro_rules! front {
    ($device:ident, $eight:ident, $weights:ident, $taps:ident, $rows:ident, $tail:ident, $activated:ident, $plain:ident, $lone:literal) => {
        let rows: Once = $rows.to_dm(&mut $device.tdma);
        let mut window: Dm<f32, m![Two, Win, Col]> = DmTensor::new();
        // Eight outputs at a time: the next weights load under this pass.
        let first = $eight($device, $weights, 0);
        let held = hold($device, &first);
        let next = $eight($device, $weights, 1);
        let x = rounded($device, &rows, &held, 1.0);
        drop(held);
        behind($device, &x, &mut window, 0);
        let held = hold($device, &next);
        let next = $eight($device, $weights, 2);
        let x = rounded($device, &rows, &held, 1.0);
        drop(held);
        behind($device, &x, &mut window, 1);
        let held = hold($device, &next);
        let next = $eight($device, $weights, 3);
        let x = rounded($device, &rows, &held, 1.0);
        drop(held);
        behind($device, &x, &mut window, 2);
        let held = hold($device, &next);
        let next = $eight($device, $weights, 4);
        let x = rounded($device, &rows, &held, 1.0);
        drop(held);
        behind($device, &x, &mut window, 3);
        let held = hold($device, &next);
        $tail.view().to_dm_view(
            &mut $device.tdma,
            window.view_mut().tile::<m![Win], 4, m![Two, Win = 4 #{!} 132, Col]>(0),
        );
        let taps: Dm<f32, m![Tap, Col]> = $taps.to_dm(&mut $device.tdma);
        let x = rounded($device, &rows, &held, 1.0);
        drop(held);
        behind($device, &x, &mut window, 4);
        if $lone {
            follow($device, &mut window);
        }
        let older = two_taps($device, &window, &taps, 0);
        let newer = two_taps($device, &window, &taps, 2);
        if $lone {
            window
                .view()
                .tile::<m![Two], 1, m![1 # 2, Win, Col]>(1)
                .tile::<m![Win], 4, m![1 # 2, Win = 4 # 132, Col]>(128)
                .to_hbm_view(
                    &mut $device.tdma,
                    $tail.view_mut().tile::<m![Two], 1, m![Half, Quad, Sub, 1 #{!} 2, Win = 4, Col]>(0),
                );
        } else {
            window
                .view()
                .tile::<m![Win], 4, m![Two, Win = 4 # 132, Col]>(128)
                .to_hbm_view(&mut $device.tdma, $tail.view_mut());
        }
        let mixed: Lines = $device
            .main
            .begin_interleaved::<Side, _, _, _, _, _>(older.view(), newer.view())
            .fetch::<m![Two, Blk, Tok, Col / 8, Side], m![Col % 8]>()
            .collect::<m![Two, Blk, Tok, Col / 8, Side], m![Col % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Side, m![Two, Blk, Tok, Col / 8]>()
            .vector_narrow_split::<m![Two, Blk, Tok, Col / 4], m![Col % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Two, Blk, Tok, Col / 8], m![Col % 8]>()
            .vector_final()
            .commit_trim::<m![Col % 8]>()
            .commit();
        let silu: Lines = $device
            .main
            .begin(mixed.view())
            .fetch::<m![Two, Blk, Tok, Col / 8], m![Col % 8]>()
            .collect::<m![Two, Blk, Tok, Col / 8], m![Col % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Two, Blk, Tok, Col / 4], m![Col % 4]>()
            .vector_stash()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Stash)
            .vector_widen_concat::<m![Two, Blk, Tok, Col / 8], m![Col % 8]>()
            .vector_final()
            .commit_trim::<m![Col % 8]>()
            .commit();
        let last: Dm<f32, m![Two, Blk, Tok, Col % 8]> = $device
            .main
            .begin(mixed.view().tile::<m![Col / 8], 1, m![Two, Blk, Tok, 1 # 5, Col % 8]>(4))
            .fetch::<m![Two, Blk, Tok], m![Col % 8]>()
            .collect::<m![Two, Blk, Tok], m![Col % 8]>()
            .commit_trim::<m![Col % 8]>()
            .commit();
        silu.view().to_hbm_view(&mut $device.tdma, $activated.view_mut());
        last.view().to_hbm_view(&mut $device.tdma, $plain.view_mut());
    };
}

/// The front of the recurrence for 128 tokens of two prompts.
#[device(chip = 1)]
pub fn gdp_prompt_front(
    device: &mut Device,
    weights: &Weights,
    taps: &PromptTaps,
    rows: &PromptRows,
    tail: &mut PromptTail,
    activated: &mut PromptActivated,
    plain: &mut PromptPlain,
) {
    front!(device, eight_weights, weights, taps, rows, tail, activated, plain, false);
}

/// [`gdp_prompt_front`] for 256 tokens of one text, the second 128 in the second place: what it gives for them one 128
/// after the other. Of `tail` only the first place counts, before and after.
#[device(chip = 1)]
pub fn gdp_prompt_front_lone(
    device: &mut Device,
    weights: &Weights,
    taps: &PromptTaps,
    rows: &PromptRows,
    tail: &mut PromptTail,
    activated: &mut PromptActivated,
    plain: &mut PromptPlain,
) {
    front!(device, eight_weights, weights, taps, rows, tail, activated, plain, true);
}

/// The front of 12 of the 24 heads for 128 tokens of FOUR prompts, when two chips have half of the heads each: a pair of
/// prompts takes the place of a head group, on a cluster of its own, in all that this stores, so that the kernels after
/// it take it as they are. The weights go to both clusters.
#[device(chip = 1)]
pub fn gdp_prompt_front_half(
    device: &mut Device,
    weights: &HalfWeights,
    taps: &PromptTaps,
    rows: &FourPrompts,
    tail: &mut PromptTail,
    activated: &mut PromptActivated,
    plain: &mut PromptPlain,
) {
    front!(device, eight_of_half, weights, taps, rows, tail, activated, plain, false);
}

/// `count` rows of values in -1..1, BF16.
pub(super) fn random_rows(count: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 32) % 65536) as f32 / 32768.0 - 1.0
    };
    (0..count * In::SIZE).flat_map(|_| bf16::from_f32(random()).to_bits().to_le_bytes()).collect()
}

/// Two prompts of 256 random rows over block 0's real weights (NEMO_GDP), in two launches, against `gdp_front16`
/// a token at a time with the prompts as users 0 and 9: the largest difference over the values' root mean square.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const TOKENS: usize = 256;
    const USERS: [usize; 2] = [0, 9];
    let (slices, cols, run) = (512, Col::SIZE, In::SIZE * 2);
    let (weights, taps, _) = front_tables(&super::mistral5_gdp_block::bytes)?;
    let few: Vec<f32> = floats(&taps).into_iter().step_by(8).collect();
    let weights = upload(device, weights).await?;
    let (taps, few) = (upload(device, taps).await?, upload(device, le(few)).await?);
    let rows = random_rows(2 * TOKENS);
    let row = |prompt: usize, token: usize| &rows[(prompt * TOKENS + token) * run..][..run];

    // A token at a time: [prompt][token][slice][output].
    let (all, some) = (alloc(device, slices * 16 * cols * 4)?, alloc(device, slices * 16 * 8 * 4)?);
    let tail = upload(device, vec![0; slices * 3 * 16 * cols * 2]).await?;
    let mut want: [[Vec<f32>; 2]; 2] = Default::default();
    for token in 0..TOKENS {
        let mut users = vec![0u8; 16 * run];
        (0..2).for_each(|p| users[USERS[p] * run..][..run].copy_from_slice(row(p, token)));
        let users = upload(device, users).await?;
        let (w, t, r): (front::Weights, front::Taps, front::RowsIn) = (tensor(&weights)?, tensor(&taps)?, tensor(&users)?);
        let mut tail: front::Tail = tensor(&tail)?;
        let (mut a, mut b): (front::Activated, front::Plain) = (tensor(&all)?, tensor(&some)?);
        timed!(Times::new(), "one token", gdp_front16, (&mut *device, &w, &t, &r, &mut tail, &mut a, &mut b));
        for (kind, (buffer, width)) in [(&all, cols), (&some, 8)].into_iter().enumerate() {
            let got = floats(&read(device, buffer).await?);
            for (p, user) in USERS.into_iter().enumerate() {
                (0..slices).for_each(|s| want[kind][p].extend_from_slice(&got[(s * 16 + user) * width..][..width]));
            }
        }
    }

    let (all, some) = (alloc(device, slices * 256 * cols * 4)?, alloc(device, slices * 256 * 8 * 4)?);
    let mut tail = vec![0u8; slices * 2 * 4 * cols * 4];
    let mut errors = [[0f64; 3]; 2];
    let mut us = Vec::new();
    for half in 0..TOKENS / 128 {
        let part: Vec<u8> = (0..2).flat_map(|p| (0..128).map(move |t| (p, t))).flat_map(|(p, t)| row(p, half * 128 + t)).copied().collect();
        let part = upload(device, part).await?;
        // The same tokens ten times, from the same tail; the last launch's stays.
        let before = tail.clone();
        for _ in 0..10 {
            let old = upload(device, before.clone()).await?;
            let mut times = Times::new();
            let (w, t, r): (Weights, PromptTaps, PromptRows) = (tensor(&weights)?, tensor(&few)?, tensor(&part)?);
            let mut at: PromptTail = tensor(&old)?;
            let (mut a, mut b): (PromptActivated, PromptPlain) = (tensor(&all)?, tensor(&some)?);
            timed!(times, "prompt", gdp_prompt_front, (&mut *device, &w, &t, &r, &mut at, &mut a, &mut b));
            us.push(times.spans[0].1);
            tail = read(device, &old).await?;
        }
        for (kind, (buffer, width)) in [(&all, cols), (&some, 8)].into_iter().enumerate() {
            let got = floats(&read(device, buffer).await?);
            for p in 0..2 {
                for token in 0..128 {
                    for slice in 0..slices {
                        let got = &got[((slice * 2 + p) * 128 + token) * width..][..width];
                        let of = |p: usize| &want[kind][p][((half * 128 + token) * slices + slice) * width..][..width];
                        for (at, g) in got.iter().enumerate() {
                            let (w, other) = (of(p)[at], of(1 - p)[at]);
                            let off = f64::from(g - w).abs();
                            errors[kind][0] = if off.is_nan() { f64::INFINITY } else { errors[kind][0].max(off) };
                            errors[kind][1] += f64::from(w).powi(2);
                            errors[kind][2] = errors[kind][2].max(f64::from(g - other).abs());
                        }
                    }
                }
            }
        }
    }
    us.remove(0);
    us.sort_by(f64::total_cmp);
    let mut report = Vec::new();
    for (name, width, [worst, squares, control]) in [("after SiLU", cols, errors[0]), ("d and b", 8, errors[1])] {
        let rms = (squares / (2 * TOKENS * slices * width) as f64).sqrt();
        report.push((format!("prompt front, {name}: largest error over rms"), worst / rms));
        report.push((format!("prompt front, {name}: control, the other prompt's (must be large)"), control / rms));
    }
    report.push(("prompt front us, 2 x 128 tokens".into(), us[us.len() / 2]));
    Ok(report)
}
