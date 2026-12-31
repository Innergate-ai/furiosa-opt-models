//! Checks of the recurrence's ends split over two chips (innergate, 2026-12-31): `gdp_prompt_front_half` and
//! `gdp_prompt_back_half`, half of the heads and four prompts, against the whole kernels with two prompts at a time. Real
//! weights of block 0 (NEMO_GDP). What lies between the ends needs no kernel of its own: a pair of prompts takes the
//! place of a head group.

use super::mistral5_gdp_block::{self as block, Gdp, Times, alloc, front_tables, le, timed, upload};
use super::mistral5_gdp_prompt::{self as front, gdp_prompt_front, gdp_prompt_front_half, random_rows};
use super::mistral5_gdp_prompt_back::{self as back, gdp_prompt_back, gdp_prompt_back_half};
use super::mistral5_layer::{floats, halves, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use std::io;

/// Tokens of a prompt a launch, a row's bytes, prompts.
const TOKENS: usize = 128;
const RUN: usize = 3072 * 2;
const PROMPTS: usize = 4;

/// Piece `group` of the two along the axis below `outer` others.
fn piece(bytes: &[u8], outer: usize, group: usize) -> Vec<u8> {
    let size = bytes.len() / outer / 2;
    bytes.chunks_exact(2 * size).flat_map(|both| &both[group * size..][..size]).copied().collect()
}

fn differ(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| a != b).count() as f64
}

/// What differs, and the third launch's microseconds.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let mut report = Vec::new();

    // --- the front, two launches one after the other ---
    let (weights, taps, _) = front_tables(&block::bytes)?;
    let taps = le(floats(&taps).into_iter().step_by(8).collect::<Vec<f32>>());
    // [launch, prompt, token]
    let rows = random_rows(2 * PROMPTS * TOKENS);
    let pair = TOKENS * 2 * RUN;
    let (all, few) = (512 * 256 * 40 * 4, 512 * 256 * 8 * 4);
    let tail = 512 * 2 * 4 * 40 * 4;
    // [pair][activated, plain, tail] of the second launch
    let mut want = Vec::new();
    let mut us = Vec::new();
    {
        let (weights, taps) = (upload(device, weights.clone()).await?, upload(device, taps.clone()).await?);
        for at in 0..2 {
            let (a, p, t) = (alloc(device, all)?, alloc(device, few)?, upload(device, vec![0; tail]).await?);
            for launch in 0..2 {
                let rows = upload(device, rows[(launch * 2 + at) * pair..][..pair].to_vec()).await?;
                let (w, c, r): (front::Weights, front::PromptTaps, front::PromptRows) = (tensor(&weights)?, tensor(&taps)?, tensor(&rows)?);
                let (mut t, mut a, mut p): (front::PromptTail, front::PromptActivated, front::PromptPlain) =
                    (tensor(&t)?, tensor(&a)?, tensor(&p)?);
                let mut times = Times::new();
                timed!(times, "front", gdp_prompt_front, (&mut *device, &w, &c, &r, &mut t, &mut a, &mut p));
                us.push(times.spans[0].1);
            }
            want.push([read(device, &a).await?, read(device, &p).await?, read(device, &t).await?]);
        }
    }
    report.push(("front us, all heads, 2 prompts".to_string(), us[3]));
    for group in 0..2 {
        let weights = upload(device, piece(&weights, 1, group)).await?;
        let taps = upload(device, piece(&taps, 1, group).repeat(2)).await?;
        let (a, p, t) = (alloc(device, all)?, alloc(device, few)?, upload(device, vec![0; tail]).await?);
        let mut us = 0.0;
        for launch in 0..2 {
            let rows = upload(device, rows[launch * 2 * pair..][..2 * pair].to_vec()).await?;
            let (w, c, r): (front::HalfWeights, front::PromptTaps, front::FourPrompts) = (tensor(&weights)?, tensor(&taps)?, tensor(&rows)?);
            let (mut t, mut a, mut p): (front::PromptTail, front::PromptActivated, front::PromptPlain) =
                (tensor(&t)?, tensor(&a)?, tensor(&p)?);
            let mut times = Times::new();
            timed!(times, "front", gdp_prompt_front_half, (&mut *device, &w, &c, &r, &mut t, &mut a, &mut p));
            us = times.spans[0].1;
        }
        let got = [read(device, &a).await?, read(device, &p).await?, read(device, &t).await?];
        let (mut wrong, mut control) = ([0.0; 3], 0.0);
        for at in 0..2 {
            for (kind, got) in got.iter().enumerate() {
                let got = piece(got, 1, at);
                wrong[kind] += differ(&got, &piece(&want[at][kind], 1, group));
                control += differ(&got, &piece(&want[1 - at][kind], 1, group));
            }
        }
        for (name, wrong) in ["activated", "plain", "tail"].into_iter().zip(wrong) {
            report.push((format!("front, heads {group}: {name} values that differ"), wrong));
        }
        report.push((format!("front, heads {group}: control, the other pair's (must be many)"), control));
        report.push((format!("front us, heads {group}, 4 prompts"), us));
    }

    // --- the back: the halves' sum against the whole ---
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let (norm, wo) = (read(device, &gdp.norm).await?, read(device, &gdp.wo).await?);
    // [pair][prompt, head group, head, chunk, token, value]
    let size = 2 * 24 * 8 * TOKENS * 8;
    let random = floats_of(&random_rows((4 * size).div_ceil(3072)));
    let part = |kind: usize, at: usize| le(random[(kind * 2 + at) * size..][..size].to_vec());
    let mut want: Vec<Vec<f32>> = Vec::new();
    for at in 0..2 {
        let (o, z, out) = (upload(device, part(0, at)).await?, upload(device, part(1, at)).await?, alloc(device, pair)?);
        for launch in 0..3 {
            let (o, z, n, w): (back::BlockOut, back::BlockOut, back::Norm, back::Weights) =
                (tensor(&o)?, tensor(&z)?, tensor(&gdp.norm)?, tensor(&gdp.wo)?);
            let mut out: back::PromptOut = tensor(&out)?;
            let mut times = Times::new();
            timed!(times, "back", gdp_prompt_back, (&mut *device, &o, &z, &n, &w, &mut out));
            if (at, launch) == (1, 2) {
                report.push(("back us, all heads, 2 prompts".to_string(), times.spans[0].1));
            }
        }
        want.push(floats_of(&read(device, &out).await?));
    }
    let mut sums = vec![0f32; 2 * pair / 2];
    for group in 0..2 {
        // [prompt, pair, ...] of this head group
        let mixed = |kind: usize| -> Vec<u8> {
            let of: Vec<Vec<u8>> = (0..2).map(|at| piece(&part(kind, at), 2, group)).collect();
            let half = of[0].len() / 2;
            (0..2).flat_map(|prompt| of.iter().flat_map(move |of| &of[prompt * half..][..half])).copied().collect()
        };
        let (o, z) = (upload(device, mixed(0)).await?, upload(device, mixed(1)).await?);
        let norm = upload(device, piece(&norm, 1, group).repeat(2)).await?;
        let wo = upload(device, piece(&wo, 3072, group)).await?;
        let out = alloc(device, 2 * pair)?;
        for launch in 0..3 {
            let (o, z, n, w): (back::BlockOut, back::BlockOut, back::Norm, back::HalfWeights) =
                (tensor(&o)?, tensor(&z)?, tensor(&norm)?, tensor(&wo)?);
            let mut out: back::HalfOut = tensor(&out)?;
            let mut times = Times::new();
            timed!(times, "back", gdp_prompt_back_half, (&mut *device, &o, &z, &n, &w, &mut out));
            if launch == 2 {
                report.push((format!("back us, heads {group}, 4 prompts"), times.spans[0].1));
            }
        }
        sums.iter_mut().zip(floats_of(&read(device, &out).await?)).for_each(|(sum, half)| *sum += half);
    }
    let want = want.concat();
    let rms = (want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    let far = |shift: usize| {
        sums.iter().enumerate().fold(0f64, |most, (i, sum)| {
            let off = f64::from(sum - want[(i + shift) % want.len()]).abs();
            if off.is_nan() { f64::INFINITY } else { most.max(off) }
        }) / rms
    };
    report.push(("back, both halves' sum: largest error over rms".to_string(), far(0)));
    report.push(("back, control, the other pair's (must be large)".to_string(), far(want.len() / 2)));
    Ok(report)
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    halves(bytes).into_iter().map(|value| value.to_f32()).collect()
}
