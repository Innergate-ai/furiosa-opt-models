//! NemoChonk (Mistral 5)'s MoE block on real weights (innergate, 2026-12-29): router front, choice, experts, shared
//! expert and end of the layer chained for 16 users, every step against the original model's saved values.
//!
//! The case comes from `furiosa/nemochonk/tools/layer_case.py` of our kernels repository, in the folder NEMO_LAYER.

use super::mistral5_blocks::{self, BLOCK_ROWS, Blocks, EXPERTS, LAUNCH_BLOCKS, MAX_BLOCKS, PICKS, ROWS};
use super::mistral5_experts::{self as experts, experts16x1, experts16x2, experts16x4, lay, offsets, put};
use super::mistral5_front::{self as front, front16};
use super::mistral5_join::{self as join, join16};
use super::mistral5_route::{self as route, route10_rows16};
use super::mistral5_shared::{self as shared, shared16};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};
use std::io;
use std::time::Instant;

const HIDDEN: usize = 3072;
const LATENT: usize = 768;
const MID: usize = 4096;
/// An expert's slices, and its middle values a slice.
const PARTS: usize = 32;
const PIECE: usize = MID / PARTS * LATENT;
/// Blocks a pass, passes a launch.
const PASS_BLOCKS: usize = 16;
const PASSES: usize = LAUNCH_BLOCKS / PASS_BLOCKS;
const PLACES: usize = PASSES * BLOCK_ROWS;

/// The bytes of 16 rows' picks, one value in 8.
const CHOICE: usize = ROWS * PICKS * 32;
/// A pass's tables: the offsets of its codes, scales, gains (a slice each) and rows, 256-byte steps; then a launch's:
/// four passes and the weights of the places.
const PASS_TABLES: usize = 256 + 256 + PASS_BLOCKS * PARTS * 4 + PASS_BLOCKS * BLOCK_ROWS * 4;
const LAUNCH_TABLES: usize = PASSES * PASS_TABLES + PASS_BLOCKS * ROWS * PLACES * 2;

/// The tables of every launch, for one transfer.
fn tables(blocks: &Blocks, shares: &[f32], out: &mut Vec<u8>) {
    out.clear();
    out.resize(blocks.launches * LAUNCH_TABLES, 0);
    let codes = PARTS * PIECE / 2;
    let mut put = |at: usize, value: usize| out[at..at + 4].copy_from_slice(&(value as i32).to_le_bytes());
    for i in 0..blocks.launches * LAUNCH_BLOCKS {
        let (l, p, b) = (i / LAUNCH_BLOCKS, i % LAUNCH_BLOCKS / PASS_BLOCKS, i % PASS_BLOCKS);
        let at = l * LAUNCH_TABLES + p * PASS_TABLES;
        let e = usize::from(blocks.expert[i]);
        put(at + b * 4, e * codes);
        put(at + 256 + b * 4, e * codes / 8);
        (0..PARTS).for_each(|part| put(at + 512 + (b * PARTS + part) * 4, e * 64));
        for (place, &row) in blocks.row[i].iter().enumerate() {
            let at = at + 512 + PASS_BLOCKS * PARTS * 4 + (b * BLOCK_ROWS + place) * 4;
            put(at, usize::from(row) * LATENT * 2);
        }
    }
    for (row, places) in blocks.place.iter().enumerate() {
        for (pick, &place) in places.iter().enumerate() {
            let (i, inside) = (usize::from(place) / BLOCK_ROWS, usize::from(place) % BLOCK_ROWS);
            let inside = i % LAUNCH_BLOCKS / PASS_BLOCKS * BLOCK_ROWS + inside;
            let at = i / LAUNCH_BLOCKS * LAUNCH_TABLES
                + PASSES * PASS_TABLES
                + ((i % PASS_BLOCKS * ROWS + row) * PLACES + inside) * 2;
            out[at..at + 2].copy_from_slice(&bf16::from_f32(shares[row * PICKS + pick]).to_bits().to_le_bytes());
        }
    }
}

pub(super) fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

fn bytes(name: &str) -> io::Result<Vec<u8>> {
    let folder = std::env::var("NEMO_LAYER").map_err(|_| io::Error::other("NEMO_LAYER names no folder"))?;
    let path = std::path::Path::new(&folder).join(name);
    std::fs::read(&path).map_err(|e| io::Error::other(format!("{}: {e}", path.display())))
}
pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}
fn ints(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}
pub(super) fn halves(bytes: &[u8]) -> Vec<bf16> {
    bytes.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect()
}

/// The checkpoint's picked experts at their places in a bank of 512, the others 0: one matrix's codes and scales.
fn bank(codes: &str, scales: &str, picked: &[i32], run: [usize; 2]) -> io::Result<(Vec<f4e2m1>, Vec<f8e4m3>)> {
    let (codes, scales) = (bytes(codes)?, bytes(scales)?);
    let size = PARTS * PIECE;
    assert_eq!((codes.len(), scales.len()), (picked.len() * size / 2, picked.len() * size / 16));
    let mut all = vec![f4e2m1::from_bits(0); EXPERTS * size];
    let mut all_scales = vec![f8e4m3::from_f32(0.0); EXPERTS * size / 16];
    for ((&e, codes), scales) in picked.iter().zip(codes.chunks_exact(size / 2)).zip(scales.chunks_exact(size / 16)) {
        let e = e as usize;
        let values: Vec<f4e2m1> = codes.iter().flat_map(|b| [f4e2m1::from_bits(b & 15), f4e2m1::from_bits(b >> 4)]).collect();
        all[e * size..][..size].copy_from_slice(&lay(&values, PIECE, run[0]));
        let values: Vec<f8e4m3> = scales.iter().map(|&b| f8e4m3::from_le_bytes(&[b])).collect();
        all_scales[e * size / 16..][..size / 16].copy_from_slice(&lay(&values, PIECE / 16, run[1]));
    }
    Ok((all, all_scales))
}

pub(super) async fn read(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0u8; buffer.size()];
    buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
    Ok(bytes)
}

/// The error of `got` against `want`, rows of `width`: a row's root mean square error over its root mean square, and
/// its largest error over the same; the worst row of each.
pub(super) fn compare(report: &mut Vec<(String, f64)>, name: &str, got: &[f32], want: &[f32], width: usize) {
    assert_eq!(got.len(), want.len(), "{name}");
    let (mut worst, mut largest) = (0f64, 0f64);
    for (got, want) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let mean = |sum: f64| (sum / width as f64).sqrt();
        let rms = mean(want.iter().map(|&w| f64::from(w).powi(2)).sum());
        let errors = || got.iter().zip(want).map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs());
        // A NaN counts as wrong.
        let whole = mean(errors().map(|e| e * e).sum()) / rms;
        worst = if whole.is_nan() { f64::INFINITY } else { worst.max(whole) };
        largest = errors().fold(largest, |a, e| if e.is_nan() { f64::INFINITY } else { a.max(e / rms) });
    }
    report.push((format!("layer {name}: worst user's rms error over rms"), worst));
    report.push((format!("layer {name}: largest error over rms"), largest));
}

/// The layer twice; the second time's values and microseconds.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let picked = ints(&bytes("experts.i32")?);
    // --- the weights ---
    let gate: front::GateW = put(device, front::lay(&halves(&bytes("gate.bf16")?), 16)).await?;
    let down: front::DownW = put(device, front::lay(&halves(&bytes("down.bf16")?), 24)).await?;
    let bias: route::RouteBias = put(device, floats(&bytes("bias.f32")?).repeat(ROWS)).await?;
    let ranks: route::RouteRanks =
        put(device, (0..ROWS).flat_map(|_| (0..EXPERTS as i32).rev()).collect::<Vec<i32>>()).await?;
    let (codes1, scales1) = bank("c1.f4", "s1.f8", &picked, [8 * LATENT, 64 * LATENT / 16])?;
    let (codes2, scales2) = bank("c2.f4", "s2.f8", &picked, [64 * MID / PARTS, 384 * MID / PARTS / 16])?;
    let w1: experts::W1Codes = put(device, codes1).await?;
    let s1: experts::W1Scales = put(device, scales1).await?;
    let w2: experts::W2Codes = put(device, codes2).await?;
    let s2: experts::W2Scales = put(device, scales2).await?;
    let mut gains = vec![0f32; EXPERTS * 16];
    for (&e, pair) in picked.iter().zip(floats(&bytes("gains.f32")?).chunks_exact(2)) {
        gains[e as usize * 16..][..8].fill(pair[0]);
        gains[e as usize * 16 + 8..][..8].fill(pair[1]);
    }
    let gains: experts::Gains = put(device, gains).await?;
    let shared_w1: shared::W1 = put(device, halves(&bytes("w1.bf16")?)).await?;
    // [out, mid] in the file, [mid / 8, out, mid % 8] on the chip.
    let w2_file = halves(&bytes("w2.bf16")?);
    let mut grouped = Vec::with_capacity(w2_file.len());
    for m in (0..MID).step_by(8) {
        w2_file.chunks_exact(MID).for_each(|out| grouped.extend_from_slice(&out[m..m + 8]));
    }
    let shared_w2: shared::W2 = put(device, grouped).await?;
    let norm: join::Norm = put(device, halves(&bytes("norm.bf16")?).repeat(ROWS)).await?;
    let up: join::UpWeights = put(device, halves(&bytes("up.bf16")?)).await?;
    // --- the inputs, and what goes from kernel to kernel ---
    let r: front::RowsIn = put(device, halves(&bytes("r.bf16")?)).await?;
    let f: shared::RowsIn = put(device, halves(&bytes("f.bf16")?)).await?;
    let alloc = |device: &mut Device, size: usize| HbmBuffer::alloc(device, size).map_err(other);
    let logits = alloc(device, ROWS * EXPERTS * 4)?;
    let latent = alloc(device, ROWS * LATENT * 2)?;
    // The picks and their weights behind each other: one read.
    let choice = alloc(device, 2 * CHOICE)?;
    let picks = choice.alias(..CHOICE).map_err(other)?;
    let weights = choice.alias(CHOICE..).map_err(other)?;
    let shared_out = alloc(device, ROWS * HIDDEN * 4)?;
    let scratch = alloc(device, 2 * ROWS * HIDDEN * 4)?;
    let out = alloc(device, ROWS * HIDDEN * 2)?;
    let partial = PASS_BLOCKS * ROWS * LATENT;
    // A launch that is not needed counts as zeros.
    let zeros: join::Partial = put(device, vec![0f32; partial]).await?;
    let mut parts = Vec::new();
    for _ in 0..MAX_BLOCKS / LAUNCH_BLOCKS {
        parts.push(alloc(device, partial * 4)?);
    }
    let block_places: Vec<usize> = (0..PASS_BLOCKS).collect();
    let at_places: experts::GainOffsets = offsets(device, &block_places, ROWS * PLACES * 2, PARTS).await?;

    let mut us = Vec::new();
    let mut blocks = Blocks {
        launches: 0,
        live: 0,
        expert: [0; MAX_BLOCKS],
        row: [[0; BLOCK_ROWS]; MAX_BLOCKS],
        place: [[0; PICKS]; ROWS],
    };
    let mut chosen = [[0i32; PICKS]; ROWS];
    let mut shares = Vec::new();
    for _ in 0..2 {
        us.clear();
        let started = Instant::now();
        let (mut logits_out, mut latent_out): (front::Logits, front::LatentOut) = (tensor(&logits)?, tensor(&latent)?);
        launch(front16, (&mut *device, &gate, &down, &r, &mut logits_out, &mut latent_out)).await.map_err(other)?;
        us.push(("front", started.elapsed()));

        let started = Instant::now();
        let logits_in: route::RouteLogits = tensor(&logits)?;
        let (mut picks_out, mut weights_out): (route::RoutePicked, route::RouteWeights) = (tensor(&picks)?, tensor(&weights)?);
        launch(route10_rows16, (&mut *device, &logits_in, &bias, &ranks, &mut picks_out, &mut weights_out))
            .await
            .map_err(other)?;
        us.push(("choice", started.elapsed()));

        let started = Instant::now();
        // One value in 8 a pick.
        let fetched = read(device, &choice).await?;
        for (row, fetched) in chosen.iter_mut().zip(ints(&fetched[..CHOICE]).chunks_exact(PICKS * 8)) {
            row.iter_mut().zip(fetched.iter().step_by(8)).for_each(|(pick, &e)| *pick = e);
        }
        shares = floats(&fetched[CHOICE..]).into_iter().step_by(8).collect::<Vec<f32>>();
        us.push(("host fetch", started.elapsed()));

        let started = Instant::now();
        mistral5_blocks::sort(&chosen, ROWS, &mut blocks);
        let mut bytes = Vec::new();
        tables(&blocks, &shares, &mut bytes);
        us.push(("host sort and tables", started.elapsed()));

        let started = Instant::now();
        let uploaded: HbmBuffer =
            HostBuffer::from_vec(bytes).slice(..).map_err(other)?.to_hbm(&mut device.pdma).await.map_err(other)?;
        us.push(("host upload", started.elapsed()));

        let started = Instant::now();
        let latent_in: experts::Latent = tensor(&latent)?;
        for (l, part) in parts[..blocks.launches].iter().enumerate() {
            let base = l * LAUNCH_TABLES;
            let part_of = |at: usize, size: usize| uploaded.alias(base + at..base + at + size).map_err(other);
            let mut passes = Vec::new();
            for p in 0..PASSES {
                let at = p * PASS_TABLES;
                let gains = PASS_BLOCKS * PARTS * 4;
                let codes: experts::Offsets = tensor(&part_of(at, PASS_BLOCKS * 4)?)?;
                let scales: experts::Offsets = tensor(&part_of(at + 256, PASS_BLOCKS * 4)?)?;
                let of_gains: experts::GainOffsets = tensor(&part_of(at + 512, gains)?)?;
                let rows: experts::RowOffsets = tensor(&part_of(at + 512 + gains, PASS_BLOCKS * BLOCK_ROWS * 4)?)?;
                passes.push((codes, scales, of_gains, rows));
            }
            let taken: experts::PlaceWeights =
                tensor(&part_of(PASSES * PASS_TABLES, PASS_BLOCKS * ROWS * PLACES * 2)?)?;
            let pass = |p: usize| {
                let (codes, scales, gains, rows) = &passes[p];
                (codes, scales, codes, scales, gains, rows)
            };
            let mut sums: experts::Partial = tensor(part)?;
            // The last launch may hold few blocks.
            let device = &mut *device;
            match blocks.live - l * LAUNCH_BLOCKS {
                0..=16 => {
                    let args =
                        (device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), &taken, &at_places, &mut sums);
                    launch(experts16x1, args).await
                }
                17..=32 => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), pass(1), &taken, &at_places, &mut sums,
                    );
                    launch(experts16x2, args).await
                }
                _ => {
                    let args = (
                        device, &w1, &s1, &w2, &s2, &gains, &latent_in, pass(0), pass(1), pass(2), pass(3), &taken,
                        &at_places, &mut sums,
                    );
                    launch(experts16x4, args).await
                }
            }
            .map_err(other)?;
        }
        us.push(("experts", started.elapsed()));

        let started = Instant::now();
        let (mut scratch_out, mut sums): (shared::Scratch, shared::RowsOut) = (tensor(&scratch)?, tensor(&shared_out)?);
        launch(shared16, (&mut *device, &shared_w1, &shared_w2, &f, &mut scratch_out, &mut sums)).await.map_err(other)?;
        us.push(("shared expert", started.elapsed()));

        let started = Instant::now();
        let mut sums: Vec<join::Partial> = Vec::new();
        for part in &parts[..blocks.launches] {
            sums.push(tensor(part)?);
        }
        let part = |l: usize| sums.get(l).unwrap_or(&zeros);
        let shared_in: join::Shared = tensor(&shared_out)?;
        let mut u: join::Out = tensor(&out)?;
        launch(join16, (&mut *device, part(0), part(1), part(2), &norm, &up, &shared_in, &mut u)).await.map_err(other)?;
        us.push(("end", started.elapsed()));
    }

    // --- against the original model's values ---
    let mut report = Vec::new();
    let want = |name: &str| bytes(name).map(|b| floats(&b));
    let wide = |values: Vec<bf16>| values.into_iter().map(|v| v.to_f32()).collect::<Vec<f32>>();
    compare(&mut report, "router scores", &floats(&read(device, &logits).await?), &want("want_logits")?, EXPERTS);
    compare(&mut report, "experts' input", &wide(halves(&read(device, &latent).await?)), &want("want_x")?, LATENT);
    let want_picks = ints(&bytes("want_pick")?);
    let (mut missed, mut share) = (0usize, 0f64);
    let want_shares = want("want_w")?;
    for (row, chosen) in chosen.iter().enumerate() {
        for (pick, e) in want_picks[row * PICKS..][..PICKS].iter().enumerate() {
            match chosen.iter().position(|c| c == e) {
                None => missed += 1,
                Some(at) => {
                    let error = f64::from(shares[row * PICKS + at]) - f64::from(want_shares[row * PICKS + pick]);
                    share = if error.is_nan() { f64::INFINITY } else { share.max(error.abs()) };
                }
            }
        }
    }
    report.push(("layer picks missed (of 160)".into(), missed as f64));
    report.push(("layer picks' largest weight error".into(), share));
    let mut z = vec![0f32; ROWS * LATENT];
    for part in &parts[..blocks.launches] {
        for (at, value) in floats(&read(device, part).await?).into_iter().enumerate() {
            // [block, latent % 256 / 8, user, latent / 256, latent % 8]
            let (user, o) = (at / 24 % ROWS, at / (24 * ROWS) % 32 * 8 + at / 8 % 3 * 256 + at % 8);
            z[user * LATENT + o] += value;
        }
    }
    compare(&mut report, "experts' sum", &z, &want("want_z")?, LATENT);
    let mut y = vec![0f32; ROWS * HIDDEN];
    for (at, value) in floats(&read(device, &shared_out).await?).into_iter().enumerate() {
        // [out / 12, row / 8, out % 12, row % 8]
        let (row, o) = (at / 96 % 2 * 8 + at % 8, at / 192 * 12 + at / 8 % 12);
        y[row * HIDDEN + o] = value;
    }
    compare(&mut report, "shared expert", &y, &want("want_shared")?, HIDDEN);
    compare(&mut report, "result", &wide(halves(&read(device, &out).await?)), &want("want_u")?, HIDDEN);
    report.push(("layer expert blocks".into(), blocks.live as f64));
    report.push(("layer expert launches".into(), blocks.launches as f64));
    for (what, time) in us {
        report.push((format!("layer us, {what}"), time.as_secs_f64() * 1e6));
    }
    Ok(report)
}
