//! The NemoChonk expert probe: one real expert's MXFP4 matrices, converted to fom's NVFP4 form on
//! the host ([`crate::tensor::form::mxfp4`]), run through the chip's NVFP4 projections, and
//! compared against the host's dequantized reference.
//!
//! w1 (In = Latent = 768, Out = Width = 4096) runs the rows projection of [`super::rows`], exactly
//! as that module's tests do. w2 (In = Width = 4096, Out = Latent = 768) cannot: the rows
//! projection's compile-time geometry gives it `Owned = 768 / 2 / (256 / (4096 / 2048)) = 3` output
//! rows per slice, and its tiling needs a multiple of four, so a `const assert` refuses it. w2 runs
//! the single-row projection of [`super`] instead — one row a launch — with the same reference and
//! the same acceptance, so the converted weight is verified on chip either way.

use super::tests::{noise, projection};
use super::Vector;
use crate::tensor::form::BlockScaled;
use crate::tensor::form::mxfp4::{dequant_mxfp4, to_nvfp4};
use crate::tensor::form::nvfp4::{Late, Scales, W4A16};
use crate::tensor::scalar::Value;
use crate::tensor::axis::Sixteen;
use crate::tensor::live::{Live, tests::count};
use crate::tensor::parallel::Chip;
use crate::ops::normalization::Spread;
use crate::tests::DEVICE;
use crate::Op;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::time::Instant;

axes![Latent = 768, Width = 4096];

/// The rows of a launch through one projection: each weight tile restores once for all the live
/// rows.
type Rows<R, W> = HbmTensor<bf16, Chip, m![R, W]>;

/// The rows projection as [`super::rows`]'s tests run it: W4A16 inputs, BF16 rows in and out.
#[device(chip = 1)]
fn resident<I: AxisName, O: AxisName, R: AxisName>(
    device: &mut Device,
    rows: &Value,
    linear: &BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Late<W4A16>>,
    input: &Rows<R, I>,
) -> Rows<R, O> {
    let value = input.to_dm(&mut device.tdma);
    let input: Live<Spread<I, R>, R> = Live::<(), R>::read(rows).with(value);
    linear
        .forward(&mut *device, &input)
        .value()
        .to_hbm(&mut device.tdma)
}

/// One row through the single-row projection: w2's shape does not fit the rows projection's
/// tiling, so the down matrix runs one row a launch.
#[device(chip = 1)]
fn single<I: AxisName, O: AxisName>(
    device: &mut Device,
    linear: &BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Late<W4A16>>,
    input: &Vector<I>,
) -> Vector<O> {
    linear.forward(device, input)
}

/// `input`'s rows in HBM, rows past `live` NaN, and the count of the live ones.
async fn padded<I: AxisName, R: AxisName>(
    device: &mut Device,
    input: &[bf16],
    live: usize,
) -> (Rows<R, I>, Value) {
    let rows: Vec<bf16> = input
        .iter()
        .enumerate()
        .map(|(at, value)| {
            if at / I::SIZE < live {
                *value
            } else {
                bf16::from_f32(f32::NAN)
            }
        })
        .collect();
    let rows: Rows<R, I> = HostTensor::<bf16, m![R, I]>::from_vec(rows)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    (rows, count(live).to_hbm(&mut device.pdma).await.unwrap())
}

/// The live rows' outputs of the rows projection, rows past `live` dropped.
async fn run_rows<I: AxisName, O: AxisName>(
    device: &mut Device,
    linear: &BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Late<W4A16>>,
    input: &[bf16],
    live: usize,
) -> Vec<bf16> {
    let (rows, count) = padded::<I, Sixteen>(device, input, live).await;
    let mut output = launch(resident, (&mut *device, &count, linear, &rows))
        .await
        .unwrap()
        .to_host::<m![Sixteen, O]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    output.truncate(live * O::SIZE);
    output
}

/// One row through the single-row projection.
async fn single_row<O: AxisName>(
    device: &mut Device,
    linear: &BlockScaled<Width, O, f4e2m1, f8e4m3, Scales<Width, O>, Late<W4A16>>,
    row: &[bf16],
) -> Vec<bf16> {
    let row = HostTensor::<bf16, m![Width]>::from_vec(row.to_vec())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    launch(single, (&mut *device, linear, &row))
        .await
        .unwrap()
        .to_host::<m![O]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
}

/// Sixteen rows each through one launch of the single-row projection.
async fn run_single<O: AxisName>(
    device: &mut Device,
    linear: &BlockScaled<Width, O, f4e2m1, f8e4m3, Scales<Width, O>, Late<W4A16>>,
    input: &[bf16],
) -> Vec<bf16> {
    let mut output = Vec::with_capacity(Sixteen::SIZE * O::SIZE);
    for row in 0..Sixteen::SIZE {
        output.extend(single_row(device, linear, &input[row * Width::SIZE..][..Width::SIZE]).await);
    }
    output
}

/// Each row's reference outputs `y[o] = sum_i x[i] * w[o][i]` in f64, `w` the dequantized weight.
fn references(weight: &[f64], input: &[bf16], inp: usize, out: usize, rows: usize) -> Vec<f64> {
    (0..rows)
        .flat_map(|r| {
            (0..out).map(move |o| {
                weight[o * inp..(o + 1) * inp]
                    .iter()
                    .zip(&input[r * inp..(r + 1) * inp])
                    .map(|(wi, xi)| *wi * f64::from(xi.to_f32()))
                    .sum::<f64>()
            })
        })
        .collect()
}

/// Accepts `got` against the reference within 2^-7 of each row's RMS — the BF16 output rounding
/// plus the FP32 sums — and returns the largest error seen, absolute and relative to its row's
/// RMS.
fn accepts(got: &[bf16], reference: &[f64], out: usize) -> (f64, f64) {
    let (mut worst, mut worst_relative) = (0.0f64, 0.0f64);
    for row in 0..reference.len() / out {
        let row_reference = &reference[row * out..][..out];
        let rms = (row_reference.iter().map(|y| y * y).sum::<f64>() / out as f64).sqrt();
        for o in 0..out {
            let value = f64::from(got[row * out + o].to_f32());
            let error = (value - row_reference[o]).abs();
            assert!(
                error <= rms / 128.0,
                "row {row}, output {o}: {value} against {}",
                row_reference[o]
            );
            worst = worst.max(error);
            worst_relative = worst_relative.max(error / rms);
        }
    }
    (worst, worst_relative)
}

/// The raw cache's directory.
const RAW: &str = "/mnt/data/models/nemochonk-cache/raw";

/// One expert matrix's codes and scales, `None` where the cache lacks the files.
fn expert(layer: u32, expert: u32, matrix: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let codes =
        std::fs::read(format!("{RAW}/layers.{layer}.experts.{expert}.{matrix}.weight.bin")).ok()?;
    let scales = std::fs::read(format!(
        "{RAW}/layers.{layer}.experts.{expert}.{matrix}.weight_scale.bin"
    ))
    .ok()?;
    Some((codes, scales))
}

/// The real expert's w1 through the rows projection: sixteen deterministic BF16 rows at the live
/// counts 16, 9 and 1, each output within 2^-7 of the reference's row RMS.
#[tokio::test(flavor = "current_thread")]
async fn expert_w1_matches_reference() {
    let Some((codes, scales)) = expert(36, 326, "w1") else {
        println!("skipping: the raw expert files are missing under {RAW}");
        return;
    };
    let (out, inp) = (Width::SIZE, Latent::SIZE);
    let converted = to_nvfp4(&codes, &scales, out, inp);
    let weight = dequant_mxfp4(&codes, &scales, out, inp);
    let _lease = DEVICE.lock().await;
    let mut device = crate::tests::open(resident.topology());
    let linear = projection::<Latent, Width, _>(
        &mut device,
        &converted.codes,
        &converted.scales,
        W4A16,
        converted.global,
    )
    .await;
    let input: Vec<bf16> = noise(Sixteen::SIZE * inp, 0x5eed_c0de_1234_5678)
        .map(bf16::from_f32)
        .collect();
    for live in [16, 9, 1] {
        let output = run_rows::<Latent, Width>(&mut device, &linear, &input, live).await;
        let reference = references(&weight, &input, inp, out, live);
        let (worst, worst_relative) = accepts(&output, &reference, out);
        println!(
            "w1, {live} of {} live: max error {worst:e} ({:.2e} of the row RMS)",
            Sixteen::SIZE,
            worst_relative
        );
    }
}

/// The real expert's w2 through the single-row projection, one row a launch: the rows projection's
/// geometry does not fit In = 4096, Out = 768, so the down matrix runs row by row, each within
/// 2^-7 of the reference's row RMS.
#[tokio::test(flavor = "current_thread")]
async fn expert_w2_matches_reference() {
    let Some((codes, scales)) = expert(36, 326, "w2") else {
        println!("skipping: the raw expert files are missing under {RAW}");
        return;
    };
    let (out, inp) = (Latent::SIZE, Width::SIZE);
    let converted = to_nvfp4(&codes, &scales, out, inp);
    let weight = dequant_mxfp4(&codes, &scales, out, inp);
    let _lease = DEVICE.lock().await;
    let mut device = crate::tests::open(single.topology());
    let linear = projection::<Width, Latent, _>(
        &mut device,
        &converted.codes,
        &converted.scales,
        W4A16,
        converted.global,
    )
    .await;
    let input: Vec<bf16> = noise(Sixteen::SIZE * inp, 0x5eed_c0de_1234_5678)
        .map(bf16::from_f32)
        .collect();
    let output = run_single(&mut device, &linear, &input).await;
    let reference = references(&weight, &input, inp, out, Sixteen::SIZE);
    let (worst, worst_relative) = accepts(&output, &reference, out);
    println!(
        "w2, {} live: max error {worst:e} ({:.2e} of the row RMS)",
        Sixteen::SIZE,
        worst_relative
    );
}

/// The chip's timing of the expert's two matrices at sixteen rows: 200 launches of w1 through the
/// rows projection, then 200 launches of w2 through the single-row projection (one row a launch,
/// cycling the sixteen). Prints the microseconds a launch takes and the GB/s of MXFP4 bytes
/// (codes and scales) each launch moves.
#[tokio::test(flavor = "current_thread")]
#[ignore]
async fn expert_timing() {
    let Some((codes1, scales1)) = expert(36, 326, "w1") else {
        println!("skipping: the raw expert files are missing under {RAW}");
        return;
    };
    let Some((codes2, scales2)) = expert(36, 326, "w2") else {
        println!("skipping: the raw expert files are missing under {RAW}");
        return;
    };
    let (out1, inp1) = (Width::SIZE, Latent::SIZE);
    let (out2, inp2) = (Latent::SIZE, Width::SIZE);
    let bytes1 = (out1 * inp1 / 2 + out1 * inp1 / 32) as f64;
    let bytes2 = (out2 * inp2 / 2 + out2 * inp2 / 32) as f64;
    let converted1 = to_nvfp4(&codes1, &scales1, out1, inp1);
    let converted2 = to_nvfp4(&codes2, &scales2, out2, inp2);
    let _lease = DEVICE.lock().await;
    let mut device = crate::tests::open(resident.topology());
    let linear1 = projection::<Latent, Width, _>(
        &mut device,
        &converted1.codes,
        &converted1.scales,
        W4A16,
        converted1.global,
    )
    .await;
    let linear2 = projection::<Width, Latent, _>(
        &mut device,
        &converted2.codes,
        &converted2.scales,
        W4A16,
        converted2.global,
    )
    .await;
    let input1: Vec<bf16> = noise(Sixteen::SIZE * inp1, 0x0a0b_c0de_1234_5678)
        .map(bf16::from_f32)
        .collect();
    let input2: Vec<bf16> = noise(Sixteen::SIZE * inp2, 0x0a0b_c0de_1234_5678)
        .map(bf16::from_f32)
        .collect();
    let launches = 200;
    let start = Instant::now();
    for _ in 0..launches {
        run_rows::<Latent, Width>(&mut device, &linear1, &input1, Sixteen::SIZE).await;
    }
    let w1 = start.elapsed().as_secs_f64() / launches as f64;
    let start = Instant::now();
    for at in 0..launches {
        let row = (at % Sixteen::SIZE) * inp2;
        single_row(&mut device, &linear2, &input2[row..row + inp2]).await;
    }
    let w2 = start.elapsed().as_secs_f64() / launches as f64;
    println!(
        "w1 rows projection: {:.1} us a launch (16 rows), {:.1} GB/s of MXFP4 bytes",
        w1 * 1e6,
        bytes1 / w1 / 1e9
    );
    println!(
        "w2 single-row projection: {:.1} us a launch (1 row of 16), {:.1} GB/s of MXFP4 bytes",
        w2 * 1e6,
        bytes2 / w2 / 1e9
    );
}
