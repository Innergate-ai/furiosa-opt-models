//! NemoChonk (Mistral 5)'s 4-bit experts on the chip, first step: two real experts' matrices, converted
//! from MXFP4 to fom's NVFP4 form ([`furiosa_opt_models::tensor::form::mxfp4`]), through fom's NVFP4
//! projections with BF16 inputs, against the f64 product with the checkpoint's own values.
//!
//! The up matrix (768 to 4,096) takes sixteen rows a launch. The down matrix (4,096 to 768) takes one: the
//! rows projection's tiling needs four output rows a slice and it has three.

use furiosa_opt_models::Op;
use furiosa_opt_models::ops::normalization::Spread;
use furiosa_opt_models::tensor::axis::Sixteen;
use furiosa_opt_models::tensor::form::BlockScaled;
use furiosa_opt_models::tensor::form::mxfp4::{Converted, dequant_mxfp4, to_nvfp4};
use furiosa_opt_models::tensor::form::nvfp4::{Late, Scales, W4A16};
use furiosa_opt_models::tensor::live::Live;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;
use std::marker::PhantomData;

axes![Latent = 768, Width = 4096];

type Chip = m![1];
type Matrix<I, O> = BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Late<W4A16>>;

/// Sixteen rows (the first `rows` live) through one expert's up matrix.
#[device(chip = 1)]
pub fn expert_up16(
    device: &mut Device,
    rows: &Value,
    up: &Matrix<Latent, Width>,
    input: &HbmTensor<bf16, Chip, m![Sixteen, Latent]>,
) -> HbmTensor<bf16, Chip, m![Sixteen, Width]> {
    let value = input.to_dm(&mut device.tdma);
    let input: Live<Spread<Latent, Sixteen>, Sixteen> =
        Live::<(), Sixteen>::read(rows).with(value);
    up.forward(&mut *device, &input)
        .value()
        .to_hbm(&mut device.tdma)
}

/// One row through one expert's down matrix.
#[device(chip = 1)]
pub fn expert_down1(
    device: &mut Device,
    down: &Matrix<Width, Latent>,
    input: &HbmTensor<bf16, Chip, m![Width]>,
) -> HbmTensor<bf16, Chip, m![Latent]> {
    down.forward(device, input)
}

/// Where the raw matrices of the two test experts lie, as the checkpoint stores them.
const RAW: &str = "/mnt/data/models/nemochonk-cache/raw";
/// The test experts: (layer, expert).
const EXPERTS: [(u32, u32); 2] = [(36, 326), (5, 138)];

async fn upload<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

async fn matrix<I: AxisName, O: AxisName>(
    device: &mut Device,
    converted: &Converted,
) -> io::Result<Matrix<I, O>> {
    let mut output = vec![0f32; 8];
    output[0] = converted.global;
    Ok(BlockScaled {
        weight: upload(device, converted.codes.to_vec()).await?,
        weight_scale: upload(device, converted.scales.to_vec()).await?,
        contract: Late {
            input: W4A16,
            output: upload(device, output).await?,
        },
        shape: PhantomData,
    })
}

/// The largest error over its row's root mean square, and the values further off than the output's one BF16
/// rounding allows (|y| / 256, plus rms / 1024 for the FP32 sums).
fn errors(got: &[bf16], weight: &[f64], input: &[bf16], inp: usize, out: usize) -> (f64, f64) {
    let (mut worst, mut beyond) = (0f64, 0f64);
    for (got, x) in got.chunks_exact(out).zip(input.chunks_exact(inp)) {
        let want: Vec<f64> = (weight.chunks_exact(inp))
            .map(|w| w.iter().zip(x).map(|(w, x)| w * f64::from(x.to_f32())).sum())
            .collect();
        let rms = (want.iter().map(|y| y * y).sum::<f64>() / out as f64).sqrt();
        for (got, want) in got.iter().zip(&want) {
            let error = (f64::from(got.to_f32()) - want).abs() / rms;
            // A NaN counts as wrong.
            if !(error <= want.abs() / rms / 256.0 + 1.0 / 1024.0) {
                beyond += 1.0;
            }
            worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
        }
    }
    (worst, beyond)
}

/// Both experts, both matrices: (what, value) pairs. The first launch of each kernel is thrown away; the
/// times are the mean of 200 launches, without uploads.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (inp, out, sixteen) = (Latent::SIZE, Width::SIZE, Sixteen::SIZE);
    let mut state = 0x5eed_c0de_1234_5678u64;
    let mut noise = |count: usize| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bf16::from_f32((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
            })
            .collect()
    };
    let mut report = Vec::new();
    for (layer, expert) in EXPERTS {
        let read = |what: &str| {
            let path = format!("{RAW}/layers.{layer}.experts.{expert}.{what}.bin");
            std::fs::read(&path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))
        };
        let (codes, scales) = (read("w1.weight")?, read("w1.weight_scale")?);
        let weight = dequant_mxfp4(&codes, &scales, out, inp);
        let up = matrix::<Latent, Width>(device, &to_nvfp4(&codes, &scales, out, inp)).await?;
        let input = noise(sixteen * inp);
        let rows: HbmTensor<bf16, Chip, m![Sixteen, Latent]> = upload(device, input.clone()).await?;
        for live in [16usize, 9, 1] {
            let count: Value = upload(device, vec![live as i32]).await?;
            drop(launch(expert_up16, (&mut *device, &count, &up, &rows)).await.map_err(other)?);
            let got = launch(expert_up16, (&mut *device, &count, &up, &rows))
                .await
                .map_err(other)?
                .to_host::<m![Sixteen, Width]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let (worst, beyond) = errors(&got[..live * out], &weight, &input, inp, out);
            report.push((format!("expert {layer}/{expert} up, {live} rows: largest error / rms"), worst));
            report.push((format!("expert {layer}/{expert} up, {live} rows: values beyond one rounding"), beyond));
        }
        let count: Value = upload(device, vec![sixteen as i32]).await?;
        let start = std::time::Instant::now();
        for _ in 0..200 {
            drop(launch(expert_up16, (&mut *device, &count, &up, &rows)).await.map_err(other)?);
        }
        report.push(("up, 16 rows: us a launch".into(), start.elapsed().as_secs_f64() * 1e6 / 200.0));

        let (codes, scales) = (read("w2.weight")?, read("w2.weight_scale")?);
        let weight = dequant_mxfp4(&codes, &scales, inp, out);
        let down = matrix::<Width, Latent>(device, &to_nvfp4(&codes, &scales, inp, out)).await?;
        let input = noise(sixteen * out);
        let mut rows: Vec<HbmTensor<bf16, Chip, m![Width]>> = Vec::new();
        for row in input.chunks_exact(out) {
            rows.push(upload(device, row.to_vec()).await?);
        }
        drop(launch(expert_down1, (&mut *device, &down, &rows[0])).await.map_err(other)?);
        let mut got = Vec::new();
        for row in &rows {
            got.extend(
                launch(expert_down1, (&mut *device, &down, row))
                    .await
                    .map_err(other)?
                    .to_host::<m![Latent]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
        }
        let (worst, beyond) = errors(&got, &weight, &input, out, inp);
        report.push((format!("expert {layer}/{expert} down, 16 rows: largest error / rms"), worst));
        report.push((format!("expert {layer}/{expert} down, 16 rows: values beyond one rounding"), beyond));
        let start = std::time::Instant::now();
        for at in 0..200 {
            drop(launch(expert_down1, (&mut *device, &down, &rows[at % sixteen])).await.map_err(other)?);
        }
        report.push(("down, 1 row: us a launch".into(), start.elapsed().as_secs_f64() * 1e6 / 200.0));
    }
    Ok(report)
}
