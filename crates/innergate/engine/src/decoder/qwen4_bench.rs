//! Host-transfer and launch micro-benchmarks for the Qwen4 engine (innergate profiling): which part of
//! a ~700 us projection call is the upload, the launch, the download.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};
use std::io;
use std::time::Instant;

type Chip = m![1];
axes![Wide4k = 2048];
type Hidden = HbmTensor<bf16, Chip, m![Wide4k]>;
axes![Small = 512];
type Row = HbmTensor<bf16, Chip, m![Small]>;

/// Copies one row; the cheapest launch.
#[device(chip = 1)]
pub fn put_row(device: &mut Device, src: &Row, dst: &mut Row) {
    src.view().to_hbm_view(&mut device.tdma, dst.view_mut());
}

fn other<E: std::fmt::Display>(error: E) -> io::Error {
    io::Error::other(error.to_string())
}

/// Mean microseconds of each benchmark over `n` runs, by name.
pub async fn transfers(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let mut out = Vec::new();
    let values = vec![bf16::from_f32(0.5); 2048];
    let zeros = vec![bf16::from_bits(0); 512];

    let t = Instant::now();
    for _ in 0..n {
        let _: Hidden = HostTensor::<bf16, m![Wide4k]>::from_vec(values.clone())
            .to_hbm::<Chip, m![Wide4k]>(&mut device.pdma)
            .await
            .map_err(other)?;
    }
    out.push((
        "fresh upload 4 KiB".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    let t = Instant::now();
    for _ in 0..n {
        let _: Row = HostTensor::<bf16, m![Small]>::from_vec(zeros.clone())
            .to_hbm::<Chip, m![Small]>(&mut device.pdma)
            .await
            .map_err(other)?;
    }
    out.push((
        "fresh upload 1 KiB".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    let target: Hidden = HostTensor::<bf16, m![Wide4k]>::from_vec(values.clone())
        .to_hbm::<Chip, m![Wide4k]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut buffer: HbmBuffer = target.into_buffer();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let pageable = HostBuffer::from_vec(bytes.clone());
    let pinned = HostBuffer::from(&bytes);
    out.push((
        "pinned available (1 = yes)".into(),
        pinned.is_pinned() as u8 as f64,
    ));
    for (name, host) in [
        ("write 4 KiB pageable", &pageable),
        ("write 4 KiB pinned", &pinned),
    ] {
        let t = Instant::now();
        for _ in 0..n {
            device
                .pdma
                .to_hbm([(
                    host.slice(..).map_err(other)?,
                    buffer.slice_mut(.., ..).map_err(other)?,
                )])
                .await
                .map_err(other)?;
        }
        out.push((name.into(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    }
    for (name, host) in [
        ("write 2x2 KiB pageable", &pageable),
        ("write 2x2 KiB pinned", &pinned),
    ] {
        let t = Instant::now();
        for _ in 0..n {
            for half in [0..2048, 2048..4096] {
                device
                    .pdma
                    .to_hbm([(
                        host.slice(half.clone()).map_err(other)?,
                        buffer.slice_mut(.., half).map_err(other)?,
                    )])
                    .await
                    .map_err(other)?;
            }
        }
        out.push((name.into(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    }
    let mut back = HostBuffer::zero(4096);
    let t = Instant::now();
    for _ in 0..n {
        buffer
            .slice(0, ..)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(back.slice_mut(..).map_err(other)?)
            .await
            .map_err(other)?;
    }
    out.push((
        "read 4 KiB pinned".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let mut back = vec![0u8; 4096];
    let t = Instant::now();
    for _ in 0..n {
        buffer
            .slice(0, ..)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut back)
            .await
            .map_err(other)?;
    }
    out.push((
        "read 4 KiB vec".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));

    let src: Row = HostTensor::<bf16, m![Small]>::from_vec(zeros.clone())
        .to_hbm::<Chip, m![Small]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut dst: Row = HostTensor::<bf16, m![Small]>::from_vec(zeros.clone())
        .to_hbm::<Chip, m![Small]>(&mut device.pdma)
        .await
        .map_err(other)?;
    for _ in 0..5 {
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
    }
    let t = Instant::now();
    for _ in 0..n {
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
    }
    out.push((
        "launch copy 1 KiB, awaited".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    for _ in 0..n {
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
    }
    out.push((
        "4 launches back to back".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    projections(device, n, &mut out).await?;
    Ok(out)
}

async fn projections(
    device: &mut Device,
    n: usize,
    out: &mut Vec<(String, f64)>,
) -> io::Result<()> {
    use super::qwen4_project::{Dense, Hidden as H, Narrow, Row as R, dense};
    let weight: Dense<H, Narrow> =
        HostTensor::<bf16, m![Narrow, H]>::from_vec(vec![bf16::from_bits(0); 512 * 2048])
            .to_hbm::<Chip, m![Narrow, H]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let input: R<H> = HostTensor::<bf16, m![H]>::from_vec(vec![bf16::from_f32(0.5); 2048])
        .to_hbm::<Chip, m![H]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut output: R<Narrow> = launch(dense, (&mut *device, &weight, &input))
        .await
        .map_err(other)?;
    for _ in 0..5 {
        launch(dense, (&mut *device, &weight, &input))
            .await
            .map_err(other)?;
    }
    let t = Instant::now();
    for _ in 0..n {
        launch(dense, (&mut *device, &weight, &input))
            .await
            .map_err(other)?;
    }
    out.push((
        "dense 2048x512, awaited".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    for _ in 0..n {
        launch(dense, (&mut *device, &weight, &input))
            .output(&mut output)
            .await
            .map_err(other)?;
    }
    out.push((
        "dense into output, awaited".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    for _ in 0..n {
        let a = launch(dense, (&mut *device, &weight, &input)).submit();
        let b = launch(dense, (&mut *device, &weight, &input)).submit();
        let c = launch(dense, (&mut *device, &weight, &input)).submit();
        let d = launch(dense, (&mut *device, &weight, &input)).submit();
        a.await.map_err(other)?;
        b.await.map_err(other)?;
        c.await.map_err(other)?;
        d.await.map_err(other)?;
    }
    out.push((
        "4 dense submitted, then awaited".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    for _ in 0..n {
        let a = launch(dense, (&mut *device, &weight, &input)).submit();
        a.await.map_err(other)?;
    }
    out.push((
        "dense submit+await".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    let mut submit = 0.0;
    for _ in 0..n {
        let s = Instant::now();
        let a = launch(dense, (&mut *device, &weight, &input)).submit();
        submit += s.elapsed().as_secs_f64();
        a.await.map_err(other)?;
    }
    out.push(("  of which submit".into(), submit * 1e6 / n as f64));
    let src: Row = HostTensor::<bf16, m![Small]>::from_vec(vec![bf16::from_bits(0); 512])
        .to_hbm::<Chip, m![Small]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut dst: Row = HostTensor::<bf16, m![Small]>::from_vec(vec![bf16::from_bits(0); 512])
        .to_hbm::<Chip, m![Small]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let t = Instant::now();
    for _ in 0..n {
        launch(dense, (&mut *device, &weight, &input))
            .output(&mut output)
            .await
            .map_err(other)?;
        launch(put_row, (&mut *device, &src, &mut dst))
            .await
            .map_err(other)?;
    }
    out.push((
        "dense then copy, alternating (pair)".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let t = Instant::now();
    for _ in 0..n {
        let a = launch(dense, (&mut *device, &weight, &input))
            .output(&mut output)
            .submit();
        let b = launch(put_row, (&mut *device, &src, &mut dst)).submit();
        a.await.map_err(other)?;
        b.await.map_err(other)?;
    }
    out.push((
        "  same, submitted together (pair)".into(),
        t.elapsed().as_secs_f64() * 1e6 / n as f64,
    ));
    let _ = t;
    Ok(())
}
