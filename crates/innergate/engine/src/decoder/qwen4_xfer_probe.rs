//! Times the small host transfers between the block scores and the attention of a decode step, in several shapes
//! (innergate): ordinary and hugepage memory, one or several pieces, DMA or the runtime's BAR4 window, which takes a
//! write of at most 2 KiB in all. Every write is read back.

use super::qwen4_hugebuf::HugeBuf;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;
use std::time::Instant;

/// The largest whole transfer the runtime stores through the window (`MMIO_WRITE_LIMIT`).
const WINDOW: usize = 2048;

fn err(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Writes `pieces` of `size` bytes, `stride` apart on both sides, `a` transfer.
async fn write(device: &mut Device, to: &HbmBuffer, from: &[u8], pieces: usize, size: usize, stride: usize) -> io::Result<()> {
    let mut views = Vec::with_capacity(pieces);
    for k in 0..pieces {
        views.push(to.alias(k * stride..k * stride + size).map_err(err)?);
    }
    let mut pairs = Vec::with_capacity(pieces);
    for (k, view) in views.iter_mut().enumerate() {
        pairs.push((&from[k * stride..k * stride + size], view.slice_mut(0, ..).map_err(err)?));
    }
    device.pdma.to_hbm(pairs).await.map_err(err)
}

/// Reads the same pieces back into `to`.
async fn read(device: &mut Device, from: &HbmBuffer, to: &mut [u8], pieces: usize, size: usize, stride: usize) -> io::Result<()> {
    let mut views = Vec::with_capacity(pieces);
    for k in 0..pieces {
        views.push(from.alias(k * stride..k * stride + size).map_err(err)?);
    }
    let mut pairs = Vec::with_capacity(pieces);
    for (view, bytes) in views.iter().zip(to.chunks_mut(stride)) {
        pairs.push((view.slice(0, ..).map_err(err)?, &mut bytes[..size]));
    }
    device.pdma.to_host(pairs).await.map_err(err)
}

pub async fn xfer_probe(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    const REGION: usize = 1 << 20;
    let chip = HbmBuffer::alloc(device, REGION).map_err(err)?;
    let mut huge = HugeBuf::new(REGION);
    let mut plain = vec![0u8; REGION];
    let mut report = vec![("hugepages".to_string(), huge.is_huge() as u8 as f64)];
    let mut seed = 1u32;
    let mut wrong = 0usize;
    // (pieces, bytes each, bytes apart)
    for (pieces, size, stride) in [
        (1, 1536, 4096), (1, 2048, 4096), (1, 3072, 4096), (1, 4096, 4096), (8, 3072, 4096),
        (8, 3072, 65536), (1, 24576, 32768), (1, 196608, 196608), (8, 24576, 65536), (16, 24576, 65536), (8, 4096, 65536),
    ] {
        for memory in ["huge", "plain"] {
            for way in ["DMA write", "window write", "read"] {
                let mut times = Vec::with_capacity(n);
                for i in 0..n + 1 {
                    seed = seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u32 | 1);
                    for (k, byte) in plain.iter_mut().step_by(61).enumerate() {
                        *byte = (seed >> 8) as u8 ^ k as u8;
                    }
                    huge.copy_from_slice(&plain);
                    let from: &[u8] = if memory == "huge" { &huge } else { &plain };
                    let mut back = vec![0u8; pieces * stride];
                    if way == "read" {
                        write(device, &chip, from, pieces, size, stride).await?;
                        let to: &mut [u8] = if memory == "huge" { &mut huge } else { &mut back };
                        to.iter_mut().take(pieces * stride).for_each(|byte| *byte = 0);
                        let start = Instant::now();
                        read(device, &chip, &mut to[..pieces * stride], pieces, size, stride).await?;
                        times.push(start.elapsed().as_secs_f64() * 1e6);
                        if memory == "huge" {
                            back.copy_from_slice(&huge[..pieces * stride]);
                        }
                    } else {
                        let start = Instant::now();
                        if way == "DMA write" {
                            write(device, &chip, from, pieces, size, stride).await?;
                        } else {
                            // One transfer a piece of at most the window's size.
                            for k in 0..pieces {
                                for at in (0..size).step_by(WINDOW) {
                                    let len = WINDOW.min(size - at);
                                    let at = k * stride + at;
                                    let mut view = chip.alias(at..at + len).map_err(err)?;
                                    let pair = (&from[at..at + len], view.slice_mut(0, ..).map_err(err)?);
                                    device.pdma.to_hbm(vec![pair]).await.map_err(err)?;
                                }
                            }
                        }
                        times.push(start.elapsed().as_secs_f64() * 1e6);
                        read(device, &chip, &mut back, pieces, size, stride).await?;
                    }
                    for k in 0..pieces {
                        let range = k * stride..k * stride + size;
                        wrong += back[range.clone()].iter().zip(&plain[range]).filter(|(a, b)| a != b).count();
                    }
                }
                times.remove(0);
                if way != "window write" || pieces * size <= 65536 {
                    report.push((format!("{way} {memory} {pieces} x {size} apart {stride} us"), median(times)));
                }
            }
        }
    }
    // As in a step: other work, or nothing, for a while between one transfer and the next.
    for (what, pause) in [("back to back", 0.0), ("0.1 ms apart", 1e-4), ("0.3 ms apart", 3e-4), ("1 ms apart", 1e-3), ("3 ms apart", 3e-3)] {
        for sleeps in [false, true] {
            let mut times = [vec![], vec![]];
            for _ in 0..n {
                for way in 0..2 {
                    let start = Instant::now();
                    if sleeps {
                        std::thread::sleep(std::time::Duration::from_secs_f64(pause));
                    }
                    while start.elapsed().as_secs_f64() < pause {
                        std::hint::spin_loop();
                    }
                    let start = Instant::now();
                    if way == 0 {
                        read(device, &chip, &mut huge, 8, 24576, 65536).await?;
                    } else {
                        write(device, &chip, &plain, 8, 3072, 65536).await?;
                    }
                    times[way].push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            let [reads, writes] = times;
            let how = if sleeps { "asleep" } else { "spinning" };
            report.push((format!("{what}, {how}: read 8 x 24576 us"), median(reads)));
            report.push((format!("{what}, {how}: write 8 x 3072 us"), median(writes)));
        }
    }
    report.push(("wrong bytes".to_string(), wrong as f64));
    Ok(report)
}
