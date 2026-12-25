//! Four 128-row chunks of the input quantized in one launch (innergate).
//!
//! `qwen4_experts_wide::quantize_rows` quantizes one 128-row chunk a launch and a prefill batch
//! launches it sixteen times; the host launch (~40 us) outweighs the kernel (~9 us). Here the same
//! body runs over four chunks at once: the axis `Four` is added to the element part of every DM
//! tensor and to the outermost factor of every fetch/collect time, so a slice holds four blocks of
//! one row of each of the four chunks and the whole thing is one load and one store. In HBM the
//! four chunks lie one after the other, exactly as four consecutive `QuantIn` / `QuantOut`.
//!
//! Every value is computed by the same operations in the same order as `quantize_rows`; only the
//! `Four` factor is new. The scale operand is 16 values of one flit each (512 bytes a slice), well
//! inside the 8 KB register file, so no pass loops over the chunks.

use super::qwen4_bank::{Blk, FLOOR, G128, MAGNITUDE, RECIPROCAL};
use super::qwen4_experts_wide::{Bytes, Flits, Q128, Rec};
use furiosa_opt_std::prelude::*;
use std::io;

axes![Four = 4];
type Chip = m![1];

/// Four consecutive 128-row chunks in HBM, one after the other, exactly as four consecutive
/// [`QuantIn`](super::qwen4_experts_wide::QuantIn).
pub type QuantIn4 = HbmTensor<bf16, Chip, m![Four, Q128, Blk, G128]>;
/// The four chunks' records, one after the other, exactly as four consecutive
/// [`QuantOut`](super::qwen4_experts_wide::QuantOut).
pub type QuantOut4 = HbmTensor<f8e4m3, Chip, m![Four, Q128, Blk, Rec]>;

/// `qwen4_experts_wide::quantize_rows` over four chunks in one launch: the same body, the axis
/// `Four` added to the element part of every DM tensor and as the outermost factor of every
/// fetch/collect time. One load, one store.
#[device(chip = 1)]
pub fn quantize_rows_x4(device: &mut Device, x: &QuantIn4, out: &mut QuantOut4) {
    type QCl = m![Q128 / 64];
    type QSl = m![Q128 % 64, Blk / 4];
    let xd: DmTensor<bf16, Chip, QCl, QSl, m![Four, Blk % 4, G128]> = x.to_dm(&mut device.tdma);
    let xscale: DmTensor<f32, Chip, QCl, QSl, m![Four, Blk % 4, 1 # 8]> = device
        .main
        .begin(xd.view())
        .fetch::<m![Four, Blk % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Four, Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Four, Blk % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Four, Blk % 4], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let xsv: VrfTensor<f32, Chip, QCl, QSl, m![Four, Blk % 4, 1 # 8]> = device
        .sub
        .begin(xscale.view())
        .fetch::<m![Four, Blk % 4], m![1 # 8]>()
        .collect::<m![Four, Blk % 4], m![1 # 8]>()
        .to_vrf();
    let mut rec: DmTensor<f8e4m3, Chip, QCl, QSl, m![Four, Blk % 4, Rec]> = DmTensor::new();
    device
        .main
        .begin(xd.view())
        .fetch::<m![Four, Blk % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Four, Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Four, Blk % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&xsv)
        .vector_widen_concat::<m![Four, Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit_view::<QSl, m![Four, Blk % 4, G128 #{!} 160]>(
            // SAFETY: a record is 128 codes and 32 bytes more.
            unsafe { rec.view_mut().reshape::<Chip, QCl, QSl, m![Four, Blk % 4, G128 #{!} 160]>() },
        );
    // SAFETY: the scale's flit as bytes; only its first FP32 is read back.
    let flit = unsafe { xscale.view().reinterpret::<f8e4m3, m![Four, Blk % 4, Bytes]>() };
    device
        .main
        .begin(flit)
        .fetch::<m![Four, Blk % 4], m![Bytes]>()
        .collect::<m![Four, Blk % 4], m![Bytes]>()
        .commit_trim::<m![Bytes]>()
        .commit_view::<QSl, m![Four, Blk % 4, Flits = 1 #{!} 5, Bytes]>(
            // SAFETY: a record is 5 flits.
            unsafe { rec.view_mut().reshape::<Chip, QCl, QSl, m![Four, Blk % 4, Flits, Bytes]>() }
                .tile::<m![Flits], 1, m![Four, Blk % 4, Flits = 1 #{!} 5, Bytes]>(4),
        );
    rec.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Bytes of one chunk's input (128 rows of 2048 BF16) and of one chunk's records.
const IN_CHUNK: usize = 128 * 16 * 128 * 2;
const OUT_CHUNK: usize = 128 * 16 * 160;
/// Records in the four chunks: 4 x 128 rows x 16 blocks.
const RECORDS: usize = 4 * 128 * 16;

/// Reads `buffers` as raw bytes in one transfer.
async fn read_bytes(device: &mut Device, buffers: &[&HbmBuffer]) -> io::Result<Vec<Vec<u8>>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut host: Vec<Vec<u8>> = buffers.iter().map(|b| vec![0u8; b.size()]).collect();
    let pairs = buffers
        .iter()
        .zip(host.iter_mut())
        .map(|(buffer, bytes)| buffer.slice(0, ..).map(|slice| (slice, bytes.as_mut_slice())))
        .collect::<Result<Vec<_>, _>>()
        .map_err(other)?;
    device.pdma.to_host(pairs).await.map_err(other)?;
    Ok(host)
}

/// A buffer of 0xff bytes and its four `QuantOut` parts, as one HBM buffer.
async fn outputs(device: &mut Device) -> io::Result<(HbmBuffer, Vec<HbmBuffer>)> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let host = HostBuffer::from_vec(vec![0xffu8; 4 * OUT_CHUNK]);
    let all: HbmBuffer = host
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut parts = Vec::new();
    for f in 0..4 {
        parts.push(all.alias(f * OUT_CHUNK..(f + 1) * OUT_CHUNK).map_err(other)?);
    }
    Ok((all, parts))
}

/// `quantize_rows_x4` against four `quantize_rows` on the same bytes: the code bytes and the scale
/// bytes of every record that differ (twice: a launch that differs from its repeat is a race), and
/// microseconds a launch for `n` launches submitted together (`old us` is four `quantize_rows`,
/// `new us` one `quantize_rows_x4`). The input is random BF16 of 4 x 128 x 2048 in -4..4 with one
/// block all zero and one block holding 1e30 once.
pub async fn quant4_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{pending, tensor, Pending};
    use super::qwen4_experts_wide::{quantize_rows, QuantIn, QuantOut};
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());

    // The input: 4 x 128 x 2048 random BF16 in -4..4, one block zero, one block holding 1e30 once.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0
    };
    let mut values: Vec<bf16> = (0..4 * 128 * 16 * 128).map(|_| bf16::from_f32(4.0 * unit())).collect();
    // Chunk 0, row 0, block 0: all zero. Chunk 3, row 127, block 15: 1e30 once.
    for g in 0..128 {
        values[g] = bf16::from_f32(0.0);
    }
    values[((3 * 128 + 127) * 16 + 15) * 128] = bf16::from_f32(1e30);
    let mut in_bytes = Vec::with_capacity(4 * IN_CHUNK);
    for v in &values {
        in_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let in_buf: HbmBuffer = HostBuffer::from_vec(in_bytes)
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut in_parts = Vec::new();
    for f in 0..4 {
        in_parts.push(in_buf.alias(f * IN_CHUNK..(f + 1) * IN_CHUNK).map_err(other)?);
    }

    let mut report = Vec::new();
    // Two repeats of the comparison, each on fresh prefilled outputs.
    for _ in 0..2 {
        let (old_all, old_parts) = outputs(device).await?;
        let (new_all, _new_parts) = outputs(device).await?;
        let mut work: Vec<Pending> = Vec::new();
        for f in 0..4 {
            let xin: QuantIn = tensor(&in_parts[f])?;
            let mut xout: QuantOut = tensor(&old_parts[f])?;
            work.push(pending(launch(quantize_rows, (&mut *device, &xin, &mut xout)).submit()));
        }
        let x4: QuantIn4 = tensor(&in_buf)?;
        let mut xout4: QuantOut4 = tensor(&new_all)?;
        work.push(pending(launch(quantize_rows_x4, (&mut *device, &x4, &mut xout4)).submit()));
        for w in work {
            w.await?;
        }
        let read = read_bytes(device, &[&old_all, &new_all]).await?;
        let (old, new) = (&read[0], &read[1]);
        let mut codes = 0usize;
        let mut scales = 0usize;
        for i in 0..RECORDS {
            let base = i * 160;
            for j in 0..128 {
                if old[base + j] != new[base + j] {
                    codes += 1;
                }
            }
            for j in 128..132 {
                if old[base + j] != new[base + j] {
                    scales += 1;
                }
            }
        }
        report.push((format!("quant4 codes differ of {}", RECORDS * 128), codes as f64));
        report.push((format!("quant4 scales differ of {}", RECORDS * 4), scales as f64));
    }

    // Timing: `n` launches submitted together. `old us` is four `quantize_rows`, `new us` one
    // `quantize_rows_x4`.
    {
        let (_old_all, old_parts) = outputs(device).await?;
        let t = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            for f in 0..4 {
                let xin: QuantIn = tensor(&in_parts[f])?;
                let mut xout: QuantOut = tensor(&old_parts[f])?;
                work.push(pending(launch(quantize_rows, (&mut *device, &xin, &mut xout)).submit()));
            }
        }
        for w in work {
            w.await?;
        }
        report.push(("old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }
    {
        let (new_all, _new_parts) = outputs(device).await?;
        let x4: QuantIn4 = tensor(&in_buf)?;
        let t = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            let mut xout4: QuantOut4 = tensor(&new_all)?;
            work.push(pending(launch(quantize_rows_x4, (&mut *device, &x4, &mut xout4)).submit()));
        }
        for w in work {
            w.await?;
        }
        report.push(("new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }
    Ok(report)
}