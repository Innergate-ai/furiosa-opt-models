//! Qwen4's routed experts' codes in "pairs of rows" order (innergate, 2026-12-25): a part's
//! gate/up codes as `m![Proj, Narrow / 2 # 258, Blk, Narrow % 2, G128]` and the down codes as
//! `m![Hidden / 2, NBlk, Hidden % 2, G128]`, so that rows `2j` and `2j + 1` of a projection lie
//! together. Prefill loads them twice as fast (measured on the chip: 1,180 against 593 GB/s);
//! values, arithmetic and the order of sums are untouched, only where bytes lie changes. The
//! scales after the codes (at `SCALES_AT`) stay as they are, and `PART_STRIDE`, `EXPERT_STRIDE`
//! and all offsets stay.
//!
//! `pair_image` is the host version of the permutation; `pair_experts8` does it on the chip,
//! loading each part through the old-order view and storing it through the pair-order view at the
//! same place, through one DM tensor, so the store waits for the load of those bytes.

use super::qwen4_bank::{Blk, G128, NBlk, Proj};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE, SCALES_AT};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};

type Chip = m![1];

/// The gate and up codes of one expert loaded through the old-order view: `[Proj, Narrow # 516, Blk,
/// G128]`, stored through the pair-order view at the same place.
type GuPair = DmTensor<f8e4m3, Chip, m![Proj], m![Narrow / 2], m![Blk, Narrow % 2, G128]>;
/// The down codes in DM: the pairs as `Down.codes`' slices, the element in the pair order.
type DownPair = DmTensor<
    f8e4m3,
    Chip,
    m![Hidden / 1024],
    m![Hidden / 128 % 8, Hidden / 4 % 32],
    m![Hidden % 4 / 2, NBlk, Hidden % 2, G128],
>;

/// Permute an image of whole parts of `PART_STRIDE` bytes in the order gate, up, down, ... from
/// the old order of an expert's codes to the pair order: each part's codes through a scratch copy
/// of the part, its scales (the part's last `PART_STRIDE - SCALES_AT` bytes) untouched.
pub fn pair_image(image: &mut [u8]) {
    for (part, chunk) in image.chunks_exact_mut(PART_STRIDE).enumerate() {
        let (codes, _scales) = chunk.split_at_mut(SCALES_AT);
        let scratch = codes.to_vec();
        // Two rows a pair; in the mapping algebra `Hidden % 2` and `Narrow % 2` are the pair's
        // two rows, so a pair lies as `2 * G128` bytes per block.
        if part % 3 == 2 {
            // Down: row 2j and 2j + 1's blocks of 128 lie together, NBlk a block apart.
            for j in 0..Hidden::SIZE / 2 {
                for n in 0..NBlk::SIZE {
                    for q in 0..2 {
                        let from = (2 * j + q) * NBlk::SIZE * G128::SIZE + n * G128::SIZE;
                        let to = j * NBlk::SIZE * 2 * G128::SIZE + n * 2 * G128::SIZE + q * G128::SIZE;
                        codes[to..to + G128::SIZE].copy_from_slice(&scratch[from..from + G128::SIZE]);
                    }
                }
            }
        } else {
            // Gate and up: row 2j and 2j + 1's blocks of 128 lie together, Blk a block apart.
            for j in 0..Narrow::SIZE / 2 {
                for b in 0..Blk::SIZE {
                    for q in 0..2 {
                        let from = (2 * j + q) * Blk::SIZE * G128::SIZE + b * G128::SIZE;
                        let to = j * Blk::SIZE * 2 * G128::SIZE + b * 2 * G128::SIZE + q * G128::SIZE;
                        codes[to..to + G128::SIZE].copy_from_slice(&scratch[from..from + G128::SIZE]);
                    }
                }
            }
        }
    }
}

/// One expert's codes permuted in place: the gate and up codes loaded through the old-order view
/// and stored through the pair-order view at the same place, then the down codes the same way.
/// Load and store go through one DM tensor, so the data dependency holds the store until the load
/// of those bytes has ended; each part's DM tensor is its own, so one expert's three parts are
/// independent of the next's. Up starts a part (516 rows) after gate; the four rows of scales in
/// between are padding of the views, not written.
fn pair_expert8(device: &mut Device, bank: &mut HbmBuffer, base: usize) {
    let gu: GuPair = {
        let old = HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, base);
        old.to_dm(&mut device.tdma)
    };
    gu.view().to_hbm_view(
        &mut device.tdma,
        HbmTensorViewMut::<f8e4m3, Chip, m![Proj, Narrow / 2 #{!} 258, Blk, Narrow % 2, G128]>::new(
            bank, base,
        ),
    );
    let down: DownPair = {
        let old = HbmTensorView::<f8e4m3, Chip, m![Hidden, NBlk, G128]>::new(
            bank,
            base + 2 * PART_STRIDE,
        );
        old.to_dm(&mut device.tdma)
    };
    down.view().to_hbm_view(
        &mut device.tdma,
        HbmTensorViewMut::<f8e4m3, Chip, m![Hidden / 2, NBlk, Hidden % 2, G128]>::new(
            bank,
            base + 2 * PART_STRIDE,
        ),
    );
}

/// Experts `first .. first + 8`'s codes permuted in place from the old order to the pair order.
/// The eight experts are written out, not looped: a rolled `for` here left the compiler with an
/// empty loop body (map.sh showed no DMAs), as `#[unroll]` hits an internal compiler error.
#[device(chip = 1)]
pub fn pair_experts8(device: &mut Device, bank: &mut HbmBuffer, first: &HbmScalar<usize>) {
    let first = first.to_spm(&mut device.tdma);
    let base = first * EXPERT_STRIDE;
    pair_expert8(device, bank, base);
    pair_expert8(device, bank, base + EXPERT_STRIDE);
    pair_expert8(device, bank, base + 2 * EXPERT_STRIDE);
    pair_expert8(device, bank, base + 3 * EXPERT_STRIDE);
    pair_expert8(device, bank, base + 4 * EXPERT_STRIDE);
    pair_expert8(device, bank, base + 5 * EXPERT_STRIDE);
    pair_expert8(device, bank, base + 6 * EXPERT_STRIDE);
    pair_expert8(device, bank, base + 7 * EXPERT_STRIDE);
}

/// All 256 experts of `bank`'s codes permuted to the pair order: the 32 launches of 8 experts,
/// awaited. `bank` is aliased once, as a launch takes the object's address table only the first
/// time.
pub async fn pair_bank(device: &mut Device, bank: &HbmBuffer) -> std::io::Result<()> {
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut bank = bank.alias(..).map_err(other)?;
    for group in 0..32 {
        let first = HbmScalar::from_host(group * 8, &mut device.pdma)
            .await
            .map_err(other)?;
        launch(pair_experts8, (&mut *device, &mut bank, &first))
            .await
            .map_err(other)?;
    }
    Ok(())
}

/// A random bank of 256 experts (`(position * odd constant)` hash bytes) uploaded in the old
/// order, [`pair_bank`], read back, compared with [`pair_image`] of the same bytes over all bytes,
/// scales included: `pair bytes differ of N`, then `pair us a bank`.
pub async fn pair_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
    for (position, byte) in image.iter_mut().enumerate() {
        *byte = ((position as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 45) as u8;
    }
    let expected = {
        let mut expected = image.clone();
        pair_image(&mut expected);
        expected
    };
    let host = HostBuffer::from_vec(image);
    let bank = host
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    pair_bank(device, &bank).await?;
    let mut got = vec![0u8; EXPERTS * EXPERT_STRIDE];
    let whole = bank.slice(0, ..).map_err(other)?;
    device
        .pdma
        .to_host(vec![(whole, got.as_mut_slice())])
        .await
        .map_err(other)?;
    let differ = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a != b)
        .count();
    let mut report = vec![(
        format!("pair bytes differ of {}", EXPERTS * EXPERT_STRIDE),
        differ as f64,
    )];
    let t = Instant::now();
    for _ in 0..n {
        pair_bank(device, &bank).await?;
    }
    report.push(("pair us a bank".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}
