//! `qwen4_bank8`'s routed experts with every expert's scales gathered once a launch (innergate, 2026-12-25): there a
//! launch of 16 users has 256 transfers of 8 KB scales, about a quarter of its transfer cycles, each mostly fixed
//! cost. Here the packed picks become byte offsets on the chip and two gathers bring all users' scales; a user's
//! passes read its tile. The passes are `qwen4_bank8::oct_early` itself, so the bits.

use super::qwen4_bank::{Blk, Chip, DCl, DSl, G128, GCl, GSl, NBlk, PickHalf, Proj, RowsPicked, RowsWeights, RowsX, U16};
use super::qwen4_bank::{rows_word, store_row};
use super::qwen4_bank8::{DownScales, E8x, GuScales, OctLoads, load_oct, oct_early};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE, SCALES_AT};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};

/// `QWEN4_BANK8H=0`: a transfer for every expert's scales.
pub(crate) fn bank8h() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BANK8H").map_or(true, |v| v != "0"))
}

// A packed word's four picks; the bank of 256 experts in steps of one part's 8 KB of scales.
axes![Four = 4, Steps = 99072, Parts = 768];
const _: () = assert!(Steps::SIZE * 8192 == 256 * EXPERT_STRIDE);

type Words = DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![PickHalf, 1 # 2]>;
type AllGu = DmTensor<f32, Chip, GCl, GSl, m![U16, E8x, Blk]>;
type AllDown = DmTensor<f32, Chip, DCl, DSl, m![U16, E8x, NBlk]>;

/// `expert * EXPERT_STRIDE + at` of every pick, in order.
fn offsets(device: &mut Device, words: &Words, at: i32) -> DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![E8x]> {
    // SAFETY: a word's four low bytes are its picks, lowest first; the word after it is padding.
    let picks = unsafe { words.view().reinterpret::<i8, m![PickHalf, Four # 8]>() };
    let out: DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![PickHalf, Four]> = device
        .main
        .begin(picks)
        .fetch::<m![PickHalf], m![Four # 8]>()
        .fetch_cast::<i32>()
        .collect::<m![PickHalf], m![Four # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        // Experts from 128 on come sign-extended.
        .vector_logic(LogicBinaryOpI32::BitAnd, 255)
        .vector_fxp(FxpBinaryOp::MulInt, const { EXPERT_STRIDE as i32 })
        .vector_fxp(FxpBinaryOp::AddFxp, at)
        .vector_final()
        .commit_trim::<m![Four]>()
        .commit();
    // SAFETY: two words of four picks are the eight experts in order.
    unsafe { out.reshape() }
}

/// The scales of every user's experts.
fn all_scales(device: &mut Device, bank: &HbmBuffer, picked: &RowsPicked) -> (AllGu, AllDown) {
    let words: Words = picked.view().to_dm(&mut device.tdma);
    let gate = offsets(device, &words, const { SCALES_AT as i32 });
    let up = offsets(device, &words, const { (PART_STRIDE + SCALES_AT) as i32 });
    let down = offsets(device, &words, const { (2 * PART_STRIDE + SCALES_AT) as i32 });
    let mut gu_at: HbmTensor<i32, Chip, m![Proj, U16, E8x]> = HbmTensor::new();
    gate.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![Proj = 1 #{!} 2, U16, E8x]>(0));
    up.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![Proj = 1 #{!} 2, U16, E8x]>(1));
    let mut down_at: HbmTensor<i32, Chip, m![U16, E8x]> = HbmTensor::new();
    down.view().to_hbm_view(&mut device.tdma, down_at.view_mut());

    // A gather fills one slice of each pair with the same scales; the copy gives the other its own.
    let one: DmTensor<f32, Chip, GCl, m![Narrow / 4, 1 # 2], m![U16, E8x, Blk]> =
        HbmTensorView::<f32, Chip, m![Steps, Narrow / 4, Blk]>::new(bank, 0)
            .gather::<m![Steps], m![Narrow / 4, Blk]>()
            .by_byte_offsets(&gu_at)
            .to_dm(&mut device.tdma);
    let mut gu: AllGu = DmTensor::new();
    one.view().to_dm_view(&mut device.tdma, gu.view_mut());
    let down: AllDown = HbmTensorView::<f32, Chip, m![Steps, Hidden / 4, NBlk]>::new(bank, 0)
        .gather::<m![Steps], m![Hidden / 4, NBlk]>()
        .by_byte_offsets(&down_at)
        .to_dm(&mut device.tdma);
    (gu, down)
}

/// User `u`'s part of them.
fn of_user((gu, down): &(AllGu, AllDown), u: usize) -> (GuScales<'_>, DownScales<'_>) {
    (
        gu.view().tile::<m![U16], 1, m![1 # U16, E8x, Blk]>(u).unpad::<m![E8x, Blk]>(),
        down.view().tile::<m![U16], 1, m![1 # U16, E8x, NBlk]>(u).unpad::<m![E8x, NBlk]>(),
    )
}

/// `load_oct` without the scales' stages.
#[allow(clippy::too_many_arguments)]
fn load_codes(
    device: &mut Device,
    bank: &HbmBuffer,
    words: (usize, usize),
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut OctLoads,
    stage: usize,
) {
    if stage == 0 || stage % 2 == 1 {
        load_oct(device, bank, words, weights, x, u, q, stage);
    }
}

macro_rules! bank_rows_h {
    ($(#[$doc:meta])* $name:ident, $rows:literal) => {
        $(#[$doc])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            picked: &RowsPicked,
            weights: &RowsWeights,
            x: &RowsX,
            out: &mut RowsX,
        ) {
            let scales = all_scales(device, bank, picked);
            let mut a = OctLoads::new();
            let w = (rows_word(device, picked, 0, 0), rows_word(device, picked, 0, 1));
            // Written out: in a macro `#[unroll]` leaves a loop with a branch for every stage.
            load_oct(device, bank, w, weights, x, 0, &mut a, 0);
            load_oct(device, bank, w, weights, x, 0, &mut a, 1);
            load_oct(device, bank, w, weights, x, 0, &mut a, 3);
            load_oct(device, bank, w, weights, x, 0, &mut a, 5);
            load_oct(device, bank, w, weights, x, 0, &mut a, 7);
            load_oct(device, bank, w, weights, x, 0, &mut a, 9);
            load_oct(device, bank, w, weights, x, 0, &mut a, 11);
            load_oct(device, bank, w, weights, x, 0, &mut a, 13);
            load_oct(device, bank, w, weights, x, 0, &mut a, 15);
            load_oct(device, bank, w, weights, x, 0, &mut a, 17);
            load_oct(device, bank, w, weights, x, 0, &mut a, 19);
            load_oct(device, bank, w, weights, x, 0, &mut a, 21);
            load_oct(device, bank, w, weights, x, 0, &mut a, 23);
            load_oct(device, bank, w, weights, x, 0, &mut a, 25);
            load_oct(device, bank, w, weights, x, 0, &mut a, 27);
            load_oct(device, bank, w, weights, x, 0, &mut a, 29);
            load_oct(device, bank, w, weights, x, 0, &mut a, 31);
            for u in 0..$rows / 2 - 1 {
                let mut b = OctLoads::new();
                let n = (rows_word(device, picked, 2 * u + 1, 0), rows_word(device, picked, 2 * u + 1, 1));
                let first = oct_early(device, &a, of_user(&scales, 2 * u), |device: &mut Device, stage| {
                    load_codes(device, bank, n, weights, x, 2 * u + 1, &mut b, stage)
                });
                let mut c = OctLoads::new();
                let m = (rows_word(device, picked, 2 * u + 2, 0), rows_word(device, picked, 2 * u + 2, 1));
                let second = oct_early(device, &b, of_user(&scales, 2 * u + 1), |device: &mut Device, stage| {
                    load_codes(device, bank, m, weights, x, 2 * u + 2, &mut c, stage)
                });
                store_row(device, &first, out, 2 * u);
                store_row(device, &second, out, 2 * u + 1);
                a = c;
            }
            let mut b = OctLoads::new();
            let n = (rows_word(device, picked, $rows - 1, 0), rows_word(device, picked, $rows - 1, 1));
            let first = oct_early(device, &a, of_user(&scales, $rows - 2), |device: &mut Device, stage| {
                load_codes(device, bank, n, weights, x, $rows - 1, &mut b, stage)
            });
            store_row(device, &first, out, $rows - 2);
            let second = oct_early(device, &b, of_user(&scales, $rows - 1), |_: &mut Device, _| {});
            store_row(device, &second, out, $rows - 1);
        }
    };
}

bank_rows_h!(
    /// `bank_rows16_e8` with all scales gathered first.
    bank_rows16_h,
    16
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 14 rows.
    bank_rows14_h,
    14
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 12 rows.
    bank_rows12_h,
    12
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 10 rows.
    bank_rows10_h,
    10
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 8 rows.
    bank_rows8_h,
    8
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 6 rows.
    bank_rows6_h,
    6
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 4 rows.
    bank_rows4_h,
    4
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 2 rows.
    bank_rows2_h,
    2
);

/// Byte offsets of every user's gate and up codes, and of the down codes.
type GuAt = HbmTensor<i32, Chip, m![U16, Proj, E8x]>;
type DownAt = HbmTensor<i32, Chip, m![U16, E8x]>;

fn code_offsets(device: &mut Device, picked: &RowsPicked) -> (GuAt, DownAt) {
    let words: Words = picked.view().to_dm(&mut device.tdma);
    let gate = offsets(device, &words, 0);
    let up = offsets(device, &words, const { PART_STRIDE as i32 });
    let down = offsets(device, &words, const { (2 * PART_STRIDE) as i32 });
    let mut gu_at: GuAt = HbmTensor::new();
    gate.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![U16, Proj = 1 #{!} 2, E8x]>(0));
    up.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![U16, Proj = 1 #{!} 2, E8x]>(1));
    let mut down_at: DownAt = HbmTensor::new();
    down.view().to_hbm_view(&mut device.tdma, down_at.view_mut());
    (gu_at, down_at)
}

/// User `u`'s loads with the codes in two gathers, which take the experts from HBM: the core never waits for the
/// picks (two reads a user, ~2,900 cycles each with nothing else running). The gate/up codes go out first, the down
/// codes behind the copies between the clusters.
#[allow(clippy::too_many_arguments)]
fn load_gathered(
    device: &mut Device,
    bank: &HbmBuffer,
    at: &(GuAt, DownAt),
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut OctLoads,
    stage: usize,
    (gu_stage, down_stage): (usize, usize),
) {
    if stage == 0 {
        load_oct(device, bank, (0, 0), weights, x, u, q, 0);
    }
    if stage == gu_stage {
            // A gather takes its offsets from a whole tensor.
            let mut o: HbmTensor<i32, Chip, m![Proj, E8x]> = HbmTensor::new();
            at.0.view().tile::<m![U16], 1, m![U16 = 1 # 16, Proj, E8x]>(u).to_hbm_view(&mut device.tdma, o.view_mut());
            q.gu = HbmTensorView::<f8e4m3, Chip, m![Parts, Narrow / 2, Blk, Narrow % 2, G128]>::new(bank, 0)
                .gather::<m![Parts], m![Narrow / 2, Blk, Narrow % 2, G128]>()
                .by_byte_offsets(&o)
                .to_dm(&mut device.tdma);
    }
    if stage == down_stage {
            let mut o: HbmTensor<i32, Chip, m![E8x]> = HbmTensor::new();
            at.1.view().tile::<m![U16], 1, m![U16 = 1 # 16, E8x]>(u).to_hbm_view(&mut device.tdma, o.view_mut());
            q.down = HbmTensorView::<f8e4m3, Chip, m![Parts, Hidden / 2, NBlk, Hidden % 2, G128]>::new(bank, 0)
                .gather::<m![Parts], m![Hidden / 2, NBlk, Hidden % 2, G128]>()
                .by_byte_offsets(&o)
                .to_dm(&mut device.tdma);
    }
}

macro_rules! bank_rows_g {
    ($(#[$doc:meta])* $name:ident, $rows:literal, $at:expr) => {
        $(#[$doc])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            picked: &RowsPicked,
            weights: &RowsWeights,
            x: &RowsX,
            out: &mut RowsX,
        ) {
            let scales = all_scales(device, bank, picked);
            let at = code_offsets(device, picked);
            let mut a = OctLoads::new();
            load_gathered(device, bank, &at, weights, x, 0, &mut a, 0, $at);
            load_gathered(device, bank, &at, weights, x, 0, &mut a, $at.0, $at);
            load_gathered(device, bank, &at, weights, x, 0, &mut a, $at.1, $at);
            for u in 0..$rows / 2 - 1 {
                let mut b = OctLoads::new();
                let first = oct_early(device, &a, of_user(&scales, 2 * u), |device: &mut Device, stage| {
                    load_gathered(device, bank, &at, weights, x, 2 * u + 1, &mut b, stage, $at)
                });
                let mut c = OctLoads::new();
                let second = oct_early(device, &b, of_user(&scales, 2 * u + 1), |device: &mut Device, stage| {
                    load_gathered(device, bank, &at, weights, x, 2 * u + 2, &mut c, stage, $at)
                });
                store_row(device, &first, out, 2 * u);
                store_row(device, &second, out, 2 * u + 1);
                a = c;
            }
            let mut b = OctLoads::new();
            let first = oct_early(device, &a, of_user(&scales, $rows - 2), |device: &mut Device, stage| {
                load_gathered(device, bank, &at, weights, x, $rows - 1, &mut b, stage, $at)
            });
            store_row(device, &first, out, $rows - 2);
            let second = oct_early(device, &b, of_user(&scales, $rows - 1), |_: &mut Device, _| {});
            store_row(device, &second, out, $rows - 1);
        }
    };
}

bank_rows_g!(
    /// [`bank_rows16_h`] with a user's codes in two gathers.
    bank_rows16_g,
    16,
    (1, 18)
);
bank_rows_g!(
    /// [`bank_rows16_g`] with the gathers behind the passes: the down codes behind the gate/up ones, then the reverse.
    bank_rows16_gb,
    16,
    (34, 33)
);

/// `qwen4_bank8::submit` of these kernels: the smallest even count that covers `users`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit(
    device: &mut Device,
    users: usize,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) -> super::qwen4_arena::Pending {
    use super::qwen4_arena::pending;
    let args = (device, bank, picked, weights, x, out);
    match users.div_ceil(2) * 2 {
        0..=2 => pending(launch(bank_rows2_h, args).submit()),
        4 => pending(launch(bank_rows4_h, args).submit()),
        6 => pending(launch(bank_rows6_h, args).submit()),
        8 => pending(launch(bank_rows8_h, args).submit()),
        10 => pending(launch(bank_rows10_h, args).submit()),
        12 => pending(launch(bank_rows12_h, args).submit()),
        14 => pending(launch(bank_rows14_h, args).submit()),
        _ => pending(launch(bank_rows16_h, args).submit()),
    }
}

/// The kernels here against `qwen4_bank8`'s on a random bank of 256 experts, 16 and 6 users, every output prefilled,
/// twice: values whose bits differ, non-finite values, the largest magnitude, then microseconds a launch.
pub async fn bank8h_check(
    device: &mut Device,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;

    // Finite E4M3 codes and scales that keep the sums near 1; the kernels share the layout.
    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
    for part in image.chunks_exact_mut(PART_STRIDE) {
        let (codes, scales) = part.split_at_mut(SCALES_AT);
        for word in codes.chunks_exact_mut(8) {
            word.copy_from_slice(&next().to_le_bytes());
            for b in word {
                if *b & 0x7f == 0x7f {
                    *b ^= 1;
                }
            }
        }
        for scale in scales.chunks_exact_mut(4) {
            scale.copy_from_slice(&(3e-4 * (0.5 + unit(next()))).to_le_bytes());
        }
    }
    let bank = HostBuffer::from_vec(super::qwen4_bank::bank_image(image));
    let bank = bank
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;

    let rows = U16::SIZE;
    let mut picks = vec![[0usize; 8]; rows];
    for (u, row) in picks.iter_mut().enumerate() {
        for k in 0..8 {
            row[k] = loop {
                let e = next() as usize % EXPERTS;
                if !row[..k].contains(&e) {
                    break e;
                }
            };
        }
        // The top bit of a packed word, and expert 0, in every position.
        row[u % 8] = if u < 8 { EXPERTS - 1 } else { 0 };
        // Experts from 128 on in every byte of a word: signed bytes.
        let k = (u + 3) % 8;
        row[k] = 128 + (u * 7 + 1) % 120;
    }
    let weights: Vec<f32> = (0..rows * 8).map(|_| 0.02 + 0.2 * unit(next())).collect();
    let x: Vec<bf16> = (0..rows * Hidden::SIZE)
        .map(|_| {
            let v = 2.0 * unit(next()) - 1.0;
            bf16::from_f32(v + 4.0 * v * v * v)
        })
        .collect();

    async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let host = HostBuffer::from_vec(bytes);
        host.slice(..)
            .map_err(other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)
    }
    let bf16s = |v: &[bf16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    // `[.., 1 # 8]` of FP32: the value first of eight lanes.
    let lanes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|v| {
                let mut lane = [0u8; 32];
                lane[..4].copy_from_slice(&v.to_le_bytes());
                lane
            })
            .collect()
    };
    let words: Vec<u8> = picks
        .iter()
        .flat_map(|row| [&row[..4], &row[4..]].map(<[usize]>::to_vec))
        .flat_map(|four| {
            let word = (0..4).fold(0u32, |w, k| w | (four[k] as u32) << (8 * k));
            (u64::from(word)).to_le_bytes()
        })
        .collect();

    let all_picked: RowsPicked = tensor(&upload(device, words).await?)?;
    let all_weights: RowsWeights = tensor(&upload(device, lanes(&weights)).await?)?;
    let all_x: RowsX = tensor(&upload(device, bf16s(&x)).await?)?;
    let mut report = Vec::new();
    // The kernels with the codes gathered too: bits against `bank_rows16_e8`, then microseconds.
    let mut out: RowsX = HbmTensor::alloc(device).map_err(other)?;
    super::qwen4_bank8::submit(device, 16, &bank, &all_picked, &all_weights, &all_x, &mut out).await?;
    let old = out.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
    macro_rules! gathered {
        ($name:literal, $kernel:expr) => {
            for _ in 0..2 {
                out = tensor(&upload(device, vec![0xff; rows * Hidden::SIZE * 2]).await?)?;
                launch($kernel, (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out)).await.map_err(other)?;
                let new = out.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
                let differ = old.iter().zip(&new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                report.push((format!("{} differ of {}", $name, old.len()), differ as f64));
            }
            let t = Instant::now();
            let mut work = Vec::new();
            for _ in 0..n {
                let args = (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out);
                work.push(super::qwen4_arena::pending(launch($kernel, args).submit()));
            }
            for w in work {
                w.await?;
            }
            report.push((format!("{} us", $name), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        };
    }
    gathered!("g", bank_rows16_g);
    gathered!("gb", bank_rows16_gb);
    for users in [16usize, 6, 2] {
        // Twice: a launch that differs from its repeat is a race, not a formula.
        for _ in 0..2 {
            let mut outs = Vec::new();
            for new in [false, true] {
                // Different fill, so rows neither kernel wrote would differ.
                let fill = vec![if new { 0xff } else { 0x7f }; rows * Hidden::SIZE * 2];
                let mut out: RowsX = tensor(&upload(device, fill).await?)?;
                let run = if new { submit } else { super::qwen4_bank8::submit };
                run(device, users, &bank, &all_picked, &all_weights, &all_x, &mut out).await?;
                outs.push(out.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec());
            }
            let kept = users * Hidden::SIZE;
            let (old, new) = (&outs[0][..kept], &outs[1][..kept]);
            let differ = old.iter().zip(new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push((format!("bank8h {users} differ of {kept}"), differ as f64));
            report.push((format!("bank8h {users} non-finite"), new.iter().filter(|v| !v.to_f32().is_finite()).count() as f64));
            report.push((format!("bank8h {users} largest"), f64::from(new.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())))));
        }
        for new in [false, true] {
            let mut out: RowsX = HbmTensor::alloc(device).map_err(other)?;
            let run = if new { submit } else { super::qwen4_bank8::submit };
            let t = Instant::now();
            let mut work = Vec::new();
            for _ in 0..n {
                work.push(run(device, users, &bank, &all_picked, &all_weights, &all_x, &mut out));
            }
            for w in work {
                w.await?;
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
            report.push((format!("{} us {users}", if new { "new" } else { "old" }), us));
        }
    }
    Ok(report)
}
