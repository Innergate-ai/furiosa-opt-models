//! One-row BF16 projections with each slice holding whole weight rows (innergate, 2026-12-11), as
//! our Flash-Next vISA GEMVs read them at 1.1-1.2 TB/s: a slice's rows are one contiguous run of
//! HBM, the input row is copied to every slice, and no sum crosses slices. fom's one-row
//! projection splits each row over two slices and reads 4-row tiles (~420 GB/s measured).

use super::qwen4_project::{Dense, Half, Hidden, Row, Wide, dense};
use furiosa_opt_std::prelude::*;
use std::io;

type Chip = m![1];
type Cl = m![Wide / 4096];
type Sl = m![Wide / 16 % 256];

/// `w x` for an [8192, 2048] weight, 16 rows a slice over both clusters.
#[device(chip = 1)]
pub fn gemv_wide(device: &mut Device, w: &Dense<Hidden, Wide>, x: &Row<Hidden>) -> Row<Wide> {
    gemv_wide_body(device, w, x)
}

pub fn gemv_wide_body(device: &mut Device, w: &Dense<Hidden, Wide>, x: &Row<Hidden>) -> Row<Wide> {
    // The row lies over each half-cluster's 128 slices, 16 values a slice (16 KB of copies in all,
    // not 2 MB); the switch engine broadcasts it into every slice's TRF.
    let x: DmTensor<bf16, Chip, Cl, m![Wide / 2048 % 2, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, Cl, Sl, m![1], m![1, Hidden]> = device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<Sl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 16, Hidden]> = w.to_dm(&mut device.tdma);
    let out: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 16]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Wide % 16, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Wide % 16, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Wide % 16, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Wide % 16, 1]>()
        .contract_lane::<m![Wide % 16, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Wide % 16 / 4], m![Wide % 4 # 16]>()
        .commit_trim::<m![Wide % 4]>()
        .commit();
    // 32-byte pieces pay a read-modify-write each in HBM: regroup into 256-byte runs first.
    let mut runs: DmTensor<bf16, Chip, Cl, m![Wide / 128 % 32 # 256], m![Wide % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.to_hbm(&mut device.tdma)
}

/// `w x` for a [4096, 2048] weight (`in_proj_z`), 8 rows a slice over both clusters.
pub fn gemv_to_half_body(
    device: &mut Device,
    w: &Dense<Hidden, Half>,
    x: &Row<Hidden>,
) -> Row<Half> {
    type Cl = m![Half / 2048];
    type Sl = m![Half / 8 % 256];
    let x: DmTensor<bf16, Chip, Cl, m![Half / 1024 % 2, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, Cl, Sl, m![1], m![1, Hidden]> = device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<Sl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, Cl, Sl, m![Half % 8, Hidden]> = w.to_dm(&mut device.tdma);
    let out: DmTensor<bf16, Chip, Cl, Sl, m![Half % 8]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Half % 8, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Half % 8, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Half % 8, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Half % 8, 1]>()
        .contract_lane::<m![Half % 8, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Half % 8 / 4], m![Half % 4 # 16]>()
        .commit_trim::<m![Half % 4]>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Half / 128 % 16 # 256], m![Half % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.to_hbm(&mut device.tdma)
}

/// `w x` for a [2048, 4096] weight (`out_proj`, `o_proj`), 4 rows a slice over both clusters; the
/// 4096-value row is switch-broadcast over each cluster's 256 slices.
pub fn gemv_from_half_body(
    device: &mut Device,
    w: &Dense<Half, Hidden>,
    x: &Row<Half>,
) -> Row<Hidden> {
    type Cl = m![Hidden / 1024];
    type Sl = m![Hidden / 4 % 256];
    let x: DmTensor<bf16, Chip, Cl, m![Half / 16], m![Half % 16]> = x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, Cl, Sl, m![1], m![1, Half]> = device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Half % 16]>()
        .switch::<Sl, m![Half / 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Half / 16], m![Half % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, Cl, Sl, m![Hidden % 4, Half]> = w.to_dm(&mut device.tdma);
    let out: DmTensor<bf16, Chip, Cl, Sl, m![Hidden % 4]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Hidden % 4, Half / 16], m![Half % 16]>()
        .collect::<m![Hidden % 4, Half / 16], m![Half % 16]>()
        .contract_outer::<m![Hidden % 4, Half / 32, 1], m![Half % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Hidden % 4, 1]>()
        .contract_lane::<m![Hidden % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Hidden / 128 % 8 # 256], m![Hidden % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.to_hbm(&mut device.tdma)
}

/// The half projections as kernels (for checks against fom's `dense`).
#[device(chip = 1)]
pub fn gemv_to_half(device: &mut Device, w: &Dense<Hidden, Half>, x: &Row<Hidden>) -> Row<Half> {
    gemv_to_half_body(device, w, x)
}
#[device(chip = 1)]
pub fn gemv_from_half(device: &mut Device, w: &Dense<Half, Hidden>, x: &Row<Half>) -> Row<Hidden> {
    gemv_from_half_body(device, w, x)
}

/// `gemv_wide` against fom's `dense` on random rows: (name, value) pairs of agreement and the
/// microseconds a launch of each takes, awaited, over `n` runs.
pub async fn check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |count: usize, scale: f32| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                bf16::from_f32(scale * (2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0))
            })
            .collect()
    };
    let w: Dense<Hidden, Wide> =
        HostTensor::<bf16, m![Wide, Hidden]>::from_vec(random(8192 * 2048, 0.05))
            .to_hbm::<Chip, m![Wide, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let x: Row<Hidden> = HostTensor::<bf16, m![Hidden]>::from_vec(random(2048, 1.0))
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let fast: Row<Wide> = launch(gemv_wide, (&mut *device, &w, &x))
        .await
        .map_err(other)?;
    let slow: Row<Wide> = launch(dense, (&mut *device, &w, &x)).await.map_err(other)?;
    let fast = fast
        .to_host::<m![Wide]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let slow = slow
        .to_host::<m![Wide]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let equal = fast.iter().zip(&slow).filter(|(a, b)| a == b).count();
    let worst = fast
        .iter()
        .zip(&slow)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / b.to_f32().abs().max(1e-2))
        .fold(0f32, f32::max);
    let mut out = vec![
        ("equal share".to_string(), equal as f64 / fast.len() as f64),
        ("worst relative difference".to_string(), worst as f64),
    ];
    for (name, fast_kernel) in [("fom dense us", false), ("gemv_wide us", true)] {
        let t = Instant::now();
        for _ in 0..n {
            if fast_kernel {
                launch(gemv_wide, (&mut *device, &w, &x))
                    .await
                    .map_err(other)?;
            } else {
                launch(dense, (&mut *device, &w, &x)).await.map_err(other)?;
            }
        }
        out.push((name.to_string(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    }
    Ok(out)
}

// ---- The LM head (innergate, 2026-12-12): `gemv_wide` over the vocabulary in 8192-row chunks.
// fom's `dense[2048, 248320]` took 2.6 ms a generated token (~390 GB/s). The weight is uploaded
// padded with zero rows to 31 chunks (253,952 rows; a 32nd, all zero, is never read); chunk c+1's
// load is issued before chunk c's contraction, so the queue alternates one big load with chunk
// c's two small copies. The 5,632 logits of the zero rows are then overwritten with the lowest
// finite BF16, as the rest of the padded tail is, so the argmax never picks padding.
axes![HeadChunk = 32, HeadFix = 11, HeadBlock = 512, HeadIn = 512];

/// The LM head weight, [32, 8192, 2048]: rows past the vocabulary are zero.
pub type HeadWeight = HbmTensor<bf16, Chip, m![HeadChunk, Wide, Hidden]>;
/// The padded logits' 5,632 entries after the vocabulary that the zero rows write.
pub type HeadFixRow = HbmTensor<bf16, Chip, m![HeadFix, HeadIn]>;
type HeadRows = DmTensor<bf16, Chip, Cl, Sl, m![Wide % 16, Hidden]>;
type HeadLanes = TrfTensor<bf16, Chip, Cl, Sl, m![1], m![1, Hidden]>;

fn head_load(device: &mut Device, w: &HeadWeight, c: usize) -> HeadRows {
    w.view()
        .tile::<m![HeadChunk], 1, m![1 # 32, Wide, Hidden]>(c)
        .to_dm(&mut device.tdma)
}

fn head_chunk(
    device: &mut Device,
    rows: HeadRows,
    lanes: &HeadLanes,
    logits: &mut Row<super::qwen4_project::Padded>,
    c: usize,
) {
    let out: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 16]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Wide % 16, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Wide % 16, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Wide % 16, Hidden / 32, 1], m![Hidden % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Wide % 16, 1]>()
        .contract_lane::<m![Wide % 16, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Wide % 16 / 4], m![Wide % 4 # 16]>()
        .commit_trim::<m![Wide % 4]>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Wide / 128 % 32 # 256], m![Wide % 128]> =
        DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    // SAFETY: [262144] is [32, 8192] in order.
    let mut chunks: HbmTensorViewMut<'_, bf16, Chip, m![HeadChunk, Wide]> =
        unsafe { logits.view_mut().reshape() };
    runs.view().to_hbm_view(
        &mut device.tdma,
        chunks.tile::<m![HeadChunk], 1, m![1 #{!} 32, Wide]>(c),
    );
}

/// `logits = w x` over the padded vocabulary, then the zero rows' logits (512-blocks 485 to 495)
/// set to `fill`, one block a store: the tail cannot be a second argument, as a launch refuses
/// overlapping buffers ("the buffer range is in use").
#[device(chip = 1)]
pub fn lm_head(
    device: &mut Device,
    w: &HeadWeight,
    x: &Row<Hidden>,
    logits: &mut Row<super::qwen4_project::Padded>,
    fill: &HeadFixRow,
) {
    let xd: DmTensor<bf16, Chip, Cl, m![Wide / 2048 % 2, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: HeadLanes = device
        .sub
        .begin(xd.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<Sl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let r0 = head_load(device, w, 0);
    let r1 = head_load(device, w, 1);
    head_chunk(device, r0, &lanes, logits, 0);
    let r2 = head_load(device, w, 2);
    head_chunk(device, r1, &lanes, logits, 1);
    let r3 = head_load(device, w, 3);
    head_chunk(device, r2, &lanes, logits, 2);
    let r4 = head_load(device, w, 4);
    head_chunk(device, r3, &lanes, logits, 3);
    let r5 = head_load(device, w, 5);
    head_chunk(device, r4, &lanes, logits, 4);
    let r6 = head_load(device, w, 6);
    head_chunk(device, r5, &lanes, logits, 5);
    let r7 = head_load(device, w, 7);
    head_chunk(device, r6, &lanes, logits, 6);
    let r8 = head_load(device, w, 8);
    head_chunk(device, r7, &lanes, logits, 7);
    let r9 = head_load(device, w, 9);
    head_chunk(device, r8, &lanes, logits, 8);
    let r10 = head_load(device, w, 10);
    head_chunk(device, r9, &lanes, logits, 9);
    let r11 = head_load(device, w, 11);
    head_chunk(device, r10, &lanes, logits, 10);
    let r12 = head_load(device, w, 12);
    head_chunk(device, r11, &lanes, logits, 11);
    let r13 = head_load(device, w, 13);
    head_chunk(device, r12, &lanes, logits, 12);
    let r14 = head_load(device, w, 14);
    head_chunk(device, r13, &lanes, logits, 13);
    let r15 = head_load(device, w, 15);
    head_chunk(device, r14, &lanes, logits, 14);
    let r16 = head_load(device, w, 16);
    head_chunk(device, r15, &lanes, logits, 15);
    let r17 = head_load(device, w, 17);
    head_chunk(device, r16, &lanes, logits, 16);
    let r18 = head_load(device, w, 18);
    head_chunk(device, r17, &lanes, logits, 17);
    let r19 = head_load(device, w, 19);
    head_chunk(device, r18, &lanes, logits, 18);
    let r20 = head_load(device, w, 20);
    head_chunk(device, r19, &lanes, logits, 19);
    let r21 = head_load(device, w, 21);
    head_chunk(device, r20, &lanes, logits, 20);
    let r22 = head_load(device, w, 22);
    head_chunk(device, r21, &lanes, logits, 21);
    let r23 = head_load(device, w, 23);
    head_chunk(device, r22, &lanes, logits, 22);
    let r24 = head_load(device, w, 24);
    head_chunk(device, r23, &lanes, logits, 23);
    let r25 = head_load(device, w, 25);
    head_chunk(device, r24, &lanes, logits, 24);
    let r26 = head_load(device, w, 26);
    head_chunk(device, r25, &lanes, logits, 25);
    let r27 = head_load(device, w, 27);
    head_chunk(device, r26, &lanes, logits, 26);
    let r28 = head_load(device, w, 28);
    head_chunk(device, r27, &lanes, logits, 27);
    let r29 = head_load(device, w, 29);
    head_chunk(device, r28, &lanes, logits, 28);
    let r30 = head_load(device, w, 30);
    head_chunk(device, r29, &lanes, logits, 29);
    head_chunk(device, r30, &lanes, logits, 30);
    let t: DmTensor<bf16, Chip, m![1 # 2], m![1 # 256], m![HeadFix, HeadIn]> =
        fill.to_dm(&mut device.tdma);
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(0)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(485),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(1)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(486),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(2)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(487),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(3)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(488),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(4)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(489),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(5)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(490),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(6)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(491),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(7)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(492),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(8)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(493),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(9)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(494),
        );
    // SAFETY: [262144] is [512, 512] in order.
    let blocks: HbmTensorViewMut<'_, bf16, Chip, m![HeadBlock, HeadIn]> =
        unsafe { logits.view_mut().reshape() };
    t.view()
        .tile::<m![HeadFix], 1, m![1 # 11, HeadIn]>(10)
        .to_hbm_view(
            &mut device.tdma,
            blocks.tile::<m![HeadBlock], 1, m![1 #{!} 512, HeadIn]>(495),
        );
}

/// The router's logits `w x` for a [256, 2048] weight (innergate, 2026-12-13): 4 experts' rows a
/// slice (32 slices a cluster; a slice's output must be at least 8 bytes), the row switch-broadcast, the 256 logits regrouped into two
/// 256-byte runs before the store. fom's `Affine` stored them as 8-byte pieces from 64 slices,
/// each a read-modify-write in HBM (18k cycles for 512 bytes).
pub fn router_body(
    device: &mut Device,
    w: &Dense<Hidden, super::qwen4_project::Experts>,
    x: &Row<Hidden>,
) -> Row<super::qwen4_project::Experts> {
    use super::qwen4_project::Experts;
    type RCl = m![Experts / 128];
    type RSl = m![Experts / 4 % 32 # 256];
    let xd: DmTensor<bf16, Chip, RCl, m![1 # 2, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, RCl, RSl, m![1], m![1, Hidden]> = device
        .sub
        .begin(xd.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<RSl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, RCl, RSl, m![Experts % 4, Hidden]> = w.to_dm(&mut device.tdma);
    let out: DmTensor<bf16, Chip, RCl, RSl, m![Experts % 4]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Experts % 4, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Experts % 4, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Experts % 4, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Experts % 4, 1]>()
        .contract_lane::<m![Experts % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Experts % 4 # 16]>()
        .commit_trim::<m![Experts % 4]>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, RCl, m![1 # 256], m![Experts % 128]> = DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.to_hbm(&mut device.tdma)
}

/// `router_body` as a kernel (for checks against fom's `dense`).
#[device(chip = 1)]
pub fn router(
    device: &mut Device,
    w: &Dense<Hidden, super::qwen4_project::Experts>,
    x: &Row<Hidden>,
) -> Row<super::qwen4_project::Experts> {
    router_body(device, w, x)
}

/// `router_body` with the logits left in DM, one row in slice 0, for `qwen4_route::route_dm_body`.
pub fn router_dm_body(
    device: &mut Device,
    w: &Dense<Hidden, super::qwen4_project::Experts>,
    x: &Row<Hidden>,
) -> super::qwen4_route::LogitsDm {
    use super::qwen4_project::Experts;
    type RCl = m![Experts / 128];
    type RSl = m![Experts / 4 % 32 # 256];
    let xd: DmTensor<bf16, Chip, RCl, m![1 # 2, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, RCl, RSl, m![1], m![1, Hidden]> = device
        .sub
        .begin(xd.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<RSl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, RCl, RSl, m![Experts % 4, Hidden]> = w.to_dm(&mut device.tdma);
    let out: DmTensor<bf16, Chip, RCl, RSl, m![Experts % 4]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Experts % 4, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Experts % 4, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Experts % 4, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Experts % 4, 1]>()
        .contract_lane::<m![Experts % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Experts % 4 # 16]>()
        .commit_trim::<m![Experts % 4]>()
        .commit();
    let mut row: super::qwen4_route::LogitsDm = DmTensor::new();
    out.view().to_dm_view(&mut device.tdma, row.view_mut());
    row
}
