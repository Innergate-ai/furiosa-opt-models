//! Qwen4's hyper-connection mix in one kernel (innergate, 2026-12-12), the same roundings as
//! `qwen4_hc::hc_mix`'s chain of fom ops (each op's output in BF16), without their HBM round trips:
//! `mean_streams(bf16(bf16(sigmoid(bf16(up silu(bf16(down n))))) n))`.
//!
//! - `down` [256, 8192]: cluster `c` takes input half `c`; slice `r` reads its row's half (8 KB,
//!   one run) and the switch engine broadcasts the half, one 16-value packet a slice, into every
//!   slice's TRF. The two halves' FP32 sums meet in 16 slices, are rounded, then `silu`.
//! - `up` [8192, 256]: slice `j` of 512 takes hidden positions `4j..4j+4` of all 4 streams (16 rows,
//!   4 runs of 2 KB), so the stream mean never leaves the slice. The 2048 results are regrouped into
//!   256-byte runs before the store (32 small pieces would each pay a read-modify-write).

use super::qwen4_project::{Dense, Hidden, Row, Wide};
use furiosa_opt_std::prelude::*;

use super::qwen4_hc::{Rank, Streams};

axes![Part = 4, PartH = 2, PartQ = 2];

type Chip = m![1];
type Halves = m![Wide / 4096];
/// A `down` slice: quarter `Wide / 2048 % 2` of its cluster's half, rows `2k, 2k + 1`.
type DownSl = m![Wide / 2048 % 2, Rank / 2];
/// One cluster's slices for the `up` side: 4 hidden positions each.
type Quads = m![Hidden / 4 % 256];
type QuadCl = m![Hidden / 1024];

/// `hc_mix` fused; `down` and `up` as `qwen4_hc` holds them (`down` pre-divided by 4).
#[device(chip = 1)]
pub fn mix(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    normed: &Row<Wide>,
) -> Row<Hidden> {
    mix_body(device, down, up, normed)
}

pub fn mix_body(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    normed: &Row<Wide>,
) -> Row<Hidden> {
    // --- down: low = bf16(down n); cluster = input half, slice = (quarter of it, 2 rows) ---
    let x: DmTensor<bf16, Chip, Halves, m![Wide / 2048 % 2, Wide / 16 % 128], m![Wide % 16]> =
        normed.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, Halves, DownSl, m![1], m![1, Wide % 2048]> = device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Wide % 16]>()
        .switch::<DownSl, m![Wide / 16 % 128]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Wide / 16 % 128], m![Wide % 16]>()
        .to_trf();
    let rows: DmTensor<bf16, Chip, Halves, DownSl, m![Rank % 2, Wide % 2048]> =
        down.to_dm(&mut device.tdma);
    // `up`'s rows for this slice's 4 positions of each stream, and `n` alike, issued early.
    // SAFETY: 8192 rows are the 4 streams of 2048 in order.
    let up: HbmTensorView<'_, bf16, Chip, m![Streams, Hidden, Rank]> =
        unsafe { up.view().reshape() };
    let up_rows: DmTensor<bf16, Chip, QuadCl, Quads, m![Streams, Hidden % 4, Rank]> =
        up.to_dm(&mut device.tdma);
    // SAFETY: as above, for the normalized row.
    let n4: HbmTensorView<'_, bf16, Chip, m![Streams, Hidden]> = unsafe { normed.view().reshape() };
    let n_quads: DmTensor<bf16, Chip, QuadCl, Quads, m![Streams, Hidden % 4]> =
        n4.to_dm(&mut device.tdma);
    let partial: DmTensor<f32, Chip, Halves, DownSl, m![Rank % 2]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Rank % 2, Wide % 2048 / 16], m![Wide % 16]>()
        .collect::<m![Rank % 2, Wide % 2048 / 16], m![Wide % 16]>()
        .contract_outer::<m![Rank % 2, Wide % 2048 / 32, 1], m![Wide % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Rank % 2, 1]>()
        .contract_lane::<m![Rank % 2, 1], m![1 # 8]>(LaneMode::Interleaved)
        .transpose::<m![1], m![Rank % 2 # 8]>()
        .commit_trim::<m![Rank % 2]>()
        .commit();
    // The 4 parts of rows 16k..16k+16 into slice k of cluster 0.
    // SAFETY: cluster and quarter are the input's 4 parts, in order.
    let partial: DmTensor<f32, Chip, m![PartH], m![PartQ, Rank / 2], m![Rank % 2]> =
        unsafe { partial.reshape() };
    let mut parts: DmTensor<
        f32,
        Chip,
        m![1 # 2],
        m![Rank / 16 # 256],
        m![PartH, PartQ, Rank % 16],
    > = DmTensor::new();
    partial
        .view()
        .to_dm_view(&mut device.tdma, parts.view_mut());
    // SAFETY: [2, 2, 16] is [4, 16] in order.
    let parts: DmTensor<f32, Chip, m![1 # 2], m![Rank / 16 # 256], m![Part, Rank % 16]> =
        unsafe { parts.reshape() };
    let low: DmTensor<bf16, Chip, m![1 # 2], m![Rank / 16 # 256], m![Rank % 16]> = device
        .main
        .begin(parts.view())
        .fetch::<m![Part, Rank % 16 / 8], m![Rank % 8]>()
        .collect::<m![Part, Rank % 16 / 8], m![Rank % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Part, Rank % 16 / 4], m![Rank % 4]>()
        .vector_intra_slice_reduce::<Part, m![Rank % 16 / 4], m![Rank % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Rank % 16 / 8], m![Rank % 8]>()
        .vector_final()
        .cast::<bf16, m![Rank % 8 # 16]>()
        .commit_trim::<m![Rank % 8]>()
        .commit();
    let low: DmTensor<bf16, Chip, m![1 # 2], m![Rank / 16 # 256], m![Rank % 16]> = device
        .main
        .begin(low.view())
        .fetch::<m![Rank % 16 / 8], m![Rank % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rank % 16 / 8], m![Rank % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rank % 16 / 4], m![Rank % 4]>()
        // fom's `vector_silu`: x * sigmoid(x), x in the stash.
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![Rank % 16 / 8], m![Rank % 8]>()
        .vector_final()
        .cast::<bf16, m![Rank % 8 # 16]>()
        .commit_trim::<m![Rank % 8]>()
        .commit();
    // --- up: every slice needs all 256 of `low` ---
    // One copy of `low` in each group of 16 slices (a packet a slice), then the switch engine
    // broadcasts it within the group: a DMA to every slice was 8,192 pieces (27k cycles).
    let mut low_groups: DmTensor<
        bf16,
        Chip,
        QuadCl,
        m![Hidden / 64 % 16, Rank / 16],
        m![Rank % 16],
    > = DmTensor::new();
    low.view()
        .to_dm_view(&mut device.tdma, low_groups.view_mut());
    let low_lanes: TrfTensor<bf16, Chip, QuadCl, Quads, m![1], m![1, Rank]> = device
        .sub
        .begin(low_groups.view())
        .fetch::<m![1], m![Rank % 16]>()
        .switch::<Quads, m![Rank / 16]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Rank / 16], m![Rank % 16]>()
        .to_trf();
    let gate: DmTensor<bf16, Chip, QuadCl, Quads, m![Streams, Hidden % 4]> = device
        .main
        .begin(up_rows.view())
        .fetch::<m![Streams, Hidden % 4, Rank / 16], m![Rank % 16]>()
        .collect::<m![Streams, Hidden % 4, Rank / 16], m![Rank % 16]>()
        .contract_outer::<m![Streams, Hidden % 4, Rank / 32, 1], m![Rank % 32], _, _, _>(&low_lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Streams, Hidden % 4, 1]>()
        .contract_lane::<m![Streams, Hidden % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Streams], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    let gate: DmTensor<bf16, Chip, QuadCl, Quads, m![Streams, Hidden % 4]> = device
        .main
        .begin(gate.view())
        .fetch::<m![Streams], m![Hidden % 4]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![Hidden % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Hidden % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<m![Hidden % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    let n_vrf: VrfTensor<f32, Chip, QuadCl, Quads, m![Streams, Hidden % 4 # 8]> = device
        .sub
        .begin(n_quads.view())
        .fetch::<m![Streams], m![Hidden % 4]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![Hidden % 4 # 8]>()
        .to_vrf();
    let product: DmTensor<bf16, Chip, QuadCl, Quads, m![Streams, Hidden % 4]> = device
        .main
        .begin(gate.view())
        .fetch::<m![Streams], m![Hidden % 4]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![Hidden % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &n_vrf)
        .vector_widen_pad::<m![Hidden % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    let mean: DmTensor<bf16, Chip, QuadCl, Quads, m![Hidden % 4]> = device
        .main
        .begin(product.view())
        .fetch::<m![Streams], m![Hidden % 4]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![Hidden % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25_f32)
        .vector_intra_slice_reduce::<Streams, m![1], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![Hidden % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    let mut runs: DmTensor<
        bf16,
        Chip,
        m![Hidden / 1024],
        m![Hidden / 128 % 8 # 256],
        m![Hidden % 128],
    > = DmTensor::new();
    mean.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.to_hbm(&mut device.tdma)
}

/// [`mix`] against `qwen4_hc::hc_mix` on random weights and rows: (name, value) pairs of agreement
/// over `rows` rows, and the microseconds a launch of each takes, awaited, over `n` runs.
pub async fn check(
    device: &mut Device,
    rows: usize,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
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
    let down: Dense<Wide, Rank> =
        HostTensor::<bf16, m![Rank, Wide]>::from_vec(random(Rank::SIZE * Wide::SIZE, 0.02))
            .to_hbm::<Chip, m![Rank, Wide]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let up: Dense<Rank, Wide> =
        HostTensor::<bf16, m![Wide, Rank]>::from_vec(random(Wide::SIZE * Rank::SIZE, 0.1))
            .to_hbm::<Chip, m![Wide, Rank]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let mean: Dense<Wide, Hidden> = HostTensor::<bf16, m![Hidden, Wide]>::from_vec(vec![
            bf16::from_f32(0.0);
            Hidden::SIZE * Wide::SIZE
        ])
    .to_hbm::<Chip, m![Hidden, Wide]>(&mut device.pdma)
    .await
    .map_err(other)?;
    let (mut equal, mut total, mut worst) = (0usize, 0usize, 0f32);
    let mut x: Row<Wide> = HbmTensor::alloc(device).map_err(other)?;
    for _ in 0..rows {
        x = HostTensor::<bf16, m![Wide]>::from_vec(random(Wide::SIZE, 2.0))
            .to_hbm::<Chip, m![Wide]>(&mut device.pdma)
            .await
            .map_err(other)?;
        let fast: Row<Hidden> = launch(mix, (&mut *device, &down, &up, &x))
            .await
            .map_err(other)?;
        let slow: Row<Hidden> = launch(
            super::qwen4_hc::hc_mix,
            (&mut *device, &down, &up, &mean, &x),
        )
        .await
        .map_err(other)?;
        let fast = fast
            .to_host::<m![Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let slow = slow
            .to_host::<m![Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        equal += fast.iter().zip(&slow).filter(|(a, b)| a == b).count();
        total += fast.len();
        worst = fast
            .iter()
            .zip(&slow)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / b.to_f32().abs().max(1e-2))
            .fold(worst, f32::max);
    }
    let mut out = vec![
        ("equal share".to_string(), equal as f64 / total as f64),
        ("worst relative difference".to_string(), worst as f64),
    ];
    for (name, fused) in [("fom hc_mix us", false), ("mix us", true)] {
        let t = Instant::now();
        for _ in 0..n {
            if fused {
                launch(mix, (&mut *device, &down, &up, &x))
                    .await
                    .map_err(other)?;
            } else {
                launch(
                    super::qwen4_hc::hc_mix,
                    (&mut *device, &down, &up, &mean, &x),
                )
                .await
                .map_err(other)?;
            }
        }
        out.push((name.to_string(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    }
    Ok(out)
}
