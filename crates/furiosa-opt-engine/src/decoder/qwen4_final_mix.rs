//! The final hyper-connection mix over a decode step's 16 rows in one launch (innergate): the
//! first part of [`super::qwen4_front16_lap::moe_front_rows16_lap`], up to and including
//! [`super::qwen4_front16_lap::lap_mix_tail`], without the gates, the router and the shared
//! expert. The batched head's `users_head` runs it once for every user instead of the per-user
//! `hc_norm` + `qwen4_mix::mix` pair: the same formula, but summed in other tiles, so last bits can
//! differ from that pair ([`final_mix_check`] measures by how much). The norm and the mix tail are the
//! lap fronts' own helpers ([`super::qwen4_front16_lap::lap_norm_passes`], [`super::qwen4_front16_lap::lap_mix_tail`])
//! and the two contractions are [`super::qwen4_front16::contract_landed_split_dm`] and
//! [`super::qwen4_front16::contract_landed_split`] over the same slabs.
//!
//! The one place the kernel differs from the lap fronts: their first contraction pairs `down`
//! with the mixer's inject weight, and the final mixer has none. A single-matrix
//! `FWeightSplit<Wide, Rank>` does not fit the split-cluster layout — its slice tile comes from
//! `front_tile16(Wide, Rank / 2)`, and `front_tile_from(8, 8192, 128)` finds no tile (every
//! candidate fails `outputs % (8 * groups)` or the packet bounds) — so `down` is contracted
//! paired with itself: the partner half reads `down`'s bytes as a `Dense<Wide, Gates>` (`Rank`
//! and `Gates` are the same width), cluster 0 computes `down`'s outputs over all 16 rows exactly
//! as the lap fronts' cluster 0 computes them, and cluster 1 computes `down`'s outputs again,
//! where the lap fronts compute the inject's. The second half's results are not read: the Silu'd
//! rows store goes to the panel through cluster 0's tile only. The partner weight loads the same
//! 4 MB the zero partner would, and every value a user's row holds comes from cluster 0, bit for
//! bit the lap fronts' chain.

use super::qwen4_front16::{
    contract_landed_split, contract_landed_split_dm, land_panel_split, land_rows_split, lines_of,
    Chunk, FClSplit, FInRowsSplit, FInSplit, FJoint, FResultSplit, FSR, FWeightSplit, FrontPair,
    Line, Lines, Panel, Rows, SplitKeptOutputs, StreamRows,
};
use super::qwen4_front16_lap::{lap_mix_tail, lap_norm_passes, load_up_rows, turn_up_rows};
use super::qwen4_hc::{Gates, Norm, Rank, Streams, Streamed};
use super::qwen4_project::{Dense, Hidden, Row, Wide};
use furiosa_opt_models::ops::normalization::{Epsilon, Rms};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{launch, HbmBuffer};
use std::io;
use std::time::Instant;

type Chip = m![1];

/// `QWEN4_FINAL_MIX=0`: the final mixer a user at a time, the launches as before the 16-row
/// kernel. Read once, as [`super::qwen4_front16_lap::front16_lap`] is.
pub fn final_mix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FINAL_MIX").map_or(true, |v| v != "0"))
}

/// An activation of [`super::qwen4_front16_lap::activate_split_lap`]'s chain, under a new name
/// (the macro_rules macro cannot be imported across modules): the same operations in the same
/// order.
macro_rules! activate_final_mix {
    ($device:expr, $kept:expr, $i:ty, $o:ty, |$x:ident| $f:expr) => {{
        let kept: &FResultSplit<$i, $o> = &$kept;
        let $x = $device
            .main
            .begin(kept.view())
            .fetch::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 4],
                m![{ Symbol<$o> } % 4],
            >();
        let out: FResultSplit<$i, $o> = $f
            .vector_widen_concat::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Symbol<$o> } % 8 # 16]>()
            .commit_trim::<m![{ Symbol<$o> } % 8]>()
            .commit();
        out
    }};
}

/// One half of the joint slab below: `down`'s bytes into one cluster's half, as
/// [`super::qwen4_front16::pair_slab_split`] loads a weight's half.
fn pair_half_split(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    slab: &mut FWeightSplit<Wide, FrontPair<Rank, Gates>>,
    half: usize,
) {
    // SAFETY: a weight's `O / 2` outputs are one half of the joint outputs, in order; both
    // halves read `down`'s bytes (the final mixer has no inject weight).
    let src: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2), Wide],
    > = unsafe { down.view().reshape() };
    src.to_dm_view(
        &mut device.tdma,
        slab.view_mut().cluster_tile::<
            m![{ FJoint<Rank, Gates> } / ({ FJoint<Rank, Gates> } / 2)],
            1,
            m![{ FJoint<Rank, Gates> } / ({ FJoint<Rank, Gates> } / 2) = 1 #{!} 2],
        >(half),
    );
}

/// The mixer over 16 rows: the lap fronts' norm, the mixer's `down` and `up` with their
/// activations, the product and the mean — every statement of [`moe_front_rows16_lap`] up to
/// [`lap_mix_tail`], in the same order, minus the gates, the router and the shared expert.
/// `down` pairs with itself in the first contraction (see the module comment).
#[device(chip = 1)]
pub fn final_mix_rows16(
    device: &mut Device,
    offsets: &Rows<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    input: &StreamRows,
    x: &mut Rows<Hidden>,
) {
    // The input load and the offsets load, before the norm's passes.
    let xin: Line = input.to_dm(&mut device.tdma);
    let off = lines_of(device, offsets);
    // The mixer's slab, before the norm's passes: `down` in both clusters' halves, the partner
    // half reading `down`'s bytes (the final mixer has no inject weight; see the module comment).
    let mut mixer_slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> = DmTensor::new();
    pair_half_split(device, down, &mut mixer_slab, 0);
    pair_half_split(device, down, &mut mixer_slab, 1);
    let sum = lap_norm_passes(device, &xin, &off);
    let sum_rows: StreamRows = sum.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    let normed: Rows<Wide> = unsafe { sum_rows.reshape::<Chip, m![Chunk, Wide]>() };
    // The normed rows land for the mixer's contraction.
    let mixer_landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> =
        land_rows_split(device, &normed);
    // The `up` slab, before the mixer's register load and contraction.
    let up_rows = load_up_rows(device, up);
    let kept = contract_landed_split_dm(device, &mixer_slab, &mixer_landed);
    let low = activate_final_mix!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    // The Silu'd low rows go to HBM in the panel layout `up`'s landing reads in whole blocks,
    // through cluster 0's tile only: cluster 1's half is not read.
    let mut low_panel: Panel<Rank, SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>> =
        HbmTensor::new();
    // SAFETY: the panel is 32 blocks of 16 rows of 8 values in order; the joint-named view covers
    // the same 4,096 values in the same order.
    let low_store: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![
            { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2) /
                ({ FSR<Wide, FrontPair<Rank, Gates>> }),
            Chunk,
            { FJoint<Rank, Gates> } % ({ FSR<Wide, FrontPair<Rank, Gates>> })
        ],
    > = unsafe { low_panel.view_mut().reshape() };
    low
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, low_store);
    let landed_up: FInSplit<
        Rank,
        Wide,
        SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>,
    > = land_panel_split(device, &low_panel);
    // `up`'s contraction, over the rows loaded above.
    let up_slab = turn_up_rows(device, &up_rows);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_split(device, &up_slab, &landed_up, &mut weights);
    // The mix's weight and normed lines, then the mix tail.
    let w = lines_of(device, &weights);
    let n = lines_of(device, &normed);
    let mixed = lap_mix_tail(device, &w, &n);
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// The BF16 steps between two values: a BF16's bit pattern is ordered, so two same-sign values
/// differ by their patterns' difference; anything else (a sign change, a non-finite) counts as
/// far apart.
fn bf16_steps(a: bf16, b: bf16) -> u64 {
    let (a, b) = (a.to_bits() as i16, b.to_bits() as i16);
    if a == b {
        0
    } else if (a >= 0) == (b >= 0) {
        (a as i32 - b as i32).unsigned_abs() as u64
    } else {
        u64::MAX / 2
    }
}

/// The relative rms of `a` against `b`, value by value.
fn relative_rms(a: &[bf16], b: &[bf16]) -> f64 {
    let (mut sq_diff, mut sq_b) = (0f64, 0f64);
    for (a, b) in a.iter().zip(b) {
        let (av, bv) = (a.to_f32() as f64, b.to_f32() as f64);
        sq_diff += (av - bv) * (av - bv);
        sq_b += bv * bv;
    }
    if sq_b > 0.0 {
        (sq_diff / sq_b).sqrt()
    } else {
        f64::NAN
    }
}

/// [`final_mix_rows16`] against [`super::qwen4_hc::hc_norm`] + [`super::qwen4_mix::mix`] a row at
/// a time, on random weights and 16 different random rows: the values that differ, the largest
/// difference in BF16 steps, the relative rms, the non-finite count, row 0 against the old row 1
/// (a large number: the check can fail), the microseconds of 16 rows through the old chain and of
/// `n` launches of the new kernel submitted together and awaited (the first launch of each not
/// timed, the output prefilled with `0xff` bytes before the timed ones).
pub async fn final_mix_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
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
    // The norm's `w` and epsilon: the kernel's norm passes hard-code the epsilon `hc_norm`'s
    // `Rms` takes, 1e-6 as the engine's final mixer has.
    let offset: Row<Wide> =
        HostTensor::<bf16, m![Wide]>::from_vec(random(Wide::SIZE, 0.05))
            .to_hbm::<Chip, m![Wide]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let epsilon: Epsilon<Chip> = (HostTensor::<f32, m![1 # 8]>::from_vec(
        std::iter::once(1e-6).chain([0.0; 7]),
    )
    .to_hbm(&mut device.pdma))
    .await
    .map_err(other)?;
    let norm: Norm = Rms::new((), epsilon);
    // 16 different random rows, each its own upload for the one-row chain.
    let rows: Vec<Vec<bf16>> = (0..16).map(|_| random(Wide::SIZE, 2.0)).collect();
    let mut inputs: Vec<Streamed> = Vec::with_capacity(16);
    for row in &rows {
        let mut input: Streamed = HbmTensor::alloc(device).map_err(other)?;
        (HostTensor::<bf16, m![Streams, Hidden]>::from_vec(row.clone())
            .to_hbm::<Chip, m![Streams, Hidden]>(&mut device.pdma))
            .output(&mut input)
            .await
            .map_err(other)?;
        inputs.push(input);
    }
    // The old chain, a row at a time: the rows to compare against.
    let mut old: Vec<Vec<bf16>> = Vec::with_capacity(16);
    for input in &inputs {
        let normed = launch(super::qwen4_hc::hc_norm, (&mut *device, &norm, &offset, input))
            .await
            .map_err(other)?;
        let mixed =
            launch(super::qwen4_mix::mix, (&mut *device, &down, &up, &normed))
                .await
                .map_err(other)?;
        old.push(super::qwen4_project::download(device, mixed).await?);
    }
    // The new kernel's rows.
    let mut input: StreamRows = HbmTensor::alloc(device).map_err(other)?;
    (HostTensor::<bf16, m![Lines, Hidden]>::from_vec(rows.concat())
        .to_hbm::<Chip, m![Lines, Hidden]>(&mut device.pdma))
        .output(&mut input)
        .await
        .map_err(other)?;
    let offset16: Vec<bf16> = offset
        .to_host::<m![Wide]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let mut offsets: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
    (HostTensor::<bf16, m![Chunk, Wide]>::from_vec(offset16.repeat(16))
        .to_hbm::<Chip, m![Chunk, Wide]>(&mut device.pdma))
        .output(&mut offsets)
        .await
        .map_err(other)?;
    let bytes = Rows::<Hidden>::size();
    let mut buffer = HbmBuffer::alloc(device, bytes).map_err(other)?;
    let mut x: Rows<Hidden> = super::qwen4_arena::tensor(&buffer)?;
    // The output prefilled with 0xff bytes: a kernel that writes nothing shows as non-finite.
    let fill = vec![0xffu8; bytes];
    let whole = buffer.slice_mut(0, ..).map_err(other)?;
    device
        .pdma
        .to_hbm(vec![(fill.as_slice(), whole)])
        .await
        .map_err(other)?;
    launch(final_mix_rows16, (&mut *device, &offsets, &down, &up, &input, &mut x))
        .await
        .map_err(other)?;
    let got: Vec<bf16> = x
        .to_host::<m![Chunk, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    // The comparison, a row at a time.
    let (mut differ, mut total, mut largest, mut non_finite) = (0usize, 0usize, 0u64, 0usize);
    for (u, want) in old.iter().enumerate() {
        let row = &got[u * Hidden::SIZE..(u + 1) * Hidden::SIZE];
        for (a, b) in row.iter().zip(want) {
            total += 1;
            if !a.to_f32().is_finite() {
                non_finite += 1;
            }
            if a.to_bits() != b.to_bits() {
                differ += 1;
            }
            largest = largest.max(bf16_steps(*a, *b));
        }
    }
    // Row 0 against the old row 1: the rows are different random data, so this is large — the
    // check can fail.
    let rms_01 = relative_rms(&got[..Hidden::SIZE], &old[1]);
    // The old chain's time over 16 rows: the 32 launches submitted together and awaited once, as
    // `submit_resident` submits them; warm once, then timed.
    let mut normeds: Vec<Row<Wide>> = Vec::with_capacity(16);
    let mut mixeds: Vec<Row<Hidden>> = Vec::with_capacity(16);
    for _ in 0..16 {
        normeds.push(HbmTensor::alloc(device).map_err(other)?);
        mixeds.push(HbmTensor::alloc(device).map_err(other)?);
    }
    let mut old_us = 0f64;
    for warm in [true, false] {
        let t = Instant::now();
        let mut work: Vec<super::qwen4_arena::Pending> = Vec::with_capacity(32);
        for u in 0..16 {
            work.push(super::qwen4_arena::pending(
                launch(super::qwen4_hc::hc_norm, (&mut *device, &norm, &offset, &inputs[u]))
                    .output(&mut normeds[u])
                    .submit(),
            ));
            work.push(super::qwen4_arena::pending(
                launch(super::qwen4_mix::mix, (&mut *device, &down, &up, &normeds[u]))
                    .output(&mut mixeds[u])
                    .submit(),
            ));
        }
        super::qwen4_arena::finish(device, work, &[]).await?;
        if !warm {
            old_us = t.elapsed().as_secs_f64() * 1e6;
        }
    }
    // The new kernel's time: prefilled again, one launch (untimed), then `n` submitted together
    // and awaited.
    let fill = vec![0xffu8; bytes];
    let whole = buffer.slice_mut(0, ..).map_err(other)?;
    device
        .pdma
        .to_hbm(vec![(fill.as_slice(), whole)])
        .await
        .map_err(other)?;
    launch(final_mix_rows16, (&mut *device, &offsets, &down, &up, &input, &mut x))
        .await
        .map_err(other)?;
    let t = Instant::now();
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::with_capacity(n);
    for _ in 0..n {
        work.push(super::qwen4_arena::pending(
            launch(final_mix_rows16, (&mut *device, &offsets, &down, &up, &input, &mut x))
                .submit(),
        ));
    }
    super::qwen4_arena::finish(device, work, &[]).await?;
    let new_us = t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
    let mut report = vec![
        (format!("values that differ of {total}"), differ as f64),
        (
            format!("largest difference in BF16 steps: {largest}"),
            largest as f64,
        ),
        ("relative rms".into(), relative_rms(&got, &old.concat())),
        ("non-finite".into(), non_finite as f64),
        (
            format!("row 0 against old row 1 relative rms: {rms_01:e}"),
            rms_01,
        ),
        ("16 rows hc_norm and mix us".into(), old_us),
        ("final_mix_rows16 us".into(), new_us),
    ];
    Ok(report)
}