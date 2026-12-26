//! The four-chunk prefill fronts with their intermediate rows kept on the chip (innergate, 2026-12-25).
//!
//! The normed streams, the up projection's rows, the product of the mix and the mixed rows went to HBM and straight
//! back, only to change their layout. Here each goes from DM to DM. The arithmetic and its order are unchanged.
//!
//! Landing the normed rows for `down` and `inject` by one write and a switch pass (as `land_hidden` does) was tried by
//! qwen4 and does not pay: those projections split the inputs over 32 slices, a pass of 14,770 cycles against 15,642 for
//! the DMA's copies, and it takes more passes (590,073 cycles a router launch against 509,361).

use super::qwen4_dense8::{Dense8, Dense8Scales};
use super::qwen4_hc::{Gates, Rank, Streams};
use super::qwen4_prefill::{gdn_front_rows_t8x4_sw, moe_router_rows_sw_x4};
use super::qwen4_prefill::{
    contract_landed_dm, contract_landed_into, contract_landed_kept, dense8_slab, half_op, half_vrf, hc_norm_rows_dm,
    load_up_turned, project_routes_landed, routes_slab, AbPanel, Chip, Chunk, FCl, FInRows, FR, FResult, FWeight, G16,
    GateRows16, Line, Routes, RowDm, Rows, StreamRows, FS,
};
use super::qwen4_project::{Dense, Experts, Half, Hidden, Wide};
use furiosa_opt_std::prelude::*;
use std::io;

/// The four-chunk fronts of this module (`QWEN4_FRONT_DM=0`: the ones through HBM).
pub(crate) fn front_dm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FRONT_DM").map_or(true, |v| v != "0"))
}

/// A chunk's `[Chunk, Wide]` rows, a stream of a row a slice.
pub(crate) type WLine = DmTensor<bf16, Chip, FCl, m![Chunk % 64, Wide / 2048], m![Wide % 2048]>;

/// An activation of a projection's rounded result where it lies, rounded again, as the models' `Silu` and `Sigmoid`
/// do on a tensor in HBM.
macro_rules! activate {
    ($device:expr, $kept:expr, $i:ty, $o:ty, |$x:ident| $f:expr) => {{
        let kept: FResult<$i, $o> = $kept;
        let $x = $device
            .main
            .begin(kept.view())
            .fetch::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 4], m![$o % 4]>();
        let out: FResult<$i, $o> = $f
            .vector_widen_concat::<m![Chunk % 8, $o % ({ FR<$i, $o> }) / 8], m![$o % 8]>()
            .vector_final()
            .cast::<bf16, m![$o % 8 # 16]>()
            .commit_trim::<m![$o % 8]>()
            .commit();
        out
    }};
}

/// The recurrence's gate pairs from the landed rows into their panel. A slice's result is 8 rows of 16 bytes, half a
/// block of HBM, whose writes are read, changed and written back (6.2k cycles): 16 rows meet in a slice first.
pub(crate) fn store_ab(
    device: &mut Device,
    weight: &FWeight<Hidden, Experts>,
    landed: &FInRows<Hidden, Experts>,
    output: &mut AbPanel,
) {
    let kept = contract_landed_dm(device, weight, landed);
    let blocks: DmTensor<bf16, Chip, FCl, m![Experts / 8, Chunk % 64 / 16, 1 # 2], m![Chunk % 16, Experts % 8]> =
        kept.to_dm(&mut device.tdma);
    blocks.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

/// The low rows after their Silu, written once a value for [`front_mixed_dm`]'s switch.
pub(crate) type LowOnce = DmTensor<bf16, Chip, FCl, m![Chunk % 64 / 2, Rank / 32], m![Chunk % 2, Rank % 32]>;

/// `front_low` with the normed rows left in DM for the mix, and landed for the projections from there.
pub(crate) fn front_low_dm(
    device: &mut Device,
    offsets: &Rows<Wide>,
    (down, inject): (&FWeight<Wide, Rank>, &FWeight<Wide, Gates>),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
) -> (WLine, LowOnce) {
    // SAFETY: 512 lines of 2048 are 128 rows of 8192 in order, 256 of them a cluster.
    let normed: WLine = unsafe { hc_norm_rows_dm(device, offsets, input).reshape() };
    // The copies to the slices that share the inputs cost 15,642 cycles from HBM and 26,200 from DM.
    let stored: HbmTensor<bf16, Chip, m![Chunk, Wide]> = normed.to_hbm(&mut device.tdma);
    let landed: FInRows<Wide, Rank> = stored.to_dm(&mut device.tdma);
    let low = contract_landed_dm(device, down, &landed);
    let low = activate!(device, low, Wide, Rank, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode10, Stash));
    let low: LowOnce = low.to_dm(&mut device.tdma);
    // SAFETY: equal output widths give the second projection the same physical input layout.
    let landed: FInRows<Wide, Gates> = unsafe { landed.reshape() };
    let injected = contract_landed_dm(device, inject, &landed);
    let g = activate!(device, injected, Wide, Gates, |x| x.vector_fp_unary(FpUnaryOp::Sigmoid));
    let g: RowDm<Gates> = g.to_dm(&mut device.tdma);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    (normed, low)
}

/// `mix_tail_rows` on rows in DM, the mean left in DM: `mean_streams(bf16(bf16(sigmoid(w)) n))`.
fn mix_tail_dm(
    device: &mut Device,
    w: &WLine,
    n: WLine,
) -> DmTensor<bf16, Chip, FCl, m![Chunk % 64 # 256], m![Hidden]> {
    let s: WLine = device
        .main
        .begin(w.view())
        .fetch::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Wide % 2048 / 4], m![Wide % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Wide % 2048 / 8], m![Wide % 8]>()
        .vector_final()
        .cast::<bf16, m![Wide % 8 # 16]>()
        .commit_trim::<m![Wide % 8]>()
        .commit();
    // SAFETY: as in `front_low_dm`.
    let (s, n): (Line, Line) = unsafe { (s.reshape(), n.reshape()) };
    let mut product: Line = DmTensor::new();
    for h in 0..2 {
        let nv = half_vrf(device, &n, h);
        half_op(device, &s, &nv, FpBinaryOp::MulF(FpMulAlu::Mul0), &mut product, h);
    }
    // SAFETY: 512 lines are 128 rows of 4 streams in order.
    let product: DmTensor<bf16, Chip, FCl, m![Chunk % 64, Streams], m![Hidden]> = unsafe { product.reshape() };
    let product: DmTensor<bf16, Chip, FCl, m![Chunk % 64 # 256], m![Streams, Hidden]> =
        product.to_dm(&mut device.tdma);
    device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25_f32)
        .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `front_mixed_sw` with every intermediate in DM; the mixed rows also go to `x`, when given.
pub(crate) fn front_mixed_dm<O: AxisName>(
    device: &mut Device,
    up: &FWeight<Rank, Wide>,
    normed: WLine,
    low: &LowOnce,
    x: Option<&mut Rows<Hidden>>,
) -> FInRows<Hidden, O> {
    // As `land_low`: the switch's copies.
    let landed: FInRows<Rank, Wide> = device
        .main
        .begin(low.view())
        .fetch::<m![Chunk % 2, Rank % 32 / 16], m![Rank % 16]>()
        .switch::<FS<Rank, Wide>, m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2]>(
            SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2], m![Rank % 16]>()
        .commit_trim::<m![Rank % 16]>()
        .commit();
    let kept = contract_landed_dm(device, up, &landed);
    let weights: WLine = kept.to_dm(&mut device.tdma);
    let mean = mix_tail_dm(device, &weights, normed);
    if let Some(x) = x {
        mean.view().to_hbm_view(&mut device.tdma, x.view_mut());
    }
    // As `land_hidden`: one write of each value, and the switch's copies.
    let once: DmTensor<bf16, Chip, FCl, m![Chunk % 64 / 2, Hidden / 256], m![Chunk % 2, Hidden % 256]> =
        mean.to_dm(&mut device.tdma);
    let landed: FInRows<Hidden, Routes> = device
        .main
        .begin(once.view())
        .fetch::<m![Chunk % 2, Hidden % 256 / 16], m![Hidden % 16]>()
        .switch::<FS<Hidden, Routes>, m![Chunk % 2, Hidden % 256 / 16, Chunk % 64 / 2]>(
            SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![Chunk % 2, Hidden % 256 / 16, Chunk % 64 / 2], m![Hidden % 16]>()
        .commit_trim::<m![Hidden % 16]>()
        .commit();
    // SAFETY: 8 input blocks give every projection 32 output groups of slices, each holding all rows.
    unsafe { landed.reshape() }
}

/// [`super::qwen4_prefill::moe_router_rows_sw_x4`] with the intermediate rows kept in DM.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_rows_dm_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    x: (
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
    ),
    gates: (
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
        &mut Rows<Gates>,
    ),
    logits: (
        &mut Rows<Experts>,
        &mut Rows<Experts>,
        &mut Rows<Experts>,
        &mut Rows<Experts>,
    ),
    sgl: (&mut Rows<G16>, &mut Rows<G16>, &mut Rows<G16>, &mut Rows<G16>),
) {
    let (down, up, inject) = mixer;
    let down: FWeight<Wide, Rank> = down.to_dm(&mut device.tdma);
    let inject: FWeight<Wide, Gates> = inject.to_dm(&mut device.tdma);
    let up = load_up_turned(device, up);
    let (n0, low0) = front_low_dm(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low_dm(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low_dm(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low_dm(device, offsets, (&down, &inject), inputs.3, gates.3);
    let l0 = front_mixed_dm(device, &up, n0, &low0, Some(x.0));
    let l1 = front_mixed_dm(device, &up, n1, &low1, Some(x.1));
    let l2 = front_mixed_dm(device, &up, n2, &low2, Some(x.2));
    let l3 = front_mixed_dm(device, &up, n3, &low3, Some(x.3));
    let slab = routes_slab(device, (router, gate16));
    project_routes_landed(device, &slab, &l0, (logits.0, sgl.0));
    project_routes_landed(device, &slab, &l1, (logits.1, sgl.1));
    project_routes_landed(device, &slab, &l2, (logits.2, sgl.2));
    project_routes_landed(device, &slab, &l3, (logits.3, sgl.3));
}

/// [`super::qwen4_prefill::gdn_front_rows_t8x4_sw`] with the intermediate rows kept in DM.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_dm_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv_c, wqkv_s, wz, wab): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    gates: (&mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>),
    qkv: (&mut Rows<Wide>, &mut Rows<Wide>, &mut Rows<Wide>, &mut Rows<Wide>),
    z: (&mut Rows<Half>, &mut Rows<Half>, &mut Rows<Half>, &mut Rows<Half>),
    ab: (&mut AbPanel, &mut AbPanel, &mut AbPanel, &mut AbPanel),
) {
    let (down, up, inject) = mixer;
    let down: FWeight<Wide, Rank> = down.to_dm(&mut device.tdma);
    let inject: FWeight<Wide, Gates> = inject.to_dm(&mut device.tdma);
    let up = load_up_turned(device, up);
    let (n0, low0) = front_low_dm(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low_dm(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low_dm(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low_dm(device, offsets, (&down, &inject), inputs.3, gates.3);
    let l0 = front_mixed_dm(device, &up, n0, &low0, None);
    let l1 = front_mixed_dm(device, &up, n1, &low1, None);
    let l2 = front_mixed_dm(device, &up, n2, &low2, None);
    let l3 = front_mixed_dm(device, &up, n3, &low3, None);
    let slab = dense8_slab(device, wqkv_c, wqkv_s);
    let mut wz_dm: FWeight<Hidden, Half> = DmTensor::new();
    contract_landed_kept(device, &slab, &l0, qkv.0, |device| {
        wz.view().to_dm_view(&mut device.tdma, wz_dm.view_mut());
    });
    contract_landed_into(device, &slab, &l1, qkv.1);
    contract_landed_into(device, &slab, &l2, qkv.2);
    contract_landed_into(device, &slab, &l3, qkv.3);
    // SAFETY: the three projections tile their inputs alike, so the landed rows have one physical layout.
    let l0: FInRows<Hidden, Half> = unsafe { l0.reshape() };
    let l1: FInRows<Hidden, Half> = unsafe { l1.reshape() };
    let l2: FInRows<Hidden, Half> = unsafe { l2.reshape() };
    let l3: FInRows<Hidden, Half> = unsafe { l3.reshape() };
    let wab: FWeight<Hidden, Experts> = wab.to_dm(&mut device.tdma);
    contract_landed_into(device, &wz_dm, &l0, z.0);
    contract_landed_into(device, &wz_dm, &l1, z.1);
    contract_landed_into(device, &wz_dm, &l2, z.2);
    contract_landed_into(device, &wz_dm, &l3, z.3);
    // SAFETY: as above.
    let l0: FInRows<Hidden, Experts> = unsafe { l0.reshape() };
    let l1: FInRows<Hidden, Experts> = unsafe { l1.reshape() };
    let l2: FInRows<Hidden, Experts> = unsafe { l2.reshape() };
    let l3: FInRows<Hidden, Experts> = unsafe { l3.reshape() };
    store_ab(device, &wab, &l0, ab.0);
    store_ab(device, &wab, &l1, ab.1);
    store_ab(device, &wab, &l2, ab.2);
    store_ab(device, &wab, &l3, ab.3);
}

/// The fronts of this module against the ones through HBM, on random rows and weights: values that differ in each
/// output (twice: a launch that differs from its repeat is a race), and microseconds a launch over `n` together.
pub async fn front_dm_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, finish, pending, tensor};
    use super::qwen4_dense8::ScalesLayout;
    use super::qwen4_prefill::{Lines, upload};
    use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer};
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0
    };
    macro_rules! random {
        ($e:ty, $scale:expr) => {{
            let values: Vec<bf16> = (0..<$e>::SIZE).map(|_| bf16::from_f32($scale * unit())).collect();
            upload::<$e>(device, values).await?
        }};
    }
    let inputs: [StreamRows; 4] = [
        random!(m![Lines, Hidden], 1.0),
        random!(m![Lines, Hidden], 4.0),
        random!(m![Lines, Hidden], 0.1),
        random!(m![Lines, Hidden], 1.0),
    ];
    let offsets: Rows<Wide> = random!(m![Chunk, Wide], 0.1);
    let down: Dense<Wide, Rank> = random!(m![Rank, Wide], 0.03);
    let up: Dense<Rank, Wide> = random!(m![Wide, Rank], 0.1);
    let inject: Dense<Wide, Gates> = random!(m![Gates, Wide], 0.03);
    let router: Dense<Hidden, Experts> = random!(m![Experts, Hidden], 0.05);
    let gate16: GateRows16 = random!(m![G16, Hidden], 0.05);
    let wz: Dense<Hidden, Half> = random!(m![Half, Hidden], 0.05);
    let wab: Dense<Hidden, Experts> = random!(m![Experts, Hidden], 0.05);
    let codes: Vec<f8e4m3> = (0..<m![Wide, Hidden]>::SIZE).map(|_| f8e4m3::from_f32(100.0 * unit())).collect();
    let codes: Dense8<Hidden, Wide> =
        HostTensor::<f8e4m3, m![Wide, Hidden]>::from_vec(codes).to_hbm(&mut device.pdma).await.map_err(other)?;
    let scales: Vec<f32> = (0..<ScalesLayout<Hidden, Wide>>::SIZE).map(|_| 0.0005 * (1.5 + unit())).collect();
    let scales: Dense8Scales<Hidden, Wide> =
        HostTensor::<f32, ScalesLayout<Hidden, Wide>>::from_vec(scales).to_hbm(&mut device.pdma).await.map_err(other)?;

    // Every launch's outputs lie in one buffer of 0xff bytes: a value that is not written shows as non-finite.
    let router_sizes = [Rows::<Hidden>::size(), Rows::<Gates>::size(), Rows::<Experts>::size(), Rows::<G16>::size()];
    let gdn_sizes = [Rows::<Gates>::size(), Rows::<Wide>::size(), Rows::<Half>::size(), AbPanel::size()];
    macro_rules! outputs {
        ($sizes:expr) => {{
            let host = HostBuffer::from_vec(vec![0xffu8; 4 * $sizes.iter().sum::<usize>()]);
            let all: HbmBuffer = host.slice(..).map_err(other)?.to_hbm(&mut device.pdma).await.map_err(other)?;
            let mut at = 0;
            let mut parts = Vec::new();
            for size in $sizes {
                for _ in 0..4 {
                    parts.push(all.alias(at..at + size).map_err(other)?);
                    at += size;
                }
            }
            (all, parts)
        }};
    }
    macro_rules! four {
        ($p:expr, $k:expr) => {
            (
                &mut tensor(&$p[4 * $k])?,
                &mut tensor(&$p[4 * $k + 1])?,
                &mut tensor(&$p[4 * $k + 2])?,
                &mut tensor(&$p[4 * $k + 3])?,
            )
        };
    }
    macro_rules! router {
        ($kernel:expr, $p:expr) => {
            pending(
                launch(
                    $kernel,
                    (
                        &mut *device,
                        &offsets,
                        (&down, &up, &inject),
                        &router,
                        &gate16,
                        (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                        four!($p, 0),
                        four!($p, 1),
                        four!($p, 2),
                        four!($p, 3),
                    ),
                )
                .submit(),
            )
        };
    }
    macro_rules! gdn {
        ($kernel:expr, $p:expr) => {
            pending(
                launch(
                    $kernel,
                    (
                        &mut *device,
                        &offsets,
                        (&down, &up, &inject),
                        (&codes, &scales, &wz, &wab),
                        (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                        four!($p, 0),
                        four!($p, 1),
                        four!($p, 2),
                        four!($p, 3),
                    ),
                )
                .submit(),
            )
        };
    }
    let mut report = Vec::new();
    macro_rules! compare {
        ($run:ident, $old:expr, $new:expr, $sizes:expr, $name:literal, $labels:expr) => {{
            for _ in 0..2 {
                let (old_all, old) = outputs!($sizes);
                let (new_all, new) = outputs!($sizes);
                let work = vec![$run!($old, old), $run!($new, new)];
                let read = finish(device, work, &[&old_all, &new_all]).await?;
                let mut at = 0;
                for (size, label) in $sizes.into_iter().zip($labels) {
                    let len = 4 * size / 2;
                    let (a, b) = (&read[0][at..at + len], &read[1][at..at + len]);
                    at += len;
                    let count = a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let bad = a.iter().chain(b).filter(|v| !v.to_f32().is_finite()).count();
                    let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
                    report.push((format!("{} {label} differ of {len}", $name), count as f64));
                    report.push((format!("{} {label} non-finite", $name), bad as f64));
                    report.push((format!("{} {label} largest", $name), f64::from(largest)));
                }
            }
        }};
    }
    macro_rules! time {
        ($run:ident, $kernel:expr, $sizes:expr, $name:literal) => {{
            let (_all, parts) = outputs!($sizes);
            let t = Instant::now();
            let mut work: Vec<Pending> = Vec::new();
            for _ in 0..n {
                work.push($run!($kernel, parts));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    compare!(router, moe_router_rows_sw_x4, moe_router_rows_dm_x4, router_sizes, "router", ["x", "gates", "logits", "sgl"]);
    compare!(gdn, gdn_front_rows_t8x4_sw, gdn_front_rows_dm_x4, gdn_sizes, "gdn", ["gates", "qkv", "z", "ab"]);
    // The same fronts with one block's transfers under the next block's passes.
    use super::qwen4_front_lap::{gdn_front_rows_lap_x4, moe_router_rows_lap_x4};
    compare!(router, moe_router_rows_dm_x4, moe_router_rows_lap_x4, router_sizes, "lap router", ["x", "gates", "logits", "sgl"]);
    compare!(gdn, gdn_front_rows_dm_x4, gdn_front_rows_lap_x4, gdn_sizes, "lap gdn", ["gates", "qkv", "z", "ab"]);
    time!(router, moe_router_rows_sw_x4, router_sizes, "router old us");
    time!(router, moe_router_rows_dm_x4, router_sizes, "router new us");
    time!(gdn, gdn_front_rows_t8x4_sw, gdn_sizes, "gdn old us");
    time!(gdn, gdn_front_rows_dm_x4, gdn_sizes, "gdn new us");
    time!(router, moe_router_rows_lap_x4, router_sizes, "router lap us");
    time!(gdn, gdn_front_rows_lap_x4, gdn_sizes, "gdn lap us");
    Ok(report)
}
