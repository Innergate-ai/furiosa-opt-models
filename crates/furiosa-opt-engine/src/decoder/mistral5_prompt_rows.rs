//! NemoChonk (Mistral 5)'s kernels that take a prompt's rows one by one, 256 rows a launch (innergate, 2026-12-30):
//! 128 tokens of a prompt and 128 of another, as `mistral5_gdp_prompt` has them.
//!
//! [`wide_read256`] and [`wide_write256`] are `mistral5_wide`'s with a token a slice, its three streams beside each
//! other, and with coefficients once a stream. [`shared256`] is `mistral5_shared`'s expert, eight tokens at a time in the
//! registers from rows spread as the recurrence's front spreads them; the clusters' halves of its sums meet in
//! [`join256`], which adds the routed experts' normed sums through the up-projection, a prompt a cluster.

use super::mistral5_gdp_block::{Times, alloc, le, timed, upload};
use super::mistral5_gdp_prompt::{Blk, Half, In, PromptRows, Quad, Spread, Sub, Tok, Two, random_rows, spread};
use super::mistral5_layer::{floats, halves, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::io;

axes![Streams = 3, Side = 2, Eight = 8, Copy = 16, Ring = 16, Dozen = 12, Latent = 768];

type Chip = m![1];
type One = m![1 # 8];

/// A token a slice.
type Row<D, E> = DmTensor<D, Chip, m![Two], m![Blk, Tok, 1 # 2], E>;
type RowVrf<E> = VrfTensor<f32, Chip, m![Two], m![Blk, Tok, 1 # 2], E>;

/// Every token's three streams.
pub type Wide = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Streams, In]>;
/// A reader's coefficient of each stream.
pub type ReadBy = HbmTensor<f32, Chip, m![Streams, 1 # 8]>;
/// What a writer keeps of each stream, and what it puts of its row.
pub type WriteBy = HbmTensor<f32, Chip, m![Streams, Side, 1 # 8]>;
/// A norm's weights.
pub type Norm = HbmTensor<bf16, Chip, m![In]>;

/// Every token's weighed sum of its streams, normed.
#[device(chip = 1)]
pub fn wide_read256(device: &mut Device, by: &ReadBy, norm: &Norm, streams: &Wide, out: &mut PromptRows) {
    let streams: Row<bf16, m![Streams, In]> = streams.to_dm(&mut device.tdma);
    let by: Row<f32, m![Streams, 1 # 8]> = by.to_dm(&mut device.tdma);
    let norm: Row<bf16, m![In]> = norm.to_dm(&mut device.tdma);
    let by: RowVrf<m![Streams, 1 # 8]> =
        device.sub.begin(by.view()).fetch::<m![Streams], One>().collect::<m![Streams], One>().to_vrf();
    let x: Row<f32, m![In]> = device
        .main
        .begin(streams.view())
        .fetch::<m![In / 8, Streams], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![In / 8, Streams], m![In % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![In / 8, Streams, In % 8 / 4], m![In % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &by)
        .vector_intra_slice_reduce::<Streams, m![In / 4], m![In % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![In / 8], m![In % 8]>()
        .vector_final()
        .commit_trim::<m![In % 8]>()
        .commit();
    drop(by);
    let mean: Row<f32, One> = device
        .main
        .begin(x.view())
        .fetch::<m![In / 8], m![In % 8]>()
        .collect::<m![In / 8], m![In % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![In / 4], m![In % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<In, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(3072.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: RowVrf<One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    // The norm's weights are 12 KB in FP32, the registers 8.
    let mut a: Row<bf16, m![In]> = DmTensor::new();
    #[unroll]
    for third in 0..3 {
        let norm: RowVrf<m![In % 1024]> = device
            .sub
            .begin(norm.view().tile::<m![In / 1024], 1, m![In % 1024 # 3072]>(third))
            .fetch::<m![In % 1024 / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![In % 1024 / 8], m![In % 8]>()
            .to_vrf();
        device
            .main
            .begin(x.view().tile::<m![In / 1024], 1, m![In % 1024 # 3072]>(third))
            .fetch::<m![In % 1024 / 8], m![In % 8]>()
            .collect::<m![In % 1024 / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![In % 1024 / 4], m![In % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &norm)
            .vector_widen_concat::<m![In % 1024 / 8], m![In % 8]>()
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(a.view_mut().tile::<m![In / 1024], 1, m![In % 1024 #{!} 3072]>(third));
    }
    a.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// `keep S + put u` of every stream, rounded once.
#[device(chip = 1)]
pub fn wide_write256(device: &mut Device, by: &WriteBy, streams: &Wide, u: &PromptRows, out: &mut Wide) {
    let streams: Row<bf16, m![Streams, In]> = streams.to_dm(&mut device.tdma);
    let by: Row<f32, m![Streams, Side, 1 # 8]> = by.to_dm(&mut device.tdma);
    // Once a stream: `u` has no `Streams`.
    let u: Row<bf16, m![Streams, In]> = u.to_dm(&mut device.tdma);
    let by: RowVrf<m![Streams, Side, 1 # 8]> = device
        .sub
        .begin(by.view())
        .fetch::<m![Streams, Side], One>()
        .collect::<m![Streams, Side], One>()
        .to_vrf();
    let next: Row<bf16, m![Streams, In]> = device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(streams.view(), u.view())
        .fetch::<m![Streams, In / 8, Side], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams, In / 8, Side], m![In % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Streams, In / 8, Side, In % 8 / 4], m![In % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &by)
        .vector_intra_slice_reduce::<Side, m![Streams, In / 4], m![In % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Streams, In / 8], m![In % 8]>()
        .vector_final()
        .cast::<bf16, m![In % 8 # 16]>()
        .commit_trim::<m![In % 8]>()
        .commit();
    next.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Eight middle values a slice, over both clusters.
type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Quad, Sub], E>;

/// `mistral5_shared::W1` and `W2`.
pub type W1 = HbmTensor<bf16, Chip, m![Half, Quad, Sub, Eight, In]>;
pub type W2 = HbmTensor<bf16, Chip, m![Half, Quad, Sub, Copy, Ring, Dozen, Eight]>;
/// The clusters' halves of the shared expert's sums.
pub type Halves = HbmTensor<f32, Chip, m![Half, Two, Copy, Ring, Blk, Dozen, Tok]>;

/// Eight tokens' middle values.
fn up_block(
    device: &mut Device,
    weights: &Dm<bf16, m![Eight, In]>,
    rows: &Spread,
    h: &mut Dm<f32, m![Two, Blk, Tok, Eight]>,
    prompt: usize,
    block: usize,
) {
    let rows = rows
        .view()
        .tile::<m![Two], 1, m![1 # 2, Blk, Tok, In / 1024, In % 16]>(prompt)
        .tile::<m![Blk], 1, m![1 # 2, 1 # 16, Tok, In / 1024, In % 16]>(block);
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Tok], m![In]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, In / 1024], m![In % 16]>()
        .switch::<m![Quad, Sub], m![Tok, In / 1024, In / 16 % 64]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 16], m![In % 16]>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Eight, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Eight]>()
        .contract_lane::<m![Eight], m![Tok]>(LaneMode::Interleaved)
        .transpose::<m![Eight / 2, Tok], m![Eight % 2 # 8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit_view(
            h.view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok, Eight]>(prompt)
                .tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok, Eight]>(block),
        );
}

/// `bf16((16 bf16(max(tanh(h / 16), 0)))^2)`.
fn activate(device: &mut Device, h: &Dm<f32, m![Two, Blk, Tok, Eight]>) -> Dm<bf16, m![Two, Blk, Tok, Eight]> {
    let t: Dm<bf16, m![Two, Blk, Tok, Eight]> = device
        .main
        .begin(h.view())
        .fetch::<m![Two, Blk, Tok], m![Eight]>()
        .collect::<m![Two, Blk, Tok], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Two, Blk, Tok, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_concat::<m![Two, Blk, Tok], m![Eight]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .cast::<bf16, m![Eight # 16]>()
        .commit_trim::<m![Eight]>()
        .commit();
    device
        .main
        .begin(t.view())
        .fetch::<m![Two, Blk, Tok], m![Eight]>()
        .fetch_cast::<f32>()
        .collect::<m![Two, Blk, Tok], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Two, Blk, Tok, Eight / 4], m![Eight % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 256.0f32)
        .vector_widen_concat::<m![Two, Blk, Tok], m![Eight]>()
        .vector_final()
        .cast::<bf16, m![Eight # 16]>()
        .commit_trim::<m![Eight]>()
        .commit()
}

/// The shared expert over 256 rows, before the clusters' halves are added.
#[device(chip = 1)]
pub fn shared256(device: &mut Device, w1: &W1, w2: &W2, rows: &PromptRows, out: &mut Halves) {
    let rows = spread(device, rows);
    let w1: Dm<bf16, m![Eight, In]> = w1.to_dm(&mut device.tdma);
    let mut h: Dm<f32, m![Two, Blk, Tok, Eight]> = DmTensor::new();
    up_block(device, &w1, &rows, &mut h, 0, 0);
    let w2: Dm<bf16, m![Copy, Ring, Dozen, Eight]> = w2.to_dm(&mut device.tdma);
    #[unroll]
    for block in 1..16 {
        up_block(device, &w1, &rows, &mut h, 0, block);
    }
    #[unroll]
    for block in 0..16 {
        up_block(device, &w1, &rows, &mut h, 1, block);
    }
    let a = activate(device, &h);
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Quad, Sub], m![Tok], m![Two, Blk, Eight # 16]> = device
        .sub
        .begin(a.view())
        .fetch::<m![Tok, Two, Blk], m![Eight]>()
        .collect::<m![Tok, Two, Blk], m![Eight # 16]>()
        .to_trf();
    let sums: DmTensor<f32, Chip, m![Half], m![Copy, Ring], m![Two, Blk, Dozen, Tok]> = device
        .main
        .begin(w2.view())
        .fetch::<m![Two, Blk, Copy, Ring, Dozen, 1], m![Eight]>()
        .collect::<m![Two, Blk, Copy, Ring, Dozen, 1], m![Eight # 16]>()
        .contract_outer::<m![Two, Blk, Copy, Ring, Dozen, 1, 1], m![1, Eight # 16], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Two, Blk, Copy, Ring, Dozen, 1]>()
        .contract_lane::<m![Two, Blk, Copy, Ring, Dozen, 1], m![Tok]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![Copy, Ring], m![Two, Blk, Dozen]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Tok]>()
        .commit();
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Twelve neighbouring outputs a slice, a prompt a cluster.
pub(super) type Up<D, E> = DmTensor<D, Chip, m![Two], m![Copy, Ring], E>;
/// The first 256 rows of `mistral5_experts_sum::Normed`.
pub type Latents = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Latent]>;
/// `mistral5_join::UpWeights`.
pub type UpWeights = HbmTensor<bf16, Chip, m![Copy, Ring, Dozen, Latent]>;
/// `PromptRows` by the outputs' names.
pub type Joined = HbmTensor<bf16, Chip, m![Two, Blk, Tok, Copy, Ring, Dozen]>;
type Rows = DmTensor<bf16, Chip, m![Two], m![Copy, Latent / 16 % 16], m![Blk, Tok, Latent / 256, Latent % 16]>;

/// Eight tokens of either prompt: the routed experts' part and the shared expert's, rounded.
fn join_block(
    device: &mut Device,
    weights: &Up<bf16, m![Dozen, Latent]>,
    rows: &Rows,
    shared: &Up<f32, m![Blk, Dozen, Tok]>,
    out: &mut Up<bf16, m![Blk, Tok, Dozen]>,
    block: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![Two], m![Copy, Ring], m![Tok], m![Latent]> = device
        .sub
        .begin(rows.view().tile::<m![Blk], 1, m![1 # 16, Tok, Latent / 256, Latent % 16]>(block))
        .fetch::<m![Tok, Latent / 256], m![Latent % 16]>()
        .switch::<m![Copy, Ring], m![Tok, Latent / 256, Latent / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, Latent / 16], m![Latent % 16]>()
        .to_trf();
    let shared: VrfTensor<f32, Chip, m![Two], m![Copy, Ring], m![Dozen, Tok]> = device
        .sub
        .begin(shared.view().tile::<m![Blk], 1, m![1 # 16, Dozen, Tok]>(block))
        .fetch::<m![Dozen], m![Tok]>()
        .collect::<m![Dozen], m![Tok]>()
        .to_vrf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Dozen, Latent / 16], m![Latent % 16]>()
        .collect::<m![Dozen, Latent / 16], m![Latent % 16]>()
        .contract_outer::<m![Dozen, Latent / 32], m![Latent % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Dozen]>()
        .contract_lane::<m![Dozen], m![Tok]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dozen, Tok / 4], m![Tok % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &shared)
        .vector_widen_concat::<m![Dozen], m![Tok]>()
        .vector_final()
        .cast::<bf16, m![Tok # 16]>()
        .transpose::<m![Dozen / 4, Tok], m![Dozen % 4 # 16]>()
        .commit_trim::<m![Dozen % 4]>()
        .commit_view(out.view_mut().tile::<m![Blk], 1, m![1 #{!} 16, Tok, Dozen]>(block));
}

/// The clusters' halves of a sum over their middle values, added.
pub(super) fn both_halves(device: &mut Device, shared: &Halves) -> Up<f32, m![Blk, Dozen, Tok]> {
    let halves: Up<f32, m![Half, Blk, Dozen, Tok]> = shared.to_dm(&mut device.tdma);
    device
        .main
        .begin(halves.view())
        .fetch::<m![Blk, Dozen, Half], m![Tok]>()
        .collect::<m![Blk, Dozen, Half], m![Tok]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, Dozen, Half, Tok / 4], m![Tok % 4]>()
        .vector_intra_slice_reduce::<Half, m![Blk, Dozen, Tok / 4], m![Tok % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Blk, Dozen], m![Tok]>()
        .vector_final()
        .commit_trim::<m![Tok]>()
        .commit()
}

/// The end of a MoE block for 256 rows.
#[device(chip = 1)]
pub fn join256(device: &mut Device, latents: &Latents, up: &UpWeights, shared: &Halves, out: &mut Joined) {
    let weights: Up<bf16, m![Dozen, Latent]> = up.to_dm(&mut device.tdma);
    let once: DmTensor<bf16, Chip, m![Two], m![Blk, Latent / 16 % 16], m![Tok, Latent / 256, Latent % 16]> =
        latents.to_dm(&mut device.tdma);
    let rows: Rows = device
        .main
        .begin(once.view())
        .fetch::<m![Tok, Latent / 256], m![Latent % 16]>()
        .switch::<m![Copy, Latent / 16 % 16], m![Tok, Latent / 256, Blk]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Tok, Latent / 256, Blk], m![Latent % 16]>()
        .commit_trim::<m![Latent % 16]>()
        .commit();
    let shared = both_halves(device, shared);
    let mut y: Up<bf16, m![Blk, Tok, Dozen]> = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        join_block(device, &weights, &rows, &shared, &mut y, block);
    }
    let mut whole: DmTensor<bf16, Chip, m![Two], m![Blk, Tok, 1 # 2], m![Copy, Ring, Dozen]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The four kernels on random values against the host's f64 with the kernels' roundings.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const ROWS: usize = 256;
    const WIDTH: usize = 3072;
    const MID: usize = 4096;
    const LATENT: usize = 768;
    let as_bytes = |values: &[bf16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    // Values in -1..1, times `by`.
    let mut taken = 0;
    let mut random = |count: usize, by: f32| -> Vec<bf16> {
        taken += 1;
        let rows = random_rows((count + 1000 * taken).div_ceil(WIDTH));
        halves(&rows[2000 * taken..][..count * 2]).into_iter().map(|v| bf16::from_f32(v.to_f32() * by)).collect()
    };
    let f = |v: &bf16| f64::from(v.to_f32());
    let round = |v: f64| f64::from(bf16::from_f32(v as f32).to_f32());

    let streams = random(ROWS * 3 * WIDTH, 2.0);
    let norm = random(WIDTH, 1.0);
    let (read_by, write_by) = ([0.25f32, 0.5, 0.875], [0.9f32, 0.31, 0.95, 1.2, 0.99, 0.07]);
    let u = random(ROWS * WIDTH, 1.0);
    let (w1, w2) = (random(MID * WIDTH, 0.02), random(MID * WIDTH, 0.01));
    let rows = random(ROWS * WIDTH, 2.0);
    let (latents, up) = (random(ROWS * LATENT, 2.0), random(WIDTH * LATENT, 0.05));

    let read_want: Vec<f64> = (streams.par_chunks_exact(3 * WIDTH))
        .flat_map_iter(|s| {
            let x: Vec<f64> =
                (0..WIDTH).map(|i| (0..3).map(|k| f64::from(read_by[k]) * f(&s[k * WIDTH + i])).sum()).collect();
            let mean = x.iter().map(|x| x * x).sum::<f64>() / WIDTH as f64;
            x.into_iter().zip(&norm).map(|(x, n)| x * f(n) / (mean + 1e-5).sqrt()).collect::<Vec<_>>()
        })
        .collect();
    let write_want: Vec<f64> = (streams.par_chunks_exact(WIDTH).enumerate())
        .flat_map_iter(|(line, s)| {
            let (row, k) = (line / 3, line % 3);
            let (keep, put) = (f64::from(write_by[k * 2]), f64::from(write_by[k * 2 + 1]));
            s.iter().zip(&u[row * WIDTH..]).map(|(s, u)| keep * f(s) + put * f(u)).collect::<Vec<_>>()
        })
        .collect();
    // `w2` as the chip has it: [mid / 8, out, mid % 8].
    let shared_want: Vec<f64> = (rows.par_chunks_exact(WIDTH))
        .flat_map_iter(|x| {
            let x: Vec<f32> = x.iter().map(|x| x.to_f32()).collect();
            let mut y = vec![0f64; WIDTH];
            for m in 0..MID {
                let h: f64 = w1[m * WIDTH..][..WIDTH].iter().zip(&x).map(|(w, x)| f(w) * f64::from(*x)).sum();
                let t = round((h / 16.0).tanh()).max(0.0);
                let a = round((16.0 * t) * (16.0 * t));
                if a != 0.0 {
                    let part = &w2[m / 8 * WIDTH * 8..];
                    y.iter_mut().enumerate().for_each(|(o, y)| *y += a * f(&part[o * 8 + m % 8]));
                }
            }
            y
        })
        .collect();

    let wide = upload(device, as_bytes(&streams)).await?;
    let (norm_on, u_on) = (upload(device, as_bytes(&norm)).await?, upload(device, as_bytes(&u)).await?);
    let eight = |values: &[f32]| le(values.iter().flat_map(|&v| [v, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]).collect::<Vec<_>>());
    let (read_on, write_on) = (upload(device, eight(&read_by)).await?, upload(device, eight(&write_by)).await?);
    let (w1_on, w2_on) = (upload(device, as_bytes(&w1)).await?, upload(device, as_bytes(&w2)).await?);
    let (rows_on, latents_on) = (upload(device, as_bytes(&rows)).await?, upload(device, as_bytes(&latents)).await?);
    let up_on = upload(device, as_bytes(&up)).await?;
    let read_out = alloc(device, ROWS * WIDTH * 2)?;
    let write_out = alloc(device, ROWS * 3 * WIDTH * 2)?;
    let shared_out = alloc(device, 2 * ROWS * WIDTH * 4)?;
    let join_out = alloc(device, ROWS * WIDTH * 2)?;
    let mut spans: [Vec<f64>; 4] = Default::default();
    for _ in 0..10 {
        let mut times = Times::new();
        let (by, n, s): (ReadBy, Norm, Wide) = (tensor(&read_on)?, tensor(&norm_on)?, tensor(&wide)?);
        let mut a: PromptRows = tensor(&read_out)?;
        timed!(times, "read", wide_read256, (&mut *device, &by, &n, &s, &mut a));
        let (by, u): (WriteBy, PromptRows) = (tensor(&write_on)?, tensor(&u_on)?);
        let mut next: Wide = tensor(&write_out)?;
        timed!(times, "write", wide_write256, (&mut *device, &by, &s, &u, &mut next));
        let (a, b, x): (W1, W2, PromptRows) = (tensor(&w1_on)?, tensor(&w2_on)?, tensor(&rows_on)?);
        let mut y: Halves = tensor(&shared_out)?;
        timed!(times, "shared", shared256, (&mut *device, &a, &b, &x, &mut y));
        let (l, w, y): (Latents, UpWeights, Halves) = (tensor(&latents_on)?, tensor(&up_on)?, tensor(&shared_out)?);
        let mut j: Joined = tensor(&join_out)?;
        timed!(times, "join", join256, (&mut *device, &l, &w, &y, &mut j));
        spans.iter_mut().zip(times.spans).for_each(|(all, (_, us))| all.push(us));
    }

    // [cluster, prompt, output / 12, block, output % 12, token] to [row, output].
    let parts = floats(&read(device, &shared_out).await?);
    let mut shared = vec![0f64; ROWS * WIDTH];
    for (at, value) in parts.iter().enumerate() {
        let (token, dozen, block) = (at % 8, at / 8 % 12, at / 96 % 16);
        let (part, prompt) = (at / 1536 % 256, at / 393_216 % 2);
        shared[((prompt * 16 + block) * 8 + token) * WIDTH + part * 12 + dozen] += f64::from(*value);
    }
    // On the chip's own shared sums, so that only this kernel's errors count.
    let join_want: Vec<f64> = (latents.par_chunks_exact(LATENT).zip(shared.par_chunks_exact(WIDTH)))
        .flat_map_iter(|(x, shared)| {
            (0..WIDTH)
                .map(|o| up[o * LATENT..][..LATENT].iter().zip(x).map(|(w, x)| f(w) * f(x)).sum::<f64>() + shared[o])
                .collect::<Vec<_>>()
        })
        .collect();
    let mut made = Vec::new();
    for out in [&read_out, &write_out, &join_out] {
        made.push(halves(&read(device, out).await?).iter().map(f).collect::<Vec<f64>>());
    }
    let mut report = Vec::new();
    let all = [("read", &made[0], &read_want), ("write", &made[1], &write_want), ("shared", &shared, &shared_want), ("join", &made[2], &join_want)];
    for ((name, got, want), us) in all.into_iter().zip(&mut spans) {
        let rms = (want.iter().map(|w| w * w).sum::<f64>() / want.len() as f64).sqrt();
        // A BF16 result may round to its neighbour, 1 / 256 of the value.
        let off = |shift: usize| {
            let wrong = |(at, g): (usize, &f64)| {
                let want = want[(at + shift) % want.len()];
                !((g - want).abs() <= want.abs() / 200.0 + rms / 1000.0)
            };
            got.par_iter().enumerate().filter(|&(at, g)| wrong((at, g))).count() as f64
        };
        report.push((format!("prompt {name}256, values off, of {}", want.len()), off(0)));
        report.push((format!("prompt {name}256, control, the next row's (must be nearly all)"), off(WIDTH)));
        us.remove(0);
        us.sort_by(f64::total_cmp);
        report.push((format!("prompt {name}256 us, 256 rows"), us[us.len() / 2]));
    }
    Ok(report)
}
