//! Qwen4 attention over per-row tables of FP8 cache blocks (innergate, 2026-12-17).
//!
//! A row has 513 table entries, each naming a contiguous four-token, 2 KiB block of one layer's
//! key and value pools. Four 128-entry windows and a padded tail window gather each visible block
//! once for every eight query groups. The groups keep their online softmax state and unnormalized
//! FP32 value sums on chip; the next window's gathers overlap the current window's arithmetic.
//! Cluster = KV head and slice = eight positions, as in `qwen4_attn`.

use super::qwen4_kvpool::{BLOCK_BYTES, ENTRIES, MAX_PAGES, PAGE_BYTES, QSA_BLOCK};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![
    Kv = 2,
    G = 8,
    D = 256,
    P4 = 4,
    P8 = 8,
    P16 = 16,
    PageBlocks = 4,
    MaxBlocks = 1048576,
    Entries = 513,
    Windows = 4,
    TableWindows = 5,
    Window = 128,
    WindowSlices = 64,
    R1 = 1,
    R16 = 16,
    R128 = 128
];

type Chip = m![1];
type Cl = m![Kv];
type One = m![1 # 8];
type Slices = m![1 # 4, Window / 2];
type ReducedSlices = m![1 # 4, 1 # (Window / 2)];
type Reduced<E> = DmTensor<f32, Chip, Cl, ReducedSlices, E>;
type ScalarVrf = VrfTensor<f32, Chip, Cl, Slices, One>;
type ReducedScalar = VrfTensor<f32, Chip, Cl, ReducedSlices, One>;
type ReducedAcc = VrfTensor<f32, Chip, Cl, ReducedSlices, m![D]>;

/// One layer's key (or value) pool. `P` is its page count; the physical layout is
/// `[P, 16 tokens, Kv 2, D 256]` FP8 E4M3.
pub type Pool<P> = HbmTensor<f8e4m3, Chip, m![P, PageBlocks, P4, Kv, D]>;
/// `R` rows of normed, rotated queries, scaled by 1/16.
pub type Query<R> = HbmTensor<f32, Chip, m![R, Kv, G, D]>;
/// Each row's 513 block byte offsets in five padded 128-entry storage windows.
pub type Table<R> = HbmTensor<i32, Chip, m![R, TableWindows, Window]>;
/// Zero at a visible position and a large negative value at a hidden one, padded like [`Table`].
pub type Bias<R> = HbmTensor<f32, Chip, m![R, TableWindows, Window, Kv, P4]>;
/// The attended FP32 rows, group-major within each row.
pub type Attended<R> = HbmTensor<f32, Chip, m![R, G, Kv, D]>;

type Gathered = HbmTensor<f8e4m3, Chip, m![Window, P4, Kv, D]>;
type GatherTile = DmTensor<
    f8e4m3,
    Chip,
    m![1 # 2],
    Slices,
    m![1, Kv, Window % 2, P4, D],
>;
type Keys<S> = DmTensor<f8e4m3, Chip, Cl, S, m![Window % 2, P4, D]>;
type Values<S> = DmTensor<f8e4m3, Chip, Cl, S, m![D / 32, Window % 2, P4, D % 32]>;
type Scores<S> = DmTensor<f32, Chip, Cl, S, m![Window % 2, P4, 1 # 8]>;
type ScoresInner<S> = DmTensor<f32, Chip, Cl, S, m![Window % 2, 1 # 8]>;
type WeightedInner<S> = DmTensor<f32, Chip, Cl, S, m![D / 32, Window % 2, D % 32]>;
type BiasDm<S> = DmTensor<f32, Chip, Cl, S, m![Window % 2, P4]>;
type QueryDm<S> = DmTensor<f32, Chip, Cl, S, m![G, D]>;

struct Tile<S: M> {
    keys: Keys<S>,
    values: Values<S>,
    bias: VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
    hidden: VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
    query: QueryDm<S>,
}

struct State {
    maximum: Reduced<One>,
    sum: Reduced<One>,
    acc: Reduced<m![D]>,
}

/// A supported row count and its mutable single-row output view.
pub trait AttentionRow: AxisName {
    type OutRow: M;
    type OutGroup: M;
}

impl AttentionRow for R1 {
    type OutRow = m![G #{!} 8, Kv, D];
    type OutGroup = m![Kv #{!} 16, D];
}

impl AttentionRow for R16 {
    type OutRow = m![G #{!} 128, Kv, D];
    type OutGroup = m![Kv #{!} 256, D];
}

impl AttentionRow for R128 {
    type OutRow = m![G #{!} 1024, Kv, D];
    type OutGroup = m![Kv #{!} 2048, D];
}

fn scalar(device: &mut Device, x: &Reduced<One>) -> ScalarVrf {
    // SAFETY: an inter-slice reduction leaves its result in every window slice.
    let x: DmTensorView<'_, f32, Chip, Cl, Slices, One> = unsafe { x.view().reshape() };
    device
        .sub
        .begin(x)
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

fn reduced_scalar(device: &mut Device, x: &Reduced<One>) -> ReducedScalar {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

fn biases<S: M>(
    device: &mut Device,
    bias: &BiasDm<S>,
) -> (
    VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
    VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
) {
    let ordinary = device
        .sub
        .begin(bias.view())
        .fetch::<m![1], m![Window % 2, P4]>()
        .collect::<m![1], m![Window % 2, P4]>()
        .to_vrf();
    // This second mask overflows to -infinity at a hidden position, making its exponential exactly
    // zero even if the whole window is hidden and its maximum came from a hidden position.
    let hidden: BiasDm<S> = device
        .main
        .begin(bias.view())
        .fetch::<m![1], m![Window % 2, P4]>()
        .collect::<m![1], m![Window % 2, P4]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Window % 2, P4 / 4], m![P4 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e10f32)
        .vector_widen_concat::<m![1], m![Window % 2, P4]>()
        .vector_final()
        .commit_trim::<m![Window % 2, P4]>()
        .commit();
    let hidden = device
        .sub
        .begin(hidden.view())
        .fetch::<m![1], m![Window % 2, P4]>()
        .collect::<m![1], m![Window % 2, P4]>()
        .to_vrf();
    (ordinary, hidden)
}

fn load_window<A: M, I: M, R: AxisName>(
    device: &mut Device,
    keys: &HbmTensorView<'_, f8e4m3, Chip, A>,
    values: &HbmTensorView<'_, f8e4m3, Chip, A>,
    query: &Query<R>,
    table: &Table<R>,
    bias: &Bias<R>,
    row: usize,
    window: usize,
) -> Tile<Slices> {
    let mut offsets: HbmTensor<i32, Chip, m![Window]> = HbmTensor::new();
    table
        .view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window]>(window)
        .to_hbm_view(&mut device.tdma, offsets.view_mut());
    let gathered: GatherTile = keys
        .clone()
        .gather::<I, m![P4, Kv, D]>()
        .by_byte_offsets(&offsets)
        .to_dm(&mut device.tdma);
    let gathered: Gathered = gathered.to_hbm(&mut device.tdma);
    let keys = gathered.to_dm(&mut device.tdma);
    let gathered: GatherTile = values
        .clone()
        .gather::<I, m![P4, Kv, D]>()
        .by_byte_offsets(&offsets)
        .to_dm(&mut device.tdma);
    let gathered: Gathered = gathered.to_hbm(&mut device.tdma);
    let values = gathered.to_dm(&mut device.tdma);
    let selected = bias
        .view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window, Kv, P4]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window, Kv, P4]>(window);
    let bias: BiasDm<Slices> = selected.to_dm(&mut device.tdma);
    let (bias, hidden) = biases(device, &bias);
    let query = query
        .view()
        .tile::<m![R], 1, m![R = 1 # R, Kv, G, D]>(row)
        .to_dm(&mut device.tdma);
    Tile {
        keys,
        values,
        bias,
        hidden,
        query,
    }
}

fn load_tail<A: M, I: M, R: AxisName>(
    device: &mut Device,
    keys: &HbmTensorView<'_, f8e4m3, Chip, A>,
    values: &HbmTensorView<'_, f8e4m3, Chip, A>,
    query: &Query<R>,
    table: &Table<R>,
    bias: &Bias<R>,
    row: usize,
) -> Tile<Slices> {
    // Keep the tail's DMA and vector shapes identical to a full window. Its first offset is the
    // real tail; the other 127 readable blocks are overfetch hidden below.
    let mut offsets: HbmTensor<i32, Chip, m![Window]> = HbmTensor::new();
    table
        .view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window]>(0)
        .to_hbm_view(&mut device.tdma, offsets.view_mut());
    table
        .view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window]>(Windows::SIZE)
        .tile::<m![Window], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, 1 # Window]>(0)
        .to_hbm_view(
            &mut device.tdma,
            offsets.view_mut().tile::<m![Window], 1, m![1 #{!} Window]>(0),
        );
    let gathered: GatherTile = keys
        .clone()
        .gather::<I, m![P4, Kv, D]>()
        .by_byte_offsets(&offsets)
        .to_dm(&mut device.tdma);
    let gathered: Gathered = gathered.to_hbm(&mut device.tdma);
    let keys = gathered.to_dm(&mut device.tdma);
    let gathered: GatherTile = values
        .clone()
        .gather::<I, m![P4, Kv, D]>()
        .by_byte_offsets(&offsets)
        .to_dm(&mut device.tdma);
    let gathered: Gathered = gathered.to_hbm(&mut device.tdma);
    let values = gathered.to_dm(&mut device.tdma);
    let selected = bias
        .view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window, Kv, P4]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window, Kv, P4]>(0);
    let source: BiasDm<Slices> = selected.to_dm(&mut device.tdma);
    let hidden: BiasDm<Slices> = device
        .main
        .begin(source.view())
        .fetch::<m![1], m![Window % 2, P4]>()
        .collect::<m![1], m![Window % 2, P4]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Window % 2, P4 / 4], m![P4 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(FpBinaryOp::AddF, -1e30f32)
        .vector_widen_concat::<m![1], m![Window % 2, P4]>()
        .vector_final()
        .commit_trim::<m![Window % 2, P4]>()
        .commit();
    let mut padded: HbmTensor<f32, Chip, m![Window, Kv, P4]> = HbmTensor::new();
    hidden
        .view()
        .to_hbm_view(&mut device.tdma, padded.view_mut());
    bias.view()
        .tile::<m![R], 1, m![R = 1 # R, TableWindows, Window, Kv, P4]>(row)
        .tile::<m![TableWindows], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, Window, Kv, P4]>(Windows::SIZE)
        .tile::<m![Window], 1, m![R = 1 # R, TableWindows = 1 # TableWindows, 1 # Window, Kv, P4]>(0)
        .to_hbm_view(
            &mut device.tdma,
            padded.view_mut().tile::<m![Window], 1, m![1 #{!} Window, Kv, P4]>(0),
        );
    let bias: BiasDm<Slices> = padded.to_dm(&mut device.tdma);
    let (bias, hidden) = biases(device, &bias);
    let query = query
        .view()
        .tile::<m![R], 1, m![R = 1 # R, Kv, G, D]>(row)
        .to_dm(&mut device.tdma);
    Tile {
        keys,
        values,
        bias,
        hidden,
        query,
    }
}

/// Group `g`'s query of each slice's KV head.
fn query<S: M>(device: &mut Device, q: &QueryDm<S>, g: usize) -> VrfTensor<f32, Chip, Cl, S, m![D]> {
    device
        .sub
        .begin(q.view().tile::<m![G], 1, m![1 # 8, D]>(g))
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .to_vrf()
}

/// `q . k + bias` of the slice's positions. The finite masked maximum stays separate from the
/// stronger mask that `exponent` uses to make hidden weights exactly zero.
fn scores<S: M>(
    device: &mut Device,
    k: &Keys<S>,
    q: &VrfTensor<f32, Chip, Cl, S, m![D]>,
) -> Scores<S> {
    device
        .main
        .begin(k.view())
        .fetch::<m![Window % 2, P4, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Window % 2, P4, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Window % 2, P4, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
        .vector_intra_slice_reduce::<D, m![Window % 2, P4], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn mask_scores<S: M>(
    device: &mut Device,
    x: &Scores<S>,
    bias: &VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
) -> Scores<S> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Window % 2, P4], One>()
        .collect::<m![Window % 2, P4], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Add, bias)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn maximum<S: M>(device: &mut Device, x: &Scores<S>) -> Reduced<One> {
    let inner: ScoresInner<S> = device
        .main
        .begin(x.view())
        .fetch::<m![Window % 2, P4], One>()
        .collect::<m![Window % 2, P4], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P4, m![Window % 2], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let other = inner.view().tile::<m![Window % 2], 1, m![1 # 16]>(1);
    let other: VrfTensor<f32, Chip, Cl, S, One> = device
        .sub
        .begin(other)
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    device
        .main
        .begin(inner.view().tile::<m![Window % 2], 1, m![1 # 16]>(0))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, &other)
        .vector_inter_slice_reduce::<ReducedSlices, m![1]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The window and running maxima, without a second pass over the window.
fn running_maximum<S: M>(
    device: &mut Device,
    x: &Scores<S>,
    held: &ReducedScalar,
) -> Reduced<One> {
    let current = maximum(device, x);
    device
        .main
        .begin(current.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, held)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// `exp(x - m)`, with hidden positions forced to zero.
fn exponent<S: M>(
    device: &mut Device,
    x: &Scores<S>,
    m: &VrfTensor<f32, Chip, Cl, S, One>,
    hidden: &VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4]>,
) -> Scores<S> {
    let x = mask_scores(device, x, hidden);
    device
        .main
        .begin(x.view())
        .fetch::<m![Window % 2, P4], One>()
        .collect::<m![Window % 2, P4], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, m)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn total<S: M>(device: &mut Device, x: &Scores<S>) -> Reduced<One> {
    let inner: ScoresInner<S> = device
        .main
        .begin(x.view())
        .fetch::<m![Window % 2, P4], One>()
        .collect::<m![Window % 2, P4], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P4, m![Window % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let other = inner.view().tile::<m![Window % 2], 1, m![1 # 16]>(1);
    let other: VrfTensor<f32, Chip, Cl, S, One> = device
        .sub
        .begin(other)
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    device
        .main
        .begin(inner.view().tile::<m![Window % 2], 1, m![1 # 16]>(0))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Add, &other)
        .vector_inter_slice_reduce::<ReducedSlices, m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn weights<S: M>(
    device: &mut Device,
    e: &Scores<S>,
) -> VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4, 1 # 8]> {
    device
        .sub
        .begin(e.view())
        .fetch::<m![Window % 2, P4], One>()
        .collect::<m![Window % 2, P4], One>()
        .to_vrf()
}

/// `sum_p e[p] v[p, :]` over the window.
fn weighted<S: M>(
    device: &mut Device,
    v: &Values<S>,
    e: &VrfTensor<f32, Chip, Cl, S, m![Window % 2, P4, 1 # 8]>,
) -> Reduced<m![D]> {
    let inner: WeightedInner<S> = device
        .main
        .begin(v.view())
        .fetch::<m![D / 32, Window % 2, P4, D % 32 / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![D / 32, Window % 2, P4, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 32, Window % 2, P4, D % 32 / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), e)
        .vector_intra_slice_reduce::<P4, m![D / 32, Window % 2, D % 32 / 4], m![D % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![D / 32, Window % 2, D % 32 / 8], m![D % 8]>()
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit();
    let other = inner
        .view()
        .tile::<m![Window % 2], 1, m![D / 32, D % 32 # 64]>(1);
    let other: VrfTensor<f32, Chip, Cl, S, m![D]> = device
        .sub
        .begin(other)
        .fetch::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .collect::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .to_vrf();
    device
        .main
        .begin(
            inner
                .view()
                .tile::<m![Window % 2], 1, m![D / 32, D % 32 # 64]>(0),
        )
        .fetch::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .collect::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 32, D % 32 / 4], m![D % 4]>()
        .vector_widen_concat::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &other)
        .vector_inter_slice_reduce::<ReducedSlices, m![D / 32, D % 32 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// `exp(old - new)`, the rescaling of the previous online-softmax state.
fn rescale(device: &mut Device, old: &Reduced<One>, new: &Reduced<One>) -> Reduced<One> {
    let new = reduced_scalar(device, new);
    device
        .main
        .begin(old.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn scale_scalar(device: &mut Device, x: &Reduced<One>, scale: &ReducedScalar) -> Reduced<One> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn add_scalar(device: &mut Device, x: &Reduced<One>, y: &ReducedScalar) -> Reduced<One> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, y)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn scale_acc(device: &mut Device, x: &Reduced<m![D]>, scale: &ReducedScalar) -> Reduced<m![D]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![D / 8], m![D % 8]>()
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn acc_vrf(device: &mut Device, x: &Reduced<m![D]>) -> ReducedAcc {
    device
        .sub
        .begin(x.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .to_vrf()
}

fn add_acc(
    device: &mut Device,
    x: &Reduced<m![D]>,
    y: &ReducedAcc,
) -> Reduced<m![D]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, y)
        .vector_widen_concat::<m![D / 8], m![D % 8]>()
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn first_state(device: &mut Device, tile: &Tile<Slices>, g: usize) -> State {
    let q = query(device, &tile.query, g);
    let dots = scores(device, &tile.keys, &q);
    let s = mask_scores(device, &dots, &tile.bias);
    let maximum = maximum(device, &s);
    let m = scalar(device, &maximum);
    let e = exponent(device, &s, &m, &tile.hidden);
    let sum = total(device, &e);
    let w = weights(device, &e);
    let acc = weighted(device, &tile.values, &w);
    State { maximum, sum, acc }
}

fn first_states(device: &mut Device, tile: &Tile<Slices>) -> [State; G::SIZE] {
    [
        first_state(device, tile, 0),
        first_state(device, tile, 1),
        first_state(device, tile, 2),
        first_state(device, tile, 3),
        first_state(device, tile, 4),
        first_state(device, tile, 5),
        first_state(device, tile, 6),
        first_state(device, tile, 7),
    ]
}

fn next_state(
    device: &mut Device,
    tile: &Tile<Slices>,
    state: &State,
    g: usize,
) -> State {
    let q = query(device, &tile.query, g);
    let dots = scores(device, &tile.keys, &q);
    let s = mask_scores(device, &dots, &tile.bias);
    let held = reduced_scalar(device, &state.maximum);
    let maximum = running_maximum(device, &s, &held);
    let m = scalar(device, &maximum);
    let e = exponent(device, &s, &m, &tile.hidden);
    let window_sum = total(device, &e);
    let w = weights(device, &e);
    let window_acc = weighted(device, &tile.values, &w);
    let scale = rescale(device, &state.maximum, &maximum);
    let scale_v = reduced_scalar(device, &scale);
    let old_sum = scale_scalar(device, &state.sum, &scale_v);
    let old_sum = reduced_scalar(device, &old_sum);
    let sum = add_scalar(device, &window_sum, &old_sum);
    let old_acc = scale_acc(device, &state.acc, &scale_v);
    let old_acc = acc_vrf(device, &old_acc);
    let acc = add_acc(device, &window_acc, &old_acc);
    State { maximum, sum, acc }
}

fn next_states(
    device: &mut Device,
    tile: &Tile<Slices>,
    states: [State; G::SIZE],
) -> [State; G::SIZE] {
    [
        next_state(device, tile, &states[0], 0),
        next_state(device, tile, &states[1], 1),
        next_state(device, tile, &states[2], 2),
        next_state(device, tile, &states[3], 3),
        next_state(device, tile, &states[4], 4),
        next_state(device, tile, &states[5], 5),
        next_state(device, tile, &states[6], 6),
        next_state(device, tile, &states[7], 7),
    ]
}

fn inverse(device: &mut Device, x: &Reduced<One>) -> ReducedScalar {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf()
}

fn write_group<R: AttentionRow>(
    device: &mut Device,
    state: &State,
    out: &mut Attended<R>,
    row: usize,
    g: usize,
) {
    let inverse = inverse(device, &state.sum);
    let attended = scale_acc(device, &state.acc, &inverse);
    attended.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![R], 1, R::OutRow>(row)
            .tile::<m![G], 1, R::OutGroup>(g),
    );
}

fn write_row<R: AttentionRow>(
    device: &mut Device,
    states: &[State; G::SIZE],
    out: &mut Attended<R>,
    row: usize,
) {
    write_group(device, &states[0], out, row, 0);
    write_group(device, &states[1], out, row, 1);
    write_group(device, &states[2], out, row, 2);
    write_group(device, &states[3], out, row, 3);
    write_group(device, &states[4], out, row, 4);
    write_group(device, &states[5], out, row, 5);
    write_group(device, &states[6], out, row, 6);
    write_group(device, &states[7], out, row, 7);
}

fn body<A: M, I: M, R: AttentionRow>(
    device: &mut Device,
    keys: HbmTensorView<'_, f8e4m3, Chip, A>,
    values: HbmTensorView<'_, f8e4m3, Chip, A>,
    query: &Query<R>,
    table: &Table<R>,
    bias: &Bias<R>,
) -> Attended<R> {
    const {
        assert!(Entries::SIZE == ENTRIES);
        assert!(P4::SIZE == QSA_BLOCK);
        assert!(P4::SIZE * Kv::SIZE * D::SIZE == BLOCK_BYTES);
        assert!(MaxBlocks::SIZE == MAX_PAGES * PageBlocks::SIZE);
        assert!(Windows::SIZE * Window::SIZE + 1 == ENTRIES);
    }
    let mut out = Attended::new();
    for row in 0..R::SIZE {
        let mut a = load_window::<A, I, R>(device, &keys, &values, query, table, bias, row, 0);
        let mut b = load_window::<A, I, R>(device, &keys, &values, query, table, bias, row, 1);
        let mut states = first_states(device, &a);
        a = load_window::<A, I, R>(device, &keys, &values, query, table, bias, row, 2);
        states = next_states(device, &b, states);
        b = load_window::<A, I, R>(device, &keys, &values, query, table, bias, row, 3);
        states = next_states(device, &a, states);
        let tail = load_tail::<A, I, R>(device, &keys, &values, query, table, bias, row);
        states = next_states(device, &b, states);
        states = next_states(device, &tail, states);
        write_row(device, &states, &mut out, row);
    }
    out
}

/// Attention of `R` rows over pools whose page count is the type parameter `P`.
#[device(chip = 1)]
pub fn attend<R: AttentionRow, P: AxisName>(
    device: &mut Device,
    keys: &Pool<P>,
    values: &Pool<P>,
    query: &Query<R>,
    table: &Table<R>,
    bias: &Bias<R>,
) -> Attended<R> {
    const {
        assert!(P::SIZE > 0 && P::SIZE <= MAX_PAGES);
        assert!(P::SIZE * PAGE_BYTES <= i32::MAX as usize + 1);
    }
    body::<m![P, PageBlocks, P4, Kv, D], m![P, PageBlocks], R>(
        device,
        keys.view(),
        values.view(),
        query,
        table,
        bias,
    )
}

/// The single-row launch over runtime-sized pool buffers. The fixed maximal block mapping describes
/// gather addressing; the table's readable offsets stay within each smaller actual allocation.
#[device(chip = 1)]
pub fn attend1(
    device: &mut Device,
    keys: &HbmBuffer,
    values: &HbmBuffer,
    query: &Query<R1>,
    table: &Table<R1>,
    bias: &Bias<R1>,
) -> Attended<R1> {
    let keys = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(keys, 0);
    let values = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(values, 0);
    body::<m![MaxBlocks, P4, Kv, D], m![MaxBlocks], R1>(device, keys, values, query, table, bias)
}

/// The 128-row launch over runtime-sized pool buffers. The fixed maximal block mapping describes
/// gather addressing; the table's readable offsets stay within each smaller actual allocation.
#[device(chip = 1)]
pub fn attend128(
    device: &mut Device,
    keys: &HbmBuffer,
    values: &HbmBuffer,
    query: &Query<R128>,
    table: &Table<R128>,
    bias: &Bias<R128>,
) -> Attended<R128> {
    let keys = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(keys, 0);
    let values = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(values, 0);
    body::<m![MaxBlocks, P4, Kv, D], m![MaxBlocks], R128>(device, keys, values, query, table, bias)
}

/// The 16-row launch over runtime-sized pool buffers.
#[device(chip = 1)]
pub fn attend16(
    device: &mut Device,
    keys: &HbmBuffer,
    values: &HbmBuffer,
    query: &Query<R16>,
    table: &Table<R16>,
    bias: &Bias<R16>,
) -> Attended<R16> {
    let keys = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(keys, 0);
    let values = HbmTensorView::<f8e4m3, Chip, m![MaxBlocks, P4, Kv, D]>::new(values, 0);
    body::<m![MaxBlocks, P4, Kv, D], m![MaxBlocks], R16>(device, keys, values, query, table, bias)
}

/// Exact FP8 E4M3FN decoding, including signed zero, subnormals and NaN.
fn e4m3(bits: u8) -> f32 {
    let negative = bits & 0x80 != 0;
    let exponent = (bits >> 3) & 0xf;
    let mantissa = bits & 7;
    if exponent == 15 && mantissa == 7 {
        return f32::from_bits(0x7fc0_0000 | ((negative as u32) << 31));
    }
    let sign = if negative { -1.0 } else { 1.0 };
    if exponent == 0 {
        sign * f32::from(mantissa) / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + f32::from(mantissa) / 8.0) * 2f32.powi(i32::from(exponent) - 7)
    }
}

/// Host oracle for [`attend`]. `q` is `[R, 2, 8, 256]`, `table` is `[R, 513]`, `bias` is
/// `[R, 513, 4]`, and the returned rows are `[R, 8, 2, 256]`; pool bytes are token-major with both
/// KV heads per token. All products and sums are FP32.
pub fn reference(q: &[f32], keys_bytes: &[u8], values_bytes: &[u8], table: &[i32], bias: &[f32]) -> Vec<f32> {
    assert_eq!(table.len() % ENTRIES, 0);
    let rows = table.len() / ENTRIES;
    assert_eq!(q.len(), rows * Kv::SIZE * G::SIZE * D::SIZE);
    assert_eq!(bias.len(), rows * ENTRIES * QSA_BLOCK);
    let mut out = vec![0.0; rows * G::SIZE * Kv::SIZE * D::SIZE];
    for r in 0..rows {
        for g in 0..G::SIZE {
            for kv in 0..Kv::SIZE {
                let mut scores = [0.0f32; ENTRIES * QSA_BLOCK];
                let mut peak = f32::NEG_INFINITY;
                for entry in 0..ENTRIES {
                    let base = table[r * ENTRIES + entry] as usize;
                    for p in 0..QSA_BLOCK {
                        let mut score = bias[(r * ENTRIES + entry) * QSA_BLOCK + p];
                        for d in 0..D::SIZE {
                            let at = base + ((p * Kv::SIZE + kv) * D::SIZE) + d;
                            score += q[((r * Kv::SIZE + kv) * G::SIZE + g) * D::SIZE + d]
                                * e4m3(keys_bytes[at]);
                        }
                        scores[entry * QSA_BLOCK + p] = score;
                        peak = peak.max(score);
                    }
                }
                let mut sum = 0.0;
                for score in &mut scores {
                    *score = (*score - peak).exp();
                    sum += *score;
                }
                for d in 0..D::SIZE {
                    let mut attended = 0.0;
                    for entry in 0..ENTRIES {
                        let base = table[r * ENTRIES + entry] as usize;
                        for p in 0..QSA_BLOCK {
                            let at = base + ((p * Kv::SIZE + kv) * D::SIZE) + d;
                            attended += scores[entry * QSA_BLOCK + p] * e4m3(values_bytes[at]);
                        }
                    }
                    out[((r * G::SIZE + g) * Kv::SIZE + kv) * D::SIZE + d] = attended / sum;
                }
            }
        }
    }
    out
}

/// One layer's runtime-sized key and value pools for the Python `KvAttention` binding.
pub struct KvAttention {
    keys: HbmBuffer,
    values: HbmBuffer,
    pages: usize,
}

async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    if values.len() != A::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected {} values, not {}", A::SIZE, values.len()),
        ));
    }
    HostTensor::<D, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

fn padded_table<R: AxisName>(table: Vec<i32>) -> Vec<i32> {
    let width = TableWindows::SIZE * Window::SIZE;
    let mut padded = vec![0; R::SIZE * width];
    for row in 0..R::SIZE {
        padded[row * width..row * width + ENTRIES]
            .copy_from_slice(&table[row * ENTRIES..(row + 1) * ENTRIES]);
    }
    padded
}

fn padded_bias<R: AxisName>(bias: Vec<f32>) -> Vec<f32> {
    let width = TableWindows::SIZE * Window::SIZE;
    let mut padded = vec![-1e30; R::SIZE * width * Kv::SIZE * P4::SIZE];
    for row in 0..R::SIZE {
        for entry in 0..ENTRIES {
            let source = (row * ENTRIES + entry) * P4::SIZE;
            let target = (row * width + entry) * Kv::SIZE * P4::SIZE;
            for kv in 0..Kv::SIZE {
                let target = target + kv * P4::SIZE;
                padded[target..target + P4::SIZE]
                    .copy_from_slice(&bias[source..source + P4::SIZE]);
            }
        }
    }
    padded
}

impl KvAttention {
    /// Allocates `pages` pages in each pool.
    pub fn new(device: &mut Device, pages: usize) -> io::Result<Self> {
        if pages == 0 || pages > MAX_PAGES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a pool holds 1 to {MAX_PAGES} pages, not {pages}"),
            ));
        }
        let bytes = pages * PAGE_BYTES;
        Ok(Self {
            keys: HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?,
            values: HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?,
            pages,
        })
    }

    /// Replaces both pools with raw FP8 bytes in `[pages, 16, 2, 256]` order.
    pub async fn upload(&self, device: &mut Device, keys: Vec<u8>, values: Vec<u8>) -> io::Result<()> {
        let bytes = self.pages * PAGE_BYTES;
        if keys.len() != bytes || values.len() != bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("each pool takes exactly {bytes} bytes"),
            ));
        }
        let mut key_pool = self.keys.alias(..).map_err(io::Error::other)?;
        let mut value_pool = self.values.alias(..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![
                (keys.as_slice(), key_pool.slice_mut(0, ..).map_err(io::Error::other)?),
                (values.as_slice(), value_pool.slice_mut(0, ..).map_err(io::Error::other)?),
            ])
            .await
            .map_err(io::Error::other)
    }

    /// Runs 1, 16 or 128 rows and returns FP32 `[R, 8, 2, 256]` values.
    pub async fn attend(&self, device: &mut Device, q: Vec<f32>, table: Vec<i32>, bias: Vec<f32>) -> io::Result<Vec<f32>> {
        let rows = table.len() / ENTRIES;
        if table.len() % ENTRIES != 0
            || q.len() != rows * Kv::SIZE * G::SIZE * D::SIZE
            || bias.len() != rows * ENTRIES * QSA_BLOCK
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "q, table and bias row counts differ"));
        }
        match rows {
            R1::SIZE => {
                let q: Query<R1> = put(device, q).await?;
                let table: Table<R1> = put(device, padded_table::<R1>(table)).await?;
                let bias: Bias<R1> = put(device, padded_bias::<R1>(bias)).await?;
                launch(attend1, (&mut *device, &self.keys, &self.values, &q, &table, &bias))
                    .await
                    .map_err(io::Error::other)?
                    .to_host::<m![R1, G, Kv, D]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)
                    .map(HostTensor::into_vec)
            }
            R16::SIZE => {
                let q: Query<R16> = put(device, q).await?;
                let table: Table<R16> = put(device, padded_table::<R16>(table)).await?;
                let bias: Bias<R16> = put(device, padded_bias::<R16>(bias)).await?;
                launch(attend16, (&mut *device, &self.keys, &self.values, &q, &table, &bias))
                    .await
                    .map_err(io::Error::other)?
                    .to_host::<m![R16, G, Kv, D]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)
                    .map(HostTensor::into_vec)
            }
            R128::SIZE => {
                let q: Query<R128> = put(device, q).await?;
                let table: Table<R128> = put(device, padded_table::<R128>(table)).await?;
                let bias: Bias<R128> = put(device, padded_bias::<R128>(bias)).await?;
                launch(attend128, (&mut *device, &self.keys, &self.values, &q, &table, &bias))
                    .await
                    .map_err(io::Error::other)?
                    .to_host::<m![R128, G, Kv, D]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)
                    .map(HostTensor::into_vec)
            }
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "attention takes 1, 16 or 128 rows")),
        }
    }
}
