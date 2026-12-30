//! Qwen4 decode fronts over a chunk of 16 rows (innergate): the same arithmetic as the 128-row
//! [`super::qwen4_prefill`] fronts (`moe_front_rows2`, `gdn_front_rows_x`) over a single cluster's
//! worth of users, so a decode step's at-most-16 rows no longer copy 112 empty rows. Only the number
//! of rows changes: the inputs split over slices and packets, the order of sums and the casts are
//! those of the 128-row kernels, so the first 16 rows come out bit-equal.
//!
//! The 128-row fronts split the rows into two 64-row clusters (`Chunk / 64`), each 64 into 8 time
//! steps of 8 lanes (`Chunk % 64 / 8`, `Chunk % 8`). Here 16 rows split into two 8-row clusters
//! (`Chunk / 8`), each 8 rows one time step of 8 lanes: the time-step and the finer row factors of
//! the 128-row mappings are size 1 and go away.

use super::qwen4_hc::{Gates, Rank, Streams};
use super::qwen4_project::{Dense, Experts, Half, Hidden, IndexPadded, Narrow, Wide};
use super::qwen4_prefill::{front_tile16 as front_tile, G16};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::activation::{Sigmoid, Silu};
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_std::prelude::*;
use std::io;

// A decode step's rows, and their streams as rows of one norm.
axes![
    Chunk = 16,
    Lines = 64
];

type Chip = m![1];
/// A chunk's rows of width `W`.
pub type Rows<W> = HbmTensor<bf16, Chip, m![Chunk, W]>;
/// A chunk's residual streams, `[Chunk, Streams]` as 64 lines.
pub type StreamRows = HbmTensor<bf16, Chip, m![Lines, Hidden]>;

/// Whole rows in DM, one active slice per row and no vector reads of the padding.
pub(crate) type RowDm<W> = DmTensor<bf16, Chip, m![2], m![Chunk, 1 # 16], m![W]>;

#[derive(Clone, Debug)]
pub struct FrontSliceOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct FrontKeptOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub struct FrontPassOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct FrontPair<A, B>(core::marker::PhantomData<(A, B)>);
#[derive(Clone, Debug)]
pub struct FrontChunk<I, O>(core::marker::PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for FrontChunk<I, O> {
    const NAME: Ident = Ident::new("Front16RowChunk");
    const SIZE: usize = I::SIZE / front_tile(I::SIZE, O::SIZE).0;
}
impl<I: AxisName, O: AxisName> AxisName for FrontSliceOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16RowSliceOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE).0 / 8 * front_tile(I::SIZE, O::SIZE).1;
}
impl<I: AxisName, O: AxisName> AxisName for FrontKeptOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16RowKeptOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE).1;
}
impl<A: AxisName, B: AxisName> AxisName for FrontPair<A, B> {
    const NAME: Ident = Ident::new("Front16Pair");
    const SIZE: usize = {
        assert!(A::SIZE == B::SIZE);
        2 * A::SIZE
    };
}
impl<I: AxisName, O: AxisName> AxisName for FrontPassOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16RowPassOutputs");
    const SIZE: usize = 256 / front_tile(I::SIZE, O::SIZE).0
        * FrontSliceOutputs::<I, O>::SIZE
        * front_tile(I::SIZE, O::SIZE).2;
}

pub(crate) type FK<I, O> = Symbol<FrontChunk<I, O>>;
pub(crate) type FN<I, O> = Symbol<FrontSliceOutputs<I, O>>;
type FR<I, O> = Symbol<FrontKeptOutputs<I, O>>;
pub(crate) type FP<I, O> = Symbol<FrontPassOutputs<I, O>>;
type FCl = m![Chunk / 8];
type FS<I, O> = m![O % ({ FP<I, O> }) / ({ FN<I, O> }), I / ({ FK<I, O> })];
type FKS<I, O> = m![
    O % ({ FP<I, O> }) / ({ FN<I, O> }),
    O % ({ FN<I, O> }) / ({ FR<I, O> }),
    1 # 8
];
pub(crate) type FWeight<I, O> =
    DmTensor<bf16, Chip, FCl, FS<I, O>, m![O % ({ FN<I, O> }), I % ({ FK<I, O> })]>;
type FIn<I, O, H> = DmTensor<
    bf16,
    Chip,
    FCl,
    FS<I, O>,
    m![I % ({ FK<I, O> }) / ({ Symbol<H> }), Chunk % 8, I % ({ Symbol<H> })],
>;
pub(crate) type FInRows<I, O> = DmTensor<bf16, Chip, FCl, FS<I, O>, m![Chunk % 8, I % ({ FK<I, O> })]>;
type FRegister<I, O> = TrfTensor<
    bf16,
    Chip,
    FCl,
    FS<I, O>,
    m![Chunk % 8],
    m![I % ({ FK<I, O> }) / 4, I % 4],
>;
type FResult<I, O> = DmTensor<bf16, Chip, FCl, FKS<I, O>, m![Chunk % 8, O % ({ FR<I, O> })]>;
type FFolded<I, O> = m![
    O % ({ FN<I, O> }) / ({ FR<I, O> }),
    O % ({ FR<I, O> }) / 8,
    O % 8
];

pub(crate) type Panel<W, H> = HbmTensor<bf16, Chip, m![W / ({ Symbol<H> }), Chunk, W % ({ Symbol<H> })]>;

pub(crate) fn panel_first<A: AxisName, B: AxisName, H: AxisName>(
    panel: &Panel<FrontPair<A, B>, H>,
) -> Panel<A, H> {
    // SAFETY: a joint panel's first output half is a contiguous feature-block range.
    let halves: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![2, A / ({ Symbol<H> }), Chunk, A % ({ Symbol<H> })],
    > = unsafe { panel.view().reshape() };
    unsafe {
        halves
            .tile::<m![2], 1, m![2 = 1 # 2, A / ({ Symbol<H> }), Chunk, A % ({ Symbol<H> })]>(0)
            .alias()
    }
}

pub(crate) fn panel_second<A: AxisName, B: AxisName, H: AxisName>(
    panel: &Panel<FrontPair<A, B>, H>,
) -> Panel<A, H> {
    // SAFETY: the equal-width second half follows the first in feature-block order.
    let halves: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![2, A / ({ Symbol<H> }), Chunk, A % ({ Symbol<H> })],
    > = unsafe { panel.view().reshape() };
    unsafe {
        halves
            .tile::<m![2], 1, m![2 = 1 # 2, A / ({ Symbol<H> }), Chunk, A % ({ Symbol<H> })]>(1)
            .alias()
    }
}

/// fom's row projection with the rounded result stored in whole row blocks. The packet shapes,
/// contraction order, inter-slice FP32 sum and final cast are unchanged.
pub(crate) fn contract_landed_into<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    slab: &FWeight<I, O>,
    landed: &DmTensor<bf16, Chip, FCl, FS<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    contract_landed_kept(device, slab, landed, output, |_| {});
}

/// [`contract_landed_into`] with `prefetch` issued under the contraction.
fn contract_landed_kept<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    slab: &FWeight<I, O>,
    landed: &DmTensor<bf16, Chip, FCl, FS<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
    prefetch: impl FnOnce(&mut Device),
) {
    const { assert!(front_tile(I::SIZE, O::SIZE).2 == 1) };
    let register: FRegister<I, O> = device
        .sub
        .begin(landed.view())
        .fetch::<m![Chunk % 8, I % ({ FK<I, O> }) / 16], m![I % 16]>()
        .collect::<m![Chunk % 8, I % ({ FK<I, O> }) / 16], m![I % 16]>()
        .to_trf();
    let mut kept: FResult<I, O> = DmTensor::new();
    device
        .main
        .begin(slab.view())
        .fetch::<m![O % ({ FN<I, O> }) / 8, I % ({ FK<I, O> }) / 4], m![O % 8, I % 4]>()
        .collect::<
            m![(O % ({ FN<I, O> }) / 8, I % ({ FK<I, O> }) / 4), O % 8 / (O % 8 / 2)],
            m![O % 8 % (O % 8 / 2), I % 4],
        >()
        .contract_outer::<
            m![O % ({ FN<I, O> }) / 8, I % ({ FK<I, O> }) / 4],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ FN<I, O> }) / 8]>()
        .contract_lane::<FFolded<I, O>, m![Chunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FKS<I, O>, m![O % ({ FR<I, O> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![Chunk % 8 # 16]>()
        .transpose::<m![O % ({ FR<I, O> }) / 4, Chunk % 8], m![O % 4 # 16]>()
        .commit_trim::<m![O % 4]>()
        .commit_view(kept.view_mut());
    prefetch(device);
    kept.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

fn project_landed_into<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    weight: &Dense<I, O>,
    landed: &DmTensor<bf16, Chip, FCl, FS<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    let slab: FWeight<I, O> = weight.to_dm(&mut device.tdma);
    contract_landed_into(device, &slab, landed, output);
}

fn land_panel<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Panel<I, H>,
) -> FIn<I, O, H> {
    let mut landed: FIn<I, O, H> = DmTensor::new();
    // SAFETY: the front has exactly one panel and one 16-row block.
    let blocked: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![I / ({ Symbol<H> }), 1, Chunk, I % ({ Symbol<H> })],
    > = unsafe { input.view().reshape() };
    blocked
        .tile::<m![1], 1, m![I / ({ Symbol<H> }), 1 = 1 # 1, Chunk, I % ({ Symbol<H> })]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

fn project_panel_into<I: AxisName, O: AxisName, H: AxisName, E: M>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: &Panel<I, H>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    let landed = land_panel(device, input);
    project_landed_into(device, weight, &landed, output);
}

/// The router's joint outputs: the experts' logits, then the shared gate's.
pub(crate) type Routes = FrontPair<Experts, G16>;
/// The shared expert's gate and up, or a key and value: two equal `Narrow` outputs.
pub(crate) type KeyValue = FrontPair<Narrow, Narrow>;
/// The shared gate's logits weight: 16 lanes of 256, as the 128-row front's.
pub type GateRows16 = Dense<Hidden, G16>;

/// A chunk's rows landed for a projection to `O`, copied to the slices that share the inputs by the DMA: the switch
/// copy of the 128-row fronts needs 64 rows a cluster to fill its slices, and 8 rows are little to copy.
pub(crate) fn land_hidden<O: AxisName>(device: &mut Device, rows: &Rows<Hidden>) -> FInRows<Hidden, O> {
    let mut landed: FInRows<Hidden, O> = DmTensor::new();
    rows.view().to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

/// [`project_pair`] of the two `Narrow` weights (key and value, or the shared expert's gate and up) over landed
/// rows, each weight loaded straight into its half of the slab.
fn project_narrow_pair(
    device: &mut Device,
    weights: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>),
    landed: &FInRows<Hidden, KeyValue>,
) -> Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> {
    let mut slab: FWeight<Hidden, KeyValue> = DmTensor::new();
    {
        // SAFETY: a weight's 512 outputs are one half of the joint outputs, in order.
        let half: HbmTensorView<'_, bf16, Chip, m![KeyValue % 512, Hidden]> =
            unsafe { weights.0.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![KeyValue / 512], 1, m![KeyValue / 512 = 1 #{!} 2, KeyValue % 512 / 32, Hidden / 256]>(0));
    }
    {
        // SAFETY: a weight's 512 outputs are one half of the joint outputs, in order.
        let half: HbmTensorView<'_, bf16, Chip, m![KeyValue % 512, Hidden]> =
            unsafe { weights.1.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![KeyValue / 512], 1, m![KeyValue / 512 = 1 #{!} 2, KeyValue % 512 / 32, Hidden / 256]>(1));
    }
    let mut output = HbmTensor::new();
    contract_landed_into(device, &slab, landed, &mut output);
    output
}

fn project_two_rows<I: AxisName, A: AxisName, B: AxisName>(
    device: &mut Device,
    weights: (&Dense<I, A>, &Dense<I, B>),
    input: &Rows<I>,
) -> (
    Panel<A, FrontKeptOutputs<I, A>>,
    Panel<B, FrontKeptOutputs<I, B>>,
) {
    const { assert!(A::SIZE == B::SIZE) };
    let mut landed: FInRows<I, A> = DmTensor::new();
    // SAFETY: the front has exactly one 16-row block.
    let blocked: HbmTensorView<'_, bf16, Chip, m![1, Chunk, I]> = unsafe { input.view().reshape() };
    blocked
        .tile::<m![1], 1, m![1 = 1 # 1, Chunk, I]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    let mut first = HbmTensor::new();
    project_landed_into(device, weights.0, &landed, &mut first);
    // SAFETY: equal output widths give the second projection the same physical input layout.
    let landed: FInRows<I, B> = unsafe { landed.reshape() };
    let mut second = HbmTensor::new();
    project_landed_into(device, weights.1, &landed, &mut second);
    (first, second)
}

fn project_panel<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: &Panel<I, H>,
) -> Panel<O, FrontKeptOutputs<I, O>> {
    let mut output = HbmTensor::new();
    project_panel_into(device, weight, input, &mut output);
    output
}

fn project_panel_rows<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: &Panel<I, H>,
) -> Rows<O> {
    let mut output = HbmTensor::new();
    project_panel_into(device, weight, input, &mut output);
    output
}

pub(crate) fn store_panel_rows<W: AxisName, H: AxisName>(
    device: &mut Device,
    panel: &Panel<W, H>,
    output: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, W]>,
) {
    let panel: RowDm<W> = panel.to_dm(&mut device.tdma);
    panel.view().to_hbm_view(&mut device.tdma, output);
}

// ---------------------------------------------------------------------------------------------
// The split-cluster variant: both clusters get ALL 16 rows (2 time steps of 8 lanes, `Chunk / 8`
// and `Chunk % 8`), and each cluster gets different outputs — the cluster is the outermost output
// factor `O / (O / 2)` — so every weight byte is loaded once. The slice tile comes from
// `front_tile(I, O / 2)` (the outputs of one cluster); its input-block count `.0` is today's, so
// every output stays the same sum over the same input blocks in the same order.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct SplitChunk<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct SplitSliceOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct SplitKeptOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct SplitPassOutputs<I, O>(core::marker::PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for SplitChunk<I, O> {
    const NAME: Ident = Ident::new("Front16SplitChunk");
    const SIZE: usize = I::SIZE / front_tile(I::SIZE, O::SIZE / 2).0;
}
impl<I: AxisName, O: AxisName> AxisName for SplitSliceOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16SplitSliceOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE / 2).0 / 8 * front_tile(I::SIZE, O::SIZE / 2).1;
}
impl<I: AxisName, O: AxisName> AxisName for SplitKeptOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16SplitKeptOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE / 2).1;
}
impl<I: AxisName, O: AxisName> AxisName for SplitPassOutputs<I, O> {
    const NAME: Ident = Ident::new("Front16SplitPassOutputs");
    const SIZE: usize = 256 / front_tile(I::SIZE, O::SIZE / 2).0
        * SplitSliceOutputs::<I, O>::SIZE
        * front_tile(I::SIZE, O::SIZE / 2).2;
}

pub(crate) type FSC<I, O> = Symbol<SplitChunk<I, O>>;
pub(crate) type FSN<I, O> = Symbol<SplitSliceOutputs<I, O>>;
pub(crate) type FSR<I, O> = Symbol<SplitKeptOutputs<I, O>>;
pub(crate) type FSP<I, O> = Symbol<SplitPassOutputs<I, O>>;
/// A joint pair output as the m! macro names it (a concrete generic type needs braces).
pub(crate) type FJoint<A, B> = Symbol<FrontPair<A, B>>;

/// The cluster: the outermost output factor; cluster 0 computes outputs `[0, O / 2)`, cluster 1
/// `[O / 2, O)`, each over all 16 rows.
pub(crate) type FClSplit<O: AxisName> = m![O / (O / 2)];
pub(crate) type FSSplit<I, O> = m![O % ({ FSP<I, O> }) / ({ FSN<I, O> }), I / ({ FSC<I, O> })];
type FKSsSplit<I, O> = m![
    O % ({ FSP<I, O> }) / ({ FSN<I, O> }),
    O % ({ FSN<I, O> }) / ({ FSR<I, O> }),
    Chunk / 8 # 8
];
pub(crate) type FWeightSplit<I, O> = DmTensor<
    bf16,
    Chip,
    FClSplit<O>,
    FSSplit<I, O>,
    m![O % ({ FSN<I, O> }), I % ({ FSC<I, O> })],
>;
pub(crate) type FInSplit<I, O, H> = DmTensor<
    bf16,
    Chip,
    FClSplit<O>,
    FSSplit<I, O>,
    m![I % ({ FSC<I, O> }) / ({ Symbol<H> }), Chunk, I % ({ Symbol<H> })],
>;
pub(crate) type FInRowsSplit<I, O> =
    DmTensor<bf16, Chip, FClSplit<O>, FSSplit<I, O>, m![Chunk, I % ({ FSC<I, O> })]>;
type FRegisterSplit<I, O> = TrfTensor<
    bf16,
    Chip,
    FClSplit<O>,
    FSSplit<I, O>,
    m![Chunk % 8],
    m![I % ({ FSC<I, O> }) / 8, Chunk / 8, I % 8],
>;
pub(crate) type FResultSplit<I, O> =
    DmTensor<bf16, Chip, FClSplit<O>, FKSsSplit<I, O>, m![Chunk % 8, O % ({ FSR<I, O> })]>;
type FFoldedSplit<I, O> = m![
    O % ({ FSN<I, O> }) / ({ FSR<I, O> }),
    O % ({ FSR<I, O> }) / 8,
    Chunk / 8,
    O % 8
];

/// [`contract_landed_kept`] over the split-cluster layout: the slab holds one cluster's `O / 2`
/// outputs, both clusters read all 16 rows as 2 time steps of 8 lanes, and the result stores 16
/// rows. The packet shapes, contraction order, inter-slice FP32 sum and final cast are unchanged.
pub(crate) fn contract_landed_split<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    slab: &FWeightSplit<I, O>,
    landed: &DmTensor<bf16, Chip, FClSplit<O>, FSSplit<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    // The slice tile's input-block count is today's, so every output keeps its sum order.
    const { assert!(front_tile(I::SIZE, O::SIZE).0 == front_tile(I::SIZE, O::SIZE / 2).0) };
    const { assert!(front_tile(I::SIZE, O::SIZE / 2).2 == 1) };
    let register: FRegisterSplit<I, O> = device
        .sub
        .begin(landed.view())
        .fetch::<m![Chunk % 8, I % ({ FSC<I, O> }) / 8], m![Chunk / 8, I % 8]>()
        .collect::<m![Chunk % 8, I % ({ FSC<I, O> }) / 8], m![Chunk / 8, I % 8]>()
        .to_trf();
    let mut kept: FResultSplit<I, O> = DmTensor::new();
    device
        .main
        .begin(slab.view())
        .fetch::<m![O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4], m![O % 8, I % 4]>()
        .collect::<
            m![(O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4), O % 8 / (O % 8 / 2)],
            m![O % 8 % (O % 8 / 2), I % 4],
        >()
        .contract_outer::<
            m![O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4, Chunk / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ FSN<I, O> }) / 8, Chunk / 8]>()
        .contract_lane::<FFoldedSplit<I, O>, m![Chunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FKSsSplit<I, O>, m![O % ({ FSR<I, O> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![Chunk % 8 # 16]>()
        .transpose::<m![O % ({ FSR<I, O> }) / 4, Chunk % 8], m![O % 4 # 16]>()
        .commit_trim::<m![O % 4]>()
        .commit_view(kept.view_mut());
    kept.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

/// [`contract_landed_split`] with the rounded result left in DM. The packet shapes, contraction
/// order, inter-slice FP32 sum and final cast are unchanged.
pub(crate) fn contract_landed_split_dm<I: AxisName, O: AxisName, LE: M>(
    device: &mut Device,
    slab: &FWeightSplit<I, O>,
    landed: &DmTensor<bf16, Chip, FClSplit<O>, FSSplit<I, O>, LE>,
) -> FResultSplit<I, O> {
    // The slice tile's input-block count is today's, so every output keeps its sum order.
    const { assert!(front_tile(I::SIZE, O::SIZE).0 == front_tile(I::SIZE, O::SIZE / 2).0) };
    const { assert!(front_tile(I::SIZE, O::SIZE / 2).2 == 1) };
    let register: FRegisterSplit<I, O> = device
        .sub
        .begin(landed.view())
        .fetch::<m![Chunk % 8, I % ({ FSC<I, O> }) / 8], m![Chunk / 8, I % 8]>()
        .collect::<m![Chunk % 8, I % ({ FSC<I, O> }) / 8], m![Chunk / 8, I % 8]>()
        .to_trf();
    let mut kept: FResultSplit<I, O> = DmTensor::new();
    device
        .main
        .begin(slab.view())
        .fetch::<m![O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4], m![O % 8, I % 4]>()
        .collect::<
            m![(O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4), O % 8 / (O % 8 / 2)],
            m![O % 8 % (O % 8 / 2), I % 4],
        >()
        .contract_outer::<
            m![O % ({ FSN<I, O> }) / 8, I % ({ FSC<I, O> }) / 4, Chunk / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ FSN<I, O> }) / 8, Chunk / 8]>()
        .contract_lane::<FFoldedSplit<I, O>, m![Chunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FKSsSplit<I, O>, m![O % ({ FSR<I, O> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![Chunk % 8 # 16]>()
        .transpose::<m![O % ({ FSR<I, O> }) / 4, Chunk % 8], m![O % 4 # 16]>()
        .commit_trim::<m![O % 4]>()
        .commit_view(kept.view_mut());
    kept
}

/// An activation of the split contraction's kept result where it lies, rounded again, as the
/// models' `Silu` and `Sigmoid` do on a tensor in HBM: one FP32 pass over the kept elements,
/// `x` narrowed to four lanes, rounded once to BF16.
macro_rules! activate_split {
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

/// The split contraction's kept result as whole rows of one output half in DM: the cluster names
/// the half (`FClSplit`), a slice one row's half-width outputs, so a store from it moves whole
/// rows. A DM copy may regroup a mapping only while it names the source's axes, so the rows keep
/// the joint output axis, factored as the store reads it.
type SplitRows<O> = DmTensor<bf16, Chip, FClSplit<O>, m![Chunk, 1 # 16], m![O % (O / 2)]>;

/// The kept result as [`SplitRows`]: one DM copy, each cluster's half in its own rows.
pub(crate) fn kept_split_rows<I: AxisName, O: AxisName>(
    device: &mut Device,
    kept: FResultSplit<I, O>,
) -> SplitRows<O> {
    kept.to_dm(&mut device.tdma)
}

/// [`project_landed_into`] over the split-cluster layout: the weight loads into one cluster half,
/// every weight byte once.
fn project_landed_split<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    weight: &Dense<I, O>,
    landed: &DmTensor<bf16, Chip, FClSplit<O>, FSSplit<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    let slab: FWeightSplit<I, O> = weight.to_dm(&mut device.tdma);
    contract_landed_split(device, &slab, landed, output);
}

/// [`land_hidden`]'s split-cluster counterpart: all 16 rows land in both clusters.
pub(crate) fn land_rows_split<I: AxisName, O: AxisName>(
    device: &mut Device,
    rows: &Rows<I>,
) -> FInRowsSplit<I, O> {
    let mut landed: FInRowsSplit<I, O> = DmTensor::new();
    // SAFETY: the front has exactly one 16-row block.
    let blocked: HbmTensorView<'_, bf16, Chip, m![1, Chunk, I]> =
        unsafe { rows.view().reshape() };
    blocked
        .tile::<m![1], 1, m![1 = 1 # 1, Chunk, I]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

/// The mixed rows landed for a split-cluster projection to `O`: all 16 rows in both clusters.
pub(crate) fn land_hidden_split<O: AxisName>(
    device: &mut Device,
    rows: &Rows<Hidden>,
) -> FInRowsSplit<Hidden, O> {
    let mut landed: FInRowsSplit<Hidden, O> = DmTensor::new();
    rows.view().to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

/// [`land_panel`]'s split-cluster counterpart.
pub(crate) fn land_panel_split<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Panel<I, H>,
) -> FInSplit<I, O, H> {
    let mut landed: FInSplit<I, O, H> = DmTensor::new();
    // SAFETY: the front has exactly one panel and one 16-row block.
    let blocked: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![I / ({ Symbol<H> }), 1, Chunk, I % ({ Symbol<H> })],
    > = unsafe { input.view().reshape() };
    blocked
        .tile::<m![1], 1, m![I / ({ Symbol<H> }), 1 = 1 # 1, Chunk, I % ({ Symbol<H> })]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

/// [`project_panel`]'s split-cluster counterpart.
pub(crate) fn project_panel_split<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: &Panel<I, H>,
) -> Panel<O, SplitKeptOutputs<I, O>> {
    let mut output: Panel<O, SplitKeptOutputs<I, O>> = HbmTensor::new();
    let landed = land_panel_split(device, input);
    project_landed_split(device, weight, &landed, &mut output);
    output
}

/// The joint weight of two equal-output projections as one slab, split by cluster: cluster 0 gets
/// the first weight's outputs, cluster 1 the second's — each weight byte loaded once.
pub(crate) fn pair_slab_split<I: AxisName, A: AxisName, B: AxisName>(
    device: &mut Device,
    weights: (&Dense<I, A>, &Dense<I, B>),
) -> FWeightSplit<I, FrontPair<A, B>> {
    const { assert!(A::SIZE == B::SIZE) };
    let mut slab: FWeightSplit<I, FrontPair<A, B>> = DmTensor::new();
    {
        // SAFETY: a weight's `O / 2` outputs are the first half of the joint outputs, in order.
        let half: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ FJoint<A, B> } % ({ FJoint<A, B> } / 2), I],
        > = unsafe { weights.0.view().reshape() };
        half.to_dm_view(
            &mut device.tdma,
            slab
                .view_mut()
                .cluster_tile::<
                    m![{ FJoint<A, B> } / ({ FJoint<A, B> } / 2)],
                    1,
                    m![{ FJoint<A, B> } / ({ FJoint<A, B> } / 2) = 1 #{!} 2]
                >(0),
        );
    }
    {
        // SAFETY: the equal-width second weight follows the first in feature-block order.
        let half: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ FJoint<A, B> } % ({ FJoint<A, B> } / 2), I],
        > = unsafe { weights.1.view().reshape() };
        half.to_dm_view(
            &mut device.tdma,
            slab
                .view_mut()
                .cluster_tile::<
                    m![{ FJoint<A, B> } / ({ FJoint<A, B> } / 2)],
                    1,
                    m![{ FJoint<A, B> } / ({ FJoint<A, B> } / 2) = 1 #{!} 2]
                >(1),
        );
    }
    slab
}

/// Line layout: a slice holds one stream of one row (2048 values, 4 KB contiguous), so a
/// line's norm reduces in its slice and every DMA moves whole lines. 64 lines over 2 clusters:
/// 32 lines a cluster, the rest of the 256 slices padding.
pub(crate) type LCl = m![Lines / 32];
pub(crate) type LSl = m![Lines % 32 # 256];
pub(crate) type Line<D = bf16> = DmTensor<D, Chip, LCl, LSl, m![Hidden]>;

pub(crate) fn lines_of(device: &mut Device, rows: &Rows<Wide>) -> Line {
    // SAFETY: [16, 8192] is 64 lines of 2048 in order.
    let lines: HbmTensorView<'_, bf16, Chip, m![Lines, Hidden]> = unsafe { rows.view().reshape() };
    lines.to_dm(&mut device.tdma)
}

/// Half `h` of each line into the VRF in FP32.
pub(crate) fn half_vrf<C: M, S: M>(
    device: &mut Device,
    line: &DmTensor<bf16, Chip, C, S, m![Hidden]>,
    h: usize,
) -> VrfTensor<f32, Chip, C, S, m![Hidden % 1024]> {
    device
        .sub
        .begin(
            line.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

/// `bf16(a op b)` of half `h` of each line, `b` in the VRF, into half `h` of `out`.
pub(crate) fn half_op<C: M, S: M>(
    device: &mut Device,
    a: &DmTensor<bf16, Chip, C, S, m![Hidden]>,
    b: &VrfTensor<f32, Chip, C, S, m![Hidden % 1024]>,
    op: FpBinaryOp,
    out: &mut DmTensor<bf16, Chip, C, S, m![Hidden]>,
    h: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, b)
        .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} 2048]>(h),
        );
}

/// The hyper-connection norm of each row's streams: `n = u + bf16(u w)`, `u = bf16(x / rms(x))`
/// per stream, as `qwen4_hc::hc_norm2_body` (a line's squares summed in its slice, then / 2048).
pub fn hc_norm_rows(device: &mut Device, offsets: &Rows<Wide>, input: &StreamRows) -> Rows<Wide> {
    let out: StreamRows = hc_norm_rows_dm(device, offsets, input).to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    unsafe { out.reshape::<Chip, m![Chunk, Wide]>() }
}

fn hc_norm_rows_dm(device: &mut Device, offsets: &Rows<Wide>, input: &StreamRows) -> Line {
    const EPS: f32 = 1e-6;
    let x: Line = input.to_dm(&mut device.tdma);
    let variance: DmTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: Line = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let off = lines_of(device, offsets);
    let mut scaled: Line = DmTensor::new();
    let mut sum: Line = DmTensor::new();
    for h in 0..2 {
        let o = half_vrf(device, &off, h);
        half_op(
            device,
            &unit,
            &o,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut scaled,
            h,
        );
    }
    for h in 0..2 {
        let sv = half_vrf(device, &scaled, h);
        half_op(device, &unit, &sv, FpBinaryOp::AddF, &mut sum, h);
    }
    sum
}

/// `mean_streams(bf16(bf16(sigmoid(w)) n))` of each row: the 4 lines of a row are 4 neighbouring
/// slices, summed by the inter-slice reduction (each product times 0.25, rounded once).
fn mix_tail_rows(device: &mut Device, weights: &Rows<Wide>, normed: &Rows<Wide>) -> Rows<Hidden> {
    let w = lines_of(device, weights);
    let n = lines_of(device, normed);
    let s: Line = device
        .main
        .begin(w.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut product: Line = DmTensor::new();
    for h in 0..2 {
        let nv = half_vrf(device, &n, h);
        half_op(
            device,
            &s,
            &nv,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut product,
            h,
        );
    }
    // The mean with a row a slice (its 4 streams, 16 KB): the quarters sum in the slice in stream
    // order, as `qwen4_hc::stream_mean`.
    type RCl = m![Chunk / 8];
    type RSl = m![Chunk % 8 # 256];
    let product: StreamRows = product.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines are 16 rows of 4 streams in order.
    let product: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { product.view().reshape() };
    let product: DmTensor<bf16, Chip, RCl, RSl, m![Streams, Hidden]> =
        product.to_dm(&mut device.tdma);
    let mean: DmTensor<bf16, Chip, RCl, RSl, m![Hidden]> = device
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
        .commit();
    mean.to_hbm(&mut device.tdma)
}

/// [`super::qwen4_prefill::moe_front_rows2`] over 16 rows: the same arithmetic, but the
/// mixed rows land once and both the router pair and the shared expert read them.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows16(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    input: &StreamRows,
    (x, gates, logits, shared, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<Hidden>,
        &mut Rows<G16>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    // The mixed rows land once; the router pair and the shared expert both read them.
    let landed = land_hidden::<Routes>(device, &mixed);
    let mut slab: FWeight<Hidden, Routes> = DmTensor::new();
    {
        // SAFETY: a weight's 256 outputs are one half of the joint outputs, in order.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { router.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(0));
    }
    {
        // SAFETY: as above.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { gate16.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(1));
    }
    let mut routes: Panel<Routes, FrontKeptOutputs<Hidden, Routes>> = HbmTensor::new();
    contract_landed_into(device, &slab, &landed, &mut routes);
    let l = panel_first(&routes);
    store_panel_rows(device, &l, logits.view_mut());
    let l = panel_second(&routes);
    let sgl_experts: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Experts]> =
        unsafe { sgl.view_mut().reshape() };
    store_panel_rows(device, &l, sgl_experts);
    // SAFETY: the router and the shared expert tile their inputs alike, so the landed rows have one
    // physical layout; the shared gate and up read the same landed rows as the router.
    let landed: FInRows<Hidden, KeyValue> = unsafe { landed.reshape() };
    let gate_up = project_narrow_pair(device, (shared_gate, shared_up), &landed);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project_panel(device, shared_down, &hh);
    store_panel_rows(device, &y, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`super::qwen4_prefill::gdn_front_rows_x`] over 16 rows: the same arithmetic, the
/// mixed rows landed once for `wz` and `wab` (they tile their inputs alike).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows16_x(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wz, wab): (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    input: &StreamRows,
    (x, gates): (&mut Rows<Hidden>, &mut Rows<Gates>),
    (z, ab): (&mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    // The mixed rows land once; `wz` and `wab` both read them.
    let landed: FInRows<Hidden, Half> = land_hidden(device, &mixed);
    project_landed_into(device, wz, &landed, z);
    // SAFETY: `wz` and `wab` tile their inputs alike, so the landed rows have one physical layout.
    let landed: FInRows<Hidden, Experts> = unsafe { landed.reshape() };
    let mut o: Panel<Experts, FrontKeptOutputs<Hidden, Experts>> = HbmTensor::new();
    project_landed_into(device, wab, &landed, &mut o);
    store_panel_rows(device, &o, ab.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// The mixer over 16 rows from its landed inputs: the gates stored, the mixed rows returned. Both results of the pair
/// stay on the chip through their activations, so HBM gets whole rows of the gates instead of 32 to 128-byte pieces.
fn mix_split(
    device: &mut Device,
    (slab, up): (&FWeightSplit<Wide, FrontPair<Rank, Gates>>, &Dense<Rank, Wide>),
    landed: &FInRowsSplit<Wide, FrontPair<Rank, Gates>>,
    normed: &Rows<Wide>,
    gates: &mut Rows<Gates>,
) -> Rows<Hidden> {
    // The mixer's two results stay on the chip: each activation runs where the kept elements lie
    // (one FP32 pass, rounded once, as the models' ops do), and the stores below move whole rows.
    let kept = contract_landed_split_dm(device, slab, landed);
    let low = activate_split!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    let g = activate_split!(device, kept, Wide, FrontPair<Rank, Gates>, |x| {
        x.vector_fp_unary(FpUnaryOp::Sigmoid)
    });
    // The Silu'd low rows go to HBM in the panel layout `up`'s landing reads in whole blocks. The
    // store must name the joint axis the kept result carries, so it goes through a view of the
    // same bytes under that name; the landing reads the panel as `Rank` always has.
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
    let mut weights: Rows<Wide> = HbmTensor::new();
    project_landed_split(device, up, &landed_up, &mut weights);
    let mixed = mix_tail_rows(device, &weights, normed);
    // The gates store reads whole rows of the second output half, where the Sigmoid'd inject
    // results lie; only that cluster's tile is stored.
    let g_rows: SplitRows<FrontPair<Rank, Gates>> = kept_split_rows(device, g);
    // SAFETY: `Rows<Gates>` is 16 rows of 256 values in order: the same bytes as the joint axis'
    // second half.
    let gates_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2)],
    > = unsafe { gates.view_mut().reshape() };
    g_rows
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, gates_half);
    mixed
}

/// [`moe_front_rows16`] with the split-cluster layout: `down` and `inject`, the router pair and
/// the shared gate/up each load their weights once (one weight per cluster), `up` and the shared
/// `down` load one half per cluster, over all 16 rows.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows16_split(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    input: &StreamRows,
    (x, gates, logits, shared, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<Hidden>,
        &mut Rows<G16>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    // The mixer's down and inject share one joint contraction: cluster 0 computes the down
    // outputs, cluster 1 the inject outputs, both over all 16 rows.
    let landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> = land_rows_split(device, &normed);
    let slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let mixed = mix_split(device, (&slab, up), &landed, &normed, gates);
    // The mixed rows land once; the router pair and the shared expert both read them.
    let landed = land_hidden_split::<Routes>(device, &mixed);
    let slab: FWeightSplit<Hidden, Routes> = pair_slab_split(device, (router, gate16));
    // The router's kept result stays on the chip: one DM copy lays it out as whole rows of each
    // output half, and the two stores each read one cluster's tile.
    let kept_r = contract_landed_split_dm(device, &slab, &landed);
    let r_rows: SplitRows<Routes> = kept_split_rows(device, kept_r);
    // SAFETY: `Rows<Experts>` is 16 rows of 256 values in order: the same bytes as the joint
    // axis' first half.
    let logits_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Experts, G16> } % ({ FJoint<Experts, G16> } / 2)],
    > = unsafe { logits.view_mut().reshape() };
    r_rows
        .view()
        .cluster_tile::<
            FClSplit<Routes>,
            1,
            m![{ FClSplit<Routes> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, logits_half);
    // SAFETY: as above, for the second half.
    let sgl_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Experts, G16> } % ({ FJoint<Experts, G16> } / 2)],
    > = unsafe { sgl.view_mut().reshape() };
    r_rows
        .view()
        .cluster_tile::<
            FClSplit<Routes>,
            1,
            m![{ FClSplit<Routes> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, sgl_half);
    // SAFETY: the router and the shared expert tile their inputs alike, so the landed rows have one
    // physical layout; the shared gate and up read the same landed rows as the router.
    let landed: FInRowsSplit<Hidden, KeyValue> = unsafe { landed.reshape() };
    let gup_slab: FWeightSplit<Hidden, KeyValue> =
        pair_slab_split(device, (shared_gate, shared_up));
    // shortcut: the shared expert goes through HBM between its steps. In DM the product needs both output halves in one
    // slice, two copies of 1 MB, mostly padding; with them the whole kernel took 110 us on the chip, 109 before.
    let mut gate_up: Panel<KeyValue, SplitKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_split(device, &gup_slab, &landed, &mut gate_up);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project_panel_split(device, shared_down, &hh);
    store_panel_rows(device, &y, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`gdn_front_rows16_x`] with the split-cluster layout: `wz` loads its weight once (one half per
/// cluster) over all 16 rows; `wab` keeps the old row split.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows16_x_split(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wz, wab): (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    input: &StreamRows,
    (x, gates): (&mut Rows<Hidden>, &mut Rows<Gates>),
    (z, ab): (&mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> = land_rows_split(device, &normed);
    let slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let mixed = mix_split(device, (&slab, up), &landed, &normed, gates);
    // `wz` reads the split-cluster landed rows (its weight loads once); `wab` keeps the old row
    // split and lands the rows a second time in its own layout.
    let landed_wz: FInRowsSplit<Hidden, Half> = land_hidden_split(device, &mixed);
    let slab_wz: FWeightSplit<Hidden, Half> = wz.to_dm(&mut device.tdma);
    let kept_z = contract_landed_split_dm(device, &slab_wz, &landed_wz);
    // The kept result as whole rows of each output half: the store reads both clusters.
    let z_rows: SplitRows<Half> = kept_split_rows(device, kept_z);
    z_rows.view().to_hbm_view(&mut device.tdma, z.view_mut());
    let landed_ab: FInRows<Hidden, Experts> = land_hidden(device, &mixed);
    let mut o: Panel<Experts, FrontKeptOutputs<Hidden, Experts>> = HbmTensor::new();
    project_landed_into(device, wab, &landed_ab, &mut o);
    store_panel_rows(device, &o, ab.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`super::qwen4_prefill::attn_front_rows8_sw`] over 16 rows, without the q projection: `qwen4_head16::wide16`
/// projects q from the stored mixed rows `x`, as `gdn_front_rows16_x_split` does. Key and value share one joint
/// contraction (one weight a cluster), and the index projection takes the split outputs: its slice tile's
/// input-block count is the kv pair's, so every output keeps its sum over the same input blocks in the same
/// order. The old kernel projects the index with fom's `Linear`, whose derived row tile at 64 rows a cluster is
/// `front_tile(Hidden, IndexPadded)` — the same 8 input blocks of 256, the same packet, the same inter-slice sum.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows16_x(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wk, wv): (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    (x, gates, k, v, index): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<IndexPadded>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    // The mixer's down and inject share one joint contraction: cluster 0 computes the down
    // outputs, cluster 1 the inject outputs, both over all 16 rows.
    let landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> = land_rows_split(device, &normed);
    let slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let mixed = mix_split(device, (&slab, up), &landed, &normed, gates);
    // Key and value share one joint contraction: one weight a cluster, both over all 16 rows.
    let landed: FInRowsSplit<Hidden, KeyValue> = land_hidden_split(device, &mixed);
    let kv_slab: FWeightSplit<Hidden, KeyValue> = pair_slab_split(device, (wk, wv));
    let mut kv: Panel<KeyValue, SplitKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_split(device, &kv_slab, &landed, &mut kv);
    store_panel_rows(device, &panel_first(&kv), k.view_mut());
    store_panel_rows(device, &panel_second(&kv), v.view_mut());
    // The index projection reads the same landed rows and takes the split outputs. Its kept
    // result stays on the chip and goes to HBM as whole rows of each output half.
    // SAFETY: `KeyValue` and `IndexPadded` are the same width and tile their inputs alike (the same
    // 8 input blocks), so the landed rows have one physical layout.
    let landed: FInRowsSplit<Hidden, IndexPadded> = unsafe { landed.reshape() };
    let slab_index: FWeightSplit<Hidden, IndexPadded> = windex.to_dm(&mut device.tdma);
    let kept_index = contract_landed_split_dm(device, &slab_index, &landed);
    let index_rows: SplitRows<IndexPadded> = kept_split_rows(device, kept_index);
    index_rows.view().to_hbm_view(&mut device.tdma, index.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// The first cells of a tensor's buffer as a smaller tensor: a chunk's first 16 rows of its 128.
pub(crate) fn first<A: M, B: M>(
    tensor: &HbmTensor<bf16, Chip, A>,
) -> io::Result<HbmTensor<bf16, Chip, B>> {
    // SAFETY: the alias is used by launches in submission order with those of `tensor`.
    let whole: HbmTensor<bf16, Chip, A> = unsafe { tensor.view().alias() };
    let buffer = whole.into_buffer();
    let part = buffer
        .alias(..HbmTensor::<bf16, Chip, B>::size())
        .map_err(io::Error::other)?;
    super::qwen4_arena::tensor(&part)
}

/// Whether a decode step's attention front runs over its 16 rows too, with q from `wide16` (`QWEN4_ATTN16=0`: over a
/// chunk of 128, q's rows not rounded to FP8).
pub(crate) fn attn16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_ATTN16").map_or(true, |v| v != "0"))
}

/// Whether a decode step's fronts run over its 16 rows (default) or over a chunk of 128 (`QWEN4_FRONT16=0`).
pub(crate) fn front16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FRONT16").map_or(true, |v| v != "0"))
}

/// Whether the 16-row fronts load each weight once, its outputs split between the clusters (default), or into both
/// clusters with the rows split (`QWEN4_FRONT16_SPLIT=0`).
pub(crate) fn front16_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FRONT16_SPLIT").map_or(true, |v| v != "0"))
}

/// Both 16-row fronts against the 128-row ones, on the first 16 rows of random chunks: values whose bits
/// differ, non-finite values, the largest magnitude, and microseconds a launch over `n`.
pub async fn front16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_front16_lap::{attn_front_rows16_lap, gdn_front_rows16_lap, moe_front_rows16_lap};
    use super::qwen4_prefill::{self as p, Chunk as Chunk128, Lines as Lines512};
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |count: usize, scale: f32| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = 2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0;
                bf16::from_f32(scale * v)
            })
            .collect()
    };
    macro_rules! up {
        ($t:ty, $e:ty, $count:expr, $scale:expr) => {{
            let t: $t = HostTensor::<bf16, $e>::from_vec(random($count, $scale))
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    let (h, w, r, s) = (Hidden::SIZE, Wide::SIZE, Rank::SIZE, Narrow::SIZE);
    let input = up!(p::StreamRows, m![Lines512, Hidden], 128 * w, 1.0);
    let offsets = up!(p::Rows<Wide>, m![Chunk128, Wide], 128 * w, 0.1);
    let down = up!(Dense<Wide, Rank>, m![Rank, Wide], r * w, 0.03);
    let up_w = up!(Dense<Rank, Wide>, m![Wide, Rank], w * r, 0.1);
    let inject = up!(Dense<Wide, Gates>, m![Gates, Wide], r * w, 0.03);
    let router = up!(Dense<Hidden, Experts>, m![Experts, Hidden], r * h, 0.05);
    let gate16 = up!(GateRows16, m![G16, Hidden], r * h, 0.05);
    let sg = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], s * h, 0.05);
    let su = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], s * h, 0.05);
    let sd = up!(Dense<Narrow, Hidden>, m![Hidden, Narrow], s * h, 0.05);
    let wz = up!(Dense<Hidden, Half>, m![Half, Hidden], Half::SIZE * h, 0.05);
    let wk = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], s * h, 0.05);
    let wv = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], s * h, 0.05);
    let windex =
        up!(Dense<Hidden, IndexPadded>, m![IndexPadded, Hidden], IndexPadded::SIZE * h, 0.05);
    // The q weight as the old front's block-FP8 pair and `wide16`'s decode pair, one quantization.
    let qw = random(w * h, 0.05);
    let qw_bytes: Vec<u8> = qw.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    drop(qw);
    let (qcodes, qprefill, qdecode) = super::qwen4_dense8::quantize_host_dual(&qw_bytes, w, h);
    let qprefill = super::qwen4_dense8::front_tile_scales(&qprefill, w, h);
    let wq_c: super::qwen4_dense8::Dense8<Hidden, Wide> =
        HostTensor::<f8e4m3, m![Wide, Hidden]>::from_vec(qcodes)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
    let wq_s: super::qwen4_dense8::Dense8Scales<Hidden, Wide> = HostTensor::<
        f32,
        super::qwen4_dense8::ScalesLayout<Hidden, Wide>,
    >::from_vec(qprefill)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    use super::qwen4_gemv8::{B16, G, WIDE8Codes, WIDE8Scales};
    use super::qwen4_head16::{wide16, HeadRows, WideRows, HU, HR};
    // SAFETY: row-major [Wide, Hidden] codes are [Wide, B16, G] with Hidden = B16 x G, the same
    // bytes in the same order; the alias lives no longer than the launches that read it.
    let wc: WIDE8Codes = unsafe { wq_c.view().reshape::<Chip, m![Wide, B16, G]>().alias() };
    let ws: WIDE8Scales = HostTensor::<f32, m![Wide / 16, B16]>::from_vec(qdecode)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut report: Vec<(String, f64)> = Vec::new();
    macro_rules! outputs {
        () => {{
            let x: p::Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            let gates: p::Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
            let logits: p::Rows<Experts> = HbmTensor::alloc(device).map_err(other)?;
            let shared: p::Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            let sgl: p::Rows<G16> = HbmTensor::alloc(device).map_err(other)?;
            let z: p::Rows<Half> = HbmTensor::alloc(device).map_err(other)?;
            (x, gates, logits, shared, sgl, z)
        }};
    }
    let (mut old, new, split, lap) = (outputs!(), outputs!(), outputs!(), outputs!());
    let (offsets16, input16): (Rows<Wide>, StreamRows) = (first(&offsets)?, first(&input)?);
    let mut part: (Rows<Hidden>, Rows<Gates>, Rows<Experts>, Rows<Hidden>, Rows<G16>, Rows<Half>) = (
        first(&new.0)?,
        first(&new.1)?,
        first(&new.2)?,
        first(&new.3)?,
        first(&new.4)?,
        first(&new.5)?,
    );
    let mut part_split: (Rows<Hidden>, Rows<Gates>, Rows<Experts>, Rows<Hidden>, Rows<G16>, Rows<Half>) =
        (
            first(&split.0)?,
            first(&split.1)?,
            first(&split.2)?,
            first(&split.3)?,
            first(&split.4)?,
            first(&split.5)?,
        );
    let mut part_lap: (Rows<Hidden>, Rows<Gates>, Rows<Experts>, Rows<Hidden>, Rows<G16>, Rows<Half>) =
        (
            first(&lap.0)?,
            first(&lap.1)?,
            first(&lap.2)?,
            first(&lap.3)?,
            first(&lap.4)?,
            first(&lap.5)?,
        );
    // The attention front's outputs: the old kernel's 128 rows, and the new kernel's first 16.
    let mut old_a: (
        p::Rows<Gates>,
        p::Rows<Wide>,
        p::Rows<Narrow>,
        p::Rows<Narrow>,
        p::Rows<IndexPadded>,
    ) = (
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
    );
    let new_a: (
        p::Rows<Hidden>,
        p::Rows<Gates>,
        p::Rows<Narrow>,
        p::Rows<Narrow>,
        p::Rows<IndexPadded>,
    ) = (
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
    );
    let mut part_attn: (Rows<Hidden>, Rows<Gates>, Rows<Narrow>, Rows<Narrow>, Rows<IndexPadded>) =
        (
            first(&new_a.0)?,
            first(&new_a.1)?,
            first(&new_a.2)?,
            first(&new_a.3)?,
            first(&new_a.4)?,
        );
    // The lap attention front's outputs, as the new kernel's: the same shape, the same launch.
    let lap_a: (
        p::Rows<Hidden>,
        p::Rows<Gates>,
        p::Rows<Narrow>,
        p::Rows<Narrow>,
        p::Rows<IndexPadded>,
    ) = (
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
    );
    let mut part_attn_lap:
        (Rows<Hidden>, Rows<Gates>, Rows<Narrow>, Rows<Narrow>, Rows<IndexPadded>) = (
            first(&lap_a.0)?,
            first(&lap_a.1)?,
            first(&lap_a.2)?,
            first(&lap_a.3)?,
            first(&lap_a.4)?,
        );
    // `wide16` reads the new kernel's x as the head's 16 rows, and writes q as the head's rows.
    let xhead: HeadRows = {
        let whole: Rows<Hidden> = unsafe { part_attn.0.view().alias() };
        let buffer = whole.into_buffer();
        let part = buffer.alias(..HeadRows::size()).map_err(other)?;
        super::qwen4_arena::tensor(&part)?
    };
    let mut q16: WideRows = HbmTensor::alloc(device).map_err(other)?;
    macro_rules! moe {
        ($kernel:expr, $offsets:expr, $input:expr, $o:expr) => {
            launch(
                $kernel,
                (
                    &mut *device,
                    $offsets,
                    (&down, &up_w, &inject),
                    &router,
                    &gate16,
                    (&sg, &su, &sd),
                    $input,
                    (&mut $o.0, &mut $o.1, &mut $o.2, &mut $o.3, &mut $o.4),
                ),
            )
        };
    }
    macro_rules! gdn {
        ($kernel:expr, $offsets:expr, $input:expr, $o:expr) => {
            launch(
                $kernel,
                (
                    &mut *device,
                    $offsets,
                    (&down, &up_w, &inject),
                    (&wz, &router),
                    $input,
                    (&mut $o.0, &mut $o.1),
                    (&mut $o.5, &mut $o.2),
                ),
            )
        };
    }
    macro_rules! attn_old {
        ($offsets:expr, $input:expr) => {
            launch(
                p::attn_front_rows8_sw,
                (
                    &mut *device,
                    $offsets,
                    (&down, &up_w, &inject),
                    (&wq_c, &wq_s, &wk, &wv),
                    &windex,
                    $input,
                    &mut old_a.0,
                    (&mut old_a.1, &mut old_a.2, &mut old_a.3),
                    &mut old_a.4,
                ),
            )
        };
    }
    macro_rules! attn_new {
        ($offsets:expr, $input:expr, $o:expr) => {
            launch(
                attn_front_rows16_x,
                (
                    &mut *device,
                    $offsets,
                    (&down, &up_w, &inject),
                    (&wk, &wv),
                    &windex,
                    $input,
                    (&mut $o.0, &mut $o.1, &mut $o.2, &mut $o.3, &mut $o.4),
                ),
            )
        };
    }
    macro_rules! attn_lap {
        ($offsets:expr, $input:expr, $o:expr) => {
            launch(
                attn_front_rows16_lap,
                (
                    &mut *device,
                    $offsets,
                    (&down, &up_w, &inject),
                    (&wk, &wv),
                    &windex,
                    $input,
                    (&mut $o.0, &mut $o.1, &mut $o.2, &mut $o.3, &mut $o.4),
                ),
            )
        };
    }
    macro_rules! differ {
        ($name:literal, $field:tt, $e:ty) => {{
            let mut a = old.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let mut b = new.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    macro_rules! differ_split {
        ($name:literal, $field:tt, $e:ty) => {{
            let mut a = old.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let mut b = split.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    macro_rules! differ_lap {
        ($name:literal, $field:tt, $e:ty) => {{
            let mut a = old.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let mut b = lap.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    macro_rules! differ_attn {
        ($name:literal, $of:tt, $nf:tt, $e:ty) => {{
            let mut a = old_a.$of.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let mut b = new_a.$nf.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    macro_rules! differ_attn_lap {
        ($name:literal, $of:tt, $nf:tt, $e:ty) => {{
            let mut a = old_a.$of.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let mut b = lap_a.$nf.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {kept}", $name), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    for _ in 0..2 {
        moe!(p::moe_front_rows2, &offsets, &input, old).await.map_err(other)?;
        moe!(moe_front_rows16, &offsets16, &input16, part).await.map_err(other)?;
        moe!(moe_front_rows16_split, &offsets16, &input16, part_split).await.map_err(other)?;
        moe!(moe_front_rows16_lap, &offsets16, &input16, part_lap)
            .await
            .map_err(other)?;
        differ!("moe x", 0, m![Chunk128, Hidden]);
        differ!("moe gates", 1, m![Chunk128, Gates]);
        differ!("moe logits", 2, m![Chunk128, Experts]);
        differ!("moe shared", 3, m![Chunk128, Hidden]);
        differ!("moe sgl", 4, m![Chunk128, G16]);
        differ_split!("moe x split", 0, m![Chunk128, Hidden]);
        differ_split!("moe gates split", 1, m![Chunk128, Gates]);
        differ_split!("moe logits split", 2, m![Chunk128, Experts]);
        differ_split!("moe shared split", 3, m![Chunk128, Hidden]);
        differ_split!("moe sgl split", 4, m![Chunk128, G16]);
        differ_lap!("moe x lap", 0, m![Chunk128, Hidden]);
        differ_lap!("moe gates lap", 1, m![Chunk128, Gates]);
        differ_lap!("moe logits lap", 2, m![Chunk128, Experts]);
        differ_lap!("moe shared lap", 3, m![Chunk128, Hidden]);
        differ_lap!("moe sgl lap", 4, m![Chunk128, G16]);
        gdn!(p::gdn_front_rows_x, &offsets, &input, old).await.map_err(other)?;
        gdn!(gdn_front_rows16_x, &offsets16, &input16, part).await.map_err(other)?;
        gdn!(gdn_front_rows16_x_split, &offsets16, &input16, part_split)
            .await
            .map_err(other)?;
        gdn!(gdn_front_rows16_lap, &offsets16, &input16, part_lap)
            .await
            .map_err(other)?;
        differ!("gdn x", 0, m![Chunk128, Hidden]);
        differ!("gdn gates", 1, m![Chunk128, Gates]);
        differ!("gdn ab", 2, m![Chunk128, Experts]);
        differ!("gdn z", 5, m![Chunk128, Half]);
        differ_split!("gdn x split", 0, m![Chunk128, Hidden]);
        differ_split!("gdn gates split", 1, m![Chunk128, Gates]);
        differ_split!("gdn ab split", 2, m![Chunk128, Experts]);
        differ_split!("gdn z split", 5, m![Chunk128, Half]);
        differ_lap!("gdn x lap", 0, m![Chunk128, Hidden]);
        differ_lap!("gdn gates lap", 1, m![Chunk128, Gates]);
        differ_lap!("gdn ab lap", 2, m![Chunk128, Experts]);
        differ_lap!("gdn z lap", 5, m![Chunk128, Half]);
        attn_old!(&offsets, &input).await.map_err(other)?;
        attn_new!(&offsets16, &input16, part_attn).await.map_err(other)?;
        launch(wide16, (&mut *device, &wc, &ws, &xhead, &mut q16))
            .await
            .map_err(other)?;
        differ_attn!("attn gates", 0, 1, m![Chunk128, Gates]);
        differ_attn!("attn k", 2, 2, m![Chunk128, Narrow]);
        differ_attn!("attn v", 3, 3, m![Chunk128, Narrow]);
        differ_attn!("attn index", 4, 4, m![Chunk128, IndexPadded]);
        attn_lap!(&offsets16, &input16, part_attn_lap)
            .await
            .map_err(other)?;
        differ_attn_lap!("attn gates lap", 0, 1, m![Chunk128, Gates]);
        differ_attn_lap!("attn k lap", 2, 2, m![Chunk128, Narrow]);
        differ_attn_lap!("attn v lap", 3, 3, m![Chunk128, Narrow]);
        differ_attn_lap!("attn index lap", 4, 4, m![Chunk128, IndexPadded]);
        // The lap kernel's mixed rows, against the x that `attn_front_rows16_x` wrote.
        {
            let mut a = new_a.0
                .to_host::<m![Chunk128, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let mut b = lap_a.0
                .to_host::<m![Chunk128, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let kept = a.len() / 8;
            a.truncate(kept);
            b.truncate(kept);
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("attn x lap differ of {kept}"), count as f64));
            report.push(("attn x lap non-finite".into(), bad as f64));
            report.push(("attn x lap largest".into(), f64::from(largest)));
        }
        // `wide16` quantizes the rows to FP8 before the contraction, where the old front keeps them
        // BF16: the bits differ wherever the quantization moves a value.
        {
            let mut a = old_a.1
                .to_host::<m![Chunk128, Wide]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let mut b = q16
                .to_host::<m![HU, HR, Wide]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            a.truncate(b.len());
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((
                format!("attn q wide16 differ of {}", b.len()),
                count as f64,
            ));
            report.push(("attn q wide16 non-finite".into(), bad as f64));
            report.push(("attn q wide16 largest".into(), f64::from(largest)));
        }
    }
    macro_rules! time {
        ($name:literal, $run:expr) => {{
            let t = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending($run.submit()));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    time!("moe 128 us", moe!(p::moe_front_rows2, &offsets, &input, old));
    time!("moe 16 us", moe!(moe_front_rows16, &offsets16, &input16, part));
    time!("moe 16 split us", moe!(moe_front_rows16_split, &offsets16, &input16, part_split));
    time!("moe 16 lap us", moe!(moe_front_rows16_lap, &offsets16, &input16, part_lap));
    time!("gdn 128 us", gdn!(p::gdn_front_rows_x, &offsets, &input, old));
    time!("gdn 16 us", gdn!(gdn_front_rows16_x, &offsets16, &input16, part));
    time!("gdn 16 split us", gdn!(gdn_front_rows16_x_split, &offsets16, &input16, part_split));
    time!("gdn 16 lap us", gdn!(gdn_front_rows16_lap, &offsets16, &input16, part_lap));
    time!("attn 128 us", attn_old!(&offsets, &input));
    time!("attn 16 us", attn_new!(&offsets16, &input16, part_attn));
    time!("attn 16 lap us", attn_lap!(&offsets16, &input16, part_attn_lap));
    time!("wide16 us", launch(wide16, (&mut *device, &wc, &ws, &xhead, &mut q16)));
    Ok(report)
}
