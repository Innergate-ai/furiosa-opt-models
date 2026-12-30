//! Qwen4 prefill over a chunk of 128 rows (innergate, 2026-12-13): each weight loads once for all
//! the chunk's rows. The ops are the decode chain's (`qwen4_hc`'s fom chain, `qwen4_tail`), over a
//! rows axis; fom's row projection (`Linear` over `[Rows, In]`) does the products.
//!
//! - Hyper-connection read (`hc_rows`): unit RMS norm per stream, `u + u w` (the offset `w` held
//!   once per row), `mean_streams(sigmoid(up(silu(down n))) n)` and the inject gates
//!   `sigmoid(inject n)`; the elementwise steps hold one line (a row's stream) a slice, so every
//!   DMA moves whole 4 KB lines (fom's row-wise norm moved 32-byte pieces: 740k of 1.35M cycles).

use super::qwen4_arena::tensor;
use super::qwen4_dense8::{Dense8, Dense8Scales, ScalesLayout};
use super::qwen4_front_dm::{front_low_dm, front_mixed_dm};
use super::qwen4_gdn::{GdnSequence, GdnWeights, OutputChunkT, Vc, Vr};
use super::qwen4_hc::{Gates, Norm, Rank, Streams};
use super::qwen4_kvcommit::KvPool;
use super::qwen4_project::{
    Dense, EXPERT_STRIDE, Experts, Half, Hidden, IndexPadded, Narrow, Row, Wide,
};
use super::qwen4_route::Picks;
use super::qwen4_rows8::{Row8, expert8_body};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::index::gather::Gather;
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::pointwise::activation::{Sigmoid, Silu};
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

/// One prefill batch's chunk limit: a batch holds up to this many 128-row chunks.
pub const BATCH_CHUNKS: usize = 32;

/// The rows of a prefill chunk, and its rows' streams as rows of one norm.
axes![
    Chunk = 128,
    Lines = 512,
    Part = 4,
    Line128 = 128,
    G64 = 64,
    H32 = 32,
    Dim = 128
];

pub(crate) type Chip = m![1];
/// A chunk's rows of width `W`.
pub type Rows<W> = HbmTensor<bf16, Chip, m![Chunk, W]>;
/// A chunk's residual streams, `[Chunk, Streams]` as 512 lines.
pub type StreamRows = HbmTensor<bf16, Chip, m![Lines, Hidden]>;

/// A wide qkv/q projection, either BF16 or block-FP8 with prefill scales.
#[derive(Clone, Copy)]
pub enum WideWeight<'a> {
    Bf16(&'a Dense<Hidden, Wide>),
    Fp8(&'a Dense8<Hidden, Wide>, &'a Dense8Scales<Hidden, Wide>),
}

/// `x . W^T` of every row, by fom's row projection.
fn project<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    x: &Rows<I>,
) -> Rows<O> {
    Linear::<I, O, Chip, &Dense<I, O>>::new(Weight::new(weight)).forward(device, x)
}

/// Whole rows in DM, one active slice per row and no vector reads of the padding.
pub(crate) type RowDm<W> = DmTensor<bf16, Chip, m![2], m![Chunk, 1 # 2], m![W]>;

#[derive(Clone, Debug)]
pub struct FrontChunk<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub struct FrontSliceOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct FrontKeptOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub struct FrontPassOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
pub(crate) struct FrontPair<A, B>(core::marker::PhantomData<(A, B)>);

/// fom's derived row tile at 64 rows a cluster. Every front projection takes one pass and one
/// 128-row block, so only its source and destination mappings change here.
///
/// Two projections spread their inputs over twice the slices they need, for half the copies of the rows.
pub(crate) const fn front_tile(input: usize, output: usize) -> (usize, usize, usize) {
    match (input, output) {
        (4096, 2048) => front_tile_from(32, input, output),
        (8192, 256) => front_tile_from(64, input, output),
        _ => front_tile_from(8, input, output),
    }
}

/// The tile with the fewest input parts: what a decode step's 16-row fronts, which split the outputs over the
/// clusters too, are built on.
pub(crate) const fn front_tile16(input: usize, output: usize) -> (usize, usize, usize) {
    front_tile_from(8, input, output)
}

const fn front_tile_from(least: usize, input: usize, output: usize) -> (usize, usize, usize) {
    let mut passes = 1;
    while passes <= output {
        let mut parts = least;
        while parts <= 256 {
            let chunk = input / parts;
            let groups = parts / 8;
            if input.is_multiple_of(parts)
                && chunk.is_multiple_of(4)
                && 64 * chunk <= 16_384
                && output.is_multiple_of(256 / parts * passes)
            {
                let outputs = output / (256 / parts * passes);
                if outputs.is_multiple_of(8 * groups) && outputs * chunk * 2 <= 131_072 {
                    return (parts, outputs / groups, passes);
                }
            }
            parts *= 2;
        }
        passes += 1;
    }
    panic!("no front row tile fits this projection")
}

impl<I: AxisName, O: AxisName> AxisName for FrontChunk<I, O> {
    const NAME: Ident = Ident::new("FrontRowChunk");
    const SIZE: usize = I::SIZE / front_tile(I::SIZE, O::SIZE).0;
}
impl<I: AxisName, O: AxisName> AxisName for FrontSliceOutputs<I, O> {
    const NAME: Ident = Ident::new("FrontRowSliceOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE).0 / 8 * front_tile(I::SIZE, O::SIZE).1;
}
impl<I: AxisName, O: AxisName> AxisName for FrontKeptOutputs<I, O> {
    const NAME: Ident = Ident::new("FrontRowKeptOutputs");
    const SIZE: usize = front_tile(I::SIZE, O::SIZE).1;
}
impl<A: AxisName, B: AxisName> AxisName for FrontPair<A, B> {
    const NAME: Ident = Ident::new("FrontPair");
    const SIZE: usize = {
        assert!(A::SIZE == B::SIZE);
        2 * A::SIZE
    };
}

impl<I: AxisName, O: AxisName> AxisName for FrontPassOutputs<I, O> {
    const NAME: Ident = Ident::new("FrontRowPassOutputs");
    const SIZE: usize = 256 / front_tile(I::SIZE, O::SIZE).0
        * FrontSliceOutputs::<I, O>::SIZE
        * front_tile(I::SIZE, O::SIZE).2;
}

pub(crate) type FK<I, O> = Symbol<FrontChunk<I, O>>;
pub(crate) type FN<I, O> = Symbol<FrontSliceOutputs<I, O>>;
pub(crate) type FR<I, O> = Symbol<FrontKeptOutputs<I, O>>;
pub(crate) type FP<I, O> = Symbol<FrontPassOutputs<I, O>>;
pub(crate) type FCl = m![Chunk / 64];
pub(crate) type FS<I, O> = m![O % ({ FP<I, O> }) / ({ FN<I, O> }), I / ({ FK<I, O> })];
pub(crate) type FKS<I, O> = m![
    O % ({ FP<I, O> }) / ({ FN<I, O> }),
    O % ({ FN<I, O> }) / ({ FR<I, O> }),
    Chunk % 64 / 8
];
pub(crate) type FWeight<I, O> =
    DmTensor<bf16, Chip, FCl, FS<I, O>, m![O % ({ FN<I, O> }), I % ({ FK<I, O> })]>;
pub(crate) type FWeight8<I, O> =
    DmTensor<f8e4m3, Chip, FCl, FS<I, O>, m![O % ({ FN<I, O> }), I % ({ FK<I, O> })]>;

/// `load_up_turned`'s temporary slices: `FS<Rank, Wide>`'s outputs' slice part (32 output groups)
/// times the outputs' sub-division `Wide % 256 / 32` (8) that the switch swaps with `Rank / 32`.
/// Both factors come from the outputs, so a slice's 32 rows are whole 512-byte HBM runs.
type UpTurnedSl = m![
    Wide % ({ FP<Rank, Wide> }) / ({ FN<Rank, Wide> }),
    Wide % 256 / 32
];
/// `load_up_turned`'s temporary elements: 32 outputs x the whole Rank, i.e. whole rows.
type UpTurnedEl = m![Wide % 32, Rank];

/// [`up`] as the contraction's [`FWeight<Rank, Wide>`] without the direct load's 64-byte DMA pieces
/// (28.2k cycles for the 8 MB, both clusters): whole rows land in a temporary in 512-byte runs, then
/// one InterTranspose pass (about 4k cycles, no arithmetic, no cast) turns the outputs'
/// sub-division `Wide % 256 / 32` into the slices' `Rank / 32`. The bits are the direct load's.
pub(crate) fn load_up_turned(device: &mut Device, up: &Dense<Rank, Wide>) -> FWeight<Rank, Wide> {
    let rows: DmTensor<bf16, Chip, FCl, UpTurnedSl, UpTurnedEl> = up.to_dm(&mut device.tdma);
    let out: FWeight<Rank, Wide> = device
        .main
        .begin(rows.view())
        .fetch::<m![Wide % 32, Rank / 32, Rank % 32 / 16], m![Rank % 16]>()
        .switch::<FS<Rank, Wide>, m![Wide % 32, Rank % 32 / 16, Wide % 256 / 32]>(
            SwitchConfig::InterTranspose { slice1: 8, slice0: 1, time0: 2 },
        )
        .collect::<m![Wide % 32, Rank % 32 / 16, Wide % 256 / 32], m![Rank % 16]>()
        .commit_trim::<m![Rank % 16]>()
        .commit();
    out
}

/// A slice's 128-input-block scales of its outputs, one half (128 outputs) at a time: blocks in time.
pub(crate) type FScales<I, O> = DmTensor<
    f32,
    Chip,
    FCl,
    FS<I, O>,
    m![O % ({ FN<I, O> }) / 128, O % 128, I % ({ FK<I, O> }) / 128],
>;
/// [`FWeight8`] and [`FWeight`] with the outputs split into halves of 128 and the inputs into blocks.
pub(crate) type FBlocked<I, O> = m![
    O % ({ FN<I, O> }) / 128,
    O % 128,
    I % ({ FK<I, O> }) / 128,
    I % 128
];
pub(crate) type FIn<I, O, H> = DmTensor<
    bf16,
    Chip,
    FCl,
    FS<I, O>,
    m![I % ({ FK<I, O> }) / ({ Symbol<H> }), Chunk % 64, I % ({ Symbol<H> })],
>;
pub(crate) type FInRows<I, O> = DmTensor<bf16, Chip, FCl, FS<I, O>, m![Chunk % 64, I % ({ FK<I, O> })]>;
pub(crate) type FRegister<I, O> = TrfTensor<
    bf16,
    Chip,
    FCl,
    FS<I, O>,
    m![Chunk % 8],
    m![I % ({ FK<I, O> }) / 4, Chunk % 64 / 32, Chunk % 32 / 8, I % 4],
>;
pub(crate) type FResult<I, O> = DmTensor<bf16, Chip, FCl, FKS<I, O>, m![Chunk % 8, O % ({ FR<I, O> })]>;
pub(crate) type FFolded<I, O> = m![
    O % ({ FN<I, O> }) / ({ FR<I, O> }),
    O % ({ FR<I, O> }) / 8,
    Chunk % 64 / 8,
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
pub(crate) fn contract_landed_kept<I: AxisName, O: AxisName, LE: M, E: M>(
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
        .fetch::<
            m![Chunk % 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 32],
            m![Chunk % 32 / 8, I % 4],
        >()
        .collect::<
            m![Chunk % 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 32],
            m![Chunk % 32 / 8, I % 4],
        >()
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
            m![O % ({ FN<I, O> }) / 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ FN<I, O> }) / 8, Chunk % 64 / 8]>()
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

/// [`contract_landed_kept`] with the rounded result left in DM.
pub(crate) fn contract_landed_dm<I: AxisName, O: AxisName, LE: M>(
    device: &mut Device,
    slab: &FWeight<I, O>,
    landed: &DmTensor<bf16, Chip, FCl, FS<I, O>, LE>,
) -> FResult<I, O> {
    const { assert!(front_tile(I::SIZE, O::SIZE).2 == 1) };
    let register: FRegister<I, O> = device
        .sub
        .begin(landed.view())
        .fetch::<
            m![Chunk % 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 32],
            m![Chunk % 32 / 8, I % 4],
        >()
        .collect::<
            m![Chunk % 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 32],
            m![Chunk % 32 / 8, I % 4],
        >()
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
            m![O % ({ FN<I, O> }) / 8, I % ({ FK<I, O> }) / 4, Chunk % 64 / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ FN<I, O> }) / 8, Chunk % 64 / 8]>()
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
    kept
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

/// One half (128 outputs) of a slice's FP8 weight to BF16: `bf16(code x block scale)`.
fn dequant_half<I: AxisName, O: AxisName>(
    device: &mut Device,
    codes: &DmTensor<f8e4m3, Chip, FCl, FS<I, O>, FBlocked<I, O>>,
    scales: &FScales<I, O>,
    slab: &mut DmTensor<bf16, Chip, FCl, FS<I, O>, FBlocked<I, O>>,
    half: usize,
) {
    type H<I, O> = m![O % ({ FN<I, O> }) / 128];
    let scale: VrfTensor<
        f32,
        Chip,
        FCl,
        FS<I, O>,
        m![O % 128, I % ({ FK<I, O> }) / 128, 1 # 8],
    > = device
        .sub
        .begin(scales.view().tile::<H<I, O>, 1, m![
            O % ({ FN<I, O> }) / 128 = 1 # 2,
            O % 128,
            I % ({ FK<I, O> }) / 128
        ]>(half))
        .fetch::<m![O % 128, I % ({ FK<I, O> }) / 128], m![1 # 8]>()
        .collect::<m![O % 128, I % ({ FK<I, O> }) / 128], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(codes.view().tile::<H<I, O>, 1, m![
            O % ({ FN<I, O> }) / 128 = 1 # 2,
            O % 128,
            I % ({ FK<I, O> }) / 128,
            I % 128
        ]>(half))
        .fetch::<m![O % 128, I % ({ FK<I, O> }) / 128, I % 128 / 8], m![I % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![O % 128, I % ({ FK<I, O> }) / 128, I % 128 / 8], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![O % 128, I % ({ FK<I, O> }) / 128, I % 128 / 4], m![I % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_widen_concat::<m![O % 128, I % ({ FK<I, O> }) / 128, I % 128 / 8], m![I % 8]>()
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit_view(slab.view_mut().tile::<H<I, O>, 1, m![
            O % ({ FN<I, O> }) / 128 = 1 #{!} 2,
            O % 128,
            I % ({ FK<I, O> }) / 128,
            I % 128
        ]>(half));
}

/// Lands a chunk's rows (row-major) for a projection.
pub(crate) fn land_rows<I: AxisName, O: AxisName>(device: &mut Device, input: &Rows<I>) -> FInRows<I, O> {
    let mut landed: FInRows<I, O> = DmTensor::new();
    // SAFETY: the front has exactly one 128-row block.
    let blocked: HbmTensorView<'_, bf16, Chip, m![1, Chunk, I]> = unsafe { input.view().reshape() };
    blocked
        .tile::<m![1], 1, m![1 = 1 # 1, Chunk, I]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    landed
}

/// A block-FP8 weight as the BF16 slab the contraction streams.
pub(crate) fn dense8_slab<I: AxisName, O: AxisName>(
    device: &mut Device,
    codes: &Dense8<I, O>,
    scales: &Dense8Scales<I, O>,
) -> FWeight<I, O> {
    let codes8: FWeight8<I, O> = codes.to_dm(&mut device.tdma);
    // SAFETY: the same elements in the same order, the axes split into halves and 128-input blocks.
    let codes8: DmTensor<f8e4m3, Chip, FCl, FS<I, O>, FBlocked<I, O>> = unsafe { codes8.reshape() };
    let scales: FScales<I, O> = scales.to_dm(&mut device.tdma);
    let mut slab: DmTensor<bf16, Chip, FCl, FS<I, O>, FBlocked<I, O>> = DmTensor::new();
    dequant_half(device, &codes8, &scales, &mut slab, 0);
    dequant_half(device, &codes8, &scales, &mut slab, 1);
    // SAFETY: as above, back to the contraction's layout.
    unsafe { slab.reshape() }
}

/// [`project_landed_into`] for a block-FP8 weight (`qwen4_dense8`): the codes and block scales are
/// loaded, widened to BF16 on the device as `bf16(code x scale)`, and contracted unchanged.
fn project_landed8_into<I: AxisName, O: AxisName, LE: M, E: M>(
    device: &mut Device,
    codes: &Dense8<I, O>,
    scales: &Dense8Scales<I, O>,
    landed: &DmTensor<bf16, Chip, FCl, FS<I, O>, LE>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    const {
        assert!(front_tile(I::SIZE, O::SIZE).2 == 1);
        assert!(FrontChunk::<I, O>::SIZE % 128 == 0);
        assert!(FrontSliceOutputs::<I, O>::SIZE == 256);
    };
    let codes8: FWeight8<I, O> = codes.to_dm(&mut device.tdma);
    // SAFETY: the same elements in the same order, the axes split into halves and 128-input blocks.
    let codes8: DmTensor<f8e4m3, Chip, FCl, FS<I, O>, FBlocked<I, O>> = unsafe { codes8.reshape() };
    let scales: FScales<I, O> = scales.to_dm(&mut device.tdma);
    let mut slab: DmTensor<bf16, Chip, FCl, FS<I, O>, FBlocked<I, O>> = DmTensor::new();
    dequant_half(device, &codes8, &scales, &mut slab, 0);
    dequant_half(device, &codes8, &scales, &mut slab, 1);
    // SAFETY: as above, back to the contraction's layout.
    let slab: FWeight<I, O> = unsafe { slab.reshape() };
    contract_landed_into(device, &slab, landed, output);
}

pub(crate) fn land_panel<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Panel<I, H>,
) -> FIn<I, O, H> {
    let mut landed: FIn<I, O, H> = DmTensor::new();
    // SAFETY: the front has exactly one panel and one 128-row block.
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

fn project_panel8_into<I: AxisName, O: AxisName, H: AxisName, E: M>(
    device: &mut Device,
    codes: &Dense8<I, O>,
    scales: &Dense8Scales<I, O>,
    input: &Panel<I, H>,
    output: &mut HbmTensor<bf16, Chip, E>,
) {
    let landed = land_panel(device, input);
    project_landed8_into(device, codes, scales, &landed, output);
}

fn project_pair<I: AxisName, A: AxisName, B: AxisName, H: AxisName>(
    device: &mut Device,
    weights: (&Dense<I, A>, &Dense<I, B>),
    input: &Panel<I, H>,
) -> Panel<FrontPair<A, B>, FrontKeptOutputs<I, FrontPair<A, B>>> {
    type J<A, B> = FrontPair<A, B>;
    let mut landed: FIn<I, J<A, B>, H> = DmTensor::new();
    // SAFETY: as in `project_panel_into`.
    let blocked: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![I / ({ Symbol<H> }), 1, Chunk, I % ({ Symbol<H> })],
    > = unsafe { input.view().reshape() };
    blocked
        .tile::<m![1], 1, m![I / ({ Symbol<H> }), 1 = 1 # 1, Chunk, I % ({ Symbol<H> })]>(0)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    let mut joint: Dense<I, J<A, B>> = HbmTensor::new();
    {
        // SAFETY: the equal-width output halves are contiguous row ranges of the joint matrix.
        let halves: HbmTensorViewMut<'_, bf16, Chip, m![2, A, I]> =
            unsafe { joint.view_mut().reshape() };
        weights.0.view().to_hbm_view(
            &mut device.tdma,
            halves.tile::<m![2], 1, m![2 = 1 #{!} 2, A, I]>(0),
        );
    }
    {
        // SAFETY: as above, with the second matrix's nominal output axis.
        let halves: HbmTensorViewMut<'_, bf16, Chip, m![2, B, I]> =
            unsafe { joint.view_mut().reshape() };
        weights.1.view().to_hbm_view(
            &mut device.tdma,
            halves.tile::<m![2], 1, m![2 = 1 #{!} 2, B, I]>(1),
        );
    }
    let slab: FWeight<I, J<A, B>> = joint.to_dm(&mut device.tdma);
    let mut output = HbmTensor::new();
    contract_landed_into(device, &slab, &landed, &mut output);
    output
}

/// The router's joint outputs: the experts' logits, then the shared gate's.
pub(crate) type Routes = FrontPair<Experts, G16>;

/// Whether the prefill fronts copy rows between slices by the switch, not the DMA (`QWEN4_ROWS_SWITCH=0`: the DMA).
fn rows_by_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_ROWS_SWITCH").map_or(true, |v| v != "0"))
}

/// A chunk's rows landed for a projection to `O`: the DMA writes each value once, two rows' 256 inputs a
/// slice, and the switch copies them to the 32 slices that share the inputs. Every `O` tiles its slices alike.
pub(crate) fn land_hidden<O: AxisName>(device: &mut Device, rows: &Rows<Hidden>) -> FInRows<Hidden, O> {
    const { assert!(front_tile(Hidden::SIZE, O::SIZE).0 == 8) };
    let once: DmTensor<bf16, Chip, FCl, m![Chunk % 64 / 2, Hidden / 256], m![Chunk % 2, Hidden % 256]> =
        rows.to_dm(&mut device.tdma);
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

/// The mixer's low-rank rows landed for `up`, as [`land_hidden`]: 32 of the 256 inputs a slice.
fn land_low<H: AxisName>(device: &mut Device, low: &Panel<Rank, H>) -> FInRows<Rank, Wide> {
    let once: DmTensor<bf16, Chip, FCl, m![Chunk % 64 / 2, Rank / 32], m![Chunk % 2, Rank % 32]> =
        low.to_dm(&mut device.tdma);
    device
        .main
        .begin(once.view())
        .fetch::<m![Chunk % 2, Rank % 32 / 16], m![Rank % 16]>()
        .switch::<FS<Rank, Wide>, m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2]>(
            SwitchConfig::Broadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![Chunk % 2, Rank % 32 / 16, Chunk % 64 / 2], m![Rank % 16]>()
        .commit_trim::<m![Rank % 16]>()
        .commit()
}

/// `up(low)` over [`land_low`].
fn project_up<H: AxisName>(device: &mut Device, up: &Dense<Rank, Wide>, low: &Panel<Rank, H>) -> Rows<Wide> {
    let landed = land_low(device, low);
    let mut output = HbmTensor::new();
    project_landed_into(device, up, &landed, &mut output);
    output
}

pub(crate) type KeyValue = FrontPair<Narrow, Narrow>;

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

/// [`project_narrow_pair`]'s joint slab on its own: the two `Narrow` weights loaded straight into
/// their halves once, for the four chunks' contractions.
pub(crate) fn narrow_pair_slab(
    device: &mut Device,
    weights: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>),
) -> FWeight<Hidden, KeyValue> {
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
    slab
}

/// [`project_pair`] of the router's two weights over [`land_hidden`], each weight loaded straight
/// into its half of the slab.
fn project_routes(
    device: &mut Device,
    weights: (&Dense<Hidden, Experts>, &Dense<Hidden, G16>),
    input: &Rows<Hidden>,
) -> Panel<Routes, FrontKeptOutputs<Hidden, Routes>> {
    let landed = land_hidden(device, input);
    let mut slab: FWeight<Hidden, Routes> = DmTensor::new();
    {
        // SAFETY: a weight's 256 outputs are one half of the joint outputs, in order.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { weights.0.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(0));
    }
    {
        // SAFETY: as above.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { weights.1.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(1));
    }
    let mut output = HbmTensor::new();
    contract_landed_into(device, &slab, &landed, &mut output);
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
    // SAFETY: the front has exactly one 128-row block.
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

fn rows_panel<W: AxisName, H: AxisName>(device: &mut Device, rows: &Rows<W>) -> Panel<W, H> {
    let rows: RowDm<W> = rows.to_dm(&mut device.tdma);
    rows.to_hbm(&mut device.tdma)
}

pub(crate) fn store_panel_rows<W: AxisName, H: AxisName>(
    device: &mut Device,
    panel: &Panel<W, H>,
    output: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, W]>,
) {
    let panel: RowDm<W> = panel.to_dm(&mut device.tdma);
    panel.view().to_hbm_view(&mut device.tdma, output);
}

/// Line layout: a slice holds one stream of one row (2048 values, 4 KB contiguous), so a
/// line's norm reduces in its slice and every DMA moves whole lines.
pub(crate) type LCl = m![Lines / 256];
pub(crate) type LSl = m![Lines % 256];
pub(crate) type Line<D = bf16> = DmTensor<D, Chip, LCl, LSl, m![Hidden]>;

pub(crate) fn lines_of(device: &mut Device, rows: &Rows<Wide>) -> Line {
    // SAFETY: [128, 8192] is 512 lines of 2048 in order.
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
    // SAFETY: 512 lines of 2048 are 128 rows of 8192 in order.
    unsafe { out.reshape::<Chip, m![Chunk, Wide]>() }
}

pub(crate) fn hc_norm_rows_dm(device: &mut Device, offsets: &Rows<Wide>, input: &StreamRows) -> Line {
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
    type RCl = m![Chunk / 64];
    type RSl = m![Chunk % 64 # 256];
    let product: StreamRows = product.to_hbm(&mut device.tdma);
    // SAFETY: 512 lines are 128 rows of 4 streams in order.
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

/// The mixed rows `mean_streams(sigmoid(up(silu(down n))) n)` of the normalized rows `normed`.
pub fn hc_mix_rows(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    mean: &Dense<Wide, Hidden>,
    normed: &Rows<Wide>,
) -> Rows<Hidden> {
    let low = project(device, down, normed);
    let low = Silu.forward(device, &low);
    let weights = project(device, up, &low);
    let _ = mean;
    mix_tail_rows(device, &weights, normed)
}

/// `sigmoid(inject n)`, the first 4 of each row's 256 defined.
pub fn hc_gates_rows(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Rows<Wide>,
) -> Rows<Gates> {
    let gates = project(device, inject, normed);
    Sigmoid.forward(device, &gates)
}

/// Check kernel: the norm, the mix and the gates of a chunk's streams.
#[device(chip = 1)]
pub fn hc_rows(
    device: &mut Device,
    norm: &Norm,
    offsets: &Rows<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    mean: &Dense<Wide, Hidden>,
    inject: &Dense<Wide, Gates>,
    input: &StreamRows,
    x: &mut Rows<Hidden>,
    gates: &mut Rows<Gates>,
) {
    let _ = norm;
    let normed = hc_norm_rows(device, offsets, input);
    let mixed = hc_mix_rows(device, down, up, mean, &normed);
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
    let g = hc_gates_rows(device, inject, &normed);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
}

/// The MoE half's chunk-wide front (innergate, 2026-12-13): the hyper-connection read, the router
/// logits and the shared expert `down(bf16(bf16(silu(gate x)) up x))` of every row.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows(
    device: &mut Device,
    offsets: &Rows<Wide>,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    inject: &Dense<Wide, Gates>,
    router: &Dense<Hidden, Experts>,
    shared_gate: &Dense<Hidden, Narrow>,
    shared_up: &Dense<Hidden, Narrow>,
    shared_down: &Dense<Narrow, Hidden>,
    input: &StreamRows,
    x: &mut Rows<Hidden>,
    gates: &mut Rows<Gates>,
    logits: &mut Rows<Experts>,
    shared: &mut Rows<Hidden>,
) {
    let normed = hc_norm_rows(device, offsets, input);
    let mixed = hc_mix_rows_tail(device, down, up, &normed);
    let g = hc_gates_rows(device, inject, &normed);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    let l = project(device, router, &mixed);
    l.view().to_hbm_view(&mut device.tdma, logits.view_mut());
    let a = project(device, shared_gate, &mixed);
    let b = project(device, shared_up, &mixed);
    let a = Silu.forward(device, &a);
    let h = Multiply.forward(device, (&a, &b));
    let y = project(device, shared_down, &h);
    y.view().to_hbm_view(&mut device.tdma, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

fn hc_mix_rows_tail(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    normed: &Rows<Wide>,
) -> Rows<Hidden> {
    let low = project(device, down, normed);
    let low = Silu.forward(device, &low);
    let weights = project(device, up, &low);
    mix_tail_rows(device, &weights, normed)
}

/// Expert work items a launch: eight rows of one expert each.
axes![Items = 16];
/// Each item's expert, in the first word of an eight-byte pair.
pub type ItemExperts = HbmTensor<i32, Chip, m![Items, 1 # 2]>;
pub type ItemRows = HbmTensor<bf16, Chip, m![Items, Row8, Hidden]>;
pub type ItemWeights = HbmTensor<f32, Chip, m![Items, Row8, 1 # 8]>;

/// `bf16(w bf16(expert(x)))` of 16 items by `qwen4_rows8::expert8_body`.
#[device(chip = 1)]
pub fn experts_rows(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    xs: &ItemRows,
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    for i in 0..16 {
        let e: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(i)
            .to_spm(&mut device.tdma);
        let mut x: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
        xs.view()
            .tile::<m![Items], 1, m![Items = 1 # 16, Row8, Hidden]>(i)
            .to_hbm_view(&mut device.tdma, x.view_mut());
        let mut w: HbmTensor<f32, Chip, m![Row8, 1 # 8]> = HbmTensor::new();
        ws.view()
            .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
            .to_hbm_view(&mut device.tdma, w.view_mut());
        let terms = expert8_body(device, bank, e as usize * EXPERT_STRIDE, &x, &w);
        let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
        {
            // SAFETY: the runs are the hidden rows in order.
            let v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
            > = unsafe { y.view_mut().reshape() };
            terms.view().to_hbm_view(&mut device.tdma, v);
        }
        y.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
        );
    }
}

/// The chunk's weights of one MoE half.
pub struct MoeParts<'a> {
    pub offset: &'a Row<Wide>,
    pub down: &'a Dense<Wide, Rank>,
    pub up: &'a Dense<Rank, Wide>,
    pub inject: &'a Dense<Wide, Gates>,
    pub router: &'a Dense<Hidden, Experts>,
    /// The shared expert's gate row, on the host.
    pub gate_row: &'a [f32],
    pub shared: (
        &'a Dense<Hidden, Narrow>,
        &'a Dense<Hidden, Narrow>,
        &'a Dense<Narrow, Hidden>,
    ),
    pub bank: &'a HbmBuffer,
}

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

pub async fn upload<A: M>(
    device: &mut Device,
    values: Vec<bf16>,
) -> io::Result<HbmTensor<bf16, Chip, A>> {
    let mut t: HbmTensor<bf16, Chip, A> = HbmTensor::alloc(device).map_err(other)?;
    (HostTensor::<bf16, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .output(&mut t)
        .await
        .map_err(other)?;
    Ok(t)
}

async fn write_into<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
    output: &mut HbmTensor<D, Chip, A>,
) -> io::Result<()> {
    if values.len() != A::SIZE {
        return Err(invalid_len::<A>(values.len()));
    }
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .output(output)
        .await
        .map_err(other)
}

fn invalid_len<A: M>(actual: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("expected {} values, not {actual}", A::SIZE),
    )
}

async fn upload_f32<A: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> io::Result<HbmTensor<f32, Chip, A>> {
    let mut t: HbmTensor<f32, Chip, A> = HbmTensor::alloc(device).map_err(other)?;
    (HostTensor::<f32, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .output(&mut t)
        .await
        .map_err(other)?;
    Ok(t)
}

async fn upload_i32<A: M>(
    device: &mut Device,
    values: Vec<i32>,
) -> io::Result<HbmTensor<i32, Chip, A>> {
    let mut t: HbmTensor<i32, Chip, A> = HbmTensor::alloc(device).map_err(other)?;
    (HostTensor::<i32, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .output(&mut t)
        .await
        .map_err(other)?;
    Ok(t)
}

pub async fn fetch<A: M>(
    device: &mut Device,
    t: HbmTensor<bf16, Chip, A>,
) -> io::Result<Vec<bf16>> {
    Ok(t.to_host::<A>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec())
}

fn round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

/// fom's routing of one row's BF16 logits: the top 8 (ties to the lower expert) and their
/// probabilities renormalized over the 8.
/// [`route_row`] without allocation or a full sort: the 8 largest logits (ties to the lower expert), in the
/// order the sort gives, and the same softmax sums in the same order.
pub fn route_row_top8(logits: &[bf16]) -> ([usize; 8], [f32; 8]) {
    let mut top = [(f32::NEG_INFINITY, usize::MAX); 8];
    let mut filled = 0;
    for (i, v) in logits.iter().enumerate() {
        let x = v.to_f32();
        // Insert if (x, i) ranks above the last kept: larger value, or equal and lower index (never, as i grows).
        if filled < 8 || x > top[7].0 {
            let mut at = filled.min(7);
            while at > 0 && x > top[at - 1].0 {
                at -= 1;
            }
            let end = filled.min(7);
            let mut j = end;
            while j > at {
                top[j] = top[j - 1];
                j -= 1;
            }
            top[at] = (x, i);
            filled = (filled + 1).min(8);
        }
    }
    let max = top[0].0;
    let total: f32 = logits.iter().map(|v| (v.to_f32() - max).exp()).sum();
    let mut picks = [0; 8];
    let mut p = [0f32; 8];
    for k in 0..8 {
        picks[k] = top[k].1;
        p[k] = (top[k].0 - max).exp() / total;
    }
    let s: f32 = p.iter().sum();
    (picks, p.map(|v| v / s))
}

pub fn route_row(logits: &[bf16]) -> ([usize; 8], [f32; 8]) {
    let l: Vec<f32> = logits.iter().map(|v| v.to_f32()).collect();
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
    let max = l[order[0]];
    let total: f32 = l.iter().map(|v| (v - max).exp()).sum();
    let mut picks = [0; 8];
    let mut p = [0f32; 8];
    for k in 0..8 {
        picks[k] = order[k];
        p[k] = (l[order[k]] - max).exp() / total;
    }
    let s: f32 = p.iter().sum();
    (picks, p.map(|v| v / s))
}

/// The MoE half over a chunk of 128 rows (innergate v0, host routing and combine): the streams
/// `h` ([128, 4, 2048] BF16) in, the streams after the half out.
pub async fn moe_half_rows(
    device: &mut Device,
    parts: &MoeParts<'_>,
    h: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let t0 = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let offset: Vec<bf16> = parts
        .offset
        .to_host::<m![Wide]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let offsets: Rows<Wide> = upload::<m![Chunk, Wide]>(device, offset.repeat(128)).await?;
    let input: StreamRows = upload::<m![Lines, Hidden]>(device, h.clone()).await?;
    let mut x: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
    let mut gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
    let mut logits: Rows<Experts> = HbmTensor::alloc(device).map_err(other)?;
    let mut shared: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
    let (sg, su, sd) = parts.shared;
    launch(
        moe_front_rows,
        (
            &mut *device,
            &offsets,
            parts.down,
            parts.up,
            parts.inject,
            parts.router,
            sg,
            su,
            sd,
            &input,
            &mut x,
            &mut gates,
            &mut logits,
            &mut shared,
        ),
    )
    .await
    .map_err(other)?;
    let front = ms(t0);
    let x = fetch(device, x).await?;
    let gates = fetch(device, gates).await?;
    let logits = fetch(device, logits).await?;
    let shared = fetch(device, shared).await?;
    const H: usize = 2048;
    // Routing, and each expert's (row, pick) pairs in row order.
    let mut by_expert: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); 256];
    for r in 0..128 {
        let (picks, w) = route_row(&logits[r * 256..(r + 1) * 256]);
        for k in 0..8 {
            by_expert[picks[k]].push((r, k, w[k]));
        }
    }
    let mut items: Vec<(usize, Vec<(usize, usize, f32)>)> = Vec::new();
    for (e, rows) in by_expert.into_iter().enumerate() {
        for c in rows.chunks(8) {
            items.push((e, c.to_vec()));
        }
    }
    let t1 = std::time::Instant::now();
    let (mut launches, mut kernel) = (0, 0f64);
    // terms[r][k]: row r's pick k, `bf16(w y)`.
    let mut terms: Vec<Vec<bf16>> = vec![Vec::new(); 128 * 8];
    for batch in items.chunks(16) {
        let mut table = vec![0i32; 32];
        let mut xs = vec![bf16::from_f32(0.0); 16 * 8 * H];
        let mut ws = vec![0f32; 16 * 8 * 8];
        for (i, (e, rows)) in batch.iter().enumerate() {
            table[2 * i] = *e as i32;
            for (j, &(r, _, w)) in rows.iter().enumerate() {
                xs[(i * 8 + j) * H..(i * 8 + j + 1) * H].copy_from_slice(&x[r * H..(r + 1) * H]);
                ws[(i * 8 + j) * 8] = w;
            }
        }
        let table: ItemExperts = upload_i32::<m![Items, 1 # 2]>(device, table).await?;
        let xs: ItemRows = upload::<m![Items, Row8, Hidden]>(device, xs).await?;
        let ws: ItemWeights = upload_f32::<m![Items, Row8, 1 # 8]>(device, ws).await?;
        let mut out: ItemRows = HbmTensor::alloc(device).map_err(other)?;
        let tk = std::time::Instant::now();
        launch(
            experts_rows,
            (&mut *device, parts.bank, &table, &xs, &ws, &mut out),
        )
        .await
        .map_err(other)?;
        kernel += ms(tk);
        launches += 1;
        let out = fetch(device, out).await?;
        for (i, (_, rows)) in batch.iter().enumerate() {
            for (j, &(r, k, _)) in rows.iter().enumerate() {
                terms[r * 8 + k] = out[(i * 8 + j) * H..(i * 8 + j + 1) * H].to_vec();
            }
        }
    }
    let experts = ms(t1);
    let t2 = std::time::Instant::now();
    let mut result = h;
    for r in 0..128 {
        let xr = &x[r * H..(r + 1) * H];
        let dot: f32 = xr
            .iter()
            .zip(parts.gate_row)
            .map(|(a, b)| a.to_f32() * b)
            .sum();
        let sg = round(1.0 / (1.0 + (-round(dot)).exp()));
        let mut y = vec![0f32; H];
        for i in 0..H {
            let mut acc = terms[r * 8][i].to_f32();
            for k in 1..8 {
                acc = round(acc + terms[r * 8 + k][i].to_f32());
            }
            let s = round(shared[r * H + i].to_f32() * sg);
            y[i] = round(acc + s);
        }
        for s in 0..4 {
            let g2 = 2.0 * gates[r * 256 + s].to_f32();
            for i in 0..H {
                let at = (r * 4 + s) * H + i;
                result[at] = bf16::from_f32(result[at].to_f32() + round(y[i] * g2));
            }
        }
    }
    eprintln!(
        "qwen4 prefill moe: front {front:.1} ms (incl. uploads), {} items in {launches} launches: \
         {experts:.1} ms ({kernel:.1} in launches), combine {:.1} ms",
        items.len(),
        ms(t2)
    );
    Ok(result)
}

/// Per-token MoE-half inputs and outputs of the decode path, for `QWEN4_PREFILL_CHECK=<layer>`.
#[allow(clippy::type_complexity)]
pub static RECORD: std::sync::Mutex<
    std::collections::BTreeMap<usize, Vec<(Vec<bf16>, Vec<bf16>)>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// How far the chunk's streams after the half are from the decode path's, and its time.
pub fn report(layer: usize, ms: f64, rows: &[(Vec<bf16>, Vec<bf16>)], got: &[bf16], want: &[bf16]) {
    let per = 4 * 2048;
    let (mut differ, mut worst_row, mut worst) = (0usize, 0usize, 0f32);
    let mut rel_sum = 0f64;
    for r in 0..rows.len() {
        let (mut num, mut den) = (0f64, 0f64);
        for i in r * per..(r + 1) * per {
            let (a, b) = (got[i].to_f32(), want[i].to_f32());
            if a.to_bits() != b.to_bits() {
                differ += 1;
            }
            // The update's error: the half's change compared with the decode path's.
            let d = (a - b) as f64;
            let u = (b - rows[r].0[i - r * per].to_f32()) as f64;
            num += d * d;
            den += u * u;
        }
        let rel = (num / den.max(1e-30)).sqrt() as f32;
        rel_sum += rel as f64;
        if rel > worst {
            worst = rel;
            worst_row = r;
        }
    }
    eprintln!(
        "qwen4 prefill check layer {layer}: {ms:.1} ms for 128 rows; {differ} of {} values differ; \
         update error mean {:.4} worst {worst:.4} (row {worst_row})",
        got.len(),
        rel_sum / rows.len() as f64
    );
}

/// Slices of a chunk's streams with a row's 4 streams side by side: a row's branch output loads
/// into its 4 slices by one broadcast.
type SCl = m![Chunk / 64];
type SSl = m![Chunk % 64, Streams];
type SLine = DmTensor<bf16, Chip, SCl, SSl, m![Hidden]>;

/// `h_s = bf16(h_s + bf16(y 2 g_s))` of every row, as `qwen4_hc::inject_core`.
pub fn inject_rows(device: &mut Device, h: &mut StreamRows, y: &Rows<Hidden>, gates: &Rows<Gates>) {
    let hs = load_quarters(device, h);
    let y: CDm = y.to_dm(&mut device.tdma);
    let gates = load_gate_rows(device, gates);
    inject_quarters(device, h, &hs, &y, &gates);
}

/// [`inject_rows`] with a stream a slice, the first version, kept as the checks' reference: its gates are copied
/// within HBM on the way to their slices.
pub fn inject_rows_lines(device: &mut Device, h: &mut StreamRows, y: &Rows<Hidden>, gates: &Rows<Gates>) {
    let hs = load_streams(device, h);
    let ys: SLine = y.to_dm(&mut device.tdma);
    let gd = load_stream_gates(device, gates);
    inject_loaded(device, h, hs, ys, gd);
}

fn load_streams(device: &mut Device, h: &StreamRows) -> SLine {
    {
        // SAFETY: the 512 lines are [Chunk, Streams] in order.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { h.view().reshape() };
        v.to_dm(&mut device.tdma)
    }
}

/// A row's gate of each stream, in the stream's slice.
type SGate = DmTensor<bf16, Chip, SCl, SSl, m![1 # 8]>;

fn load_stream_gates(device: &mut Device, gates: &Rows<Gates>) -> SGate {
    // SAFETY: 256 gates are 64 groups of 4 in order; the first group are the stream gates.
    let gv: HbmTensorView<'_, bf16, Chip, m![Chunk, G64, Streams]> =
        unsafe { gates.view().reshape() };
    // Padded to a packet a line first: a load takes no single value (compilers before g7c347e1a staged it unasked).
    let mut lines: HbmTensor<bf16, Chip, m![Chunk, Streams, 1 # 8]> = HbmTensor::new();
    gv.tile::<m![G64], 1, m![Chunk, G64 = 1 # 64, Streams]>(0).to_hbm_view(&mut device.tdma, lines.view_mut());
    lines.to_dm(&mut device.tdma)
}

fn inject_loaded(device: &mut Device, h: &mut StreamRows, hs: SLine, ys: SLine, gd: SGate) {
    let g2: VrfTensor<f32, Chip, SCl, SSl, m![1 # 8]> = device
        .sub
        .begin(gd.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let t: SLine = device
        .main
        .begin(ys.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g2)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut sum: SLine = DmTensor::new();
    for half in 0..2 {
        let tv = half_vrf(device, &t, half);
        half_op(device, &hs, &tv, FpBinaryOp::AddF, &mut sum, half);
    }
    // SAFETY: as above.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { h.view_mut().reshape() };
    sum.view().to_hbm_view(&mut device.tdma, out);
}

/// Check kernel: `inject_rows`.
#[device(chip = 1)]
pub fn inject_rows_kernel(
    device: &mut Device,
    h: &mut StreamRows,
    y: &Rows<Hidden>,
    gates: &Rows<Gates>,
) {
    inject_rows_lines(device, h, y, gates)
}

/// A gated norm's layout: a slice holds 8 heads (128 values each) of one row.
pub(crate) type NCl = m![Chunk / 64];
pub(crate) type NSl = m![H32 / 4, Chunk % 64 / 2];
pub(crate) type NE = m![Chunk % 2, H32 % 4, Dim];
pub(crate) type NDm<D = bf16> = DmTensor<D, Chip, NCl, NSl, NE>;

/// `bf16(sigmoid(z) bf16(bf16(o / rms(o)) w))` per head of every row, as
/// `qwen4_tail::gated_norm2_body`.
pub fn gated_norm_rows(
    device: &mut Device,
    weight: &Row<Half>,
    o: &Rows<Half>,
    z: &Rows<Half>,
) -> Rows<Half> {
    // SAFETY: 4096 values are 32 heads of 128 in order.
    let x: NDm = {
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, H32, Dim]> = unsafe { o.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let w = load_norm_weight(device, weight);
    gated_norm_rows_core(device, &w, x, z)
}

/// [`gated_norm_rows`] with the recurrence's slice-major output.
fn gated_norm_rows_t(
    device: &mut Device,
    w: &NDm,
    o: &OutputChunkT,
    z: &Rows<Half>,
) -> Rows<Half> {
    // The DMA writes 1 KiB runs, 64 rows of 8 channels, a slice of a head group; one switch pass then turns pairs of
    // rows into slices. Straight into the rows' slices it writes 16 bytes a piece (18.3k cycles).
    let runs: DmTensor<bf16, Chip, NCl, m![H32 / 4, H32 % 4, Dim / 16], m![Dim / 8 % 2, Chunk % 64, Dim % 8]> = {
        // SAFETY: H32 is (Kh, Vg), and Dim is (Vc, Vr); the view retains memory order.
        let v: HbmTensorView<'_, bf16, Chip, m![H32, Dim / 8, Chunk, Dim % 8]> =
            unsafe { o.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let x: DmTensor<bf16, Chip, NCl, NSl, m![H32 % 4, Dim / 8, Chunk % 2, Dim % 8]> = device
        .main
        .begin(runs.view())
        .fetch::<m![Dim / 8 % 2, Chunk % 64 / 2], m![Chunk % 2, Dim % 8]>()
        .switch::<NSl, m![Dim / 8 % 2, H32 % 4, Dim / 16]>(SwitchConfig::InterTranspose { slice1: 32, slice0: 1, time0: 1 })
        .collect::<m![Dim / 8 % 2, H32 % 4, Dim / 16], m![Chunk % 2, Dim % 8]>()
        .commit_trim::<m![Chunk % 2, Dim % 8]>()
        .commit();
    gated_norm_rows_core(device, w, x, z)
}

/// The gated norm's weights, the same in every row.
pub(crate) fn load_norm_weight(device: &mut Device, weight: &Row<Half>) -> NDm {
    // SAFETY: 4096 values are 32 heads of 128 in order.
    let v: HbmTensorView<'_, bf16, Chip, m![H32, Dim]> = unsafe { weight.view().reshape() };
    v.to_dm(&mut device.tdma)
}

fn gated_norm_rows_core<XE: M>(
    device: &mut Device,
    w: &NDm,
    x: DmTensor<bf16, Chip, NCl, NSl, XE>,
    z: &Rows<Half>,
) -> Rows<Half> {
    type T = m![Chunk % 2, H32 % 4, Dim / 8];
    type P = m![Dim % 8];
    type Nw = m![Chunk % 2, H32 % 4, Dim / 4];
    type Hf = m![Dim % 4];
    const EPS: f32 = 1e-6;
    let zs: NDm = {
        // SAFETY: as above.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, H32, Dim]> = unsafe { z.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let variance: DmTensor<f32, Chip, NCl, NSl, m![Chunk % 2, H32 % 4, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Dim, m![Chunk % 2, H32 % 4], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(128.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, NCl, NSl, m![Chunk % 2, H32 % 4, 1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![Chunk % 2, H32 % 4], m![1 # 8]>()
        .collect::<m![Chunk % 2, H32 % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: NDm = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    drop(inverse);
    let scaled: NDm = {
        let wv: VrfTensor<f32, Chip, NCl, NSl, NE> = device
            .sub
            .begin(w.view())
            .fetch::<T, P>()
            .fetch_cast::<f32>()
            .collect::<T, P>()
            .to_vrf();
        device
            .main
            .begin(unit.view())
            .fetch::<T, P>()
            .fetch_cast::<f32>()
            .collect::<T, P>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Nw, Hf>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
            .vector_widen_concat::<T, P>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<P>()
            .commit()
    };
    let sv: VrfTensor<f32, Chip, NCl, NSl, NE> = device
        .sub
        .begin(scaled.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let gated: NDm = device
        .main
        .begin(zs.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let out: HbmTensor<bf16, Chip, m![Chunk, H32, Dim]> = gated.to_hbm(&mut device.tdma);
    // SAFETY: as above.
    unsafe { out.reshape::<Chip, m![Chunk, Half]>() }
}

/// A GDN layer's chunk front: the hyper-connection read, then `qkv`, `z`, `ab` of every row.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv, z, ab): (&mut Rows<Wide>, &mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel_into(device, wqkv, &mixed_panel, qkv);
    project_panel_into(device, wz, &mixed_panel, z);
    let o = project_panel(device, wab, &mixed_panel);
    store_panel_rows(device, &o, ab.view_mut());
}

/// [`gdn_front_rows`] with the qkv projection in block FP8.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows8(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv_c, wqkv_s, wz, wab): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv, z, ab): (&mut Rows<Wide>, &mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel8_into(device, wqkv_c, wqkv_s, &mixed_panel, qkv);
    project_panel_into(device, wz, &mixed_panel, z);
    let o = project_panel(device, wab, &mixed_panel);
    store_panel_rows(device, &o, ab.view_mut());
}

/// [`gdn_front_rows`] without the qkv projection, which `qwen4_head16::wide16` does from `x`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_x(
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
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel_into(device, wz, &mixed_panel, z);
    let o = project_panel(device, wab, &mixed_panel);
    store_panel_rows(device, &o, ab.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`gdn_front_rows`] with `ab` as a panel, `[Kh, Vg, row, Gab]` (innergate 2026-12-16): the split path's prep
/// then loads each (Kh, Vg) slice's 32 rows of gate inputs as one 512-byte run (row-major they were 16-byte runs
/// copied to 16 slices, 4 x 100k cycles). The same arithmetic; only the `ab` store differs.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_t(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv, z, ab): (
        &mut Rows<Wide>,
        &mut Rows<Half>,
        &mut Panel<Experts, FrontKeptOutputs<Hidden, Experts>>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel_into(device, wqkv, &mixed_panel, qkv);
    project_panel_into(device, wz, &mixed_panel, z);
    project_panel_into(device, wab, &mixed_panel, ab);
}

/// [`gdn_front_rows_t`] with the qkv projection in block FP8.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_t8(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv_c, wqkv_s, wz, wab): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv, z, ab): (
        &mut Rows<Wide>,
        &mut Rows<Half>,
        &mut Panel<Experts, FrontKeptOutputs<Hidden, Experts>>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel8_into(device, wqkv_c, wqkv_s, &mixed_panel, qkv);
    project_panel_into(device, wz, &mixed_panel, z);
    project_panel_into(device, wab, &mixed_panel, ab);
}

pub(crate) type LowPanel = Panel<Rank, FrontKeptOutputs<Wide, Rank>>;

/// A chunk's normed streams and low-rank projection; its inject gates into `gates`.
pub(crate) fn front_low(
    device: &mut Device,
    offsets: &Rows<Wide>,
    (down, inject): (&FWeight<Wide, Rank>, &FWeight<Wide, Gates>),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
) -> (Rows<Wide>, LowPanel) {
    let normed = hc_norm_rows(device, offsets, input);
    let landed: FInRows<Wide, Rank> = land_rows(device, &normed);
    let mut low: LowPanel = HbmTensor::new();
    contract_landed_into(device, down, &landed, &mut low);
    // SAFETY: equal output widths give the second projection the same physical input layout.
    let landed: FInRows<Wide, Gates> = unsafe { landed.reshape() };
    let mut injected: Panel<Gates, FrontKeptOutputs<Wide, Gates>> = HbmTensor::new();
    contract_landed_into(device, inject, &landed, &mut injected);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    (normed, low)
}

/// A chunk's mixed rows, landed for the projections of the mixer's half.
fn front_mixed(
    device: &mut Device,
    up: &FWeight<Rank, Wide>,
    normed: &Rows<Wide>,
    low: &LowPanel,
) -> FIn<Hidden, Wide, Rank> {
    let low = Silu.forward(device, low);
    let landed = land_panel::<Rank, Wide, _>(device, &low);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_into(device, up, &landed, &mut weights);
    let rows = mix_tail_rows(device, &weights, normed);
    let mixed: Panel<Hidden, Rank> = rows_panel(device, &rows);
    land_panel(device, &mixed)
}

/// [`gdn_front_rows_t8`] over four chunks (innergate, 2026-12-23): each weight loads once for the 512 rows, each
/// chunk's mixed rows land once for the three projections, and a big weight loads under the computing before it
/// (the controller holds one waiting transfer). Same arithmetic a chunk.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_t8x4(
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
    let (n0, low0) = front_low(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low(device, offsets, (&down, &inject), inputs.3, gates.3);
    let up: FWeight<Rank, Wide> = up.to_dm(&mut device.tdma);
    let l0 = front_mixed(device, &up, &n0, &low0);
    let l1 = front_mixed(device, &up, &n1, &low1);
    let l2 = front_mixed(device, &up, &n2, &low2);
    let l3 = front_mixed(device, &up, &n3, &low3);
    let slab = dense8_slab(device, wqkv_c, wqkv_s);
    let mut wz_dm: FWeight<Hidden, Half> = DmTensor::new();
    contract_landed_kept(device, &slab, &l0, qkv.0, |device| {
        wz.view().to_dm_view(&mut device.tdma, wz_dm.view_mut());
    });
    contract_landed_into(device, &slab, &l1, qkv.1);
    contract_landed_into(device, &slab, &l2, qkv.2);
    contract_landed_into(device, &slab, &l3, qkv.3);
    // SAFETY: the three projections tile their inputs alike, so the landed rows have one physical layout.
    let l0: FIn<Hidden, Half, Rank> = unsafe { l0.reshape() };
    let l1: FIn<Hidden, Half, Rank> = unsafe { l1.reshape() };
    let l2: FIn<Hidden, Half, Rank> = unsafe { l2.reshape() };
    let l3: FIn<Hidden, Half, Rank> = unsafe { l3.reshape() };
    let wab: FWeight<Hidden, Experts> = wab.to_dm(&mut device.tdma);
    contract_landed_into(device, &wz_dm, &l0, z.0);
    contract_landed_into(device, &wz_dm, &l1, z.1);
    contract_landed_into(device, &wz_dm, &l2, z.2);
    contract_landed_into(device, &wz_dm, &l3, z.3);
    // SAFETY: as above.
    let l0: FIn<Hidden, Experts, Rank> = unsafe { l0.reshape() };
    let l1: FIn<Hidden, Experts, Rank> = unsafe { l1.reshape() };
    let l2: FIn<Hidden, Experts, Rank> = unsafe { l2.reshape() };
    let l3: FIn<Hidden, Experts, Rank> = unsafe { l3.reshape() };
    contract_landed_into(device, &wab, &l0, ab.0);
    contract_landed_into(device, &wab, &l1, ab.1);
    contract_landed_into(device, &wab, &l2, ab.2);
    contract_landed_into(device, &wab, &l3, ab.3);
}

/// [`front_mixed`] with the switch's landings.
pub(crate) fn front_mixed_sw(
    device: &mut Device,
    up: &FWeight<Rank, Wide>,
    normed: &Rows<Wide>,
    low: &LowPanel,
) -> FInRows<Hidden, Wide> {
    let low = Silu.forward(device, low);
    let landed = land_low(device, &low);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_into(device, up, &landed, &mut weights);
    let rows = mix_tail_rows(device, &weights, normed);
    land_hidden(device, &rows)
}

/// [`gdn_front_rows_t8x4`] with the low-rank and the mixed rows copied by the switch ([`land_hidden`]).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_t8x4_sw(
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
    let (n0, low0) = front_low(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low(device, offsets, (&down, &inject), inputs.3, gates.3);
    let up: FWeight<Rank, Wide> = up.to_dm(&mut device.tdma);
    let l0 = front_mixed_sw(device, &up, &n0, &low0);
    let l1 = front_mixed_sw(device, &up, &n1, &low1);
    let l2 = front_mixed_sw(device, &up, &n2, &low2);
    let l3 = front_mixed_sw(device, &up, &n3, &low3);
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
    contract_landed_into(device, &wab, &l0, ab.0);
    contract_landed_into(device, &wab, &l1, ab.1);
    contract_landed_into(device, &wab, &l2, ab.2);
    contract_landed_into(device, &wab, &l3, ab.3);
}

/// A chunk's GDN gate inputs as the front stores them.
pub type AbPanel = Panel<Experts, FrontKeptOutputs<Hidden, Experts>>;

/// Check kernel for block-FP8 dense row projection: dequantize `codes` with `scales`, then
/// contract with the landed panel exactly like `project_panel_into` does for BF16 weights.
#[device(chip = 1)]
pub fn dense8_rows_check(
    device: &mut Device,
    input: &Panel<Hidden, Rank>,
    codes: &Dense8<Hidden, Wide>,
    scales: &Dense8Scales<Hidden, Wide>,
) -> Rows<Wide> {
    let mut out: Rows<Wide> = HbmTensor::new();
    let landed = land_panel::<Hidden, Wide, Rank>(device, input);
    project_landed8_into(device, codes, scales, &landed, &mut out);
    out
}

/// [`dense8_rows_check`] with the BF16 weight, as the front projects `wqkv` today.
#[device(chip = 1)]
pub fn dense_rows_check(
    device: &mut Device,
    input: &Panel<Hidden, Rank>,
    weight: &Dense<Hidden, Wide>,
) -> Rows<Wide> {
    let mut out: Rows<Wide> = HbmTensor::new();
    project_panel_into(device, weight, input, &mut out);
    out
}

/// The block-FP8 row projection ([`dense8_rows_check`]) on random rows and weights against an
/// FP32 host product of the dequantized weight and against the BF16 projection of the original
/// weight: (name, value) pairs, and the microseconds a launch takes over `n` runs (innergate).
pub async fn dense8_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (rows, ins, outs) = (Chunk::SIZE, Hidden::SIZE, Wide::SIZE);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |count: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = (seed >> 40) as f32 / (1u64 << 24) as f32;
                // A heavier tail than uniform: some blocks get outliers, as real weights do.
                let v = 2.0 * u - 1.0;
                bf16::from_f32(scale * v * v * v * 4.0 + scale * v).to_f32()
            })
            .collect()
    };
    let w = random(outs * ins, 0.02);
    let x = random(rows * ins, 1.0);
    let w_bytes: Vec<u8> = w.iter().flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes()).collect();
    let (codes, scales) = super::qwen4_dense8::quantize_host(&w_bytes, outs, ins);
    // The panel layout [Hidden / Rank, Chunk, Hidden % Rank].
    let r = Rank::SIZE;
    let mut panel = vec![bf16::from_f32(0.0); rows * ins];
    for row in 0..rows {
        for i in 0..ins {
            panel[(i / r) * rows * r + row * r + i % r] = bf16::from_f32(x[row * ins + i]);
        }
    }
    let input: Panel<Hidden, Rank> =
        HostTensor::<bf16, m![Hidden / ({ Symbol<Rank> }), Chunk, Hidden % ({ Symbol<Rank> })]>::from_vec(panel)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
    let weight: Dense<Hidden, Wide> =
        HostTensor::<bf16, m![Wide, Hidden]>::from_vec(w.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<bf16>>())
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
    let codes_d: Dense8<Hidden, Wide> = HostTensor::<f8e4m3, m![Wide, Hidden]>::from_vec(codes.clone())
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let scales_d: Dense8Scales<Hidden, Wide> = HostTensor::<f32, ScalesLayout<Hidden, Wide>>::from_vec(
        super::qwen4_dense8::front_tile_scales(&scales, outs, ins),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let fp8: Rows<Wide> = launch(dense8_rows_check, (&mut *device, &input, &codes_d, &scales_d))
        .await
        .map_err(other)?;
    let base: Rows<Wide> = launch(dense_rows_check, (&mut *device, &input, &weight))
        .await
        .map_err(other)?;
    let fp8 = fp8.to_host::<m![Chunk, Wide]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let base = base.to_host::<m![Chunk, Wide]>(&mut device.pdma).await.map_err(other)?.into_vec();
    // Host references in FP32: the dequantized weight (what the FP8 kernel should compute,
    // up to its BF16 weight rounding and output rounding) and the original weight.
    let nb = ins / 128;
    let deq: Vec<f32> = (0..outs * ins)
        .map(|k| {
            let (o, i) = (k / ins, k % ins);
            bf16::from_f32(codes[k].to_f32() * scales[o * nb + i / 128]).to_f32()
        })
        .collect();
    let mut worst_deq = 0f32;
    let mut worst_orig = 0f32;
    let mut worst_base = 0f32;
    let mut sq_err = 0f64;
    let mut sq_ref = 0f64;
    for row in (0..rows).step_by(7) {
        let xr = &x[row * ins..(row + 1) * ins];
        for o in 0..outs {
            let (mut a, mut b) = (0f32, 0f32);
            for i in 0..ins {
                a += xr[i] * deq[o * ins + i];
                b += xr[i] * w[o * ins + i];
            }
            let got = fp8[row * outs + o].to_f32();
            let bb = base[row * outs + o].to_f32();
            let tol = |r: f32| r.abs().max(0.5);
            worst_deq = worst_deq.max((got - a).abs() / tol(a));
            worst_orig = worst_orig.max((got - b).abs() / tol(b));
            worst_base = worst_base.max((bb - b).abs() / tol(b));
            sq_err += ((got - b) as f64).powi(2);
            sq_ref += (b as f64).powi(2);
        }
    }
    let mut out = vec![
        ("fp8 vs dequantized host: worst relative".to_string(), worst_deq as f64),
        ("fp8 vs original host: worst relative".to_string(), worst_orig as f64),
        ("bf16 kernel vs original host: worst relative".to_string(), worst_base as f64),
        ("fp8 vs original host: relative rms".to_string(), (sq_err / sq_ref).sqrt()),
    ];
    for (name, fp8_kernel) in [("bf16 rows us", false), ("fp8 rows us", true)] {
        let t = Instant::now();
        for _ in 0..n {
            if fp8_kernel {
                launch(dense8_rows_check, (&mut *device, &input, &codes_d, &scales_d))
                    .await
                    .map_err(other)?;
            } else {
                launch(dense_rows_check, (&mut *device, &input, &weight))
                    .await
                    .map_err(other)?;
            }
        }
        out.push((name.to_string(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }
    Ok(out)
}

/// The original HBM-round-tripping front, retained for `QWEN4_FRONTS_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows_ref(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wqkv, wz, wab): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Half>,
        &Dense<Hidden, Experts>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv, z, ab): (&mut Rows<Wide>, &mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let x = hc_mix_rows_tail(device, down, up, &normed);
    let g = hc_gates_rows(device, inject, &normed);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    let o = project(device, wqkv, &x);
    o.view().to_hbm_view(&mut device.tdma, qkv.view_mut());
    let o = project(device, wz, &x);
    o.view().to_hbm_view(&mut device.tdma, z.view_mut());
    let o = project(device, wab, &x);
    o.view().to_hbm_view(&mut device.tdma, ab.view_mut());
}

/// A back's output projection of a chunk's core rows, landed as whole rows: its slices hold fewer inputs than a panel's
/// 256.
pub(crate) fn project_back(
    device: &mut Device,
    out: &Dense<Half, Hidden>,
    core: &Rows<Half>,
) -> Panel<Hidden, FrontKeptOutputs<Half, Hidden>> {
    let w = load_back(device, out);
    project_back_with(device, &w, core)
}

/// The weight of [`project_back`], for a kernel that loads it under earlier passes.
pub(crate) type BackWeight = FWeight<Half, Hidden>;
pub(crate) fn load_back(device: &mut Device, out: &Dense<Half, Hidden>) -> BackWeight {
    out.to_dm(&mut device.tdma)
}

/// [`project_back`] with the weight loaded before.
pub(crate) fn project_back_with(
    device: &mut Device,
    w: &BackWeight,
    core: &Rows<Half>,
) -> Panel<Hidden, FrontKeptOutputs<Half, Hidden>> {
    let landed = land_rows::<Half, Hidden>(device, core);
    let mut y = HbmTensor::new();
    contract_landed_into(device, w, &landed, &mut y);
    y
}

/// A GDN layer's chunk back: the gated norm, `out_proj`, the inject into the streams.
#[device(chip = 1)]
pub fn gdn_back_rows(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&Rows<Half>, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let core = gated_norm_rows(device, weight, o, z);
    let y = project(device, out, &core);
    inject_rows(device, h, &y, gates);
}

/// Check kernel: [`gdn_back_rows_t`] from row-major outputs by the first versions of its steps: no turn on the chip,
/// the projected rows through HBM, a stream a slice at the inject.
#[device(chip = 1)]
pub fn gdn_back_rows_first(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&Rows<Half>, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let core = gated_norm_rows(device, weight, o, z);
    let w: FWeight<Half, Hidden> = out.to_dm(&mut device.tdma);
    let landed = land_rows::<Half, Hidden>(device, &core);
    let mut y: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &w, &landed, &mut y);
    let mut rows: Rows<Hidden> = HbmTensor::new();
    store_panel_rows(device, &y, rows.view_mut());
    inject_rows_lines(device, h, &rows, gates);
}

/// [`gdn_back_rows`] with the recurrence's slice-major output.
#[device(chip = 1)]
pub fn gdn_back_rows_t(
    device: &mut Device,
    weight: &Row<Half>,
    (o, z): (&OutputChunkT, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let nw = load_norm_weight(device, weight);
    let core = gated_norm_rows_t(device, &nw, o, z);
    let y = project_back(device, out, &core);
    let input = load_inject(device, h, &y, gates);
    inject_quarters(device, h, &input.0, &input.1, &input.2);
}

/// [`gdn_back_rows_t`] over four chunks (innergate, 2026-12-24): the `out_proj` weight loads once for
/// the 512 rows, and each chunk's gated-norm rows land once for the contraction. Same arithmetic a
/// chunk: [`gated_norm_rows_t`], [`contract_landed_into`], [`store_panel_rows`], [`inject_rows`].
///
/// shortcut: the landing keeps the DMA broadcast (`land_rows`), not the `land_hidden` switch: a
/// `land_hidden`-shaped switch for Half input (four rows a source slice, `Broadcast1 { 16, 16 }`)
/// compiles and measured 17.2k + 1.4k cycles a chunk against the DMA's 14.9k. The projection keeps
/// the panel detour: storing the kept result straight into `Rows<Hidden>` writes 128 B runs and
/// measured 37.6k cycles a chunk against the panel's 5.2k.
#[device(chip = 1)]
pub fn gdn_back_rows_t_x4(
    device: &mut Device,
    weight: &Row<Half>,
    o: (&OutputChunkT, &OutputChunkT, &OutputChunkT, &OutputChunkT),
    z: (&Rows<Half>, &Rows<Half>, &Rows<Half>, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: (&Rows<Gates>, &Rows<Gates>, &Rows<Gates>, &Rows<Gates>),
    h: (&mut StreamRows, &mut StreamRows, &mut StreamRows, &mut StreamRows),
) {
    let w: FWeight<Half, Hidden> = out.to_dm(&mut device.tdma);
    let nw = load_norm_weight(device, weight);
    let core0 = gated_norm_rows_t(device, &nw, o.0, z.0);
    let core1 = gated_norm_rows_t(device, &nw, o.1, z.1);
    let core2 = gated_norm_rows_t(device, &nw, o.2, z.2);
    let core3 = gated_norm_rows_t(device, &nw, o.3, z.3);
    let l0 = land_rows::<Half, Hidden>(device, &core0);
    let l1 = land_rows::<Half, Hidden>(device, &core1);
    let l2 = land_rows::<Half, Hidden>(device, &core2);
    let l3 = land_rows::<Half, Hidden>(device, &core3);
    let mut y0: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    let mut y1: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    let mut y2: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    let mut y3: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    // A chunk's inject inputs load while the next chunk is contracted.
    contract_landed_into(device, &w, &l0, &mut y0);
    let in0 = load_inject(device, h.0, &y0, gates.0);
    contract_landed_into(device, &w, &l1, &mut y1);
    let in1 = load_inject(device, h.1, &y1, gates.1);
    inject_quarters(device, h.0, &in0.0, &in0.1, &in0.2);
    contract_landed_into(device, &w, &l2, &mut y2);
    let in2 = load_inject(device, h.2, &y2, gates.2);
    inject_quarters(device, h.1, &in1.0, &in1.1, &in1.2);
    contract_landed_into(device, &w, &l3, &mut y3);
    let in3 = load_inject(device, h.3, &y3, gates.3);
    inject_quarters(device, h.2, &in2.0, &in2.1, &in2.2);
    inject_quarters(device, h.3, &in3.0, &in3.1, &in3.2);
}

/// The row buffers of a batched decode step's attention layers (row `u` is user `u`'s): a prefill chunk's, whose
/// calls never overlap a step's, and the users' rotary tables.
pub struct UserRows {
    pub q: HbmBuffer,
    k: HbmBuffer,
    v: HbmBuffer,
    pub keys: HbmBuffer,
    pub values: HbmBuffer,
    pub attended: HbmBuffer,
    core: HbmBuffer,
    pub index: HbmBuffer,
    pub queries: HbmBuffer,
    gates: HbmBuffer,
    /// The mixed rows, between `attn_front_rows16_x` and `wide16`.
    x: HbmBuffer,
    /// Query cos and sin, key cos and sin, as [`row_angles`] lays them out.
    pub angles: [HbmBuffer; 4],
}

impl UserRows {
    pub fn new(device: &mut Device, consts: &AttnConsts) -> io::Result<Self> {
        let s = &consts.scratch[0];
        let whole = |b: &HbmBuffer| b.alias(..).map_err(other);
        Ok(Self {
            q: whole(&s.q)?,
            k: whole(&s.k)?,
            v: whole(&s.v)?,
            keys: whole(&s.keys)?,
            values: whole(&s.values)?,
            attended: whole(&s.attended)?,
            core: whole(&s.core)?,
            index: whole(&s.index)?,
            queries: whole(&s.queries)?,
            gates: whole(&s.gates)?,
            x: buffer(device, super::qwen4_head16::HeadRows::size())?,
            angles: [
                buffer(device, 128 * 2048)?,
                buffer(device, 128 * 2048)?,
                buffer(device, 128 * 256)?,
                buffer(device, 128 * 256)?,
            ],
        })
    }

    /// Row `row` of `buffer`, `bytes` a row.
    pub fn row(buffer: &HbmBuffer, row: usize, bytes: usize) -> io::Result<HbmBuffer> {
        buffer.alias(row * bytes..(row + 1) * bytes).map_err(other)
    }
}

/// An attention layer's front and prologue for every user of a decode step, a launch each: the projections, the
/// index projection, the scaled queries and the staged key and value rows. With `wide16`, the q weight as decode's
/// block FP8, over the step's 16 rows, q in the one-user kernel's arithmetic as the recurrent layers' qkv; else over a
/// chunk of 128.
pub fn attn_users_front(
    device: &mut Device,
    parts: &AttnParts<'_>,
    offsets: &Rows<Wide>,
    input: &StreamRows,
    b: &UserRows,
    wide16: Option<(super::qwen4_gemv8::WIDE8Codes, &super::qwen4_gemv8::WIDE8Scales)>,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    let (WideWeight::Fp8(codes, scales), wk, wv) = parts.inputs else {
        return Err(io::Error::other("the users' front takes the FP8 q projection"));
    };
    if let Some((codes, scales)) = &wide16 {
        use super::qwen4_front16::{attn_front_rows16_x, first};
        use super::qwen4_front16_lap::attn_front_rows16_lap;
        use super::qwen4_head16::{HeadRows, WideRows, wide16};
        // A step's rows are its users', at most 16.
        let x: HeadRows = tensor(&b.x)?;
        let (gates, k, v): (Rows<Gates>, Rows<Narrow>, Rows<Narrow>) =
            (tensor(&b.gates)?, tensor(&b.k)?, tensor(&b.v)?);
        let index: Rows<IndexPadded> = tensor(&b.index)?;
        work.push(super::qwen4_arena::pending(
            if super::qwen4_front16_lap::front16_lap() {
                launch(
                    attn_front_rows16_lap,
                    (
                        &mut *device,
                        &first(offsets)?,
                        parts.mixer,
                        (wk, wv),
                        parts.index,
                        &first(input)?,
                        (
                            &mut first(&x)?,
                            &mut first(&gates)?,
                            &mut first(&k)?,
                            &mut first(&v)?,
                            &mut first(&index)?,
                        ),
                    ),
                )
                .submit()
            } else {
                launch(
                    attn_front_rows16_x,
                    (
                        &mut *device,
                        &first(offsets)?,
                        parts.mixer,
                        (wk, wv),
                        parts.index,
                        &first(input)?,
                        (
                            &mut first(&x)?,
                            &mut first(&gates)?,
                            &mut first(&k)?,
                            &mut first(&v)?,
                            &mut first(&index)?,
                        ),
                    ),
                )
                .submit()
            },
        ));
        let mut q: WideRows = tensor(&b.q.alias(..WideRows::size()).map_err(other)?)?;
        work.push(super::qwen4_arena::pending(
            launch(wide16, (&mut *device, codes, *scales, &x, &mut q)).submit(),
        ));
    } else {
        let mut gates: Rows<Gates> = tensor(&b.gates)?;
        let (mut q, mut k, mut v): (Rows<Wide>, Rows<Narrow>, Rows<Narrow>) =
            (tensor(&b.q)?, tensor(&b.k)?, tensor(&b.v)?);
        let mut index: Rows<IndexPadded> = tensor(&b.index)?;
        work.push(super::qwen4_arena::pending(
            if rows_by_switch() { launch(
                attn_front_rows8_sw,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    (codes, scales, wk, wv),
                    parts.index,
                    input,
                    &mut gates,
                    (&mut q, &mut k, &mut v),
                    &mut index,
                ),
            )
            .submit() } else { launch(
                attn_front_rows8,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    (codes, scales, wk, wv),
                    parts.index,
                    input,
                    &mut gates,
                    (&mut q, &mut k, &mut v),
                    &mut index,
                ),
            )
            .submit() },
        ));
    }
    use super::qwen4_rope::{AngleRows, Kh, Qh};
    let q: super::qwen4_rope::QChunk = tensor(&b.q)?;
    let k: super::qwen4_rope::KChunk = tensor(&b.k)?;
    let v: super::qwen4_attn::CacheChunk = tensor(&b.v)?;
    let [q_cos, q_sin, k_cos, k_sin] = &b.angles;
    let (q_cos, q_sin): (AngleRows<Qh>, AngleRows<Qh>) = (tensor(q_cos)?, tensor(q_sin)?);
    let (k_cos, k_sin): (AngleRows<Kh>, AngleRows<Kh>) = (tensor(k_cos)?, tensor(k_sin)?);
    let mut query: super::qwen4_rope::QueryChunk = tensor(&b.queries)?;
    let mut key: super::qwen4_rope::KChunk = tensor(&b.keys)?;
    let mut value: super::qwen4_attn::CacheChunk = tensor(&b.values)?;
    work.push(super::qwen4_arena::pending(
        launch(
            super::qwen4_rope::prologue_rows2,
            (
                &mut *device,
                &q,
                &k,
                &v,
                parts.q_norm,
                parts.k_norm,
                (&q_cos, &q_sin),
                (&k_cos, &k_sin),
                &mut query,
                &mut key,
                &mut value,
            ),
        )
        .submit(),
    ));
    Ok(())
}

/// The users' attended rows through the output gate, the output projection and the inject, a launch each.
pub fn attn_users_back(
    device: &mut Device,
    parts: &AttnParts<'_>,
    input: &mut StreamRows,
    b: &UserRows,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    let att: super::qwen4_tail::ChunkHeadRows = tensor(&b.attended)?;
    let q: super::qwen4_tail::ChunkQRows = tensor(&b.q)?;
    let mut core: super::qwen4_tail::ChunkHeadRows = tensor(&b.core)?;
    work.push(super::qwen4_arena::pending(
        launch(super::qwen4_tail::gate_out_rows2, (&mut *device, &att, &q, &mut core)).submit(),
    ));
    let core: Rows<Half> = tensor(&b.core)?;
    let gates: Rows<Gates> = tensor(&b.gates)?;
    if super::qwen4_back16::back16() {
        use super::qwen4_front16::first;
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_back16::out_inject_rows16,
                (&mut *device, &first(&core)?, parts.out, &first(&gates)?, &mut first(&*input)?),
            )
            .submit(),
        ));
    } else {
        work.push(super::qwen4_arena::pending(
            launch(out_inject_rows, (&mut *device, &core, parts.out, &gates, &mut *input)).submit(),
        ));
    }
    Ok(())
}

/// A GDN chunk's front, recurrence and back buffers, reused by every layer.
pub struct GdnScratch {
    ext: HbmBuffer,
    z: HbmBuffer,
    ab: HbmBuffer,
    o: HbmBuffer,
    abt: HbmBuffer,
    gates: HbmBuffer,
    /// The mixed rows, between `gdn_front_rows_x` and `wide16`.
    x: HbmBuffer,
    prep: super::qwen4_gdn::PrepScratch,
}

impl GdnScratch {
    fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            ext: buffer(device, 131 * 8192 * 2)?,
            z: buffer(device, 128 * 4096 * 2)?,
            ab: buffer(device, 128 * 256 * 2)?,
            o: buffer(device, 128 * 4096 * 2)?,
            abt: buffer(device, 128 * 256 * 2)?,
            gates: buffer(device, 128 * Gates::SIZE * 2)?,
            x: buffer(device, 128 * 2048 * 2)?,
            prep: super::qwen4_gdn::PrepScratch::new(device)?,
        })
    }
}

/// A GDN layer's weights for a chunk.
pub struct GdnParts<'a> {
    pub offset: &'a Row<Wide>,
    pub mixer: (
        &'a Dense<Wide, Rank>,
        &'a Dense<Rank, Wide>,
        &'a Dense<Wide, Gates>,
    ),
    pub inputs: (
        WideWeight<'a>,
        &'a Dense<Hidden, Half>,
        &'a Dense<Hidden, Experts>,
    ),
    pub conv: &'a GdnWeights,
    pub tiled: &'a Row<Half>,
    pub out: &'a Dense<Half, Hidden>,
    /// The qkv projection as decode's block FP8, for a front of up to 16 users that keeps the
    /// one-user kernel's bits (`qwen4_head16::wide16`).
    pub wide16: Option<(
        super::qwen4_gemv8::WIDE8Codes,
        &'a super::qwen4_gemv8::WIDE8Scales,
    )>,
}

/// `offset` repeated for every row of a chunk.
pub async fn row_offsets(device: &mut Device, offset: &Row<Wide>) -> io::Result<Rows<Wide>> {
    let offset: Vec<bf16> = offset
        .to_host::<m![Wide]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    upload::<m![Chunk, Wide]>(device, offset.repeat(128)).await
}

fn buffer(device: &mut Device, bytes: usize) -> io::Result<HbmBuffer> {
    HbmBuffer::alloc(device, bytes).map_err(other)
}

async fn gdn_t_check(
    device: &mut Device,
    parts: &GdnParts<'_>,
    seq: &mut GdnSequence,
    ext: &HbmBuffer,
    ab_b: &HbmBuffer,
    o_b: &HbmBuffer,
    split: bool,
) -> io::Result<()> {
    let before = seq.snapshot(device).await?;
    let scratch_b = buffer(device, 128 * 4096 * 2)?;
    let mut work = Vec::new();
    if split {
        seq.submit_rows_split(device, parts.conv, ext, ab_b, &scratch_b, &mut work)?;
    } else {
        seq.submit_rows(device, parts.conv, ext, ab_b, &scratch_b, &mut work)?;
    }
    for w in work {
        w.await?;
    }
    let o_ref: Rows<Half> = tensor(&scratch_b)?;
    let o_ref = fetch(device, o_ref).await?;
    let after_ref = seq.snapshot(device).await?;

    seq.restore(device, &before).await?;
    let mut work = Vec::new();
    if split {
        seq.submit_rows_split_t(device, parts.conv, ext, ab_b, o_b, &mut work)?;
    } else {
        seq.submit_rows_t(device, parts.conv, ext, ab_b, o_b, &mut work)?;
    }
    for w in work {
        w.await?;
    }
    let o_new: OutputChunkT = tensor(o_b)?;
    let o_new = fetch(device, o_new).await?;
    let mut row_major = vec![bf16::from_f32(0.0); o_ref.len()];
    for r in 0..128 {
        for kh in 0..16 {
            for vg in 0..2 {
                for vc in 0..16 {
                    for vr in 0..8 {
                        let from = ((((kh * 2 + vg) * 16 + vc) * 128 + r) * 8) + vr;
                        let to = ((((r * 16 + kh) * 2 + vg) * 16 + vc) * 8) + vr;
                        row_major[to] = o_new[from];
                    }
                }
            }
        }
    }
    let differ = o_ref
        .iter()
        .zip(&row_major)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    // Largest and root mean square difference over the reference's root mean square.
    let distance = |x: &mut dyn Iterator<Item = (f32, f32)>| {
        let (mut most, mut error, mut size, mut n) = (0f64, 0f64, 0f64, 0f64);
        for (a, b) in x {
            let d = f64::from(a) - f64::from(b);
            most = if d.is_nan() { f64::NAN } else { most.max(d.abs()) };
            error += d * d;
            size += f64::from(a) * f64::from(a);
            n += 1.0;
        }
        let rms = (size / n).sqrt().max(f64::MIN_POSITIVE);
        (most / rms, (error / n).sqrt() / rms)
    };
    let outs = distance(&mut o_ref.iter().zip(&row_major).map(|(a, b)| (a.to_f32(), b.to_f32())));
    let after = seq.snapshot(device).await?;
    let state = distance(&mut after_ref.state().iter().zip(after.state()).map(|(a, b)| (*a, *b)));
    eprintln!(
        "qwen4 gdn t check: {differ} of {} differ; outputs max {:.1e} rms {:.1e}, state max {:.1e} rms {:.1e} (of the rms value)",
        o_ref.len(), outs.0, outs.1, state.0, state.1
    );
    Ok(())
}

async fn read_buffer(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<u8>> {
    Ok(buffer
        .to_host(&mut device.pdma)
        .await
        .map_err(other)?
        .to_vec())
}

async fn fronts_check<W: AxisName>(
    device: &mut Device,
    kernel: &str,
    output: &str,
    got: &Rows<W>,
    want: Rows<W>,
) -> io::Result<()> {
    let got = fetch::<m![Chunk, W]>(device, unsafe { got.view().alias() }).await?;
    let want = fetch(device, want).await?;
    let differ = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "qwen4 fronts check: {kernel} {output}: {differ} of {} differ",
        want.len()
    );
    Ok(())
}

/// A GDN layer's mixer half over a chunk of 128 rows (innergate v0): the chunk front and back,
/// and between them the recurrence a row a launch (`GdnSequence::submit_token` on row aliases).
pub async fn gdn_half_rows(
    device: &mut Device,
    parts: &GdnParts<'_>,
    seq: &mut GdnSequence,
    h: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let offsets = row_offsets(device, parts.offset).await?;
    let mut input: StreamRows = upload::<m![Lines, Hidden]>(device, h).await?;
    let scratch = GdnScratch::new(device)?;
    gdn_half(device, parts, seq, &offsets, &mut input, &scratch, None, false, None, None).await?;
    fetch(device, input).await
}

/// Whether [`gdn_fronts4`] can run a layer's fronts: FP8 qkv and none of the other GDN paths asked for
/// (`QWEN4_GDN_FRONT4=0` = off).
pub fn gdn_fronts4_on(parts: &GdnParts<'_>) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("QWEN4_GDN_FRONT4").map_or(true, |v| v != "0")
            && [
                "QWEN4_GDN_PER_ROW",
                "QWEN4_GDN_T_CHECK",
                "QWEN4_GDN_SPLIT_CHECK",
                "QWEN4_GDN_UNSPLIT",
                "QWEN4_GDN_ROWMAJOR",
                "QWEN4_GDN_AWAIT_EACH",
            ]
            .iter()
            .all(|name| std::env::var_os(name).is_none())
    });
    on && matches!(parts.inputs.0, WideWeight::Fp8(..))
}

/// Queues the fronts of four chunks in one launch; each chunk's [`gdn_half`] then takes its `scratch` with
/// `front_queued`.
pub fn gdn_fronts4(
    device: &mut Device,
    parts: &GdnParts<'_>,
    offsets: &Rows<Wide>,
    inputs: &[StreamRows],
    scratch: &[GdnScratch; 4],
) -> io::Result<super::qwen4_arena::Pending> {
    let (WideWeight::Fp8(codes, scales), wz, wab) = parts.inputs else {
        return Err(io::Error::other("four fronts take the FP8 qkv projection"));
    };
    let qkv = |s: &GdnScratch| -> io::Result<Rows<Wide>> { tensor(&s.ext.alias(3 * 16384..).map_err(other)?) };
    let [s0, s1, s2, s3] = scratch;
    let mut g: [Rows<Gates>; 4] = [tensor(&s0.gates)?, tensor(&s1.gates)?, tensor(&s2.gates)?, tensor(&s3.gates)?];
    let mut q = [qkv(s0)?, qkv(s1)?, qkv(s2)?, qkv(s3)?];
    let mut z: [Rows<Half>; 4] = [tensor(&s0.z)?, tensor(&s1.z)?, tensor(&s2.z)?, tensor(&s3.z)?];
    let mut a: [AbPanel; 4] = [tensor(&s0.abt)?, tensor(&s1.abt)?, tensor(&s2.abt)?, tensor(&s3.abt)?];
    let ([g0, g1, g2, g3], [q0, q1, q2, q3]) = (&mut g, &mut q);
    let ([z0, z1, z2, z3], [a0, a1, a2, a3]) = (&mut z, &mut a);
    Ok(super::qwen4_arena::pending(
        if rows_by_switch() && super::qwen4_front_dm::front_dm() && super::qwen4_front_lap::front_lap() { launch(
            super::qwen4_front_lap::gdn_front_rows_lap_x4,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wz, wab),
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (z0, z1, z2, z3),
                (a0, a1, a2, a3),
            ),
        )
        .submit() } else if rows_by_switch() && super::qwen4_front_dm::front_dm() { launch(
            super::qwen4_front_dm::gdn_front_rows_dm_x4,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wz, wab),
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (z0, z1, z2, z3),
                (a0, a1, a2, a3),
            ),
        )
        .submit() } else if rows_by_switch() { launch(
            gdn_front_rows_t8x4_sw,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wz, wab),
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (z0, z1, z2, z3),
                (a0, a1, a2, a3),
            ),
        )
        .submit() } else { launch(
            gdn_front_rows_t8x4,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wz, wab),
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (z0, z1, z2, z3),
                (a0, a1, a2, a3),
            ),
        )
        .submit() },
    ))
}

/// `QWEN4_GDN_PREP_ALLOC=1`: every chunk allocates its prepared rows, as before.
fn prep_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("QWEN4_GDN_PREP_ALLOC").is_none())
}

/// `QWEN4_GDN_CHAIN=0`: every chunk's conv history goes through the ring.
pub fn gdn_chain_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_GDN_CHAIN").map_or(true, |v| v != "0"))
}

/// Whether the backs of four chunks whose fronts ran together run together too (`QWEN4_GDN_BACK4=0` = off).
pub fn gdn_backs4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_GDN_BACK4").map_or(true, |v| v != "0"))
}

/// Queues the backs of the four chunks of a [`gdn_fronts4`] group, after the recurrence of the last.
pub fn gdn_backs4(
    device: &mut Device,
    parts: &GdnParts<'_>,
    rows: &mut [StreamRows],
    scratch: &[GdnScratch; 4],
) -> io::Result<super::qwen4_arena::Pending> {
    let [h0, h1, h2, h3] = rows else {
        return Err(io::Error::other("four backs take four chunks"));
    };
    let [s0, s1, s2, s3] = scratch;
    let o: [OutputChunkT; 4] = [tensor(&s0.o)?, tensor(&s1.o)?, tensor(&s2.o)?, tensor(&s3.o)?];
    let z: [Rows<Half>; 4] = [tensor(&s0.z)?, tensor(&s1.z)?, tensor(&s2.z)?, tensor(&s3.z)?];
    let g: [Rows<Gates>; 4] = [tensor(&s0.gates)?, tensor(&s1.gates)?, tensor(&s2.gates)?, tensor(&s3.gates)?];
    Ok(super::qwen4_arena::pending(
        if super::qwen4_front_lap::rest_lap() {
        launch(
            super::qwen4_back_lap::gdn_back_rows_lap_x4,
            (
                &mut *device,
                parts.tiled,
                (&o[0], &o[1], &o[2], &o[3]),
                (&z[0], &z[1], &z[2], &z[3]),
                parts.out,
                (&g[0], &g[1], &g[2], &g[3]),
                (h0, h1, h2, h3),
            ),
        )
        .submit()
        } else {
        launch(
            gdn_back_rows_t_x4,
            (
                &mut *device,
                parts.tiled,
                (&o[0], &o[1], &o[2], &o[3]),
                (&z[0], &z[1], &z[2], &z[3]),
                parts.out,
                (&g[0], &g[1], &g[2], &g[3]),
                (h0, h1, h2, h3),
            ),
        )
        .submit()
        },
    ))
}

/// `gdn_half_rows` with the streams in place on the device.
/// With `defer`, the default path's submitted work goes there instead of being awaited (the caller awaits it
/// before reading anything on the host; buffers live as long as the pending work). `next` is the scratch the
/// sequence's next chunk will take, if that chunk follows with nothing reading the conv ring in between.
pub async fn gdn_half(
    device: &mut Device,
    parts: &GdnParts<'_>,
    seq: &mut GdnSequence,
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    scratch: &GdnScratch,
    defer: Option<&mut Vec<super::qwen4_arena::Pending>>,
    front_queued: bool,
    tail: Option<(usize, &HbmBuffer)>,
    next: Option<&GdnScratch>,
) -> io::Result<()> {
    let t0 = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    // The projected rows from row 3 of `ext`; rows 0-2 take the conv history (`submit_rows`).
    let ext = scratch.ext.alias(..).map_err(other)?;
    let qkv_b = ext.alias(3 * 16384..).map_err(other)?;
    let (z_b, ab_b, o_b) = (
        scratch.z.alias(..).map_err(other)?,
        scratch.ab.alias(..).map_err(other)?,
        scratch.o.alias(..).map_err(other)?,
    );
    let mut gates: Rows<Gates> = tensor(&scratch.gates)?;
    let mut qkv: Rows<Wide> = tensor(&qkv_b)?;
    let mut z: Rows<Half> = tensor(&z_b)?;
    let mut ab: Rows<Experts> = tensor(&ab_b)?;
    let per_row = std::env::var_os("QWEN4_GDN_PER_ROW").is_some();
    let t_check = !per_row && std::env::var_os("QWEN4_GDN_T_CHECK").is_some();
    let split_check = !per_row && !t_check && std::env::var_os("QWEN4_GDN_SPLIT_CHECK").is_some();
    // The split path (prep + recurrence) is the default; QWEN4_GDN_UNSPLIT=1 runs gdn_rows_t.
    let split = std::env::var_os("QWEN4_GDN_UNSPLIT").is_none();
    let row_major = std::env::var_os("QWEN4_GDN_ROWMAJOR").is_some();
    let transposed = !per_row && (t_check || (!split_check && !row_major));
    // The split path's prep reads `ab` as a [Kh, Vg, row, Gab] panel; the others read it row-major.
    let split_only = !per_row && split && !t_check && !split_check;
    let panel_ab = split_check || (split && !per_row);
    let abt_b = scratch.abt.alias(..).map_err(other)?;
    // The default path submits front, recurrence and back in order and waits once (the device runs one
    // queue in order); QWEN4_GDN_AWAIT_EACH=1 waits after each stage, as before.
    let chained = split_only && transposed && std::env::var_os("QWEN4_GDN_AWAIT_EACH").is_none();
    if tail.is_some() && !chained {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a GDN tail runs the default chained split path",
        ));
    }
    let mut chain: Vec<super::qwen4_arena::Pending> = Vec::new();
    let t = std::time::Instant::now();
    let (wqkv, wz, wab) = parts.inputs;
    if !split_only {
        match wqkv {
            WideWeight::Bf16(wqkv) => {
                launch(
                    gdn_front_rows,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        (wqkv, wz, wab),
                        &*input,
                        &mut gates,
                        (&mut qkv, &mut z, &mut ab),
                    ),
                )
                .await
                .map_err(other)?;
            }
            WideWeight::Fp8(codes, scales) => {
                launch(
                    gdn_front_rows8,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        (codes, scales, wz, wab),
                        &*input,
                        &mut gates,
                        (&mut qkv, &mut z, &mut ab),
                    ),
                )
                .await
                .map_err(other)?;
            }
        }
    }
    if front_queued && !(chained && panel_ab) {
        return Err(io::Error::other("a queued GDN front needs the chained split path"));
    }
    if panel_ab && !front_queued {
        let mut abt: Panel<Experts, FrontKeptOutputs<Hidden, Experts>> = tensor(&abt_b)?;
        // The two kernels are different types, so each arm submits or awaits on its own.
        if chained {
            match wqkv {
                WideWeight::Bf16(wqkv) => chain.push(super::qwen4_arena::pending(
                    launch(
                        gdn_front_rows_t,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (wqkv, wz, wab),
                            &*input,
                            &mut gates,
                            (&mut qkv, &mut z, &mut abt),
                        ),
                    )
                    .submit(),
                )),
                WideWeight::Fp8(codes, scales) => chain.push(super::qwen4_arena::pending(
                    launch(
                        gdn_front_rows_t8,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (codes, scales, wz, wab),
                            &*input,
                            &mut gates,
                            (&mut qkv, &mut z, &mut abt),
                        ),
                    )
                    .submit(),
                )),
            }
        } else {
            match wqkv {
                WideWeight::Bf16(wqkv) => {
                    launch(
                        gdn_front_rows_t,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (wqkv, wz, wab),
                            &*input,
                            &mut gates,
                            (&mut qkv, &mut z, &mut abt),
                        ),
                    )
                    .await
                    .map_err(other)?;
                }
                WideWeight::Fp8(codes, scales) => {
                    launch(
                        gdn_front_rows_t8,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (codes, scales, wz, wab),
                            &*input,
                            &mut gates,
                            (&mut qkv, &mut z, &mut abt),
                        ),
                    )
                    .await
                    .map_err(other)?;
                }
            }
        }
    }
    if std::env::var_os("QWEN4_FRONTS_CHECK").is_some() && !split_only {
        match wqkv {
            WideWeight::Fp8(_, _) => {
                return Err(io::Error::other(
                    "QWEN4_FRONTS_CHECK not supported with QWEN4_FP8_DENSE",
                ));
            }
            WideWeight::Bf16(wqkv) => {
                let mut ref_gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_qkv: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_z: Rows<Half> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_ab: Rows<Experts> = HbmTensor::alloc(device).map_err(other)?;
                launch(
                    gdn_front_rows_ref,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        (wqkv, wz, wab),
                        &*input,
                        &mut ref_gates,
                        (&mut ref_qkv, &mut ref_z, &mut ref_ab),
                    ),
                )
                .await
                .map_err(other)?;
                fronts_check(device, "gdn_front_rows", "gates", &gates, ref_gates).await?;
                fronts_check(device, "gdn_front_rows", "qkv", &qkv, ref_qkv).await?;
                fronts_check(device, "gdn_front_rows", "z", &z, ref_z).await?;
                fronts_check(device, "gdn_front_rows", "ab", &ab, ref_ab).await?;
            }
        }
    }
    let front = ms(t);
    let t = std::time::Instant::now();
    let mut work = Vec::new();
    let alias =
        |b: &HbmBuffer, r: usize, bytes: usize| b.alias(r * bytes..(r + 1) * bytes).map_err(other);
    if per_row {
        for r in 0..128 {
            seq.submit_token(
                device,
                parts.conv,
                &alias(&qkv_b, r, 8192 * 2)?,
                &alias(&ab_b, r, 256 * 2)?,
                &alias(&o_b, r, 4096 * 2)?,
                &mut work,
            )?;
        }
    } else if t_check {
        let ab_in = if split { &abt_b } else { &ab_b };
        gdn_t_check(device, parts, seq, &ext, ab_in, &o_b, split).await?;
    } else if split_check {
        // Both paths from the same state: outputs and final state compared bit for bit.
        let before = seq.snapshot(device).await?;
        let mut w1 = Vec::new();
        seq.submit_rows(device, parts.conv, &ext, &ab_b, &o_b, &mut w1)?;
        for w in w1 {
            w.await?;
        }
        let o_ref: Rows<Half> = tensor(&o_b)?;
        let o_ref = fetch(device, o_ref).await?;
        let after_ref = seq.snapshot(device).await?;
        seq.restore(device, &before).await?;
        let mut w2 = Vec::new();
        seq.submit_rows_split(device, parts.conv, &ext, &abt_b, &o_b, &mut w2)?;
        for w in w2 {
            w.await?;
        }
        let o_new: Rows<Half> = tensor(&o_b)?;
        let o_new = fetch(device, o_new).await?;
        let after_new = seq.snapshot(device).await?;
        let differ = |a: &[bf16], b: &[bf16]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let sdiff = after_ref
            .state_bits()
            .iter()
            .zip(after_new.state_bits())
            .filter(|(x, y)| **x != *y)
            .count();
        eprintln!(
            "qwen4 gdn split check: outputs {} of {} differ, state {} of {} differ, ring equal {}",
            differ(&o_ref, &o_new),
            o_ref.len(),
            sdiff,
            after_ref.state_bits().len(),
            after_ref.ring_equal(&after_new)
        );
    } else if split {
        if transposed {
            seq.submit_rows_split_tail_t(device, parts.conv, &ext, &abt_b, &o_b, &mut work, tail, prep_shared().then_some(&scratch.prep), next.map(|n| &n.ext))?;
        } else {
            seq.submit_rows_split(device, parts.conv, &ext, &abt_b, &o_b, &mut work)?;
        }
    } else if transposed {
        seq.submit_rows_t(device, parts.conv, &ext, &ab_b, &o_b, &mut work)?;
    } else {
        seq.submit_rows(device, parts.conv, &ext, &ab_b, &o_b, &mut work)?;
    }
    if chained {
        chain.extend(work);
    } else {
        for w in work {
            w.await?;
        }
    }
    let recur = ms(t);
    let t = std::time::Instant::now();
    if front_queued && chained && transposed && gdn_backs4_on() {
        // The caller queues the group's four backs together ([`gdn_backs4`]).
        match defer {
            Some(defer) => defer.append(&mut chain),
            None => return Err(io::Error::other("the backs of four chunks need the deferred path")),
        }
    } else if transposed {
        let o: OutputChunkT = tensor(&o_b)?;
        let back = launch(
            gdn_back_rows_t,
            (
                &mut *device,
                parts.tiled,
                (&o, &z),
                parts.out,
                &gates,
                &mut *input,
            ),
        );
        if chained {
            chain.push(super::qwen4_arena::pending(back.submit()));
            if let Some(defer) = defer {
                defer.append(&mut chain);
            } else {
                for w in std::mem::take(&mut chain) {
                    w.await?;
                }
            }
        } else {
            back.await.map_err(other)?;
        }
    } else {
        let o: Rows<Half> = tensor(&o_b)?;
        launch(
            gdn_back_rows,
            (
                &mut *device,
                parts.tiled,
                (&o, &z),
                parts.out,
                &gates,
                &mut *input,
            ),
        )
        .await
        .map_err(other)?;
    }
    let back = ms(t);
    super::qwen4_profile::note(
        "prefill.gdn",
        format!(
            "front {front:.1} recurrence {recur:.1} back {back:.1} total {:.1} ms",
            ms(t0)
        ),
    );
    Ok(())
}

/// The GDN half for one step's users (innergate, `QWEN4_STEP_BATCH`): the chunk front over the
/// batch's rows, one recurrence token per user on its row's aliases, and the chunk back, all
/// submitted into `work` without waiting (the device runs one queue in order). User `u` takes row
/// `u`; rows of absent users hold zeros and never reach a recurrence. With `together`, the
/// recurrence is [`super::qwen4_gdn::submit_tokens4`]'s four users a launch instead, and the back
/// reads the outputs as an [`OutputChunkT`].
pub fn gdn_half_users(
    device: &mut Device,
    parts: &GdnParts<'_>,
    sequences: &mut [&mut GdnSequence],
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    scratch: &GdnScratch,
    work: &mut Vec<super::qwen4_arena::Pending>,
    together: Option<&mut super::qwen4_gdn::GdnUsers>,
    ring: Option<usize>,
) -> io::Result<()> {
    gdn_half_body(
        device,
        parts,
        offsets,
        input,
        scratch,
        work,
        GdnRecurrence::Users {
            sequences,
            together,
            ring,
        },
    )
}

/// The GDN half over one padded chunk's first `valid` rows (innergate, `QWEN4_PREFILL` tail): the
/// same front and back launches as [`gdn_half_users`] without `together`, but the recurrence is this
/// ONE sequence's token per row `0..valid`. The padding rows compute garbage the recurrence never
/// reads; later tokens overwrite their cache rows. All the work goes into `work` without waiting.
pub fn gdn_half_tail(
    device: &mut Device,
    parts: &GdnParts<'_>,
    seq: &mut GdnSequence,
    valid: usize,
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    scratch: &GdnScratch,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    gdn_half_body(
        device,
        parts,
        offsets,
        input,
        scratch,
        work,
        GdnRecurrence::Rows { seq, valid },
    )
}

/// The recurrence part of [`gdn_half_body`]: the batch's users, or one sequence's first `valid` rows.
enum GdnRecurrence<'a, 'b> {
    Users {
        sequences: &'a mut [&'b mut GdnSequence],
        together: Option<&'a mut super::qwen4_gdn::GdnUsers>,
        /// The layer whose step buffers the rows go through ([`super::qwen4_gdn_ring`]).
        ring: Option<usize>,
    },
    Rows {
        seq: &'a mut GdnSequence,
        valid: usize,
    },
}

/// The front, recurrence and back launches shared by [`gdn_half_users`] and [`gdn_half_tail`]: the
/// chunk front over all 128 rows, the recurrence in `recurrence` on the rows it names, and the
/// chunk back over all 128 rows, all submitted into `work` without waiting (the device runs one
/// queue in order).
fn gdn_half_body(
    device: &mut Device,
    parts: &GdnParts<'_>,
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    scratch: &GdnScratch,
    work: &mut Vec<super::qwen4_arena::Pending>,
    mut recurrence: GdnRecurrence<'_, '_>,
) -> io::Result<()> {
    // The projected rows from row 3 of `ext`, as `gdn_half`'s per-row path.
    let ext = scratch.ext.alias(..).map_err(other)?;
    let qkv_b = match &mut recurrence {
        // `wide16` writes the 16 rows a step buffer holds.
        GdnRecurrence::Users { sequences, together: Some(users), ring: Some(layer) } => {
            if parts.wide16.is_none() {
                return Err(io::Error::other("the step buffers take the rows of `wide16`"));
            }
            users.ring_front(device, *layer, sequences, work)?
        }
        _ => ext.alias(3 * 16384..).map_err(other)?,
    };
    let (z_b, ab_b, o_b) = (
        scratch.z.alias(..).map_err(other)?,
        scratch.ab.alias(..).map_err(other)?,
        scratch.o.alias(..).map_err(other)?,
    );
    let mut gates: Rows<Gates> = tensor(&scratch.gates)?;
    let mut z: Rows<Half> = tensor(&z_b)?;
    let mut ab: Rows<Experts> = tensor(&ab_b)?;
    if super::qwen4_gdn_ring::layer16() {
        if let GdnRecurrence::Users { sequences, together: Some(users), ring: Some(layer) } = &mut recurrence {
            // The front, the projection, the token and the back in one launch.
            use super::qwen4_front16::first;
            let x: Rows<Hidden> = tensor(&scratch.x)?;
            return users.ring_layer(
                device,
                *layer,
                sequences,
                parts,
                &first(offsets)?,
                &mut first(&*input)?,
                (&mut first(&x)?, &mut first(&gates)?, &mut first(&z)?, &mut first(&ab)?),
                &o_b,
                work,
            );
        }
    }
    gdn_front_rows_launch(
        device,
        parts,
        offsets,
        input,
        &mut gates,
        (&qkv_b, &scratch.x),
        (&mut z, &mut ab),
        work,
    )?;
    let alias = |b: &HbmBuffer, r: usize, bytes: usize| {
        b.alias(r * bytes..(r + 1) * bytes).map_err(other)
    };
    // Whether the back reads the outputs as an `OutputChunkT` (`submit_tokens4`'s whole chunk) or
    // as rows.
    let chunked = match recurrence {
        GdnRecurrence::Users { sequences, together, ring } => match together {
            Some(users) if ring.is_some() => {
                let layer = ring.expect("checked");
                users.ring_step(device, parts.conv, layer, sequences, &ab_b, &o_b, work)?;
                true
            }
            Some(users) => {
                super::qwen4_gdn::submit_tokens4(
                    device,
                    parts.conv,
                    users,
                    sequences,
                    &qkv_b,
                    &ab_b,
                    &o_b,
                    work,
                )?;
                true
            }
            None => {
                for (u, seq) in sequences.iter_mut().enumerate() {
                    seq.submit_token(
                        device,
                        parts.conv,
                        &alias(&qkv_b, u, 8192 * 2)?,
                        &alias(&ab_b, u, 256 * 2)?,
                        &alias(&o_b, u, 4096 * 2)?,
                        work,
                    )?;
                }
                false
            }
        },
        GdnRecurrence::Rows { seq, valid } => {
            for r in 0..valid {
                seq.submit_token(
                    device,
                    parts.conv,
                    &alias(&qkv_b, r, 8192 * 2)?,
                    &alias(&ab_b, r, 256 * 2)?,
                    &alias(&o_b, r, 4096 * 2)?,
                    work,
                )?;
            }
            false
        }
    };
    if chunked {
        let o: OutputChunkT = tensor(&o_b)?;
        if parts.wide16.is_some() && super::qwen4_back16::back16() {
            // `wide16` parts are a decode step's: at most 16 rows.
            use super::qwen4_front16::first;
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_back16::gdn_back_rows16_t,
                    (&mut *device, parts.tiled, (&o, &first(&z)?), parts.out, &first(&gates)?, &mut first(&*input)?),
                )
                .submit(),
            ));
        } else {
            work.push(super::qwen4_arena::pending(
                launch(
                    gdn_back_rows_t,
                    (
                        &mut *device,
                        parts.tiled,
                        (&o, &z),
                        parts.out,
                        &gates,
                        &mut *input,
                    ),
                )
                .submit(),
            ));
        }
    } else {
        let o: Rows<Half> = tensor(&o_b)?;
        if parts.wide16.is_some() && super::qwen4_back16::back16() {
            // `wide16` parts are a decode step's: at most 16 rows.
            use super::qwen4_front16::first;
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_back16::gdn_back_rows16,
                    (
                        &mut *device,
                        parts.tiled,
                        (&first(&o)?, &first(&z)?),
                        parts.out,
                        &first(&gates)?,
                        &mut first(&*input)?,
                    ),
                )
                .submit(),
            ));
        } else {
            work.push(super::qwen4_arena::pending(
                launch(
                    gdn_back_rows,
                    (
                        &mut *device,
                        parts.tiled,
                        (&o, &z),
                        parts.out,
                        &gates,
                        &mut *input,
                    ),
                )
                .submit(),
            ));
        }
    }
    Ok(())
}

/// The GDN front's launch: `gdn_front_rows`, or `gdn_front_rows8` with the qkv projection in
/// block FP8. Shared by [`gdn_half_users`] and [`gdn_front_rows8_check`].
#[allow(clippy::too_many_arguments)]
fn gdn_front_rows_launch(
    device: &mut Device,
    parts: &GdnParts<'_>,
    offsets: &Rows<Wide>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (qkv_b, x_b): (&HbmBuffer, &HbmBuffer),
    (z, ab): (&mut Rows<Half>, &mut Rows<Experts>),
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    let (wqkv, wz, wab) = parts.inputs;
    if let Some((codes, scales)) = &parts.wide16 {
        // `wide16` below projects 16 rows, so the front needs no more of them either.
        if super::qwen4_front16::front16() {
            use super::qwen4_front16::{first, front16_split, gdn_front_rows16_x, gdn_front_rows16_x_split};
            let x: Rows<Hidden> = tensor(x_b)?;
            work.push(super::qwen4_arena::pending(
                if front16_split() && super::qwen4_front16_lap::front16_lap() {
launch(
                    super::qwen4_front16_lap::gdn_front_rows16_lap,
                    (
                        &mut *device,
                        &first(offsets)?,
                        parts.mixer,
                        (wz, wab),
                        &first(input)?,
                        (&mut first(&x)?, &mut first(gates)?),
                        (&mut first(z)?, &mut first(ab)?),
                    ),
                ).submit()
} else if front16_split() {
launch(
                    gdn_front_rows16_x_split,
                    (
                        &mut *device,
                        &first(offsets)?,
                        parts.mixer,
                        (wz, wab),
                        &first(input)?,
                        (&mut first(&x)?, &mut first(gates)?),
                        (&mut first(z)?, &mut first(ab)?),
                    ),
                ).submit()
} else {
launch(
                    gdn_front_rows16_x,
                    (
                        &mut *device,
                        &first(offsets)?,
                        parts.mixer,
                        (wz, wab),
                        &first(input)?,
                        (&mut first(&x)?, &mut first(gates)?),
                        (&mut first(z)?, &mut first(ab)?),
                    ),
                ).submit()
},
            ));
        } else {
            let mut x: Rows<Hidden> = tensor(x_b)?;
            work.push(super::qwen4_arena::pending(
                launch(
                    gdn_front_rows_x,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        (wz, wab),
                        input,
                        (&mut x, gates),
                        (z, ab),
                    ),
                )
                .submit(),
            ));
        }
        use super::qwen4_head16::{HeadRows, WideRows, wide16};
        let x: HeadRows = tensor(&x_b.alias(..HeadRows::size()).map_err(other)?)?;
        let mut qkv: WideRows = tensor(&qkv_b.alias(..WideRows::size()).map_err(other)?)?;
        work.push(super::qwen4_arena::pending(
            launch(wide16, (&mut *device, codes, *scales, &x, &mut qkv)).submit(),
        ));
        return Ok(());
    }
    let qkv: &mut Rows<Wide> = &mut tensor(qkv_b)?;
    match wqkv {
        WideWeight::Bf16(wqkv) => work.push(super::qwen4_arena::pending(
            launch(
                gdn_front_rows,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    (wqkv, wz, wab),
                    input,
                    gates,
                    (qkv, z, ab),
                ),
            )
            .submit(),
        )),
        WideWeight::Fp8(codes, scales) => work.push(super::qwen4_arena::pending(
            launch(
                gdn_front_rows8,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    (codes, scales, wz, wab),
                    input,
                    gates,
                    (qkv, z, ab),
                ),
            )
            .submit(),
        )),
    }
    Ok(())
}

/// The GDN front alone on a chunk of rows (`QWEN4_ROWS_CHECK`): the same launch as
/// [`gdn_half_users`]'s front, into the same scratch, returning the four output buffers so the
/// caller can read them back. It writes nothing else; the caller finishes `work` and compares.
pub fn gdn_front_rows8_check(
    device: &mut Device,
    parts: &GdnParts<'_>,
    offsets: &Rows<Wide>,
    input: &StreamRows,
    scratch: &GdnScratch,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<(HbmBuffer, HbmBuffer, HbmBuffer, HbmBuffer)> {
    // The projected rows from row 3 of `ext`, as `gdn_half_users` aliases them.
    let ext = scratch.ext.alias(..).map_err(other)?;
    let qkv_b = ext.alias(3 * 16384..).map_err(other)?;
    let (gates_b, z_b, ab_b) = (
        scratch.gates.alias(..).map_err(other)?,
        scratch.z.alias(..).map_err(other)?,
        scratch.ab.alias(..).map_err(other)?,
    );
    let mut gates: Rows<Gates> = tensor(&gates_b)?;
    let mut z: Rows<Half> = tensor(&z_b)?;
    let mut ab: Rows<Experts> = tensor(&ab_b)?;
    gdn_front_rows_launch(
        device,
        parts,
        offsets,
        input,
        &mut gates,
        (&qkv_b, &scratch.x),
        (&mut z, &mut ab),
        work,
    )?;
    Ok((gates_b, qkv_b, z_b, ab_b))
}

/// An attention layer's chunk front: the hyper-connection read, then `q`, `k`, `v` and the packed
/// QSA index projection of every row.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
) {
    attn_front_rows_body(
        device,
        offsets,
        mixer,
        (wq, wk, wv),
        windex,
        input,
        gates,
        (q, k, v),
        index,
        None,
    );
}

/// [`attn_front_rows`] that also saves the exact attention-input rows for `QWEN4_INDEX_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows_checked(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
    index_input: &mut Rows<Hidden>,
) {
    attn_front_rows_body(
        device,
        offsets,
        mixer,
        (wq, wk, wv),
        windex,
        input,
        gates,
        (q, k, v),
        index,
        Some(index_input),
    );
}

#[allow(clippy::too_many_arguments)]
fn attn_front_rows_body(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
    mut index_input: Option<&mut Rows<Hidden>>,
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    if let Some(output) = index_input.as_deref_mut() {
        mixed
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel_into(device, wq, &mixed_panel, q);
    let kv = project_pair(device, (wk, wv), &mixed_panel);
    store_panel_rows(device, &panel_first(&kv), k.view_mut());
    store_panel_rows(device, &panel_second(&kv), v.view_mut());
    let projected = project(device, windex, &mixed);
    projected
        .view()
        .to_hbm_view(&mut device.tdma, index.view_mut());
}

#[allow(clippy::too_many_arguments)]
fn attn_front_rows_body8(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
    mut index_input: Option<&mut Rows<Hidden>>,
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    if let Some(output) = index_input.as_deref_mut() {
        mixed
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_panel8_into(device, wq_c, wq_s, &mixed_panel, q);
    let kv = project_pair(device, (wk, wv), &mixed_panel);
    store_panel_rows(device, &panel_first(&kv), k.view_mut());
    store_panel_rows(device, &panel_second(&kv), v.view_mut());
    let projected = project(device, windex, &mixed);
    projected
        .view()
        .to_hbm_view(&mut device.tdma, index.view_mut());
}

/// An attention layer's chunk front with the q projection in block FP8.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows8(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
) {
    attn_front_rows_body8(
        device,
        offsets,
        mixer,
        (wq_c, wq_s, wk, wv),
        windex,
        input,
        gates,
        (q, k, v),
        index,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
fn attn_front_rows_body8_sw(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
    mut index_input: Option<&mut Rows<Hidden>>,
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_up(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    if let Some(output) = index_input.as_deref_mut() {
        mixed
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }
    let landed: FInRows<Hidden, Wide> = land_hidden(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    project_landed8_into(device, wq_c, wq_s, &landed, q);
    // SAFETY: both projections tile their inputs alike.
    let landed: FInRows<Hidden, KeyValue> = unsafe { landed.reshape() };
    let kv = project_narrow_pair(device, (wk, wv), &landed);
    store_panel_rows(device, &panel_first(&kv), k.view_mut());
    store_panel_rows(device, &panel_second(&kv), v.view_mut());
    let projected = project(device, windex, &mixed);
    projected
        .view()
        .to_hbm_view(&mut device.tdma, index.view_mut());
}

/// [`attn_front_rows8`] with the low-rank and the mixed rows copied by the switch.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows8_sw(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
) {
    attn_front_rows_body8_sw(
        device,
        offsets,
        mixer,
        (wq_c, wq_s, wk, wv),
        windex,
        input,
        gates,
        (q, k, v),
        index,
        None,
    );
}

/// [`attn_front_rows8_sw`] over four chunks (innergate, the `gdn_front_rows_dm_x4` pattern): each
/// weight loads once for the 512 rows, the front half's rows stay on the chip ([`front_low_dm`],
/// [`front_mixed_dm`]), and each chunk's mixed rows land once for the projections. Same arithmetic a
/// chunk.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows8_sw_x4(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    inputs: (&StreamRows, &StreamRows, &StreamRows, &StreamRows),
    gates: (&mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>, &mut Rows<Gates>),
    q: (
        &mut Rows<Wide>,
        &mut Rows<Wide>,
        &mut Rows<Wide>,
        &mut Rows<Wide>,
    ),
    k: (
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
    ),
    v: (
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
    ),
    index: (
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
        &mut Rows<IndexPadded>,
    ),
) {
    let (down, up, inject) = mixer;
    let down: FWeight<Wide, Rank> = down.to_dm(&mut device.tdma);
    let inject: FWeight<Wide, Gates> = inject.to_dm(&mut device.tdma);
    let up = load_up_turned(device, up);
    let (n0, low0) = front_low_dm(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low_dm(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low_dm(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low_dm(device, offsets, (&down, &inject), inputs.3, gates.3);
    let l0 = front_mixed_dm::<Wide>(device, &up, n0, &low0, None);
    let l1 = front_mixed_dm::<Wide>(device, &up, n1, &low1, None);
    let l2 = front_mixed_dm::<Wide>(device, &up, n2, &low2, None);
    let l3 = front_mixed_dm::<Wide>(device, &up, n3, &low3, None);
    let slab = dense8_slab(device, wq_c, wq_s);
    contract_landed_into(device, &slab, &l0, q.0);
    contract_landed_into(device, &slab, &l1, q.1);
    contract_landed_into(device, &slab, &l2, q.2);
    contract_landed_into(device, &slab, &l3, q.3);
    let kv_slab = narrow_pair_slab(device, (wk, wv));
    // SAFETY: the three projections tile their inputs alike, so the landed rows have one physical layout.
    let l0: FInRows<Hidden, KeyValue> = unsafe { l0.reshape() };
    let l1: FInRows<Hidden, KeyValue> = unsafe { l1.reshape() };
    let l2: FInRows<Hidden, KeyValue> = unsafe { l2.reshape() };
    let l3: FInRows<Hidden, KeyValue> = unsafe { l3.reshape() };
    let mut kv0: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_slab, &l0, &mut kv0);
    store_panel_rows(device, &panel_first(&kv0), k.0.view_mut());
    store_panel_rows(device, &panel_second(&kv0), v.0.view_mut());
    let mut kv1: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_slab, &l1, &mut kv1);
    store_panel_rows(device, &panel_first(&kv1), k.1.view_mut());
    store_panel_rows(device, &panel_second(&kv1), v.1.view_mut());
    let mut kv2: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_slab, &l2, &mut kv2);
    store_panel_rows(device, &panel_first(&kv2), k.2.view_mut());
    store_panel_rows(device, &panel_second(&kv2), v.2.view_mut());
    let mut kv3: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &kv_slab, &l3, &mut kv3);
    store_panel_rows(device, &panel_first(&kv3), k.3.view_mut());
    store_panel_rows(device, &panel_second(&kv3), v.3.view_mut());
    let windex: FWeight<Hidden, IndexPadded> = windex.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let l0: FInRows<Hidden, IndexPadded> = unsafe { l0.reshape() };
    let l1: FInRows<Hidden, IndexPadded> = unsafe { l1.reshape() };
    let l2: FInRows<Hidden, IndexPadded> = unsafe { l2.reshape() };
    let l3: FInRows<Hidden, IndexPadded> = unsafe { l3.reshape() };
    let mut idx0: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &windex, &l0, &mut idx0);
    store_panel_rows(device, &idx0, index.0.view_mut());
    let mut idx1: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &windex, &l1, &mut idx1);
    store_panel_rows(device, &idx1, index.1.view_mut());
    let mut idx2: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &windex, &l2, &mut idx2);
    store_panel_rows(device, &idx2, index.2.view_mut());
    let mut idx3: Panel<IndexPadded, FrontKeptOutputs<Hidden, IndexPadded>> = HbmTensor::new();
    contract_landed_into(device, &windex, &l3, &mut idx3);
    store_panel_rows(device, &idx3, index.3.view_mut());
}

/// [`attn_front_rows8`] that also saves the exact attention-input rows for `QWEN4_INDEX_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows_checked8(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq_c, wq_s, wk, wv): (
        &Dense8<Hidden, Wide>,
        &Dense8Scales<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
    index: &mut Rows<IndexPadded>,
    index_input: &mut Rows<Hidden>,
) {
    attn_front_rows_body8(
        device,
        offsets,
        mixer,
        (wq_c, wq_s, wk, wv),
        windex,
        input,
        gates,
        (q, k, v),
        index,
        Some(index_input),
    );
}

/// The original HBM-round-tripping front, retained for `QWEN4_FRONTS_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows_ref(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wq, wk, wv): (
        &Dense<Hidden, Wide>,
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
    ),
    input: &StreamRows,
    gates: &mut Rows<Gates>,
    (q, k, v): (&mut Rows<Wide>, &mut Rows<Narrow>, &mut Rows<Narrow>),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let x = hc_mix_rows_tail(device, down, up, &normed);
    let g = hc_gates_rows(device, inject, &normed);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    let o = project(device, wq, &x);
    o.view().to_hbm_view(&mut device.tdma, q.view_mut());
    let o = project(device, wk, &x);
    o.view().to_hbm_view(&mut device.tdma, k.view_mut());
    let o = project(device, wv, &x);
    o.view().to_hbm_view(&mut device.tdma, v.view_mut());
}

/// A mixer's chunk back from its gated core rows: the output projection and the inject.
#[device(chip = 1)]
pub fn out_inject_rows(
    device: &mut Device,
    core: &Rows<Half>,
    out: &Dense<Half, Hidden>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let y = project_back(device, out, core);
    let input = load_inject(device, h, &y, gates);
    inject_quarters(device, h, &input.0, &input.1, &input.2);
}

/// One chunk's outputs of [`attn_fronts4`].
struct AttnFront {
    q: HbmBuffer,
    k: HbmBuffer,
    v: HbmBuffer,
    index: HbmBuffer,
    gates: HbmBuffer,
}

impl AttnFront {
    fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            q: buffer(device, 128 * 8192 * 2)?,
            k: buffer(device, 128 * 512 * 2)?,
            v: buffer(device, 128 * 512 * 2)?,
            index: buffer(device, 128 * IndexPadded::SIZE * 2)?,
            gates: buffer(device, 128 * Gates::SIZE * 2)?,
        })
    }
}

/// Whether [`attn_fronts4`] can run a layer's fronts (`QWEN4_ATTN_FRONT4=0` = off).
pub fn attn_fronts4_on(parts: &AttnParts<'_>) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("QWEN4_ATTN_FRONT4").map_or(true, |v| v != "0")
            && ["QWEN4_INDEX_CHECK", "QWEN4_FRONTS_CHECK"]
                .iter()
                .all(|name| std::env::var_os(name).is_none())
    });
    on && rows_by_switch() && matches!(parts.inputs.0, WideWeight::Fp8(..))
}

/// Queues one chunk's front into `out`.
fn attn_front_one(
    device: &mut Device,
    parts: &AttnParts<'_>,
    offsets: &Rows<Wide>,
    input: &StreamRows,
    out: &AttnFront,
) -> io::Result<super::qwen4_arena::Pending> {
    let (WideWeight::Fp8(codes, scales), wk, wv) = parts.inputs else {
        return Err(io::Error::other("a front ahead takes the FP8 q projection"));
    };
    let mut gates: Rows<Gates> = tensor(&out.gates)?;
    let (mut q, mut k, mut v): (Rows<Wide>, Rows<Narrow>, Rows<Narrow>) =
        (tensor(&out.q)?, tensor(&out.k)?, tensor(&out.v)?);
    let mut index: Rows<IndexPadded> = tensor(&out.index)?;
    Ok(super::qwen4_arena::pending(
        launch(
            attn_front_rows8_sw,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wk, wv),
                parts.index,
                input,
                &mut gates,
                (&mut q, &mut k, &mut v),
                &mut index,
            ),
        )
        .submit(),
    ))
}

/// Queues the fronts of four chunks in one launch, into set `set` of the outputs; chunk `c` of them then runs
/// [`attn_half`] with `front` `Some(4 * set + c)`.
pub fn attn_fronts4(
    device: &mut Device,
    parts: &AttnParts<'_>,
    offsets: &Rows<Wide>,
    inputs: &[StreamRows],
    consts: &AttnConsts,
    set: usize,
) -> io::Result<super::qwen4_arena::Pending> {
    let (WideWeight::Fp8(codes, scales), wk, wv) = parts.inputs else {
        return Err(io::Error::other("four fronts take the FP8 q projection"));
    };
    let [s0, s1, s2, s3] = &consts.fronts4[set * 4..set * 4 + 4] else {
        return Err(io::Error::other("four fronts take four outputs"));
    };
    let mut g: [Rows<Gates>; 4] = [tensor(&s0.gates)?, tensor(&s1.gates)?, tensor(&s2.gates)?, tensor(&s3.gates)?];
    let mut q: [Rows<Wide>; 4] = [tensor(&s0.q)?, tensor(&s1.q)?, tensor(&s2.q)?, tensor(&s3.q)?];
    let mut k: [Rows<Narrow>; 4] = [tensor(&s0.k)?, tensor(&s1.k)?, tensor(&s2.k)?, tensor(&s3.k)?];
    let mut v: [Rows<Narrow>; 4] = [tensor(&s0.v)?, tensor(&s1.v)?, tensor(&s2.v)?, tensor(&s3.v)?];
    let mut x: [Rows<IndexPadded>; 4] =
        [tensor(&s0.index)?, tensor(&s1.index)?, tensor(&s2.index)?, tensor(&s3.index)?];
    let ([g0, g1, g2, g3], [q0, q1, q2, q3]) = (&mut g, &mut q);
    let ([k0, k1, k2, k3], [v0, v1, v2, v3]) = (&mut k, &mut v);
    let [x0, x1, x2, x3] = &mut x;
    Ok(super::qwen4_arena::pending(
        if super::qwen4_front_lap::rest_lap() {
        launch(
            super::qwen4_front_lap::attn_front_rows8_lap_x4,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wk, wv),
                parts.index,
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (k0, k1, k2, k3),
                (v0, v1, v2, v3),
                (x0, x1, x2, x3),
            ),
        )
        .submit()
        } else {
        launch(
            attn_front_rows8_sw_x4,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wk, wv),
                parts.index,
                (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                (g0, g1, g2, g3),
                (q0, q1, q2, q3),
                (k0, k1, k2, k3),
                (v0, v1, v2, v3),
                (x0, x1, x2, x3),
            ),
        )
        .submit()
        },
    ))
}

/// Attention's row buffers, shared by every chunk and layer.
pub struct AttnScratch {
    q: HbmBuffer,
    k: HbmBuffer,
    v: HbmBuffer,
    keys: HbmBuffer,
    values: HbmBuffer,
    attended: HbmBuffer,
    core: HbmBuffer,
    index: HbmBuffer,
    queries: HbmBuffer,
    gates: HbmBuffer,
    split_q: HbmBuffer,
    split_raw: HbmBuffer,
    index_controls: Vec<(HbmBuffer, HbmBuffer, HbmBuffer)>,
    union: tokio::sync::Mutex<super::qwen4_union_attn::UnionScratch>,
}

impl AttnScratch {
    fn new(device: &mut Device) -> io::Result<Self> {
        let mut index_controls = Vec::with_capacity(BATCH_CHUNKS);
        for _ in 0..BATCH_CHUNKS {
            index_controls.push((
                buffer(device, super::qwen4_indexer::PageOffsets::size())?,
                buffer(device, 128 * 4)?,
                buffer(device, 128 * 4)?,
            ));
        }
        Ok(Self {
            q: buffer(device, 128 * 8192 * 2)?,
            k: buffer(device, 128 * 512 * 2)?,
            v: buffer(device, 128 * 512 * 2)?,
            keys: buffer(device, super::qwen4_attn::CacheChunk::size())?,
            values: buffer(device, super::qwen4_attn::CacheChunk::size())?,
            attended: buffer(device, 128 * 4096 * 2)?,
            core: buffer(device, 128 * 4096 * 2)?,
            index: buffer(device, 128 * IndexPadded::SIZE * 2)?,
            queries: buffer(device, 128 * 16384)?,
            gates: buffer(device, 128 * Gates::SIZE * 2)?,
            split_q: buffer(device, super::qwen4_indexer::SplitQueryRows::size())?,
            split_raw: buffer(device, super::qwen4_indexer::SplitRawRows::size())?,
            index_controls,
            union: tokio::sync::Mutex::new(super::qwen4_union_attn::UnionScratch::new(device)?),
        })
    }
}

/// An attention layer's weights for a chunk.
/// The chunk attention's constant operands, uploaded once and shared by every chunk and layer.
pub struct AttnConsts {
    scratch: [AttnScratch; 2],
    /// The front outputs of two groups of four chunks, for [`attn_fronts4`].
    fronts4: [AttnFront; 8],
    starts: Vec<usize>,
    angles_valid: bool,
    identity: super::qwen4_chunk_attn::Identity,
    zeros: super::qwen4_chunk_attn::Zeros,
    zeros_d: super::qwen4_chunk_attn::ZerosD,
    /// Causal biases by chunk start, uploaded once a pass and shared by every attention layer.
    biases: Vec<(usize, super::qwen4_chunk_attn::ChunkBias)>,
    /// Rotary tables (q cos, q sin, k cos, k sin) by chunk start, the same for every attention layer.
    angles: Vec<(usize, [HbmBuffer; 4])>,
    /// Indexer query, block-start and per-row block-start tables by chunk start.
    index: Vec<(usize, [HbmBuffer; 6])>,
    /// Reused key and value windows gathered from the pool.
    window: (HbmBuffer, HbmBuffer),
    /// Per-row pooled decode tables and biases by chunk start, for `QWEN4_ATTN_PER_ROW`.
    decode: Vec<(usize, HbmBuffer, HbmBuffer)>,
    /// The chunk start each place's bias, rotary tables and indexer tables hold: they depend on nothing else, so a
    /// batch writes only those that differ from the batch before ([`batch_reuse`]).
    held: [[Option<usize>; BATCH_CHUNKS]; 3],
}

/// `QWEN4_BATCH_REUSE=0`: every batch rebuilds all its tables, and its embeddings pass through FP32.
pub fn batch_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BATCH_REUSE").map_or(true, |v| v != "0"))
}

/// The places of `starts` that `held` does not hold yet, which it then forgets until they are written.
fn stale(starts: &[usize], held: &mut [Option<usize>; BATCH_CHUNKS]) -> Vec<(usize, usize)> {
    let reuse = batch_reuse();
    let places: Vec<(usize, usize)> = (starts.iter().copied().enumerate())
        .filter(|&(place, at)| !reuse || held[place] != Some(at))
        .collect();
    for &(place, _) in &places {
        held[place] = None;
    }
    places
}

/// The rotary tables of the 128 rows from `start`, as `attn_half` lays them out: per row, every
/// head's 32 cos (or sin) values, FP32 rounded through BF16.
fn chunk_angles(start: usize, rotary: &[f32]) -> [Vec<u8>; 4] {
    row_angles(start..start + 128, rotary)
}

/// The rotary tables (query cos and sin, key cos and sin) of rows at `positions`.
pub fn row_angles(positions: impl Iterator<Item = usize>, rotary: &[f32]) -> [Vec<u8>; 4] {
    const ROW: usize = 32 * 4;
    let rows = positions.size_hint().0;
    let [mut q_cos, mut q_sin] = [(); 2].map(|_| Vec::with_capacity(rows * 16 * ROW));
    let [mut k_cos, mut k_sin] = [(); 2].map(|_| Vec::with_capacity(rows * 2 * ROW));
    for position in positions {
        let position = position as f32;
        let (mut cos, mut sin) = ([0u8; ROW], [0u8; ROW]);
        for (i, (c, s)) in cos.chunks_exact_mut(4).zip(sin.chunks_exact_mut(4)).enumerate() {
            let angle = position * rotary[i];
            c.copy_from_slice(&round(angle.cos()).to_le_bytes());
            s.copy_from_slice(&round(angle.sin()).to_le_bytes());
        }
        for (out, row, heads) in [
            (&mut q_cos, &cos, 16),
            (&mut q_sin, &sin, 16),
            (&mut k_cos, &cos, 2),
            (&mut k_sin, &sin, 2),
        ] {
            for _ in 0..heads {
                out.extend_from_slice(row);
            }
        }
    }
    [q_cos, q_sin, k_cos, k_sin]
}

/// The causal bias of the 128 rows from `start`: 0 up to each row's own position, -1e30 after.
fn chunk_bias(start: usize) -> Vec<bf16> {
    use super::qwen4_attn::POSITIONS;
    let mut bias = vec![bf16::from_f32(0.0); 128 * POSITIONS];
    let masked = bf16::from_f32(-1e30);
    for r in 0..128 {
        let from = (start + r + 1).min(POSITIONS);
        bias[r * POSITIONS + from..(r + 1) * POSITIONS].fill(masked);
    }
    bias
}

impl AttnConsts {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let mut eye = vec![bf16::from_f32(0.0); 256 * 256];
        for i in 0..256 {
            eye[i * 257] = bf16::from_f32(1.0);
        }
        let window = {
            let bytes = super::qwen4_attn::Cache::size();
            (buffer(device, bytes)?, buffer(device, bytes)?)
        };
        let mut c = Self {
            scratch: [AttnScratch::new(device)?, AttnScratch::new(device)?],
            fronts4: [
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
                AttnFront::new(device)?,
            ],
            starts: Vec::new(),
            angles_valid: false,
            identity: upload(device, eye).await?,
            zeros: upload_f32(device, vec![0f32; super::qwen4_attn::POSITIONS]).await?,
            zeros_d: upload_f32(device, vec![0f32; 256]).await?,
            biases: Vec::with_capacity(BATCH_CHUNKS),
            angles: Vec::with_capacity(BATCH_CHUNKS),
            index: Vec::with_capacity(BATCH_CHUNKS),
            window,
            decode: Vec::with_capacity(BATCH_CHUNKS),
            held: [[None; BATCH_CHUNKS]; 3],
        };
        let index_sizes = [65_536, 65_536, 4_096, 4_096, 16_384, 16_384];
        for _ in 0..BATCH_CHUNKS {
            c.biases.push((
                0,
                upload(device, vec![bf16::from_bits(0); 128 * 2048]).await?,
            ));
            c.angles.push((
                0,
                [
                    buffer(device, 128 * 16 * 32 * 4)?,
                    buffer(device, 128 * 16 * 32 * 4)?,
                    buffer(device, 128 * 2 * 32 * 4)?,
                    buffer(device, 128 * 2 * 32 * 4)?,
                ],
            ));
            let mut tables = Vec::with_capacity(6);
            for bytes in index_sizes {
                tables.push(buffer(device, bytes)?);
            }
            c.index
                .push((0, tables.try_into().expect("six indexer angle tables")));
            c.decode.push((
                0,
                buffer(device, 128 * super::qwen4_kvattn_decode::Table::size())?,
                buffer(device, 128 * super::qwen4_kvattn_decode::Bias::size())?,
            ));
        }
        Ok(c)
    }

    /// Also the rotary tables of every chunk with a bias, in one transfer.
    pub async fn add_angles(&mut self, device: &mut Device, rotary: &[f32]) -> io::Result<()> {
        use rayon::prelude::*;
        let places = stale(&self.starts, &mut self.held[1]);
        if places.is_empty() {
            self.angles_valid = true;
            return Ok(());
        }
        let tables: Vec<[Vec<u8>; 4]> = super::qwen4_union_attn::host_pool()
            .install(|| places.par_iter().map(|&(_, at)| chunk_angles(at, rotary)).collect());
        let mut slices = Vec::new();
        for &(place, _) in &places {
            for buffer in &self.angles[place].1 {
                slices.push(buffer.alias(..).map_err(other)?);
            }
        }
        let pairs = tables
            .iter()
            .flat_map(|t| t.iter())
            .zip(slices.iter_mut())
            .map(|(b, s)| Ok((b.as_slice(), s.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        for (place, at) in places {
            self.held[1][place] = Some(at);
        }
        self.angles_valid = true;
        Ok(())
    }

    /// Uploads every chunk's indexer angle tables once, for all attention layers to share.
    async fn add_index_angles(&mut self, device: &mut Device, rotary: &[f32]) -> io::Result<()> {
        use rayon::prelude::*;
        let places = stale(&self.starts, &mut self.held[2]);
        if places.is_empty() {
            return Ok(());
        }
        let tables: Vec<[Vec<u8>; 6]> = super::qwen4_union_attn::host_pool().install(|| {
            (places.par_iter())
                .map(|&(_, at)| {
                    index_angles(at, rotary)
                        .map(|values| values.iter().flat_map(|v| v.to_le_bytes()).collect())
                })
                .collect()
        });
        let bytes: Vec<&Vec<u8>> = tables.iter().flatten().collect();
        let mut slices = Vec::new();
        for &(place, _) in &places {
            for buffer in &self.index[place].1 {
                slices.push(buffer.alias(..).map_err(other)?);
            }
        }
        let pairs = bytes
            .iter()
            .zip(slices.iter_mut())
            .map(|(bytes, slice)| Ok((bytes.as_slice(), slice.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        for (place, at) in places {
            self.held[2][place] = Some(at);
        }
        Ok(())
    }

    /// Also the biases and per-row decode operands of the chunks of `runs`, one `(slot, start,
    /// chunks)` per sequence.
    pub async fn with_biases(
        device: &mut Device,
        pool: &KvPool,
        runs: &[(usize, usize, usize)],
        rotary: &[f32],
    ) -> io::Result<Self> {
        let mut c = Self::new(device).await?;
        c.update(device, pool, runs, rotary).await?;
        Ok(c)
    }

    /// Rewrites a resident chunk set's position-dependent operands without allocating device storage.
    /// `starts` is the flat list of every run's chunk starts; the tables it picks depend only on a
    /// chunk's start, so two chunks with equal starts share them.
    pub async fn update(
        &mut self,
        device: &mut Device,
        pool: &KvPool,
        runs: &[(usize, usize, usize)],
        rotary: &[f32],
    ) -> io::Result<()> {
        let chunks: usize = runs.iter().map(|&(_, _, n)| n).sum();
        if chunks == 0 || chunks > BATCH_CHUNKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("attention constants hold 1 to {BATCH_CHUNKS} chunks"),
            ));
        }
        self.starts = runs
            .iter()
            .flat_map(|&(_, start, n)| (0..n).map(move |chunk| start + chunk * 128))
            .collect();
        self.angles_valid = false;
        for (chunk, &at) in self.starts.iter().enumerate() {
            self.biases[chunk].0 = at;
            self.angles[chunk].0 = at;
            self.index[chunk].0 = at;
            self.decode[chunk].0 = at;
        }
        // Only chunks within the dense window read their bias (`full_chunk` in `attn_half`).
        for (place, at) in stale(&self.starts, &mut self.held[0]) {
            if at <= super::qwen4_attn::POSITIONS - 128 {
                write_into(device, chunk_bias(at), &mut self.biases[place].1).await?;
                self.held[0][place] = Some(at);
            }
        }
        if std::env::var_os("QWEN4_ATTN_PER_ROW").is_some() {
            if runs.len() != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the per-row attention path holds one run",
                ));
            }
            let &(slot, start, chunks) = &runs[0];
            self.add_decode(device, pool, slot, start, chunks).await?;
        }
        self.add_index_angles(device, rotary).await
    }

    /// Uploads every row's decode table and bias once for all attention layers of this prefill pass.
    async fn add_decode(
        &mut self,
        device: &mut Device,
        pool: &KvPool,
        slot: usize,
        start: usize,
        chunks: usize,
    ) -> io::Result<()> {
        use super::{qwen4_kvattn_decode as kd, qwen4_kvpool as kp};
        let page_table = pool.table(slot)?;
        for chunk in 0..chunks {
            let at = start + chunk * 128;
            let mut tables = Vec::with_capacity(128 * kd::Table::size());
            let mut biases = Vec::with_capacity(128 * kd::Bias::size());
            for row in 0..128 {
                let position = at + row;
                let listed = (position + 1) / kp::QSA_BLOCK;
                if listed <= kp::PICKED {
                    let entries = kp::dense_entries(page_table, position);
                    tables.extend(
                        kd::decode_table(&entries)
                            .into_iter()
                            .flat_map(i32::to_le_bytes),
                    );
                    biases.extend(
                        kd::decode_bias(&kp::dense_bias(position, listed))
                            .into_iter()
                            .flat_map(f32::to_le_bytes),
                    );
                } else {
                    tables.resize(tables.len() + kd::Table::size(), 0);
                    biases.resize(biases.len() + kd::Bias::size(), 0);
                }
            }
            let (_, table, bias) = &self.decode[chunk];
            let (mut table_place, mut bias_place) = (
                table.alias(..).map_err(other)?,
                bias.alias(..).map_err(other)?,
            );
            device
                .pdma
                .to_hbm(vec![
                    (
                        tables.as_slice(),
                        table_place.slice_mut(0, ..).map_err(other)?,
                    ),
                    (
                        biases.as_slice(),
                        bias_place.slice_mut(0, ..).map_err(other)?,
                    ),
                ])
                .await
                .map_err(other)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct AttnParts<'a> {
    pub offset: &'a Row<Wide>,
    pub mixer: (
        &'a Dense<Wide, Rank>,
        &'a Dense<Rank, Wide>,
        &'a Dense<Wide, Gates>,
    ),
    pub inputs: (
        WideWeight<'a>,
        &'a Dense<Hidden, Narrow>,
        &'a Dense<Hidden, Narrow>,
    ),
    pub index: &'a Dense<Hidden, IndexPadded>,
    pub index_norms: &'a super::qwen4_indexer::IndexerWeights,
    pub q_norm: &'a super::qwen4_rope::NormRows<super::qwen4_rope::Qh>,
    pub k_norm: &'a super::qwen4_rope::NormRows<super::qwen4_rope::Kh>,
    /// The rotary frequencies (32).
    pub rotary: &'a [f32],
    pub out: &'a Dense<Half, Hidden>,
}

/// Query, block-start and per-row block-start angles for one chunk, all FP32 holding BF16 values.
fn index_angles(start: usize, rotary: &[f32]) -> [Vec<f32>; 6] {
    let at = |position: usize| {
        (0..32)
            .map(|i| {
                let angle = position as f32 * rotary[i];
                (round(angle.cos()), round(angle.sin()))
            })
            .collect::<(Vec<_>, Vec<_>)>()
    };
    let (mut q_cos, mut q_sin) = (Vec::new(), Vec::new());
    let (mut row_k_cos, mut row_k_sin) = (Vec::new(), Vec::new());
    for row in 0..128 {
        let (cos, sin) = at(start + row);
        for _ in 0..4 {
            q_cos.extend_from_slice(&cos);
            q_sin.extend_from_slice(&sin);
        }
        let (cos, sin) = at((start + row) / 4 * 4);
        row_k_cos.extend_from_slice(&cos);
        row_k_sin.extend_from_slice(&sin);
    }
    let (mut k_cos, mut k_sin) = (Vec::new(), Vec::new());
    for block in 0..32 {
        let (cos, sin) = at(start + block * 4);
        k_cos.extend_from_slice(&cos);
        k_sin.extend_from_slice(&sin);
    }
    [q_cos, q_sin, k_cos, k_sin, row_k_cos, row_k_sin]
}

/// `QWEN4_ATTN_JOIN=0`: a dense attention chunk's eight launches; else one, unless a switch asks for one of the eight in
/// another form or on its own. Read once.
fn attn_join() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let zero = |v: &str| std::env::var(v).is_ok_and(|v| v == "0");
        !zero("QWEN4_ATTN_JOIN")
            && !zero("QWEN4_ATTN_CHUNK_V2")
            && [
                "QWEN4_PROLOGUE_PER_ROW",
                "QWEN4_PROLOGUE_CHECK",
                "QWEN4_PROLOGUE_GROUPS",
                "QWEN4_ATTN_SPLIT",
                "QWEN4_ATTN_CHECK",
                "QWEN4_ATTN_REF",
                "QWEN4_GATE_PER_ROW",
                "QWEN4_GATE_CHECK",
                "QWEN4_GATE_HEAD_SLICES",
            ]
            .iter()
            .all(|v| std::env::var_os(v).is_none())
    })
}

/// Submits QSA prep after the chunk front. Page-aligned chunks do not touch the ring: their end is
/// four-aligned, so the next row starts a fresh ring slot and overwrites all four rows before a key
/// completes. Other chunks run row prep, both for partial blocks and for block groups that cross
/// physical pages, and retain their partial block in the ring.
async fn submit_index_chunk(
    device: &mut Device,
    parts: &AttnParts<'_>,
    pool: &KvPool,
    slot: usize,
    layer: usize,
    start: usize,
    place: usize,
    state: &super::qwen4_indexer::IndexSlot,
    scratch: &AttnScratch,
    projected: &super::qwen4_indexer::ProjectedRows,
    angles: &[HbmBuffer; 6],
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    use super::qwen4_indexer as ix;
    // One control per run of a multi-run batch: the page offsets it holds are this slot's, and two
    // runs at the same start must not overwrite each other's before the queued launches read them.
    let control = &scratch.index_controls[place];
    let q_cos: ix::AngleRows = tensor(&angles[0])?;
    let q_sin: ix::AngleRows = tensor(&angles[1])?;
    let mut query: ix::QueryChunk = tensor(&state.query)?;
    if start % super::qwen4_kvpool::PAGE_TOKENS == 0 {
        let k_cos: ix::BlockAngles = tensor(&angles[2])?;
        let k_sin: ix::BlockAngles = tensor(&angles[3])?;
        let mut offsets: ix::PageOffsets = tensor(&control.0)?;
        write_into(
            device,
            pool.block_key_chunk_offsets(slot, start)?,
            &mut offsets,
        )
        .await?;
        let mut split_q: ix::SplitQueryRows = tensor(&scratch.split_q)?;
        let mut split_raw: ix::SplitRawRows = tensor(&scratch.split_raw)?;
        work.push(super::qwen4_arena::pending(
            launch(
                ix::split_index_chunk,
                (&mut *device, projected, &mut split_q, &mut split_raw),
            )
            .submit(),
        ));
        // SAFETY: the split allocations are contiguous and have exactly the prep input sizes.
        let q: ix::QueryRows = unsafe { split_q.view().alias() };
        let raw_k: ix::RawKeyRows = unsafe { split_raw.view().alias() };
        let mut block_key_pool = pool.block_key_writer(layer)?;
        work.push(super::qwen4_arena::pending(
            launch(
                ix::index_prep_chunk,
                (
                    &mut *device,
                    &q,
                    &raw_k,
                    parts.index_norms.q_norm(),
                    parts.index_norms.k_norm(),
                    &q_cos,
                    &q_sin,
                    &k_cos,
                    &k_sin,
                    &offsets,
                    &mut query,
                    &mut *block_key_pool,
                ),
            )
            .submit(),
        ));
        return Ok(());
    }

    let q_cos = &angles[0];
    let q_sin = &angles[1];
    let row_k_cos = &angles[4];
    let row_k_sin = &angles[5];
    let positions: Vec<i32> = (0..128).map(|row| ((start + row) % 4) as i32).collect();
    let offsets: Vec<i32> = (0..128)
        .map(|row| {
            let position = start + row;
            if position % 4 == 3 {
                pool.table(slot)
                    .map(|table| table.block_key_offset(position / 4))
            } else {
                Ok(pool.block_key_sink_offset())
            }
        })
        .collect::<io::Result<_>>()?;
    let mut ring: HbmTensor<i32, Chip, m![Chunk]> = tensor(&control.1)?;
    write_into(device, positions, &mut ring).await?;
    let mut keys: HbmTensor<i32, Chip, m![Chunk]> = tensor(&control.2)?;
    write_into(device, offsets, &mut keys).await?;
    let ring_slots = ring.into_buffer();
    let key_offsets = keys.into_buffer();
    // SAFETY: the row launches hold read-only aliases of the live projection allocation.
    let projected: ix::ProjectedRows = unsafe { projected.view().alias() };
    let projected = projected.into_buffer();
    let mut block_key_pool = pool.block_key_writer(layer)?;
    for row in 0..128 {
        let at = |buffer: &HbmBuffer, at: usize, bytes: usize| {
            buffer.alias(at..at + bytes).map_err(other)
        };
        let q: ix::QueryRow = tensor(&at(&projected, row * 2048, 1024)?)?;
        let raw_k: ix::RawKeyRow = tensor(&at(&projected, row * 2048 + 1024, 256)?)?;
        let q_cos: ix::Angles<ix::Ih> = tensor(&at(q_cos, row * 512, 512)?)?;
        let q_sin: ix::Angles<ix::Ih> = tensor(&at(q_sin, row * 512, 512)?)?;
        let k_cos: ix::Angles<ix::Kh> = tensor(&at(row_k_cos, row * 128, 128)?)?;
        let k_sin: ix::Angles<ix::Kh> = tensor(&at(row_k_sin, row * 128, 128)?)?;
        let ring_slot: ix::RingSlot = tensor(&at(&ring_slots, row * 4, 4)?)?;
        let key_offset: ix::BlockKeyOffset = tensor(&at(&key_offsets, row * 4, 4)?)?;
        let mut ring: ix::RawKeyRing = tensor(&state.ring)?;
        let mut query: ix::IndexQuery = tensor(&at(&state.query, row * 2048, 2048)?)?;
        work.push(super::qwen4_arena::pending(
            launch(
                ix::index_prep_row,
                (
                    &mut *device,
                    &q,
                    &raw_k,
                    parts.index_norms.q_norm(),
                    parts.index_norms.k_norm(),
                    &q_cos,
                    &q_sin,
                    &k_cos,
                    &k_sin,
                    &ring_slot,
                    &mut ring,
                    &key_offset,
                    &mut query,
                    &mut *block_key_pool,
                ),
            )
            .submit(),
        ));
    }
    Ok(())
}

/// Reads back layer 3's chunk inputs, weights, projection, queries and all block keys written so far.
async fn check_index_chunk(
    device: &mut Device,
    parts: &AttnParts<'_>,
    pool: &KvPool,
    slot: usize,
    start: usize,
    state: &super::qwen4_indexer::IndexSlot,
    input: &HbmBuffer,
    projected: &HbmBuffer,
) -> io::Result<()> {
    use super::qwen4_indexer as ix;
    let input = ix::read_bf16(device, input).await?;
    let projected = ix::read_bf16(device, projected).await?;
    // SAFETY: the alias keeps the padded weight's mapping and lives through the transfer.
    let weight: Dense<Hidden, IndexPadded> = unsafe { parts.index.view().alias() };
    let mut weight = weight
        .to_host::<m![IndexPadded, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    weight.truncate(640 * Hidden::SIZE);
    let (q_norm, k_norm) = parts.index_norms.download(device).await?;
    let context = format!("prefill {start}");
    ix::check_projection(&context, &input, &weight, &projected, IndexPadded::SIZE);
    let expected = state.check.lock().unwrap().chunk(
        start,
        &projected,
        IndexPadded::SIZE,
        &q_norm,
        &k_norm,
        parts.rotary,
    )?;
    let queries = ix::read_f32(device, &state.query).await?;
    ix::check_queries(&context, &queries, &expected);
    let keys = pool
        .read_block_keys(device, 0, slot, (start + 128) / 4)
        .await?;
    ix::check_keys(&context, &keys, state.check.lock().unwrap().keys());
    Ok(())
}

#[derive(Default)]
pub struct AttnPipeline {
    pending: Option<PendingSelection>,
    prepared: Option<PreparedSelection>,
    /// Launches of earlier chunks nobody has awaited yet (QWEN4_ATTN_TAIL=0: none, each chunk waits).
    tail: Vec<super::qwen4_arena::Pending>,
}

impl AttnPipeline {
    /// The launches to await after the last chunk.
    pub fn take_tail(&mut self) -> Vec<super::qwen4_arena::Pending> {
        std::mem::take(&mut self.tail)
    }
}

struct PendingSelection {
    start: usize,
    work: Vec<super::qwen4_arena::Pending>,
    index_prep: f64,
    score_submit: f64,
}

struct PreparedSelection {
    timing: super::qwen4_index_score::SelectTiming,
    index_prep: f64,
    union: Option<super::qwen4_union_attn::UnionPlan>,
    union_plan_ms: f64,
    /// The plan's first window, when it is already on the chip in the chunk's scratch.
    window0: Option<super::qwen4_union_attn::PrefetchedWindow0>,
}

/// The most windows a chunk's union attention takes (QWEN4_UNION_WINDOWS_MAX); none with QWEN4_UNION_ATTN=0.
/// 64 since 2026-12-26 (24 before): a window costs ~0.17 ms, the fallback `attend_rows128` 17 ms; a 131k
/// prompt went over 24 in 66 of 10,080 steps, the first at token 76,672.
fn union_windows_max() -> io::Result<Option<usize>> {
    if std::env::var_os("QWEN4_UNION_ATTN").as_deref() == Some(std::ffi::OsStr::new("0")) {
        return Ok(None);
    }
    let max = std::env::var("QWEN4_UNION_WINDOWS_MAX")
        .ok()
        .map(|value| {
            value.parse::<usize>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("QWEN4_UNION_WINDOWS_MAX: {error}"),
                )
            })
        })
        .transpose()?
        .unwrap_or(super::qwen4_union_attn::WINDOWS_MAX);
    Ok(Some(max))
}

async fn plan_union(
    qsa: &super::qwen4_index_score::ScoreScratch,
    pool: &KvPool,
    slot: usize,
    start: usize,
) -> io::Result<(Option<super::qwen4_union_attn::UnionPlan>, f64)> {
    let t = std::time::Instant::now();
    let union = match union_windows_max()? {
        None => None,
        Some(max) => {
            let picked = qsa.picked128().await;
            let table = pool.table(slot)?;
            Some(super::qwen4_union_attn::UnionPlan::new(start, &picked, table, max))
        }
    };
    Ok((union, t.elapsed().as_secs_f64() * 1e3))
}

#[allow(clippy::too_many_arguments)]
async fn prepare_next(
    device: &mut Device,
    parts: &AttnParts<'_>,
    pool: &KvPool,
    slot: usize,
    layer: usize,
    start: usize,
    state: &super::qwen4_indexer::IndexSlot,
    qsa: &super::qwen4_index_score::ScoreScratch,
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    consts: &AttnConsts,
    pipeline: &mut AttnPipeline,
) -> io::Result<()> {
    let scratch = &consts.scratch[(start / 128) % 2];
    let whole = |buffer: &HbmBuffer| buffer.alias(..).map_err(other);
    let index_b = whole(&scratch.index)?;
    let mut projected: Rows<IndexPadded> = tensor(&index_b)?;
    let mut gates: Rows<Gates> = tensor(&scratch.gates)?;
    let (mut q, mut k, mut v): (Rows<Wide>, Rows<Narrow>, Rows<Narrow>) = (
        tensor(&whole(&scratch.q)?)?,
        tensor(&whole(&scratch.k)?)?,
        tensor(&whole(&scratch.v)?)?,
    );
    let index_start = std::time::Instant::now();
    let mut work = Vec::new();
    let (wq, wk, wv) = parts.inputs;
    work.push(super::qwen4_arena::pending(match wq {
        WideWeight::Bf16(wq) => launch(
            attn_front_rows,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (wq, wk, wv),
                parts.index,
                &*input,
                &mut gates,
                (&mut q, &mut k, &mut v),
                &mut projected,
            ),
        )
        .submit(),
        WideWeight::Fp8(codes, scales) => if rows_by_switch() { launch(
            attn_front_rows8_sw,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wk, wv),
                parts.index,
                &*input,
                &mut gates,
                (&mut q, &mut k, &mut v),
                &mut projected,
            ),
        )
        .submit() } else { launch(
            attn_front_rows8,
            (
                &mut *device,
                offsets,
                parts.mixer,
                (codes, scales, wk, wv),
                parts.index,
                &*input,
                &mut gates,
                (&mut q, &mut k, &mut v),
                &mut projected,
            ),
        )
        .submit() },
    }));
    // SAFETY: 640 BF16 outputs a row are five adjacent 128-value heads in the same allocation.
    let packed: super::qwen4_indexer::ProjectedRows = unsafe { projected.view().alias() };
    let angles = &consts
        .index
        .iter()
        .find(|(at, _)| *at == start)
        .ok_or_else(|| io::Error::other("pipelined indexer chunk has no angle tables"))?
        .1;
    submit_index_chunk(
        device, parts, pool, slot, layer, start, (start / 128) % BATCH_CHUNKS, state, scratch,
        &packed, angles, &mut work,
    )
    .await?;
    let index_prep = index_start.elapsed().as_secs_f64() * 1e3;
    let score_start = std::time::Instant::now();
    let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
    qsa.score128(
        device,
        pool,
        slot,
        layer,
        &state.query,
        complete,
        &mut work,
    )
    .await?;
    // QSA scores read block keys, not the FP8 K/V committed by the attention prologue. Chunk c+1's
    // front, index prep and scoring are queued after chunk c's scoring, hence after every earlier
    // chunk's block-key commit; its own index prep commits its 32 blocks before its scoring. The
    // shared IndexSlot query is safe in that same order: c scoring reads it before c+1 prep writes
    // it, and c+1 scoring reads it afterwards. Alternating AttnScratch keeps the two fronts apart.
    pipeline.pending = Some(PendingSelection {
        start,
        work,
        index_prep,
        score_submit: score_start.elapsed().as_secs_f64() * 1e3,
    });
    Ok(())
}

async fn finish_next(
    device: &mut Device,
    pool: &KvPool,
    slot: usize,
    qsa: &super::qwen4_index_score::ScoreScratch,
    pipeline: &mut AttnPipeline,
) -> io::Result<()> {
    let pending = pipeline
        .pending
        .take()
        .ok_or_else(|| io::Error::other("no pipelined QSA selection"))?;
    let (selected, mut timing) = qsa
        .select128(device, pool, slot, pending.start, pending.work, false)
        .await?;
    debug_assert!(selected.scores.is_none());
    timing.scores += pending.score_submit;
    let (union, union_plan_ms) = plan_union(qsa, pool, slot, pending.start).await?;
    pipeline.prepared = Some(PreparedSelection {
        timing,
        index_prep: pending.index_prep,
        union,
        union_plan_ms,
        window0: None,
    });
    Ok(())
}

/// The chunks whose fronts and block selection run ahead together.
pub const AHEAD: usize = 4;
/// The positions [`AttnAhead`]'s score scratches cover (~33 MB each); later chunks go one at a time.
pub const AHEAD_POSITIONS: usize = 262_144;

/// One chunk of [`AttnAhead`].
pub struct AheadChunk<'a> {
    /// The KV pool's slot of the chunk's sequence, and its state in this layer.
    pub slot: usize,
    pub state: &'a super::qwen4_indexer::IndexSlot,
    pub start: usize,
    pub place: usize,
}

/// `QWEN4_QSA_AHEAD=0`: the selections of a long prompt's chunks one at a time.
pub fn qsa_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_QSA_AHEAD").map_or(true, |v| v != "0"))
}

/// An attention layer over chunks that all select blocks, [`AHEAD`] at a time: a group's fronts (one launch), index
/// preparation and scores are queued two groups ahead of its attention, and the host selects and plans its chunks at
/// once while the group before attends. No chunk's selection depends on another's attention: the scores read the
/// block keys, which the chunk's own preparation and the earlier chunks' write, queued in the chunks' order.
///
/// Two groups are in flight, so there are two sets of front outputs and score scratches. A set is written again only
/// by launches queued after the last launch that reads it, and by the host only after its scores were downloaded.
pub struct AttnAhead<'a> {
    pub parts: AttnParts<'a>,
    pub pool: &'a KvPool,
    pub layer: usize,
    pub offsets: &'a Rows<Wide>,
    pub consts: &'a AttnConsts,
    /// Two groups' score scratches.
    pub scratch: &'a [super::qwen4_index_score::ScoreScratch],
    pub chunks: Vec<AheadChunk<'a>>,
    queued: std::collections::VecDeque<Vec<PendingSelection>>,
    ready: std::collections::VecDeque<PreparedSelection>,
}

impl<'a> AttnAhead<'a> {
    pub fn new(
        parts: AttnParts<'a>,
        (pool, layer): (&'a KvPool, usize),
        offsets: &'a Rows<Wide>,
        consts: &'a AttnConsts,
        scratch: &'a [super::qwen4_index_score::ScoreScratch],
        chunks: Vec<AheadChunk<'a>>,
    ) -> Self {
        assert_eq!(scratch.len(), 2 * AHEAD);
        Self {
            parts,
            pool,
            layer,
            offsets,
            consts,
            scratch,
            chunks,
            queued: Default::default(),
            ready: Default::default(),
        }
    }

    /// Chunk `c`'s index among the front outputs and score scratches.
    pub fn at(c: usize) -> usize {
        c % (2 * AHEAD)
    }

    /// Queues group `group`'s fronts, index preparations and scores; `inputs` are the rows of its chunks.
    async fn queue(&mut self, device: &mut Device, group: usize, inputs: &[StreamRows]) -> io::Result<()> {
        let first = group * AHEAD;
        let chunks = &self.chunks[first..first + inputs.len()];
        let mut front = Vec::new();
        if inputs.len() == AHEAD {
            front.push(attn_fronts4(device, &self.parts, self.offsets, inputs, self.consts, group % 2)?);
        } else {
            for (i, input) in inputs.iter().enumerate() {
                let out = &self.consts.fronts4[Self::at(first + i)];
                front.push(attn_front_one(device, &self.parts, self.offsets, input, out)?);
            }
        }
        let mut pending = Vec::with_capacity(chunks.len());
        for (i, chunk) in chunks.iter().enumerate() {
            let at = Self::at(first + i);
            let mut work = std::mem::take(&mut front);
            let projected: Rows<IndexPadded> = tensor(&self.consts.fronts4[at].index)?;
            // SAFETY: 640 BF16 outputs a row are five adjacent 128-value heads in the same allocation.
            let packed: super::qwen4_indexer::ProjectedRows = unsafe { projected.view().alias() };
            let angles = (self.consts.index.iter())
                .find(|(start, _)| *start == chunk.start)
                .ok_or_else(|| io::Error::other("indexer chunk has no angle tables"))?;
            submit_index_chunk(
                device,
                &self.parts,
                self.pool,
                chunk.slot,
                self.layer,
                chunk.start,
                chunk.place,
                chunk.state,
                &self.consts.scratch[chunk.place % 2],
                &packed,
                &angles.1,
                &mut work,
            )
            .await?;
            let complete = (chunk.start + 128) / super::qwen4_kvpool::QSA_BLOCK;
            (self.scratch[at])
                .score128(
                    device,
                    self.pool,
                    chunk.slot,
                    self.layer,
                    &chunk.state.query,
                    complete,
                    &mut work,
                )
                .await?;
            pending.push(PendingSelection {
                start: chunk.start,
                work,
                index_prep: 0.0,
                score_submit: 0.0,
            });
        }
        self.queued.push_back(pending);
        Ok(())
    }

    /// Waits for group `group`'s scores, then selects its chunks' blocks and plans their windows, all chunks at once.
    async fn select(&mut self, device: &mut Device, group: usize) -> io::Result<()> {
        use rayon::prelude::*;
        let pending = (self.queued.pop_front()).ok_or_else(|| io::Error::other("no queued selection"))?;
        let first = group * AHEAD;
        let (mut waited, mut read) = (0.0, 0.0);
        for (i, pending) in pending.into_iter().enumerate() {
            let [w, r] = self.scratch[Self::at(first + i)].fetch128(device, pending.start, pending.work).await?;
            waited += w;
            read += r;
        }
        let t = std::time::Instant::now();
        let end = (first + AHEAD).min(self.chunks.len());
        let max = union_windows_max()?;
        let mut chosen = Vec::with_capacity(end - first);
        for c in first..end {
            let chunk = &self.chunks[c];
            chosen.push((&self.scratch[Self::at(c)], chunk.start, self.pool.table(chunk.slot)?));
        }
        let plans: Vec<io::Result<PreparedSelection>> = super::qwen4_union_attn::host_pool().install(|| {
            (chosen.par_iter())
                .map(|&(scratch, start, table)| {
                    let picked = scratch.pick128(start)?;
                    Ok(PreparedSelection {
                        timing: Default::default(),
                        index_prep: 0.0,
                        union: max.map(|max| super::qwen4_union_attn::UnionPlan::new(start, &picked, table, max)),
                        union_plan_ms: 0.0,
                        window0: None,
                    })
                })
                .collect()
        });
        for plan in plans {
            self.ready.push_back(plan?);
        }
        super::qwen4_profile::note(
            "prefill.select",
            format!(
                "start {} chunks {} scores waited {waited:.2} read {read:.2} picks and plans {:.2} ms",
                self.chunks[first].start,
                end - first,
                t.elapsed().as_secs_f64() * 1e3,
            ),
        );
        Ok(())
    }

    /// Queues the first two groups and selects the first.
    pub async fn start(&mut self, device: &mut Device, rows: &[StreamRows]) -> io::Result<()> {
        for (group, inputs) in rows.chunks(AHEAD).take(2).enumerate() {
            self.queue(device, group, inputs).await?;
        }
        self.select(device, 0).await
    }

    /// The next chunk's selection.
    pub fn take(&mut self, pipeline: &mut AttnPipeline) -> io::Result<()> {
        let ready = (self.ready.pop_front()).ok_or_else(|| io::Error::other("no selection for the chunk"))?;
        pipeline.prepared = Some(ready);
        Ok(())
    }

    /// While chunk `c` attends; `later` are the rows of the chunks after it.
    async fn step(&mut self, device: &mut Device, c: usize, later: &[StreamRows]) -> io::Result<()> {
        if (c + 1) % AHEAD == 0 {
            let group = c / AHEAD;
            if let Some(inputs) = later.chunks(AHEAD).nth(1) {
                self.queue(device, group + 2, inputs).await?;
            }
            if !later.is_empty() {
                self.select(device, group + 1).await?;
            }
        }
        // The next chunk's first window goes up while this one's run: neighbouring chunks take turns on the two
        // scratches, and the chunk before this one, whose windows used the other, was awaited.
        if let (Some(next), Some(chunk)) = (self.ready.front_mut(), self.chunks.get(c + 1)) {
            if let Some(plan) = next.union.as_mut().filter(|plan| plan.bytes != 0) {
                let mut union = self.consts.scratch[chunk.place % 2].union.lock().await;
                next.window0 =
                    Some(super::qwen4_union_attn::prefetch_window0(device, plan, &mut union).await?);
            }
        }
        Ok(())
    }
}

/// [`AttnAhead`]'s work while chunk `c` attends.
pub struct AheadStep<'s, 'a> {
    pub ahead: &'s mut AttnAhead<'a>,
    pub c: usize,
    pub later: &'s [StreamRows],
}

impl super::qwen4_union_attn::DeviceOverlap for AheadStep<'_, '_> {
    fn call<'b>(
        &'b mut self,
        device: &'b mut Device,
    ) -> super::qwen4_union_attn::DeviceFuture<'b> {
        Box::pin(self.ahead.step(device, self.c, self.later))
    }
}

struct SelectionOverlap<'a> {
    pool: &'a KvPool,
    slot: usize,
    qsa: &'a super::qwen4_index_score::ScoreScratch,
    pipeline: &'a mut AttnPipeline,
}

impl<'a> SelectionOverlap<'a> {
    async fn run(&mut self, device: &mut Device) -> io::Result<()> {
        finish_next(device, self.pool, self.slot, self.qsa, self.pipeline).await
    }
}

impl super::qwen4_union_attn::DeviceOverlap for SelectionOverlap<'_> {
    fn call<'a>(
        &'a mut self,
        device: &'a mut Device,
    ) -> super::qwen4_union_attn::DeviceFuture<'a> {
        Box::pin(self.run(device))
    }
}

/// An attention layer's mixer half over a chunk of 128 rows at positions `start..start + 128`:
/// the chunk front and back, with the prologue, attention and gate between them. The prologue is
/// one batched launch unless a row-wise fallback is selected; its keys and values enter staging and
/// are committed to `pool` before pooled attention reads them.
#[allow(clippy::too_many_arguments)]
pub async fn attn_half_rows(
    device: &mut Device,
    parts: &AttnParts<'_>,
    pool: &KvPool,
    slot: usize,
    index: usize,
    start: usize,
    qsa: &super::qwen4_index_score::ScoreScratch,
    h: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let offsets = row_offsets(device, parts.offset).await?;
    let mut input: StreamRows = upload::<m![Lines, Hidden]>(device, h).await?;
    let index_state = super::qwen4_indexer::IndexSlot::alloc(device).await?;
    attn_half(
        device,
        parts,
        pool,
        slot,
        index,
        start,
        (start / 128) % BATCH_CHUNKS,
        &index_state,
        qsa,
        &offsets,
        &mut input,
        None,
        None,
        None,
        None,
        None,
    )
    .await?;
    fetch(device, input).await
}

/// `attn_half_rows` with the streams in place on the device.
#[allow(clippy::too_many_arguments)]
pub async fn attn_half(
    device: &mut Device,
    parts: &AttnParts<'_>,
    pool: &KvPool,
    slot: usize,
    index: usize,
    start: usize,
    place: usize,
    index_state: &super::qwen4_indexer::IndexSlot,
    qsa: &super::qwen4_index_score::ScoreScratch,
    offsets: &Rows<Wide>,
    input: &mut StreamRows,
    consts: Option<&AttnConsts>,
    defer: Option<&mut Vec<super::qwen4_arena::Pending>>,
    next: Option<(
        Option<&mut StreamRows>,
        &super::qwen4_index_score::ScoreScratch,
        &mut AttnPipeline,
    )>,
    front: Option<usize>,
    ahead: Option<&mut dyn super::qwen4_union_attn::DeviceOverlap>,
) -> io::Result<()> {
    let (next_rows, next_qsa, mut pipeline) = match next {
        Some((rows, qsa, pipeline)) => (rows, Some(qsa), Some(pipeline)),
        None => (None, None, None),
    };
    let prepared = pipeline
        .as_mut()
        .and_then(|pipeline| pipeline.prepared.take());
    let pipelined = pipeline.is_some();
    // With `defer`, the default path awaits nothing: its launches go to `defer` (see `gdn_half`).
    let defer = defer.filter(|_| {
        !pipelined
            && start <= super::qwen4_attn::POSITIONS - 128
            && consts.is_some_and(|c| c.biases.iter().any(|(at, _)| *at == start))
            && [
                "QWEN4_ATTN_PER_ROW",
                "QWEN4_FRONTS_CHECK",
                "QWEN4_PROLOGUE_PER_ROW",
                "QWEN4_PROLOGUE_CHECK",
                "QWEN4_ATTN_SPLIT",
                "QWEN4_ATTN_CHECK",
                "QWEN4_GATE_CHECK",
                "QWEN4_GATE_PER_ROW",
            ]
            .iter()
            .all(|v| std::env::var_os(v).is_none())
    });
    let mut front_work: Vec<super::qwen4_arena::Pending> = Vec::new();
    use super::qwen4_attn::{D as AttnD, G as AttnG, Kv as AttnKv, POSITIONS};
    use super::qwen4_rope::{Angles, Kh, Qh};
    let t0 = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let index_check = index == 0
        && std::env::var_os("QWEN4_INDEX_CHECK").as_deref() == Some(std::ffi::OsStr::new("1"));
    let index_input_b = index_check
        .then(|| buffer(device, 128 * Hidden::SIZE * 2))
        .transpose()?;
    let mut index_input: Option<Rows<Hidden>> = match &index_input_b {
        Some(buffer) => Some(tensor(buffer)?),
        None => None,
    };
    let full_chunk = start <= POSITIONS - 128;
    let per_row = std::env::var_os("QWEN4_ATTN_PER_ROW").is_some() || !full_chunk;
    let local_consts;
    let consts = match consts {
        Some(c) => c,
        None => {
            local_consts = AttnConsts::with_biases(device, pool, &[(slot, start, 1)], parts.rotary)
                .await?;
            &local_consts
        }
    };
    let scratch = &consts.scratch[if pipelined { place % 2 } else { 0 }];
    let whole = |buffer: &HbmBuffer| buffer.alias(..).map_err(other);
    // This chunk's front outputs when `attn_fronts4` has queued them.
    let four = front.map(|c| &consts.fronts4[c]);
    let (q_b, k_b, v_b, keys_b, values_b, att_b, core_b) = (
        whole(four.map_or(&scratch.q, |f| &f.q))?,
        whole(four.map_or(&scratch.k, |f| &f.k))?,
        whole(four.map_or(&scratch.v, |f| &f.v))?,
        whole(&scratch.keys)?,
        whole(&scratch.values)?,
        whole(&scratch.attended)?,
        whole(&scratch.core)?,
    );
    let index_b = whole(four.map_or(&scratch.index, |f| &f.index))?;
    let mut index_projected: Rows<IndexPadded> = tensor(&index_b)?;
    // Four contiguous rotary tables per row.
    const Q_ANGLES: usize = 16 * 32 * 4;
    const K_ANGLES: usize = 2 * 32 * 4;
    let cached_angles = if !consts.angles_valid {
        None
    } else {
        consts
            .angles
            .iter()
            .find(|(at, _)| *at == start)
            .map(|(_, b)| b)
    };
    let (q_cos_b, q_sin_b, k_cos_b, k_sin_b) = match cached_angles {
        Some([a, b, c, d]) => (
            a.alias(..).map_err(other)?,
            b.alias(..).map_err(other)?,
            c.alias(..).map_err(other)?,
            d.alias(..).map_err(other)?,
        ),
        None => {
            let (_, angles) = &consts.angles[(start / 128) % BATCH_CHUNKS];
            (
                angles[0].alias(..).map_err(other)?,
                angles[1].alias(..).map_err(other)?,
                angles[2].alias(..).map_err(other)?,
                angles[3].alias(..).map_err(other)?,
            )
        }
    };
    if cached_angles.is_none() {
        let floats =
            |v: &mut dyn Iterator<Item = f32>| v.flat_map(f32::to_le_bytes).collect::<Vec<u8>>();
        let (mut q_cos, mut q_sin, mut k_cos, mut k_sin) = (
            Vec::with_capacity(128 * Q_ANGLES),
            Vec::with_capacity(128 * Q_ANGLES),
            Vec::with_capacity(128 * K_ANGLES),
            Vec::with_capacity(128 * K_ANGLES),
        );
        for r in 0..128 {
            let position = start + r;
            let (cos, sin): (Vec<f32>, Vec<f32>) = (0..32)
                .map(|i| {
                    let angle = position as f32 * parts.rotary[i];
                    (round(angle.cos()), round(angle.sin()))
                })
                .unzip();
            for (out, table, heads) in [
                (&mut q_cos, &cos, 16),
                (&mut q_sin, &sin, 16),
                (&mut k_cos, &cos, 2),
                (&mut k_sin, &sin, 2),
            ] {
                out.extend(floats(&mut (0..heads).flat_map(|_| table.iter().copied())));
            }
        }
        let (mut qcp, mut qsp, mut kcp, mut ksp) = (
            q_cos_b.alias(..).map_err(other)?,
            q_sin_b.alias(..).map_err(other)?,
            k_cos_b.alias(..).map_err(other)?,
            k_sin_b.alias(..).map_err(other)?,
        );
        let pairs = vec![
            (q_cos.as_slice(), qcp.slice_mut(0, ..).map_err(other)?),
            (q_sin.as_slice(), qsp.slice_mut(0, ..).map_err(other)?),
            (k_cos.as_slice(), kcp.slice_mut(0, ..).map_err(other)?),
            (k_sin.as_slice(), ksp.slice_mut(0, ..).map_err(other)?),
        ];
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let mut gates: Rows<Gates> = tensor(four.map_or(&scratch.gates, |f| &f.gates))?;
    let (mut q, mut k, mut v): (Rows<Wide>, Rows<Narrow>, Rows<Narrow>) =
        (tensor(&q_b)?, tensor(&k_b)?, tensor(&v_b)?);
    let (wq, wk, wv) = parts.inputs;
    let t = std::time::Instant::now();
    if prepared.is_none() && front.is_none() {
    let front_launch = match wq {
        WideWeight::Bf16(wq) => {
            if let Some(index_input) = index_input.as_mut() {
                super::qwen4_arena::pending(
                    launch(
                        attn_front_rows_checked,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (wq, wk, wv),
                            parts.index,
                            &*input,
                            &mut gates,
                            (&mut q, &mut k, &mut v),
                            &mut index_projected,
                            index_input,
                        ),
                    )
                    .submit(),
                )
            } else {
                super::qwen4_arena::pending(
                    launch(
                        attn_front_rows,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (wq, wk, wv),
                            parts.index,
                            &*input,
                            &mut gates,
                            (&mut q, &mut k, &mut v),
                            &mut index_projected,
                        ),
                    )
                    .submit(),
                )
            }
        }
        WideWeight::Fp8(codes, scales) => {
            if let Some(index_input) = index_input.as_mut() {
                super::qwen4_arena::pending(
                    launch(
                        attn_front_rows_checked8,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (codes, scales, wk, wv),
                            parts.index,
                            &*input,
                            &mut gates,
                            (&mut q, &mut k, &mut v),
                            &mut index_projected,
                            index_input,
                        ),
                    )
                    .submit(),
                )
            } else {
                super::qwen4_arena::pending(
                    if rows_by_switch() { launch(
                        attn_front_rows8_sw,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (codes, scales, wk, wv),
                            parts.index,
                            &*input,
                            &mut gates,
                            (&mut q, &mut k, &mut v),
                            &mut index_projected,
                        ),
                    )
                    .submit() } else { launch(
                        attn_front_rows8,
                        (
                            &mut *device,
                            offsets,
                            parts.mixer,
                            (codes, scales, wk, wv),
                            parts.index,
                            &*input,
                            &mut gates,
                            (&mut q, &mut k, &mut v),
                            &mut index_projected,
                        ),
                    )
                    .submit() },
                )
            }
        }
    };
    if defer.is_some() {
        front_work.push(front_launch);
    } else {
        front_launch.await?;
    }
    if std::env::var_os("QWEN4_FRONTS_CHECK").is_some() {
        match wq {
            WideWeight::Fp8(_, _) => {
                return Err(io::Error::other(
                    "QWEN4_FRONTS_CHECK not supported with QWEN4_FP8_DENSE",
                ));
            }
            WideWeight::Bf16(wq) => {
                let mut ref_gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_q: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_k: Rows<Narrow> = HbmTensor::alloc(device).map_err(other)?;
                let mut ref_v: Rows<Narrow> = HbmTensor::alloc(device).map_err(other)?;
                launch(
                    attn_front_rows_ref,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        (wq, wk, wv),
                        &*input,
                        &mut ref_gates,
                        (&mut ref_q, &mut ref_k, &mut ref_v),
                    ),
                )
                .await
                .map_err(other)?;
                fronts_check(device, "attn_front_rows", "gates", &gates, ref_gates).await?;
                fronts_check(device, "attn_front_rows", "q", &q, ref_q).await?;
                fronts_check(device, "attn_front_rows", "k", &k, ref_k).await?;
                fronts_check(device, "attn_front_rows", "v", &v, ref_v).await?;
            }
        }
    }
    }
    let front = ms(t);
    let t = std::time::Instant::now();
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    let al = |b: &HbmBuffer, at: usize, bytes: usize| b.alias(at..at + bytes).map_err(other);
    if prepared.is_none() {
    // SAFETY: 640 BF16 outputs a row are five adjacent 128-value heads in the same allocation.
    let packed_index: super::qwen4_indexer::ProjectedRows =
        unsafe { index_projected.view().alias() };
    let index_angles = &consts
        .index
        .iter()
        .find(|(at, _)| *at == start)
        .ok_or_else(|| io::Error::other("indexer chunk has no angle tables"))?
        .1;
    let bias = consts.biases.iter().find(|(at, _)| *at == start).map(|(_, b)| b);
    if let Some(bias) = bias.filter(|_| {
        attn_join() && !per_row && !index_check && start % super::qwen4_kvpool::PAGE_TOKENS == 0
    }) {
        use super::qwen4_indexer as ix;
        let control = &scratch.index_controls[place];
        let (iq_cos, iq_sin): (ix::AngleRows, ix::AngleRows) = (tensor(&index_angles[0])?, tensor(&index_angles[1])?);
        let (ik_cos, ik_sin): (ix::BlockAngles, ix::BlockAngles) =
            (tensor(&index_angles[2])?, tensor(&index_angles[3])?);
        let mut block_offsets: ix::PageOffsets = tensor(&control.0)?;
        write_into(device, pool.block_key_chunk_offsets(slot, start)?, &mut block_offsets).await?;
        let (page_offsets, window_offsets) =
            pool.chunk_and_window_offsets(device, index, slot, start, place).await?;
        let mut index_query: ix::QueryChunk = tensor(&index_state.query)?;
        let (q, k): (super::qwen4_rope::QChunk, super::qwen4_rope::KChunk) = (tensor(&q_b)?, tensor(&k_b)?);
        let v: super::qwen4_attn::CacheChunk = tensor(&v_b)?;
        let (q_cos, q_sin): (super::qwen4_rope::AngleRows<Qh>, super::qwen4_rope::AngleRows<Qh>) =
            (tensor(&q_cos_b)?, tensor(&q_sin_b)?);
        let (k_cos, k_sin): (super::qwen4_rope::AngleRows<Kh>, super::qwen4_rope::AngleRows<Kh>) =
            (tensor(&k_cos_b)?, tensor(&k_sin_b)?);
        let mut query: super::qwen4_chunk_attn::Queries = tensor(&scratch.queries)?;
        let (mut key, mut value): (super::qwen4_attn::CacheChunk, super::qwen4_attn::CacheChunk) =
            (tensor(&keys_b)?, tensor(&values_b)?);
        let (mut window_keys, mut window_values): (super::qwen4_attn::Cache, super::qwen4_attn::Cache) =
            (tensor(&consts.window.0)?, tensor(&consts.window.1)?);
        let mut attended: super::qwen4_chunk_attn::ChunkAttended = tensor(&att_b)?;
        let mut core: Rows<Half> = tensor(&core_b)?;
        let joined = {
            let mut block_key_pool = pool.block_key_writer(index)?;
            let (mut key_pool, mut value_pool) = pool.cache_writers(index)?;
            super::qwen4_arena::pending(
                launch(
                    super::qwen4_attn_joined::attn_chunk_joined,
                    (
                        &mut *device,
                        &packed_index,
                        (parts.index_norms.q_norm(), parts.index_norms.k_norm()),
                        (&iq_cos, &iq_sin),
                        (&ik_cos, &ik_sin),
                        (&mut index_query, &mut *block_key_pool),
                        (&q, &k, &v),
                        (parts.q_norm, parts.k_norm),
                        (&q_cos, &q_sin),
                        (&k_cos, &k_sin),
                        (&mut query, &mut key, &mut value),
                        (&block_offsets, &page_offsets, &window_offsets),
                        (&mut *key_pool, &mut *value_pool),
                        (&mut window_keys, &mut window_values),
                        bias,
                        (&mut attended, &mut core),
                        (parts.out, &gates),
                        &mut *input,
                    ),
                )
                .submit(),
            )
        };
        if let Some(defer) = defer {
            defer.append(&mut front_work);
            defer.push(joined);
        } else {
            for w in front_work {
                w.await?;
            }
            joined.await?;
        }
        return Ok(());
    }
    submit_index_chunk(
        device,
        parts,
        pool,
        slot,
        index,
        start,
        place,
        index_state,
        scratch,
        &packed_index,
        index_angles,
        &mut work,
    )
    .await?;
    }
    if index_check {
        for pending in std::mem::take(&mut front_work) {
            pending.await?;
        }
        for pending in std::mem::take(&mut work) {
            pending.await?;
        }
        check_index_chunk(
            device,
            parts,
            pool,
            slot,
            start,
            index_state,
            index_input_b.as_ref().expect("checked input"),
            &index_b,
        )
        .await?;
    }
    let selection_pipelined = prepared.is_some();
    let mut window0 = None;
    let mut sparse = None;
    let mut select_to_attn_start = std::time::Instant::now();
    let mut union_plan_ms = 0.0;
    let mut qsa_check_ms = 0.0;
    if !full_chunk {
        if let Some(prepared) = prepared {
        union_plan_ms = prepared.union_plan_ms;
        window0 = prepared.window0;
        sparse = Some((
            std::time::Instant::now(),
            prepared.timing,
            prepared.index_prep,
            prepared.union,
        ));
        } else {
        let sparse_start = std::time::Instant::now();
        let index_start = std::time::Instant::now();
        for pending in std::mem::take(&mut work) {
            pending.await?;
        }
        let index_prep = ms(index_start);
        let score_start = std::time::Instant::now();
        let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        qsa.score128(
            device,
            pool,
            slot,
            index,
            &index_state.query,
            complete,
            &mut work,
        )
        .await?;
        let check = index == 0
            && std::env::var_os("QWEN4_QSA_CHECK").as_deref() == Some(std::ffi::OsStr::new("1"));
        let score_submit = ms(score_start);
        let (selected, mut timing) = qsa
            .select128(device, pool, slot, start, std::mem::take(&mut work), check)
            .await?;
        timing.scores += score_submit;
        select_to_attn_start = std::time::Instant::now();
        qsa_check_ms = if selected.scores.is_some() {
            let t = std::time::Instant::now();
            let at = 127 * 4 * 128 * 4;
            let query = index_state
                .query
                .alias(at..at + 4 * 128 * 4)
                .map_err(other)?;
            let query = super::qwen4_indexer::read_f32(device, &query).await?;
            let keys = pool.read_block_keys(device, 0, slot, complete).await?;
            super::qwen4_index_score::qsa_check(
                &format!("prefill {}", start + 127),
                &query,
                &keys,
                &selected,
            );
            ms(t)
        } else {
            0.0
        };
        let (union, plan_ms) = plan_union(qsa, pool, slot, start).await?;
        union_plan_ms = plan_ms;
        sparse = Some((sparse_start, timing, index_prep, union));
        }
        if let (Some(rows), Some(next_qsa), Some(pipeline)) =
            (next_rows, next_qsa, pipeline.as_deref_mut())
        {
            prepare_next(
                device,
                parts,
                pool,
                slot,
                index,
                start + 128,
                index_state,
                next_qsa,
                offsets,
                rows,
                consts,
                pipeline,
            )
            .await?;
        }
    }
    let queries_b = scratch.queries.alias(..).map_err(other)?;
    let batched = std::env::var_os("QWEN4_PROLOGUE_PER_ROW").is_none();
    let prologue_check = batched && std::env::var_os("QWEN4_PROLOGUE_CHECK").is_some();
    let legacy = !batched || prologue_check;
    let (ref_queries_b, ref_keys_b, ref_values_b) = if prologue_check {
        (
            Some(buffer(device, 128 * 16384)?),
            Some(buffer(device, 128 * 1024)?),
            Some(buffer(device, 128 * 1024)?),
        )
    } else {
        (None, None, None)
    };
    if legacy {
        for r in 0..128 {
            let qr: super::qwen4_rope::QRows = tensor(&al(&q_b, r * 16384, 16384)?)?;
            let kr: super::qwen4_rope::KRows = tensor(&al(&k_b, r * 1024, 1024)?)?;
            let vr: super::qwen4_attn::Row = tensor(&al(&v_b, r * 1024, 1024)?)?;
            let q_cos: Angles<Qh> = tensor(&al(&q_cos_b, r * Q_ANGLES, Q_ANGLES)?)?;
            let q_sin: Angles<Qh> = tensor(&al(&q_sin_b, r * Q_ANGLES, Q_ANGLES)?)?;
            let k_cos: Angles<Kh> = tensor(&al(&k_cos_b, r * K_ANGLES, K_ANGLES)?)?;
            let k_sin: Angles<Kh> = tensor(&al(&k_sin_b, r * K_ANGLES, K_ANGLES)?)?;
            let query_source = if prologue_check {
                ref_queries_b.as_ref().unwrap()
            } else {
                &queries_b
            };
            let mut query: super::qwen4_attn::Query = tensor(&al(query_source, r * 16384, 16384)?)?;
            let (mut key, mut value): (super::qwen4_attn::Row, super::qwen4_attn::Row) =
                if prologue_check {
                    (
                        tensor(&al(ref_keys_b.as_ref().unwrap(), r * 1024, 1024)?)?,
                        tensor(&al(ref_values_b.as_ref().unwrap(), r * 1024, 1024)?)?,
                    )
                } else {
                    (
                        tensor(&al(&keys_b, r * 1024, 1024)?)?,
                        tensor(&al(&values_b, r * 1024, 1024)?)?,
                    )
                };
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_rope::prologue,
                    (
                        &mut *device,
                        &qr,
                        &kr,
                        &vr,
                        parts.q_norm,
                        parts.k_norm,
                        (&q_cos, &q_sin),
                        (&k_cos, &k_sin),
                        &mut query,
                        &mut key,
                        &mut value,
                    ),
                )
                .submit(),
            ));
            if !prologue_check {
                work.push(
                    pool.submit_commit_row(device, index, slot, start + r, &key, &value)
                        .await?,
                );
            }
        }
    }
    if batched {
        let q: super::qwen4_rope::QChunk = tensor(&q_b)?;
        let k: super::qwen4_rope::KChunk = tensor(&k_b)?;
        let v: super::qwen4_attn::CacheChunk = tensor(&v_b)?;
        let q_cos: super::qwen4_rope::AngleRows<Qh> = tensor(&q_cos_b)?;
        let q_sin: super::qwen4_rope::AngleRows<Qh> = tensor(&q_sin_b)?;
        let k_cos: super::qwen4_rope::AngleRows<Kh> = tensor(&k_cos_b)?;
        let k_sin: super::qwen4_rope::AngleRows<Kh> = tensor(&k_sin_b)?;
        let mut query: super::qwen4_rope::QueryChunk = tensor(&queries_b)?;
        let mut key: super::qwen4_rope::KChunk = tensor(&keys_b)?;
        let mut value: super::qwen4_attn::CacheChunk = tensor(&values_b)?;
        let args = (
            &mut *device,
            &q,
            &k,
            &v,
            parts.q_norm,
            parts.k_norm,
            (&q_cos, &q_sin),
            (&k_cos, &k_sin),
            &mut query,
            &mut key,
            &mut value,
        );
        // Rows on slices by default; QWEN4_PROLOGUE_GROUPS=1 keeps the row-at-a-time kernel.
        work.push(super::qwen4_arena::pending(
            if std::env::var_os("QWEN4_PROLOGUE_GROUPS").is_some() {
                launch(super::qwen4_rope::prologue_rows, args).submit()
            } else {
                launch(super::qwen4_rope::prologue_rows2, args).submit()
            },
        ));
        let (keys, values): (super::qwen4_attn::CacheChunk, super::qwen4_attn::CacheChunk) =
            (tensor(&keys_b)?, tensor(&values_b)?);
        work.push(
            pool.submit_commit_chunk(device, index, slot, start, place, &keys, &values)
                .await?,
        );
    }
    let mut tail_queued = false;
    if per_row {
        use super::qwen4_kvattn_decode as kd;
        let mut union = sparse.as_mut().and_then(|(_, _, _, plan)| plan.take());
        let run_union = union.as_ref().map_or(false, |plan| plan.bytes != 0);
        // The window-0 offsets/bias upload depends only on the already-built plan, so transfer it
        // while the prologue and commit kernels run instead of after them. Taking the scratch
        // mutex here is safe: every earlier union kernel was awaited before this chunk reached
        // its prologue (each chunk-layer's attend_overlapped awaits all window work and the
        // normalize launch before returning, and normalize never touches the offsets/bias
        // slots), so the window-0 slot is free. Hold the guard across the await loop and into
        // attend_overlapped below.
        let mut union_scratch: Option<
            tokio::sync::MutexGuard<'_, super::qwen4_union_attn::UnionScratch>,
        > = None;
        let mut prefetched = None;
        if run_union {
            let mut guard = scratch.union.lock().await;
            prefetched = Some(match window0.take() {
                Some(window0) => window0,
                None => {
                    super::qwen4_union_attn::prefetch_window0(
                        device,
                        union.as_mut().expect("run_union"),
                        &mut guard,
                    )
                    .await?
                }
            });
            union_scratch = Some(guard);
        }
        // The rest of the chunk queued behind its windows, before the host plans the next chunk.
        let mut tail = (run_union
            && pipelined
            && batched
            && !prologue_check
            && std::env::var("QWEN4_ATTN_TAIL").map_or(true, |v| v != "0")
            && ["QWEN4_GATE_PER_ROW", "QWEN4_UNION_CHECK", "QWEN4_UNION_AWAIT_EACH"]
                .iter()
                .all(|v| std::env::var_os(v).is_none()))
        .then(|| pipeline.as_mut().map(|p| p.take_tail()).unwrap_or_default());
        let prologue_start = std::time::Instant::now();
        if let Some(tail) = tail.as_mut() {
            tail.append(&mut work);
        }
        for pending in std::mem::take(&mut work) {
            pending.await?;
        }
        let prologue = ms(prologue_start);
        // The union path consumes only `picked`; build the 128-row decode tables and biases only
        // where they are read: the non-union fallback or the `QWEN4_UNION_CHECK` comparison.
        let union_check =
            std::env::var_os("QWEN4_UNION_CHECK").as_deref() == Some(std::ffi::OsStr::new("1"));
        if !full_chunk && (!run_union || union_check) {
            qsa.ensure_decode_operands(device, pool, slot, start).await?;
        }
        let t = std::time::Instant::now();
        let (tables, biases): (kd::Tables<kd::R128>, kd::Biases<kd::R128>) = if !full_chunk {
            (qsa.tables()?, qsa.biases()?)
        } else {
            let (tables, biases) = consts
                .decode
                .iter()
                .find(|(at, _, _)| *at == start)
                .map(|(_, tables, biases)| (tables, biases))
                .ok_or_else(|| io::Error::other("sparse attention has no decode operands"))?;
            (tensor(tables)?, tensor(biases)?)
        };
        let decode_operands_ms = ms(t);
        let queries: kd::Queries<kd::R128> = tensor(&queries_b)?;
        let mut attended: kd::AttendedMany<kd::R128> = tensor(&att_b)?;
        let attention_start = std::time::Instant::now();
        let select_to_attn_ms = ms(select_to_attn_start)
            - union_plan_ms
            - qsa_check_ms
            - decode_operands_ms
            - prologue;
        let mut union_timing = super::qwen4_union_attn::UnionTiming::default();
        let has_next = pipeline
            .as_ref()
            .is_some_and(|pipeline| pipeline.pending.is_some());
        // Only when this chunk queued the next chunk's selection (not for a step's last chunk).
        let mut overlap = pipeline
            .as_deref_mut()
            .zip(next_qsa)
            .filter(|_| has_next)
            .map(|(pipeline, qsa)| SelectionOverlap {
                pool,
                slot,
                qsa,
                pipeline,
            });
        let mut overlap: Option<&mut dyn super::qwen4_union_attn::DeviceOverlap> = match ahead {
            Some(ahead) => Some(ahead),
            None => overlap
                .as_mut()
                .map(|overlap| overlap as &mut dyn super::qwen4_union_attn::DeviceOverlap),
        };
        if run_union {
            let plan = union.as_mut().unwrap();
            let (window_keys, window_values) = &consts.window;
            let mut keys: super::qwen4_attn::Cache = tensor(window_keys)?;
            let mut values: super::qwen4_attn::Cache = tensor(window_values)?;
            let mut union_scratch = union_scratch.take().expect("union scratch locked above");
            let union_queries: super::qwen4_chunk_attn::Queries = tensor(&queries_b)?;
            let mut union_attended: super::qwen4_chunk_attn::ChunkAttended = tensor(&att_b)?;
            let mut after = |device: &mut Device, tail: &mut Vec<super::qwen4_arena::Pending>| {
                let att: super::qwen4_tail::ChunkHeadRows = tensor(&att_b)?;
                let qg: super::qwen4_tail::ChunkQRows = tensor(&q_b)?;
                let mut core: super::qwen4_tail::ChunkHeadRows = tensor(&core_b)?;
                tail.push(super::qwen4_arena::pending(
                    launch(super::qwen4_tail::gate_out_rows2, (&mut *device, &att, &qg, &mut core)).submit(),
                ));
                let core: Rows<Half> = tensor(&core_b)?;
                tail.push(super::qwen4_arena::pending(
                    launch(out_inject_rows, (&mut *device, &core, parts.out, &gates, &mut *input)).submit(),
                ));
                Ok(())
            };
            union_timing = super::qwen4_union_attn::attend_overlapped(
                device,
                plan,
                pool.key_pool(index)?,
                pool.value_pool(index)?,
                &union_queries,
                &consts.identity,
                &consts.zeros,
                &consts.zeros_d,
                &mut keys,
                &mut values,
                &mut union_scratch,
                &mut union_attended,
                overlap.take(),
                prefetched.take(),
                tail.as_mut()
                    .map(|tail| (tail, &mut after as &mut super::qwen4_union_attn::QueueAfter<'_>)),
            )
            .await?;
            drop(union_scratch);
            if std::env::var_os("QWEN4_UNION_CHECK").as_deref() == Some(std::ffi::OsStr::new("1")) {
                let got: Vec<bf16> = fetch::<m![Chunk, AttnKv, AttnG, AttnD]>(device, unsafe {
                    attended.view().alias()
                })
                .await?;
                launch(
                    kd::attend_rows128,
                    (
                        &mut *device,
                        pool.key_pool(index)?,
                        pool.value_pool(index)?,
                        &tables,
                        &queries,
                        &biases,
                        &mut attended,
                    ),
                )
                .await
                .map_err(other)?;
                let want: Vec<bf16> = fetch::<m![Chunk, AttnKv, AttnG, AttnD]>(device, unsafe {
                    attended.view().alias()
                })
                .await?;
                let mut worst = 0.0f32;
                let mut non_finite = 0;
                for (got, want) in got.chunks_exact(4096).zip(want.chunks_exact(4096)) {
                    let scale = want
                        .iter()
                        .fold(0.0f32, |scale, x| scale.max(x.to_f32().abs()))
                        .max(1e-6);
                    for (got, want) in got.iter().zip(want) {
                        let (got, want) = (got.to_f32(), want.to_f32());
                        if !got.is_finite() {
                            non_finite += 1;
                        } else {
                            worst = worst.max((got - want).abs() / scale);
                        }
                    }
                }
                eprintln!(
                    "qwen4 union check: start {start} layer {index} union {} W {} max row rel {worst:.6e} non-finite {non_finite}",
                    plan.union,
                    plan.windows(),
                );
            }
        } else {
            let attention_work = launch(
                kd::attend_rows128,
                (
                    &mut *device,
                    pool.key_pool(index)?,
                    pool.value_pool(index)?,
                    &tables,
                    &queries,
                    &biases,
                    &mut attended,
                ),
            )
            .submit();
            if let Some(overlap) = overlap.take() {
                overlap.call(device).await?;
            }
            attention_work.await.map_err(other)?;
        }
        let attention = ms(attention_start);
        let gate_start = std::time::Instant::now();
        tail_queued = tail.is_some();
        if let (Some(tail), Some(pipeline)) = (tail.take(), pipeline.as_mut()) {
            pipeline.tail = tail;
        }
        if tail_queued {
        } else if std::env::var_os("QWEN4_GATE_PER_ROW").is_some() {
            for r in 0..128 {
                let att: super::qwen4_tail::QHeadRows = tensor(&al(&att_b, r * 8192, 8192)?)?;
                let qg: super::qwen4_tail::QRows = tensor(&al(&q_b, r * 16384, 16384)?)?;
                let mut core: super::qwen4_tail::QHeadRows = tensor(&al(&core_b, r * 8192, 8192)?)?;
                work.push(super::qwen4_arena::pending(
                    launch(
                        super::qwen4_tail::gate_out,
                        (&mut *device, &att, &qg, &mut core),
                    )
                    .submit(),
                ));
            }
        } else {
            let att: super::qwen4_tail::ChunkHeadRows = tensor(&att_b)?;
            let qg: super::qwen4_tail::ChunkQRows = tensor(&q_b)?;
            let mut core: super::qwen4_tail::ChunkHeadRows = tensor(&core_b)?;
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_tail::gate_out_rows2,
                    (&mut *device, &att, &qg, &mut core),
                )
                .submit(),
            ));
        }
        for pending in std::mem::take(&mut work) {
            pending.await?;
        }
        let gate = ms(gate_start);
        if let Some((sparse_start, timing, index_prep, _)) = sparse.take() {
            let total = ms(sparse_start);
            let accounted = if selection_pipelined {
                decode_operands_ms + select_to_attn_ms + prologue + attention + gate
            } else {
                index_prep
                    + timing.scores
                    + timing.download
                    + timing.host
                    + timing.upload
                    + union_plan_ms
                    + qsa_check_ms
                    + decode_operands_ms
                    + select_to_attn_ms
                    + prologue
                    + attention
                    + gate
            };
            let (union_size, windows, union_bytes) = union
                .as_ref()
                .map_or((0, 0, 0), |plan| (plan.union, plan.windows(), plan.bytes));
            let union_upload = union_timing.upload;
            let union_gather = union_timing.gather;
            let union_attention = union_timing.attention;
            let union_merge = union_timing.merge;
            super::qwen4_profile::note(
                "prefill.sparse",
                format!(
                    "start {start} layer {index} index prep {index_prep:.1} score launches {:.1} \
                     score download {:.1} host selection {:.1} table/bias upload {:.1} \
                     prologue/commit {prologue:.1} attention {attention:.1} gate {gate:.1} \
                     union {union_size} W {windows} union upload {union_upload:.1} \
                     gather {union_gather:.1} window attention {union_attention:.1} \
                     merge {union_merge:.1} union bias/offset {union_bytes} B \
                     union plan {union_plan_ms:.1} qsa check {qsa_check_ms:.1} \
                     decode operands {decode_operands_ms:.1} select to attention {select_to_attn_ms:.1} \
                     selection overlapped with previous attention {selection_pipelined} \
                     other {:.1} total {total:.1} ms",
                    timing.scores,
                    timing.download,
                    timing.host,
                    timing.upload,
                    total - accounted,
                ),
            );
        }
    }
    if prologue_check {
        for w in std::mem::take(&mut work) {
            w.await?;
        }
        let new_queries = read_buffer(device, &queries_b).await?;
        let new_keys = read_buffer(device, &keys_b).await?;
        let new_values = read_buffer(device, &values_b).await?;
        let old_queries = read_buffer(device, ref_queries_b.as_ref().unwrap()).await?;
        let old_keys = read_buffer(device, ref_keys_b.as_ref().unwrap()).await?;
        let old_values = read_buffer(device, ref_values_b.as_ref().unwrap()).await?;
        let different = |a: &[u8], b: &[u8], width: usize| {
            a.chunks_exact(width)
                .zip(b.chunks_exact(width))
                .filter(|(x, y)| x != y)
                .count()
        };
        let (qd, kd, vd) = (
            different(&old_queries, &new_queries, 4),
            different(&old_keys, &new_keys, 2),
            different(&old_values, &new_values, 2),
        );
        eprintln!(
            "qwen4 prologue check: queries {qd} of {} differ, keys {kd}, values {vd}",
            new_queries.len() / 4
        );
    }
    let split = std::env::var_os("QWEN4_ATTN_SPLIT").is_some();
    let mut stages = String::new();
    let mut gate_t = std::time::Instant::now();
    if split {
        let ts = std::time::Instant::now();
        for w in std::mem::take(&mut work) {
            w.await?;
        }
        stages += &format!(" prologue {:.2}", ms(ts));
    }
    if !per_row {
        use super::qwen4_chunk_attn as ca;
        let cached = consts
            .biases
            .iter()
            .find(|(at, _)| *at == start)
            .map(|(_, b)| b);
        let local_bias: ca::ChunkBias;
        let bias = match cached {
            Some(b) => b,
            None => {
                local_bias = upload(device, chunk_bias(start)).await?;
                &local_bias
            }
        };
        let (identity, zeros, zeros_d) = (&consts.identity, &consts.zeros, &consts.zeros_d);
        let (window_keys, window_values) = &consts.window;
        let mut keys: super::qwen4_attn::Cache = tensor(window_keys)?;
        let mut values: super::qwen4_attn::Cache = tensor(window_values)?;
        work.push(
            pool.submit_gather_window(device, index, slot, start, place, &mut keys, &mut values)
                .await?,
        );
        let queries: ca::Queries = tensor(&queries_b)?;
        let mut att: ca::ChunkAttended = tensor(&att_b)?;
        let ts = std::time::Instant::now();
        if std::env::var_os("QWEN4_ATTN_CHECK").is_some() {
            let mut reference: ca::ChunkAttended = HbmTensor::alloc(device).map_err(other)?;
            launch(
                ca::attn_chunk,
                (
                    &mut *device,
                    &keys,
                    &values,
                    &queries,
                    &bias,
                    identity,
                    zeros,
                    zeros_d,
                    &mut att,
                ),
            )
            .await
            .map_err(other)?;
            launch(
                ca::attn_chunk_ref,
                (
                    &mut *device,
                    &keys,
                    &values,
                    &queries,
                    &bias,
                    identity,
                    zeros,
                    zeros_d,
                    &mut reference,
                ),
            )
            .await
            .map_err(other)?;
            let got: Vec<bf16> =
                fetch::<m![Chunk, AttnKv, AttnG, AttnD]>(device, unsafe { att.view().alias() })
                    .await?;
            let want: Vec<bf16> = fetch(device, reference).await?;
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            // The on-chip kernel on the same inputs, into rows of its own that start as NaN.
            let mut fast: ca::ChunkAttended = {
                let poison: Rows<Half> = upload(device, vec![bf16::from_f32(f32::NAN); 128 * Half::SIZE]).await?;
                // SAFETY: 128 rows of 16 heads x 256 values either way.
                unsafe { poison.reshape() }
            };
            launch(
                ca::attn_chunk_v2,
                (&mut *device, &keys, &values, &queries, &bias, identity, zeros, zeros_d, &mut fast),
            )
            .await
            .map_err(other)?;
            let fast: Vec<bf16> = fetch(device, fast).await?;
            let bits = got.iter().zip(&fast).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let mut errors: Vec<(f64, usize)> = got
                .chunks_exact(256)
                .zip(fast.chunks_exact(256))
                .enumerate()
                .map(|(i, (a, b))| {
                    let d: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a.to_f32() - b.to_f32()).powi(2)).sum();
                    let n: f64 = a.iter().map(|a| f64::from(a.to_f32()).powi(2)).sum();
                    let e = (d / n.max(1e-30)).sqrt();
                    (if e.is_nan() { f64::INFINITY } else { e }, i)
                })
                .collect();
            errors.sort_by(|a, b| b.0.total_cmp(&a.0));
            let worst: Vec<String> = errors[..4]
                .iter()
                .map(|(e, i)| format!("row {} head {} {e:.2e}", i / 16, i % 16))
                .collect();
            eprintln!(
                "qwen4 attn check: layer {index} start {start}: {differ} of {} differ from the reference; v2: {bits} differ, median {:.2e}, over 1%: {} of 2048, worst {}",
                want.len(),
                errors[1024].0,
                errors.iter().filter(|e| e.0 > 0.01).count(),
                worst.join(", "),
            );
        } else {
            let args = (
                &mut *device,
                &keys,
                &values,
                &queries,
                bias,
                identity,
                zeros,
                zeros_d,
                &mut att,
            );
            work.push(super::qwen4_arena::pending(
                if std::env::var_os("QWEN4_ATTN_REF").is_some() {
                    launch(ca::attn_chunk_ref, args).submit()
                } else if std::env::var("QWEN4_ATTN_CHUNK_V2").map_or(true, |v| v != "0") {
                    // The default since 2026-12-24 (=0: attn_chunk): 111 against 847 us; 0.1% of the values round
                    // the other way on real rows, no row off by over 0.3%, the score on 12,600 tokens unchanged.
                    launch(ca::attn_chunk_v2, args).submit()
                } else {
                    launch(ca::attn_chunk, args).submit()
                },
            ));
        }
        if split {
            for w in std::mem::take(&mut work) {
                w.await?;
            }
            stages += &format!(" attend {:.2}", ms(ts));
        }
        gate_t = std::time::Instant::now();
        if std::env::var_os("QWEN4_GATE_PER_ROW").is_none() {
            let att: super::qwen4_tail::ChunkHeadRows = tensor(&att_b)?;
            let qg: super::qwen4_tail::ChunkQRows = tensor(&q_b)?;
            let mut core: super::qwen4_tail::ChunkHeadRows = tensor(&core_b)?;
            if std::env::var_os("QWEN4_GATE_CHECK").is_some() {
                // Both kernels on the same inputs; outputs compared bit for bit.
                for w in std::mem::take(&mut work) {
                    w.await?;
                }
                let mut old: super::qwen4_tail::ChunkHeadRows =
                    HbmTensor::alloc(device).map_err(other)?;
                launch(
                    super::qwen4_tail::gate_out_rows,
                    (&mut *device, &att, &qg, &mut old),
                )
                .await
                .map_err(other)?;
                launch(
                    super::qwen4_tail::gate_out_rows2,
                    (&mut *device, &att, &qg, &mut core),
                )
                .await
                .map_err(other)?;
                let a: Vec<bf16> =
                    fetch::<m![Chunk, Half]>(device, unsafe { old.view().alias() }).await?;
                let b: Vec<bf16> =
                    fetch::<m![Chunk, Half]>(device, unsafe { core.view().alias() }).await?;
                let d = a
                    .iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                eprintln!("qwen4 gate check: {d} of {} differ", a.len());
            } else {
                let args = (&mut *device, &att, &qg, &mut core);
                work.push(super::qwen4_arena::pending(
                    if std::env::var_os("QWEN4_GATE_HEAD_SLICES").is_some() {
                        launch(super::qwen4_tail::gate_out_rows, args).submit()
                    } else {
                        launch(super::qwen4_tail::gate_out_rows2, args).submit()
                    },
                ));
            }
        } else {
            for r in 0..128 {
                let att: super::qwen4_tail::QHeadRows = tensor(&al(&att_b, r * 8192, 8192)?)?;
                let qg: super::qwen4_tail::QRows = tensor(&al(&q_b, r * 16384, 16384)?)?;
                let mut core: super::qwen4_tail::QHeadRows = tensor(&al(&core_b, r * 8192, 8192)?)?;
                work.push(super::qwen4_arena::pending(
                    launch(
                        super::qwen4_tail::gate_out,
                        (&mut *device, &att, &qg, &mut core),
                    )
                    .submit(),
                ));
            }
        }
    }
    let mut defer = defer;
    if let Some(defer) = defer.as_mut() {
        defer.append(&mut front_work);
        defer.append(&mut work);
    } else {
        for w in work {
            w.await?;
        }
    }
    if split && !per_row {
        stages += &format!(" gate {:.2}", ms(gate_t));
    }
    let rows_time = ms(t);
    let t = std::time::Instant::now();
    if tail_queued {
        return Ok(());
    }
    let core: Rows<Half> = tensor(&core_b)?;
    let back_launch = launch(
        out_inject_rows,
        (&mut *device, &core, parts.out, &gates, &mut *input),
    );
    if let Some(defer) = defer {
        defer.push(super::qwen4_arena::pending(back_launch.submit()));
    } else {
        back_launch.await.map_err(other)?;
    }
    let back = ms(t);
    super::qwen4_profile::note(
        "prefill.attn",
        format!(
            "front {front:.1} rows {rows_time:.1}{stages} back {back:.1} total {:.1} ms",
            ms(t0)
        ),
    );
    Ok(())
}

// ---- MoE half v1: routing tables from the host, everything else on the device ----

/// The shared expert's gate row, padded to 16 output rows for the row projection.
axes![G16 = 256, G8 = 8, TermRows = 4096, TermRowsB = 32768, TermRowsW = 98304];
pub type GateRows16 = Dense<Hidden, G16>;
/// Each item's 8 source rows, byte offsets into the chunk's x rows.
pub type ItemOffsets = HbmTensor<i32, Chip, m![Items, Row8]>;
/// Every expert term of a chunk, item-major ([item, row of item, Hidden]).
pub type Terms = HbmTensor<bf16, Chip, m![TermRows, Hidden]>;
/// A batch's expert terms (`qwen4_batch`), 64 rows an item.
pub type BTerms = HbmTensor<bf16, Chip, m![TermRowsB, Hidden]>;
/// A batch's expert terms from `qwen4_experts_wide`, 256 rows an item: 4,096 rows' 32,768 picks fill at most
/// 128 items, and each of the 256 experts leaves at most one more part full (384 items a batch).
pub type WTerms = HbmTensor<bf16, Chip, m![TermRowsW, Hidden]>;
/// Each row's 8 terms in choice order: byte offsets into `Terms`, pick-major.
pub type PickOffsets = HbmTensor<i32, Chip, m![Picks, Chunk]>;

/// `moe_front_rows` with the shared gate's logits (`bf16(w . x)`, lane 0 of 16) too.
/// Independent projections share input loads, and results use contiguous feature-panel stores.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows2(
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
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    let routes = project_pair(device, (router, gate16), &mixed_panel);
    let l = panel_first(&routes);
    store_panel_rows(device, &l, logits.view_mut());
    let l = panel_second(&routes);
    let sgl_experts: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Experts]> =
        unsafe { sgl.view_mut().reshape() };
    store_panel_rows(device, &l, sgl_experts);
    let gate_up = project_pair(device, (shared_gate, shared_up), &mixed_panel);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project_panel(device, shared_down, &hh);
    store_panel_rows(device, &y, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`moe_front_rows2`] up to the routing (innergate 2026-12-17): the mixer, the gates, the router and shared-gate
/// logits and `x`. [`moe_shared_rows`] does the shared expert from `x`, so the host routes while it runs.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_rows(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    input: &StreamRows,
    (x, gates, logits, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<G16>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_panel_rows(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, &mixed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    let routes = project_pair(device, (router, gate16), &mixed_panel);
    let l = panel_first(&routes);
    store_panel_rows(device, &l, logits.view_mut());
    let l = panel_second(&routes);
    let sgl_experts: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Experts]> =
        unsafe { sgl.view_mut().reshape() };
    store_panel_rows(device, &l, sgl_experts);
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`moe_router_rows`] with the router projection's rows written once and copied by the switch
/// instead of the DMA, and its weights loaded without a joint copy in HBM. The arithmetic is unchanged. (innergate 2026-12-24)
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_rows_sw(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    input: &StreamRows,
    (x, gates, logits, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<G16>,
    ),
) {
    let (down, up, inject) = mixer;
    let normed = hc_norm_rows(device, offsets, input);
    let (low, injected) = project_two_rows(device, (down, inject), &normed);
    let low = Silu.forward(device, &low);
    let weights = project_up(device, up, &low);
    let mixed = mix_tail_rows(device, &weights, &normed);
    let g = Sigmoid.forward(device, &injected);
    store_panel_rows(device, &g, gates.view_mut());
    let routes = project_routes(device, (router, gate16), &mixed);
    let l = panel_first(&routes);
    store_panel_rows(device, &l, logits.view_mut());
    let l = panel_second(&routes);
    let sgl_experts: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Experts]> =
        unsafe { sgl.view_mut().reshape() };
    store_panel_rows(device, &l, sgl_experts);
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`front_mixed_sw`] that also stores the chunk's mixed rows in HBM as `x` (`moe_router_rows_sw`'s
/// `mixed`), for [`moe_router_rows_sw_x4`].
pub(crate) fn front_mixed_sw_x(
    device: &mut Device,
    up: &FWeight<Rank, Wide>,
    normed: &Rows<Wide>,
    low: &LowPanel,
    x: &mut Rows<Hidden>,
) -> FInRows<Hidden, Routes> {
    let low = Silu.forward(device, low);
    let landed = land_low(device, &low);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_into(device, up, &landed, &mut weights);
    let rows = mix_tail_rows(device, &weights, normed);
    let landed: FInRows<Hidden, Routes> = land_hidden(device, &rows);
    rows.view().to_hbm_view(&mut device.tdma, x.view_mut());
    landed
}

/// [`project_routes`]'s joint slab: the router's and the shared gate's weights, each loaded into its
/// half of the slab once, for [`moe_router_rows_sw_x4`].
pub(crate) fn routes_slab(
    device: &mut Device,
    weights: (&Dense<Hidden, Experts>, &Dense<Hidden, G16>),
) -> FWeight<Hidden, Routes> {
    let mut slab: FWeight<Hidden, Routes> = DmTensor::new();
    {
        // SAFETY: a weight's 256 outputs are one half of the joint outputs, in order.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { weights.0.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(0));
    }
    {
        // SAFETY: as above.
        let half: HbmTensorView<'_, bf16, Chip, m![Routes % 256, Hidden]> =
            unsafe { weights.1.view().reshape() };
        half.to_dm_view(&mut device.tdma, slab.view_mut().slice_tile::<m![Routes / 256], 1, m![Routes / 256 = 1 #{!} 2, Routes % 256 / 16, Hidden / 256]>(1));
    }
    slab
}

/// [`project_routes`]'s contraction and its two stores on an already-landed input, for
/// [`moe_router_rows_sw_x4`].
pub(crate) fn project_routes_landed(
    device: &mut Device,
    slab: &FWeight<Hidden, Routes>,
    landed: &FInRows<Hidden, Routes>,
    (logits, sgl): (&mut Rows<Experts>, &mut Rows<G16>),
) {
    let mut output: Panel<Routes, FrontKeptOutputs<Hidden, Routes>> = HbmTensor::new();
    contract_landed_into(device, slab, landed, &mut output);
    let l = panel_first(&output);
    store_panel_rows(device, &l, logits.view_mut());
    let l = panel_second(&output);
    let sgl_experts: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Experts]> =
        unsafe { sgl.view_mut().reshape() };
    store_panel_rows(device, &l, sgl_experts);
}

/// [`moe_router_rows_sw`] over four chunks (innergate, 2026-12-24): the mixer's and the router's weights
/// load once for the 512 rows instead of a launch's worth of loads a chunk, and each chunk's mixed rows
/// land once for the router and are stored as `x`. Same arithmetic as four launches of
/// [`moe_router_rows_sw`].
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_router_rows_sw_x4(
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
    let (n0, low0) = front_low(device, offsets, (&down, &inject), inputs.0, gates.0);
    let (n1, low1) = front_low(device, offsets, (&down, &inject), inputs.1, gates.1);
    let (n2, low2) = front_low(device, offsets, (&down, &inject), inputs.2, gates.2);
    let (n3, low3) = front_low(device, offsets, (&down, &inject), inputs.3, gates.3);
    let up: FWeight<Rank, Wide> = up.to_dm(&mut device.tdma);
    let l0 = front_mixed_sw_x(device, &up, &n0, &low0, x.0);
    let l1 = front_mixed_sw_x(device, &up, &n1, &low1, x.1);
    let l2 = front_mixed_sw_x(device, &up, &n2, &low2, x.2);
    let l3 = front_mixed_sw_x(device, &up, &n3, &low3, x.3);
    let slab = routes_slab(device, (router, gate16));
    project_routes_landed(device, &slab, &l0, (logits.0, sgl.0));
    project_routes_landed(device, &slab, &l1, (logits.1, sgl.1));
    project_routes_landed(device, &slab, &l2, (logits.2, sgl.2));
    project_routes_landed(device, &slab, &l3, (logits.3, sgl.3));
}

/// Each row's experts and weights from a chunk's logits as the chip wrote them.
fn route_chunk(bytes: &[u8]) -> Vec<([usize; 8], [f32; 8])> {
    let mut row = [bf16::from_bits(0); 256];
    bytes
        .chunks_exact(512)
        .map(|b| {
            for (v, b) in row.iter_mut().zip(b.chunks_exact(2)) {
                *v = bf16::from_bits(u16::from_le_bytes([b[0], b[1]]));
            }
            route_row_top8(&row)
        })
        .collect()
}

/// `QWEN4_BANK_EARLY=0`: the writing step's experts copy between the clusters behind the queued weight loads.
fn bank_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BANK_EARLY").map_or(true, |v| v != "0"))
}

/// `QWEN4_ROUTE_EARLY=0`: the routing starts after the shared experts and the quantizing are queued.
fn route_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_ROUTE_EARLY").map_or(true, |v| v != "0"))
}

/// Four chunks a launch for the shared expert too (`QWEN4_SHARED_X4=0`: one).
fn shared_x4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SHARED_X4").map_or(true, |v| v != "0"))
}

fn router_x4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_ROUTER_X4").map_or(true, |v| v != "0"))
}

/// [`moe_router_rows_sw`] against [`moe_router_rows`], and [`moe_router_rows_sw_x4`] against four of it, on random rows and weights: values that differ in each output
/// (twice: a launch that differs from its repeat is a race), and microseconds a launch over `n` submitted together.
pub async fn router_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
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
    let (rows, h, w, r) = (Chunk::SIZE, Hidden::SIZE, Wide::SIZE, Rank::SIZE);
    let input = up!(StreamRows, m![Lines, Hidden], rows * w, 1.0);
    let offsets = up!(Rows<Wide>, m![Chunk, Wide], rows * w, 0.1);
    let down = up!(Dense<Wide, Rank>, m![Rank, Wide], r * w, 0.03);
    let up_w = up!(Dense<Rank, Wide>, m![Wide, Rank], w * r, 0.1);
    let inject = up!(Dense<Wide, Gates>, m![Gates, Wide], r * w, 0.03);
    let router = up!(Dense<Hidden, Experts>, m![Experts, Hidden], r * h, 0.05);
    let gate16 = up!(GateRows16, m![G16, Hidden], r * h, 0.05);
    let mut report = Vec::new();
    macro_rules! outputs {
        () => {{
            let x: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            let gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
            let logits: Rows<Experts> = HbmTensor::alloc(device).map_err(other)?;
            let sgl: Rows<G16> = HbmTensor::alloc(device).map_err(other)?;
            (x, gates, logits, sgl)
        }};
    }
    let mut old = outputs!();
    let mut new = outputs!();
    macro_rules! run {
        ($kernel:expr, $o:expr) => {
            launch(
                $kernel,
                (
                    &mut *device,
                    &offsets,
                    (&down, &up_w, &inject),
                    &router,
                    &gate16,
                    &input,
                    (&mut $o.0, &mut $o.1, &mut $o.2, &mut $o.3),
                ),
            )
        };
    }
    macro_rules! differ {
        ($name:literal, $field:tt, $e:ty) => {{
            let a = old.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let b = new.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {}", $name, a.len()), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    for _ in 0..2 {
        run!(moe_router_rows, old).await.map_err(other)?;
        run!(moe_router_rows_sw, new).await.map_err(other)?;
        differ!("x", 0, m![Chunk, Hidden]);
        differ!("gates", 1, m![Chunk, Gates]);
        differ!("logits", 2, m![Chunk, Experts]);
        differ!("sgl", 3, m![Chunk, G16]);
    }
    macro_rules! time {
        ($name:literal, $kernel:expr, $o:expr) => {{
            let t = Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending(run!($kernel, $o).submit()));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    time!("router us", moe_router_rows, old);
    time!("router_sw us", moe_router_rows_sw, new);
    // Four chunks of their own rows in one launch, each against its own launch.
    let inputs = [
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
    ];
    let (mut a, mut b, mut c, mut d) = (outputs!(), outputs!(), outputs!(), outputs!());
    macro_rules! run4 {
        () => {
            launch(
                moe_router_rows_sw_x4,
                (
                    &mut *device,
                    &offsets,
                    (&down, &up_w, &inject),
                    &router,
                    &gate16,
                    (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                    (&mut a.0, &mut b.0, &mut c.0, &mut d.0),
                    (&mut a.1, &mut b.1, &mut c.1, &mut d.1),
                    (&mut a.2, &mut b.2, &mut c.2, &mut d.2),
                    (&mut a.3, &mut b.3, &mut c.3, &mut d.3),
                ),
            )
        };
    }
    run4!().await.map_err(other)?;
    let t = Instant::now();
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    for _ in 0..n {
        work.push(super::qwen4_arena::pending(run4!().submit()));
    }
    for w in work {
        w.await?;
    }
    report.push(("router_sw_x4 us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    // The shared expert on the four chunks' mixed rows, four in a launch against one.
    let narrow = Narrow::SIZE;
    let sg = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], narrow * h, 0.05);
    let su = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], narrow * h, 0.05);
    let sd = up!(Dense<Narrow, Hidden>, m![Hidden, Narrow], h * narrow, 0.05);
    let (mut y0, mut y1, mut y2, mut y3, mut y): (Rows<Hidden>, Rows<Hidden>, Rows<Hidden>, Rows<Hidden>, Rows<Hidden>) = (
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
        HbmTensor::alloc(device).map_err(other)?,
    );
    macro_rules! shared1 {
        ($x:expr) => {
            launch(moe_shared_rows_sw, (&mut *device, (&sg, &su, &sd), $x, &mut y))
        };
    }
    macro_rules! shared4 {
        ($kernel:expr) => {
            launch(
                $kernel,
                (&mut *device, (&sg, &su, &sd), (&a.0, &b.0, &c.0, &d.0), (&mut y0, &mut y1, &mut y2, &mut y3)),
            )
        };
    }
    shared1!(&a.0).await.map_err(other)?;
    shared4!(super::qwen4_shared_lap::moe_shared_rows_lap_x4).await.map_err(other)?;
    macro_rules! spent {
        ($name:literal, $run:expr) => {{
            let t = Instant::now();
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
    spent!("shared_sw us", shared1!(&a.0));
    spent!("shared_lap_x4 us", shared4!(super::qwen4_shared_lap::moe_shared_rows_lap_x4));
    let mut fours = Vec::new();
    for t in [&y0, &y1, &y2, &y3] {
        // SAFETY: a second reader of rows nothing writes any more.
        let t: Rows<Hidden> = unsafe { t.view().alias() };
        fours.push(fetch(device, t).await?);
    }
    // The kernel without the overlap, once the other's rows are read.
    shared4!(moe_shared_rows_sw_x4).await.map_err(other)?;
    spent!("shared_sw_x4 us", shared4!(moe_shared_rows_sw_x4));
    for (k, x) in [&a.0, &b.0, &c.0, &d.0].into_iter().enumerate() {
        shared1!(x).await.map_err(other)?;
        let one: Rows<Hidden> = unsafe { y.view().alias() };
        let one = fetch(device, one).await?;
        let count = one.iter().zip(&fours[k]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        let bad = one.iter().chain(&fours[k]).filter(|v| !v.to_f32().is_finite()).count();
        report.push((format!("x4 shared {k} differ of {}", one.len()), count as f64));
        report.push((format!("x4 shared {k} non-finite"), bad as f64));
    }
    for (k, four) in [a, b, c, d].into_iter().enumerate() {
        new = four;
        launch(
            moe_router_rows_sw,
            (
                &mut *device,
                &offsets,
                (&down, &up_w, &inject),
                &router,
                &gate16,
                &inputs[k],
                (&mut old.0, &mut old.1, &mut old.2, &mut old.3),
            ),
        )
        .await
        .map_err(other)?;
        differ!("x4 x", 0, m![Chunk, Hidden]);
        differ!("x4 gates", 1, m![Chunk, Gates]);
        differ!("x4 logits", 2, m![Chunk, Experts]);
        differ!("x4 sgl", 3, m![Chunk, G16]);
    }
    Ok(report)
}

/// [`gdn_back_rows_t_x4`] on four chunks of random rows against a launch of [`gdn_back_rows_t`] for each: stream
/// values that differ, and microseconds a launch over `n` submitted together.
pub async fn gdn_backs_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_gdn::{Kh, Vc, Vg, Vr};
    use std::time::Instant;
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
        ($t:ty, $e:ty, $v:expr) => {{
            let t: $t = HostTensor::<bf16, $e>::from_vec($v).to_hbm(&mut device.pdma).await.map_err(other)?;
            t
        }};
    }
    let half = Half::SIZE;
    let weight = up!(Row<Half>, m![Half], random(half, 1.0));
    let out = up!(Dense<Half, Hidden>, m![Hidden, Half], random(Hidden::SIZE * half, 0.03));
    let (mut o, mut z, mut gates, mut before, mut old, mut new) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut o_rows = Vec::new();
    for _ in 0..4 {
        let x = random(128 * half, 1.0);
        // The same outputs row by row: `x` is [32 heads, 16, 128 rows, 8].
        let mut by_row = vec![bf16::from_f32(0.0); x.len()];
        for (at, v) in x.iter().enumerate() {
            let (lane, row, group) = (at % 8, at / 8 % 128, at / 1024);
            by_row[row * half + group * 8 + lane] = *v;
        }
        o_rows.push(up!(Rows<Half>, m![Chunk, Half], by_row));
        o.push(up!(OutputChunkT, m![Kh, Vg, Vc, Chunk, Vr], x));
        z.push(up!(Rows<Half>, m![Chunk, Half], random(128 * half, 2.0)));
        gates.push(up!(Rows<Gates>, m![Chunk, Gates], random(128 * Gates::SIZE, 1.0)));
        let h = random(512 * Hidden::SIZE, 1.0);
        old.push(up!(StreamRows, m![Lines, Hidden], h.clone()));
        new.push(up!(StreamRows, m![Lines, Hidden], h.clone()));
        before.push(h);
    }
    let mut warm = up!(StreamRows, m![Lines, Hidden], before[0].clone());
    let mut spare = Vec::new();
    for h in &before {
        spare.push(up!(StreamRows, m![Lines, Hidden], h.clone()));
    }
    macro_rules! one {
        ($k:expr, $h:expr) => {
            launch(gdn_back_rows_t, (&mut *device, &weight, (&o[$k], &z[$k]), &out, &gates[$k], $h))
        };
    }
    macro_rules! four {
        ($h:expr) => {
            four!($h, super::qwen4_back_lap::gdn_back_rows_lap_x4)
        };
        ($h:expr, $kernel:expr) => {{
            let [h0, h1, h2, h3] = &mut $h[..] else { unreachable!() };
            launch(
                $kernel,
                (
                    &mut *device,
                    &weight,
                    (&o[0], &o[1], &o[2], &o[3]),
                    (&z[0], &z[1], &z[2], &z[3]),
                    &out,
                    (&gates[0], &gates[1], &gates[2], &gates[3]),
                    (h0, h1, h2, h3),
                ),
            )
        }};
    }
    let mut report = Vec::new();
    macro_rules! first {
        ($k:expr, $h:expr) => {
            launch(gdn_back_rows_first, (&mut *device, &weight, (&o_rows[$k], &z[$k]), &out, &gates[$k], $h))
        };
    }
    first!(0, &mut warm).await.map_err(other)?;
    let mut first = Vec::new();
    for (k, h) in before.iter().enumerate() {
        first.push(up!(StreamRows, m![Lines, Hidden], h.clone()));
        first!(k, &mut first[k]).await.map_err(other)?;
    }
    // The first launch of an image in a process may differ: both run on spare rows first.
    one!(0, &mut warm).await.map_err(other)?;
    four!(spare).await.map_err(other)?;
    for k in 0..4 {
        one!(k, &mut old[k]).await.map_err(other)?;
    }
    four!(new).await.map_err(other)?;
    for (k, ((a, b), c)) in old.into_iter().zip(new).zip(first).enumerate() {
        let c = c.to_host::<m![Lines, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
        let a = a.to_host::<m![Lines, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
        let b = b.to_host::<m![Lines, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
        let count = |x: &[bf16], y: &[bf16]| x.iter().zip(y).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as f64;
        report.push((format!("back chunk {k} differ of {}", a.len()), count(&a, &b)));
        report.push((format!("back chunk {k} against the first version differ of {}", c.len()), count(&c, &b)));
        report.push((format!("back chunk {k} changed by the kernel"), count(&a, &before[k])));
        let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
        report.push((format!("back chunk {k} non-finite"), bad as f64));
    }
    macro_rules! time {
        ($name:literal, $run:expr) => {{
            let t = Instant::now();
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
    time!("gdn_back us", one!(0, &mut warm));
    time!("gdn_back_lap_x4 us", four!(spare));
    time!("gdn_back_x4 us", four!(spare, gdn_back_rows_t_x4));
    Ok(report)
}

/// [`super::qwen4_front_lap::attn_front_rows8_lap_x4`] on four chunks of random rows against a launch of [`attn_front_rows8_sw`] for each:
/// values that differ in each output, and microseconds a launch over `n` submitted together.
pub async fn attn_fronts_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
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
    let (rows, h, w, r) = (Chunk::SIZE, Hidden::SIZE, Wide::SIZE, Rank::SIZE);
    let inputs = [
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
        up!(StreamRows, m![Lines, Hidden], rows * w, 1.0),
    ];
    let offsets = up!(Rows<Wide>, m![Chunk, Wide], rows * w, 0.1);
    let down = up!(Dense<Wide, Rank>, m![Rank, Wide], r * w, 0.03);
    let up_w = up!(Dense<Rank, Wide>, m![Wide, Rank], w * r, 0.1);
    let inject = up!(Dense<Wide, Gates>, m![Gates, Wide], Gates::SIZE * w, 0.03);
    let wk = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], Narrow::SIZE * h, 0.05);
    let wv = up!(Dense<Hidden, Narrow>, m![Narrow, Hidden], Narrow::SIZE * h, 0.05);
    let windex = up!(Dense<Hidden, IndexPadded>, m![IndexPadded, Hidden], IndexPadded::SIZE * h, 0.05);
    let bytes: Vec<u8> = random(w * h, 0.05).iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let (codes, scales) = super::qwen4_dense8::quantize_host(&bytes, w, h);
    let codes: Dense8<Hidden, Wide> = HostTensor::<f8e4m3, m![Wide, Hidden]>::from_vec(codes)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let scales: Dense8Scales<Hidden, Wide> = HostTensor::<f32, ScalesLayout<Hidden, Wide>>::from_vec(
        super::qwen4_dense8::front_tile_scales(&scales, w, h),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    macro_rules! outputs {
        () => {{
            let gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
            let q: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
            let k: Rows<Narrow> = HbmTensor::alloc(device).map_err(other)?;
            let v: Rows<Narrow> = HbmTensor::alloc(device).map_err(other)?;
            let index: Rows<IndexPadded> = HbmTensor::alloc(device).map_err(other)?;
            (gates, q, k, v, index)
        }};
    }
    let mut old = outputs!();
    let (mut a, mut b, mut c, mut d) = (outputs!(), outputs!(), outputs!(), outputs!());
    macro_rules! one {
        ($input:expr) => {
            launch(
                attn_front_rows8_sw,
                (
                    &mut *device,
                    &offsets,
                    (&down, &up_w, &inject),
                    (&codes, &scales, &wk, &wv),
                    &windex,
                    $input,
                    &mut old.0,
                    (&mut old.1, &mut old.2, &mut old.3),
                    &mut old.4,
                ),
            )
        };
    }
    macro_rules! four {
        () => {
            launch(
                super::qwen4_front_lap::attn_front_rows8_lap_x4,
                (
                    &mut *device,
                    &offsets,
                    (&down, &up_w, &inject),
                    (&codes, &scales, &wk, &wv),
                    &windex,
                    (&inputs[0], &inputs[1], &inputs[2], &inputs[3]),
                    (&mut a.0, &mut b.0, &mut c.0, &mut d.0),
                    (&mut a.1, &mut b.1, &mut c.1, &mut d.1),
                    (&mut a.2, &mut b.2, &mut c.2, &mut d.2),
                    (&mut a.3, &mut b.3, &mut c.3, &mut d.3),
                    (&mut a.4, &mut b.4, &mut c.4, &mut d.4),
                ),
            )
        };
    }
    let mut report = Vec::new();
    // The first launch of an image in a process may differ: warm both.
    one!(&inputs[0]).await.map_err(other)?;
    four!().await.map_err(other)?;
    macro_rules! time {
        ($name:literal, $run:expr) => {{
            let t = Instant::now();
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
    time!("attn_front us", one!(&inputs[0]));
    time!("attn_front_lap_x4 us", four!());
    for (k, new) in [a, b, c, d].into_iter().enumerate() {
        one!(&inputs[k]).await.map_err(other)?;
        macro_rules! differ {
            ($name:literal, $field:tt, $e:ty) => {{
                let x = old.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
                let y = new.$field.to_host::<$e>(&mut device.pdma).await.map_err(other)?.into_vec();
                let count = x.iter().zip(&y).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let bad = x.iter().chain(&y).filter(|v| !v.to_f32().is_finite()).count();
                let zero = x.iter().filter(|v| v.to_f32() == 0.0).count();
                report.push((format!("chunk {k} {} differ of {}", $name, x.len()), count as f64));
                report.push((format!("chunk {k} {} non-finite", $name), bad as f64));
                report.push((format!("chunk {k} {} zero", $name), zero as f64));
            }};
        }
        differ!("gates", 0, m![Chunk, Gates]);
        differ!("q", 1, m![Chunk, Wide]);
        differ!("k", 2, m![Chunk, Narrow]);
        differ!("v", 3, m![Chunk, Narrow]);
        differ!("index", 4, m![Chunk, IndexPadded]);
    }
    Ok(report)
}

/// The shared expert of [`moe_front_rows2`] from the rows `x` [`moe_router_rows`] stored.
#[device(chip = 1)]
pub fn moe_shared_rows(
    device: &mut Device,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    x: &Rows<Hidden>,
    shared: &mut Rows<Hidden>,
) {
    let mixed_panel: Panel<Hidden, Rank> = rows_panel(device, x);
    let gate_up = project_pair(device, (shared_gate, shared_up), &mixed_panel);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project_panel(device, shared_down, &hh);
    store_panel_rows(device, &y, shared.view_mut());
}

/// [`moe_shared_rows`] over [`land_hidden`].
#[device(chip = 1)]
pub fn moe_shared_rows_sw(
    device: &mut Device,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    x: &Rows<Hidden>,
    shared: &mut Rows<Hidden>,
) {
    let landed = land_hidden(device, x);
    let gate_up = project_narrow_pair(device, (shared_gate, shared_up), &landed);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project_panel(device, shared_down, &hh);
    store_panel_rows(device, &y, shared.view_mut());
}

/// [`moe_shared_rows_sw`] over four chunks (innergate, the `gdn_front_rows_t8x4_sw` pattern): the
/// gate/up joint slab and the down weight load once for the 512 rows, and each chunk lands, contracts,
/// silus, multiplies, contracts down and stores. Same arithmetic a chunk.
#[device(chip = 1)]
pub fn moe_shared_rows_sw_x4(
    device: &mut Device,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    x: (
        &Rows<Hidden>,
        &Rows<Hidden>,
        &Rows<Hidden>,
        &Rows<Hidden>,
    ),
    shared: (
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
    ),
) {
    let slab = narrow_pair_slab(device, (shared_gate, shared_up));
    let l0 = land_hidden::<KeyValue>(device, x.0);
    let mut p0: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l0, &mut p0);
    let l1 = land_hidden::<KeyValue>(device, x.1);
    let mut p1: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l1, &mut p1);
    let l2 = land_hidden::<KeyValue>(device, x.2);
    let mut p2: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l2, &mut p2);
    let l3 = land_hidden::<KeyValue>(device, x.3);
    let mut p3: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l3, &mut p3);
    let a0 = panel_first(&p0);
    let b0 = panel_second(&p0);
    let a0 = Silu.forward(device, &a0);
    let h0 = Multiply.forward(device, (&a0, &b0));
    let a1 = panel_first(&p1);
    let b1 = panel_second(&p1);
    let a1 = Silu.forward(device, &a1);
    let h1 = Multiply.forward(device, (&a1, &b1));
    let a2 = panel_first(&p2);
    let b2 = panel_second(&p2);
    let a2 = Silu.forward(device, &a2);
    let h2 = Multiply.forward(device, (&a2, &b2));
    let a3 = panel_first(&p3);
    let b3 = panel_second(&p3);
    let a3 = Silu.forward(device, &a3);
    let h3 = Multiply.forward(device, (&a3, &b3));
    let down: FWeight<Narrow, Hidden> = shared_down.to_dm(&mut device.tdma);
    let dl0 = land_panel::<Narrow, Hidden, _>(device, &h0);
    let mut y0: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down, &dl0, &mut y0);
    store_panel_rows(device, &y0, shared.0.view_mut());
    let dl1 = land_panel::<Narrow, Hidden, _>(device, &h1);
    let mut y1: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down, &dl1, &mut y1);
    store_panel_rows(device, &y1, shared.1.view_mut());
    let dl2 = land_panel::<Narrow, Hidden, _>(device, &h2);
    let mut y2: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down, &dl2, &mut y2);
    store_panel_rows(device, &y2, shared.2.view_mut());
    let dl3 = land_panel::<Narrow, Hidden, _>(device, &h3);
    let mut y3: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down, &dl3, &mut y3);
    store_panel_rows(device, &y3, shared.3.view_mut());
}

/// The original HBM-round-tripping front, retained for `QWEN4_FRONT_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows2_ref(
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
    let mixed = hc_mix_rows_tail(device, down, up, &normed);
    let g = hc_gates_rows(device, inject, &normed);
    g.view().to_hbm_view(&mut device.tdma, gates.view_mut());
    let l = project(device, router, &mixed);
    l.view().to_hbm_view(&mut device.tdma, logits.view_mut());
    let l = project(device, gate16, &mixed);
    l.view().to_hbm_view(&mut device.tdma, sgl.view_mut());
    let a = project(device, shared_gate, &mixed);
    let b = project(device, shared_up, &mixed);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    let y = project(device, shared_down, &hh);
    y.view().to_hbm_view(&mut device.tdma, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// 16 items: each gathers its 8 rows of `x` by byte offset, `bf16(w bf16(expert(x)))` into `out`.
#[device(chip = 1)]
pub fn experts_rows2(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    offsets: &ItemOffsets,
    x: &Rows<Hidden>,
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    for i in 0..16 {
        let e: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(i)
            .to_spm(&mut device.tdma);
        let mut idx: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
        offsets
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        let x8: HbmTensor<bf16, Chip, m![Row8, Hidden]> = Gather.forward(device, (x, &idx));
        let mut w: HbmTensor<f32, Chip, m![Row8, 1 # 8]> = HbmTensor::new();
        ws.view()
            .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
            .to_hbm_view(&mut device.tdma, w.view_mut());
        let terms = expert8_body(device, bank, e as usize * EXPERT_STRIDE, &x8, &w);
        let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
        {
            // SAFETY: the runs are the hidden rows in order.
            let v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
            > = unsafe { y.view_mut().reshape() };
            terms.view().to_hbm_view(&mut device.tdma, v);
        }
        y.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
        );
    }
}

/// The combine's layout: a slice holds a quarter (512 features) of one row.
type CCl = m![Chunk / 64];
type CSl2 = m![Chunk % 64, Hidden / 512];
pub(crate) type CDm<E = m![Hidden % 512]> = DmTensor<bf16, Chip, CCl, CSl2, E>;

/// `bf16(a op b)` of every value, `b` through the VRF.
fn combine_op(device: &mut Device, a: &CDm, b: &CDm, op: FpBinaryOp) -> CDm {
    let bv: VrfTensor<f32, Chip, CCl, CSl2, m![Hidden % 512]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(a.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, &bv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// The end of the MoE half's end: `acc` plus the gated shared expert, injected into the streams.
fn combine_tail(
    device: &mut Device,
    acc: CDm,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    // The shared gate: bf16(sigmoid(logit)), the logit in lane 0 of each row's 16.
    let mut l8: HbmTensor<bf16, Chip, m![Chunk, G8]> = HbmTensor::new();
    {
        // SAFETY: 256 lanes are 32 groups of 8 in order.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G16 / 8, G8]> =
            unsafe { sgl.view().reshape() };
        v.tile::<m![G16 / 8], 1, m![Chunk, G16 / 8 = 1 # 32, G8]>(0)
            .to_hbm_view(&mut device.tdma, l8.view_mut());
    }
    let ld: CDm<m![G8]> = l8.to_dm(&mut device.tdma);
    let sg: CDm<m![G8]> = device
        .main
        .begin(ld.view())
        .fetch::<m![1], m![G8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![G8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G8 / 4], m![G8 % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![1], m![G8]>()
        .vector_final()
        .cast::<bf16, m![G8 # 16]>()
        .commit_trim::<m![G8]>()
        .commit();
    // SAFETY: lane 0 holds the gate; `[1 # 8]` reads it as the row's scalar.
    let sg: CDm<m![1 # 8]> = unsafe { sg.reshape() };
    let sgv: VrfTensor<f32, Chip, CCl, CSl2, m![1 # 8]> = device
        .sub
        .begin(sg.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let sh: CDm = shared.to_dm(&mut device.tdma);
    let s: CDm = device
        .main
        .begin(sh.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sgv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(sgv);
    let y = combine_op(device, &acc, &s, FpBinaryOp::AddF);
    let y: Rows<Hidden> = y.to_hbm(&mut device.tdma);
    inject_rows_lines(device, h, &y, gates);
}

/// `moe_combine_rows` on rows whose routed sums `qwen4_bank::bank_rows16` finished.
#[device(chip = 1)]
pub fn moe_combine_routed(
    device: &mut Device,
    routed: &Rows<Hidden>,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let acc: CDm = routed.to_dm(&mut device.tdma);
    combine_tail(device, acc, shared, sgl, gates, h);
}

/// The MoE half's end over a chunk: each row's 8 terms summed in choice order
/// (`acc = bf16(acc + term)`), plus `bf16(shared bf16(sigmoid(logit)))`, then injected into the
/// streams, as `qwen4_bank::moe_body_shared` and `qwen4_hc::inject_core`.
#[device(chip = 1)]
pub fn moe_combine_rows(
    device: &mut Device,
    terms: &Terms,
    picks: &PickOffsets,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let term = |device: &mut Device, k: usize| -> CDm {
        let mut idx: HbmTensor<i32, Chip, m![Chunk]> = HbmTensor::new();
        picks
            .view()
            .tile::<m![Picks], 1, m![Picks = 1 # 8, Chunk]>(k)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        let rows: Rows<Hidden> = Gather.forward(device, (terms, &idx));
        rows.to_dm(&mut device.tdma)
    };
    let t0 = term(device, 0);
    let t1 = term(device, 1);
    let mut acc = combine_op(device, &t0, &t1, FpBinaryOp::AddF);
    // Two terms a trip, still in order: a sum carried straight into itself would need a copy a trip.
    for pair in 1..4 {
        let a = term(device, 2 * pair);
        let half = combine_op(device, &acc, &a, FpBinaryOp::AddF);
        let b = term(device, 2 * pair + 1);
        acc = combine_op(device, &half, &b, FpBinaryOp::AddF);
    }
    combine_tail(device, acc, shared, sgl, gates, h);
}

/// `moe_combine_rows` over a batch's terms (innergate batch prefill). The MoE half's end over a chunk: each row's 8 terms summed in choice order
/// (`acc = bf16(acc + term)`), plus `bf16(shared bf16(sigmoid(logit)))`, then injected into the
/// streams, as `qwen4_bank::moe_body_shared` and `qwen4_hc::inject_core`.
#[device(chip = 1)]
pub fn moe_combine_batch(
    device: &mut Device,
    terms: &BTerms,
    picks: &PickOffsets,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let term = |device: &mut Device, k: usize| -> CDm {
        let mut idx: HbmTensor<i32, Chip, m![Chunk]> = HbmTensor::new();
        picks
            .view()
            .tile::<m![Picks], 1, m![Picks = 1 # 8, Chunk]>(k)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        terms
            .gather::<m![TermRowsB], m![Hidden]>()
            .by_byte_offsets(&idx)
            .to_dm(&mut device.tdma)
    };
    let t0 = term(device, 0);
    let t1 = term(device, 1);
    let mut acc = combine_op(device, &t0, &t1, FpBinaryOp::AddF);
    // Two terms a trip, still in order: a sum carried straight into itself would need a copy a trip.
    for pair in 1..4 {
        let a = term(device, 2 * pair);
        let half = combine_op(device, &acc, &a, FpBinaryOp::AddF);
        let b = term(device, 2 * pair + 1);
        acc = combine_op(device, &half, &b, FpBinaryOp::AddF);
    }
    combine_tail(device, acc, shared, sgl, gates, h);
}

/// `moe_combine_batch` over `qwen4_experts_wide`'s terms.
#[device(chip = 1)]
pub fn moe_combine_wide(
    device: &mut Device,
    terms: &WTerms,
    picks: &PickOffsets,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let term = |device: &mut Device, k: usize| -> CDm {
        let mut idx: HbmTensor<i32, Chip, m![Chunk]> = HbmTensor::new();
        picks
            .view()
            .tile::<m![Picks], 1, m![Picks = 1 # 8, Chunk]>(k)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        terms
            .gather::<m![TermRowsW], m![Hidden]>()
            .by_byte_offsets(&idx)
            .to_dm(&mut device.tdma)
    };
    let t0 = term(device, 0);
    let t1 = term(device, 1);
    let mut acc = combine_op(device, &t0, &t1, FpBinaryOp::AddF);
    // Two terms a trip, still in order: a sum carried straight into itself would need a copy a trip.
    for pair in 1..4 {
        let a = term(device, 2 * pair);
        let half = combine_op(device, &acc, &a, FpBinaryOp::AddF);
        let b = term(device, 2 * pair + 1);
        acc = combine_op(device, &half, &b, FpBinaryOp::AddF);
    }
    combine_tail(device, acc, shared, sgl, gates, h);
}

type CDm32<E> = DmTensor<f32, Chip, CCl, CSl2, E>;
/// A row's four streams in [`CDm`]'s slices: a slice holds a quarter of every stream.
pub(crate) type QLine = CDm<m![Streams, Hidden % 512]>;

/// The streams in quarters.
pub(crate) fn load_quarters(device: &mut Device, h: &StreamRows) -> QLine {
    // SAFETY: the 512 lines are [Chunk, Streams] in order.
    let v: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> = unsafe { h.view().reshape() };
    v.to_dm(&mut device.tdma)
}

/// The gate rows whole, as every slice of a row needs all four stream gates here.
pub(crate) fn load_gate_rows(device: &mut Device, gates: &Rows<Gates>) -> CDm<m![G64, Streams]> {
    // SAFETY: 256 gates are 64 groups of 4 in order; the first group are the stream gates.
    let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G64, Streams]> = unsafe { gates.view().reshape() };
    v.to_dm(&mut device.tdma)
}

/// What a chunk's inject reads: the streams, the projected rows and the gate rows.
type InjectIn = (QLine, CDm, CDm<m![G64, Streams]>);

/// [`InjectIn`] from a projection's own panel, whose 128-byte pieces fit the quarters as they are.
pub(crate) fn load_inject<H: AxisName>(device: &mut Device, h: &StreamRows, y: &Panel<Hidden, H>, gates: &Rows<Gates>) -> InjectIn {
    let y: CDm = y.to_dm(&mut device.tdma);
    (load_quarters(device, h), y, load_gate_rows(device, gates))
}

/// [`inject_loaded`] with the streams in quarters: the same passes on the same values. A stream's gate is a step in
/// time instead of a slice's own, so the gates need no copy within HBM (6.4k cycles and two syncs), and `y` is used
/// where it lies.
pub(crate) fn inject_quarters(device: &mut Device, h: &mut StreamRows, hs: &QLine, y: &CDm, gates: &CDm<m![G64, Streams]>) {
    type T8 = m![Streams, Hidden % 512 / 8];
    type T4 = m![Streams, Hidden % 512 / 4];
    // As FP32 first: a fetch takes one FP32 value a step, not one BF16.
    let g2: CDm32<m![Streams]> = device
        .main
        .begin(gates.view().tile::<m![G64], 1, m![1 # 64, Streams]>(0))
        .fetch::<m![1], m![Streams]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Streams # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Streams]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![Streams # 8]>()
        .vector_final()
        .commit_trim::<m![Streams]>()
        .commit();
    let g2: VrfTensor<f32, Chip, CCl, CSl2, m![Streams, 1 # 8]> = device
        .sub
        .begin(g2.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .collect::<m![Streams], m![1 # 8]>()
        .to_vrf();
    let t: QLine = device
        .main
        .begin(y.view())
        .fetch::<T8, m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<T8, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<T4, m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g2)
        .vector_widen_concat::<T8, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut sum: QLine = DmTensor::new();
    // Two streams a pass: the VRF holds half a slice's values.
    for half in 0..2 {
        type H8 = m![Streams % 2, Hidden % 512 / 8];
        type H4 = m![Streams % 2, Hidden % 512 / 4];
        type Half = m![Streams / 2 = 1 # 2, Streams % 2, Hidden % 512];
        let tv: VrfTensor<f32, Chip, CCl, CSl2, m![Streams % 2, Hidden % 512]> = device
            .sub
            .begin(t.view().tile::<m![Streams / 2], 1, Half>(half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .to_vrf();
        device
            .main
            .begin(hs.view().tile::<m![Streams / 2], 1, Half>(half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<H4, m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &tv)
            .vector_widen_concat::<H8, m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(sum.view_mut().tile::<m![Streams / 2], 1, m![Streams / 2 = 1 #{!} 2, Streams % 2, Hidden % 512]>(half));
    }
    // SAFETY: as above.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> = unsafe { h.view_mut().reshape() };
    sum.view().to_hbm_view(&mut device.tdma, out);
}

/// [`combine_tail`] without copies within HBM: the same passes on the same values.
fn combine_tail_g(
    device: &mut Device,
    acc: CDm,
    (rows, sh, gates, hs): (CDm<m![G16 / 8, G8]>, CDm, CDm<m![G64, Streams]>, QLine),
    h: &mut StreamRows,
) {
    // The shared gate: bf16(sigmoid(logit)), the logit in lane 0 of each row's 16.
    let ld = rows.view().tile::<m![G16 / 8], 1, m![1 # 32, G8]>(0);
    let sg: CDm<m![G8]> = device
        .main
        .begin(ld)
        .fetch::<m![1], m![G8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![G8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G8 / 4], m![G8 % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![1], m![G8]>()
        .vector_final()
        .cast::<bf16, m![G8 # 16]>()
        .commit_trim::<m![G8]>()
        .commit();
    // SAFETY: lane 0 holds the gate; `[1 # 8]` reads it as the row's scalar.
    let sg: CDm<m![1 # 8]> = unsafe { sg.reshape() };
    let sgv: VrfTensor<f32, Chip, CCl, CSl2, m![1 # 8]> = device
        .sub
        .begin(sg.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let s: CDm = device
        .main
        .begin(sh.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sgv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(sgv);
    let y = combine_op(device, &acc, &s, FpBinaryOp::AddF);
    inject_quarters(device, h, &hs, &y, &gates);
}

/// [`combine_op`] with `b` one of the gathered terms.
fn add_term(device: &mut Device, a: DmTensorView<'_, bf16, Chip, CCl, CSl2, m![Hidden % 512]>, b: DmTensorView<'_, bf16, Chip, CCl, CSl2, m![1 # 8, Hidden % 512]>) -> CDm {
    let bv: VrfTensor<f32, Chip, CCl, CSl2, m![Hidden % 512]> = device
        .sub
        .begin(b)
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(a)
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `QWEN4_COMBINE_G=0`: [`moe_combine_wide`], a copied offset table and a gather for each of the 8 picks.
fn combine_g() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_COMBINE_G").map_or(true, |v| v != "0"))
}

/// `QWEN4_COMBINE_X4=0`: [`moe_combine_wide_g`] a chunk, [`moe_combine_wide_x4`] a group of four chunks.
fn combine_x4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_COMBINE_X4").map_or(true, |v| v != "0"))
}

/// [`moe_combine_wide`] with the 8 terms of every row in one gather by the picks as the host wrote them, and no
/// copies within HBM.
#[device(chip = 1)]
pub fn moe_combine_wide_g(
    device: &mut Device,
    terms: &WTerms,
    picks: &PickOffsets,
    shared: &Rows<Hidden>,
    sgl: &Rows<G16>,
    gates: &Rows<Gates>,
    h: &mut StreamRows,
) {
    let all: CDm<m![Picks, Hidden % 512]> =
        terms.gather::<m![TermRowsW], m![Hidden]>().by_byte_offsets(picks).to_dm(&mut device.tdma);
    let term = |k: usize| all.view().tile::<m![Picks], 1, m![1 # 8, Hidden % 512]>(k);
    // The other loads run beside the sums, one between two passes.
    let gates = load_gate_rows(device, gates);
    let acc = add_term(device, term(0).unpad::<m![Hidden % 512]>(), term(1));
    let acc = add_term(device, acc.view(), term(2));
    let hs = load_quarters(device, h);
    let acc = add_term(device, acc.view(), term(3));
    let acc = add_term(device, acc.view(), term(4));
    // The gate rows whole: taking 8 lanes of each first copied them within HBM, 15.1k cycles of the kernel's 76k.
    let rows: CDm<m![G16 / 8, G8]> = {
        // SAFETY: 256 lanes are 32 groups of 8 in order.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G16 / 8, G8]> = unsafe { sgl.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let acc = add_term(device, acc.view(), term(5));
    let sh: CDm = shared.to_dm(&mut device.tdma);
    let acc = add_term(device, acc.view(), term(6));
    let acc = add_term(device, acc.view(), term(7));
    combine_tail_g(device, acc, (rows, sh, gates, hs), h);
}

/// The five loads [`moe_combine_wide_g`] does for a chunk: the gather of its 8 terms, the gate rows, the streams
/// in quarters, the sgl rows and the shared rows.
struct CombineIn {
    all: CDm<m![Picks, Hidden % 512]>,
    gates: CDm<m![G64, Streams]>,
    hs: QLine,
    rows: CDm<m![G16 / 8, G8]>,
    sh: CDm,
}

impl CombineIn {
    /// Empty DM tensors, one piece filled at a time by the prefetches.
    fn empty() -> Self {
        Self {
            all: DmTensor::new(),
            gates: DmTensor::new(),
            hs: DmTensor::new(),
            rows: DmTensor::new(),
            sh: DmTensor::new(),
        }
    }
}

/// Piece 0, the gather: the longest load of the five (5,842 cycles), so the prefetch issues it first.
fn combine_all(device: &mut Device, terms: &WTerms, picks: &PickOffsets) -> CDm<m![Picks, Hidden % 512]> {
    terms.gather::<m![TermRowsW], m![Hidden]>().by_byte_offsets(picks).to_dm(&mut device.tdma)
}

/// Piece 1, the gate rows.
fn combine_gate_rows(device: &mut Device, gates: &Rows<Gates>) -> CDm<m![G64, Streams]> {
    load_gate_rows(device, gates)
}

/// Piece 2, the streams in quarters.
fn combine_hs(device: &mut Device, h: &StreamRows) -> QLine {
    load_quarters(device, h)
}

/// Piece 3, the sgl rows.
fn combine_rows(device: &mut Device, sgl: &Rows<G16>) -> CDm<m![G16 / 8, G8]> {
    // SAFETY: 256 lanes are 32 groups of 8 in order.
    let v: HbmTensorView<'_, bf16, Chip, m![Chunk, G16 / 8, G8]> = unsafe { sgl.view().reshape() };
    v.to_dm(&mut device.tdma)
}

/// Piece 4, the shared rows.
fn combine_shared(device: &mut Device, shared: &Rows<Hidden>) -> CDm {
    shared.to_dm(&mut device.tdma)
}

/// The seven add_term passes of [`moe_combine_wide_g`] in its order, then its tail, with
/// `prefetch(device, 0..=4)` between the passes: the next chunk's loads (0 the gather, 1 the gate rows,
/// 2 the streams, 3 the sgl rows, 4 the shared rows) run beside these passes. No pass, no order of sums
/// changes, so the bits stay.
fn combine_sums(
    device: &mut Device,
    input: CombineIn,
    h: &mut StreamRows,
    mut prefetch: impl FnMut(&mut Device, usize),
) {
    let CombineIn { all, gates, hs, rows, sh } = input;
    let term = |k: usize| all.view().tile::<m![Picks], 1, m![1 # 8, Hidden % 512]>(k);
    prefetch(device, 0);
    let acc = add_term(device, term(0).unpad::<m![Hidden % 512]>(), term(1));
    prefetch(device, 1);
    let acc = add_term(device, acc.view(), term(2));
    prefetch(device, 2);
    let acc = add_term(device, acc.view(), term(3));
    prefetch(device, 3);
    let acc = add_term(device, acc.view(), term(4));
    prefetch(device, 4);
    let acc = add_term(device, acc.view(), term(5));
    let acc = add_term(device, acc.view(), term(6));
    let acc = add_term(device, acc.view(), term(7));
    combine_tail_flat(device, acc, (rows, sh, gates, hs), h);
}

/// [`inject_quarters`]'s two halves written out by the macro: a `for` on the chip lets nothing run beside it,
/// and this copy is [`moe_combine_wide_x4`]'s.
macro_rules! inject_half {
    ($device:expr, $t:expr, $hs:expr, $sum:expr, $half:expr) => {{
        type H8 = m![Streams % 2, Hidden % 512 / 8];
        type H4 = m![Streams % 2, Hidden % 512 / 4];
        type Half = m![Streams / 2 = 1 # 2, Streams % 2, Hidden % 512];
        let tv: VrfTensor<f32, Chip, CCl, CSl2, m![Streams % 2, Hidden % 512]> = $device
            .sub
            .begin($t.view().tile::<m![Streams / 2], 1, Half>($half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .to_vrf();
        $device
            .main
            .begin($hs.view().tile::<m![Streams / 2], 1, Half>($half))
            .fetch::<H8, m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<H8, m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<H4, m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &tv)
            .vector_widen_concat::<H8, m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                $sum
                    .view_mut()
                    .tile::<m![Streams / 2], 1, m![Streams / 2 = 1 #{!} 2, Streams % 2, Hidden % 512]>($half),
            );
    }};
}

/// [`inject_quarters`] with the two halves written out.
pub(crate) fn inject_quarters_flat(device: &mut Device, h: &mut StreamRows, hs: &QLine, y: &CDm, gates: &CDm<m![G64, Streams]>) {
    type T8 = m![Streams, Hidden % 512 / 8];
    type T4 = m![Streams, Hidden % 512 / 4];
    // As FP32 first: a fetch takes one FP32 value a step, not one BF16.
    let g2: CDm32<m![Streams]> = device
        .main
        .begin(gates.view().tile::<m![G64], 1, m![1 # 64, Streams]>(0))
        .fetch::<m![1], m![Streams]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Streams # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Streams]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![Streams # 8]>()
        .vector_final()
        .commit_trim::<m![Streams]>()
        .commit();
    let g2: VrfTensor<f32, Chip, CCl, CSl2, m![Streams, 1 # 8]> = device
        .sub
        .begin(g2.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .collect::<m![Streams], m![1 # 8]>()
        .to_vrf();
    let t: QLine = device
        .main
        .begin(y.view())
        .fetch::<T8, m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<T8, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<T4, m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g2)
        .vector_widen_concat::<T8, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut sum: QLine = DmTensor::new();
    inject_half!(device, t, hs, sum, 0);
    inject_half!(device, t, hs, sum, 1);
    // SAFETY: as above.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> = unsafe { h.view_mut().reshape() };
    sum.view().to_hbm_view(&mut device.tdma, out);
}

/// [`combine_tail_g`] calling [`inject_quarters_flat`], for [`moe_combine_wide_x4`] only.
fn combine_tail_flat(
    device: &mut Device,
    acc: CDm,
    (rows, sh, gates, hs): (CDm<m![G16 / 8, G8]>, CDm, CDm<m![G64, Streams]>, QLine),
    h: &mut StreamRows,
) {
    // The shared gate: bf16(sigmoid(logit)), the logit in lane 0 of each row's 16.
    let ld = rows.view().tile::<m![G16 / 8], 1, m![1 # 32, G8]>(0);
    let sg: CDm<m![G8]> = device
        .main
        .begin(ld)
        .fetch::<m![1], m![G8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![G8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G8 / 4], m![G8 % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![1], m![G8]>()
        .vector_final()
        .cast::<bf16, m![G8 # 16]>()
        .commit_trim::<m![G8]>()
        .commit();
    // SAFETY: lane 0 holds the gate; `[1 # 8]` reads it as the row's scalar.
    let sg: CDm<m![1 # 8]> = unsafe { sg.reshape() };
    let sgv: VrfTensor<f32, Chip, CCl, CSl2, m![1 # 8]> = device
        .sub
        .begin(sg.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let s: CDm = device
        .main
        .begin(sh.view())
        .fetch::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 512 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sgv)
        .vector_widen_concat::<m![Hidden % 512 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(sgv);
    let y = combine_op(device, &acc, &s, FpBinaryOp::AddF);
    inject_quarters_flat(device, h, &hs, &y, &gates);
}

/// Four chunks' [`moe_combine_wide_g`] in one launch: chunk i+1's five loads are chunk i's sums' prefetches,
/// so their transfers run beside the passes before them. The gathers all read the one `terms` table.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_combine_wide_x4(
    device: &mut Device,
    terms: &WTerms,
    picks: (&PickOffsets, &PickOffsets, &PickOffsets, &PickOffsets),
    shared: (&Rows<Hidden>, &Rows<Hidden>, &Rows<Hidden>, &Rows<Hidden>),
    sgl: (&Rows<G16>, &Rows<G16>, &Rows<G16>, &Rows<G16>),
    gates: (&Rows<Gates>, &Rows<Gates>, &Rows<Gates>, &Rows<Gates>),
    h: (&mut StreamRows, &mut StreamRows, &mut StreamRows, &mut StreamRows),
) {
    let (p0, p1, p2, p3) = picks;
    let (c0, c1, c2, c3) = shared;
    let (g0, g1, g2, g3) = sgl;
    let (a0, a1, a2, a3) = gates;
    let (h0, h1, h2, h3) = h;
    // Chunk 0's five loads, the gather first.
    let in0 = CombineIn {
        all: combine_all(device, terms, p0),
        gates: combine_gate_rows(device, a0),
        hs: combine_hs(device, h0),
        rows: combine_rows(device, g0),
        sh: combine_shared(device, c0),
    };
    let mut in1 = CombineIn::empty();
    combine_sums(device, in0, h0, |d, piece| match piece {
        0 => in1.all = combine_all(d, terms, p1),
        1 => in1.gates = combine_gate_rows(d, a1),
        2 => in1.hs = combine_hs(d, h1),
        3 => in1.rows = combine_rows(d, g1),
        _ => in1.sh = combine_shared(d, c1),
    });
    let mut in2 = CombineIn::empty();
    combine_sums(device, in1, h1, |d, piece| match piece {
        0 => in2.all = combine_all(d, terms, p2),
        1 => in2.gates = combine_gate_rows(d, a2),
        2 => in2.hs = combine_hs(d, h2),
        3 => in2.rows = combine_rows(d, g2),
        _ => in2.sh = combine_shared(d, c2),
    });
    let mut in3 = CombineIn::empty();
    combine_sums(device, in2, h2, |d, piece| match piece {
        0 => in3.all = combine_all(d, terms, p3),
        1 => in3.gates = combine_gate_rows(d, a3),
        2 => in3.hs = combine_hs(d, h3),
        3 => in3.rows = combine_rows(d, g3),
        _ => in3.sh = combine_shared(d, c3),
    });
    combine_sums(device, in3, h3, |_, _| {});
}

/// [`moe_combine_wide_g`] against [`moe_combine_wide`] on random rows, twice, the streams uploaded again before every
/// run: values whose bits differ, non-finite ones, the largest, then microseconds a launch.
pub async fn combine_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut random = |count: usize, scale: f32| -> Vec<bf16> {
        (0..count).map(|_| bf16::from_f32(scale * (2.0 * ((next() >> 40) as f32 / (1u64 << 24) as f32) - 1.0))).collect()
    };
    const ROW: usize = 2048 * 2;
    // The whole table's bytes, as the kernels declare them; random rows where the picks point.
    let mut rows = vec![bf16::from_f32(0.0); TermRowsW::SIZE * Hidden::SIZE];
    let at = |i: usize| (i * 7919 + 13) % TermRowsW::SIZE;
    for i in 0..1024 {
        let from = at(i) * Hidden::SIZE;
        rows[from..from + Hidden::SIZE].copy_from_slice(&random(Hidden::SIZE, 1.0));
    }
    let terms: WTerms = HostTensor::<bf16, m![TermRowsW, Hidden]>::from_vec(rows).to_hbm(&mut device.pdma).await.map_err(other)?;
    let picks: Vec<i32> = (0..1024).map(|i| (at(i) * ROW) as i32).collect();
    let picks: PickOffsets = HostTensor::<i32, m![Picks, Chunk]>::from_vec(picks).to_hbm(&mut device.pdma).await.map_err(other)?;
    let shared: Rows<Hidden> = upload::<m![Chunk, Hidden]>(device, random(Chunk::SIZE * Hidden::SIZE, 1.0)).await?;
    let sgl: Rows<G16> = upload::<m![Chunk, G16]>(device, random(Chunk::SIZE * G16::SIZE, 4.0)).await?;
    let gates: Rows<Gates> = upload::<m![Chunk, Gates]>(device, random(Chunk::SIZE * Gates::SIZE, 1.0)).await?;
    let base = random(Lines::SIZE * Hidden::SIZE, 1.0);
    let mut report = Vec::new();
    for _ in 0..2 {
        let mut old: StreamRows = upload::<m![Lines, Hidden]>(device, base.clone()).await?;
        let mut new: StreamRows = upload::<m![Lines, Hidden]>(device, base.clone()).await?;
        launch(moe_combine_wide, (&mut *device, &terms, &picks, &shared, &sgl, &gates, &mut old)).await.map_err(other)?;
        launch(moe_combine_wide_g, (&mut *device, &terms, &picks, &shared, &sgl, &gates, &mut new)).await.map_err(other)?;
        let (a, b) = (fetch(device, old).await?, fetch(device, new).await?);
        report.push((format!("combine differ of {}", a.len()), a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as f64));
        report.push(("combine non-finite".into(), b.iter().filter(|v| !v.to_f32().is_finite()).count() as f64));
        report.push(("combine largest".into(), f64::from(b.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())))));
        report.push(("combine changed".into(), b.iter().zip(&base).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as f64));
    }
    macro_rules! time {
        ($name:literal, $kernel:expr) => {{
            let mut h: StreamRows = upload::<m![Lines, Hidden]>(device, base.clone()).await?;
            let t = std::time::Instant::now();
            let mut work = Vec::new();
            for _ in 0..n {
                let args = (&mut *device, &terms, &picks, &shared, &sgl, &gates, &mut h);
                work.push(super::qwen4_arena::pending(launch($kernel, args).submit()));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    time!("combine old us", moe_combine_wide);
    time!("combine new us", moe_combine_wide_g);
    // The four-chunk kernel against four single-chunk launches: four chunks with different picks, each set
    // pointing at the check's random rows through another permutation of `at` (odd multipliers keep them
    // permutations of 0..1024), its own shared rows, sgl, gates and streams.
    let mut pick4 = Vec::new();
    for (s, b) in [(3usize, 11usize), (5, 23), (7, 37), (9, 51)] {
        let picks: Vec<i32> = (0..1024).map(|i| (at((i * s + b) % 1024) * ROW) as i32).collect();
        pick4.push(HostTensor::<i32, m![Picks, Chunk]>::from_vec(picks).to_hbm(&mut device.pdma).await.map_err(other)?);
    }
    let mut shared4 = Vec::new();
    let mut sgl4 = Vec::new();
    let mut gates4 = Vec::new();
    for _ in 0..4 {
        shared4.push(upload::<m![Chunk, Hidden]>(device, random(Chunk::SIZE * Hidden::SIZE, 1.0)).await?);
        sgl4.push(upload::<m![Chunk, G16]>(device, random(Chunk::SIZE * G16::SIZE, 4.0)).await?);
        gates4.push(upload::<m![Chunk, Gates]>(device, random(Chunk::SIZE * Gates::SIZE, 1.0)).await?);
    }
    let base4: Vec<Vec<bf16>> = (0..4).map(|_| random(Lines::SIZE * Hidden::SIZE, 1.0)).collect();
    for _ in 0..2 {
        // The streams uploaded again before every run: one set for the four launches, an equal second for the one.
        let mut old4: Vec<StreamRows> = Vec::new();
        let mut new4: Vec<StreamRows> = Vec::new();
        for b in &base4 {
            old4.push(upload::<m![Lines, Hidden]>(device, b.clone()).await?);
            new4.push(upload::<m![Lines, Hidden]>(device, b.clone()).await?);
        }
        for c in 0..4 {
            launch(
                moe_combine_wide_g,
                (&mut *device, &terms, &pick4[c], &shared4[c], &sgl4[c], &gates4[c], &mut old4[c]),
            )
            .await
            .map_err(other)?;
        }
        let [n0, n1, n2, n3] = &mut new4[..] else { unreachable!() };
        launch(
            moe_combine_wide_x4,
            (
                &mut *device,
                &terms,
                (&pick4[0], &pick4[1], &pick4[2], &pick4[3]),
                (&shared4[0], &shared4[1], &shared4[2], &shared4[3]),
                (&sgl4[0], &sgl4[1], &sgl4[2], &sgl4[3]),
                (&gates4[0], &gates4[1], &gates4[2], &gates4[3]),
                (n0, n1, n2, n3),
            ),
        )
        .await
        .map_err(other)?;
        for c in 0..4 {
            let (a, b) = (
                fetch::<m![Lines, Hidden]>(device, unsafe { old4[c].view().alias() }).await?,
                fetch::<m![Lines, Hidden]>(device, unsafe { new4[c].view().alias() }).await?,
            );
            report.push((
                format!("combine x4 chunk {c} differ of {}", a.len()),
                a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as f64,
            ));
        }
        // The control: chunk 0 of the new against chunk 1 of the old, different picks, so nearly all differ.
        let (a, b) = (
            fetch::<m![Lines, Hidden]>(device, unsafe { new4[0].view().alias() }).await?,
            fetch::<m![Lines, Hidden]>(device, unsafe { old4[1].view().alias() }).await?,
        );
        report.push((
            format!("combine x4 control, unlike of {}", a.len()),
            a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() as f64,
        ));
    }
    // n rounds of the four launches against n of the one kernel.
    let mut h4: Vec<StreamRows> = Vec::new();
    for b in &base4 {
        h4.push(upload::<m![Lines, Hidden]>(device, b.clone()).await?);
    }
    let t = std::time::Instant::now();
    let mut work = Vec::new();
    for _ in 0..n {
        for c in 0..4 {
            let args = (&mut *device, &terms, &pick4[c], &shared4[c], &sgl4[c], &gates4[c], &mut h4[c]);
            work.push(super::qwen4_arena::pending(launch(moe_combine_wide_g, args).submit()));
        }
    }
    for w in work {
        w.await?;
    }
    report.push(("combine four us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    let t = std::time::Instant::now();
    let mut work = Vec::new();
    for _ in 0..n {
        let [h0, h1, h2, h3] = &mut h4[..] else { unreachable!() };
        let args = (
            &mut *device,
            &terms,
            (&pick4[0], &pick4[1], &pick4[2], &pick4[3]),
            (&shared4[0], &shared4[1], &shared4[2], &shared4[3]),
            (&sgl4[0], &sgl4[1], &sgl4[2], &sgl4[3]),
            (&gates4[0], &gates4[1], &gates4[2], &gates4[3]),
            (h0, h1, h2, h3),
        );
        work.push(super::qwen4_arena::pending(launch(moe_combine_wide_x4, args).submit()));
    }
    for w in work {
        w.await?;
    }
    report.push(("combine x4 us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}

/// One chunk MoE half's buffers, sized for the maximum routing table.
pub struct MoeScratch {
    x: HbmBuffer,
    gates: HbmBuffer,
    logits: HbmBuffer,
    shared: HbmBuffer,
    sgl: HbmBuffer,
    xc: HbmBuffer,
    xs: HbmBuffer,
    table: HbmBuffer,
    src: HbmBuffer,
    csrc: HbmBuffer,
    ssrc: HbmBuffer,
    ws: HbmBuffer,
    picks: HbmBuffer,
    terms: HbmBuffer,
}

impl MoeScratch {
    fn new(device: &mut Device) -> io::Result<Self> {
        const ROW: usize = 2048 * 2;
        let items = TermRows::SIZE / 8;
        Ok(Self {
            x: buffer(device, 128 * ROW)?,
            gates: buffer(device, 128 * Gates::SIZE * 2)?,
            logits: buffer(device, 128 * Experts::SIZE * 2)?,
            shared: buffer(device, 128 * ROW)?,
            sgl: buffer(device, 128 * G16::SIZE * 2)?,
            xc: buffer(device, ChunkCodes::size())?,
            xs: buffer(device, ChunkScales::size())?,
            table: buffer(device, items * 8)?,
            src: buffer(device, items * 32)?,
            csrc: buffer(device, items * 32)?,
            ssrc: buffer(device, items * 32)?,
            ws: buffer(device, items * 256)?,
            picks: buffer(device, PickOffsets::size())?,
            terms: buffer(device, TermRows::SIZE * ROW)?,
        })
    }
}

/// The MoE half's buffers for one step's users (innergate, `QWEN4_STEP_BATCH`): the chunk front's
/// outputs, the 16 rows' routing and their routed sums. `routed` starts zero, but a step's kernel
/// (`qwen4_bank::bank_rows16`, or `bank_rows8` for at most 8 users) writes only its users' rows:
/// rows of absent users may hold an earlier step's sums; the combine works row by row, so they only
/// reach absent users' rows.
pub struct MoeUsersScratch {
    x: HbmBuffer,
    gates: HbmBuffer,
    logits: HbmBuffer,
    shared: HbmBuffer,
    sgl: HbmBuffer,
    routed: HbmBuffer,
    picked: HbmBuffer,
    weights: HbmBuffer,
}

impl MoeUsersScratch {
    /// The first 16 rows' output gates.
    pub fn gates16(&self) -> io::Result<super::qwen4_front16::Rows<Gates>> {
        tensor(&self.gates.alias(..super::qwen4_front16::Rows::<Gates>::size()).map_err(other)?)
    }

    pub async fn new(device: &mut Device) -> io::Result<Self> {
        const ROW: usize = 2048 * 2;
        let routed = buffer(device, 128 * ROW)?;
        let mut zeros: Rows<Hidden> = tensor(&routed)?;
        write_into(device, vec![bf16::from_f32(0.0); 128 * Hidden::SIZE], &mut zeros).await?;
        Ok(Self {
            x: buffer(device, 128 * ROW)?,
            gates: buffer(device, 128 * Gates::SIZE * 2)?,
            logits: buffer(device, 128 * Experts::SIZE * 2)?,
            shared: buffer(device, 128 * ROW)?,
            sgl: buffer(device, 128 * G16::SIZE * 2)?,
            routed,
            picked: buffer(device, 16 * 2 * 8)?,
            weights: buffer(device, 16 * 8 * 32)?,
        })
    }

    /// QWEN4_PICK_LOG=path (measurements only: waits for the layer): appends the experts the step's
    /// `users` rows just picked at `layer`, one line `layer e,e,.. e,e,..` with a group a user.
    pub async fn log_picks(
        &self,
        device: &mut Device,
        path: &std::ffi::OsStr,
        layer: usize,
        users: usize,
    ) -> io::Result<()> {
        use std::io::Write;
        let mut bytes = vec![0u8; self.picked.size()];
        self.picked
            .slice(0, ..)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut bytes)
            .await
            .map_err(other)?;
        let mut line = layer.to_string();
        for row in bytes.chunks(16).take(users) {
            // Two words of four experts, each in the low half of its 8 bytes.
            let picks: Vec<String> = row[..4]
                .iter()
                .chain(&row[8..12])
                .map(u8::to_string)
                .collect();
            line.push(' ');
            line.push_str(&picks.join(","));
        }
        line.push('\n');
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .write_all(line.as_bytes())
    }
}

/// A MoE layer's weights for a chunk (v1).
pub struct MoeParts2<'a> {
    pub offset: &'a Row<Wide>,
    pub mixer: (
        &'a Dense<Wide, Rank>,
        &'a Dense<Rank, Wide>,
        &'a Dense<Wide, Gates>,
    ),
    pub router: &'a Dense<Hidden, Experts>,
    pub gate16: &'a GateRows16,
    pub shared: (
        &'a Dense<Hidden, Narrow>,
        &'a Dense<Hidden, Narrow>,
        &'a Dense<Narrow, Hidden>,
    ),
    pub bank: &'a HbmBuffer,
    /// The bank's `qwen4_batch` scale tables (gate/up, down).
    pub tables: Option<(&'a HbmBuffer, &'a HbmBuffer)>,
    /// The bank's `qwen4_experts_wide` scale tables (gate/up, down).
    pub wide: Option<(&'a HbmBuffer, &'a HbmBuffer)>,
}

/// The shared gate row as `GateRows16` (row 0; rows 1-255 zero: fom's row projection needs 256 outputs).
pub async fn gate_rows16(device: &mut Device, row: &Row<Hidden>) -> io::Result<GateRows16> {
    let mut values = row
        .to_host::<m![Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    values.resize(256 * 2048, bf16::from_f32(0.0));
    upload::<m![G16, Hidden]>(device, values).await
}

/// The MoE half over a chunk (v1): the streams `h` in place on the device; the host reads only
/// the router logits and writes one routing table.
pub async fn moe_half_rows2(
    device: &mut Device,
    parts: &MoeParts2<'_>,
    offsets: &Rows<Wide>,
    h: &mut StreamRows,
    scratch: &MoeScratch,
) -> io::Result<()> {
    let t0 = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut x: Rows<Hidden> = tensor(&scratch.x)?;
    let mut gates: Rows<Gates> = tensor(&scratch.gates)?;
    let mut logits: Rows<Experts> = tensor(&scratch.logits)?;
    let mut shared: Rows<Hidden> = tensor(&scratch.shared)?;
    let mut sgl: Rows<G16> = tensor(&scratch.sgl)?;
    launch(
        moe_front_rows2,
        (
            &mut *device,
            offsets,
            parts.mixer,
            parts.router,
            parts.gate16,
            parts.shared,
            &*h,
            (&mut x, &mut gates, &mut logits, &mut shared, &mut sgl),
        ),
    )
    .await
    .map_err(other)?;
    // v4 experts (default): the chunk's rows quantized once.
    let v4 = std::env::var_os("QWEN4_EXPERTS_V3").is_none();
    let (xc_b, xs_b) = (
        scratch.xc.alias(..).map_err(other)?,
        scratch.xs.alias(..).map_err(other)?,
    );
    if v4 {
        let mut xc: ChunkCodes = tensor(&xc_b)?;
        let mut xs: ChunkScales = tensor(&xs_b)?;
        launch(quantize_x_rows, (&mut *device, &x, &mut xc, &mut xs))
            .await
            .map_err(other)?;
    }
    let logits = fetch(device, logits).await?;
    let front = ms(t0);
    let t1 = std::time::Instant::now();
    const ROW: usize = 2048 * 2;
    let mut by_expert: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); 256];
    for r in 0..128 {
        let (picks, w) = route_row(&logits[r * 256..(r + 1) * 256]);
        for k in 0..8 {
            by_expert[picks[k]].push((r, k, w[k]));
        }
    }
    let mut items: Vec<(usize, Vec<(usize, usize, f32)>)> = Vec::new();
    for (e, rows) in by_expert.into_iter().enumerate() {
        for c in rows.chunks(8) {
            items.push((e, c.to_vec()));
        }
    }
    let launches = items.len().div_ceil(16);
    if launches * 16 * 8 > TermRows::SIZE {
        return Err(io::Error::other("too many expert items for one chunk"));
    }
    let n = launches * 16;
    let mut table = vec![0i32; n * 2];
    let mut src = vec![0i32; n * 8];
    let mut csrc = vec![0i32; n * 8];
    let mut ssrc = vec![0i32; n * 8];
    let mut ws = vec![0f32; n * 64];
    let mut picks = vec![0i32; 8 * 128];
    for (i, (e, rows)) in items.iter().enumerate() {
        table[2 * i] = *e as i32;
        for (j, &(r, k, w)) in rows.iter().enumerate() {
            src[i * 8 + j] = (r * ROW) as i32;
            csrc[i * 8 + j] = (r * 2048) as i32;
            ssrc[i * 8 + j] = (r * 512) as i32;
            ws[(i * 8 + j) * 8] = w;
            picks[k * 128 + r] = ((i * 8 + j) * ROW) as i32;
        }
    }
    let table_b = scratch.table.alias(..n * 8).map_err(other)?;
    let src_b = scratch.src.alias(..n * 32).map_err(other)?;
    let csrc_b = scratch.csrc.alias(..n * 32).map_err(other)?;
    let ssrc_b = scratch.ssrc.alias(..n * 32).map_err(other)?;
    let ws_b = scratch.ws.alias(..n * 256).map_err(other)?;
    {
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (tb, sb, wb) = (
            bytes(&table),
            bytes(&src),
            ws.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let (mut tp, mut sp, mut wp) = (
            table_b.alias(..).map_err(other)?,
            src_b.alias(..).map_err(other)?,
            ws_b.alias(..).map_err(other)?,
        );
        let pairs = vec![
            (tb.as_slice(), tp.slice_mut(0, ..).map_err(other)?),
            (sb.as_slice(), sp.slice_mut(0, ..).map_err(other)?),
            (wb.as_slice(), wp.slice_mut(0, ..).map_err(other)?),
        ];
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        let (cb, sb2) = (bytes(&csrc), bytes(&ssrc));
        let (mut cp, mut sp2) = (
            csrc_b.alias(..).map_err(other)?,
            ssrc_b.alias(..).map_err(other)?,
        );
        let pairs = vec![
            (cb.as_slice(), cp.slice_mut(0, ..).map_err(other)?),
            (sb2.as_slice(), sp2.slice_mut(0, ..).map_err(other)?),
        ];
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let picks_host = picks.clone();
    let routes: Vec<([usize; 8], [f32; 8])> = (0..128)
        .map(|r| route_row(&logits[r * 256..(r + 1) * 256]))
        .collect();
    let mut picked: PickOffsets = tensor(&scratch.picks)?;
    write_into(device, picks, &mut picked).await?;
    let picks = picked;
    let terms_b = scratch.terms.alias(..).map_err(other)?;
    let route = ms(t1);
    let t2 = std::time::Instant::now();
    let mut work = Vec::new();
    for l in 0..launches {
        let al =
            |b: &HbmBuffer, per: usize| b.alias(l * 16 * per..(l + 1) * 16 * per).map_err(other);
        let t: ItemExperts = tensor(&al(&table_b, 8)?)?;
        let s: ItemOffsets = tensor(&al(&src_b, 32)?)?;
        let w: ItemWeights = tensor(&al(&ws_b, 256)?)?;
        let mut o: ItemRows = tensor(&al(&terms_b, 8 * ROW)?)?;
        work.push(super::qwen4_arena::pending(if v4 {
            let co: ItemOffsetsFlat = tensor(&al(&csrc_b, 32)?)?;
            let so: ItemOffsetsFlat = tensor(&al(&ssrc_b, 32)?)?;
            let xc: ChunkCodes = tensor(&xc_b)?;
            let xr: ChunkScaleRows = tensor(&xs_b)?;
            launch(
                experts_rows6,
                (
                    &mut *device,
                    parts.bank,
                    &t,
                    (&co, &so),
                    (&xc, &xr),
                    &w,
                    &mut o,
                ),
            )
            .submit()
        } else if std::env::var_os("QWEN4_EXPERTS_SINGLE").is_some() {
            launch(
                experts_rows2,
                (&mut *device, parts.bank, &t, &s, &x, &w, &mut o),
            )
            .submit()
        } else {
            launch(
                experts_rows3,
                (&mut *device, parts.bank, &t, &s, &x, &w, &mut o),
            )
            .submit()
        }));
    }
    for w in work {
        w.await?;
    }
    let experts = ms(t2);
    if std::env::var_os("QWEN4_BATCH_CHECK").is_some() {
        batch_check(device, parts, x, &terms_b, &picks_host, &routes).await?;
    }
    let t3 = std::time::Instant::now();
    let terms: Terms = tensor(&terms_b)?;
    launch(
        moe_combine_rows,
        (&mut *device, &terms, &picks, &shared, &sgl, &gates, &mut *h),
    )
    .await
    .map_err(other)?;
    super::qwen4_profile::note(
        "prefill.moe",
        format!(
            "front {front:.1} route {route:.1} items {} launches {launches} experts {experts:.1} \
             combine {:.1} ms",
            items.len(),
            ms(t3)
        ),
    );
    Ok(())
}

/// The MoE half for one step's users (innergate, `QWEN4_STEP_BATCH`): the chunk front, the first
/// 16 rows' routing in one launch, their routed experts in one launch and the combine, all
/// submitted into `work` without waiting. `users` is the step's user count: at most 8 users take
/// `qwen4_bank::bank_rows8` (rows 0..8 only) unless `QWEN4_BANK_ROWS8` is "0"; else `bank_rows16`.
pub fn moe_half_users(
    device: &mut Device,
    parts: &MoeParts2<'_>,
    tables: &(super::qwen4_rows16::RowsRanks, super::qwen4_rows16::RowsShifts),
    offsets: &Rows<Wide>,
    h: &mut StreamRows,
    scratch: &MoeUsersScratch,
    users: usize,
    work: &mut Vec<super::qwen4_arena::Pending>,
) -> io::Result<()> {
    use super::qwen4_bank::{RowsPicked, RowsWeights, RowsX};
    let mut x: Rows<Hidden> = tensor(&scratch.x)?;
    let mut gates: Rows<Gates> = tensor(&scratch.gates)?;
    let mut logits: Rows<Experts> = tensor(&scratch.logits)?;
    let mut shared: Rows<Hidden> = tensor(&scratch.shared)?;
    let mut sgl: Rows<G16> = tensor(&scratch.sgl)?;
    let joined = super::qwen4_moe_layer16::joined(users);
    if joined > 0 {
        use super::qwen4_front16::first;
        use super::qwen4_moe_layer16::{moe_bank16, moe_layer16, moe_pick16};
        let (mut x, mut gates, mut logits, mut shared, mut sgl) =
            (first(&x)?, first(&gates)?, first(&logits)?, first(&shared)?, first(&sgl)?);
        let mut picked: RowsPicked = tensor(&scratch.picked)?;
        let mut weights: RowsWeights = tensor(&scratch.weights)?;
        let mut routed: RowsX = tensor(&scratch.routed.alias(..RowsX::size()).map_err(other)?)?;
        let (offsets, mut h) = (first(offsets)?, first(&*h)?);
        let (ranks, shifts) = tables;
        if joined == 1 {
            let args = (
                &mut *device,
                &offsets,
                parts.mixer,
                parts.router,
                parts.gate16,
                parts.shared,
                ranks,
                shifts,
                parts.bank,
                &mut h,
                (&mut x, &mut gates, &mut logits, &mut shared, &mut sgl),
                (&mut picked, &mut weights),
                &mut routed,
            );
            work.push(super::qwen4_arena::pending(launch(moe_layer16, args).submit()));
        } else {
            let args = (
                &mut *device,
                &offsets,
                parts.mixer,
                parts.router,
                parts.gate16,
                parts.shared,
                ranks,
                shifts,
                &h,
                (&mut x, &mut gates, &mut logits, &mut shared, &mut sgl),
                (&mut picked, &mut weights),
            );
            work.push(super::qwen4_arena::pending(launch(moe_pick16, args).submit()));
            let args = (
                &mut *device,
                parts.bank,
                (&picked, &weights),
                (&x, &gates, &shared, &sgl),
                &mut routed,
                &mut h,
            );
            work.push(super::qwen4_arena::pending(launch(moe_bank16, args).submit()));
        }
        return Ok(());
    }
    if super::qwen4_front16::front16() {
        use super::qwen4_front16::{first, front16_split, moe_front_rows16, moe_front_rows16_split};
        work.push(super::qwen4_arena::pending(
            if front16_split() && super::qwen4_front16_lap::front16_lap() {
launch(
                super::qwen4_front16_lap::moe_front_rows16_lap,
                (
                    &mut *device,
                    &first(offsets)?,
                    parts.mixer,
                    parts.router,
                    parts.gate16,
                    parts.shared,
                    &first(&*h)?,
                    (
                        &mut first(&x)?,
                        &mut first(&gates)?,
                        &mut first(&logits)?,
                        &mut first(&shared)?,
                        &mut first(&sgl)?,
                    ),
                ),
            ).submit()
} else if front16_split() {
launch(
                moe_front_rows16_split,
                (
                    &mut *device,
                    &first(offsets)?,
                    parts.mixer,
                    parts.router,
                    parts.gate16,
                    parts.shared,
                    &first(&*h)?,
                    (
                        &mut first(&x)?,
                        &mut first(&gates)?,
                        &mut first(&logits)?,
                        &mut first(&shared)?,
                        &mut first(&sgl)?,
                    ),
                ),
            ).submit()
} else {
launch(
                moe_front_rows16,
                (
                    &mut *device,
                    &first(offsets)?,
                    parts.mixer,
                    parts.router,
                    parts.gate16,
                    parts.shared,
                    &first(&*h)?,
                    (
                        &mut first(&x)?,
                        &mut first(&gates)?,
                        &mut first(&logits)?,
                        &mut first(&shared)?,
                        &mut first(&sgl)?,
                    ),
                ),
            ).submit()
},
        ));
    } else {
        work.push(super::qwen4_arena::pending(
            launch(
                moe_front_rows2,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    parts.router,
                    parts.gate16,
                    parts.shared,
                    &*h,
                    (&mut x, &mut gates, &mut logits, &mut shared, &mut sgl),
                ),
            )
            .submit(),
        ));
    }
    let (ranks, shifts) = tables;
    let mut picked: RowsPicked = tensor(&scratch.picked)?;
    let mut weights: RowsWeights = tensor(&scratch.weights)?;
    work.push(super::qwen4_arena::pending(
        launch(
            super::qwen4_rows16::route_rows16,
            (&mut *device, ranks, shifts, &logits, &mut picked, &mut weights),
        )
        .submit(),
    ));
    const X16: usize = 16 * 2048 * 2;
    let x16_b = scratch.x.alias(..X16).map_err(other)?;
    let routed16_b = scratch.routed.alias(..X16).map_err(other)?;
    let x16: RowsX = tensor(&x16_b)?;
    let mut routed16: RowsX = tensor(&routed16_b)?;
    // Each `#[device]` kernel is its own type, so the choice branches the launch, not the fn.
    if super::qwen4_bank8::bank8() {
        // All users' scales in two gathers, or a transfer for each expert's.
        let submit = if super::qwen4_bank8h::bank8h() { super::qwen4_bank8h::submit } else { super::qwen4_bank8::submit };
        work.push(submit(
            &mut *device,
            users,
            parts.bank,
            &picked,
            &weights,
            &x16,
            &mut routed16,
        ));
    } else if users <= 8 && std::env::var("QWEN4_BANK_ROWS8").as_deref() != Ok("0") {
        work.push(super::qwen4_arena::pending(
            if bank_early() {
                launch(
                    super::qwen4_bank::bank_rows8_early,
                    (&mut *device, parts.bank, &picked, &weights, &x16, &mut routed16),
                )
                .submit()
            } else {
                launch(
                    super::qwen4_bank::bank_rows8,
                    (&mut *device, parts.bank, &picked, &weights, &x16, &mut routed16),
                )
                .submit()
            },
        ));
    } else {
        work.push(super::qwen4_arena::pending(
            if bank_early() {
                launch(
                    super::qwen4_bank::bank_rows16_early,
                    (&mut *device, parts.bank, &picked, &weights, &x16, &mut routed16),
                )
                .submit()
            } else {
                launch(
                    super::qwen4_bank::bank_rows16,
                    (&mut *device, parts.bank, &picked, &weights, &x16, &mut routed16),
                )
                .submit()
            },
        ));
    }
    let routed: Rows<Hidden> = tensor(&scratch.routed)?;
    if super::qwen4_back16::back16() {
        use super::qwen4_front16::first;
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_back16::moe_combine_routed16,
                (
                    &mut *device,
                    &first(&routed)?,
                    &first(&shared)?,
                    &first(&sgl)?,
                    &first(&gates)?,
                    &mut first(&*h)?,
                ),
            )
            .submit(),
        ));
    } else {
        work.push(super::qwen4_arena::pending(
            launch(
                moe_combine_routed,
                (&mut *device, &routed, &shared, &sgl, &gates, &mut *h),
            )
            .submit(),
        ));
    }
    Ok(())
}

/// `qwen4_batch::experts_item` against the rows path on the chunk's busiest expert (up to 64 rows):
/// every term bit-compared (QWEN4_BATCH_CHECK).
async fn batch_check(
    device: &mut Device,
    parts: &MoeParts2<'_>,
    x: Rows<Hidden>,
    terms_b: &HbmBuffer,
    picks: &[i32],
    routes: &[([usize; 8], [f32; 8])],
) -> io::Result<()> {
    use super::qwen4_batch as qb;
    use super::qwen4_batch::{R as BR, Tok as BTok};
    let Some(tables) = parts.tables else {
        return Err(io::Error::other("no scale tables"));
    };
    let mut count = [0usize; 256];
    for (p, _) in routes {
        for &e in p {
            count[e] += 1;
        }
    }
    let e = (0..256)
        .max_by_key(|&e| (count[e], std::cmp::Reverse(e)))
        .unwrap();
    let mut rows = Vec::new();
    for (r, (p, w)) in routes.iter().enumerate() {
        for k in 0..8 {
            if p[k] == e && rows.len() < 64 {
                rows.push((r, k, w[k]));
            }
        }
    }
    let xh = fetch(device, x).await?;
    let mut pass = vec![bf16::from_f32(0.0); BTok::SIZE * Hidden::SIZE];
    pass[..xh.len()].copy_from_slice(&xh);
    let pass: qb::PassRows = upload::<m![BTok, Hidden]>(device, pass).await?;
    let mut src = vec![0i32; 64];
    let mut ws = vec![0f32; 64 * 8];
    for (j, &(r, _, w)) in rows.iter().enumerate() {
        src[j] = (r * 4096) as i32;
        ws[j * 8] = w;
    }
    let src: qb::ItemSrc = upload_i32::<m![BR]>(device, src).await?;
    let ws: qb::ItemW = upload_f32::<m![BR, 1 # 8]>(device, ws).await?;
    let et: HbmTensor<i32, Chip, m![1 # 2]> =
        upload_i32::<m![1 # 2]>(device, vec![e as i32, 0]).await?;
    let mut partials: qb::Partials = HbmTensor::alloc(device).map_err(other)?;
    let mut out: qb::ItemTerms = HbmTensor::alloc(device).map_err(other)?;
    let t = std::time::Instant::now();
    launch(
        qb::experts_item,
        (
            &mut *device,
            parts.bank,
            tables,
            &et,
            &pass,
            &src,
            &ws,
            &mut partials,
            &mut out,
        ),
    )
    .await
    .map_err(other)?;
    let dt = t.elapsed().as_secs_f64() * 1e3;
    let got = fetch(device, out).await?;
    let all: Terms = tensor(terms_b)?;
    let want = fetch(device, all).await?;
    let (mut differ, mut worst, mut far) = (0usize, 0f32, 0usize);
    for (j, &(r, k, _)) in rows.iter().enumerate() {
        let at = picks[k * 128 + r] as usize / 2;
        for c in 0..2048 {
            let (a, b) = (got[j * 2048 + c].to_f32(), want[at + c].to_f32());
            if a.to_bits() != b.to_bits() {
                differ += 1;
                let d = (a - b).abs() / b.abs().max(1e-3);
                worst = worst.max(d);
                if d > 0.02 {
                    far += 1;
                }
            }
        }
    }
    eprintln!(
        "qwen4 batch check: expert {e} rows {} launch {dt:.2} ms: {differ} of {} values differ,          {far} by over 2%, worst rel {worst:.4}",
        rows.len(),
        rows.len() * 2048
    );
    Ok(())
}

/// `moe_half_rows2` from host streams, for the check.
pub async fn moe_half_rows2_host(
    device: &mut Device,
    parts: &MoeParts2<'_>,
    h: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let offsets = row_offsets(device, parts.offset).await?;
    let mut input: StreamRows = upload::<m![Lines, Hidden]>(device, h).await?;
    let scratch = MoeScratch::new(device)?;
    moe_half_rows2(device, parts, &offsets, &mut input, &scratch).await?;
    fetch(device, input).await
}

/// A chunk's time, under QWEN4_PREFILL_LOG.
pub fn note_chunk(t0: std::time::Instant) {
    note_rows(t0, 128);
}

/// `rows` prompt rows prefilled since `t0`.
pub fn note_rows(t0: std::time::Instant, rows: usize) {
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    super::qwen4_profile::note(
        "prefill.chunk",
        format!(
            "{rows} rows in {ms:.1} ms ({:.0} tok/s)",
            rows as f64 * 1e3 / ms
        ),
    );
}

/// `experts_rows2` two items at a time (`qwen4_rows8::expert8_pair`).
#[device(chip = 1)]
pub fn experts_rows3(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    offsets: &ItemOffsets,
    x: &Rows<Hidden>,
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    for pair in 0..8 {
        let (ia, ib) = (2 * pair, 2 * pair + 1);
        let ea: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ia)
            .to_spm(&mut device.tdma);
        let eb: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ib)
            .to_spm(&mut device.tdma);
        let gather = |device: &mut Device, i: usize| {
            let mut idx: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
            offsets
                .view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
                .to_hbm_view(&mut device.tdma, idx.view_mut());
            let rows: HbmTensor<bf16, Chip, m![Row8, Hidden]> = Gather.forward(device, (x, &idx));
            let mut w: HbmTensor<f32, Chip, m![Row8, 1 # 8]> = HbmTensor::new();
            ws.view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
                .to_hbm_view(&mut device.tdma, w.view_mut());
            (rows, w)
        };
        let (xa, wa) = gather(device, ia);
        let (xb, wb) = gather(device, ib);
        let (ta, tb) = super::qwen4_rows8::expert8_pair(
            device,
            bank,
            (ea as usize * EXPERT_STRIDE, eb as usize * EXPERT_STRIDE),
            (&xa, &xb),
            (&wa, &wb),
        );
        let store =
            |device: &mut Device, i: usize, terms: super::qwen4_rows8::Run8, out: &mut ItemRows| {
                let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
                {
                    // SAFETY: the runs are the hidden rows in order.
                    let v: HbmTensorViewMut<
                        '_,
                        bf16,
                        Chip,
                        m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
                    > = unsafe { y.view_mut().reshape() };
                    terms.view().to_hbm_view(&mut device.tdma, v);
                }
                y.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
                );
            };
        store(device, ia, ta, out);
        store(device, ib, tb, out);
    }
}

// ---- PLE: the n-gram key and value projections of a chunk's rows at once ----

/// PLE and upload buffers for one prefill batch's chunks (`BATCH_CHUNKS`).
pub struct PleScratch {
    embeddings: Vec<HbmBuffer>,
    keys: Vec<HbmBuffer>,
    values: Vec<HbmBuffer>,
    gated: Vec<HbmBuffer>,
    /// Nine history rows for every run of a batch, then the batch's chunk rows.
    history: HbmBuffer,
    /// The launches' tensors, made once and kept across batches: a fresh alias uploads its
    /// address table at its first launch, which costs up to ~125 us.
    e_tensors: Vec<Rows<Hidden>>,
    key_tensors: Vec<Rows<Wide>>,
    value_tensors: Vec<Rows<super::qwen4_project::Square>>,
    gated_tensors: Vec<Rows<Wide>>,
    /// The kept huge-page host staging of `ple_device_runs`' upload, as `BatchScratch`'s.
    host: std::sync::Mutex<Option<super::qwen4_hugebuf::HugeBuf>>,
}

/// The host staging `ple_device_runs` keeps: every chunk's embeddings and every run's history.
const PLE_HOST: usize =
    BATCH_CHUNKS * (Chunk::SIZE * Hidden::SIZE * 2 + 9 * Wide::SIZE * 2);

impl PleScratch {
    fn new(device: &mut Device) -> io::Result<Self> {
        let mut make = |bytes| buffer(device, bytes);
        let embeddings: Vec<HbmBuffer> = (0..BATCH_CHUNKS)
            .map(|_| make(Chunk::SIZE * Hidden::SIZE * 2))
            .collect::<io::Result<_>>()?;
        let keys: Vec<HbmBuffer> = (0..BATCH_CHUNKS)
            .map(|_| make(Chunk::SIZE * Wide::SIZE * 2))
            .collect::<io::Result<_>>()?;
        let values: Vec<HbmBuffer> = (0..BATCH_CHUNKS)
            .map(|_| make(Chunk::SIZE * super::qwen4_project::Square::SIZE * 2))
            .collect::<io::Result<_>>()?;
        let gated: Vec<HbmBuffer> = (0..BATCH_CHUNKS)
            .map(|_| make(Chunk::SIZE * Wide::SIZE * 2))
            .collect::<io::Result<_>>()?;
        let history = make((9 * BATCH_CHUNKS + BATCH_CHUNKS * Chunk::SIZE) * Wide::SIZE * 2)?;
        let e_tensors: Vec<Rows<Hidden>> =
            embeddings.iter().map(|b| tensor(b)).collect::<io::Result<_>>()?;
        let key_tensors: Vec<Rows<Wide>> =
            keys.iter().map(|b| tensor(b)).collect::<io::Result<_>>()?;
        let value_tensors: Vec<Rows<super::qwen4_project::Square>> =
            values.iter().map(|b| tensor(b)).collect::<io::Result<_>>()?;
        let gated_tensors: Vec<Rows<Wide>> =
            gated.iter().map(|b| tensor(b)).collect::<io::Result<_>>()?;
        Ok(Self {
            embeddings,
            keys,
            values,
            gated,
            history,
            e_tensors,
            key_tensors,
            value_tensors,
            gated_tensors,
            host: Default::default(),
        })
    }

    /// The kept staging buffer, or a new one; as `BatchScratch::host_buffer`.
    fn host_buffer(&self) -> super::qwen4_hugebuf::HugeBuf {
        self.host
            .lock()
            .unwrap()
            .take()
            .unwrap_or_else(|| super::qwen4_hugebuf::HugeBuf::new(PLE_HOST))
    }

    fn keep_host_buffer(&self, buffer: super::qwen4_hugebuf::HugeBuf) {
        *self.host.lock().unwrap() = Some(buffer);
    }
}

/// The PLE key (all streams) and value projections of 128 n-gram embedding rows.
#[device(chip = 1)]
pub fn ple_proj_rows(
    device: &mut Device,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    e: &Rows<Hidden>,
    key: &mut Rows<Wide>,
    value: &mut Rows<super::qwen4_project::Square>,
) {
    let k = project(device, key_w, e);
    k.view().to_hbm_view(&mut device.tdma, key.view_mut());
    let v = project(device, value_w, e);
    v.view().to_hbm_view(&mut device.tdma, value.view_mut());
}

/// [`ple_proj_rows`] from and to the host.
pub async fn ple_rows(
    device: &mut Device,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    embeddings: Vec<bf16>,
    scratch: &PleScratch,
) -> io::Result<(Vec<bf16>, Vec<bf16>)> {
    let mut e: Rows<Hidden> = tensor(&scratch.embeddings[0])?;
    write_into(device, embeddings, &mut e).await?;
    let mut key: Rows<Wide> = tensor(&scratch.keys[0])?;
    let mut value: Rows<super::qwen4_project::Square> = tensor(&scratch.values[0])?;
    launch(
        ple_proj_rows,
        (&mut *device, key_w, value_w, &e, &mut key, &mut value),
    )
    .await
    .map_err(other)?;
    Ok((fetch(device, key).await?, fetch(device, value).await?))
}

/// [`ple_proj_rows`] for 1 to [`Chunk::SIZE`] users' n-gram rows at once: their embeddings go up in
/// one transfer, the projection is one launch over the scratch's whole 128 rows, and only the users'
/// key and value rows come down, in one transfer. Returns, per user, (key row, value row).
pub async fn ple_users(
    device: &mut Device,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    embeddings: &[Vec<bf16>],
    scratch: &PleScratch,
) -> io::Result<Vec<Vec<Vec<bf16>>>> {
    let users = embeddings.len();
    if users == 0 || users > Chunk::SIZE || embeddings.iter().any(|e| e.len() != Hidden::SIZE) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "PLE users expects 1 to {} embedding rows of {}",
                Chunk::SIZE,
                Hidden::SIZE
            ),
        ));
    }
    {
        let bytes: Vec<u8> = embeddings
            .iter()
            .flat_map(|e| e.iter().flat_map(|v| v.to_bits().to_le_bytes()))
            .collect();
        let mut place = scratch.embeddings[0].alias(..bytes.len()).map_err(other)?;
        let target = place.slice_mut(0, ..).map_err(other)?;
        device.pdma.to_hbm(vec![(bytes.as_slice(), target)]).await.map_err(other)?;
    }
    let e: Rows<Hidden> = tensor(&scratch.embeddings[0])?;
    let mut key: Rows<Wide> = tensor(&scratch.keys[0])?;
    let mut value: Rows<super::qwen4_project::Square> = tensor(&scratch.values[0])?;
    // The rows past the users hold what an earlier call left; the kernel works row by row, so
    // they do not matter.
    launch(
        ple_proj_rows,
        (&mut *device, key_w, value_w, &e, &mut key, &mut value),
    )
    .await
    .map_err(other)?;
    let k_bytes = users * Wide::SIZE * 2;
    let v_bytes = users * super::qwen4_project::Square::SIZE * 2;
    let mut k_host = vec![0u8; k_bytes];
    let mut v_host = vec![0u8; v_bytes];
    let k_b = scratch.keys[0].alias(..k_bytes).map_err(other)?;
    let v_b = scratch.values[0].alias(..v_bytes).map_err(other)?;
    device
        .pdma
        .to_host(vec![
            (k_b.slice(0, ..).map_err(other)?, k_host.as_mut_slice()),
            (v_b.slice(0, ..).map_err(other)?, v_host.as_mut_slice()),
        ])
        .await
        .map_err(other)?;
    let row = |bytes: &[u8]| -> Vec<bf16> {
        bytes
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    };
    Ok((0..users)
        .map(|u| {
            let square = super::qwen4_project::Square::SIZE;
            vec![
                row(&k_host[u * Wide::SIZE * 2..(u + 1) * Wide::SIZE * 2]),
                row(&v_host[u * square * 2..(u + 1) * square * 2]),
            ]
        })
        .collect())
}

/// [`ple_rows`] for every chunk of a batch at once (innergate 2026-12-16): the embeddings go up in one transfer,
/// the projections are all submitted, then the chunks' stream rows, keys and values come down in one transfer.
/// Returns, per chunk, (stream rows, keys, values); `rows` are consumed (their buffers are read).
pub async fn ple_batch(
    device: &mut Device,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    embeddings: &[Vec<bf16>],
    rows: Vec<StreamRows>,
    scratch: &PleScratch,
) -> io::Result<Vec<(Vec<bf16>, Vec<bf16>, Vec<bf16>)>> {
    let n = embeddings.len();
    let ebufs = &scratch.embeddings[..n];
    {
        let bytes: Vec<Vec<u8>> = embeddings
            .iter()
            .map(|e| e.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect())
            .collect();
        let mut slices = ebufs
            .iter()
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        let pairs = bytes
            .iter()
            .zip(slices.iter_mut())
            .map(|(b, s)| Ok((b.as_slice(), s.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let mut work = Vec::with_capacity(n);
    let mut kbufs = Vec::with_capacity(n);
    let mut vbufs = Vec::with_capacity(n);
    for (chunk, e_b) in ebufs.iter().enumerate() {
        let k_b = scratch.keys[chunk].alias(..).map_err(other)?;
        let v_b = scratch.values[chunk].alias(..).map_err(other)?;
        let e: Rows<Hidden> = tensor(e_b)?;
        let mut key: Rows<Wide> = tensor(&k_b)?;
        let mut value: Rows<super::qwen4_project::Square> = tensor(&v_b)?;
        work.push(super::qwen4_arena::pending(
            launch(
                ple_proj_rows,
                (&mut *device, key_w, value_w, &e, &mut key, &mut value),
            )
            .submit(),
        ));
        kbufs.push(k_b);
        vbufs.push(v_b);
    }
    let hbufs: Vec<HbmBuffer> = rows.into_iter().map(|r| r.into_buffer()).collect();
    let reads: Vec<&HbmBuffer> = hbufs.iter().chain(&kbufs).chain(&vbufs).collect();
    let mut got = super::qwen4_arena::finish(device, work, &reads)
        .await?
        .into_iter();
    let hs: Vec<Vec<bf16>> = got.by_ref().take(n).collect();
    let ks: Vec<Vec<bf16>> = got.by_ref().take(n).collect();
    let vs: Vec<Vec<bf16>> = got.collect();
    Ok(hs
        .into_iter()
        .zip(ks)
        .zip(vs)
        .map(|((h, k), v)| (h, k, v))
        .collect())
}

/// Runs PLE without downloading the stream rows or projections; returns the nine normalized rows
/// ending at the last real row: the batch's rows `valid - 9..valid`, reaching into `history_init`
/// when `valid < 9`. Each `mid` (in 1..=valid) adds one more: the nine ending at batch row
/// `mid - 1`: view rows `mid..mid + 9`, read in the same transfer, one conv per mid in order.
/// The last chunk's rows past `valid` are padding.
#[allow(clippy::too_many_arguments)]
pub async fn ple_device(
    device: &mut Device,
    weights: &super::qwen4_ple::PleWeights,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    embeddings: &[Vec<bf16>],
    valid: usize,
    mids: &[usize],
    rows: &mut [StreamRows],
    history_init: &[Vec<f32>],
    scratch: &PleScratch,
) -> io::Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
    let n = embeddings.len();
    let row_bytes = Wide::SIZE * 2;
    if n == 0
        || n > BATCH_CHUNKS
        || rows.len() != n
        || history_init.len() != 9
        || valid == 0
        || valid > n * Chunk::SIZE
        || mids.iter().any(|&m| m < 1 || m > valid)
        || history_init.iter().any(|row| row.len() != Wide::SIZE)
        || embeddings
            .iter()
            .any(|e| e.len() != Chunk::SIZE * Hidden::SIZE)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "PLE device expects 1 to {BATCH_CHUNKS} chunks, a valid count within them, a mid count within the valid rows when given, and nine history rows"
            ),
        ));
    }
    let ebufs = &scratch.embeddings[..n];
    let history = scratch
        .history
        .alias(..(9 + n * Chunk::SIZE) * row_bytes)
        .map_err(other)?;
    {
        let mut sources: Vec<Vec<u8>> = embeddings
            .iter()
            .map(|e| e.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect())
            .collect();
        sources.push(
            history_init
                .iter()
                .flatten()
                .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
        );
        let mut targets = ebufs
            .iter()
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        targets.push(history.alias(..9 * row_bytes).map_err(other)?);
        let pairs = sources
            .iter()
            .zip(targets.iter_mut())
            .map(|(source, target)| {
                Ok((source.as_slice(), target.slice_mut(0, ..).map_err(other)?))
            })
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let owned = rows
        .iter()
        .map(|row| -> io::Result<HbmBuffer> {
            // SAFETY: the alias retains the row mapping and shares its existing allocation.
            Ok(unsafe { row.view().alias::<Chip, m![Lines, Hidden]>() }.into_buffer())
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut work = Vec::with_capacity(3 * n);
    for (c, (e_b, h_b)) in ebufs.iter().zip(&owned).enumerate() {
        let key_b = scratch.keys[c].alias(..).map_err(other)?;
        let value_b = scratch.values[c].alias(..).map_err(other)?;
        let gated_b = scratch.gated[c].alias(..).map_err(other)?;
        let e: Rows<Hidden> = tensor(e_b)?;
        let mut key: Rows<Wide> = tensor(&key_b)?;
        let mut value: Rows<super::qwen4_project::Square> = tensor(&value_b)?;
        work.push(super::qwen4_arena::pending(
            launch(
                ple_proj_rows,
                (&mut *device, key_w, value_w, &e, &mut key, &mut value),
            )
            .submit(),
        ));
        let h: StreamRows = tensor(h_b)?;
        let mut gated: Rows<Wide> = tensor(&gated_b)?;
        let mut history_out = history
            .alias((9 + c * Chunk::SIZE) * row_bytes..(9 + (c + 1) * Chunk::SIZE) * row_bytes)
            .map_err(other)?;
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_ple::ple_gate_rows,
                (
                    &mut *device,
                    &weights.norm_key,
                    &weights.norm_query,
                    &weights.norm_conv,
                    &key,
                    &value,
                    &h,
                    &mut history_out,
                    &mut gated,
                ),
            )
            .submit(),
        ));
        let history_in = history
            .alias(c * Chunk::SIZE * row_bytes..(9 + (c + 1) * Chunk::SIZE) * row_bytes)
            .map_err(other)?;
        let gated: Rows<Wide> = tensor(&gated_b)?;
        let mut h: StreamRows = tensor(h_b)?;
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_ple::ple_conv_rows,
                (&mut *device, &weights.conv, &history_in, &gated, &mut h),
            )
            .submit(),
        ));
    }
    // The nine normalized rows ending at batch row `valid - 1`: view rows `valid..valid + 9` of
    // the history view (its rows 0..9 hold the old history, batch row j view row 9 + j), which are
    // the old history's tail when valid < 9. Each mid reads the same nine ending at batch row
    // `mid - 1`: view rows `mid..mid + 9`, read in the same transfer.
    let tail = history
        .alias(valid * row_bytes..(valid + 9) * row_bytes)
        .map_err(other)?;
    let got = if mids.is_empty() {
        super::qwen4_arena::finish(device, work, &[&tail]).await?
    } else {
        let views: Vec<HbmBuffer> = mids
            .iter()
            .map(|&mid| {
                history
                    .alias(mid * row_bytes..(mid + 9) * row_bytes)
                    .map_err(other)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut reads: Vec<&HbmBuffer> = Vec::with_capacity(views.len() + 1);
        reads.push(&tail);
        reads.extend(views.iter());
        super::qwen4_arena::finish(device, work, &reads).await?
    };
    for (row, buffer) in rows.iter_mut().zip(owned.iter()) {
        *row = tensor(buffer)?;
    }
    let convert = |values: &[bf16]| -> Vec<Vec<f32>> {
        values
            .chunks_exact(Wide::SIZE)
            .map(|row| row.iter().map(|v| v.to_f32()).collect())
            .collect()
    };
    Ok((
        convert(&got[0]),
        got[1..].iter().map(|values| convert(values)).collect(),
    ))
}

/// `values` as their little-endian bytes, for a byte copy into a staging buffer.
fn le_bytes(values: &[bf16]) -> &[u8] {
    // SAFETY: `bf16` is a two-byte scalar wrapping `half::bf16`, which is `repr(transparent)`
    // over `u16`; a one-field struct takes its field's layout, and this host is little-endian,
    // so the slice's memory image is exactly its values' LE bytes.
    unsafe {
        std::slice::from_raw_parts(
            values.as_ptr().cast::<u8>(),
            values.len() * std::mem::size_of::<bf16>(),
        )
    }
}

/// All of a batch's runs' PLE in one upload, one round of launches and one read-back
/// (`ple_device_runs`), unless `QWEN4_PLE_RUNS=0` keeps the per-run calls.
pub fn ple_runs_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PLE_RUNS").map_or(true, |v| v != "0"))
}

/// One run's PLE work: [`ple_device`]'s arguments for one user's chunks.
pub struct PleRun<'a> {
    /// The run's chunks' n-gram embedding rows, [`Chunk::SIZE`] a chunk.
    pub embeddings: &'a [Vec<bf16>],
    /// The run's real rows, within `embeddings.len() * Chunk::SIZE`.
    pub valid: usize,
    /// The saves' counts in `1..=valid`, as [`ple_device`]'s `mids`.
    pub mids: &'a [usize],
    /// The run's chunks' stream rows, consumed and restored as [`ple_device`] restores them.
    pub rows: &'a mut [StreamRows],
    /// The nine normalized rows ending at the run's first row.
    pub history_init: &'a [Vec<f32>],
}

/// [`ple_device`] for every run of a batch at once: one upload for all runs' embeddings and
/// histories, all runs' launches submitted in order, then one read-back for every run's tail and
/// mids. Returns, per run, (tail rows, mid rows) as [`ple_device`] returns them.
#[allow(clippy::too_many_arguments)]
pub async fn ple_device_runs(
    device: &mut Device,
    weights: &super::qwen4_ple::PleWeights,
    key_w: &Dense<Hidden, Wide>,
    value_w: &Dense<Hidden, super::qwen4_project::Square>,
    runs: &mut [PleRun<'_>],
    scratch: &mut PleScratch,
) -> io::Result<Vec<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)>> {
    let row_bytes = Wide::SIZE * 2;
    let mut total = 0;
    for run in runs.iter() {
        let n = run.embeddings.len();
        if n == 0
            || run.rows.len() != n
            || run.history_init.len() != 9
            || run.valid == 0
            || run.valid > n * Chunk::SIZE
            || run.mids.iter().any(|&m| m < 1 || m > run.valid)
            || run.history_init.iter().any(|row| row.len() != Wide::SIZE)
            || run
                .embeddings
                .iter()
                .any(|e| e.len() != Chunk::SIZE * Hidden::SIZE)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PLE device runs expects 1 to {BATCH_CHUNKS} chunks over the runs, a valid count within them, a mid count within the valid rows when given, and nine history rows per run"
                ),
            ));
        }
        total += n;
    }
    if runs.is_empty() || total > BATCH_CHUNKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "PLE device runs expects the batch's chunks within BATCH_CHUNKS",
        ));
    }
    // The runs' chunk slots in order, and each run's history region: nine rows, then the run's
    // chunks' rows. Nine history rows per run fit the scratch's history for BATCH_CHUNKS runs.
    let mut places: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    let (mut slot, mut region) = (0, 0);
    for run in runs.iter() {
        places.push((slot, region));
        slot += run.embeddings.len();
        region += 9 + run.embeddings.len() * Chunk::SIZE;
    }
    {
        // One upload for every run: the embeddings' bytes and the nine-row histories, into the
        // kept huge-page staging, in one transfer. The targets are aliases kept until the
        // transfer finishes, as ple_device's upload keeps them.
        let mut host = scratch.host_buffer();
        let mut lens: Vec<usize> = Vec::with_capacity(total + runs.len());
        let mut placed: Vec<HbmBuffer> = Vec::with_capacity(total + runs.len());
        let mut at = 0;
        let mut slot = 0;
        for (run, &(_, region)) in runs.iter().zip(&places) {
            for e in run.embeddings.iter() {
                let bytes = le_bytes(e);
                host[at..at + bytes.len()].copy_from_slice(bytes);
                lens.push(bytes.len());
                placed.push(scratch.embeddings[slot].alias(..).map_err(other)?);
                slot += 1;
                at += bytes.len();
            }
            // The run's nine history rows, converted to BF16 as ple_device converts them.
            let history: Vec<u8> = run
                .history_init
                .iter()
                .flatten()
                .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            host[at..at + history.len()].copy_from_slice(&history);
            lens.push(history.len());
            placed.push(
                scratch
                    .history
                    .alias(region * row_bytes..(region + 9) * row_bytes)
                    .map_err(other)?,
            );
            at += history.len();
        }
        let pairs = lens
            .iter()
            .zip(placed.iter_mut())
            .scan(0, |at, (&len, target)| {
                let source = &(*host)[*at..*at + len];
                *at += len;
                Some((source, target.slice_mut(0, ..)))
            })
            .map(|(source, target)| Ok((source, target.map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
        scratch.keep_host_buffer(host);
    }
    let mut work = Vec::with_capacity(3 * total);
    let mut owned: Vec<Vec<HbmBuffer>> = Vec::with_capacity(runs.len());
    for (run, &(slot, region)) in runs.iter_mut().zip(&places) {
        // The run's rows as buffers the kernels write, as ple_device takes them.
        let run_owned: Vec<HbmBuffer> = run
            .rows
            .iter()
            .map(|row| -> io::Result<HbmBuffer> {
                // SAFETY: the alias retains the row mapping and shares its existing allocation.
                Ok(unsafe { row.view().alias::<Chip, m![Lines, Hidden]>() }.into_buffer())
            })
            .collect::<io::Result<Vec<_>>>()?;
        for (j, h_b) in run_owned.iter().enumerate() {
            let c = slot + j;
            let e: &Rows<Hidden> = &scratch.e_tensors[c];
            let key: &mut Rows<Wide> = &mut scratch.key_tensors[c];
            let value: &mut Rows<super::qwen4_project::Square> = &mut scratch.value_tensors[c];
            work.push(super::qwen4_arena::pending(
                launch(
                    ple_proj_rows,
                    (&mut *device, key_w, value_w, e, &mut *key, &mut *value),
                )
                .submit(),
            ));
            let h: StreamRows = tensor(h_b)?;
            let gated: &mut Rows<Wide> = &mut scratch.gated_tensors[c];
            // The chunk's normalized rows, in the run's own history region.
            let mut history_out = scratch
                .history
                .alias(
                    (region + 9 + j * Chunk::SIZE) * row_bytes
                        ..(region + 9 + (j + 1) * Chunk::SIZE) * row_bytes,
                )
                .map_err(other)?;
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_ple::ple_gate_rows,
                    (
                        &mut *device,
                        &weights.norm_key,
                        &weights.norm_query,
                        &weights.norm_conv,
                        &*key,
                        &*value,
                        &h,
                        &mut history_out,
                        gated,
                    ),
                )
                .submit(),
            ));
            // The nine rows before the chunk's own: the run's history when it is the run's first,
            // the previous chunk's last nine within the run's region otherwise, as in ple_device.
            let history_in = scratch
                .history
                .alias(
                    (region + j * Chunk::SIZE) * row_bytes
                        ..(region + 9 + (j + 1) * Chunk::SIZE) * row_bytes,
                )
                .map_err(other)?;
            let gated: &Rows<Wide> = &scratch.gated_tensors[c];
            let mut h: StreamRows = tensor(h_b)?;
            work.push(super::qwen4_arena::pending(
                launch(
                    super::qwen4_ple::ple_conv_rows,
                    (&mut *device, &weights.conv, &history_in, gated, &mut h),
                )
                .submit(),
            ));
        }
        owned.push(run_owned);
    }
    // One read-back for every run: its tail's nine rows and one nine-row view per mid, relative
    // to the run's own history region, as ple_device reads them.
    let mut views: Vec<HbmBuffer> = Vec::with_capacity(runs.len());
    let mut per_run: Vec<usize> = Vec::with_capacity(runs.len());
    for (run, &(_, region)) in runs.iter().zip(&places) {
        views.push(
            scratch
                .history
                .alias(
                    (region + run.valid) * row_bytes..(region + run.valid + 9) * row_bytes,
                )
                .map_err(other)?,
        );
        for &mid in run.mids {
            views.push(
                scratch
                    .history
                    .alias((region + mid) * row_bytes..(region + mid + 9) * row_bytes)
                    .map_err(other)?,
            );
        }
        per_run.push(1 + run.mids.len());
    }
    let reads: Vec<&HbmBuffer> = views.iter().collect();
    let got = super::qwen4_arena::finish(device, work, &reads).await?;
    for (run, owned_run) in runs.iter_mut().zip(owned) {
        for (row, buffer) in run.rows.iter_mut().zip(owned_run) {
            *row = tensor(&buffer)?;
        }
    }
    let convert = |values: &[bf16]| -> Vec<Vec<f32>> {
        values
            .chunks_exact(Wide::SIZE)
            .map(|row| row.iter().map(|v| v.to_f32()).collect())
            .collect()
    };
    let mut got = got.into_iter();
    let mut results = Vec::with_capacity(runs.len());
    for &count in &per_run {
        let tail = convert(&got.next().expect("the read-back holds every view"));
        let mids = got
            .by_ref()
            .take(count - 1)
            .map(|values| convert(&values))
            .collect();
        results.push((tail, mids));
    }
    Ok(results)
}

/// A chunk's embedding rows copied into all four residual streams (innergate 2026-12-17).
#[device(chip = 1)]
pub fn expand_streams(device: &mut Device, e: &Rows<Hidden>, out: &mut StreamRows) {
    #[unroll]
    for stream in 0..Streams::SIZE {
        // SAFETY: the 512 lines are 128 rows of four streams.
        let lines: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { out.view_mut().reshape() };
        e.view().to_hbm_view(
            &mut device.tdma,
            lines.tile::<m![Streams], 1, m![Chunk, Streams = 1 #{!} 4, Hidden]>(stream),
        );
    }
}

/// Each chunk's embedding rows uploaded in one transfer, then copied into its four streams on the device:
/// a quarter of the bytes of uploading the streams. The copies are left in `work`.
pub async fn upload_embeddings(
    device: &mut Device,
    chunks: Vec<Vec<bf16>>,
    work: &mut Vec<super::qwen4_arena::Pending>,
    scratch: &PleScratch,
    outputs: &[HbmBuffer],
) -> io::Result<Vec<StreamRows>> {
    let ebufs = &scratch.embeddings[..chunks.len()];
    {
        let bytes: Vec<Vec<u8>> = chunks
            .iter()
            .map(|e| e.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect())
            .collect();
        let mut slices = ebufs
            .iter()
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        let pairs = bytes
            .iter()
            .zip(slices.iter_mut())
            .map(|(b, s)| Ok((b.as_slice(), s.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let mut rows = Vec::with_capacity(ebufs.len());
    for (chunk, e_b) in ebufs.iter().enumerate() {
        let e: Rows<Hidden> = tensor(e_b)?;
        let mut out: StreamRows = tensor(&outputs[chunk])?;
        work.push(super::qwen4_arena::pending(
            launch(expand_streams, (&mut *device, &e, &mut out)).submit(),
        ));
        rows.push(out);
    }
    Ok(rows)
}

/// [`upload_embeddings`] from the rows' BF16 bytes in `bytes`, chunk after chunk.
pub async fn upload_embedding_bytes(
    device: &mut Device,
    bytes: &[u8],
    work: &mut Vec<super::qwen4_arena::Pending>,
    scratch: &PleScratch,
    outputs: &[HbmBuffer],
) -> io::Result<Vec<StreamRows>> {
    const SIZE: usize = Chunk::SIZE * Hidden::SIZE * 2;
    let ebufs = &scratch.embeddings[..bytes.len() / SIZE];
    {
        let mut slices = (ebufs.iter())
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        let pairs = (bytes.chunks_exact(SIZE).zip(slices.iter_mut()))
            .map(|(b, s)| Ok((b, s.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    let mut rows = Vec::with_capacity(ebufs.len());
    for (e_b, output) in ebufs.iter().zip(outputs) {
        let e: Rows<Hidden> = tensor(e_b)?;
        let mut out: StreamRows = tensor(output)?;
        work.push(super::qwen4_arena::pending(
            launch(expand_streams, (&mut *device, &e, &mut out)).submit(),
        ));
        rows.push(out);
    }
    Ok(rows)
}

/// Uploads each chunk's stream rows in one transfer.
pub async fn upload_rows(
    device: &mut Device,
    chunks: Vec<Vec<bf16>>,
    outputs: &[HbmBuffer],
) -> io::Result<Vec<StreamRows>> {
    let bufs = &outputs[..chunks.len()];
    {
        let bytes: Vec<Vec<u8>> = chunks
            .iter()
            .map(|e| e.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect())
            .collect();
        let mut slices = bufs
            .iter()
            .map(|b| b.alias(..).map_err(other))
            .collect::<io::Result<Vec<_>>>()?;
        let pairs = bytes
            .iter()
            .zip(slices.iter_mut())
            .map(|(b, s)| Ok((b.as_slice(), s.slice_mut(0, ..).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    bufs.iter().map(tensor).collect()
}

/// Writes each padded chunk's gate caps into the workspace's cap buffer of that chunk's index, in
/// one host->device transfer.
pub async fn write_gdn_caps(
    device: &mut Device,
    tails: &[(usize, usize)],
    caps: &[HbmBuffer],
) -> io::Result<()> {
    if tails.is_empty() {
        return Ok(());
    }
    let bytes: Vec<Vec<u8>> = tails
        .iter()
        .map(|&(_, tail)| {
            super::qwen4_gdn::gate_caps(tail)
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect()
        })
        .collect();
    let mut slices = tails
        .iter()
        .map(|&(c, _)| caps[c].alias(..).map_err(other))
        .collect::<io::Result<Vec<_>>>()?;
    let pairs = bytes
        .iter()
        .zip(slices.iter_mut())
        .map(|(b, s)| Ok((b.as_slice(), s.slice_mut(0, ..).map_err(other)?)))
        .collect::<io::Result<Vec<_>>>()?;
    device.pdma.to_hbm(pairs).await.map_err(other)?;
    Ok(())
}

/// Device storage shared by warm-up and every prefill request.
pub struct PrefillWorkspace {
    pub attn: AttnConsts,
    pub gdn: GdnScratch,
    /// Four chunks' buffers for `gdn_fronts4`.
    pub gdn4: [GdnScratch; 4],
    pub moe: MoeScratch,
    pub batch: BatchScratch,
    pub ple: PleScratch,
    pub rows: Vec<HbmBuffer>,
    /// Every batch chunk's gate caps, for a padded chunk's GDN tail (`write_gdn_caps`).
    pub gdn_caps: Vec<HbmBuffer>,
}

impl PrefillWorkspace {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            attn: AttnConsts::new(device).await?,
            gdn: GdnScratch::new(device)?,
            gdn4: [
                GdnScratch::new(device)?,
                GdnScratch::new(device)?,
                GdnScratch::new(device)?,
                GdnScratch::new(device)?,
            ],
            moe: MoeScratch::new(device)?,
            batch: BatchScratch::new(device)?,
            ple: PleScratch::new(device)?,
            rows: (0..BATCH_CHUNKS)
                .map(|_| buffer(device, StreamRows::size()))
                .collect::<io::Result<_>>()?,
            gdn_caps: (0..BATCH_CHUNKS)
                .map(|_| buffer(device, super::qwen4_gdn::GateCaps::size()))
                .collect::<io::Result<_>>()?,
        })
    }
}

// ---- MoE experts v3: the chunk's rows quantized once a layer ----

use super::qwen4_bank::Blk as BankBlk;
use super::qwen4_bank::G128 as BankG128;
axes![SW = 128];
/// The chunk's x rows as FP8 codes.
pub type ChunkCodes = HbmTensor<f8e4m3, Chip, m![Chunk, Hidden]>;
/// The chunk's x rows' block scales, each in the first of 8 lanes (512 bytes a row).
pub type ChunkScales = HbmTensor<f32, Chip, m![Chunk, BankBlk, 1 # 8]>;
/// [`ChunkScales`] as flat rows of 128 values, for the gather.
pub type ChunkScaleRows = HbmTensor<f32, Chip, m![Chunk, SW]>;

/// Quantize the chunk's x rows once (`qwen4_rows8::quantize_chunk`).
#[device(chip = 1)]
pub fn quantize_x_rows(
    device: &mut Device,
    x: &Rows<Hidden>,
    codes: &mut ChunkCodes,
    scales: &mut ChunkScales,
) {
    super::qwen4_rows8::quantize_chunk(device, x, codes, scales);
}

/// `experts_rows3` from pre-quantized rows: `code_offs` / `scale_offs` each item's rows' byte
/// offsets into `codes` (2048 a row) and `scales` (512 a row).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_rows4(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    (code_offs, scale_offs): (&ItemOffsets, &ItemOffsets),
    (codes, scale_rows): (&ChunkCodes, &ChunkScaleRows),
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    use super::qwen4_rows8::{Codes8, Scales8};
    for pair in 0..8 {
        let (ia, ib) = (2 * pair, 2 * pair + 1);
        let ea: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ia)
            .to_spm(&mut device.tdma);
        let eb: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ib)
            .to_spm(&mut device.tdma);
        let gather = |device: &mut Device, i: usize| {
            let mut ci: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
            code_offs
                .view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
                .to_hbm_view(&mut device.tdma, ci.view_mut());
            let mut si: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
            scale_offs
                .view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
                .to_hbm_view(&mut device.tdma, si.view_mut());
            let c: Codes8 = Gather.forward(device, (codes, &ci));
            let s: HbmTensor<f32, Chip, m![Row8, SW]> = Gather.forward(device, (scale_rows, &si));
            // SAFETY: 128 values are 16 scales of 8 lanes in order.
            let s: Scales8 = unsafe { s.reshape::<Chip, m![Row8, BankBlk, 1 # 8]>() };
            let mut w: HbmTensor<f32, Chip, m![Row8, 1 # 8]> = HbmTensor::new();
            ws.view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
                .to_hbm_view(&mut device.tdma, w.view_mut());
            (c, s, w)
        };
        let (ca, sa, wa) = gather(device, ia);
        let (cb, sb, wb) = gather(device, ib);
        let (ta, tb) = super::qwen4_rows8::expert8_pair_q(
            device,
            bank,
            (ea as usize * EXPERT_STRIDE, eb as usize * EXPERT_STRIDE),
            (&ca, &sa),
            (&cb, &sb),
            (&wa, &wb),
        );
        let store =
            |device: &mut Device, i: usize, terms: super::qwen4_rows8::Run8, out: &mut ItemRows| {
                let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
                {
                    // SAFETY: the runs are the hidden rows in order.
                    let v: HbmTensorViewMut<
                        '_,
                        bf16,
                        Chip,
                        m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
                    > = unsafe { y.view_mut().reshape() };
                    terms.view().to_hbm_view(&mut device.tdma, v);
                }
                y.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut()
                        .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
                );
            };
        store(device, ia, ta, out);
        store(device, ib, tb, out);
    }
}

/// `experts_rows4` with the next pair's loads overlapping this pair's down products.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_rows5(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    (code_offs, scale_offs): (&ItemOffsets, &ItemOffsets),
    (codes, scale_rows): (&ChunkCodes, &ChunkScaleRows),
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    use super::qwen4_bank::{load_down, load_gate_up};
    use super::qwen4_rows8::{Codes8, PairLoads, Scales8};
    let load = |device: &mut Device, pair: usize| -> PairLoads {
        let (ia, ib) = (2 * pair, 2 * pair + 1);
        let ea: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ia)
            .to_spm(&mut device.tdma);
        let eb: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(ib)
            .to_spm(&mut device.tdma);
        let rows = |device: &mut Device, i: usize| {
            let mut ci: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
            code_offs
                .view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
                .to_hbm_view(&mut device.tdma, ci.view_mut());
            let mut si: HbmTensor<i32, Chip, m![Row8]> = HbmTensor::new();
            scale_offs
                .view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8]>(i)
                .to_hbm_view(&mut device.tdma, si.view_mut());
            let c: Codes8 = Gather.forward(device, (codes, &ci));
            let s: HbmTensor<f32, Chip, m![Row8, SW]> = Gather.forward(device, (scale_rows, &si));
            // SAFETY: 128 values are 16 scales of 8 lanes in order.
            let s: Scales8 = unsafe { s.reshape::<Chip, m![Row8, BankBlk, 1 # 8]>() };
            let mut w: HbmTensor<f32, Chip, m![Row8, 1 # 8]> = HbmTensor::new();
            ws.view()
                .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
                .to_hbm_view(&mut device.tdma, w.view_mut());
            (c, s, w)
        };
        let (ca, sa, wa) = rows(device, ia);
        let (cb, sb, wb) = rows(device, ib);
        let gua = load_gate_up(device, bank, ea as usize * EXPERT_STRIDE);
        let gub = load_gate_up(device, bank, eb as usize * EXPERT_STRIDE);
        let da = load_down(device, bank, ea as usize * EXPERT_STRIDE);
        let db = load_down(device, bank, eb as usize * EXPERT_STRIDE);
        PairLoads {
            gua,
            gub,
            da,
            db,
            ca,
            cb,
            sa,
            sb,
            wa,
            wb,
        }
    };
    let store =
        |device: &mut Device, i: usize, terms: super::qwen4_rows8::Run8, out: &mut ItemRows| {
            let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
            {
                // SAFETY: the runs are the hidden rows in order.
                let v: HbmTensorViewMut<
                    '_,
                    bf16,
                    Chip,
                    m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
                > = unsafe { y.view_mut().reshape() };
                terms.view().to_hbm_view(&mut device.tdma, v);
            }
            y.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut()
                    .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
            );
        };
    let mut cur = load(device, 0);
    for pair in 0..8 {
        let (ta, tb, next) =
            super::qwen4_rows8::expert8_pair_l(device, &cur, |device| load(device, (pair + 1) % 8));
        store(device, 2 * pair, ta, out);
        store(device, 2 * pair + 1, tb, out);
        cur = next;
    }
}

axes![IR = 128];
/// All sixteen items' rows' byte offsets, flat.
pub type ItemOffsetsFlat = HbmTensor<i32, Chip, m![IR]>;

/// `experts_rows5` with the sixteen items' rows gathered once at the start.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_rows6(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &ItemExperts,
    (code_offs, scale_offs): (&ItemOffsetsFlat, &ItemOffsetsFlat),
    (codes, scale_rows): (&ChunkCodes, &ChunkScaleRows),
    ws: &ItemWeights,
    out: &mut ItemRows,
) {
    use super::qwen4_bank::{load_down, load_gate_up};
    use super::qwen4_rows8::{Codes16, PairWeights, Scales16};
    let c: HbmTensor<f8e4m3, Chip, m![IR, Hidden]> = Gather.forward(device, (codes, code_offs));
    let s: HbmTensor<f32, Chip, m![IR, SW]> = Gather.forward(device, (scale_rows, scale_offs));
    // SAFETY: 128 rows are 16 items of 8 in order; a row's 2048 inputs are 16 blocks of 128.
    let c: Codes16 = unsafe { c.reshape::<Chip, m![Items, Row8, BankBlk, BankG128]>() };
    // SAFETY: as above; 128 values are 16 scales of 8 lanes.
    let s: Scales16 = unsafe { s.reshape::<Chip, m![Items, Row8, BankBlk, 1 # 8]>() };
    let load = |device: &mut Device, pair: usize| -> PairWeights {
        let ea: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(2 * pair)
            .to_spm(&mut device.tdma);
        let eb: i32 = table
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, 1 # 2]>(2 * pair + 1)
            .to_spm(&mut device.tdma);
        let gua = load_gate_up(device, bank, ea as usize * EXPERT_STRIDE);
        let gub = load_gate_up(device, bank, eb as usize * EXPERT_STRIDE);
        let da = load_down(device, bank, ea as usize * EXPERT_STRIDE);
        let db = load_down(device, bank, eb as usize * EXPERT_STRIDE);
        PairWeights { gua, gub, da, db }
    };
    let store =
        |device: &mut Device, i: usize, terms: super::qwen4_rows8::Run8, out: &mut ItemRows| {
            let mut y: HbmTensor<bf16, Chip, m![Row8, Hidden]> = HbmTensor::new();
            {
                // SAFETY: the runs are the hidden rows in order.
                let v: HbmTensorViewMut<
                    '_,
                    bf16,
                    Chip,
                    m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
                > = unsafe { y.view_mut().reshape() };
                terms.view().to_hbm_view(&mut device.tdma, v);
            }
            y.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut()
                    .tile::<m![Items], 1, m![Items = 1 #{!} 16, Row8, Hidden]>(i),
            );
        };
    let mut cur = load(device, 0);
    for pair in 0..8 {
        let (ta, tb, next) =
            super::qwen4_rows8::expert8_pair_at(device, &cur, (&c, &s, ws), pair, |device| {
                load(device, (pair + 1) % 8)
            });
        store(device, 2 * pair, ta, out);
        store(device, 2 * pair + 1, tb, out);
        cur = next;
    }
}

/// `moe_half_batch`'s device buffers, made once a batch and reused by every layer.
pub struct BatchScratch {
    fronts: HbmBuffer,
    pass: HbmBuffer,
    terms: HbmBuffer,
    table: HbmBuffer,
    src: HbmBuffer,
    ws: HbmBuffer,
    /// Each chunk's pick offsets (`PickOffsets`, 1,024 i32 a chunk).
    picks: HbmBuffer,
    partials: Vec<HbmBuffer>,
    /// `RING_TABLE` bytes a launch of `experts_rings`.
    ring_table: HbmBuffer,
    /// The rows' FP8 records (`qwen4_experts_wide`), unless `QWEN4_MOE_WIDE=0`.
    records: Option<HbmBuffer>,
    /// Host staging in huge pages, taken for a transfer and put back: the logits, the experts' tables.
    host: [std::sync::Mutex<Option<super::qwen4_hugebuf::HugeBuf>>; 3],
}

/// The routed experts of a batch through `qwen4_experts_wide`, 256 rows a weight load, unless `QWEN4_MOE_WIDE=0`.
fn moe_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_MOE_WIDE").map_or(true, |v| v != "0"))
}

/// The wide path's items of four experts, one a ring of 64 slices with up to 64 rows (`experts_rings`), unless
/// `QWEN4_MOE_RINGS=0`: one expert in all four rings, 256 rows.
fn moe_rings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_MOE_RINGS").map_or(true, |v| v != "0"))
}

/// Bytes of a launch's offsets for `experts_rings`: gate/up codes, down codes, their scales.
const RING_TABLE: usize = 640;

impl BatchScratch {
    pub fn new(device: &mut Device) -> io::Result<Self> {
        const ROW: usize = 2048 * 2;
        use super::qwen4_experts_wide as qw;
        let wide = moe_wide();
        let items = TermRowsB::SIZE / 64;
        // Item rows the tables hold.
        let rows = if wide { TermRowsW::SIZE } else { TermRowsB::SIZE };
        let mut partials = Vec::with_capacity(items / 8);
        for _ in 0..if wide { 0 } else { items / 8 } {
            partials.push(buffer(device, 2 * 64 * ROW * 2)?);
        }
        let front = 128 * (Gates::SIZE + Experts::SIZE + Hidden::SIZE + G16::SIZE) * 2;
        Ok(Self {
            fronts: buffer(device, BATCH_CHUNKS * front)?,
            pass: buffer(device, BATCH_CHUNKS * 128 * ROW)?,
            terms: buffer(device, if wide { TermRowsW::SIZE } else { TermRowsB::SIZE } * ROW)?,
            ring_table: buffer(device, items / 8 * RING_TABLE)?,
            table: buffer(device, items * 8)?,
            src: buffer(device, rows * 4)?,
            ws: buffer(device, rows * 32)?,
            records: if wide {
                Some(buffer(device, qw::Tok::SIZE * qw::RECORDS)?)
            } else {
                None
            },
            picks: buffer(device, BATCH_CHUNKS * 1024 * 4)?,
            partials,
            host: Default::default(),
        })
    }

    pub fn host_buffer(&self, which: usize, bytes: usize) -> super::qwen4_hugebuf::HugeBuf {
        let kept = self.host[which].lock().unwrap().take();
        kept.unwrap_or_else(|| super::qwen4_hugebuf::HugeBuf::new(bytes))
    }

    pub fn keep_host_buffer(&self, which: usize, buffer: super::qwen4_hugebuf::HugeBuf) {
        *self.host[which].lock().unwrap() = Some(buffer);
    }
}

/// A batch's experts and rows as the experts' kernels and the combines read them.
struct MoeTables {
    items: usize,
    launches: usize,
    /// The experts of the items without rings.
    table: Vec<i32>,
    /// The rows' offsets, then their weights: one staging buffer, whose upload is what the chip waits for.
    staged: super::qwen4_hugebuf::HugeBuf,
    ring_table: Vec<u8>,
    picks: Vec<i32>,
    /// When the routing and the tables were done, in ms from the half's start.
    times: (f64, f64),
    /// The routing tasks' first and last start (ms from the half's start) and the longest task.
    tasks: (f64, f64, f64),
}

fn quant4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_QUANT4").map_or(true, |v| v != "0"))
}

/// Hands over a batch's tables, built already or on the call.
type BuildTables = Box<dyn FnOnce() -> io::Result<MoeTables> + Send>;

/// `QWEN4_TABLES_EARLY=0`: the tables wait for the shared experts' and the quantizing's submissions, as before.
fn tables_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_TABLES_EARLY").map_or(true, |v| v != "0"))
}

/// [`MoeTables`] of the rows' `routes`; items of `per` rows, a row's experts' input `stride` bytes.
fn moe_tables(
    routes: &[([usize; 8], [f32; 8])],
    (wide, rings): (bool, bool),
    (per, stride): (usize, usize),
    mut staged: super::qwen4_hugebuf::HugeBuf,
) -> io::Result<MoeTables> {
    use super::qwen4_experts_wide as qw;
    const ROW: usize = Hidden::SIZE * 2;
    let chunks = routes.len() / 128;
    // An expert's rows, in row order, fill its items of `room` rows one after the other: counted first, then each
    // row goes straight to its place (lists an expert took 0.27 ms a batch, this 0.11).
    let room = if rings { 64 } else { per };
    let mut count = [0usize; 256];
    for (picks, _) in routes {
        for &e in picks {
            count[e] += 1;
        }
    }
    // The expert of each item, and each expert's first item.
    let mut items: Vec<usize> = Vec::with_capacity(512);
    let mut first = [0usize; 256];
    for e in 0..256 {
        first[e] = items.len();
        items.resize(items.len() + count[e].div_ceil(room), e);
    }
    // With `rings` an entry of `items` is a ring's, four to an item of the kernel.
    let launches = items.len().div_ceil(if rings { 32 } else { 8 });
    let n = launches * 8;
    if n * per > if wide { TermRowsW::SIZE } else { TermRowsB::SIZE } {
        return Err(io::Error::other("too many expert items for one batch"));
    }
    let mut table = vec![0i32; n * 2];
    let staging = &mut staged[..n * per * 36];
    staging.fill(0);
    let (src, ws) = staging.split_at_mut(n * per * 4);
    let mut picks = vec![0i32; chunks * 8 * 128];
    if wide {
        // Unused slots read rows of their own (weight 0): many reads of one block slow a gather down.
        for (at, slot) in src.chunks_exact_mut(4).enumerate() {
            slot.copy_from_slice(&((at % (chunks * 128) * stride) as i32).to_le_bytes());
        }
    }
    let mut ring_table = vec![0u8; if rings { launches * RING_TABLE } else { 0 }];
    if rings {
        use super::qwen4_project::{EXPERT_STRIDE, PART_STRIDE};
        for slot in 0..launches * 32 {
            let e = items.get(slot).copied().unwrap_or(slot % 256);
            let table = &mut ring_table[slot / 32 * RING_TABLE..][..RING_TABLE];
            let mut put = |word: usize, v: usize| table[word * 4..word * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes());
            let j = slot % 32;
            put(j * 2, e * EXPERT_STRIDE);
            put(j * 2 + 1, e * EXPERT_STRIDE + PART_STRIDE);
            put(64 + j, e * EXPERT_STRIDE + 2 * PART_STRIDE);
            put(96 + j, e * qw::GU_SCALES);
            put(128 + j, e * qw::DOWN_SCALES);
        }
    }
    if !rings {
        for (i, &e) in items.iter().enumerate() {
            table[2 * i] = e as i32;
        }
    }
    let mut seen = [0usize; 256];
    for (g, (experts, w)) in routes.iter().enumerate() {
        for k in 0..8 {
            let e = experts[k];
            let (i, j) = (first[e] + seen[e] / room, seen[e] % room);
            seen[e] += 1;
            // Ring `i % 4` of an item holds slices of 16 rows of each 64.
            let at = if rings { i / 4 * per + j / 16 * 64 + i % 4 * 16 + j % 16 } else { i * per + j };
            src[at * 4..at * 4 + 4].copy_from_slice(&((g * stride) as i32).to_le_bytes());
            ws[at * 32..at * 32 + 4].copy_from_slice(&w[k].to_le_bytes());
            let (c, r) = (g / 128, g % 128);
            picks[c * 1024 + k * 128 + r] = (at * ROW) as i32;
        }
    }
    Ok(MoeTables { items: items.len(), launches, table, staged, ring_table, picks, times: (0.0, 0.0), tasks: (0.0, 0.0, 0.0) })
}

/// The MoE half over several chunks at once (innergate batch prefill, 2026-12-13): each chunk's
/// front, one routing over all rows, every expert's rows (up to 64 an item) through
/// `qwen4_batch::experts_batch`, then each chunk's combine.
/// `before`: earlier work still pending (the mixer's chunks), awaited once the fronts are submitted. With
/// `carry`, the combines are left pending there for the caller to await before it reads `rows` on the host.
pub async fn moe_half_batch(
    device: &mut Device,
    parts: &MoeParts2<'_>,
    offsets: &Rows<Wide>,
    rows: &mut [StreamRows],
    scratch: &BatchScratch,
    before: Vec<super::qwen4_arena::Pending>,
    carry: Option<&mut Vec<super::qwen4_arena::Pending>>,
) -> io::Result<()> {
    use super::qwen4_batch as qb;
    use super::qwen4_experts_wide as qw;
    const ROW: usize = 2048 * 2;
    let t0 = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let chunks = rows.len();
    let wide_ready = scratch.records.is_some() && parts.wide.is_some();
    if chunks > BATCH_CHUNKS {
        return Err(io::Error::other("too many chunks for one batch"));
    }
    let Some(tables) = parts.tables else {
        return Err(io::Error::other("no scale tables"));
    };
    let pass_b = &scratch.pass;
    let mut fronts = Vec::with_capacity(chunks);
    let mut logits_all = Vec::with_capacity(chunks * 128 * 256);
    let mut xs: Vec<Rows<Hidden>> = Vec::with_capacity(chunks);
    let mut logits_tensors: Vec<Rows<Experts>> = Vec::with_capacity(chunks);
    for c in 0..chunks {
        let x: Rows<Hidden> = tensor(
            &pass_b
                .alias(c * 128 * ROW..(c + 1) * 128 * ROW)
                .map_err(other)?,
        )?;
        let front = 128 * (Gates::SIZE + Experts::SIZE + Hidden::SIZE + G16::SIZE) * 2;
        let part = scratch
            .fronts
            .alias(c * front..(c + 1) * front)
            .map_err(other)?;
        let gates_size = 128 * Gates::SIZE * 2;
        let logits_size = 128 * Experts::SIZE * 2;
        let shared_size = 128 * Hidden::SIZE * 2;
        let gates: Rows<Gates> = tensor(&part.alias(..gates_size).map_err(other)?)?;
        let logits: Rows<Experts> = tensor(
            &part
                .alias(gates_size..gates_size + logits_size)
                .map_err(other)?,
        )?;
        let shared: Rows<Hidden> = tensor(
            &part
                .alias(gates_size + logits_size..gates_size + logits_size + shared_size)
                .map_err(other)?,
        )?;
        let sgl: Rows<G16> = tensor(
            &part
                .alias(gates_size + logits_size + shared_size..)
                .map_err(other)?,
        )?;
        xs.push(x);
        fronts.push((gates, shared, sgl));
        logits_tensors.push(logits);
    }
    let mut work = Vec::new();
    // Each chunk's logits read and routed while the next chunks' routers run (QWEN4_ROUTE_STREAM=0: after the
    // last one).
    let stream = std::env::var("QWEN4_ROUTE_STREAM").map_or(true, |v| v != "0")
        && [
            "QWEN4_FRONT_CHECK",
            "QWEN4_LOGITS_PER_CHUNK",
            "QWEN4_ROUTE_CHECK",
            "QWEN4_ROUTE_SORT",
            "QWEN4_MOE_FRONT_FUSED",
        ]
        .iter()
        .all(|v| std::env::var_os(v).is_none());
    // A host transfer waits for every launch queued before it. So the logits are read right behind the routers,
    // all at once, and the shared experts and the quantizing are queued after that: they run while the host
    // routes (QWEN4_ROUTE_FIRST=0: queued before the reads, which then wait for them).
    let route_first =
        stream && wide_ready && std::env::var("QWEN4_ROUTE_FIRST").map_or(true, |v| v != "0");
    // The shared experts, queued behind the router fronts and awaited with the combines (QWEN4_MOE_FRONT_FUSED=1:
    // one front kernel).
    let mut shared_work = Vec::new();
    if std::env::var_os("QWEN4_MOE_FRONT_FUSED").is_none() {
        // Four chunks a launch, the weights loaded once for them (QWEN4_ROUTER_X4=0: a chunk a launch). The reads
        // of single chunks behind their routers (no `route_first`) need a launch a chunk.
        let fours = if route_first && rows_by_switch() && router_x4() { chunks / 4 * 4 } else { 0 };
        for ((h, x), (front, logits)) in rows[..fours]
            .chunks_exact(4)
            .zip(xs[..fours].chunks_exact_mut(4))
            .zip(fronts[..fours].chunks_exact_mut(4).zip(logits_tensors[..fours].chunks_exact_mut(4)))
        {
            let [x0, x1, x2, x3] = x else { unreachable!() };
            let [l0, l1, l2, l3] = logits else { unreachable!() };
            let [(g0, _, s0), (g1, _, s1), (g2, _, s2), (g3, _, s3)] = front else { unreachable!() };
            work.push(super::qwen4_arena::pending(
                if super::qwen4_front_dm::front_dm() && super::qwen4_front_lap::front_lap() {
                    launch(
                    super::qwen4_front_lap::moe_router_rows_lap_x4,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        (&h[0], &h[1], &h[2], &h[3]),
                        (x0, x1, x2, x3),
                        (g0, g1, g2, g3),
                        (l0, l1, l2, l3),
                        (s0, s1, s2, s3),
                    ),
                )
                .submit()
                } else if super::qwen4_front_dm::front_dm() {
                    launch(
                    super::qwen4_front_dm::moe_router_rows_dm_x4,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        (&h[0], &h[1], &h[2], &h[3]),
                        (x0, x1, x2, x3),
                        (g0, g1, g2, g3),
                        (l0, l1, l2, l3),
                        (s0, s1, s2, s3),
                    ),
                )
                .submit()
                } else {
                    launch(
                    moe_router_rows_sw_x4,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        (&h[0], &h[1], &h[2], &h[3]),
                        (x0, x1, x2, x3),
                        (g0, g1, g2, g3),
                        (l0, l1, l2, l3),
                        (s0, s1, s2, s3),
                    ),
                )
                .submit()
                },
            ));
        }
        for (c, h) in rows.iter().enumerate().skip(fours) {
            let (gates, _, sgl) = &mut fronts[c];
            work.push(super::qwen4_arena::pending(
                if rows_by_switch() { launch(
                    moe_router_rows_sw,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        h,
                        (&mut xs[c], gates, &mut logits_tensors[c], sgl),
                    ),
                )
                .submit() } else { launch(
                    moe_router_rows,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        h,
                        (&mut xs[c], gates, &mut logits_tensors[c], sgl),
                    ),
                )
                .submit() },
            ));
        }
        for c in 0..if route_first { 0 } else { chunks } {
            let (_, shared, _) = &mut fronts[c];
            shared_work.push(super::qwen4_arena::pending(
                if rows_by_switch() { launch(
                    moe_shared_rows_sw,
                    (&mut *device, parts.shared, &xs[c], shared),
                )
                .submit() } else { launch(
                    moe_shared_rows,
                    (&mut *device, parts.shared, &xs[c], shared),
                )
                .submit() },
            ));
        }
    } else {
        for (c, h) in rows.iter().enumerate() {
            let (gates, shared, sgl) = &mut fronts[c];
            work.push(super::qwen4_arena::pending(
                launch(
                    moe_front_rows2,
                    (
                        &mut *device,
                        offsets,
                        parts.mixer,
                        parts.router,
                        parts.gate16,
                        parts.shared,
                        h,
                        (&mut xs[c], gates, &mut logits_tensors[c], shared, sgl),
                    ),
                )
                .submit(),
            ));
        }
    }
    for w in before {
        w.await?;
    }
    let mut routers = work;
    if !stream {
        for w in std::mem::take(&mut routers) {
            w.await?;
        }
    }
    let mut t_wait = ms(t0);
    // Each row quantized once, under the routing on the host.
    let wide = match (&scratch.records, parts.wide) {
        (Some(records), Some(tables)) => Some((records, tables)),
        (None, _) => None,
        _ => return Err(io::Error::other("no wide scale tables")),
    };
    // Rows an item, and a row's bytes in the experts' input.
    let (per, stride) = match wide.is_some() {
        true => (256, qw::RECORDS),
        false => (64, ROW),
    };
    let mut logits_host = None;
    // The parts of `front` after the routers: the logits' transfer, and the submissions up to the routing.
    let (mut t_read, mut t_queued) = (0.0, 0.0);
    let mut early = None;
    if route_first {
        const SIZE: usize = Chunk::SIZE * Experts::SIZE * 2;
        for router in std::mem::take(&mut routers) {
            router.await?;
        }
        t_wait = ms(t0);
        let buffers: Vec<HbmBuffer> = std::mem::take(&mut logits_tensors)
            .into_iter()
            .map(|l| l.into_buffer())
            .collect();
        let mut host = scratch.host_buffer(0, BATCH_CHUNKS * SIZE);
        {
            let pairs = buffers
                .iter()
                .zip(host.chunks_mut(SIZE))
                .map(|(buffer, bytes)| Ok((buffer.slice(0, ..SIZE).map_err(other)?, bytes)))
                .collect::<io::Result<Vec<_>>>()?;
            device.pdma.to_host(pairs).await.map_err(other)?;
        }
        t_read = ms(t0) - t_wait;
        if route_early() {
            // The worker threads route while this one queues the shared experts and the quantizing (~0.7 ms).
            let host = std::sync::Arc::new(host);
            let (send, receive) = std::sync::mpsc::channel();
            // The task that routes the last part builds the tables too. A chunk's rows take a thread ~0.22 ms.
            let parts_of = if tables_early() { 2 } else { 1 };
            let routed = std::sync::Arc::new(std::sync::Mutex::new((
                vec![None; chunks * parts_of],
                Some(scratch.host_buffer(1, TermRowsW::SIZE * 36)),
            )));
            let (paths, sizes) = ((wide.is_some(), wide.is_some() && moe_rings()), (per, stride));
            for c in 0..chunks * parts_of {
                let (host, send, routed) = (host.clone(), send.clone(), routed.clone());
                super::qwen4_union_attn::host_pool().spawn(move || {
                    let size = SIZE / parts_of;
                    let start = ms(t0);
                    let routes = route_chunk(&host[c * size..(c + 1) * size]);
                    // The buffer goes back to the scratch once every task has let go of it.
                    drop(host);
                    let ready = {
                        let mut routed = routed.lock().unwrap();
                        routed.0[c] = Some((routes, start, ms(t0)));
                        match routed.0.iter().all(Option::is_some) {
                            true => routed.1.take().map(|staged| (std::mem::take(&mut routed.0), staged)),
                            false => None,
                        }
                    };
                    if let Some((parts, staged)) = ready {
                        let parts: Vec<_> = parts.into_iter().flatten().collect();
                        let tasks = parts.iter().fold((f64::MAX, 0f64, 0f64), |(first, last, long), &(_, from, to)| {
                            (first.min(from), last.max(from), long.max(to - from))
                        });
                        let routes: Vec<_> = parts.into_iter().flat_map(|(routes, ..)| routes).collect();
                        let t_routed = ms(t0);
                        let build = move || moe_tables(&routes, paths, sizes, staged);
                        let _ = send.send(match tables_early() {
                            true => {
                                let built = build().map(|t| MoeTables { times: (t_routed, ms(t0)), tasks, ..t });
                                Box::new(move || built) as BuildTables
                            }
                            false => Box::new(build),
                        });
                    }
                });
            }
            drop(send);
            early = Some((host, receive));
        } else {
            logits_host = Some(host);
        }
        let fours = if rows_by_switch() && shared_x4() { chunks / 4 * 4 } else { 0 };
        for (x, front) in xs[..fours].chunks_exact(4).zip(fronts[..fours].chunks_exact_mut(4)) {
            let [(_, s0, _), (_, s1, _), (_, s2, _), (_, s3, _)] = front else { unreachable!() };
            shared_work.push(super::qwen4_arena::pending(
                if super::qwen4_front_lap::rest_lap() {
                launch(
                    super::qwen4_shared_lap::moe_shared_rows_lap_x4,
                    (&mut *device, parts.shared, (&x[0], &x[1], &x[2], &x[3]), (s0, s1, s2, s3)),
                )
                .submit()
                } else {
                launch(
                    moe_shared_rows_sw_x4,
                    (&mut *device, parts.shared, (&x[0], &x[1], &x[2], &x[3]), (s0, s1, s2, s3)),
                )
                .submit()
                },
            ));
        }
        for c in fours..chunks {
            let (_, shared, _) = &mut fronts[c];
            shared_work.push(super::qwen4_arena::pending(
                if rows_by_switch() { launch(moe_shared_rows_sw, (&mut *device, parts.shared, &xs[c], shared)).submit() } else { launch(moe_shared_rows, (&mut *device, parts.shared, &xs[c], shared)).submit() },
            ));
        }
    }
    let mut quantizing = Vec::new();
    if let Some((records, _)) = wide {
        const SIZE: usize = 128 * qw::RECORDS;
        // Four chunks a launch: a launch costs the host more than the chip (QWEN4_QUANT4=0: a chunk a launch).
        let fours = if quant4() { chunks / 4 * 4 } else { 0 };
        for c in (0..fours).step_by(4) {
            use super::qwen4_quant4 as q4;
            let x: q4::QuantIn4 = tensor(&pass_b.alias(c * 128 * ROW..(c + 4) * 128 * ROW).map_err(other)?)?;
            let mut out: q4::QuantOut4 = tensor(&records.alias(c * SIZE..(c + 4) * SIZE).map_err(other)?)?;
            quantizing.push(super::qwen4_arena::pending(
                launch(q4::quantize_rows_x4, (&mut *device, &x, &mut out)).submit(),
            ));
        }
        for c in fours..chunks {
            let x: qw::QuantIn = tensor(&pass_b.alias(c * 128 * ROW..(c + 1) * 128 * ROW).map_err(other)?)?;
            let mut out: qw::QuantOut = tensor(&records.alias(c * SIZE..(c + 1) * SIZE).map_err(other)?)?;
            quantizing.push(super::qwen4_arena::pending(
                launch(qw::quantize_rows, (&mut *device, &x, &mut out)).submit(),
            ));
        }
    }
    let mut streamed: Vec<([usize; 8], [f32; 8])> = Vec::new();
    let mut built: Option<io::Result<MoeTables>> = None;
    if route_first {
        t_queued = ms(t0) - t_wait - t_read;
    }
    if let Some((host, receive)) = early {
        let build: BuildTables = receive.recv().map_err(|_| io::Error::other("a routing task failed"))?;
        built = Some(build());
        if let Ok(host) = std::sync::Arc::try_unwrap(host) {
            scratch.keep_host_buffer(0, host);
        }
    } else if stream {
        const SIZE: usize = Chunk::SIZE * Experts::SIZE * 2;
        let (send, receive) = std::sync::mpsc::channel();
        let mut routers = routers.into_iter().zip(std::mem::take(&mut logits_tensors));
        for c in 0..chunks {
            let bytes = match &logits_host {
                Some(host) => host[c * SIZE..(c + 1) * SIZE].to_vec(),
                None => {
                    let (router, logits) = routers.next().expect("a router a chunk");
                    router.await?;
                    t_wait = ms(t0);
                    let buffer = logits.into_buffer();
                    let mut bytes = vec![0u8; SIZE];
                    let source = buffer.slice(0, ..SIZE).map_err(other)?;
                    device.pdma.to_host(vec![(source, bytes.as_mut_slice())]).await.map_err(other)?;
                    bytes
                }
            };
            let send = send.clone();
            super::qwen4_union_attn::host_pool().spawn(move || {
                let _ = send.send((c, route_chunk(&bytes)));
            });
        }
        drop(send);
        let mut parts: Vec<_> = receive.iter().collect();
        if parts.len() != chunks {
            return Err(io::Error::other("a routing task failed"));
        }
        parts.sort_unstable_by_key(|(c, _)| *c);
        streamed.extend(parts.into_iter().flat_map(|(_, routes)| routes));
    }
    if let Some(host) = logits_host {
        scratch.keep_host_buffer(0, host);
    }
    if std::env::var_os("QWEN4_FRONT_CHECK").is_some() {
        for w in std::mem::take(&mut shared_work) {
            w.await?;
        }
        for c in 0..chunks {
            let mut ref_x: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            let mut ref_gates: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
            let mut ref_logits: Rows<Experts> = HbmTensor::alloc(device).map_err(other)?;
            let mut ref_shared: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            let mut ref_sgl: Rows<G16> = HbmTensor::alloc(device).map_err(other)?;
            launch(
                moe_front_rows2_ref,
                (
                    &mut *device,
                    offsets,
                    parts.mixer,
                    parts.router,
                    parts.gate16,
                    parts.shared,
                    &rows[c],
                    (
                        &mut ref_x,
                        &mut ref_gates,
                        &mut ref_logits,
                        &mut ref_shared,
                        &mut ref_sgl,
                    ),
                ),
            )
            .await
            .map_err(other)?;
            let (gates, shared, sgl) = &fronts[c];
            let outputs = [
                (
                    "x",
                    fetch::<m![Chunk, Hidden]>(device, unsafe { xs[c].view().alias() }).await?,
                    fetch(device, ref_x).await?,
                ),
                (
                    "gates",
                    fetch::<m![Chunk, Gates]>(device, unsafe { gates.view().alias() }).await?,
                    fetch(device, ref_gates).await?,
                ),
                (
                    "logits",
                    fetch::<m![Chunk, Experts]>(device, unsafe {
                        logits_tensors[c].view().alias()
                    })
                    .await?,
                    fetch(device, ref_logits).await?,
                ),
                (
                    "shared",
                    fetch::<m![Chunk, Hidden]>(device, unsafe { shared.view().alias() }).await?,
                    fetch(device, ref_shared).await?,
                ),
                (
                    "sgl",
                    fetch::<m![Chunk, G16]>(device, unsafe { sgl.view().alias() }).await?,
                    fetch(device, ref_sgl).await?,
                ),
            ];
            for (name, got, want) in outputs {
                let differ = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!(
                    "qwen4 front check: chunk {c} {name}: {differ} of {} values differ",
                    want.len()
                );
            }
        }
    }
    if stream {
        // Routed already.
    } else if std::env::var_os("QWEN4_LOGITS_PER_CHUNK").is_some() {
        for logits in logits_tensors {
            logits_all.extend(fetch(device, logits).await?);
        }
    } else {
        // All chunks' router logits in one transfer (row-major BF16, as `fetch` reads them).
        let bufs: Vec<HbmBuffer> = logits_tensors
            .into_iter()
            .map(|l| l.into_buffer())
            .collect();
        let reads: Vec<&HbmBuffer> = bufs.iter().collect();
        for part in super::qwen4_arena::finish(device, Vec::new(), &reads).await? {
            logits_all.extend_from_slice(&part[..Chunk::SIZE * Experts::SIZE]);
        }
    }
    let front = ms(t0);
    let t1 = std::time::Instant::now();
    // Rows by expert, in row order; an expert's rows split into items of up to 64.
    // Few threads: spawning 32 a layer cost ~1.2 ms, more than the routing itself (QWEN4_ROUTE_THREADS).
    let n_threads = std::env::var("QWEN4_ROUTE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8usize)
        .clamp(1, 64);
    let total_rows = chunks * 128;
    let chunk_size = (total_rows + n_threads - 1) / n_threads;
    let mut routes: Vec<([usize; 8], [f32; 8])> = Vec::with_capacity(total_rows);
    let logits_all_ref = &logits_all;
    let sorted_routes = std::env::var_os("QWEN4_ROUTE_SORT").is_some();
    if std::env::var_os("QWEN4_ROUTE_CHECK").is_some() {
        let differ = (0..total_rows)
            .filter(|&g| {
                let row = &logits_all[g * 256..(g + 1) * 256];
                let (a, wa) = route_row(row);
                let (b, wb) = route_row_top8(row);
                a != b || wa.iter().zip(&wb).any(|(x, y)| x.to_bits() != y.to_bits())
            })
            .count();
        eprintln!("qwen4 route check: {differ} of {total_rows} rows differ");
    }
    if stream {
        routes = streamed;
    } else {
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(total_rows);
            if start >= end {
                break;
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for g in start..end {
                    let row = &logits_all_ref[g * 256..(g + 1) * 256];
                    local.push(if sorted_routes {
                        route_row(row)
                    } else {
                        route_row_top8(row)
                    });
                }
                local
            }));
        }
        for h in handles {
            routes.extend(h.join().unwrap());
        }
    });
    }
    let t_topk = ms(t1);
    let rings = wide.is_some() && moe_rings();
    let built = match built {
        Some(built) => built?,
        None => {
            let staged = scratch.host_buffer(1, TermRowsW::SIZE * 36);
            moe_tables(&routes, (wide.is_some(), rings), (per, stride), staged)?
        }
    };
    let MoeTables { items, launches, table, mut staged, ring_table, picks, times, tasks } = built;
    let n = launches * 8;
    let (src, ws) = staged[..n * per * 36].split_at_mut(n * per * 4);
    let bytes = |v: Vec<u8>| v;
    let t_tables = ms(t1);
    let (table_b, src_b, ws_b) = (&scratch.table, &scratch.src, &scratch.ws);
    // The pick offsets go up with the tables unless QWEN4_MOE_PICKS_LATE=1 (one upload a chunk after the experts).
    let picks_early = std::env::var_os("QWEN4_MOE_PICKS_LATE").is_none();
    {
        let tb = bytes(table.iter().flat_map(|x| x.to_le_bytes()).collect());
        let pb = bytes(picks.iter().flat_map(|x| x.to_le_bytes()).collect());
        let (mut tp, mut sp, mut wp, mut pp) = (
            table_b.alias(..n * 8).map_err(other)?,
            src_b.alias(..n * per * 4).map_err(other)?,
            ws_b.alias(..n * per * 32).map_err(other)?,
            scratch.picks.alias(..chunks * 1024 * 4).map_err(other)?,
        );
        let mut pairs = vec![
            (tb.as_slice(), tp.slice_mut(0, ..).map_err(other)?),
            (&*src, sp.slice_mut(0, ..).map_err(other)?),
            (&*ws, wp.slice_mut(0, ..).map_err(other)?),
        ];
        let mut rp = scratch.ring_table.alias(..ring_table.len().max(4)).map_err(other)?;
        if rings {
            pairs.push((ring_table.as_slice(), rp.slice_mut(0, ..).map_err(other)?));
        }
        if picks_early {
            pairs.push((pb.as_slice(), pp.slice_mut(0, ..).map_err(other)?));
        }
        device.pdma.to_hbm(pairs).await.map_err(other)?;
    }
    scratch.keep_host_buffer(1, staged);
    let terms_b = &scratch.terms;
    let route = ms(t1);
    let t2 = std::time::Instant::now();
    let pass: qb::PassRows = tensor(pass_b)?;
    let rows_ref = std::env::var_os("QWEN4_EXPERTS_ROWS_REF").is_some();
    let mut work = quantizing;
    if let Some((records, tables)) = wide {
        let records: qw::Records = tensor(records)?;
        for l in 0..launches {
            let al = |b: &HbmBuffer, size: usize| b.alias(l * 8 * size..(l + 1) * 8 * size).map_err(other);
            if rings {
                let part = |from: usize, bytes: usize| {
                    scratch.ring_table.alias(l * RING_TABLE + from..l * RING_TABLE + from + bytes).map_err(other)
                };
                let gu: qw::RingGu = tensor(&part(0, 256)?)?;
                let down: qw::RingOne = tensor(&part(256, 128)?)?;
                let gu_scales: qw::RingOne = tensor(&part(384, 128)?)?;
                let down_scales: qw::RingOne = tensor(&part(512, 128)?)?;
                let src: qw::BatchSrc = tensor(&al(src_b, per * 4)?)?;
                let weights: qw::BatchW = tensor(&al(ws_b, per * 32)?)?;
                let mut out: qw::BatchTerms = tensor(&al(terms_b, per * ROW)?)?;
                let at = (&gu, &down, &gu_scales, &down_scales);
                work.push(if super::qwen4_experts_hoist::hoist() {
                    use super::qwen4_experts_hoist::{ItemTables, experts_rings_h};
                    let cut = ItemTables::new(&part(0, RING_TABLE)?, &al(src_b, per * 4)?)?;
                    let args = (&mut *device, parts.bank, tables, cut.items(), cut.scales(), &records, &weights, &mut out);
                    if super::qwen4_experts_early::early() {
                        super::qwen4_arena::pending(launch(super::qwen4_experts_early::experts_rings_e, args).submit())
                    } else {
                        super::qwen4_arena::pending(launch(experts_rings_h, args).submit())
                    }
                } else {
                    let args = (&mut *device, parts.bank, tables, at, &records, &src, &weights, &mut out);
                    super::qwen4_arena::pending(launch(qw::experts_rings, args).submit())
                });
                continue;
            }
            let experts: qw::BatchExperts = tensor(&al(table_b, 8)?)?;
            let src: qw::BatchSrc = tensor(&al(src_b, per * 4)?)?;
            let weights: qw::BatchW = tensor(&al(ws_b, per * 32)?)?;
            let mut out: qw::BatchTerms = tensor(&al(terms_b, per * ROW)?)?;
            work.push(super::qwen4_arena::pending(
                launch(
                    qw::experts_wide,
                    (&mut *device, parts.bank, tables, &experts, &records, &src, &weights, &mut out),
                )
                .submit(),
            ));
        }
    }
    for (l, sc) in scratch.partials.iter().take(launches).enumerate() {
        let al = |b: &HbmBuffer, per: usize| b.alias(l * 8 * per..(l + 1) * 8 * per).map_err(other);
        let t: qb::BatchExperts = tensor(&al(table_b, 8)?)?;
        let s: qb::BatchSrc = tensor(&al(src_b, 256)?)?;
        let w: qb::BatchW = tensor(&al(ws_b, 64 * 32)?)?;
        let mut o: qb::BatchTerms = tensor(&al(terms_b, 64 * ROW)?)?;
        let mut p: qb::Partials = tensor(sc)?;
        let args = (
            &mut *device,
            parts.bank,
            tables,
            &t,
            &pass,
            &s,
            &w,
            &mut p,
            &mut o,
        );
        work.push(super::qwen4_arena::pending(if rows_ref {
            launch(qb::experts_batch_ref, args).submit()
        } else {
            launch(qb::experts_batch, args).submit()
        }));
    }
    if !picks_early {
        for w in std::mem::take(&mut work) {
            w.await?;
        }
    }
    let experts = ms(t2);
    let t3 = std::time::Instant::now();
    let mut pick_offsets = Vec::with_capacity(chunks);
    for c in 0..chunks {
        let pc: PickOffsets = if picks_early {
            tensor(
                &scratch
                    .picks
                    .alias(c * 1024 * 4..(c + 1) * 1024 * 4)
                    .map_err(other)?,
            )?
        } else {
            let mut picked: PickOffsets = tensor(
                &scratch
                    .picks
                    .alias(c * 1024 * 4..(c + 1) * 1024 * 4)
                    .map_err(other)?,
            )?;
            write_into(
                device,
                picks[c * 1024..(c + 1) * 1024].to_vec(),
                &mut picked,
            )
            .await?;
            picked
        };
        pick_offsets.push(pc);
    }
    // A group of four chunks in one [`moe_combine_wide_x4`] while it lasts, the chunks left over as today.
    let wide_on = wide.is_some() && combine_g() && combine_x4();
    let mut rows_rest: &mut [StreamRows] = rows;
    let mut c = 0;
    while c < fronts.len() {
        if wide_on && fronts.len() - c >= 4 {
            let (f0, f1, f2, f3) = (&fronts[c], &fronts[c + 1], &fronts[c + 2], &fronts[c + 3]);
            let (r0, rest) = rows_rest.split_at_mut(4);
            let [h0, h1, h2, h3] = r0 else { unreachable!() };
            rows_rest = rest;
            let terms: WTerms = tensor(terms_b)?;
            let args = (
                &mut *device,
                &terms,
                (&pick_offsets[c], &pick_offsets[c + 1], &pick_offsets[c + 2], &pick_offsets[c + 3]),
                (&f0.1, &f1.1, &f2.1, &f3.1),
                (&f0.2, &f1.2, &f2.2, &f3.2),
                (&f0.0, &f1.0, &f2.0, &f3.0),
                (h0, h1, h2, h3),
            );
            work.push(super::qwen4_arena::pending(launch(moe_combine_wide_x4, args).submit()));
            c += 4;
        } else {
            let ((gates, shared, sgl), pc) = (&fronts[c], &pick_offsets[c]);
            work.push(super::qwen4_arena::pending(if wide.is_some() {
                let terms: WTerms = tensor(terms_b)?;
                let args = (&mut *device, &terms, pc, shared, sgl, gates, &mut rows_rest[0]);
                if combine_g() { launch(moe_combine_wide_g, args).submit() } else { launch(moe_combine_wide, args).submit() }
            } else {
                let terms: BTerms = tensor(terms_b)?;
                launch(
                    moe_combine_batch,
                    (&mut *device, &terms, pc, shared, sgl, gates, &mut rows_rest[0]),
                )
                .submit()
            }));
            rows_rest = &mut rows_rest[1..];
            c += 1;
        }
    }
    work.append(&mut shared_work);
    if let Some(carry) = carry {
        carry.append(&mut work);
    } else {
        for w in work {
            w.await?;
        }
    }
    super::qwen4_profile::note(
        "prefill.moe",
        format!(
            "batch {chunks} front {front:.1} (wait {t_wait:.2} read {:.2}: transfer {t_read:.2} queue {t_queued:.2} routed {:.2} built {:.2} first {:.2} last {:.2} longest {:.2}) route {route:.1} (top-k {t_topk:.2} tables {:.2} upload {:.2}) items {} \
             launches {launches} experts {experts:.1} combine {:.1} ms",
            front - t_wait,
            times.0 - t_wait - t_read,
            times.1 - t_wait - t_read,
            tasks.0 - t_wait - t_read,
            tasks.1 - t_wait - t_read,
            tasks.2,
            t_tables - t_topk,
            route - t_tables,
            items,
            ms(t3)
        ),
    );
    Ok(())
}
