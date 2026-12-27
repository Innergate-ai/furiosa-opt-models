//! Qwen4's full attention for a chunk of 128 query rows at once (innergate, 2026-12-13): the
//! products use fom's row-projection contraction order, the key cache of a KV head as the "weight"
//! of the scores and its values, transposed, as the weight of the weighted sum. `attn_chunk` stores
//! unrounded products in feature panels; `attn_chunk_ref` retains the row-major HBM products.
//!
//! Per KV head: `S = Q K^T` in FP32 (Q: the 8 groups x 128 rows; the prologue's queries are BF16
//! values scaled by 1/16, so exact), the causal softmax of each score row in the line layout (a
//! slice holds a row of 2048 positions), the weights as BF16 high and low parts, `O = W V` as
//! the FP32 sum of both parts' products, rounded once. `V^T` comes from a product with the
//! identity (exact).
//!
//! `attn_window_v2` and `attn_chunk_v2` (the default) instead keep both KV heads' scores, probabilities,
//! transposed values, and products on chip. Eight 128-row query groups fill the 256 slices, values
//! transpose directly on the vector engine, and inter-slice reductions join each row's key slices.
use super::qwen4_attn::{Cache, D, G, Kv, P8, Ps};
use super::qwen4_prefill::{Chunk, Lines};
use super::qwen4_project::Hidden;
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::linear::{Affine, Linear, Unrounded};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_std::prelude::*;

axes![
    QRows = 1024,
    Dr = 256,
    Half2 = 2,
    Quad = 4,
    Part2 = 2,
    FScoreElements = 8192
];

type Chip = m![1];
/// The queries of a chunk, FP32 as the prologue writes them (scaled by 1/16).
pub type Queries = HbmTensor<f32, Chip, m![Chunk, Kv, G, D]>;
/// The attended rows of a chunk, each as `AttendedRows`.
pub type ChunkAttended = HbmTensor<bf16, Chip, m![Chunk, Kv, G, D]>;
/// 0 where row `r` sees position `p`, -1e30 where not.
pub type ChunkBias = HbmTensor<bf16, Chip, m![Chunk, Hidden]>;
/// The 256 x 256 identity.
pub type Identity = HbmTensor<bf16, Chip, m![Dr, D]>;
/// FP32 zeros, the scores' (absent) bias.
pub type Zeros = HbmTensor<f32, Chip, m![Hidden]>;
/// FP32 zeros, the weighted sums' (absent) bias.
pub type ZerosD = HbmTensor<f32, Chip, m![D]>;
type StatWidth = m![1 # 8];
/// One union window's unnormalized FP32 accumulators, KV-head and group major.
pub type WindowAccum = HbmTensor<f32, Chip, m![Kv, Half2, Lines, D]>;
axes![StatLanes = 8];
/// One union window's per-row/head max and exponential sum: lane 0 of eight. All eight move (innergate
/// 2026-12-23): with the seven as padding every transfer was one of 4-byte pieces, 12k-20k cycles a store.
pub type WindowStats = HbmTensor<f32, Chip, m![Kv, Half2, Lines, StatLanes]>;

type LCl = m![Lines / 256];
type LSl = m![Lines % 256];
type Line<T = bf16> = DmTensor<T, Chip, LCl, LSl, m![Hidden]>;
type Scalar1 = DmTensor<f32, Chip, LCl, LSl, m![1 # 8]>;
type HalfVrf = VrfTensor<f32, Chip, LCl, LSl, m![Hidden % 1024]>;
type OCl = m![QRows / 512];
type OSl = m![QRows % 512 / 2];
type ScoreKept = Symbol<AttnKeptOutputs<D, Hidden>>;
type ScorePanels = m![Hidden / ({ ScoreKept })];
type ScoreWidth = m![Hidden % ({ ScoreKept })];
type ProductKept = Symbol<AttnKeptOutputs<Hidden, D>>;
type ProductPanels = m![D / ({ ProductKept })];
type ProductWidth = m![D % ({ ProductKept })];

fn half_vrf(device: &mut Device, line: &Line, h: usize) -> HalfVrf {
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

fn scalar_vrf(device: &mut Device, x: &Scalar1) -> VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// Half `h` of each FP32 line `op` the VRF half `b`, into half `h` of `out` (FP32).
fn half_f32(
    device: &mut Device,
    a: &Line<f32>,
    b: &HalfVrf,
    op: FpBinaryOp,
    out: &mut Line<f32>,
    h: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, b)
        .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} 2048]>(h),
        );
}

/// `bf16(a op b)`, as [`half_f32`].
fn half_bf16(
    device: &mut Device,
    a: &Line<f32>,
    b: &HalfVrf,
    op: FpBinaryOp,
    out: &mut Line,
    h: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(h),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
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

/// The causal softmax of 512 score rows (group-major: line `l` is row `l % 128` of its group),
/// the weights as BF16 high and low parts.
fn softmax_lines(device: &mut Device, scores: &Line<f32>, bias: &Line) -> (Line, Line) {
    let mut masked: Line<f32> = DmTensor::new();
    for h in 0..2 {
        let b = half_vrf(device, bias, h);
        half_f32(device, scores, &b, FpBinaryOp::AddF, &mut masked, h);
    }
    let peak: Scalar1 = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let peak = scalar_vrf(device, &peak);
    let mass: Scalar1 = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &peak)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .sub
        .begin(mass.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let w: Line<f32> = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &peak)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let hi: Line = device
        .main
        .begin(w.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut lo: Line = DmTensor::new();
    for h in 0..2 {
        let hv = half_vrf(device, &hi, h);
        half_bf16(device, &w, &hv, FpBinaryOp::SubF, &mut lo, h);
    }
    (hi, lo)
}

/// Unnormalized exponentials and their statistics for a union window. Hidden positions subtract
/// infinity rather than the running peak, so an entirely hidden row has zero weights and zero mass.
fn softmax_window(
    device: &mut Device,
    scores: &Line<f32>,
    bias: &Line,
) -> (Line, Line, Scalar1, Scalar1) {
    const EMPTY: TagGuard =
        TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    const VISIBLE: TagGuard =
        TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    let mut masked: Line<f32> = DmTensor::new();
    for h in 0..2 {
        let b = half_vrf(device, bias, h);
        half_f32(device, scores, &b, FpBinaryOp::AddF, &mut masked, h);
    }
    let peak: Scalar1 = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let peak_v = scalar_vrf(device, &peak);
    let e: Line<f32> = device
        .main
        .begin(masked.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(-1e29f32); 4]))
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(
            FpBinaryOp::SubF,
            Branched::imm(EMPTY, f32::INFINITY).rf(VISIBLE, &peak_v),
        )
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mass: Scalar1 = device
        .main
        .begin(e.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let hi: Line = device
        .main
        .begin(e.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut lo: Line = DmTensor::new();
    for h in 0..2 {
        let hv = half_vrf(device, &hi, h);
        half_bf16(device, &e, &hv, FpBinaryOp::SubF, &mut lo, h);
    }
    (hi, lo, peak, mass)
}

#[derive(Clone, Debug)]
struct AttnChunk<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
struct AttnSliceOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
struct AttnKeptOutputs<I, O>(core::marker::PhantomData<(I, O)>);
#[derive(Clone, Debug)]
struct AttnPassOutputs<I, O>(core::marker::PhantomData<(I, O)>);

/// `rows::Projection`'s derived tile at 128 rows a cluster. Both attention shapes take one pass.
const fn attn_tile(input: usize, output: usize) -> (usize, usize, usize) {
    let mut passes = 1;
    while passes <= output {
        let mut parts = 16;
        while parts <= 256 {
            let chunk = input / parts;
            let groups = parts / 16;
            if input.is_multiple_of(parts)
                && chunk.is_multiple_of(4)
                && 128 * chunk <= 16_384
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
    panic!("no attention row tile fits this projection")
}

impl<I: AxisName, O: AxisName> AxisName for AttnChunk<I, O> {
    const NAME: Ident = Ident::new("AttnRowChunk");
    const SIZE: usize = I::SIZE / attn_tile(I::SIZE, O::SIZE).0;
}
impl<I: AxisName, O: AxisName> AxisName for AttnSliceOutputs<I, O> {
    const NAME: Ident = Ident::new("AttnRowSliceOutputs");
    const SIZE: usize = attn_tile(I::SIZE, O::SIZE).0 / 16 * attn_tile(I::SIZE, O::SIZE).1;
}
impl<I: AxisName, O: AxisName> AxisName for AttnKeptOutputs<I, O> {
    const NAME: Ident = Ident::new("AttnRowKeptOutputs");
    const SIZE: usize = attn_tile(I::SIZE, O::SIZE).1;
}
impl<I: AxisName, O: AxisName> AxisName for AttnPassOutputs<I, O> {
    const NAME: Ident = Ident::new("AttnRowPassOutputs");
    const SIZE: usize = 256 / attn_tile(I::SIZE, O::SIZE).0
        * AttnSliceOutputs::<I, O>::SIZE
        * attn_tile(I::SIZE, O::SIZE).2;
}

axes![BlockRows = 256, HalfRows = 128];

type AK<I, O> = Symbol<AttnChunk<I, O>>;
type AN<I, O> = Symbol<AttnSliceOutputs<I, O>>;
type AR<I, O> = Symbol<AttnKeptOutputs<I, O>>;
type AP<I, O> = Symbol<AttnPassOutputs<I, O>>;
type ACluster = m![BlockRows / HalfRows];
type ABlocks<R> = m![R / BlockRows];
type ASlices<I, O> = m![O % ({ AP<I, O> }) / ({ AN<I, O> }), I / ({ AK<I, O> })];
type AWeight<I, O> =
    DmTensor<bf16, Chip, ACluster, ASlices<I, O>, m![O % ({ AN<I, O> }), I % ({ AK<I, O> })]>;
type AInput<I, O> =
    DmTensor<bf16, Chip, ACluster, ASlices<I, O>, m![BlockRows % HalfRows, I % ({ AK<I, O> })]>;
type ARegister<I, O> = TrfTensor<
    bf16,
    Chip,
    ACluster,
    ASlices<I, O>,
    m![BlockRows % 8],
    m![
        I % ({ AK<I, O> }) / 4,
        BlockRows % HalfRows / 32,
        BlockRows % 32 / 8,
        I % 4
    ],
>;
type AKept<I, O> = m![
    O % ({ AP<I, O> }) / ({ AN<I, O> }),
    O % ({ AN<I, O> }) / ({ AR<I, O> }),
    BlockRows % HalfRows / 8
];
type AFolded<I, O> = m![
    O % ({ AN<I, O> }) / ({ AR<I, O> }),
    O % ({ AR<I, O> }) / 8,
    BlockRows % HalfRows / 8,
    O % 8
];
type AResult<I, O> =
    DmTensor<f32, Chip, ACluster, AKept<I, O>, m![1, BlockRows % 8, O % ({ AR<I, O> })]>;
type AOffsets<I, O> = VrfTensor<
    f32,
    Chip,
    ACluster,
    ASlices<I, O>,
    m![O % ({ AN<I, O> }) / ({ AR<I, O> }), O % ({ AR<I, O> }) / 8, O % 8],
>;
type Projected<I, O> =
    HbmTensor<f32, Chip, m![O / ({ AR<I, O> }), Half2, Lines, O % ({ AR<I, O> })]>;
type FCluster = m![Kv];
type FSlices = m![G, Hidden / 64];
type FQuerySlices = m![G, Chunk / 4];
type FQuery = DmTensor<bf16, Chip, FCluster, FQuerySlices, m![Chunk % 4, D]>;
type FKey = DmTensor<bf16, Chip, FCluster, FSlices, m![Hidden % 64, D]>;
type FKeyRegister = TrfTensor<
    bf16,
    Chip,
    FCluster,
    FSlices,
    m![Hidden % 8],
    m![Hidden % 64 / 16, D / 16, Hidden % 16 / 8, D % 16],
>;
type FScore<T> = DmTensor<T, Chip, FCluster, FSlices, m![Chunk, Hidden % 64]>;
type FPeak = DmTensor<f32, Chip, FCluster, FSlices, m![Chunk]>;
type FTransposed = DmTensor<bf16, Chip, FCluster, FSlices, m![D, Hidden % 64]>;
type FValueRegister =
    TrfTensor<bf16, Chip, FCluster, FSlices, m![D % 8], m![Hidden % 64 / 16, D / 8, Hidden % 16]>;
type FProduct = DmTensor<f32, Chip, FCluster, FQuerySlices, m![Chunk % 4, D]>;
type FStat = DmTensor<f32, Chip, FCluster, FQuerySlices, m![Chunk % 4, { StatWidth }]>;
type FAttended = DmTensor<bf16, Chip, FCluster, FQuerySlices, m![Chunk % 4, D]>;

fn land_attend<I: AxisName, O: AxisName, R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, I]>,
    block: usize,
    landed: &mut AInput<I, O>,
) {
    const { assert!(R::SIZE.is_multiple_of(BlockRows::SIZE)) };
    // SAFETY: the blocks split the rows in order, exactly as `rows::Projection`'s source.
    let blocked: HbmTensorView<'_, bf16, Chip, m![{ ABlocks<R> }, BlockRows, I]> =
        unsafe { input.view().reshape() };
    blocked
        .tile::<ABlocks<R>, 1, m![{ ABlocks<R> } = 1 # ({ ABlocks<R> }), BlockRows, I]>(block)
        .to_dm_view(&mut device.tdma, landed.view_mut());
}

fn attend_register<I: AxisName, O: AxisName>(
    device: &mut Device,
    landed: &AInput<I, O>,
) -> ARegister<I, O> {
    device
        .sub
        .begin(landed.view())
        .fetch::<m![
            BlockRows % 8,
            I % ({ AK<I, O> }) / 4,
            BlockRows % HalfRows / 32
        ], m![BlockRows % 32 / 8, I % 4]>()
        .collect::<m![
            BlockRows % 8,
            I % ({ AK<I, O> }) / 4,
            BlockRows % HalfRows / 32
        ], m![BlockRows % 32 / 8, I % 4]>()
        .to_trf()
}

fn attend_offsets<I: AxisName, O: AxisName>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chip, m![O]>,
) -> AOffsets<I, O> {
    type Group<I, O> = m![O % ({ AN<I, O> }) / ({ AR<I, O> }), O % ({ AR<I, O> }) / 8];
    let in_dm: DmTensor<f32, Chip, ACluster, ASlices<I, O>, m![O % ({ AN<I, O> })]> =
        bias.to_dm(&mut device.tdma);
    device
        .main
        .begin(in_dm.view())
        .fetch::<Group<I, O>, m![O % 8]>()
        .collect::<Group<I, O>, m![O % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Group<I, O> }, O % 8 / 4 % 2], m![O % 4]>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0 / attn_tile(I::SIZE, O::SIZE).0 as f32 },
        )
        .vector_widen_concat::<Group<I, O>, m![O % 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

/// The row projection's contraction and unrounded tail, including its zero-bias addition.
fn attend_block<I: AxisName, O: AxisName>(
    device: &mut Device,
    slab: &AWeight<I, O>,
    offsets: &AOffsets<I, O>,
    register: &ARegister<I, O>,
    kept: &mut AResult<I, O>,
) {
    device
        .main
        .begin(slab.view())
        .fetch::<m![O % ({ AN<I, O> }) / 8, I % ({ AK<I, O> }) / 4], m![O % 8, I % 4]>()
        .collect::<
            m![(O % ({ AN<I, O> }) / 8, I % ({ AK<I, O> }) / 4), O % 8 / (O % 8 / 2)],
            m![O % 8 % (O % 8 / 2), I % 4],
        >()
        .contract_outer::<
            m![O % ({ AN<I, O> }) / 8, I % ({ AK<I, O> }) / 4, BlockRows % HalfRows / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ AN<I, O> }) / 8, BlockRows % HalfRows / 8]>()
        .contract_lane::<AFolded<I, O>, m![BlockRows % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, offsets)
        .vector_inter_slice_reduce::<AKept<I, O>, m![O % ({ AR<I, O> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .transpose::<m![O % ({ AR<I, O> }) / 2, BlockRows % 8], m![O % 2 # 8]>()
        .commit_trim::<m![O % 2]>()
        .commit_view(kept.view_mut());
}

fn store_attend<I: AxisName, O: AxisName>(
    device: &mut Device,
    kept: &AResult<I, O>,
    block: usize,
    output: &mut Projected<I, O>,
) {
    // SAFETY: the half/line and block views cover the same contiguous rows in order.
    let blocked: HbmTensorViewMut<
        '_,
        f32,
        Chip,
        m![O / ({ AR<I, O> }), { ABlocks<QRows> }, BlockRows, O % ({ AR<I, O> })],
    > = unsafe { output.view_mut().reshape() };
    let target = blocked.tile::<ABlocks<QRows>, 1, m![
        O / ({ AR<I, O> }),
        { ABlocks<QRows> } = 1 #{!} ({ ABlocks<QRows> }),
        BlockRows,
        O % ({ AR<I, O> })
    ]>(block);
    kept.view().to_hbm_view(&mut device.tdma, target);
}

/// Unrounded FP32 row products stored as contiguous output-feature panels.
fn project_attend<I: AxisName, O: AxisName, R: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![O, I]>,
    bias: &HbmTensor<f32, Chip, m![O]>,
    input: &HbmTensor<bf16, Chip, m![R, I]>,
) -> Projected<I, O> {
    const {
        assert!(attn_tile(I::SIZE, O::SIZE).2 == 1);
        assert!(R::SIZE == QRows::SIZE);
    }
    let mut first: AInput<I, O> = DmTensor::new();
    let mut second: AInput<I, O> = DmTensor::new();
    land_attend(device, input, 0, &mut first);
    land_attend(device, input, 1, &mut second);
    let slab: AWeight<I, O> = weight.to_dm(&mut device.tdma);
    let offsets = attend_offsets(device, bias);
    let mut kept: AResult<I, O> = DmTensor::new();
    let mut held: AResult<I, O> = DmTensor::new();
    let mut output = HbmTensor::new();
    let register = attend_register(device, &first);
    attend_block(device, &slab, &offsets, &register, &mut kept);
    let next = attend_register(device, &second);
    land_attend(device, input, 2, &mut first);
    store_attend::<I, O>(device, &kept, 0, &mut output);
    attend_block(device, &slab, &offsets, &next, &mut held);
    land_attend(device, input, 3, &mut second);
    store_attend::<I, O>(device, &held, 1, &mut output);
    let register = attend_register(device, &first);
    attend_block(device, &slab, &offsets, &register, &mut kept);
    let next = attend_register(device, &second);
    store_attend::<I, O>(device, &kept, 2, &mut output);
    attend_block(device, &slab, &offsets, &next, &mut held);
    store_attend::<I, O>(device, &held, 3, &mut output);
    output
}

/// KV head `h` with score and weighted-sum products in contiguous FP32 feature panels.
#[allow(clippy::too_many_arguments)]
fn head(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    q: &HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]>,
    bias: &Line,
    identity: &Identity,
    (zeros, zeros_d): (&Zeros, &ZerosD),
    h: usize,
    out: &mut ChunkAttended,
) {
    let mut kh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    let mut vh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    {
        // SAFETY: 2048 positions are [256, 8] in order.
        let kv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { kh.view_mut().reshape() };
        keys.view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, kv);
        // SAFETY: as above.
        let vv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { vh.view_mut().reshape() };
        values
            .view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, vv);
    }
    // V^T: identity rows times V.
    let vt: HbmTensor<bf16, Chip, m![Dr, Hidden]> =
        Linear::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>>::new(Weight::new(&vh))
            .forward(device, identity);
    // SAFETY: Dr and D are both the 256 channels.
    let vt: HbmTensor<bf16, Chip, m![D, Hidden]> = unsafe { vt.reshape::<Chip, m![D, Hidden]>() };
    let mut qh: HbmTensor<bf16, Chip, m![QRows, D]> = HbmTensor::new();
    {
        // SAFETY: [8, 128] rows are 1024 in order.
        let dst: HbmTensorViewMut<'_, bf16, Chip, m![G, Chunk, D]> =
            unsafe { qh.view_mut().reshape() };
        q.view()
            .tile::<m![Kv], 1, m![Kv = 1 # 2, G, Chunk, D]>(h)
            .to_hbm_view(&mut device.tdma, dst);
    }
    let scores = project_attend(device, &kh, zeros, &qh);
    let mut w_hi: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    let mut w_lo: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    for half in 0..2 {
        let mut lines: Line<f32> = DmTensor::new();
        for group in 0..ScorePanels::SIZE {
            scores
                .view()
                .tile::<m![Half2], 1, m![
                    { ScorePanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ScoreWidth }
                ]>(half)
                .tile::<ScorePanels, 1, m![
                    { ScorePanels } = 1 # ({ ScorePanels }),
                    Lines # QRows,
                    { ScoreWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    lines
                        .view_mut()
                        .tile::<ScorePanels, 1, m![{ ScoreWidth } #{!} Hidden]>(group),
                );
        }
        let (hi, lo) = softmax_lines(device, &lines, bias);
        // SAFETY: as in the reference kernel.
        let dh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_hi.view_mut().reshape() };
        hi.view().to_hbm_view(
            &mut device.tdma,
            dh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
        // SAFETY: as above.
        let dl: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_lo.view_mut().reshape() };
        lo.view().to_hbm_view(
            &mut device.tdma,
            dl.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
    }
    let o_hi = project_attend(device, &vt, zeros_d, &w_hi);
    let o_lo = project_attend(device, &vt, zeros_d, &w_lo);
    let mut o: HbmTensor<bf16, Chip, m![QRows, D]> = HbmTensor::new();
    for half in 0..2 {
        let mut ah: DmTensor<f32, Chip, LCl, LSl, m![D]> = DmTensor::new();
        let mut bh: DmTensor<f32, Chip, LCl, LSl, m![D]> = DmTensor::new();
        for group in 0..ProductPanels::SIZE {
            o_hi.view()
                .tile::<m![Half2], 1, m![
                    { ProductPanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ProductWidth }
                ]>(half)
                .tile::<ProductPanels, 1, m![
                    { ProductPanels } = 1 # ({ ProductPanels }),
                    Lines # QRows,
                    { ProductWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    ah.view_mut()
                        .tile::<ProductPanels, 1, m![{ ProductWidth } #{!} D]>(group),
                );
            o_lo.view()
                .tile::<m![Half2], 1, m![
                    { ProductPanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ProductWidth }
                ]>(half)
                .tile::<ProductPanels, 1, m![
                    { ProductPanels } = 1 # ({ ProductPanels }),
                    Lines # QRows,
                    { ProductWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    bh.view_mut()
                        .tile::<ProductPanels, 1, m![{ ProductWidth } #{!} D]>(group),
                );
        }
        let bv: VrfTensor<f32, Chip, LCl, LSl, m![D]> = device
            .sub
            .begin(bh.view())
            .fetch::<m![D / 8], m![D % 8]>()
            .collect::<m![D / 8], m![D % 8]>()
            .to_vrf();
        let sum: DmTensor<bf16, Chip, LCl, LSl, m![D]> = device
            .main
            .begin(ah.view())
            .fetch::<m![D / 8], m![D % 8]>()
            .collect::<m![D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &bv)
            .vector_widen_concat::<m![D / 8], m![D % 8]>()
            .vector_final()
            .cast::<bf16, m![D % 8 # 16]>()
            .commit_trim::<m![D % 8]>()
            .commit();
        let sum: HbmTensor<bf16, Chip, m![Lines, D]> = sum.to_hbm(&mut device.tdma);
        // SAFETY: the output rows are two 512-line halves in order.
        let oh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, D]> =
            unsafe { o.view_mut().reshape() };
        sum.view().to_hbm_view(
            &mut device.tdma,
            oh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, D]>(half),
        );
    }
    // SAFETY: 1024 rows are [8, 128] in order.
    let o: HbmTensorView<'_, bf16, Chip, m![G, Chunk, D]> = unsafe { o.view().reshape() };
    o.to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Kv], 1, m![Chunk, Kv = 1 #{!} 2, G, D]>(h),
    );
}

/// KV head `h` of one union window, retaining the unnormalized FP32 products and LSE statistics.
#[allow(clippy::too_many_arguments)]
fn head_window(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    q: &HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]>,
    bias: &Line,
    identity: &Identity,
    (zeros, zeros_d): (&Zeros, &ZerosD),
    h: usize,
    out: &mut WindowAccum,
    peak_out: &mut WindowStats,
    mass_out: &mut WindowStats,
) {
    let mut kh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    let mut vh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    {
        // SAFETY: 2048 positions are [256, 8] in order.
        let kv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { kh.view_mut().reshape() };
        keys.view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, kv);
        // SAFETY: as above.
        let vv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { vh.view_mut().reshape() };
        values
            .view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, vv);
    }
    let vt: HbmTensor<bf16, Chip, m![Dr, Hidden]> =
        Linear::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>>::new(Weight::new(&vh))
            .forward(device, identity);
    // SAFETY: Dr and D are both the 256 channels.
    let vt: HbmTensor<bf16, Chip, m![D, Hidden]> = unsafe { vt.reshape::<Chip, m![D, Hidden]>() };
    let mut qh: HbmTensor<bf16, Chip, m![QRows, D]> = HbmTensor::new();
    {
        // SAFETY: [8, 128] rows are 1024 in order.
        let dst: HbmTensorViewMut<'_, bf16, Chip, m![G, Chunk, D]> =
            unsafe { qh.view_mut().reshape() };
        q.view()
            .tile::<m![Kv], 1, m![Kv = 1 # 2, G, Chunk, D]>(h)
            .to_hbm_view(&mut device.tdma, dst);
    }
    let scores = project_attend(device, &kh, zeros, &qh);
    let mut w_hi: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    let mut w_lo: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    for half in 0..2 {
        let mut lines: Line<f32> = DmTensor::new();
        for group in 0..ScorePanels::SIZE {
            scores
                .view()
                .tile::<m![Half2], 1, m![
                    { ScorePanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ScoreWidth }
                ]>(half)
                .tile::<ScorePanels, 1, m![
                    { ScorePanels } = 1 # ({ ScorePanels }),
                    Lines # QRows,
                    { ScoreWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    lines
                        .view_mut()
                        .tile::<ScorePanels, 1, m![{ ScoreWidth } #{!} Hidden]>(group),
                );
        }
        let (hi, lo, peak, mass) = softmax_window(device, &lines, bias);
        // SAFETY: as in the normalized kernel.
        let dh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_hi.view_mut().reshape() };
        hi.view().to_hbm_view(
            &mut device.tdma,
            dh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
        // SAFETY: as above.
        let dl: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_lo.view_mut().reshape() };
        lo.view().to_hbm_view(
            &mut device.tdma,
            dl.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
        unsafe { peak.view().reshape::<Chip, LCl, LSl, m![StatLanes]>() }.to_hbm_view(
            &mut device.tdma,
            peak_out
                .view_mut()
                .tile::<m![Kv], 1, m![Kv = 1 #{!} 2, Half2, Lines, StatLanes]>(h)
                .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines #{!} 1024, StatLanes]>(half),
        );
        unsafe { mass.view().reshape::<Chip, LCl, LSl, m![StatLanes]>() }.to_hbm_view(
            &mut device.tdma,
            mass_out
                .view_mut()
                .tile::<m![Kv], 1, m![Kv = 1 #{!} 2, Half2, Lines, StatLanes]>(h)
                .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines #{!} 1024, StatLanes]>(half),
        );
    }
    let o_hi = project_attend(device, &vt, zeros_d, &w_hi);
    let o_lo = project_attend(device, &vt, zeros_d, &w_lo);
    for half in 0..2 {
        let mut ah: DmTensor<f32, Chip, LCl, LSl, m![D]> = DmTensor::new();
        let mut bh: DmTensor<f32, Chip, LCl, LSl, m![D]> = DmTensor::new();
        for group in 0..ProductPanels::SIZE {
            o_hi.view()
                .tile::<m![Half2], 1, m![
                    { ProductPanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ProductWidth }
                ]>(half)
                .tile::<ProductPanels, 1, m![
                    { ProductPanels } = 1 # ({ ProductPanels }),
                    Lines # QRows,
                    { ProductWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    ah.view_mut()
                        .tile::<ProductPanels, 1, m![{ ProductWidth } #{!} D]>(group),
                );
            o_lo.view()
                .tile::<m![Half2], 1, m![
                    { ProductPanels },
                    Half2 = 1 # 2,
                    Lines,
                    { ProductWidth }
                ]>(half)
                .tile::<ProductPanels, 1, m![
                    { ProductPanels } = 1 # ({ ProductPanels }),
                    Lines # QRows,
                    { ProductWidth }
                ]>(group)
                .to_dm_view(
                    &mut device.tdma,
                    bh.view_mut()
                        .tile::<ProductPanels, 1, m![{ ProductWidth } #{!} D]>(group),
                );
        }
        let bv: VrfTensor<f32, Chip, LCl, LSl, m![D]> = device
            .sub
            .begin(bh.view())
            .fetch::<m![D / 8], m![D % 8]>()
            .collect::<m![D / 8], m![D % 8]>()
            .to_vrf();
        let sum: DmTensor<f32, Chip, LCl, LSl, m![D]> = device
            .main
            .begin(ah.view())
            .fetch::<m![D / 8], m![D % 8]>()
            .collect::<m![D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &bv)
            .vector_widen_concat::<m![D / 8], m![D % 8]>()
            .vector_final()
            .commit_trim::<m![D % 8]>()
            .commit();
        sum.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![Kv], 1, m![Kv = 1 #{!} 2, Half2, Lines, D]>(h)
                .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines #{!} 1024, D]>(half),
        );
    }
}

/// KV head `h` of a layer's chunk attention: its queries (group-major) to its attended rows.
#[allow(clippy::too_many_arguments)]
fn head_ref(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    q: &HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]>,
    bias: &Line,
    identity: &Identity,
    (zeros, zeros_d): (&Zeros, &ZerosD),
    h: usize,
    out: &mut ChunkAttended,
) {
    let mut kh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    let mut vh: HbmTensor<bf16, Chip, m![Hidden, D]> = HbmTensor::new();
    {
        // SAFETY: 2048 positions are [256, 8] in order.
        let kv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { kh.view_mut().reshape() };
        keys.view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, kv);
        // SAFETY: as above.
        let vv: HbmTensorViewMut<'_, bf16, Chip, m![Ps, P8, D]> =
            unsafe { vh.view_mut().reshape() };
        values
            .view()
            .tile::<m![Kv], 1, m![Ps, P8, Kv = 1 # 2, D]>(h)
            .to_hbm_view(&mut device.tdma, vv);
    }
    // V^T: identity rows times V.
    let vt: HbmTensor<bf16, Chip, m![Dr, Hidden]> =
        Linear::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>>::new(Weight::new(&vh))
            .forward(device, identity);
    // SAFETY: Dr and D are both the 256 channels.
    let vt: HbmTensor<bf16, Chip, m![D, Hidden]> = unsafe { vt.reshape::<Chip, m![D, Hidden]>() };
    let mut qh: HbmTensor<bf16, Chip, m![QRows, D]> = HbmTensor::new();
    {
        // SAFETY: [8, 128] rows are 1024 in order.
        let dst: HbmTensorViewMut<'_, bf16, Chip, m![G, Chunk, D]> =
            unsafe { qh.view_mut().reshape() };
        q.view()
            .tile::<m![Kv], 1, m![Kv = 1 # 2, G, Chunk, D]>(h)
            .to_hbm_view(&mut device.tdma, dst);
    }
    let scores: HbmTensor<f32, Chip, m![QRows, Hidden]> =
        Unrounded::<D, Hidden, Chip, &HbmTensor<bf16, Chip, m![Hidden, D]>, &Zeros>(
            Affine::new(&kh, zeros),
            core::marker::PhantomData,
        )
        .forward(device, &qh);
    let mut w_hi: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    let mut w_lo: HbmTensor<bf16, Chip, m![QRows, Hidden]> = HbmTensor::new();
    for half in 0..2 {
        // SAFETY: 1024 rows are two halves of 512 in order.
        let s: HbmTensorView<'_, f32, Chip, m![Half2, Lines, Hidden]> =
            unsafe { scores.view().reshape() };
        let lines: Line<f32> = s
            .tile::<m![Half2], 1, m![Half2 = 1 # 2, Lines, Hidden]>(half)
            .to_dm(&mut device.tdma);
        let (hi, lo) = softmax_lines(device, &lines, bias);
        // SAFETY: as above.
        let dh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_hi.view_mut().reshape() };
        hi.view().to_hbm_view(
            &mut device.tdma,
            dh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
        // SAFETY: as above.
        let dl: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, Hidden]> =
            unsafe { w_lo.view_mut().reshape() };
        lo.view().to_hbm_view(
            &mut device.tdma,
            dl.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, Hidden]>(half),
        );
    }
    let product = |device: &mut Device, w: &HbmTensor<bf16, Chip, m![QRows, Hidden]>| {
        let o: HbmTensor<f32, Chip, m![QRows, D]> =
            Unrounded::<Hidden, D, Chip, &HbmTensor<bf16, Chip, m![D, Hidden]>, &ZerosD>(
                Affine::new(&vt, zeros_d),
                core::marker::PhantomData,
            )
            .forward(device, w);
        o
    };
    let o_hi = product(device, &w_hi);
    let o_lo = product(device, &w_lo);
    let a: DmTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = o_hi.to_dm(&mut device.tdma);
    let b: DmTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = o_lo.to_dm(&mut device.tdma);
    let bv: VrfTensor<f32, Chip, OCl, OSl, m![QRows % 2, D]> = device
        .sub
        .begin(b.view())
        .fetch::<m![QRows % 2, D / 8], m![D % 8]>()
        .collect::<m![QRows % 2, D / 8], m![D % 8]>()
        .to_vrf();
    let sum: DmTensor<bf16, Chip, OCl, OSl, m![QRows % 2, D]> = device
        .main
        .begin(a.view())
        .fetch::<m![QRows % 2, D / 8], m![D % 8]>()
        .collect::<m![QRows % 2, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QRows % 2, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bv)
        .vector_widen_concat::<m![QRows % 2, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let o: HbmTensor<bf16, Chip, m![QRows, D]> = sum.to_hbm(&mut device.tdma);
    // SAFETY: 1024 rows are [8, 128] in order.
    let o: HbmTensorView<'_, bf16, Chip, m![G, Chunk, D]> = unsafe { o.view().reshape() };
    o.to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![Kv], 1, m![Chunk, Kv = 1 #{!} 2, G, D]>(h),
    );
}

/// One layer's attention of a chunk, with unrounded products stored in feature panels.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_chunk(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut ChunkAttended,
) {
    // The queries in BF16 (exact), KV-head and group major.
    let qf: DmTensor<f32, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> =
        queries.to_dm(&mut device.tdma);
    let qb: DmTensor<bf16, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> = device
        .main
        .begin(qf.view())
        .fetch::<m![Chunk / 32, D / 8], m![D % 8]>()
        .collect::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 32, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let q: HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]> = qb.to_hbm(&mut device.tdma);
    // The mask, line `l` of a group of 512 taking row `l % 128`.
    let mut copies: HbmTensor<bf16, Chip, m![Quad, Chunk, Hidden]> = HbmTensor::new();
    for j in 0..4 {
        bias.view().to_hbm_view(
            &mut device.tdma,
            copies
                .view_mut()
                .tile::<m![Quad], 1, m![Quad = 1 #{!} 4, Chunk, Hidden]>(j),
        );
    }
    // SAFETY: [4, 128] rows are 512 lines in order.
    let copies: HbmTensor<bf16, Chip, m![Lines, Hidden]> =
        unsafe { copies.reshape::<Chip, m![Lines, Hidden]>() };
    let lines: Line = copies.to_dm(&mut device.tdma);
    head(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        0,
        out,
    );
    head(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        1,
        out,
    );
}

/// The original row-major HBM products, retained for `QWEN4_ATTN_REF` and `QWEN4_ATTN_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_chunk_ref(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut ChunkAttended,
) {
    // The queries in BF16 (exact), KV-head and group major.
    let qf: DmTensor<f32, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> =
        queries.to_dm(&mut device.tdma);
    let qb: DmTensor<bf16, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> = device
        .main
        .begin(qf.view())
        .fetch::<m![Chunk / 32, D / 8], m![D % 8]>()
        .collect::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 32, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let q: HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]> = qb.to_hbm(&mut device.tdma);
    // The mask, line `l` of a group of 512 taking row `l % 128`.
    let mut copies: HbmTensor<bf16, Chip, m![Quad, Chunk, Hidden]> = HbmTensor::new();
    for j in 0..4 {
        bias.view().to_hbm_view(
            &mut device.tdma,
            copies
                .view_mut()
                .tile::<m![Quad], 1, m![Quad = 1 #{!} 4, Chunk, Hidden]>(j),
        );
    }
    // SAFETY: [4, 128] rows are 512 lines in order.
    let copies: HbmTensor<bf16, Chip, m![Lines, Hidden]> =
        unsafe { copies.reshape::<Chip, m![Lines, Hidden]>() };
    let lines: Line = copies.to_dm(&mut device.tdma);
    head_ref(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        0,
        out,
    );
    head_ref(
        device,
        keys,
        values,
        &q,
        &lines,
        identity,
        (zeros, zeros_d),
        1,
        out,
    );
}

/// One union window's batched chunk attention, with unnormalized outputs for an exact LSE merge.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_window(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut WindowAccum,
    peak: &mut WindowStats,
    mass: &mut WindowStats,
) {
    let qf: DmTensor<f32, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> =
        queries.to_dm(&mut device.tdma);
    let qb: DmTensor<bf16, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> = device
        .main
        .begin(qf.view())
        .fetch::<m![Chunk / 32, D / 8], m![D % 8]>()
        .collect::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 32, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let q: HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]> = qb.to_hbm(&mut device.tdma);
    let mut copies: HbmTensor<bf16, Chip, m![Quad, Chunk, Hidden]> = HbmTensor::new();
    for j in 0..4 {
        bias.view().to_hbm_view(
            &mut device.tdma,
            copies
                .view_mut()
                .tile::<m![Quad], 1, m![Quad = 1 #{!} 4, Chunk, Hidden]>(j),
        );
    }
    // SAFETY: [4, 128] rows are 512 lines in order.
    let copies: HbmTensor<bf16, Chip, m![Lines, Hidden]> =
        unsafe { copies.reshape::<Chip, m![Lines, Hidden]>() };
    let lines: Line = copies.to_dm(&mut device.tdma);
    for h in 0..2 {
        head_window(
            device,
            keys,
            values,
            &q,
            &lines,
            identity,
            (zeros, zeros_d),
            h,
            out,
            peak,
            mass,
        );
    }
}

fn flash_score(device: &mut Device, keys: FKeyRegister, query: &FQuery) -> FScore<f32> {
    type Stream = m![
        Chunk % 4 / 2,
        Hidden % 64 / 16,
        D / 32,
        Chunk / 4,
        D / 16 % 2
    ];
    type Steps = m![{ Stream }, Hidden % 16 / 8];
    type Sums = m![Chunk % 4 / 2, Hidden % 64 / 16, Chunk / 4, Hidden % 16 / 8];
    let mut scores = FScore::new();
    device
        .main
        .begin(query.view())
        .fetch::<m![Chunk % 4 / 2, Hidden % 64 / 16, D / 16], m![Chunk % 2, D % 16]>()
        .switch::<FSlices, Stream>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 2,
        })
        .collect::<m![{ Stream }, Chunk % 2], m![D % 16]>()
        .contract_outer::<Steps, m![Chunk % 2, D % 16], _, _, _>(&keys)
        .contract_packet::<m![Chunk % 2]>()
        .contract_time::<Sums>()
        .contract_lane::<m![{ Sums }, Chunk % 2], m![Hidden % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(scores.view_mut());
    scores
}

fn flash_values(device: &mut Device, values: &FKey) -> FTransposed {
    let mut transposed = FTransposed::new();
    device
        .sub
        .begin(values.view())
        .fetch::<m![D / 16, Hidden % 64], m![D % 16]>()
        .collect::<m![D / 16, Hidden % 64], m![D % 16]>()
        .transpose::<m![D / 16, Hidden % 64 / 4, D % 16], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit_view(transposed.view_mut());
    transposed
}

fn flash_upcast(device: &mut Device, input: &FScore<bf16>) -> FScore<f32> {
    device
        .sub
        .begin(input.view())
        .fetch::<m![Chunk, Hidden % 64 / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk, Hidden % 64 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn flash_mask(device: &mut Device, scores: &FScore<f32>, bias: &FScore<f32>) -> FScore<f32> {
    let mut masked = FScore::new();
    for r in 0..8 {
        // SAFETY: mask addition is elementwise; the flat element axis has the same wire order.
        let bias: DmTensorView<'_, f32, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { bias.view().reshape() };
        let bias = bias.tile::<m![FScoreElements / 1024], 1, m![
            FScoreElements % 1024 # 8192
        ]>(r);
        let bias: VrfTensor<f32, Chip, FCluster, FSlices, m![FScoreElements % 1024]> = device
            .sub
            .begin(bias)
            .fetch::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .collect::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .to_vrf();
        // SAFETY: as for the bias.
        let scores: DmTensorView<'_, f32, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { scores.view().reshape() };
        let target: DmTensorViewMut<'_, f32, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { masked.view_mut().reshape() };
        device
            .main
            .begin(scores.tile::<m![FScoreElements / 1024], 1, m![
                FScoreElements % 1024 # 8192
            ]>(r))
            .fetch::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .collect::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![FScoreElements % 1024 / 4], m![FScoreElements % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &bias)
            .vector_widen_concat::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .vector_final()
            .commit_trim::<m![FScoreElements % 8]>()
            .commit_view(target.tile::<m![FScoreElements / 1024], 1, m![
                FScoreElements % 1024 #{!} 8192
            ]>(r));
    }
    masked
}

fn flash_reduce<S: M>(
    device: &mut Device,
    scores: &FScore<f32>,
    op: IntraSliceReduceOpF32,
    inter: InterSliceReduceOpF32,
) -> DmTensor<f32, Chip, FCluster, S, m![Chunk]> {
    device
        .main
        .begin(scores.view())
        .fetch::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .collect::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk, Hidden % 64 / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![Chunk], m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<S, m![Chunk]>(inter)
        .vector_final()
        .transpose::<m![Chunk / 2], m![Chunk % 2 # 8]>()
        .commit_trim::<m![Chunk % 2]>()
        .commit()
}

fn flash_exp(device: &mut Device, scores: &FScore<f32>, peak: &FPeak) -> FScore<f32> {
    const EMPTY: TagGuard =
        TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    const VISIBLE: TagGuard =
        TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    let peak: VrfTensor<f32, Chip, FCluster, FSlices, m![Chunk]> = device
        .sub
        .begin(peak.view())
        .fetch::<m![Chunk / 8], m![Chunk % 8]>()
        .collect::<m![Chunk / 8], m![Chunk % 8]>()
        .to_vrf();
    device
        .main
        .begin(scores.view())
        .fetch::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .collect::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(-1e29f32); 4]))
        .vector_narrow_split::<m![Chunk, Hidden % 64 / 4], m![Hidden % 4]>()
        .vector_fp_binary(
            FpBinaryOp::SubF,
            Branched::imm(EMPTY, f32::INFINITY).rf(VISIBLE, &peak),
        )
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn flash_hi(device: &mut Device, e: &FScore<f32>) -> FScore<bf16> {
    device
        .main
        .begin(e.view())
        .fetch::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .collect::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk, Hidden % 64 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn flash_lo(device: &mut Device, e: &FScore<f32>, hi: &FScore<f32>) -> FScore<bf16> {
    let mut lo = FScore::new();
    for r in 0..8 {
        // SAFETY: the residual subtraction is elementwise; the flat element order is unchanged.
        let hi: DmTensorView<'_, f32, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { hi.view().reshape() };
        let hi = hi.tile::<m![FScoreElements / 1024], 1, m![
            FScoreElements % 1024 # 8192
        ]>(r);
        let hi: VrfTensor<f32, Chip, FCluster, FSlices, m![FScoreElements % 1024]> = device
            .sub
            .begin(hi)
            .fetch::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .collect::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .to_vrf();
        // SAFETY: as for the high probabilities.
        let e: DmTensorView<'_, f32, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { e.view().reshape() };
        let target: DmTensorViewMut<'_, bf16, Chip, FCluster, FSlices, m![FScoreElements]> =
            unsafe { lo.view_mut().reshape() };
        device
            .main
            .begin(e.tile::<m![FScoreElements / 1024], 1, m![
                FScoreElements % 1024 # 8192
            ]>(r))
            .fetch::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .collect::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![FScoreElements % 1024 / 4], m![FScoreElements % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &hi)
            .vector_widen_concat::<m![FScoreElements % 1024 / 8], m![FScoreElements % 8]>()
            .vector_final()
            .cast::<bf16, m![FScoreElements % 8 # 16]>()
            .commit_trim::<m![FScoreElements % 8]>()
            .commit_view(target.tile::<m![FScoreElements / 1024], 1, m![
                FScoreElements % 1024 #{!} 8192
            ]>(r));
    }
    lo
}

fn flash_product(device: &mut Device, weights: &FScore<bf16>, values: &FValueRegister) -> FProduct {
    type Fetch = m![Chunk % 4 / 2, Chunk / 4, Hidden % 64 / 16];
    type Steps = m![{ Fetch }, D / 8];
    type Sums = m![Chunk % 4 / 2, Chunk / 4, D / 8];
    let mut product = FProduct::new();
    device
        .main
        .begin(weights.view())
        .fetch::<Fetch, m![Chunk % 2, Hidden % 16]>()
        .collect::<m![{ Fetch }, Chunk % 2], m![Hidden % 16]>()
        .contract_outer::<Steps, m![Chunk % 2, Hidden % 16], _, _, _>(values)
        .contract_packet::<m![Chunk % 2]>()
        .contract_time::<Sums>()
        .contract_lane::<m![{ Sums }, Chunk % 2], m![D % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FQuerySlices, m![Chunk % 4 / 2, D / 8, Chunk % 2]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit_view(product.view_mut());
    product
}

fn flash_sum(device: &mut Device, hi: &FProduct, lo: &FProduct) -> FProduct {
    device
        .main
        .begin_interleaved::<Half2, _, _, _, _, _>(hi.view(), lo.view())
        .fetch::<m![Chunk % 4, Half2, D / 8], m![D % 8]>()
        .collect::<m![Chunk % 4, Half2, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Half2, m![Chunk % 4, D / 8]>()
        .vector_narrow_split::<m![Chunk % 4, D / 8, D % 8 / 4], m![D % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Chunk % 4, D / 8], m![D % 8]>()
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn flash_normalize(device: &mut Device, e: &FScore<f32>, mass: &FPeak) -> FScore<f32> {
    let inverse: VrfTensor<f32, Chip, FCluster, FSlices, m![Chunk]> = device
        .sub
        .begin(mass.view())
        .fetch::<m![Chunk / 8], m![Chunk % 8]>()
        .collect::<m![Chunk / 8], m![Chunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 4], m![Chunk % 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_concat::<m![Chunk / 8], m![Chunk % 8]>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(e.view())
        .fetch::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .collect::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk, Hidden % 64 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Chunk, Hidden % 64 / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

fn flash_round(device: &mut Device, values: &FProduct) -> FAttended {
    device
        .main
        .begin(values.view())
        .fetch::<m![Chunk % 4, D / 8], m![D % 8]>()
        .collect::<m![Chunk % 4, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk % 4, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk % 4, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn flash_stat(device: &mut Device, stat: &FPeak, op: InterSliceReduceOpF32) -> FStat {
    device
        .sub
        .begin(stat.view())
        .fetch::<m![Chunk], m![1 # 8]>()
        .collect::<m![Chunk], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<FQuerySlices, m![Chunk % 4]>(op)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

type FStatLanes = DmTensor<f32, Chip, FCluster, FQuerySlices, m![Chunk % 4, StatLanes]>;
type FStatV = VrfTensor<f32, Chip, FCluster, FQuerySlices, m![Chunk % 4, { StatWidth }]>;
/// A union state in DM: accumulators, peaks, masses.
type FState = (FProduct, FStat, FStat);

/// One window's unnormalized state; `prefetch` is called ahead of its last three passes.
#[allow(clippy::too_many_arguments)]
/// [`flash_window`]'s prefetch step after the masked scores; the steps 0, 1 and 2 are around the products.
pub(crate) const EARLY: usize = 9;

fn flash_window(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> FState {
    let qf: DmTensor<f32, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> =
        queries.to_dm(&mut device.tdma);
    let qb: DmTensor<bf16, Chip, m![Kv], m![G, Chunk % 32], m![Chunk / 32, D]> = device
        .main
        .begin(qf.view())
        .fetch::<m![Chunk / 32, D / 8], m![D % 8]>()
        .collect::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk / 32, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Chunk / 32, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let q: HbmTensor<bf16, Chip, m![Kv, G, Chunk, D]> = qb.to_hbm(&mut device.tdma);
    let query: FQuery = q.to_dm(&mut device.tdma);
    // SAFETY: Flatten only [Ps, P8]; TDMA maps the interleaved KV heads to clusters.
    let keys: HbmTensorView<'_, bf16, Chip, m![Hidden, Kv, D]> = unsafe { keys.view().reshape() };
    let keys: FKey = keys.to_dm(&mut device.tdma);
    // Loads run under the passes before them, one waiting at a time.
    let bias: FScore<bf16> = bias.to_dm(&mut device.tdma);
    let key_register: FKeyRegister = device
        .sub
        .begin(keys.view())
        .fetch::<m![Hidden % 8, Hidden % 64 / 16, D / 16, Hidden % 16 / 8], m![D % 16]>()
        .collect::<m![Hidden % 8, Hidden % 64 / 16, D / 16, Hidden % 16 / 8], m![D % 16]>()
        .to_trf();
    let scores = flash_score(device, key_register, &query);
    // SAFETY: as for the keys.
    let values: HbmTensorView<'_, bf16, Chip, m![Hidden, Kv, D]> =
        unsafe { values.view().reshape() };
    let values: FKey = values.to_dm(&mut device.tdma);
    let bias = flash_upcast(device, &bias);
    let masked = flash_mask(device, &scores, &bias);
    prefetch(device, EARLY);
    // Dropping Hidden from the slice axes broadcasts one maximum across the
    // group's 32 key slices. Mass stays local until flash_stat sums the slices.
    let peak_shared = flash_reduce::<m![G, 32]>(
        device,
        &masked,
        IntraSliceReduceOpF32::Max,
        InterSliceReduceOpF32::Max,
    );
    // SAFETY: each of the 32 slices now has the same peak for a given row.
    let peak_local: FPeak = unsafe { peak_shared.reshape() };
    let e = flash_exp(device, &masked, &peak_local);
    let mass_local = flash_reduce(
        device,
        &e,
        IntraSliceReduceOpF32::Add,
        InterSliceReduceOpF32::Add,
    );
    let hi = flash_hi(device, &e);
    let hi_rounded = flash_upcast(device, &hi);
    let lo = flash_lo(device, &e, &hi_rounded);
    let transposed = flash_values(device, &values);
    let value_register: FValueRegister = device
        .main
        .begin(transposed.view())
        .fetch::<m![D % 8, Hidden % 64 / 16, D / 8], m![Hidden % 16]>()
        .collect::<m![D % 8, Hidden % 64 / 16, D / 8], m![Hidden % 16]>()
        .to_trf();
    prefetch(device, 0);
    let hi = flash_product(device, &hi, &value_register);
    prefetch(device, 1);
    let lo = flash_product(device, &lo, &value_register);
    prefetch(device, 2);
    let accum = flash_sum(device, &hi, &lo);
    let peak_rows = flash_stat(device, &peak_local, InterSliceReduceOpF32::Max);
    let mass_rows = flash_stat(device, &mass_local, InterSliceReduceOpF32::Add);
    (accum, peak_rows, mass_rows)
}

fn store_state(
    device: &mut Device,
    (accum, peak, mass): FState,
    out: (&mut WindowAccum, &mut WindowStats, &mut WindowStats),
) {
    // SAFETY: group-major rows and statistics already match the public output layout; a statistic's padding
    // lanes are allocated.
    let peak: FStatLanes = unsafe { peak.reshape() };
    let mass: FStatLanes = unsafe { mass.reshape() };
    let accum_out: HbmTensorViewMut<'_, f32, Chip, m![Kv, G, Chunk, D]> = unsafe { out.0.view_mut().reshape() };
    accum.view().to_hbm_view(&mut device.tdma, accum_out);
    let peak_out: HbmTensorViewMut<'_, f32, Chip, m![Kv, G, Chunk, StatLanes]> =
        unsafe { out.1.view_mut().reshape() };
    peak.view().to_hbm_view(&mut device.tdma, peak_out);
    let mass_out: HbmTensorViewMut<'_, f32, Chip, m![Kv, G, Chunk, StatLanes]> =
        unsafe { out.2.view_mut().reshape() };
    mass.view().to_hbm_view(&mut device.tdma, mass_out);
}

/// One union window using key-stationary contractions and on-chip intermediates.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_window_v2(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut WindowAccum,
    peak: &mut WindowStats,
    mass: &mut WindowStats,
) {
    let state = flash_window(device, keys, values, queries, bias, |_, _| {});
    store_state(device, state, (out, peak, mass));
}

/// [`attn_window_v2`] merged into the running state `old` on the chip (innergate 2026-12-23): the arithmetic of
/// `merge_windows` after it, without storing and reloading the window's own state.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_window_merge(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    old_accum: &WindowAccum,
    old_peak: &WindowStats,
    old_mass: &WindowStats,
    out: &mut WindowAccum,
    peak: &mut WindowStats,
    mass: &mut WindowStats,
) {
    let mut accum0: FProduct = DmTensor::new();
    let mut peak0: FStatLanes = DmTensor::new();
    let mut mass0: FStatLanes = DmTensor::new();
    let new = flash_window(device, keys, values, queries, bias, |device, step| {
        // SAFETY: as in `store_state`.
        match step {
            0 => {
                let v: HbmTensorView<'_, f32, Chip, m![Kv, G, Chunk, D]> = unsafe { old_accum.view().reshape() };
                v.to_dm_view(&mut device.tdma, accum0.view_mut());
            }
            1 => {
                let v: HbmTensorView<'_, f32, Chip, m![Kv, G, Chunk, StatLanes]> =
                    unsafe { old_peak.view().reshape() };
                v.to_dm_view(&mut device.tdma, peak0.view_mut());
            }
            2 => {
                let v: HbmTensorView<'_, f32, Chip, m![Kv, G, Chunk, StatLanes]> =
                    unsafe { old_mass.view().reshape() };
                v.to_dm_view(&mut device.tdma, mass0.view_mut());
            }
            _ => {}
        }
    });
    // SAFETY: a statistic is lane 0 of its eight.
    let old: FState = unsafe { (accum0, peak0.reshape(), mass0.reshape()) };
    let state = merge_states(device, &old, &new);
    store_state(device, state, (out, peak, mass));
}

fn fstat_vrf(device: &mut Device, x: &FStat) -> FStatV {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .to_vrf()
}

/// `exp(peak - top)`, or 0 for a state with no mass.
fn fstat_scale(device: &mut Device, peak: &FStat, mass: &FStat, top: &FStatV) -> FStatV {
    const EMPTY: TagGuard = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    let present: FStat = device
        .main
        .begin(mass.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(EMPTY, 0.0f32).imm(TagGuard::all(), 1.0f32),
        )
        .vector_widen_pad::<StatWidth>()
        .vector_final()
        .commit_trim::<StatWidth>()
        .commit();
    let present = fstat_vrf(device, &present);
    let scale: FStat = device
        .main
        .begin(peak.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &present)
        .vector_widen_pad::<StatWidth>()
        .vector_final()
        .commit_trim::<StatWidth>()
        .commit();
    fstat_vrf(device, &scale)
}

/// Two states at the larger peak's scale, added.
fn merge_states(device: &mut Device, old: &FState, new: &FState) -> FState {
    let new_peak = fstat_vrf(device, &new.1);
    let top: FStat = device
        .main
        .begin(old.1.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &new_peak)
        .vector_final()
        .commit_trim::<StatWidth>()
        .commit();
    let top_v = fstat_vrf(device, &top);
    let old_scale = fstat_scale(device, &old.1, &old.2, &top_v);
    let new_scale = fstat_scale(device, &new.1, &new.2, &top_v);
    let mut weighted = |mass: &FStat, scale: &FStatV| -> FStat {
        device
            .main
            .begin(mass.view())
            .fetch::<m![Chunk % 4], StatWidth>()
            .collect::<m![Chunk % 4], StatWidth>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_pad::<StatWidth>()
            .vector_final()
            .commit_trim::<StatWidth>()
            .commit()
    };
    let old_mass = weighted(&old.2, &old_scale);
    let new_mass = weighted(&new.2, &new_scale);
    let new_mass = fstat_vrf(device, &new_mass);
    let mass: FStat = device
        .main
        .begin(old_mass.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &new_mass)
        .vector_final()
        .commit_trim::<StatWidth>()
        .commit();
    let mut weighted = |values: &FProduct, scale: &FStatV| -> FProduct {
        device
            .main
            .begin(values.view())
            .fetch::<m![Chunk % 4, D / 8], m![D % 8]>()
            .collect::<m![Chunk % 4, D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Chunk % 4, D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![Chunk % 4, D / 8], m![D % 8]>()
            .vector_final()
            .commit_trim::<m![D % 8]>()
            .commit()
    };
    let old_accum = weighted(&old.0, &old_scale);
    let new_accum = weighted(&new.0, &new_scale);
    let accum = flash_sum(device, &old_accum, &new_accum);
    (accum, top, mass)
}

/// `accum / mass`, rounded once.
fn flash_finish(device: &mut Device, accum: &FProduct, mass: &FStat) -> FAttended {
    let inverse: FStatV = device
        .sub
        .begin(mass.view())
        .fetch::<m![Chunk % 4], StatWidth>()
        .collect::<m![Chunk % 4], StatWidth>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<StatWidth>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(accum.view())
        .fetch::<m![Chunk % 4, D / 8], m![D % 8]>()
        .collect::<m![Chunk % 4, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunk % 4, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Chunk % 4, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

pub(crate) fn attn_chunk_v2_body(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    out: &mut ChunkAttended,
    prefetch: impl FnMut(&mut Device, usize),
) {
    let (accum, _, mass) = flash_window(device, keys, values, queries, bias, prefetch);
    let attended = flash_finish(device, &accum, &mass);
    attended
        .view()
        .to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Dense chunk attention as one window of [`flash_window`], normalized at the end (innergate 2026-12-24); its
/// reduction order differs from [`attn_chunk`]'s.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_chunk_v2(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    queries: &Queries,
    bias: &ChunkBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    out: &mut ChunkAttended,
) {
    attn_chunk_v2_body(device, keys, values, queries, bias, out, |_, _| {});
}

/// [`attn_chunk`] and [`attn_chunk_v2`] on random rows against the same softmax in f64 on the host, for the chunks
/// at positions 0, 128 and 1,920: each kernel's mean and largest relative error of a row, non-finite values, and
/// microseconds a launch over `n` submitted together.
pub async fn chunk_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use std::io;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    const P: usize = 2048;
    const W: usize = 256;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = |count: usize| -> Vec<bf16> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                bf16::from_f32(2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0)
            })
            .collect()
    };
    let (k, v) = (random(P * 2 * W), random(P * 2 * W));
    let q: Vec<f32> = random(128 * 16 * W).into_iter().map(|x| x.to_f32()).collect();
    let mut eye = vec![bf16::from_f32(0.0); W * W];
    for i in 0..W {
        eye[i * (W + 1)] = bf16::from_f32(1.0);
    }
    macro_rules! up {
        ($t:ty, $s:ty, $e:ty, $v:expr) => {{
            let t: $t = HostTensor::<$s, $e>::from_vec($v).to_hbm(&mut device.pdma).await.map_err(other)?;
            t
        }};
    }
    let keys = up!(Cache, bf16, m![Ps, P8, Kv, D], k.clone());
    let values = up!(Cache, bf16, m![Ps, P8, Kv, D], v.clone());
    let queries = up!(Queries, f32, m![Chunk, Kv, G, D], q.clone());
    let identity = up!(Identity, bf16, m![Dr, D], eye);
    let zeros = up!(Zeros, f32, m![Hidden], vec![0f32; P]);
    let zeros_d = up!(ZerosD, f32, m![D], vec![0f32; W]);
    let mut report = Vec::new();
    for start in [0usize, 128, 1920] {
        let mut mask = vec![bf16::from_f32(0.0); 128 * P];
        for r in 0..128 {
            mask[r * P + (start + r + 1).min(P)..(r + 1) * P].fill(bf16::from_f32(-1e30));
        }
        let bias = up!(ChunkBias, bf16, m![Chunk, Hidden], mask);
        // Every 16th row and the last, all 16 heads.
        let rows: Vec<usize> = (0..128).step_by(16).chain([127]).collect();
        let mut exact: Vec<Vec<f64>> = Vec::new();
        for &r in &rows {
            for h in 0..16 {
                let qr = &q[(r * 16 + h) * W..][..W];
                let at = |t: &[bf16], p: usize, d: usize| f64::from(t[(p * 2 + h / 8) * W + d].to_f32());
                let s: Vec<f64> = (0..=start + r)
                    .map(|p| (0..W).map(|d| f64::from(qr[d]) * at(&k, p, d)).sum())
                    .collect();
                let top = s.iter().copied().fold(f64::MIN, f64::max);
                let mass: f64 = s.iter().map(|x| (x - top).exp()).sum();
                exact.push(
                    (0..W)
                        .map(|d| s.iter().enumerate().map(|(p, x)| (x - top).exp() * at(&v, p, d)).sum::<f64>() / mass)
                        .collect(),
                );
            }
        }
        let mut kept: Vec<Vec<bf16>> = Vec::new();
        macro_rules! run {
            ($name:literal, $kernel:expr) => {{
                // Rows of its own that start as NaN, so a value a kernel does not write shows.
                let mut out = up!(ChunkAttended, bf16, m![Chunk, Kv, G, D], vec![bf16::from_f32(f32::NAN); 128 * 16 * W]);
                macro_rules! go {
                    () => {
                        launch(
                            $kernel,
                            (&mut *device, &keys, &values, &queries, &bias, &identity, &zeros, &zeros_d, &mut out),
                        )
                    };
                }
                // The first launch of an image in a process may differ.
                go!().await.map_err(other)?;
                let t = std::time::Instant::now();
                let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
                for _ in 0..n {
                    work.push(super::qwen4_arena::pending(go!().submit()));
                }
                for w in work {
                    w.await?;
                }
                let us = t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
                let got = out
                    .to_host::<m![Chunk, Kv, G, D]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec();
                let (mut total, mut largest) = (0f64, 0f64);
                for (i, want) in exact.iter().enumerate() {
                    let (r, h) = (rows[i / 16], i % 16);
                    let row = &got[(r * 16 + h) * W..][..W];
                    let e: f64 = row.iter().zip(want).map(|(a, b)| (f64::from(a.to_f32()) - b).powi(2)).sum();
                    let size: f64 = want.iter().map(|b| b * b).sum();
                    let e = (e / size).sqrt();
                    total += e;
                    largest = if e.is_nan() { f64::NAN } else { largest.max(e) };
                }
                let bad = got.iter().filter(|x| !x.to_f32().is_finite()).count();
                report.push((format!("{} at {start} us", $name), us));
                report.push((format!("{} at {start} mean error", $name), total / exact.len() as f64));
                report.push((format!("{} at {start} largest error", $name), largest));
                report.push((format!("{} at {start} non-finite", $name), bad as f64));
                kept.push(got);
            }};
        }
        run!("v1", attn_chunk);
        run!("v2", attn_chunk_v2);
        let differ = kept[0].iter().zip(&kept[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        report.push((format!("v1 and v2 at {start} differ of {}", kept[0].len()), differ as f64));
    }
    Ok(report)
}
