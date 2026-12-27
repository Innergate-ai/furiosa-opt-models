//! Qwen4 QSA indexer scores over one tile of a layer's paged BF16 block keys.
//!
//! A tile gathers 256 pages once, 1,024 block keys in logical order. The 128-row kernel casts its
//! BF16-valued FP32 queries exactly, contracts all 512 query heads with the gathered matrix and
//! reduces the four positive FP32 products of each query. The one-row kernel uses the vector
//! engine directly: padding its four rows to a matrix-engine block would repeat every key product
//! 32 times. Both divide the head sum by `sqrt(128)` as an FP32 division. Entries past a slot's
//! complete blocks are left for the host to mask.
//!
//! The 1,024-block tile fills the row projection's output width. Sparse prefill launches four tiles
//! together, gathering their pages and converting the queries once while retaining the tile-major
//! score layout. Smaller tiles repeat those costs; larger individual tiles need more scratch without
//! reducing the 256-gather tile's already small offset overhead.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::io::Write as _;

use super::qwen4_hugebuf::HugeBuf;

axes![
    R1 = 1,
    R128 = 128,
    Heads = 4,
    Dim = 128,
    TilePages = 256,
    PageBlocks = 4,
    Blocks = 1024,
    QueryRows = 512,
    ScoreTiles = 4,
    QueryBlocks = 2
];

pub(super) type Chip = m![1];
pub(super) type Cl = m![1 # 2];
pub(super) type GatherSlices = Padding<m![TilePages], Broadcast<256>>;
pub(super) type PagePayload = m![PageBlocks, Dim];
pub(super) type Gathered = DmTensor<bf16, Chip, Cl, GatherSlices, PagePayload>;
pub(super) type One = m![1 # 8];
pub(super) type Dots = DmTensor<f32, Chip, Cl, GatherSlices, m![PageBlocks, 1 # 8]>;
pub(super) type Keys = HbmTensor<bf16, Chip, m![Blocks, Dim]>;
pub(super) type Zeros = HbmTensor<f32, Chip, m![Blocks]>;

/// Normed and rotated BF16-valued queries in FP32, `[R, 4, 128]`.
pub type Queries<R> = HbmTensor<f32, Chip, m![R, Heads, Dim]>;
/// A tile's 256 page byte offsets in its layer's block-key pool.
pub type PageOffsets = HbmTensor<i32, Chip, m![TilePages]>;
/// Four tiles' page byte offsets, with sink pages padding the last group.
type PageOffsetsMany = HbmTensor<i32, Chip, m![ScoreTiles, TilePages]>;
/// FP32 indexer scores, `[R, 1024]`.
pub type Scores<R> = HbmTensor<f32, Chip, m![R, Blocks]>;
/// Four score tiles in the same tile-major layout as separate launches.
type ScoresMany = HbmTensor<f32, Chip, m![ScoreTiles, R128, Blocks]>;
/// 16-bit indexer scores as whole numbers of 1/512, `[R, 1024]`; half the bytes of [`Scores<R>`].
type Scores16 = HbmTensor<i16, Chip, m![R128, Blocks]>;
/// Four 16-bit score tiles in the same tile-major layout as separate launches.
pub(super) type ScoresMany16 = HbmTensor<i16, Chip, m![ScoreTiles, R128, Blocks]>;
/// Decode scores in the gather's page and block axes (one flat row of 1,024 values).
pub type Scores1 = HbmTensor<f32, Chip, m![TilePages, PageBlocks, 1 # 8]>;

pub(super) const BLOCK_SCALE: f32 = 11.3137085;
/// Complete QSA blocks one score tile covers.
pub const TILE_BLOCKS: usize = Blocks::SIZE;
/// Block-key pages one score tile covers.
pub const TILE_PAGES: usize = TilePages::SIZE;
/// Tiles scored by one sparse-prefill launch.
pub const SCORE_TILE_GROUP: usize = ScoreTiles::SIZE;

pub(super) fn gather(device: &mut Device, pool: &HbmBuffer, offsets: &PageOffsets) -> Keys {
    let gathered: Gathered = HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma);
    let gathered: HbmTensor<bf16, Chip, m![TilePages, PageBlocks, Dim]> =
        gathered.to_hbm(&mut device.tdma);
    // SAFETY: 256 pages of four contiguous keys are the matrix's 1,024 rows in the same order.
    unsafe { gathered.reshape::<Chip, m![Blocks, Dim]>() }
}

axes![BlockRows = 256, HalfRows = 128];

#[derive(Clone, Debug)]
pub(super) struct IndexChunk;
#[derive(Clone, Debug)]
pub(super) struct IndexSliceOutputs;
#[derive(Clone, Debug)]
pub(super) struct IndexKeptOutputs;
#[derive(Clone, Debug)]
pub(super) struct IndexPassOutputs;

const fn index_tile(input: usize, output: usize) -> (usize, usize, usize) {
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
    panic!("no index-score row tile fits this projection")
}

impl AxisName for IndexChunk {
    const NAME: Ident = Ident::new("IndexRowChunk");
    const SIZE: usize = Dim::SIZE / index_tile(Dim::SIZE, Blocks::SIZE).0;
}
impl AxisName for IndexSliceOutputs {
    const NAME: Ident = Ident::new("IndexRowSliceOutputs");
    const SIZE: usize =
        index_tile(Dim::SIZE, Blocks::SIZE).0 / 16 * index_tile(Dim::SIZE, Blocks::SIZE).1;
}
impl AxisName for IndexKeptOutputs {
    const NAME: Ident = Ident::new("IndexRowKeptOutputs");
    const SIZE: usize = index_tile(Dim::SIZE, Blocks::SIZE).1;
}
impl AxisName for IndexPassOutputs {
    const NAME: Ident = Ident::new("IndexRowPassOutputs");
    const SIZE: usize = 256 / index_tile(Dim::SIZE, Blocks::SIZE).0
        * IndexSliceOutputs::SIZE
        * index_tile(Dim::SIZE, Blocks::SIZE).2;
}

pub(super) type IK = Symbol<IndexChunk>;
pub(super) type IN = Symbol<IndexSliceOutputs>;
pub(super) type IR = Symbol<IndexKeptOutputs>;
pub(super) type IP = Symbol<IndexPassOutputs>;
pub(super) type ICluster = m![BlockRows / HalfRows];
type IBlocks = m![QueryRows / BlockRows];
type IDotBlocks = m![2048 / BlockRows];
pub(super) type ISlices = m![Blocks % ({ IP }) / ({ IN }), Dim / ({ IK })];
pub(super) type IWeight = DmTensor<bf16, Chip, ICluster, ISlices, m![Blocks % ({ IN }), Dim % ({ IK })]>;
pub(super) type IInput = DmTensor<bf16, Chip, ICluster, ISlices, m![BlockRows % HalfRows, Dim % ({ IK })]>;
pub(super) type IRegister = TrfTensor<
    bf16,
    Chip,
    ICluster,
    ISlices,
    m![BlockRows % 8],
    m![
        Dim % ({ IK }) / 4,
        BlockRows % HalfRows / 32,
        BlockRows % 32 / 8,
        Dim % 4
    ],
>;
pub(super) type IKept = m![
    Blocks % ({ IP }) / ({ IN }),
    Blocks % ({ IN }) / ({ IR }),
    BlockRows % HalfRows / 8
];
type IFolded = m![
    Blocks % ({ IN }) / ({ IR }),
    Blocks % ({ IR }) / 8,
    BlockRows % HalfRows / 8,
    Blocks % 8
];
pub(super) type IResult = DmTensor<f32, Chip, ICluster, IKept, m![1, BlockRows % 8, Blocks % ({ IR })]>;
pub(super) type IOffsets = VrfTensor<
    f32,
    Chip,
    ICluster,
    ISlices,
    m![
        Blocks % ({ IN }) / ({ IR }),
        Blocks % ({ IR }) / 8,
        Blocks % 8
    ],
>;

/// Both 256-row blocks of the queries as BF16, 16 rows a slice, each slice's dimensions in runs of eight for its
/// 16 rows: [`land_queries`] then loads runs of 256 bytes (innergate 2026-12-23; straight from the FP32 rows
/// they were 32 bytes, 42k cycles a block).
pub(super) type QueryRuns = HbmTensor<bf16, Chip, m![QueryBlocks, BlockRows / 16, Dim / 8, BlockRows % 16, Dim % 8]>;

pub(super) fn query_runs(device: &mut Device, queries: &Queries<R128>) -> QueryRuns {
    // SAFETY: 128 rows of four heads are two 256-row matrix-input blocks in the same order.
    let blocked: HbmTensorView<'_, f32, Chip, m![QueryBlocks, BlockRows, Dim]> =
        unsafe { queries.view().reshape() };
    let rows: DmTensor<f32, Chip, ICluster, m![QueryBlocks, BlockRows % 128 / 16 # 128], m![BlockRows % 16, Dim]> =
        blocked.to_dm(&mut device.tdma);
    let runs: DmTensor<
        bf16,
        Chip,
        ICluster,
        m![QueryBlocks, BlockRows % 128 / 16 # 128],
        m![Dim / 8, BlockRows % 16, Dim % 8],
    > = device
        .main
        .begin(rows.view())
        .fetch::<m![Dim / 8, BlockRows % 16], m![Dim % 8]>()
        .collect::<m![Dim / 8, BlockRows % 16], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 8, BlockRows % 16, Dim % 8 / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Dim / 8, BlockRows % 16], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    runs.to_hbm(&mut device.tdma)
}

pub(super) fn land_queries(device: &mut Device, runs: &QueryRuns, block: usize) -> IInput {
    const { assert!(IK::SIZE == 8) };
    runs.view()
        .tile::<m![QueryBlocks], 1, m![1 # 2, BlockRows / 16, Dim / 8, BlockRows % 16, Dim % 8]>(block)
        .to_dm(&mut device.tdma)
}

pub(super) fn query_register(device: &mut Device, landed: &IInput) -> IRegister {
    device
        .sub
        .begin(landed.view())
        .fetch::<m![
            BlockRows % 8,
            Dim % ({ IK }) / 4,
            BlockRows % HalfRows / 32
        ], m![BlockRows % 32 / 8, Dim % 4]>()
        .collect::<m![
            BlockRows % 8,
            Dim % ({ IK }) / 4,
            BlockRows % HalfRows / 32
        ], m![BlockRows % 32 / 8, Dim % 4]>()
        .to_trf()
}

pub(super) fn query_offsets(device: &mut Device, bias: &Zeros) -> IOffsets {
    type Group = m![Blocks % ({ IN }) / ({ IR }), Blocks % ({ IR }) / 8];
    let in_dm: DmTensor<f32, Chip, ICluster, ISlices, m![Blocks % ({ IN })]> =
        bias.to_dm(&mut device.tdma);
    device
        .main
        .begin(in_dm.view())
        .fetch::<Group, m![Blocks % 8]>()
        .collect::<Group, m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Group }, Blocks % 8 / 4 % 2], m![Blocks % 4]>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0 / index_tile(Dim::SIZE, Blocks::SIZE).0 as f32 },
        )
        .vector_widen_concat::<Group, m![Blocks % 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

pub(super) fn query_block(
    device: &mut Device,
    slab: &IWeight,
    offsets: &IOffsets,
    register: &IRegister,
    kept: &mut IResult,
) {
    device
        .main
        .begin(slab.view())
        .fetch::<m![Blocks % ({ IN }) / 8, Dim % ({ IK }) / 4], m![Blocks % 8, Dim % 4]>()
        .collect::<m![
            (Blocks % ({ IN }) / 8, Dim % ({ IK }) / 4),
            Blocks % 8 / (Blocks % 8 / 2)
        ], m![Blocks % 8 % (Blocks % 8 / 2), Dim % 4]>()
        .contract_outer::<m![
            Blocks % ({ IN }) / 8,
            Dim % ({ IK }) / 4,
            BlockRows % HalfRows / 8
        ], m![Blocks % 8, Dim % 4], _, _, _>(register)
        .contract_packet::<m![Blocks % 8]>()
        .contract_time::<m![Blocks % ({ IN }) / 8, BlockRows % HalfRows / 8]>()
        .contract_lane::<IFolded, m![BlockRows % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, offsets)
        .vector_inter_slice_reduce::<IKept, m![Blocks % ({ IR }) / 8, Blocks % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .transpose::<m![Blocks % ({ IR }) / 2, BlockRows % 8], m![Blocks % 2 # 8]>()
        .commit_trim::<m![Blocks % 2]>()
        .commit_view(kept.view_mut());
}

fn store_block(
    device: &mut Device,
    kept: &IResult,
    block: usize,
    output: &mut HbmTensor<f32, Chip, m![QueryRows, Blocks]>,
) {
    // SAFETY: the two blocks split the 512 query-head rows in order.
    let blocked: HbmTensorViewMut<'_, f32, Chip, m![{ IBlocks }, BlockRows, Blocks]> =
        unsafe { output.view_mut().reshape() };
    let target = blocked.tile::<IBlocks, 1, m![
        { IBlocks } = 1 #{!} ({ IBlocks }),
        BlockRows,
        Blocks
    ]>(block);
    kept.view().to_hbm_view(&mut device.tdma, target);
}

fn store_block_many(
    device: &mut Device,
    kept: &IResult,
    block: usize,
    output: &mut HbmTensor<f32, Chip, m![ScoreTiles, QueryRows, Blocks]>,
) {
    // SAFETY: four tiles' two row blocks are eight adjacent 256-row blocks in the same order.
    let blocked: HbmTensorViewMut<'_, f32, Chip, m![{ IDotBlocks }, BlockRows, Blocks]> =
        unsafe { output.view_mut().reshape() };
    let target = blocked.tile::<IDotBlocks, 1, m![
        { IDotBlocks } = 1 #{!} ({ IDotBlocks }),
        BlockRows,
        Blocks
    ]>(block);
    kept.view().to_hbm_view(&mut device.tdma, target);
}

fn project_queries(
    device: &mut Device,
    weight: &Keys,
    bias: &Zeros,
    queries: &Queries<R128>,
) -> HbmTensor<f32, Chip, m![QueryRows, Blocks]> {
    const {
        assert!(index_tile(Dim::SIZE, Blocks::SIZE).2 == 1);
        assert!(IBlocks::SIZE == 2);
    }
    let runs = query_runs(device, queries);
    let first = land_queries(device, &runs, 0);
    let second = land_queries(device, &runs, 1);
    let slab: IWeight = weight.to_dm(&mut device.tdma);
    let offsets = query_offsets(device, bias);
    let mut kept: IResult = DmTensor::new();
    let mut held: IResult = DmTensor::new();
    let mut output = HbmTensor::new();
    let register = query_register(device, &first);
    query_block(device, &slab, &offsets, &register, &mut kept);
    let next = query_register(device, &second);
    store_block(device, &kept, 0, &mut output);
    query_block(device, &slab, &offsets, &next, &mut held);
    store_block(device, &held, 1, &mut output);
    output
}

pub(super) fn positive(
    device: &mut Device,
    keys: &Gathered,
    query: &VrfTensor<f32, Chip, Cl, GatherSlices, m![Dim]>,
) -> Dots {
    device
        .main
        .begin(keys.view())
        .fetch::<m![PageBlocks, Dim / 8], m![Dim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![PageBlocks, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PageBlocks, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), query)
        .vector_intra_slice_reduce::<Dim, m![PageBlocks], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

pub(super) fn add(device: &mut Device, sum: &Dots, term: &Dots) -> Dots {
    let term: VrfTensor<f32, Chip, Cl, GatherSlices, m![PageBlocks, 1 # 8]> = device
        .sub
        .begin(term.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .to_vrf();
    device
        .main
        .begin(sum.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Add, &term)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

pub(super) fn query1(
    device: &mut Device,
    queries: &DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]>,
    head: usize,
) -> VrfTensor<f32, Chip, Cl, GatherSlices, m![Dim]> {
    device
        .sub
        .begin(queries.view().tile::<m![Heads], 1, m![1 # 4, Dim]>(head))
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf()
}

/// One query row's four ReLU'd dot products per block, summed and scaled.
#[device(chip = 1)]
pub fn index_scores1(
    device: &mut Device,
    queries: &Queries<R1>,
    pool: &HbmBuffer,
    offsets: &PageOffsets,
) -> Scores1 {
    let gathered: Gathered = HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma);
    let queries: DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]> = queries
        .view()
        .tile::<m![R1], 1, m![R1 = 1 # 1, Heads, Dim]>(0)
        .to_dm(&mut device.tdma);
    let q0 = query1(device, &queries, 0);
    let mut sum = positive(device, &gathered, &q0);
    let q1 = query1(device, &queries, 1);
    let term = positive(device, &gathered, &q1);
    sum = add(device, &sum, &term);
    let q2 = query1(device, &queries, 2);
    let term = positive(device, &gathered, &q2);
    sum = add(device, &sum, &term);
    let q3 = query1(device, &queries, 3);
    let term = positive(device, &gathered, &q3);
    sum = add(device, &sum, &term);
    let scaled: Dots = device
        .main
        .begin(sum.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    scaled.to_hbm(&mut device.tdma)
}

type RowDots<S> = DmTensor<f32, Chip, Cl, S, m![Heads, Blocks]>;
type RowScores<S> = DmTensor<f32, Chip, Cl, S, m![Blocks]>;

fn positive_row<S: M>(device: &mut Device, dots: &RowDots<S>, head: usize) -> RowScores<S> {
    device
        .main
        .begin(
            dots.view()
                .tile::<m![Heads], 1, m![Heads = 1 # 4, Blocks]>(head),
        )
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

fn add_row<S: M>(device: &mut Device, sum: &RowScores<S>, term: &RowScores<S>) -> RowScores<S> {
    let term: VrfTensor<f32, Chip, Cl, S, m![Blocks]> = device
        .sub
        .begin(term.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .to_vrf();
    device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &term)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

fn reduce_rows_into<R: AxisName, O: M>(
    device: &mut Device,
    dots: HbmTensorView<'_, f32, Chip, m![R, Heads, Blocks]>,
    output: HbmTensorViewMut<'_, f32, Chip, O>,
) {
    let dots: RowDots<m![R # 256]> = dots.to_dm(&mut device.tdma);
    // Written out: a loop copies the running sum every pass.
    const { assert!(Heads::SIZE == 4) };
    let sum = positive_row(device, &dots, 0);
    let term = positive_row(device, &dots, 1);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 2);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 3);
    let sum = add_row(device, &sum, &term);
    let scores: RowScores<m![R # 256]> = device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit();
    scores.view().to_hbm_view(&mut device.tdma, output);
}

/// [`reduce_rows_into`], last pass dividing by `BLOCK_SCALE / 512` and committing 16-bit whole
/// numbers instead of FP32.
fn reduce_rows_into16<R: AxisName, O: M>(
    device: &mut Device,
    dots: HbmTensorView<'_, f32, Chip, m![R, Heads, Blocks]>,
    output: HbmTensorViewMut<'_, i16, Chip, O>,
) {
    let dots: RowDots<m![R # 256]> = dots.to_dm(&mut device.tdma);
    // Written out: a loop copies the running sum every pass.
    const { assert!(Heads::SIZE == 4) };
    let sum = positive_row(device, &dots, 0);
    let term = positive_row(device, &dots, 1);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 2);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 3);
    let sum = add_row(device, &sum, &term);
    // No clip: the engine has none before the conversion. Unit-scale queries and keys keep a score below 46, and a
    // 131k-token prompt's highest was 21.8; an I16 of 1/512 holds 64.
    let scores: DmTensor<i16, Chip, Cl, m![R # 256], m![Blocks]> = device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_div(BLOCK_SCALE / 512.0)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_fp_to_fxp(31)
        .vector_final()
        .cast::<i16, m![Blocks % 8 # 16]>()
        .commit_trim::<m![Blocks % 8]>()
        .commit();
    scores.view().to_hbm_view(&mut device.tdma, output);
}

fn reduce_rows<R: AxisName>(
    device: &mut Device,
    dots: &HbmTensor<f32, Chip, m![R, Heads, Blocks]>,
) -> Scores<R> {
    let mut scores = HbmTensor::new();
    reduce_rows_into(device, dots.view(), scores.view_mut());
    scores
}

fn reduce_rows_many(
    device: &mut Device,
    dots: &HbmTensor<f32, Chip, m![ScoreTiles, R128, Heads, Blocks]>,
) -> ScoresMany {
    let dots: RowDots<m![ScoreTiles / 4, R128 # 256]> = dots.to_dm(&mut device.tdma);
    // Written out: a loop copies the running sum every pass.
    const { assert!(Heads::SIZE == 4) };
    let sum = positive_row(device, &dots, 0);
    let term = positive_row(device, &dots, 1);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 2);
    let sum = add_row(device, &sum, &term);
    let term = positive_row(device, &dots, 3);
    let sum = add_row(device, &sum, &term);
    let scores: RowScores<m![ScoreTiles / 4, R128 # 256]> = device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit();
    scores.to_hbm(&mut device.tdma)
}

/// One hundred twenty-eight query rows scoring one gathered tile on the matrix engine.
#[device(chip = 1)]
pub fn index_scores128(
    device: &mut Device,
    queries: &Queries<R128>,
    pool: &HbmBuffer,
    offsets: &PageOffsets,
    zeros: &Zeros,
) -> Scores<R128> {
    let keys = gather(device, pool, offsets);
    let dots = project_queries(device, &keys, zeros, queries);
    // SAFETY: the contraction's 512 rows are 128 query rows of four heads in the same order.
    let dots: HbmTensor<f32, Chip, m![R128, Heads, Blocks]> =
        unsafe { dots.reshape::<Chip, m![R128, Heads, Blocks]>() };
    reduce_rows(device, &dots)
}

#[allow(clippy::too_many_arguments)]
fn project_tile_many(
    device: &mut Device,
    pool: &HbmBuffer,
    tile_offsets: &PageOffsets,
    bias_offsets: &IOffsets,
    register: &IRegister,
    next: &IRegister,
    kept: &mut IResult,
    held: &mut IResult,
    scores: &mut ScoresMany,
    tile: usize,
) {
    let keys = gather(device, pool, tile_offsets);
    let slab: IWeight = keys.to_dm(&mut device.tdma);
    query_block(device, &slab, bias_offsets, register, kept);
    let mut dots: HbmTensor<f32, Chip, m![QueryRows, Blocks]> = HbmTensor::new();
    store_block(device, kept, 0, &mut dots);
    query_block(device, &slab, bias_offsets, next, held);
    store_block(device, held, 1, &mut dots);
    // SAFETY: the contraction's 512 rows are 128 query rows of four heads in the same order.
    let dots: HbmTensor<f32, Chip, m![R128, Heads, Blocks]> =
        unsafe { dots.reshape::<Chip, m![R128, Heads, Blocks]>() };
    let target = scores.view_mut().tile::<m![ScoreTiles], 1, m![
        ScoreTiles = 1 #{!} 4,
        R128,
        Blocks
    ]>(tile);
    reduce_rows_into(device, dots.view(), target);
}

/// [`project_tile_many`], reducing into 16-bit scores.
#[allow(clippy::too_many_arguments)]
fn project_tile_many16(
    device: &mut Device,
    pool: &HbmBuffer,
    tile_offsets: &PageOffsets,
    bias_offsets: &IOffsets,
    register: &IRegister,
    next: &IRegister,
    kept: &mut IResult,
    held: &mut IResult,
    scores: &mut ScoresMany16,
    tile: usize,
) {
    let keys = gather(device, pool, tile_offsets);
    let slab: IWeight = keys.to_dm(&mut device.tdma);
    query_block(device, &slab, bias_offsets, register, kept);
    let mut dots: HbmTensor<f32, Chip, m![QueryRows, Blocks]> = HbmTensor::new();
    store_block(device, kept, 0, &mut dots);
    query_block(device, &slab, bias_offsets, next, held);
    store_block(device, held, 1, &mut dots);
    // SAFETY: the contraction's 512 rows are 128 query rows of four heads in the same order.
    let dots: HbmTensor<f32, Chip, m![R128, Heads, Blocks]> =
        unsafe { dots.reshape::<Chip, m![R128, Heads, Blocks]>() };
    let target = scores.view_mut().tile::<m![ScoreTiles], 1, m![
        ScoreTiles = 1 #{!} 4,
        R128,
        Blocks
    ]>(tile);
    reduce_rows_into16(device, dots.view(), target);
}

/// Four independent score tiles with one query conversion, register load and launch.
#[device(chip = 1)]
pub fn index_scores128x4(
    device: &mut Device,
    queries: &Queries<R128>,
    pool: &HbmBuffer,
    offsets0: &PageOffsets,
    offsets1: &PageOffsets,
    offsets2: &PageOffsets,
    offsets3: &PageOffsets,
    zeros: &Zeros,
) -> ScoresMany {
    let runs = query_runs(device, queries);
    let first = land_queries(device, &runs, 0);
    let second = land_queries(device, &runs, 1);
    let bias_offsets = query_offsets(device, zeros);
    let register = query_register(device, &first);
    let next = query_register(device, &second);
    let mut kept: IResult = DmTensor::new();
    let mut held: IResult = DmTensor::new();
    let mut scores: ScoresMany = HbmTensor::new();
    project_tile_many(
        device,
        pool,
        offsets0,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        0,
    );
    project_tile_many(
        device,
        pool,
        offsets1,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        1,
    );
    project_tile_many(
        device,
        pool,
        offsets2,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        2,
    );
    project_tile_many(
        device,
        pool,
        offsets3,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        3,
    );
    scores
}

/// [`index_scores128x4`], committing 16-bit whole numbers of 1/512 so the download is half as large.
#[device(chip = 1)]
pub fn index_scores128x4_i16(
    device: &mut Device,
    queries: &Queries<R128>,
    pool: &HbmBuffer,
    offsets0: &PageOffsets,
    offsets1: &PageOffsets,
    offsets2: &PageOffsets,
    offsets3: &PageOffsets,
    zeros: &Zeros,
) -> ScoresMany16 {
    let runs = query_runs(device, queries);
    let first = land_queries(device, &runs, 0);
    let second = land_queries(device, &runs, 1);
    let bias_offsets = query_offsets(device, zeros);
    let register = query_register(device, &first);
    let next = query_register(device, &second);
    let mut kept: IResult = DmTensor::new();
    let mut held: IResult = DmTensor::new();
    let mut scores: ScoresMany16 = HbmTensor::new();
    project_tile_many16(
        device,
        pool,
        offsets0,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        0,
    );
    project_tile_many16(
        device,
        pool,
        offsets1,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        1,
    );
    project_tile_many16(
        device,
        pool,
        offsets2,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        2,
    );
    project_tile_many16(
        device,
        pool,
        offsets3,
        &bias_offsets,
        &register,
        &next,
        &mut kept,
        &mut held,
        &mut scores,
        3,
    );
    scores
}

/// Host oracle: FP32 `[R, 4, 128]` queries against raw BF16 pool bytes and 256 page byte offsets.
pub fn scores_reference(q: &[f32], block_keys: &[u8], page_offsets: &[i32]) -> Vec<f32> {
    assert_eq!(q.len() % (Heads::SIZE * Dim::SIZE), 0);
    assert_eq!(page_offsets.len(), TilePages::SIZE);
    assert_eq!(block_keys.len() % 2, 0);
    let rows = q.len() / (Heads::SIZE * Dim::SIZE);
    let mut scores = vec![0.0; rows * Blocks::SIZE];
    for row in 0..rows {
        for block in 0..Blocks::SIZE {
            let base = page_offsets[block / PageBlocks::SIZE] as usize
                + block % PageBlocks::SIZE * Dim::SIZE * 2;
            let mut sum = 0.0;
            for head in 0..Heads::SIZE {
                let mut dot = 0.0;
                for d in 0..Dim::SIZE {
                    let at = base + d * 2;
                    let key =
                        bf16::from_bits(u16::from_le_bytes([block_keys[at], block_keys[at + 1]]));
                    dot += q[(row * Heads::SIZE + head) * Dim::SIZE + d] * key.to_f32();
                }
                sum += dot.max(0.0);
            }
            scores[row * Blocks::SIZE + block] = sum / BLOCK_SCALE;
        }
    }
    scores
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

async fn upload<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    if values.len() != A::SIZE {
        return Err(invalid(format!(
            "expected {} values, not {}",
            A::SIZE,
            values.len()
        )));
    }
    HostTensor::<D, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

/// One layer's runtime-sized BF16 block-key pool for checking indexer score tiles.
pub struct IndexScores {
    pool: HbmBuffer,
    zeros: Zeros,
    pages: usize,
}

impl IndexScores {
    /// Allocates a pool of `pages` 1 KiB block-key pages and the contraction's zero bias.
    pub async fn new(device: &mut Device, pages: usize) -> io::Result<Self> {
        if pages == 0 || pages > (i32::MAX as usize + 1) / 1024 {
            return Err(invalid("block-key pool page count out of range"));
        }
        let pool = HbmBuffer::alloc(device, pages * 1024).map_err(io::Error::other)?;
        let zeros = upload(device, vec![0.0; Blocks::SIZE]).await?;
        Ok(Self { pool, zeros, pages })
    }

    /// Replaces the complete raw BF16 `[pages, 4, 128]` block-key pool.
    pub async fn upload(&self, device: &mut Device, block_keys: &[u8]) -> io::Result<()> {
        let expected = self.pages * 1024;
        if block_keys.len() != expected {
            return Err(invalid(format!(
                "the block-key pool must hold exactly {expected} bytes"
            )));
        }
        let mut pool = self.pool.alias(..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![(
                block_keys,
                pool.slice_mut(0, ..).map_err(io::Error::other)?,
            )])
            .await
            .map_err(io::Error::other)
    }

    /// Scores one tile for 1 or 128 query rows and returns FP32 `[R, 1024]` values.
    pub async fn run(
        &self,
        device: &mut Device,
        q: Vec<f32>,
        page_offsets: Vec<i32>,
    ) -> io::Result<Vec<f32>> {
        if q.len() % (Heads::SIZE * Dim::SIZE) != 0 || page_offsets.len() != TilePages::SIZE {
            return Err(invalid("expected [R, 4, 128] queries and 256 page offsets"));
        }
        let rows = q.len() / (Heads::SIZE * Dim::SIZE);
        let offsets: PageOffsets = upload(device, page_offsets).await?;
        match rows {
            R1::SIZE => {
                let q: Queries<R1> = upload(device, q).await?;
                launch(index_scores1, (&mut *device, &q, &self.pool, &offsets))
                    .await
                    .map_err(io::Error::other)?
                    .to_host::<m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)
                    // Each score is padded to 8 values; the score is the first.
                    .map(|scores| scores.into_vec().into_iter().step_by(8).collect())
            }
            R128::SIZE => {
                let q: Queries<R128> = upload(device, q).await?;
                launch(
                    index_scores128,
                    (&mut *device, &q, &self.pool, &offsets, &self.zeros),
                )
                .await
                .map_err(io::Error::other)?
                .to_host::<m![R128, Blocks]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)
                .map(HostTensor::into_vec)
            }
            _ => Err(invalid("index scores take 1 or 128 query rows")),
        }
    }
}

/// Reused QSA score tiles, host read-back storage, and one chunk's pooled attention operands.
pub struct ScoreScratch {
    offsets: HbmBuffer,
    scores1: HbmBuffer,
    scores128: HbmBuffer,
    zeros: Zeros,
    tables: HbmBuffer,
    biases: HbmBuffer,
    tiles: usize,
    host: tokio::sync::Mutex<ScoreHost>,
}

struct ScoreHost {
    bytes1: HugeBuf,
    bytes128: HugeBuf,
    row_scores: Vec<f32>,
    picked: Vec<[usize; super::qwen4_kvpool::PICKED]>,
    tables: HugeBuf,
    biases: HugeBuf,
    /// The current selection's decode tables/biases are encoded and uploaded.
    decode_ready: bool,
}

/// Wall time spent in the stages of one sparse chunk's selection, in milliseconds.
#[derive(Default)]
pub struct SelectTiming {
    pub scores: f64,
    pub download: f64,
    pub host: f64,
    pub upload: f64,
}

/// One row's selected blocks and, for `QWEN4_QSA_CHECK`, its dense device scores.
pub struct Selected {
    pub picked: [usize; super::qwen4_kvpool::PICKED],
    pub scores: Option<Vec<f32>>,
}

fn sparse_site<T, E: std::fmt::Display>(site: &str, result: Result<T, E>) -> io::Result<T> {
    result.map_err(|error| io::Error::other(format!("{site}: {error}")))
}

fn decode_score_row(bytes: &[u8], row: usize, tiles: usize, scores: &mut [f32]) {
    for tile in 0..tiles {
        let from = (tile * 128 + row) * TILE_BLOCKS * 4;
        let input = &bytes[from..from + TILE_BLOCKS * 4];
        let output = &mut scores[tile * TILE_BLOCKS..(tile + 1) * TILE_BLOCKS];
        for (score, bytes) in output.iter_mut().zip(input.chunks_exact(4)) {
            *score = f32::from_le_bytes(bytes.try_into().expect("four score bytes"));
        }
    }
}

/// [`decode_score_row`], reading the 16-bit whole numbers of 1/512 [`super::qwen4_pick::scores16`]
/// leaves in `bytes` and giving back the FP32 scores.
fn decode_score_row16(bytes: &[u8], row: usize, tiles: usize, scores: &mut [f32]) {
    for tile in 0..tiles {
        let from = (tile * 128 + row) * TILE_BLOCKS * 2;
        let input = &bytes[from..from + TILE_BLOCKS * 2];
        let output = &mut scores[tile * TILE_BLOCKS..(tile + 1) * TILE_BLOCKS];
        for (score, bytes) in output.iter_mut().zip(input.chunks_exact(2)) {
            *score = i16::from_le_bytes(bytes.try_into().expect("two score bytes")) as f32 / 512.0;
        }
    }
}

/// `QWEN4_SELECT_DUMP` settings, read once: the dump file path and the first chunk `start` to
/// dump (`QWEN4_SELECT_DUMP_FROM`, default 0).
struct SelectDump {
    path: std::path::PathBuf,
    from: usize,
}

fn select_dump_config() -> Option<&'static SelectDump> {
    static CONFIG: std::sync::OnceLock<Option<SelectDump>> = std::sync::OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let path = std::env::var_os("QWEN4_SELECT_DUMP")?;
            let from = std::env::var("QWEN4_SELECT_DUMP_FROM")
                .ok()
                .and_then(|raw| raw.parse().ok())
                .unwrap_or(0);
            Some(SelectDump {
                path: path.into(),
                from,
            })
        })
        .as_ref()
}

/// Appends one chunk's selections to the `QWEN4_SELECT_DUMP` file: a u64 little-endian `start`,
/// then 128 rows × 512 u32 little-endian block ids; dense rows (picked not computed) are written
/// as 512 × 0xFFFFFFFF. IO errors are reported, never fatal.
fn select_dump(start: usize, picked: &[[usize; super::qwen4_kvpool::PICKED]]) {
    let Some(config) = select_dump_config() else {
        return;
    };
    if start < config.from {
        return;
    }
    let block = super::qwen4_kvpool::QSA_BLOCK;
    let mut record =
        Vec::with_capacity(8 + picked.len() * super::qwen4_kvpool::PICKED * std::mem::size_of::<u32>());
    record.extend_from_slice(&(start as u64).to_le_bytes());
    for (row, row_picked) in picked.iter().enumerate() {
        if (start + row + 1) / block <= super::qwen4_kvpool::PICKED {
            record.extend(
                std::iter::repeat_n(0xFFFF_FFFFu32, super::qwen4_kvpool::PICKED)
                    .flat_map(|value| value.to_le_bytes()),
            );
        } else {
            record.extend(
                row_picked
                    .iter()
                    .flat_map(|&block_id| (block_id as u32).to_le_bytes()),
            );
        }
    }
    match std::fs::OpenOptions::new().create(true).append(true).open(&config.path) {
        Ok(mut file) => {
            if let Err(error) = file.write_all(&record) {
                eprintln!("qwen4 select dump: write failed: {error}");
            }
        }
        Err(error) => eprintln!(
            "qwen4 select dump: open {} failed: {error}",
            config.path.display()
        ),
    }
}

fn alias<D: Scalar, A: M>(
    buffer: &HbmBuffer,
    range: std::ops::Range<usize>,
    site: &str,
) -> io::Result<HbmTensor<D, Chip, A>> {
    sparse_site(
        site,
        HbmTensor::try_from(sparse_site(site, buffer.alias(range))?),
    )
}

/// One decode row's score-tile page byte offsets for its `complete` blocks: each tile's 256 page
/// offsets, sink pages past the complete blocks. `max_tiles` bounds the row's tiles. The caller
/// pads for grouped launches.
fn score_offsets(
    pool: &super::qwen4_kvcommit::KvPool,
    slot: usize,
    complete: usize,
    max_tiles: usize,
) -> io::Result<(Vec<i32>, usize)> {
    if complete <= super::qwen4_kvpool::PICKED || complete > max_tiles * TILE_BLOCKS {
        return Err(invalid("sparse QSA block count out of range"));
    }
    let table = sparse_site("sparse tile page table", pool.table(slot))?;
    if complete * super::qwen4_kvpool::QSA_BLOCK > table.capacity() {
        return Err(invalid("sparse QSA blocks exceed the slot's pages"));
    }
    let tiles = complete.div_ceil(TILE_BLOCKS);
    let mut offsets = Vec::with_capacity(tiles * TILE_PAGES);
    for tile in 0..tiles {
        for page in 0..TILE_PAGES {
            let block = tile * TILE_BLOCKS + page * super::qwen4_kvpool::PAGE_BLOCKS;
            offsets.push(if block < complete {
                table.block_key_offset(block)
            } else {
                pool.block_key_sink_offset()
            });
        }
    }
    Ok((offsets, tiles))
}

/// Encodes the selection's 128-row decode tables and biases into `host`, threading the rows.
/// Rows past the dense threshold take their sparse entries/bias; dense rows keep their dense ones.
fn encode_decode_operands(
    host: &mut ScoreHost,
    table: &super::qwen4_kvpool::PageTable,
    start: usize,
    tiles: usize,
) {
    let table_bytes = super::qwen4_kvattn_decode::Table::size();
    let bias_bytes = super::qwen4_kvattn_decode::Bias::size();
    let bytes = &host.bytes128[..];
    let scores16 = super::qwen4_pick::scores16();
    std::thread::scope(|scope| {
        let picked = host.picked.chunks_mut(16);
        let tables = host.tables.chunks_mut(16 * table_bytes);
        let biases = host.biases.chunks_mut(16 * bias_bytes);
        for (worker, ((picked, tables), biases)) in picked.zip(tables).zip(biases).enumerate() {
            scope.spawn(move || {
                let mut row_scores = vec![0.0; tiles * TILE_BLOCKS];
                for local in 0..picked.len() {
                    let row = worker * 16 + local;
                    let position = start + row;
                    let row_complete = (position + 1) / super::qwen4_kvpool::QSA_BLOCK;
                    if row_complete > super::qwen4_kvpool::PICKED {
                        if scores16 {
                            decode_score_row16(bytes, row, tiles, &mut row_scores);
                        } else {
                            decode_score_row(bytes, row, tiles, &mut row_scores);
                        }
                        picked[local] =
                            super::qwen4_kvpool::top_picked(&row_scores[..row_complete]);
                    }
                    let entries = if row_complete <= super::qwen4_kvpool::PICKED {
                        super::qwen4_kvpool::dense_entries(table, position)
                    } else {
                        super::qwen4_kvpool::sparse_entries(table, &picked[local], position)
                    };
                    let bias = if row_complete <= super::qwen4_kvpool::PICKED {
                        super::qwen4_kvpool::dense_bias(position, row_complete)
                    } else {
                        super::qwen4_kvpool::sparse_bias(position)
                    };
                    let table_out = &mut tables[local * table_bytes..(local + 1) * table_bytes];
                    for (word, value) in table_out
                        .chunks_exact_mut(4)
                        .zip(super::qwen4_kvattn_decode::decode_table(&entries))
                    {
                        word.copy_from_slice(&value.to_le_bytes());
                    }
                    let bias_out = &mut biases[local * bias_bytes..(local + 1) * bias_bytes];
                    for (word, value) in bias_out
                        .chunks_exact_mut(4)
                        .zip(super::qwen4_kvattn_decode::decode_bias(&bias))
                    {
                        word.copy_from_slice(&value.to_le_bytes());
                    }
                }
            });
        }
    });
}

impl ScoreScratch {
    /// Allocates score storage for every tile a row before `max_positions` can need.
    pub async fn new(device: &mut Device, max_positions: usize) -> io::Result<Self> {
        let tiles = max_positions
            .div_ceil(super::qwen4_kvpool::QSA_BLOCK)
            .div_ceil(TILE_BLOCKS);
        if tiles == 0 {
            return Err(invalid("QSA scratch needs at least one score tile"));
        }
        let score_tiles = tiles.next_multiple_of(SCORE_TILE_GROUP);
        let offsets_bytes = score_tiles * PageOffsets::size();
        let scores1_bytes = tiles * Scores1::size();
        let scores128_bytes = score_tiles * Scores::<R128>::size();
        let table_bytes = 128 * super::qwen4_kvattn_decode::Table::size();
        let bias_bytes = 128 * super::qwen4_kvattn_decode::Bias::size();
        Ok(Self {
            offsets: HbmBuffer::alloc(device, offsets_bytes).map_err(io::Error::other)?,
            scores1: HbmBuffer::alloc(device, scores1_bytes).map_err(io::Error::other)?,
            scores128: HbmBuffer::alloc(device, scores128_bytes).map_err(io::Error::other)?,
            zeros: upload(device, vec![0.0; Blocks::SIZE]).await?,
            tables: HbmBuffer::alloc(device, table_bytes).map_err(io::Error::other)?,
            biases: HbmBuffer::alloc(device, bias_bytes).map_err(io::Error::other)?,
            tiles,
            host: tokio::sync::Mutex::new(ScoreHost {
                bytes1: HugeBuf::new(scores1_bytes),
                bytes128: HugeBuf::new(scores128_bytes),
                row_scores: vec![0.0; tiles * TILE_BLOCKS],
                picked: vec![[0; super::qwen4_kvpool::PICKED]; 128],
                tables: HugeBuf::new(table_bytes),
                biases: HugeBuf::new(bias_bytes),
                decode_ready: false,
            }),
        })
    }

    async fn write_offsets(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        slot: usize,
        complete: usize,
    ) -> io::Result<usize> {
        let (mut offsets, tiles) = score_offsets(pool, slot, complete, self.tiles)?;
        offsets.resize(
            tiles.next_multiple_of(SCORE_TILE_GROUP) * TILE_PAGES,
            pool.block_key_sink_offset(),
        );
        let bytes = offsets
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut place = sparse_site(
            "sparse score tile offsets buffer view",
            self.offsets.alias(..bytes.len()),
        )?;
        let target = sparse_site(
            "sparse score tile offsets target slice",
            place.slice_mut(0, ..),
        )?;
        sparse_site(
            "sparse score tile offsets upload",
            device.pdma.to_hbm(vec![(bytes.as_slice(), target)]).await,
        )?;
        Ok(tiles)
    }

    /// Queues every score tile of one decode row after its own block key has been prepared.
    pub async fn score1(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        slot: usize,
        layer: usize,
        query: &HbmBuffer,
        complete: usize,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let tiles = self.write_offsets(device, pool, slot, complete).await?;
        let query: Queries<R1> = alias(
            query,
            0..Queries::<R1>::size(),
            "index_scores1 one-row query view",
        )?;
        for tile in 0..tiles {
            let offsets: PageOffsets = alias(
                &self.offsets,
                tile * PageOffsets::size()..(tile + 1) * PageOffsets::size(),
                &format!("index_scores1 tile {tile} offsets view"),
            )?;
            let mut scores: Scores1 = alias(
                &self.scores1,
                tile * Scores1::size()..(tile + 1) * Scores1::size(),
                &format!("index_scores1 tile {tile} output view"),
            )?;
            work.push(super::qwen4_arena::pending(
                launch(
                    index_scores1,
                    (&mut *device, &query, pool.block_key_pool(layer)?, &offsets),
                )
                .output(&mut scores)
                .submit(),
            ));
        }
        Ok(())
    }

    /// Waits for one decode row's tiles, downloads them together, and selects its top 512 blocks.
    pub async fn select1(
        &self,
        device: &mut Device,
        work: Vec<super::qwen4_arena::Pending>,
        complete: usize,
        check: bool,
    ) -> io::Result<Selected> {
        for pending in work {
            sparse_site("index_scores1 kernel", pending.await)?;
        }
        let tiles = complete.div_ceil(TILE_BLOCKS);
        let used = tiles * Scores1::size();
        let mut host = self.host.lock().await;
        let scores = sparse_site("index_scores1 read-back view", self.scores1.alias(..used))?;
        let source = sparse_site("index_scores1 read-back slice", scores.slice(0, ..))?;
        sparse_site(
            "index_scores1 score download",
            device
                .pdma
                .to_host(vec![(source, &mut host.bytes1[..used])])
                .await,
        )?;
        for tile in 0..tiles {
            for block in 0..TILE_BLOCKS {
                let at = tile * Scores1::size() + block * 8 * 4;
                host.row_scores[tile * TILE_BLOCKS + block] = f32::from_le_bytes([
                    host.bytes1[at],
                    host.bytes1[at + 1],
                    host.bytes1[at + 2],
                    host.bytes1[at + 3],
                ]);
            }
        }
        let picked = super::qwen4_kvpool::top_picked(&host.row_scores[..complete]);
        let scores = check.then(|| host.row_scores[..complete].to_vec());
        Ok(Selected { picked, scores })
    }

    /// Queues every score tile of a sparse prefill chunk, covering its last row's complete blocks.
    pub async fn score128(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        slot: usize,
        layer: usize,
        query: &HbmBuffer,
        complete: usize,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        if complete <= super::qwen4_kvpool::PICKED {
            return Ok(());
        }
        let tiles = self.write_offsets(device, pool, slot, complete).await?;
        let query: Queries<R128> = alias(
            query,
            0..Queries::<R128>::size(),
            "index_scores128 128-row query view",
        )?;
        // SAFETY: this alias retains the zero bias's mapping through the queued launches.
        let zeros: Zeros = unsafe { self.zeros.view().alias() };
        for group in 0..tiles.div_ceil(SCORE_TILE_GROUP) {
            // One tile's 256 page offsets per operand: a tiled view of a [4, 256] tensor cannot be
            // reshaped to one tile's offsets (its padded element is four tiles).
            let tile_offsets = |t: usize| -> io::Result<PageOffsets> {
                let at = group * PageOffsetsMany::size() + t * PageOffsets::size();
                alias(
                    &self.offsets,
                    at..at + PageOffsets::size(),
                    &format!("index_scores128x4 group {group} tile {t} offsets view"),
                )
            };
            let (offsets0, offsets1, offsets2, offsets3) =
                (tile_offsets(0)?, tile_offsets(1)?, tile_offsets(2)?, tile_offsets(3)?);
            if super::qwen4_pick::scores16() {
                let mut scores: ScoresMany16 = alias(
                    &self.scores128,
                    group * ScoresMany16::size()..(group + 1) * ScoresMany16::size(),
                    &format!("index_scores128x4_i16 group {group} output view"),
                )?;
                // QWEN4_SCORES_LAP=0 keeps the old kernel; the lap kernel writes the same I16
                // scores with the dots reduced in DM.
                if super::qwen4_scores_lap::scores_lap() {
                    work.push(super::qwen4_arena::pending(
                        launch(
                            super::qwen4_scores_lap::index_scores128x4_lap,
                            (
                                &mut *device,
                                &query,
                                pool.block_key_pool(layer)?,
                                &offsets0,
                                &offsets1,
                                &offsets2,
                                &offsets3,
                                &zeros,
                            ),
                        )
                        .output(&mut scores)
                        .submit(),
                    ));
                } else {
                    work.push(super::qwen4_arena::pending(
                        launch(
                            index_scores128x4_i16,
                            (
                                &mut *device,
                                &query,
                                pool.block_key_pool(layer)?,
                                &offsets0,
                                &offsets1,
                                &offsets2,
                                &offsets3,
                                &zeros,
                            ),
                        )
                        .output(&mut scores)
                        .submit(),
                    ));
                }
            } else {
                let mut scores: ScoresMany = alias(
                    &self.scores128,
                    group * ScoresMany::size()..(group + 1) * ScoresMany::size(),
                    &format!("index_scores128x4 group {group} output view"),
                )?;
                work.push(super::qwen4_arena::pending(
                    launch(
                        index_scores128x4,
                        (
                            &mut *device,
                            &query,
                            pool.block_key_pool(layer)?,
                            &offsets0,
                            &offsets1,
                            &offsets2,
                            &offsets3,
                            &zeros,
                        ),
                    )
                    .output(&mut scores)
                    .submit(),
                ));
            }
        }
        Ok(())
    }

    /// Selects every chunk row's visible top 512. The decode tables and biases are encoded and
    /// uploaded eagerly only under `QWEN4_QSA_EAGER_DECODE=1`; otherwise
    /// [`ScoreScratch::ensure_decode_operands`] builds them when a reader needs them, because the
    /// union path consumes only `picked`.
    pub async fn select128(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        slot: usize,
        start: usize,
        work: Vec<super::qwen4_arena::Pending>,
        check: bool,
    ) -> io::Result<(Selected, SelectTiming)> {
        let elapsed = |at: std::time::Instant| at.elapsed().as_secs_f64() * 1e3;
        let stage = std::time::Instant::now();
        for pending in work {
            sparse_site("index_scores128 kernel", pending.await)?;
        }
        let mut timing = SelectTiming {
            scores: elapsed(stage),
            ..SelectTiming::default()
        };
        let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        let tiles = complete.div_ceil(TILE_BLOCKS);
        let used = if super::qwen4_pick::scores16() {
            tiles * Scores16::size()
        } else {
            tiles * Scores::<R128>::size()
        };
        let table = sparse_site("sparse tile page table", pool.table(slot))?;
        let mut host = self.host.lock().await;
        let stage = std::time::Instant::now();
        if complete > super::qwen4_kvpool::PICKED {
            let scores = sparse_site(
                "index_scores128 read-back view",
                self.scores128.alias(..used),
            )?;
            let source = sparse_site("index_scores128 read-back slice", scores.slice(0, ..))?;
            sparse_site(
                "index_scores128 score download",
                device
                    .pdma
                    .to_host(vec![(source, &mut host.bytes128[..used])])
                    .await,
            )?;
        }
        timing.download = elapsed(stage);
        let stage = std::time::Instant::now();
        let host = &mut *host;
        // A new selection invalidates the previous one's encoded operands.
        host.decode_ready = false;
        let bytes = &host.bytes128[..];
        let scores16 = super::qwen4_pick::scores16();
        // QWEN4_QSA_EAGER_DECODE=1 restores the eager behaviour: encode and upload the 128-row
        // decode tables and biases with the selection.
        let eager = std::env::var_os("QWEN4_QSA_EAGER_DECODE").is_some();
        if eager {
            encode_decode_operands(host, table, start, tiles);
        } else {
            super::qwen4_union_attn::host_pool().scope(|scope| {
                for (worker, picked) in host.picked.chunks_mut(4).enumerate() {
                    scope.spawn(move |_| {
                        let mut row_scores = vec![0.0; tiles * TILE_BLOCKS];
                        for local in 0..picked.len() {
                            let row = worker * 4 + local;
                            let row_complete =
                                (start + row + 1) / super::qwen4_kvpool::QSA_BLOCK;
                            if row_complete > super::qwen4_kvpool::PICKED {
                                if scores16 {
                                    decode_score_row16(bytes, row, tiles, &mut row_scores);
                                } else {
                                    decode_score_row(bytes, row, tiles, &mut row_scores);
                                }
                                picked[local] = super::qwen4_kvpool::top_picked(
                                    &row_scores[..row_complete],
                                );
                            }
                        }
                    });
                }
            });
        }
        select_dump(start, host.picked.as_slice());
        // QWEN4_QSA_UNION=1: how many distinct blocks the chunk's sparse rows select together, plus the
        // chunk's own 32 blocks (sizes the batched sparse attention windows).
        if std::env::var_os("QWEN4_QSA_UNION").is_some() {
            let first = start / super::qwen4_kvpool::QSA_BLOCK;
            let mut union: std::collections::BTreeSet<usize> = (first..first + 32).collect();
            let mut sparse = 0;
            for row in 0..128 {
                if (start + row + 1) / super::qwen4_kvpool::QSA_BLOCK > super::qwen4_kvpool::PICKED
                {
                    union.extend(host.picked[row].iter().copied());
                    sparse += 1;
                }
            }
            let local = union.range(first.saturating_sub(512)..).count();
            eprintln!(
                "qwen4 qsa union: start {start} complete {complete} sparse rows {sparse} union {} blocks \
                 ({local} within the last 512 blocks)",
                union.len()
            );
        }
        timing.host = elapsed(stage);
        if eager {
            let stage = std::time::Instant::now();
            let (mut tables, mut biases) = (
                sparse_site("sparse prefill table upload view", self.tables.alias(..))?,
                sparse_site("sparse prefill bias upload view", self.biases.alias(..))?,
            );
            let table_target =
                sparse_site("sparse prefill table target slice", tables.slice_mut(0, ..))?;
            let bias_target =
                sparse_site("sparse prefill bias target slice", biases.slice_mut(0, ..))?;
            sparse_site(
                "sparse prefill table and bias upload",
                device
                    .pdma
                    .to_hbm(vec![
                        (&host.tables[..], table_target),
                        (&host.biases[..], bias_target),
                    ])
                    .await,
            )?;
            timing.upload = elapsed(stage);
            host.decode_ready = true;
        }
        let last = 127;
        let picked = host.picked[last];
        let row_complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        let scores = if check && row_complete > super::qwen4_kvpool::PICKED {
            if scores16 {
                decode_score_row16(&host.bytes128, last, tiles, &mut host.row_scores);
            } else {
                decode_score_row(&host.bytes128, last, tiles, &mut host.row_scores);
            }
            Some(host.row_scores[..row_complete].to_vec())
        } else {
            None
        };
        Ok((Selected { picked, scores }, timing))
    }

    /// The first half of [`ScoreScratch::select128`]: waits for the score launches and downloads the scores; the
    /// ms of both.
    pub async fn fetch128(
        &self,
        device: &mut Device,
        start: usize,
        work: Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<[f64; 2]> {
        let t = std::time::Instant::now();
        for pending in work {
            sparse_site("index_scores128 kernel", pending.await)?;
        }
        let waited = t.elapsed().as_secs_f64() * 1e3;
        let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        let used = if super::qwen4_pick::scores16() {
            complete.div_ceil(TILE_BLOCKS) * Scores16::size()
        } else {
            complete.div_ceil(TILE_BLOCKS) * Scores::<R128>::size()
        };
        let mut host = self.host.lock().await;
        // A new selection invalidates the previous one's encoded operands.
        host.decode_ready = false;
        if complete > super::qwen4_kvpool::PICKED {
            let scores = sparse_site(
                "index_scores128 read-back view",
                self.scores128.alias(..used),
            )?;
            let source = sparse_site("index_scores128 read-back slice", scores.slice(0, ..))?;
            sparse_site(
                "index_scores128 score download",
                device
                    .pdma
                    .to_host(vec![(source, &mut host.bytes128[..used])])
                    .await,
            )?;
        }
        Ok([waited, t.elapsed().as_secs_f64() * 1e3 - waited])
    }

    /// The second half, on the host alone: every row's picked blocks from the downloaded scores, as
    /// [`ScoreScratch::select128`] picks them. Several chunks' scratches can pick at once.
    pub fn pick128(&self, start: usize) -> io::Result<Vec<[usize; super::qwen4_kvpool::PICKED]>> {
        let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        let tiles = complete.div_ceil(TILE_BLOCKS);
        let mut host = (self.host.try_lock()).map_err(|_| invalid("a chunk's scores are in use"))?;
        let host = &mut *host;
        let bytes = &host.bytes128[..];
        let (fast, compare) = super::qwen4_pick::mode();
        let scores16 = super::qwen4_pick::scores16();
        super::qwen4_union_attn::host_pool().scope(|scope| {
            for (worker, picked) in host.picked.chunks_mut(4).enumerate() {
                scope.spawn(move |_| {
                    let mut row_scores = vec![0.0; if fast && !compare { 0 } else { tiles * TILE_BLOCKS }];
                    for (local, picked) in picked.iter_mut().enumerate() {
                        let row = worker * 4 + local;
                        let row_complete = (start + row + 1) / super::qwen4_kvpool::QSA_BLOCK;
                        if row_complete > super::qwen4_kvpool::PICKED {
                            if fast {
                                *picked = if scores16 {
                                    super::qwen4_pick::pick_row16(bytes, row, row_complete)
                                } else {
                                    super::qwen4_pick::pick_row(bytes, row, row_complete)
                                };
                                if !compare {
                                    continue;
                                }
                            }
                            if scores16 {
                                decode_score_row16(bytes, row, tiles, &mut row_scores);
                            } else {
                                decode_score_row(bytes, row, tiles, &mut row_scores);
                            }
                            let old = super::qwen4_kvpool::top_picked(&row_scores[..row_complete]);
                            if fast {
                                super::qwen4_pick::compared(&old, picked, &row_scores);
                            }
                            *picked = old;
                        }
                    }
                });
            }
        });
        select_dump(start, host.picked.as_slice());
        Ok(host.picked.clone())
    }

    /// Encodes and uploads this selection's 128-row decode tables and biases into device storage,
    /// once per selection. The union path consumes only `picked`; the decode operands are read by
    /// the non-union `attend_rows128` fallback and the `QWEN4_UNION_CHECK` comparison, so the rest
    /// of a run never pays for them. `QWEN4_QSA_EAGER_DECODE=1` makes `select128` do this work
    /// eagerly instead, and this call then returns immediately.
    pub async fn ensure_decode_operands(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        slot: usize,
        start: usize,
    ) -> io::Result<()> {
        let mut host = self.host.lock().await;
        if host.decode_ready {
            return Ok(());
        }
        let complete = (start + 128) / super::qwen4_kvpool::QSA_BLOCK;
        let tiles = complete.div_ceil(TILE_BLOCKS);
        let table = sparse_site("sparse tile page table", pool.table(slot))?;
        let host = &mut *host;
        encode_decode_operands(host, table, start, tiles);
        let (mut tables, mut biases) = (
            sparse_site("sparse prefill table upload view", self.tables.alias(..))?,
            sparse_site("sparse prefill bias upload view", self.biases.alias(..))?,
        );
        let table_target =
            sparse_site("sparse prefill table target slice", tables.slice_mut(0, ..))?;
        let bias_target =
            sparse_site("sparse prefill bias target slice", biases.slice_mut(0, ..))?;
        sparse_site(
            "sparse prefill table and bias upload",
            device
                .pdma
                .to_hbm(vec![
                    (&host.tables[..], table_target),
                    (&host.biases[..], bias_target),
                ])
                .await,
        )?;
        host.decode_ready = true;
        Ok(())
    }

    /// The chunk rows' picked logical blocks, consumed by union-window planning without changing
    /// the selection algorithm or its table/bias interface.
    pub async fn picked128(&self) -> Vec<[usize; super::qwen4_kvpool::PICKED]> {
        self.host.lock().await.picked.clone()
    }

    /// The complete chunk's stacked selected tables.
    pub fn tables(
        &self,
    ) -> io::Result<super::qwen4_kvattn_decode::Tables<super::qwen4_kvattn_decode::R128>> {
        alias(
            &self.tables,
            0..128 * super::qwen4_kvattn_decode::Table::size(),
            "sparse prefill 128-row table view",
        )
    }

    /// The complete chunk's stacked biases.
    pub fn biases(
        &self,
    ) -> io::Result<super::qwen4_kvattn_decode::Biases<super::qwen4_kvattn_decode::R128>> {
        alias(
            &self.biases,
            0..128 * super::qwen4_kvattn_decode::Bias::size(),
            "sparse prefill 128-row bias view",
        )
    }

    /// One prefill row's selected table.
    pub fn table(&self, row: usize) -> io::Result<super::qwen4_kvattn_decode::Table> {
        let size = super::qwen4_kvattn_decode::Table::size();
        alias(
            &self.tables,
            row * size..(row + 1) * size,
            &format!("sparse prefill row {row} table view"),
        )
    }

    /// One prefill row's selected bias.
    pub fn bias(&self, row: usize) -> io::Result<super::qwen4_kvattn_decode::Bias> {
        let size = super::qwen4_kvattn_decode::Bias::size();
        alias(
            &self.biases,
            row * size..(row + 1) * size,
            &format!("sparse prefill row {row} bias view"),
        )
    }
}

/// The batched decode users a [`UserScores`] holds score regions for: the chip's sequence slots.
const USERS: usize = super::qwen4_engine::SLOTS;

/// The blocks of all users up to which [`UserScores::select`] picks on the calling thread: 8 users of
/// 750 blocks take 54 us there and ~113 us through the pool, whose wake-up costs more than the work.
/// `QWEN4_PICK_INLINE=0` always takes the pool. Read once.
fn pick_inline() -> usize {
    static BLOCKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| {
        let value = std::env::var("QWEN4_PICK_INLINE").ok();
        value.and_then(|v| v.parse().ok()).unwrap_or(16_384)
    })
}

/// A user's best blocks from its downloaded score tiles, in block order: the blocks of
/// [`super::qwen4_kvpool::top_picked`], but of several equal scores at the last place the first
/// ones. The last score that makes it is selected, then one scan in block order collects, so
/// nothing is sorted.
fn pick_user<'a>(tiles: impl Iterator<Item = &'a [u8]>, complete: usize) -> [usize; super::qwen4_kvpool::PICKED] {
    const PICKED: usize = super::qwen4_kvpool::PICKED;
    let mut keys: Vec<i32> = Vec::with_capacity(complete.next_multiple_of(TILE_BLOCKS));
    for tile in tiles {
        // An integer in the order of `f32::total_cmp`.
        keys.extend(tile.chunks_exact(8 * 4).map(|block| {
            let x = i32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            x ^ (((x >> 31) as u32) >> 1) as i32
        }));
    }
    assert!(complete > PICKED && keys.len() >= complete);
    keys.truncate(complete);
    let last = *keys.clone().select_nth_unstable_by(PICKED - 1, |a, b| b.cmp(a)).1;
    let mut equal = PICKED - keys.iter().filter(|&&key| key > last).count();
    let mut picked = [0; PICKED + 1];
    let mut count = 0;
    for (block, &key) in keys.iter().enumerate() {
        let tie = key == last && equal > 0;
        equal -= tie as usize;
        picked[count] = block;
        count += (key > last || tie) as usize;
    }
    assert_eq!(count, PICKED);
    *picked.first_chunk().expect("one place more")
}

/// The (user, tile) pairs of [`UserScores::submit_users`] in today's order — each user's tiles in
/// a row, the users in their order — grouped into launches of four pairs for
/// [`super::qwen4_scores_users::index_scores1x4`]. Every group holds four pairs but the last,
/// which holds the one to three leftovers that [`index_scores1`] runs one a launch. Pure host
/// code: `groups_launch_every_pair_once` checks each pair appears once.
fn score_groups(tile_counts: &[usize]) -> Vec<Vec<(usize, usize)>> {
    let mut pairs = Vec::new();
    for (u, &tiles) in tile_counts.iter().enumerate() {
        for tile in 0..tiles {
            pairs.push((u, tile));
        }
    }
    pairs.chunks(4).map(|chunk| chunk.to_vec()).collect()
}

/// The batched decode step's score storage: every user's page offsets and score tiles in a fixed
/// region of `tiles` tiles, so one layer uploads every user's offsets, launches every user's score
/// tiles and downloads every user's scores in one transfer each instead of one per user.
pub struct UserScores {
    offsets: HbmBuffer,
    scores1: HbmBuffer,
    tiles: usize,
    host: tokio::sync::Mutex<UserScoresHost>,
}

struct UserScoresHost {
    bytes: HugeBuf,
    /// The decode tables on their way to the chip, [`TABLE`] bytes a user.
    tables: HugeBuf,
}

/// The bytes between two users' decode tables, on the chip and in [`UserScoresHost`].
pub const TABLE: usize = 4096;

/// Whether the users' scores and decode tables lie side by side and move in one piece
/// (`QWEN4_PICK_PIECES=0`: a piece a user). A small transfer costs ~27 us and ~3 us more a piece,
/// whatever its size. Read once.
pub fn one_piece() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PICK_PIECES").as_deref() != Ok("0"))
}

/// `ranges` in order, neighbours joined.
fn joined(mut ranges: Vec<std::ops::Range<usize>>) -> Vec<std::ops::Range<usize>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut out: Vec<std::ops::Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match out.last_mut() {
            Some(last) if last.end == range.start => last.end = range.end,
            _ => out.push(range),
        }
    }
    out
}

impl UserScores {
    /// Allocates every user's score regions for the tiles a row before `max_positions` can need.
    pub async fn new(device: &mut Device, max_positions: usize) -> io::Result<Self> {
        let tiles = max_positions
            .div_ceil(super::qwen4_kvpool::QSA_BLOCK)
            .div_ceil(TILE_BLOCKS);
        if tiles == 0 {
            return Err(invalid("QSA scratch needs at least one score tile"));
        }
        let offsets_bytes = USERS * tiles * PageOffsets::size();
        let scores1_bytes = USERS * tiles * Scores1::size();
        Ok(Self {
            offsets: HbmBuffer::alloc(device, offsets_bytes).map_err(io::Error::other)?,
            scores1: HbmBuffer::alloc(device, scores1_bytes).map_err(io::Error::other)?,
            tiles,
            host: tokio::sync::Mutex::new(UserScoresHost {
                bytes: HugeBuf::new(scores1_bytes),
                tables: HugeBuf::new(USERS * TABLE),
            }),
        })
    }

    /// Where user `u`'s scores of `tile` start, on the chip and in the host's copy: the users of a
    /// tile side by side, so a download is one piece a tile and not one a user
    /// (`QWEN4_PICK_PIECES=0`: a user's tiles side by side).
    fn scores_at(&self, u: usize, tile: usize) -> usize {
        let place = if one_piece() { tile * USERS + u } else { u * self.tiles + tile };
        place * Scores1::size()
    }

    /// Uploads users' decode tables, `(row u, bytes)`, to the front of their [`TABLE`] bytes of
    /// `target`, neighbours in one piece.
    pub async fn upload_tables(
        &self,
        device: &mut Device,
        target: &HbmBuffer,
        tables: &[(usize, Vec<u8>)],
    ) -> io::Result<()> {
        let mut host = self.host.lock().await;
        let mut ranges = Vec::with_capacity(tables.len());
        for (u, bytes) in tables {
            host.tables[u * TABLE..u * TABLE + bytes.len()].copy_from_slice(bytes);
            ranges.push(u * TABLE..(u + 1) * TABLE);
        }
        let ranges = joined(ranges);
        let mut views = Vec::with_capacity(ranges.len());
        for range in &ranges {
            views.push(sparse_site("user tables target view", target.alias(range.clone()))?);
        }
        let mut pairs = Vec::with_capacity(ranges.len());
        for (view, range) in views.iter_mut().zip(ranges) {
            pairs.push((&host.tables[range], sparse_site("user tables target slice", view.slice_mut(0, ..))?));
        }
        sparse_site("user tables upload", device.pdma.to_hbm(pairs).await)
    }

    /// Uploads every user's page byte offsets in one transfer: users are (row u, slot index,
    /// complete), and each user's offsets are the ones [`ScoreScratch::write_offsets`] builds for
    /// its row, minus the padding the grouped launches never read.
    pub async fn upload_offsets(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        users: &[(usize, usize, usize)],
    ) -> io::Result<()> {
        let region = self.tiles * PageOffsets::size();
        let mut parts = Vec::with_capacity(users.len());
        for &(u, slot, complete) in users {
            let (offsets, _) = score_offsets(pool, slot, complete, self.tiles)?;
            let bytes = offsets
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let at = u * region;
            let place = sparse_site(
                "user score tile offsets buffer view",
                self.offsets.alias(at..at + bytes.len()),
            )?;
            parts.push((bytes, place));
        }
        let mut pairs = Vec::with_capacity(parts.len());
        for (bytes, buffer) in parts.iter_mut() {
            pairs.push((
                bytes.as_slice(),
                sparse_site("user score tile offsets target slice", buffer.slice_mut(0, ..))?,
            ));
        }
        sparse_site(
            "user score tile offsets upload",
            device.pdma.to_hbm(pairs).await,
        )?;
        Ok(())
    }

    /// Queues every score tile of user `u`'s region on `work`, after its offsets are uploaded;
    /// no waiting. `layer` is the block-key layer, as in [`ScoreScratch::score1`].
    pub fn submit(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        layer: usize,
        u: usize,
        query: &HbmBuffer,
        complete: usize,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let tiles = complete.div_ceil(TILE_BLOCKS);
        if tiles > self.tiles {
            return Err(invalid("sparse QSA block count out of range"));
        }
        let query: Queries<R1> = alias(
            query,
            0..Queries::<R1>::size(),
            "index_scores1 one-row query view",
        )?;
        for tile in 0..tiles {
            let offsets: PageOffsets = alias(
                &self.offsets,
                (u * self.tiles + tile) * PageOffsets::size()
                    ..(u * self.tiles + tile + 1) * PageOffsets::size(),
                &format!("index_scores1 tile {tile} offsets view"),
            )?;
            let mut scores: Scores1 = alias(
                &self.scores1,
                self.scores_at(u, tile)..self.scores_at(u, tile) + Scores1::size(),
                &format!("index_scores1 tile {tile} output view"),
            )?;
            work.push(super::qwen4_arena::pending(
                launch(
                    index_scores1,
                    (&mut *device, &query, pool.block_key_pool(layer)?, &offsets),
                )
                .output(&mut scores)
                .submit(),
            ));
        }
        Ok(())
    }

    /// One (user, tile) pair's operands: the user's one-row query, the tile's page offsets and
    /// the tile's score output, as [`UserScores::submit`] makes them for one tile. `index` is the
    /// pair's position in the sparse-user list and `tile` its tile within that user; the regions
    /// are indexed by the pair's global user `users[index].0`.
    fn pair_operands(
        &self,
        users: &[(usize, &HbmBuffer, usize)],
        (index, tile): (usize, usize),
    ) -> io::Result<(Queries<R1>, PageOffsets, Scores1)> {
        let (u, query, _) = users[index];
        let query: Queries<R1> = alias(
            query,
            0..Queries::<R1>::size(),
            "index_scores1x4 one-row query view",
        )?;
        let offsets: PageOffsets = alias(
            &self.offsets,
            (u * self.tiles + tile) * PageOffsets::size()
                ..(u * self.tiles + tile + 1) * PageOffsets::size(),
            &format!("index_scores1x4 user {u} tile {tile} offsets view"),
        )?;
        let scores: Scores1 = alias(
            &self.scores1,
            self.scores_at(u, tile)..self.scores_at(u, tile) + Scores1::size(),
            &format!("index_scores1x4 user {u} tile {tile} output view"),
        )?;
        Ok((query, offsets, scores))
    }

    /// Queues every sparse user's score tiles of one layer: the (user, tile) pairs in
    /// [`UserScores::submit`]'s order, groups of four in one
    /// [`super::qwen4_scores_users::index_scores1x4`] launch and the one to three leftovers in
    /// [`index_scores1`] launches, so every pair is launched exactly once. `QWEN4_SCORES_USERS=0`
    /// keeps [`UserScores::submit`]'s one-user launches. `users` are (global row, query, complete).
    pub fn submit_users(
        &self,
        device: &mut Device,
        pool: &super::qwen4_kvcommit::KvPool,
        layer: usize,
        users: &[(usize, &HbmBuffer, usize)],
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        if !super::qwen4_scores_users::scores_users() {
            for &(u, query, complete) in users {
                self.submit(device, pool, layer, u, query, complete, work)?;
            }
            return Ok(());
        }
        let tile_counts: Vec<usize> = users
            .iter()
            .map(|&(_, _, complete)| complete.div_ceil(TILE_BLOCKS))
            .collect();
        if tile_counts.iter().any(|&tiles| tiles > self.tiles) {
            return Err(invalid("sparse QSA block count out of range"));
        }
        for group in score_groups(&tile_counts) {
            if group.len() == 4 {
                let (query0, offsets0, mut scores0) = self.pair_operands(users, group[0])?;
                let (query1, offsets1, mut scores1) = self.pair_operands(users, group[1])?;
                let (query2, offsets2, mut scores2) = self.pair_operands(users, group[2])?;
                let (query3, offsets3, mut scores3) = self.pair_operands(users, group[3])?;
                work.push(super::qwen4_arena::pending(
                    launch(
                        super::qwen4_scores_users::index_scores1x4,
                        (
                            &mut *device,
                            pool.block_key_pool(layer)?,
                            &query0,
                            &offsets0,
                            &query1,
                            &offsets1,
                            &query2,
                            &offsets2,
                            &query3,
                            &offsets3,
                            &mut scores0,
                            &mut scores1,
                            &mut scores2,
                            &mut scores3,
                        ),
                    )
                    .submit(),
                ));
            } else {
                for &pair in &group {
                    let (query, offsets, mut scores) = self.pair_operands(users, pair)?;
                    work.push(super::qwen4_arena::pending(
                        launch(
                            index_scores1,
                            (&mut *device, &query, pool.block_key_pool(layer)?, &offsets),
                        )
                        .output(&mut scores)
                        .submit(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Downloads every user's used score bytes in one transfer, then selects each user's top
    /// [`PICKED`](super::qwen4_kvpool::PICKED) blocks in parallel, decoding the scores as
    /// [`ScoreScratch::select1`] does for one row: users are (row u, complete) and the result holds
    /// one selection per user, in their order. The caller has waited for the score launches.
    pub async fn select(
        &self,
        device: &mut Device,
        users: &[(usize, usize)],
    ) -> io::Result<Vec<[usize; super::qwen4_kvpool::PICKED]>> {
        let start = std::time::Instant::now();
        let mut picked: Vec<[usize; super::qwen4_kvpool::PICKED]> =
            vec![[0; super::qwen4_kvpool::PICKED]; users.len()];
        let mut host = self.host.lock().await;
        let mut ranges = Vec::with_capacity(users.len());
        for &(u, complete) in users {
            if complete <= super::qwen4_kvpool::PICKED || complete > self.tiles * TILE_BLOCKS {
                return Err(invalid("sparse QSA block count out of range"));
            }
            for tile in 0..complete.div_ceil(TILE_BLOCKS) {
                let at = self.scores_at(u, tile);
                ranges.push(at..at + Scores1::size());
            }
        }
        let ranges = joined(ranges);
        let mut views = Vec::with_capacity(ranges.len());
        for range in &ranges {
            views.push(sparse_site("user scores read-back view", self.scores1.alias(range.clone()))?);
        }
        let bytes = &mut host.bytes[..];
        let mut pairs = Vec::with_capacity(users.len());
        for (view, range) in views.iter().zip(&ranges) {
            let source = sparse_site("user scores read-back slice", view.slice(0, ..))?;
            assert!(range.end <= bytes.len());
            // SAFETY: the users' rows are distinct, so the joined ranges are disjoint, and in
            // bounds of this buffer by the assertion.
            let target =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().add(range.start), range.len()) };
            pairs.push((source, target));
        }
        sparse_site(
            "user scores download",
            device.pdma.to_host(pairs).await,
        )?;
        super::qwen4_profile::record("sparse.download", start);
        let start = std::time::Instant::now();
        let bytes = &host.bytes[..];
        let pick = |&(u, complete): &(usize, usize)| {
            let tiles = (0..complete.div_ceil(TILE_BLOCKS)).map(|tile| {
                let at = self.scores_at(u, tile);
                &bytes[at..at + Scores1::size()]
            });
            pick_user(tiles, complete)
        };
        if users.iter().map(|&(_, complete)| complete).sum::<usize>() <= pick_inline() {
            for (row, user) in picked.iter_mut().zip(users) {
                *row = pick(user);
            }
        } else {
            let pick = &pick;
            super::qwen4_union_attn::host_pool().scope(|scope| {
                for (rows, users) in picked.chunks_mut(4).zip(users.chunks(4)) {
                    scope.spawn(move |_| {
                        for (row, user) in rows.iter_mut().zip(users) {
                            *row = pick(user);
                        }
                    });
                }
            });
        }
        super::qwen4_profile::record("sparse.picks", start);
        Ok(picked)
    }
}

/// Checks selected blocks and device scores against the FP32 host reference at attention layer 3.
pub fn qsa_check(context: &str, query: &[f32], block_keys: &[bf16], selected: &Selected) {
    assert_eq!(query.len(), Heads::SIZE * Dim::SIZE);
    let complete = block_keys.len() / Dim::SIZE;
    assert_eq!(block_keys.len(), complete * Dim::SIZE);
    let device = selected.scores.as_deref().expect("QSA check scores");
    assert_eq!(device.len(), complete);
    let mut reference = Vec::with_capacity(complete);
    for key in block_keys.chunks_exact(Dim::SIZE) {
        let mut sum = 0.0;
        for head in 0..Heads::SIZE {
            let mut dot = 0.0;
            for d in 0..Dim::SIZE {
                let q = bf16::from_f32(query[head * Dim::SIZE + d]).to_f32();
                dot += q * key[d].to_f32();
            }
            sum += dot.max(0.0);
        }
        reference.push(sum / BLOCK_SCALE);
    }
    let expected = super::qwen4_kvpool::top_picked(&reference);
    let overlap = expected
        .iter()
        .filter(|block| selected.picked.binary_search(block).is_ok())
        .count();
    let worst = reference
        .iter()
        .zip(device)
        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
    eprintln!(
        "qwen4 qsa check {context}: overlap {overlap}/{} max score error {worst:.6e}",
        super::qwen4_kvpool::PICKED
    );
}

/// [`index_scores128x4_i16`] against [`index_scores128x4`] on the same random operands (innergate):
/// both score four tiles of 128 rows, the 16-bit result is within 1/512 of the FP32 one, and the
/// microseconds a launch of each takes over `n` submitted together.
pub async fn scores16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::io;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    // Random BF16 block keys and FP32 queries, as the indexer's checks build them.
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
    let pages = SCORE_TILE_GROUP * TILE_PAGES;
    let page_bytes = PageBlocks::SIZE * Dim::SIZE * 2;
    let block_keys: Vec<u8> = random(pages * PageBlocks::SIZE * Dim::SIZE)
        .iter()
        .flat_map(|k| k.to_bits().to_le_bytes())
        .collect();
    let q: Vec<f32> = random(128 * Heads::SIZE * Dim::SIZE)
        .into_iter()
        .map(|x| x.to_f32())
        .collect();
    // Four tiles of 256 page byte offsets into the pool.
    let mut offsets = Vec::with_capacity(SCORE_TILE_GROUP * TILE_PAGES);
    for _ in 0..(SCORE_TILE_GROUP * TILE_PAGES) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        offsets.push(((seed >> 40) as usize % pages) as i32 * page_bytes as i32);
    }
    let pool = HbmBuffer::alloc(device, pages * page_bytes).map_err(io::Error::other)?;
    let mut pool_view = pool.alias(..).map_err(io::Error::other)?;
    let pool_target = pool_view.slice_mut(0, ..).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm(vec![(block_keys.as_slice(), pool_target)])
        .await
        .map_err(io::Error::other)?;
    let queries: Queries<R128> = upload(device, q).await?;
    let zeros: Zeros = upload(device, vec![0.0; Blocks::SIZE]).await?;
    let off0: PageOffsets = upload(device, offsets[..TILE_PAGES].to_vec()).await?;
    let off1: PageOffsets = upload(device, offsets[TILE_PAGES..2 * TILE_PAGES].to_vec()).await?;
    let off2: PageOffsets = upload(device, offsets[2 * TILE_PAGES..3 * TILE_PAGES].to_vec()).await?;
    let off3: PageOffsets = upload(device, offsets[3 * TILE_PAGES..].to_vec()).await?;

    /// One warm-up launch (kept for the comparison), then `n` submitted together for the time.
    macro_rules! run {
        ($kernel:expr) => {{
            let warm = launch(
                $kernel,
                (
                    &mut *device,
                    &queries,
                    &pool,
                    &off0,
                    &off1,
                    &off2,
                    &off3,
                    &zeros,
                ),
            )
            .await
            .map_err(other)?;
            let t = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending(
                    launch(
                        $kernel,
                        (
                            &mut *device,
                            &queries,
                            &pool,
                            &off0,
                            &off1,
                            &off2,
                            &off3,
                            &zeros,
                        ),
                    )
                    .submit(),
                ));
            }
            for w in work {
                w.await?;
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
            (warm, us)
        }};
    }
    let (old, old_us) = run!(index_scores128x4);
    let (new, new_us) = run!(index_scores128x4_i16);
    let (lap, lap_us) = run!(super::qwen4_scores_lap::index_scores128x4_lap);
    let old_scores = old
        .to_host::<m![ScoreTiles, R128, Blocks]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let new_scores = new
        .to_host::<m![ScoreTiles, R128, Blocks]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let lap_scores = lap
        .to_host::<m![ScoreTiles, R128, Blocks]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    let mut differ = 0usize;
    let mut highest = 0f64;
    for (score, whole) in old_scores.iter().zip(&new_scores) {
        highest = highest.max(*score as f64);
        if ((*whole as f32 / 512.0) - *score).abs() > 1.01 / 512.0 {
            differ += 1;
        }
    }
    let mut lap_differ = 0usize;
    let mut unequal = 0usize;
    for ((score, whole), lap_whole) in old_scores.iter().zip(&new_scores).zip(&lap_scores) {
        if ((*lap_whole as f32 / 512.0) - *score).abs() > 1.01 / 512.0 {
            lap_differ += 1;
        }
        if whole != lap_whole {
            unequal += 1;
        }
    }
    let mut report = Vec::new();
    report.push((
        format!("scores16 further than 1/512 from FP32 differ of {}", old_scores.len()),
        differ as f64,
    ));
    report.push((
        format!("lap further than 1/512 from FP32 differ of {}", old_scores.len()),
        lap_differ as f64,
    ));
    report.push((
        format!("lap and i16 not equal of {}", old_scores.len()),
        unequal as f64,
    ));
    report.push(("scores16 highest score".to_string(), highest));
    report.push(("index_scores128x4 old us".to_string(), old_us));
    report.push(("index_scores128x4_i16 new us".to_string(), new_us));
    report.push(("index_scores128x4_lap new us".to_string(), lap_us));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::score_groups;

    /// Every (user, tile) pair of `tile_counts` appears in exactly one group, in order, and no
    /// group holds more than four pairs.
    fn check(tile_counts: &[usize]) {
        let groups = score_groups(tile_counts);
        let expected: Vec<(usize, usize)> = tile_counts
            .iter()
            .enumerate()
            .flat_map(|(u, &tiles)| (0..tiles).map(move |tile| (u, tile)))
            .collect();
        let got: Vec<(usize, usize)> = groups.iter().flatten().copied().collect();
        assert_eq!(got, expected, "tile_counts {tile_counts:?}");
        for group in &groups {
            assert!(
                (1..=4).contains(&group.len()),
                "tile_counts {tile_counts:?}: group {:?}",
                group
            );
        }
    }

    #[test]
    fn neighbours_join() {
        assert_eq!(super::joined(vec![8..12, 0..4, 4..8, 16..20]), [0..12, 16..20]);
        assert!(super::joined(vec![]).is_empty());
    }

    /// [`super::pick_user`] over padded tiles picks [`super::super::qwen4_kvpool::top_picked`]'s blocks of distinct
    /// scores, and with equal ones as many of the same scores, in block order.
    #[test]
    fn picks_users_as_top_picked() {
        const PICKED: usize = super::super::qwen4_kvpool::PICKED;
        let mut state = 1u64;
        for complete in [PICKED + 1, 750, super::TILE_BLOCKS, super::TILE_BLOCKS + 7, 3000] {
            for levels in [1 << 24, 40, 1] {
                let scores: Vec<f32> = (0..complete)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        ((state >> 32) % levels) as f32 / 64.0
                    })
                    .collect();
                let tiles = complete.div_ceil(super::TILE_BLOCKS);
                // Past the row's blocks the tile holds scores that must never be picked.
                let mut bytes = Vec::new();
                for block in 0..tiles * super::TILE_BLOCKS {
                    bytes.extend(scores.get(block).copied().unwrap_or(f32::MAX).to_le_bytes());
                    bytes.extend([0xff; 28]);
                }
                let new = super::pick_user(bytes.chunks(super::TILE_BLOCKS * 32), complete);
                let old = super::super::qwen4_kvpool::top_picked(&scores);
                assert!(new.is_sorted_by(|a, b| a < b) && new[PICKED - 1] < complete);
                let sorted = |picked: [usize; PICKED]| {
                    let mut taken = picked.map(|block| scores[block].to_bits());
                    taken.sort_unstable();
                    taken
                };
                assert_eq!(sorted(new), sorted(old));
                let mut distinct: Vec<u32> = scores.iter().map(|score| score.to_bits()).collect();
                distinct.sort_unstable();
                distinct.dedup();
                if distinct.len() == complete {
                    assert_eq!(new, old);
                }
            }
        }
    }

    #[test]
    fn groups_launch_every_pair_once() {
        for total in 0..=9 {
            check(&[total]);
        }
        check(&[]);
        check(&[0, 0]);
        check(&[1, 1, 1, 1]);
        check(&[2, 3, 1]);
        check(&[4, 4, 4, 4]);
        check(&[5, 0, 2, 7, 1]);
        check(&[9, 9, 9]);
        check(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        check(&[0, 5, 0]);
    }
}
