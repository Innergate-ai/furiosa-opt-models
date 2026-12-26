//! The four score tiles of [`super::qwen4_index_score::index_scores128x4_i16`] pipelined and kept
//! in DM (innergate, 2026-12-26): the same arithmetic, the statements in another order and the two
//! FP32 dot results of each tile reduced where they lie instead of going through HBM.
//!
//! The old kernel per tile: gather the keys to DM, store them to HBM, reload them as the
//! contraction's weight, contract two 256-row blocks, store both FP32 results to HBM, reload them
//! by rows, relu each of the four heads, sum, divide, convert to I16 and store. Of its 150,330
//! counted cycles, 30,000 were the loads of the dots and 10,392 their stores, and cluster 1
//! waited half of the time because the transfers of one tile ran after the passes of the previous.
//!
//! This kernel keeps the dots in DM. The 256 rows of a block are 64 query rows of four heads in
//! that order (`BlockRows = row * 4 + head`), and [`IResult`] keeps `BlockRows % 8` in a slice's
//! elements, so all four heads of a query row are in one slice: a pass clips at zero on `kept`
//! itself, a second sums the four heads with `vector_intra_slice_reduce` over the four heads (a
//! regrouping reshape names them `HeadRows`, beside the row's parity `LapParity`), divides by
//! `BLOCK_SCALE / 512` and commits I16, and the result stores straight into [`ScoresMany16`]. No
//! slice changes, no HBM round trip of the dots.
//!
//! The next tile's gather and weight load are written before the current tile's passes where
//! nothing they need is missing, so the transfer queue runs beside the pass queue. The four tiles
//! are written out, as the old kernel writes them.
//!
//! Every value is computed by the same operations as before, except where this file says so: the
//! clip is the same, the head sum is one intra-slice Add over the four heads instead of three
//! sequential adds (a last-ulp association order), the division, the conversion and the cast are
//! the last pass of `reduce_rows_into16`'s.

use super::qwen4_index_score::{
    land_queries, query_block, query_offsets, query_register, query_runs, Blocks, BlockRows, Chip,
    Cl, Dim, Gathered, GatherSlices, HalfRows, ICluster, IKept, IResult, IWeight, IR, PageBlocks,
    PageOffsets, PagePayload, Queries, R128, ScoreTiles, ScoresMany16, TilePages, Zeros,
    BLOCK_SCALE,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![LapSel = 2, LapRows = 64, HeadRows = 4, LapParity = 2];

/// The gathered keys of one tile with each page's elements reordered to `[Dim / 8, PageBlocks,
/// Dim % 8]`, the DM tensor the reorder pass commits.
type GatherRuns = DmTensor<bf16, Chip, Cl, GatherSlices, m![Dim / 8, PageBlocks, Dim % 8]>;

/// `QWEN4_SCORES_LAP=0`: the four tiles of [`super::qwen4_index_score::index_scores128x4_i16`].
/// Read once.
pub fn scores_lap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SCORES_LAP").map_or(true, |v| v != "0"))
}

/// The gathered keys of one tile with each page's elements reordered to `[Dim / 8, PageBlocks,
/// Dim % 8]`, as [`super::qwen4_index_score::query_runs`] does for the queries: a slice of
/// [`IWeight`] then loads from HBM runs of 64 bytes (a page's four blocks of its eight dimensions)
/// instead of pieces of 16. The store labels the page axis `Blocks / 4` and the page's blocks
/// `Blocks % 4`, factors of `Blocks` as `QueryRuns` labels its rows, so the weight load's
/// destination names every source axis; nothing reshapes it to flat `[Blocks, Dim]` rows, whose
/// wire order this is not.
type KeyRuns = HbmTensor<bf16, Chip, m![Blocks / 4, Dim / 8, Blocks % 4, Dim % 8]>;

/// [`super::qwen4_index_score::gather`]'s gather, with the reorder pass in DM before the store.
fn gather_lap(device: &mut Device, pool: &HbmBuffer, offsets: &PageOffsets) -> KeyRuns {
    let gathered: Gathered = HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma);
    let runs: GatherRuns = device
        .main
        .begin(gathered.view())
        .fetch::<m![Dim / 8, PageBlocks], m![Dim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Dim / 8, PageBlocks], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 8, PageBlocks, Dim % 8 / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Dim / 8, PageBlocks], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let runs: HbmTensor<bf16, Chip, m![TilePages, Dim / 8, PageBlocks, Dim % 8]> =
        runs.to_hbm(&mut device.tdma);
    // SAFETY: the stored tensor is page major, page `p` at element `p * 512` and within it
    // `g * 32 + pb * 8 + e1`; both mappings are the same product of those strides (256, 16, 4, 8),
    // so the relabel `p -> Blocks / 4`, `pb -> Blocks % 4` keeps the wire order and moves no
    // data, and the weight load's destination names `Blocks` and `Dim`.
    let runs: KeyRuns = unsafe {
        runs.reshape::<Chip, m![Blocks / 4, Dim / 8, Blocks % 4, Dim % 8]>()
    };
    runs
}

/// `IResult` clipped at zero: the same slices and the same layout, the output of [`clip_block`].
type IClip = DmTensor<f32, Chip, ICluster, IKept, m![BlockRows % 8, Blocks % ({ IR }) / 8, Blocks % 8]>;

/// One query block's I16 scores after the four heads of each query row are summed: `IKept`'s
/// slices keep their place, `HeadRows` collapses to the sum, the parity `LapParity` stays outermost
/// so each slice's block runs are contiguous for the store.
type ILap = DmTensor<i16, Chip, ICluster, IKept, m![LapParity, Blocks % ({ IR }) / 8, Blocks % 8]>;

/// (a) Clipped at zero, in the layout `kept` already has, the order as `positive_row`'s clip.
fn clip_block(device: &mut Device, kept: &IResult) -> IClip {
    device
        .main
        .begin(kept.view())
        .fetch::<m![BlockRows % 8, Blocks % ({ IR }) / 8], m![Blocks % 8]>()
        .collect::<m![BlockRows % 8, Blocks % ({ IR }) / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

/// (b) The four heads summed, divided by `BLOCK_SCALE / 512`, converted and cast to I16 as the
/// last pass of `reduce_rows_into16`. The divide is the engine's FpDiv stage, which follows the
/// intra-slice reduce, as in `qwen4_ple`. The fetch orders the time `LapParity`, the block
/// group and the heads, so the narrow split's factor of two (`Blocks % 8 / 4`) lands innermost:
/// the reduce's `HeadRows` keeps two non-reduced time entries inside it, within the engine's
/// eight accumulator slots, and the reduce collapses the whole `HeadRows` axis, the engine
/// reduces an axis whole. The parity stays outermost, so each slice's block runs are contiguous
/// for the store.
fn sum_block(
    device: &mut Device,
    clipped: DmTensorView<'_, f32, Chip, ICluster, IKept, m![1, LapParity, HeadRows, Blocks % ({ IR })]>,
) -> ILap {
    device
        .main
        .begin(clipped)
        .fetch::<m![LapParity, Blocks % ({ IR }) / 8, HeadRows], m![Blocks % 8]>()
        .collect::<m![LapParity, Blocks % ({ IR }) / 8, HeadRows], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![LapParity, Blocks % ({ IR }) / 8, HeadRows, Blocks % 8 / 4],
            m![Blocks % 4],
        >()
        .vector_intra_slice_reduce::<
            HeadRows,
            m![LapParity, Blocks % ({ IR }) / 8, Blocks % 8 / 4],
            m![Blocks % 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_fp_div(BLOCK_SCALE / 512.0)
        .vector_widen_concat::<m![LapParity, Blocks % ({ IR }) / 8], m![Blocks % 8]>()
        .vector_fp_to_fxp(31)
        .vector_final()
        .cast::<i16, m![Blocks % 8 # 16]>()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

/// One query block's result: clipped at zero, the four heads summed and divided, converted to
/// I16 and stored into `scores` tile `tile`, half `half`.
fn lap_query_block(
    device: &mut Device,
    dots: &IResult,
    half: usize,
    tile: usize,
    scores: &mut ScoresMany16,
) {
    let clipped = clip_block(device, dots);
    // SAFETY: `BlockRows % 8` is `LapParity * 4 + HeadRows`: the four heads of one query row are
    // the contiguous elements `4p .. 4p + 4` of the slice's row group (head `h` of the row whose
    // `BlockRows / 4` is odd sits at `4 + h`), so the regroup keeps the wire order and moves no
    // data; the slice and the cluster of every value are the same.
    let split = unsafe {
        clipped
            .view()
            .reshape::<Chip, ICluster, IKept, m![1, LapParity, HeadRows, Blocks % ({ IR })]>()
    };
    let reduced = sum_block(device, split);
    lap_block(device, &reduced, half, tile, scores);
}

/// (c) Stores one query block's reduced I16 scores into `scores`: half 0 writes the tile's rows
/// 0..64 (query block 0), half 1 its rows 64..128 (query block 1).
fn lap_block(
    device: &mut Device,
    reduced: &ILap,
    half: usize,
    tile: usize,
    scores: &mut ScoresMany16,
) {
    // SAFETY: the source value at (cluster c, slice (i0, i2), element (p, bg, bi)) is labeled
    // BlockRows = 128c + 8i2 (its cluster and slice terms), LapParity = p and Blocks = 64i0 + 8bg
    // + bi. The target's BlockRows / HalfRows, BlockRows % HalfRows / 8 and LapParity terms are
    // the source's cluster, slice and parity terms, so the DMA's label match is one-to-one and
    // sends the value to the HBM row 32c + 2i2 + p = BlockRows / 4, the query row, and to Blocks.
    // LapSel picks the tile's half: rows 0..64 from query block 0 and 64..128 from query block 1.
    // The first reshape splits the 128 rows into the two halves in order and the second regroups
    // LapRows = 32c + 2i2 + p into the three terms; both keep the wire order, so the slice and
    // element of every value are the same on both sides. The source's element order
    // (p, bg, bi) keeps each parity's 64 blocks contiguous in DM and in HBM.
    let halves: HbmTensorViewMut<'_, i16, Chip, m![ScoreTiles, LapSel, LapRows, Blocks]> =
        unsafe { scores.view_mut().reshape::<Chip, m![ScoreTiles, LapSel, LapRows, Blocks]>() };
    let tiled = halves.tile::<m![ScoreTiles], 1, m![
        ScoreTiles = 1 #{!} 4,
        LapSel,
        LapRows,
        Blocks
    ]>(tile);
    let half_view = tiled.tile::<m![LapSel], 1, m![
        ScoreTiles = 1 #{!} 4,
        LapSel = 1 #{!} 2,
        LapRows,
        Blocks
    ]>(half);
    let target: HbmTensorViewMut<
        '_,
        i16,
        Chip,
        m![
            ScoreTiles = 1 #{!} 4,
            LapSel = 1 #{!} 2,
            BlockRows / HalfRows,
            BlockRows % HalfRows / 8,
            LapParity,
            Blocks
        ],
    > = unsafe { half_view.reshape::<Chip, m![
        ScoreTiles = 1 #{!} 4,
        LapSel = 1 #{!} 2,
        BlockRows / HalfRows,
        BlockRows % HalfRows / 8,
        LapParity,
        Blocks
    ]>() };
    reduced.view().to_hbm_view(&mut device.tdma, target);
}

/// [`super::qwen4_index_score::index_scores128x4_i16`], the dots reduced in DM and the transfers
/// of one tile run under the passes of the previous.
#[device(chip = 1)]
pub fn index_scores128x4_lap(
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

    // Tile 0: the gather and the weight load, then both contractions.
    let keys0 = gather_lap(device, pool, offsets0);
    let slab0: IWeight = keys0.to_dm(&mut device.tdma);
    query_block(device, &slab0, &bias_offsets, &register, &mut kept);
    query_block(device, &slab0, &bias_offsets, &next, &mut held);

    // Tile 1's transfers, written before tile 0's passes: nothing they need is missing.
    let keys1 = gather_lap(device, pool, offsets1);
    let slab1: IWeight = keys1.to_dm(&mut device.tdma);

    // Tile 0's passes, then tile 1's contractions (kept and held are free once the passes read).
    lap_query_block(device, &kept, 0, 0, &mut scores);
    lap_query_block(device, &held, 1, 0, &mut scores);
    query_block(device, &slab1, &bias_offsets, &register, &mut kept);
    query_block(device, &slab1, &bias_offsets, &next, &mut held);

    let keys2 = gather_lap(device, pool, offsets2);
    let slab2: IWeight = keys2.to_dm(&mut device.tdma);
    lap_query_block(device, &kept, 0, 1, &mut scores);
    lap_query_block(device, &held, 1, 1, &mut scores);
    query_block(device, &slab2, &bias_offsets, &register, &mut kept);
    query_block(device, &slab2, &bias_offsets, &next, &mut held);

    let keys3 = gather_lap(device, pool, offsets3);
    let slab3: IWeight = keys3.to_dm(&mut device.tdma);
    lap_query_block(device, &kept, 0, 2, &mut scores);
    lap_query_block(device, &held, 1, 2, &mut scores);
    query_block(device, &slab3, &bias_offsets, &register, &mut kept);
    query_block(device, &slab3, &bias_offsets, &next, &mut held);

    lap_query_block(device, &kept, 0, 3, &mut scores);
    lap_query_block(device, &held, 1, 3, &mut scores);

    scores
}