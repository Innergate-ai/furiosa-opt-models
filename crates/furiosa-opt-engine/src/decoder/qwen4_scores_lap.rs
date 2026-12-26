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
//! `BLOCK_SCALE / 512` and commits I16 into a tile of [`ILapDM`], the way `query_block` commits
//! into `kept.view_mut()`: nothing is copied and no store runs per tile.
//!
//! A slice of [`IKept`] then holds 64 blocks of each of the 16 rows (4 tiles x 2 halves x 2
//! parities), so storing per tile moved 128-byte pieces: 85,712 of the previous 129,023 counted
//! cycles were those eight stores. [`lap_turn`] swaps the slices' `Blocks / 64` with the 16 rows
//! in one `InterTranspose` pass -- no arithmetic, the i16 values pass through unchanged -- so
//! every slice ends with all 1,024 blocks of one row, 2 KB in one piece, and [`lap_store`] writes
//! [`ScoresMany16`] once.
//!
//! The next tile's gather and weight load are written before the current tile's passes where
//! nothing they need is missing, so the transfer queue runs beside the pass queue. The four tiles
//! are written out, as the old kernel writes them.
//!
//! Every value is computed by the same operations as before, except where this file says so: the
//! clip is the same, the head sum is one intra-slice Add over the four heads instead of three
//! sequential adds (a last-ulp association order), the division, the conversion and the cast are
//! the last pass of `reduce_rows_into16`'s. The turn and the store move values only: no arithmetic
//! touches them again.

use super::qwen4_index_score::{
    land_queries, query_block, query_offsets, query_register, query_runs, Blocks, BlockRows, Chip,
    Cl, Dim, Gathered, GatherSlices, HalfRows, ICluster, IKept, IN, IP, IResult, IWeight, IR,
    PageBlocks, PageOffsets, PagePayload, Queries, R128, ScoreTiles, ScoresMany16, TilePages,
    Zeros, BLOCK_SCALE,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![LapSel = 2, HeadRows = 4, LapParity = 2];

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

/// The eight `sum_block` results of the four tiles and two halves, committed in place: `IKept`'s
/// slices keep their place and the elements are `[ScoreTiles, LapSel, LapParity, Blocks % 64]` --
/// the wire order of `sum_block`'s stream -- so a slice holds the 2 KB of all 16 rows x 64 blocks
/// it produces across the kernel.
type ILapDM = DmTensor<i16, Chip, ICluster, IKept, m![ScoreTiles, LapSel, LapParity, Blocks % ({ IR })]>;

/// One row's whole 1,024 blocks after [`lap_turn`]: a slice holds every block of the tile
/// `ScoreTiles`, half `LapSel`, parity `LapParity` and row group `BlockRows % 128 / 8` it is named
/// after, contiguous for the one store of [`lap_store`].
type ILapOut = DmTensor<i16, Chip, ICluster, m![ScoreTiles, LapSel, LapParity, BlockRows % HalfRows / 8], m![Blocks]>;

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
/// reduces an axis whole. The parity stays outermost, so each slice's block runs are contiguous.
/// The result commits into `target`, the tile of [`ILapDM`] this block's tile and half name, as
/// `query_block` commits into `kept.view_mut()`: nothing is copied, no store runs per tile.
fn sum_block(
    device: &mut Device,
    clipped: DmTensorView<'_, f32, Chip, ICluster, IKept, m![1, LapParity, HeadRows, Blocks % ({ IR })]>,
    target: DmTensorViewMut<'_, i16, Chip, ICluster, IKept, m![ScoreTiles = 1 #{!} 4, LapSel = 1 #{!} 2, LapParity, Blocks % ({ IR })]>,
) {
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
        .commit_view(target);
}

/// One query block's result: clipped at zero, the four heads summed and divided, converted to
/// I16 and committed into tile `tile`, half `half` of [`ILapDM`]; the store runs once, in
/// [`lap_store`], after [`lap_turn`].
fn lap_query_block(
    device: &mut Device,
    dots: &IResult,
    half: usize,
    tile: usize,
    lap: &mut ILapDM,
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
    // SAFETY: the tiles name this block's tile and half in the element mapping and leave every
    // other cell of the mapping a bottom hole, so the commit -- time `(LapParity,
    // Blocks % 64 / 8)`, packet `Blocks % 8`, the wire order of the elements `(LapParity,
    // Blocks % 64)` -- writes this tile's cells and nowhere else.
    let target = lap
        .view_mut()
        .tile::<m![ScoreTiles], 1, m![
            ScoreTiles = 1 #{!} 4,
            LapSel,
            LapParity,
            Blocks % ({ IR })
        ]>(tile)
        .tile::<m![LapSel], 1, m![
            ScoreTiles = 1 #{!} 4,
            LapSel = 1 #{!} 2,
            LapParity,
            Blocks % ({ IR })
        ]>(half);
    sum_block(device, split, target);
}

/// One pass over the committed results: an `InterTranspose` swaps the slices' `Blocks / 64` with
/// the 16 rows `[ScoreTiles, LapSel, LapParity]`, so every slice ends with all 1,024 blocks of
/// one row -- 2 KB in one piece. No arithmetic and no cast: the i16 values pass through unchanged.
///
/// [`IKept`]'s middle axis has size 1, so the switch sees the slices as
/// `(Blocks % IP / IN, BlockRows % 128 / 8)`: `slice0` is the row group (16), `slice1` is
/// `Blocks / 64` (16) and `time0` the block sixteenths `Blocks % 64 / 16` (4); the swapped
/// `time1` is the 16 rows `(ScoreTiles, LapSel, LapParity)`, one factor of the 64-entry time that
/// cuts across the three time axes. The fetch reads the innermost 16 blocks -- `Blocks % 64 % 16`,
/// one full 32-byte flit, as the switch's collect demands. The ring is `slice1 x slice0 = 256`
/// slices and the pass costs `slice1 x slice0 x time x flits = 16 x 16 x 64 x 1 = 16,384` cycles.
fn lap_turn(device: &mut Device, lap: &ILapDM) -> ILapOut {
    // SAFETY: the middle axis of `IKept` has size 1, so the flat slice lane -- `Blocks / 64`
    // times 16 plus the row group -- is the same in both mappings: the reshape moves no data and
    // keeps the wire order, only relabelling the slices.
    let flat: DmTensorView<'_, i16, Chip, ICluster, m![Blocks % ({ IP }) / ({ IN }), BlockRows % HalfRows / 8], m![ScoreTiles, LapSel, LapParity, Blocks % ({ IR })]> =
        unsafe {
            lap.view()
                .reshape::<Chip, ICluster, m![Blocks % ({ IP }) / ({ IN }), BlockRows % HalfRows / 8], m![ScoreTiles, LapSel, LapParity, Blocks % ({ IR })]>()
        };
    device
        .main
        .begin(flat)
        .fetch::<m![ScoreTiles, LapSel, LapParity, Blocks % ({ IR }) / 16], m![Blocks % ({ IR }) % 16]>()
        .switch::<m![ScoreTiles, LapSel, LapParity, BlockRows % HalfRows / 8], m![Blocks % ({ IR }) / 16, Blocks % ({ IP }) / ({ IN })]>(
            SwitchConfig::InterTranspose { slice1: 16, slice0: 16, time0: 4 },
        )
        .collect::<m![Blocks % ({ IR }) / 16, Blocks % ({ IP }) / ({ IN })], m![Blocks % ({ IR }) % 16]>()
        .commit_trim::<m![Blocks % ({ IR }) % 16]>()
        .commit()
}

/// The one store of [`lap_turn`]'s output into [`ScoresMany16`]: a slice's 2 KB run is one row of
/// one tile, so every slice writes one contiguous piece.
fn lap_store(device: &mut Device, turned: &ILapOut, scores: &mut ScoresMany16) {
    // SAFETY: the source value at (cluster c, slice (t, s, p, i2), element b) is labeled
    // BlockRows / HalfRows = c and BlockRows % HalfRows / 8 = i2 by its cluster and slice terms,
    // ScoreTiles = t, LapSel = s, LapParity = p and Blocks = b by the slice and element terms.
    // The target's row terms are the source's LapSel, cluster, row group and parity terms in the
    // order the row is named: row = LapSel * 64 + (BlockRows / HalfRows) * 32 +
    // (BlockRows % 128 / 8) * 2 + LapParity, and the column Blocks is the element itself, so the
    // DMA's label match is one-to-one. The reshape splits the 128 rows into the two halves in
    // order and regroups each half's 64 rows into the three terms; it keeps the wire order, so
    // the slice and the element of every value are the same on both sides.
    let target: HbmTensorViewMut<'_, i16, Chip, m![ScoreTiles, LapSel, BlockRows / HalfRows, BlockRows % HalfRows / 8, LapParity, Blocks]> =
        unsafe { scores.view_mut().reshape::<Chip, m![ScoreTiles, LapSel, BlockRows / HalfRows, BlockRows % HalfRows / 8, LapParity, Blocks]>() };
    turned.view().to_hbm_view(&mut device.tdma, target);
}

/// [`super::qwen4_index_score::index_scores128x4_i16`], the dots reduced in DM and the transfers
/// of one tile run under the passes of the previous; the reduced I16 results commit into one DM
/// tensor, one `InterTranspose` pass turns it so every slice holds one row's whole blocks, and
/// one store writes [`ScoresMany16`].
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
    let mut lap: ILapDM = DmTensor::new();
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
    lap_query_block(device, &kept, 0, 0, &mut lap);
    lap_query_block(device, &held, 1, 0, &mut lap);
    query_block(device, &slab1, &bias_offsets, &register, &mut kept);
    query_block(device, &slab1, &bias_offsets, &next, &mut held);

    let keys2 = gather_lap(device, pool, offsets2);
    let slab2: IWeight = keys2.to_dm(&mut device.tdma);
    lap_query_block(device, &kept, 0, 1, &mut lap);
    lap_query_block(device, &held, 1, 1, &mut lap);
    query_block(device, &slab2, &bias_offsets, &register, &mut kept);
    query_block(device, &slab2, &bias_offsets, &next, &mut held);

    let keys3 = gather_lap(device, pool, offsets3);
    let slab3: IWeight = keys3.to_dm(&mut device.tdma);
    lap_query_block(device, &kept, 0, 2, &mut lap);
    lap_query_block(device, &held, 1, 2, &mut lap);
    query_block(device, &slab3, &bias_offsets, &register, &mut kept);
    query_block(device, &slab3, &bias_offsets, &next, &mut held);

    lap_query_block(device, &kept, 0, 3, &mut lap);
    lap_query_block(device, &held, 1, 3, &mut lap);

    // One pass turns the committed results so every slice holds one row's whole 1,024 blocks,
    // then one store writes every tile.
    let turned: ILapOut = lap_turn(device, &lap);
    lap_store(device, &turned, &mut scores);

    scores
}
