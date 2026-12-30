//! Qwen4 QSA indexer's query and block-key preparation on one chip. The projected queries and raw
//! keys are BF16. Each 128-wide head is RMS-normalized in FP32, rounded to BF16, then rotated over
//! its first 64 dimensions with BF16 rounding of each product and their sum. Four raw keys are
//! averaged in FP32 and rounded to BF16 before the block key's normalization and rotation.
//!
//! Queries are stored as FP32 tensors holding BF16 values. The scorer applies the `1 / sqrt(128)`
//! score scale: folding it in here would add a non-exact rounding to the reference's query path.
//! [`index_prep_row`] always computes and scatters a block key; the host supplies the pool's sink
//! offset unless `position % 4 == 3`, so incomplete blocks have no visible pool write.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![
    Ih = 4,
    Kh = 1,
    Hd = 128,
    Rot = 32,
    Tiles = 4,
    Rows = 128,
    RowPass = 32,
    Blocks = 32,
    Block = 4,
    Qk = 8,
    ChunkPages = 8,
    PageBlocks = 4,
    One = 1
];

pub(crate) type Chip = m![1];
pub(crate) type Cl = m![1 # 2];
pub(crate) type Slices<H> = m![H # 256];
pub(crate) type Heads<D, H> = DmTensor<D, Chip, Cl, Slices<H>, m![Hd]>;
pub(crate) type HeadsS<D, S> = DmTensor<D, Chip, Cl, S, m![Hd]>;
type ChunkS<D, S> = DmTensor<D, Chip, Cl, S, m![Rot]>;
type PerHeadS<S> = DmTensor<f32, Chip, Cl, S, m![1 # 8]>;
pub(crate) type Full<S> = Padding<S, Broadcast<256>>;
type QuerySlices = Full<m![RowPass, Ih]>;
pub(crate) type RawBlocks<B> = DmTensor<bf16, Chip, Cl, Full<m![B]>, m![Block, Hd]>;
type PagePayload = m![PageBlocks, Hd];

/// A chunk's four projected index-query heads a row.
pub type QueryRows = HbmTensor<bf16, Chip, m![Rows, Ih, Hd]>;
/// A chunk's projected raw index keys.
pub type RawKeyRows = HbmTensor<bf16, Chip, m![Rows, Hd]>;
/// A chunk's packed index projection: four query heads, the raw key, then three zero heads a row.
pub type ProjectedRows = HbmTensor<bf16, Chip, m![Rows, Qk, Hd]>;
/// The selected four query heads of a packed projection.
pub type SplitQueryRows = HbmTensor<bf16, Chip, m![Rows, Qk = 4, Hd]>;
/// The selected raw-key head of a packed projection.
pub type SplitRawRows = HbmTensor<bf16, Chip, m![Rows, Qk = 1, Hd]>;
/// One row's four projected index-query heads.
pub type QueryRow = HbmTensor<bf16, Chip, m![Ih, Hd]>;
/// One projected raw index key.
pub type RawKeyRow = HbmTensor<bf16, Chip, m![Hd]>;
/// A norm's FP32 `1 + w` for every head.
pub type NormRows<H> = HbmTensor<f32, Chip, m![H, Hd]>;
/// A position's cos or sin for every head, FP32 tensors holding BF16 values.
pub type Angles<H> = HbmTensor<f32, Chip, m![H, Rot]>;
/// A chunk's cos or sin for every row and query head.
pub type AngleRows = HbmTensor<f32, Chip, m![Rows, Ih, Rot]>;
/// A chunk's block-start cos or sin, one row a block.
pub type BlockAngles = HbmTensor<f32, Chip, m![Blocks, Kh, Rot]>;
/// A chunk's unscaled index queries, FP32 tensors holding BF16 values.
pub type QueryChunk = HbmTensor<f32, Chip, m![Rows, Ih, Hd]>;
/// One row's unscaled index query, FP32 holding BF16 values.
pub type IndexQuery = HbmTensor<f32, Chip, m![Ih, Hd]>;
/// The last four raw keys of one sequence slot and layer.
pub type RawKeyRing = HbmTensor<bf16, Chip, m![Block, Hd]>;
/// The eight block-key pool page byte offsets of a 128-row chunk.
pub type PageOffsets = HbmTensor<i32, Chip, m![ChunkPages]>;
/// One block-key pool byte offset, or the sink offset for an incomplete decode block.
pub type BlockKeyOffset = HbmTensor<i32, Chip, m![One]>;
/// The decode row's raw-key ring slot (`position % 4`).
pub type RingSlot = HbmTensor<i32, Chip, m![One]>;

const EPS: f32 = 1e-6;
/// Real outputs of `index_qk_proj`; device projections pad them to `Qk` 128-wide slots.
pub const INDEX_VALUES: usize = 640;

/// `bf16(x / sqrt(mean(x^2) + eps) * w1)` of each 128-wide head.
fn norm<S: M, E: M>(
    device: &mut Device,
    x: DmTensorView<'_, bf16, Chip, Cl, S, E>,
    w1: &HeadsS<f32, S>,
) -> HeadsS<bf16, S> {
    let squares: PerHeadS<S> = device
        .main
        .begin(x.clone())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_stash()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_intra_slice_reduce::<Hd, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let root: PerHeadS<S> = device
        .main
        .begin(squares.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.007_812_5)
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let root: VrfTensor<f32, Chip, Cl, S, m![1 # 8]> = device
        .sub
        .begin(root.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let scale: PerHeadS<S> = device
        .main
        .begin(squares.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0)
        .vector_fp_binary(FpBinaryOp::AddF, 1.0)
        .vector_fp_div(&root)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let scale: VrfTensor<f32, Chip, Cl, S, m![1 # 8]> = device
        .sub
        .begin(scale.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let w1: VrfTensor<f32, Chip, Cl, S, m![Hd]> = device
        .sub
        .begin(w1.view())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .to_vrf();
    device
        .main
        .begin(x)
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w1)
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .cast::<bf16, m![Hd % 8 # 16]>()
        .commit_trim::<m![Hd % 8]>()
        .commit()
}

fn angles_view<S: M, E: M>(
    device: &mut Device,
    table: DmTensorView<'_, f32, Chip, Cl, S, E>,
) -> VrfTensor<f32, Chip, Cl, S, m![Rot]> {
    device
        .sub
        .begin(table)
        .fetch::<m![Rot / 8], m![Rot % 8]>()
        .collect::<m![Rot / 8], m![Rot % 8]>()
        .to_vrf()
}

fn rotary_tile<S: M>(
    h: DmTensorView<'_, bf16, Chip, Cl, S, m![Hd]>,
    j: usize,
) -> DmTensorView<'_, bf16, Chip, Cl, S, m![Rot]> {
    // SAFETY: 128 contiguous head values are four adjacent 32-value tiles.
    let tiles: DmTensorView<'_, bf16, Chip, Cl, S, m![Tiles, Rot]> = unsafe { h.reshape() };
    let tile = tiles
        .tile::<m![Tiles], 1, m![1 # Tiles, Rot]>(j)
        .unpad::<m![1, Rot]>();
    // SAFETY: the selected tile contains exactly 32 contiguous values.
    unsafe { tile.reshape() }
}

fn product<S: M>(
    device: &mut Device,
    h: &HeadsS<bf16, S>,
    j: usize,
    angle: &VrfTensor<f32, Chip, Cl, S, m![Rot]>,
) -> ChunkS<bf16, S> {
    device
        .main
        .begin(rotary_tile(h.view(), j))
        .fetch::<m![Rot / 8], m![Rot % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rot / 8], m![Rot % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rot / 4], m![Rot % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), angle)
        .vector_widen_concat::<m![Rot / 8], m![Rot % 8]>()
        .vector_final()
        .cast::<bf16, m![Rot % 8 # 16]>()
        .commit_trim::<m![Rot % 8]>()
        .commit()
}

fn combine<S: M>(
    device: &mut Device,
    a: &ChunkS<bf16, S>,
    b: &ChunkS<bf16, S>,
    subtract: bool,
    out: &mut HeadsS<bf16, S>,
    j: usize,
) {
    let b: VrfTensor<f32, Chip, Cl, S, m![Rot]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Rot / 8], m![Rot % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rot / 8], m![Rot % 8]>()
        .to_vrf();
    let op = if subtract {
        FpBinaryOp::SubF
    } else {
        FpBinaryOp::AddF
    };
    // SAFETY: 128 contiguous output values are four adjacent 32-value tiles.
    let out: DmTensorViewMut<'_, bf16, Chip, Cl, S, m![Tiles, Rot]> =
        unsafe { out.view_mut().reshape() };
    device
        .main
        .begin(a.view())
        .fetch::<m![Rot / 8], m![Rot % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rot / 8], m![Rot % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rot / 4], m![Rot % 4]>()
        .vector_fp_binary(op, &b)
        .vector_widen_concat::<m![Rot / 8], m![Rot % 8]>()
        .vector_final()
        .cast::<bf16, m![Rot % 8 # 16]>()
        .commit_trim::<m![Rot % 8]>()
        .commit_view(out.tile::<m![Tiles], 1, m![1 #{!} Tiles, Rot]>(j));
}

fn rotate<S: M>(
    device: &mut Device,
    mut h: HeadsS<bf16, S>,
    cos: VrfTensor<f32, Chip, Cl, S, m![Rot]>,
    sin: VrfTensor<f32, Chip, Cl, S, m![Rot]>,
) -> HeadsS<bf16, S> {
    let a = product(device, &h, 0, &cos);
    let b = product(device, &h, 1, &sin);
    let c = product(device, &h, 1, &cos);
    let d = product(device, &h, 0, &sin);
    combine(device, &a, &b, true, &mut h, 0);
    combine(device, &c, &d, false, &mut h, 1);
    h
}

pub(crate) fn norm_rotate_views<S: M, E: M, A: M>(
    device: &mut Device,
    x: DmTensorView<'_, bf16, Chip, Cl, S, E>,
    w1: &HeadsS<f32, S>,
    cos: DmTensorView<'_, f32, Chip, Cl, S, A>,
    sin: DmTensorView<'_, f32, Chip, Cl, S, A>,
) -> HeadsS<bf16, S> {
    let h = norm(device, x, w1);
    let (cos, sin) = (angles_view(device, cos), angles_view(device, sin));
    rotate(device, h, cos, sin)
}

pub(crate) fn to_f32<S: M>(device: &mut Device, h: &HeadsS<bf16, S>) -> HeadsS<f32, S> {
    device
        .main
        .begin(h.view())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .commit_trim::<m![Hd % 8]>()
        .commit()
}

fn raw_token<B: AxisName>(
    raw: &RawBlocks<B>,
    token: usize,
) -> DmTensorView<'_, bf16, Chip, Cl, Full<m![B]>, m![Hd]> {
    let token = raw
        .view()
        .tile::<m![Block], 1, m![1 # Block, Hd]>(token)
        .unpad::<m![1, Hd]>();
    // SAFETY: one selected token is one contiguous 128-value head in every block slice.
    unsafe { token.reshape() }
}

fn raw_vrf<B: AxisName>(
    device: &mut Device,
    raw: &RawBlocks<B>,
    token: usize,
) -> VrfTensor<f32, Chip, Cl, Full<m![B]>, m![Hd]> {
    device
        .sub
        .begin(raw_token(raw, token))
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .to_vrf()
}

/// The FP32 mean of four raw keys, rounded once to BF16, for every block in `B`.
pub(crate) fn pool4<B: AxisName>(device: &mut Device, raw: &RawBlocks<B>) -> HeadsS<bf16, Full<m![B]>> {
    let second = raw_vrf(device, raw, 1);
    let third = raw_vrf(device, raw, 2);
    let fourth = raw_vrf(device, raw, 3);
    let first: HeadsS<f32, Full<m![B]>> = device
        .main
        .begin(raw_token(raw, 0))
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .commit_trim::<m![Hd % 8]>()
        .commit();
    let sum: HeadsS<f32, Full<m![B]>> = device
        .main
        .begin(first.view())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &third)
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .commit_trim::<m![Hd % 8]>()
        .commit();
    device
        .main
        .begin(sum.view())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &fourth)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25)
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .cast::<bf16, m![Hd % 8 # 16]>()
        .commit_trim::<m![Hd % 8]>()
        .commit()
}

/// Splits a padded, packed chunk projection into the contiguous query and raw-key buffers that
/// [`index_prep_chunk`] reads. The last three projected heads are zero padding and are dropped.
#[device(chip = 1)]
pub fn split_index_chunk(
    device: &mut Device,
    projected: &ProjectedRows,
    q: &mut SplitQueryRows,
    raw_k: &mut SplitRawRows,
) {
    for pass in 0..Rows::SIZE / RowPass::SIZE {
        let first = pass * RowPass::SIZE;
        let queries: DmTensor<bf16, Chip, Cl, Full<m![Rows = 32, Qk = 4]>, m![Hd]> = projected
            .view()
            .tile::<m![Rows], 32, m![Rows = 32 # Rows, Qk, Hd]>(first)
            .tile::<m![Qk], 4, m![Rows = 32 # Rows, Qk = 4 # Qk, Hd]>(0)
            .to_dm(&mut device.tdma);
        queries.view().to_hbm_view(
            &mut device.tdma,
            q.view_mut()
                .tile::<m![Rows], 32, m![Rows = 32 #{!} Rows, Qk = 4, Hd]>(first),
        );
    }
    let raw: DmTensor<bf16, Chip, Cl, Full<m![Rows, Qk = 1]>, m![Hd]> = projected
        .view()
        .tile::<m![Qk], 1, m![Rows, Qk = 1 # Qk, Hd]>(Ih::SIZE)
        .to_dm(&mut device.tdma);
    raw.view()
        .to_hbm_view(&mut device.tdma, raw_k.view_mut());
}

/// Prepares 128 query rows and their 32 complete block keys. `page_offsets` names the slot's eight
/// pages in the layer's block-key pool; every scattered payload is four adjacent block keys.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_prep_chunk(
    device: &mut Device,
    q: &QueryRows,
    raw_k: &RawKeyRows,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    q_cos: &AngleRows,
    q_sin: &AngleRows,
    k_cos: &BlockAngles,
    k_sin: &BlockAngles,
    page_offsets: &PageOffsets,
    query: &mut QueryChunk,
    block_key_pool: &mut HbmBuffer,
) {
    let qw: HeadsS<f32, QuerySlices> = q_norm.to_dm(&mut device.tdma);
    for pass in 0..Rows::SIZE / RowPass::SIZE {
        let first = pass * RowPass::SIZE;
        let qx: DmTensor<bf16, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Hd]> = q
            .view()
            .tile::<m![Rows], 32, m![Rows = 32 # Rows, Ih, Hd]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: RowPass names the 32 selected rows without changing their order.
        let qx: DmTensor<bf16, Chip, Cl, QuerySlices, m![Hd]> = unsafe { qx.reshape() };
        let qc: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Rot]> = q_cos
            .view()
            .tile::<m![Rows], 32, m![Rows = 32 # Rows, Ih, Rot]>(first)
            .to_dm(&mut device.tdma);
        let qs: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Rot]> = q_sin
            .view()
            .tile::<m![Rows], 32, m![Rows = 32 # Rows, Ih, Rot]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: as above.
        let qc: DmTensor<f32, Chip, Cl, QuerySlices, m![Rot]> = unsafe { qc.reshape() };
        let qs: DmTensor<f32, Chip, Cl, QuerySlices, m![Rot]> = unsafe { qs.reshape() };
        let qh = norm_rotate_views(device, qx.view(), &qw, qc.view(), qs.view());
        let out = to_f32(device, &qh);
        // SAFETY: the pass's 32 rows retain their order in each of the four head slices.
        let out: DmTensor<f32, Chip, Cl, Full<m![Rows = 32, Ih]>, m![Hd]> =
            unsafe { out.reshape() };
        out.view().to_hbm_view(
            &mut device.tdma,
            query
                .view_mut()
                .tile::<m![Rows], 32, m![Rows = 32 #{!} Rows, Ih, Hd]>(first),
        );
    }

    // SAFETY: 128 raw rows are 32 blocks of four rows in the same order.
    let raw: HbmTensorView<'_, bf16, Chip, m![Blocks, Block, Hd]> =
        unsafe { raw_k.view().reshape() };
    let raw: RawBlocks<Blocks> = raw.to_dm(&mut device.tdma);
    let pooled = pool4(device, &raw);
    let kw: HeadsS<f32, Full<m![Blocks]>> = k_norm.to_dm(&mut device.tdma);
    let kc: DmTensor<f32, Chip, Cl, Full<m![Blocks]>, m![Rot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, Full<m![Blocks]>, m![Rot]> = k_sin.to_dm(&mut device.tdma);
    let keys = norm_rotate_views(device, pooled.view(), &kw, kc.view(), ks.view());
    // SAFETY: the 32 block slices are eight groups of four adjacent block keys.
    let keys: DmTensor<bf16, Chip, Cl, Full<m![ChunkPages, PageBlocks]>, m![Hd]> =
        unsafe { keys.reshape() };
    let mut pages: DmTensor<bf16, Chip, Cl, Full<m![ChunkPages]>, PagePayload> = DmTensor::new();
    keys.view().to_dm_view(&mut device.tdma, pages.view_mut());
    HbmTensorViewMut::<bf16, Chip, PagePayload>::scatter_buffer(block_key_pool)
        .by_byte_offsets(page_offsets.view())
        .from_dm(&mut device.tdma, pages);
}

/// Prepares one query row and appends its raw key at `ring_slot`. The completed block key is
/// scattered at `block_key_offset`; the host uses the sink page's offset when no block completes.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_prep_row(
    device: &mut Device,
    q: &QueryRow,
    raw_k: &RawKeyRow,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    q_cos: &Angles<Ih>,
    q_sin: &Angles<Ih>,
    k_cos: &Angles<Kh>,
    k_sin: &Angles<Kh>,
    ring_slot: &RingSlot,
    ring: &mut RawKeyRing,
    block_key_offset: &BlockKeyOffset,
    query: &mut IndexQuery,
    block_key_pool: &mut HbmBuffer,
) {
    let qx: Heads<bf16, Ih> = q.to_dm(&mut device.tdma);
    let qw: Heads<f32, Ih> = q_norm.to_dm(&mut device.tdma);
    let qc: DmTensor<f32, Chip, Cl, Slices<Ih>, m![Rot]> = q_cos.to_dm(&mut device.tdma);
    let qs: DmTensor<f32, Chip, Cl, Slices<Ih>, m![Rot]> = q_sin.to_dm(&mut device.tdma);
    let qh = norm_rotate_views(device, qx.view(), &qw, qc.view(), qs.view());
    to_f32(device, &qh)
        .view()
        .to_hbm_view(&mut device.tdma, query.view_mut());

    let ring_slot = ring_slot.view().to_spm(&mut device.tdma) as usize;
    raw_k.view().to_hbm_view(
        &mut device.tdma,
        ring.view_mut()
            .tile::<m![Block], 1, m![1 #{!} Block, Hd]>(ring_slot),
    );
    // SAFETY: the four ring rows are one block's four raw keys in slot order.
    let raw: HbmTensorView<'_, bf16, Chip, m![One, Block, Hd]> = unsafe { ring.view().reshape() };
    let raw: RawBlocks<One> = raw.to_dm(&mut device.tdma);
    let pooled = pool4(device, &raw);
    let kw: HeadsS<f32, Full<m![One]>> = k_norm.to_dm(&mut device.tdma);
    let kc: DmTensor<f32, Chip, Cl, Full<m![One]>, m![Rot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, Full<m![One]>, m![Rot]> = k_sin.to_dm(&mut device.tdma);
    let key = norm_rotate_views(device, pooled.view(), &kw, kc.view(), ks.view());
    HbmTensorViewMut::<bf16, Chip, m![Hd]>::scatter_buffer(block_key_pool)
        .by_byte_offsets(block_key_offset.view())
        .from_dm(&mut device.tdma, key);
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

async fn download<A: M>(
    device: &mut Device,
    tensor: HbmTensor<f32, Chip, A>,
) -> io::Result<Vec<f32>> {
    let buffer = tensor.into_buffer();
    let bytes = buffer
        .alias(..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
        .collect())
}

/// Reads a raw HBM range as BF16 values for `QWEN4_INDEX_CHECK`.
pub async fn read_bf16(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<bf16>> {
    let bytes = buffer
        .alias(..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

/// Reads a raw HBM range as FP32 values for `QWEN4_INDEX_CHECK`.
pub async fn read_f32(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<f32>> {
    let bytes = buffer
        .alias(..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
        .collect())
}

/// One attention layer's indexer norm weights on a device.
pub struct IndexerWeights {
    q_norm: NormRows<Ih>,
    k_norm: NormRows<Kh>,
}

impl IndexerWeights {
    /// Uploads the checkpoint's two 128-value BF16 norm weight vectors as FP32 `1 + w`.
    pub async fn new(
        device: &mut Device,
        q_norm: Vec<bf16>,
        k_norm: Vec<bf16>,
    ) -> io::Result<Self> {
        if q_norm.len() != Hd::SIZE || k_norm.len() != Hd::SIZE {
            return Err(invalid("each indexer norm weight has 128 values"));
        }
        let q_values = (0..Ih::SIZE)
            .flat_map(|_| q_norm.iter().map(|w| 1.0 + w.to_f32()))
            .collect();
        let k_values = k_norm.iter().map(|w| 1.0 + w.to_f32()).collect();
        Ok(Self {
            q_norm: upload(device, q_values).await?,
            k_norm: upload(device, k_values).await?,
        })
    }

    /// The four query heads' norm weights.
    pub fn q_norm(&self) -> &NormRows<Ih> {
        &self.q_norm
    }

    /// The key head's norm weights.
    pub fn k_norm(&self) -> &NormRows<Kh> {
        &self.k_norm
    }

    /// Reads the norm vectors back for `QWEN4_INDEX_CHECK`, removing their FP32 `1 +` offset.
    pub async fn download(&self, device: &mut Device) -> io::Result<(Vec<bf16>, Vec<bf16>)> {
        // SAFETY: these aliases retain the norms' mappings and live through the transfers.
        let q: NormRows<Ih> = unsafe { self.q_norm.view().alias() };
        let k: NormRows<Kh> = unsafe { self.k_norm.view().alias() };
        let q = q
            .to_host::<m![Ih, Hd]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec();
        let k = k
            .to_host::<m![Kh, Hd]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec();
        let raw = |values: Vec<f32>| {
            values
                .into_iter()
                .take(Hd::SIZE)
                .map(|v| bf16::from_f32(v - 1.0))
                .collect()
        };
        Ok((raw(q), raw(k)))
    }
}

/// One sequence slot and layer's raw-key ring and index-query scratch. The query allocation holds a
/// whole chunk; a row launch uses its first 4 x 128 FP32 values.
pub struct IndexSlot {
    pub ring: HbmBuffer,
    pub query: HbmBuffer,
    pub check: std::sync::Mutex<IndexCheck>,
}

impl IndexSlot {
    /// Places a slot's state in `arena`, with the ring initially zeroed by the caller's slot clear.
    pub fn new(arena: &mut super::qwen4_arena::Arena) -> io::Result<Self> {
        Ok(Self {
            ring: arena.take(RawKeyRing::size())?,
            query: arena.take(QueryChunk::size())?,
            check: Default::default(),
        })
    }

    /// Allocates standalone state for a diagnostic chunk call.
    pub async fn alloc(device: &mut Device) -> io::Result<Self> {
        let ring = upload::<bf16, m![Block, Hd]>(
            device,
            vec![bf16::from_bits(0); Block::SIZE * Hd::SIZE],
        )
        .await?
        .into_buffer();
        let query = HbmBuffer::alloc(device, QueryChunk::size()).map_err(io::Error::other)?;
        Ok(Self {
            ring,
            query,
            check: Default::default(),
        })
    }
}

/// One layer's indexer norm weights and one sequence slot's raw-key ring on a device.
pub struct IndexerPrep {
    weights: IndexerWeights,
    ring: RawKeyRing,
}

impl IndexerPrep {
    /// Uploads the checkpoint's two 128-value BF16 norm weight vectors and zeroes the raw-key ring.
    pub async fn new(
        device: &mut Device,
        q_norm: Vec<bf16>,
        k_norm: Vec<bf16>,
    ) -> io::Result<Self> {
        Ok(Self {
            weights: IndexerWeights::new(device, q_norm, k_norm).await?,
            ring: upload(device, vec![bf16::from_bits(0); Block::SIZE * Hd::SIZE]).await?,
        })
    }

    /// Runs [`index_prep_chunk`]. `cos` and `sin` are `[128, 32]` FP32 rows holding BF16 values;
    /// the host replicates them across query heads and selects rows `0, 4, .., 124` for block keys.
    /// `page_offsets` and `block_key_pool` use [`crate::decoder::qwen4_kvpool`] byte layouts.
    /// Returns the unscaled FP32 `[128, 4, 128]` queries.
    #[allow(clippy::too_many_arguments)]
    pub async fn chunk(
        &self,
        device: &mut Device,
        q: Vec<bf16>,
        raw_k: Vec<bf16>,
        cos: Vec<f32>,
        sin: Vec<f32>,
        page_offsets: Vec<i32>,
        block_key_pool: &mut HbmBuffer,
    ) -> io::Result<Vec<f32>> {
        let (q_cos, k_cos) = chunk_angles(&cos)?;
        let (q_sin, k_sin) = chunk_angles(&sin)?;
        let q = upload(device, q).await?;
        let raw_k = upload(device, raw_k).await?;
        let q_cos = upload(device, q_cos).await?;
        let q_sin = upload(device, q_sin).await?;
        let k_cos = upload(device, k_cos).await?;
        let k_sin = upload(device, k_sin).await?;
        let page_offsets = upload(device, page_offsets).await?;
        let mut query: QueryChunk = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(
            index_prep_chunk,
            (
                &mut *device,
                &q,
                &raw_k,
                &self.weights.q_norm,
                &self.weights.k_norm,
                &q_cos,
                &q_sin,
                &k_cos,
                &k_sin,
                &page_offsets,
                &mut query,
                block_key_pool,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        download(device, query).await
    }

    /// Runs [`index_prep_row`] at `position`. Query angles are `[4, 32]`; block-start angles are
    /// `[1, 32]`, all FP32 holding BF16 values. The host passes a real `block_key_offset` only when
    /// `position % 4 == 3`, and the block-key pool's sink offset otherwise. Returns `[4, 128]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub async fn row(
        &mut self,
        device: &mut Device,
        position: usize,
        q: Vec<bf16>,
        raw_k: Vec<bf16>,
        q_cos: Vec<f32>,
        q_sin: Vec<f32>,
        k_cos: Vec<f32>,
        k_sin: Vec<f32>,
        block_key_offset: i32,
        block_key_pool: &mut HbmBuffer,
    ) -> io::Result<Vec<f32>> {
        let q = upload(device, q).await?;
        let raw_k = upload(device, raw_k).await?;
        let q_cos = upload(device, q_cos).await?;
        let q_sin = upload(device, q_sin).await?;
        let k_cos = upload(device, k_cos).await?;
        let k_sin = upload(device, k_sin).await?;
        let ring_slot = upload(device, vec![(position % Block::SIZE) as i32]).await?;
        let block_key_offset = upload(device, vec![block_key_offset]).await?;
        let mut query: IndexQuery = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(
            index_prep_row,
            (
                &mut *device,
                &q,
                &raw_k,
                &self.weights.q_norm,
                &self.weights.k_norm,
                &q_cos,
                &q_sin,
                &k_cos,
                &k_sin,
                &ring_slot,
                &mut self.ring,
                &block_key_offset,
                &mut query,
                block_key_pool,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        download(device, query).await
    }
}

fn chunk_angles(values: &[f32]) -> io::Result<(Vec<f32>, Vec<f32>)> {
    if values.len() != Rows::SIZE * Rot::SIZE {
        return Err(invalid("a chunk angle table has [128, 32] values"));
    }
    let mut queries = Vec::with_capacity(Rows::SIZE * Ih::SIZE * Rot::SIZE);
    for row in values.chunks_exact(Rot::SIZE) {
        for _ in 0..Ih::SIZE {
            queries.extend_from_slice(row);
        }
    }
    let blocks = (0..Blocks::SIZE)
        .flat_map(|block| {
            values[block * Block::SIZE * Rot::SIZE..][..Rot::SIZE]
                .iter()
                .copied()
        })
        .collect();
    Ok((queries, blocks))
}

fn round(x: f32) -> bf16 {
    bf16::from_f32(x)
}

fn normed(x: &[bf16], w: &[bf16]) -> Vec<bf16> {
    let mean = x
        .iter()
        .map(|v| {
            let v = v.to_f32();
            v * v
        })
        .sum::<f32>()
        / Hd::SIZE as f32;
    let root = (mean + EPS).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| round(v.to_f32() / root * (1.0 + w.to_f32())))
        .collect()
}

/// Rotates the first `2 * Rot` dims. `cos`/`sin` hold one angle per pair (`Rot` wide, the kernels'
/// tables) or the HF layout with each angle twice (`2 * Rot`); both halves use the same angle.
fn roped(x: &[bf16], cos: &[f32], sin: &[f32]) -> Vec<bf16> {
    assert!(cos.len() == sin.len() && (cos.len() == Rot::SIZE || cos.len() == 2 * Rot::SIZE));
    let half = |t: &[f32], i: usize| t[i % t.len()];
    let mut out = x.to_vec();
    for i in 0..Rot::SIZE {
        let a = round(x[i].to_f32() * round(cos[i]).to_f32());
        let b = round(x[i + Rot::SIZE].to_f32() * round(sin[i]).to_f32());
        out[i] = round(a.to_f32() - b.to_f32());
        let c = round(x[i + Rot::SIZE].to_f32() * round(half(cos, i + Rot::SIZE)).to_f32());
        let d = round(x[i].to_f32() * round(half(sin, i + Rot::SIZE)).to_f32());
        out[i + Rot::SIZE] = round(c.to_f32() + d.to_f32());
    }
    out
}

fn reference_query(q: &[bf16], q_norm: &[bf16], cos: &[f32], sin: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(Ih::SIZE * Hd::SIZE);
    for head in q.chunks_exact(Hd::SIZE) {
        out.extend(
            roped(&normed(head, q_norm), cos, sin)
                .into_iter()
                .map(|v| v.to_f32()),
        );
    }
    out
}

fn reference_block_key(raw: &[bf16], k_norm: &[bf16], cos: &[f32], sin: &[f32]) -> Vec<bf16> {
    let mut pooled = Vec::with_capacity(Hd::SIZE);
    for d in 0..Hd::SIZE {
        let mut sum = 0.0;
        for token in 0..Block::SIZE {
            sum += raw[token * Hd::SIZE + d].to_f32();
        }
        pooled.push(round(sum / Block::SIZE as f32));
    }
    roped(&normed(&pooled, k_norm), cos, sin)
}

fn check_len(name: &str, values: usize, expected: usize) -> io::Result<()> {
    if values == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} has {values} values, expected {expected}"
        )))
    }
}

/// Exact BF16-rounding host model of [`index_prep_chunk`], with `[128, 32]` angle tables.
/// Returns unscaled FP32 queries and the chunk's 32 BF16 block keys in logical order.
pub fn reference_chunk(
    q: &[bf16],
    raw_k: &[bf16],
    q_norm: &[bf16],
    k_norm: &[bf16],
    cos: &[f32],
    sin: &[f32],
) -> io::Result<(Vec<f32>, Vec<bf16>)> {
    check_len("q", q.len(), Rows::SIZE * Ih::SIZE * Hd::SIZE)?;
    check_len("raw_k", raw_k.len(), Rows::SIZE * Hd::SIZE)?;
    check_len("q_norm", q_norm.len(), Hd::SIZE)?;
    check_len("k_norm", k_norm.len(), Hd::SIZE)?;
    check_len("cos", cos.len(), Rows::SIZE * Rot::SIZE)?;
    check_len("sin", sin.len(), Rows::SIZE * Rot::SIZE)?;
    let mut queries = Vec::with_capacity(q.len());
    for row in 0..Rows::SIZE {
        queries.extend(reference_query(
            &q[row * Ih::SIZE * Hd::SIZE..][..Ih::SIZE * Hd::SIZE],
            q_norm,
            &cos[row * Rot::SIZE..][..Rot::SIZE],
            &sin[row * Rot::SIZE..][..Rot::SIZE],
        ));
    }
    let mut keys = Vec::with_capacity(Blocks::SIZE * Hd::SIZE);
    for block in 0..Blocks::SIZE {
        let at = block * Block::SIZE * Rot::SIZE;
        keys.extend(reference_block_key(
            &raw_k[block * Block::SIZE * Hd::SIZE..][..Block::SIZE * Hd::SIZE],
            k_norm,
            &cos[at..at + Rot::SIZE],
            &sin[at..at + Rot::SIZE],
        ));
    }
    Ok((queries, keys))
}

/// Exact BF16-rounding host model of [`index_prep_row`]. Updates `ring` at `position % 4` and
/// returns the unscaled FP32 query plus a BF16 block key only when the row completes its block.
#[allow(clippy::too_many_arguments)]
pub fn reference_row(
    position: usize,
    q: &[bf16],
    raw_k: &[bf16],
    q_norm: &[bf16],
    k_norm: &[bf16],
    q_cos: &[f32],
    q_sin: &[f32],
    k_cos: &[f32],
    k_sin: &[f32],
    ring: &mut [bf16],
) -> io::Result<(Vec<f32>, Option<Vec<bf16>>)> {
    check_len("q", q.len(), Ih::SIZE * Hd::SIZE)?;
    check_len("raw_k", raw_k.len(), Hd::SIZE)?;
    check_len("q_norm", q_norm.len(), Hd::SIZE)?;
    check_len("k_norm", k_norm.len(), Hd::SIZE)?;
    check_len("q_cos", q_cos.len(), Rot::SIZE)?;
    check_len("q_sin", q_sin.len(), Rot::SIZE)?;
    check_len("k_cos", k_cos.len(), Rot::SIZE)?;
    check_len("k_sin", k_sin.len(), Rot::SIZE)?;
    check_len("ring", ring.len(), Block::SIZE * Hd::SIZE)?;
    let query = reference_query(q, q_norm, q_cos, q_sin);
    let slot = position % Block::SIZE;
    ring[slot * Hd::SIZE..][..Hd::SIZE].copy_from_slice(raw_k);
    let key = (slot == Block::SIZE - 1).then(|| reference_block_key(ring, k_norm, k_cos, k_sin));
    Ok((query, key))
}

/// Host-side expected block keys of one slot's layer 3, maintained only by `QWEN4_INDEX_CHECK`.
pub struct IndexCheck {
    ring: Vec<bf16>,
    keys: Vec<bf16>,
}

impl Default for IndexCheck {
    fn default() -> Self {
        Self {
            ring: vec![bf16::from_bits(0); Block::SIZE * Hd::SIZE],
            keys: Vec::new(),
        }
    }
}

fn check_angles(position: usize, rotary: &[f32]) -> (Vec<f32>, Vec<f32>) {
    (0..Rot::SIZE)
        .map(|i| {
            let angle = position as f32 * rotary[i];
            (
                round(angle.cos()).to_f32(),
                round(angle.sin()).to_f32(),
            )
        })
        .unzip()
}

fn unpack(projected: &[bf16], row_width: usize, rows: usize) -> (Vec<bf16>, Vec<bf16>) {
    let mut q = Vec::with_capacity(rows * Ih::SIZE * Hd::SIZE);
    let mut raw = Vec::with_capacity(rows * Hd::SIZE);
    for row in 0..rows {
        let values = &projected[row * row_width..][..INDEX_VALUES];
        q.extend_from_slice(&values[..Ih::SIZE * Hd::SIZE]);
        raw.extend_from_slice(&values[Ih::SIZE * Hd::SIZE..]);
    }
    (q, raw)
}

impl IndexCheck {
    /// Clears the host oracle with its sequence slot.
    pub fn clear(&mut self) {
        self.ring.fill(bf16::from_bits(0));
        self.keys.clear();
    }

    /// Applies [`reference_row`] to one read-back packed projection and returns its expected query.
    pub fn row(
        &mut self,
        position: usize,
        projected: &[bf16],
        q_norm: &[bf16],
        k_norm: &[bf16],
        rotary: &[f32],
    ) -> io::Result<Vec<f32>> {
        let (q, raw) = unpack(projected, INDEX_VALUES, 1);
        let (q_cos, q_sin) = check_angles(position, rotary);
        let (k_cos, k_sin) = check_angles(position / Block::SIZE * Block::SIZE, rotary);
        let (query, key) = reference_row(
            position, &q, &raw, q_norm, k_norm, &q_cos, &q_sin, &k_cos, &k_sin, &mut self.ring,
        )?;
        if let Some(key) = key {
            self.keys.extend(key);
        }
        Ok(query)
    }

    /// Applies the matching chunk or row reference to 128 read-back packed projections.
    pub fn chunk(
        &mut self,
        start: usize,
        projected: &[bf16],
        row_width: usize,
        q_norm: &[bf16],
        k_norm: &[bf16],
        rotary: &[f32],
    ) -> io::Result<Vec<f32>> {
        let (q, raw) = unpack(projected, row_width, Rows::SIZE);
        if start % Block::SIZE == 0 {
            let (mut cos, mut sin) = (Vec::new(), Vec::new());
            for row in 0..Rows::SIZE {
                let (c, s) = check_angles(start + row, rotary);
                cos.extend(c);
                sin.extend(s);
            }
            let (queries, keys) = reference_chunk(&q, &raw, q_norm, k_norm, &cos, &sin)?;
            self.keys.extend(keys);
            self.ring.fill(bf16::from_bits(0));
            return Ok(queries);
        }
        let mut queries = Vec::with_capacity(Rows::SIZE * Ih::SIZE * Hd::SIZE);
        for row in 0..Rows::SIZE {
            let position = start + row;
            let at = row * row_width;
            queries.extend(self.row(
                position,
                &projected[at..at + INDEX_VALUES],
                q_norm,
                k_norm,
                rotary,
            )?);
        }
        Ok(queries)
    }

    /// Every complete block key expected so far, in logical block order.
    pub fn keys(&self) -> &[bf16] {
        &self.keys
    }
}

/// Compares a read-back packed projection with FP32 host products rounded once to BF16.
pub fn check_projection(
    context: &str,
    input: &[bf16],
    weight: &[bf16],
    projected: &[bf16],
    row_width: usize,
) {
    let rows = input.len() / HiddenForCheck::SIZE;
    let (got, raw) = unpack(projected, row_width, rows);
    let got: Vec<bf16> = got
        .chunks_exact(Ih::SIZE * Hd::SIZE)
        .zip(raw.chunks_exact(Hd::SIZE))
        .flat_map(|(q, raw)| q.iter().chain(raw).copied())
        .collect();
    let (mut differ, mut worst) = (0usize, 0f64);
    for row in 0..rows {
        let x = &input[row * HiddenForCheck::SIZE..][..HiddenForCheck::SIZE];
        let mut sums = vec![0f32; INDEX_VALUES];
        let mut scale = 0f64;
        for output in 0..INDEX_VALUES {
            let w = &weight[output * HiddenForCheck::SIZE..][..HiddenForCheck::SIZE];
            let sum = w
                .iter()
                .zip(x)
                .map(|(w, x)| w.to_f32() * x.to_f32())
                .sum::<f32>();
            let want = round(sum);
            let at = row * INDEX_VALUES + output;
            sums[output] = sum;
            differ += usize::from(got[at].to_bits() != want.to_bits());
            scale = scale.max(want.to_f32().abs() as f64);
        }
        for output in 0..INDEX_VALUES {
            let got = got[row * INDEX_VALUES + output].to_f32();
            worst = worst.max((got - sums[output]).abs() as f64 / scale.max(1e-30));
        }
    }
    eprintln!(
        "qwen4 index check {context} projection: {differ} of {} differ, max error / row scale {worst:.6e}",
        got.len()
    );
}

fn ordered(bits: u16) -> i32 {
    if bits & 0x8000 != 0 {
        0x8000 - (bits & 0x7fff) as i32
    } else {
        0x8000 + bits as i32
    }
}

fn compare_bits(got: &[u16], want: &[u16]) -> (usize, u32) {
    assert_eq!(got.len(), want.len(), "index comparison lengths");
    let mut result = (0usize, 0u32);
    for (&got, &want) in got.iter().zip(want) {
        if got != want {
            result.0 += 1;
            result.1 = result.1.max((ordered(got) - ordered(want)).unsigned_abs());
        }
    }
    result
}

/// Compares FP32 tensors holding BF16 queries with the exact host reference.
pub fn check_queries(context: &str, got: &[f32], want: &[f32]) {
    let got: Vec<u16> = got.iter().map(|&v| round(v).to_bits()).collect();
    let want: Vec<u16> = want.iter().map(|&v| round(v).to_bits()).collect();
    let (differ, ulp) = compare_bits(&got, &want);
    eprintln!(
        "qwen4 index check {context} queries: {differ} of {} differ, max {ulp} ULP",
        want.len()
    );
}

/// Compares every block key written so far with the exact host reference.
pub fn check_keys(context: &str, got: &[bf16], want: &[bf16]) {
    let got: Vec<u16> = got.iter().map(|v| v.to_bits()).collect();
    let want: Vec<u16> = want.iter().map(|v| v.to_bits()).collect();
    let (differ, ulp) = compare_bits(&got, &want);
    eprintln!(
        "qwen4 index check {context} block keys: {differ} of {} differ, max {ulp} ULP",
        want.len()
    );
}

// The engine's attention-input width, kept local so the host oracle has no engine dependency.
axes![HiddenForCheck = 2048];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_chunk_packing_matches_host_reference() -> io::Result<()> {
        let unique: Vec<f32> = (0..Rows::SIZE * Rot::SIZE).map(|i| i as f32).collect();
        let (queries, blocks) = chunk_angles(&unique)?;
        for row in 0..Rows::SIZE {
            for head in 0..Ih::SIZE {
                let at = (row * Ih::SIZE + head) * Rot::SIZE;
                assert_eq!(
                    &queries[at..at + Rot::SIZE],
                    &unique[row * Rot::SIZE..][..Rot::SIZE]
                );
            }
        }
        for block in 0..Blocks::SIZE {
            assert_eq!(
                &blocks[block * Rot::SIZE..][..Rot::SIZE],
                &unique[block * Block::SIZE * Rot::SIZE..][..Rot::SIZE]
            );
        }

        let q: Vec<bf16> = (0..Rows::SIZE * Ih::SIZE * Hd::SIZE)
            .map(|i| bf16::from_f32((i % 257) as f32 / 64.0 - 2.0))
            .collect();
        let raw_k = vec![bf16::from_f32(0.0); Rows::SIZE * Hd::SIZE];
        let q_norm: Vec<bf16> = (0..Hd::SIZE)
            .map(|i| bf16::from_f32(i as f32 / 1024.0 - 0.0625))
            .collect();
        let k_norm = q_norm.clone();
        let cos = vec![1.0; Rows::SIZE * Rot::SIZE];
        let sin = vec![0.0; Rows::SIZE * Rot::SIZE];
        let (prepared, _) = reference_chunk(&q, &raw_k, &q_norm, &k_norm, &cos, &sin)?;
        for row in 0..Rows::SIZE {
            for head in 0..Ih::SIZE {
                let at = (row * Ih::SIZE + head) * Hd::SIZE;
                let expected = normed(&q[at..at + Hd::SIZE], &q_norm);
                for d in 0..Hd::SIZE {
                    assert_eq!(
                        bf16::from_f32(prepared[at + d]).to_bits(),
                        expected[d].to_bits(),
                        "row {row}, head {head}, dimension {d}"
                    );
                }
            }
        }
        Ok(())
    }
}
