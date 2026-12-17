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

axes![
    Ih = 4,
    Kh = 1,
    Hd = 128,
    Rot = 32,
    Rows = 128,
    RowPass = 32,
    Blocks = 32,
    Block = 4,
    ChunkPages = 8,
    PageBlocks = 4,
    One = 1
];

type Chip = m![1];
type Cl = m![1 # 2];
type Slices<H> = m![H # 256];
type Heads<D, H> = DmTensor<D, Chip, Cl, Slices<H>, m![Hd]>;
type HeadsS<D, S> = DmTensor<D, Chip, Cl, S, m![Hd]>;
type ChunkS<D, S> = DmTensor<D, Chip, Cl, S, m![Hd % 32]>;
type PerHeadS<S> = DmTensor<f32, Chip, Cl, S, m![1 # 8]>;
type Full<S> = Padding<S, Broadcast<256>>;
type QuerySlices = Full<m![RowPass, Ih]>;
type RawBlocks<B> = DmTensor<bf16, Chip, Cl, Full<m![B]>, m![Block, Hd]>;
type PagePayload = m![PageBlocks, Hd];

/// A chunk's four projected index-query heads a row.
pub type QueryRows = HbmTensor<bf16, Chip, m![Rows, Ih, Hd]>;
/// A chunk's projected raw index keys.
pub type RawKeyRows = HbmTensor<bf16, Chip, m![Rows, Hd]>;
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
) -> VrfTensor<f32, Chip, Cl, S, m![Hd % 32]> {
    let table: VrfTensor<f32, Chip, Cl, S, m![Rot]> = device
        .sub
        .begin(table)
        .fetch::<m![Rot / 8], m![Rot % 8]>()
        .collect::<m![Rot / 8], m![Rot % 8]>()
        .to_vrf();
    // SAFETY: both element mappings describe the same 32-angle register.
    unsafe { table.reshape() }
}

fn product<S: M>(
    device: &mut Device,
    h: &HeadsS<bf16, S>,
    j: usize,
    angle: &VrfTensor<f32, Chip, Cl, S, m![Hd % 32]>,
) -> ChunkS<bf16, S> {
    device
        .main
        .begin(h.view().tile::<m![Hd / 32], 1, m![Hd % 32 # 128]>(j))
        .fetch::<m![Hd % 32 / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd % 32 / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd % 32 / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), angle)
        .vector_widen_concat::<m![Hd % 32 / 8], m![Hd % 8]>()
        .vector_final()
        .cast::<bf16, m![Hd % 8 # 16]>()
        .commit_trim::<m![Hd % 8]>()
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
    let b: VrfTensor<f32, Chip, Cl, S, m![Hd % 32]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Hd % 32 / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd % 32 / 8], m![Hd % 8]>()
        .to_vrf();
    let op = if subtract {
        FpBinaryOp::SubF
    } else {
        FpBinaryOp::AddF
    };
    device
        .main
        .begin(a.view())
        .fetch::<m![Hd % 32 / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd % 32 / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd % 32 / 4], m![Hd % 4]>()
        .vector_fp_binary(op, &b)
        .vector_widen_concat::<m![Hd % 32 / 8], m![Hd % 8]>()
        .vector_final()
        .cast::<bf16, m![Hd % 8 # 16]>()
        .commit_trim::<m![Hd % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hd / 32], 1, m![Hd % 32 #{!} 128]>(j),
        );
}

fn rotate<S: M>(
    device: &mut Device,
    mut h: HeadsS<bf16, S>,
    cos: VrfTensor<f32, Chip, Cl, S, m![Hd % 32]>,
    sin: VrfTensor<f32, Chip, Cl, S, m![Hd % 32]>,
) -> HeadsS<bf16, S> {
    let a = product(device, &h, 0, &cos);
    let b = product(device, &h, 1, &sin);
    let c = product(device, &h, 1, &cos);
    let d = product(device, &h, 0, &sin);
    combine(device, &a, &b, true, &mut h, 0);
    combine(device, &c, &d, false, &mut h, 1);
    h
}

fn norm_rotate_views<S: M, E: M, A: M>(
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

fn to_f32<S: M>(device: &mut Device, h: &HeadsS<bf16, S>) -> HeadsS<f32, S> {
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
    let token = raw.view().tile::<m![Block], 1, m![1 # Block, Hd]>(token);
    // SAFETY: selecting one token leaves one contiguous 128-value head in every block slice.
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
fn pool4<B: AxisName>(device: &mut Device, raw: &RawBlocks<B>) -> HeadsS<bf16, Full<m![B]>> {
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
