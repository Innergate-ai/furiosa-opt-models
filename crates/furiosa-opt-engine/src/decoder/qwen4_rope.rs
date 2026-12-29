//! Qwen4 attention's per-token and 128-row prologues on the chip: the query and key
//! heads' RMS norm `bf16(x / rms(x) * (1 + w))`, their rotary embedding over the first 64 of 256
//! dimensions, `bf16(bf16(h * cos) -+ bf16(h' * sin))` with `h'` the value 32 dimensions away, the
//! query scaled by 1/16 into the attention's FP32 query, the key and the value into the cache.
//!
//! A head lies in one slice, its 256 values in order; the rotary halves are 32-value tiles of it.
//! The position's cos and sin (BF16 values in FP32, one row of 32 a head) and the causal bias come
//! from one host write a token, which every attention layer reads.

use super::qwen4_attn::{CacheChunk, Query, Row as KvRow};
use furiosa_opt_std::prelude::*;

axes![
    Qh = 16,
    Kh = 2,
    Hd = 256,
    Rot = 32,
    Qg = 2,
    Rows = 128,
    Group = 8,
    Groups = 16
];

pub(crate) type Chip = m![1];
pub(crate) type Cl = m![1 # 2];
type Slices<H> = m![H # 256];
type Heads<D, H> = DmTensor<D, Chip, Cl, Slices<H>, m![Hd]>;
/// Helpers take any slice mapping `S`: a head's 256 values always lie in one slice.
pub(crate) type HeadsS<D, S> = DmTensor<D, Chip, Cl, S, m![Hd]>;
pub(crate) type ChunkS<D, S> = DmTensor<D, Chip, Cl, S, m![Hd % 32]>;
pub(crate) type PerHeadS<S> = DmTensor<f32, Chip, Cl, S, m![1 # 8]>;
type GroupHeads<D, H> = DmTensor<D, Chip, Cl, Slices<H>, m![Group, Hd]>;
type GroupAngles<H> = DmTensor<f32, Chip, Cl, Slices<H>, m![Group, Rot]>;

/// The query projection's rows: per head 256 query values, then 256 gate values.
pub type QRows = HbmTensor<bf16, Chip, m![Qh, Qg, Hd]>;
/// The key projection's rows.
pub type KRows = HbmTensor<bf16, Chip, m![Kh, Hd]>;
/// A norm's `1 + w` for every head, FP32.
pub type NormRows<H> = HbmTensor<f32, Chip, m![H, Hd]>;
/// The position's cos or sin for every head, FP32.
pub type Angles<H> = HbmTensor<f32, Chip, m![H, Rot]>;
/// A chunk's query rows.
pub type QChunk = HbmTensor<bf16, Chip, m![Rows, Qh, Qg, Hd]>;
/// A chunk's key rows.
pub type KChunk = HbmTensor<bf16, Chip, m![Rows, Kh, Hd]>;
/// A chunk's scaled FP32 queries in head order.
pub type QueryChunk = HbmTensor<f32, Chip, m![Rows, Qh, Hd]>;
/// A chunk's cos or sin table for every row and head.
pub type AngleRows<H> = HbmTensor<f32, Chip, m![Rows, H, Rot]>;

const EPS: f32 = 1e-6;

/// `bf16(x / sqrt(mean(x^2) + eps) * w1)` of each head.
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.003_906_25)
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
    // `1 / root`, as the host scales by the reciprocal: ones (0 x + 1) divided by it.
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

/// An angle table of each head's slice in VRF, as the rotary tiles' operand.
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

fn angles<H: AxisName>(
    device: &mut Device,
    table: &Angles<H>,
) -> VrfTensor<f32, Chip, Cl, Slices<H>, m![Hd % 32]> {
    let table: DmTensor<f32, Chip, Cl, Slices<H>, m![Rot]> = table.to_dm(&mut device.tdma);
    angles_view(device, table.view())
}

/// `bf16(tile j of h * angle)`.
fn product<S: M>(
    device: &mut Device,
    h: &HeadsS<bf16, S>,
    j: usize,
    angle: &VrfTensor<f32, Chip, Cl, S, m![Hd % 32]>,
) -> ChunkS<bf16, S> {
    device
        .main
        .begin(h.view().tile::<m![Hd / 32], 1, m![Hd % 32 # 256]>(j))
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

/// `bf16(a + b)` (`bf16(a - b)` if `subtract`) into tile `j` of `out`.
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
                .tile::<m![Hd / 32], 1, m![Hd % 32 #{!} 256]>(j),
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

/// The normalized heads of `x` rotated by `cos` / `sin` over their first 64 dimensions.
fn norm_rotate<H: AxisName>(
    device: &mut Device,
    x: &Heads<bf16, H>,
    w1: &NormRows<H>,
    cos: &Angles<H>,
    sin: &Angles<H>,
) -> Heads<bf16, H> {
    let w1: Heads<f32, H> = w1.to_dm(&mut device.tdma);
    let h = norm(device, x.view(), &w1);
    let (cos, sin) = (angles(device, cos), angles(device, sin));
    rotate(device, h, cos, sin)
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

/// The attention prologue of one row: `query` (FP32, scaled by 1/16), and the key and value rows
/// written into the cache rows `key` and `value` alias.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn prologue(
    device: &mut Device,
    q: &QRows,
    k: &KRows,
    v: &KvRow,
    q_norm: &NormRows<Qh>,
    k_norm: &NormRows<Kh>,
    (q_cos, q_sin): (&Angles<Qh>, &Angles<Qh>),
    (k_cos, k_sin): (&Angles<Kh>, &Angles<Kh>),
    query: &mut Query,
    key: &mut KvRow,
    value: &mut KvRow,
) {
    v.view().to_hbm_view(&mut device.tdma, value.view_mut());
    let qx: Heads<bf16, Qh> = q
        .view()
        .tile::<m![Qg], 1, m![Qh, Hd # 512]>(0)
        .to_dm(&mut device.tdma);
    let qh = norm_rotate(device, &qx, q_norm, q_cos, q_sin);
    let scaled: Heads<f32, Qh> = device
        .main
        .begin(qh.view())
        .fetch::<m![Hd / 8], m![Hd % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hd / 8], m![Hd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625)
        .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
        .vector_final()
        .commit_trim::<m![Hd % 8]>()
        .commit();
    // SAFETY: the query's [2, 8, 256] is the 16 heads in order, head kv * 8 + g.
    let q16: HbmTensorViewMut<'_, f32, Chip, m![Qh, Hd]> = unsafe { query.view_mut().reshape() };
    scaled.view().to_hbm_view(&mut device.tdma, q16);
    let kx: Heads<bf16, Kh> = k.to_dm(&mut device.tdma);
    let kh = norm_rotate(device, &kx, k_norm, k_cos, k_sin);
    // SAFETY: the cache row's [2, 256] is the two key heads in order.
    let k2: HbmTensorViewMut<'_, bf16, Chip, m![Kh, Hd]> = unsafe { key.view_mut().reshape() };
    kh.view().to_hbm_view(&mut device.tdma, k2);
}

fn load_q_group(device: &mut Device, q: &QChunk, group: usize) -> GroupHeads<bf16, Qh> {
    let dm: DmTensor<bf16, Chip, Cl, Slices<Qh>, m![Rows = 8, Hd]> = q
        .view()
        .tile::<m![Rows], 8, m![Rows = 8 # Rows, Qh, Qg, Hd]>(group * Group::SIZE)
        .tile::<m![Qg], 1, m![Rows = 8 # Rows, Qh, Hd # 512]>(0)
        .to_dm(&mut device.tdma);
    // SAFETY: the eight selected rows retain their order in every head's slice.
    unsafe { dm.reshape() }
}

fn load_k_group(device: &mut Device, k: &KChunk, group: usize) -> GroupHeads<bf16, Kh> {
    let dm: DmTensor<bf16, Chip, Cl, Slices<Kh>, m![Rows = 8, Hd]> = k
        .view()
        .tile::<m![Rows], 8, m![Rows = 8 # Rows, Kh, Hd]>(group * Group::SIZE)
        .to_dm(&mut device.tdma);
    // SAFETY: as above.
    unsafe { dm.reshape() }
}

fn load_angle_group<H: AxisName>(
    device: &mut Device,
    angles: &AngleRows<H>,
    group: usize,
) -> GroupAngles<H> {
    let dm: DmTensor<f32, Chip, Cl, Slices<H>, m![Rows = 8, Rot]> = angles
        .view()
        .tile::<m![Rows], 8, m![Rows = 8 # Rows, H, Rot]>(group * Group::SIZE)
        .to_dm(&mut device.tdma);
    // SAFETY: the eight selected rows retain their order in every head's slice.
    unsafe { dm.reshape() }
}

fn group_row<D: Scalar, H: AxisName>(
    rows: &GroupHeads<D, H>,
    row: usize,
) -> DmTensorView<'_, D, Chip, Cl, Slices<H>, m![1 # Group, Hd]> {
    rows.view().tile::<m![Group], 1, m![1 # Group, Hd]>(row)
}

fn group_angle<H: AxisName>(
    angles: &GroupAngles<H>,
    row: usize,
) -> DmTensorView<'_, f32, Chip, Cl, Slices<H>, m![1 # Group, Rot]> {
    angles.view().tile::<m![Group], 1, m![1 # Group, Rot]>(row)
}

/// The attention prologue of 128 rows in one launch, in eight-row DMA groups. Every row uses the
/// same normalization, rotation, casts and query scaling as [`prologue`].
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn prologue_rows(
    device: &mut Device,
    q: &QChunk,
    k: &KChunk,
    v: &CacheChunk,
    q_norm: &NormRows<Qh>,
    k_norm: &NormRows<Kh>,
    (q_cos, q_sin): (&AngleRows<Qh>, &AngleRows<Qh>),
    (k_cos, k_sin): (&AngleRows<Kh>, &AngleRows<Kh>),
    query: &mut QueryChunk,
    key: &mut KChunk,
    value: &mut CacheChunk,
) {
    v.view().to_hbm_view(&mut device.tdma, value.view_mut());
    let q_norm: Heads<f32, Qh> = q_norm.to_dm(&mut device.tdma);
    let k_norm: Heads<f32, Kh> = k_norm.to_dm(&mut device.tdma);
    for group in 0..Groups::SIZE {
        let qg = load_q_group(device, q, group);
        let kg = load_k_group(device, k, group);
        let q_cos = load_angle_group(device, q_cos, group);
        let q_sin = load_angle_group(device, q_sin, group);
        let k_cos = load_angle_group(device, k_cos, group);
        let k_sin = load_angle_group(device, k_sin, group);
        for r in 0..Group::SIZE {
            let row = group * Group::SIZE + r;
            let qh = norm_rotate_views(
                device,
                group_row(&qg, r),
                &q_norm,
                group_angle(&q_cos, r),
                group_angle(&q_sin, r),
            );
            let scaled: Heads<f32, Qh> = device
                .main
                .begin(qh.view())
                .fetch::<m![Hd / 8], m![Hd % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hd / 8], m![Hd % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625)
                .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
                .vector_final()
                .commit_trim::<m![Hd % 8]>()
                .commit();
            scaled.view().to_hbm_view(
                &mut device.tdma,
                query
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Qh, Hd]>(row),
            );
            let kh = norm_rotate_views(
                device,
                group_row(&kg, r),
                &k_norm,
                group_angle(&k_cos, r),
                group_angle(&k_sin, r),
            );
            kh.view().to_hbm_view(
                &mut device.tdma,
                key.view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Kh, Hd]>(row),
            );
        }
    }
}

axes![QPass = 16];
/// Query slices of [`prologue_rows2`]: (row of the pass, head), every slice live.
pub(crate) type QS = m![QPass, Qh];
/// Key slices of [`prologue_rows2`]: (row, key head), all 128 rows at once.
pub(crate) type KS = m![Rows, Kh];

/// [`prologue_rows`] with rows on slices too (innergate 2026-12-16): each slice holds one (row, head) and runs the
/// same per-head chains, so the queries take 8 passes of 16 rows and the keys one pass, instead of a pass a row on
/// 16 (or 2) live slices. Every value goes through the same operations, casts and order as [`prologue`].
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn prologue_rows2(
    device: &mut Device,
    q: &QChunk,
    k: &KChunk,
    v: &CacheChunk,
    q_norm: &NormRows<Qh>,
    k_norm: &NormRows<Kh>,
    (q_cos, q_sin): (&AngleRows<Qh>, &AngleRows<Qh>),
    (k_cos, k_sin): (&AngleRows<Kh>, &AngleRows<Kh>),
    query: &mut QueryChunk,
    key: &mut KChunk,
    value: &mut CacheChunk,
) {
    v.view().to_hbm_view(&mut device.tdma, value.view_mut());
    // Keys: all rows in one pass.
    let kx: HeadsS<bf16, KS> = k.to_dm(&mut device.tdma);
    let kw: HeadsS<f32, KS> = k_norm.to_dm(&mut device.tdma);
    let kc: DmTensor<f32, Chip, Cl, KS, m![Rot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, KS, m![Rot]> = k_sin.to_dm(&mut device.tdma);
    let kh = norm_rotate_views(device, kx.view(), &kw, kc.view(), ks.view());
    kh.view().to_hbm_view(&mut device.tdma, key.view_mut());
    // Queries: 16 rows a pass.
    let qw: HeadsS<f32, QS> = q_norm.to_dm(&mut device.tdma);
    for pass in 0..Rows::SIZE / QPass::SIZE {
        let first = pass * QPass::SIZE;
        let qx: DmTensor<bf16, Chip, Cl, m![Rows = 16, Qh], m![Hd]> = q
            .view()
            .tile::<m![Rows], 16, m![Rows = 16 # Rows, Qh, Qg, Hd]>(first)
            .tile::<m![Qg], 1, m![Rows = 16 # Rows, Qh, Hd # 512]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: the pass's 16 rows in order, as QPass.
        let qx: HeadsS<bf16, QS> = unsafe { qx.reshape() };
        let qc: DmTensor<f32, Chip, Cl, m![Rows = 16, Qh], m![Rot]> = q_cos
            .view()
            .tile::<m![Rows], 16, m![Rows = 16 # Rows, Qh, Rot]>(first)
            .to_dm(&mut device.tdma);
        let qs: DmTensor<f32, Chip, Cl, m![Rows = 16, Qh], m![Rot]> = q_sin
            .view()
            .tile::<m![Rows], 16, m![Rows = 16 # Rows, Qh, Rot]>(first)
            .to_dm(&mut device.tdma);
        // SAFETY: as above.
        let qc: DmTensor<f32, Chip, Cl, QS, m![Rot]> = unsafe { qc.reshape() };
        let qs: DmTensor<f32, Chip, Cl, QS, m![Rot]> = unsafe { qs.reshape() };
        let qh = norm_rotate_views(device, qx.view(), &qw, qc.view(), qs.view());
        let scaled: HeadsS<f32, QS> = device
            .main
            .begin(qh.view())
            .fetch::<m![Hd / 8], m![Hd % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hd / 8], m![Hd % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hd / 4], m![Hd % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625)
            .vector_widen_concat::<m![Hd / 8], m![Hd % 8]>()
            .vector_final()
            .commit_trim::<m![Hd % 8]>()
            .commit();
        // SAFETY: as above.
        let scaled: DmTensor<f32, Chip, Cl, m![Rows = 16, Qh], m![Hd]> =
            unsafe { scaled.reshape() };
        scaled.view().to_hbm_view(
            &mut device.tdma,
            query
                .view_mut()
                .tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, Qh, Hd]>(first),
        );
    }
}
