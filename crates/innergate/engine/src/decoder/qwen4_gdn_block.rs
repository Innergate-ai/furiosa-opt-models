//! Qwen4's gated delta-net recurrence, 32 tokens at a time (innergate, 2026-12-23).
//!
//! `delta_r = b_r (v_r - g_r S_r^T k_r)`, `o_r = g_r S_r^T q_r + (k_r . q_r) delta_r`,
//! `S_{r+1} = g_r S_r + k_r (x) delta_r` is linear in the state `S_0` and the values once q, k, g and b are known.
//! With `p_r = g_0 .. g_r` and `t[r, j] = g_{j+1} .. g_r`:
//!
//! - `rhs_r = b_r (v_r - p_r S_0^T k_r)`, `delta = w rhs`, where `w` is the inverse of the unit lower triangular
//!   matrix with `b_r t[r, j] (k_r . k_j)` below the diagonal;
//! - `o_r = p_r S_0^T q_r + sum_{j <= r} t[r, j] (q_r . k_j) delta_j`;
//! - `S_32 = p_31 S_0 + sum_j t[31, j] k_j (x) delta_j`.
//!
//! [`gdn_block_coefs`] makes `w` and the other factors, which do not depend on the state; [`gdn_recur_blocks`]
//! applies them with no loop over tokens. No division: entries of `w` and `t` stay within [-1, 1]. In FP32 the
//! result is as close to FP64 as the loop's (4e-6 of the outputs' deviation).
use super::qwen4_gdn::{
    GRows, Gab, Kd, Kh, OutputChunkT, PGroup4, PreparedGateChunk, PreparedKeyChunk, PreparedValueChunk, State, Vc, Vg,
    Vr, output_chunk_group,
};
use furiosa_opt_std::prelude::*;

axes![J = 32, CRows = 68, Masks = 4, Side = 2, By8 = 4, Eq8 = 8, Ln8 = 8, Low8 = 4];
pub(crate) type Chip = m![1];
pub(crate) type Cl = m![Vg];
type Sl = m![Kh, Vc];
/// Coefficient slices: (key head, block, 8 rows of the block).
pub(crate) type GSl = m![Kh, PGroup4, GRows / 8];
/// A block's coefficients in one slice.
pub(crate) type BSl = m![Kh, PGroup4, 1 # 4];
pub(crate) type One = m![1 # 8];
pub(crate) type T<S, E> = DmTensor<f32, Chip, Cl, S, E>;
pub(crate) type V<S, E> = VrfTensor<f32, Chip, Cl, S, E>;
pub(crate) type Square = m![GRows, J];

/// Four 32 x 32 tables: `j < r`, `j >= r`, `j <= r`, `j == r`, as 0 and 1.
pub type BlockMasks = HbmTensor<f32, Chip, m![Masks, GRows, J]>;
/// A chunk's factors, by 32-row block and value head: rows 0..32 `w`, 32..64 the outputs' `t (q . k)`, then
/// `p`, `b` and `t[31]`.
pub type BlockCoefs = HbmTensor<f32, Chip, m![PGroup4, Vg, Kh, CRows, J]>;
pub(crate) const P_ROW: usize = 64;
pub(crate) const B_ROW: usize = 65;
pub(crate) const E_ROW: usize = 66;

/// The host's [`BlockMasks`].
pub fn block_masks() -> Vec<f32> {
    let at = |f: fn(usize, usize) -> bool| (0..32).flat_map(move |r| (0..32).map(move |j| f32::from(f(r, j))));
    at(|r, j| j < r)
        .chain(at(|r, j| j >= r))
        .chain(at(|r, j| j <= r))
        .chain(at(|r, j| j == r))
        .collect()
}

pub(crate) fn square_vrf(device: &mut Device, x: &T<BSl, Square>) -> V<BSl, Square> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .to_vrf()
}

pub(crate) fn mask(device: &mut Device, masks: &T<BSl, m![Masks, GRows, J]>, which: usize) -> V<BSl, Square> {
    device
        .sub
        .begin(masks.view().tile::<m![Masks], 1, m![1 # 4, GRows, J]>(which))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .to_vrf()
}

/// The 8 x 8 unit table of [`BlockMasks`].
pub(crate) fn unit8<S: M>(device: &mut Device, masks: &BlockMasks) -> T<S, m![Eq8, Ln8]> {
    // SAFETY: 32 rows and columns split into eights.
    let m: HbmTensorView<'_, f32, Chip, m![Masks, By8, Eq8, Low8, Ln8]> = unsafe { masks.view().reshape() };
    m.tile::<m![Masks], 1, m![1 # 4, By8, Eq8, Low8, Ln8]>(3)
        .tile::<m![By8], 1, m![1 # 4, 1 # 4, Eq8, Low8, Ln8]>(0)
        .tile::<m![Low8], 1, m![1 # 4, 1 # 4, Eq8, 1 # 4, Ln8]>(0)
        .to_dm(&mut device.tdma)
}

/// 32 scalars, each in lane 0 of a flit, packed into 4 flits: every scalar weighs its row of the
/// unit table (the transpose engine packs only two FP32 values).
pub(crate) fn pack<S: M>(
    device: &mut Device,
    unit: &T<S, m![Eq8, Ln8]>,
    x: &V<S, m![By8, Eq8, { One }]>,
) -> T<S, m![GRows]> {
    let packed: T<S, m![By8, Ln8]> = device
        .main
        .begin(unit.view())
        .fetch::<m![By8, Eq8], m![Ln8]>()
        .collect::<m![By8, Eq8], m![Ln8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![By8, Eq8, Ln8 / 4], m![Ln8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Eq8, m![By8, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![By8], m![Ln8]>()
        .vector_final()
        .commit_trim::<m![Ln8]>()
        .commit();
    // SAFETY: 4 x 8 rows in order.
    unsafe { packed.reshape() }
}

/// Lane `which` of every row's gate pair, packed.
pub(crate) fn gate_lane(
    device: &mut Device,
    unit: &T<BSl, m![Eq8, Ln8]>,
    pairs: &T<BSl, m![GRows, Gab]>,
    which: usize,
) -> T<BSl, m![GRows]> {
    // SAFETY: rows by another name.
    let pairs: DmTensorView<'_, f32, Chip, Cl, BSl, m![By8, Eq8, Gab]> = unsafe { pairs.view().reshape() };
    let x: V<BSl, m![By8, Eq8, { One }]> = device
        .sub
        .begin(pairs.tile::<m![Gab], 1, m![By8, Eq8, 1 # 8]>(which))
        .fetch::<m![By8, Eq8], One>()
        .collect::<m![By8, Eq8], One>()
        .to_vrf();
    pack(device, unit, &x)
}

pub(crate) fn rows_vrf<S: M>(device: &mut Device, x: &T<S, m![GRows]>) -> V<S, m![GRows]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![GRows / 8], m![GRows % 8]>()
        .collect::<m![GRows / 8], m![GRows % 8]>()
        .to_vrf()
}

/// The dots of a slice's 8 rows with its block's 32 keys, gathered into one slice a block.
fn gram(device: &mut Device, unit: &T<GSl, m![Eq8, Ln8]>, rows: &T<GSl, m![GRows % 8, Kd]>, keys: &T<GSl, m![J, Kd]>) -> T<BSl, Square> {
    let rows: V<GSl, m![GRows % 8, Kd]> = device
        .sub
        .begin(rows.view())
        .fetch::<m![GRows % 8, Kd / 8], m![Kd % 8]>()
        .collect::<m![GRows % 8, Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let dots: T<GSl, m![GRows % 8, J, { One }]> = device
        .main
        .begin(keys.view())
        .fetch::<m![GRows % 8, J, Kd / 8], m![Kd % 8]>()
        .collect::<m![GRows % 8, J, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows % 8, J, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rows)
        .vector_intra_slice_reduce::<Kd, m![GRows % 8, J], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    drop(rows);
    // SAFETY: the columns split into eights.
    let dots: T<GSl, m![GRows % 8, By8, Eq8, { One }]> = unsafe { dots.reshape() };
    let dots: V<GSl, m![GRows % 8, By8, Eq8, { One }]> = device
        .sub
        .begin(dots.view())
        .fetch::<m![GRows % 8, By8, Eq8], One>()
        .collect::<m![GRows % 8, By8, Eq8], One>()
        .to_vrf();
    let part: T<GSl, m![GRows % 8, By8, Ln8]> = device
        .main
        .begin(unit.view())
        .fetch::<m![GRows % 8, By8, Eq8], m![Ln8]>()
        .collect::<m![GRows % 8, By8, Eq8], m![Ln8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows % 8, By8, Eq8, Ln8 / 4], m![Ln8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &dots)
        .vector_intra_slice_reduce::<Eq8, m![GRows % 8, By8, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![GRows % 8, By8], m![Ln8]>()
        .vector_final()
        .commit_trim::<m![Ln8]>()
        .commit();
    // SAFETY: 4 x 8 columns in order.
    let part: T<GSl, m![GRows % 8, J]> = unsafe { part.reshape() };
    let mut out: T<BSl, Square> = DmTensor::new();
    part.view().to_dm_view(&mut device.tdma, out.view_mut());
    out
}

/// The state-independent factors of a chunk's four blocks.
#[device(chip = 1)]
pub fn gdn_block_coefs(
    device: &mut Device,
    query: &PreparedKeyChunk,
    key: &PreparedKeyChunk,
    gates: &PreparedGateChunk,
    masks: &BlockMasks,
    out: &mut BlockCoefs,
) {
    let pairs: T<BSl, m![GRows, Gab]> = gates.to_dm(&mut device.tdma);
    let unit_g: T<GSl, m![Eq8, Ln8]> = unit8(device, masks);
    let unit_b: T<BSl, m![Eq8, Ln8]> = unit8(device, masks);
    let masks: T<BSl, m![Masks, GRows, J]> = masks.to_dm(&mut device.tdma);
    let k8: T<GSl, m![GRows % 8, Kd]> = key.to_dm(&mut device.tdma);
    let q8: T<GSl, m![GRows % 8, Kd]> = query.to_dm(&mut device.tdma);
    // SAFETY: only the row axis's name changes.
    let keys: HbmTensorView<'_, f32, Chip, m![PGroup4, Vg, Kh, J, Kd]> = unsafe { key.view().reshape() };
    let keys: T<GSl, m![J, Kd]> = keys.to_dm(&mut device.tdma);

    let g = gate_lane(device, &unit_b, &pairs, 0);
    let b = gate_lane(device, &unit_b, &pairs, 1);
    // `step[r, j]`: `g_r` below the diagonal, 1 elsewhere.
    let gv = rows_vrf(device, &g);
    let above = mask(device, &masks, 1);
    let step: T<BSl, Square> = device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # 4, GRows, J]>(0))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gv)
        .vector_fp_binary(FpBinaryOp::AddF, &above)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(gv);
    drop(above);
    let mut coefs: T<BSl, m![CRows, J]> = DmTensor::new();
    // `t[r] = t[r - 1] step[r]`: row 0 is all ones.
    let mut t: T<BSl, Square> = DmTensor::new();
    device
        .main
        .begin(step.view().tile::<m![GRows], 1, m![1 # 32, J]>(0))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(t.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, J]>(0));
    for r in 1..32 {
        let before: V<BSl, m![J]> = device
            .sub
            .begin(t.view().tile::<m![GRows], 1, m![1 # 32, J]>(r - 1))
            .fetch::<m![J / 8], m![J % 8]>()
            .collect::<m![J / 8], m![J % 8]>()
            .to_vrf();
        device
            .main
            .begin(step.view().tile::<m![GRows], 1, m![1 # 32, J]>(r))
            .fetch::<m![J / 8], m![J % 8]>()
            .collect::<m![J / 8], m![J % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J / 4], m![J % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &before)
            .vector_widen_concat::<m![J / 8], m![J % 8]>()
            .vector_final()
            .commit_trim::<m![J % 8]>()
            .commit_view(t.view_mut().tile::<m![GRows], 1, m![1 #{!} 32, J]>(r));
    }
    let kk = gram(device, &unit_g, &k8, &keys);
    let qk = gram(device, &unit_g, &q8, &keys);
    let tv = square_vrf(device, &t);
    // The outputs' factors.
    let upto = mask(device, &masks, 2);
    device
        .main
        .begin(qk.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &upto)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit_view(square_mut(&mut coefs, 32));
    drop(upto);
    // The triangular matrix: `-b_r t[r, j] (k_r . k_j)` below the diagonal, ones on it.
    let bv = rows_vrf(device, &b);
    let scaled: T<BSl, Square> = device
        .main
        .begin(kk.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &bv)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(tv);
    drop(bv);
    let below = mask(device, &masks, 0);
    let unit = mask(device, &masks, 3);
    let lower: T<BSl, Square> = device
        .main
        .begin(scaled.view())
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &below)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &unit)
        .vector_widen_concat::<m![GRows, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(below);
    drop(unit);
    // Its inverse by rows: row r starts as the unit row, which the diagonal's one picks up.
    device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # 4, GRows, J]>(3))
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(square_mut(&mut coefs, 0));
    for r in 1..32 {
        let row: V<BSl, m![GRows]> = device
            .sub
            // SAFETY: a row's 32 columns, named as the rows they weigh.
            .begin(unsafe { lower.view().reshape::<Chip, Cl, BSl, m![J, GRows]>() }.tile::<m![J], 1, m![1 # 32, GRows]>(r))
            .fetch::<m![GRows / 8], m![GRows % 8]>()
            .collect::<m![GRows / 8], m![GRows % 8]>()
            .to_vrf();
        let inverse: T<BSl, m![J]> = device
            .main
            .begin(square(&coefs, 0))
            .fetch::<m![GRows, J / 8], m![J % 8]>()
            .collect::<m![GRows, J / 8], m![J % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![GRows, J / 4], m![J % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &row)
            .vector_intra_slice_reduce::<GRows, m![J / 4], m![J % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![J / 8], m![J % 8]>()
            .vector_final()
            .commit_trim::<m![J % 8]>()
            .commit();
        device
            .main
            .begin(inverse.view())
            .fetch::<m![J / 8], m![J % 8]>()
            .collect::<m![J / 8], m![J % 8]>()
            .commit_trim::<m![J % 8]>()
            .commit_view(coefs.view_mut().tile::<m![CRows], 1, m![1 #{!} 68, J]>(r));
    }
    // `p_r = g_0 t[r, 0]`.
    let g0: V<BSl, One> = device
        .sub
        .begin(g.view().tile::<m![GRows], 1, m![1 # 32]>(0))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    // SAFETY: rows by another name.
    let firsts: DmTensorView<'_, f32, Chip, Cl, BSl, m![By8, Eq8, J]> = unsafe { t.view().reshape() };
    let firsts: V<BSl, m![By8, Eq8, { One }]> = device
        .sub
        .begin(firsts.tile::<m![J], 1, m![By8, Eq8, 1 # 32]>(0))
        .fetch::<m![By8, Eq8], One>()
        .collect::<m![By8, Eq8], One>()
        .to_vrf();
    let firsts = pack(device, &unit_b, &firsts);
    let p: T<BSl, m![GRows]> = device
        .main
        .begin(firsts.view())
        .fetch::<m![GRows / 8], m![GRows % 8]>()
        .collect::<m![GRows / 8], m![GRows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows / 4], m![GRows % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g0)
        .vector_widen_concat::<m![GRows / 8], m![GRows % 8]>()
        .vector_final()
        .commit_trim::<m![GRows % 8]>()
        .commit();
    copy_row(device, p.view(), &mut coefs, P_ROW);
    copy_row(device, b.view(), &mut coefs, B_ROW);
    device
        .main
        .begin(t.view().tile::<m![GRows], 1, m![1 # 32, J]>(31))
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRows], 1, m![1 #{!} 68, J]>(E_ROW));
    coefs.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

pub(crate) fn square(coefs: &T<BSl, m![CRows, J]>, at: usize) -> DmTensorView<'_, f32, Chip, Cl, BSl, m![GRows # 68, J]> {
    let rows = coefs.view().tile::<m![CRows], 32, m![CRows = 32 # 68, J]>(at);
    // SAFETY: the tile's 32 rows by another name.
    unsafe { rows.reshape() }
}

pub(crate) fn square_mut(coefs: &mut T<BSl, m![CRows, J]>, at: usize) -> DmTensorViewMut<'_, f32, Chip, Cl, BSl, m![GRows #{!} 68, J]> {
    let rows = coefs.view_mut().tile::<m![CRows], 32, m![CRows = 32 #{!} 68, J]>(at);
    // SAFETY: as above.
    unsafe { rows.reshape() }
}

pub(crate) fn copy_row(
    device: &mut Device,
    x: DmTensorView<'_, f32, Chip, Cl, BSl, m![GRows]>,
    coefs: &mut T<BSl, m![CRows, J]>,
    row: usize,
) {
    // SAFETY: 32 values by another name.
    let x: DmTensorView<'_, f32, Chip, Cl, BSl, m![J]> = unsafe { x.reshape() };
    device
        .main
        .begin(x)
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRows], 1, m![1 #{!} 68, J]>(row));
}

pub(crate) type Rows8 = T<Sl, m![GRows, Vr]>;

/// `S^T x` of a block's 32 rows, 16 at a time (8 KB of operands).
pub(crate) fn project_state(device: &mut Device, s: &T<Sl, m![Kd, Vr]>, x: &T<Sl, m![GRows, Kd]>) -> Rows8 {
    let mut out: Rows8 = DmTensor::new();
    let mut one = |half: usize| {
        let v: V<Sl, m![GRows % 16, Kd]> = device
            .sub
            .begin(x.view().tile::<m![GRows / 16], 1, m![1 # 2, GRows % 16, Kd]>(half))
            .fetch::<m![GRows % 16, Kd / 8], m![Kd % 8]>()
            .collect::<m![GRows % 16, Kd / 8], m![Kd % 8]>()
            .to_vrf();
        device
            .main
            .begin(s.view())
            .fetch::<m![GRows % 16, Kd], m![Vr]>()
            .collect::<m![GRows % 16, Kd], m![Vr]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![GRows % 16, Kd, Vr / 4], m![Vr % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v)
            .vector_intra_slice_reduce::<Kd, m![GRows % 16, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![GRows % 16], m![Vr]>()
            .vector_final()
            .commit_trim::<m![Vr]>()
            .commit_view(out.view_mut().tile::<m![GRows / 16], 1, m![1 #{!} 2, GRows % 16, Vr]>(half));
    };
    one(0);
    one(1);
    out
}

/// `m x` for a block's 32 x 32 factors at rows `at..at + 32` of `coefs`.
pub(crate) fn mix_rows(device: &mut Device, coefs: &T<Sl, m![CRows, J]>, at: usize, x: &T<Sl, m![J, Vr]>) -> Rows8 {
    let rows = coefs.view().tile::<m![CRows], 32, m![CRows = 32 # 68, J]>(at);
    // SAFETY: the tile's 32 rows by another name.
    let rows: DmTensorView<'_, f32, Chip, Cl, Sl, m![GRows # 68, J]> = unsafe { rows.reshape() };
    let m: V<Sl, Square> = device
        .sub
        .begin(rows)
        .fetch::<m![GRows, J / 8], m![J % 8]>()
        .collect::<m![GRows, J / 8], m![J % 8]>()
        .to_vrf();
    device
        .main
        .begin(x.view())
        .fetch::<m![GRows, J], m![Vr]>()
        .collect::<m![GRows, J], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, J, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m)
        .vector_intra_slice_reduce::<J, m![GRows, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

pub(crate) fn coef_row(device: &mut Device, coefs: &T<Sl, m![CRows, J]>, row: usize) -> V<Sl, m![GRows]> {
    let x = coefs.view().tile::<m![CRows], 1, m![1 # 68, J]>(row);
    // SAFETY: 32 values by another name.
    let x: DmTensorView<'_, f32, Chip, Cl, Sl, m![1 # 68, GRows]> = unsafe { x.reshape() };
    device
        .sub
        .begin(x)
        .fetch::<m![GRows / 8], m![GRows % 8]>()
        .collect::<m![GRows / 8], m![GRows % 8]>()
        .to_vrf()
}

pub(crate) fn values_vrf(device: &mut Device, x: &Rows8) -> V<Sl, m![GRows, Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .to_vrf()
}

struct Block {
    q: T<Sl, m![GRows, Kd]>,
    k: T<Sl, m![GRows, Kd]>,
    v: Rows8,
    coefs: T<Sl, m![CRows, J]>,
}

type Inputs<'a> = (&'a PreparedKeyChunk, &'a PreparedKeyChunk, &'a PreparedValueChunk, &'a BlockCoefs);

impl Block {
    fn new() -> Self {
        Self { q: DmTensor::new(), k: DmTensor::new(), v: DmTensor::new(), coefs: DmTensor::new() }
    }

    /// Issues load `piece` of 4 of a block. The controller holds one waiting transfer; a second blocks the
    /// launches behind it, so [`run_block`] issues them one at a time ahead of its long passes.
    fn load(&mut self, device: &mut Device, (query, key, value, coefs): Inputs<'_>, block: usize, piece: usize) {
        match piece {
            0 => query
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => key
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, GRows, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            2 => coefs
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Vg, Kh, CRows, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            _ => value
                .view()
                .tile::<m![PGroup4], 1, m![1 # 4, Kh, Vg, Vc, GRows, Vr]>(block)
                .to_dm_view(&mut device.tdma, self.v.view_mut()),
        }
    }
}

/// A block's outputs, and the state after it.
fn run_block(
    device: &mut Device,
    s: T<Sl, m![Kd, Vr]>,
    block: &Block,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> (T<Sl, m![Kd, Vr]>, DmTensor<bf16, Chip, Cl, Sl, m![GRows, Vr]>) {
    let Block { q, k, v, coefs } = block;
    prefetch(device, 0);
    let sk = project_state(device, &s, k);
    prefetch(device, 1);
    let sq = project_state(device, &s, q);
    let p = coef_row(device, coefs, P_ROW);
    let b = coef_row(device, coefs, B_ROW);
    let vv = values_vrf(device, v);
    let rhs: Rows8 = device
        .main
        .begin(sk.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &vv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &b)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(vv);
    drop(b);
    // SAFETY: rows by another name.
    let rhs: T<Sl, m![J, Vr]> = unsafe { rhs.reshape() };
    prefetch(device, 2);
    let delta = mix_rows(device, coefs, 0, &rhs);
    let e = coef_row(device, coefs, E_ROW);
    let scaled: Rows8 = device
        .main
        .begin(delta.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &e)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(e);
    // SAFETY: as above.
    let delta: T<Sl, m![J, Vr]> = unsafe { delta.reshape() };
    let mixed = mix_rows(device, coefs, 32, &delta);
    let mixed = values_vrf(device, &mixed);
    let outs = device
        .main
        .begin(sq.view())
        .fetch::<m![GRows], m![Vr]>()
        .collect::<m![GRows], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GRows, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary(FpBinaryOp::AddF, &mixed)
        .vector_widen_concat::<m![GRows], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(p);
    drop(mixed);
    // The state's new part, half of the key axis at a time.
    prefetch(device, 3);
    let mut rank: T<Sl, m![Kd, Vr]> = DmTensor::new();
    let mut one = |half: usize| {
        let kv: V<Sl, m![GRows, Kd % 64]> = device
            .sub
            .begin(k.view().tile::<m![Kd / 64], 1, m![GRows, 1 # 2, Kd % 64]>(half))
            .fetch::<m![GRows, Kd % 64 / 8], m![Kd % 8]>()
            .collect::<m![GRows, Kd % 64 / 8], m![Kd % 8]>()
            .to_vrf();
        device
            .main
            .begin(scaled.view())
            .fetch::<m![Kd % 64, GRows], m![Vr]>()
            .collect::<m![Kd % 64, GRows], m![Vr]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Kd % 64, GRows, Vr / 4], m![Vr % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kv)
            .vector_intra_slice_reduce::<GRows, m![Kd % 64, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Kd % 64], m![Vr]>()
            .vector_final()
            .commit_trim::<m![Vr]>()
            .commit_view(rank.view_mut().tile::<m![Kd / 64], 1, m![1 #{!} 2, Kd % 64, Vr]>(half));
    };
    one(0);
    one(1);
    let last: V<Sl, One> = device
        .sub
        .begin(coefs.view().tile::<m![CRows], 1, m![1 # 68, J]>(P_ROW).tile::<m![J], 1, m![1 # 68, 1 # 32]>(31))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf();
    let s = device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(s.view(), rank.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &last, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    (s, outs)
}

/// The recurrence of a chunk's 128 rows in four blocks.
#[device(chip = 1)]
pub fn gdn_recur_blocks(
    device: &mut Device,
    state: &mut State,
    query: &PreparedKeyChunk,
    key: &PreparedKeyChunk,
    value: &PreparedValueChunk,
    coefs: &BlockCoefs,
    out: &mut OutputChunkT,
) {
    let inputs = (query, key, value, coefs);
    let mut s: T<Sl, m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = Block::new();
    cur.load(device, inputs, 0, 3);
    cur.load(device, inputs, 0, 2);
    cur.load(device, inputs, 0, 1);
    cur.load(device, inputs, 0, 0);
    #[unroll]
    for block in 0..3 {
        let mut next = Block::new();
        let (after, outs) = run_block(device, s, &cur, |device, piece| next.load(device, inputs, block + 1, piece));
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, output_chunk_group(out, block));
        cur = next;
    }
    let (after, outs) = run_block(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, output_chunk_group(out, 3));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}
