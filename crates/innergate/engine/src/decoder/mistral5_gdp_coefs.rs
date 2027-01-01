//! NemoChonk (Mistral 5)'s gated delta-product block coefficients, 128 tokens of two prompts in
//! one launch (innergate, 2026-12-29): the state-independent factors [`super::mistral5_gdp_flat`]
//! and [`super::mistral5_gdp16`] step through, one block's 8 tokens' 24 sub-steps at a time.
//!
//! The algebra is [`super::qwen4_gdn_block::gdn_block_coefs`]'s over 24 sub-steps instead of 32
//! tokens: a token has three sub-steps (keys k0 k1 k2, values v0 v1 v2, betas b0 b1 b2), a
//! sub-step's decay `G[r] = g[r / 3]` when `r % 3 == 0` and 1 otherwise, and only after a token's
//! third sub-step is there an output. With `p[r] = G[0] .. G[r]` and `T[r][j] = G[j + 1] .. G[r]`:
//!
//! - `L[r][j] = b[r] T[r][j] (k_r . k_j)` below the diagonal; `W = inverse(I + L)`, unit diagonal;
//! - `rhs[r] = b[r] (v[r] - p[r] S^T k_r)`, `delta = W rhs`;
//! - `o[t] = p[3t + 2] S^T q_t + sum_j X[t][j] delta[j]`, `X[t][j] = T[3t + 2][j] (q_t . k_j)` for
//!   `j <= 3t + 2`;
//! - `S_new = p[23] S + sum_j T[23][j] k_j (x) delta[j]`.
//!
//! This kernel fills all 36 rows of [`BlockCoefs`]: rows 0..24 `W`, 24..32 `X`, then `p`, `b`,
//! `T[23]` and `p[3t + 2]` (the tokens' factors, 8 values). Everything is FP32 on the vector
//! engine, as the algebra's simulation checked.
//!
//! Layout: the coefficients do not depend on `Vc`, so the 8 value-chunk slices are free and each
//! slice takes two of the 16 blocks: cluster = the head group within its 12 (`Hg`, as
//! [`super::mistral5_gdp16`]), slice = (user beside the user `Two`, head within its cluster
//! `Hh % 12` in the room of 16, block pair `Blk / 2`), 2 x 16 x 8 = 256 slices a cluster. The two
//! blocks ride every pass's TIME axis, so one pass serves both; `J = 24`, a multiple of 3, never
//! takes a slice axis. Keys and queries are the same for a head's 8 value chunks and load once a
//! head, the two blocks' `J x Kd` and `Tok x Kd` runs a slice, 24 KB and 8 KB.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp16::{Chip, Cl, Two};
use furiosa_opt_std::prelude::*;

axes![Blk = 16, J = 24, Tok = 8, CRow = 36, Few = 4, Masks = 6, Blk2 = 2, By8 = 3, Eq8 = 8, Ln8 = 8, Jr = 24, Low = 3, Copy = 16, Ring = 16];

pub(crate) type Sl = m![Two, Hh # 16, Blk / 2];
pub(crate) type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
pub(crate) type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type One = m![1 # 8];

/// One user's state, every slice's `[Kd, Vr]` in turn.
pub type PairState = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Kd, Vr]>;
/// A block pair's 24 keys a slice, `[Blk2, J, Kd]` of the two blocks it serves.
pub type BlockKeys = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, J, Kd]>;
/// The pair's 8 queries a token, as the keys'.
pub type BlockQueries = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Tok, Kd]>;
/// The pair's values, every value chunk's `[Blk2, J, Vr]`.
pub type BlockValues = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, J, Vr]>;
/// The pair's gates: row 0 `G[r]`, row 1 `b[r]`, rows 2 and 3 zero.
pub type BlockGates = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Few, J]>;
/// The pair's coefficients: rows 0..24 `W`, 24..32 `X`, 32 `p`, 33 `b`, 34 `T[23]`, 35 `p[3t + 2]`
/// in its first 8 values and zeros after.
pub type BlockCoefs = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, CRow, J]>;
/// The pair's outputs, every value chunk's `[Blk2, Tok, Vr]`.
pub type BlockOut = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, Tok, Vr]>;
/// Six 24 x 24 tables: `j < r`, `j >= r`, `j <= 3t + 2` (8 token rows, zeros after), `j == r`,
/// the 8 x 8 unit in its top left corner, and zeros. The row axis is the sub-step `Jr`, as the
/// T matrix's.
pub type BlockMasks = HbmTensor<f32, Chip, m![Masks, Jr, J]>;

const W_ROW: usize = 0;
const X_ROW: usize = 24;
const P_ROW: usize = 32;
const B_ROW: usize = 33;
const E_ROW: usize = 34;
const PT_ROW: usize = 35;

/// The host's [`BlockMasks`].
pub fn block_masks() -> Vec<f32> {
    let n = J::SIZE;
    let table = |f: fn(usize, usize) -> bool| {
        (0..n)
            .flat_map(move |r| (0..n).map(move |j| f32::from(f(r, j))))
            .collect::<Vec<f32>>()
    };
    let mut v = table(|r, j| j < r);
    v.extend(table(|r, j| j >= r));
    // `j <= 3t + 2` over the 8 token rows, zeros after.
    v.extend((0..n).flat_map(|r| (0..n).map(move |j| f32::from(r < Tok::SIZE && j <= 3 * r + 2))));
    v.extend(table(|r, j| j == r));
    // The 8 x 8 unit, zeros after its corner.
    v.extend((0..n).flat_map(|r| (0..n).map(move |j| f32::from(r < Eq8::SIZE && j < Eq8::SIZE && j == r))));
    v.extend(std::iter::repeat_n(0.0, n * n));
    v
}

/// The 8 x 8 unit table, the masks' fifth table's top left corner.
fn unit8(device: &mut Device, masks: &BlockMasks) -> Dm<m![Eq8, Ln8]> {
    // SAFETY: rows and columns split into threes of eights.
    let m: HbmTensorView<'_, f32, Chip, m![Masks, By8, Eq8, Low, Ln8]> = unsafe { masks.view().reshape() };
    m.tile::<m![Masks], 1, m![1 # Masks, By8, Eq8, Low, Ln8]>(4)
        .tile::<m![By8], 1, m![1 # Masks, 1 # By8, Eq8, Low, Ln8]>(0)
        .tile::<m![Low], 1, m![1 # Masks, 1 # By8, Eq8, 1 # Low, Ln8]>(0)
        .to_dm(&mut device.tdma)
}

/// The tables in every slice: a sixteenth a slice, sixteen copies of each, then one pass through the switch. Written
/// whole to every slice by the load they took 32,679 cycles.
fn tables(device: &mut Device, masks: &BlockMasks) -> Dm<m![Masks, Jr, J]> {
    let rows: DmTensor<f32, Chip, Cl, m![Copy, Masks / 3, Jr / 3], m![Masks % 3, Jr % 3, J]> =
        masks.to_dm(&mut device.tdma);
    let whole: DmTensor<f32, Chip, Cl, m![Copy, Ring], m![Masks, Jr, J]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Masks % 3, Jr % 3, J / 8], m![J % 8]>()
        .switch::<m![Copy, Ring], m![Masks % 3, Jr % 3, J / 8, Masks / 3, Jr / 3]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Masks % 3, Jr % 3, J / 8, Masks / 3, Jr / 3], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit();
    // SAFETY: every slice holds the same tables, whatever its name.
    unsafe { whole.reshape() }
}

/// A mask table whole into the VRF: `[Jr, J]`.
fn mask_vrf(device: &mut Device, masks: &Dm<m![Masks, Jr, J]>, which: usize) -> Vrf<m![Jr, J]> {
    device
        .sub
        .begin(masks.view().tile::<m![Masks], 1, m![1 # Masks, Jr, J]>(which))
        .fetch::<m![Jr, J / 8], m![J % 8]>()
        .collect::<m![Jr, J / 8], m![J % 8]>()
        .to_vrf()
}

/// One gate row (`which` of [`Few`]) into the VRF as `[Blk2, Jr]`: the gates' last axis is the
/// sub-step, read as `J` and relabelled `Jr` to line up with the T matrix's rows.
fn gate_row(device: &mut Device, gates: &Dm<m![Blk2, Few, J]>, which: usize) -> Vrf<m![Blk2, Jr]> {
    let x: Vrf<m![Blk2, J]> = device
        .sub
        .begin(gates.view().tile::<m![Few], 1, m![Blk2, 1 # Few, J]>(which))
        .fetch::<m![Blk2, J / 8], m![J % 8]>()
        .collect::<m![Blk2, J / 8], m![J % 8]>()
        .to_vrf();
    // SAFETY: J = Jr, the sub-step by another name.
    unsafe { x.reshape::<Chip, Cl, Sl, m![Blk2, Jr]>() }
}

/// The pair's keys' dots with `rows`' 8 rows a block: the contraction's scattered `[Blk2, Tok, J,
/// One]`, one value in lane 0 of a flit. `rows` is `[Blk2, Tok, Kd]` (a key chunk of `kk`, or the
/// queries of `qk`); the streamed keys are `[Blk2, J, Kd]`, broadcast over the 8 rows.
fn gram8(device: &mut Device, keys: &Dm<m![Blk2, J, Kd]>, rows: &Vrf<m![Blk2, Tok, Kd]>) -> Dm<m![Blk2, Tok, J, { One }]> {
    device
        .main
        .begin(keys.view())
        .fetch::<m![Blk2, Tok, J, Kd / 8], m![Kd % 8]>()
        .collect::<m![Blk2, Tok, J, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Tok, J, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), rows)
        .vector_intra_slice_reduce::<Kd, m![Blk2, Tok, J], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The scattered dots packed into the dense `[Blk2, Tok, J]`, a block at a time (a block's dots
/// are 6 KB of VRF; both together would be 12).
fn pack8(device: &mut Device, unit: &Dm<m![Eq8, Ln8]>, dots: &Dm<m![Blk2, Tok, J, { One }]>) -> Dm<m![Blk2, Tok, J]> {
    let mut out: Dm<m![Blk2, Tok, J]> = DmTensor::new();
    for b in 0..Blk2::SIZE {
        // SAFETY: the block's columns split into By8 x Eq8.
        let dots_r: DmTensorView<'_, f32, Chip, Cl, Sl, m![1 # Blk2, Tok, By8, Eq8, { One }]> =
            unsafe { dots.view().tile::<m![Blk2], 1, m![1 # Blk2, Tok, J, { One }]>(b).reshape() };
        let dots_b: Vrf<m![Tok, By8, Eq8, { One }]> = device
            .sub
            .begin(dots_r)
            .fetch::<m![Tok, By8, Eq8], One>()
            .collect::<m![Tok, By8, Eq8], One>()
            .to_vrf();
        let part: Dm<m![Tok, By8, Ln8]> = device
            .main
            .begin(unit.view())
            .fetch::<m![Tok, By8, Eq8], m![Ln8]>()
            .collect::<m![Tok, By8, Eq8], m![Ln8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tok, By8, Eq8, Ln8 / 4], m![Ln8 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &dots_b)
            .vector_intra_slice_reduce::<Eq8, m![Tok, By8, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Tok, By8], m![Ln8]>()
            .vector_final()
            .commit_trim::<m![Ln8]>()
            .commit();
        // SAFETY: By8 x Ln8 columns in order.
        let part: Dm<m![Tok, J]> = unsafe { part.reshape() };
        part.view()
            .to_dm_view(&mut device.tdma, out.view_mut().tile::<m![Blk2], 1, m![1 #{!} Blk2, Tok, J]>(b));
    }
    out
}

/// The first column of `t` gathered: each of the `[Blk2, By8, Eq8]` scalars, in lane 0 of a flit,
/// packed by the unit table into `[Blk2, Jr]`.
fn pack_b(device: &mut Device, unit: &Dm<m![Eq8, Ln8]>, x: &Vrf<m![Blk2, By8, Eq8, { One }]>) -> Dm<m![Blk2, Jr]> {
    let packed: Dm<m![Blk2, By8, Ln8]> = device
        .main
        .begin(unit.view())
        .fetch::<m![Blk2, By8, Eq8], m![Ln8]>()
        .collect::<m![Blk2, By8, Eq8], m![Ln8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, By8, Eq8, Ln8 / 4], m![Ln8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Eq8, m![Blk2, By8, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Blk2, By8], m![Ln8]>()
        .vector_final()
        .commit_trim::<m![Ln8]>()
        .commit();
    // SAFETY: By8 x Ln8 = Jr, in order.
    unsafe { packed.reshape() }
}

/// The 8 tokens' `p[3t + 2]`, each a lane-0 scalar of the strided fetch, packed by the unit table
/// into the dense `[Blk2, Eq8]`.
fn pack_tok(device: &mut Device, unit: &Dm<m![Eq8, Ln8]>, x: &Vrf<m![Blk2, Eq8, { One }]>) -> Dm<m![Blk2, Eq8]> {
    let packed: Dm<m![Blk2, Ln8]> = device
        .main
        .begin(unit.view())
        .fetch::<m![Blk2, Eq8], m![Ln8]>()
        .collect::<m![Blk2, Eq8], m![Ln8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Eq8, Ln8 / 4], m![Ln8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Eq8, m![Blk2, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Blk2], m![Ln8]>()
        .vector_final()
        .commit_trim::<m![Ln8]>()
        .commit();
    // SAFETY: Ln8 = Eq8, 8 values by another name.
    unsafe { packed.reshape::<Chip, Cl, Sl, m![Blk2, Eq8]>() }
}

/// `x`'s `[Blk2, J]` row committed to `coefs`' row `row`.
fn copy_row(
    device: &mut Device,
    x: DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, J]>,
    coefs: &mut Dm<m![Blk2, CRow, J]>,
    row: usize,
) {
    device
        .main
        .begin(x)
        .fetch::<m![Blk2, J / 8], m![J % 8]>()
        .collect::<m![Blk2, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRow], 1, m![Blk2, 1 #{!} CRow, J]>(row));
}

/// `coefs`' W, rows 0..24, the row axis named `Jr` as the T matrix's.
fn w_view(coefs: &Dm<m![Blk2, CRow, J]>) -> DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, Jr # 36, J]> {
    // SAFETY: the tile's 24 rows by another name.
    unsafe { coefs.view().tile::<m![CRow], 24, m![Blk2, CRow = 24 # 36, J]>(0).reshape() }
}

/// [`w_view`] mutably, for the commits.
fn w_view_mut(coefs: &mut Dm<m![Blk2, CRow, J]>) -> DmTensorViewMut<'_, f32, Chip, Cl, Sl, m![Blk2, Jr #{!} 36, J]> {
    // SAFETY: as above.
    unsafe { coefs.view_mut().tile::<m![CRow], 24, m![Blk2, CRow = 24 #{!} 36, J]>(0).reshape() }
}

/// `coefs`' X, rows 24..32, the row axis named `Tok` as the queries' and `tv_tok`'s.
fn x_tile_mut(coefs: &mut Dm<m![Blk2, CRow, J]>) -> DmTensorViewMut<'_, f32, Chip, Cl, Sl, m![Blk2, Tok #{!} 36, J]> {
    // SAFETY: the tile's 8 rows by another name.
    unsafe { coefs.view_mut().tile::<m![CRow], 8, m![Blk2, CRow = 8 #{!} 36, J]>(X_ROW).reshape() }
}

/// The pair's 24 sub-steps' keys and queries, gates and masks in the DM.
struct Loaded {
    keys: Dm<m![Blk2, J, Kd]>,
    queries: Dm<m![Blk2, Tok, Kd]>,
    gates: Dm<m![Blk2, Few, J]>,
    masks: Dm<m![Masks, Jr, J]>,
    unit: Dm<m![Eq8, Ln8]>,
}

fn load(device: &mut Device, queries: &BlockQueries, keys: &BlockKeys, gates: &BlockGates, masks: &BlockMasks) -> Loaded {
    // SAFETY: Blk = Blk / 2 x Blk2. Without the name the load finds no `Blk2` in the source, and gives both blocks of a
    // slice the first one's values.
    let (keys, queries, gates) = unsafe {
        (
            keys.view().reshape::<Chip, m![Two, Hg, Hh, Blk / 2, Blk2, J, Kd]>(),
            queries.view().reshape::<Chip, m![Two, Hg, Hh, Blk / 2, Blk2, Tok, Kd]>(),
            gates.view().reshape::<Chip, m![Two, Hg, Hh, Blk / 2, Blk2, Few, J]>(),
        )
    };
    Loaded {
        keys: keys.to_dm(&mut device.tdma),
        queries: queries.to_dm(&mut device.tdma),
        gates: gates.to_dm(&mut device.tdma),
        masks: tables(device, masks),
        unit: unit8(device, masks),
    }
}

/// The state-independent factors of a block pair's 8 tokens: all 36 rows of `out`.
#[device(chip = 1)]
pub fn gdp_block_coefs(
    device: &mut Device,
    queries: &BlockQueries,
    keys: &BlockKeys,
    gates: &BlockGates,
    masks: &BlockMasks,
    out: &mut BlockCoefs,
) {
    let loaded = load(device, queries, keys, gates, masks);
    let Loaded { keys, queries, gates, masks, unit } = loaded;

    // `step[r, j]`: `G[r]` below the diagonal, 1 elsewhere.
    let gv = gate_row(device, &gates, 0);
    let above = mask_vrf(device, &masks, 1);
    let step: Dm<m![Blk2, Jr, J]> = device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # Masks, Jr, J]>(0))
        .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Jr, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gv)
        .vector_fp_binary(FpBinaryOp::AddF, &above)
        .vector_widen_concat::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(gv);
    drop(above);

    // `t[r] = t[r - 1] step[r]`: row 0 is all ones.
    let mut t: Dm<m![Blk2, Jr, J]> = DmTensor::new();
    device
        .main
        .begin(step.view().tile::<m![Jr], 1, m![Blk2, 1 # Jr, J]>(0))
        .fetch::<m![Blk2, J / 8], m![J % 8]>()
        .collect::<m![Blk2, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(t.view_mut().tile::<m![Jr], 1, m![Blk2, 1 #{!} Jr, J]>(0));
    for r in 1..Jr::SIZE {
        let before: Vrf<m![Blk2, J]> = device
            .sub
            .begin(t.view().tile::<m![Jr], 1, m![Blk2, 1 # Jr, J]>(r - 1))
            .fetch::<m![Blk2, J / 8], m![J % 8]>()
            .collect::<m![Blk2, J / 8], m![J % 8]>()
            .to_vrf();
        device
            .main
            .begin(step.view().tile::<m![Jr], 1, m![Blk2, 1 # Jr, J]>(r))
            .fetch::<m![Blk2, J / 8], m![J % 8]>()
            .collect::<m![Blk2, J / 8], m![J % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Blk2, J / 4], m![J % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &before)
            .vector_widen_concat::<m![Blk2, J / 8], m![J % 8]>()
            .vector_final()
            .commit_trim::<m![J % 8]>()
            .commit_view(t.view_mut().tile::<m![Jr], 1, m![Blk2, 1 #{!} Jr, J]>(r));
    }

    // `kk[r, j] = k_r . k_j`, 8 keys a chunk. The keys' J axis is seen as By8 groups of Tok keys,
    // so a chunk's rows carry the Tok axis the gram and the gather share; a chunk is 8 KB of VRF
    // with the two blocks.
    // SAFETY: J = By8 x Tok.
    let keys_g: DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, By8, Tok, Kd]> =
        unsafe { keys.view().reshape::<Chip, Cl, Sl, m![Blk2, By8, Tok, Kd]>() };
    let mut kk: Dm<m![Blk2, Jr, J]> = DmTensor::new();
    for g in 0..By8::SIZE {
        let rows: Vrf<m![Blk2, Tok, Kd]> = device
            .sub
            .begin(keys_g.tile::<m![By8], 1, m![Blk2, 1 # By8, Tok, Kd]>(g))
            .fetch::<m![Blk2, Tok, Kd / 8], m![Kd % 8]>()
            .collect::<m![Blk2, Tok, Kd / 8], m![Kd % 8]>()
            .to_vrf();
        let dots = gram8(device, &keys, &rows);
        drop(rows);
        let part = pack8(device, &unit, &dots);
        drop(dots);
        // SAFETY: Jr = By8 x Tok.
        part.view().to_dm_view(
            &mut device.tdma,
            unsafe { kk.view_mut().reshape::<Chip, Cl, Sl, m![Blk2, By8, Tok, J]>() }
                .tile::<m![By8], 1, m![Blk2, 1 #{!} By8, Tok, J]>(g),
        );
    }

    // `qk[t, j] = q_t . k_j`, the 8 queries a token.
    let rows: Vrf<m![Blk2, Tok, Kd]> = device
        .sub
        .begin(queries.view())
        .fetch::<m![Blk2, Tok, Kd / 8], m![Kd % 8]>()
        .collect::<m![Blk2, Tok, Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let dots = gram8(device, &keys, &rows);
    drop(rows);
    let qk = pack8(device, &unit, &dots);
    drop(dots);

    let mut coefs: Dm<m![Blk2, CRow, J]> = DmTensor::new();

    // `scaled[r, j] = b[r] T[r, j] (k_r . k_j)`.
    let tv: Vrf<m![Blk2, Jr, J]> = device
        .sub
        .begin(t.view())
        .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .to_vrf();
    let bv = gate_row(device, &gates, 1);
    let scaled: Dm<m![Blk2, Jr, J]> = device
        .main
        .begin(kk.view())
        .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Jr, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &bv)
        .vector_widen_concat::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(tv);
    drop(bv);

    // The triangular matrix: `-L` below the diagonal, ones on it, so its inverse by rows is `W`.
    let below = mask_vrf(device, &masks, 0);
    let unit_m = mask_vrf(device, &masks, 3);
    let lower: Dm<m![Blk2, Jr, J]> = device
        .main
        .begin(scaled.view())
        .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Jr, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &below)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &unit_m)
        .vector_widen_concat::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit();
    drop(below);
    drop(unit_m);

    // `W = lower^{-1}` by rows: row r starts as the unit row, which the diagonal's one picks up.
    device
        .main
        .begin(masks.view().tile::<m![Masks], 1, m![1 # Masks, Jr, J]>(3))
        .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(w_view_mut(&mut coefs));
    for r in 1..Jr::SIZE {
        let row: Vrf<m![Blk2, Jr]> = device
            .sub
            // SAFETY: a row's 24 columns, named as the rows they weigh.
            .begin(unsafe { lower.view().reshape::<Chip, Cl, Sl, m![Blk2, J, Jr]>() }
                .tile::<m![J], 1, m![Blk2, 1 # J, Jr]>(r))
            .fetch::<m![Blk2, Jr / 8], m![Jr % 8]>()
            .collect::<m![Blk2, Jr / 8], m![Jr % 8]>()
            .to_vrf();
        let inverse: Dm<m![Blk2, J]> = device
            .main
            .begin(w_view(&coefs))
            .fetch::<m![Blk2, Jr, J / 8], m![J % 8]>()
            .collect::<m![Blk2, Jr, J / 8], m![J % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Blk2, Jr, J / 4], m![J % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &row)
            .vector_intra_slice_reduce::<Jr, m![Blk2, J / 4], m![J % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Blk2, J / 8], m![J % 8]>()
            .vector_final()
            .commit_trim::<m![J % 8]>()
            .commit();
        device
            .main
            .begin(inverse.view())
            .fetch::<m![Blk2, J / 8], m![J % 8]>()
            .collect::<m![Blk2, J / 8], m![J % 8]>()
            .commit_trim::<m![J % 8]>()
            .commit_view(coefs.view_mut().tile::<m![CRow], 1, m![Blk2, 1 #{!} CRow, J]>(r));
    }

    // `X[t, j] = T[3t + 2, j] (q_t . k_j)` for `j <= 3t + 2`.
    // SAFETY: Jr = Tok x By8, the sub-step within a token.
    let t_tok: DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, Tok, By8, J]> =
        unsafe { t.view().reshape::<Chip, Cl, Sl, m![Blk2, Tok, By8, J]>() };
    let tv_tok: Vrf<m![Blk2, Tok, J]> = device
        .sub
        .begin(t_tok.tile::<m![By8], 1, m![Blk2, Tok, 1 # By8, J]>(2))
        .fetch::<m![Blk2, Tok, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Tok, J / 8], m![J % 8]>()
        .to_vrf();
    // SAFETY: Jr = By8 x Tok; group 0 is the 8 token rows of mask 2.
    let upto_v: DmTensorView<'_, f32, Chip, Cl, Sl, m![1 # Masks, By8, Tok, J]> = unsafe {
        masks
            .view()
            .tile::<m![Masks], 1, m![1 # Masks, Jr, J]>(2)
            .reshape::<Chip, Cl, Sl, m![1 # Masks, By8, Tok, J]>()
    };
    let upto: Vrf<m![Tok, J]> = device
        .sub
        .begin(upto_v.tile::<m![By8], 1, m![1 # Masks, 1 # By8, Tok, J]>(0))
        .fetch::<m![Tok, J / 8], m![J % 8]>()
        .collect::<m![Tok, J / 8], m![J % 8]>()
        .to_vrf();
    device
        .main
        .begin(qk.view())
        .fetch::<m![Blk2, Tok, J / 8], m![J % 8]>()
        .collect::<m![Blk2, Tok, J / 8], m![J % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Tok, J / 4], m![J % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tv_tok)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &upto)
        .vector_widen_concat::<m![Blk2, Tok, J / 8], m![J % 8]>()
        .vector_final()
        .commit_trim::<m![J % 8]>()
        .commit_view(x_tile_mut(&mut coefs));
    drop(tv_tok);
    drop(upto);

    // `p[r] = G[0] T[r, 0]`, the first column of `t` packed and scaled by `G[0]`.
    // SAFETY: Jr = By8 x Eq8.
    let t_col: DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, By8, Eq8, J]> =
        unsafe { t.view().reshape::<Chip, Cl, Sl, m![Blk2, By8, Eq8, J]>() };
    let firsts_v: Vrf<m![Blk2, By8, Eq8, { One }]> = device
        .sub
        .begin(t_col.tile::<m![J], 1, m![Blk2, By8, Eq8, 1 # J]>(0))
        .fetch::<m![Blk2, By8, Eq8], One>()
        .collect::<m![Blk2, By8, Eq8], One>()
        .to_vrf();
    let firsts = pack_b(device, &unit, &firsts_v);
    let g0: Vrf<m![Blk2, { One }]> = device
        .sub
        .begin(
            gates
                .view()
                .tile::<m![Few], 1, m![Blk2, 1 # Few, J]>(0)
                .tile::<m![J], 1, m![Blk2, 1 # Few, 1 # J]>(0),
        )
        .fetch::<m![Blk2], One>()
        .collect::<m![Blk2], One>()
        .to_vrf();
    let p: Dm<m![Blk2, Jr]> = device
        .main
        .begin(firsts.view())
        .fetch::<m![Blk2, Jr / 8], m![Jr % 8]>()
        .collect::<m![Blk2, Jr / 8], m![Jr % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk2, Jr / 4], m![Jr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g0)
        .vector_widen_concat::<m![Blk2, Jr / 8], m![Jr % 8]>()
        .vector_final()
        .commit_trim::<m![Jr % 8]>()
        .commit();
    // SAFETY: Jr = J, 24 values by another name.
    copy_row(
        device,
        unsafe { p.view().reshape::<Chip, Cl, Sl, m![Blk2, J]>() },
        &mut coefs,
        P_ROW,
    );
    // Row 33 `b`, row 34 `T[23]`: the gates' row 1 and t's row 23, each committed as a row. The
    // gates' row reads its sub-step axis out as `J`, the coefs' column axis.
    device
        .main
        .begin(gates.view().tile::<m![Few], 1, m![Blk2, 1 # Few, J]>(1))
        .fetch::<m![Blk2, J / 8], m![J % 8]>()
        .collect::<m![Blk2, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRow], 1, m![Blk2, 1 #{!} CRow, J]>(B_ROW));
    device
        .main
        .begin(t.view().tile::<m![Jr], 1, m![Blk2, 1 # Jr, J]>(Jr::SIZE - 1))
        .fetch::<m![Blk2, J / 8], m![J % 8]>()
        .collect::<m![Blk2, J / 8], m![J % 8]>()
        .commit_trim::<m![J % 8]>()
        .commit_view(coefs.view_mut().tile::<m![CRow], 1, m![Blk2, 1 #{!} CRow, J]>(E_ROW));

    // Row 35: `p[3t + 2]` in the first 8 values. The sub-step axis rides the fetch's time (a
    // strided flit at a time), the unit table packs the lane-0 scalars. SAFETY: Jr = Eq8 x By8.
    let p_g: DmTensorView<'_, f32, Chip, Cl, Sl, m![Blk2, Eq8, By8]> =
        unsafe { p.view().reshape::<Chip, Cl, Sl, m![Blk2, Eq8, By8]>() };
    let p_tok_v: Vrf<m![Blk2, Eq8, { One }]> = device
        .sub
        .begin(p_g.tile::<m![By8], 1, m![Blk2, Eq8, 1 # By8]>(2))
        .fetch::<m![Blk2, Eq8], One>()
        .collect::<m![Blk2, Eq8], One>()
        .to_vrf();
    let p_tok = pack_tok(device, &unit, &p_tok_v);
    device
        .main
        .begin(p_tok.view())
        .fetch::<m![Blk2, Eq8 / 8], m![Eq8 % 8]>()
        .collect::<m![Blk2, Eq8 / 8], m![Eq8 % 8]>()
        .commit_trim::<m![Eq8 % 8]>()
        .commit_view(unsafe {
            coefs.view_mut()
                .tile::<m![CRow], 1, m![Blk2, 1 #{!} CRow, J]>(PT_ROW)
                // SAFETY: J = By8 x Eq8; group 0 is the row's first 8 columns, as the Eq8 axis the
                // commit's packet lines up with.
                .reshape::<Chip, Cl, Sl, m![Blk2, 1 #{!} CRow, By8, Eq8]>()
                .tile::<m![By8], 1, m![Blk2, 1 #{!} CRow, 1 #{!} By8, Eq8]>(0)
        });

    // SAFETY: Blk = Blk / 2 x Blk2, so the destination's block axis reads as the pair and the
    // block within it, naming the source's partitioning and element axes alike.
    coefs.view().to_hbm_view(
        &mut device.tdma,
        unsafe { out.view_mut().reshape::<Chip, m![Two, Hg, Hh, Blk / 2, Blk2, CRow, J]>() },
    );
}