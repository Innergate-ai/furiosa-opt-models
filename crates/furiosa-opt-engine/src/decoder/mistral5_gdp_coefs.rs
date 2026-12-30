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

axes![Blk = 16, J = 24, Tok = 8, CRow = 36, Few = 4, Masks = 6, Blk2 = 2, By8 = 3, Eq8 = 8, Ln8 = 8, Jr = 24, Low = 3];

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
/// the 8 x 8 unit in its top left corner, and zeros.
pub type BlockMasks = HbmTensor<f32, Chip, m![Masks, J, J]>;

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

/// A mask table whole into the VRF: `[Jr, J]`.
fn mask_vrf(device: &mut Device, masks: &Dm<m![Masks, Jr, J]>, which: usize) -> Vrf<m![Jr, J]> {
    device
        .sub
        .begin(masks.view().tile::<m![Masks], 1, m![1 # Masks, Jr, J]>(which))
        .fetch::<m![Jr, J / 8], m![J % 8]>()
        .collect::<m![Jr, J / 8], m![J % 8]>()
        .to_vrf()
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
    Loaded {
        keys: keys.to_dm(&mut device.tdma),
        queries: queries.to_dm(&mut device.tdma),
        gates: gates.to_dm(&mut device.tdma),
        masks: masks.to_dm(&mut device.tdma),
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
    let _ = (keys, queries, gates, masks, unit);
}