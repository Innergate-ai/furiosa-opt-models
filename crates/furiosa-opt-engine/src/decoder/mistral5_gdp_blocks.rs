//! NemoChonk's gated delta-product recurrence on prompts: 128 tokens of two prompts in one launch,
//! in 16 blocks of 8 tokens (innergate, 2026-12-30). [`super::mistral5_gdp16::gdp_step16`] and
//! [`super::mistral5_gdp_flat::gdp_flat16`] run one token at a time; here a block's 8 tokens go
//! through the block algebra of [`super::qwen4_gdn_block`] at once, the coefficients (the inverse
//! `W`, the outputs' factors `X`, the decay products `p` and `T`) ready-made from the host.
//!
//! A token has three sub-steps (keys k0 k1 k2, values v0 v1 v2, betas b0 b1 b2); a block is 24
//! sub-steps `r` (token `r / 3`, step `r % 3`) and 8 tokens `t`. With `G[r]` the token's decay at
//! its sub-step 0 and 1 else, `p[r] = G[0] .. G[r]` and `T[r][j] = G[j+1] .. G[r]`:
//!
//! - `rhs[r] = b[r] (v[r] - p[r] S^T k[r])`, `delta = W rhs`, `W` the inverse of the unit lower
//!   triangular `I + L` with `L[r][j] = b[r] T[r][j] (k[r] . k[j])` below the diagonal;
//! - `o[t] = p[3t+2] (S^T q[t]) + sum_j X[t][j] delta[j]`, `X[t][j] = T[3t+2][j] (q[t] . k[j])`;
//! - `S' = p[23] S + sum_j T[23][j] k[j] (x) delta[j]`.
//!
//! [`gdp_recur_blocks`] runs the 16 blocks one after another with the state in data memory, the
//! next block's four loads issued one at a time under the passes, the outputs stored a block at a
//! time and the state once at the end. All in FP32 on the vector engine.
//!
//! Layout as [`super::mistral5_gdp16`]: cluster = the head group within its 12, slice = (prompt
//! beside the prompt, head within its cluster, value chunk), the 12 heads in the room of 16. Keys
//! and queries are the same for the 8 value chunks and load once a head, the DMA copying them over
//! the chunks; the values and the state are per chunk.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp16::{Chip, Two};
use furiosa_opt_std::prelude::*;

axes![Blk = 16, J = 24, Tok = 8, CRow = 36, Few = 4];

/// The pair's states: every slice's [Kd, Vr] in turn.
pub type PairState = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Kd, Vr]>;
/// The 16 blocks' keys, a block's 24 sub-steps' normalized keys of the head, no value-chunk axis.
pub type BlockKeys = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, J, Kd]>;
/// The 16 blocks' queries, a block's 8 tokens' scaled queries of the head, no value-chunk axis.
pub type BlockQueries = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Tok, Kd]>;
/// The 16 blocks' values, a block's 24 sub-steps' values of the slice's 8 channels.
pub type BlockValues = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, J, Vr]>;
/// The 16 blocks' gates: row 0 the decays `G[r]`, row 1 the betas `b[r]`, rows 2 and 3 zero.
pub type BlockGates = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Few, J]>;
/// The 16 blocks' coefficients: rows 0..24 `W`, 24..32 `X`, 32 `p`, 33 `b`, 34 `T[23]`, 35
/// `p[3t+2]` in its first 8 values and zeros after.
pub type BlockCoefs = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, CRow, J]>;
/// The 16 blocks' outputs, a block's 8 tokens of the slice's 8 channels.
pub type BlockOut = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, Tok, Vr]>;