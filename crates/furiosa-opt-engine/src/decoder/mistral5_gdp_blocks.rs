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

use super::mistral5_gdp::{Hg, Hh, Kd, Side, Vc, Vr};
use super::mistral5_gdp16::{Chip, Cl, Dm, Sl, Two, Vrf};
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

/// One block's four tensors in DM: the keys and queries shared by the 8 value chunks, the values
/// and the coefficients of the block.
struct Block {
    q: Dm<m![Tok, Kd]>,
    k: Dm<m![J, Kd]>,
    v: Dm<m![J, Vr]>,
    coefs: Dm<m![CRow, J]>,
}

type Inputs<'a> = (&'a BlockQueries, &'a BlockKeys, &'a BlockValues, &'a BlockCoefs);

impl Block {
    fn new() -> Self {
        Self { q: DmTensor::new(), k: DmTensor::new(), v: DmTensor::new(), coefs: DmTensor::new() }
    }

    /// Issues load `piece` of a block's four. The controller holds one waiting transfer; a second
    /// blocks the launches behind it, so [`run_block`] issues them one at a time ahead of its
    /// passes. The keys, queries and coefficients have no value-chunk axis: the DMA copies a head's
    /// one copy over its 8 chunks.
    fn load(&mut self, device: &mut Device, (queries, keys, values, coefs): Inputs<'_>, block: usize, piece: usize) {
        match piece {
            0 => queries
                .view()
                .tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, Tok, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => keys
                .view()
                .tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, J, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            2 => coefs
                .view()
                .tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, CRow, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            _ => values
                .view()
                .tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, Vc, J, Vr]>(block)
                .to_dm_view(&mut device.tdma, self.v.view_mut()),
        }
    }
}

/// `S^T x` of a block's 24 keys, 12 at a time (6 KB of operands in the 8 KB VRF).
fn project_keys(device: &mut Device, s: &Dm<m![Kd, Vr]>, x: &Dm<m![J, Kd]>) -> Dm<m![J, Vr]> {
    let mut out: Dm<m![J, Vr]> = DmTensor::new();
    let mut one = |half: usize| {
        let v: Vrf<m![J % 12, Kd]> = device
            .sub
            .begin(x.view().tile::<m![J / 12], 1, m![1 # 2, J % 12, Kd]>(half))
            .fetch::<m![J % 12, Kd / 8], m![Kd % 8]>()
            .collect::<m![J % 12, Kd / 8], m![Kd % 8]>()
            .to_vrf();
        device
            .main
            .begin(s.view())
            .fetch::<m![J % 12, Kd], m![Vr]>()
            .collect::<m![J % 12, Kd], m![Vr]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 12, Kd, Vr / 4], m![Vr % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v)
            .vector_intra_slice_reduce::<Kd, m![J % 12, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![J % 12], m![Vr]>()
            .vector_final()
            .commit_trim::<m![Vr]>()
            .commit_view(out.view_mut().tile::<m![J / 12], 1, m![1 #{!} 2, J % 12, Vr]>(half));
    };
    one(0);
    one(1);
    out
}

/// `S^T x` of a block's 8 queries, all 8 at once (4 KB of operands).
fn project_queries(device: &mut Device, s: &Dm<m![Kd, Vr]>, x: &Dm<m![Tok, Kd]>) -> Dm<m![Tok, Vr]> {
    let v: Vrf<m![Tok, Kd]> = device
        .sub
        .begin(x.view())
        .fetch::<m![Tok, Kd / 8], m![Kd % 8]>()
        .collect::<m![Tok, Kd / 8], m![Kd % 8]>()
        .to_vrf();
    device
        .main
        .begin(s.view())
        .fetch::<m![Tok, Kd], m![Vr]>()
        .collect::<m![Tok, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v)
        .vector_intra_slice_reduce::<Kd, m![Tok, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Tok], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// A coefficient row into the VRF.
fn coef_row(device: &mut Device, coefs: &Dm<m![CRow, J]>, row: usize) -> Vrf<m![J]> {
    let x = coefs.view().tile::<m![CRow], 1, m![1 # 36, J]>(row);
    // SAFETY: 24 values by another name.
    let x: DmTensorView<'_, f32, Chip, Cl, Sl, m![1 # 36, J]> = unsafe { x.reshape() };
    device
        .sub
        .begin(x)
        .fetch::<m![J / 8], m![J % 8]>()
        .collect::<m![J / 8], m![J % 8]>()
        .to_vrf()
}

/// Row 35's first 8 values, the outputs' `p[3t+2]` per token.
fn coef_ptok(device: &mut Device, coefs: &Dm<m![CRow, J]>) -> Vrf<m![Tok]> {
    let x = coefs
        .view()
        .tile::<m![CRow], 1, m![1 # 36, J]>(35)
        .tile::<m![J / 8], 1, m![1 # 36, 1 # 3, J % 8]>(0);
    // SAFETY: the row's first 8 values by another name.
    let x: DmTensorView<'_, f32, Chip, Cl, Sl, m![1 # 36, Tok]> = unsafe { x.reshape() };
    device
        .sub
        .begin(x)
        .fetch::<m![Tok / 8], m![Tok % 8]>()
        .collect::<m![Tok / 8], m![Tok % 8]>()
        .to_vrf()
}

/// The block's values into the VRF: 24 sub-steps' 8 channels.
fn values_vrf(device: &mut Device, x: &Dm<m![J, Vr]>) -> Vrf<m![J, Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![J], m![Vr]>()
        .collect::<m![J], m![Vr]>()
        .to_vrf()
}

/// The outputs' mixed part into the VRF: 8 tokens' 8 channels.
fn mixed_vrf(device: &mut Device, x: &Dm<m![Tok, Vr]>) -> Vrf<m![Tok, Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Tok], m![Vr]>()
        .collect::<m![Tok], m![Vr]>()
        .to_vrf()
}

/// `W rhs`: the coefficients' rows 0..24 against the block's 24 rhs rows. The rows of `W` carry no
/// name of their own (the contraction axis `J` has the size), so they ride a broadcast 24.
fn mix_w(device: &mut Device, coefs: &Dm<m![CRow, J]>, x: &Dm<m![J, Vr]>) -> Dm<m![J, Vr]> {
    let rows = coefs.view().tile::<m![CRow], 24, m![CRow = 24 # 36, J]>(0);
    // SAFETY: the tile's 24 rows by another name.
    let rows: DmTensorView<'_, f32, Chip, Cl, Sl, m![24 # 36, J]> = unsafe { rows.reshape() };
    let m: Vrf<m![24, J]> = device
        .sub
        .begin(rows)
        .fetch::<m![24, J / 8], m![J % 8]>()
        .collect::<m![24, J / 8], m![J % 8]>()
        .to_vrf();
    let out: Dm<m![24, Vr]> = device
        .main
        .begin(x.view())
        .fetch::<m![24, J], m![Vr]>()
        .collect::<m![24, J], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![24, J, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m)
        .vector_intra_slice_reduce::<J, m![24, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![24], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    // SAFETY: the rows by another name, the sub-steps' axis.
    unsafe { out.reshape() }
}

/// `X delta`: the coefficients' rows 24..32 against the block's 24 delta rows.
fn mix_x(device: &mut Device, coefs: &Dm<m![CRow, J]>, x: &Dm<m![J, Vr]>) -> Dm<m![Tok, Vr]> {
    let rows = coefs.view().tile::<m![CRow], 8, m![CRow = 8 # 36, J]>(24);
    // SAFETY: the tile's 8 rows by another name.
    let rows: DmTensorView<'_, f32, Chip, Cl, Sl, m![Tok # 36, J]> = unsafe { rows.reshape() };
    let m: Vrf<m![Tok, J]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, J / 8], m![J % 8]>()
        .collect::<m![Tok, J / 8], m![J % 8]>()
        .to_vrf();
    device
        .main
        .begin(x.view())
        .fetch::<m![Tok, J], m![Vr]>()
        .collect::<m![Tok, J], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok, J, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m)
        .vector_intra_slice_reduce::<J, m![Tok, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Tok], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// A block's outputs and the state after it: the passes of [`run_block`] of
/// [`super::qwen4_gdn_block`], the coefficients ready-made. `$prefetch` issues the next block's
/// load `piece` between the passes.
fn run_block(
    device: &mut Device,
    s: Dm<m![Kd, Vr]>,
    block: &Block,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> (Dm<m![Kd, Vr]>, Dm<m![Tok, Vr]>) {
    let Block { q, k, v, coefs } = block;
    prefetch(device, 0);
    let sk = project_keys(device, &s, k);
    prefetch(device, 1);
    let sq = project_queries(device, &s, q);
    let p = coef_row(device, coefs, 32);
    let b = coef_row(device, coefs, 33);
    let vv = values_vrf(device, v);
    // rhs[r] = b[r] (v[r] - p[r] S^T k[r]).
    let rhs: Dm<m![J, Vr]> = device
        .main
        .begin(sk.view())
        .fetch::<m![J], m![Vr]>()
        .collect::<m![J], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &vv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &b)
        .vector_widen_concat::<m![J], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(vv);
    drop(b);
    prefetch(device, 2);
    let delta = mix_w(device, coefs, &rhs);
    drop(rhs);
    // The state's new part weighs the delta by T[23].
    let e = coef_row(device, coefs, 34);
    let scaled: Dm<m![J, Vr]> = device
        .main
        .begin(delta.view())
        .fetch::<m![J], m![Vr]>()
        .collect::<m![J], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &e)
        .vector_widen_concat::<m![J], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(e);
    let mixed = mix_x(device, coefs, &delta);
    drop(delta);
    let mixed = mixed_vrf(device, &mixed);
    let ptok = coef_ptok(device, coefs);
    // o[t] = p[3t+2] S^T q[t] + sum_j X[t][j] delta[j].
    let outs: Dm<m![Tok, Vr]> = device
        .main
        .begin(sq.view())
        .fetch::<m![Tok], m![Vr]>()
        .collect::<m![Tok], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &ptok)
        .vector_fp_binary(FpBinaryOp::AddF, &mixed)
        .vector_widen_concat::<m![Tok], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    drop(p);
    drop(mixed);
    drop(ptok);
    // The state's new part, half of the key axis at a time.
    prefetch(device, 3);
    let mut rank: Dm<m![Kd, Vr]> = DmTensor::new();
    let mut one = |half: usize| {
        let kv: Vrf<m![J, Kd % 64]> = device
            .sub
            .begin(k.view().tile::<m![Kd / 64], 1, m![J, 1 # 2, Kd % 64]>(half))
            .fetch::<m![J, Kd % 64 / 8], m![Kd % 8]>()
            .collect::<m![J, Kd % 64 / 8], m![Kd % 8]>()
            .to_vrf();
        device
            .main
            .begin(scaled.view())
            .fetch::<m![Kd % 64, J], m![Vr]>()
            .collect::<m![Kd % 64, J], m![Vr]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Kd % 64, J, Vr / 4], m![Vr % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kv)
            .vector_intra_slice_reduce::<J, m![Kd % 64, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Kd % 64], m![Vr]>()
            .vector_final()
            .commit_trim::<m![Vr]>()
            .commit_view(rank.view_mut().tile::<m![Kd / 64], 1, m![1 #{!} 2, Kd % 64, Vr]>(half));
    };
    one(0);
    one(1);
    let last: Vrf<m![1 # 8]> = device
        .sub
        .begin(coefs.view().tile::<m![CRow], 1, m![1 # 36, J]>(32).tile::<m![J], 1, m![1 # 36, 1 # 24]>(23))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    // S' = p[23] S + rank.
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

/// The pair's 128 tokens in 16 blocks, the state in data memory from the first block to the last,
/// the next block's four loads issued one at a time under the passes, the outputs stored a block at
/// a time and the state once at the end.
#[device(chip = 1)]
pub fn gdp_recur_blocks(
    device: &mut Device,
    state: &mut PairState,
    queries: &BlockQueries,
    keys: &BlockKeys,
    values: &BlockValues,
    coefs: &BlockCoefs,
    out: &mut BlockOut,
) {
    let inputs = (queries, keys, values, coefs);
    let mut s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let mut cur = Block::new();
    cur.load(device, inputs, 0, 3);
    cur.load(device, inputs, 0, 2);
    cur.load(device, inputs, 0, 1);
    cur.load(device, inputs, 0, 0);
    #[unroll]
    for block in 0..15 {
        let mut next = Block::new();
        let (after, outs) =
            run_block(device, s, &cur, |device, piece| next.load(device, inputs, block + 1, piece));
        s = after;
        outs.view()
            .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, Vc, Tok, Vr]>(block));
        cur = next;
    }
    let (after, outs) = run_block(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Blk], 1, m![1 # 16, Two, Hg, Hh, Vc, Tok, Vr]>(15));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}