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
use std::io;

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
                .tile::<m![Blk], 1, m![Two, Hg, Hh, 1 # 16, Tok, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.q.view_mut()),
            1 => keys
                .view()
                .tile::<m![Blk], 1, m![Two, Hg, Hh, 1 # 16, J, Kd]>(block)
                .to_dm_view(&mut device.tdma, self.k.view_mut()),
            2 => coefs
                .view()
                .tile::<m![Blk], 1, m![Two, Hg, Hh, 1 # 16, CRow, J]>(block)
                .to_dm_view(&mut device.tdma, self.coefs.view_mut()),
            _ => values
                .view()
                .tile::<m![Blk], 1, m![Two, Hg, Hh, Vc, 1 # 16, J, Vr]>(block)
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

/// Row 35's first 8 values, the outputs' `p[3t+2]` per token. The row's chunk goes through DM and
/// is renamed there from the keys' axis to the tokens' axis, since a register read by the tokens'
/// stream must carry the tokens' name.
fn coef_ptok(device: &mut Device, coefs: &Dm<m![CRow, J]>) -> Vrf<m![Tok]> {
    let mut pdm: Dm<m![1, 1, J % 8]> = DmTensor::new();
    let x = coefs
        .view()
        .tile::<m![CRow], 1, m![1 # 36, J]>(35)
        .tile::<m![J / 8], 1, m![1 # 36, 1 # 3, J % 8]>(0);
    device
        .main
        .begin(x)
        .fetch::<m![1], m![1, J % 8]>()
        .collect::<m![1], m![1, J % 8]>()
        .commit_trim::<m![1, J % 8]>()
        .commit_view(pdm.view_mut());
    // SAFETY: the 8 values by another name.
    let x: DmTensorView<'_, f32, Chip, Cl, Sl, m![Tok]> = unsafe { pdm.view().reshape() };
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
            .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Blk], 1, m![Two, Hg, Hh, Vc, Blk = 1 #{!} 16, Tok, Vr]>(block));
        cur = next;
    }
    let (after, outs) = run_block(device, s, &cur, |_, _| {});
    outs.view()
        .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Blk], 1, m![Two, Hg, Hh, Vc, Blk = 1 #{!} 16, Tok, Vr]>(15));
    after.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// One tensor uploaded to HBM, as the checks' uploads do.
async fn put<A: M>(device: &mut Device, values: Vec<f32>) -> io::Result<HbmTensor<f32, Chip, A>> {
    (HostTensor::<f32, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// [`gdp_recur_blocks`] against the plain f64 loop over sub-steps, on two prompts of 128 tokens
/// whose keys are correlated (`k_r` over `0.8 k_{r-1} + 0.6` a random unit vector, normalized). Per
/// prompt the worst head's rms error over the rms of the outputs and of the final state, a control
/// (prompt 0's outputs against prompt 1's reference, which must be large), and the median
/// microseconds of 9 launches after one that is not timed. Run on the chip; a person judges the
/// numbers, there are no thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    const NH: usize = Hg::SIZE * Hh::SIZE;
    const NVC: usize = Vc::SIZE;
    const NKD: usize = Kd::SIZE;
    const NVR: usize = Vr::SIZE;
    const NV: usize = NVC * NVR;
    const NP: usize = Two::SIZE;
    const NBLK: usize = Blk::SIZE;
    const NSUB: usize = J::SIZE;
    const NTOK: usize = Tok::SIZE;
    const NROW: usize = CRow::SIZE;
    let n_state = NH * NVC * NKD * NVR;
    let n_key = NH * NBLK * NSUB * NKD;
    let n_query = NH * NBLK * NTOK * NKD;
    let n_value = NH * NVC * NBLK * NSUB * NVR;
    let n_coef = NH * NBLK * NROW * NSUB;
    let n_out = NH * NVC * NBLK * NTOK * NVR;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    macro_rules! unit {
        () => {{
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        }};
    }

    // Every prompt's own numbers, drawn from one continuing stream, so no two prompts share a
    // value. The f32's go to the chip; the f64's below to the reference.
    let mut state_vec = vec![0f32; NP * n_state];
    let mut keys_vec = vec![0f32; NP * n_key];
    let mut queries_vec = vec![0f32; NP * n_query];
    let mut values_vec = vec![0f32; NP * n_value];
    let mut coefs_vec = vec![0f32; NP * n_coef];
    // The reference's outputs and final states, per prompt and head: [token, channel] and [key, channel].
    let mut o_ref = vec![vec![vec![0f64; NBLK * NTOK * NV]; NH]; NP];
    let mut s_ref = vec![vec![vec![0f64; NKD * NV]; NH]; NP];

    for p in 0..NP {
        for h in 0..NH {
            // The start state in [-0.5, 0.5].
            let mut s = [[0f64; NV]; NKD];
            for ci in 0..NVC {
                for k in 0..NKD {
                    for ri in 0..NVR {
                        let sv = (0.5 * (2.0 * (unit!() as f64) - 1.0)) as f32;
                        s[k][ci * NVR + ri] = sv as f64;
                        state_vec[(((p * NH + h) * NVC + ci) * NKD + k) * NVR + ri] = sv;
                    }
                }
            }
            for b in 0..NBLK {
                // The block's keys, correlated within the block: k_r normalised, then
                // 0.8 k_{r-1} + 0.6 a random unit vector, normalised.
                let mut k = [[0f64; NKD]; NSUB];
                let mut prev = [0f64; NKD];
                for r in 0..NSUB {
                    let raw: Vec<f64> = (0..NKD).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
                    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let mut at = [0f64; NKD];
                    for i in 0..NKD {
                        let u = raw[i] / norm;
                        at[i] = if r == 0 { u } else { 0.8 * prev[i] + 0.6 * u };
                    }
                    let norm = at.iter().map(|x| x * x).sum::<f64>().sqrt();
                    for i in 0..NKD {
                        k[r][i] = at[i] / norm;
                        keys_vec[(((p * NH + h) * NBLK + b) * NSUB + r) * NKD + i] = k[r][i] as f32;
                    }
                    prev = k[r];
                }
                // The block's queries: random unit vectors times 128^-0.5.
                let mut q = [[0f64; NKD]; NTOK];
                let scale = 1.0 / (NKD as f64).sqrt();
                for t in 0..NTOK {
                    let raw: Vec<f64> = (0..NKD).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
                    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                    for i in 0..NKD {
                        q[t][i] = raw[i] / norm * scale;
                        queries_vec[(((p * NH + h) * NBLK + b) * NTOK + t) * NKD + i] = q[t][i] as f32;
                    }
                }
                // The decays in [0.5, 1], one a token.
                let mut g = [0f64; NTOK];
                for t in 0..NTOK {
                    g[t] = 0.5 + 0.5 * (unit!() as f64);
                }
                // The betas in [0, 1] and the values in [-1, 1], one sub-step a set.
                let mut beta = [0f64; NSUB];
                let mut v = [[0f64; NV]; NSUB];
                for r in 0..NSUB {
                    beta[r] = unit!() as f64;
                    for ci in 0..NVC {
                        for ri in 0..NVR {
                            let vv = 2.0 * (unit!() as f64) - 1.0;
                            v[r][ci * NVR + ri] = vv;
                            values_vec[((((p * NH + h) * NVC + ci) * NBLK + b) * NSUB + r) * NVR + ri] = vv as f32;
                        }
                    }
                }
                // The coefficients, in f64 from the formulas, rounded to f32: rows 0..24 W, 24..32 X,
                // 32 p, 33 b, 34 T[23], 35 p[3t+2] and zeros.
                let mut gates = [0f64; NSUB];
                for r in 0..NSUB {
                    gates[r] = if r % 3 == 0 { g[r / 3] } else { 1.0 };
                }
                let mut prod = [0f64; NSUB];
                let mut acc = 1.0;
                for r in 0..NSUB {
                    acc *= gates[r];
                    prod[r] = acc;
                }
                let mut tmat = [[0f64; NSUB]; NSUB];
                for r in 0..NSUB {
                    tmat[r][r] = 1.0;
                    let mut acc = 1.0;
                    for j in (0..r).rev() {
                        acc *= gates[j + 1];
                        tmat[r][j] = acc;
                    }
                }
                let mut lower = [[0f64; NSUB]; NSUB];
                for r in 1..NSUB {
                    for j in 0..r {
                        let dot: f64 = (0..NKD).map(|i| k[r][i] * k[j][i]).sum();
                        lower[r][j] = beta[r] * tmat[r][j] * dot;
                    }
                }
                // W = the inverse of I + lower, by rows: W[r][j] = -sum_{i=j}^{r-1} lower[r][i] W[i][j].
                let mut w = [[0f64; NSUB]; NSUB];
                for r in 0..NSUB {
                    w[r][r] = 1.0;
                    for j in 0..r {
                        let mut sum = 0.0;
                        for i in j..r {
                            sum += lower[r][i] * w[i][j];
                        }
                        w[r][j] = -sum;
                    }
                }
                let mut x = [[0f64; NSUB]; NTOK];
                for t in 0..NTOK {
                    for j in 0..3 * t + 3 {
                        let dot: f64 = (0..NKD).map(|i| q[t][i] * k[j][i]).sum();
                        x[t][j] = tmat[3 * t + 2][j] * dot;
                    }
                }
                let mut at_coef = |row: usize, col: usize, value: f64| {
                    coefs_vec[(((p * NH + h) * NBLK + b) * NROW + row) * NSUB + col] = value as f32;
                };
                for r in 0..NSUB {
                    for j in 0..NSUB {
                        at_coef(r, j, w[r][j]);
                    }
                }
                for t in 0..NTOK {
                    for j in 0..NSUB {
                        at_coef(24 + t, j, x[t][j]);
                    }
                }
                for r in 0..NSUB {
                    at_coef(32, r, prod[r]);
                    at_coef(33, r, beta[r]);
                    at_coef(34, r, tmat[NSUB - 1][r]);
                }
                for t in 0..NTOK {
                    at_coef(35, t, prod[3 * t + 2]);
                }
                for j in NTOK..NSUB {
                    at_coef(35, j, 0.0);
                }
                // The reference: the plain f64 loop, S *= G; d = b (v - S^T k); S += k (x) d; the
                // output S^T q after sub-step 2.
                for r in 0..NSUB {
                    let decay = gates[r];
                    let mut sk = [0f64; NV];
                    for kk in 0..NKD {
                        let kv = k[r][kk];
                        for c in 0..NV {
                            sk[c] += s[kk][c] * kv;
                        }
                    }
                    let mut d = [0f64; NV];
                    for c in 0..NV {
                        d[c] = beta[r] * (v[r][c] - decay * sk[c]);
                    }
                    for kk in 0..NKD {
                        let kv = k[r][kk];
                        for c in 0..NV {
                            s[kk][c] = decay * s[kk][c] + kv * d[c];
                        }
                    }
                    if r % 3 == 2 {
                        let t = r / 3;
                        let mut ot = [0f64; NV];
                        for kk in 0..NKD {
                            let qv = q[t][kk];
                            for c in 0..NV {
                                ot[c] += s[kk][c] * qv;
                            }
                        }
                        for c in 0..NV {
                            o_ref[p][h][(b * NTOK + t) * NV + c] = ot[c];
                        }
                    }
                }
            }
            for k in 0..NKD {
                for c in 0..NV {
                    s_ref[p][h][k * NV + c] = s[k][c];
                }
            }
        }
    }

    let mut state_t: PairState = put(device, state_vec).await?;
    let queries_t: BlockQueries = put(device, queries_vec).await?;
    let keys_t: BlockKeys = put(device, keys_vec).await?;
    let values_t: BlockValues = put(device, values_vec).await?;
    let coefs_t: BlockCoefs = put(device, coefs_vec).await?;
    let mut out_t: BlockOut = put(device, vec![0f32; NP * n_out]).await?;

    // The first launch, not timed: its outputs and final state are read back and compared below.
    launch(
        gdp_recur_blocks,
        (&mut *device, &mut state_t, &queries_t, &keys_t, &values_t, &coefs_t, &mut out_t),
    )
    .await
    .map_err(other)?;
    let out_vec: Vec<f32> = out_t
        .to_host::<m![Two, Hg, Hh, Vc, Blk, Tok, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let state_vec_out: Vec<f32> = state_t
        .to_host::<m![Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    // The 9 launches whose microseconds are the report's; the state drifts on, the work does not.
    let mut us = Vec::new();
    for _ in 0..9 {
        let started = Instant::now();
        launch(
            gdp_recur_blocks,
            (&mut *device, &mut state_t, &queries_t, &keys_t, &values_t, &coefs_t, &mut out_t),
        )
        .await
        .map_err(other)?;
        us.push(started.elapsed().as_secs_f64() * 1e6);
    }

    // One head's outputs' and final state's rms errors over the reference's rms.
    let rel = |got: &[f64], want: &[f64]| -> f64 {
        let mut err = 0f64;
        let mut rms = 0f64;
        for (g, w) in got.iter().zip(want) {
            err += (g - w) * (g - w);
            rms += w * w;
        }
        (err / rms).sqrt()
    };
    let mut report = Vec::new();
    for p in 0..NP {
        let mut o_worst = 0f64;
        let mut s_worst = 0f64;
        for h in 0..NH {
            let mut got_o = vec![0f64; NBLK * NTOK * NV];
            let mut got_s = vec![0f64; NKD * NV];
            for b in 0..NBLK {
                for t in 0..NTOK {
                    for ci in 0..NVC {
                        for ri in 0..NVR {
                            got_o[(b * NTOK + t) * NV + ci * NVR + ri] =
                                out_vec[((((p * NH + h) * NVC + ci) * NBLK + b) * NTOK + t) * NVR + ri] as f64;
                        }
                    }
                }
            }
            for ci in 0..NVC {
                for k in 0..NKD {
                    for ri in 0..NVR {
                        got_s[k * NV + ci * NVR + ri] =
                            state_vec_out[(((p * NH + h) * NVC + ci) * NKD + k) * NVR + ri] as f64;
                    }
                }
            }
            o_worst = o_worst.max(rel(&got_o, &o_ref[p][h]));
            s_worst = s_worst.max(rel(&got_s, &s_ref[p][h]));
        }
        report.push((format!("prompt {p} outputs, worst head rel rms"), o_worst));
        report.push((format!("prompt {p} final state, worst head rel rms"), s_worst));
    }
    // The control: prompt 0's outputs against prompt 1's reference, which must be large.
    let mut got_o0 = vec![0f64; NH * NBLK * NTOK * NV];
    for h in 0..NH {
        for b in 0..NBLK {
            for t in 0..NTOK {
                for ci in 0..NVC {
                    for ri in 0..NVR {
                        got_o0[((h * NBLK + b) * NTOK + t) * NV + ci * NVR + ri] =
                            out_vec[(((h * NVC + ci) * NBLK + b) * NTOK + t) * NVR + ri] as f64;
                    }
                }
            }
        }
    }
    let want_o1: Vec<f64> = (0..NH)
        .flat_map(|h| o_ref[1][h].iter().copied())
        .collect();
    report.push((
        "control, prompt 0's outputs against prompt 1's reference, rel rms".to_string(),
        rel(&got_o0, &want_o1),
    ));
    us.sort_by(f64::total_cmp);
    report.push(("us, median of 9 after one not timed".to_string(), us[4]));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed; the errors must be under 1e-5 and the
    /// control large.
    #[test]
    fn mistral5_gdp_blocks_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let report = check(&mut device).await?;
            for (name, value) in &report {
                println!("{name}: {value:.6e}");
                if name.contains("control") {
                    assert!(*value > 0.5, "{name}: {value}");
                } else if name.contains("rel rms") {
                    assert!(*value < 1e-5, "{name}: {value}");
                }
            }
            Ok(())
        })
    }
}