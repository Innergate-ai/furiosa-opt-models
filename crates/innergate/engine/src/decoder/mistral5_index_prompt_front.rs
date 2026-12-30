//! NemoChonk (Mistral 5)'s indexer front for 256 rows in one launch (innergate, 2026-12-30): two
//! users of 128 tokens, the rows and users as [`mistral5_gdp_prompt`] has them.
//!
//! The same mathematics as [`super::mistral5_index_front::indexfront`] for 16 users, over the same
//! packed weights ([`Proj`], [`Coef`], [`KeyCoef`]), on `Two x Blk x Tok` = 256 rows. Step 1 is the
//! projection `y = P a` contracted block by block, eight rows as lanes as
//! [`super::mistral5_attn_prompt::front_block`] does, without its 1/16 and in FP32: the 1,024 outputs
//! lie two a slice over all 512 slices, `m![Out / 512]` clusters, the weights `[2 outputs, In]` a
//! slice. Step 2 gathers each row's 1,024 FP32 outputs into one slice (`to_dm_view` into one live
//! cluster, `m![1 # 2]`, 256 slices) and loads the row's `a` to the same slices. Step 3 is the two
//! norms, slice-local, exactly `indexfront`'s step 3. The stores: the queries BF16
//! `[Two, Blk, Tok, Heads, Dim]`, the head weights `y[640..672]` FP32, and the FP8 keys a user each
//! ([`Added`]), no scatter.

use super::mistral5_gdp_prompt::{Blk, Half, In, PromptRows, Quad, Spread, Sub, Tok, Two, spread};
use super::mistral5_index_front::{Coef, Dim, Heads, KeyCoef, Kind, Out, Proj};
use super::qwen4_kvcommit::convert;
use furiosa_opt_std::prelude::*;

axes![OutTwo = 2];

type Chip = m![1];
/// The contraction's clusters: two, as `m![Out / 512]`.
type ClC = m![Half];
/// The contraction's slices: 256 a cluster, the weights `[OutTwo, In]` a slice.
type SlC = m![Quad, Sub];
/// One row a slice of one cluster: the rows are `Two x Blk x Tok`, 256 slices.
type ClU = m![1 # 2];
type SlU = m![Two, Blk, Tok];
/// One value a slice, padded to 8.
type One = m![1 # 8];
/// The constant inside the roots.
const EPS: f32 = 1e-6;

/// The weights in the contraction's DM: a slice's `[OutTwo, In]`.
type Ws = DmTensor<bf16, Chip, ClC, SlC, m![OutTwo, In]>;
/// The projection's result, FP32: every row's `OutTwo` outputs a slice.
type Ys = DmTensor<f32, Chip, ClC, SlC, m![Two, Blk, Tok, OutTwo]>;
/// One user a slice.
type Local<E> = DmTensor<f32, Chip, ClU, SlU, E>;
type Regs<E> = VrfTensor<f32, Chip, ClU, SlU, E>;

/// The mean of every slice's row, as `indexfront`'s.
macro_rules! mean {
    ($device:ident, $row:expr, $Axis:ident, $count:expr) => {{
        let mean: Local<One> = $device
            .main
            .begin($row)
            .fetch::<m![$Axis / 8], m![$Axis % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$Axis / 8], m![$Axis % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$Axis / 4], m![$Axis % 4]>()
            .vector_intra_slice_reduce::<$Axis, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div($count)
            .vector_widen_pad::<One>()
            .vector_final()
            .commit_trim::<One>()
            .commit();
        mean
    }};
}

/// One over the root of every slice's row's variance and [`EPS`], as `indexfront`'s.
macro_rules! spread {
    ($device:ident, $row:expr, $Axis:ident, $count:expr, $mean:expr) => {{
        let variance: Local<One> = $device
            .main
            .begin($row)
            .fetch::<m![$Axis / 8], m![$Axis % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$Axis / 8], m![$Axis % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$Axis / 4], m![$Axis % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<$Axis, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div($count)
            .vector_widen_pad::<One>()
            .vector_final()
            .commit_trim::<One>()
            .commit();
        let r: Regs<One> = $device
            .sub
            .begin(variance.view())
            .fetch::<m![1], One>()
            .collect::<m![1], One>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<One>()
            .vector_final()
            .to_vrf();
        r
    }};
}

fn one(device: &mut Device, value: &Local<One>) -> Regs<One> {
    device.sub.begin(value.view()).fetch::<m![1], One>().collect::<m![1], One>().to_vrf()
}

/// One block of 8 rows contracted against the weights, FP32, as `front_block` does without its
/// 1/16: the rows in, eight a slice's lanes, the weights `[OutTwo, In]` a slice.
fn index_block(device: &mut Device, weights: &Ws, rows: &Spread, y: &mut Ys, prompt: usize, block: usize) {
    let rows = rows
        .view()
        .tile::<m![Two], 1, m![1 # 2, Blk, Tok, In / 1024, In % 16]>(prompt)
        .tile::<m![Blk], 1, m![1 # 2, 1 # 16, Tok, In / 1024, In % 16]>(block);
    let lanes: TrfTensor<bf16, Chip, ClC, SlC, m![Tok], m![In]> = device
        .sub
        .begin(rows)
        .fetch::<m![Tok, In / 1024], m![In % 16]>()
        .switch::<SlC, m![Tok, In / 1024, In / 16 % 64]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Tok, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![OutTwo, In / 16], m![In % 16]>()
        .collect::<m![OutTwo, In / 16], m![In % 16]>()
        .contract_outer::<m![OutTwo, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![OutTwo]>()
        .contract_lane::<m![OutTwo], m![Tok]>(LaneMode::Interleaved)
        .transpose::<m![OutTwo / 2, Tok], m![OutTwo % 2 # 8]>()
        .commit_trim::<m![OutTwo % 2]>()
        .commit_view(
            y.view_mut()
                .tile::<m![Two], 1, m![1 #{!} 2, Blk, Tok, OutTwo]>(prompt)
                .tile::<m![Blk], 1, m![1 #{!} 2, 1 #{!} 16, Tok, OutTwo]>(block),
        );
}

/// The indexer front for 256 rows.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn indexfront256(
    device: &mut Device,
    weights: &Proj,
    rows: &PromptRows,
    c0: &Coef,
    c1: &Coef,
    kw: &KeyCoef,
    kb: &KeyCoef,
    query: &mut HbmTensor<bf16, Chip, m![Two, Blk, Tok, Heads, Dim]>,
    head_weights: &mut HbmTensor<f32, Chip, m![Two, Blk, Tok, Dim % 32]>,
    key0: &mut HbmTensor<f8e4m3, Chip, m![Blk, Tok, Dim]>,
    key1: &mut HbmTensor<f8e4m3, Chip, m![Blk, Tok, Dim]>,
) {
    // --- step 1: y = P a, the contraction, block by block. ---
    let spread_rows = spread(device, rows);
    let weights_dm: DmTensor<bf16, Chip, m![Out / 512], m![Out / 2 % 256 # 256], m![Out % 2, In]> =
        weights.to_dm(&mut device.tdma);
    // SAFETY: the same bytes under the slices' own names.
    let w: Ws = unsafe { weights_dm.reshape() };
    let mut y: Ys = DmTensor::new();
    #[unroll]
    for block in 0..16 {
        index_block(device, &w, &spread_rows, &mut y, 0, block);
    }
    #[unroll]
    for block in 0..16 {
        index_block(device, &w, &spread_rows, &mut y, 1, block);
    }
    // --- step 2: one row's 1,024 values into one slice; the row's a to the same slices. ---
    // SAFETY: back to the name of the outputs and the rows, so the transfer's destination names them.
    let y: DmTensor<f32, Chip, m![Out / 512], m![Out / 2 % 256 # 256], m![Two, Blk, Tok, Out % 2]> =
        unsafe { y.reshape() };
    let mut per_y: DmTensor<f32, Chip, ClU, SlU, m![Out]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, per_y.view_mut());
    // SAFETY: the 1,024 values in their order: four heads' queries; the key; the weights and what nobody reads.
    let per_y: Local<m![Kind, Heads, Dim]> = unsafe { per_y.reshape() };
    let per_a: DmTensor<bf16, Chip, ClU, SlU, m![In]> = rows.to_dm(&mut device.tdma);
    drop(spread_rows);
    // --- step 3: slice-local. A norm is one multiplication and one addition: x r + (c0 - m r c1). ---
    let c0: Local<m![Heads, Dim]> = c0.to_dm(&mut device.tdma);
    let c1: Local<m![Heads, Dim]> = c1.to_dm(&mut device.tdma);
    let kw: Local<m![Dim]> = kw.to_dm(&mut device.tdma);
    let kb: Local<m![Dim]> = kb.to_dm(&mut device.tdma);
    let mean = mean!(device, per_a.view(), In, 3072.0f32);
    let middle = one(device, &mean);
    let r = spread!(device, per_a.view(), In, 3072.0f32, &middle);
    // -m r
    let shift: Regs<One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), -1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let c0: Regs<m![Heads, Dim]> = device
        .sub
        .begin(c0.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .to_vrf();
    let offset: Regs<m![Heads, Dim]> = device
        .sub
        .begin(c1.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &shift)
        .vector_fp_binary(FpBinaryOp::AddF, &c0)
        .vector_widen_concat::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .to_vrf();
    let qi: DmTensor<bf16, Chip, ClU, SlU, m![Heads, Dim]> = device
        .main
        .begin(per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(0))
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_fp_binary(FpBinaryOp::AddF, &offset)
        .vector_widen_concat::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();

    macro_rules! key {
        () => {
            (per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(1)).tile::<m![Heads], 1, m![1 # 2, 1 # 4, Dim]>(0)
        };
    }
    let mean = mean!(device, key!(), Dim, 128.0f32);
    let middle = one(device, &mean);
    let r = spread!(device, key!(), Dim, 128.0f32, &middle);
    // -m
    let shift: Regs<One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), -1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let kb: Regs<m![Dim]> = device
        .sub
        .begin(kb.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf();
    // kw r, then kb - m kw r.
    let gain: Local<m![Dim]> = device
        .main
        .begin(kw.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let offset: Regs<m![Dim]> = device
        .sub
        .begin(gain.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &shift)
        .vector_fp_binary(FpBinaryOp::AddF, &kb)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .to_vrf();
    let gain: Regs<m![Dim]> = device
        .sub
        .begin(gain.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf();
    let ki: DmTensor<bf16, Chip, ClU, SlU, m![Dim]> = device
        .main
        .begin(key!())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_fp_binary(FpBinaryOp::AddF, &offset)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    // --- the stores. ---
    qi.view().to_hbm_view(&mut device.tdma, query.view_mut());
    // y[640..672]: `P` has every head's row eight times.
    let second = per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(1);
    second
        .tile::<m![Heads], 1, m![1 # 2, 1 # 4, Dim]>(1)
        .tile::<m![Dim / 32], 1, m![1 # 2, 1 # 4, 1 # 4, Dim % 32]>(0)
        .to_hbm_view(&mut device.tdma, head_weights.view_mut());
    let ki_fp8 = convert(device, ki);
    let of = |both: &DmTensor<f8e4m3, Chip, ClU, SlU, m![Dim]>, out: &mut HbmTensor<f8e4m3, Chip, m![Blk, Tok, Dim]>, user: usize, device: &mut Device| {
        both.view()
            .slice_tile::<m![Two], 1, m![1 # 2, Blk, Tok]>(user)
            .to_hbm_view(&mut device.tdma, out.view_mut());
    };
    of(&ki_fp8, key0, 0, device);
    of(&ki_fp8, key1, 1, device);
}