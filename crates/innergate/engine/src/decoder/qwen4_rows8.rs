//! Qwen4's routed experts over eight rows at once (innergate, 2026-12-13), for prefill and batched
//! decode: `qwen4_bank`'s one-row layout and arithmetic, the eight rows in the contraction's lanes.
//!
//! - The rows quantize as `qwen4_bank::quantize` does, each row by its own 128-input block scales.
//! - A slice's FP32 sum of each 128-input block is scaled by its row's activation scale and the
//!   block's weight scale before the blocks add, so each row keeps the one-row kernel's bits.
//! - Pattern sources: fom `ops/swiglu/spans/fp8` (eight rows as the lanes of one contraction) and
//!   fom `ops/linear/fp8/block.rs` (block scales), as adapted in `qwen4_bank`.

use super::qwen4_bank::{
    Blk, CSl, DCl, DSl, Down, G128, GateUp, NBlk, Proj, RSl, load_down, load_gate_up,
};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow};
use super::qwen4_route::{Picked, Picks};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Row8 = 8];

type Chip = m![1];
const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// The gate/up stage: cluster = projection, slice = a pair of output rows (as `qwen4_bank`).
type GCl = m![Proj];
type GSl = m![Narrow / 2];

/// Eight rows of `x`, one copy a group of 128 slices, 16 values of each row a slice.
type XGroups8 = DmTensor<bf16, Chip, GCl, m![Narrow / 256, Blk, G128 / 16], m![Row8, G128 % 16]>;
/// A half's eight quantized rows in every gate/up slice's TRF, one lane, the rows in time.
type GLanes8 = TrfTensor<f8e4m3, Chip, GCl, GSl, m![1], m![Row8, Blk % 8, G128]>;
/// A half's scales (activation or weight) a slice, each in the first of 8 lanes.
type GScales8 = VrfTensor<f32, Chip, GCl, GSl, m![Blk % 8, Row8, 1 # 8]>;

/// Eight rows quantized: the activation scales of each row and block, and both halves' lanes.
pub(crate) struct Quantized8 {
    scales: DmTensor<f32, Chip, GCl, GSl, m![Row8, Blk, 1 # 8]>,
    lanes: [GLanes8; 2],
}

fn load_x8(device: &mut Device, x: &HbmTensor<bf16, Chip, m![Row8, Hidden]>) -> XGroups8 {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let x: HbmTensorView<'_, bf16, Chip, m![Row8, Blk, G128]> = unsafe { x.view().reshape() };
    x.to_dm(&mut device.tdma)
}

fn quantize8(device: &mut Device, xs: &XGroups8) -> Quantized8 {
    let scales: DmTensor<f32, Chip, GCl, GSl, m![Row8, Blk, 1 # 8]> = device
        .main
        .begin(xs.view())
        .fetch::<m![Row8], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<GSl, m![Row8, Blk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Row8, Blk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Row8, Blk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, GCl, GSl, m![Row8, Blk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![Row8, Blk], m![1 # 8]>()
        .collect::<m![Row8, Blk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, GCl, GSl, m![Row8, Blk, G128]> = device
        .main
        .begin(xs.view())
        .fetch::<m![Row8], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<GSl, m![Row8, Blk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row8, Blk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![Row8, Blk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    let half_lanes = |device: &mut Device, h: usize| -> GLanes8 {
        device
            .sub
            .begin(
                codes
                    .view()
                    .tile::<m![Blk / 8], 1, m![Row8, Blk % 8 # 16, G128]>(h),
            )
            .fetch::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .to_trf()
    };
    let lanes = [half_lanes(device, 0), half_lanes(device, 1)];
    Quantized8 { scales, lanes }
}

/// Half `h`'s FP32 sums of each slice's 2 output rows for the eight rows.
fn half_sums8(
    device: &mut Device,
    w: &GateUp,
    x: &Quantized8,
    h: usize,
) -> DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2, Row8, 1 # 8]> {
    let ws: VrfTensor<f32, Chip, GCl, GSl, m![Blk % 8, 1 # 8]> = device
        .sub
        .begin(w.scales.view().tile::<m![Blk / 8], 1, m![Blk % 8 # 16]>(h))
        .fetch::<m![Blk % 8], m![1 # 8]>()
        .collect::<m![Blk % 8], m![1 # 8]>()
        .to_vrf();
    let xs: GScales8 = device
        .sub
        .begin(
            x.scales
                .view()
                .tile::<m![Blk / 8], 1, m![Row8, Blk % 8 # 16, 1 # 8]>(h),
        )
        .fetch::<m![Blk % 8, Row8], m![1 # 8]>()
        .collect::<m![Blk % 8, Row8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(
            w.codes
                .view()
                .tile::<m![Blk / 8], 1, m![Blk % 8 # 16, Narrow % 2, G128]>(h),
        )
        .fetch::<m![Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![Narrow % 2, Blk % 8, G128 / 64, Row8], m![G128 % 64], _, _, _>(
            &x.lanes[h],
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Narrow % 2, Blk % 8, Row8]>()
        .contract_lane::<m![Narrow % 2, Blk % 8, Row8], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &xs)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ws)
        .vector_intra_slice_reduce::<Blk, m![Narrow % 2, Row8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// The gate (cluster 0) and up (cluster 1) FP32 sums of eight rows, both halves added, each
/// row's 2 sums of the slice in 8 bytes.
fn gate_up_sums8(
    device: &mut Device,
    w: &GateUp,
    x: &Quantized8,
) -> DmTensor<f32, Chip, GCl, GSl, m![Row8, Narrow % 2]> {
    let first = half_sums8(device, w, x, 0);
    let second = half_sums8(device, w, x, 1);
    let second: VrfTensor<f32, Chip, GCl, GSl, m![Row8, Narrow % 2, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Row8, Narrow % 2], m![1 # 8]>()
        .collect::<m![Row8, Narrow % 2], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Row8, Narrow % 2], m![1 # 8]>()
        .collect::<m![Row8, Narrow % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![Row8], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit()
}

/// Check kernel: pick 0's expert's gate and up FP32 sums for eight rows, each in the first of 8.
#[device(chip = 1)]
pub fn gate_up8(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    x: &HbmTensor<bf16, Chip, m![Row8, Hidden]>,
    out: &mut HbmTensor<f32, Chip, m![Proj, Narrow / 2, Row8, Narrow % 2]>,
) {
    let xs = load_x8(device, x);
    let q = quantize8(device, &xs);
    // SAFETY: one row: pick `k` is the `k`-th eight-byte pair.
    let pairs: HbmTensorView<'_, i32, Chip, m![Picks, 1 # 2]> = unsafe { picked.view().reshape() };
    let e: i32 = pairs
        .tile::<m![Picks], 1, m![1 # 8, 1 # 2]>(0)
        .to_spm(&mut device.tdma);
    let w = load_gate_up(device, bank, e as usize * EXPERT_STRIDE);
    let sums = gate_up_sums8(device, &w, &q);
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

// --- SwiGLU, down and weighting of eight rows: `qwen4_bank`'s E4 helpers with rows for experts. ---

type Gu8 = DmTensor<f32, Chip, m![1 # 2], CSl, m![Proj, Row8, G128 % 16]>;
type Compact8 = DmTensor<bf16, Chip, m![1 # 2], CSl, m![Row8, G128 % 16]>;
type First8 = DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![Row8, G128 % 16]>;
type Groups8 =
    DmTensor<bf16, Chip, DCl, m![Hidden / 128 % 8, NBlk, G128 / 16], m![Row8, 1 # 8, G128 % 16]>;
type Quad8 = DmTensor<bf16, Chip, DCl, DSl, m![Row8, Hidden % 4]>;
/// Eight rows' terms in 256-byte runs.
pub(crate) type Run8 = DmTensor<bf16, Chip, DCl, RSl, m![Row8, Hidden % 128]>;

fn gather8(device: &mut Device, sums: DmTensor<f32, Chip, GCl, GSl, m![Row8, Narrow % 2]>) -> Gu8 {
    // SAFETY: rows 2j, 2j + 1 of 512 are rows (j / 64, 2 (j % 64) ..) of [4, 128] in order.
    let sums: DmTensor<f32, Chip, GCl, m![NBlk, G128 / 2], m![Row8, G128 % 2]> =
        unsafe { sums.reshape() };
    let mut gu: Gu8 = DmTensor::new();
    sums.view().to_dm_view(&mut device.tdma, gu.view_mut());
    gu
}

/// `bf16(bf16(silu(g)) u)` of the eight rows' rounded gate and up sums, as `activate4`.
fn activate8(device: &mut Device, gu: &Gu8) -> Compact8 {
    type T = m![Row8, G128 % 16 / 8];
    type P = m![G128 % 8];
    type Nw = m![Row8, G128 % 16 / 4];
    type Hf = m![G128 % 4];
    let rounded: DmTensor<bf16, Chip, m![1 # 2], CSl, m![Proj, Row8, G128 % 16]> = device
        .main
        .begin(gu.view())
        .fetch::<m![Proj, Row8, G128 % 16 / 8], P>()
        .collect::<m![Proj, Row8, G128 % 16 / 8], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Proj, Row8, G128 % 16 / 4], Hf>()
        .vector_widen_concat::<m![Proj, Row8, G128 % 16 / 8], P>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let activated: DmTensor<bf16, Chip, m![1 # 2], CSl, m![Row8, G128 % 16]> = device
        .main
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, Row8, G128 % 16]>(0),
        )
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let u: VrfTensor<f32, Chip, m![1 # 2], CSl, m![Row8, G128 % 16]> = device
        .sub
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, Row8, G128 % 16]>(1),
        )
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    device
        .main
        .begin(activated.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<P>()
        .commit()
}

fn spread8(device: &mut Device, h: &Compact8) -> First8 {
    let mut first: First8 = DmTensor::new();
    h.view().to_dm_view(&mut device.tdma, first.view_mut());
    first
}

/// The first group's eight rows switched into all 8 groups of each cluster, as `replicate4`.
fn replicate8(device: &mut Device, first: &First8) -> Groups8 {
    let slots: DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![Row8, 1 # 8, G128 % 16]> =
        device
            .main
            .begin(first.view())
            .fetch::<m![Row8], m![G128 % 16]>()
            .fetch_cast::<f32>()
            .switch::<m![1 # 8, NBlk, G128 / 16], m![Row8, 1 # 8]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            })
            .collect::<m![Row8, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Row8, 1 # 8, G128 % 16 / 4], m![G128 % 4]>()
            .vector_widen_concat::<m![Row8, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_final()
            .cast::<bf16, m![G128 % 8 # 16]>()
            .commit_trim::<m![G128 % 8]>()
            .commit();
    // SAFETY: every group holds the same slot 0, as the switch replicated it.
    unsafe { slots.reshape() }
}

/// `h`'s activation scales and codes of eight rows in every down slice.
struct HQuant8 {
    scales: DmTensor<f32, Chip, DCl, DSl, m![Row8, NBlk, 1 # 8]>,
    codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![Row8, NBlk, G128]>,
}

fn quantize_h8(device: &mut Device, groups: &Groups8) -> HQuant8 {
    let groups = groups
        .view()
        .tile::<m![1 # 8], 1, m![Row8, 1 # 8, G128 % 16]>(0);
    let scales: DmTensor<f32, Chip, DCl, DSl, m![Row8, NBlk, 1 # 8]> = device
        .main
        .begin(groups.clone())
        .fetch::<m![Row8], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![Row8, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Row8, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Row8, NBlk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, DCl, DSl, m![Row8, NBlk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![Row8, NBlk], m![1 # 8]>()
        .collect::<m![Row8, NBlk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![Row8, NBlk, G128]> = device
        .main
        .begin(groups)
        .fetch::<m![Row8], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![Row8, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row8, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![Row8, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    HQuant8 { scales, codes }
}

/// `bf16(down h)` of eight rows, 4 output rows a slice, each row's 4 values in 8 bytes.
fn down8(device: &mut Device, w: &Down, q: &HQuant8) -> Quad8 {
    let half = |device: &mut Device,
                h: usize|
     -> DmTensor<f32, Chip, DCl, DSl, m![Hidden % 4, Row8, 1 # 8]> {
        let act: VrfTensor<f32, Chip, DCl, DSl, m![NBlk % 2, Row8, 1 # 8]> = device
            .sub
            .begin(
                q.scales
                    .view()
                    .tile::<m![NBlk / 2], 1, m![Row8, NBlk % 2 # 4, 1 # 8]>(h),
            )
            .fetch::<m![NBlk % 2, Row8], m![1 # 8]>()
            .collect::<m![NBlk % 2, Row8], m![1 # 8]>()
            .to_vrf();
        let scale: VrfTensor<f32, Chip, DCl, DSl, m![NBlk % 2, 1 # 8]> = device
            .sub
            .begin(w.scales.view().tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4]>(h))
            .fetch::<m![NBlk % 2], m![1 # 8]>()
            .collect::<m![NBlk % 2], m![1 # 8]>()
            .to_vrf();
        let lanes: TrfTensor<f8e4m3, Chip, DCl, DSl, m![1], m![Row8, NBlk % 2, G128]> = device
            .sub
            .begin(
                q.codes
                    .view()
                    .tile::<m![NBlk / 2], 1, m![Row8, NBlk % 2 # 4, G128]>(h),
            )
            .fetch::<m![Row8, NBlk % 2, G128 / 32], m![G128 % 32]>()
            .collect::<m![Row8, NBlk % 2, G128 / 32], m![G128 % 32]>()
            .to_trf();
        device
            .main
            .begin(
                w.codes
                    .view()
                    .tile::<m![NBlk / 2], 1, m![Hidden % 4 / 2, NBlk % 2 # 4, Hidden % 2, G128]>(h),
            )
            .fetch::<m![Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
            .collect::<m![Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
            .contract_outer::<m![Hidden % 4, NBlk % 2, G128 / 64, Row8], m![G128 % 64], _, _, _>(
                &lanes,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![Hidden % 4, NBlk % 2, Row8]>()
            .contract_lane::<m![Hidden % 4, NBlk % 2, Row8], m![1 # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &act)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
            .vector_intra_slice_reduce::<NBlk, m![Hidden % 4, Row8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    let first = half(device, 0);
    let second = half(device, 1);
    let second: VrfTensor<f32, Chip, DCl, DSl, m![Row8, Hidden % 4, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Row8, Hidden % 4], m![1 # 8]>()
        .collect::<m![Row8, Hidden % 4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Row8, Hidden % 4], m![1 # 8]>()
        .collect::<m![Row8, Hidden % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![Row8], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit()
}

fn runs8(device: &mut Device, y: &Quad8) -> Run8 {
    let mut run: Run8 = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, run.view_mut());
    run
}

/// `bf16(y_r w_r)` of each row `r`, `w` each row's FP32 weight.
fn scaled8(device: &mut Device, y: &Run8, w: &HbmTensor<f32, Chip, m![Row8, 1 # 8]>) -> Run8 {
    let w: DmTensor<f32, Chip, DCl, RSl, m![Row8, 1 # 8]> = w.to_dm(&mut device.tdma);
    let w: VrfTensor<f32, Chip, DCl, RSl, m![Row8, 1 # 8]> = device
        .sub
        .begin(w.view())
        .fetch::<m![Row8], m![1 # 8]>()
        .collect::<m![Row8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row8, Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_widen_concat::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// One expert over eight rows: each row's term `bf16(bf16(down h) w)`, as `qwen4_bank::four`.
pub(crate) fn expert8_body(
    device: &mut Device,
    bank: &HbmBuffer,
    base: usize,
    x: &HbmTensor<bf16, Chip, m![Row8, Hidden]>,
    w: &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
) -> Run8 {
    let xs = load_x8(device, x);
    let gu = load_gate_up(device, bank, base);
    let q = quantize8(device, &xs);
    let d = load_down(device, bank, base);
    let sums = gate_up_sums8(device, &gu, &q);
    drop(q);
    let u = gather8(device, sums);
    let h = activate8(device, &u);
    let f = spread8(device, &h);
    let g = replicate8(device, &f);
    let hq = quantize_h8(device, &g);
    let y = down8(device, &d, &hq);
    let r = runs8(device, &y);
    scaled8(device, &r, w)
}

/// Check kernel: pick 0's expert over eight rows, the terms `[Row8, Hidden]`.
#[device(chip = 1)]
pub fn expert8(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    x: &HbmTensor<bf16, Chip, m![Row8, Hidden]>,
    w: &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
    out: &mut HbmTensor<bf16, Chip, m![Row8, Hidden]>,
) {
    // SAFETY: one row: pick `k` is the `k`-th eight-byte pair.
    let pairs: HbmTensorView<'_, i32, Chip, m![Picks, 1 # 2]> = unsafe { picked.view().reshape() };
    let e: i32 = pairs
        .tile::<m![Picks], 1, m![1 # 8, 1 # 2]>(0)
        .to_spm(&mut device.tdma);
    let terms = expert8_body(device, bank, e as usize * EXPERT_STRIDE, x, w);
    // SAFETY: the runs are the hidden rows in order.
    let out: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Row8, Hidden / 1024, Hidden / 128 % 8, Hidden % 128],
    > = unsafe { out.view_mut().reshape() };
    terms.view().to_hbm_view(&mut device.tdma, out);
}

/// Two items' `expert8_body` with their passes interleaved (innergate prefill): one item's small
/// relayout DMAs and switch passes overlap the other's contractions and vector passes. B's
/// activations quantize after A's gate/up sums (each item's lanes take 16 KB of TRF a slice).
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert8_pair(
    device: &mut Device,
    bank: &HbmBuffer,
    (base_a, base_b): (usize, usize),
    (xa, xb): (
        &HbmTensor<bf16, Chip, m![Row8, Hidden]>,
        &HbmTensor<bf16, Chip, m![Row8, Hidden]>,
    ),
    (wa, wb): (
        &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
        &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
    ),
) -> (Run8, Run8) {
    let xsa = load_x8(device, xa);
    let gua = load_gate_up(device, bank, base_a);
    let xsb = load_x8(device, xb);
    let gub = load_gate_up(device, bank, base_b);
    let qa = quantize8(device, &xsa);
    let da = load_down(device, bank, base_a);
    let db = load_down(device, bank, base_b);
    let sa = gate_up_sums8(device, &gua, &qa);
    drop(qa);
    let qb = quantize8(device, &xsb);
    let ua = gather8(device, sa);
    let sb = gate_up_sums8(device, &gub, &qb);
    drop(qb);
    let ha = activate8(device, &ua);
    let ub = gather8(device, sb);
    let fa = spread8(device, &ha);
    let hb = activate8(device, &ub);
    let ga = replicate8(device, &fa);
    let fb = spread8(device, &hb);
    let hqa = quantize_h8(device, &ga);
    let gb = replicate8(device, &fb);
    let ya = down8(device, &da, &hqa);
    drop(hqa);
    let hqb = quantize_h8(device, &gb);
    let ra = runs8(device, &ya);
    let yb = down8(device, &db, &hqb);
    drop(hqb);
    let oa = scaled8(device, &ra, wa);
    let rb = runs8(device, &yb);
    let ob = scaled8(device, &rb, wb);
    (oa, ob)
}

// --- Pre-quantized rows (innergate prefill, 2026-12-13): a chunk's rows quantize once a layer, ---
// --- each item gathers its eight rows' codes and scales and switches them into every slice.   ---

/// Eight rows' FP8 codes, as `quantize8` makes them.
pub(crate) type Codes8 = HbmTensor<f8e4m3, Chip, m![Row8, Hidden]>;
/// Eight rows' block scales, each in the first of 8 lanes.
pub(crate) type Scales8 = HbmTensor<f32, Chip, m![Row8, Blk, 1 # 8]>;

/// `quantize8`'s result from codes and scales made beforehand: both broadcast through the switch to
/// every gate/up slice, with no vector work.
fn prequantized8(device: &mut Device, codes: &Codes8, scales: &Scales8) -> Quantized8 {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let x: HbmTensorView<'_, f8e4m3, Chip, m![Row8, Blk, G128]> = unsafe { codes.view().reshape() };
    let xs: DmTensor<f8e4m3, Chip, GCl, m![Narrow / 128, Blk, G128 / 32], m![Row8, G128 % 32]> =
        x.to_dm(&mut device.tdma);
    let all: DmTensor<f8e4m3, Chip, GCl, GSl, m![Row8, Blk, G128]> = device
        .main
        .begin(xs.view())
        .fetch::<m![Row8], m![G128 % 32]>()
        .switch::<GSl, m![Row8, Blk, G128 / 32]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk, G128 / 32], m![G128 % 32]>()
        .commit_trim::<m![G128 % 32]>()
        .commit();
    let ss: DmTensor<f32, Chip, GCl, m![Narrow / 256, Row8, Blk], m![1 # 8]> =
        scales.to_dm(&mut device.tdma);
    let scales: DmTensor<f32, Chip, GCl, GSl, m![Row8, Blk, 1 # 8]> = device
        .main
        .begin(ss.view())
        .fetch::<m![1], m![1 # 8]>()
        .switch::<GSl, m![Row8, Blk]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let half_lanes = |device: &mut Device, h: usize| -> GLanes8 {
        device
            .sub
            .begin(
                all.view()
                    .tile::<m![Blk / 8], 1, m![Row8, Blk % 8 # 16, G128]>(h),
            )
            .fetch::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .to_trf()
    };
    let lanes = [half_lanes(device, 0), half_lanes(device, 1)];
    Quantized8 { scales, lanes }
}

/// `expert8_pair` from pre-quantized rows.
pub(crate) fn expert8_pair_q(
    device: &mut Device,
    bank: &HbmBuffer,
    (base_a, base_b): (usize, usize),
    (ca, sa_): (&Codes8, &Scales8),
    (cb, sb_): (&Codes8, &Scales8),
    (wa, wb): (
        &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
        &HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
    ),
) -> (Run8, Run8) {
    let gua = load_gate_up(device, bank, base_a);
    let gub = load_gate_up(device, bank, base_b);
    let qa = prequantized8(device, ca, sa_);
    let da = load_down(device, bank, base_a);
    let db = load_down(device, bank, base_b);
    let sa = gate_up_sums8(device, &gua, &qa);
    drop(qa);
    let qb = prequantized8(device, cb, sb_);
    let ua = gather8(device, sa);
    let sb = gate_up_sums8(device, &gub, &qb);
    drop(qb);
    let ha = activate8(device, &ua);
    let ub = gather8(device, sb);
    let fa = spread8(device, &ha);
    let hb = activate8(device, &ub);
    let ga = replicate8(device, &fa);
    let fb = spread8(device, &hb);
    let hqa = quantize_h8(device, &ga);
    let gb = replicate8(device, &fb);
    let ya = down8(device, &da, &hqa);
    drop(hqa);
    let hqb = quantize_h8(device, &gb);
    let ra = runs8(device, &ya);
    let yb = down8(device, &db, &hqb);
    drop(hqb);
    let oa = scaled8(device, &ra, wa);
    let rb = runs8(device, &yb);
    let ob = scaled8(device, &rb, wb);
    (oa, ob)
}

/// The quantization of a chunk's 128 rows, as `quantize8` does each: a slice takes 4 blocks of a row.
pub(crate) fn quantize_chunk<Rows: AxisName>(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![Rows, Hidden]>,
    codes: &mut HbmTensor<f8e4m3, Chip, m![Rows, Hidden]>,
    scales: &mut HbmTensor<f32, Chip, m![Rows, Blk, 1 # 8]>,
) {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let xv: HbmTensorView<'_, bf16, Chip, m![Rows, Blk, G128]> = unsafe { x.view().reshape() };
    let xd: DmTensor<bf16, Chip, m![Rows / 64], m![Rows % 64, Blk / 4], m![Blk % 4, G128]> =
        xv.to_dm(&mut device.tdma);
    let s: DmTensor<f32, Chip, m![Rows / 64], m![Rows % 64, Blk / 4], m![Blk % 4, 1 # 8]> = device
        .main
        .begin(xd.view())
        .fetch::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Blk % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Blk % 4], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, m![Rows / 64], m![Rows % 64, Blk / 4], m![Blk % 4, 1 # 8]> =
        device
            .sub
            .begin(s.view())
            .fetch::<m![Blk % 4], m![1 # 8]>()
            .collect::<m![Blk % 4], m![1 # 8]>()
            .to_vrf();
    let c: DmTensor<f8e4m3, Chip, m![Rows / 64], m![Rows % 64, Blk / 4], m![Blk % 4, G128]> =
        device
            .main
            .begin(xd.view())
            .fetch::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Blk % 4, G128 / 4], m![G128 % 4]>()
            .vector_fp_div(&all)
            .vector_widen_concat::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![G128 % 8 # 32]>()
            .commit_trim::<m![G128 % 8]>()
            .commit();
    // SAFETY: as above.
    let cv: HbmTensorViewMut<'_, f8e4m3, Chip, m![Rows, Blk, G128]> =
        unsafe { codes.view_mut().reshape() };
    c.view().to_hbm_view(&mut device.tdma, cv);
    s.view().to_hbm_view(&mut device.tdma, scales.view_mut());
}

/// A pair of items' loads: both experts' weights, rows and weights (innergate prefill).
pub(crate) struct PairLoads {
    pub(crate) gua: GateUp,
    pub(crate) gub: GateUp,
    pub(crate) da: Down,
    pub(crate) db: Down,
    pub(crate) ca: Codes8,
    pub(crate) cb: Codes8,
    pub(crate) sa: Scales8,
    pub(crate) sb: Scales8,
    pub(crate) wa: HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
    pub(crate) wb: HbmTensor<f32, Chip, m![Row8, 1 # 8]>,
}

/// `expert8_pair_q` over loads made beforehand; `mid` runs after the last relayout the chain waits
/// on before the down products, so the DMAs it issues (the next pair's loads) overlap them.
pub(crate) fn expert8_pair_l<T>(
    device: &mut Device,
    l: &PairLoads,
    mid: impl FnOnce(&mut Device) -> T,
) -> (Run8, Run8, T) {
    let qa = prequantized8(device, &l.ca, &l.sa);
    let sa = gate_up_sums8(device, &l.gua, &qa);
    drop(qa);
    let qb = prequantized8(device, &l.cb, &l.sb);
    let ua = gather8(device, sa);
    let sb = gate_up_sums8(device, &l.gub, &qb);
    drop(qb);
    let ha = activate8(device, &ua);
    let ub = gather8(device, sb);
    let fa = spread8(device, &ha);
    let hb = activate8(device, &ub);
    let ga = replicate8(device, &fa);
    let fb = spread8(device, &hb);
    let next = mid(device);
    let hqa = quantize_h8(device, &ga);
    let gb = replicate8(device, &fb);
    let ya = down8(device, &l.da, &hqa);
    drop(hqa);
    let hqb = quantize_h8(device, &gb);
    let ra = runs8(device, &ya);
    let yb = down8(device, &l.db, &hqb);
    drop(hqb);
    let oa = scaled8(device, &ra, &l.wa);
    let rb = runs8(device, &yb);
    let ob = scaled8(device, &rb, &l.wb);
    (oa, ob, next)
}

// --- All sixteen items' rows gathered once a launch (innergate prefill, 2026-12-13). ---

use super::qwen4_prefill::Items;
/// Sixteen items' rows as FP8 codes, item-major.
pub(crate) type Codes16 = HbmTensor<f8e4m3, Chip, m![Items, Row8, Blk, G128]>;
/// Sixteen items' rows' block scales.
pub(crate) type Scales16 = HbmTensor<f32, Chip, m![Items, Row8, Blk, 1 # 8]>;
/// Sixteen items' rows' routing weights.
pub(crate) type Weights16 = HbmTensor<f32, Chip, m![Items, Row8, 1 # 8]>;

/// `prequantized8` of item `i`, read straight from the launch's gathered rows.
fn prequantized_at(
    device: &mut Device,
    codes: &Codes16,
    scales: &Scales16,
    i: usize,
) -> Quantized8 {
    let xs: DmTensor<f8e4m3, Chip, GCl, m![Narrow / 128, Blk, G128 / 32], m![Row8, G128 % 32]> =
        codes
            .view()
            .tile::<m![Items], 1, m![Items = 1 # 16, Row8, Blk, G128]>(i)
            .to_dm(&mut device.tdma);
    let all: DmTensor<f8e4m3, Chip, GCl, GSl, m![Row8, Blk, G128]> = device
        .main
        .begin(xs.view())
        .fetch::<m![Row8], m![G128 % 32]>()
        .switch::<GSl, m![Row8, Blk, G128 / 32]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk, G128 / 32], m![G128 % 32]>()
        .commit_trim::<m![G128 % 32]>()
        .commit();
    let ss: DmTensor<f32, Chip, GCl, m![Narrow / 256, Row8, Blk], m![1 # 8]> = scales
        .view()
        .tile::<m![Items], 1, m![Items = 1 # 16, Row8, Blk, 1 # 8]>(i)
        .to_dm(&mut device.tdma);
    let scales: DmTensor<f32, Chip, GCl, GSl, m![Row8, Blk, 1 # 8]> = device
        .main
        .begin(ss.view())
        .fetch::<m![1], m![1 # 8]>()
        .switch::<GSl, m![Row8, Blk]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Row8, Blk], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let half_lanes = |device: &mut Device, h: usize| -> GLanes8 {
        device
            .sub
            .begin(
                all.view()
                    .tile::<m![Blk / 8], 1, m![Row8, Blk % 8 # 16, G128]>(h),
            )
            .fetch::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Row8, Blk % 8, G128 / 32], m![G128 % 32]>()
            .to_trf()
    };
    let lanes = [half_lanes(device, 0), half_lanes(device, 1)];
    Quantized8 { scales, lanes }
}

/// `scaled8` with item `i`'s weights read from the launch's table.
fn scaled_at(device: &mut Device, y: &Run8, ws: &Weights16, i: usize) -> Run8 {
    let w: DmTensor<f32, Chip, DCl, RSl, m![Row8, 1 # 8]> = ws
        .view()
        .tile::<m![Items], 1, m![Items = 1 # 16, Row8, 1 # 8]>(i)
        .to_dm(&mut device.tdma);
    let w: VrfTensor<f32, Chip, DCl, RSl, m![Row8, 1 # 8]> = device
        .sub
        .begin(w.view())
        .fetch::<m![Row8], m![1 # 8]>()
        .collect::<m![Row8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row8, Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_widen_concat::<m![Row8, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// A pair's expert weights.
pub(crate) struct PairWeights {
    pub(crate) gua: GateUp,
    pub(crate) gub: GateUp,
    pub(crate) da: Down,
    pub(crate) db: Down,
}

/// Items `2 pair` and `2 pair + 1` of a launch over weights loaded beforehand; `mid` as in
/// `expert8_pair_l`.
pub(crate) fn expert8_pair_at<T>(
    device: &mut Device,
    l: &PairWeights,
    (codes, scales, ws): (&Codes16, &Scales16, &Weights16),
    pair: usize,
    mid: impl FnOnce(&mut Device) -> T,
) -> (Run8, Run8, T) {
    let (ia, ib) = (2 * pair, 2 * pair + 1);
    let qa = prequantized_at(device, codes, scales, ia);
    let sa = gate_up_sums8(device, &l.gua, &qa);
    drop(qa);
    let qb = prequantized_at(device, codes, scales, ib);
    let ua = gather8(device, sa);
    let sb = gate_up_sums8(device, &l.gub, &qb);
    drop(qb);
    let ha = activate8(device, &ua);
    let ub = gather8(device, sb);
    let fa = spread8(device, &ha);
    let hb = activate8(device, &ub);
    let ga = replicate8(device, &fa);
    let fb = spread8(device, &hb);
    let next = mid(device);
    let hqa = quantize_h8(device, &ga);
    let gb = replicate8(device, &fb);
    let ya = down8(device, &l.da, &hqa);
    drop(hqa);
    let hqb = quantize_h8(device, &gb);
    let ra = runs8(device, &ya);
    let yb = down8(device, &l.db, &hqb);
    drop(hqb);
    let oa = scaled_at(device, &ra, ws, ia);
    let rb = runs8(device, &yb);
    let ob = scaled_at(device, &rb, ws, ib);
    (oa, ob, next)
}
