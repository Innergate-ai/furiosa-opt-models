//! `qwen4_bank`'s routed experts with a user's eight experts in one group instead of two groups of
//! four (innergate, 2026-12-25): a group of four costs a launch a chain of ~18 passes, their VRF
//! and TRF loads and four copies between the clusters, one after the other, each mostly fixed cost;
//! with eight a group a launch has 16 groups instead of 32, half the passes with twice the data.
//! The arithmetic of `bank_rows16_early` kept exactly: the same passes over the `E8x` axis, the
//! terms added in the same order, so the bits.

use super::qwen4_bank::{
    plus_v, quantize, rows_word, runs, store_row, Blk, Chip, CSl, DCl, DownCodes, DSl, FLOOR, G128,
    GCl, GSl, GuCodes, MAGNITUDE, NBlk, Proj, Quad, Quantized, RSl, RECIPROCAL, Run, RowsPicked,
    RowsWeights, RowsX, U16, Weights, XGroups,
};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE, SCALES_AT};
use super::qwen4_route::Picks;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

/// `QWEN4_BANK8=0`: decode's experts in two groups of four a user.
pub(crate) fn bank8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BANK8").map_or(true, |v| v != "0"))
}

// The eight experts of one user in a group's passes.
axes![E8x = 8];

type HalfSums8 = DmTensor<f32, Chip, GCl, GSl, m![E8x, Narrow % 2, 1 # 8]>;
type Sums8 = DmTensor<f32, Chip, GCl, GSl, m![E8x, Narrow % 2]>;
type Gu8 = DmTensor<f32, Chip, m![1 # 2], CSl, m![Proj, E8x, G128 % 16]>;
type Compact8 = DmTensor<bf16, Chip, m![1 # 2], CSl, m![E8x, G128 % 16]>;
type First8 = DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![E8x, G128 % 16]>;
type Groups8 =
    DmTensor<bf16, Chip, DCl, m![Hidden / 128 % 8, NBlk, G128 / 16], m![E8x, 1 # 8, G128 % 16]>;
type Quad8 = DmTensor<bf16, Chip, DCl, DSl, m![E8x, Hidden % 4]>;
type Run8 = DmTensor<bf16, Chip, DCl, RSl, m![E8x, Hidden % 128]>;
type DownSums8 = DmTensor<f32, Chip, DCl, DSl, m![E8x, Hidden % 4, 1 # 8]>;

/// The eight experts' gate/up and down scales, a group's own or a user's part of all users'.
pub(crate) type GuScales<'a> = DmTensorView<'a, f32, Chip, GCl, GSl, m![E8x, Blk]>;
pub(crate) type DownScales<'a> = DmTensorView<'a, f32, Chip, DCl, DSl, m![E8x, NBlk]>;
/// A user's weights in every slice of the down projection.
pub(crate) type QuadWeights<'a> = DmTensorView<'a, f32, Chip, DCl, DSl, m![E8x, 1 # 8]>;

/// One user's eight experts' operands.
pub(crate) struct OctLoads {
    xd: XGroups,
    weights: Weights,
    gu: DmTensor<f8e4m3, Chip, GCl, GSl, m![E8x, Blk, Narrow % 2, G128]>,
    gu_scales: DmTensor<f32, Chip, GCl, GSl, m![E8x, Blk]>,
    down: DmTensor<f8e4m3, Chip, DCl, DSl, m![E8x, Hidden % 4 / 2, NBlk, Hidden % 2, G128]>,
    down_scales: DmTensor<f32, Chip, DCl, DSl, m![E8x, NBlk]>,
}

impl OctLoads {
    fn scales(&self) -> (GuScales<'_>, DownScales<'_>) {
        (self.gu_scales.view(), self.down_scales.view())
    }
    pub(crate) fn new() -> Self {
        Self {
            xd: DmTensor::new(),
            weights: DmTensor::new(),
            gu: DmTensor::new(),
            gu_scales: DmTensor::new(),
            down: DmTensor::new(),
            down_scales: DmTensor::new(),
        }
    }
}

/// `half_sums4` of the eight experts in one pass: they share the row in the TRF.
fn half_sums8(device: &mut Device, q: &OctLoads, scales: GuScales<'_>, x: &Quantized, h: usize) -> HalfSums8 {
    let scale: VrfTensor<f32, Chip, GCl, GSl, m![E8x, Blk % 8, 1 # 8]> = device
        .sub
        .begin(scales.tile::<m![Blk / 8], 1, m![E8x, Blk % 8 # 16]>(h))
        .fetch::<m![E8x, Blk % 8], m![1 # 8]>()
        .collect::<m![E8x, Blk % 8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(
            q.gu.view()
                .tile::<m![Blk / 8], 1, m![E8x, Blk % 8 # 16, Narrow % 2, G128]>(h),
        )
        .fetch::<m![E8x, Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![E8x, Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![E8x, Narrow % 2, Blk % 8, G128 / 64], m![G128 % 64], _, _, _>(
            &x.lanes[h],
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![E8x, Narrow % 2, Blk % 8]>()
        .contract_lane::<m![E8x, Narrow % 2, Blk % 8], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x.scales[h])
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<Blk, m![E8x, Narrow % 2], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// `gate_up_sums4` of the eight experts, a pass for all.
fn gate_up_sums8(
    device: &mut Device,
    q: &OctLoads,
    scales: GuScales<'_>,
    x: &Quantized,
    between: impl FnOnce(&mut Device),
) -> Sums8 {
    let first = half_sums8(device, q, scales.clone(), x, 0);
    between(device);
    let second = half_sums8(device, q, scales, x, 1);
    let second: VrfTensor<f32, Chip, GCl, GSl, m![E8x, Narrow % 2, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![E8x, Narrow % 2], m![1 # 8]>()
        .collect::<m![E8x, Narrow % 2], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![E8x, Narrow % 2], m![1 # 8]>()
        .collect::<m![E8x, Narrow % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![E8x], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit()
}

/// `gather4` of the eight experts' sums.
fn gather8(device: &mut Device, sums: Sums8) -> Gu8 {
    // SAFETY: as in `gather`, per expert.
    let sums: DmTensor<f32, Chip, GCl, m![NBlk, G128 / 2], m![E8x, G128 % 2]> =
        unsafe { sums.reshape() };
    let mut gu: Gu8 = DmTensor::new();
    sums.view().to_dm_view(&mut device.tdma, gu.view_mut());
    gu
}

/// `activate4` of the eight experts, a pass for all.
fn activate8(device: &mut Device, gu: &Gu8) -> Compact8 {
    type T = m![E8x, G128 % 16 / 8];
    type P = m![G128 % 8];
    type Nw = m![E8x, G128 % 16 / 4];
    type Hf = m![G128 % 4];
    let rounded: DmTensor<bf16, Chip, m![1 # 2], CSl, m![Proj, E8x, G128 % 16]> = device
        .main
        .begin(gu.view())
        .fetch::<m![Proj, E8x, G128 % 16 / 8], P>()
        .collect::<m![Proj, E8x, G128 % 16 / 8], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Proj, E8x, G128 % 16 / 4], Hf>()
        .vector_widen_concat::<m![Proj, E8x, G128 % 16 / 8], P>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let activated: DmTensor<bf16, Chip, m![1 # 2], CSl, m![E8x, G128 % 16]> = device
        .main
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, E8x, G128 % 16]>(0),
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
    let u: VrfTensor<f32, Chip, m![1 # 2], CSl, m![E8x, G128 % 16]> = device
        .sub
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, E8x, G128 % 16]>(1),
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

/// `spread4` of the eight experts' rows.
fn spread8(device: &mut Device, h: &Compact8) -> First8 {
    let mut first: First8 = DmTensor::new();
    h.view().to_dm_view(&mut device.tdma, first.view_mut());
    first
}

/// `replicate4` of the eight experts, one switch pass.
fn replicate8(device: &mut Device, first: &First8) -> Groups8 {
    let slots: DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![E8x, 1 # 8, G128 % 16]> =
        device
            .main
            .begin(first.view())
            .fetch::<m![E8x], m![G128 % 16]>()
            .fetch_cast::<f32>()
            .switch::<m![1 # 8, NBlk, G128 / 16], m![E8x, 1 # 8]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            })
            .collect::<m![E8x, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![E8x, 1 # 8, G128 % 16 / 4], m![G128 % 4]>()
            .vector_widen_concat::<m![E8x, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_final()
            .cast::<bf16, m![G128 % 8 # 16]>()
            .commit_trim::<m![G128 % 8]>()
            .commit();
    // SAFETY: every group holds the same slot 0, as the switch replicated it.
    unsafe { slots.reshape() }
}

struct HQuant8 {
    scales: DmTensor<f32, Chip, DCl, DSl, m![E8x, NBlk, 1 # 8]>,
    codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![E8x, NBlk, G128]>,
}

/// `quantize_h4` of the eight experts' rows, a pass for all.
fn quantize_h8(device: &mut Device, g: &Groups8) -> HQuant8 {
    let slot = || g.view().tile::<m![1 # 8], 1, m![E8x, 1 # 8, G128 % 16]>(0);
    let scales: DmTensor<f32, Chip, DCl, DSl, m![E8x, NBlk, 1 # 8]> = device
        .main
        .begin(slot())
        .fetch::<m![E8x], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![E8x, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![E8x, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![E8x, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![E8x, NBlk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, DCl, DSl, m![E8x, NBlk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![E8x, NBlk], m![1 # 8]>()
        .collect::<m![E8x, NBlk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![E8x, NBlk, G128]> = device
        .main
        .begin(slot())
        .fetch::<m![E8x], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![E8x, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![E8x, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E8x, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![E8x, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    HQuant8 { scales, codes }
}

/// `down_half4` of the eight experts' rows, half `h` in one pass.
fn down_half8(device: &mut Device, q: &OctLoads, scales: DownScales<'_>, x: &HQuant8, h: usize) -> DownSums8 {
    let act: VrfTensor<f32, Chip, DCl, DSl, m![E8x, NBlk % 2, 1 # 8]> = device
        .sub
        .begin(
            x.scales
                .view()
                .tile::<m![NBlk / 2], 1, m![E8x, NBlk % 2 # 4, 1 # 8]>(h),
        )
        .fetch::<m![E8x, NBlk % 2], m![1 # 8]>()
        .collect::<m![E8x, NBlk % 2], m![1 # 8]>()
        .to_vrf();
    let scale: VrfTensor<f32, Chip, DCl, DSl, m![E8x, NBlk % 2, 1 # 8]> = device
        .sub
        .begin(
            scales
                .tile::<m![NBlk / 2], 1, m![E8x, NBlk % 2 # 4]>(h),
        )
        .fetch::<m![E8x, NBlk % 2], m![1 # 8]>()
        .collect::<m![E8x, NBlk % 2], m![1 # 8]>()
        .to_vrf();
    let lanes: TrfTensor<f8e4m3, Chip, DCl, DSl, m![1], m![E8x, NBlk % 2, G128]> = device
        .sub
        .begin(
            x.codes
                .view()
                .tile::<m![NBlk / 2], 1, m![E8x, NBlk % 2 # 4, G128]>(h),
        )
        .fetch::<m![E8x, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .collect::<m![E8x, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .to_trf();
    device
        .main
        .begin(
            q.down
                .view()
                .tile::<m![NBlk / 2], 1, m![E8x, Hidden % 4 / 2, NBlk % 2 # 4, Hidden % 2, G128]>(h),
        )
        .fetch::<m![E8x, Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .collect::<m![E8x, Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![E8x, Hidden % 4, NBlk % 2, G128 / 64], m![G128 % 64], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![E8x, Hidden % 4, NBlk % 2]>()
        .contract_lane::<m![E8x, Hidden % 4, NBlk % 2], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &act)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<NBlk, m![E8x, Hidden % 4], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// `down_sum4` of the eight experts: the two halves added and rounded.
fn down_sum8(device: &mut Device, first: &DownSums8, second: &DownSums8) -> Quad8 {
    let second: VrfTensor<f32, Chip, DCl, DSl, m![E8x, Hidden % 4, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![E8x, Hidden % 4], m![1 # 8]>()
        .collect::<m![E8x, Hidden % 4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![E8x, Hidden % 4], m![1 # 8]>()
        .collect::<m![E8x, Hidden % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![E8x], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit()
}

/// `runs4` of the eight experts' rows.
fn runs8(device: &mut Device, y: &Quad8) -> Run8 {
    let mut run: Run8 = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, run.view_mut());
    run
}

/// `scaled4` over all eight experts of the user in one pass.
fn scaled8(device: &mut Device, y: &Run8, weights: &Weights) -> Run8 {
    // SAFETY: 8 picks are the 8 experts in order.
    let w: DmTensorView<'_, f32, Chip, DCl, RSl, m![E8x, 1 # 8]> =
        unsafe { weights.view().reshape() };
    let w: VrfTensor<f32, Chip, DCl, RSl, m![E8x, 1 # 8]> = device
        .sub
        .begin(w)
        .fetch::<m![E8x], m![1 # 8]>()
        .collect::<m![E8x], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![E8x, Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![E8x, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E8x, Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_widen_concat::<m![E8x, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// Stage 0 of [`load_oct`] without the weights.
pub(crate) fn load_x(device: &mut Device, x: &RowsX, u: usize, q: &mut OctLoads) {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let xv: HbmTensorView<'_, bf16, Chip, m![U16, Blk, G128]> = unsafe { x.view().reshape() };
    xv.tile::<m![U16], 1, m![U16 = 1 # 16, Blk, G128]>(u)
        .to_dm_view(&mut device.tdma, q.xd.view_mut());
}

/// DMA `stage` of loading user `u`'s eight experts `words`: the row and weights, then each
/// expert's gate/up codes and scales, down codes and scales. One transfer a stage: the next
/// transfer's issue waits for the engine and holds back the compute after it, so the caller puts
/// compute between stages.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_oct(
    device: &mut Device,
    bank: &HbmBuffer,
    words: (usize, usize),
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut OctLoads,
    stage: usize,
) {
    if stage == 0 {
        load_x(device, x, u, q);
        weights
            .view()
            .tile::<m![U16], 1, m![U16 = 1 # 16, Picks, 1 # 8]>(u)
            .to_dm_view(&mut device.tdma, q.weights.view_mut());
        return;
    }
    let (k, part) = ((stage - 1) / 4, (stage - 1) % 4);
    // `k` stays the expert's place in the group: the loads below go to its tile.
    let word = if k < 4 { words.0 } else { words.1 };
    let expert = match k % 4 {
        0 => word % 256,
        1 => word / 256 % 256,
        2 => word / 65536 % 256,
        _ => word / 16777216,
    };
    let base = expert * EXPERT_STRIDE;
    let at = base + 2 * PART_STRIDE;
    match part {
        0 => HbmTensorView::<f8e4m3, Chip, GuCodes>::new(bank, base)
            .to_dm_view(
                &mut device.tdma,
                q.gu
                    .view_mut()
                    .tile::<m![E8x], 1, m![E8x = 1 #{!} 8, Blk, Narrow % 2, G128]>(k),
            ),
        1 => HbmTensorView::<f32, Chip, m![Proj, Narrow / 4 # 16512, Blk]>::new(
            bank,
            base + SCALES_AT,
        )
        .to_dm_view(
            &mut device.tdma,
            q.gu_scales
                .view_mut()
                .tile::<m![E8x], 1, m![E8x = 1 #{!} 8, Blk]>(k),
        ),
        2 => HbmTensorView::<f8e4m3, Chip, DownCodes>::new(bank, at)
            .to_dm_view(
                &mut device.tdma,
                q.down
                    .view_mut()
                    .tile::<m![E8x], 1, m![E8x = 1 #{!} 8, Hidden % 4 / 2, NBlk, Hidden % 2, G128]>(k),
            ),
        _ => HbmTensorView::<f32, Chip, m![Hidden / 4, NBlk]>::new(bank, at + SCALES_AT)
            .to_dm_view(
                &mut device.tdma,
                q.down_scales
                    .view_mut()
                    .tile::<m![E8x], 1, m![E8x = 1 #{!} 8, NBlk]>(k),
            ),
    }
}

/// A user's eight experts up to their rows, before the weights, as the down projection leaves them.
fn oct_quads(
    device: &mut Device,
    q: &OctLoads,
    (gu_scales, down_scales): (GuScales<'_>, DownScales<'_>),
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> Quad8 {
    prefetch(device, 0);
    prefetch(device, 1);
    prefetch(device, 2);
    prefetch(device, 3);
    let xq = quantize(device, &q.xd);
    prefetch(device, 4);
    prefetch(device, 5);
    let first = gate_up_sums8(device, q, gu_scales, &xq, |device: &mut Device| {
        prefetch(device, 6);
        prefetch(device, 7);
    });
    drop(xq);
    let gu = gather8(device, first);
    prefetch(device, 8);
    prefetch(device, 9);
    prefetch(device, 10);
    prefetch(device, 11);
    let h = activate8(device, &gu);
    let first = spread8(device, &h);
    prefetch(device, 12);
    prefetch(device, 13);
    prefetch(device, 14);
    prefetch(device, 15);
    prefetch(device, 16);
    prefetch(device, 17);
    let g = replicate8(device, &first);
    prefetch(device, 18);
    prefetch(device, 19);
    let hq = quantize_h8(device, &g);
    prefetch(device, 20);
    prefetch(device, 21);
    prefetch(device, 22);
    prefetch(device, 23);
    let first = down_half8(device, q, down_scales.clone(), &hq, 0);
    prefetch(device, 24);
    prefetch(device, 25);
    prefetch(device, 26);
    prefetch(device, 27);
    let second = down_half8(device, q, down_scales, &hq, 1);
    down_sum8(device, &first, &second)
}

/// [`oct_quads`] in runs of 128 values.
fn oct_runs(
    device: &mut Device,
    q: &OctLoads,
    scales: (GuScales<'_>, DownScales<'_>),
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> Run8 {
    let y = oct_quads(device, q, scales, prefetch);
    let r = runs8(device, &y);
    prefetch(device, 28);
    prefetch(device, 29);
    prefetch(device, 30);
    prefetch(device, 31);
    r
}

/// [`oct_one_sum`] with the rows weighted and added where the down projection leaves them, and only their sum copied
/// into runs: that copy moves 8-byte pieces, 4.3 us on the chip for eight rows (the count says 2.0). The same products
/// added in the same order, so the bits.
pub(crate) fn oct_in_place(
    device: &mut Device,
    q: &OctLoads,
    (scales, weights): ((GuScales<'_>, DownScales<'_>), QuadWeights<'_>),
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Run {
    let y = oct_quads(device, q, scales, &mut prefetch);
    let y = weighted_quad(device, &y, weights);
    let r = runs(device, &y);
    prefetch(device, 28);
    prefetch(device, 29);
    prefetch(device, 30);
    prefetch(device, 31);
    prefetch(device, 32);
    r
}

/// `sum_k w[k] y[k, :]` over the user's eight experts, four outputs a slice.
fn weighted_quad(device: &mut Device, y: &Quad8, weights: QuadWeights<'_>) -> Quad {
    let w: VrfTensor<f32, Chip, DCl, DSl, m![E8x, 1 # 8]> = device
        .sub
        .begin(weights)
        .fetch::<m![E8x], m![1 # 8]>()
        .collect::<m![E8x], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![E8x], m![Hidden % 4]>()
        .fetch_cast::<f32>()
        .collect::<m![E8x], m![Hidden % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_intra_slice_reduce::<E8x, m![1], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![Hidden % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit()
}

/// [`super::qwen4_bank::quad_early`] with the eight experts of a user in one group: the next
/// user's 33 load stages spread between the passes the way `quad_early` spreads its 17, the
/// copies between the clusters ahead of the queued weight loads, and the eight terms added in
/// `bank_rows16_early`'s order.
pub(crate) fn oct_early(
    device: &mut Device,
    q: &OctLoads,
    (gu_scales, down_scales): (GuScales<'_>, DownScales<'_>),
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Run {
    let r = oct_runs(device, q, (gu_scales, down_scales), &mut prefetch);
    let terms = scaled8(device, &r, &q.weights);
    prefetch(device, 32);
    let term = |k: usize| terms.view().tile::<m![E8x], 1, m![1 # 8, Hidden % 128]>(k);
    let acc = plus_v(device, term(0), term(1));
    let acc = plus_v(device, acc.view(), term(2));
    let acc = plus_v(device, acc.view(), term(3));
    let acc = plus_v(device, acc.view(), term(4));
    let acc = plus_v(device, acc.view(), term(5));
    let acc = plus_v(device, acc.view(), term(6));
    plus_v(device, acc.view(), term(7))
}

/// [`oct_early`] with the experts' rows weighted and added in one pass, in FP32 and rounded to BF16 once (there: a
/// rounding for every product and every sum, eight passes): last bits differ, for the better.
pub(crate) fn oct_one_sum(
    device: &mut Device,
    q: &OctLoads,
    scales: (GuScales<'_>, DownScales<'_>),
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Run {
    let r = oct_runs(device, q, scales, &mut prefetch);
    let y = weighted_sum8(device, &r, &q.weights);
    prefetch(device, 32);
    y
}

/// `sum_k w[k] y[k, :]` over the user's eight experts.
fn weighted_sum8(device: &mut Device, y: &Run8, weights: &Weights) -> Run {
    // SAFETY: 8 picks are the 8 experts in order.
    let w: DmTensorView<'_, f32, Chip, DCl, RSl, m![E8x, 1 # 8]> =
        unsafe { weights.view().reshape() };
    let w: VrfTensor<f32, Chip, DCl, RSl, m![E8x, 1 # 8]> = device
        .sub
        .begin(w)
        .fetch::<m![E8x], m![1 # 8]>()
        .collect::<m![E8x], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Hidden % 128 / 8, E8x], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8, E8x], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 128 / 8, E8x, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_intra_slice_reduce::<E8x, m![Hidden % 128 / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

// A kernel a row count: the passes and loads cost the same for every row, so a batch pays only for its users (and one
// row more when they are odd). The rows of `out` past the count are not written.
macro_rules! bank_rows_e8 {
    ($(#[$doc:meta])* $name:ident, $rows:literal) => {
        $(#[$doc])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            picked: &RowsPicked,
            weights: &RowsWeights,
            x: &RowsX,
            out: &mut RowsX,
        ) {
            let mut a = OctLoads::new();
            let (w0, w1) = (rows_word(device, picked, 0, 0), rows_word(device, picked, 0, 1));
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 0);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 1);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 2);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 3);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 4);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 5);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 6);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 7);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 8);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 9);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 10);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 11);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 12);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 13);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 14);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 15);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 16);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 17);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 18);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 19);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 20);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 21);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 22);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 23);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 24);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 25);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 26);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 27);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 28);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 29);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 30);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 31);
            load_oct(device, bank, (w0, w1), weights, x, 0, &mut a, 32);
            for u in 0..$rows / 2 - 1 {
                let mut b = OctLoads::new();
                let (n0, n1) = (
                    rows_word(device, picked, 2 * u + 1, 0),
                    rows_word(device, picked, 2 * u + 1, 1),
                );
                let first = oct_early(device, &a, a.scales(), |device: &mut Device, stage| {
                    load_oct(device, bank, (n0, n1), weights, x, 2 * u + 1, &mut b, stage)
                });
                let mut c = OctLoads::new();
                let (m0, m1) = (
                    rows_word(device, picked, 2 * u + 2, 0),
                    rows_word(device, picked, 2 * u + 2, 1),
                );
                let second = oct_early(device, &b, b.scales(), |device: &mut Device, stage| {
                    load_oct(device, bank, (m0, m1), weights, x, 2 * u + 2, &mut c, stage)
                });
                store_row(device, &first, out, 2 * u);
                store_row(device, &second, out, 2 * u + 1);
                a = c;
            }
            let mut b = OctLoads::new();
            let (n0, n1) = (
                rows_word(device, picked, $rows - 1, 0),
                rows_word(device, picked, $rows - 1, 1),
            );
            let first = oct_early(device, &a, a.scales(), |device: &mut Device, stage| {
                load_oct(device, bank, (n0, n1), weights, x, $rows - 1, &mut b, stage)
            });
            store_row(device, &first, out, $rows - 2);
            let second = oct_early(device, &b, b.scales(), |_: &mut Device, _| {});
            store_row(device, &second, out, $rows - 1);
        }
    };
}

bank_rows_e8!(
    /// The routed experts' weighted sums of the first rows, each the bits of `bank_rows16_early`: a user's
    /// eight experts in one group, 16 groups a launch, the row quantized once a user. Two users a
    /// turn over three operand buffers, as `bank_rows16_early` does with its two groups: with two
    /// buffers the compiler hands the prefetched operands over by copying them (a whole-tensor
    /// `sto_s` a turn); with three it rotates the loads into the buffer the next turn reads.
    bank_rows16_e8,
    16
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 14 rows.
    bank_rows14_e8,
    14
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 12 rows.
    bank_rows12_e8,
    12
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 10 rows.
    bank_rows10_e8,
    10
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 8 rows.
    bank_rows8_e8,
    8
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 6 rows.
    bank_rows6_e8,
    6
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 4 rows.
    bank_rows4_e8,
    4
);
bank_rows_e8!(
    /// [`bank_rows16_e8`] over the first 2 rows.
    bank_rows2_e8,
    2
);

/// Queues the kernel for the first `users` rows: the smallest even count that covers them, or all 16 rows with
/// `QWEN4_BANK_ROWS8=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit(
    device: &mut Device,
    users: usize,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) -> super::qwen4_arena::Pending {
    use super::qwen4_arena::pending;
    let all = std::env::var("QWEN4_BANK_ROWS8").as_deref() == Ok("0");
    let args = (device, bank, picked, weights, x, out);
    // Each `#[device]` kernel is its own type, so the choice branches the launch, not the fn.
    match if all { 16 } else { users.div_ceil(2) * 2 } {
        0..=2 => pending(launch(bank_rows2_e8, args).submit()),
        4 => pending(launch(bank_rows4_e8, args).submit()),
        6 => pending(launch(bank_rows6_e8, args).submit()),
        8 => pending(launch(bank_rows8_e8, args).submit()),
        10 => pending(launch(bank_rows10_e8, args).submit()),
        12 => pending(launch(bank_rows12_e8, args).submit()),
        14 => pending(launch(bank_rows14_e8, args).submit()),
        _ => pending(launch(bank_rows16_e8, args).submit()),
    }
}

/// `bank_rows16_e8` against `bank_rows16_early` on a random bank of 256 experts, both kernels
/// twice on the same inputs: values whose bits differ (of 16 x 2048), non-finite values, the
/// largest magnitude, then microseconds a launch of each over `n` launches submitted together.
pub async fn bank8_check(
    device: &mut Device,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{pending, tensor};
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;

    // Finite E4M3 codes and scales that keep the sums near 1; the kernels share the layout.
    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
    for part in image.chunks_exact_mut(PART_STRIDE) {
        let (codes, scales) = part.split_at_mut(SCALES_AT);
        for word in codes.chunks_exact_mut(8) {
            word.copy_from_slice(&next().to_le_bytes());
            for b in word {
                if *b & 0x7f == 0x7f {
                    *b ^= 1;
                }
            }
        }
        for scale in scales.chunks_exact_mut(4) {
            scale.copy_from_slice(&(3e-4 * (0.5 + unit(next()))).to_le_bytes());
        }
    }
    let bank = HostBuffer::from_vec(super::qwen4_bank::bank_image(image));
    let bank = bank
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;

    let rows = U16::SIZE;
    let mut picks = vec![[0usize; 8]; rows];
    for (u, row) in picks.iter_mut().enumerate() {
        for k in 0..8 {
            row[k] = loop {
                let e = next() as usize % EXPERTS;
                if !row[..k].contains(&e) {
                    break e;
                }
            };
        }
        // The top bit of a packed word, and expert 0, in every position.
        row[u % 8] = if u < 8 { EXPERTS - 1 } else { 0 };
    }
    let weights: Vec<f32> = (0..rows * 8).map(|_| 0.02 + 0.2 * unit(next())).collect();
    let x: Vec<bf16> = (0..rows * Hidden::SIZE)
        .map(|_| {
            let v = 2.0 * unit(next()) - 1.0;
            bf16::from_f32(v + 4.0 * v * v * v)
        })
        .collect();

    async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let host = HostBuffer::from_vec(bytes);
        host.slice(..)
            .map_err(other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)
    }
    let bf16s = |v: &[bf16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    // `[.., 1 # 8]` of FP32: the value first of eight lanes.
    let lanes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|v| {
                let mut lane = [0u8; 32];
                lane[..4].copy_from_slice(&v.to_le_bytes());
                lane
            })
            .collect()
    };
    let words: Vec<u8> = picks
        .iter()
        .flat_map(|row| [&row[..4], &row[4..]].map(<[usize]>::to_vec))
        .flat_map(|four| {
            let word = (0..4).fold(0u32, |w, k| w | (four[k] as u32) << (8 * k));
            (u64::from(word)).to_le_bytes()
        })
        .collect();

    let all_picked: RowsPicked = tensor(&upload(device, words).await?)?;
    let all_weights: RowsWeights = tensor(&upload(device, lanes(&weights)).await?)?;
    let all_x: RowsX = tensor(&upload(device, bf16s(&x)).await?)?;

    let mut out_old: RowsX = HbmTensor::alloc(device).map_err(other)?;
    let mut out_new: RowsX = HbmTensor::alloc(device).map_err(other)?;
    let mut report = Vec::new();
    // Twice: a launch that differs from its repeat is a race, not a formula.
    for _ in 0..2 {
        launch(
            super::qwen4_bank::bank_rows16_early,
            (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out_old),
        )
        .await
        .map_err(other)?;
        launch(
            bank_rows16_e8,
            (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out_new),
        )
        .await
        .map_err(other)?;
        let old = out_old
            .to_host::<m![U16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let new = out_new
            .to_host::<m![U16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let kept = rows * Hidden::SIZE;
        let differ = old
            .iter()
            .zip(&new)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let bad = new.iter().filter(|v| !v.to_f32().is_finite()).count();
        let largest = new
            .iter()
            .fold(0f32, |m, v| m.max(v.to_f32().abs()));
        report.push((format!("bank8 out differ of {kept}"), differ as f64));
        report.push(("checksum bank_rows16_early".into(), super::qwen4_bank::checksum(&old)));
        report.push(("checksum bank_rows16_e8".into(), super::qwen4_bank::checksum(&new)));
        report.push(("bank8 out non-finite".into(), bad as f64));
        report.push(("bank8 out largest".into(), f64::from(largest)));
    }

    // The kernels of fewer rows, twice each, against the first rows of the same reference.
    let old = out_old.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
    for users in (2..=14).step_by(2) {
        for _ in 0..2 {
            // Nothing of the kernel before may pass for this one's rows.
            out_new = tensor(&upload(device, vec![0xff; rows * Hidden::SIZE * 2]).await?)?;
            submit(device, users, &bank, &all_picked, &all_weights, &all_x, &mut out_new).await?;
            let new = out_new.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
            let differ = new[..users * Hidden::SIZE].iter().zip(&old).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push((format!("bank8 {users} rows differ of {}", users * Hidden::SIZE), differ as f64));
        }
        let t = Instant::now();
        let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
        for _ in 0..n {
            work.push(submit(device, users, &bank, &all_picked, &all_weights, &all_x, &mut out_new));
        }
        for w in work {
            w.await?;
        }
        report.push((format!("{users} rows us"), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }

    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    let t = Instant::now();
    for _ in 0..n {
        work.push(pending(
            launch(
                super::qwen4_bank::bank_rows16_early,
                (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out_old),
            )
            .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    let t = Instant::now();
    for _ in 0..n {
        work.push(pending(
            launch(
                bank_rows16_e8,
                (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out_new),
            )
            .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push(("new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    Ok(report)
}