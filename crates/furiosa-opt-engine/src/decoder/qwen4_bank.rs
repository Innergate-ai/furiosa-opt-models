//! Qwen4's routed experts from a layer's bank over all 512 slices (innergate, 2026-12-12), with
//! fom's block-FP8 arithmetic per output (`fom ops/linear/fp8/block.rs`: activations quantized in
//! groups of 128 by `max|x| / 448`, each 128-input block's FP32 sum times its activation scale and
//! then its weight scale, the 8 blocks of each input half reduced in the slice, the two halves
//! added, rounded once to BF16), so the results keep fom's bits.
//!
//! fom's one-row layout holds 8 gate rows and 32 down rows a slice on 128 slices of each cluster and
//! writes every weight into both clusters; here:
//! - gate in cluster 0, up in cluster 1, 2 rows a slice (one 4 KB run); the quantized input row,
//!   switch-broadcast into every slice once per launch, serves all experts;
//! - the gate and up sums gather into 32 slices for SwiGLU; `h` is switch-broadcast in groups of 32;
//! - down 4 rows a slice over both clusters.

use super::qwen4_project::{Dense, EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE, Row, SCALES_AT};
use super::qwen4_route::{PickWeights, Picked, Picks, SharedGate};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer};

/// `Proj`: gate or up. `Blk` x `G128`: the 2048 inputs as 16 blocks of 128; `NBlk` x `G128`: 512.
axes![
    Proj = 2,
    Blk = 16,
    NBlk = 4,
    G128 = 128,
    E4 = 4,
    PickHalf = 2
];

/// The routed experts' codes in the pair order the bank holds them (`qwen4_pair`): gate and up,
/// then down; the scales after the codes (at `SCALES_AT`) stay as they are.
pub type GuCodes = m![Proj, Narrow / 2 # 258, Blk, Narrow % 2, G128];
pub type DownCodes = m![Hidden / 2, NBlk, Hidden % 2, G128];

pub(crate) type Chip = m![1];
/// fom's scale constants (`block.rs`): the reciprocal of E4M3's largest, the floor, a sign mask.
pub(crate) const RECIPROCAL: f32 = 1.0 / 448.0;
pub(crate) const FLOOR: f32 = 1e-10 / 448.0;
pub(crate) const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// The gate/up stage: cluster = projection, slice = a pair of rows.
pub(crate) type GCl = m![Proj];
pub(crate) type GSl = m![Narrow / 2];
/// A half's quantized input row in every gate/up slice's TRF.
pub(crate) type GLanes = TrfTensor<f8e4m3, Chip, GCl, GSl, m![1], m![Blk % 8, G128]>;
/// A half's 8 scales (activation or weight) a slice, each in the first of 8 lanes.
pub(crate) type GScales = VrfTensor<f32, Chip, GCl, GSl, m![Blk % 8, 1 # 8]>;

/// The input row quantized for the gate/up stage: per half, its activation scales and codes.
pub(crate) struct Quantized {
    pub(crate) scales: [GScales; 2],
    pub(crate) lanes: [GLanes; 2],
}

/// `x` quantized as fom's block-FP8 projection does, in every gate/up slice.
/// `x` as one copy a group of 128 slices, 16 values a slice (the switch broadcasts it in the group).
pub(crate) type XGroups = DmTensor<bf16, Chip, GCl, m![Narrow / 256, Blk, G128 / 16], m![G128 % 16]>;

pub(crate) fn load_x(device: &mut Device, x: &Row<Hidden>) -> XGroups {
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let x: HbmTensorView<'_, bf16, Chip, m![Blk, G128]> = unsafe { x.view().reshape() };
    x.to_dm(&mut device.tdma)
}

pub(crate) fn quantize(device: &mut Device, xs: &XGroups) -> Quantized {
    let scales: DmTensor<f32, Chip, GCl, GSl, m![Blk, 1 # 8]> = device
        .main
        .begin(xs.view())
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<GSl, m![Blk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Blk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Blk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Blk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, GCl, GSl, m![Blk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![Blk], m![1 # 8]>()
        .collect::<m![Blk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, GCl, GSl, m![Blk, G128]> = device
        .main
        .begin(xs.view())
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<GSl, m![Blk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Blk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![Blk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    let half_scales = |device: &mut Device, h: usize| -> GScales {
        device
            .sub
            .begin(
                scales
                    .view()
                    .tile::<m![Blk / 8], 1, m![Blk % 8 # 16, 1 # 8]>(h),
            )
            .fetch::<m![Blk % 8], m![1 # 8]>()
            .collect::<m![Blk % 8], m![1 # 8]>()
            .to_vrf()
    };
    let half_lanes = |device: &mut Device, h: usize| -> GLanes {
        device
            .sub
            .begin(
                codes
                    .view()
                    .tile::<m![Blk / 8], 1, m![Blk % 8 # 16, G128]>(h),
            )
            .fetch::<m![Blk % 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Blk % 8, G128 / 32], m![G128 % 32]>()
            .to_trf()
    };
    let scales = [half_scales(device, 0), half_scales(device, 1)];
    let lanes = [half_lanes(device, 0), half_lanes(device, 1)];
    Quantized { scales, lanes }
}

/// An expert's gate and up codes (each slice's 2 rows, per half) and weight scales.
pub(crate) struct GateUp {
    pub(crate) codes: DmTensor<f8e4m3, Chip, GCl, GSl, m![Blk, Narrow % 2, G128]>,
    pub(crate) scales: DmTensor<f32, Chip, GCl, GSl, m![Blk]>,
}

/// Loads expert `base / EXPERT_STRIDE`'s gate and up from `bank` (gate at `base`, up one part on).
pub(crate) fn load_gate_up(device: &mut Device, bank: &HbmBuffer, base: usize) -> GateUp {
    // Gate's rows, its 8 KB of scales (4 rows of 2048), then up's rows: [Proj, Narrow / 2 # 258, ..].
    let codes = HbmTensorView::<f8e4m3, Chip, GuCodes>::new(bank, base);
    let codes = codes.to_dm(&mut device.tdma);
    // Scales: [Narrow / 4, 2 halves, 8 blocks] FP32 a projection, a part apart.
    let scales =
        HbmTensorView::<f32, Chip, m![Proj, Narrow / 4 # 16512, Blk]>::new(bank, base + SCALES_AT);
    GateUp {
        codes,
        scales: scales.to_dm(&mut device.tdma),
    }
}

/// Half `h`'s FP32 sums of each slice's 2 rows.
fn half_sums(
    device: &mut Device,
    w: &GateUp,
    x: &Quantized,
    h: usize,
) -> DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2, 1 # 8]> {
    let scale: GScales = device
        .sub
        .begin(w.scales.view().tile::<m![Blk / 8], 1, m![Blk % 8 # 16]>(h))
        .fetch::<m![Blk % 8], m![1 # 8]>()
        .collect::<m![Blk % 8], m![1 # 8]>()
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
        .contract_outer::<m![Narrow % 2, Blk % 8, G128 / 64], m![G128 % 64], _, _, _>(&x.lanes[h])
        .contract_packet::<m![1]>()
        .contract_time::<m![Narrow % 2, Blk % 8]>()
        .contract_lane::<m![Narrow % 2, Blk % 8], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x.scales[h])
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<Blk, m![Narrow % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// The gate (cluster 0) and up (cluster 1) rows' FP32 sums, both halves added, 2 a slice.
pub(crate) fn gate_up_sums(
    device: &mut Device,
    w: &GateUp,
    x: &Quantized,
) -> DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2]> {
    let first = half_sums(device, w, x, 0);
    let second = half_sums(device, w, x, 1);
    let second: VrfTensor<f32, Chip, GCl, GSl, m![Narrow % 2, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Narrow % 2], m![1 # 8]>()
        .collect::<m![Narrow % 2], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Narrow % 2], m![1 # 8]>()
        .collect::<m![Narrow % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit()
}

/// The down stage: cluster = output half, slice = 4 output rows (`Hidden / 4 % 256`, split as a
/// group of 32 slices that the switch broadcasts `h` within).
pub(crate) type DCl = m![Hidden / 1024];
pub(crate) type DSl = m![Hidden / 128 % 8, Hidden / 4 % 32];
type DLanes = TrfTensor<f8e4m3, Chip, DCl, DSl, m![1], m![NBlk % 2, G128]>;
type DScales = VrfTensor<f32, Chip, DCl, DSl, m![NBlk % 2, 1 # 8]>;
/// A hidden row in the down layout, 4 values a slice.
pub(crate) type Quad = DmTensor<bf16, Chip, DCl, DSl, m![Hidden % 4]>;
/// The 32 slices the SwiGLU row gathers into, 16 values each.
pub(crate) type CSl = m![NBlk, G128 / 16 # 64];
/// A SwiGLU row, one copy in each down group of 32 slices.
type Groups =
    DmTensor<bf16, Chip, DCl, m![Hidden / 128 % 8, NBlk, G128 / 16], m![1 # 8, G128 % 16]>;

/// An expert's down codes (each slice's 4 rows) and weight scales.
pub(crate) struct Down {
    pub(crate) codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![Hidden % 4 / 2, NBlk, Hidden % 2, G128]>,
    pub(crate) scales: DmTensor<f32, Chip, DCl, DSl, m![NBlk]>,
}

/// Loads pick `k`'s expert from `bank`.
/// The bank byte offset of pick `k`'s expert.
fn base(device: &mut Device, picked: &Picked, k: usize) -> usize {
    // SAFETY: one row: pick `k` is the `k`-th eight-byte pair.
    let pairs: HbmTensorView<'_, i32, Chip, m![Picks, 1 # 2]> = unsafe { picked.view().reshape() };
    let expert: i32 = pairs
        .tile::<m![Picks], 1, m![1 # 8, 1 # 2]>(k)
        .to_spm(&mut device.tdma);
    expert as usize * EXPERT_STRIDE
}

/// The down codes and scales of the expert at `base`.
pub(crate) fn load_down(device: &mut Device, bank: &HbmBuffer, base: usize) -> Down {
    let at = base + 2 * PART_STRIDE;
    let codes = HbmTensorView::<f8e4m3, Chip, DownCodes>::new(bank, at);
    let scales = HbmTensorView::<f32, Chip, m![Hidden / 4, NBlk]>::new(bank, at + SCALES_AT);
    Down {
        codes: codes.to_dm(&mut device.tdma),
        scales: scales.to_dm(&mut device.tdma),
    }
}

/// A row of 16 FP32 values a slice rounded to BF16.
fn round16(
    device: &mut Device,
    x: DmTensorView<'_, f32, Chip, m![1 # 2], CSl, m![1 # 2, G128 % 16]>,
) -> DmTensor<bf16, Chip, m![1 # 2], CSl, m![G128 % 16]> {
    device
        .main
        .begin(x)
        .fetch::<m![G128 % 16 / 8], m![G128 % 8]>()
        .collect::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G128 % 16 / 4], m![G128 % 4]>()
        .vector_widen_concat::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit()
}

/// `h = bf16(bf16(silu(g)) * u)` of the rounded gate and up rows, as `swiglu_dm`, in every down
/// group's 32 slices.
type Gu = DmTensor<f32, Chip, m![1 # 2], CSl, m![Proj, G128 % 16]>;
type Compact = DmTensor<bf16, Chip, m![1 # 2], CSl, m![G128 % 16]>;
type First = DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![G128 % 16]>;

/// The gate and up sums gathered into 32 slices, 16 of each a slice.
pub(crate) fn gather(
    device: &mut Device,
    sums: DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2]>,
) -> Gu {
    // SAFETY: rows 2j, 2j + 1 of 512 are rows (j / 64, 2 (j % 64) ..) of [4, 128] in order.
    let sums: DmTensor<f32, Chip, GCl, m![NBlk, G128 / 2], m![G128 % 2]> =
        unsafe { sums.reshape() };
    let mut gu: Gu = DmTensor::new();
    sums.view().to_dm_view(&mut device.tdma, gu.view_mut());
    gu
}

/// `h = bf16(bf16(silu(g)) * u)` of the rounded gate and up rows, as `swiglu_dm`.
pub(crate) fn activate(device: &mut Device, gu: &Gu) -> Compact {
    let g = round16(
        device,
        gu.view().tile::<m![Proj], 1, m![1 # 2, G128 % 16]>(0),
    );
    let u = round16(
        device,
        gu.view().tile::<m![Proj], 1, m![1 # 2, G128 % 16]>(1),
    );
    let activated: DmTensor<bf16, Chip, m![1 # 2], CSl, m![G128 % 16]> = device
        .main
        .begin(g.view())
        .fetch::<m![G128 % 16 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G128 % 16 / 4], m![G128 % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    let u: VrfTensor<f32, Chip, m![1 # 2], CSl, m![G128 % 16]> = device
        .sub
        .begin(u.view())
        .fetch::<m![G128 % 16 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G128 % 16 / 8], m![G128 % 8]>()
        .to_vrf();
    device
        .main
        .begin(activated.view())
        .fetch::<m![G128 % 16 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G128 % 16 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
        .vector_widen_concat::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit()
}

/// `h` into the first group of 32 slices of each cluster (64 pieces; a DMA to all 16 groups was
/// 512 pieces, 3.9k cycles).
pub(crate) fn spread(device: &mut Device, h: &Compact) -> First {
    let mut first: First = DmTensor::new();
    h.view().to_dm_view(&mut device.tdma, first.view_mut());
    first
}

/// The switch's copy of the first group into all 8 groups of each cluster.
pub(crate) fn replicate(device: &mut Device, first: &First) -> Groups {
    // Broadcast1 gathers each group's packet into 8 time slots of every group: slot 0 is `h`.
    let slots: DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![1 # 8, G128 % 16]> = device
        .main
        .begin(first.view())
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<m![1 # 8, NBlk, G128 / 16], m![1 # 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![1 # 8, G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![1 # 8, G128 % 16 / 4], m![G128 % 4]>()
        .vector_widen_concat::<m![1 # 8, G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    // SAFETY: every group holds the same slot 0, as the switch replicated it.
    unsafe { slots.reshape() }
}

/// `bf16(down h)` of an expert, 4 rows a slice.
/// `h`'s activation scales and codes in every down slice.
struct HQuant {
    scales: DmTensor<f32, Chip, DCl, DSl, m![NBlk, 1 # 8]>,
    codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![NBlk, G128]>,
}

pub(crate) fn quantize_h(device: &mut Device, groups: &Groups) -> HQuant {
    quantize_hv(
        device,
        groups.view().tile::<m![1 # 8], 1, m![1 # 8, G128 % 16]>(0),
    )
}

/// `quantize_h` of the group view `groups` (one slot of 16 values a slice).
fn quantize_hv<E: M>(
    device: &mut Device,
    groups: DmTensorView<'_, bf16, Chip, DCl, m![Hidden / 128 % 8, NBlk, G128 / 16], E>,
) -> HQuant {
    let scales: DmTensor<f32, Chip, DCl, DSl, m![NBlk, 1 # 8]> = device
        .main
        .begin(groups.clone())
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![NBlk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, DCl, DSl, m![NBlk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![NBlk], m![1 # 8]>()
        .collect::<m![NBlk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![NBlk, G128]> = device
        .main
        .begin(groups)
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![NBlk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    HQuant { scales, codes }
}

/// `bf16(down h)` of an expert, 4 rows a slice.
pub(crate) fn down_rows(device: &mut Device, w: &Down, q: &HQuant) -> Quad {
    let (scales, codes) = (&q.scales, &q.codes);
    let half = |device: &mut Device,
                h: usize|
     -> DmTensor<f32, Chip, DCl, DSl, m![Hidden % 4, 1 # 8]> {
        let act: DScales = device
            .sub
            .begin(
                scales
                    .view()
                    .tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4, 1 # 8]>(h),
            )
            .fetch::<m![NBlk % 2], m![1 # 8]>()
            .collect::<m![NBlk % 2], m![1 # 8]>()
            .to_vrf();
        let scale: DScales = device
            .sub
            .begin(w.scales.view().tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4]>(h))
            .fetch::<m![NBlk % 2], m![1 # 8]>()
            .collect::<m![NBlk % 2], m![1 # 8]>()
            .to_vrf();
        let lanes: DLanes = device
            .sub
            .begin(
                codes
                    .view()
                    .tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4, G128]>(h),
            )
            .fetch::<m![NBlk % 2, G128 / 32], m![G128 % 32]>()
            .collect::<m![NBlk % 2, G128 / 32], m![G128 % 32]>()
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
            .contract_outer::<m![Hidden % 4, NBlk % 2, G128 / 64], m![G128 % 64], _, _, _>(&lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![Hidden % 4, NBlk % 2]>()
            .contract_lane::<m![Hidden % 4, NBlk % 2], m![1 # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &act)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
            .vector_intra_slice_reduce::<NBlk, m![Hidden % 4], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    let first = half(device, 0);
    let second = half(device, 1);
    let second: VrfTensor<f32, Chip, DCl, DSl, m![Hidden % 4, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Hidden % 4], m![1 # 8]>()
        .collect::<m![Hidden % 4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Hidden % 4], m![1 # 8]>()
        .collect::<m![Hidden % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit()
}

/// The accumulation layout: 256-byte runs of a hidden row, 8 slices a cluster.
pub(crate) type RSl = m![Hidden / 128 % 8 # 256];
pub(crate) type Run = DmTensor<bf16, Chip, DCl, RSl, m![Hidden % 128]>;
/// The picks' FP32 weights in every run slice.
pub(crate) type Weights = DmTensor<f32, Chip, DCl, RSl, m![Picks, 1 # 8]>;
pub(crate) type Scalar = VrfTensor<f32, Chip, DCl, RSl, m![1 # 8]>;

fn weight(device: &mut Device, weights: &Weights, k: usize) -> Scalar {
    device
        .sub
        .begin(weights.view().tile::<m![Picks], 1, m![1 # 8, 1 # 8]>(k))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// `bf16(y * w)`.
pub(crate) fn scaled(device: &mut Device, y: &Run, w: &Scalar) -> Run {
    device
        .main
        .begin(y.view())
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `bf16(acc + term)`.
pub(crate) fn plus(device: &mut Device, acc: &Run, term: &Run) -> Run {
    let term: VrfTensor<f32, Chip, DCl, RSl, m![Hidden % 128]> = device
        .sub
        .begin(term.view())
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(acc.view())
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &term)
        .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// An expert's down rows in the accumulation layout.
pub(crate) fn runs(device: &mut Device, y: &Quad) -> Run {
    let mut run: Run = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, run.view_mut());
    run
}

/// Picks `from..from + 4` of `x` from layer `bank`, weighted and summed in choice order after
/// `acc` (none: the first pick starts the sum).
pub(crate) fn four(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    from: usize,
    acc: Option<Run>,
) -> Run {
    // A software pipeline in program order: issuing a DMA waits for the engine, so each DMA is
    // followed by about as much compute as it takes. Down rows start after the last gate/up (the
    // TRF holds `x`'s lanes or down lanes, not both).
    let xd = load_x(device, x);
    let b0 = base(device, picked, from);
    let b1 = base(device, picked, from + 1);
    let b2 = base(device, picked, from + 2);
    let b3 = base(device, picked, from + 3);
    let gu0 = load_gate_up(device, bank, b0);
    let xq = quantize(device, &xd);
    let gu1 = load_gate_up(device, bank, b1);
    let s0 = gate_up_sums(device, &gu0, &xq);
    let u0 = gather(device, s0);
    let all: Weights = weights.to_dm(&mut device.tdma);
    let gu2 = load_gate_up(device, bank, b2);
    let h0 = activate(device, &u0);
    let s1 = gate_up_sums(device, &gu1, &xq);
    let f0 = spread(device, &h0);
    let u1 = gather(device, s1);
    let gu3 = load_gate_up(device, bank, b3);
    let g0 = replicate(device, &f0);
    let q0 = quantize_h(device, &g0);
    let h1 = activate(device, &u1);
    let s2 = gate_up_sums(device, &gu2, &xq);
    let f1 = spread(device, &h1);
    let u2 = gather(device, s2);
    let d0 = load_down(device, bank, b0);
    let g1 = replicate(device, &f1);
    let q1 = quantize_h(device, &g1);
    let h2 = activate(device, &u2);
    let s3 = gate_up_sums(device, &gu3, &xq);
    drop(xq);
    let f2 = spread(device, &h2);
    let u3 = gather(device, s3);
    let d1 = load_down(device, bank, b1);
    let g2 = replicate(device, &f2);
    let q2 = quantize_h(device, &g2);
    let h3 = activate(device, &u3);
    let y0 = down_rows(device, &d0, &q0);
    let f3 = spread(device, &h3);
    let r0 = runs(device, &y0);
    let d2 = load_down(device, bank, b2);
    let g3 = replicate(device, &f3);
    let q3 = quantize_h(device, &g3);
    let w = weight(device, &all, from);
    let term = scaled(device, &r0, &w);
    let mut acc = match acc {
        None => term,
        Some(a) => plus(device, &a, &term),
    };
    let y1 = down_rows(device, &d1, &q1);
    let r1 = runs(device, &y1);
    let d3 = load_down(device, bank, b3);
    let w = weight(device, &all, from + 1);
    let term = scaled(device, &r1, &w);
    acc = plus(device, &acc, &term);
    let y2 = down_rows(device, &d2, &q2);
    let r2 = runs(device, &y2);
    let w = weight(device, &all, from + 2);
    let term = scaled(device, &r2, &w);
    acc = plus(device, &acc, &term);
    let y3 = down_rows(device, &d3, &q3);
    let r3 = runs(device, &y3);
    let w = weight(device, &all, from + 3);
    let term = scaled(device, &r3, &w);
    plus(device, &acc, &term)
}

/// Routed picks 0 to 3 into `partial` (as `qwen4_project::moe_bank_first`).
#[device(chip = 1)]
pub fn bank_first(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &mut Row<Hidden>,
) {
    bank_first_body::<false>(device, bank, picked, weights, x, partial)
}

pub fn bank_first_body<const BATCHED: bool>(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &mut Row<Hidden>,
) {
    let acc = if BATCHED {
        let xd = load_x(device, x);
        four_batched(
            device,
            bank,
            picked,
            weights,
            &xd,
            0,
            None,
            |_: &mut Device| {},
        )
    } else {
        four(device, bank, picked, weights, x, 0, None)
    };
    acc.view().to_hbm_view(&mut device.tdma, partial.view_mut());
}

/// Picks 4 to 7 after `partial`, then `out = bf16(routed + bf16(shared * gate))` (as
/// `qwen4_project::moe_bank_rest`).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn bank_rest(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &Row<Hidden>,
    shared: &Row<Hidden>,
    shared_gate: &SharedGate,
    out: &mut Row<Hidden>,
) {
    bank_rest_body::<false>(
        device,
        bank,
        picked,
        weights,
        x,
        partial,
        shared,
        shared_gate,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bank_rest_body<const BATCHED: bool>(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &Row<Hidden>,
    shared: &Row<Hidden>,
    shared_gate: &SharedGate,
    out: &mut Row<Hidden>,
) {
    let first: Run = partial.to_dm(&mut device.tdma);
    let routed = if BATCHED {
        let xd = load_x(device, x);
        four_batched(
            device,
            bank,
            picked,
            weights,
            &xd,
            4,
            Some(first),
            |_: &mut Device| {},
        )
    } else {
        four(device, bank, picked, weights, x, 4, Some(first))
    };
    let shared: Run = shared.to_dm(&mut device.tdma);
    let g: DmTensor<bf16, Chip, DCl, RSl, m![1 # 4]> = shared_gate.to_dm(&mut device.tdma);
    let g: Scalar = device
        .sub
        .begin(g.view())
        .fetch::<m![1], m![1 # 4]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let term = scaled(device, &shared, &g);
    let sum = plus(device, &routed, &term);
    sum.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
/// Test kernel: pick `0`'s gate and up rows, rounded to BF16, as `[Proj, Narrow]`.
#[device(chip = 1)]
pub fn gate_up_probe(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    x: &Row<Hidden>,
    out: &mut HbmTensor<f32, Chip, m![Proj, Narrow]>,
) {
    let x = load_x(device, x);
    let x = quantize(device, &x);
    // SAFETY: one row: pick `k` is the `k`-th eight-byte pair.
    let pairs: HbmTensorView<'_, i32, Chip, m![Picks, 1 # 2]> = unsafe { picked.view().reshape() };
    let expert: i32 = pairs
        .tile::<m![Picks], 1, m![1 # 8, 1 # 2]>(0)
        .to_spm(&mut device.tdma);
    let w = load_gate_up(device, bank, expert as usize * EXPERT_STRIDE);
    let sums = gate_up_sums(device, &w, &x);
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Test kernel: only the four experts' weight loads of `four` (innergate timing probe), with the
/// last down scales stored so the loads have a use.
#[device(chip = 1)]
pub fn loads_probe(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    out: &mut HbmTensor<f32, Chip, m![Hidden / 4, NBlk]>,
) {
    let b0 = base(device, picked, 0);
    let b1 = base(device, picked, 1);
    let b2 = base(device, picked, 2);
    let b3 = base(device, picked, 3);
    let _gu0 = load_gate_up(device, bank, b0);
    let _gu1 = load_gate_up(device, bank, b1);
    let _gu2 = load_gate_up(device, bank, b2);
    let _gu3 = load_gate_up(device, bank, b3);
    let _d0 = load_down(device, bank, b0);
    let _d1 = load_down(device, bank, b1);
    let _d2 = load_down(device, bank, b2);
    let d3 = load_down(device, bank, b3);
    d3.scales
        .view()
        .to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The shared expert (BF16) in the bank's layout: gate rows in cluster 0, up rows in cluster 1, two
/// a slice, the row switch-broadcast; the bank's SwiGLU; down over all 512 slices, 4 rows a slice.
/// Each projection sums in FP32 and rounds once, as fom's `Affine`, in the contraction's order.
pub(crate) fn shared_body(
    device: &mut Device,
    gate: &Dense<Hidden, Narrow>,
    up: &Dense<Hidden, Narrow>,
    down: &Dense<Narrow, Hidden>,
    x: &Row<Hidden>,
) -> Run {
    let xs: DmTensor<bf16, Chip, GCl, m![Narrow / 256, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, GCl, GSl, m![1], m![1, Hidden]> = device
        .sub
        .begin(xs.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<GSl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let mut rows: DmTensor<bf16, Chip, GCl, GSl, m![Narrow % 2, Hidden]> = DmTensor::new();
    gate.view().to_dm_view(
        &mut device.tdma,
        rows.view_mut()
            .cluster_tile::<m![Proj], 1, m![Proj = 1 #{!} 2]>(0),
    );
    up.view().to_dm_view(
        &mut device.tdma,
        rows.view_mut()
            .cluster_tile::<m![Proj], 1, m![Proj = 1 #{!} 2]>(1),
    );
    let sums: DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Narrow % 2, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Narrow % 2, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Narrow % 2, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Narrow % 2, 1]>()
        .contract_lane::<m![Narrow % 2, 1], m![1 # 8]>(LaneMode::Interleaved)
        .transpose::<m![1], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit();
    let gu = gather(device, sums);
    let h = activate(device, &gu);
    let first = spread(device, &h);
    let groups = replicate(device, &first);
    // `h` from each down group into its slices' TRF.
    let lanes: TrfTensor<bf16, Chip, DCl, DSl, m![1], m![NBlk, G128]> = device
        .sub
        .begin(groups.view().tile::<m![1 # 8], 1, m![1 # 8, G128 % 16]>(0))
        .fetch::<m![1], m![G128 % 16]>()
        .switch::<DSl, m![NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![NBlk, G128 / 16], m![G128 % 16]>()
        .to_trf();
    // SAFETY: 512 inputs are 4 blocks of 128 in order.
    let down: HbmTensorView<'_, bf16, Chip, m![Hidden, NBlk, G128]> =
        unsafe { down.view().reshape() };
    let rows: DmTensor<bf16, Chip, DCl, DSl, m![Hidden % 4, NBlk, G128]> =
        down.to_dm(&mut device.tdma);
    let y: Quad = device
        .main
        .begin(rows.view())
        .fetch::<m![Hidden % 4, NBlk, G128 / 16], m![G128 % 16]>()
        .collect::<m![Hidden % 4, NBlk, G128 / 16], m![G128 % 16]>()
        .contract_outer::<m![Hidden % 4, NBlk, G128 / 32, 1], m![G128 % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Hidden % 4, 1]>()
        .contract_lane::<m![Hidden % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    runs(device, &y)
}

/// The shared expert's weights in DM (`shared_compute`'s), issued apart from its compute so the
/// loads can run under other work (innergate, 2026-12-13).
pub(crate) struct SharedRows {
    gate_up: DmTensor<bf16, Chip, GCl, GSl, m![Narrow % 2, Hidden]>,
    down: DmTensor<bf16, Chip, DCl, DSl, m![Hidden % 4, NBlk, G128]>,
}

pub(crate) fn shared_load(
    device: &mut Device,
    gate: &Dense<Hidden, Narrow>,
    up: &Dense<Hidden, Narrow>,
    down: &Dense<Narrow, Hidden>,
) -> SharedRows {
    let mut rows: DmTensor<bf16, Chip, GCl, GSl, m![Narrow % 2, Hidden]> = DmTensor::new();
    gate.view().to_dm_view(
        &mut device.tdma,
        rows.view_mut()
            .cluster_tile::<m![Proj], 1, m![Proj = 1 #{!} 2]>(0),
    );
    up.view().to_dm_view(
        &mut device.tdma,
        rows.view_mut()
            .cluster_tile::<m![Proj], 1, m![Proj = 1 #{!} 2]>(1),
    );
    // SAFETY: 512 inputs are 4 blocks of 128 in order.
    let down: HbmTensorView<'_, bf16, Chip, m![Hidden, NBlk, G128]> =
        unsafe { down.view().reshape() };
    SharedRows {
        gate_up: rows,
        down: down.to_dm(&mut device.tdma),
    }
}

/// `shared_body` on rows from `shared_load`.
pub(crate) fn shared_compute(device: &mut Device, w: &SharedRows, x: &Row<Hidden>) -> Run {
    let xs: DmTensor<bf16, Chip, GCl, m![Narrow / 256, Hidden / 16], m![Hidden % 16]> =
        x.to_dm(&mut device.tdma);
    let lanes: TrfTensor<bf16, Chip, GCl, GSl, m![1], m![1, Hidden]> = device
        .sub
        .begin(xs.view())
        .fetch::<m![1], m![Hidden % 16]>()
        .switch::<GSl, m![Hidden / 16]>(SwitchConfig::Broadcast01 {
            slice1: 128,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hidden / 16], m![Hidden % 16]>()
        .to_trf();
    let rows = &w.gate_up;
    let sums: DmTensor<f32, Chip, GCl, GSl, m![Narrow % 2]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Narrow % 2, Hidden / 16], m![Hidden % 16]>()
        .collect::<m![Narrow % 2, Hidden / 16], m![Hidden % 16]>()
        .contract_outer::<m![Narrow % 2, Hidden / 32, 1], m![Hidden % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Narrow % 2, 1]>()
        .contract_lane::<m![Narrow % 2, 1], m![1 # 8]>(LaneMode::Interleaved)
        .transpose::<m![1], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit();
    let gu = gather(device, sums);
    let h = activate(device, &gu);
    let first = spread(device, &h);
    let groups = replicate(device, &first);
    // `h` from each down group into its slices' TRF.
    let lanes: TrfTensor<bf16, Chip, DCl, DSl, m![1], m![NBlk, G128]> = device
        .sub
        .begin(groups.view().tile::<m![1 # 8], 1, m![1 # 8, G128 % 16]>(0))
        .fetch::<m![1], m![G128 % 16]>()
        .switch::<DSl, m![NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![NBlk, G128 / 16], m![G128 % 16]>()
        .to_trf();
    let rows = &w.down;
    let y: Quad = device
        .main
        .begin(rows.view())
        .fetch::<m![Hidden % 4, NBlk, G128 / 16], m![G128 % 16]>()
        .collect::<m![Hidden % 4, NBlk, G128 / 16], m![G128 % 16]>()
        .contract_outer::<m![Hidden % 4, NBlk, G128 / 32, 1], m![G128 % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Hidden % 4, 1]>()
        .contract_lane::<m![Hidden % 4, 1], m![1 # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit();
    runs(device, &y)
}

/// `shared_body` as a kernel (for checks against fom's `shared_expert`).
#[device(chip = 1)]
pub fn shared_fast(
    device: &mut Device,
    gate: &Dense<Hidden, Narrow>,
    up: &Dense<Hidden, Narrow>,
    down: &Dense<Narrow, Hidden>,
    x: &Row<Hidden>,
    out: &mut Row<Hidden>,
) {
    let y = shared_body(device, gate, up, down, x);
    y.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

// ---- The four experts' small copies batched (innergate, 2026-12-12): each expert's passes read
// and write its tile of an [E4, ..] tensor, so the gather, spread and regroup are one DMA each for
// the four (12 dependent DMAs a kernel -> 3). The passes and their roundings are unchanged.

type Sums4 = DmTensor<f32, Chip, GCl, GSl, m![E4, Narrow % 2]>;
type Gu4 = DmTensor<f32, Chip, m![1 # 2], CSl, m![Proj, E4, G128 % 16]>;
type Compact4 = DmTensor<bf16, Chip, m![1 # 2], CSl, m![E4, G128 % 16]>;
type First4 = DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![E4, G128 % 16]>;
type Quad4 = DmTensor<bf16, Chip, DCl, DSl, m![E4, Hidden % 4]>;
type Run4 = DmTensor<bf16, Chip, DCl, RSl, m![E4, Hidden % 128]>;

fn gate_up_sums_into(device: &mut Device, w: &GateUp, x: &Quantized, out: &mut Sums4, k: usize) {
    let first = half_sums(device, w, x, 0);
    let second = half_sums(device, w, x, 1);
    let second: VrfTensor<f32, Chip, GCl, GSl, m![Narrow % 2, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Narrow % 2], m![1 # 8]>()
        .collect::<m![Narrow % 2], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Narrow % 2], m![1 # 8]>()
        .collect::<m![Narrow % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit_view(
            out.view_mut()
                .tile::<m![E4], 1, m![1 #{!} 4, Narrow % 2]>(k),
        );
}

fn gather4(device: &mut Device, sums: Sums4) -> Gu4 {
    // SAFETY: as in `gather`, per expert.
    let sums: DmTensor<f32, Chip, GCl, m![NBlk, G128 / 2], m![E4, G128 % 2]> =
        unsafe { sums.reshape() };
    let mut gu: Gu4 = DmTensor::new();
    sums.view().to_dm_view(&mut device.tdma, gu.view_mut());
    gu
}

fn round16_of(
    device: &mut Device,
    x: DmTensorView<'_, f32, Chip, m![1 # 2], CSl, m![1 # 4, 1 # 2, G128 % 16]>,
) -> DmTensor<bf16, Chip, m![1 # 2], CSl, m![G128 % 16]> {
    device
        .main
        .begin(x)
        .fetch::<m![G128 % 16 / 8], m![G128 % 8]>()
        .collect::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G128 % 16 / 4], m![G128 % 4]>()
        .vector_widen_concat::<m![G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit()
}

/// `activate` of expert `k`'s tile of `gu` into its tile of `out`.

/// `bf16(bf16(silu(g)) u)` of the 4 experts' rounded gate and up sums in one pass each
/// (innergate, 2026-12-13; was 4 passes an expert, ~285 cycles each, mostly fixed cost).
fn activate4(device: &mut Device, gu: &Gu4) -> Compact4 {
    type T = m![E4, G128 % 16 / 8];
    type P = m![G128 % 8];
    type Nw = m![E4, G128 % 16 / 4];
    type Hf = m![G128 % 4];
    let rounded: DmTensor<bf16, Chip, m![1 # 2], CSl, m![Proj, E4, G128 % 16]> = device
        .main
        .begin(gu.view())
        .fetch::<m![Proj, E4, G128 % 16 / 8], P>()
        .collect::<m![Proj, E4, G128 % 16 / 8], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Proj, E4, G128 % 16 / 4], Hf>()
        .vector_widen_concat::<m![Proj, E4, G128 % 16 / 8], P>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let activated: DmTensor<bf16, Chip, m![1 # 2], CSl, m![E4, G128 % 16]> = device
        .main
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, E4, G128 % 16]>(0),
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
    let u: VrfTensor<f32, Chip, m![1 # 2], CSl, m![E4, G128 % 16]> = device
        .sub
        .begin(
            rounded
                .view()
                .tile::<m![Proj], 1, m![1 # 2, E4, G128 % 16]>(1),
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
fn spread4(device: &mut Device, h: &Compact4) -> First4 {
    let mut first: First4 = DmTensor::new();
    h.view().to_dm_view(&mut device.tdma, first.view_mut());
    first
}

/// `replicate` of expert `k`'s tile of `first`.
/// `replicate_of` for the 4 experts in one switch pass (innergate, 2026-12-13).
fn replicate4(device: &mut Device, first: &First4) -> Groups4 {
    let slots: DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![E4, 1 # 8, G128 % 16]> =
        device
            .main
            .begin(first.view())
            .fetch::<m![E4], m![G128 % 16]>()
            .fetch_cast::<f32>()
            .switch::<m![1 # 8, NBlk, G128 / 16], m![E4, 1 # 8]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            })
            .collect::<m![E4, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![E4, 1 # 8, G128 % 16 / 4], m![G128 % 4]>()
            .vector_widen_concat::<m![E4, 1 # 8, G128 % 16 / 8], m![G128 % 8]>()
            .vector_final()
            .cast::<bf16, m![G128 % 8 # 16]>()
            .commit_trim::<m![G128 % 8]>()
            .commit();
    // SAFETY: every group holds the same slot 0, as the switch replicated it.
    unsafe { slots.reshape() }
}
type Groups4 =
    DmTensor<bf16, Chip, DCl, m![Hidden / 128 % 8, NBlk, G128 / 16], m![E4, 1 # 8, G128 % 16]>;

fn replicate_of(device: &mut Device, first: &First4, k: usize) -> Groups {
    let slots: DmTensor<bf16, Chip, DCl, m![1 # 8, NBlk, G128 / 16], m![1 # 8, G128 % 16]> = device
        .main
        .begin(first.view().tile::<m![E4], 1, m![1 # 4, G128 % 16]>(k))
        .fetch::<m![1], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<m![1 # 8, NBlk, G128 / 16], m![1 # 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![1 # 8, G128 % 16 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![1 # 8, G128 % 16 / 4], m![G128 % 4]>()
        .vector_widen_concat::<m![1 # 8, G128 % 16 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<bf16, m![G128 % 8 # 16]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    // SAFETY: every group holds the same slot 0, as the switch replicated it.
    unsafe { slots.reshape() }
}

fn runs4(device: &mut Device, y: &Quad4) -> Run4 {
    let mut run: Run4 = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, run.view_mut());
    run
}

/// `bf16(y_k * w)` of expert `k`'s tile of `y`.
fn scaled_of(device: &mut Device, y: &Run4, k: usize, w: &Scalar) -> Run {
    device
        .main
        .begin(y.view().tile::<m![E4], 1, m![1 # 4, Hidden % 128]>(k))
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `down_rows` of an expert into its tile `k` of `out`.
fn down_rows_into(device: &mut Device, w: &Down, q: &HQuant, out: &mut Quad4, k: usize) {
    let (scales, codes) = (&q.scales, &q.codes);
    let half = |device: &mut Device,
                h: usize|
     -> DmTensor<f32, Chip, DCl, DSl, m![Hidden % 4, 1 # 8]> {
        let act: DScales = device
            .sub
            .begin(
                scales
                    .view()
                    .tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4, 1 # 8]>(h),
            )
            .fetch::<m![NBlk % 2], m![1 # 8]>()
            .collect::<m![NBlk % 2], m![1 # 8]>()
            .to_vrf();
        let scale: DScales = device
            .sub
            .begin(w.scales.view().tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4]>(h))
            .fetch::<m![NBlk % 2], m![1 # 8]>()
            .collect::<m![NBlk % 2], m![1 # 8]>()
            .to_vrf();
        let lanes: DLanes = device
            .sub
            .begin(
                codes
                    .view()
                    .tile::<m![NBlk / 2], 1, m![NBlk % 2 # 4, G128]>(h),
            )
            .fetch::<m![NBlk % 2, G128 / 32], m![G128 % 32]>()
            .collect::<m![NBlk % 2, G128 / 32], m![G128 % 32]>()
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
            .contract_outer::<m![Hidden % 4, NBlk % 2, G128 / 64], m![G128 % 64], _, _, _>(&lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![Hidden % 4, NBlk % 2]>()
            .contract_lane::<m![Hidden % 4, NBlk % 2], m![1 # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &act)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
            .vector_intra_slice_reduce::<NBlk, m![Hidden % 4], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    let first = half(device, 0);
    let second = half(device, 1);
    let second: VrfTensor<f32, Chip, DCl, DSl, m![Hidden % 4, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![Hidden % 4], m![1 # 8]>()
        .collect::<m![Hidden % 4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![Hidden % 4], m![1 # 8]>()
        .collect::<m![Hidden % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit_view(
            out.view_mut()
                .tile::<m![E4], 1, m![1 #{!} 4, Hidden % 4]>(k),
        );
}

/// `four` with the four experts' gather, spread and regroup as one DMA each.
/// `mid` runs after the first two experts' gate/up loads are issued and before the row is
/// quantized, so that its work overlaps them (the MLP half puts the shared expert and the inject
/// gates there).
#[allow(clippy::too_many_arguments)]
pub(crate) fn four_batched<M: FnOnce(&mut Device)>(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    xd: &XGroups,
    from: usize,
    acc: Option<Run>,
    mid: M,
) -> Run {
    let b0 = base(device, picked, from);
    let b1 = base(device, picked, from + 1);
    let b2 = base(device, picked, from + 2);
    let b3 = base(device, picked, from + 3);
    let gu0 = load_gate_up(device, bank, b0);
    let gu1 = load_gate_up(device, bank, b1);
    // `mid` before the quantized row takes the TRF (the shared expert's BF16 row needs it).
    mid(device);
    let xq = quantize(device, xd);
    let mut sums: Sums4 = DmTensor::new();
    gate_up_sums_into(device, &gu0, &xq, &mut sums, 0);
    let gu2 = load_gate_up(device, bank, b2);
    gate_up_sums_into(device, &gu1, &xq, &mut sums, 1);
    let gu3 = load_gate_up(device, bank, b3);
    gate_up_sums_into(device, &gu2, &xq, &mut sums, 2);
    let d0 = load_down(device, bank, b0);
    gate_up_sums_into(device, &gu3, &xq, &mut sums, 3);
    drop(xq);
    let gu = gather4(device, sums);
    let d1 = load_down(device, bank, b1);
    let h = activate4(device, &gu);
    let first = spread4(device, &h);
    let d2 = load_down(device, bank, b2);
    let g = replicate4(device, &first);
    let of = |k: usize| {
        g.view()
            .tile::<m![E4], 1, m![1 # 4, 1 # 8, G128 % 16]>(k)
            .tile::<m![1 # 8], 1, m![1 # 4, 1 # 8, G128 % 16]>(0)
    };
    let q0 = quantize_hv(device, of(0));
    let q1 = quantize_hv(device, of(1));
    let d3 = load_down(device, bank, b3);
    let q2 = quantize_hv(device, of(2));
    let q3 = quantize_hv(device, of(3));
    let all: Weights = weights.to_dm(&mut device.tdma);
    let mut y: Quad4 = DmTensor::new();
    down_rows_into(device, &d0, &q0, &mut y, 0);
    down_rows_into(device, &d1, &q1, &mut y, 1);
    down_rows_into(device, &d2, &q2, &mut y, 2);
    down_rows_into(device, &d3, &q3, &mut y, 3);
    let r = runs4(device, &y);
    let terms = scaled4(device, &r, &all, from / 4);
    let term = |k: usize| terms.view().tile::<m![E4], 1, m![1 # 4, Hidden % 128]>(k);
    let mut acc = match acc {
        None => plus_v(device, term(0), term(1)),
        Some(a) => {
            let a = plus_v(device, a.view(), term(0));
            plus_v(device, a.view(), term(1))
        }
    };
    acc = plus_v(device, acc.view(), term(2));
    plus_v(device, acc.view(), term(3))
}

/// `scaled_of` for the 4 experts of pair `pair` of the picks in one pass (innergate, 2026-12-13).
fn scaled4(device: &mut Device, y: &Run4, weights: &Weights, pair: usize) -> Run4 {
    // SAFETY: 8 picks are 2 groups of 4 in order.
    let w: DmTensorView<'_, f32, Chip, DCl, RSl, m![PickHalf, E4, 1 # 8]> =
        unsafe { weights.view().reshape() };
    let w: VrfTensor<f32, Chip, DCl, RSl, m![E4, 1 # 8]> = device
        .sub
        .begin(w.tile::<m![PickHalf], 1, m![1 # 2, E4, 1 # 8]>(pair))
        .fetch::<m![E4], m![1 # 8]>()
        .collect::<m![E4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![E4, Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![E4, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E4, Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_widen_concat::<m![E4, Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `plus` of two row views.
pub(crate) fn plus_v<A: M, B: M>(
    device: &mut Device,
    acc: DmTensorView<'_, bf16, Chip, DCl, RSl, A>,
    term: DmTensorView<'_, bf16, Chip, DCl, RSl, B>,
) -> Run {
    let term: VrfTensor<f32, Chip, DCl, RSl, m![Hidden % 128]> = device
        .sub
        .begin(term)
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(acc)
        .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &term)
        .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `bank_first` with the experts' small copies batched (`four_batched`).
#[device(chip = 1)]
pub fn bank_first_batched(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &mut Row<Hidden>,
) {
    bank_first_body::<true>(device, bank, picked, weights, x, partial)
}

/// `bank_rest` with the experts' small copies batched (`four_batched`).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn bank_rest_batched(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    partial: &Row<Hidden>,
    shared: &Row<Hidden>,
    shared_gate: &SharedGate,
    out: &mut Row<Hidden>,
) {
    bank_rest_body::<true>(
        device,
        bank,
        picked,
        weights,
        x,
        partial,
        shared,
        shared_gate,
        out,
    )
}

/// The routed experts and the shared expert of one row, fused (innergate, 2026-12-13): the eight
/// picks as two `four_batched` with the running sum kept in DM between them, `mid` (the shared
/// expert, which needs no routing) issued under the first experts' loads, its output kept in DM,
/// then `bf16(routed + bf16(shared * gate))`. The same operations as `bank_first`, `shared_body`
/// and `bank_rest`, in another order.
#[allow(clippy::too_many_arguments)]
/// `moe_body` with the shared expert's row computed by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_body_shared<M: FnOnce(&mut Device)>(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    shared_rows: &SharedRows,
    shared_gate: &SharedGate,
    mid: M,
) -> Run {
    let mut shared = None;
    let xd = load_x(device, x);
    let first = four_batched(
        device,
        bank,
        picked,
        weights,
        &xd,
        0,
        None,
        |device: &mut Device| {
            mid(device);
            shared = Some(shared_compute(device, shared_rows, x));
        },
    );
    let shared = shared.expect("mid ran");
    let routed = four_batched(
        device,
        bank,
        picked,
        weights,
        &xd,
        4,
        Some(first),
        |_: &mut Device| {},
    );
    let g: DmTensor<bf16, Chip, DCl, RSl, m![1 # 4]> = shared_gate.to_dm(&mut device.tdma);
    let g: Scalar = device
        .sub
        .begin(g.view())
        .fetch::<m![1], m![1 # 4]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let term = scaled(device, &shared, &g);
    plus(device, &routed, &term)
}

pub(crate) fn moe_body<M: FnOnce(&mut Device)>(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    shared_weights: (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    shared_gate: &SharedGate,
    mid: M,
) -> Run {
    let (gate, up, down) = shared_weights;
    let mut shared: Option<Run> = None;
    let xd = load_x(device, x);
    let first = four_batched(
        device,
        bank,
        picked,
        weights,
        &xd,
        0,
        None,
        |device: &mut Device| {
            mid(device);
            shared = Some(shared_body(device, gate, up, down, x));
        },
    );
    let routed = four_batched(
        device,
        bank,
        picked,
        weights,
        &xd,
        4,
        Some(first),
        |_: &mut Device| {},
    );
    let shared = shared.expect("mid ran");
    let g: DmTensor<bf16, Chip, DCl, RSl, m![1 # 4]> = shared_gate.to_dm(&mut device.tdma);
    let g: Scalar = device
        .sub
        .begin(g.view())
        .fetch::<m![1], m![1 # 4]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let term = scaled(device, &shared, &g);
    plus(device, &routed, &term)
}

/// Check kernel (innergate, 2026-12-13): pick 0's expert of one row, `bf16(bf16(down h) w)` with
/// the weight `w` of pick 0, as `four` computes each term.
#[device(chip = 1)]
pub fn expert1(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    x: &Row<Hidden>,
    out: &mut Row<Hidden>,
) {
    let xd = load_x(device, x);
    let b = base(device, picked, 0);
    let gu = load_gate_up(device, bank, b);
    let xq = quantize(device, &xd);
    let s = gate_up_sums(device, &gu, &xq);
    let u = gather(device, s);
    let h = activate(device, &u);
    let f = spread(device, &h);
    let g = replicate(device, &f);
    drop(xq);
    let q = quantize_h(device, &g);
    let d = load_down(device, bank, b);
    let y = down_rows(device, &d, &q);
    let r = runs(device, &y);
    let all: Weights = weights.to_dm(&mut device.tdma);
    let w = weight(device, &all, 0);
    let term = scaled(device, &r, &w);
    term.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

// ---- Many users' routed experts in one launch (innergate, 2026-12-23) ----
//
// One expert's weights take ~5.7k cycles to load and ~5k to compute, but a one-row launch hardly
// overlaps the two. Here a launch runs 16 rows' 8 picks as 32 groups of four; each group's compute
// hides the next group's loads. Every row keeps `four_batched`'s arithmetic and order, so its bits.

axes![U16 = 16];

/// 16 rows of `x`, picks, weights and sums, in row order.
pub type RowsX = HbmTensor<bf16, Chip, m![U16, Hidden]>;
/// Each row's picks as two words of four experts, 8 bits each, the first pick lowest: a scalar read
/// from HBM stalls the launch ~2.7k cycles, so a group of four takes one.
pub type RowsPicked = HbmTensor<i32, Chip, m![U16, PickHalf, 1 # 2]>;
pub type RowsWeights = HbmTensor<f32, Chip, m![U16, Picks, 1 # 8]>;

/// One group of four experts' operands.
struct QuadLoads {
    xd: XGroups,
    weights: Weights,
    gu: DmTensor<f8e4m3, Chip, GCl, GSl, m![E4, Blk, Narrow % 2, G128]>,
    gu_scales: DmTensor<f32, Chip, GCl, GSl, m![E4, Blk]>,
    down: DmTensor<f8e4m3, Chip, DCl, DSl, m![E4, Hidden % 4 / 2, NBlk, Hidden % 2, G128]>,
    down_scales: DmTensor<f32, Chip, DCl, DSl, m![E4, NBlk]>,
}

impl QuadLoads {
    fn new() -> Self {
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

type HalfSums4 = DmTensor<f32, Chip, GCl, GSl, m![E4, Narrow % 2, 1 # 8]>;

/// `half_sums` of the four experts in one pass: they share the row in the TRF.
fn half_sums4(device: &mut Device, q: &QuadLoads, x: &Quantized, h: usize) -> HalfSums4 {
    let scale: VrfTensor<f32, Chip, GCl, GSl, m![E4, Blk % 8, 1 # 8]> = device
        .sub
        .begin(q.gu_scales.view().tile::<m![Blk / 8], 1, m![E4, Blk % 8 # 16]>(h))
        .fetch::<m![E4, Blk % 8], m![1 # 8]>()
        .collect::<m![E4, Blk % 8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(
            q.gu.view()
                .tile::<m![Blk / 8], 1, m![E4, Blk % 8 # 16, Narrow % 2, G128]>(h),
        )
        .fetch::<m![E4, Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![E4, Narrow % 2, Blk % 8, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![E4, Narrow % 2, Blk % 8, G128 / 64], m![G128 % 64], _, _, _>(
            &x.lanes[h],
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![E4, Narrow % 2, Blk % 8]>()
        .contract_lane::<m![E4, Narrow % 2, Blk % 8], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x.scales[h])
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<Blk, m![E4, Narrow % 2], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// `gate_up_sums_into` of the four experts, a pass for all.
fn gate_up_sums4(
    device: &mut Device,
    q: &QuadLoads,
    x: &Quantized,
    between: impl FnOnce(&mut Device),
) -> Sums4 {
    let first = half_sums4(device, q, x, 0);
    between(device);
    let second = half_sums4(device, q, x, 1);
    let second: VrfTensor<f32, Chip, GCl, GSl, m![E4, Narrow % 2, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![E4, Narrow % 2], m![1 # 8]>()
        .collect::<m![E4, Narrow % 2], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![E4, Narrow % 2], m![1 # 8]>()
        .collect::<m![E4, Narrow % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![E4], m![Narrow % 2 # 8]>()
        .commit_trim::<m![Narrow % 2]>()
        .commit()
}

struct HQuant4 {
    scales: DmTensor<f32, Chip, DCl, DSl, m![E4, NBlk, 1 # 8]>,
    codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![E4, NBlk, G128]>,
}

/// `quantize_h` of the four experts' rows, a pass for all.
fn quantize_h4(device: &mut Device, g: &Groups4) -> HQuant4 {
    let slot = || {
        g.view()
            .tile::<m![1 # 8], 1, m![E4, 1 # 8, G128 % 16]>(0)
    };
    let scales: DmTensor<f32, Chip, DCl, DSl, m![E4, NBlk, 1 # 8]> = device
        .main
        .begin(slot())
        .fetch::<m![E4], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![E4, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![E4, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![E4, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![E4, NBlk], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let all: VrfTensor<f32, Chip, DCl, DSl, m![E4, NBlk, 1 # 8]> = device
        .sub
        .begin(scales.view())
        .fetch::<m![E4, NBlk], m![1 # 8]>()
        .collect::<m![E4, NBlk], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, DCl, DSl, m![E4, NBlk, G128]> = device
        .main
        .begin(slot())
        .fetch::<m![E4], m![G128 % 16]>()
        .fetch_cast::<f32>()
        .switch::<DSl, m![E4, NBlk, G128 / 16]>(SwitchConfig::Broadcast01 {
            slice1: 32,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![E4, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E4, NBlk, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&all)
        .vector_widen_concat::<m![E4, NBlk, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    HQuant4 { scales, codes }
}

type DownSums4 = DmTensor<f32, Chip, DCl, DSl, m![E4, Hidden % 4, 1 # 8]>;

/// `down_rows_into`'s half `h` of the four experts in one pass.
fn down_half4(device: &mut Device, q: &QuadLoads, x: &HQuant4, h: usize) -> DownSums4 {
    let act: VrfTensor<f32, Chip, DCl, DSl, m![E4, NBlk % 2, 1 # 8]> = device
        .sub
        .begin(
            x.scales
                .view()
                .tile::<m![NBlk / 2], 1, m![E4, NBlk % 2 # 4, 1 # 8]>(h),
        )
        .fetch::<m![E4, NBlk % 2], m![1 # 8]>()
        .collect::<m![E4, NBlk % 2], m![1 # 8]>()
        .to_vrf();
    let scale: VrfTensor<f32, Chip, DCl, DSl, m![E4, NBlk % 2, 1 # 8]> = device
        .sub
        .begin(
            q.down_scales
                .view()
                .tile::<m![NBlk / 2], 1, m![E4, NBlk % 2 # 4]>(h),
        )
        .fetch::<m![E4, NBlk % 2], m![1 # 8]>()
        .collect::<m![E4, NBlk % 2], m![1 # 8]>()
        .to_vrf();
    let lanes: TrfTensor<f8e4m3, Chip, DCl, DSl, m![1], m![E4, NBlk % 2, G128]> = device
        .sub
        .begin(
            x.codes
                .view()
                .tile::<m![NBlk / 2], 1, m![E4, NBlk % 2 # 4, G128]>(h),
        )
        .fetch::<m![E4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .collect::<m![E4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .to_trf();
    device
        .main
        .begin(
            q.down
                .view()
                .tile::<m![NBlk / 2], 1, m![E4, Hidden % 4 / 2, NBlk % 2 # 4, Hidden % 2, G128]>(h),
        )
        .fetch::<m![E4, Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .collect::<m![E4, Hidden % 4, NBlk % 2, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![E4, Hidden % 4, NBlk % 2, G128 / 64], m![G128 % 64], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![E4, Hidden % 4, NBlk % 2]>()
        .contract_lane::<m![E4, Hidden % 4, NBlk % 2], m![1 # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &act)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scale)
        .vector_intra_slice_reduce::<NBlk, m![E4, Hidden % 4], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// The two halves added and rounded, for the four experts.
fn down_sum4(device: &mut Device, first: &DownSums4, second: &DownSums4) -> Quad4 {
    let second: VrfTensor<f32, Chip, DCl, DSl, m![E4, Hidden % 4, 1 # 8]> = device
        .sub
        .begin(second.view())
        .fetch::<m![E4, Hidden % 4], m![1 # 8]>()
        .collect::<m![E4, Hidden % 4], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(first.view())
        .fetch::<m![E4, Hidden % 4], m![1 # 8]>()
        .collect::<m![E4, Hidden % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![E4], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit()
}

/// Row `u`'s picks `4 pair..4 pair + 4` packed.
pub(crate) fn rows_word(device: &mut Device, picked: &RowsPicked, u: usize, pair: usize) -> usize {
    let word: i32 = picked
        .view()
        .tile::<m![U16], 1, m![U16 = 1 # 16, PickHalf, 1 # 2]>(u)
        .tile::<m![PickHalf], 1, m![U16 = 1 # 16, PickHalf = 1 # 2, 1 # 2]>(pair)
        .to_spm(&mut device.tdma);
    word as u32 as usize
}

/// DMA `stage` of loading row `u`'s picks `word`: the row, then each expert's gate/up codes and
/// scales, down codes and scales. One transfer a stage: the next transfer's issue waits for the
/// engine and holds back the compute after it, so the caller puts compute between stages.
#[allow(clippy::too_many_arguments)]
fn load_quad(
    device: &mut Device,
    bank: &HbmBuffer,
    word: usize,
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut QuadLoads,
    stage: usize,
) {
    if stage == 0 {
        // SAFETY: 2048 inputs are 16 blocks of 128 in order.
        let xv: HbmTensorView<'_, bf16, Chip, m![U16, Blk, G128]> = unsafe { x.view().reshape() };
        xv.tile::<m![U16], 1, m![U16 = 1 # 16, Blk, G128]>(u)
            .to_dm_view(&mut device.tdma, q.xd.view_mut());
        weights
            .view()
            .tile::<m![U16], 1, m![U16 = 1 # 16, Picks, 1 # 8]>(u)
            .to_dm_view(&mut device.tdma, q.weights.view_mut());
        return;
    }
    let (k, part) = ((stage - 1) / 4, (stage - 1) % 4);
    let expert = match k {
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
                q.gu.view_mut()
                    .tile::<m![E4], 1, m![E4 = 1 #{!} 4, Blk, Narrow % 2, G128]>(k),
            ),
        1 => HbmTensorView::<f32, Chip, m![Proj, Narrow / 4 # 16512, Blk]>::new(
            bank,
            base + SCALES_AT,
        )
        .to_dm_view(
            &mut device.tdma,
            q.gu_scales
                .view_mut()
                .tile::<m![E4], 1, m![E4 = 1 #{!} 4, Blk]>(k),
        ),
        2 => HbmTensorView::<f8e4m3, Chip, DownCodes>::new(bank, at)
            .to_dm_view(
                &mut device.tdma,
                q.down
                    .view_mut()
                    .tile::<m![E4], 1, m![E4 = 1 #{!} 4, Hidden % 4 / 2, NBlk, Hidden % 2, G128]>(k),
            ),
        _ => HbmTensorView::<f32, Chip, m![Hidden / 4, NBlk]>::new(bank, at + SCALES_AT)
            .to_dm_view(
                &mut device.tdma,
                q.down_scales
                    .view_mut()
                    .tile::<m![E4], 1, m![E4 = 1 #{!} 4, NBlk]>(k),
            ),
    }
}

/// `four_batched` on loaded operands, `prefetch`'s stages issued one at a time between its passes.
fn quad(
    device: &mut Device,
    q: &QuadLoads,
    pair: usize,
    acc: Option<Run>,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Run {
    prefetch(device, 0);
    prefetch(device, 1);
    let xq = quantize(device, &q.xd);
    prefetch(device, 2);
    let first = gate_up_sums4(device, q, &xq, |device: &mut Device| prefetch(device, 3));
    drop(xq);
    prefetch(device, 4);
    let gu = gather4(device, first);
    prefetch(device, 5);
    let h = activate4(device, &gu);
    prefetch(device, 6);
    let first = spread4(device, &h);
    prefetch(device, 7);
    prefetch(device, 8);
    let g = replicate4(device, &first);
    prefetch(device, 9);
    let hq = quantize_h4(device, &g);
    prefetch(device, 10);
    prefetch(device, 11);
    let first = down_half4(device, q, &hq, 0);
    prefetch(device, 12);
    prefetch(device, 13);
    let second = down_half4(device, q, &hq, 1);
    prefetch(device, 14);
    prefetch(device, 15);
    let y = down_sum4(device, &first, &second);
    prefetch(device, 16);
    let r = runs4(device, &y);
    let terms = scaled4(device, &r, &q.weights, pair);
    let term = |k: usize| terms.view().tile::<m![E4], 1, m![1 # 4, Hidden % 128]>(k);
    let acc = match acc {
        None => plus_v(device, term(0), term(1)),
        Some(a) => {
            let a = plus_v(device, a.view(), term(0));
            plus_v(device, a.view(), term(1))
        }
    };
    let acc = plus_v(device, acc.view(), term(2));
    plus_v(device, acc.view(), term(3))
}

pub(crate) fn store_row(device: &mut Device, run: &Run, out: &mut RowsX, u: usize) {
    run.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![U16], 1, m![U16 = 1 #{!} 16, Hidden]>(u),
    );
}

/// The routed experts' weighted sums of 16 rows, each the bits of `bank_first_batched` then
/// `bank_rest_batched`'s routed part.
#[device(chip = 1)]
pub fn bank_rows16(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) {
    let mut a = QuadLoads::new();
    let word = rows_word(device, picked, 0, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 1);
    load_quad(device, bank, word, weights, x, 0, &mut a, 2);
    load_quad(device, bank, word, weights, x, 0, &mut a, 3);
    load_quad(device, bank, word, weights, x, 0, &mut a, 4);
    load_quad(device, bank, word, weights, x, 0, &mut a, 5);
    load_quad(device, bank, word, weights, x, 0, &mut a, 6);
    load_quad(device, bank, word, weights, x, 0, &mut a, 7);
    load_quad(device, bank, word, weights, x, 0, &mut a, 8);
    load_quad(device, bank, word, weights, x, 0, &mut a, 9);
    load_quad(device, bank, word, weights, x, 0, &mut a, 10);
    load_quad(device, bank, word, weights, x, 0, &mut a, 11);
    load_quad(device, bank, word, weights, x, 0, &mut a, 12);
    load_quad(device, bank, word, weights, x, 0, &mut a, 13);
    load_quad(device, bank, word, weights, x, 0, &mut a, 14);
    load_quad(device, bank, word, weights, x, 0, &mut a, 15);
    load_quad(device, bank, word, weights, x, 0, &mut a, 16);
    for u in 0..U16::SIZE - 1 {
        let mut b = QuadLoads::new();
        let word = rows_word(device, picked, u, 1);
        let first = quad(device, &a, 0, None, |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u, &mut b, stage)
        });
        let mut c = QuadLoads::new();
        let word = rows_word(device, picked, u + 1, 0);
        let run = quad(device, &b, 1, Some(first), |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u + 1, &mut c, stage)
        });
        store_row(device, &run, out, u);
        a = c;
    }
    let mut b = QuadLoads::new();
    let word = rows_word(device, picked, U16::SIZE - 1, 1);
    let first = quad(device, &a, 0, None, |device: &mut Device, stage| {
        load_quad(device, bank, word, weights, x, U16::SIZE - 1, &mut b, stage)
    });
    let run = quad(device, &b, 1, Some(first), |_: &mut Device, _| {});
    store_row(device, &run, out, U16::SIZE - 1);
}

/// `bank_rows16` over the first 8 rows only, for decode steps with at most 8 users: rows 8..16 of
/// `out` are not written, and each written row keeps `bank_rows16`'s bits.
#[device(chip = 1)]
pub fn bank_rows8(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) {
    const R8: usize = 8;
    let mut a = QuadLoads::new();
    let word = rows_word(device, picked, 0, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 1);
    load_quad(device, bank, word, weights, x, 0, &mut a, 2);
    load_quad(device, bank, word, weights, x, 0, &mut a, 3);
    load_quad(device, bank, word, weights, x, 0, &mut a, 4);
    load_quad(device, bank, word, weights, x, 0, &mut a, 5);
    load_quad(device, bank, word, weights, x, 0, &mut a, 6);
    load_quad(device, bank, word, weights, x, 0, &mut a, 7);
    load_quad(device, bank, word, weights, x, 0, &mut a, 8);
    load_quad(device, bank, word, weights, x, 0, &mut a, 9);
    load_quad(device, bank, word, weights, x, 0, &mut a, 10);
    load_quad(device, bank, word, weights, x, 0, &mut a, 11);
    load_quad(device, bank, word, weights, x, 0, &mut a, 12);
    load_quad(device, bank, word, weights, x, 0, &mut a, 13);
    load_quad(device, bank, word, weights, x, 0, &mut a, 14);
    load_quad(device, bank, word, weights, x, 0, &mut a, 15);
    load_quad(device, bank, word, weights, x, 0, &mut a, 16);
    for u in 0..R8 - 1 {
        let mut b = QuadLoads::new();
        let word = rows_word(device, picked, u, 1);
        let first = quad(device, &a, 0, None, |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u, &mut b, stage)
        });
        let mut c = QuadLoads::new();
        let word = rows_word(device, picked, u + 1, 0);
        let run = quad(device, &b, 1, Some(first), |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u + 1, &mut c, stage)
        });
        store_row(device, &run, out, u);
        a = c;
    }
    let mut b = QuadLoads::new();
    let word = rows_word(device, picked, R8 - 1, 1);
    let first = quad(device, &a, 0, None, |device: &mut Device, stage| {
        load_quad(device, bank, word, weights, x, R8 - 1, &mut b, stage)
    });
    let run = quad(device, &b, 1, Some(first), |_: &mut Device, _| {});
    store_row(device, &run, out, R8 - 1);
}

/// [`quad`] with the copies between the clusters ahead of the queued weight loads instead of behind them, and the last
/// expert's loads under the terms' passes: 1,124 us a launch of 16 rows against 1,207 (2026-12-24), the same bits.
fn quad_early(
    device: &mut Device,
    q: &QuadLoads,
    pair: usize,
    acc: Option<Run>,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Run {
    prefetch(device, 0);
    prefetch(device, 1);
    let xq = quantize(device, &q.xd);
    prefetch(device, 2);
    let first = gate_up_sums4(device, q, &xq, |device: &mut Device| prefetch(device, 3));
    drop(xq);
    let gu = gather4(device, first);
    prefetch(device, 4);
    prefetch(device, 5);
    let h = activate4(device, &gu);
    let first = spread4(device, &h);
    prefetch(device, 6);
    prefetch(device, 7);
    prefetch(device, 8);
    let g = replicate4(device, &first);
    prefetch(device, 9);
    let hq = quantize_h4(device, &g);
    prefetch(device, 10);
    prefetch(device, 11);
    let first = down_half4(device, q, &hq, 0);
    prefetch(device, 12);
    prefetch(device, 13);
    let second = down_half4(device, q, &hq, 1);
    let y = down_sum4(device, &first, &second);
    let r = runs4(device, &y);
    prefetch(device, 14);
    prefetch(device, 15);
    let terms = scaled4(device, &r, &q.weights, pair);
    prefetch(device, 16);
    let term = |k: usize| terms.view().tile::<m![E4], 1, m![1 # 4, Hidden % 128]>(k);
    let acc = match acc {
        None => plus_v(device, term(0), term(1)),
        Some(a) => {
            let a = plus_v(device, a.view(), term(0));
            plus_v(device, a.view(), term(1))
        }
    };
    let acc = plus_v(device, acc.view(), term(2));
    plus_v(device, acc.view(), term(3))
}

/// [`bank_rows16`] by [`quad_early`].
#[device(chip = 1)]
pub fn bank_rows16_early(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) {
    let mut a = QuadLoads::new();
    let word = rows_word(device, picked, 0, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 1);
    load_quad(device, bank, word, weights, x, 0, &mut a, 2);
    load_quad(device, bank, word, weights, x, 0, &mut a, 3);
    load_quad(device, bank, word, weights, x, 0, &mut a, 4);
    load_quad(device, bank, word, weights, x, 0, &mut a, 5);
    load_quad(device, bank, word, weights, x, 0, &mut a, 6);
    load_quad(device, bank, word, weights, x, 0, &mut a, 7);
    load_quad(device, bank, word, weights, x, 0, &mut a, 8);
    load_quad(device, bank, word, weights, x, 0, &mut a, 9);
    load_quad(device, bank, word, weights, x, 0, &mut a, 10);
    load_quad(device, bank, word, weights, x, 0, &mut a, 11);
    load_quad(device, bank, word, weights, x, 0, &mut a, 12);
    load_quad(device, bank, word, weights, x, 0, &mut a, 13);
    load_quad(device, bank, word, weights, x, 0, &mut a, 14);
    load_quad(device, bank, word, weights, x, 0, &mut a, 15);
    load_quad(device, bank, word, weights, x, 0, &mut a, 16);
    for u in 0..U16::SIZE - 1 {
        let mut b = QuadLoads::new();
        let word = rows_word(device, picked, u, 1);
        let first = quad_early(device, &a, 0, None, |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u, &mut b, stage)
        });
        let mut c = QuadLoads::new();
        let word = rows_word(device, picked, u + 1, 0);
        let run = quad_early(device, &b, 1, Some(first), |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u + 1, &mut c, stage)
        });
        store_row(device, &run, out, u);
        a = c;
    }
    let mut b = QuadLoads::new();
    let word = rows_word(device, picked, U16::SIZE - 1, 1);
    let first = quad_early(device, &a, 0, None, |device: &mut Device, stage| {
        load_quad(device, bank, word, weights, x, U16::SIZE - 1, &mut b, stage)
    });
    let run = quad_early(device, &b, 1, Some(first), |_: &mut Device, _| {});
    store_row(device, &run, out, U16::SIZE - 1);
}

/// [`bank_rows8`] by [`quad_early`].
#[device(chip = 1)]
pub fn bank_rows8_early(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) {
    const R8: usize = 8;
    let mut a = QuadLoads::new();
    let word = rows_word(device, picked, 0, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 0);
    load_quad(device, bank, word, weights, x, 0, &mut a, 1);
    load_quad(device, bank, word, weights, x, 0, &mut a, 2);
    load_quad(device, bank, word, weights, x, 0, &mut a, 3);
    load_quad(device, bank, word, weights, x, 0, &mut a, 4);
    load_quad(device, bank, word, weights, x, 0, &mut a, 5);
    load_quad(device, bank, word, weights, x, 0, &mut a, 6);
    load_quad(device, bank, word, weights, x, 0, &mut a, 7);
    load_quad(device, bank, word, weights, x, 0, &mut a, 8);
    load_quad(device, bank, word, weights, x, 0, &mut a, 9);
    load_quad(device, bank, word, weights, x, 0, &mut a, 10);
    load_quad(device, bank, word, weights, x, 0, &mut a, 11);
    load_quad(device, bank, word, weights, x, 0, &mut a, 12);
    load_quad(device, bank, word, weights, x, 0, &mut a, 13);
    load_quad(device, bank, word, weights, x, 0, &mut a, 14);
    load_quad(device, bank, word, weights, x, 0, &mut a, 15);
    load_quad(device, bank, word, weights, x, 0, &mut a, 16);
    for u in 0..R8 - 1 {
        let mut b = QuadLoads::new();
        let word = rows_word(device, picked, u, 1);
        let first = quad_early(device, &a, 0, None, |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u, &mut b, stage)
        });
        let mut c = QuadLoads::new();
        let word = rows_word(device, picked, u + 1, 0);
        let run = quad_early(device, &b, 1, Some(first), |device: &mut Device, stage| {
            load_quad(device, bank, word, weights, x, u + 1, &mut c, stage)
        });
        store_row(device, &run, out, u);
        a = c;
    }
    let mut b = QuadLoads::new();
    let word = rows_word(device, picked, R8 - 1, 1);
    let first = quad_early(device, &a, 0, None, |device: &mut Device, stage| {
        load_quad(device, bank, word, weights, x, R8 - 1, &mut b, stage)
    });
    let run = quad_early(device, &b, 1, Some(first), |_: &mut Device, _| {});
    store_row(device, &run, out, R8 - 1);
}

/// A bank image of the checks, written expert part by expert part in the checkpoint's order, as
/// the kernels read it: the codes permuted to the pair order (`qwen4_pair::pair_image`), the
/// scales as they are.
pub fn bank_image(image: Vec<u8>) -> Vec<u8> {
    let mut image = image;
    super::qwen4_pair::pair_image(&mut image);
    image
}

/// A number below 1e6 that depends on every bit and place of `values`, to compare a kernel's outputs between builds.
pub fn checksum(values: &[bf16]) -> f64 {
    let hash = values
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3).rotate_left(23));
    (hash % 999_983) as f64
}

/// `bank_rows16` against today's two launches a row on a random bank of 256 experts: values that
/// differ (of 16 x 2048), non-finite values, the largest magnitude, and microseconds per step of
/// each over `n` steps (innergate check).
pub async fn rows16_check(
    device: &mut Device,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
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
    let bank = HostBuffer::from_vec(bank_image(image));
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
    let shared: Row<Hidden> = tensor(&upload(device, vec![0; 2 * Hidden::SIZE]).await?)?;
    let gate: SharedGate = tensor(&upload(device, vec![0; 8]).await?)?;
    let mut singles: Vec<(Picked, PickWeights, Row<Hidden>)> = Vec::new();
    for u in 0..rows {
        let ids: Vec<u8> = picks[u].iter().flat_map(|e| (*e as u64).to_le_bytes()).collect();
        singles.push((
            tensor(&upload(device, ids).await?)?,
            tensor(&upload(device, lanes(&weights[u * 8..][..8])).await?)?,
            tensor(&upload(device, bf16s(&x[u * Hidden::SIZE..][..Hidden::SIZE])).await?)?,
        ));
    }

    let mut out: RowsX = HbmTensor::alloc(device).map_err(other)?;
    let mut partial: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
    let mut one: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
    let mut report = Vec::new();
    let mut ours_first: Vec<bf16> = Vec::new();
    // Twice: a launch that differs from its repeat is a race, not a formula.
    for pass in 0..2 {
        launch(
            bank_rows16,
            (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out),
        )
        .await
        .map_err(other)?;
        let ours = out
            .to_host::<m![U16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let (mut differ, mut bad, mut largest) = (0usize, 0usize, 0f32);
        for (u, (picked, weights, x)) in singles.iter().enumerate() {
            launch(
                bank_first_batched,
                (&mut *device, &bank, picked, weights, x, &mut partial),
            )
            .await
            .map_err(other)?;
            launch(
                bank_rest_batched,
                (
                    &mut *device, &bank, picked, weights, x, &partial, &shared, &gate, &mut one,
                ),
            )
            .await
            .map_err(other)?;
            let base = one
                .to_host::<m![Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let mut row_differ = 0;
            for (a, b) in ours[u * Hidden::SIZE..].iter().zip(&base) {
                let (a, b) = (a.to_f32(), b.to_f32());
                bad += usize::from(!a.is_finite() || !b.is_finite());
                row_differ += usize::from(a != b);
                largest = largest.max(b.abs());
            }
            if row_differ > 0 {
                report.push((format!("pass {pass} row {u} differs"), row_differ as f64));
            }
            differ += row_differ;
        }
        report.push((format!("pass {pass} values that differ"), differ as f64));
        report.push((format!("pass {pass} non-finite"), bad as f64));
        report.push((format!("pass {pass} largest"), f64::from(largest)));
        if pass == 0 {
            ours_first = ours;
        } else {
            let moved = ours.iter().zip(&ours_first).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push(("differ between passes".into(), moved as f64));
        }
    }

    report.push(("checksum bank_rows16".into(), checksum(&ours_first)));
    launch(
        bank_rows8_early,
        (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out),
    )
    .await
    .map_err(other)?;
    let eight = out.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
    report.push(("checksum bank_rows8_early".into(), checksum(&eight[..8 * Hidden::SIZE])));

    let t = Instant::now();
    for _ in 0..n {
        launch(
            bank_rows16,
            (&mut *device, &bank, &all_picked, &all_weights, &all_x, &mut out),
        )
        .await
        .map_err(other)?;
    }
    report.push(("rows16 us".into(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    let t = Instant::now();
    for _ in 0..n {
        for (picked, weights, x) in &singles {
            launch(
                bank_first_batched,
                (&mut *device, &bank, picked, weights, x, &mut partial),
            )
            .await
            .map_err(other)?;
            launch(
                bank_rest_batched,
                (
                    &mut *device, &bank, picked, weights, x, &partial, &shared, &gate, &mut one,
                ),
            )
            .await
            .map_err(other)?;
        }
    }
    report.push(("16 x (first + rest) us".into(), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    Ok(report)
}
