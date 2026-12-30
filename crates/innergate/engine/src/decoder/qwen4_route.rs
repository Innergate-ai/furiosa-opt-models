//! The MoE router on the chip (innergate, 2026-12-12, in progress): experts' weights read at
//! runtime byte offsets of a layer's weight buffer, so no host round trip picks them.

use super::qwen4_project::{Experts, Fp8, Hidden, Narrow, Row};
use furiosa_opt_models::Module;
use furiosa_opt_models::modules::feedforward::moe::{Normalize, TopK};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Places = 2, Single = 1, Picks = 8];

type Chip = m![1];
type Cl = m![1 # 2];
pub type Places2 = HbmTensor<i32, Chip, m![Places]>;

/// fom's top-8 of 256 router logits: indices best first, ties to the lower expert.
pub type Router = TopK<Experts, Picks>;
/// The router's logits as one row.
pub type Logits = HbmTensor<bf16, Chip, m![Single, Experts]>;
/// The picked experts, best first, each in the first word of an eight-byte pair.
pub type Picked = HbmTensor<i32, Chip, m![Single, Picks, 1 # 2]>;
/// Their probabilities renormalized over the eight, FP32, one 8-lane packet each.
pub type PickWeights = HbmTensor<f32, Chip, m![Picks, 1 # 8]>;
/// The shared expert's gate, `bf16(sigmoid(w . x))`, in the first of four lanes.
pub type SharedGate = HbmTensor<bf16, Chip, m![1 # 4]>;
type DotSlices = m![Hidden / 8];

/// The MoE routing of one row on the chip (innergate, 2026-12-12): fom's top-8 and renormalized
/// probabilities of `logits`, and the shared expert's gate of `x` by `gate_weight`.
#[device(chip = 1)]
pub fn route(
    device: &mut Device,
    router: &Router,
    logits: &Logits,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    picked: &mut Picked,
    weights: &mut PickWeights,
    gate: &mut SharedGate,
) {
    route_body(
        device,
        router,
        logits,
        gate_weight,
        x,
        picked,
        weights,
        gate,
    )
}

pub fn route_body(
    device: &mut Device,
    router: &Router,
    logits: &Logits,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    picked: &mut Picked,
    weights: &mut PickWeights,
    gate: &mut SharedGate,
) {
    let (indices, probabilities) = router.forward(device, (), &mut (), logits);
    let normalized = Normalize.forward(device, (), &mut (), probabilities);
    indices
        .view()
        .to_hbm_view(&mut device.tdma, picked.view_mut());
    // SAFETY: one row: the pairs are the picks in order.
    let normalized: HbmTensorView<'_, f32, Chip, m![Picks, 1 # 2]> =
        unsafe { normalized.view().reshape() };
    normalized.to_hbm_view(&mut device.tdma, weights.view_mut());
    shared_gate_body(device, gate_weight, x, gate);
}

/// The shared expert's gate `sigmoid(bf16(w x))`.
fn shared_gate_body(
    device: &mut Device,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    gate: &mut SharedGate,
) {
    let x: DmTensor<bf16, Chip, Cl, DotSlices, m![Hidden % 8]> = x.to_dm(&mut device.tdma);
    let w: DmTensor<bf16, Chip, Cl, DotSlices, m![Hidden % 8]> =
        gate_weight.to_dm(&mut device.tdma);
    let w: VrfTensor<f32, Chip, Cl, DotSlices, m![Hidden % 8]> = device
        .sub
        .begin(w.view())
        .fetch::<m![1], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Hidden % 8]>()
        .to_vrf();
    // The logit rounds to BF16, as a BF16 linear's output does, before the sigmoid.
    let dot: DmTensor<bf16, Chip, Cl, m![1 # 256], m![1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sigmoid: DmTensor<bf16, Chip, Cl, m![1 # 256], m![1 # 4]> = device
        .main
        .begin(dot.view())
        .fetch::<m![1], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 4]>()
        .commit();
    sigmoid
        .view()
        .to_hbm_view(&mut device.tdma, gate.view_mut());
}

/// `template`'s projection of `input`, its weight's codes and scales read at the byte offsets
/// `places` holds in `buffer`.
#[device(chip = 1)]
pub fn gathered(
    device: &mut Device,
    template: &Fp8<Hidden, Narrow>,
    buffer: &HbmBuffer,
    places: &Places2,
    input: &Row<Hidden>,
) -> Row<Narrow> {
    let codes: i32 = places
        .view()
        .tile::<m![Places], 1, m![1 # 2]>(0)
        .to_spm(&mut device.tdma);
    let scales: i32 = places
        .view()
        .tile::<m![Places], 1, m![1 # 2]>(1)
        .to_spm(&mut device.tdma);
    let (activation, quantized) = template.quantize(device, input.view());
    let loaded = template.load_at(device, buffer, codes as usize, scales as usize);
    template
        .project_loaded(device, &loaded, &activation, &quantized)
        .to_hbm(&mut device.tdma)
}

/// [`gathered`] against fom's own projection of the same random weight, its bytes copied into a
/// buffer at odd offsets: (name, value) pairs.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_project::block_fp8;
    use furiosa_opt_models::tensor::form::BlockScaled;
    use furiosa_opt_models::tensor::form::fp8::{Block, Scales};
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Codes: finite E4M3 (exponent field below 15); scales: 1e-3 to 2e-3.
    let codes: Vec<f8e4m3> = (0..Narrow::SIZE * Hidden::SIZE)
        .map(|_| f8e4m3::from_f32(4.0 * ((next() >> 40) as f32 / (1u64 << 24) as f32) - 2.0))
        .collect();
    let scale_count = <Scales<Hidden, Narrow> as M>::SIZE;
    let scales: Vec<f32> = (0..scale_count)
        .map(|_| 1e-3 * (1.0 + (next() >> 40) as f32 / (1u64 << 24) as f32))
        .collect();
    let input: Vec<bf16> = (0..Hidden::SIZE)
        .map(|_| bf16::from_f32(2.0 * ((next() >> 40) as f32 / (1u64 << 24) as f32) - 1.0))
        .collect();
    let weight: HbmTensor<f8e4m3, Chip, m![Narrow, Hidden]> =
        HostTensor::<f8e4m3, m![Narrow, Hidden]>::from_vec(codes)
            .to_hbm::<Chip, m![Narrow, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let weight_scale: HbmTensor<f32, Chip, Scales<Hidden, Narrow>> =
        HostTensor::<f32, Scales<Hidden, Narrow>>::from_vec(scales)
            .to_hbm::<Chip, Scales<Hidden, Narrow>>(&mut device.pdma)
            .await
            .map_err(other)?;
    let input: Row<Hidden> = HostTensor::<bf16, m![Hidden]>::from_vec(input)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?;
    // The tensors' HBM bytes, as the device holds them.
    let (weight_bytes, scale_bytes) = (
        HbmTensor::<f8e4m3, Chip, m![Narrow, Hidden]>::size(),
        HbmTensor::<f32, Chip, Scales<Hidden, Narrow>>::size(),
    );
    let (w, s) = (weight.into_buffer(), weight_scale.into_buffer());
    let weight = HbmTensor::try_from(w.alias(..).map_err(other)?).map_err(other)?;
    let weight_scale = HbmTensor::try_from(s.alias(..).map_err(other)?).map_err(other)?;
    let template: Fp8<Hidden, Narrow> = BlockScaled {
        weight,
        weight_scale,
        contract: Block,
        shape: std::marker::PhantomData,
    };
    let want = launch(block_fp8, (&mut *device, &template, &input))
        .await
        .map_err(other)?;
    let (codes_at, scales_at) = (
        3 * 4096,
        3 * 4096 + weight_bytes.next_multiple_of(4096) + 512,
    );
    let mut buffer = HbmBuffer::alloc(device, scales_at + scale_bytes + 4096).map_err(other)?;
    {
        let mut host = vec![0u8; weight_bytes];
        let mut host_scales = vec![0u8; scale_bytes];
        device
            .pdma
            .to_host(vec![
                (w.slice(0, ..).map_err(other)?, host.as_mut_slice()),
                (s.slice(0, ..).map_err(other)?, host_scales.as_mut_slice()),
            ])
            .await
            .map_err(other)?;
        let mut codes_place = buffer
            .alias(codes_at..codes_at + weight_bytes)
            .map_err(other)?;
        let mut scales_place = buffer
            .alias(scales_at..scales_at + scale_bytes)
            .map_err(other)?;
        device
            .pdma
            .to_hbm(vec![
                (
                    host.as_slice(),
                    codes_place.slice_mut(0, ..).map_err(other)?,
                ),
                (
                    host_scales.as_slice(),
                    scales_place.slice_mut(0, ..).map_err(other)?,
                ),
            ])
            .await
            .map_err(other)?;
    }
    let places: Places2 =
        HostTensor::<i32, m![Places]>::from_vec(vec![codes_at as i32, scales_at as i32])
            .to_hbm::<Chip, m![Places]>(&mut device.pdma)
            .await
            .map_err(other)?;
    let got = launch(
        gathered,
        (&mut *device, &template, &buffer, &places, &input),
    )
    .await
    .map_err(other)?;
    let want = want
        .to_host::<m![Narrow]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let got = got
        .to_host::<m![Narrow]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let equal = want
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let _ = &mut buffer;
    Ok(vec![
        ("equal share".into(), equal as f64 / want.len() as f64),
        ("first want".into(), want[0].to_f32() as f64),
        ("first got".into(), got[0].to_f32() as f64),
    ])
}

/// The router's logits in DM, one row in slice 0 (`route_dm_body`'s input).
pub type LogitsDm = DmTensor<bf16, Chip, Cl, m![Single # 256], m![Experts]>;
type PerSel<D> = DmTensor<D, Chip, Cl, m![Single # 256], m![Picks, 1 # 2]>;
type PerRow1 = DmTensor<f32, Chip, Cl, m![Single # 256], m![1 # 8]>;
const MASKED: i32 = -(1 << 30);
const NEGATIVE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Pick `at + 1`: the largest key below pick `at` (fom's `TopK` loop body).
fn select_next(
    device: &mut Device,
    keys: &DmTensor<i32, Chip, Cl, m![Single # 256], m![Experts]>,
    chosen: &mut PerSel<i32>,
    at: usize,
) {
    use BitReq::{Ignore, Zero};
    let selected = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let previous: VrfTensor<i32, Chip, Cl, m![Single # 256], m![1 # 8]> = device
        .sub
        .begin(
            chosen
                .view()
                .tile::<m![Picks], 1, m![Picks = 1 # 8, 1 # 2]>(at),
        )
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let distance: DmTensor<i32, Chip, Cl, m![Single # 256], m![Experts]> = device
        .main
        .begin(keys.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &previous)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    device
        .main
        .begin(distance.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(selected, MASKED))
        .vector_fxp(FxpBinaryOp::AddFxp, &previous)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(
            chosen
                .view_mut()
                .tile::<m![Picks], 1, m![Picks = 1 #{!} 8, 1 # 2]>(at + 1),
        );
}

fn register1(
    device: &mut Device,
    x: &PerRow1,
) -> VrfTensor<f32, Chip, Cl, m![Single # 256], m![1 # 8]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// `route_body` from logits in DM (innergate, 2026-12-13): fom's `TopK` and `Normalize`
/// (Apache-2.0, copied with their roundings) with the ranks loaded into the row's slice only (fom
/// loads them into all 256 slices, 2.9k cycles) and the picks and weights stored once each into
/// `picked` and `weights` (fom stored both rows and copied them, ~9k cycles of small DMAs).
#[allow(clippy::too_many_arguments)]
pub fn route_dm_body(
    device: &mut Device,
    router: &Router,
    logits: &LogitsDm,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    picked: &mut Picked,
    weights: &mut PickWeights,
    gate: &mut SharedGate,
) {
    let ranks = route_ranks(device, router);
    route_ranked_body(
        device,
        &ranks,
        logits,
        gate_weight,
        x,
        picked,
        weights,
        gate,
    );
}

/// The router's ranks in the row's slice (`route_ranked_body`'s), loaded apart so they can be
/// issued ahead of other loads.
pub type Ranks = DmTensor<i32, Chip, Cl, m![Single # 256], m![Experts]>;
pub fn route_ranks(device: &mut Device, router: &Router) -> Ranks {
    router.ranks.to_dm(&mut device.tdma)
}

/// `route_dm_body` with the ranks from `route_ranks`.
#[allow(clippy::too_many_arguments)]
pub fn route_ranked_body(
    device: &mut Device,
    ranks: &Ranks,
    logits: &LogitsDm,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    picked: &mut Picked,
    weights: &mut PickWeights,
    gate: &mut SharedGate,
) {
    use BitReq::{Ignore, One};
    let ranks: VrfTensor<i32, Chip, Cl, m![Single # 256], m![Experts]> = device
        .sub
        .begin(ranks.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
    let keys: DmTensor<i32, Chip, Cl, m![Single # 256], m![Experts]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0),
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(NEGATIVE, 0x7fff_0000),
        )
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
        .vector_fxp(FxpBinaryOp::ArithRightShift, 7)
        .vector_clip(ClipBinaryOpI32::AddFxp, &ranks)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let mut chosen: PerSel<i32> = DmTensor::new();
    device
        .main
        .begin(keys.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(
            chosen
                .view_mut()
                .tile::<m![Picks], 1, m![Picks = 1 #{!} 8, 1 # 2]>(0),
        );
    select_next(device, &keys, &mut chosen, 0);
    select_next(device, &keys, &mut chosen, 1);
    select_next(device, &keys, &mut chosen, 2);
    select_next(device, &keys, &mut chosen, 3);
    select_next(device, &keys, &mut chosen, 4);
    select_next(device, &keys, &mut chosen, 5);
    select_next(device, &keys, &mut chosen, 6);
    let maximum: PerRow1 = device
        .main
        .begin(logits.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let maximum = register1(device, &maximum);
    let total: PerRow1 = device
        .main
        .begin(logits.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &maximum)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let total = register1(device, &total);
    let indices: PerSel<i32> = device
        .main
        .begin(chosen.view())
        .fetch::<m![Picks], m![1 # 2]>()
        .collect::<m![Picks], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 511)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Experts::SIZE as i32 - 1 },
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let probabilities: PerSel<f32> = device
        .main
        .begin(chosen.view())
        .fetch::<m![Picks], m![1 # 2]>()
        .collect::<m![Picks], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, -512)
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(NEGATIVE, 0x00ff_fe00),
        )
        .vector_fxp(FxpBinaryOp::LeftShift, 7)
        .vector_reinterpret::<f32>()
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &maximum)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_div(&total)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    indices
        .view()
        .to_hbm_view(&mut device.tdma, picked.view_mut());
    // fom's `Normalize`: each selected probability over their FP32 sum.
    let sum: PerRow1 = device
        .main
        .begin(probabilities.view())
        .fetch::<m![Picks], m![1 # 2]>()
        .collect::<m![Picks], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Picks, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sum = register1(device, &sum);
    let normalized: DmTensor<f32, Chip, Cl, m![Single # 256], m![Picks, 1 # 8]> = device
        .main
        .begin(probabilities.view())
        .fetch::<m![Picks], m![1 # 2]>()
        .collect::<m![Picks], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(&sum)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: one row: its picks in order.
    let normalized: DmTensorView<'_, f32, Chip, Cl, m![1 # 256], m![Picks, 1 # 8]> =
        unsafe { normalized.view().reshape() };
    normalized.to_hbm_view(&mut device.tdma, weights.view_mut());
    shared_gate_body(device, gate_weight, x, gate);
}

/// `qwen4_gemv::router_dm_body` then `route_dm_body`, for `QWEN4_ROUTER_CHECK`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn route_dm(
    device: &mut Device,
    router: &Router,
    router_weight: &super::qwen4_project::Dense<Hidden, Experts>,
    gate_weight: &Row<Hidden>,
    x: &Row<Hidden>,
    picked: &mut Picked,
    weights: &mut PickWeights,
    gate: &mut SharedGate,
) {
    let logits = super::qwen4_gemv::router_dm_body(device, router_weight, x);
    route_dm_body(
        device,
        router,
        &logits,
        gate_weight,
        x,
        picked,
        weights,
        gate,
    );
}
