//! The MoE half's routing for 16 users' rows in one launch (innergate, 2026-12-23):
//! `qwen4_route::route_ranked_body` with a row a slice instead of one row in one slice, its picks
//! packed as `qwen4_bank::bank_rows16` reads them. The arithmetic is that kernel's, so its bits.

use super::qwen4_bank::{RowsPicked, RowsWeights, U16};
use super::qwen4_prefill::Rows;
use super::qwen4_project::Experts;
use super::qwen4_route::Picks;
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};

axes![Eighth = 8, Half2 = 2, Four4 = 4];

type Chip = m![1];
type Cl = m![1 # 2];
/// `Router`'s ranks once a row: the host writes `255 - e` for expert `e` in each of 16 rows.
pub type RowsRanks = HbmTensor<i32, Chip, m![U16, Experts]>;
/// The shifts 0, 8, 16, 24 that pack four picks into a word, once a row.
pub type RowsShifts = HbmTensor<i32, Chip, m![U16, Four4, 1 # 8]>;
type PerSel<D> = DmTensor<D, Chip, Cl, m![U16 # 256], m![Picks, 1 # 2]>;
type PerRow1 = DmTensor<f32, Chip, Cl, m![U16 # 256], m![1 # 8]>;
const MASKED: i32 = -(1 << 30);
const NEGATIVE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

fn select_next(
    device: &mut Device,
    keys: &DmTensor<i32, Chip, Cl, m![U16 # 256], m![Experts]>,
    chosen: &mut PerSel<i32>,
    at: usize,
) {
    use BitReq::{Ignore, Zero};
    let selected = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let previous: VrfTensor<i32, Chip, Cl, m![U16 # 256], m![1 # 8]> = device
        .sub
        .begin(
            chosen
                .view()
                .tile::<m![Picks], 1, m![Picks = 1 # 8, 1 # 2]>(at),
        )
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let distance: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Experts]> = device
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
) -> VrfTensor<f32, Chip, Cl, m![U16 # 256], m![1 # 8]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// The top 8 experts and renormalized probabilities of a chunk's first 16 rows of `logits`.
#[device(chip = 1)]
pub fn route_rows16(
    device: &mut Device,
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    logits: &Rows<Experts>,
    picked: &mut RowsPicked,
    weights: &mut RowsWeights,
) {
    // SAFETY: 128 rows are 8 groups of 16 in order.
    let logits: HbmTensorView<'_, bf16, Chip, m![Eighth, U16, Experts]> =
        unsafe { logits.view().reshape() };
    let logits: DmTensor<bf16, Chip, Cl, m![U16 # 256], m![Experts]> = logits
        .tile::<m![Eighth], 1, m![1 # 8, U16, Experts]>(0)
        .to_dm(&mut device.tdma);
    route_rows16_body(device, ranks, shifts, logits, picked, weights)
}

/// [`route_rows16`] from the loaded logits on, for it and the joined launches of [`super::qwen4_moe_layer16`].
pub(super) fn route_rows16_body(
    device: &mut Device,
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    logits: DmTensor<bf16, Chip, Cl, m![U16 # 256], m![Experts]>,
    picked: &mut RowsPicked,
    weights: &mut RowsWeights,
) {
    let ranks: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Experts]> = ranks.to_dm(&mut device.tdma);
    let shifts: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Four4, 1 # 8]> =
        shifts.to_dm(&mut device.tdma);
    use BitReq::{Ignore, One};
    let ranks: VrfTensor<i32, Chip, Cl, m![U16 # 256], m![Experts]> = device
        .sub
        .begin(ranks.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
    let keys: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Experts]> = device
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
    // SAFETY: 8 picks are 2 groups of 4 in order.
    let indices: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Half2, Four4, 1 # 2]> =
        unsafe { indices.reshape() };
    let shifts: VrfTensor<i32, Chip, Cl, m![U16 # 256], m![Four4, 1 # 8]> = device
        .sub
        .begin(shifts.view())
        .fetch::<m![Four4], m![1 # 8]>()
        .collect::<m![Four4], m![1 # 8]>()
        .to_vrf();
    let words: DmTensor<i32, Chip, Cl, m![U16 # 256], m![Half2, 1 # 2]> = device
        .main
        .begin(indices.view())
        .fetch::<m![Half2, Four4], m![1 # 2]>()
        .collect::<m![Half2, Four4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, &shifts)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Four4, m![Half2], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    // SAFETY: the two halves of the picks in order.
    let picked: HbmTensorViewMut<'_, i32, Chip, m![U16, Half2, 1 # 2]> =
        unsafe { picked.view_mut().reshape() };
    words.view().to_hbm_view(&mut device.tdma, picked);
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
    let normalized: DmTensor<f32, Chip, Cl, m![U16 # 256], m![Picks, 1 # 8]> = device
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
    normalized
        .view()
        .to_hbm_view(&mut device.tdma, weights.view_mut());
}

/// The constant tables `route_rows16` reads: the ranks and the packing shifts, once a row.
pub async fn tables(device: &mut Device) -> std::io::Result<(RowsRanks, RowsShifts)> {
    let ranks: Vec<u8> = (0..U16::SIZE)
        .flat_map(|_| (0..Experts::SIZE as i32).rev())
        .flat_map(i32::to_le_bytes)
        .collect();
    let shifts: Vec<u8> = (0..U16::SIZE)
        .flat_map(|_| 0..Four4::SIZE as i32)
        .flat_map(|k| [8 * k, 0, 0, 0, 0, 0, 0, 0])
        .flat_map(i32::to_le_bytes)
        .collect();
    Ok((
        tensor(&upload(device, ranks).await?)?,
        tensor(&upload(device, shifts).await?)?,
    ))
}

async fn upload(device: &mut Device, bytes: Vec<u8>) -> std::io::Result<HbmBuffer> {
    HostBuffer::from_vec(bytes)
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)
}

fn other(e: furiosa_opt_std::Error) -> std::io::Error {
    std::io::Error::other(e.to_string())
}

/// `route_rows16` on logits with many ties against the host's `route_row_top8` (innergate check):
/// rows with other picks, the largest relative weight difference, microseconds a launch.
pub async fn check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (ranks, shifts) = tables(device).await?;
    let (mut wrong, mut worst) = (0usize, 0f64);
    let mut timed = 0f64;
    for case in 0..8 {
        // Even cases: few distinct values, so ties at the cut; odd ones: fine-grained.
        let steps = if case % 2 == 0 { 24 } else { 1 << 16 };
        let logits: Vec<bf16> = (0..128 * Experts::SIZE)
            .map(|_| bf16::from_f32((next() >> 20) as usize as f32 % steps as f32 / steps as f32 * 16.0 - 9.0))
            .collect();
        let bytes = logits.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let on_chip: Rows<Experts> = tensor(&upload(device, bytes).await?)?;
        let picked = HbmBuffer::alloc(device, 16 * 2 * 8).map_err(other)?;
        let weights = HbmBuffer::alloc(device, 16 * 8 * 32).map_err(other)?;
        let mut p: RowsPicked = tensor(&picked)?;
        let mut w: RowsWeights = tensor(&weights)?;
        let t = std::time::Instant::now();
        for _ in 0..n {
            launch(
                route_rows16,
                (&mut *device, &ranks, &shifts, &on_chip, &mut p, &mut w),
            )
            .await
            .map_err(other)?;
        }
        timed += t.elapsed().as_secs_f64() * 1e6 / n as f64 / 8.0;
        let (mut words, mut lanes) = (vec![0u8; picked.size()], vec![0u8; weights.size()]);
        picked.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut words).await.map_err(other)?;
        weights.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut lanes).await.map_err(other)?;
        for u in 0..16 {
            let (picks, probabilities) =
                super::qwen4_prefill::route_row_top8(&logits[u * Experts::SIZE..][..Experts::SIZE]);
            let got: Vec<usize> = (0..8).map(|k| usize::from(words[u * 16 + k / 4 * 8 + k % 4])).collect();
            wrong += usize::from(got != picks);
            for k in 0..8 {
                let at = (u * 8 + k) * 32;
                let got = f32::from_le_bytes(lanes[at..at + 4].try_into().expect("4 bytes"));
                worst = worst.max(f64::from(((got - probabilities[k]) / probabilities[k]).abs()));
            }
        }
    }
    Ok(vec![
        ("route16 rows with other picks (of 128)".into(), wrong as f64),
        ("route16 largest relative weight difference".into(), worst),
        ("route16 us".into(), timed),
    ])
}
