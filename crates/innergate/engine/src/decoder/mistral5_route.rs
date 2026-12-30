//! NemoChonk (Mistral 5)'s router choice for 16 users in one launch (innergate, 2026-12-28): for
//! each of 16 rows of 512 FP32 logits, the 10 experts with the largest `sigmoid(logit) + bias`,
//! best first -- equal keys to the LOWER expert index -- and the picks' sigmoid scores over their
//! sum, times 3.16. Every key stays FP32: it is never rounded to BF16 nor packed with the expert
//! index (as [`super::qwen4_rows16`] packs its keys), so a pick is exactly the host's
//! [`route_row10`] sort of the same FP32 bits.
//!
//! One row is a slice (`m![Users # 256]`), as [`super::qwen4_rows16`] lays its rows, and everything
//! below the two HBM writes stays in data memory: `s = sigmoid(logits)` and `key = s + bias` are
//! committed as FP32 rows, and the ten picks are ten calls of [`pick_round`], each
//!
//! - taking `m`, the row's max key, into the VRF;
//! - logging the tag of the experts whose key equals `m`: a pass can only tag the data it fetched,
//!   so the difference `key - m` is committed as its own row, the zero comparison against it is
//!   logged to the VRF (`vector_log`), and the next pass reuses the log (`vector_tagged`);
//! - taking `r`, the largest rank among those experts -- the host writes the rank of expert `e` as
//!   `511 - e`, so among tied keys the Max picks the lower expert index -- as the rank OR-ed with
//!   `-1` where the tag does not hold (a `Branched::imm` guard, exact: `-1` outside the tag, the
//!   rank inside it);
//! - tagging the experts whose rank equals `r` the same way and reading `s` there: `s` BitAnd-ed
//!   with `0.0` where the tag does not hold (a guard, exact: `+0.0` outside, `s` inside; `s > 0`,
//!   so the Max reduce is the selected score);
//! - rewriting the row's key so the chosen expert holds `-1000.0`: `min(key, -1000.0)` under the
//!   matching guard (a `Branched::imm` guard; exact because every key is above `-4`, so the min is
//!   `-1000.0` exactly, and every other key passes through untouched).
//!
//! The ten ranks and scores land in DM tensors a pick a row, the total is their one reduce (never
//! carried across the rounds), and the indices `511 - rank` and the weights `(score / total) *
//! 3.16` go to HBM one value padded to 8 a row.

use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};

axes![Users = 16, Exp = 512, Top = 10];

type Chip = m![1];
type Cl = m![1 # 2];
/// One user a slice: 16 users, the cluster's other 240 slices padding.
type Sl = m![Users # 256];
/// One row of `Exp` values, a user a slice.
pub(super) type RowOf<C, S, D> = DmTensor<D, Chip, C, S, m![Exp]>;
type Row<D> = RowOf<Cl, Sl, D>;
/// A row's ten picks, one value padded to 8 bytes a pick.
type PerPick<C, S, D> = DmTensor<D, Chip, C, S, m![Top, 1 # 2]>;
/// One value a row, padded to 8.
type One1<C, S> = DmTensor<f32, Chip, C, S, m![1 # 8]>;

/// A row's 512 FP32 logits, once a row.
pub type RouteLogits = HbmTensor<f32, Chip, m![Users, Exp]>;
/// The 512 biases, once a row: the host writes the same 512 values in every row.
pub type RouteBias = HbmTensor<f32, Chip, m![Users, Exp]>;
/// The ranks once a row: the host writes `511 - e` for expert `e`, so a larger rank is a lower index.
pub type RouteRanks = HbmTensor<i32, Chip, m![Users, Exp]>;
/// The picked expert indices, best first, one padded to 8 a row.
pub type RoutePicked = HbmTensor<i32, Chip, m![Users, Top, 1 # 8]>;
/// The renormalized weights, one padded to 8 a row.
pub type RouteWeights = HbmTensor<f32, Chip, m![Users, Top, 1 # 8]>;

/// Reads a row's single value into the VRF, padded to 8.
fn register1<C: M, S: M>(device: &mut Device, x: &One1<C, S>) -> VrfTensor<f32, Chip, C, S, m![1 # 8]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// One pick of [`route10_rows16`]: round `k` of the ten, returning the row's key with the `k`-th
/// expert's key rewritten to `-1000.0`. Pick `k`'s rank and score land in `ranks10` and
/// `scores10`, a value padded to 8 bytes a pick. See the module comment for each step's exactness.
fn pick_round<C: M, S: M>(
    device: &mut Device,
    key: &RowOf<C, S, f32>,
    s: &RowOf<C, S, f32>,
    ranks: &RowOf<C, S, i32>,
    ranks10: &mut PerPick<C, S, i32>,
    scores10: &mut PerPick<C, S, f32>,
    k: usize,
) -> RowOf<C, S, f32> {
    use BitReq::{Ignore, One, Zero};
    // The tag's bit 0: set where the comparison held.
    let chosen = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let rest = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

    // a. m = the row's max key, one value in the VRF.
    let maximum: One1<C, S> = device
        .main
        .begin(key.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_intra_slice_reduce::<Exp, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m = register1(device, &maximum);

    // b. r = the largest rank among the experts whose key equals m. The difference against m is
    // committed (a pass tags only the data it fetched), its zero comparison logged, and the rank
    // pass reuses the log: the rank where the tag holds, -1 elsewhere.
    let distance: RowOf<C, S, f32> = device
        .main
        .begin(key.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &m)
        .vector_widen_concat::<m![Exp / 8], m![Exp % 8]>()
        .vector_final()
        .commit_trim::<m![Exp % 8]>()
        .commit();
    let equal: VrfTensor<i4, Chip, C, S, m![Exp]> = device
        .main
        .begin(distance.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);
    device
        .main
        .begin(ranks.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_tagged(&equal)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(rest, -1))
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_intra_slice_reduce::<Exp, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(ranks10.view_mut().tile::<m![Top], 1, m![Top = 1 #{!} Top, 1 # 2]>(k));
    // r in the VRF for the two passes below.
    let r: VrfTensor<i32, Chip, C, S, m![1 # 8]> = device
        .sub
        .begin(ranks10.view().tile::<m![Top], 1, m![Top = 1 # Top, 1 # 2]>(k))
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    // c. sk = s at that expert: the rank minus r is committed, its zero comparison logged, and s
    // reuses the log: s where the rank equals r, +0.0 elsewhere.
    let off: RowOf<C, S, i32> = device
        .main
        .begin(ranks.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &r)
        .vector_final()
        .commit_trim::<m![Exp % 8]>()
        .commit();
    let at: VrfTensor<i4, Chip, C, S, m![Exp]> = device
        .main
        .begin(off.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);
    device
        .main
        .begin(s.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_tagged(&at)
        .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(rest, 0.0f32))
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_intra_slice_reduce::<Exp, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(scores10.view_mut().tile::<m![Top], 1, m![Top = 1 #{!} Top, 1 # 2]>(k));

    // d. the key at that expert becomes -1000.0: min(key, -1000.0) under the `chosen` guard is
    // exact because every key is above -4, and every other key passes through.
    device
        .main
        .begin(key.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_tagged(&at)
        .vector_clip(ClipBinaryOpF32::Min, Branched::imm(chosen, -1000.0f32))
        .vector_final()
        .commit_trim::<m![Exp % 8]>()
        .commit()
}

/// What a launch brings to HBM: a value padded to 8 a pick.
pub(super) type Picks<C, S, D> = DmTensor<D, Chip, C, S, m![Top, 1 # 8]>;

/// The choice of every row, a row a slice, in data memory: the experts and their weights.
pub(super) fn choose<C: M, S: M>(
    device: &mut Device,
    logits: RowOf<C, S, f32>,
    bias: RowOf<C, S, f32>,
    ranks: RowOf<C, S, i32>,
) -> (Picks<C, S, i32>, Picks<C, S, f32>) {
    // 1. s = sigmoid(logits), committed as FP32.
    let s: RowOf<C, S, f32> = device
        .main
        .begin(logits.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Exp / 8], m![Exp % 8]>()
        .vector_final()
        .commit_trim::<m![Exp % 8]>()
        .commit();
    drop(logits);
    // key = s + bias: the bias row in the VRF (512 FP32 fit), then the add, committed as FP32.
    let bias: VrfTensor<f32, Chip, C, S, m![Exp]> = device
        .sub
        .begin(bias.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .to_vrf();
    let key: RowOf<C, S, f32> = device
        .main
        .begin(s.view())
        .fetch::<m![Exp / 8], m![Exp % 8]>()
        .collect::<m![Exp / 8], m![Exp % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Exp / 4], m![Exp % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias)
        .vector_widen_concat::<m![Exp / 8], m![Exp % 8]>()
        .vector_final()
        .commit_trim::<m![Exp % 8]>()
        .commit();
    drop(bias);
    // 2. The ten picks: ten calls of one round, each rewriting the row's key.
    let mut ranks10: PerPick<C, S, i32> = DmTensor::new();
    let mut scores10: PerPick<C, S, f32> = DmTensor::new();
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 0);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 1);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 2);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 3);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 4);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 5);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 6);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 7);
    let key = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 8);
    let _ = pick_round(device, &key, &s, &ranks, &mut ranks10, &mut scores10, 9);
    // 3. The total is the ten scores' one reduce, never carried across the rounds.
    let total_dm: One1<C, S> = device
        .main
        .begin(scores10.view())
        .fetch::<m![Top], m![1 # 2]>()
        .collect::<m![Top], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Top, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let total = register1(device, &total_dm);
    // The weights: each score over the total, then times 3.16. The division takes the FpDiv
    // stage, which admits no Fp op after it, so the multiplication is its own pass.
    let divided: DmTensor<f32, Chip, C, S, m![Top, 1 # 8]> = device
        .main
        .begin(scores10.view())
        .fetch::<m![Top], m![1 # 2]>()
        .collect::<m![Top], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(&total)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let scaled: DmTensor<f32, Chip, C, S, m![Top, 1 # 8]> = device
        .main
        .begin(divided.view())
        .fetch::<m![Top], m![1 # 8]>()
        .collect::<m![Top], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 3.16f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // 4. The indices 511 - rank.
    let indices: DmTensor<i32, Chip, C, S, m![Top, 1 # 8]> = device
        .main
        .begin(ranks10.view())
        .fetch::<m![Top], m![1 # 2]>()
        .collect::<m![Top], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Exp::SIZE as i32 - 1 },
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    (indices, scaled)
}

/// The 10 largest-key experts of 16 users' router rows in one launch, with their renormalized
/// weights: `picked` the expert indices best first, `weights` the picks' sigmoid scores over their
/// sum times 3.16, both one value padded to 8 a row.
#[device(chip = 1)]
pub fn route10_rows16(
    device: &mut Device,
    logits: &RouteLogits,
    bias: &RouteBias,
    ranks: &RouteRanks,
    picked: &mut RoutePicked,
    weights: &mut RouteWeights,
) {
    let logits: Row<f32> = logits.to_dm(&mut device.tdma);
    let bias: Row<f32> = bias.to_dm(&mut device.tdma);
    let ranks: Row<i32> = ranks.to_dm(&mut device.tdma);
    let (indices, scaled) = choose(device, logits, bias, ranks);
    indices.view().to_hbm_view(&mut device.tdma, picked.view_mut());
    scaled.view().to_hbm_view(&mut device.tdma, weights.view_mut());
}

/// The host's choice of one row's 10 experts: the 10 largest keys (`sigmoid(logit) + bias`) best
/// first, equal keys to the lower expert index, and the picks' sigmoid scores over their sum times
/// 3.16 -- the same bits the kernel computes, in the host's order.
pub fn route_row10(logits: &[f32], bias: &[f32]) -> ([usize; 10], [f32; 10]) {
    let s: Vec<f32> = logits
        .iter()
        .map(|&x| 1.0f32 / (1.0f32 + (-x).exp()))
        .collect();
    let key: Vec<f32> = s.iter().zip(bias.iter()).map(|(&v, &b)| v + b).collect();
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_by(|&a, &b| key[b].partial_cmp(&key[a]).unwrap().then(a.cmp(&b)));
    let picks: [usize; 10] = order[..10].try_into().expect("512 experts");
    let total: f32 = picks.iter().map(|&e| s[e]).sum();
    (picks, picks.map(|e| s[e] / total * 3.16f32))
}

/// Uploads a host-filled tensor to HBM, as the checks and the host program do.
async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> std::io::Result<HbmTensor<D, Chip, A>> {
    HostTensor::<D, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))
}

/// [`route10_rows16`] against the host's [`route_row10`] (innergate check): the rows with other
/// picks and the largest relative weight difference. Cases 0 and 2 draw their logits from 24
/// distinct values (-6 to 5.5) with no bias, so the cut is full of ties; cases 1 and 3 spread the logits over
/// -9..7 and the biases over -0.2..0.2.
pub async fn check(device: &mut Device) -> std::io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut unit = move || ((next() >> 40) as f32) / (1u64 << 24) as f32;
    // The ranks once a row: 511 - e, the same for every row.
    let ranks_v: Vec<i32> = (0..Users::SIZE)
        .flat_map(|_| (0..Exp::SIZE as i32).rev())
        .collect();
    let on_ranks = put::<i32, m![Users, Exp]>(device, ranks_v).await?;
    let (mut wrong, mut worst, mut last_us) = (0usize, 0f64, 0f64);
    for case in 0..4 {
        let ties = case % 2 == 0;
        let logits: Vec<f32> = (0..Users::SIZE * Exp::SIZE)
            .map(|_| {
                if ties {
                    // Far enough apart that the chip's sigmoid keeps their order, as rounding differs.
                    ((next() >> 40) % 24) as f32 * 0.5 - 6.0
                } else {
                    -9.0 + 16.0 * unit()
                }
            })
            .collect();
        let bias: Vec<f32> = if ties {
            vec![0.0; Users::SIZE * Exp::SIZE]
        } else {
            (0..Users::SIZE * Exp::SIZE)
                .map(|_| -0.2 + 0.4 * unit())
                .collect()
        };
        let on_logits = put::<f32, m![Users, Exp]>(device, logits.clone()).await?;
        let on_bias = put::<f32, m![Users, Exp]>(device, bias.clone()).await?;
        let picked = HbmBuffer::alloc(device, Users::SIZE * Top::SIZE * 8 * 4).map_err(other)?;
        let weights_buf = HbmBuffer::alloc(device, Users::SIZE * Top::SIZE * 8 * 4).map_err(other)?;
        let mut p: RoutePicked = tensor(&picked)?;
        let mut w: RouteWeights = tensor(&weights_buf)?;
        let t = std::time::Instant::now();
        launch(
            route10_rows16,
            (&mut *device, &on_logits, &on_bias, &on_ranks, &mut p, &mut w),
        )
        .await
        .map_err(other)?;
        last_us = t.elapsed().as_secs_f64() * 1e6;
        let mut picked_b = vec![0u8; picked.size()];
        picked
            .slice(0, ..)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut picked_b)
            .await
            .map_err(other)?;
        let mut weights_b = vec![0u8; weights_buf.size()];
        weights_buf
            .slice(0, ..)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut weights_b)
            .await
            .map_err(other)?;
        for u in 0..Users::SIZE {
            let (want_picks, want_w) = route_row10(
                &logits[u * Exp::SIZE..][..Exp::SIZE],
                &bias[u * Exp::SIZE..][..Exp::SIZE],
            );
            let mut got_picks = [0usize; 10];
            for k in 0..10 {
                let at = (u * Top::SIZE + k) * 32;
                got_picks[k] = usize::try_from(i32::from_le_bytes(
                    picked_b[at..at + 4].try_into().expect("4 bytes"),
                ))
                .unwrap_or(usize::MAX);
                let got = f32::from_le_bytes(weights_b[at..at + 4].try_into().expect("4 bytes"));
                worst = worst.max(f64::from(((got - want_w[k]) / want_w[k]).abs()));
            }
            wrong += usize::from(got_picks != want_picks);
        }
    }
    Ok(vec![
        ("route10 rows with other picks (of 64)".into(), wrong as f64),
        (
            "route10 largest relative weight difference".into(),
            worst,
        ),
        ("route10 us of the fourth launch".into(), last_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::Topology;

    /// A hand-made row with ties: 500 experts at -3.0 and the last 12 tied at 2.0, so the cut
    /// falls inside the tied group and the 10 lowest indices among them win, sharing the weight.
    #[test]
    fn route_row10_breaks_ties_to_the_lower_expert() {
        let mut logits = vec![-3.0f32; Exp::SIZE];
        for e in Exp::SIZE - 12..Exp::SIZE {
            logits[e] = 2.0;
        }
        let bias = vec![0.0f32; Exp::SIZE];
        let (picks, weights) = route_row10(&logits, &bias);
        assert_eq!(picks, [500, 501, 502, 503, 504, 505, 506, 507, 508, 509]);
        for &v in &weights {
            assert!((v - 0.316).abs() < 1e-6, "weight {v}");
        }
        // A bias below one tied expert drops it: the next tied expert takes its place.
        let mut lowered = bias.clone();
        lowered[500] = -0.5;
        let (picks, _) = route_row10(&logits, &lowered);
        assert_eq!(picks, [501, 502, 503, 504, 505, 506, 507, 508, 509, 510]);
    }

    /// [`check`] on the CPU emulation: no row with other picks and every weight within 1e-5
    /// relative of the host's.
    #[test]
    fn route10_rows16_matches_the_host() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let report = check(&mut device).await?;
            let wrong = report[0].1;
            let worst = report[1].1;
            assert_eq!(wrong, 0.0, "{report:?}");
            assert!(worst < 1e-5, "{report:?}");
            Ok(())
        })
    }
}