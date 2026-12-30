//! What a prompt's tokens attend to once the text is longer than 2,048 tokens (innergate, 2026-12-30): 128 rows of two
//! users score their users' 8,192 entries, and every row's mask lets its [`SEEN`] best through. All on the chip: the
//! host would have to move 8 MB of scores and as many of masks a block.
//!
//! The scores are `mistral5_index_scores`'. The cut-off of a row is found by halving: a pass counts the scores above the
//! cut-off, `tanh` of a large multiple of the difference being 1 above and -1 below, and the cut-off moves by half the
//! last step, up while at least [`SEEN`] lie above. Real scores lie within +-400 and do not tie, so sixteen steps from
//! 2,048 on leave a row within a few entries of [`SEEN`] and as close to the reference's choice as an exact one
//! (99.1 to 99.3% of the same entries, of which the keys' FP8 is the cause).
//!
//! A user a cluster. A slice holds 32 of its entries, eight of each window of 2,048, as `mistral5_attn_prompt_wide`
//! wants the mask.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;

axes![User = 2, Win = 4, Slc = 256, Eight = 8, Ent = 32, Rows = 128, Heads = 4, Dim = 128];

/// Entries that a row sees at most.
const SEEN: usize = 2048;
/// The entries of a user in a launch.
const ENTRIES: usize = Win::SIZE * Slc::SIZE * Eight::SIZE;

type Chip = m![1];
type Dm<D, E> = DmTensor<D, Chip, m![User], m![Slc], E>;
type Vrf<E> = VrfTensor<f32, Chip, m![User], m![Slc], E>;
/// A value a row, in every lane.
type One = m![1 # 8];

/// A user's indexer keys in their order.
pub type Keys = HbmTensor<f8e4m3, Chip, m![Win, Slc, Eight, Dim]>;
/// Both users' queries.
pub type Queries = HbmTensor<bf16, Chip, m![User, Rows, Heads, Dim]>;
/// Every head's weight eight times.
pub type Weights = HbmTensor<f32, Chip, m![User, Rows, Heads, Eight]>;
/// The last entry that a row may see and a half, eight times.
pub type Last = HbmTensor<f32, Chip, m![User, Rows, Eight]>;
/// Every entry's number in its user's room, as the slices hold them.
pub type Places = HbmTensor<f32, Chip, m![User, Slc, Win, Eight]>;
/// 0 where a row sees an entry, a large negative number elsewhere.
pub type Mask = HbmTensor<f32, Chip, m![Slc, Rows, Win, Eight]>;

/// The halving's step before the first, and how often it is halved.
const REACH: f32 = 4096.0;

/// The queries past the keys: every head's products with every entry, those below 0 as 0.
fn dots(device: &mut Device, keys: Dm<f8e4m3, m![Ent, Dim]>, queries: &Queries) -> Dm<f32, m![Rows, Heads, Ent]> {
    let pieces: DmTensor<bf16, Chip, m![User], m![Rows, Dim / 64], m![Heads, Dim % 64]> = queries.to_dm(&mut device.tdma);
    let queries: Dm<bf16, m![Rows, Heads, Dim]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Heads, Dim % 64 / 16], m![Dim % 16]>()
        .switch::<m![Slc], m![Heads, Dim % 64 / 16, Rows, Dim / 64]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Heads, Dim % 64 / 16, Rows, Dim / 64], m![Dim % 16]>()
        .commit_trim::<m![Dim % 16]>()
        .commit();
    let keys: Dm<bf16, m![Ent, Dim]> = device
        .main
        .begin(keys.view())
        .fetch::<m![Ent, Dim / 32], m![Dim % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Ent, Dim / 16], m![Dim % 16]>()
        .commit_trim::<m![Dim % 16]>()
        .commit();
    let lanes: TrfTensor<bf16, Chip, m![User], m![Slc], m![Ent % 8], m![Ent / 8, Dim]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![Ent % 8, Ent / 8, Dim / 16], m![Dim % 16]>()
        .collect::<m![Ent % 8, Ent / 8, Dim / 16], m![Dim % 16]>()
        .to_trf();
    device
        .main
        .begin(queries.view())
        .fetch::<m![Rows, Heads, Ent / 8, Dim / 16], m![Dim % 16]>()
        .collect::<m![Rows, Heads, Ent / 8, Dim / 16], m![Dim % 16]>()
        .contract_outer::<m![Rows, Heads, Ent / 8, Dim / 32], m![Dim % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Rows, Heads, Ent / 8]>()
        .contract_lane::<m![Rows, Heads, Ent / 8], m![Ent % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit()
}

/// 32 rows' scores: the heads' products times their weights, summed.
fn weigh(
    device: &mut Device,
    dots: &Dm<f32, m![Rows, Heads, Ent]>,
    weights: &Dm<f32, m![Rows, Heads, Eight]>,
    scores: &mut Dm<f32, m![Rows, Ent]>,
    part: usize,
) {
    let weights: Vrf<m![Rows % 32, Heads, Eight]> = device
        .sub
        .begin(weights.view().tile::<m![Rows / 32], 1, m![1 # 4, Rows % 32, Heads, Eight]>(part))
        .fetch::<m![Rows % 32, Heads], m![Eight]>()
        .collect::<m![Rows % 32, Heads], m![Eight]>()
        .to_vrf();
    // SAFETY: a weight stands in all eight lanes.
    let weights: Vrf<m![Rows % 32, Heads, 1 # 8]> = unsafe { weights.reshape() };
    device
        .main
        .begin(dots.view().tile::<m![Rows / 32], 1, m![1 # 4, Rows % 32, Heads, Ent]>(part))
        .fetch::<m![Rows % 32, Ent / 8, Heads], m![Ent % 8]>()
        .collect::<m![Rows % 32, Ent / 8, Heads], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 32, Ent / 8, Heads, Ent % 8 / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weights)
        .vector_intra_slice_reduce::<Heads, m![Rows % 32, Ent / 8, Ent % 8 / 4], m![Ent % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit_view(scores.view_mut().tile::<m![Rows / 32], 1, m![1 #{!} 4, Rows % 32, Ent]>(part));
}

/// 32 rows' scores without the entries that come after the row.
fn hide(
    device: &mut Device,
    scores: &Dm<f32, m![Rows, Ent]>,
    later: &Dm<f32, m![Rows, Ent]>,
    out: &mut Dm<f32, m![Rows, Ent]>,
    part: usize,
) {
    let later: Vrf<m![Rows % 32, Ent]> = device
        .sub
        .begin(later.view().tile::<m![Rows / 32], 1, m![1 # 4, Rows % 32, Ent]>(part))
        .fetch::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .to_vrf();
    device
        .main
        .begin(scores.view().tile::<m![Rows / 32], 1, m![1 # 4, Rows % 32, Ent]>(part))
        .fetch::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 32, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &later)
        .vector_widen_concat::<m![Rows % 32, Ent / 8], m![Ent % 8]>()
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit_view(out.view_mut().tile::<m![Rows / 32], 1, m![1 #{!} 4, Rows % 32, Ent]>(part));
}

/// The cut-off after the `N`th step, of [`REACH`] halved `N` times.
fn halve<const N: u32>(device: &mut Device, scores: &Dm<f32, m![Rows, Ent]>, cut: Vrf<m![Rows, 1 # 8]>) -> Vrf<m![Rows, 1 # 8]> {
    // Those above less those below.
    let count: DmTensor<f32, Chip, m![User], m![1 # 256], m![Rows, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Rows, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &cut)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_intra_slice_reduce::<Ent, m![Rows], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Rows]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's sums.
    let count: Dm<f32, m![Rows, 1 # 8]> = unsafe { count.reshape() };
    // 1 where at least SEEN lie above, -1 elsewhere.
    let up: Dm<f32, m![Rows, 1 # 8]> = device
        .sub
        .begin(count.view())
        .fetch::<m![Rows], One>()
        .collect::<m![Rows], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, const { (ENTRIES - 2 * SEEN + 1) as f32 })
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    device
        .sub
        .begin(up.view())
        .fetch::<m![Rows], One>()
        .collect::<m![Rows], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { REACH / (1u32 << N) as f32 })
        .vector_fp_binary(FpBinaryOp::AddF, &cut)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf()
}

/// Both users' masks.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_mask256(
    device: &mut Device,
    key0: &Keys,
    key1: &Keys,
    queries: &Queries,
    weights: &Weights,
    last: &Last,
    places: &Places,
    mask0: &mut Mask,
    mask1: &mut Mask,
) {
    let mut keys: Dm<f8e4m3, m![Win, Eight, Dim]> = DmTensor::new();
    key0.view().to_dm_view(&mut device.tdma, keys.view_mut().cluster_tile::<m![User], 1, m![User = 1 #{!} 2]>(0));
    key1.view().to_dm_view(&mut device.tdma, keys.view_mut().cluster_tile::<m![User], 1, m![User = 1 #{!} 2]>(1));
    // SAFETY: 4 x 8 entries are 32 in order.
    let keys: Dm<f8e4m3, m![Ent, Dim]> = unsafe { keys.reshape() };
    let dots = dots(device, keys, queries);
    let weights: Dm<f32, m![Rows, Heads, Eight]> = weights.to_dm(&mut device.tdma);
    let mut scores: Dm<f32, m![Rows, Ent]> = DmTensor::new();
    #[unroll]
    for part in 0..4 {
        weigh(device, &dots, &weights, &mut scores, part);
    }

    let places: Dm<f32, m![Win, Eight]> = places.to_dm(&mut device.tdma);
    // SAFETY: as the keys.
    let places: Dm<f32, m![Ent]> = unsafe { places.reshape() };
    let last: Dm<f32, m![Rows, Eight]> = last.to_dm(&mut device.tdma);
    let last: Vrf<m![Rows, Eight]> =
        device.sub.begin(last.view()).fetch::<m![Rows], m![Eight]>().collect::<m![Rows], m![Eight]>().to_vrf();
    // SAFETY: a row's last entry stands in all eight lanes.
    let last: Vrf<m![Rows, 1 # 8]> = unsafe { last.reshape() };
    let later: Dm<f32, m![Rows, Ent]> = device
        .main
        .begin(places.view())
        .fetch::<m![Rows, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &last)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1e10f32)
        .vector_widen_concat::<m![Rows, Ent / 8], m![Ent % 8]>()
        .vector_clip(ClipBinaryOpF32::Min, 0.0f32)
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit();
    drop(last);
    let mut seen: Dm<f32, m![Rows, Ent]> = DmTensor::new();
    #[unroll]
    for part in 0..4 {
        hide(device, &scores, &later, &mut seen, part);
    }

    let cut: Dm<f32, m![Rows, 1 # 8]> = device
        .main
        .begin(weights.view().tile::<m![Heads], 1, m![Rows, 1 # 4, Eight]>(0))
        .fetch::<m![Rows], m![Eight]>()
        .collect::<m![Rows], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_intra_slice_reduce::<Eight, m![Rows], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let cut: Vrf<m![Rows, 1 # 8]> =
        device.sub.begin(cut.view()).fetch::<m![Rows], One>().collect::<m![Rows], One>().to_vrf();
    let cut = halve::<1>(device, &seen, cut);
    let cut = halve::<2>(device, &seen, cut);
    let cut = halve::<3>(device, &seen, cut);
    let cut = halve::<4>(device, &seen, cut);
    let cut = halve::<5>(device, &seen, cut);
    let cut = halve::<6>(device, &seen, cut);
    let cut = halve::<7>(device, &seen, cut);
    let cut = halve::<8>(device, &seen, cut);
    let cut = halve::<9>(device, &seen, cut);
    let cut = halve::<10>(device, &seen, cut);
    let cut = halve::<11>(device, &seen, cut);
    let cut = halve::<12>(device, &seen, cut);
    let cut = halve::<13>(device, &seen, cut);
    let cut = halve::<14>(device, &seen, cut);
    let cut = halve::<15>(device, &seen, cut);
    let cut = halve::<16>(device, &seen, cut);

    let mask: Dm<f32, m![Rows, Ent]> = device
        .main
        .begin(seen.view())
        .fetch::<m![Rows, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &cut)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e18f32)
        .vector_widen_concat::<m![Rows, Ent / 8], m![Ent % 8]>()
        .vector_clip(ClipBinaryOpF32::Min, 0.0f32)
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit();
    // SAFETY: as the keys.
    let mask: Dm<f32, m![Rows, Win, Eight]> = unsafe { mask.reshape() };
    mask.view().cluster_tile::<m![User], 1, m![1 # 2]>(0).to_hbm_view(&mut device.tdma, mask0.view_mut());
    mask.view().cluster_tile::<m![User], 1, m![1 # 2]>(1).to_hbm_view(&mut device.tdma, mask1.view_mut());
}
