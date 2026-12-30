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
pub(super) const SEEN: usize = 2048;
/// The entries of a user in a launch.
pub(super) const ENTRIES: usize = Win::SIZE * Slc::SIZE * Eight::SIZE;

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
/// Every row's cut-off eight times.
pub type Cut = HbmTensor<f32, Chip, m![User, Rows, Eight]>;
/// Every entry's number in its user's room, as the slices hold them.
pub type Places = HbmTensor<f32, Chip, m![User, Slc, Win, Eight]>;
/// 0 where a row sees an entry, a large negative number elsewhere.
pub type Mask = HbmTensor<f32, Chip, m![Slc, Rows, Win, Eight]>;

/// The entry of a slice's `i`th place.
fn place(slice: usize, i: usize) -> usize {
    i / 8 * SEEN + slice * 8 + i % 8
}

/// What [`Places`] and [`Last`] hold for 128 rows from entry `first` on, the first `fill` entries of a user hidden from
/// all.
pub(super) fn sees(first: usize, fill: [usize; 2]) -> (Vec<f32>, Vec<f32>) {
    // A place after every row's.
    let number = |entry: usize, fill: usize| if entry < fill { 1e6 } else { entry as f32 };
    let slices = |fill: usize| (0..Slc::SIZE).flat_map(move |s| (0..Ent::SIZE).map(move |i| number(place(s, i), fill)));
    let last = (0..User::SIZE).flat_map(|_| (0..Rows::SIZE).flat_map(|row| [(first + row) as f32 + 0.5; 8]));
    (fill.into_iter().flat_map(slices).collect(), last.collect())
}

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

/// Both users' masks where the cut-offs are known, the entries being any of a longer text.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_mask_cut(
    device: &mut Device,
    key0: &Keys,
    key1: &Keys,
    queries: &Queries,
    weights: &Weights,
    last: &Last,
    places: &Places,
    cut: &Cut,
    mask0: &mut Mask,
    mask1: &mut Mask,
) {
    let mut keys: Dm<f8e4m3, m![Win, Eight, Dim]> = DmTensor::new();
    key0.view().to_dm_view(&mut device.tdma, keys.view_mut().cluster_tile::<m![User], 1, m![User = 1 #{!} 2]>(0));
    key1.view().to_dm_view(&mut device.tdma, keys.view_mut().cluster_tile::<m![User], 1, m![User = 1 #{!} 2]>(1));
    // SAFETY: 4 x 8 entries are 32 in order.
    let keys: Dm<f8e4m3, m![Ent, Dim]> = unsafe { keys.reshape() };
    let dots = dots(device, keys, queries);
    let pieces: DmTensor<f32, Chip, m![User], m![Rows, Heads / 2], m![Heads % 2, Eight]> = weights.to_dm(&mut device.tdma);
    let weights: Dm<f32, m![Rows, Heads, Eight]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Heads % 2], m![Eight]>()
        .switch::<m![Slc], m![Heads % 2, Rows, Heads / 2]>(SwitchConfig::Broadcast01 { slice1: 256, slice0: 1, time0: 1 })
        .collect::<m![Heads % 2, Rows, Heads / 2], m![Eight]>()
        .commit_trim::<m![Eight]>()
        .commit();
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

    let cut: Dm<f32, m![Rows, Eight]> = cut.to_dm(&mut device.tdma);
    let cut: Vrf<m![Rows, Eight]> =
        device.sub.begin(cut.view()).fetch::<m![Rows], m![Eight]>().collect::<m![Rows], m![Eight]>().to_vrf();
    // SAFETY: a row's cut-off stands in all eight lanes.
    let cut: Vrf<m![Rows, 1 # 8]> = unsafe { cut.reshape() };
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

/// Random keys, queries and weights: user 0's rows late in its room, user 1's among its first 2,048 entries. Every row's
/// mask against an exact choice by the same scores in f64.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const FIRST: [usize; 2] = [ENTRIES - Rows::SIZE, 1000];
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |count: usize, scale: f32, middle: f32| -> Vec<f32> {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale + middle
        };
        (0..count).map(|_| next()).collect()
    };
    let rows = User::SIZE * Rows::SIZE;
    let keys: Vec<f8e4m3> = random(User::SIZE * ENTRIES * Dim::SIZE, 1.7, 0.0).into_iter().map(f8e4m3::from_f32).collect();
    let queries: Vec<bf16> = random(rows * Heads::SIZE * Dim::SIZE, 1.7, 0.0).into_iter().map(bf16::from_f32).collect();
    // Some heads count against an entry.
    let weights = random(rows * Heads::SIZE, 3.0, 1.0);
    let row = |user: usize, row: usize| FIRST[user] + row;

    let places = (0..User::SIZE).flat_map(|_| (0..Slc::SIZE).flat_map(|s| (0..Ent::SIZE).map(move |i| place(s, i) as f32)));
    let places: Places = up(device, places.collect()).await?;
    let last = (0..rows).flat_map(|r| [row(r / Rows::SIZE, r % Rows::SIZE) as f32 + 0.5; 8]).collect();
    let last: Last = up(device, last).await?;
    let half = keys.len() / 2;
    let (key0, key1): (Keys, Keys) = (up(device, keys[..half].to_vec()).await?, up(device, keys[half..].to_vec()).await?);
    let q: Queries = up(device, queries.clone()).await?;
    let w: Weights = up(device, weights.iter().flat_map(|w| [*w; 8]).collect()).await?;
    let (mut us, mut masks) = (Vec::new(), Vec::new());
    for _ in 0..3 {
        let junk = vec![f32::from_bits(0xffff_ffff); Rows::SIZE * ENTRIES];
        let (mut mask0, mut mask1): (Mask, Mask) = (up(device, junk.clone()).await?, up(device, junk).await?);
        let started = std::time::Instant::now();
        let args = (&mut *device, &key0, &key1, &q, &w, &last, &places, &mut mask0, &mut mask1);
        launch(index_mask256, args).await.map_err(other)?;
        us.push(started.elapsed().as_secs_f64() * 1e6);
        masks.clear();
        for mask in [mask0, mask1] {
            masks.push(mask.to_host::<m![Slc, Rows, Win, Eight]>(&mut device.pdma).await.map_err(other)?.into_vec());
        }
    }

    let (mut few, mut many, mut wrong, mut later, mut odd) = (usize::MAX, 0, 0, 0, 0);
    let wide: Vec<f32> = keys.iter().map(|&k| f32::from(k)).collect();
    for user in 0..User::SIZE {
        for r in 0..Rows::SIZE {
            let at = user * Rows::SIZE + r;
            let score = |entry: usize| -> f64 {
                let key = &wide[(user * ENTRIES + entry) * Dim::SIZE..][..Dim::SIZE];
                (0..Heads::SIZE)
                    .map(|h| {
                        let q = &queries[(at * Heads::SIZE + h) * Dim::SIZE..][..Dim::SIZE];
                        let dot: f64 = q.iter().zip(key).map(|(q, k)| f64::from(q.to_f32()) * f64::from(*k)).sum();
                        dot.max(0.0) * f64::from(weights[at * Heads::SIZE + h])
                    })
                    .sum()
            };
            let mut best: Vec<(f64, usize)> = (0..=row(user, r)).map(|entry| (score(entry), entry)).collect();
            best.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            best.truncate(SEEN);
            let mut want = vec![false; ENTRIES];
            best.iter().for_each(|&(_, entry)| want[entry] = true);
            let mut seen = 0;
            for slice in 0..Slc::SIZE {
                for i in 0..Ent::SIZE {
                    let mask = masks[user][(slice * Rows::SIZE + r) * Ent::SIZE + i];
                    let entry = place(slice, i);
                    odd += usize::from(mask != 0.0 && !(mask < -1e10));
                    seen += usize::from(mask == 0.0);
                    wrong += usize::from((mask == 0.0) != want[entry]);
                    later += usize::from(mask == 0.0 && entry > row(user, r));
                }
            }
            let off = seen as isize - best.len() as isize;
            (few, many) = (few.min((off + SEEN as isize) as usize), many.max((off + SEEN as isize) as usize));
        }
    }
    Ok(vec![
        ("index mask, the fewest entries a row sees, 2048 is right".into(), few as f64),
        ("index mask, the most".into(), many as f64),
        ("index mask, entries a row where it is not the exact choice".into(), wrong as f64 / rows as f64),
        ("index mask, entries seen that come after the row".into(), later as f64),
        ("index mask, values neither 0 nor below -1e10".into(), odd as f64),
        ("index mask us, third launch".into(), us[2]),
    ])
}

pub(super) async fn up<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    assert_eq!(values.len(), A::SIZE);
    HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma).await.map_err(io::Error::other)
}
