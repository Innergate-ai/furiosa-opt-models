//! How a prompt's tokens look through a text of any length (innergate, 2026-12-30): 128 rows of two users score 32,768
//! entries of their users in a launch, 32 launches being the model's 1,048,576.
//!
//! [`index_count`] says how many entries lie above each of eight cut-offs a row. The host narrows the cut-offs down on a
//! sample of the text first, then counts over the whole text and has every row's cut-off for its [`SEEN`] best.
//! [`index_mark`] then says which entries any row chooses: the attention goes over the list of these.
//!
//! The scores are `mistral5_index_scores`'. A user a cluster; a slice holds eight entries in a row of each of 16 windows
//! of 2,048, which lie wherever the tables say.

use super::mistral5_index_prompt_mask::{Dim, Eight, Heads, Rows, SEEN, Slc, User};
use super::qwen4_kvcommit::convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Win = 16, Ent = 128, Cuts = 8];

/// The entries of a user in a launch.
pub(super) const ENTRIES: usize = Slc::SIZE * Ent::SIZE;

type Chip = m![1];
type Dm<D, E> = DmTensor<D, Chip, m![User], m![Slc], E>;
type Vrf<E> = VrfTensor<f32, Chip, m![User], m![Slc], E>;

/// Where in the pool of keys every run of eight entries starts, in bytes.
pub type Tables = HbmTensor<i32, Chip, m![User, Slc, Win]>;
pub type Queries = HbmTensor<bf16, Chip, m![User, Rows, Heads, Dim]>;
/// Every head's weight eight times.
pub type Weights = HbmTensor<f32, Chip, m![User, Rows, Heads, Eight]>;
/// The last entry that a row may see and a half, eight times.
pub type Last = HbmTensor<f32, Chip, m![User, Rows, Eight]>;
/// Every entry's number in its user's text.
pub type Places = HbmTensor<f32, Chip, m![User, Slc, Win, Eight]>;
/// Every row's cut-offs, each eight times.
pub type CutOffs = HbmTensor<f32, Chip, m![User, Rows, Cuts, Eight]>;
/// The entries above every cut-off less those that are not.
pub type Counts = HbmTensor<f32, Chip, m![User, Cuts / 2, Rows, Cuts % 2, 1 # 8]>;
/// Every row's one cut-off, eight times.
pub type Cut = HbmTensor<f32, Chip, m![User, Rows, Eight]>;
/// Above 0 where a row chooses the entry.
pub type Marks = HbmTensor<f32, Chip, m![User, Slc, Ent]>;

/// The keys of a launch's entries, wherever they lie.
fn gathered(device: &mut Device, pool: &HbmBuffer, tables: &Tables) -> Dm<f8e4m3, m![Ent, Dim]> {
    let keys: Dm<f8e4m3, m![Win, Eight, Dim]> = HbmTensorView::<f8e4m3, Chip, m![Eight, Dim]>::gather_buffer(pool)
        .by_byte_offsets(tables)
        .to_dm(&mut device.tdma);
    // SAFETY: 16 x 8 entries are 128 in order.
    unsafe { keys.reshape() }
}

/// The products of 128 rows' queries with every key, those below 0 as 0.
fn products(device: &mut Device, keys: Dm<f8e4m3, m![Ent, Dim]>, queries: &Queries) -> Dm<f32, m![Rows, Heads, Ent]> {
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

/// [`products`] with the queries in FP8 as the keys are, of which the engine takes twice as many a cycle: good enough to
/// say where to look, not for the choice itself.
fn rough_products(device: &mut Device, keys: Dm<f8e4m3, m![Ent, Dim]>, queries: &Queries) -> Dm<f32, m![Rows, Heads, Ent]> {
    let lanes: TrfTensor<f8e4m3, Chip, m![User], m![Slc], m![Ent % 8], m![Ent / 8, Dim]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![Ent % 8, Ent / 8, Dim / 32], m![Dim % 32]>()
        .collect::<m![Ent % 8, Ent / 8, Dim / 32], m![Dim % 32]>()
        .to_trf();
    let pieces: DmTensor<bf16, Chip, m![User], m![Rows, Dim / 64], m![Heads, Dim % 64]> = queries.to_dm(&mut device.tdma);
    let pieces = convert(device, pieces);
    let queries: Dm<f8e4m3, m![Rows, Heads, Dim]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Heads, Dim % 64 / 32], m![Dim % 32]>()
        .switch::<m![Slc], m![Heads, Dim % 64 / 32, Rows, Dim / 64]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Heads, Dim % 64 / 32, Rows, Dim / 64], m![Dim % 32]>()
        .commit_trim::<m![Dim % 32]>()
        .commit();
    device
        .main
        .begin(queries.view())
        .fetch::<m![Rows, Heads, Ent / 8, Dim / 32], m![Dim % 32]>()
        .collect::<m![Rows, Heads, Ent / 8, Dim / 32], m![Dim % 32]>()
        .contract_outer::<m![Rows, Heads, Ent / 8, Dim / 64], m![Dim % 64], _, _, _>(&lanes)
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

/// The heads' `dots` times the heads' weights, summed.
fn weighted(device: &mut Device, dots: &Dm<f32, m![Rows, Heads, Ent]>, weights: &Weights) -> Dm<f32, m![Rows, Ent]> {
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
    // Loops unroll in a kernel's own body only.
    weigh(device, dots, &weights, &mut scores, 0);
    weigh(device, dots, &weights, &mut scores, 1);
    weigh(device, dots, &weights, &mut scores, 2);
    weigh(device, dots, &weights, &mut scores, 3);
    scores
}

/// The heads' products times their weights, summed; far below 0 where the entry comes after the row.
fn scores(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    last: &Last,
    places: &Places,
) -> Dm<f32, m![Rows, Ent]> {
    let keys = gathered(device, pool, tables);
    let dots = products(device, keys, queries);
    let scores = weighted(device, &dots, weights);
    drop(dots);
    let places: Dm<f32, m![Win, Eight]> = places.to_dm(&mut device.tdma);
    // SAFETY: as the keys.
    let places: Dm<f32, m![Ent]> = unsafe { places.reshape() };
    let last: Dm<f32, m![Rows, Eight]> = last.to_dm(&mut device.tdma);
    let last = eightfold(device, &last);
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
    hide(device, &scores, &later, &mut seen, 0);
    hide(device, &scores, &later, &mut seen, 1);
    hide(device, &scores, &later, &mut seen, 2);
    hide(device, &scores, &later, &mut seen, 3);
    hide(device, &scores, &later, &mut seen, 4);
    hide(device, &scores, &later, &mut seen, 5);
    hide(device, &scores, &later, &mut seen, 6);
    hide(device, &scores, &later, &mut seen, 7);
    seen
}

/// A value a row as an operand for every lane.
fn eightfold(device: &mut Device, values: &Dm<f32, m![Rows, Eight]>) -> Vrf<m![Rows, 1 # 8]> {
    let values: Vrf<m![Rows, Eight]> =
        device.sub.begin(values.view()).fetch::<m![Rows], m![Eight]>().collect::<m![Rows], m![Eight]>().to_vrf();
    // SAFETY: a row's value stands in all eight lanes.
    unsafe { values.reshape() }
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

/// 16 rows' scores without the entries that come after the row.
fn hide(
    device: &mut Device,
    scores: &Dm<f32, m![Rows, Ent]>,
    later: &Dm<f32, m![Rows, Ent]>,
    out: &mut Dm<f32, m![Rows, Ent]>,
    part: usize,
) {
    let later: Vrf<m![Rows % 16, Ent]> = device
        .sub
        .begin(later.view().tile::<m![Rows / 16], 1, m![1 # 8, Rows % 16, Ent]>(part))
        .fetch::<m![Rows % 16, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows % 16, Ent / 8], m![Ent % 8]>()
        .to_vrf();
    device
        .main
        .begin(scores.view().tile::<m![Rows / 16], 1, m![1 # 8, Rows % 16, Ent]>(part))
        .fetch::<m![Rows % 16, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows % 16, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows % 16, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &later)
        .vector_widen_concat::<m![Rows % 16, Ent / 8], m![Ent % 8]>()
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit_view(out.view_mut().tile::<m![Rows / 16], 1, m![1 #{!} 8, Rows % 16, Ent]>(part));
}

/// Two cut-offs' counts to the store.
fn count(
    device: &mut Device,
    scores: &Dm<f32, m![Rows, Ent]>,
    cuts: &Dm<f32, m![Rows, Cuts, Eight]>,
    out: &mut Counts,
    part: usize,
) {
    let cuts: Vrf<m![Rows, Cuts % 2, Eight]> = device
        .sub
        .begin(cuts.view().tile::<m![Cuts / 2], 1, m![Rows, 1 # 4, Cuts % 2, Eight]>(part))
        .fetch::<m![Rows, Cuts % 2], m![Eight]>()
        .collect::<m![Rows, Cuts % 2], m![Eight]>()
        .to_vrf();
    // SAFETY: a cut-off stands in all eight lanes.
    let cuts: Vrf<m![Rows, Cuts % 2, 1 # 8]> = unsafe { cuts.reshape() };
    let counts: DmTensor<f32, Chip, m![User], m![1 # 256], m![Rows, Cuts % 2, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Rows, Cuts % 2, Ent / 8], m![Ent % 8]>()
        .collect::<m![Rows, Cuts % 2, Ent / 8], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Cuts % 2, Ent / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &cuts)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
        .vector_fp_unary(FpUnaryOp::Tanh)
        .vector_intra_slice_reduce::<Ent, m![Rows, Cuts % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Rows, Cuts % 2]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let out = out.view_mut().tile::<m![Cuts / 2], 1, m![User, 1 #{!} 4, Rows, Cuts % 2, 1 # 8]>(part);
    counts.view().to_hbm_view(&mut device.tdma, out);
}

/// Every row's cut-offs in every slice.
fn cut_offs(device: &mut Device, cuts: &CutOffs) -> Dm<f32, m![Rows, Cuts, Eight]> {
    let pieces: DmTensor<f32, Chip, m![User], m![Rows, Cuts / 4], m![Cuts % 4, Eight]> = cuts.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![Cuts % 4], m![Eight]>()
        .switch::<m![Slc], m![Cuts % 4, Rows, Cuts / 4]>(SwitchConfig::Broadcast01 { slice1: 256, slice0: 1, time0: 1 })
        .collect::<m![Cuts % 4, Rows, Cuts / 4], m![Eight]>()
        .commit_trim::<m![Eight]>()
        .commit()
}

/// How many of the tables' entries lie above every row's eight cut-offs.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_count(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    last: &Last,
    places: &Places,
    cuts: &CutOffs,
    out: &mut Counts,
) {
    let scores = scores(device, pool, tables, queries, weights, last, places);
    let cuts = cut_offs(device, cuts);
    #[unroll]
    for part in 0..4 {
        count(device, &scores, &cuts, out, part);
    }
}

/// [`index_count`] where every row sees every entry. Exact: cut-offs placed by rough scores miss their rank.
#[device(chip = 1)]
pub fn index_count_all(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    cuts: &CutOffs,
    out: &mut Counts,
) {
    let keys = gathered(device, pool, tables);
    let dots = products(device, keys, queries);
    let scores = weighted(device, &dots, weights);
    drop(dots);
    let cuts = cut_offs(device, cuts);
    #[unroll]
    for part in 0..4 {
        count(device, &scores, &cuts, out, part);
    }
}

/// Which of the tables' entries lie above the cut-off of any row: the largest difference of a row's score and cut-off.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_mark(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    last: &Last,
    places: &Places,
    cut: &Cut,
    out: &mut Marks,
) {
    let scores = scores(device, pool, tables, queries, weights, last, places);
    mark(device, &scores, cut, out);
}

/// [`index_mark`] where every row sees every entry, by [`rough_products`].
#[device(chip = 1)]
pub fn index_mark_all(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    cut: &Cut,
    out: &mut Marks,
) {
    let keys = gathered(device, pool, tables);
    let dots = rough_products(device, keys, queries);
    let scores = weighted(device, &dots, weights);
    drop(dots);
    mark(device, &scores, cut, out);
}

/// The largest difference of an entry's scores and the rows' cut-offs, to the store.
fn mark(device: &mut Device, scores: &Dm<f32, m![Rows, Ent]>, cut: &Cut, out: &mut Marks) {
    let cut: Dm<f32, m![Rows, Eight]> = cut.to_dm(&mut device.tdma);
    let cut = eightfold(device, &cut);
    let marks: Dm<f32, m![Ent]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Ent / 8, Rows], m![Ent % 8]>()
        .collect::<m![Ent / 8, Rows], m![Ent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Ent / 8, Rows, Ent % 8 / 4], m![Ent % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &cut)
        .vector_intra_slice_reduce::<Rows, m![Ent / 4], m![Ent % 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_concat::<m![Ent / 8], m![Ent % 8]>()
        .vector_final()
        .commit_trim::<m![Ent % 8]>()
        .commit();
    marks.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Random keys in shuffled pages, queries and weights, the rows late in user 0's text and early in user 1's: the counts
/// and marks against the same scores in f64, and [`super::mistral5_collect`]'s copies byte for byte.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use super::mistral5_collect::{self as collect, collect_entries, collect_keys};
    use super::mistral5_gdp_block::alloc;
    use super::mistral5_index_prompt_mask::up;
    use super::mistral5_index_scores::fp8_e4m3_f64;
    use super::mistral5_layer::read;
    use super::qwen4_arena::tensor;
    use rayon::prelude::*;
    const FIRST: [usize; 2] = [ENTRIES - Rows::SIZE, 5000];
    const POOL: usize = 40 * SEEN;
    const WIDE: usize = 8192;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let rows = User::SIZE * Rows::SIZE;
    // FP8 below 2, either sign.
    let keys: Vec<u8> = (0..POOL * Dim::SIZE).map(|_| ((random() + 1.0) * 64.0) as u8).map(|bits| (bits & 64) << 1 | bits & 63).collect();
    let queries: Vec<bf16> = (0..rows * Heads::SIZE * Dim::SIZE).map(|_| bf16::from_f32(random() * 1.7)).collect();
    let weights: Vec<f32> = (0..rows * Heads::SIZE).map(|_| random() * 3.0 + 1.0).collect();
    // 7 and 40 have no factor in common: every page once.
    let page = |user: usize, window: usize| ((user * Win::SIZE + window) * 7 + 3) % 40;
    let place = |user: usize, entry: usize| page(user, entry / SEEN) * SEEN + entry % SEEN;
    let runs = |f: &dyn Fn(usize, usize) -> usize| -> Vec<usize> {
        let runs = (0..Slc::SIZE).flat_map(|slice| (0..Win::SIZE).map(move |window| window * SEEN + slice * 8));
        (0..2).flat_map(|user| runs.clone().map(move |entry| (user, entry))).map(|(user, entry)| f(user, entry)).collect()
    };
    let pool = super::mistral5_gdp_block::upload(device, keys.clone()).await?;
    let tables = runs(&|user, entry| place(user, entry) * Dim::SIZE).into_iter().map(|at| at as i32).collect();
    let tables: Tables = up(device, tables).await?;
    let places = runs(&|_, entry| entry).into_iter().flat_map(|run| (run..run + 8).map(|entry| entry as f32)).collect();
    let places: Places = up(device, places).await?;
    let own = |row: usize| FIRST[row / Rows::SIZE] + row % Rows::SIZE;
    let last: Last = up(device, (0..rows).flat_map(|row| [own(row) as f32 + 0.5; 8]).collect()).await?;
    let q: Queries = up(device, queries.clone()).await?;
    let w: Weights = up(device, weights.iter().flat_map(|w| [*w; 8]).collect()).await?;

    let wide: Vec<f64> = keys.iter().map(|&k| fp8_e4m3_f64(k)).collect();
    let asked: Vec<f64> = queries.iter().map(|q| f64::from(q.to_f32())).collect();
    let scores: Vec<Vec<f64>> = (0..rows)
        .into_par_iter()
        .map(|row| {
            let score = |entry: usize| -> f64 {
                let key = &wide[place(row / Rows::SIZE, entry) * Dim::SIZE..][..Dim::SIZE];
                let head = |h: usize| {
                    let q = &asked[(row * Heads::SIZE + h) * Dim::SIZE..][..Dim::SIZE];
                    q.iter().zip(key).map(|(q, k)| q * k).sum::<f64>().max(0.0) * f64::from(weights[row * Heads::SIZE + h])
                };
                (0..Heads::SIZE).map(head).sum()
            };
            (0..=own(row)).map(score).collect()
        })
        .collect();
    // From nearly all entries to nearly none.
    let cuts: Vec<f32> = (0..rows).flat_map(|row| (0..Cuts::SIZE).map(move |cut| cut as f32 * 20.0 - 19.5 + row as f32 / 1000.0)).collect();
    let c: CutOffs = up(device, cuts.iter().flat_map(|cut| [*cut; 8]).collect()).await?;
    let one: Vec<f32> = scores
        .iter()
        .map(|scores| {
            let mut sorted = scores.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            ((sorted[19] + sorted[20]) / 2.0) as f32
        })
        .collect();
    let cut: Cut = up(device, one.iter().flat_map(|cut| [*cut; 8]).collect()).await?;

    let mut report = Vec::new();
    let (mut counts, mut marks): (Counts, Marks) = (up(device, vec![0.0; <m![User, Cuts / 2, Rows, Cuts % 2, 1 # 8]>::SIZE]).await?, up(device, vec![0.0; <m![User, Slc, Ent]>::SIZE]).await?);
    let mut us = [0.0; 2];
    for _ in 0..3 {
        let started = std::time::Instant::now();
        launch(index_count, (&mut *device, &pool, &tables, &q, &w, &last, &places, &c, &mut counts)).await.map_err(other)?;
        us[0] = started.elapsed().as_secs_f64() * 1e6;
        let started = std::time::Instant::now();
        launch(index_mark, (&mut *device, &pool, &tables, &q, &w, &last, &places, &cut, &mut marks)).await.map_err(other)?;
        us[1] = started.elapsed().as_secs_f64() * 1e6;
    }
    let counts = counts.to_host::<m![User, Cuts / 2, Rows, Cuts % 2, 1 # 8]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let (mut worst, mut sum) = (0f64, 0f64);
    for user in 0..2 {
        for row in 0..Rows::SIZE {
            for i in 0..Cuts::SIZE {
                let got = counts[(((user * 4 + i / 2) * Rows::SIZE + row) * 2 + i % 2) * (counts.len() / (rows * Cuts::SIZE))];
                let got = (f64::from(got) + ENTRIES as f64) / 2.0;
                let at = user * Rows::SIZE + row;
                let want = scores[at].iter().filter(|&&score| score > f64::from(cuts[at * Cuts::SIZE + i])).count() as f64;
                worst = worst.max((got - want).abs());
                sum += want;
            }
        }
    }
    report.push(("index count, the worst count is off by".into(), worst));
    report.push(("index count, entries above a cut-off on average".into(), sum / (rows * Cuts::SIZE) as f64));
    let marks = marks.to_host::<m![User, Slc, Ent]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let (mut wrong, mut marked) = (0, 0);
    for user in 0..2 {
        let mut want = vec![false; ENTRIES];
        for row in user * Rows::SIZE..(user + 1) * Rows::SIZE {
            scores[row].iter().enumerate().for_each(|(entry, &score)| want[entry] |= score > f64::from(one[row]));
        }
        for slice in 0..Slc::SIZE {
            for i in 0..Ent::SIZE {
                let got = marks[(user * Slc::SIZE + slice) * Ent::SIZE + i] > 0.0;
                marked += usize::from(got);
                wrong += usize::from(got != want[i / 8 * SEEN + slice * 8 + i % 8]);
            }
        }
    }
    report.push(("index mark, entries marked".into(), marked as f64));
    report.push(("index mark, entries that differ".into(), wrong as f64));
    report.push(("index count us, third launch".into(), us[0]));
    report.push(("index mark us, third launch".into(), us[1]));

    // Without hiding: as with rows that see everything.
    let every: Last = up(device, vec![1e6; rows * 8]).await?;
    let (mut results, mut us) = (Vec::new(), [0.0; 2]);
    let empty = [<m![User, Cuts / 2, Rows, Cuts % 2, 1 # 8]>::SIZE, <m![User, Slc, Ent]>::SIZE];
    for all in [false, true, true] {
        let (mut counts, mut marks): (Counts, Marks) = (up(device, vec![0.0; empty[0]]).await?, up(device, vec![0.0; empty[1]]).await?);
        if all {
            let started = std::time::Instant::now();
            launch(index_count_all, (&mut *device, &pool, &tables, &q, &w, &c, &mut counts)).await.map_err(other)?;
            us[0] = started.elapsed().as_secs_f64() * 1e6;
            let started = std::time::Instant::now();
            launch(index_mark_all, (&mut *device, &pool, &tables, &q, &w, &cut, &mut marks)).await.map_err(other)?;
            us[1] = started.elapsed().as_secs_f64() * 1e6;
        } else {
            launch(index_count, (&mut *device, &pool, &tables, &q, &w, &every, &places, &c, &mut counts)).await.map_err(other)?;
            launch(index_mark, (&mut *device, &pool, &tables, &q, &w, &every, &places, &cut, &mut marks)).await.map_err(other)?;
        }
        let counts = counts.to_host::<m![User, Cuts / 2, Rows, Cuts % 2, 1 # 8]>(&mut device.pdma).await.map_err(other)?.into_vec();
        let marks = marks.to_host::<m![User, Slc, Ent]>(&mut device.pdma).await.map_err(other)?.into_vec();
        let step = counts.len() / (rows * Cuts::SIZE);
        results.push((counts.into_iter().step_by(step).collect::<Vec<f32>>(), marks));
    }
    let off = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a != b).count() as f64;
    let most = results[0].0.iter().zip(&results[2].0).map(|(a, b)| f64::from((a - b).abs()) / 2.0).fold(0.0, f64::max);
    report.push(("counts without hiding, the most that one is off by".into(), most));
    let marked = |marks: &[f32]| marks.iter().filter(|&&mark| mark > 0.0).count() as f64;
    let other_way = results[0].1.iter().zip(&results[2].1).filter(|(a, b)| (**a > 0.0) != (**b > 0.0)).count() as f64;
    report.push(("rough marks, entries marked".into(), marked(&results[2].1)));
    report.push(("exact marks, entries marked".into(), marked(&results[0].1)));
    report.push(("rough marks, entries that differ".into(), other_way));
    report.push(("control, counts that differ with hiding (must be many)".into(), {
        let hidden: Vec<f32> = counts.iter().copied().step_by(counts.len() / (rows * Cuts::SIZE)).collect();
        off(&hidden, &results[2].0)
    }));
    report.push(("count without hiding us".into(), us[0]));
    report.push(("mark without hiding us".into(), us[1]));

    // Any order will do: entries 13 apart, the pool's 256 bytes being two keys.
    let size = [Dim::SIZE, 2 * Dim::SIZE];
    let from = |i: usize, size: usize| i * 13 % (keys.len() / size);
    let offsets = |size: usize| (0..2 * WIDE).map(|i| (from(i, size) * size) as i32).collect::<Vec<i32>>();
    let (small, large): (collect::Tables, collect::Tables) = (up(device, offsets(size[0])).await?, up(device, offsets(size[1])).await?);
    let copies = [alloc(device, 2 * WIDE * size[0])?, alloc(device, 2 * WIDE * size[1])?];
    let (mut some_keys, mut entries): (collect::Keys, collect::Entries) = (tensor(&copies[0])?, tensor(&copies[1])?);
    let mut us = [0.0; 2];
    for _ in 0..3 {
        let started = std::time::Instant::now();
        launch(collect_keys, (&mut *device, &pool, &small, &mut some_keys)).await.map_err(other)?;
        us[0] = started.elapsed().as_secs_f64() * 1e6;
        let started = std::time::Instant::now();
        launch(collect_entries, (&mut *device, &pool, &large, &mut entries)).await.map_err(other)?;
        us[1] = started.elapsed().as_secs_f64() * 1e6;
    }
    let got = [read(device, &copies[0]).await?, read(device, &copies[1]).await?];
    for ((name, got), size) in [("keys", &got[0]), ("entries", &got[1])].into_iter().zip(size) {
        let mut wrong = 0;
        for user in 0..2 {
            for entry in 0..WIDE {
                let (window, slice, i) = (entry / SEEN, entry % SEEN / 8, entry % 8);
                let table = ((user * Slc::SIZE + slice) * 4 + window) * 8 + i;
                let want = &keys[from(table, size) * size..][..size];
                wrong += usize::from(&got[(user * WIDE + entry) * size..][..size] != want);
            }
        }
        report.push((format!("collected {name} that differ"), wrong as f64));
    }
    report.push(("collect keys us, third launch".into(), us[0]));
    report.push(("collect entries us, third launch".into(), us[1]));
    Ok(report)
}
