//! NemoChonk (Mistral 5)'s two ends of the attention for 16 users, a launch each (innergate, 2026-12-29).
//!
//! [`attn_front16`]: from a normed row `a` [3072] the 16 query heads of 256, already over 16 as
//! `mistral5_attend` takes them, and the one key and value head, rounded to BF16 and then FP8, into the cache at every
//! user's own place. [`attn_back16`]: `wo` [3072, 4096] over what the heads gathered.
//!
//! Every slice of both clusters holds 8 neighbouring query outputs; the 512 of the key and the value lie in one slice
//! of eight, so that the processing elements load alike. The weights keep the checkpoint's order.

use super::mistral5_shared::RowsIn;
use super::qwen4_attn::{D, G, Kv};
use super::qwen4_kvcommit::convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Half = 2, Part = 256, Eight = 8, In = 3072, Out = 3072, Grp = 2, Row = 8, Heads = 4096, Which = 2];

type Chip = m![1];
type Cl = m![Half];
type Sl = m![Part];
type Dm<T, E> = DmTensor<T, Chip, Cl, Sl, E>;
/// Eight neighbouring outputs of `wo` a slice, three slices of four.
type OutSl = m![Out / 8 % 64, Out / 1024 # 4];

/// `wq`, FP8 codes of 64 times its values (`mistral5_gdp_block::sixty_fourths`).
pub type QueryW = HbmTensor<f8e4m3, Chip, m![Kv, G, D, In]>;
/// `wk`, then `wv`.
pub type CacheW = HbmTensor<bf16, Chip, m![Which, D, In]>;
/// The 16 users' queries side by side: a user's is `qwen4_attn::Query`.
pub type Queries = HbmTensor<f32, Chip, m![Grp, Row, Kv, G, D]>;
/// Every user's byte offset into the key and the value pool.
pub type Offsets = HbmTensor<i32, Chip, m![Grp, Row]>;
/// The 16 users' `qwen4_attn::AttendedRows` side by side.
pub type Attended = HbmTensor<bf16, Chip, m![Grp, Row, Heads]>;
/// `wo`, as [`QueryW`].
pub type BackW = HbmTensor<f8e4m3, Chip, m![Out, Heads]>;
pub type RowsOut = HbmTensor<bf16, Chip, m![Grp, Row, Out]>;

fn load_rows(device: &mut Device, rows: &RowsIn) -> Dm<bf16, m![Grp, Row, In]> {
    // SAFETY: the same axes under this module's names.
    let rows = unsafe { rows.view().reshape::<Chip, m![Grp, Row, In]>() };
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<Sl, m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// A user's key or value a slice.
type Token = DmTensor<bf16, Chip, m![1 # 2], m![Grp, Row, 1 # 16], m![D]>;
type Lanes = TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]>;

fn lanes(device: &mut Device, rows: &Dm<bf16, m![Grp, Row, In]>, group: usize) -> Lanes {
    device
        .sub
        .begin(rows.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// Eight users' queries of a slice, over 16.
fn queries(
    device: &mut Device,
    weights: &Dm<f8e4m3, m![Eight, In]>,
    lanes: &Lanes,
    out: &mut Dm<f32, m![Grp, Row, Eight]>,
    group: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 32], m![In % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Eight, In / 32], m![In % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Eight]>()
        .contract_lane::<m![Eight], m![Row]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Eight, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0625f32 / 64.0)
        .vector_widen_concat::<m![Eight], m![Row]>()
        .vector_final()
        .transpose::<m![Eight / 2, Row], m![Eight % 2 # 8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit_view(out.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Eight]>(group));
}

/// Eight users' keys and values, rounded; only one slice of eight holds any.
fn cached(
    device: &mut Device,
    weights: &Dm<bf16, m![Eight, In]>,
    lanes: &Lanes,
    out: &mut Dm<bf16, m![Grp, Row, Eight]>,
    group: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 16], m![In % 16]>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Eight, In / 32], m![In % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Eight]>()
        .contract_lane::<m![Eight], m![Row]>(LaneMode::Interleaved)
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Eight / 4, Row], m![Eight % 4 # 16]>()
        .commit_trim::<m![Eight % 4]>()
        .commit_view(out.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Eight]>(group));
}

/// The front of the attention for 16 users.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front16(
    device: &mut Device,
    query_weights: &QueryW,
    cache_weights: &CacheW,
    rows: &RowsIn,
    offsets: &Offsets,
    query: &mut Queries,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    let rows = load_rows(device, rows);
    let weights: DmTensor<f8e4m3, Chip, m![Kv], m![G, D / 8], m![D % 8, In]> = query_weights.to_dm(&mut device.tdma);
    // SAFETY: the same bytes under the slices' own names.
    let weights: Dm<f8e4m3, m![Eight, In]> = unsafe { weights.reshape() };
    let few: DmTensor<bf16, Chip, m![Which], m![D / 8, 1 # 8], m![D % 8, In]> = cache_weights.to_dm(&mut device.tdma);
    // SAFETY: as above; what the other seven slices of eight hold is computed with and never read.
    let few: Dm<bf16, m![Eight, In]> = unsafe { few.reshape() };
    let mut q: Dm<f32, m![Grp, Row, Eight]> = DmTensor::new();
    let mut kv: Dm<bf16, m![Grp, Row, Eight]> = DmTensor::new();
    for group in 0..2 {
        let lanes = lanes(device, &rows, group);
        queries(device, &weights, &lanes, &mut q, group);
        cached(device, &few, &lanes, &mut kv, group);
    }
    // SAFETY (both): back to the names of the outputs.
    let q: DmTensor<f32, Chip, m![Kv], m![G, D / 8], m![Grp, Row, D % 8]> = unsafe { q.reshape() };
    let kv: DmTensor<bf16, Chip, m![Which], m![D / 8, 1 # 8], m![Grp, Row, D % 8]> = unsafe { kv.reshape() };
    let mut keys: Token = DmTensor::new();
    let mut values: Token = DmTensor::new();
    kv.view()
        .cluster_tile::<m![Which], 1, m![1 # 2]>(0)
        .to_dm_view(&mut device.tdma, keys.view_mut());
    kv.view()
        .cluster_tile::<m![Which], 1, m![1 # 2]>(1)
        .to_dm_view(&mut device.tdma, values.view_mut());
    let keys = convert(device, keys);
    let values = convert(device, values);
    // A head's 256 values in a row: stored from where they lie, 32 bytes at a time, it counted 85,029 cycles.
    let mut heads: DmTensor<f32, Chip, m![Kv], m![Grp, Row, G, 1 # 2], m![D]> = DmTensor::new();
    q.view().to_dm_view(&mut device.tdma, heads.view_mut());
    heads.view().to_hbm_view(&mut device.tdma, query.view_mut());
    HbmTensorViewMut::<f8e4m3, Chip, m![D]>::scatter_buffer(key_pool)
        .by_byte_offsets(offsets.view())
        .from_dm(&mut device.tdma, keys);
    HbmTensorViewMut::<f8e4m3, Chip, m![D]>::scatter_buffer(value_pool)
        .by_byte_offsets(offsets.view())
        .from_dm(&mut device.tdma, values);
}

type BackDm<E, T = bf16> = DmTensor<T, Chip, m![Out / 512 % 2], OutSl, E>;

/// [`attn_back16`]'s work up to the whole rows, without its store to HBM.
pub(super) fn back_rows(
    device: &mut Device,
    attended: &Attended,
    weights: &BackW,
) -> DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![Out]> {
    let pieces: DmTensor<bf16, Chip, m![Out / 512 % 2], m![Grp, Row, Heads / 16 % 16], m![Heads / 256, Heads % 16]> =
        attended.to_dm(&mut device.tdma);
    let rows: BackDm<m![Grp, Row, Heads]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Heads / 256], m![Heads % 16]>()
        .switch::<OutSl, m![Heads / 256, Grp, Row, Heads / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Heads / 256, Grp, Row, Heads / 16 % 16], m![Heads % 16]>()
        .commit_trim::<m![Heads % 16]>()
        .commit();
    let weights: BackDm<m![Out % 8, Heads], f8e4m3> = weights.to_dm(&mut device.tdma);
    let mut y: BackDm<m![Grp, Row, Out % 8]> = DmTensor::new();
    for group in 0..2 {
        let lanes: TrfTensor<bf16, Chip, m![Out / 512 % 2], OutSl, m![Row], m![Heads]> = device
            .sub
            .begin(rows.view().tile::<m![Grp], 1, m![1 # 2, Row, Heads]>(group))
            .fetch::<m![Row, Heads / 16], m![Heads % 16]>()
            .collect::<m![Row, Heads / 16], m![Heads % 16]>()
            .to_trf();
        device
            .main
            .begin(weights.view())
            .fetch::<m![Out % 8, Heads / 32], m![Heads % 32]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![Out % 8, Heads / 16], m![Heads % 16]>()
            .contract_outer::<m![Out % 8, Heads / 32], m![Heads % 32], _, _, _>(&lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % 8]>()
            .contract_lane::<m![Out % 8], m![Row]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Out % 8, Row / 4], m![Row % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32 / 64.0)
            .vector_widen_concat::<m![Out % 8], m![Row]>()
            .vector_final()
            .cast::<bf16, m![Row # 16]>()
            .transpose::<m![Out % 8 / 4, Row], m![Out % 4 # 16]>()
            .commit_trim::<m![Out % 4]>()
            .commit_view(y.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Out % 8]>(group));
    }
    let mut whole: DmTensor<bf16, Chip, m![Grp], m![Row # 256], m![Out]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, whole.view_mut());
    whole
}

/// The back of the attention for 16 users.
#[device(chip = 1)]
pub fn attn_back16(device: &mut Device, attended: &Attended, weights: &BackW, out: &mut RowsOut) {
    let whole = back_rows(device, attended, weights);
    whole.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
