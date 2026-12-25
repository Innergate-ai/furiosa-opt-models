//! `experts_rings` with the scales of all eight items gathered once (innergate).
//!
//! [`experts_rings`](super::qwen4_experts_wide::experts_rings) copies each item's offset pieces into
//! HBM tensors of their own (a gather takes its offsets from a whole tensor) and gathers the item's
//! scales in two small gathers. Here the two scale gathers run once for all eight items before the
//! first item: the whole offset tables at.2 and at.3 ([`Items8`, R / 16]) are the gathers' indices,
//! and the results are DM tensors with an extra [`Items8`] axis in the elements, which each item
//! reads its own tile of. The scales of eight items are 128 bytes a slice, beside two items' codes
//! of tens of kilobytes a slice.
//!
//! The codes' and rows' gathers, the weights, the arithmetic and the order of the other prefetches
//! are as they were; every value is computed by the same operations in the same order, so the terms
//! are bit-identical. One further copy goes with the hoisting: `experts_rings` gathers an item's
//! rows and copies them into the item's tensor, here the gather fills the item's own tensor (both
//! clusters' copies in one broadcast) and `gate_up_h` reads a view of it.

use super::qwen4_bank::{Blk, FLOOR, G128, MAGNITUDE, NBlk, Proj, RECIPROCAL};
use super::qwen4_experts_wide::{
    swiglu, BatchSrc, BatchTerms, BatchW, Exps, Flits, Grp, Items8, Parts, Rec, Records, RingGu,
    RingOne, R, Src, Tok, Words2,
};
use super::qwen4_project::{Hidden, Narrow};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

type Chip = m![1];
/// Cluster: half of the intermediate features.
type Cl = m![Narrow / 256];
/// Row slices: (ring, input block, row group of 4).
type XSl = m![R / 16, Blk, R % 16 / 4];
/// Gate/up slices: (ring, 64 features, input block).
type GSl = m![R / 16, Narrow % 256 / 64, Blk];
/// Gate/up sums: (ring, 64 features, 8 features, 8 rows).
type SSl = m![R / 16, Narrow % 256 / 64, Narrow % 64 / 8, R % 16 / 8];
/// Down cluster: half of the outputs; every cluster reads all of `h`.
type OCl = m![Hidden / 1024];
/// Down slices: (ring, 32 outputs, input block of either half).
type DSl = m![R / 16, Hidden % 1024 / 32, NBlk % 2];
/// Down sums: (ring, 32 outputs, 8 rows).
type YSl = m![R / 16, Hidden % 1024 / 32, R % 16 / 8];
/// Terms: (ring, 256 outputs, row).
type TSl = m![R / 16, Hidden % 1024 / 256, R % 8, R % 16 / 8];

/// An item's rows as the records gather fills them: both clusters' copies in one broadcast.
type RowsDm = DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp, R % 4, Rec]>;
/// One expert's gate and up sums of 256 rows.
type SumsDm = DmTensor<f32, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Proj, Narrow % 8]>;

/// An item's operands the hoisting leaves per item: the two projections' codes, the routing weights
/// and the rows. The scales come from the tensors gathered once for all items.
struct LoadsH {
    w: DmTensor<f8e4m3, Chip, Cl, GSl, m![Proj, Narrow % 64, G128]>,
    dw: DmTensor<f8e4m3, Chip, OCl, DSl, m![NBlk / 2, Hidden % 32, G128]>,
    wd: DmTensor<f32, Chip, OCl, YSl, m![Grp, R % 8, 1 # 8]>,
    rows: RowsDm,
}

impl LoadsH {
    fn new() -> Self {
        Self {
            w: DmTensor::new(),
            dw: DmTensor::new(),
            wd: DmTensor::new(),
            rows: DmTensor::new(),
        }
    }
}

/// `qwen4_experts_wide::gate_up` with the scales as a view of the tensor gathered for all items.
fn gate_up_h(
    device: &mut Device,
    LoadsH { w, rows, .. }: &LoadsH,
    sw: DmTensorView<f32, Chip, Cl, GSl, m![Proj, 1 # 2]>,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> SumsDm {
    let rows = rows.view();
    // SAFETY: a record is 128 codes and 32 bytes more.
    let xd = unsafe { rows.clone().reshape::<Chip, Cl, XSl, m![Grp, R % 4, G128 # 160]>() };
    // SAFETY: the record's last 32 bytes hold FP32 values, the scale first.
    let xs = unsafe {
        rows.reinterpret::<f32, m![Grp, R % 4, Flits, 1 # 8]>()
            .reshape::<Chip, Cl, XSl, m![Grp, R % 4, Flits, 1 # 8]>()
    };
    let xs = xs.tile::<m![Flits], 1, m![Grp, R % 4, Flits = 1 # 5, 1 # 8]>(4);
    let sx: DmTensor<f32, Chip, Cl, GSl, m![Grp, R % 4, R % 16 / 4, 1 # 8]> = device
        .main
        .begin(xs)
        .fetch::<m![Grp, R % 4], m![1 # 8]>()
        .switch::<GSl, m![Grp, R % 4, R % 16 / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 4,
        })
        .collect::<m![Grp, R % 4, R % 16 / 4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    prefetch(device, 0);
    let sxv: VrfTensor<f32, Chip, Cl, GSl, m![Grp, R % 4, R % 16 / 4, 1 # 8]> = device
        .sub
        .begin(sx.view())
        .fetch::<m![Grp, R % 4, R % 16 / 4], m![1 # 8]>()
        .collect::<m![Grp, R % 4, R % 16 / 4], m![1 # 8]>()
        .to_vrf();
    let swv: VrfTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 8]> = device
        .sub
        .begin(sw)
        .fetch::<m![Proj], m![1 # 8]>()
        .collect::<m![Proj], m![1 # 8]>()
        .to_vrf();
    let wt: TrfTensor<f8e4m3, Chip, Cl, GSl, m![Narrow % 8], m![Proj, Narrow % 64 / 8, G128]> = device
        .sub
        .begin(w.view())
        .fetch::<m![Narrow % 8, Proj, Narrow % 64 / 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![Narrow % 8, Proj, Narrow % 64 / 8, G128 / 32], m![G128 % 32]>()
        .to_trf();
    device
        .main
        .begin(xd)
        .fetch::<m![Grp, R % 4, G128 / 32], m![G128 % 32]>()
        .switch::<GSl, m![Grp, R % 4, G128 / 32, R % 16 / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 4,
        })
        .collect::<m![Grp, R % 4, G128 / 32, R % 16 / 4], m![G128 % 32]>()
        .contract_outer::<m![Grp, R % 4, G128 / 32, R % 16 / 4, Proj, Narrow % 64 / 8], m![G128 % 32], _, _, _>(
            &wt,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Grp, R % 4, R % 16 / 4, Proj, Narrow % 64 / 8]>()
        .contract_lane::<m![Grp, R % 4, R % 16 / 4, Proj, Narrow % 64 / 8], m![Narrow % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 4, R % 16 / 4, Proj, Narrow % 64 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sxv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &swv)
        .vector_widen_concat::<m![Grp, R % 4, R % 16 / 4, Proj, Narrow % 64 / 8], m![Narrow % 8]>()
        .vector_inter_slice_reduce::<SSl, m![Grp, R % 4, R / 4 % 2, Proj]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Narrow % 8]>()
        .commit()
}

/// `qwen4_experts_wide::down` with the down scales as a view of the tensor gathered for all items.
fn down_h(
    device: &mut Device,
    LoadsH { dw, wd, .. }: &LoadsH,
    dsd: DmTensorView<f32, Chip, OCl, DSl, m![NBlk / 2, 1 # 2]>,
    h: &DmTensor<bf16, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Narrow % 8]>,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> DmTensor<bf16, Chip, OCl, TSl, m![Grp, Hidden % 256]> {
    // Both clusters get both halves of h.
    let both: DmTensor<bf16, Chip, OCl, SSl, m![Narrow / 256, Grp, R % 4, R / 4 % 2, Narrow % 8]> =
        h.to_dm(&mut device.tdma);
    let hd: DmTensor<
        bf16,
        Chip,
        OCl,
        m![R / 16, Hidden % 1024 / 32, Narrow % 256 / 128],
        m![Narrow / 256, Grp, R % 4, Narrow % 128 / 64, Narrow % 64 / 8, R % 16 / 8, R / 4 % 2, Narrow % 8],
    > = device
        .main
        .begin(both.view())
        .fetch::<m![Narrow / 256, Grp, R % 4], m![R / 4 % 2, Narrow % 8]>()
        .switch::<
            m![R / 16, Hidden % 1024 / 32, Narrow % 256 / 128],
            m![Narrow / 256, Grp, R % 4, Narrow % 128 / 64, Narrow % 64 / 8, R % 16 / 8],
        >(SwitchConfig::TransposedBroadcast1 { slice1: 2, slice0: 32 })
        .collect::<
            m![Narrow / 256, Grp, R % 4, Narrow % 128 / 64, Narrow % 64 / 8, R % 16 / 8],
            m![R / 4 % 2, Narrow % 8],
        >()
        .commit_trim::<m![R / 4 % 2, Narrow % 8]>()
        .commit();
    prefetch(device, 2);
    // SAFETY: 512 features are 4 blocks of 128, in order.
    let hd: DmTensor<
        bf16,
        Chip,
        OCl,
        DSl,
        m![NBlk / 2, Grp, R % 4, G128 / 64, G128 % 64 / 8, R % 16 / 8, R / 4 % 2, G128 % 8],
    > = unsafe { hd.reshape() };
    type Row = m![NBlk / 2, Grp, R % 16 / 8, R / 4 % 2, R % 4];
    type HT = m![NBlk / 2, Grp, R % 16 / 8, R / 4 % 2, R % 4, G128 / 64, G128 % 64 / 8];
    let hscale: DmTensor<f32, Chip, OCl, DSl, m![NBlk / 2, Grp, R % 16, 1 # 8]> = device
        .main
        .begin(hd.view())
        .fetch::<HT, m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<HT, m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![NBlk / 2, Grp, R % 16 / 8, R / 4 % 2, R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, Row, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let hsv: VrfTensor<f32, Chip, OCl, DSl, m![NBlk / 2, Grp, R % 16, 1 # 8]> = device
        .sub
        .begin(hscale.view())
        .fetch::<m![NBlk / 2, Grp, R % 16], m![1 # 8]>()
        .collect::<m![NBlk / 2, Grp, R % 16], m![1 # 8]>()
        .to_vrf();
    let hcodes: DmTensor<f8e4m3, Chip, OCl, DSl, m![NBlk / 2, Grp, R % 16, G128]> = device
        .main
        .begin(hd.view())
        .fetch::<HT, m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<HT, m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![NBlk / 2, Grp, R % 16 / 8, R / 4 % 2, R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&hsv)
        .vector_widen_concat::<HT, m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    prefetch(device, 3);
    let dt: TrfTensor<f8e4m3, Chip, OCl, DSl, m![Hidden % 8], m![NBlk / 2, Hidden % 32 / 8, G128]> = device
        .sub
        .begin(dw.view())
        .fetch::<m![Hidden % 8, NBlk / 2, Hidden % 32 / 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![Hidden % 8, NBlk / 2, Hidden % 32 / 8, G128 / 32], m![G128 % 32]>()
        .to_trf();
    let dsv: VrfTensor<f32, Chip, OCl, DSl, m![NBlk / 2, 1 # 8]> = device
        .sub
        .begin(dsd)
        .fetch::<m![NBlk / 2], m![1 # 8]>()
        .collect::<m![NBlk / 2], m![1 # 8]>()
        .to_vrf();
    let ysum: DmTensor<f32, Chip, OCl, YSl, m![NBlk / 2, Grp, R % 8, Hidden % 32]> = device
        .main
        .begin(hcodes.view())
        .fetch::<m![NBlk / 2, Grp, R % 16, G128 / 32], m![G128 % 32]>()
        .collect::<m![NBlk / 2, Grp, R % 16, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![NBlk / 2, Grp, R % 16, G128 / 32, Hidden % 32 / 8], m![G128 % 32], _, _, _>(&dt)
        .contract_packet::<m![1]>()
        .contract_time::<m![NBlk / 2, Grp, R % 16, Hidden % 32 / 8]>()
        .contract_lane::<m![NBlk / 2, Grp, R % 16, Hidden % 32 / 8], m![Hidden % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![NBlk / 2, Grp, R % 16, Hidden % 32 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &hsv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &dsv)
        .vector_widen_concat::<m![NBlk / 2, Grp, R % 16, Hidden % 32 / 8], m![Hidden % 8]>()
        .vector_inter_slice_reduce::<YSl, m![NBlk / 2, Grp, R % 8, Hidden % 32 / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let half = |p: usize| {
        ysum.view()
            .tile::<m![NBlk / 2], 1, m![NBlk / 2 = 1 # 2, Grp, R % 8, Hidden % 32]>(p)
    };
    type YT = m![Grp, R % 8, Hidden % 32 / 8];
    let y1: VrfTensor<f32, Chip, OCl, YSl, m![Grp, R % 8, Hidden % 32]> = device
        .sub
        .begin(half(1))
        .fetch::<YT, m![Hidden % 8]>()
        .collect::<YT, m![Hidden % 8]>()
        .to_vrf();
    let y: DmTensor<bf16, Chip, OCl, YSl, m![Grp, R % 8, Hidden % 32]> = device
        .main
        .begin(half(0))
        .fetch::<YT, m![Hidden % 8]>()
        .collect::<YT, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 8, Hidden % 32 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &y1)
        .vector_widen_concat::<YT, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let wv: VrfTensor<f32, Chip, OCl, YSl, m![Grp, R % 8, 1 # 8]> = device
        .sub
        .begin(wd.view())
        .fetch::<m![Grp, R % 8], m![1 # 8]>()
        .collect::<m![Grp, R % 8], m![1 # 8]>()
        .to_vrf();
    let t: DmTensor<bf16, Chip, OCl, YSl, m![Grp, R % 8, Hidden % 32]> = device
        .main
        .begin(y.view())
        .fetch::<YT, m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<YT, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 8, Hidden % 32 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
        .vector_widen_concat::<YT, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // A slice holds 256 outputs of one row, so the store moves whole pieces.
    device
        .main
        .begin(t.view())
        .fetch::<m![Grp, R % 8, Hidden % 32 / 16], m![Hidden % 16]>()
        .switch::<TSl, m![Grp, Hidden % 32 / 16, Hidden % 256 / 32]>(SwitchConfig::InterTranspose {
            slice1: 8,
            slice0: 2,
            time0: 2,
        })
        .collect::<m![Grp, Hidden % 32 / 16, Hidden % 256 / 32], m![Hidden % 16]>()
        .commit_trim::<m![Hidden % 16]>()
        .commit()
}

/// Eight items of four experts, one a ring with up to 64 rows of its own: `experts_rings` with the
/// scales of all eight items gathered once before the first item, the whole offset tables at.2 and
/// at.3 as the gathers' indices, each item reading its own tile of the two DM tensors; and the rows
/// gathered straight into the item's own tensor, without `experts_rings`' copy of them.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_rings_h(
    device: &mut Device,
    bank: &HbmBuffer,
    tables: (&HbmBuffer, &HbmBuffer),
    at: (&RingGu, &RingOne, &RingOne, &RingOne),
    records: &Records,
    src: &BatchSrc,
    ws: &BatchW,
    out: &mut BatchTerms,
) {
    let load = |device: &mut Device, i: usize, piece: usize, l: &mut LoadsH| {
        // A gather takes its offsets from a whole tensor.
        match piece {
            0 => {
                let mut o: HbmTensor<i32, Chip, m![R / 16, Proj]> = HbmTensor::new();
                at.0.view()
                    .tile::<m![Items8], 1, m![Items8 = 1 # 8, R / 16, Proj]>(i)
                    .to_hbm_view(&mut device.tdma, o.view_mut());
                l.w = HbmTensorView::<f8e4m3, Chip, m![Parts, Narrow / 2, Blk, Narrow % 2, G128]>::new(bank, 0)
                    .gather::<m![Parts], m![Narrow / 2, Blk, Narrow % 2, G128]>()
                    .by_byte_offsets(&o)
                    .to_dm(&mut device.tdma);
            }
            1 => ws
                .view()
                .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp, R, 1 # 8]>(i)
                .to_dm_view(&mut device.tdma, l.wd.view_mut()),
            2 => {
                let mut o: HbmTensor<i32, Chip, m![R / 16]> = HbmTensor::new();
                at.1.view()
                    .tile::<m![Items8], 1, m![Items8 = 1 # 8, R / 16]>(i)
                    .to_hbm_view(&mut device.tdma, o.view_mut());
                l.dw = HbmTensorView::<f8e4m3, Chip, m![Parts, Hidden / 2, NBlk, Hidden % 2, G128]>::new(bank, 0)
                    .gather::<m![Parts], m![Hidden / 2, NBlk, Hidden % 2, G128]>()
                    .by_byte_offsets(&o)
                    .to_dm(&mut device.tdma);
            }
            // The scales are gathered once for all items above; there is no piece 3 to prefetch.
            3 => {}
            _ => {
                let mut s: Src = HbmTensor::new();
                src.view()
                    .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp, R]>(i)
                    .to_hbm_view(&mut device.tdma, s.view_mut());
                // The gather fills both clusters' copies in the item's own tensor; gate_up_h reads
                // a view of it, so there is no copy of its own as `experts_rings` has.
                l.rows = records
                    .gather::<m![Tok], m![Blk, Rec]>()
                    .by_byte_offsets(&s)
                    .to_dm(&mut device.tdma);
            }
        }
    };
    // The scales of all eight items, once: the whole offset tables as the gathers' indices, an
    // extra Items8 axis in the elements. The second word of each pair is padding, unread.
    // SAFETY: the same words, the second one unread, as `experts_rings` reshapes them.
    let sw_all: DmTensor<f32, Chip, Cl, GSl, m![Items8, Proj, 1 # 2]> = unsafe {
        HbmTensorView::<f32, Chip, m![Exps, Narrow / 256, Narrow % 256 / 64, Blk, Proj, Words2]>::new(tables.0, 0)
            .gather::<m![Exps], m![Narrow / 256, Narrow % 256 / 64, Blk, Proj, Words2]>()
            .by_byte_offsets(at.2)
            .to_dm::<Cl, GSl, m![Items8, Proj, Words2]>(&mut device.tdma)
            .reshape()
    };
    let dsd_all: DmTensor<f32, Chip, OCl, DSl, m![Items8, NBlk / 2, 1 # 2]> = unsafe {
        HbmTensorView::<
            f32,
            Chip,
            m![Exps, Hidden / 1024, Hidden % 1024 / 32, NBlk % 2, NBlk / 2, Words2],
        >::new(tables.1, 0)
        .gather::<m![Exps], m![Hidden / 1024, Hidden % 1024 / 32, NBlk % 2, NBlk / 2, Words2]>()
        .by_byte_offsets(at.3)
        .to_dm::<OCl, DSl, m![Items8, NBlk / 2, Words2]>(&mut device.tdma)
        .reshape()
    };
    let scale = |i: usize| {
        sw_all
            .view()
            .tile::<m![Items8], 1, m![1 # Items8, Proj, 1 # 2]>(i)
            .unpad::<m![Proj, 1 # 2]>()
    };
    let dscale = |i: usize| {
        dsd_all
            .view()
            .tile::<m![Items8], 1, m![1 # Items8, NBlk / 2, 1 # 2]>(i)
            .unpad::<m![NBlk / 2, 1 # 2]>()
    };
    let mut cur = LoadsH::new();
    load(device, 0, 0, &mut cur);
    load(device, 0, 1, &mut cur);
    load(device, 0, 2, &mut cur);
    load(device, 0, 4, &mut cur);
    #[unroll]
    for i in 0..7 {
        let mut next = LoadsH::new();
        let mut prefetch = |device: &mut Device, piece: usize| load(device, i + 1, piece, &mut next);
        let sums = gate_up_h(device, &cur, scale(i), &mut prefetch);
        prefetch(device, 1);
        let h = swiglu(device, &sums);
        let t = down_h(device, &cur, dscale(i), &h, &mut prefetch);
        prefetch(device, 4);
        t.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(i),
        );
        cur = next;
    }
    let sums = gate_up_h(device, &cur, scale(7), &mut |_, _| {});
    let h = swiglu(device, &sums);
    let t = down_h(device, &cur, dscale(7), &h, &mut |_, _| {});
    t.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(7),
    );
}

/// Whether the prefill takes [`experts_rings_h`] (`QWEN4_EXPERTS_HOIST=0`: `experts_rings`).
pub fn hoist() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_EXPERTS_HOIST").map_or(true, |v| v != "0"))
}

/// Bytes of a launch's offsets for `experts_rings`, as `qwen4_prefill::moe_tables` lays them out:
/// gate/up codes, down codes, their scales.
const RING_TABLE: usize = 640;
/// The eight experts of the bank, four launches of eight items naming them in mixed order.
const EXPS: usize = 8;
/// The records' tokens; [`Records`](super::qwen4_experts_wide::Records) holds 8192 of them.
const TOKENS: usize = 8192;
/// One launch's terms: 8 items x 4 rings x 64 rows x 2048 BF16.
const OUT_BYTES: usize = 8 * 4 * 64 * 2048 * 2;
/// The four launches' terms of one kernel.
const ALL_BYTES: usize = 4 * OUT_BYTES;

/// A buffer of 0xff bytes and its four [`BatchTerms`](super::qwen4_experts_wide::BatchTerms) parts,
/// as one HBM buffer; a kernel that writes nothing leaves the 0xff behind.
async fn outputs(device: &mut Device) -> std::io::Result<(HbmBuffer, Vec<HbmBuffer>)> {
    let other = |e: furiosa_opt_std::Error| std::io::Error::other(e.to_string());
    let host = HostBuffer::from_vec(vec![0xffu8; 4 * OUT_BYTES]);
    let all: HbmBuffer = host
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;
    let mut parts = Vec::new();
    for f in 0..4 {
        parts.push(all.alias(f * OUT_BYTES..(f + 1) * OUT_BYTES).map_err(other)?);
    }
    Ok((all, parts))
}

/// `experts_rings_h` against `experts_rings` on a small bank of 8 experts: the terms that differ
/// (bytes of the 33,554,432 the four launches hold, twice: a launch that differs from its repeat is
/// a race), the values of the new kernel's terms that are not finite, its largest value (not 0: the
/// kernels computed something), then microseconds a launch for `n` launches submitted together
/// (`old us` the eight-item `experts_rings`, `new us` the hoisted `experts_rings_h`).
///
/// The bank is 8 experts of random FP8 codes without the NaN ones, their records and the two scale
/// tables as `qwen4_prefill::moe_tables` lays the offsets out, and 32 ring items — four launches of
/// eight — naming those 8 experts in mixed order, item `j`'s ring `q` of launch `l` the expert
/// `(slot * 5 + slot / 4 * 3 + slot / 32) % 8`, `slot = l * 32 + j * 4 + q`.
pub async fn hoist_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{finish, pending, tensor, Pending};
    use super::qwen4_experts_wide::{self as wide, BatchTerms, BatchW};
    use super::qwen4_project::{EXPERT_STRIDE, PART_STRIDE};
    use std::{io, time::Instant};
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Random FP8 codes, the NaN ones replaced, as `rings_check` writes them.
    let codes = |bytes: &mut [u8], next: &mut dyn FnMut() -> u64| {
        for chunk in bytes.chunks_mut(8) {
            chunk.copy_from_slice(&next().to_le_bytes()[..chunk.len()]);
            for b in chunk {
                if *b & 0x7f == 0x7f {
                    *b ^= 0x40;
                }
            }
        }
    };
    async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let host = HostBuffer::from_vec(bytes);
        host.slice(..).map_err(other)?.to_hbm(&mut device.pdma).await.map_err(other)
    }
    fn words(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    // The bank: 8 experts of random codes in the pair order, and their records.
    let mut image = vec![0u8; EXPS * EXPERT_STRIDE];
    codes(&mut image, &mut next);
    let bank = upload(device, super::qwen4_bank::bank_image(image)).await?;
    let mut records = vec![0u8; TOKENS * wide::RECORDS];
    codes(&mut records, &mut next);
    for record in records.chunks_exact_mut(160) {
        let scale = 1e-3 * (1.0 + (next() % 1000) as f32 / 500.0);
        record[128..132].copy_from_slice(&scale.to_le_bytes());
    }
    let records_b = upload(device, records).await?;
    // The two scale tables, each expert's 2 KB after the last one's, as `scale_tables` writes them.
    let mut scales = || std::array::from_fn::<f32, 64, _>(|_| 1e-5 * (1.0 + (next() % 1000) as f32 / 250.0));
    let blocks: Vec<_> = (0..EXPS).map(|_| (scales(), scales(), scales())).collect();
    let (gu, dn) = wide::scale_tables(&blocks);
    let (gu_b, dn_b) = (upload(device, words(&gu)).await?, upload(device, words(&dn)).await?);
    let tables = (&gu_b, &dn_b);

    // The four launches' ring tables: slot `l * 32 + j`'s expert, the words as `moe_tables` puts
    // them — the gate and up codes, the down codes, their scales.
    // Each item of a launch names its experts in an order of its own, so an item reading another's scales shows.
    let expert = |slot: usize| (slot * 5 + slot / 4 * 3 + slot / 32) % EXPS;
    let mut ring_bytes = Vec::new();
    for l in 0..4 {
        let mut table = vec![0u8; RING_TABLE];
        let mut put = |word: usize, v: usize| {
            table[word * 4..word * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes())
        };
        for j in 0..32 {
            let e = expert(l * 32 + j);
            put(j * 2, e * EXPERT_STRIDE);
            put(j * 2 + 1, e * EXPERT_STRIDE + PART_STRIDE);
            put(64 + j, e * EXPERT_STRIDE + 2 * PART_STRIDE);
            put(96 + j, e * wide::GU_SCALES);
            put(128 + j, e * wide::DOWN_SCALES);
        }
        ring_bytes.extend_from_slice(&table);
    }
    let ring_b = upload(device, ring_bytes).await?;
    let mut ats = Vec::new();
    for l in 0..4 {
        let part = |from: usize, bytes: usize| {
            ring_b
                .alias(l * RING_TABLE + from..l * RING_TABLE + from + bytes)
                .map_err(other)
        };
        let gu: wide::RingGu = tensor(&part(0, 256)?)?;
        let down: wide::RingOne = tensor(&part(256, 128)?)?;
        let gu_scales: wide::RingOne = tensor(&part(384, 128)?)?;
        let down_scales: wide::RingOne = tensor(&part(512, 128)?)?;
        ats.push((gu, down, gu_scales, down_scales));
    }
    // The rows and the routing weights, shared by the four launches as `rings_check` shares them.
    let (mut src, mut ws) = (Vec::new(), Vec::new());
    for _ in 0..8 * 256 {
        src.extend(((next() as usize % TOKENS * wide::RECORDS) as i32).to_le_bytes());
        ws.extend(words(&[(1 + next() % 1000) as f32 / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
    }
    let records: wide::Records = tensor(&records_b)?;
    let src: wide::BatchSrc = tensor(&upload(device, src).await?)?;
    let ws: BatchW = tensor(&upload(device, ws).await?)?;

    let mut report = Vec::new();
    // Two repeats of the comparison, each on fresh prefilled outputs.
    for _ in 0..2 {
        let (_old_all, old_parts) = outputs(device).await?;
        let (_new_all, new_parts) = outputs(device).await?;
        let mut work: Vec<Pending> = Vec::new();
        for l in 0..4 {
            let (gu, down, gu_scales, down_scales) = &ats[l];
            let at = (gu, down, gu_scales, down_scales);
            let mut old_out: BatchTerms = tensor(&old_parts[l])?;
            work.push(pending(
                launch(wide::experts_rings, (&mut *device, &bank, tables, at, &records, &src, &ws, &mut old_out))
                    .submit(),
            ));
            let mut new_out: BatchTerms = tensor(&new_parts[l])?;
            work.push(pending(
                launch(experts_rings_h, (&mut *device, &bank, tables, at, &records, &src, &ws, &mut new_out))
                    .submit(),
            ));
        }
        let mut reads: Vec<&HbmBuffer> = Vec::new();
        for l in 0..4 {
            reads.push(&old_parts[l]);
            reads.push(&new_parts[l]);
        }
        let got = finish(device, work, &reads).await?;
        let (mut differ, mut non_finite, mut largest, mut largest_diff) = (0usize, 0usize, 0f64, 0f64);
        for l in 0..4 {
            for (a, b) in got[2 * l].iter().zip(&got[2 * l + 1]) {
                let (x, y) = (a.to_bits().to_le_bytes(), b.to_bits().to_le_bytes());
                differ += (x[0] != y[0]) as usize + (x[1] != y[1]) as usize;
                let (av, bv) = (f32::from(*a) as f64, f32::from(*b) as f64);
                largest_diff = largest_diff.max((av - bv).abs());
            }
            for v in &got[2 * l + 1] {
                let x = f32::from(*v) as f64;
                non_finite += (!x.is_finite()) as usize;
                largest = largest.max(x.abs());
            }
        }
        report.push((format!("hoist out differ of {}", ALL_BYTES), differ as f64));
        report.push(("hoist out non-finite".into(), non_finite as f64));
        report.push(("hoist out largest".into(), largest));
        report.push(("hoist out largest diff".into(), largest_diff));
        report.push(("hoist checksum new".into(), super::qwen4_bank::checksum(&got[7])));
        report.push(("hoist checksum old".into(), super::qwen4_bank::checksum(&got[6])));
    }

    // Timing: `n` launches submitted together, each into one output.
    {
        let mut old_out: BatchTerms = HbmTensor::alloc(device).map_err(other)?;
        let (gu, down, gu_scales, down_scales) = &ats[0];
        let at = (gu, down, gu_scales, down_scales);
        let t = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            work.push(pending(
                launch(wide::experts_rings, (&mut *device, &bank, tables, at, &records, &src, &ws, &mut old_out))
                    .submit(),
            ));
        }
        for w in work {
            w.await?;
        }
        report.push(("old us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }
    {
        let mut new_out: BatchTerms = HbmTensor::alloc(device).map_err(other)?;
        let (gu, down, gu_scales, down_scales) = &ats[0];
        let at = (gu, down, gu_scales, down_scales);
        let t = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            work.push(pending(
                launch(experts_rings_h, (&mut *device, &bank, tables, at, &records, &src, &ws, &mut new_out))
                    .submit(),
            ));
        }
        for w in work {
            w.await?;
        }
        report.push(("new us".into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
    }
    Ok(report)
}
