//! `experts_rings_h` with the intermediate `h` quantized to FP8 before the down projection's broadcast (innergate,
//! 2026-12-26). `down_h` broadcasts `h` as BF16 and computes its scales and codes in 32 slices each; here every slice
//! quantizes the 8 features it holds. The same operations on the same values (a maximum may be grouped in any way),
//! so the bits. On the chip the old passes took 11.1 of an item's 34.5 us.

use super::qwen4_bank::{Blk, FLOOR, G128, MAGNITUDE, NBlk, RECIPROCAL};
use super::qwen4_experts_hoist::{gate_up_h, ItemDown, ItemGu, LoadsH, Of8};
use super::qwen4_experts_wide::{swiglu, BatchTerms, BatchW, Exps, Grp, Items8, Parts, Records, RingOne, Rec, Src, Tok, Words2, R};
use super::qwen4_project::{Hidden, Narrow};
use super::qwen4_bank::Proj;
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

type R32 = m![Grp, R % 4, R / 4 % 2];
/// Packets of 8 features of a slice's two rows of a block.
type BT = m![R / 4 % 2, Narrow % 128 / 8];
/// Whole blocks of 128 features: two rows of one block a slice.
type Blocks = m![R / 16, Narrow % 256 / 128, Grp, R % 4, R % 16 / 8];

/// `down_h` with `h` quantized before the broadcast: once, not in 32 slices.
fn down_e(
    device: &mut Device,
    LoadsH { dw, wd, .. }: &LoadsH,
    dsd: DmTensorView<f32, Chip, OCl, DSl, m![NBlk / 2, 1 # 2]>,
    h: &DmTensor<bf16, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Narrow % 8]>,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> DmTensor<bf16, Chip, OCl, TSl, m![Grp, Hidden % 256]> {
    // Whole blocks to a slice, so the maximum needs no other slice.
    let blocks: DmTensor<bf16, Chip, Cl, Blocks, m![R / 4 % 2, Narrow % 128]> = device
        .main
        .begin(h.view())
        .fetch::<R32, m![Narrow % 8]>()
        .switch::<Blocks, BT>(SwitchConfig::InterTranspose { slice1: 16, slice0: 2, time0: 2 })
        .collect::<BT, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    prefetch(device, 8);
    let scale: DmTensor<f32, Chip, Cl, Blocks, m![R / 4 % 2, 1 # 8]> = device
        .main
        .begin(blocks.view())
        .fetch::<BT, m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<BT, m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![R / 4 % 2, Narrow % 128 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<Narrow, m![R / 4 % 2], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let scale_v: VrfTensor<f32, Chip, Cl, Blocks, m![R / 4 % 2, 1 # 8]> = device
        .sub
        .begin(scale.view())
        .fetch::<m![R / 4 % 2], m![1 # 8]>()
        .collect::<m![R / 4 % 2], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, Cl, Blocks, m![R / 4 % 2, Narrow % 128]> = device
        .main
        .begin(blocks.view())
        .fetch::<BT, m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<BT, m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 4 % 2, Narrow % 128 / 4], m![Narrow % 4]>()
        .vector_fp_div(&scale_v)
        .vector_widen_concat::<BT, m![Narrow % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Narrow % 8 # 32]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    prefetch(device, 10);
    let codes: DmTensor<f8e4m3, Chip, OCl, Blocks, m![Narrow / 256, R / 4 % 2, Narrow % 128]> =
        codes.to_dm(&mut device.tdma);
    let scale: DmTensor<f32, Chip, OCl, Blocks, m![Narrow / 256, R / 4 % 2, 1 # 8]> =
        scale.to_dm(&mut device.tdma);
    type Down = m![R / 16, Hidden % 1024 / 32, Narrow % 256 / 128];
    type CT = m![Narrow / 256, R / 4 % 2, Narrow % 128 / 32, Grp, R % 4, R % 16 / 8];
    let hcodes: DmTensor<
        f8e4m3,
        Chip,
        OCl,
        Down,
        m![Narrow / 256, R / 4 % 2, Narrow % 128 / 32, Grp, R % 4, R % 16 / 8, Narrow % 32],
    > = device
        .main
        .begin(codes.view())
        .fetch::<m![Narrow / 256, R / 4 % 2, Narrow % 128 / 32], m![Narrow % 32]>()
        .switch::<Down, CT>(SwitchConfig::TransposedBroadcast1 { slice1: 2, slice0: 32 })
        .collect::<CT, m![Narrow % 32]>()
        .commit_trim::<m![Narrow % 32]>()
        .commit();
    prefetch(device, 11);
    type ST = m![Narrow / 256, R / 4 % 2, Grp, R % 4, R % 16 / 8];
    let hscale: DmTensor<f32, Chip, OCl, Down, m![Narrow / 256, R / 4 % 2, Grp, R % 4, R % 16 / 8, 1 # 8]> = device
        .main
        .begin(scale.view())
        .fetch::<m![Narrow / 256, R / 4 % 2], m![1 # 8]>()
        .switch::<Down, ST>(SwitchConfig::TransposedBroadcast1 { slice1: 2, slice0: 32 })
        .collect::<ST, m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    prefetch(device, 12);
    // SAFETY: 512 features are 4 blocks of 128, in order.
    let hcodes: DmTensor<
        f8e4m3,
        Chip,
        OCl,
        DSl,
        m![NBlk / 2, R / 4 % 2, G128 / 32, Grp, R % 4, R % 16 / 8, G128 % 32],
    > = unsafe { hcodes.reshape() };
    // SAFETY: as above.
    let hscale: DmTensor<f32, Chip, OCl, DSl, m![NBlk / 2, R / 4 % 2, Grp, R % 4, R % 16 / 8, 1 # 8]> =
        unsafe { hscale.reshape() };
    let hsv: VrfTensor<f32, Chip, OCl, DSl, m![NBlk / 2, Grp, R % 16, 1 # 8]> = device
        .sub
        .begin(hscale.view())
        .fetch::<m![NBlk / 2, Grp, R % 16], m![1 # 8]>()
        .collect::<m![NBlk / 2, Grp, R % 16], m![1 # 8]>()
        .to_vrf();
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
    prefetch(device, 13);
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
    prefetch(device, 14);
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
    prefetch(device, 15);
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

/// [`experts_rings_h`](super::qwen4_experts_hoist::experts_rings_h) with [`down_e`], and which of the next item's loads
/// (0 gate/up codes, 1 routing weights, 2 down codes, 4 rows) is issued at which of the current item's hooks.
macro_rules! rings {
    ($name:ident, $($hook:literal => $piece:literal),+) => {
        #[device(chip = 1)]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            tables: (&HbmBuffer, &HbmBuffer),
            items: (Of8<'_, ItemGu>, Of8<'_, ItemDown>, Of8<'_, Src>),
            at: (&RingOne, &RingOne),
            records: &Records,
            ws: &BatchW,
            out: &mut BatchTerms,
        ) {
            let (g, d, r) = items;
            let gu_at = [g.0, g.1, g.2, g.3, g.4, g.5, g.6, g.7];
            let down_at = [d.0, d.1, d.2, d.3, d.4, d.5, d.6, d.7];
            let src = [r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7];
            let load = |device: &mut Device, i: usize, piece: usize, l: &mut LoadsH| {
                // A gather takes its offsets from a whole tensor.
                match piece {
                    0 => {
                        l.w = HbmTensorView::<f8e4m3, Chip, m![Parts, Narrow / 2, Blk, Narrow % 2, G128]>::new(bank, 0)
                            .gather::<m![Parts], m![Narrow / 2, Blk, Narrow % 2, G128]>()
                            .by_byte_offsets(gu_at[i])
                            .to_dm(&mut device.tdma);
                    }
                    1 => ws
                        .view()
                        .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp, R, 1 # 8]>(i)
                        .to_dm_view(&mut device.tdma, l.wd.view_mut()),
                    2 => {
                        l.dw = HbmTensorView::<f8e4m3, Chip, m![Parts, Hidden / 2, NBlk, Hidden % 2, G128]>::new(bank, 0)
                            .gather::<m![Parts], m![Hidden / 2, NBlk, Hidden % 2, G128]>()
                            .by_byte_offsets(down_at[i])
                            .to_dm(&mut device.tdma);
                    }
                    // The scales are gathered once for all items above; there is no piece 3 to prefetch.
                    3 => {}
                    4 => {
                        // A gather fills one cluster; the copy gives the other its rows.
                        let one: DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp, R % 4, Rec]> = records
                            .gather::<m![Tok], m![Blk, Rec]>()
                            .by_byte_offsets(src[i])
                            .to_dm(&mut device.tdma);
                        one.view().to_dm_view(&mut device.tdma, l.rows.view_mut());
                    }
                    _ => {}
                }
            };
            // The scales of all eight items, once: the whole offset tables as the gathers' indices, an
            // extra Items8 axis in the elements. The second word of each pair is padding, unread.
            // SAFETY: the same words, the second one unread, as `experts_rings` reshapes them.
            let sw_all: DmTensor<f32, Chip, Cl, GSl, m![Items8, Proj, 1 # 2]> = unsafe {
                HbmTensorView::<f32, Chip, m![Exps, Narrow / 256, Narrow % 256 / 64, Blk, Proj, Words2]>::new(tables.0, 0)
                    .gather::<m![Exps], m![Narrow / 256, Narrow % 256 / 64, Blk, Proj, Words2]>()
                    .by_byte_offsets(at.0)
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
                .by_byte_offsets(at.1)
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
                let mut prefetch = |device: &mut Device, hook: usize| {
                    let piece = match hook {
                        $($hook => $piece,)+
                        _ => return,
                    };
                    load(device, i + 1, piece, &mut next)
                };
                let sums = gate_up_h(device, &cur, scale(i), &mut prefetch);
                prefetch(device, 1);
                let h = swiglu(device, &sums);
                let t = down_e(device, &cur, dscale(i), &h, &mut prefetch);
                prefetch(device, 4);
                t.view().to_hbm_view(
                    &mut device.tdma,
                    out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(i),
                );
                cur = next;
            }
            let sums = gate_up_h(device, &cur, scale(7), &mut |_, _| {});
            let h = swiglu(device, &sums);
            let t = down_e(device, &cur, dscale(7), &h, &mut |_, _| {});
            t.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(7),
            );
        }
    };
}
rings!(experts_rings_e, 5 => 4, 1 => 1, 12 => 0, 13 => 2);
rings!(experts_rings_e2, 5 => 4, 1 => 1, 11 => 0, 13 => 2);
rings!(experts_rings_e3, 5 => 4, 1 => 1, 12 => 2, 13 => 0);
rings!(experts_rings_e4, 5 => 0, 1 => 1, 12 => 2, 13 => 4);
