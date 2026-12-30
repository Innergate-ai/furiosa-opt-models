//! The four-chunk GDN back pipelined (innergate, 2026-12-26): the same arithmetic as
//! [`super::qwen4_prefill::gdn_back_rows_t_x4`], the statements in another order so that one
//! block's transfers run while the next block's passes run. On the chip the old one takes 161 us:
//! transfers 107, passes 68, both at once 27 — the chip runs one transfer queue and one pass queue
//! side by side, but the old order (G0-G3, T0-T3, then C, I, J) runs four land transfers of about
//! 15 us in a row with no pass running.
//!
//! Every value is computed by the same operations in the same order as the old kernel; only the
//! statement order changes. The stages of block `i` are `G(i)` (the gated norm: the
//! `qwen4_prefill`'s `gated_norm_rows_t` loads `o` and `z`, runs the passes, stores the rows), split into `GL(i)`
//! (the two loads, `o`'s runs and `z`) and `GP(i)` (the switch and the passes, and the store);
//! `T(i)` (`land_rows`), `C(i)` (`contract_landed_into`), `I(i)` (`load_inject`) and `J(i)`
//! (`inject_quarters`). The order written out is `G0 GL1 T0 GP1 GL2 C0 T1 GP2 I0 GL3 C1 T2 GP3
//! J0 I1 C2 T3 J1 I2 C3 J2 I3 J3` — the task's order `G0 GL1 T0 GP1 C0 GL2 T1 GP2 I0 C1 GL3 T2
//! GP3 J0 I1 C2 T3 J1 I2 C3 J2 I3 J3` with each `GL(i)` one statement earlier: in the count a
//! `C(i)`'s y store (waiting its contraction) sits ahead of the next block's `o`/`z` loads and
//! idles the transfer queue under the contraction; moved ahead of it, those loads run under it
//! (159,005 -> 153,065 cycles). Two other orders counted worse: all `o`/`z` and the norm weight
//! before the 32 MB out weight (178,091 — the core stores and lands then queue behind `w`), and
//! each `T(i)` ahead of the `C(i-1)` it could run under (164,082 — the lands' tails then wait the
//! contraction's end with the queue empty). The weight and the norm weight serve all four blocks,
//! so they load once before the first.
//!
//! `GL(i)` moves `z`'s load ahead of the switch pass it does not feed; no operation of any value
//! changes, and per value the operations keep their order.

use super::qwen4_gdn::OutputChunkT;
use super::qwen4_hc::Gates;
use super::qwen4_prefill::{
    contract_landed_into, inject_quarters, land_rows, load_inject, load_norm_weight, Chip, Chunk, Dim,
    FWeight, FrontKeptOutputs, H32, NE, NDm, NCl, NSl, Panel, Rows, StreamRows,
};
use super::qwen4_project::{Dense, Half, Hidden, Row};
use furiosa_opt_std::prelude::*;

/// `GL(i)`: the gated norm's loads — `o`'s runs and `z` — as [`super::qwen4_prefill`]'s
/// `gated_norm_rows_t` and `gated_norm_rows_core` issue them, the two together.
fn lap_gated_load(
    device: &mut Device,
    o: &OutputChunkT,
    z: &Rows<Half>,
) -> (
    DmTensor<bf16, Chip, NCl, m![H32 / 4, H32 % 4, Dim / 16], m![Dim / 8 % 2, Chunk % 64, Dim % 8]>,
    NDm,
) {
    let runs: DmTensor<bf16, Chip, NCl, m![H32 / 4, H32 % 4, Dim / 16], m![Dim / 8 % 2, Chunk % 64, Dim % 8]> = {
        // SAFETY: H32 is (Kh, Vg), and Dim is (Vc, Vr); the view retains memory order.
        let v: HbmTensorView<'_, bf16, Chip, m![H32, Dim / 8, Chunk, Dim % 8]> =
            unsafe { o.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    let zs: NDm = {
        // SAFETY: as above.
        let v: HbmTensorView<'_, bf16, Chip, m![Chunk, H32, Dim]> = unsafe { z.view().reshape() };
        v.to_dm(&mut device.tdma)
    };
    (runs, zs)
}

/// `GP(i)`: the gated norm's passes and store — the switch of `gated_norm_rows_t` and the body of
/// `gated_norm_rows_core` over the loaded runs and `z`, ending in the normed rows.
fn lap_gated_pass(
    device: &mut Device,
    w: &NDm,
    runs: DmTensor<bf16, Chip, NCl, m![H32 / 4, H32 % 4, Dim / 16], m![Dim / 8 % 2, Chunk % 64, Dim % 8]>,
    zs: NDm,
) -> Rows<Half> {
    type T = m![Chunk % 2, H32 % 4, Dim / 8];
    type P = m![Dim % 8];
    type Nw = m![Chunk % 2, H32 % 4, Dim / 4];
    type Hf = m![Dim % 4];
    const EPS: f32 = 1e-6;
    let x: DmTensor<bf16, Chip, NCl, NSl, m![H32 % 4, Dim / 8, Chunk % 2, Dim % 8]> = device
        .main
        .begin(runs.view())
        .fetch::<m![Dim / 8 % 2, Chunk % 64 / 2], m![Chunk % 2, Dim % 8]>()
        .switch::<NSl, m![Dim / 8 % 2, H32 % 4, Dim / 16]>(SwitchConfig::InterTranspose { slice1: 32, slice0: 1, time0: 1 })
        .collect::<m![Dim / 8 % 2, H32 % 4, Dim / 16], m![Chunk % 2, Dim % 8]>()
        .commit_trim::<m![Chunk % 2, Dim % 8]>()
        .commit();
    let variance: DmTensor<f32, Chip, NCl, NSl, m![Chunk % 2, H32 % 4, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Dim, m![Chunk % 2, H32 % 4], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(128.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, NCl, NSl, m![Chunk % 2, H32 % 4, 1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![Chunk % 2, H32 % 4], m![1 # 8]>()
        .collect::<m![Chunk % 2, H32 % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: NDm = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    drop(inverse);
    let scaled: NDm = {
        let wv: VrfTensor<f32, Chip, NCl, NSl, NE> = device
            .sub
            .begin(w.view())
            .fetch::<T, P>()
            .fetch_cast::<f32>()
            .collect::<T, P>()
            .to_vrf();
        device
            .main
            .begin(unit.view())
            .fetch::<T, P>()
            .fetch_cast::<f32>()
            .collect::<T, P>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Nw, Hf>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
            .vector_widen_concat::<T, P>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<P>()
            .commit()
    };
    let sv: VrfTensor<f32, Chip, NCl, NSl, NE> = device
        .sub
        .begin(scaled.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let gated: NDm = device
        .main
        .begin(zs.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let out: HbmTensor<bf16, Chip, m![Chunk, H32, Dim]> = gated.to_hbm(&mut device.tdma);
    // SAFETY: as above.
    unsafe { out.reshape::<Chip, m![Chunk, Half]>() }
}

/// [`super::qwen4_prefill::gdn_back_rows_t_x4`] with the statements reordered so that one block's
/// transfers run beside the next block's passes. Same arithmetic, same order per value.
#[device(chip = 1)]
pub fn gdn_back_rows_lap_x4(
    device: &mut Device,
    weight: &Row<Half>,
    o: (&OutputChunkT, &OutputChunkT, &OutputChunkT, &OutputChunkT),
    z: (&Rows<Half>, &Rows<Half>, &Rows<Half>, &Rows<Half>),
    out: &Dense<Half, Hidden>,
    gates: (&Rows<Gates>, &Rows<Gates>, &Rows<Gates>, &Rows<Gates>),
    h: (&mut StreamRows, &mut StreamRows, &mut StreamRows, &mut StreamRows),
) {
    let w: FWeight<Half, Hidden> = out.to_dm(&mut device.tdma);
    let nw = load_norm_weight(device, weight);
    // G0 GL1 T0 GP1 GL2 C0 T1 GP2 I0 GL3 C1 T2 GP3 J0 I1 C2 T3 J1 I2 C3 J2 I3 J3, written out:
    // the order above with each GL(i) one statement earlier, so no independent o/z load queues
    // behind the y store of the contraction it could run under.
    let (runs0, zs0) = lap_gated_load(device, o.0, z.0);
    let (runs1, zs1) = lap_gated_load(device, o.1, z.1);
    let core0 = lap_gated_pass(device, &nw, runs0, zs0);
    let l0 = land_rows::<Half, Hidden>(device, &core0);
    let core1 = lap_gated_pass(device, &nw, runs1, zs1);
    let (runs2, zs2) = lap_gated_load(device, o.2, z.2);
    let mut y0: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &w, &l0, &mut y0);
    let l1 = land_rows::<Half, Hidden>(device, &core1);
    let core2 = lap_gated_pass(device, &nw, runs2, zs2);
    let in0 = load_inject(device, h.0, &y0, gates.0);
    let (runs3, zs3) = lap_gated_load(device, o.3, z.3);
    let mut y1: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &w, &l1, &mut y1);
    let l2 = land_rows::<Half, Hidden>(device, &core2);
    let core3 = lap_gated_pass(device, &nw, runs3, zs3);
    inject_quarters(device, h.0, &in0.0, &in0.1, &in0.2);
    let in1 = load_inject(device, h.1, &y1, gates.1);
    let mut y2: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &w, &l2, &mut y2);
    let l3 = land_rows::<Half, Hidden>(device, &core3);
    inject_quarters(device, h.1, &in1.0, &in1.1, &in1.2);
    let in2 = load_inject(device, h.2, &y2, gates.2);
    let mut y3: Panel<Hidden, FrontKeptOutputs<Half, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &w, &l3, &mut y3);
    inject_quarters(device, h.2, &in2.0, &in2.1, &in2.2);
    let in3 = load_inject(device, h.3, &y3, gates.3);
    inject_quarters(device, h.3, &in3.0, &in3.1, &in3.2);
}