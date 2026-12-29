//! The 16-row decode fronts pipelined (innergate): the same arithmetic as
//! [`super::qwen4_front16`]'s split-cluster fronts, the statements in another order so that weight
//! loads run while passes run. Chip traces of the split kernels showed transfers 69 us of 99 us
//! (`moe_front_rows16_split`) and 67 of 97 (`gdn_front_rows16_x_split`), with both queues busy
//! together only 4 us: the chip runs one transfer queue and one pass queue side by side, but a
//! weight loads only when its contraction is due, so each pass waits for it. The weights depend on
//! nothing computed in the kernel, so each loads as its own statement, earlier than its
//! contraction.
//!
//! The first order written for the moe front: input load; offsets load; the mixer's slab load;
//! the norm's passes; normed to HBM and landed; the `up` slab load right after the statements that
//! land `normed` and before the mixer's register load and contraction; low rows stored and
//! landed; `up`'s contraction; the router pair's slab before [`super::qwen4_front16`]'s
//! `mix_tail_rows` first pass; the shared gate/up slab before the router's contraction; the
//! shared `down` slab before the gate/up's contraction. For the recurrence front, `wz` takes the
//! router pair's place before `mix_tail_rows`' first pass and `wab` loads under `wz`'s
//! contraction. A load written too early delays the small transfers behind it in the same queue
//! (the normed rows, the low rows, the product); the order tried against this one is recorded in
//! the report.
//!
//! Every value is computed by the same operations in the same order as the split fronts: the
//! norm's passes, the mix's activations and the mean are the split fronts' chains, opened up only
//! where a weight's load moves out of them; the helpers that hold no load to move
//! `activate_split` (`half_vrf`, `half_op`, `contract_landed_split`, `contract_landed_split_dm`,
//! `kept_split_rows` and the activation chain are the split fronts' own; the activation macro is
//! re-declared under a new name, as [`super::qwen4_front_lap`] does).

use super::qwen4_front16::{
    contract_landed_into, contract_landed_split, contract_landed_split_dm, kept_split_rows,
    land_hidden, land_hidden_split, land_panel_split, land_rows_split, lines_of, pair_slab_split,
    panel_first, panel_second, store_panel_rows, half_op, half_vrf, Chunk, FClSplit, FSSplit, FInRows,
    FInRowsSplit, FInSplit, FJoint, FResultSplit, FSR, FWeight, FWeightSplit, FrontKeptOutputs,
    FrontPair, GateRows16, KeyValue, Line, LCl, LSl, Panel, Routes, Rows, SplitKeptOutputs,
    StreamRows,
};
use super::qwen4_hc::{Gates, Rank, Streams};
use super::qwen4_prefill::G16;
use super::qwen4_project::{Dense, Experts, Half, Hidden, IndexPadded, Narrow, Wide};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::activation::{Sigmoid, Silu};
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_std::prelude::*;

type Chip = m![1];

/// An activation of [`super::qwen4_front16::activate_split`]'s chain, under a new name (the
/// macro_rules macro cannot be imported across modules): the same operations in the same order.
macro_rules! activate_split_lap {
    ($device:expr, $kept:expr, $i:ty, $o:ty, |$x:ident| $f:expr) => {{
        let kept: &FResultSplit<$i, $o> = &$kept;
        let $x = $device
            .main
            .begin(kept.view())
            .fetch::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 4],
                m![{ Symbol<$o> } % 4],
            >();
        let out: FResultSplit<$i, $o> = $f
            .vector_widen_concat::<
                m![Chunk % 8, { Symbol<$o> } % ({ FSR<$i, $o> }) / 8],
                m![{ Symbol<$o> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Symbol<$o> } % 8 # 16]>()
            .commit_trim::<m![{ Symbol<$o> } % 8]>()
            .commit();
        out
    }};
}

/// `QWEN4_FRONT16_LAP=0`: the split fronts without the overlap. Read once, as
/// [`super::qwen4_front16::front16_split`] is.
pub(crate) fn front16_lap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_FRONT16_LAP").map_or(true, |v| v != "0"))
}

/// The passes of [`super::qwen4_front16::hc_norm_rows_dm`] over the loaded rows `x` and the
/// offsets `off` (loaded by the caller, before the mixer's slab): `n = u + bf16(u w)`,
/// `u = bf16(x / rms(x))` per stream, the same operations in the same order.
pub(super) fn lap_norm_passes(device: &mut Device, x: &Line, off: &Line) -> Line {
    const EPS: f32 = 1e-6;
    let variance: DmTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, m![1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: Line = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut scaled: Line = DmTensor::new();
    let mut sum: Line = DmTensor::new();
    for h in 0..2 {
        let o = half_vrf(device, off, h);
        half_op(
            device,
            &unit,
            &o,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut scaled,
            h,
        );
    }
    for h in 0..2 {
        let sv = half_vrf(device, &scaled, h);
        half_op(device, &unit, &sv, FpBinaryOp::AddF, &mut sum, h);
    }
    sum
}

/// The passes of [`super::qwen4_front16::mix_tail_rows`] over the weight and normed lines the
/// caller loaded (the router pair's slab loads between the two and this call): the same
/// operations in the same order, ending in the mixed rows in HBM.
pub(super) fn lap_mix_tail(device: &mut Device, w: &Line, n: &Line) -> Rows<Hidden> {
    let s: Line = device
        .main
        .begin(w.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut product: Line = DmTensor::new();
    for h in 0..2 {
        let nv = half_vrf(device, n, h);
        half_op(
            device,
            &s,
            &nv,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut product,
            h,
        );
    }
    // The mean with a row a slice (its 4 streams, 16 KB): the quarters sum in the slice in stream
    // order, as `qwen4_hc::stream_mean`.
    type RCl = m![Chunk / 8];
    type RSl = m![Chunk % 8 # 256];
    let product: StreamRows = product.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines are 16 rows of 4 streams in order.
    let product: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { product.view().reshape() };
    let product: DmTensor<bf16, Chip, RCl, RSl, m![Streams, Hidden]> =
        product.to_dm(&mut device.tdma);
    let mean: DmTensor<bf16, Chip, RCl, RSl, m![Hidden]> = device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25_f32)
        .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    mean.to_hbm(&mut device.tdma)
}

/// `up` in whole rows of `Rank`, 512-byte runs: a slice holds 16 outputs of all 256 inputs. The direct load into
/// `FWeightSplit<Rank, Wide>` moves 64-byte pieces and took 13.6 us, twice the mixer's load of as many bytes.
/// As [`super::qwen4_prefill::load_up_turned`], with an output half a cluster.
pub(super) type UpRows = DmTensor<
    bf16,
    Chip,
    FClSplit<Wide>,
    m![Wide % (Wide / 2) / 128, Wide % 128 / 16],
    m![Wide % 16, Rank],
>;

pub(super) fn load_up_rows(device: &mut Device, up: &Dense<Rank, Wide>) -> UpRows {
    up.to_dm(&mut device.tdma)
}

/// The contraction's layout of [`load_up_rows`]: one InterTranspose pass, no arithmetic and no cast.
pub(super) fn turn_up_rows(device: &mut Device, rows: &UpRows) -> FWeightSplit<Rank, Wide> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Wide % 16, Rank / 32, Rank % 32 / 16], m![Rank % 16]>()
        .switch::<FSSplit<Rank, Wide>, m![Wide % 16, Rank % 32 / 16, Wide % 128 / 16]>(
            SwitchConfig::InterTranspose { slice1: 8, slice0: 1, time0: 2 },
        )
        .collect::<m![Wide % 16, Rank % 32 / 16, Wide % 128 / 16], m![Rank % 16]>()
        .commit_trim::<m![Rank % 16]>()
        .commit()
}

/// The mixer over 16 rows, split-cluster layout, with each weight load its own statement before
/// the contraction that reads it: the same arithmetic and the same order per value as
/// [`super::qwen4_front16::moe_front_rows16_split`].
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_front_rows16_lap(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    input: &StreamRows,
    (x, gates, logits, shared, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<Hidden>,
        &mut Rows<G16>,
    ),
) {
    moe_front_rows16_lap_body(
        device,
        offsets,
        mixer,
        router,
        gate16,
        (shared_gate, shared_up, shared_down),
        input,
        (x, gates, logits, shared, sgl),
    )
}

/// The body of [`moe_front_rows16_lap`], verbatim, so [`super::qwen4_moe_layer16`] runs it inside
/// one joined launch: the same statements in the same order.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_front_rows16_lap_body(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    input: &StreamRows,
    (x, gates, logits, shared, sgl): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Experts>,
        &mut Rows<Hidden>,
        &mut Rows<G16>,
    ),
) {
    let (down, up, inject) = mixer;
    // The input load and the offsets load, before the norm's passes.
    let xin: Line = input.to_dm(&mut device.tdma);
    let off = lines_of(device, offsets);
    // The mixer's slab, before the norm's passes.
    let mixer_slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let sum = lap_norm_passes(device, &xin, &off);
    let sum_rows: StreamRows = sum.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    let normed: Rows<Wide> = unsafe { sum_rows.reshape::<Chip, m![Chunk, Wide]>() };
    // The normed rows land for the mixer's contraction.
    let mixer_landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> =
        land_rows_split(device, &normed);
    // The `up` slab, before the mixer's register load and contraction.
    let up_rows = load_up_rows(device, up);
    let kept = contract_landed_split_dm(device, &mixer_slab, &mixer_landed);
    let low = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    let g = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| {
        x.vector_fp_unary(FpUnaryOp::Sigmoid)
    });
    // The Silu'd low rows go to HBM in the panel layout `up`'s landing reads in whole blocks. The
    // store must name the joint axis the kept result carries, so it goes through a view of the
    // same bytes under that name; the landing reads the panel as `Rank` always has.
    let mut low_panel: Panel<Rank, SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>> =
        HbmTensor::new();
    // SAFETY: the panel is 32 blocks of 16 rows of 8 values in order; the joint-named view covers
    // the same 4,096 values in the same order.
    let low_store: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![
            { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2) /
                ({ FSR<Wide, FrontPair<Rank, Gates>> }),
            Chunk,
            { FJoint<Rank, Gates> } % ({ FSR<Wide, FrontPair<Rank, Gates>> })
        ],
    > = unsafe { low_panel.view_mut().reshape() };
    low
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, low_store);
    let landed_up: FInSplit<
        Rank,
        Wide,
        SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>,
    > = land_panel_split(device, &low_panel);
    // `up`'s contraction, over the rows loaded above.
    let up_slab = turn_up_rows(device, &up_rows);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_split(device, &up_slab, &landed_up, &mut weights);
    // The mix's weight and normed lines, then the router pair's slab before the mix's first pass.
    let w = lines_of(device, &weights);
    let n = lines_of(device, &normed);
    let routes_slab: FWeightSplit<Hidden, Routes> = pair_slab_split(device, (router, gate16));
    let mixed = lap_mix_tail(device, &w, &n);
    // The gates store reads whole rows of the second output half, where the Sigmoid'd inject
    // results lie; only that cluster's tile is stored.
    let g_rows = kept_split_rows(device, g);
    // SAFETY: `Rows<Gates>` is 16 rows of 256 values in order: the same bytes as the joint axis'
    // second half.
    let gates_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2)],
    > = unsafe { gates.view_mut().reshape() };
    g_rows
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, gates_half);
    // The mixed rows land once; the router pair and the shared expert both read them.
    let landed = land_hidden_split::<Routes>(device, &mixed);
    // The shared gate/up slab, before the router's contraction.
    let gup_slab: FWeightSplit<Hidden, KeyValue> =
        pair_slab_split(device, (shared_gate, shared_up));
    // The router's kept result stays on the chip: one DM copy lays it out as whole rows of each
    // output half, and the two stores each read one cluster's tile.
    let kept_r = contract_landed_split_dm(device, &routes_slab, &landed);
    let r_rows = kept_split_rows(device, kept_r);
    // SAFETY: `Rows<Experts>` is 16 rows of 256 values in order: the same bytes as the joint
    // axis' first half.
    let logits_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Experts, G16> } % ({ FJoint<Experts, G16> } / 2)],
    > = unsafe { logits.view_mut().reshape() };
    r_rows
        .view()
        .cluster_tile::<
            FClSplit<Routes>,
            1,
            m![{ FClSplit<Routes> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, logits_half);
    // SAFETY: as above, for the second half.
    let sgl_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Experts, G16> } % ({ FJoint<Experts, G16> } / 2)],
    > = unsafe { sgl.view_mut().reshape() };
    r_rows
        .view()
        .cluster_tile::<
            FClSplit<Routes>,
            1,
            m![{ FClSplit<Routes> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, sgl_half);
    // SAFETY: the router and the shared expert tile their inputs alike, so the landed rows have one
    // physical layout; the shared gate and up read the same landed rows as the router.
    let landed: FInRowsSplit<Hidden, KeyValue> = unsafe { landed.reshape() };
    // The shared `down` slab, before the gate/up's contraction.
    let down_slab: FWeightSplit<Narrow, Hidden> = shared_down.to_dm(&mut device.tdma);
    let mut gate_up: Panel<KeyValue, SplitKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_split(device, &gup_slab, &landed, &mut gate_up);
    let a = panel_first(&gate_up);
    let b = panel_second(&gate_up);
    let a = Silu.forward(device, &a);
    let hh = Multiply.forward(device, (&a, &b));
    // The shared expert's landing and contraction over the slab loaded above.
    let hh_landed = land_panel_split(device, &hh);
    let mut y: Panel<Hidden, SplitKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_split(device, &down_slab, &hh_landed, &mut y);
    store_panel_rows(device, &y, shared.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// The first part of [`moe_front_rows16_lap`]: the streams mixed into the experts' input `x`, and the gates of their
/// output, for a step whose router, experts and shared expert run in another launch ([`super::qwen4_share`]).
#[device(chip = 1)]
pub fn moe_mix_rows16(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    input: &StreamRows,
    (x, gates): (&mut Rows<Hidden>, &mut Rows<Gates>),
) {
    let (down, up, inject) = mixer;
    // The input load and the offsets load, before the norm's passes.
    let xin: Line = input.to_dm(&mut device.tdma);
    let off = lines_of(device, offsets);
    // The mixer's slab, before the norm's passes.
    let mixer_slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let sum = lap_norm_passes(device, &xin, &off);
    let sum_rows: StreamRows = sum.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    let normed: Rows<Wide> = unsafe { sum_rows.reshape::<Chip, m![Chunk, Wide]>() };
    // The normed rows land for the mixer's contraction.
    let mixer_landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> =
        land_rows_split(device, &normed);
    // The `up` slab, before the mixer's register load and contraction.
    let up_rows = load_up_rows(device, up);
    let kept = contract_landed_split_dm(device, &mixer_slab, &mixer_landed);
    let low = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    let g = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| {
        x.vector_fp_unary(FpUnaryOp::Sigmoid)
    });
    // The Silu'd low rows go to HBM in the panel layout `up`'s landing reads in whole blocks. The
    // store must name the joint axis the kept result carries, so it goes through a view of the
    // same bytes under that name; the landing reads the panel as `Rank` always has.
    let mut low_panel: Panel<Rank, SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>> =
        HbmTensor::new();
    // SAFETY: the panel is 32 blocks of 16 rows of 8 values in order; the joint-named view covers
    // the same 4,096 values in the same order.
    let low_store: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![
            { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2) /
                ({ FSR<Wide, FrontPair<Rank, Gates>> }),
            Chunk,
            { FJoint<Rank, Gates> } % ({ FSR<Wide, FrontPair<Rank, Gates>> })
        ],
    > = unsafe { low_panel.view_mut().reshape() };
    low
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, low_store);
    let landed_up: FInSplit<
        Rank,
        Wide,
        SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>,
    > = land_panel_split(device, &low_panel);
    // `up`'s contraction, over the rows loaded above.
    let up_slab = turn_up_rows(device, &up_rows);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_split(device, &up_slab, &landed_up, &mut weights);
    // The mix's weight and normed lines, as [`moe_front_rows16_lap_body`].
    let w = lines_of(device, &weights);
    let n = lines_of(device, &normed);
    let mixed = lap_mix_tail(device, &w, &n);
    // The gates store reads whole rows of the second output half, where the Sigmoid'd inject
    // results lie; only that cluster's tile is stored.
    let g_rows = kept_split_rows(device, g);
    // SAFETY: `Rows<Gates>` is 16 rows of 256 values in order: the same bytes as the joint axis'
    // second half.
    let gates_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2)],
    > = unsafe { gates.view_mut().reshape() };
    g_rows
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, gates_half);
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`super::qwen4_front16::gdn_front_rows16_x_split`] with each weight load its own statement
/// before the contraction that reads it: the same arithmetic and the same order per value.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdn_front_rows16_lap(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wz, wab): (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    input: &StreamRows,
    (x, gates): (&mut Rows<Hidden>, &mut Rows<Gates>),
    (z, ab): (&mut Rows<Half>, &mut Rows<Experts>),
) {
    gdn_front_rows16_lap_body(device, offsets, mixer, (wz, wab), input, (x, gates), (z, ab))
}

/// The body of [`gdn_front_rows16_lap`], verbatim, so [`super::qwen4_gdn_layer16`] runs it inside
/// one joined launch: the same statements in the same order.
pub(super) fn gdn_front_rows16_lap_body(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wz, wab): (&Dense<Hidden, Half>, &Dense<Hidden, Experts>),
    input: &StreamRows,
    (x, gates): (&mut Rows<Hidden>, &mut Rows<Gates>),
    (z, ab): (&mut Rows<Half>, &mut Rows<Experts>),
) {
    let (down, up, inject) = mixer;
    let xin: Line = input.to_dm(&mut device.tdma);
    let off = lines_of(device, offsets);
    let mixer_slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let sum = lap_norm_passes(device, &xin, &off);
    let sum_rows: StreamRows = sum.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    let normed: Rows<Wide> = unsafe { sum_rows.reshape::<Chip, m![Chunk, Wide]>() };
    let mixer_landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> =
        land_rows_split(device, &normed);
    let up_rows = load_up_rows(device, up);
    let kept = contract_landed_split_dm(device, &mixer_slab, &mixer_landed);
    let low = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    let g = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| {
        x.vector_fp_unary(FpUnaryOp::Sigmoid)
    });
    let mut low_panel: Panel<Rank, SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>> =
        HbmTensor::new();
    // SAFETY: the panel is 32 blocks of 16 rows of 8 values in order; the joint-named view covers
    // the same 4,096 values in the same order.
    let low_store: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![
            { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2) /
                ({ FSR<Wide, FrontPair<Rank, Gates>> }),
            Chunk,
            { FJoint<Rank, Gates> } % ({ FSR<Wide, FrontPair<Rank, Gates>> })
        ],
    > = unsafe { low_panel.view_mut().reshape() };
    low
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, low_store);
    let landed_up: FInSplit<
        Rank,
        Wide,
        SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>,
    > = land_panel_split(device, &low_panel);
    let up_slab = turn_up_rows(device, &up_rows);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_split(device, &up_slab, &landed_up, &mut weights);
    let w = lines_of(device, &weights);
    let n = lines_of(device, &normed);
    // `wz`'s slab before the mix's first pass.
    let wz_slab: FWeightSplit<Hidden, Half> = wz.to_dm(&mut device.tdma);
    let mixed = lap_mix_tail(device, &w, &n);
    let g_rows = kept_split_rows(device, g);
    // SAFETY: `Rows<Gates>` is 16 rows of 256 values in order: the same bytes as the joint axis'
    // second half.
    let gates_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2)],
    > = unsafe { gates.view_mut().reshape() };
    g_rows
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, gates_half);
    // `wz` reads the split-cluster landed rows; `wab` keeps the old row split and lands the rows a
    // second time in its own layout.
    let landed_wz = land_hidden_split(device, &mixed);
    // `wab`'s slab, under `wz`'s contraction.
    let wab_slab: FWeight<Hidden, Experts> = wab.to_dm(&mut device.tdma);
    let kept_z = contract_landed_split_dm(device, &wz_slab, &landed_wz);
    // The kept result as whole rows of each output half: the store reads both clusters.
    let z_rows = kept_split_rows(device, kept_z);
    z_rows.view().to_hbm_view(&mut device.tdma, z.view_mut());
    let landed_ab: FInRows<Hidden, Experts> = land_hidden(device, &mixed);
    let mut o: Panel<Experts, FrontKeptOutputs<Hidden, Experts>> = HbmTensor::new();
    contract_landed_into(device, &wab_slab, &landed_ab, &mut o);
    store_panel_rows(device, &o, ab.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}

/// [`super::qwen4_front16::attn_front_rows16_x`] with each weight load its own statement before
/// the contraction that reads it: the same arithmetic and the same order per value. The part up to
/// the mixed rows and the gates store is [`gdn_front_rows16_lap`]'s; `wk`/`wv`'s pair slab takes
/// `wz`'s place before [`lap_mix_tail`]'s first pass, and `windex`'s slab loads right after the
/// statement that lands the mixed rows, before the key/value contraction.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attn_front_rows16_lap(
    device: &mut Device,
    offsets: &Rows<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    (wk, wv): (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>),
    windex: &Dense<Hidden, IndexPadded>,
    input: &StreamRows,
    (x, gates, k, v, index): (
        &mut Rows<Hidden>,
        &mut Rows<Gates>,
        &mut Rows<Narrow>,
        &mut Rows<Narrow>,
        &mut Rows<IndexPadded>,
    ),
) {
    let (down, up, inject) = mixer;
    let xin: Line = input.to_dm(&mut device.tdma);
    let off = lines_of(device, offsets);
    let mixer_slab: FWeightSplit<Wide, FrontPair<Rank, Gates>> =
        pair_slab_split(device, (down, inject));
    let sum = lap_norm_passes(device, &xin, &off);
    let sum_rows: StreamRows = sum.to_hbm(&mut device.tdma);
    // SAFETY: 64 lines of 2048 are 16 rows of 8192 in order.
    let normed: Rows<Wide> = unsafe { sum_rows.reshape::<Chip, m![Chunk, Wide]>() };
    let mixer_landed: FInRowsSplit<Wide, FrontPair<Rank, Gates>> =
        land_rows_split(device, &normed);
    let up_rows = load_up_rows(device, up);
    let kept = contract_landed_split_dm(device, &mixer_slab, &mixer_landed);
    let low = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| x
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        ));
    let g = activate_split_lap!(device, kept, Wide, FrontPair<Rank, Gates>, |x| {
        x.vector_fp_unary(FpUnaryOp::Sigmoid)
    });
    let mut low_panel: Panel<Rank, SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>> =
        HbmTensor::new();
    // SAFETY: the panel is 32 blocks of 16 rows of 8 values in order; the joint-named view covers
    // the same 4,096 values in the same order.
    let low_store: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![
            { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2) /
                ({ FSR<Wide, FrontPair<Rank, Gates>> }),
            Chunk,
            { FJoint<Rank, Gates> } % ({ FSR<Wide, FrontPair<Rank, Gates>> })
        ],
    > = unsafe { low_panel.view_mut().reshape() };
    low
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(0)
        .to_hbm_view(&mut device.tdma, low_store);
    let landed_up: FInSplit<
        Rank,
        Wide,
        SplitKeptOutputs<Wide, FrontPair<Rank, Gates>>,
    > = land_panel_split(device, &low_panel);
    let up_slab = turn_up_rows(device, &up_rows);
    let mut weights: Rows<Wide> = HbmTensor::new();
    contract_landed_split(device, &up_slab, &landed_up, &mut weights);
    let w = lines_of(device, &weights);
    let n = lines_of(device, &normed);
    // `wk`/`wv`'s pair slab before the mix's first pass, where the recurrence front loads `wz`.
    let kv_slab: FWeightSplit<Hidden, KeyValue> = pair_slab_split(device, (wk, wv));
    let mixed = lap_mix_tail(device, &w, &n);
    let g_rows = kept_split_rows(device, g);
    // SAFETY: `Rows<Gates>` is 16 rows of 256 values in order: the same bytes as the joint axis'
    // second half.
    let gates_half: HbmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Chunk, { FJoint<Rank, Gates> } % ({ FJoint<Rank, Gates> } / 2)],
    > = unsafe { gates.view_mut().reshape() };
    g_rows
        .view()
        .cluster_tile::<
            FClSplit<FrontPair<Rank, Gates>>,
            1,
            m![{ FClSplit<FrontPair<Rank, Gates>> } = 1 # 2]
        >(1)
        .to_hbm_view(&mut device.tdma, gates_half);
    // The mixed rows land once; the key/value pair and the index projection read them.
    let landed: FInRowsSplit<Hidden, KeyValue> = land_hidden_split(device, &mixed);
    // `windex`'s slab, right after the landing and before the key/value contraction.
    let slab_index: FWeightSplit<Hidden, IndexPadded> = windex.to_dm(&mut device.tdma);
    // Key and value share one joint contraction over the rows loaded above.
    let mut kv: Panel<KeyValue, SplitKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_split(device, &kv_slab, &landed, &mut kv);
    store_panel_rows(device, &panel_first(&kv), k.view_mut());
    store_panel_rows(device, &panel_second(&kv), v.view_mut());
    // SAFETY: `KeyValue` and `IndexPadded` are the same width and tile their inputs alike (the same
    // 8 input blocks), so the landed rows have one physical layout.
    let landed: FInRowsSplit<Hidden, IndexPadded> = unsafe { landed.reshape() };
    let kept_index = contract_landed_split_dm(device, &slab_index, &landed);
    let index_rows = kept_split_rows(device, kept_index);
    index_rows.view().to_hbm_view(&mut device.tdma, index.view_mut());
    mixed.view().to_hbm_view(&mut device.tdma, x.view_mut());
}
