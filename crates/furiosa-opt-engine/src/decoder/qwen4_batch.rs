//! Qwen4's routed experts over many rows (innergate, 2026-12-13): one expert's 64 rows a pass, the
//! weights read once into the slices, the cross-slice moves on the switch engine.
//!
//! - Gate/up: cluster = half of the 512 intermediate features; slice = (16 feature groups of 16,
//!   16 input blocks of 128); a slice's weights (gate and up rows of its 16 features over its
//!   block) sit in the TRF, its block of the 64 rows streams through, switched in from the
//!   (block, row-group) slices that quantized it (`TransposedBroadcast1`).
//! - Each 128-input block's FP32 sum takes the row's activation scale and the block's weight
//!   scale (fom `ops/linear/fp8/block.rs`), then the 16 blocks add across slices.
//! - SwiGLU as `qwen4_rows8::activate8`; `h` switched into the down slices of its cluster's half
//!   (2 blocks x 128 output groups of 16) and quantized there per row and block.
//! - Down: each cluster sums its half's 2 blocks; the halves add in `finish`, rounded once, then
//!   `bf16(w bf16(y))`: the terms `qwen4_prefill::moe_combine_rows` sums.
//!
//! Arithmetic per row matches `qwen4_bank` except the order of the gate/up block additions (a
//! tree over 16 slices instead of 8 + 8 in the slice).
use super::qwen4_bank::{Blk, G128, NBlk, Proj};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

// Tok: a prefill batch's rows, qwen4_prefill::BATCH_CHUNKS * 128.
axes![R = 64, Tok = 4096, Part = 2, Items8 = 8];
type Chip = m![1];
const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

/// Cluster: half of the intermediate features (gate/up), the same half of `h`'s inputs (down).
type Cl = m![Narrow / 256];
/// Quantization slices: (input block, row group of 4).
type XSl = m![Blk, R / 4];
/// Gate/up slices: (feature group of 16, input block).
type GSl = m![Narrow % 256 / 16, Blk];
/// Gate/up sums: (feature group, 8-feature half, 8-row group).
type SSl = m![Narrow % 256 / 16, Narrow % 16 / 8, R / 8];
/// Down slices: (output group of 16, input block of the half).
type DSl = m![Hidden / 16, Narrow % 256 / 128];
/// Down sums: (output group, row half).
type YSl = m![Hidden / 16, R / 32];
/// Stored sums: (output quarter, row % 32, row half): a slice holds 512 outputs of one row.
type TSl = m![Hidden / 512, R % 32, R / 32];
/// Finish: cluster = row half, slice = (row % 32, eighth of the outputs).
type FCl = m![R / 32];
type FSl = m![R % 32, Hidden / 256];

/// A layer's gate/up weight scale table: per expert, cluster, feature group, block, projection.
pub type GuScales = m![Narrow / 256, Narrow % 256 / 16, Blk, Proj, 1 # 2];
/// A layer's down weight scale table: per expert, cluster, output group, block of the half.
pub type DownScales = m![Narrow / 256, Hidden / 16, Narrow % 256 / 128, 1 # 2];
pub const GU_SCALES: usize = 2 * 16 * 16 * 2 * 2 * 4;
pub const DOWN_SCALES: usize = 2 * 2 * 128 * 2 * 4;

/// The pass's rows of `x`.
pub type PassRows = HbmTensor<bf16, Chip, m![Tok, Hidden]>;
/// An item's rows' byte offsets into the pass rows (unused rows: any row; their weight is 0).
pub type ItemSrc = HbmTensor<i32, Chip, m![R]>;
/// An item's rows' routing weights, each in the first of 8.
pub type ItemW = HbmTensor<f32, Chip, m![R, 1 # 8]>;
/// An item's terms, `bf16(w bf16(expert(x)))`.
pub type ItemTerms = HbmTensor<bf16, Chip, m![R, Hidden]>;
/// An item's terms in the finish layout: a slice holds 256 outputs of one row.
pub type Terms = DmTensor<bf16, Chip, FCl, FSl, m![Hidden % 256]>;
/// The two halves' down sums of an item.
pub type Partials = HbmTensor<f32, Chip, m![Part, R, Hidden]>;

/// Builds a layer's scale tables from the checkpoint's 128 x 128 block scales: `gate`, `up`
/// `[4][16]` and `down` `[16][4]` per expert, row-major.
pub fn scale_tables(blocks: &[([f32; 64], [f32; 64], [f32; 64])]) -> (Vec<f32>, Vec<f32>) {
    let mut gu = Vec::with_capacity(blocks.len() * GU_SCALES / 4);
    let mut dn = Vec::with_capacity(blocks.len() * DOWN_SCALES / 4);
    for (gate, up, down) in blocks {
        for cl in 0..2 {
            for og in 0..16 {
                let row = (cl * 256 + og * 16) / 128;
                for kb in 0..16 {
                    gu.extend([gate[row * 16 + kb], 0.0, up[row * 16 + kb], 0.0]);
                }
            }
        }
        for cl in 0..2 {
            for hg in 0..128 {
                for hb in 0..2 {
                    let (row, col) = (hg * 16 / 128, cl * 2 + hb);
                    dn.extend([down[row * 4 + col], 0.0]);
                }
            }
        }
    }
    (gu, dn)
}

type Xd = DmTensor<bf16, Chip, Cl, XSl, m![R % 4, G128]>;
type GuWeights = DmTensor<f8e4m3, Chip, Cl, GSl, m![Proj, Narrow % 16, G128]>;
type GuScaleDm = DmTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 2]>;
type DownWeights = DmTensor<f8e4m3, Chip, Cl, DSl, m![Hidden % 16, G128]>;
type DownScaleDm = DmTensor<f32, Chip, Cl, DSl, m![1 # 2]>;
type RoutingWeights = DmTensor<f32, Chip, FCl, FSl, m![1 # 8]>;

struct ItemLoads {
    xd: Xd,
    w: GuWeights,
    sw: GuScaleDm,
    dw: DownWeights,
    dsd: DownScaleDm,
    wd: RoutingWeights,
}

impl ItemLoads {
    fn new(wd: RoutingWeights) -> Self {
        Self {
            xd: DmTensor::new(),
            w: DmTensor::new(),
            sw: DmTensor::new(),
            dw: DmTensor::new(),
            dsd: DmTensor::new(),
            wd,
        }
    }
}

/// The item's rows into the quantization layout. `direct` (innergate 2026-12-17): gathered in that layout into
/// cluster 0, then copied to both clusters (3.5k cycles); otherwise gathered a row a slice, stored, and read back
/// (8.1k).
fn load_rows(
    device: &mut Device,
    x: &PassRows,
    src: &ItemSrc,
    loads: &mut ItemLoads,
    direct: bool,
) {
    if direct {
        // SAFETY: 2048 inputs are 16 blocks of 128 in order.
        let xv: HbmTensorView<'_, bf16, Chip, m![Tok, Blk, G128]> = unsafe { x.view().reshape() };
        let one: DmTensor<bf16, Chip, m![1 # 2], XSl, m![R % 4, G128]> = xv
            .gather::<m![Tok], m![Blk, G128]>()
            .by_byte_offsets(src)
            .to_dm(&mut device.tdma);
        one.view().to_dm_view(&mut device.tdma, loads.xd.view_mut());
        return;
    }
    let picked: DmTensor<bf16, Chip, m![1 # 2], m![R # 256], m![Hidden]> = x
        .gather::<m![Tok], m![Hidden]>()
        .by_byte_offsets(src)
        .to_dm(&mut device.tdma);
    let rows: HbmTensor<bf16, Chip, m![R, Hidden]> = picked.to_hbm(&mut device.tdma);
    // SAFETY: 2048 inputs are 16 blocks of 128 in order.
    let rv: HbmTensorView<'_, bf16, Chip, m![R, Blk, G128]> = unsafe { rows.view().reshape() };
    rv.to_dm_view(&mut device.tdma, loads.xd.view_mut());
}

fn load_gu(
    device: &mut Device,
    bank: &HbmBuffer,
    gu_table: &HbmBuffer,
    e: usize,
    loads: &mut ItemLoads,
) {
    let base = e * EXPERT_STRIDE;
    let wv = HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, base);
    wv.to_dm_view(&mut device.tdma, loads.w.view_mut());
    let st = HbmTensorView::<f32, Chip, GuScales>::new(gu_table, e * GU_SCALES);
    st.to_dm_view(&mut device.tdma, loads.sw.view_mut());
}

fn load_down(
    device: &mut Device,
    bank: &HbmBuffer,
    dn_table: &HbmBuffer,
    e: usize,
    loads: &mut ItemLoads,
) {
    let base = e * EXPERT_STRIDE;
    let dv =
        HbmTensorView::<f8e4m3, Chip, m![Hidden, NBlk, G128]>::new(bank, base + 2 * PART_STRIDE);
    let mut dw: DmTensor<
        f8e4m3,
        Chip,
        m![NBlk / 2],
        m![Hidden / 16, NBlk % 2],
        m![Hidden % 16, G128],
    > = DmTensor::new();
    dv.to_dm_view(&mut device.tdma, dw.view_mut());
    // SAFETY: a block of the down inputs is a block of h's features, in order.
    loads.dw = unsafe { dw.reshape() };
    let ds = HbmTensorView::<f32, Chip, DownScales>::new(dn_table, e * DOWN_SCALES);
    ds.to_dm_view(&mut device.tdma, loads.dsd.view_mut());
}

#[allow(clippy::too_many_arguments)]
fn load_item(
    device: &mut Device,
    bank: &HbmBuffer,
    (gu_table, dn_table): (&HbmBuffer, &HbmBuffer),
    e: usize,
    x: &PassRows,
    src: &ItemSrc,
    wd: RoutingWeights,
    direct: bool,
) -> ItemLoads {
    let mut loads = ItemLoads::new(wd);
    load_rows(device, x, src, &mut loads, direct);
    load_gu(device, bank, gu_table, e, &mut loads);
    load_down(device, bank, dn_table, e, &mut loads);
    loads
}

/// One item: expert `e`'s terms for 64 rows of `x`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn item(
    device: &mut Device,
    bank: &HbmBuffer,
    tables: (&HbmBuffer, &HbmBuffer),
    e: usize,
    x: &PassRows,
    src: &ItemSrc,
    wd: RoutingWeights,
    partials: &mut Partials,
) -> Terms {
    let loads = load_item(device, bank, tables, e, x, src, wd, false);
    item_loaded(device, &loads, partials, |_, _| {})
}

fn item_loaded(
    device: &mut Device,
    loads: &ItemLoads,
    partials: &mut Partials,
    mut prefetch: impl FnMut(&mut Device, usize),
) -> Terms {
    let ItemLoads {
        xd,
        w,
        sw,
        dw,
        dsd,
        wd,
    } = loads;
    // --- the rows, quantized in (block, row group) slices of both clusters ---
    let xscale: DmTensor<f32, Chip, Cl, XSl, m![R % 4, 1 # 8]> = device
        .main
        .begin(xd.view())
        .fetch::<m![R % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![R % 4], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    prefetch(device, 0);
    let xsv: VrfTensor<f32, Chip, Cl, XSl, m![R % 4, 1 # 8]> = device
        .sub
        .begin(xscale.view())
        .fetch::<m![R % 4], m![1 # 8]>()
        .collect::<m![R % 4], m![1 # 8]>()
        .to_vrf();
    let codes: DmTensor<f8e4m3, Chip, Cl, XSl, m![R % 4, G128]> = device
        .main
        .begin(xd.view())
        .fetch::<m![R % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&xsv)
        .vector_widen_concat::<m![R % 4, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    // Each gate/up slice's rows' scales of its block.
    let sx: DmTensor<f32, Chip, Cl, GSl, m![R % 4, R / 4, 1 # 8]> = device
        .main
        .begin(xscale.view())
        .fetch::<m![R % 4], m![1 # 8]>()
        .switch::<GSl, m![R % 4, R / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![R % 4, R / 4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sxv: VrfTensor<f32, Chip, Cl, GSl, m![R % 4, R / 4, 1 # 8]> = device
        .sub
        .begin(sx.view())
        .fetch::<m![R % 4, R / 4], m![1 # 8]>()
        .collect::<m![R % 4, R / 4], m![1 # 8]>()
        .to_vrf();
    // --- gate/up ---
    let wt: TrfTensor<f8e4m3, Chip, Cl, GSl, m![Narrow % 8], m![Proj, Narrow % 16 / 8, G128]> =
        device
            .sub
            .begin(w.view())
            .fetch::<m![Narrow % 8, Proj, Narrow % 16 / 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Narrow % 8, Proj, Narrow % 16 / 8, G128 / 32], m![G128 % 32]>()
            .to_trf();
    let swv: VrfTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 8]> = device
        .sub
        .begin(sw.view())
        .fetch::<m![Proj], m![1 # 8]>()
        .collect::<m![Proj], m![1 # 8]>()
        .to_vrf();
    let sums: DmTensor<f32, Chip, Cl, SSl, m![R % 4, R / 4 % 2, Proj, Narrow % 8]> = device
        .main
        .begin(codes.view())
        .fetch::<m![R % 4, G128 / 32], m![G128 % 32]>()
        .switch::<GSl, m![R % 4, G128 / 32, R / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![R % 4, G128 / 32, R / 4], m![G128 % 32]>()
        .contract_outer::<m![R % 4, G128 / 32, R / 4, Proj, Narrow % 16 / 8], m![G128 % 32], _, _, _>(
            &wt,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![R % 4, R / 4, Proj, Narrow % 16 / 8]>()
        .contract_lane::<m![R % 4, R / 4, Proj, Narrow % 16 / 8], m![Narrow % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 4, R / 4, Proj, Narrow % 16 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sxv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &swv)
        .vector_widen_concat::<m![R % 4, R / 4, Proj, Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_inter_slice_reduce::<SSl, m![R % 4, R / 4 % 2, Proj]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    prefetch(device, 1);
    // --- SwiGLU: h = bf16(bf16(silu(bf16 g)) bf16 u) ---
    type T = m![R % 4, R / 4 % 2];
    type P = m![Narrow % 8];
    let rounded: DmTensor<bf16, Chip, Cl, SSl, m![R % 4, R / 4 % 2, Proj, Narrow % 8]> = device
        .main
        .begin(sums.view())
        .fetch::<m![R % 4, R / 4 % 2, Proj], P>()
        .collect::<m![R % 4, R / 4 % 2, Proj], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 4, R / 4 % 2, Proj, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_widen_concat::<m![R % 4, R / 4 % 2, Proj], P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let side = |p: usize| {
        rounded
            .view()
            .tile::<m![Proj], 1, m![R % 4, R / 4 % 2, Proj = 1 # 2, Narrow % 8]>(p)
    };
    let activated: DmTensor<bf16, Chip, Cl, SSl, m![R % 4, R / 4 % 2, Narrow % 8]> = device
        .main
        .begin(side(0))
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 4, R / 4 % 2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let u: VrfTensor<f32, Chip, Cl, SSl, m![R % 4, R / 4 % 2, Narrow % 8]> = device
        .sub
        .begin(side(1))
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let h: DmTensor<bf16, Chip, Cl, SSl, m![R % 4, R / 4 % 2, Narrow % 8]> = device
        .main
        .begin(activated.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 4, R / 4 % 2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    // --- h into the down slices: every output group gets its block's rows ---
    type HElem = m![
        R % 4,
        Narrow % 128 / 16,
        Narrow % 16 / 8,
        R / 8,
        R / 4 % 2,
        Narrow % 8
    ];
    let hd: DmTensor<bf16, Chip, Cl, DSl, HElem> = device
        .main
        .begin(h.view())
        .fetch::<m![R % 4], m![R / 4 % 2, Narrow % 8]>()
        .switch::<DSl, m![R % 4, Narrow % 128 / 16, Narrow % 16 / 8, R / 8]>(
            SwitchConfig::TransposedBroadcast1 {
                slice1: 2,
                slice0: 128,
            },
        )
        .collect::<m![R % 4, Narrow % 128 / 16, Narrow % 16 / 8, R / 8], m![R / 4 % 2, Narrow % 8]>(
        )
        .commit_trim::<m![R / 4 % 2, Narrow % 8]>()
        .commit();
    // SAFETY: a block of h's features is a block of the down inputs, in order.
    let hd: DmTensor<
        bf16,
        Chip,
        Cl,
        DSl,
        m![R % 4, G128 / 16, G128 % 16 / 8, R / 8, R / 4 % 2, G128 % 8],
    > = unsafe { hd.reshape() };
    // Per row: the block's scale, then its codes.
    type Row = m![R / 8, R / 4 % 2, R % 4];
    type HT = m![R / 8, R / 4 % 2, R % 4, G128 / 16, G128 % 16 / 8];
    let hscale: DmTensor<f32, Chip, Cl, DSl, m![R, 1 # 8]> = device
        .main
        .begin(hd.view())
        .fetch::<HT, m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<HT, m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![R / 8, R / 4 % 2, R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, Row, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let hsv: VrfTensor<f32, Chip, Cl, DSl, m![R, 1 # 8]> = device
        .sub
        .begin(hscale.view())
        .fetch::<m![R], m![1 # 8]>()
        .collect::<m![R], m![1 # 8]>()
        .to_vrf();
    let hcodes: DmTensor<f8e4m3, Chip, Cl, DSl, m![R, G128]> = device
        .main
        .begin(hd.view())
        .fetch::<HT, m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<HT, m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 8, R / 4 % 2, R % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&hsv)
        .vector_widen_concat::<HT, m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit();
    // --- down: each cluster's half of the inputs ---
    let dt: TrfTensor<f8e4m3, Chip, Cl, DSl, m![Hidden % 8], m![Hidden % 16 / 8, G128]> = device
        .sub
        .begin(dw.view())
        .fetch::<m![Hidden % 8, Hidden % 16 / 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![Hidden % 8, Hidden % 16 / 8, G128 / 32], m![G128 % 32]>()
        .to_trf();
    let dsv: VrfTensor<f32, Chip, Cl, DSl, m![1 # 8]> = device
        .sub
        .begin(dsd.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let ysum: DmTensor<f32, Chip, Cl, YSl, m![R % 32, Hidden % 16]> = device
        .main
        .begin(hcodes.view())
        .fetch::<m![R, G128 / 32], m![G128 % 32]>()
        .collect::<m![R, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![R, G128 / 32, Hidden % 16 / 8], m![G128 % 32], _, _, _>(&dt)
        .contract_packet::<m![1]>()
        .contract_time::<m![R, Hidden % 16 / 8]>()
        .contract_lane::<m![R, Hidden % 16 / 8], m![Hidden % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Hidden % 16 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &hsv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &dsv)
        .vector_widen_concat::<m![R, Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_inter_slice_reduce::<YSl, m![R % 32, Hidden % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    prefetch(device, 2);
    // Each slice a row's 512 outputs, then both halves to HBM.
    let yt: DmTensor<f32, Chip, Cl, TSl, m![Hidden % 512]> = device
        .main
        .begin(ysum.view())
        .fetch::<m![R % 32, Hidden % 16 / 8], m![Hidden % 8]>()
        .switch::<TSl, m![Hidden % 16 / 8, Hidden % 512 / 16]>(SwitchConfig::InterTranspose {
            slice1: 32,
            slice0: 2,
            time0: 2,
        })
        .collect::<m![Hidden % 16 / 8, Hidden % 512 / 16], m![Hidden % 8]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    {
        // SAFETY: the cluster is the part.
        let pv: HbmTensorViewMut<'_, f32, Chip, m![Narrow / 256, R, Hidden]> =
            unsafe { partials.view_mut().reshape() };
        yt.view().to_hbm_view(&mut device.tdma, pv);
    }
    // --- finish: bf16(w bf16(p0 + p1)) ---
    let pd: DmTensor<f32, Chip, FCl, FSl, m![Part, Hidden % 256]> =
        partials.to_dm(&mut device.tdma);
    let p1: VrfTensor<f32, Chip, FCl, FSl, m![Hidden % 256]> = device
        .sub
        .begin(
            pd.view()
                .tile::<m![Part], 1, m![Part = 1 # 2, Hidden % 256]>(1),
        )
        .fetch::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .to_vrf();
    let y: DmTensor<bf16, Chip, FCl, FSl, m![Hidden % 256]> = device
        .main
        .begin(
            pd.view()
                .tile::<m![Part], 1, m![Part = 1 # 2, Hidden % 256]>(0),
        )
        .fetch::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 256 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &p1)
        .vector_widen_concat::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let wv: VrfTensor<f32, Chip, FCl, FSl, m![1 # 8]> = device
        .sub
        .begin(wd.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(y.view())
        .fetch::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 256 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
        .vector_widen_concat::<m![Hidden % 256 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// Probe / check kernel: one item into `out`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_item(
    device: &mut Device,
    bank: &HbmBuffer,
    tables: (&HbmBuffer, &HbmBuffer),
    e: &HbmTensor<i32, Chip, m![1 # 2]>,
    x: &PassRows,
    src: &ItemSrc,
    ws: &ItemW,
    partials: &mut Partials,
    out: &mut ItemTerms,
) {
    let e: i32 = e.view().to_spm(&mut device.tdma);
    let wd = ws.to_dm(&mut device.tdma);
    let t = item(device, bank, tables, e as usize, x, src, wd, partials);
    t.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// A launch's items: each its expert (first of 2), its rows' offsets and weights.
pub type BatchExperts = HbmTensor<i32, Chip, m![Items8, 1 # 2]>;
pub type BatchSrc = HbmTensor<i32, Chip, m![Items8, R]>;
pub type BatchW = HbmTensor<f32, Chip, m![Items8, R, 1 # 8]>;
pub type BatchTerms = HbmTensor<bf16, Chip, m![Items8, R, Hidden]>;

/// Eight items, with the next item's loads staged between the current item's compute chains. The kernels
/// differ in how the rows come in (`load_rows`' `direct`); a macro because `#[unroll]` needs a `#[device]` body.
macro_rules! experts_batch_kernel {
    ($(#[$doc:meta])* $name:ident, $direct:expr) => {
        $(#[$doc])*
        #[device(chip = 1)]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            tables: (&HbmBuffer, &HbmBuffer),
            experts: &BatchExperts,
            x: &PassRows,
            src: &BatchSrc,
            ws: &BatchW,
            partials: &mut Partials,
            out: &mut BatchTerms,
        ) {
            let direct: bool = $direct;
    let load = |device: &mut Device, i: usize| {
        let e: i32 = experts
            .view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, 1 # 2]>(i)
            .to_spm(&mut device.tdma);
        let mut s: ItemSrc = HbmTensor::new();
        src.view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, R]>(i)
            .to_hbm_view(&mut device.tdma, s.view_mut());
        let wd: RoutingWeights = ws
            .view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, R, 1 # 8]>(i)
            .to_dm(&mut device.tdma);
        load_item(device, bank, tables, e as usize, x, &s, wd, direct)
    };
    let store = |device: &mut Device, i: usize, t: Terms, out: &mut BatchTerms| {
        t.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, R, Hidden]>(i),
        );
    };
    let mut cur = load(device, 0);
    #[unroll]
    for i in 0..7 {
        let e: i32 = experts
            .view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, 1 # 2]>(i + 1)
            .to_spm(&mut device.tdma);
        let mut s: ItemSrc = HbmTensor::new();
        src.view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, R]>(i + 1)
            .to_hbm_view(&mut device.tdma, s.view_mut());
        let mut next = ItemLoads::new(RoutingWeights::new());
        ws.view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, R, 1 # 8]>(i + 1)
            .to_dm_view(&mut device.tdma, next.wd.view_mut());
        let e = e as usize;
        let prefetch = |device: &mut Device, stage| match stage {
            0 => load_rows(device, x, &s, &mut next, direct),
            1 => load_gu(device, bank, tables.0, e, &mut next),
            2 => load_down(device, bank, tables.1, e, &mut next),
            _ => unreachable!(),
        };
        let t = item_loaded(device, &cur, partials, prefetch);
        store(device, i, t, out);
        cur = next;
    }
    let t = item_loaded(device, &cur, partials, |_, _| {});
    store(device, 7, t, out);
        }
    };
}

experts_batch_kernel!(
    /// The rows gathered straight into the quantization layout.
    experts_batch,
    true
);
experts_batch_kernel!(
    /// The rows gathered a row a slice (`QWEN4_EXPERTS_ROWS_REF=1`).
    experts_batch_ref,
    false
);
