//! Qwen4's routed experts, several 64-row groups a weight load (innergate, 2026-12-23).
//!
//! A switch costs (packets a slice) x (slices in its ring). `qwen4_batch` sends every 64 rows round a ring
//! of 256; here a cluster is four rings of 64 slices, each with its own copy of the expert and a quarter of
//! the rows. The rows come in already quantized, once a layer.
use super::qwen4_bank::{Blk, G128, NBlk, Proj};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Grp = 4, R = 64, Tok = 8192, Rec = 160, Flits = 5, Bytes = 32, Q128 = 128, Items8 = 8];
type Chip = m![1];
/// Cluster: half of the intermediate features.
type Cl = m![Narrow / 256];
/// Row slices: (ring, input block, row group of 4).
type XSl = m![R / 16, Blk, R % 16 / 4];
/// Gate/up slices: (ring, 64 features, input block).
type GSl = m![R / 16, Narrow % 256 / 64, Blk];
/// Gate/up sums: (ring, 64 features, 8 features, 8 rows).
type SSl = m![R / 16, Narrow % 256 / 64, Narrow % 64 / 8, R % 16 / 8];

const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);
/// Down cluster: half of the outputs; every cluster reads all of `h`.
type OCl = m![Hidden / 1024];
/// Down slices: (ring, 32 outputs, input block of either half).
type DSl = m![R / 16, Hidden % 1024 / 32, NBlk % 2];
/// Down sums: (ring, 32 outputs, 8 rows).
type YSl = m![R / 16, Hidden % 1024 / 32, R % 16 / 8];
/// Terms: (ring, 256 outputs, row).
type TSl = m![R / 16, Hidden % 1024 / 256, R % 8, R % 16 / 8];

/// The pass's rows of `x`: per block of 128 inputs a record of its FP8 codes and, in the last 32 bytes, its
/// scale (the first FP32). One gather moves both.
pub type Records = HbmTensor<f8e4m3, Chip, m![Tok, Blk, Rec]>;
/// Bytes of a row's records.
pub const RECORDS: usize = 16 * 160;
pub type Src = HbmTensor<i32, Chip, m![Grp, R]>;
type RowsDm = DmTensor<f8e4m3, Chip, Cl, XSl, m![Grp, R % 4, Rec]>;

/// `qwen4_batch::scale_tables` in this layout: from each expert's 128 x 128 block scales (`gate`, `up` `[4][16]`,
/// `down` `[16][4]`), gate/up then down.
pub fn scale_tables(blocks: &[([f32; 64], [f32; 64], [f32; 64])]) -> (Vec<f32>, Vec<f32>) {
    let mut gu = Vec::with_capacity(blocks.len() * GU_SCALES / 4);
    let mut dn = Vec::with_capacity(blocks.len() * DOWN_SCALES / 4);
    for (gate, up, down) in blocks {
        for features in 0..8 {
            // 64 features a group, 128 a scale.
            let row = features / 2;
            for block in 0..16 {
                gu.extend([gate[row * 16 + block], 0.0, up[row * 16 + block], 0.0]);
            }
        }
        for outputs in 0..64 {
            // 32 outputs a group, 128 a scale; the block within a half before the half.
            let row = outputs / 4;
            for block in 0..2 {
                for half in 0..2 {
                    dn.extend([down[row * 4 + half * 2 + block], 0.0]);
                }
            }
        }
    }
    (gu, dn)
}

/// An item's operands. The controller holds one waiting transfer: a second one blocks every launch behind it
/// until the first ends. So the pieces are loaded one at a time, each under a stretch of computing.
struct Loads {
    w: DmTensor<f8e4m3, Chip, Cl, GSl, m![Proj, Narrow % 64, G128]>,
    sw: DmTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 2]>,
    dw: DmTensor<f8e4m3, Chip, OCl, DSl, m![NBlk / 2, Hidden % 32, G128]>,
    dsd: DmTensor<f32, Chip, OCl, DSl, m![NBlk / 2, 1 # 2]>,
    wd: DmTensor<f32, Chip, OCl, YSl, m![Grp, R % 8, 1 # 8]>,
    rows: RowsDm,
}

impl Loads {
    fn new() -> Self {
        Self {
            w: DmTensor::new(),
            sw: DmTensor::new(),
            dw: DmTensor::new(),
            dsd: DmTensor::new(),
            wd: DmTensor::new(),
            rows: DmTensor::new(),
        }
    }
}

type GuScalesOf = m![Narrow / 256, Narrow % 256 / 64, Blk, Proj, 1 # 2];
type DownScalesOf = m![Hidden / 1024, Hidden % 1024 / 32, NBlk % 2, NBlk / 2, 1 # 2];
/// Bytes of an expert's scale tables.
pub const GU_SCALES: usize = 2 * 4 * 16 * 2 * 8;
pub const DOWN_SCALES: usize = 2 * 32 * 2 * 2 * 8;

type SumsDm = DmTensor<f32, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Proj, Narrow % 8]>;

/// One expert's gate and up sums of 256 rows.
fn gate_up(device: &mut Device, Loads { w, sw, rows, .. }: &Loads, prefetch: &mut impl FnMut(&mut Device, usize)) -> SumsDm {
    // SAFETY: a record is 128 codes and 32 bytes more.
    let xd = unsafe { rows.view().reshape::<Chip, Cl, XSl, m![Grp, R % 4, G128 # 160]>() };
    // SAFETY: the record's last 32 bytes hold FP32 values, the scale first.
    let xs = unsafe { rows.view().reinterpret::<f32, m![Grp, R % 4, Flits, 1 # 8]>() };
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
        .begin(sw.view())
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

/// h = bf16(bf16(silu(bf16 g)) bf16 u), as `qwen4_batch`.
fn swiglu(device: &mut Device, sums: &SumsDm) -> DmTensor<bf16, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Narrow % 8]> {
    type T = m![Grp, R % 4, R / 4 % 2];
    type P = m![Narrow % 8];
    let rounded: DmTensor<bf16, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Proj, Narrow % 8]> = device
        .main
        .begin(sums.view())
        .fetch::<m![Grp, R % 4, R / 4 % 2, Proj], P>()
        .collect::<m![Grp, R % 4, R / 4 % 2, Proj], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 4, R / 4 % 2, Proj, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_widen_concat::<m![Grp, R % 4, R / 4 % 2, Proj], P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let side = |p: usize| {
        rounded
            .view()
            .tile::<m![Proj], 1, m![Grp, R % 4, R / 4 % 2, Proj = 1 # 2, Narrow % 8]>(p)
    };
    let activated: DmTensor<bf16, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Narrow % 8]> = device
        .main
        .begin(side(0))
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 4, R / 4 % 2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode10, Stash)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let u: VrfTensor<f32, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Narrow % 8]> = device
        .sub
        .begin(side(1))
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    device
        .main
        .begin(activated.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, R % 4, R / 4 % 2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit()
}

/// The terms `bf16(w bf16(down(h)))`.
fn down(
    device: &mut Device,
    Loads { dw, dsd, wd, .. }: &Loads,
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
        .begin(dsd.view())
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

/// A launch's items: each its expert (first of 2), its rows' offsets into the records and routing weights.
pub type BatchExperts = HbmTensor<i32, Chip, m![Items8, 1 # 2]>;
pub type BatchSrc = HbmTensor<i32, Chip, m![Items8, Grp, R]>;
pub type BatchW = HbmTensor<f32, Chip, m![Items8, Grp, R, 1 # 8]>;
pub type BatchTerms = HbmTensor<bf16, Chip, m![Items8, Grp, R, Hidden]>;

/// Eight items of 256 rows; an item's loads run under the computing of the one before.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_wide(
    device: &mut Device,
    bank: &HbmBuffer,
    tables: (&HbmBuffer, &HbmBuffer),
    experts: &BatchExperts,
    records: &Records,
    src: &BatchSrc,
    ws: &BatchW,
    out: &mut BatchTerms,
) {
    let expert = |device: &mut Device, i: usize| -> usize {
        let e: i32 = experts
            .view()
            .tile::<m![Items8], 1, m![Items8 = 1 # 8, 1 # 2]>(i)
            .to_spm(&mut device.tdma);
        e as usize
    };
    // Pieces of item `i`: 0 the gate weights, 1 the routing weights, 2 the up weights, 3 the down weights, 4 the rows.
    let load = |device: &mut Device, i: usize, e: usize, piece: usize, l: &mut Loads| {
        let base = e * EXPERT_STRIDE;
        let gu = |device: &mut Device, p: usize, l: &mut Loads| {
            HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, base)
                .tile::<m![Proj], 1, m![Proj = 1 # 2, Narrow # 516, Blk, G128]>(p)
                .to_dm_view(
                    &mut device.tdma,
                    l.w.view_mut().tile::<m![Proj], 1, m![Proj = 1 #{!} 2, Narrow % 64, G128]>(p),
                );
        };
        match piece {
            0 => {
                HbmTensorView::<f32, Chip, GuScalesOf>::new(tables.0, e * GU_SCALES)
                    .to_dm_view(&mut device.tdma, l.sw.view_mut());
                gu(device, 0, l);
            }
            1 => ws
                .view()
                .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp, R, 1 # 8]>(i)
                .to_dm_view(&mut device.tdma, l.wd.view_mut()),
            2 => {
                HbmTensorView::<f32, Chip, DownScalesOf>::new(tables.1, e * DOWN_SCALES)
                    .to_dm_view(&mut device.tdma, l.dsd.view_mut());
                gu(device, 1, l);
            }
            3 => HbmTensorView::<f8e4m3, Chip, m![Hidden, NBlk, G128]>::new(bank, base + 2 * PART_STRIDE)
                .to_dm_view(&mut device.tdma, l.dw.view_mut()),
            _ => {
                let mut s: Src = HbmTensor::new();
                src.view()
                    .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp, R]>(i)
                    .to_hbm_view(&mut device.tdma, s.view_mut());
                let one: DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp, R % 4, Rec]> = records
                    .gather::<m![Tok], m![Blk, Rec]>()
                    .by_byte_offsets(&s)
                    .to_dm(&mut device.tdma);
                one.view().to_dm_view(&mut device.tdma, l.rows.view_mut());
            }
        }
    };
    // Read before any launch: a read in the loop waits for the engines.
    let e0 = expert(device, 0);
    let e1 = expert(device, 1);
    let e2 = expert(device, 2);
    let e3 = expert(device, 3);
    let e4 = expert(device, 4);
    let e5 = expert(device, 5);
    let e6 = expert(device, 6);
    let e7 = expert(device, 7);
    let e = [e0, e1, e2, e3, e4, e5, e6, e7];
    let mut cur = Loads::new();
    load(device, 0, e[0], 0, &mut cur);
    load(device, 0, e[0], 1, &mut cur);
    load(device, 0, e[0], 2, &mut cur);
    load(device, 0, e[0], 3, &mut cur);
    load(device, 0, e[0], 4, &mut cur);
    #[unroll]
    for i in 0..7 {
        let mut next = Loads::new();
        let mut prefetch = |device: &mut Device, piece: usize| load(device, i + 1, e[i + 1], piece, &mut next);
        let sums = gate_up(device, &cur, &mut prefetch);
        prefetch(device, 1);
        let h = swiglu(device, &sums);
        let t = down(device, &cur, &h, &mut prefetch);
        prefetch(device, 4);
        t.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(i),
        );
        cur = next;
    }
    let sums = gate_up(device, &cur, &mut |_, _| {});
    let h = swiglu(device, &sums);
    let t = down(device, &cur, &h, &mut |_, _| {});
    t.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp, R, Hidden]>(7),
    );
}

/// 128 rows of `x`, a block a time.
pub type QuantIn = HbmTensor<bf16, Chip, m![Q128, Blk, G128]>;
pub type QuantOut = HbmTensor<f8e4m3, Chip, m![Q128, Blk, Rec]>;

/// Quantizes 128 rows into their records: `qwen4_batch::item_loaded`'s arithmetic, once a
/// row and layer instead of once a routed expert. A slice holds 4 blocks of one row. (qwen4's kernel, 2026-12-23;
/// record stores by Claude.)
#[device(chip = 1)]
pub fn quantize_rows(device: &mut Device, x: &QuantIn, out: &mut QuantOut) {
    type QCl = m![Q128 / 64];
    type QSl = m![Q128 % 64, Blk / 4];
    let xd: DmTensor<bf16, Chip, QCl, QSl, m![Blk % 4, G128]> = x.to_dm(&mut device.tdma);
    let xscale: DmTensor<f32, Chip, QCl, QSl, m![Blk % 4, 1 # 8]> = device
        .main
        .begin(xd.view())
        .fetch::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Blk % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![Blk % 4], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let xsv: VrfTensor<f32, Chip, QCl, QSl, m![Blk % 4, 1 # 8]> = device
        .sub
        .begin(xscale.view())
        .fetch::<m![Blk % 4], m![1 # 8]>()
        .collect::<m![Blk % 4], m![1 # 8]>()
        .to_vrf();
    let mut rec: DmTensor<f8e4m3, Chip, QCl, QSl, m![Blk % 4, Rec]> = DmTensor::new();
    device
        .main
        .begin(xd.view())
        .fetch::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk % 4, G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&xsv)
        .vector_widen_concat::<m![Blk % 4, G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit_view::<QSl, m![Blk % 4, G128 #{!} 160]>(
            // SAFETY: a record is 128 codes and 32 bytes more.
            unsafe { rec.view_mut().reshape::<Chip, QCl, QSl, m![Blk % 4, G128 #{!} 160]>() },
        );
    // SAFETY: the scale's flit as bytes; only its first FP32 is read back.
    let flit = unsafe { xscale.view().reinterpret::<f8e4m3, m![Blk % 4, Bytes]>() };
    device
        .main
        .begin(flit)
        .fetch::<m![Blk % 4], m![Bytes]>()
        .collect::<m![Blk % 4], m![Bytes]>()
        .commit_trim::<m![Bytes]>()
        .commit_view::<QSl, m![Blk % 4, Flits = 1 #{!} 5, Bytes]>(
            // SAFETY: a record is 5 flits.
            unsafe { rec.view_mut().reshape::<Chip, QCl, QSl, m![Blk % 4, Flits, Bytes]>() }
                .tile::<m![Flits], 1, m![Blk % 4, Flits = 1 #{!} 5, Bytes]>(4),
        );
    rec.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
