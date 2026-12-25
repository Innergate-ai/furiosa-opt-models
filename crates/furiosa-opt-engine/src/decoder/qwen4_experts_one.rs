//! Qwen4's routed experts, ONE copy of each expert and 128 rows an item (innergate, 2026-12-23).
//!
//! `qwen4_experts_wide` makes four rings of 64 slices, each with its own copy of the expert and 256
//! rows an item; loading 8 experts costs four copies of the weights. Here all 256 slices of a cluster
//! are one ring sharing one copy of the expert, and an item is 128 rows (`Grp2` x `R`). Most items
//! have fewer than 128 rows, so the fourth copy bought little. The rows come in already quantized.
use super::qwen4_bank::{Blk, G128, NBlk, Proj};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Grp2 = 2, R = 64, Tok = 8192, Rec = 160, Flits = 5, Bytes = 32, Q128 = 128, Items8 = 8];
type Chip = m![1];
/// Cluster: half of the intermediate features.
type Cl = m![Narrow / 256];
/// Row slices: (input block, row group of 4).
type XSl = m![Blk, R / 4];
/// Gate/up slices: (16 features, input block). One copy: the cluster's whole ring.
type GSl = m![Narrow % 256 / 16, Blk];
/// Gate/up sums: (16 features, 2 features, 8 rows).
type SSl = m![Narrow % 256 / 16, Narrow % 16 / 8, R / 8];

const RECIPROCAL: f32 = 1.0 / 448.0;
const FLOOR: f32 = 1e-10 / 448.0;
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);
/// Down cluster: half of the outputs; every cluster reads all of `h`.
type OCl = m![Hidden / 1024];
/// Down slices: (8 outputs, input block of either half). One copy: the cluster's whole ring.
type DSl = m![Hidden % 1024 / 8, NBlk % 2];
/// Down sums: (8 outputs, 32 rows).
type YSl = m![Hidden % 1024 / 8, R / 32];
/// Terms: (256 outputs, row of either group).
type TSl = m![Hidden % 1024 / 256, R % 32, R / 32];

/// The pass's rows of `x`: per block of 128 inputs a record of its FP8 codes and, in the last 32 bytes, its
/// scale (the first FP32). One gather moves both.
pub type Records = HbmTensor<f8e4m3, Chip, m![Tok, Blk, Rec]>;
/// Bytes of a row's records.
pub const RECORDS: usize = 16 * 160;
pub type Src = HbmTensor<i32, Chip, m![Grp2, R]>;
type RowsDm = DmTensor<f8e4m3, Chip, Cl, XSl, m![Grp2, R % 4, Rec]>;

/// `scale_tables` in this layout: from each expert's 128 x 128 block scales (`gate`, `up` `[4][16]`,
/// `down` `[16][4]`), gate/up then down. A scale covers 128 features or outputs by 128 inputs, so a
/// gate/up slice group is 16 features (32 groups over both clusters) and a down group 8 outputs
/// (256 groups); each group carries the scale of the block it falls in.
pub fn scale_tables_one(blocks: &[([f32; 64], [f32; 64], [f32; 64])]) -> (Vec<f32>, Vec<f32>) {
    let mut gu = Vec::with_capacity(blocks.len() * GU_SCALES / 4);
    let mut dn = Vec::with_capacity(blocks.len() * DOWN_SCALES / 4);
    for (gate, up, down) in blocks {
        for cluster in 0..2 {
            for features in 0..16 {
                // 16 features a group, 128 a scale.
                let row = features / 8;
                for block in 0..16 {
                    let at = (cluster * 2 + row) * 16 + block;
                    gu.extend([gate[at], 0.0, up[at], 0.0]);
                }
            }
        }
        for outputs in 0..256 {
            // 8 outputs a group, 128 a scale; the block within a half before the half.
            let row = outputs / 16;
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
    w: DmTensor<f8e4m3, Chip, Cl, GSl, m![Proj, Narrow % 16, G128]>,
    sw: DmTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 2]>,
    dw: DmTensor<f8e4m3, Chip, OCl, DSl, m![NBlk / 2, Hidden % 8, G128]>,
    dsd: DmTensor<f32, Chip, OCl, DSl, m![NBlk / 2, 1 # 2]>,
    wd: DmTensor<f32, Chip, OCl, YSl, m![Grp2, R % 32, 1 # 8]>,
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

type GuScalesOf = m![Narrow / 256, Narrow % 256 / 16, Blk, Proj, 1 # 2];
type DownScalesOf = m![Hidden / 1024, Hidden % 1024 / 8, NBlk % 2, NBlk / 2, 1 # 2];
/// Bytes of an expert's scale tables.
pub const GU_SCALES: usize = 2 * 16 * 16 * 2 * 8;
pub const DOWN_SCALES: usize = 2 * 128 * 2 * 2 * 8;

type SumsDm = DmTensor<f32, Chip, Cl, SSl, m![R % 8, Grp2, Proj, Narrow % 8]>;

/// One expert's gate and up sums of 128 rows.
fn gate_up(
    device: &mut Device,
    Loads { w, sw, rows, .. }: &Loads,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> SumsDm {
    // SAFETY: a record is 128 codes and 32 bytes more.
    let xd = unsafe { rows.view().reshape::<Chip, Cl, XSl, m![Grp2, R % 4, G128 # 160]>() };
    // SAFETY: the record's last 32 bytes hold FP32 values, the scale first.
    let xs = unsafe { rows.view().reinterpret::<f32, m![Grp2, R % 4, Flits, 1 # 8]>() };
    let xs = xs.tile::<m![Flits], 1, m![Grp2, R % 4, Flits = 1 # 5, 1 # 8]>(4);
    let sx: DmTensor<f32, Chip, Cl, GSl, m![Grp2, R % 4, R / 4, 1 # 8]> = device
        .main
        .begin(xs)
        .fetch::<m![Grp2, R % 4], m![1 # 8]>()
        .switch::<GSl, m![Grp2, R % 4, R / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Grp2, R % 4, R / 4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    prefetch(device, 0);
    let sxv: VrfTensor<f32, Chip, Cl, GSl, m![Grp2, R % 4, R / 4, 1 # 8]> = device
        .sub
        .begin(sx.view())
        .fetch::<m![Grp2, R % 4, R / 4], m![1 # 8]>()
        .collect::<m![Grp2, R % 4, R / 4], m![1 # 8]>()
        .to_vrf();
    let swv: VrfTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 8]> = device
        .sub
        .begin(sw.view())
        .fetch::<m![Proj], m![1 # 8]>()
        .collect::<m![Proj], m![1 # 8]>()
        .to_vrf();
    let wt: TrfTensor<f8e4m3, Chip, Cl, GSl, m![Narrow % 8], m![Proj, Narrow % 16 / 8, G128]> =
        device
            .sub
            .begin(w.view())
            .fetch::<m![Narrow % 8, Proj, Narrow % 16 / 8, G128 / 32], m![G128 % 32]>()
            .collect::<m![Narrow % 8, Proj, Narrow % 16 / 8, G128 / 32], m![G128 % 32]>()
            .to_trf();
    device
        .main
        .begin(xd)
        .fetch::<m![Grp2, R % 4, G128 / 32], m![G128 % 32]>()
        .switch::<GSl, m![Grp2, R % 4, G128 / 32, R / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![Grp2, R % 4, G128 / 32, R / 4], m![G128 % 32]>()
        .contract_outer::<
            m![Grp2, R % 4, G128 / 32, R / 4, Proj, Narrow % 16 / 8],
            m![G128 % 32],
            _,
            _,
            _,
        >(&wt)
        .contract_packet::<m![1]>()
        .contract_time::<m![Grp2, R % 4, R / 4, Proj, Narrow % 16 / 8]>()
        .contract_lane::<m![Grp2, R % 4, R / 4, Proj, Narrow % 16 / 8], m![Narrow % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp2, R % 4, R / 4, Proj, Narrow % 16 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sxv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &swv)
        .vector_widen_concat::<m![Grp2, R % 4, R / 4, Proj, Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_inter_slice_reduce::<SSl, m![R % 8, Grp2, Proj]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Narrow % 8]>()
        .commit()
}

/// h = bf16(bf16(silu(bf16 g)) bf16 u), as `qwen4_batch`.
fn swiglu(
    device: &mut Device,
    sums: &SumsDm,
) -> DmTensor<bf16, Chip, Cl, SSl, m![R % 8, Grp2, Narrow % 8]> {
    type T = m![R % 8, Grp2];
    type P = m![Narrow % 8];
    let rounded: DmTensor<bf16, Chip, Cl, SSl, m![R % 8, Grp2, Proj, Narrow % 8]> = device
        .main
        .begin(sums.view())
        .fetch::<m![R % 8, Grp2, Proj], P>()
        .collect::<m![R % 8, Grp2, Proj], P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 8, Grp2, Proj, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_widen_concat::<m![R % 8, Grp2, Proj], P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let side = |p: usize| {
        rounded
            .view()
            .tile::<m![Proj], 1, m![R % 8, Grp2, Proj = 1 # 2, Narrow % 8]>(p)
    };
    let activated: DmTensor<bf16, Chip, Cl, SSl, m![R % 8, Grp2, Narrow % 8]> = device
        .main
        .begin(side(0))
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 8, Grp2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode10, Stash)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let u: VrfTensor<f32, Chip, Cl, SSl, m![R % 8, Grp2, Narrow % 8]> = device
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
        .vector_narrow_split::<m![R % 8, Grp2, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<P>()
        .commit()
}

/// A launch's items: each its expert (first of 2), its rows' offsets into the records and routing weights.
pub type BatchExperts = HbmTensor<i32, Chip, m![Items8, 1 # 2]>;
pub type BatchSrc = HbmTensor<i32, Chip, m![Items8, Grp2, R]>;
pub type BatchW = HbmTensor<f32, Chip, m![Items8, Grp2, R, 1 # 8]>;
pub type BatchTerms = HbmTensor<bf16, Chip, m![Items8, Grp2, R, Hidden]>;

/// The sums of one item's gate and up, stored so that the probe's loads have a use.
pub type SumsOut =
    HbmTensor<f32, Chip, m![Narrow / 256, Narrow % 256 / 16, Narrow % 16 / 8, R / 8, R % 8, Grp2, Proj, Narrow % 8]>;

/// gate and up of item 0 alone, to map and check `gate_up` before the rest is wired in.
#[device(chip = 1)]
pub fn gu_one(
    device: &mut Device,
    bank: &HbmBuffer,
    tables: (&HbmBuffer, &HbmBuffer),
    experts: &BatchExperts,
    records: &Records,
    src: &BatchSrc,
    out: &mut SumsOut,
) {
    let e: i32 = experts
        .view()
        .tile::<m![Items8], 1, m![Items8 = 1 # 8, 1 # 2]>(0)
        .to_spm(&mut device.tdma);
    let base = (e as usize) * EXPERT_STRIDE;
    let mut l = Loads::new();
    HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, base)
        .to_dm_view(&mut device.tdma, l.w.view_mut());
    HbmTensorView::<f32, Chip, GuScalesOf>::new(tables.0, (e as usize) * GU_SCALES)
        .to_dm_view(&mut device.tdma, l.sw.view_mut());
    let mut s: Src = HbmTensor::new();
    src.view()
        .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp2, R]>(0)
        .to_hbm_view(&mut device.tdma, s.view_mut());
    let one: DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp2, R % 4, Rec]> = records
        .gather::<m![Tok], m![Blk, Rec]>()
        .by_byte_offsets(&s)
        .to_dm(&mut device.tdma);
    one.view().to_dm_view(&mut device.tdma, l.rows.view_mut());
    let sums = gate_up(device, &l, &mut |_, _| {});
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
/// `h` quantized, before the broadcast: (half of a cluster's features, one of the 128 rows).
type QSl = m![Narrow % 256 / 128, R % 8, Grp2, R / 8];
/// The rows' records of both halves of `h`: 128 codes, then a flit whose first FP32 is the scale.
type HRec = DmTensor<f8e4m3, Chip, OCl, DSl, m![Narrow / 256, R % 8, Grp2, R / 8, Rec]>;

/// `h` turned to a row's block of 128 features a slice, quantized there once, and sent to every output group as
/// records. (Quantized after the broadcast, all 128 output groups repeat the same work: ~17k cycles an item.)
fn h_records(
    device: &mut Device,
    h: &DmTensor<bf16, Chip, Cl, SSl, m![R % 8, Grp2, Narrow % 8]>,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> HRec {
    let turned: DmTensor<bf16, Chip, Cl, QSl, m![Narrow % 128]> = device
        .main
        .begin(h.view())
        .fetch::<m![R % 8, Grp2], m![Narrow % 8]>()
        .switch::<QSl, m![Narrow % 128 / 8]>(SwitchConfig::InterTranspose { slice1: 16, slice0: 8, time0: 1 })
        .collect::<m![Narrow % 128 / 8], m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    prefetch(device, 2);
    // SAFETY: 128 consecutive features are one block of inputs, in order.
    let hd: DmTensor<bf16, Chip, Cl, QSl, m![G128]> = unsafe { turned.reshape() };
    let scale: DmTensor<f32, Chip, Cl, QSl, m![1 # 8]> = device
        .main
        .begin(hd.view())
        .fetch::<m![G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![G128 / 4], m![G128 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<G128, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sv: VrfTensor<f32, Chip, Cl, QSl, m![1 # 8]> = device
        .sub
        .begin(scale.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let mut rec: DmTensor<f8e4m3, Chip, Cl, QSl, m![Rec]> = DmTensor::new();
    device
        .main
        .begin(hd.view())
        .fetch::<m![G128 / 8], m![G128 % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G128 / 8], m![G128 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G128 / 4], m![G128 % 4]>()
        .vector_fp_div(&sv)
        .vector_widen_concat::<m![G128 / 8], m![G128 % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![G128 % 8 # 32]>()
        .commit_trim::<m![G128 % 8]>()
        .commit_view::<QSl, m![G128 #{!} 160]>(
            // SAFETY: a record is 128 codes and 32 bytes more.
            unsafe { rec.view_mut().reshape::<Chip, Cl, QSl, m![G128 #{!} 160]>() },
        );
    // SAFETY: the scale's flit as bytes; only its first FP32 is read back.
    let flit = unsafe { scale.view().reinterpret::<f8e4m3, m![Bytes]>() };
    device
        .main
        .begin(flit)
        .fetch::<m![1], m![Bytes]>()
        .collect::<m![1], m![Bytes]>()
        .commit_trim::<m![Bytes]>()
        .commit_view::<QSl, m![Flits = 1 #{!} 5, Bytes]>(
            // SAFETY: a record is 5 flits.
            unsafe { rec.view_mut().reshape::<Chip, Cl, QSl, m![Flits, Bytes]>() }
                .tile::<m![Flits], 1, m![Flits = 1 #{!} 5, Bytes]>(4),
        );
    // Both clusters get both halves of h.
    let both: DmTensor<f8e4m3, Chip, OCl, QSl, m![Narrow / 256, Rec]> = rec.to_dm(&mut device.tdma);
    // SAFETY: a record is 5 flits.
    let flits = unsafe { both.view().reshape::<Chip, OCl, QSl, m![Narrow / 256, Flits, Bytes]>() };
    let mut out: HRec = DmTensor::new();
    device
        .main
        .begin(flits)
        .fetch::<m![Narrow / 256, Flits], m![Bytes]>()
        .switch::<m![Hidden % 1024 / 8, Narrow % 256 / 128], m![Narrow / 256, Flits, R % 8, Grp2, R / 8]>(
            SwitchConfig::TransposedBroadcast1 { slice1: 2, slice0: 128 },
        )
        .collect::<m![Narrow / 256, Flits, R % 8, Grp2, R / 8], m![Bytes]>()
        .commit_trim::<m![Bytes]>()
        .commit_view::<m![Hidden % 1024 / 8, Narrow % 256 / 128], m![Narrow / 256, R % 8, Grp2, R / 8, Flits, Bytes]>(
            // SAFETY: 512 features are 4 blocks of 128, in order; a record is 5 flits.
            unsafe {
                out.view_mut().reshape::<
                    Chip,
                    OCl,
                    m![Hidden % 1024 / 8, Narrow % 256 / 128],
                    m![Narrow / 256, R % 8, Grp2, R / 8, Flits, Bytes],
                >()
            },
        );
    out
}

/// Input half `p`'s FP32 sums of the 128 rows. The VRF does not hold both halves' row scales at once.
fn down_half(
    device: &mut Device,
    Loads { dw, dsd, .. }: &Loads,
    h: &HRec,
    p: usize,
) -> DmTensor<f32, Chip, OCl, YSl, m![Grp2, R % 32, Hidden % 8]> {
    let half = || {
        h.view()
            .tile::<m![Narrow / 256], 1, m![Narrow / 256 = 1 # 2, R % 8, Grp2, R / 8, Rec]>(p)
    };
    // SAFETY: a record is 128 codes and 32 bytes more, the last hold FP32 values, the scale first.
    let codes = unsafe {
        half().reshape::<Chip, OCl, DSl, m![Narrow / 256 = 1 # 2, R % 8, Grp2, R / 8, G128 # 160]>()
    };
    let scales = unsafe {
        half().reinterpret::<f32, m![Narrow / 256 = 1 # 2, R % 8, Grp2, R / 8, Flits, 1 # 8]>()
    };
    let scales = scales
        .tile::<m![Flits], 1, m![Narrow / 256 = 1 # 2, R % 8, Grp2, R / 8, Flits = 1 # 5, 1 # 8]>(4);
    let hsv: VrfTensor<f32, Chip, OCl, DSl, m![R % 8, R / 8, Grp2, 1 # 8]> = device
        .sub
        .begin(scales)
        .fetch::<m![R % 8, R / 8, Grp2], m![1 # 8]>()
        .collect::<m![R % 8, R / 8, Grp2], m![1 # 8]>()
        .to_vrf();
    let dt: TrfTensor<f8e4m3, Chip, OCl, DSl, m![Hidden % 8], m![G128]> = device
        .sub
        .begin(dw.view().tile::<m![NBlk / 2], 1, m![NBlk / 2 = 1 # 2, Hidden % 8, G128]>(p))
        .fetch::<m![Hidden % 8, G128 / 32], m![G128 % 32]>()
        .collect::<m![Hidden % 8, G128 / 32], m![G128 % 32]>()
        .to_trf();
    let dsv: VrfTensor<f32, Chip, OCl, DSl, m![1 # 8]> = device
        .sub
        .begin(dsd.view().tile::<m![NBlk / 2], 1, m![NBlk / 2 = 1 # 2, 1 # 2]>(p))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(codes)
        .fetch::<m![R % 8, R / 8, Grp2, G128 / 32], m![G128 % 32]>()
        .collect::<m![R % 8, R / 8, Grp2, G128 / 32], m![G128 % 32]>()
        .contract_outer::<m![R % 8, R / 8, Grp2, G128 / 32], m![G128 % 32], _, _, _>(&dt)
        .contract_packet::<m![1]>()
        .contract_time::<m![R % 8, R / 8, Grp2]>()
        .contract_lane::<m![R % 8, R / 8, Grp2], m![Hidden % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R % 8, R / 8, Grp2, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &hsv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &dsv)
        .vector_widen_concat::<m![R % 8, R / 8, Grp2], m![Hidden % 8]>()
        .vector_inter_slice_reduce::<YSl, m![Grp2, R % 32]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// The terms `bf16(w bf16(down(h)))`.
fn down(
    device: &mut Device,
    l: &Loads,
    h: &DmTensor<bf16, Chip, Cl, SSl, m![R % 8, Grp2, Narrow % 8]>,
    prefetch: &mut impl FnMut(&mut Device, usize),
) -> DmTensor<bf16, Chip, OCl, TSl, m![Grp2, Hidden % 256]> {
    let h = h_records(device, h, prefetch);
    prefetch(device, 3);
    let first = down_half(device, l, &h, 0);
    let second = down_half(device, l, &h, 1);
    type YT = m![Grp2, R % 32];
    let y1: VrfTensor<f32, Chip, OCl, YSl, m![Grp2, R % 32, Hidden % 8]> = device
        .sub
        .begin(second.view())
        .fetch::<YT, m![Hidden % 8]>()
        .collect::<YT, m![Hidden % 8]>()
        .to_vrf();
    let y: DmTensor<bf16, Chip, OCl, YSl, m![Grp2, R % 32, Hidden % 8]> = device
        .main
        .begin(first.view())
        .fetch::<YT, m![Hidden % 8]>()
        .collect::<YT, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp2, R % 32, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &y1)
        .vector_widen_concat::<YT, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let wv: VrfTensor<f32, Chip, OCl, YSl, m![Grp2, R % 32, 1 # 8]> = device
        .sub
        .begin(l.wd.view())
        .fetch::<m![Grp2, R % 32], m![1 # 8]>()
        .collect::<m![Grp2, R % 32], m![1 # 8]>()
        .to_vrf();
    let t: DmTensor<bf16, Chip, OCl, YSl, m![Grp2, R % 32, Hidden % 8]> = device
        .main
        .begin(y.view())
        .fetch::<YT, m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<YT, m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp2, R % 32, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv)
        .vector_widen_concat::<YT, m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    // A slice holds 256 outputs of a row, so the store moves whole pieces.
    device
        .main
        .begin(t.view())
        .fetch::<YT, m![Hidden % 8]>()
        .switch::<TSl, m![Grp2, Hidden % 256 / 8]>(SwitchConfig::InterTranspose {
            slice1: 32,
            slice0: 2,
            time0: 1,
        })
        .collect::<m![Grp2, Hidden % 256 / 8], m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// Eight items of 128 rows; an item's loads run under the computing of the one before.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn experts_one(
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
        match piece {
            0 => {
                HbmTensorView::<f32, Chip, GuScalesOf>::new(tables.0, e * GU_SCALES)
                    .to_dm_view(&mut device.tdma, l.sw.view_mut());
                HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, base)
                    .to_dm_view(&mut device.tdma, l.w.view_mut());
            }
            1 => ws
                .view()
                .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp2, R, 1 # 8]>(i)
                .to_dm_view(&mut device.tdma, l.wd.view_mut()),
            2 => HbmTensorView::<f32, Chip, DownScalesOf>::new(tables.1, e * DOWN_SCALES)
                .to_dm_view(&mut device.tdma, l.dsd.view_mut()),
            3 => HbmTensorView::<f8e4m3, Chip, m![Hidden, NBlk, G128]>::new(bank, base + 2 * PART_STRIDE)
                .to_dm_view(&mut device.tdma, l.dw.view_mut()),
            _ => {
                let mut s: Src = HbmTensor::new();
                src.view()
                    .tile::<m![Items8], 1, m![Items8 = 1 # 8, Grp2, R]>(i)
                    .to_hbm_view(&mut device.tdma, s.view_mut());
                let one: DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp2, R % 4, Rec]> = records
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
            out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp2, R, Hidden]>(i),
        );
        cur = next;
    }
    let sums = gate_up(device, &cur, &mut |_, _| {});
    let h = swiglu(device, &sums);
    let t = down(device, &cur, &h, &mut |_, _| {});
    t.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Items8], 1, m![Items8 = 1 #{!} 8, Grp2, R, Hidden]>(7),
    );
}

/// [`experts_one`] against `experts_wide` on the same random experts, rows, scales and routing weights: the terms
/// that differ and by how much, then microseconds a launch of 8 items, awaited one by one and submitted together.
pub async fn one_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, pending, tensor};
    use super::qwen4_experts_wide::{self as wide, Grp as WGrp, Items8 as WItems, R as WR};
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    const TOKENS: usize = 8192;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Random FP8 codes, the NaN ones replaced.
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

    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
    codes(&mut image, &mut next);
    let bank = upload(device, image).await?;
    let mut records = vec![0u8; TOKENS * RECORDS];
    codes(&mut records, &mut next);
    for record in records.chunks_exact_mut(160) {
        let scale = 1e-3 * (1.0 + (next() % 1000) as f32 / 500.0);
        record[128..132].copy_from_slice(&scale.to_le_bytes());
    }
    let records_b = upload(device, records).await?;
    let mut scales = || std::array::from_fn::<f32, 64, _>(|_| 1e-5 * (1.0 + (next() % 1000) as f32 / 250.0));
    let blocks: Vec<_> = (0..EXPERTS).map(|_| (scales(), scales(), scales())).collect();
    let (gu, dn) = scale_tables_one(&blocks);
    let one_tables = (upload(device, words(&gu)).await?, upload(device, words(&dn)).await?);
    let (gu, dn) = wide::scale_tables(&blocks);
    let wide_tables = (upload(device, words(&gu)).await?, upload(device, words(&dn)).await?);

    let mut ids = Vec::new();
    let (mut src1, mut src4, mut w1, mut w4) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..8usize {
        ids.extend(((i * 35 + 5) as i32).to_le_bytes());
        ids.extend(0i32.to_le_bytes());
        let rows: Vec<(i32, f32)> = (0..128)
            .map(|_| ((next() as usize % TOKENS * RECORDS) as i32, (1 + next() % 1000) as f32 / 1000.0))
            .collect();
        // The old kernel's items are 256 rows: the same 128 twice.
        for (at, w) in rows.iter().chain(&rows) {
            src4.extend(at.to_le_bytes());
            w4.extend(words(&[*w, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        }
        for (at, w) in &rows {
            src1.extend(at.to_le_bytes());
            w1.extend(words(&[*w, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        }
    }
    let ids = upload(device, ids).await?;
    let (experts1, experts4): (BatchExperts, wide::BatchExperts) = (tensor(&ids)?, tensor(&ids)?);
    let (records1, records4): (Records, wide::Records) = (tensor(&records_b)?, tensor(&records_b)?);
    let src1: BatchSrc = tensor(&upload(device, src1).await?)?;
    let src4: wide::BatchSrc = tensor(&upload(device, src4).await?)?;
    let w1: BatchW = tensor(&upload(device, w1).await?)?;
    let w4: wide::BatchW = tensor(&upload(device, w4).await?)?;
    let mut out1: BatchTerms = HbmTensor::alloc(device).map_err(other)?;
    let mut out4: wide::BatchTerms = HbmTensor::alloc(device).map_err(other)?;

    let mut report = Vec::new();
    macro_rules! time_kernel {
        ($name:literal, $kernel:expr, $tables:expr, $experts:expr, $records:expr, $src:expr, $w:expr, $out:expr) => {{
            let tables = (&$tables.0, &$tables.1);
            for _ in 0..3 {
                launch($kernel, (&mut *device, &bank, tables, &$experts, &$records, &$src, &$w, &mut $out))
                    .await
                    .map_err(other)?;
            }
            let t = Instant::now();
            for _ in 0..n {
                launch($kernel, (&mut *device, &bank, tables, &$experts, &$records, &$src, &$w, &mut $out))
                    .await
                    .map_err(other)?;
            }
            report.push((format!("{} us", $name), t.elapsed().as_secs_f64() * 1e6 / n as f64));
            let t = Instant::now();
            let mut submitted: Vec<Pending> = Vec::new();
            for _ in 0..n {
                submitted.push(pending(
                    launch($kernel, (&mut *device, &bank, tables, &$experts, &$records, &$src, &$w, &mut $out))
                        .submit(),
                ));
            }
            for work in submitted {
                work.await?;
            }
            report.push((format!("{} submitted us", $name), t.elapsed().as_secs_f64() * 1e6 / n as f64));
        }};
    }
    time_kernel!("experts_wide", wide::experts_wide, wide_tables, experts4, records4, src4, w4, out4);
    time_kernel!("experts_one", experts_one, one_tables, experts1, records1, src1, w1, out1);
    let got = out1
        .to_host::<m![Items8, Grp2, R, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let want = out4
        .to_host::<m![WItems, WGrp, WR, Hidden]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let (mut differ, mut zero, mut bad, mut err, mut norm) = (0usize, 0usize, 0usize, 0f64, 0f64);
    for i in 0..8 {
        for r in 0..128 {
            let a = &got[(i * 128 + r) * Hidden::SIZE..][..Hidden::SIZE];
            let b = &want[(i * 256 + r) * Hidden::SIZE..][..Hidden::SIZE];
            for (a, b) in a.iter().zip(b) {
                let (a, b) = (f32::from(*a) as f64, f32::from(*b) as f64);
                differ += (a != b) as usize;
                zero += (b == 0.0) as usize;
                bad += (!a.is_finite() || !b.is_finite()) as usize;
                err += (a - b) * (a - b);
                norm += b * b;
            }
        }
    }
    report.push(("terms".into(), (8 * 128 * Hidden::SIZE) as f64));
    report.push(("terms that differ".into(), differ as f64));
    report.push(("terms not finite".into(), bad as f64));
    report.push(("old terms that are zero".into(), zero as f64));
    report.push(("relative error".into(), (err / norm).sqrt()));
    Ok(report)
}

/// `experts_rings` against four launches of `experts_wide`, one for each ring's experts, over the same random rows: the
/// terms that differ, then microseconds a launch (8 experts of `experts_wide`, 32 of `experts_rings`).
pub async fn rings_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, pending, tensor};
    use super::qwen4_experts_wide::{self as wide, Grp as WGrp, Items8 as WItems, R as WR};
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    const TOKENS: usize = 8192;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Random FP8 codes, the NaN ones replaced.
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

    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
    codes(&mut image, &mut next);
    let bank = upload(device, super::qwen4_bank::bank_image(image)).await?;
    let mut records = vec![0u8; TOKENS * RECORDS];
    codes(&mut records, &mut next);
    for record in records.chunks_exact_mut(160) {
        let scale = 1e-3 * (1.0 + (next() % 1000) as f32 / 500.0);
        record[128..132].copy_from_slice(&scale.to_le_bytes());
    }
    let records_b = upload(device, records).await?;
    let mut scales = || std::array::from_fn::<f32, 64, _>(|_| 1e-5 * (1.0 + (next() % 1000) as f32 / 250.0));
    let blocks: Vec<_> = (0..EXPERTS).map(|_| (scales(), scales(), scales())).collect();
    let (gu, dn) = wide::scale_tables(&blocks);
    let wide_tables = (upload(device, words(&gu)).await?, upload(device, words(&dn)).await?);

    // Item `i`'s ring `q` holds expert `(i * 4 + q) * 7 + 3`; launch `q` of the old kernel runs ring `q`'s experts.
    let expert = |i: usize, q: usize| (i * 4 + q) * 7 + 3;
    let mut old = Vec::new();
    for q in 0..4 {
        let ids = (0..8).flat_map(|i| [(expert(i, q) as i32).to_le_bytes(), 0i32.to_le_bytes()]).flatten().collect();
        let t: wide::BatchExperts = tensor(&upload(device, ids).await?)?;
        old.push(t);
    }
    let at = |f: &dyn Fn(usize) -> Vec<usize>| -> Vec<u8> {
        (0..32).flat_map(|j| f(expert(j / 4, j % 4))).flat_map(|x| (x as i32).to_le_bytes()).collect()
    };
    let gu_at = at(&|e| vec![e * EXPERT_STRIDE, e * EXPERT_STRIDE + PART_STRIDE]);
    let down_at = at(&|e| vec![e * EXPERT_STRIDE + 2 * PART_STRIDE]);
    let gu_scale_at = at(&|e| vec![e * wide::GU_SCALES]);
    let down_scale_at = at(&|e| vec![e * wide::DOWN_SCALES]);
    let gu_at: wide::RingGu = tensor(&upload(device, gu_at).await?)?;
    let down_at: wide::RingOne = tensor(&upload(device, down_at).await?)?;
    let gu_scale_at: wide::RingOne = tensor(&upload(device, gu_scale_at).await?)?;
    let down_scale_at: wide::RingOne = tensor(&upload(device, down_scale_at).await?)?;
    let (mut src, mut ws) = (Vec::new(), Vec::new());
    for _ in 0..8 * 256 {
        src.extend(((next() as usize % TOKENS * RECORDS) as i32).to_le_bytes());
        ws.extend(words(&[(1 + next() % 1000) as f32 / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
    }
    let records: wide::Records = tensor(&records_b)?;
    let src: wide::BatchSrc = tensor(&upload(device, src).await?)?;
    let ws: wide::BatchW = tensor(&upload(device, ws).await?)?;
    let mut out: wide::BatchTerms = HbmTensor::alloc(device).map_err(other)?;

    let mut report = Vec::new();
    let tables = (&wide_tables.0, &wide_tables.1);
    macro_rules! time_kernel {
        ($name:literal, $kernel:expr, $which:expr) => {{
            for _ in 0..3 {
                launch($kernel, (&mut *device, &bank, tables, $which, &records, &src, &ws, &mut out))
                    .await
                    .map_err(other)?;
            }
            let t = Instant::now();
            for _ in 0..n {
                launch($kernel, (&mut *device, &bank, tables, $which, &records, &src, &ws, &mut out))
                    .await
                    .map_err(other)?;
            }
            report.push((format!("{} us", $name), t.elapsed().as_secs_f64() * 1e6 / n as f64));
            let t = Instant::now();
            let mut submitted: Vec<Pending> = Vec::new();
            for _ in 0..n {
                submitted.push(pending(
                    launch($kernel, (&mut *device, &bank, tables, $which, &records, &src, &ws, &mut out)).submit(),
                ));
            }
            for work in submitted {
                work.await?;
            }
            report.push((format!("{} submitted us", $name), t.elapsed().as_secs_f64() * 1e6 / n as f64));
        }};
    }
    let mut want = Vec::new();
    time_kernel!("experts_wide", wide::experts_wide, &old[0]);
    for q in 0..4 {
        launch(wide::experts_wide, (&mut *device, &bank, tables, &old[q], &records, &src, &ws, &mut out))
            .await
            .map_err(other)?;
        want.push(out.to_host::<m![WItems, WGrp, WR, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec());
    }
    time_kernel!("experts_rings", wide::experts_rings, (&gu_at, &down_at, &gu_scale_at, &down_scale_at));
    let got = out.to_host::<m![WItems, WGrp, WR, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let (mut differ, mut zero, mut bad, mut err, mut norm) = (0usize, 0usize, 0usize, 0f64, 0f64);
    for slot in 0..8 * 256 {
        let part = slot * Hidden::SIZE..(slot + 1) * Hidden::SIZE;
        for (a, b) in got[part.clone()].iter().zip(&want[slot % 64 / 16][part]) {
            let (a, b) = (f32::from(*a) as f64, f32::from(*b) as f64);
            differ += (a != b) as usize;
            zero += (b == 0.0) as usize;
            bad += (!a.is_finite() || !b.is_finite()) as usize;
            err += (a - b) * (a - b);
            norm += b * b;
        }
    }
    report.push(("terms".into(), (8 * 256 * Hidden::SIZE) as f64));
    report.push(("terms that differ".into(), differ as f64));
    report.push(("checksum experts_rings".into(), super::qwen4_bank::checksum(&got)));
    report.push(("checksum experts_wide".into(), want.iter().map(|w| super::qwen4_bank::checksum(w)).sum()));
    report.push(("terms not finite".into(), bad as f64));
    report.push(("old terms that are zero".into(), zero as f64));
    report.push(("relative error".into(), (err / norm).sqrt()));
    Ok(report)
}
