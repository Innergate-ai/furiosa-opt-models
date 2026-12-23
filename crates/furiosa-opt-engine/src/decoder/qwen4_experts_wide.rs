//! Qwen4's routed experts, several 64-row groups a weight load (innergate, 2026-12-23).
//!
//! A switch costs (packets a slice) x (slices in its ring). `qwen4_batch` sends every 64 rows round a ring
//! of 256; here a cluster is four rings of 64 slices, each with its own copy of the expert and a quarter of
//! the rows. The rows come in already quantized, once a layer.
use super::qwen4_bank::{Blk, G128, Proj};
use super::qwen4_project::{EXPERT_STRIDE, Narrow};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

axes![Grp = 4, R = 64, Tok = 8192, Twice = 2];
type Chip = m![1];
/// Cluster: half of the intermediate features.
type Cl = m![Narrow / 256];
/// Row slices: (ring, input block, row group of 4).
type XSl = m![R / 16, Blk, R % 16 / 4];
/// Gate/up slices: (ring, 64 features, input block).
type GSl = m![R / 16, Narrow % 256 / 64, Blk];
/// Gate/up sums: (ring, 64 features, 8 features, 8 rows).
type SSl = m![R / 16, Narrow % 256 / 64, Narrow % 64 / 8, R % 16 / 8];

/// The pass's rows of `x` as FP8 codes, and their scales a block, each twice (a gather moves 8 bytes at least).
pub type Codes = HbmTensor<f8e4m3, Chip, m![Tok, Blk, G128]>;
pub type Scales = HbmTensor<f32, Chip, m![Tok, Blk, Twice]>;
pub type Src = HbmTensor<i32, Chip, m![Grp, R]>;
pub type GuScales = HbmTensor<f32, Chip, m![Narrow / 256, Narrow % 256 / 64, Blk, Proj, 1 # 2]>;
pub type Sums = HbmTensor<
    f32,
    Chip,
    m![Narrow / 256, R / 16, Narrow % 256 / 64, Narrow % 64 / 8, R % 16 / 8, Grp, R % 4, R / 4 % 2, Proj, Narrow % 8],
>;

/// Probe: one expert's gate and up sums of 256 rows.
#[device(chip = 1)]
pub fn wide_gate_up(
    device: &mut Device,
    bank: &HbmBuffer,
    table: &GuScales,
    codes: &Codes,
    scales: &Scales,
    src: &Src,
    scale_src: &Src,
    out: &mut Sums,
) {
    let wv = HbmTensorView::<f8e4m3, Chip, m![Proj, Narrow # 516, Blk, G128]>::new(bank, EXPERT_STRIDE);
    let w: DmTensor<f8e4m3, Chip, Cl, GSl, m![Proj, Narrow % 64, G128]> = wv.to_dm(&mut device.tdma);
    let sw: DmTensor<f32, Chip, Cl, GSl, m![Proj, 1 # 2]> = table.to_dm(&mut device.tdma);
    let one: DmTensor<f8e4m3, Chip, m![1 # 2], XSl, m![Grp, R % 4, G128]> = codes
        .gather::<m![Tok], m![Blk, G128]>()
        .by_byte_offsets(src)
        .to_dm(&mut device.tdma);
    let xd: DmTensor<f8e4m3, Chip, Cl, XSl, m![Grp, R % 4, G128]> =
        one.to_dm(&mut device.tdma);
    let one: DmTensor<f32, Chip, m![1 # 2], XSl, m![Grp, R % 4, Twice]> = scales
        .gather::<m![Tok], m![Blk, Twice]>()
        .by_byte_offsets(scale_src)
        .to_dm(&mut device.tdma);
    let xs: DmTensor<f32, Chip, Cl, XSl, m![Grp, R % 4, Twice]> = one.to_dm(&mut device.tdma);
    // SAFETY: the second copy becomes padding.
    let xs: DmTensor<f32, Chip, Cl, XSl, m![Grp, R % 4, 1 # 2]> = unsafe { xs.reshape() };
    let sx: DmTensor<f32, Chip, Cl, GSl, m![Grp, R % 4, R % 16 / 4, 1 # 8]> = device
        .main
        .begin(xs.view())
        .fetch::<m![Grp, R % 4], m![1 # 8]>()
        .switch::<GSl, m![Grp, R % 4, R % 16 / 4]>(SwitchConfig::TransposedBroadcast1 {
            slice1: 16,
            slice0: 4,
        })
        .collect::<m![Grp, R % 4, R % 16 / 4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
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
    let sums: DmTensor<f32, Chip, Cl, SSl, m![Grp, R % 4, R / 4 % 2, Proj, Narrow % 8]> = device
        .main
        .begin(xd.view())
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
        .commit();
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
