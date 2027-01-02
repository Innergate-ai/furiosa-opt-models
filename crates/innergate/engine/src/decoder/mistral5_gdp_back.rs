//! NemoChonk (Mistral 5)'s back of the recurrence for 16 users in one launch (innergate, 2026-12-29): per head
//! `g = o z`, z with its SiLU done (`mistral5_gdp_front`), `n = g / sqrt(mean g^2 + 1e-5)` over the head's 64 values;
//! `x = bf16(n o_norm)` [1536]; `y = bf16(x wo^T)` [3072] with FP32 sums.
//!
//! Up to x everything stays in the recurrence's slices; the up-projection is `mistral5_join::join16`'s.

use super::mistral5_gdp::{Hg, Hh, Vc, Vr};
use super::mistral5_gdp_flat::{OutputAll, channels, vrf_channels};
use super::mistral5_gdp16::{Chip, Cl, Dm, Round, Sl, Two, Vrf};
use furiosa_opt_std::prelude::*;

axes![Out = 3072, In = 1536, UGrp = 2, User = 8];

type One = m![1 # 8];
/// 12 neighbouring outputs a slice, one cluster.
pub(super) type Up<D, E> = DmTensor<D, Chip, m![1 # 2], m![Out / 12], E>;

/// The norm's weights, once for each user of a pair.
pub type Norm = HbmTensor<bf16, Chip, m![Hg, Two, Hh # 16, Vc, Vr]>;
/// `wo`.
pub type Weights = HbmTensor<f8e4m3, Chip, m![Out, In]>;
pub type RowsOut = HbmTensor<bf16, Chip, m![UGrp, User, Out]>;

/// `x`: the gated outputs, each head at root mean square 1, times the norm's weights.
fn gate_and_norm(
    device: &mut Device,
    o: &Dm<m![Round, Vr]>,
    z: &Dm<m![Round, Vr]>,
    norm: &Norm,
) -> DmTensor<bf16, Chip, Cl, Sl, m![Round, Vr]> {
    let norm: DmTensor<bf16, Chip, Cl, Sl, m![Vr]> = norm.to_dm(&mut device.tdma);
    let z = vrf_channels(device, &z);
    let g = channels(device, &o, FpBinaryOp::MulF(FpMulAlu::Mul0), &z);
    drop(z);
    // A head's sum of squares over its eight slices, a round a slice; the switch then gives all of them to all eight.
    let squares: DmTensor<f32, Chip, Cl, m![Two, Hh # 16, Round], One> = device
        .main
        .begin(g.view())
        .fetch::<m![Round], m![Vr]>()
        .collect::<m![Round], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Vr / 4], m![Vr % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Vr, m![Round], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![Two, Hh # 16, Round], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let squares: Dm<m![Round, 1 # 8]> = device
        .main
        .begin(squares.view())
        .fetch::<m![1], One>()
        .switch::<Sl, m![Round]>(SwitchConfig::Broadcast01 { slice1: 8, slice0: 1, time0: 1 })
        .collect::<m![Round], One>()
        .commit_trim::<One>()
        .commit();
    // 1 / sqrt(sum / 64 + 1e-5) = 8 / sqrt(sum + 64e-5).
    let inverse: Vrf<m![Round, 1 # 8]> = device
        .sub
        .begin(squares.view())
        .fetch::<m![Round], One>()
        .collect::<m![Round], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 64e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 8.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let norm: Vrf<m![Vr]> = device
        .sub
        .begin(norm.view())
        .fetch::<m![1], m![Vr]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Vr]>()
        .to_vrf();
    device
        .main
        .begin(g.view())
        .fetch::<m![Round], m![Vr]>()
        .collect::<m![Round], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &norm)
        .vector_widen_concat::<m![Round], m![Vr]>()
        .vector_final()
        .cast::<bf16, m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// Every user's row in all slices of a cluster.
fn spread(
    device: &mut Device,
    x: &DmTensor<bf16, Chip, Cl, Sl, m![Round, Vr]>,
    meanwhile: impl FnOnce(&mut Device),
) -> Up<bf16, m![UGrp, User, In]> {
    let mut pieces: DmTensor<bf16, Chip, m![1 # 2], m![Round, Two, Hg, Vc], m![Hh, Vr]> = DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, pieces.view_mut());
    meanwhile(device);
    let rows: Up<bf16, m![Round, Two, Hg, Hh, Vc, Vr]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Hh], m![Vr # 16]>()
        .switch::<m![Out / 12], m![Hh, Round, Two, Hg, Vc]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Hh, Round, Two, Hg, Vc], m![Vr # 16]>()
        .commit_trim::<m![Vr]>()
        .commit();
    // SAFETY: user 2 Round + Two is 8 UGrp + User, value ((12 Hg + Hh) 8 + Vc) 8 + Vr is In: the same order.
    unsafe { rows.reshape() }
}

/// Eight users' up-projection, rounded.
fn project(
    device: &mut Device,
    weights: &Up<f8e4m3, m![Out % 12, In]>,
    x: &Up<bf16, m![UGrp, User, In]>,
    y: &mut Up<bf16, m![UGrp, User, Out % 12]>,
    group: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![1 # 2], m![Out / 12], m![User], m![In]> = device
        .sub
        .begin(x.view().tile::<m![UGrp], 1, m![1 # 2, User, In]>(group))
        .fetch::<m![User, In / 16], m![In % 16]>()
        .collect::<m![User, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Out % 12, In / 32], m![In % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Out % 12, In / 16], m![In % 16]>()
        .contract_outer::<m![Out % 12, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Out % 12]>()
        .contract_lane::<m![Out % 12], m![User]>(LaneMode::Interleaved)
        .cast::<bf16, m![User # 16]>()
        .transpose::<m![Out % 12 / 4, User], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit_view(y.view_mut().tile::<m![UGrp], 1, m![1 #{!} 2, User, Out % 12]>(group));
}

/// The back of the recurrence for 16 users.
#[device(chip = 1)]
pub fn gdp_back16(device: &mut Device, o: &OutputAll, z: &OutputAll, norm: &Norm, wo: &Weights, out: &mut RowsOut) {
    let weights: Up<f8e4m3, m![Out % 12, In]> = wo.to_dm(&mut device.tdma);
    let o: Dm<m![Round, Vr]> = o.to_dm(&mut device.tdma);
    let z: Dm<m![Round, Vr]> = z.to_dm(&mut device.tdma);
    let y = back(device, &weights, &o, &z, norm, |_| ());
    y.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// [`gdp_back16`] between its loads and its store; what `meanwhile` stores goes out under the projection.
pub(super) fn back(
    device: &mut Device,
    weights: &Up<f8e4m3, m![Out % 12, In]>,
    o: &Dm<m![Round, Vr]>,
    z: &Dm<m![Round, Vr]>,
    norm: &Norm,
    meanwhile: impl FnOnce(&mut Device),
) -> DmTensor<bf16, Chip, m![UGrp], m![User # 256], m![Out]> {
    let x = gate_and_norm(device, o, z, norm);
    let x = spread(device, &x, meanwhile);
    let mut pieces: Up<bf16, m![UGrp, User, Out % 12]> = DmTensor::new();
    project(device, weights, &x, &mut pieces, 0);
    project(device, weights, &x, &mut pieces, 1);
    let mut y: DmTensor<bf16, Chip, m![UGrp], m![User # 256], m![Out]> = DmTensor::new();
    pieces.view().to_dm_view(&mut device.tdma, y.view_mut());
    y
}
