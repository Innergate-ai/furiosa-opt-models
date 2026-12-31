//! NemoChonk (Mistral 5)'s second half of the recurrence's front for 16 users in one launch (innergate, 2026-12-29):
//! what `mistral5_gdp_flat::gdp_flat16` reads, from what `mistral5_gdp_front::gdp_front16` stores.
//!
//! Per head: q and k0, k1, k2 [128] to length 1 (`x / sqrt(sum x^2 + 1e-6)`), q also times 128^-0.5; `kq = k2 . q`;
//! `gate = exp(-exp(A_log) softplus(d + dt_bias))`; `beta = sigmoid(b)`. The values v and the output gate z only move.
//!
//! Where the host laid the 512 slices of 40 outputs (five blocks of 8): of a cluster's 256 slices, slice
//! `[Hh, Four, Quarter]` for the 12 heads holds a quarter (32 values) of q, k0, k1 or k2 in blocks 0 to 3 and in
//! block 4 the values `[v0 or v1, Vc]`, which its index within the head's 16 also counts. The last 64 slices
//! `[Hh / 4, 16]` hold v2 and z, `[v2 or z, Vc]`, of four heads in blocks 0 to 3; counted as `[Hh, Four]` they hold in
//! block 4 eight times the same output: d, b0, b1 or b2.
//!
//! The norms run with a user pair's round a slice; the switch then copies the results to the eight slices of `Vc`.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp_flat::{ChannelsAll, Four, KeysAll, Many, OutputAll};
use super::mistral5_gdp16::{Chip, Cl, Dm, Round, Two};
use furiosa_opt_std::prelude::*;

axes![Quarter = 4, Block = 5, Third = 4, Duo = 2, Eight = 8, Few = 5];

/// A round of a user pair a slice.
pub(super) type Sl = m![Two, Hh # 16, Round];
pub(super) type P<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type PVrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type One = m![1 # 8];

/// `mistral5_gdp_front::Activated` as the heads' slices see it.
pub type Heads = HbmTensor<f32, Chip, m![Hg, Hh # 16, Four, Quarter, Round, Two, Block, Vr]>;
/// The same bytes as the last 64 slices of a cluster see them.
pub type Rest = HbmTensor<f32, Chip, m![Hg, Third, Hh / 4 # 4, Duo, Vc, Round, Two, Hh % 4 # 5, Vr]>;
/// `mistral5_gdp_front::Plain` as the last 64 slices of a cluster see it: d, b0, b1, b2, eight times each.
pub type Scalars = HbmTensor<f32, Chip, m![Hg, Third, Hh # 16, Four, Round, Two, Eight]>;
/// 128 for q and 1 for the keys, eight times each.
pub type Scales = HbmTensor<f32, Chip, m![Hg, Two, Hh # 16, Round, Four, Eight]>;
/// `dt_bias` and `-exp(A_log)`, eight times each.
pub type Decays = HbmTensor<f32, Chip, m![Hg, Two, Hh # 16, Round, Duo, Eight]>;

fn one<E: M>(device: &mut Device, x: DmTensorView<'_, f32, Chip, Cl, Sl, E>) -> PVrf<One> {
    device.sub.begin(x).fetch::<m![1], One>().collect::<m![1], One>().to_vrf()
}

/// q, k0, k1, k2 at length 1, q also times 128^-0.5.
pub(super) fn normalise(device: &mut Device, x: &P<m![Four, Kd]>, scales: &P<m![Four, Eight]>) -> P<m![Four, Kd]> {
    let squares: P<m![Four, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Four, Kd / 8], m![Kd % 8]>()
        .collect::<m![Four, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Four, Kd / 4], m![Kd % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Kd, m![Four], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: eight equal values, read as one that every lane takes.
    let scales = unsafe { scales.view().reshape::<Chip, Cl, Sl, m![Four, 1 # 8]>() };
    let scales: PVrf<m![Four, 1 # 8]> =
        device.sub.begin(scales).fetch::<m![Four], One>().collect::<m![Four], One>().to_vrf();
    let grown: P<m![Four, 1 # 8]> = device
        .main
        .begin(squares.view())
        .fetch::<m![Four], One>()
        .collect::<m![Four], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scales)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    drop(scales);
    let inverse: PVrf<m![Four, 1 # 8]> = device
        .sub
        .begin(grown.view())
        .fetch::<m![Four], One>()
        .collect::<m![Four], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(x.view())
        .fetch::<m![Four, Kd / 8], m![Kd % 8]>()
        .collect::<m![Four, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Four, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Four, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

/// The scalars of a head in the order of `Many` from 3 on, eight times each: gate, beta0, beta1, beta2, kq.
pub(super) fn scalars(
    device: &mut Device,
    plain: &P<m![Four, Eight]>,
    decays: &P<m![Duo, Eight]>,
    scales: &P<m![Four, Eight]>,
    keys: &P<m![Four, Kd]>,
) -> P<m![Few, Vr]> {
    let mut out: P<m![Few, Vr]> = DmTensor::new();
    // SAFETY (both): an axis of eight equal values changes its name.
    let plain = unsafe { plain.view().reshape::<Chip, Cl, Sl, m![Four, Vr]>() };
    let ones = unsafe { scales.view().reshape::<Chip, Cl, Sl, m![Four, Vr]>() };
    let decays = unsafe { decays.view().reshape::<Chip, Cl, Sl, m![Duo, 1 # 8]>() };
    let bias = one(device, decays.tile::<m![Duo], 1, m![1 # 2, 1 # 8]>(0));
    let rate = one(device, decays.tile::<m![Duo], 1, m![1 # 2, 1 # 8]>(1));
    // softplus(x) = log(1 + exp(x)), an exponential or a logarithm a pass.
    let grown: P<m![Vr]> = device
        .main
        .begin(plain.tile::<m![Four], 1, m![1 # 4, Vr]>(0))
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    let soft: P<m![Vr]> = device
        .main
        .begin(grown.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit();
    device
        .main
        .begin(soft.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rate)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![Few], 1, m![1 #{!} 5, Vr]>(0));
    // The betas; SAFETY: three of `Four` take the names of three of `Few`.
    let betas = unsafe {
        plain.tile::<m![Four], 3, m![Four = 3 # 4, Vr]>(1).reshape::<Chip, Cl, Sl, m![Few = 3 # 4, Vr]>()
    };
    device
        .main
        .begin(betas)
        .fetch::<m![Few = 3], m![Vr]>()
        .collect::<m![Few = 3], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Few = 3, Vr / 4], m![Vr % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Few = 3], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![Few], 3, m![Few = 3 #{!} 5, Vr]>(1));
    // kq = k2 . q, then eight times.
    let q: PVrf<m![Kd]> = device
        .sub
        .begin(keys.view().tile::<m![Four], 1, m![1 # 4, Kd]>(0))
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf();
    let kq: P<One> = device
        .main
        .begin(keys.view().tile::<m![Four], 1, m![1 # 4, Kd]>(3))
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &q)
        .vector_intra_slice_reduce::<Kd, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let kq = one(device, kq.view());
    device
        .main
        .begin(ones.tile::<m![Four], 1, m![1 # 4, Vr]>(1))
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kq)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit_view(out.view_mut().tile::<m![Few], 1, m![1 #{!} 5, Vr]>(4));
    out
}

/// The second half of the recurrence's front for 16 users.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_prep16(
    device: &mut Device,
    heads: &Heads,
    rest: &Rest,
    plain: &Scalars,
    scales: &Scales,
    decays: &Decays,
    keys: &mut KeysAll,
    channels: &mut ChannelsAll,
    gate: &mut OutputAll,
) {
    let raw: P<m![Four, Quarter, Block = 4, Vr]> = heads
        .view()
        .tile::<m![Block], 4, m![Hg, Hh # 16, Four, Quarter, Round, Two, Block = 4 # 5, Vr]>(0)
        .to_dm(&mut device.tdma);
    // SAFETY: 128 values are 4 quarters of 4 blocks of 8 in order.
    let raw: P<m![Four, Kd]> = unsafe { raw.reshape() };
    let scales: P<m![Four, Eight]> = scales.to_dm(&mut device.tdma);
    let decays: P<m![Duo, Eight]> = decays.to_dm(&mut device.tdma);
    let plain: P<m![Four, Eight]> = plain
        .view()
        .tile::<m![Third], 1, m![Hg, 1 # 4, Hh # 16, Four, Round, Two, Eight]>(3)
        .to_dm(&mut device.tdma);
    let normed = normalise(device, &raw, &scales);
    let few = scalars(device, &plain, &decays, &scales, &normed);

    let mut all: Dm<m![Many, Round, Vr]> = DmTensor::new();
    // SAFETY: a head's 16 slices count [v0 or v1, Vc] as they count [Four, Quarter].
    let first = unsafe {
        heads
            .view()
            .tile::<m![Block], 1, m![Hg, Hh # 16, Four, Quarter, Round, Two, 1 # 5, Vr]>(4)
            .reshape::<Chip, m![Hg, Hh # 16, Many = 2, Vc, Round, Two, 1 # 5, Vr]>()
    };
    first.to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 2, m![Many = 2 #{!} 8, Round, Vr]>(0));
    let last = rest.view().tile::<m![Third], 1, m![Hg, 1 # 4, Hh / 4 # 4, Duo, Vc, Round, Two, Hh % 4 # 5, Vr]>(3);
    last.tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Round, Two, Hh % 4 # 5, Vr]>(0)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 1, m![1 #{!} 8, Round, Vr]>(2));
    let z: Dm<m![Round, Vr]> = last
        .tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Round, Two, Hh % 4 # 5, Vr]>(1)
        .to_dm(&mut device.tdma);

    let normed = to_heads(device, &normed, &few, &mut all);
    normed.view().to_hbm_view(&mut device.tdma, keys.view_mut());
    all.view().to_hbm_view(&mut device.tdma, channels.view_mut());
    z.view().to_hbm_view(&mut device.tdma, gate.view_mut());
}

/// The keys in the recurrence's slices, and the scalars into their places of `all`.
pub(super) fn to_heads(
    device: &mut Device,
    normed: &P<m![Four, Kd]>,
    few: &P<m![Few, Vr]>,
    all: &mut Dm<m![Many, Round, Vr]>,
) -> Dm<m![Four, Round, Kd]> {
    let normed: Dm<m![Four, Round, Kd]> = device
        .main
        .begin(normed.view())
        .fetch::<m![Four, Kd / 8], m![Kd % 8]>()
        .switch::<m![Two, Hh # 16, Vc], m![Four, Kd / 8, Round]>(SwitchConfig::Broadcast01 {
            slice1: 8,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Four, Kd / 8, Round], m![Kd % 8]>()
        .commit_trim::<m![Kd % 8]>()
        .commit();
    // SAFETY: the five take the names of five of `Many`.
    let few = unsafe { few.view().reshape::<Chip, Cl, Sl, m![Many = 5, Vr]>() };
    device
        .main
        .begin(few)
        .fetch::<m![Many = 5], m![Vr]>()
        .switch::<m![Two, Hh # 16, Vc], m![Many = 5, Round]>(SwitchConfig::Broadcast01 {
            slice1: 8,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Many = 5, Round], m![Vr]>()
        .commit_trim::<m![Vr]>()
        .commit_view(all.view_mut().tile::<m![Many], 5, m![Many = 5 #{!} 8, Round, Vr]>(3));
    normed
}
