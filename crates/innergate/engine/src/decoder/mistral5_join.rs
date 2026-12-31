//! NemoChonk (Mistral 5)'s end of a MoE block for 16 users in one launch (innergate, 2026-12-29): `z`, the sum of the
//! expert launches' partial sums; `x = bf16(z rsqrt(mean z^2 + 1e-5) norm)`; `u = bf16(x up^T + shared)`, with FP32 sums
//! and the shared expert's FP32 result.
//!
//! The partial sums meet over the 8 innermost slices; from there on a user's values lie in one slice, for the norm and
//! for the store, and only the up-projection spreads them: 256 slices with 12 outputs each, where the shared expert's result already lies. What moves between the two
//! goes from data memory to data memory, in pieces of 16 bytes or more.

use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Blk = 48, Latent = 768, UGrp = 2, User = 8, Hidden = 3072];

type Chip = m![1];
type One = m![1 # 8];
/// A user a slice, eight a cluster.
pub(super) type Rows<D, E> = DmTensor<D, Chip, m![UGrp], m![User # 256], E>;
/// 12 neighbouring outputs a slice, one cluster.
pub(super) type Up<D, E> = DmTensor<D, Chip, m![1 # 2], m![Hidden / 12], E>;

/// One expert launch's partial sums, `mistral5_experts::Partial`. 16 users pick up to 160 blocks, 64 a launch: three
/// launches at most; the host passes a tensor of zeros for a launch it does not need.
pub type Partial = HbmTensor<f32, Chip, m![Blk % 16, Latent % 256 / 8, UGrp, User, Latent / 256, Latent % 8]>;
/// The users' sums over all launches.
pub type Total = HbmTensor<f32, Chip, m![UGrp, User, Latent]>;
/// The norm's weights, once a user.
pub type Norm = HbmTensor<bf16, Chip, m![UGrp, User, Latent]>;
pub type UpWeights = HbmTensor<bf16, Chip, m![Hidden, Latent]>;
/// `mistral5_shared::RowsOut`.
pub type Shared = HbmTensor<f32, Chip, m![Hidden / 12, UGrp, Hidden % 12, User]>;
pub type Out = HbmTensor<bf16, Chip, m![UGrp, User, Hidden]>;

/// The users' sums over all places, a user a slice.
fn total(device: &mut Device, partials: [&Partial; 3]) -> Rows<f32, m![Latent]> {
    let mut parts: DmTensor<
        f32,
        Chip,
        m![UGrp],
        m![Latent % 256 / 8, Blk % 8],
        m![Blk / 8, User, Latent / 256, Latent % 8],
    > = DmTensor::new();
    partials[0].view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 16], 1, m![1 #{!} 3, Blk / 8 % 2, User, Latent / 256, Latent % 8]>(0),
    );
    partials[1].view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 16], 1, m![1 #{!} 3, Blk / 8 % 2, User, Latent / 256, Latent % 8]>(1),
    );
    partials[2].view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 16], 1, m![1 #{!} 3, Blk / 8 % 2, User, Latent / 256, Latent % 8]>(2),
    );
    let z: DmTensor<f32, Chip, m![UGrp], m![Latent % 256 / 8, User], m![Latent / 256, Latent % 8]> = device
        .main
        .begin(parts.view())
        .fetch::<m![User, Latent / 256, Blk / 8], m![Latent % 8]>()
        .collect::<m![User, Latent / 256, Blk / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![User, Latent / 256, Blk / 8, Latent % 8 / 4], m![Latent % 4]>()
        .vector_intra_slice_reduce::<Blk, m![User, Latent / 256, Latent % 8 / 4], m![Latent % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![User, Latent / 256], m![Latent % 8]>()
        .vector_inter_slice_reduce::<m![Latent % 256 / 8, User], m![Latent / 256]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();
    let mut rows: Rows<f32, m![Latent]> = DmTensor::new();
    z.view().to_dm_view(&mut device.tdma, rows.view_mut());
    rows
}

/// The RMSNorm, as `mistral5_wide::wide_read_rows16` does it.
pub(super) fn normalise(
    device: &mut Device,
    z: &Rows<f32, m![Latent]>,
    norm: &Rows<bf16, m![Latent]>,
) -> Rows<bf16, m![Latent]> {
    let mean: Rows<f32, One> = device
        .main
        .begin(z.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Latent / 4], m![Latent % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Latent, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(768.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: VrfTensor<f32, Chip, m![UGrp], m![User # 256], One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let norm: VrfTensor<f32, Chip, m![UGrp], m![User # 256], m![Latent]> = device
        .sub
        .begin(norm.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .to_vrf();
    device
        .main
        .begin(z.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Latent / 4], m![Latent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &norm)
        .vector_widen_concat::<m![Latent / 8], m![Latent % 8]>()
        .vector_final()
        .cast::<bf16, m![Latent % 8 # 16]>()
        .commit_trim::<m![Latent % 8]>()
        .commit()
}

/// Every user's row in all slices of a cluster.
pub(super) fn spread(device: &mut Device, x: &Rows<bf16, m![Latent]>) -> Up<bf16, m![UGrp, User, Latent]> {
    let mut pieces: DmTensor<
        bf16,
        Chip,
        m![1 # 2],
        m![UGrp, User, Latent / 16 % 16],
        m![Latent / 256, Latent % 16],
    > = DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, pieces.view_mut());
    device
        .main
        .begin(pieces.view())
        .fetch::<m![Latent / 256], m![Latent % 16]>()
        .switch::<m![Hidden / 12], m![Latent / 256, UGrp, User, Latent / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Latent / 256, UGrp, User, Latent / 16 % 16], m![Latent % 16]>()
        .commit_trim::<m![Latent % 16]>()
        .commit()
}

/// Eight users' up-projection plus the shared expert's result, rounded.
pub(super) fn project(
    device: &mut Device,
    weights: &Up<bf16, m![Hidden % 12, Latent]>,
    x: &Up<bf16, m![UGrp, User, Latent]>,
    shared: &Up<f32, m![UGrp, Hidden % 12, User]>,
    u: &mut Up<bf16, m![UGrp, User, Hidden % 12]>,
    group: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![1 # 2], m![Hidden / 12], m![User], m![Latent]> = device
        .sub
        .begin(x.view().tile::<m![UGrp], 1, m![1 # 2, User, Latent]>(group))
        .fetch::<m![User, Latent / 16], m![Latent % 16]>()
        .collect::<m![User, Latent / 16], m![Latent % 16]>()
        .to_trf();
    let shared: VrfTensor<f32, Chip, m![1 # 2], m![Hidden / 12], m![Hidden % 12, User]> = device
        .sub
        .begin(shared.view().tile::<m![UGrp], 1, m![1 # 2, Hidden % 12, User]>(group))
        .fetch::<m![Hidden % 12], m![User]>()
        .collect::<m![Hidden % 12], m![User]>()
        .to_vrf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Hidden % 12, Latent / 16], m![Latent % 16]>()
        .collect::<m![Hidden % 12, Latent / 16], m![Latent % 16]>()
        .contract_outer::<m![Hidden % 12, Latent / 32], m![Latent % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Hidden % 12]>()
        .contract_lane::<m![Hidden % 12], m![User]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 12, User / 4], m![User % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &shared)
        .vector_widen_concat::<m![Hidden % 12], m![User]>()
        .vector_final()
        .cast::<bf16, m![User # 16]>()
        .transpose::<m![Hidden % 12 / 4, User], m![Hidden % 4 # 16]>()
        .commit_trim::<m![Hidden % 4]>()
        .commit_view(u.view_mut().tile::<m![UGrp], 1, m![1 #{!} 2, User, Hidden % 12]>(group));
}

/// The end of a MoE block for 16 users.
#[device(chip = 1)]
pub fn join16(
    device: &mut Device,
    first: &Partial,
    second: &Partial,
    third: &Partial,
    norm: &Norm,
    up: &UpWeights,
    shared: &Shared,
    out: &mut Out,
) {
    let weights: Up<bf16, m![Hidden % 12, Latent]> = up.to_dm(&mut device.tdma);
    let z = total(device, [first, second, third]);
    let norm: Rows<bf16, m![Latent]> = norm.to_dm(&mut device.tdma);
    let x = normalise(device, &z, &norm);
    let x = spread(device, &x);
    let shared: Up<f32, m![UGrp, Hidden % 12, User]> = shared.to_dm(&mut device.tdma);
    let mut pieces: Up<bf16, m![UGrp, User, Hidden % 12]> = DmTensor::new();
    project(device, &weights, &x, &shared, &mut pieces, 0);
    project(device, &weights, &x, &shared, &mut pieces, 1);
    let mut u: Rows<bf16, m![Hidden]> = DmTensor::new();
    pieces.view().to_dm_view(&mut device.tdma, u.view_mut());
    u.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// [`join16`] from the users' whole sums, which two chips made together (`mistral5_meet`).
#[device(chip = 1)]
pub fn join_total16(
    device: &mut Device,
    z: &Total,
    norm: &Norm,
    up: &UpWeights,
    shared: &Shared,
    out: &mut Out,
) {
    let weights: Up<bf16, m![Hidden % 12, Latent]> = up.to_dm(&mut device.tdma);
    let z: Rows<f32, m![Latent]> = z.to_dm(&mut device.tdma);
    let norm: Rows<bf16, m![Latent]> = norm.to_dm(&mut device.tdma);
    let x = normalise(device, &z, &norm);
    let x = spread(device, &x);
    let shared: Up<f32, m![UGrp, Hidden % 12, User]> = shared.to_dm(&mut device.tdma);
    let mut pieces: Up<bf16, m![UGrp, User, Hidden % 12]> = DmTensor::new();
    project(device, &weights, &x, &shared, &mut pieces, 0);
    project(device, &weights, &x, &shared, &mut pieces, 1);
    let mut u: Rows<bf16, m![Hidden]> = DmTensor::new();
    pieces.view().to_dm_view(&mut device.tdma, u.view_mut());
    u.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// `join16` against the host's f64: the largest error over a row's root mean square, the values off by more than the
/// rounding, and the median microseconds of launches 2 to 10.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (blocks, latent, hidden, users) = (Blk::SIZE / 3, Latent::SIZE, Hidden::SIZE, UGrp::SIZE * User::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut uniform = |size: f32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        size * (((state >> 32) % 65536) as f32 / 32768.0 - 1.0)
    };
    let parts: Vec<Vec<f32>> =
        (0..3).map(|_| (0..blocks * latent * users).map(|_| uniform(1.0)).collect()).collect();
    let norm: Vec<bf16> = (0..latent).map(|_| bf16::from_f32(1.0 + uniform(0.5))).collect();
    let up: Vec<bf16> = (0..hidden * latent).map(|_| bf16::from_f32(uniform(0.02))).collect();
    let shared: Vec<f32> = (0..hidden * users).map(|_| uniform(0.5)).collect();
    let first: Partial = put(device, parts[0].clone()).await?;
    let second: Partial = put(device, parts[1].clone()).await?;
    let third: Partial = put(device, parts[2].clone()).await?;
    let norm_in: Norm = put(device, norm.repeat(users)).await?;
    let up_in: UpWeights = put(device, up.clone()).await?;
    let shared_in: Shared = put(device, shared.clone()).await?;
    let size = users * hidden * 2;
    let buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let mut out: Out = tensor(&buffer)?;
    let mut us = Vec::new();
    for n in 0..10 {
        let started = std::time::Instant::now();
        launch(join16, (&mut *device, &first, &second, &third, &norm_in, &up_in, &shared_in, &mut out))
            .await
            .map_err(other)?;
        if n >= 1 {
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
    }
    drop(out);
    let mut bytes = vec![0u8; size];
    buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
    let (parts, norm, up, shared) = (&parts, &norm, &up, &shared);
    let row = |u: usize| -> Vec<f64> {
        let z: Vec<f64> = (0..latent)
            .map(|o| {
                let at = |b: usize| (((b * 32 + o % 256 / 8) * users + u) * 3 + o / 256) * 8 + o % 8;
                parts.iter().map(|part| (0..blocks).map(|b| f64::from(part[at(b)])).sum::<f64>()).sum()
            })
            .collect();
        let inverse = 1.0 / (z.iter().map(|z| z * z).sum::<f64>() / latent as f64 + 1e-5).sqrt();
        let x: Vec<f64> = (z.iter().zip(norm))
            .map(|(z, w)| f64::from(bf16::from_f32((z * inverse * f64::from(w.to_f32())) as f32).to_f32()))
            .collect();
        (up.chunks_exact(latent).enumerate())
            .map(|(o, w)| {
                let sum: f64 = w.iter().zip(&x).map(|(w, x)| f64::from(w.to_f32()) * x).sum();
                sum + f64::from(shared[((o / 12 * 2 + u / 8) * 12 + o % 12) * 8 + u % 8])
            })
            .collect()
    };
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..users).map(|u| scope.spawn(move || row(u))).collect();
        threads.into_iter().map(|t| t.join().expect("a host row")).collect()
    });
    let (mut worst, mut off) = (0f64, 0f64);
    for (want, got) in want.iter().zip(bytes.chunks_exact(hidden * 2)) {
        let rms = (want.iter().map(|y| y * y).sum::<f64>() / hidden as f64).sqrt();
        for (want, got) in want.iter().zip(got.chunks_exact(2)) {
            let got = f64::from(bf16::from_bits(u16::from_le_bytes([got[0], got[1]])).to_f32());
            let error = (got - want).abs();
            // A NaN counts as wrong.
            off += f64::from(u8::from(!(error <= want.abs() / 256.0 + rms / 500.0)));
            worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
        }
    }
    us.sort_by(f64::total_cmp);
    Ok(vec![
        ("join largest error over rms".into(), worst),
        (format!("join values off (of {})", users * hidden), off),
        ("join16 us, median of launches 2 to 10".into(), us[us.len() / 2]),
    ])
}
