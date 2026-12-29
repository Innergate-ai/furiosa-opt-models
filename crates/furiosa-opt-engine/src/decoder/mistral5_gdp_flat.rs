//! NemoChonk's gated delta-product recurrence step, all 16 users in ONE round (innergate,
//! 2026-12-29). [`super::mistral5_gdp16::gdp_step16`] runs 8 rounds of two users; its schedule
//! shows a round is a chain of ~60 small passes that each carry only 8 or 1,024 values, so a
//! pass's fixed cost is paid 8 times. Here the 8 `Round`s ride one pass's TIME axis: a slice
//! holds its state as `Dm<m![Round, Kd, Vr]>` (32 KB), a key as `Dm<m![Round, Kd]>`, the channel
//! tensors as `Dm<m![Round, Vr]>`, each loaded by one `to_dm` of the whole HBM tensor. Every
//! helper takes the `Round` axis outermost in its time axis, so a pass carries all 8 rounds at
//! once and the launch is a single round.
//!
//! The arithmetic is exactly [`super::mistral5_gdp16::gdp_step16`]'s: the same operations in the
//! same order, FP32, so the results are bit-equal. The rounds are the 16 users' `u = 2r + t`
//! batched on the time axis (the `Two` side `t` stays a slice axis), and a round's three
//! sub-steps stay sequential because each reads the state the last left; the users never touch
//! each other's state, so batching them changes no value.
//!
//! The VRF holds 8 KB a slice and a key is 4 KB (`Vrf<m![Round, Kd]>`), so a key goes into the
//! VRF just before its use and drops after its last use; never two keys at once. The one state
//! store and the one output store sit at the end.

use super::mistral5_gdp::{Hg, Hh, Kd, Side, Vc, Vr};
use super::mistral5_gdp16::{Channels, Chip, Dm, KeyRows, Round, State, Two, Vrf};
use furiosa_opt_std::prelude::*;
use std::io;

/// The eight rounds' channel values into the VRF: `[Round, Vr]`.
pub(crate) fn vrf_channels(device: &mut Device, x: &Dm<m![Round, Vr]>) -> Vrf<m![Round, Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Round], m![Vr]>()
        .collect::<m![Round], m![Vr]>()
        .to_vrf()
}

/// The eight rounds' key into the VRF: `[Round, Kd]`, 4 KB a slice.
fn vrf_key(device: &mut Device, x: &Dm<m![Round, Kd]>) -> Vrf<m![Round, Kd]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Round, Kd / 8], m![Kd % 8]>()
        .collect::<m![Round, Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// `S^T x` of every round's 8 channels: sum over the key axis of `S[r, k, c] x[r, k]`, reducing
/// only `Kd` and leaving `[Round, Vr]`.
pub(crate) fn state_dot(
    device: &mut Device,
    s: &Dm<m![Round, Kd, Vr]>,
    x: &Vrf<m![Round, Kd]>,
) -> Dm<m![Round, Vr]> {
    device
        .main
        .begin(s.view())
        .fetch::<m![Round, Kd], m![Vr]>()
        .collect::<m![Round, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Kd, m![Round, Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Round], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x op y` over every round's 8 channels: `[Round, Vr]`.
fn channels(
    device: &mut Device,
    x: &Dm<m![Round, Vr]>,
    op: FpBinaryOp,
    y: &Vrf<m![Round, Vr]>,
) -> Dm<m![Round, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Round], m![Vr]>()
        .collect::<m![Round], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![Round], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x[k, c] y[c]` over every round's `[Kd, Vr]`.
fn by_channel(
    device: &mut Device,
    x: &Dm<m![Round, Kd, Vr]>,
    y: &Vrf<m![Round, Vr]>,
) -> Dm<m![Round, Kd, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Round, Kd], m![Vr]>()
        .collect::<m![Round, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
        .vector_widen_concat::<m![Round, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x + y` over every round's `[Kd, Vr]`.
pub(crate) fn sum(
    device: &mut Device,
    x: &Dm<m![Round, Kd, Vr]>,
    y: &Dm<m![Round, Kd, Vr]>,
) -> Dm<m![Round, Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Round, Kd, Side], m![Vr]>()
        .collect::<m![Round, Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Round, Kd]>()
        .vector_narrow_split::<m![Round, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Round, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `k (x) delta`: delta read again for every key channel, times k, over `[Round, Kd, Vr]`.
pub(crate) fn outer(
    device: &mut Device,
    delta: &Dm<m![Round, Vr]>,
    k: &Vrf<m![Round, Kd]>,
) -> Dm<m![Round, Kd, Vr]> {
    device
        .main
        .begin(delta.view())
        .fetch::<m![Round, Kd], m![Vr]>()
        .collect::<m![Round, Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Round, Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), k)
        .vector_widen_concat::<m![Round, Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// One token of each of the 16 users in one round: the whole state, keys and channel tensors load
/// into DM, the three sub-steps run with each round on the time axis, and the one state store and
/// the one output store sit at the end. User `u = 2r + t` updates the slots `[r, t]` of `state` in
/// place; every value is computed by [`super::mistral5_gdp16::gdp_step16`]'s own operations in its
/// own order, so the bits match.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_flat16(
    device: &mut Device,
    state: &mut State,
    query: &KeyRows,
    keys: (&KeyRows, &KeyRows, &KeyRows),
    values: (&Channels, &Channels, &Channels),
    gate: &Channels,
    betas: (&Channels, &Channels, &Channels),
    kq: &Channels,
    output: &mut Channels,
) {
    // The state first, then the small loads beside it: every tensor whole in DM, no tiles.
    let mut s: Dm<m![Round, Kd, Vr]> = state.to_dm(&mut device.tdma);
    let q: Dm<m![Round, Kd]> = query.to_dm(&mut device.tdma);
    let k0: Dm<m![Round, Kd]> = keys.0.to_dm(&mut device.tdma);
    let k1: Dm<m![Round, Kd]> = keys.1.to_dm(&mut device.tdma);
    let k2: Dm<m![Round, Kd]> = keys.2.to_dm(&mut device.tdma);
    let v0: Dm<m![Round, Vr]> = values.0.to_dm(&mut device.tdma);
    let v1: Dm<m![Round, Vr]> = values.1.to_dm(&mut device.tdma);
    let v2: Dm<m![Round, Vr]> = values.2.to_dm(&mut device.tdma);
    let g_dm: Dm<m![Round, Vr]> = gate.to_dm(&mut device.tdma);
    let b0_dm: Dm<m![Round, Vr]> = betas.0.to_dm(&mut device.tdma);
    let b1_dm: Dm<m![Round, Vr]> = betas.1.to_dm(&mut device.tdma);
    let b2_dm: Dm<m![Round, Vr]> = betas.2.to_dm(&mut device.tdma);
    let kq_dm: Dm<m![Round, Vr]> = kq.to_dm(&mut device.tdma);

    // The small channel operands into the VRF; they stay for the whole recurrence.
    let g = vrf_channels(device, &g_dm);
    let b0 = vrf_channels(device, &b0_dm);
    let b1 = vrf_channels(device, &b1_dm);
    let b2 = vrf_channels(device, &b2_dm);
    let kq = vrf_channels(device, &kq_dm);

    // j = 0: delta0 = beta0 (v0 - gate S^T k0); S = gate S + k0 (x) delta0.
    {
        let k0 = vrf_key(device, &k0);
        let sk = state_dot(device, &s, &k0);
        let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
        let gsk = vrf_channels(device, &gsk);
        let residual = channels(device, &v0, FpBinaryOp::SubF, &gsk);
        let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b0);
        let decayed = by_channel(device, &s, &g);
        let rank_one = outer(device, &delta, &k0);
        s = sum(device, &decayed, &rank_one);
    }

    // j = 1: delta1 = beta1 (v1 - S^T k1); S = S + k1 (x) delta1.
    {
        let k1 = vrf_key(device, &k1);
        let sk = state_dot(device, &s, &k1);
        let sk = vrf_channels(device, &sk);
        let residual = channels(device, &v1, FpBinaryOp::SubF, &sk);
        let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b1);
        let rank_one = outer(device, &delta, &k1);
        s = sum(device, &s, &rank_one);
    }

    // j = 2: o = S^T q + kq delta2 with delta2 = beta2 (v2 - S^T k2); S = S + k2 (x) delta2.
    // The two dot products read the same state and touch nothing else, so `q`'s comes first and
    // `q` drops before `k2` (which its last use, the rank one, still needs) loads: one key a time.
    let sq = {
        let q = vrf_key(device, &q);
        state_dot(device, &s, &q)
    };
    let k2 = vrf_key(device, &k2);
    let sk = state_dot(device, &s, &k2);
    let sk = vrf_channels(device, &sk);
    let residual = channels(device, &v2, FpBinaryOp::SubF, &sk);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b2);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = channels(device, &sq, FpBinaryOp::AddF, &dkq);
    let rank_one = outer(device, &delta, &k2);
    s = sum(device, &s, &rank_one);
    drop(k2);

    // The one state store and the one output store, at the end.
    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
    o.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

/// One of the 16 users' state tensors uploaded to HBM, as [`super::mistral5_gdp16`]'s checks do.
async fn put16_state(device: &mut Device, vals: Vec<f32>) -> io::Result<State> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Kd, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One of the 16 users' key-row tensors uploaded to HBM.
async fn put16_key(device: &mut Device, vals: Vec<f32>) -> io::Result<KeyRows> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Kd]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// One of the 16 users' channel tensors uploaded to HBM.
async fn put16_chan(device: &mut Device, vals: Vec<f32>) -> io::Result<Channels> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    HostTensor::<f32, m![Round, Two, Hg, Hh, Vc, Vr]>::from_vec(vals)
        .to_hbm::<Chip, m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)
}

/// [`super::mistral5_gdp16::gdp_step16`] against [`gdp_flat16`] on copies of the same 16 users'
/// random tokens: the count of the state's and of the output's values whose bits differ (zero, the
/// arithmetic being the same), then the microseconds a second launch of each takes. Run on the
/// chip; a person judges the numbers, there are no thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
    let nuser = Round::SIZE * Two::SIZE;
    let n_state = nh * nvc * nkd * nvr;
    let n_key = nh * nvc * nkd;
    let n_chan = nh * nvc * nvr;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    macro_rules! unit {
        () => {{
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        }};
    }

    // Every user's own numbers, drawn from one continuing stream, so no two users share a value.
    let mut state_vec = vec![vec![0f32; n_state]; nuser];
    let mut key_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_key], vec![0f32; n_key], vec![0f32; n_key]])
        .collect();
    let mut query_vec = vec![vec![0f32; n_key]; nuser];
    let mut val_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_chan], vec![0f32; n_chan], vec![0f32; n_chan]])
        .collect();
    let mut gate_vec = vec![vec![0f32; n_chan]; nuser];
    let mut beta_arr: Vec<[Vec<f32>; 3]> = (0..nuser)
        .map(|_| [vec![0f32; n_chan], vec![0f32; n_chan], vec![0f32; n_chan]])
        .collect();
    let mut kq_vec = vec![vec![0f32; n_chan]; nuser];

    for u in 0..nuser {
        // The state in [-0.5, 0.5].
        for x in state_vec[u].iter_mut() {
            *x = 0.5 * (2.0 * unit!() - 1.0);
        }
        for h in 0..nh {
            // The three keys, random then L2-normalized per head, replicated over the value chunks.
            for j in 0..3usize {
                let raw: Vec<f64> = (0..nkd).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
                let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                for k in 0..nkd {
                    let kv = (raw[k] / norm) as f32;
                    for ci in 0..nvc {
                        key_arr[u][j][(h * nvc + ci) * nkd + k] = kv;
                    }
                }
            }
            // q random, L2-normalized, times 128^-0.5.
            let raw: Vec<f64> = (0..nkd).map(|_| 2.0 * (unit!() as f64) - 1.0).collect();
            let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
            let scale = 1.0 / (nkd as f64).sqrt();
            for k in 0..nkd {
                let qv = (raw[k] / norm * scale) as f32;
                for ci in 0..nvc {
                    query_vec[u][(h * nvc + ci) * nkd + k] = qv;
                }
            }
            // The three values in [-1, 1].
            for j in 0..3usize {
                for ci in 0..nvc {
                    for ri in 0..nvr {
                        val_arr[u][j][(h * nvc + ci) * nvr + ri] =
                            (2.0 * (unit!() as f64) - 1.0) as f32;
                    }
                }
            }
            // The gate in [0.5, 1.0], the betas in [0, 1], each the head's in all 8.
            let gate_h = (0.75 + 0.25 * (2.0 * (unit!() as f64) - 1.0)) as f32;
            for ci in 0..nvc {
                for ri in 0..nvr {
                    gate_vec[u][(h * nvc + ci) * nvr + ri] = gate_h;
                }
            }
            for j in 0..3usize {
                let beta_j = unit!() as f64;
                for ci in 0..nvc {
                    for ri in 0..nvr {
                        beta_arr[u][j][(h * nvc + ci) * nvr + ri] = beta_j as f32;
                    }
                }
            }
            // kq = k2 . q on the host, the head's in all 8.
            let kq_h: f64 = (0..nkd)
                .map(|k| {
                    key_arr[u][2][(h * nvc) * nkd + k] as f64 * query_vec[u][(h * nvc) * nkd + k]
                        as f64
                })
                .sum();
            for ci in 0..nvc {
                for ri in 0..nvr {
                    kq_vec[u][(h * nvc + ci) * nvr + ri] = kq_h as f32;
                }
            }
        }
    }

    // The 16 users' tensors, the users in order: `[Round, Two, ...]`'s wire order is user `u =
    // 2r + t`'s own `[Hg, Hh, Vc, ...]` block in turn.
    let state16 = |vals: &Vec<Vec<f32>>| -> Vec<f32> {
        let mut out = vec![0f32; nuser * vals[0].len()];
        for (u, v) in vals.iter().enumerate() {
            out[u * vals[0].len()..(u + 1) * vals[0].len()].copy_from_slice(v);
        }
        out
    };
    let state16_vec = state16(&state_vec);
    let query16_vec = state16(&query_vec);
    let k016_vec = state16(&key_arr.iter().map(|k| k[0].clone()).collect::<Vec<_>>());
    let k116_vec = state16(&key_arr.iter().map(|k| k[1].clone()).collect::<Vec<_>>());
    let k216_vec = state16(&key_arr.iter().map(|k| k[2].clone()).collect::<Vec<_>>());
    let v016_vec = state16(&val_arr.iter().map(|v| v[0].clone()).collect::<Vec<_>>());
    let v116_vec = state16(&val_arr.iter().map(|v| v[1].clone()).collect::<Vec<_>>());
    let v216_vec = state16(&val_arr.iter().map(|v| v[2].clone()).collect::<Vec<_>>());
    let gate16_vec = state16(&gate_vec);
    let b016_vec = state16(&beta_arr.iter().map(|b| b[0].clone()).collect::<Vec<_>>());
    let b116_vec = state16(&beta_arr.iter().map(|b| b[1].clone()).collect::<Vec<_>>());
    let b216_vec = state16(&beta_arr.iter().map(|b| b[2].clone()).collect::<Vec<_>>());
    let kq16_vec = state16(&kq_vec);

    // The read-only tensors are shared; the state and the output get a copy each, since both
    // launches update them in place.
    let mut state_a: State = put16_state(device, state16_vec.clone()).await?;
    let mut state_b: State = put16_state(device, state16_vec).await?;
    let mut o_a: Channels = put16_chan(device, vec![0f32; nuser * n_chan]).await?;
    let mut o_b: Channels = put16_chan(device, vec![0f32; nuser * n_chan]).await?;
    let query_t: KeyRows = put16_key(device, query16_vec).await?;
    let k0_t: KeyRows = put16_key(device, k016_vec).await?;
    let k1_t: KeyRows = put16_key(device, k116_vec).await?;
    let k2_t: KeyRows = put16_key(device, k216_vec).await?;
    let v0_t: Channels = put16_chan(device, v016_vec).await?;
    let v1_t: Channels = put16_chan(device, v116_vec).await?;
    let v2_t: Channels = put16_chan(device, v216_vec).await?;
    let gate_t: Channels = put16_chan(device, gate16_vec).await?;
    let b0_t: Channels = put16_chan(device, b016_vec).await?;
    let b1_t: Channels = put16_chan(device, b116_vec).await?;
    let b2_t: Channels = put16_chan(device, b216_vec).await?;
    let kq_t: Channels = put16_chan(device, kq16_vec).await?;

    // The first launch of each, on its own copy of the state.
    launch(
        super::mistral5_gdp16::gdp_step16,
        (
            &mut *device,
            &mut state_a,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_a,
        ),
    )
    .await
    .map_err(other)?;
    launch(
        gdp_flat16,
        (
            &mut *device,
            &mut state_b,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_b,
        ),
    )
    .await
    .map_err(other)?;

    let state_a_out = state_a
        .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let state_b_out = state_b
        .to_host::<m![Round, Two, Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o_a_out = o_a
        .to_host::<m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let o_b_out = o_b
        .to_host::<m![Round, Two, Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    // The bits of the state and of the output the two launches leave.
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .zip(b.iter().map(|x| x.to_bits()))
            .filter(|&(x, y)| x != y)
            .count()
    };
    let state_differ = differ(&state_a_out, &state_b_out);
    let o_differ = differ(&o_a_out, &o_b_out);

    // The microseconds of a second launch of each.
    let t0 = Instant::now();
    launch(
        super::mistral5_gdp16::gdp_step16,
        (
            &mut *device,
            &mut state_a,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_a,
        ),
    )
    .await
    .map_err(other)?;
    let step16_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    launch(
        gdp_flat16,
        (
            &mut *device,
            &mut state_b,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
            &mut o_b,
        ),
    )
    .await
    .map_err(other)?;
    let flat16_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(vec![
        (
            format!("state differ of {}", nuser * n_state),
            state_differ as f64,
        ),
        (
            format!("output differ of {}", nuser * n_chan),
            o_differ as f64,
        ),
        ("step16.us".to_string(), step16_us),
        ("flat16.us".to_string(), flat16_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed; the state's and the output's bits
    /// must not differ at all.
    #[test]
    fn mistral5_gdp_flat_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            let mut differ = 0f64;
            for (name, value) in check(&mut device).await? {
                println!("{name}: {value:.6e}");
                if name.contains("differ") {
                    differ += value;
                }
            }
            assert_eq!(differ, 0.0, "the state's or the output's bits differ");
            Ok(())
        })
    }
}