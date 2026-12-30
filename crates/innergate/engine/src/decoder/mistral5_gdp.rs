//! NemoChonk (Mistral 5)'s gated delta-product recurrence, one token of one user a launch
//! (innergate, 2026-12-24). The host supplies the token's normalized and scaled q, the three
//! normalized keys, the three values, the decay `gate = exp(g)`, the three betas and `kq = k2 . q`,
//! already in this kernel's layout; the state stays FP32.
//!
//! Per head (24, state `S` [128 key, 64 value]) the token runs three sub-steps:
//! `j=0: sk = S^T k0, delta0 = beta0 (v0 - gate sk), S = gate S + k0 (x) delta0`;
//! `j=1: sk = S^T k1, delta1 = beta1 (v1 - sk), S = S + k1 (x) delta1`;
//! `j=2: sk = S^T k2, sq = S^T q, delta2 = beta2 (v2 - sk), o = sq + kq delta2, S = S + k2 (x) delta2`.
//! `o` uses `S` before the last update plus `kq delta2`, which is `S_after^T q`.
//!
//! Layout: cluster = the head group within its 12 (`h / 12`, two clusters), slice = (head within
//! its cluster `h % 12`, value chunk `vc`), 8 value channels a slice; a slice holds
//! `S[:, its 8 channels]` as [128 key, 8 value] FP32 (4 KB). 96 of each cluster's 256 slices are
//! used, the rest top padding. The dot products reduce over the key axis in time, leaving the 8
//! channels in the packet.

use furiosa_opt_std::prelude::*;
use std::io;

axes![
    Hg = 2,
    Hh = 12,
    Vc = 8,
    Kd = 128,
    Vr = 8,
    Side = 2
];

pub(crate) type Chip = m![1];
/// The head group, `h / 12`: two clusters. Two axes, since the compiler (g7c347e1a) cannot split one of 24 over a cluster and slices.
pub(crate) type Cl = m![Hg];
/// (Head within its cluster, value chunk): `h % 12` and `vc`, 96 a cluster, padded to 256.
pub(crate) type Sl = m![(Hh, Vc) # 256];
pub(crate) type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
pub(crate) type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
/// The state, every slice's [Kd, Vr] in turn.
pub type State = HbmTensor<f32, Chip, m![Hg, Hh, Vc, Kd, Vr]>;
/// A key-length vector per slice: the slice's head's Kd values, replicated over the value chunks.
pub type KeyRows = HbmTensor<f32, Chip, m![Hg, Hh, Vc, Kd]>;
/// Eight values per slice: the slice's 8 channels, or a head scalar held in all 8.
pub type Channels = HbmTensor<f32, Chip, m![Hg, Hh, Vc, Vr]>;

pub(crate) fn vrf_channels(device: &mut Device, x: &Dm<m![Vr]>) -> Vrf<m![Vr]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .to_vrf()
}

fn vrf_key(device: &mut Device, x: &Dm<m![Kd]>) -> Vrf<m![Kd]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Kd / 8], m![Kd % 8]>()
        .collect::<m![Kd / 8], m![Kd % 8]>()
        .to_vrf()
}

/// `S^T x` of each slice's 8 channels: sum over the key axis of `S[k, c] x[k]`.
pub(crate) fn state_dot(device: &mut Device, s: &Dm<m![Kd, Vr]>, x: &Vrf<m![Kd]>) -> Dm<m![Vr]> {
    device
        .main
        .begin(s.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), x)
        .vector_intra_slice_reduce::<Kd, m![Vr / 4], m![Vr % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x op y` over a slice's 8 channels.
fn channels(device: &mut Device, x: &Dm<m![Vr]>, op: FpBinaryOp, y: &Vrf<m![Vr]>) -> Dm<m![Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![1], m![Vr]>()
        .collect::<m![1], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(op, y)
        .vector_widen_concat::<m![1], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x[k, c] y[c]` over a slice's [Kd, Vr].
fn by_channel(device: &mut Device, x: &Dm<m![Kd, Vr]>, y: &Vrf<m![Vr]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `x + y` over a slice's [Kd, Vr].
pub(crate) fn sum(device: &mut Device, x: &Dm<m![Kd, Vr]>, y: &Dm<m![Kd, Vr]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin_interleaved::<Side, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Kd, Side], m![Vr]>()
        .collect::<m![Kd, Side], m![Vr]>()
        .vector_init()
        .vector_intra_slice_unzip::<Side, m![Kd]>()
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// `k (x) delta`: delta read again for every key channel, times k.
pub(crate) fn outer(device: &mut Device, delta: &Dm<m![Vr]>, k: &Vrf<m![Kd]>) -> Dm<m![Kd, Vr]> {
    device
        .main
        .begin(delta.view())
        .fetch::<m![Kd], m![Vr]>()
        .collect::<m![Kd], m![Vr]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Kd, Vr / 4], m![Vr % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), k)
        .vector_widen_concat::<m![Kd], m![Vr]>()
        .vector_final()
        .commit_trim::<m![Vr]>()
        .commit()
}

/// One token's three sub-steps: updates `state` in place, returns `o` per slice's 8 channels.
/// `query` and `keys` per slice hold the head's scaled q and normalized k repeated over the 8
/// value chunks; `values` the slice's 8 channels; `gate`, `betas` and `kq` the head's value in all
/// 8.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_step(
    device: &mut Device,
    state: &mut State,
    query: &KeyRows,
    keys: (&KeyRows, &KeyRows, &KeyRows),
    values: (&Channels, &Channels, &Channels),
    gate: &Channels,
    betas: (&Channels, &Channels, &Channels),
    kq: &Channels,
) -> Channels {
    let s: Dm<m![Kd, Vr]> = state.to_dm(&mut device.tdma);
    let q: Dm<m![Kd]> = query.to_dm(&mut device.tdma);
    let k0: Dm<m![Kd]> = keys.0.to_dm(&mut device.tdma);
    let k1: Dm<m![Kd]> = keys.1.to_dm(&mut device.tdma);
    let k2: Dm<m![Kd]> = keys.2.to_dm(&mut device.tdma);
    let v0: Dm<m![Vr]> = values.0.to_dm(&mut device.tdma);
    let v1: Dm<m![Vr]> = values.1.to_dm(&mut device.tdma);
    let v2: Dm<m![Vr]> = values.2.to_dm(&mut device.tdma);
    let g: Dm<m![Vr]> = gate.to_dm(&mut device.tdma);
    let b0: Dm<m![Vr]> = betas.0.to_dm(&mut device.tdma);
    let b1: Dm<m![Vr]> = betas.1.to_dm(&mut device.tdma);
    let b2: Dm<m![Vr]> = betas.2.to_dm(&mut device.tdma);
    let kq: Dm<m![Vr]> = kq.to_dm(&mut device.tdma);
    let q = vrf_key(device, &q);
    let k0 = vrf_key(device, &k0);
    let k1 = vrf_key(device, &k1);
    let k2 = vrf_key(device, &k2);
    let g = vrf_channels(device, &g);
    let b0 = vrf_channels(device, &b0);
    let b1 = vrf_channels(device, &b1);
    let b2 = vrf_channels(device, &b2);
    let kq = vrf_channels(device, &kq);

    // j = 0: delta0 = beta0 (v0 - gate S^T k0); S = gate S + k0 (x) delta0.
    let sk = state_dot(device, &s, &k0);
    let gsk = channels(device, &sk, FpBinaryOp::MulF(FpMulAlu::Mul0), &g);
    let gsk = vrf_channels(device, &gsk);
    let residual = channels(device, &v0, FpBinaryOp::SubF, &gsk);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b0);
    let decayed = by_channel(device, &s, &g);
    let rank_one = outer(device, &delta, &k0);
    let s = sum(device, &decayed, &rank_one);

    // j = 1: delta1 = beta1 (v1 - S^T k1); S = S + k1 (x) delta1.
    let sk = state_dot(device, &s, &k1);
    let sk = vrf_channels(device, &sk);
    let residual = channels(device, &v1, FpBinaryOp::SubF, &sk);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b1);
    let rank_one = outer(device, &delta, &k1);
    let s = sum(device, &s, &rank_one);

    // j = 2: o = S^T q + kq delta2 with delta2 = beta2 (v2 - S^T k2); S = S + k2 (x) delta2.
    let sk = state_dot(device, &s, &k2);
    let sk = vrf_channels(device, &sk);
    let sq = state_dot(device, &s, &q);
    let residual = channels(device, &v2, FpBinaryOp::SubF, &sk);
    let delta = channels(device, &residual, FpBinaryOp::MulF(FpMulAlu::Mul0), &b2);
    let dkq = channels(device, &delta, FpBinaryOp::MulF(FpMulAlu::Mul0), &kq);
    let dkq = vrf_channels(device, &dkq);
    let o = channels(device, &sq, FpBinaryOp::AddF, &dkq);
    let rank_one = outer(device, &delta, &k2);
    let s = sum(device, &s, &rank_one);

    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
    o.to_hbm(&mut device.tdma)
}

/// [`gdp_step`] against an f64 reference over one user's random token: (name, value) pairs of
/// agreement on the output and the state, then the microseconds a second launch takes. Run on the
/// chip; a person judges the numbers, there are no thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let nh = Hg::SIZE * Hh::SIZE;
    let nvc = Vc::SIZE;
    let nkd = Kd::SIZE;
    let nvr = Vr::SIZE;
    let nv = nvc * nvr;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    macro_rules! unit {
        () => {{
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        }};
    }

    let mut state_vec = vec![0f32; nh * nvc * nkd * nvr];
    let mut key_arr = [
        vec![0f32; nh * nvc * nkd],
        vec![0f32; nh * nvc * nkd],
        vec![0f32; nh * nvc * nkd],
    ];
    let mut query_vec = vec![0f32; nh * nvc * nkd];
    let mut val_arr = [
        vec![0f32; nh * nvc * nvr],
        vec![0f32; nh * nvc * nvr],
        vec![0f32; nh * nvc * nvr],
    ];
    let mut gate_vec = vec![0f32; nh * nvc * nvr];
    let mut beta_arr = [
        vec![0f32; nh * nvc * nvr],
        vec![0f32; nh * nvc * nvr],
        vec![0f32; nh * nvc * nvr],
    ];
    let mut kq_vec = vec![0f32; nh * nvc * nvr];

    // The state in [-0.5, 0.5].
    for x in state_vec.iter_mut() {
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
                    key_arr[j][(h * nvc + ci) * nkd + k] = kv;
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
                query_vec[(h * nvc + ci) * nkd + k] = qv;
            }
        }
        // The three values in [-1, 1].
        for j in 0..3usize {
            for ci in 0..nvc {
                for ri in 0..nvr {
                    val_arr[j][(h * nvc + ci) * nvr + ri] = (2.0 * (unit!() as f64) - 1.0) as f32;
                }
            }
        }
        // The gate in [0.5, 1.0], the betas in [0, 1], each the head's in all 8.
        let gate_h = (0.75 + 0.25 * (2.0 * (unit!() as f64) - 1.0)) as f32;
        for ci in 0..nvc {
            for ri in 0..nvr {
                gate_vec[(h * nvc + ci) * nvr + ri] = gate_h;
            }
        }
        for j in 0..3usize {
            let beta_j = unit!() as f64;
            for ci in 0..nvc {
                for ri in 0..nvr {
                    beta_arr[j][(h * nvc + ci) * nvr + ri] = beta_j as f32;
                }
            }
        }
        // kq = k2 . q on the host, the head's in all 8.
        let kq_h: f64 = (0..nkd)
            .map(|k| {
                key_arr[2][(h * nvc) * nkd + k] as f64 * query_vec[(h * nvc) * nkd + k] as f64
            })
            .sum();
        for ci in 0..nvc {
            for ri in 0..nvr {
                kq_vec[(h * nvc + ci) * nvr + ri] = kq_h as f32;
            }
        }
    }

    // The f64 reference over the same inputs, per head.
    let mut o_ref: Vec<Vec<f64>> = (0..nh).map(|_| vec![0f64; nv]).collect();
    let mut s_ref: Vec<Vec<Vec<f64>>> = (0..nh)
        .map(|_| (0..nkd).map(|_| vec![0f64; nv]).collect())
        .collect();
    for h in 0..nh {
        let mut s_h: Vec<Vec<f64>> = (0..nkd).map(|_| vec![0f64; nv]).collect();
        for k in 0..nkd {
            for c in 0..nv {
                s_h[k][c] = state_vec[((h * nvc + c / nvr) * nkd + k) * nvr + c % nvr] as f64;
            }
        }
        let k0: Vec<f64> = (0..nkd).map(|k| key_arr[0][(h * nvc) * nkd + k] as f64).collect();
        let k1: Vec<f64> = (0..nkd).map(|k| key_arr[1][(h * nvc) * nkd + k] as f64).collect();
        let k2: Vec<f64> = (0..nkd).map(|k| key_arr[2][(h * nvc) * nkd + k] as f64).collect();
        let q: Vec<f64> = (0..nkd).map(|k| query_vec[(h * nvc) * nkd + k] as f64).collect();
        let v0: Vec<f64> = (0..nv)
            .map(|c| val_arr[0][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
            .collect();
        let v1: Vec<f64> = (0..nv)
            .map(|c| val_arr[1][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
            .collect();
        let v2: Vec<f64> = (0..nv)
            .map(|c| val_arr[2][(h * nvc + c / nvr) * nvr + c % nvr] as f64)
            .collect();
        let gate = gate_vec[(h * nvc) * nvr] as f64;
        let beta0 = beta_arr[0][(h * nvc) * nvr] as f64;
        let beta1 = beta_arr[1][(h * nvc) * nvr] as f64;
        let beta2 = beta_arr[2][(h * nvc) * nvr] as f64;
        let kq_h = kq_vec[(h * nvc) * nvr] as f64;

        let sk0: Vec<f64> = (0..nv)
            .map(|c| (0..nkd).map(|k| s_h[k][c] * k0[k]).sum::<f64>())
            .collect();
        let delta0: Vec<f64> = (0..nv).map(|c| beta0 * (v0[c] - gate * sk0[c])).collect();
        for k in 0..nkd {
            for c in 0..nv {
                s_h[k][c] = gate * s_h[k][c] + k0[k] * delta0[c];
            }
        }
        let sk1: Vec<f64> = (0..nv)
            .map(|c| (0..nkd).map(|k| s_h[k][c] * k1[k]).sum::<f64>())
            .collect();
        let delta1: Vec<f64> = (0..nv).map(|c| beta1 * (v1[c] - sk1[c])).collect();
        for k in 0..nkd {
            for c in 0..nv {
                s_h[k][c] += k1[k] * delta1[c];
            }
        }
        let sk2: Vec<f64> = (0..nv)
            .map(|c| (0..nkd).map(|k| s_h[k][c] * k2[k]).sum::<f64>())
            .collect();
        let sq: Vec<f64> = (0..nv)
            .map(|c| (0..nkd).map(|k| s_h[k][c] * q[k]).sum::<f64>())
            .collect();
        let delta2: Vec<f64> = (0..nv).map(|c| beta2 * (v2[c] - sk2[c])).collect();
        for c in 0..nv {
            o_ref[h][c] = sq[c] + kq_h * delta2[c];
        }
        for k in 0..nkd {
            for c in 0..nv {
                s_h[k][c] += k2[k] * delta2[c];
            }
        }
        s_ref[h] = s_h;
    }

    let [k0_vec, k1_vec, k2_vec] = key_arr;
    let [v0_vec, v1_vec, v2_vec] = val_arr;
    let [b0_vec, b1_vec, b2_vec] = beta_arr;

    let mut state_t: State = HostTensor::<f32, m![Hg, Hh, Vc, Kd, Vr]>::from_vec(state_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let query_t: KeyRows = HostTensor::<f32, m![Hg, Hh, Vc, Kd]>::from_vec(query_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let k0_t: KeyRows = HostTensor::<f32, m![Hg, Hh, Vc, Kd]>::from_vec(k0_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let k1_t: KeyRows = HostTensor::<f32, m![Hg, Hh, Vc, Kd]>::from_vec(k1_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let k2_t: KeyRows = HostTensor::<f32, m![Hg, Hh, Vc, Kd]>::from_vec(k2_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Kd]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let v0_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(v0_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let v1_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(v1_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let v2_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(v2_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let gate_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(gate_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let b0_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(b0_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let b1_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(b1_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let b2_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(b2_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;
    let kq_t: Channels = HostTensor::<f32, m![Hg, Hh, Vc, Vr]>::from_vec(kq_vec)
        .to_hbm::<Chip, m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?;

    let o_t: Channels = launch(
        gdp_step,
        (
            &mut *device,
            &mut state_t,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
        ),
    )
    .await
    .map_err(other)?;

    let o_vec = o_t
        .to_host::<m![Hg, Hh, Vc, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let state_out = state_t
        .to_host::<m![Hg, Hh, Vc, Kd, Vr]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();

    let mut o_max_abs = 0f64;
    let mut o_max_rel = 0f64;
    let mut s_max_abs = 0f64;
    let mut s_max_rel = 0f64;
    for h in 0..nh {
        for ci in 0..nvc {
            for ri in 0..nvr {
                let c = ci * nvr + ri;
                let diff = (o_vec[(h * nvc + ci) * nvr + ri] as f64 - o_ref[h][c]).abs();
                o_max_abs = o_max_abs.max(diff);
                o_max_rel = o_max_rel.max(diff / o_ref[h][c].abs().max(1e-6));
            }
        }
        for ci in 0..nvc {
            for k in 0..nkd {
                for ri in 0..nvr {
                    let c = ci * nvr + ri;
                    let idx = ((h * nvc + ci) * nkd + k) * nvr + ri;
                    let diff = (state_out[idx] as f64 - s_ref[h][k][c]).abs();
                    s_max_abs = s_max_abs.max(diff);
                    s_max_rel = s_max_rel.max(diff / s_ref[h][k][c].abs().max(1e-6));
                }
            }
        }
    }

    let t0 = Instant::now();
    let _o2: Channels = launch(
        gdp_step,
        (
            &mut *device,
            &mut state_t,
            &query_t,
            (&k0_t, &k1_t, &k2_t),
            (&v0_t, &v1_t, &v2_t),
            &gate_t,
            (&b0_t, &b1_t, &b2_t),
            &kq_t,
        ),
    )
    .await
    .map_err(other)?;
    let step_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(vec![
        ("o.max_abs".to_string(), o_max_abs),
        ("o.max_rel".to_string(), o_max_rel),
        ("state.max_abs".to_string(), s_max_abs),
        ("state.max_rel".to_string(), s_max_rel),
        ("step.us".to_string(), step_us),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed.
    #[test]
    fn mistral5_gdp_on_the_emulation() -> std::io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
            for (name, value) in check(&mut device).await? {
                println!("{name}: {value:.6e}");
            }
            Ok(())
        })
    }
}
