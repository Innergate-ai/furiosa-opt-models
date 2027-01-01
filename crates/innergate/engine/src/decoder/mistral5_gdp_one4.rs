//! NemoChonk (Mistral 5)'s whole recurrence for four users of four consecutive tokens each in one
//! launch (innergate, 2027-01-02): the block of [`super::mistral5_gdp_one::gdp_block16`] with the three
//! places that differ for the speculative-decoding step. Row `r = 4 v + u` is token `v` of user `u`, so
//! the projections, the streams and the back treat the 16 rows independently, exactly as the 16-user block
//! does; what changes is the convolution ([`super::mistral5_gdp_front4`]), the recurrence
//! ([`super::mistral5_gdp_flat::gdp_flat4x4`]) and where the old projections and the states come from.
//!
//! The window the convolution reads is not a tail: the three old projections of every user are gathered
//! from `olds` at the byte offsets `old_from` names, into the front of the run, and the run the front
//! writes (`into_run` fills its back four) is stored to `runs` where the 16-user block keeps its tail. The
//! state is not one tensor of 16 users: each user's start is gathered from the pool `states` at the place
//! `state_from` names, the three sub-steps run a token at a time on the `Duo` axis (four `flat4`, a
//! `store4` after each into `after`), and the up-projection's four parts and the three streams' lines load
//! under the passes of turns 0 and 1, in the order `flat` fires them. The bits are those of the separate
//! kernels: [`super::mistral5_gdp_front4::gdp_front4x4`] for the front and
//! [`super::mistral5_gdp_flat::gdp_flat4x4`] for the recurrence.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp_back::{self as back};
use super::mistral5_gdp_flat::{Duo, Four, Many, Turn, Places, flat4, places, store4};
use super::mistral5_gdp_front::{self as front, Col, Eight, Grp, Half, In, Part, Row, Tap, Taps};
use super::mistral5_gdp_front4::{self as front4, Three, Seven, User, froms, Froms, Runs};
use super::mistral5_gdp_prep::{Decays, Scales};
use super::mistral5_gdp16::{Chip, Dm, Round, State, Two};
use super::mistral5_gdp_one::{block, Points};
use super::mistral5_wide::{RowsHidden, RowsWide, Written};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

/// A block's recurrence with its read of the streams and its write into them, for four users of four
/// consecutive tokens each: [`super::mistral5_gdp_one::gdp_block16`] with the tail gathered as the old
/// three of a run, the state gathered by places, and the recurrence run a token at a time.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_block4x4(
    device: &mut Device,
    coef: &RowsWide,
    streams_norm: &RowsHidden,
    keep: &RowsWide,
    put: &RowsWide,
    weights: &front::Weights,
    taps: &Taps,
    scales: &Scales,
    decays: &Decays,
    norm: &back::Norm,
    wo: &back::Weights,
    streams: &RowsWide,
    olds: &HbmBuffer,
    old_from: &Froms,
    runs: &mut Runs,
    states: &HbmBuffer,
    state_from: &Places,
    after: &mut State,
    result: &mut Written,
) {
    let (ends, tables) = ((coef, streams_norm, keep, put), (weights, taps, scales, decays, norm, wo));
    let out = block(
        device,
        ends,
        tables,
        streams,
        (),
        (),
        |device, _| {
            HbmTensorView::<f32, Chip, m![Kd, Vr]>::gather_buffer(states)
                .by_byte_offsets(state_from)
                .to_dm(&mut device.tdma)
        },
        |device, _| {
            // The old three of every user, gathered by their offsets, as `gdp_front4x4` does.
            let old: DmTensor<bf16, Chip, m![Half], m![Part], m![User, Three, Col]> =
                HbmTensorView::<bf16, Chip, m![Three, Col]>::gather_buffer(olds)
                    .by_byte_offsets(old_from)
                    .to_dm(&mut device.tdma);
            // SAFETY: the three projections are the run's first three Seven positions, in order.
            let old = unsafe { old.reshape::<Chip, m![Half], m![Part], m![User, Seven = 3, Col]>() };
            let mut run: front::Dm<bf16, m![User, Seven, Col]> = DmTensor::new();
            old.view().to_dm_view(
                &mut device.tdma,
                run.view_mut().tile::<m![Seven], 3, m![User, Seven = 3 #{!} 8, Col]>(0),
            );
            run
        },
        |device, x, taps, run| front4::conv4(device, x, taps, run, |_, _| ()),
        |device, run, _| run.view().to_hbm_view(&mut device.tdma, runs.view_mut()),
        None,
        |device, s, keys, all, points| flat4x4_core(device, s, keys, all, points, after),
        |_, _, _| (),
    );
    out.view().to_hbm_view(&mut device.tdma, result.view_mut());
}

/// [`gdp_block4x4`] and the read of the written streams that follows it, with `next_coef` and `next_norm`
/// into `rows`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_block_next4x4(
    device: &mut Device,
    coef: &RowsWide,
    streams_norm: &RowsHidden,
    keep: &RowsWide,
    put: &RowsWide,
    weights: &front::Weights,
    taps: &Taps,
    scales: &Scales,
    decays: &Decays,
    norm: &back::Norm,
    wo: &back::Weights,
    next_coef: &RowsWide,
    next_norm: &RowsHidden,
    streams: &RowsWide,
    olds: &HbmBuffer,
    old_from: &Froms,
    runs: &mut Runs,
    states: &HbmBuffer,
    state_from: &Places,
    after: &mut State,
    result: &mut Written,
    rows: &mut RowsHidden,
) {
    let (ends, tables) = ((coef, streams_norm, keep, put), (weights, taps, scales, decays, norm, wo));
    let mut coef: super::mistral5_wide::Line = DmTensor::new();
    let out = block(
        device,
        ends,
        tables,
        streams,
        (),
        (),
        |device, _| {
            HbmTensorView::<f32, Chip, m![Kd, Vr]>::gather_buffer(states)
                .by_byte_offsets(state_from)
                .to_dm(&mut device.tdma)
        },
        |device, _| {
            let old: DmTensor<bf16, Chip, m![Half], m![Part], m![User, Three, Col]> =
                HbmTensorView::<bf16, Chip, m![Three, Col]>::gather_buffer(olds)
                    .by_byte_offsets(old_from)
                    .to_dm(&mut device.tdma);
            let old = unsafe { old.reshape::<Chip, m![Half], m![Part], m![User, Seven = 3, Col]>() };
            let mut run: front::Dm<bf16, m![User, Seven, Col]> = DmTensor::new();
            old.view().to_dm_view(
                &mut device.tdma,
                run.view_mut().tile::<m![Seven], 3, m![User, Seven = 3 #{!} 8, Col]>(0),
            );
            run
        },
        |device, x, taps, run| front4::conv4(device, x, taps, run, |_, _| ()),
        |device, run, _| run.view().to_hbm_view(&mut device.tdma, runs.view_mut()),
        Some((&next_coef, &mut coef)),
        |device, s, keys, all, points| flat4x4_core(device, s, keys, all, points, after),
        |_, _, _| (),
    );
    let read = super::mistral5_wide::read_lines(device, &coef, &out, next_norm, |device, at| {
        if at == 0 {
            out.view().to_hbm_view(&mut device.tdma, result.view_mut());
        }
    });
    read.view().to_hbm_view(&mut device.tdma, rows.view_mut());
}

/// The recurrence of the four-users-of-four-tokens block: [`super::mistral5_gdp_flat::flat4`] four times,
/// a turn a token, a [`super::mistral5_gdp_flat::store4`] after each into `after`. `flat`'s six load
/// points fire under the passes of turns 0 and 1, in the same order: turn 0 takes 3, 4 and 0, turn 1 takes
/// 1, 5 and 2, so all four up-projection parts and the streams' lines are in before the back's
/// contraction.
fn flat4x4_core(
    device: &mut Device,
    s: Dm<m![Duo, Kd, Vr]>,
    keys: Dm<m![Four, Round, Kd]>,
    all: Dm<m![Many, Round, Vr]>,
    points: &mut Points,
    after: &mut State,
) -> (Dm<m![Round, Vr]>, Dm<m![Duo, Kd, Vr]>) {
    // SAFETY: Round's row 2v + p is turn v's pair p: Turn outermost in Round, as the layout says.
    let keys: Dm<m![Four, Turn, Duo, Kd]> = unsafe { keys.reshape() };
    let all: Dm<m![Many, Turn, Duo, Vr]> = unsafe { all.reshape() };
    let mut out: Dm<m![Turn, Duo, Vr]> = DmTensor::new();
    let s = flat4(device, s, &keys, &all, 0, &mut out, |device, at| match at {
        3 | 4 | 0 => points.fire(device, at),
        _ => (),
    });
    store4(device, &s, 0, after);
    let s = flat4(device, s, &keys, &all, 1, &mut out, |device, at| match at {
        1 | 5 | 2 => points.fire(device, at),
        _ => (),
    });
    store4(device, &s, 1, after);
    let s = flat4(device, s, &keys, &all, 2, &mut out, |_, _| ());
    store4(device, &s, 2, after);
    let s = flat4(device, s, &keys, &all, 3, &mut out, |_, _| ());
    store4(device, &s, 3, after);
    // SAFETY: Round's row 2v + p is turn v's pair p: (Turn, Duo) regroups to Round, Turn outermost.
    let out: Dm<m![Round, Vr]> = unsafe { out.reshape() };
    (out, s)
}
/// [`gdp_block4x4`] and [`gdp_block_next4x4`] against the 16-user block on the chip. The reference is
/// [`super::mistral5_gdp_one::gdp_block16`] (and `gdp_block_next16`) launched four times, token `v` a time,
/// user `u` in row `u` and the other rows zero, the tail made on the host from the same old projections
/// (kept `[0, 3, 1, 2]`) and the state from the start places `[5, 12, 3, 10]`, both carried from launch to
/// launch. Reported: the bits of the written streams (the 16 rows), of the run and of the 16 kept states
/// that differ from the reference — all must be zero — the bits of the next kernel's next block's rows that
/// differ (zero), and the microseconds of the third launch of `gdp_block16` and `gdp_block4x4`. The outputs
/// are filled with NaN before every launch. Run on the chip; a person judges the numbers, there are no
/// thresholds here.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f64 / (1u64 << 24) as f64;
    let bf16_bytes = |values: f64| bf16::from_f32(values as f32).to_bits().to_le_bytes();
    let f32_bytes = |values: f64| (values as f32).to_le_bytes();

    let (half, part, col, inp) = (Half::SIZE, Part::SIZE, Col::SIZE, In::SIZE);
    let (grp, row) = (Grp::SIZE, Row::SIZE);
    let (hg, hh, vc, kd, vr) = (Hg::SIZE, Hh::SIZE, Vc::SIZE, Kd::SIZE, Vr::SIZE);
    let wide = 3 * inp;
    let n_state = hg * hh * vc * kd * vr;
    let kept = [0usize, 3, 1, 2];
    let starts = [5usize, 12, 3, 10];

    // The block's tables: the projections' weights (about 1 / sqrt(3072)), the taps (eight equal values a
    // (tap, column)), the norm's weights, `wo`, the scales (128 for q, 1 for the keys) and the decays
    // (period four in the user index, so a user's four tokens read the same decay whatever round their row
    // lands in).
    let scale = 1.0 / (inp as f64).sqrt();
    let weights: Vec<u8> = (0..half * part * col * inp)
        .flat_map(|_| bf16_bytes((2.0 * unit(next()) - 1.0) * scale))
        .collect();
    let taps: Vec<u8> = (0..half * part * Tap::SIZE * col)
        .flat_map(|_| {
            let tap = (2.0 * unit(next()) - 1.0) as f32;
            std::iter::repeat_n(tap.to_le_bytes(), Eight::SIZE).flatten()
        })
        .collect();
    let norm: Vec<u8> = (0..hg * Two::SIZE * 16 * vc * vr)
        .flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0))
        .collect();
    let wo: Vec<u8> = (0..3072 * 1536)
        .flat_map(|_| bf16_bytes((2.0 * unit(next()) - 1.0) / (1536.0f64).sqrt()))
        .collect();
    let mut scales = Vec::new();
    for _ in 0..hg * Two::SIZE * 16 * Round::SIZE {
        for four in 0..4 {
            let value = [128.0f64, 1.0, 1.0, 1.0][four];
            for _ in 0..Eight::SIZE {
                scales.extend(f32_bytes(value));
            }
        }
    }
    // The decays, a (head, value chunk, duo) draw repeated over the user's four tokens: user 2r + t reads
    // the draw of (2r + t) % 4, and a user's four tokens (rows u, u + 4, u + 8, u + 12) all read it.
    let mut decay_draw = [[[0f64; 4]; 2]; 16];
    for j in 0..hh {
        for duo in 0..2 {
            for u4 in 0..4 {
                let value = 0.5 * (2.0 * unit(next()) - 1.0);
                decay_draw[j][duo][u4] = value;
            }
        }
    }
    let mut decays = Vec::new();
    for _h in 0..hg {
        for t in 0..Two::SIZE {
            for j in 0..16 {
                if j >= hh {
                    for _ in 0..Round::SIZE * 2 * Eight::SIZE {
                        decays.extend(f32_bytes(0.0));
                    }
                    continue;
                }
                for r in 0..Round::SIZE {
                    for duo in 0..2 {
                        let value = decay_draw[j][duo][(2 * r + t) % 4];
                        for _ in 0..Eight::SIZE {
                            decays.extend(f32_bytes(value));
                        }
                    }
                }
            }
        }
    }
    // The old projections (a run of seven a user) and the state pool (16 places).
    let olds: Vec<u8> = (0..half * part * User::SIZE * Seven::SIZE * col)
        .flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0))
        .collect();
    let pool: Vec<u8> = (0..16 * n_state).flat_map(|_| f32_bytes(0.5 * (2.0 * unit(next()) - 1.0))).collect();
    let froms: Vec<u8> = froms(&kept).into_iter().flat_map(i32::to_le_bytes).collect();
    let state_froms: Vec<u8> = places(&starts).into_iter().flat_map(i32::to_le_bytes).collect();

    // The tail `gdp_block16` starts from: the same three old projections, user `u` in row `u`.
    let mut tail_bytes = vec![0u8; half * part * 3 * grp * col * row * 2];
    for h in 0..half {
        for p in 0..part {
            for t in 0..3 {
                for u in 0..User::SIZE {
                    let from = ((((h * part + p) * User::SIZE + u) * Seven::SIZE + kept[u] + 1 + t) * col) * 2;
                    let to = ((((h * part + p) * 3 + t) * grp * col) * row + u) * 2;
                    for c in 0..col {
                        tail_bytes[to + c * row * 2..][..2].copy_from_slice(&olds[from + c * 2..][..2]);
                    }
                }
            }
        }
    }
    // The state `gdp_block16` starts from: user `u` at the place `starts[u]`, the other users zero.
    let mut state_start = vec![0u8; 16 * n_state * 4];
    for u in 0..User::SIZE {
        let from = starts[u] * n_state * 4;
        state_start[u * n_state * 4..][..n_state * 4].copy_from_slice(&pool[from..from + n_state * 4]);
    }

    // The inputs: row `4 v + u` of the four-token tensors is user `u`'s token `v`; the reference's token
    // `v` launch reads the same numbers in row `u` and zeroes the other rows.
    let mut streams4 = vec![0u8; 16 * wide * 2];
    let mut coef4 = vec![0u8; 16 * wide * 2];
    let mut keep4 = vec![0u8; 16 * wide * 2];
    let mut put4 = vec![0u8; 16 * wide * 2];
    let mut normed4 = vec![0u8; 16 * inp * 2];
    let mut next_coef4 = vec![0u8; 16 * wide * 2];
    let mut next_norm4 = vec![0u8; 16 * inp * 2];
    let mut ref_streams = vec![vec![0u8; 16 * wide * 2]; 4];
    let mut ref_coef = vec![vec![0u8; 16 * wide * 2]; 4];
    let mut ref_keep = vec![vec![0u8; 16 * wide * 2]; 4];
    let mut ref_put = vec![vec![0u8; 16 * wide * 2]; 4];
    let mut ref_normed = vec![vec![0u8; 16 * inp * 2]; 4];
    let mut ref_next_coef = vec![vec![0u8; 16 * wide * 2]; 4];
    let mut ref_next_norm = vec![vec![0u8; 16 * inp * 2]; 4];
    for v in 0..4 {
        for u in 0..User::SIZE {
            let r4 = 4 * v + u;
            let streams_row: Vec<u8> = (0..wide).flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0)).collect();
            let coef_row: Vec<u8> = (0..wide).flat_map(|_| bf16_bytes(0.7 * (2.0 * unit(next()) - 1.0))).collect();
            let keep_row: Vec<u8> = (0..wide).flat_map(|_| bf16_bytes(1.1 * (2.0 * unit(next()) - 1.0))).collect();
            let put_row: Vec<u8> = (0..wide).flat_map(|_| bf16_bytes(0.3 * (2.0 * unit(next()) - 1.0))).collect();
            let normed_row: Vec<u8> = (0..inp).flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0)).collect();
            let next_coef_row: Vec<u8> = (0..wide).flat_map(|_| bf16_bytes(0.9 * (2.0 * unit(next()) - 1.0))).collect();
            let next_norm_row: Vec<u8> = (0..inp).flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0)).collect();
            streams4[r4 * wide * 2..][..wide * 2].copy_from_slice(&streams_row);
            coef4[r4 * wide * 2..][..wide * 2].copy_from_slice(&coef_row);
            keep4[r4 * wide * 2..][..wide * 2].copy_from_slice(&keep_row);
            put4[r4 * wide * 2..][..wide * 2].copy_from_slice(&put_row);
            normed4[r4 * inp * 2..][..inp * 2].copy_from_slice(&normed_row);
            next_coef4[r4 * wide * 2..][..wide * 2].copy_from_slice(&next_coef_row);
            next_norm4[r4 * inp * 2..][..inp * 2].copy_from_slice(&next_norm_row);
            ref_streams[v][u * wide * 2..][..wide * 2].copy_from_slice(&streams_row);
            ref_coef[v][u * wide * 2..][..wide * 2].copy_from_slice(&coef_row);
            ref_keep[v][u * wide * 2..][..wide * 2].copy_from_slice(&keep_row);
            ref_put[v][u * wide * 2..][..wide * 2].copy_from_slice(&put_row);
            ref_normed[v][u * inp * 2..][..inp * 2].copy_from_slice(&normed_row);
            ref_next_coef[v][u * wide * 2..][..wide * 2].copy_from_slice(&next_coef_row);
            ref_next_norm[v][u * inp * 2..][..inp * 2].copy_from_slice(&next_norm_row);
        }
    }

    // The chip's tables and the four-token tensors.
    let weights_buf = super::mistral5_gdp_block::upload(device, weights).await?;
    let taps_buf = super::mistral5_gdp_block::upload(device, taps).await?;
    let norm_buf = super::mistral5_gdp_block::upload(device, norm).await?;
    let wo_buf = super::mistral5_gdp_block::upload(device, wo).await?;
    let scales_buf = super::mistral5_gdp_block::upload(device, scales).await?;
    let decays_buf = super::mistral5_gdp_block::upload(device, decays).await?;
    let olds_buf = super::mistral5_gdp_block::upload(device, olds).await?;
    let pool_buf = super::mistral5_gdp_block::upload(device, pool).await?;
    let from_buf = super::mistral5_gdp_block::upload(device, froms).await?;
    let state_from_buf = super::mistral5_gdp_block::upload(device, state_froms).await?;
    let (weights, taps): (front::Weights, front::Taps) = (
        super::qwen4_arena::tensor(&weights_buf)?,
        super::qwen4_arena::tensor(&taps_buf)?,
    );
    let (norm, wo): (back::Norm, back::Weights) = (
        super::qwen4_arena::tensor(&norm_buf)?,
        super::qwen4_arena::tensor(&wo_buf)?,
    );
    let (scales, decays): (Scales, Decays) = (
        super::qwen4_arena::tensor(&scales_buf)?,
        super::qwen4_arena::tensor(&decays_buf)?,
    );
    let old_from: Froms = super::qwen4_arena::tensor(&from_buf)?;
    let state_from: Places = super::qwen4_arena::tensor(&state_from_buf)?;
    let streams4_buf = super::mistral5_gdp_block::upload(device, streams4).await?;
    let coef4_buf = super::mistral5_gdp_block::upload(device, coef4).await?;
    let keep4_buf = super::mistral5_gdp_block::upload(device, keep4).await?;
    let put4_buf = super::mistral5_gdp_block::upload(device, put4).await?;
    let normed4_buf = super::mistral5_gdp_block::upload(device, normed4).await?;
    let next_coef4_buf = super::mistral5_gdp_block::upload(device, next_coef4).await?;
    let next_norm4_buf = super::mistral5_gdp_block::upload(device, next_norm4).await?;
    let (streams4, coef4, keep4, put4, normed4, next_coef4, next_norm4): (
        RowsWide,
        RowsWide,
        RowsWide,
        RowsWide,
        RowsHidden,
        RowsWide,
        RowsHidden,
    ) = (
        super::qwen4_arena::tensor(&streams4_buf)?,
        super::qwen4_arena::tensor(&coef4_buf)?,
        super::qwen4_arena::tensor(&keep4_buf)?,
        super::qwen4_arena::tensor(&put4_buf)?,
        super::qwen4_arena::tensor(&normed4_buf)?,
        super::qwen4_arena::tensor(&next_coef4_buf)?,
        super::qwen4_arena::tensor(&next_norm4_buf)?,
    );

    // The four-token kernel's outputs, and the next kernel's.
    let (result4_buf, runs4_buf, after4_buf) = (
        super::mistral5_gdp_block::alloc(device, 16 * 3 * inp * 2)?,
        super::mistral5_gdp_block::alloc(device, half * part * User::SIZE * Seven::SIZE * col * 2)?,
        super::mistral5_gdp_block::alloc(device, 16 * n_state * 4)?,
    );
    let (result_n_buf, runs_n_buf, after_n_buf, rows_n_buf) = (
        super::mistral5_gdp_block::alloc(device, 16 * 3 * inp * 2)?,
        super::mistral5_gdp_block::alloc(device, half * part * User::SIZE * Seven::SIZE * col * 2)?,
        super::mistral5_gdp_block::alloc(device, 16 * n_state * 4)?,
        super::mistral5_gdp_block::alloc(device, 16 * inp * 2)?,
    );
    let (mut result4, mut runs4, mut after4): (Written, Runs, State) = (
        super::qwen4_arena::tensor(&result4_buf)?,
        super::qwen4_arena::tensor(&runs4_buf)?,
        super::qwen4_arena::tensor(&after4_buf)?,
    );
    let (mut result_n, mut runs_n, mut after_n, mut rows_n): (Written, Runs, State, RowsHidden) = (
        super::qwen4_arena::tensor(&result_n_buf)?,
        super::qwen4_arena::tensor(&runs_n_buf)?,
        super::qwen4_arena::tensor(&after_n_buf)?,
        super::qwen4_arena::tensor(&rows_n_buf)?,
    );
    let nan_bf16 = bf16::from_f32(f32::NAN);

    // The four-token block three times, the third timed; its outputs NaN first.
    let mut us4 = Vec::new();
    for _ in 0..3 {
        front4::fill(device, &mut result4, nan_bf16).await?;
        front4::fill(device, &mut runs4, nan_bf16).await?;
        front4::fill(device, &mut after4, f32::NAN).await?;
        let started = Instant::now();
        launch(
            gdp_block4x4,
            (
                &mut *device,
                &coef4,
                &normed4,
                &keep4,
                &put4,
                &weights,
                &taps,
                &scales,
                &decays,
                &norm,
                &wo,
                &streams4,
                &olds_buf,
                &old_from,
                &mut runs4,
                &pool_buf,
                &state_from,
                &mut after4,
                &mut result4,
            ),
        )
        .await
        .map_err(other)?;
        us4.push(started.elapsed().as_secs_f64() * 1e6);
    }
    let result4 = super::mistral5_layer::halves(&super::mistral5_layer::read(device, &result4_buf).await?);
    let runs4 = super::mistral5_layer::halves(&super::mistral5_layer::read(device, &runs4_buf).await?);
    let after4 = super::mistral5_layer::floats(&super::mistral5_layer::read(device, &after4_buf).await?);

    // The next kernel once, its rows NaN first.
    front4::fill(device, &mut rows_n, nan_bf16).await?;
    launch(
        gdp_block_next4x4,
        (
            &mut *device,
            &coef4,
            &normed4,
            &keep4,
            &put4,
            &weights,
            &taps,
            &scales,
            &decays,
            &norm,
            &wo,
            &next_coef4,
            &next_norm4,
            &streams4,
            &olds_buf,
            &old_from,
            &mut runs_n,
            &pool_buf,
            &state_from,
            &mut after_n,
            &mut result_n,
            &mut rows_n,
        ),
    )
    .await
    .map_err(other)?;
    let rows4 = super::mistral5_layer::halves(&super::mistral5_layer::read(device, &rows_n_buf).await?);

    // The reference: `gdp_block16` four times, token `v` a time, the tail and state carried as the kernel
    // leaves them, the other rows zero. The third launch is timed.
    let tail_buf = super::mistral5_gdp_block::upload(device, tail_bytes.clone()).await?;
    let mut tail: front::Tail = super::qwen4_arena::tensor(&tail_buf)?;
    let state_buf = super::mistral5_gdp_block::upload(device, state_start.clone()).await?;
    let mut state: State = super::qwen4_arena::tensor(&state_buf)?;
    let result16_buf = super::mistral5_gdp_block::alloc(device, 16 * 3 * inp * 2)?;
    let mut result16: Written = super::qwen4_arena::tensor(&result16_buf)?;
    let mut us16 = Vec::new();
    let mut ref_result: Vec<Vec<bf16>> = Vec::new();
    let mut ref_state: Vec<Vec<f32>> = Vec::new();
    for v in 0..4 {
        let streams_buf = super::mistral5_gdp_block::upload(device, ref_streams[v].clone()).await?;
        let coef_buf = super::mistral5_gdp_block::upload(device, ref_coef[v].clone()).await?;
        let keep_buf = super::mistral5_gdp_block::upload(device, ref_keep[v].clone()).await?;
        let put_buf = super::mistral5_gdp_block::upload(device, ref_put[v].clone()).await?;
        let normed_buf = super::mistral5_gdp_block::upload(device, ref_normed[v].clone()).await?;
        let (streams_v, coef_v, keep_v, put_v, normed_v): (RowsWide, RowsWide, RowsWide, RowsWide, RowsHidden) = (
            super::qwen4_arena::tensor(&streams_buf)?,
            super::qwen4_arena::tensor(&coef_buf)?,
            super::qwen4_arena::tensor(&keep_buf)?,
            super::qwen4_arena::tensor(&put_buf)?,
            super::qwen4_arena::tensor(&normed_buf)?,
        );
        front4::fill(device, &mut result16, nan_bf16).await?;
        let started = Instant::now();
        launch(
            super::mistral5_gdp_one::gdp_block16,
            (
                &mut *device,
                &coef_v,
                &normed_v,
                &keep_v,
                &put_v,
                &weights,
                &taps,
                &scales,
                &decays,
                &norm,
                &wo,
                &streams_v,
                &mut tail,
                &mut state,
                &mut result16,
            ),
        )
        .await
        .map_err(other)?;
        us16.push(started.elapsed().as_secs_f64() * 1e6);
        ref_result.push(super::mistral5_layer::halves(&super::mistral5_layer::read(device, &result16_buf).await?));
        ref_state.push(super::mistral5_layer::floats(&super::mistral5_layer::read(device, &state_buf).await?));
    }
    let tail_left = super::mistral5_layer::halves(&super::mistral5_layer::read(device, &tail_buf).await?);

    // The reference's next block's rows: `gdp_block_next16` four times, the same carry.
    let tail_buf_b = super::mistral5_gdp_block::upload(device, tail_bytes).await?;
    let mut tail_b: front::Tail = super::qwen4_arena::tensor(&tail_buf_b)?;
    let state_buf_b = super::mistral5_gdp_block::upload(device, state_start).await?;
    let mut state_b: State = super::qwen4_arena::tensor(&state_buf_b)?;
    let (result_b_buf, rows16_buf) = (
        super::mistral5_gdp_block::alloc(device, 16 * 3 * inp * 2)?,
        super::mistral5_gdp_block::alloc(device, 16 * inp * 2)?,
    );
    let (mut result_b, mut rows16): (Written, RowsHidden) = (
        super::qwen4_arena::tensor(&result_b_buf)?,
        super::qwen4_arena::tensor(&rows16_buf)?,
    );
    let mut ref_next_rows: Vec<Vec<bf16>> = Vec::new();
    for v in 0..4 {
        let streams_buf = super::mistral5_gdp_block::upload(device, ref_streams[v].clone()).await?;
        let coef_buf = super::mistral5_gdp_block::upload(device, ref_coef[v].clone()).await?;
        let keep_buf = super::mistral5_gdp_block::upload(device, ref_keep[v].clone()).await?;
        let put_buf = super::mistral5_gdp_block::upload(device, ref_put[v].clone()).await?;
        let normed_buf = super::mistral5_gdp_block::upload(device, ref_normed[v].clone()).await?;
        let next_coef_buf = super::mistral5_gdp_block::upload(device, ref_next_coef[v].clone()).await?;
        let next_norm_buf = super::mistral5_gdp_block::upload(device, ref_next_norm[v].clone()).await?;
        let (streams_v, coef_v, keep_v, put_v, normed_v, next_coef_v, next_norm_v): (
            RowsWide,
            RowsWide,
            RowsWide,
            RowsWide,
            RowsHidden,
            RowsWide,
            RowsHidden,
        ) = (
            super::qwen4_arena::tensor(&streams_buf)?,
            super::qwen4_arena::tensor(&coef_buf)?,
            super::qwen4_arena::tensor(&keep_buf)?,
            super::qwen4_arena::tensor(&put_buf)?,
            super::qwen4_arena::tensor(&normed_buf)?,
            super::qwen4_arena::tensor(&next_coef_buf)?,
            super::qwen4_arena::tensor(&next_norm_buf)?,
        );
        front4::fill(device, &mut rows16, nan_bf16).await?;
        launch(
            super::mistral5_gdp_one::gdp_block_next16,
            (
                &mut *device,
                &coef_v,
                &normed_v,
                &keep_v,
                &put_v,
                &weights,
                &taps,
                &scales,
                &decays,
                &norm,
                &wo,
                &next_coef_v,
                &next_norm_v,
                &streams_v,
                &mut tail_b,
                &mut state_b,
                &mut result_b,
                &mut rows16,
            ),
        )
        .await
        .map_err(other)?;
        ref_next_rows.push(super::mistral5_layer::halves(&super::mistral5_layer::read(device, &rows16_buf).await?));
    }

    // The bits that differ. The written streams: row `4 v + u` of the four-token result against row `u` of
    // the reference's token `v`. The run: its Seven positions 4, 5, 6 (the last three new projections)
    // against the tail `gdp_block16` left, as `mistral5_gdp_front4`'s check does. The kept states: place
    // `4 v + u` of `after` (user `u` after token `v`) against the reference's state after launch `v`. The
    // next block's rows: row `4 v + u` against the reference's token `v`.
    let mut written_differ = 0f64;
    for v in 0..4 {
        for u in 0..User::SIZE {
            for s in 0..3 {
                for at in 0..inp {
                    let got = result4[(4 * v + u) * wide + s * inp + at];
                    let want = ref_result[v][u * wide + s * inp + at];
                    if got.to_bits() != want.to_bits() {
                        written_differ += 1.0;
                    }
                }
            }
        }
    }
    let mut run_differ = 0f64;
    for h in 0..half {
        for p in 0..part {
            let slice = h * part + p;
            for u in 0..User::SIZE {
                for t in 0..3 {
                    let want_at = ((slice * 3 + t) * grp * col) * row + u;
                    let got_at = ((slice * User::SIZE + u) * Seven::SIZE + 4 + t) * col;
                    for c in 0..col {
                        if runs4[got_at + c].to_bits() != tail_left[want_at + c * row].to_bits() {
                            run_differ += 1.0;
                        }
                    }
                }
            }
        }
    }
    let mut state_differ = 0f64;
    for v in 0..4 {
        for u in 0..User::SIZE {
            for at in 0..n_state {
                let got = after4[(4 * v + u) * n_state + at];
                let want = ref_state[v][u * n_state + at];
                if got.to_bits() != want.to_bits() {
                    state_differ += 1.0;
                }
            }
        }
    }
    let mut next_differ = 0f64;
    for v in 0..4 {
        for u in 0..User::SIZE {
            for at in 0..inp {
                let got = rows4[(4 * v + u) * inp + at];
                let want = ref_next_rows[v][u * inp + at];
                if got.to_bits() != want.to_bits() {
                    next_differ += 1.0;
                }
            }
        }
    }

    Ok(vec![
        (format!("gdpone4 written streams bits that differ of {}", 16 * wide), written_differ),
        (format!("gdpone4 run bits that differ of {}", half * part * User::SIZE * 3 * col), run_differ),
        (format!("gdpone4 kept states bits that differ of {}", 16 * n_state), state_differ),
        (format!("gdpone4 next rows bits that differ of {}", 16 * inp), next_differ),
        ("gdpone16 third launch us".into(), us16[2]),
        ("gdpone4 third launch us".into(), us4[2]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`check`] on the CPU emulation, its numbers printed; the written streams', the run's, the kept
    /// states' and the next block's rows' bits must not differ at all.
    #[test]
    fn mistral5_gdp_one4_on_the_emulation() -> std::io::Result<()> {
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
            assert_eq!(differ, 0.0, "the four-token block's bits differ from the 16-user block's");
            Ok(())
        })
    }
}
