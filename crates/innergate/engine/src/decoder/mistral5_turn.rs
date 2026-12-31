//! NemoChonk (Mistral 5)'s turn from one layer to the next for 16 users in one launch (innergate, 2026-12-31): the end of
//! the experts, the write of their result into the streams, and the next layer's router with its own read of the
//! streams. The bodies of `mistral5_join::join_total16`, `mistral5_wide`'s two, `mistral5_front::front16` and
//! `mistral5_route::route10_rows16` after each other, so the bits are theirs.
//!
//! The router is here and not with the mixer after it because the host sorts its picks while that mixer runs.

use super::mistral5_front::{self as front, Gate, Grp, Latent as Narrow, Row};
use super::mistral5_join::{self as join, Hidden as Wide, Latent, UGrp, User, normalise, project, spread};
use super::mistral5_route::{Exp, RouteBias, RoutePicked, RouteRanks, RouteWeights, RowOf, Top, choose};
use super::mistral5_wide::{self as wide, Hidden, Rows, RowsHidden, RowsWide, Written};
use furiosa_opt_std::prelude::*;

type Chip = m![1];
type Cl = m![1 # 2];
/// A user a slice.
type Sl = m![(Grp, Row) # 256];

/// From the experts' sums of all users `z` to the written streams, and to the next layer's picks and latents.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn turn16(
    device: &mut Device,
    norm: &join::Norm,
    up: &join::UpWeights,
    keep: &RowsWide,
    put: &RowsWide,
    coef: &RowsWide,
    routed_norm: &RowsHidden,
    gate: &front::GateW,
    down: &front::DownW,
    bias: &RouteBias,
    ranks: &RouteRanks,
    z: &join::Total,
    shared: &join::Shared,
    streams: &RowsWide,
    result: &mut Written,
    latent: &mut front::LatentOut,
    picked: &mut RoutePicked,
    weights: &mut RouteWeights,
) {
    // --- the end of the experts ---
    let z: join::Rows<f32, m![Latent]> = z.to_dm(&mut device.tdma);
    let norm: join::Rows<bf16, m![Latent]> = norm.to_dm(&mut device.tdma);
    let up: join::Up<bf16, m![Wide % 12, Latent]> = up.to_dm(&mut device.tdma);
    let x = normalise(device, &z, &norm);
    let x = spread(device, &x);
    let shared: join::Up<f32, m![UGrp, Wide % 12, User]> = shared.to_dm(&mut device.tdma);
    let from = wide::lines_of(device, streams);
    let mut u: join::Up<bf16, m![UGrp, User, Wide % 12]> = DmTensor::new();
    project(device, &up, &x, &shared, &mut u, 0);
    let keep = wide::lines_of(device, keep);
    project(device, &up, &x, &shared, &mut u, 1);
    let mut whole: join::Rows<bf16, m![Wide]> = DmTensor::new();
    u.view().to_dm_view(&mut device.tdma, whole.view_mut());

    // --- into the streams; through HBM, a row goes to its three lines ---
    let put = wide::lines_of(device, put);
    let whole: HbmTensor<bf16, Chip, m![UGrp, User, Wide]> = whole.to_hbm(&mut device.tdma);
    // SAFETY: row 8 UGrp + User, the same order.
    let whole: RowsHidden = unsafe { whole.reshape() };
    let u: wide::Line = whole.to_dm(&mut device.tdma);
    let gate: front::Wg = gate.to_dm(&mut device.tdma);
    let out = wide::write_lines(device, &keep, &put, &from, &u);
    out.view().to_hbm_view(&mut device.tdma, result.view_mut());

    // --- the next layer's router: its read, its two projections, its choice ---
    let coef = wide::lines_of(device, coef);
    let mut w_d: front::Wd = DmTensor::new();
    let read = wide::read_lines(device, &coef, &out, routed_norm, |device, at| {
        if at == 1 {
            down.view().to_dm_view(&mut device.tdma, w_d.view_mut());
        }
    });
    let read: HbmTensor<bf16, Chip, m![Rows, Hidden]> = read.to_hbm(&mut device.tdma);
    // SAFETY: row 8 Grp + Row, the same order.
    let read: front::RowsIn = unsafe { read.reshape() };
    let rows = front::load_rows_g(device, &read);
    let bias: RowOf<Cl, Sl, f32> = {
        // SAFETY: user 8 Grp + Row, the same order.
        let bias = unsafe { bias.view().reshape::<Chip, m![Grp, Row, Exp]>() };
        bias.to_dm(&mut device.tdma)
    };
    let mut logits: front::Hg = DmTensor::new();
    let lanes = front::rows_trf_g(device, &rows, 0);
    front::front_tile_g(device, &gate, &lanes, &mut logits, 0);
    let lanes = front::rows_trf_g(device, &rows, 1);
    let ranks: RowOf<Cl, Sl, i32> = {
        // SAFETY: as above.
        let ranks = unsafe { ranks.view().reshape::<Chip, m![Grp, Row, Exp]>() };
        ranks.to_dm(&mut device.tdma)
    };
    front::front_tile_g(device, &gate, &lanes, &mut logits, 1);
    drop(lanes);
    let rows = front::load_rows_d(&rows);
    let mut x: front::Hd = DmTensor::new();
    let lanes = front::rows_trf_d(device, &rows, 0);
    let mut whole: DmTensor<f32, Chip, Cl, Sl, m![Gate]> = DmTensor::new();
    logits.view().to_dm_view(&mut device.tdma, whole.view_mut());
    front::down_tile_d(device, &w_d, &lanes, &mut x, 0);
    let lanes = front::rows_trf_d(device, &rows, 1);
    front::down_tile_d(device, &w_d, &lanes, &mut x, 1);
    drop(lanes);
    let mut by_user: DmTensor<bf16, Chip, Cl, Sl, m![Narrow]> = DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, by_user.view_mut());
    // SAFETY: an expert's logit is an output of the gate.
    let whole: RowOf<Cl, Sl, f32> = unsafe { whole.reshape() };
    let (indices, scaled) = choose(device, whole, bias, ranks);
    by_user.view().to_hbm_view(&mut device.tdma, latent.view_mut());
    // SAFETY (both): user 8 Grp + Row, the same order.
    let picked = unsafe { picked.view_mut().reshape::<Chip, m![Grp, Row, Top, 1 # 8]>() };
    indices.view().to_hbm_view(&mut device.tdma, picked);
    let weights = unsafe { weights.view_mut().reshape::<Chip, m![Grp, Row, Top, 1 # 8]>() };
    scaled.view().to_hbm_view(&mut device.tdma, weights);
}
