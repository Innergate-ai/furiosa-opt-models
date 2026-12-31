//! NemoChonk (Mistral 5)'s whole recurrence for 16 users in one launch (innergate, 2026-12-31): the bodies of
//! `mistral5_gdp_front`, `mistral5_gdp_prep`, `mistral5_gdp_flat` and `mistral5_gdp_back` after each other, so the bits are
//! theirs. What one made for the next stays on the slices, and the state and the last projection's weights come in under
//! the first projections.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp_back::{self as back, In as XIn, Out, RowsOut, Up};
use super::mistral5_gdp_flat::{Four, Many, flat};
use super::mistral5_gdp_front::{self as front, RowsIn, Tail, Taps};
use super::mistral5_gdp_prep::{Block, Decays, Duo, Eight, P, Quarter, Scales, Third, normalise, scalars, to_heads};
use super::mistral5_gdp16::{Chip, Dm, Round, State, Two};
use furiosa_opt_std::prelude::*;

/// The recurrence for 16 users: the normed rows to the block's result, `state` and `tail` brought forward.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_one16(
    device: &mut Device,
    weights: &front::Weights,
    taps: &Taps,
    scales: &Scales,
    decays: &Decays,
    norm: &back::Norm,
    wo: &back::Weights,
    rows: &RowsIn,
    tail: &mut Tail,
    state: &mut State,
    out: &mut RowsOut,
) {
    let mut s: Dm<m![Round, Kd, Vr]> = DmTensor::new();
    let mut up: Up<bf16, m![Out % 12, XIn]> = DmTensor::new();
    let mut lengths: P<m![Four, Eight]> = DmTensor::new();
    let mut rates: P<m![Duo, Eight]> = DmTensor::new();
    let (silu, last) = front::front(device, weights, taps, rows, tail, |device| {
        state.view().to_dm_view(&mut device.tdma, s.view_mut());
        wo.view().to_dm_view(&mut device.tdma, up.view_mut());
        scales.view().to_dm_view(&mut device.tdma, lengths.view_mut());
        decays.view().to_dm_view(&mut device.tdma, rates.view_mut());
    });

    // SAFETY (all): the 512 slices of 40 outputs as `mistral5_gdp_prep` counts them, users 2 Round + Two in order.
    let heads = unsafe {
        silu.view().reshape::<Chip, m![Hg], m![Hh # 16, Four, Quarter], m![Round, Two, Block, Vr]>()
    };
    let mut raw: P<m![Four, Quarter, Block = 4, Vr]> = DmTensor::new();
    heads.tile::<m![Block], 4, m![Round, Two, Block = 4 # 5, Vr]>(0).to_dm_view(&mut device.tdma, raw.view_mut());
    let raw: P<m![Four, Kd]> = unsafe { raw.reshape() };
    let plain = unsafe { last.view().reshape::<Chip, m![Hg], m![Third, Hh # 16, Four], m![Round, Two, Eight]>() };
    let mut ones: P<m![Four, Eight]> = DmTensor::new();
    plain.slice_tile::<m![Third], 1, m![1 # 4, Hh # 16, Four]>(3).to_dm_view(&mut device.tdma, ones.view_mut());
    let normed = normalise(device, &raw, &lengths);
    let few = scalars(device, &ones, &rates, &lengths, &normed);

    let mut all: Dm<m![Many, Round, Vr]> = DmTensor::new();
    let first = unsafe {
        silu.view()
            .reshape::<Chip, m![Hg], m![Hh # 16, Many = 2, Vc], m![Round, Two, Block, Vr]>()
    };
    first
        .tile::<m![Block], 1, m![Round, Two, 1 # 5, Vr]>(4)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 2, m![Many = 2 #{!} 8, Round, Vr]>(0));
    let rest = unsafe {
        silu.view().reshape::<Chip, m![Hg], m![Third, Hh / 4 # 4, Duo, Vc], m![Round, Two, Hh % 4 # 5, Vr]>()
    };
    let rest = rest.slice_tile::<m![Third], 1, m![1 # 4, Hh / 4 # 4, Duo, Vc]>(3);
    rest.slice_tile::<m![Duo], 1, m![1 # 4, Hh / 4 # 4, 1 # 2, Vc]>(0)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 1, m![1 #{!} 8, Round, Vr]>(2));
    let mut z: Dm<m![Round, Vr]> = DmTensor::new();
    rest.slice_tile::<m![Duo], 1, m![1 # 4, Hh / 4 # 4, 1 # 2, Vc]>(1).to_dm_view(&mut device.tdma, z.view_mut());
    let keys = to_heads(device, &normed, &few, &mut all);

    let (s, o) = flat(device, s, &keys, &all);
    s.view().to_hbm_view(&mut device.tdma, state.view_mut());
    let y = back::back(device, &up, &o, &z, norm);
    y.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
