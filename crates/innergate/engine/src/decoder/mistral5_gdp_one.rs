//! NemoChonk (Mistral 5)'s whole recurrence for 16 users in one launch (innergate, 2026-12-31): the bodies of
//! `mistral5_gdp_front`, `mistral5_gdp_prep`, `mistral5_gdp_flat` and `mistral5_gdp_back` after each other, so the bits are
//! theirs. What one made for the next stays on the slices, and the state and the last projection's weights come in under
//! the first projections.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp_back::{self as back, In as XIn, Out, UGrp, Up, User};
use super::mistral5_gdp_flat::{Four, Many, flat};
use super::mistral5_gdp_front::{self as front, Col, Eight as Same, Grp, Half, In, Part, Row, RowsIn, Tail, Tap, Taps};
use super::mistral5_gdp_prep::{Block, Decays, Duo, Eight, P, Quarter, Scales, Third, normalise, scalars, to_heads};
use super::mistral5_gdp16::{Chip, Dm, Round, State, Two};
use super::mistral5_wide::{self as wide, Hidden, Rows, RowsHidden, RowsWide, Written};
use furiosa_opt_std::prelude::*;

/// What a block reads its three streams with, and what it writes them with.
type Ends<'a> = (&'a RowsWide, &'a RowsHidden, &'a RowsWide, &'a RowsWide);
/// The recurrence's own tables.
type Tables<'a> = (&'a front::Weights, &'a Taps, &'a Scales, &'a Decays, &'a back::Norm, &'a back::Weights);

/// A block's recurrence with its read of the streams and its write into them: six launches' work.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_block16(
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
    tail: &mut Tail,
    state: &mut State,
    result: &mut Written,
) {
    let (ends, tables) = ((coef, streams_norm, keep, put), (weights, taps, scales, decays, norm, wo));
    let out = block(
        device,
        ends,
        tables,
        streams,
        tail,
        state,
        |device, state| state.to_dm(&mut device.tdma),
        (false, |device, tail| {
            let mut window: front::Window = DmTensor::new();
            tail.view().to_dm_view(
                &mut device.tdma,
                window.view_mut().tile::<m![Tap], 3, m![Tap = 3 #{!} 4, Grp, Col, Row]>(0),
            );
            window
        }),
        |device, x, taps, window| front::convolve(device, x, window, taps, |_, _| ()),
        |device, window, tail| front::keep_tail(device, &window, tail),
        None,
        |device, s, keys, all, points| {
            let (s, o) = flat(device, s, &keys, &all, |device, at| points.fire(device, at));
            (o, s)
        },
        |device, s, state| s.view().to_hbm_view(&mut device.tdma, state.view_mut()),
    );
    out.view().to_hbm_view(&mut device.tdma, result.view_mut());
}

/// [`gdp_block16`] and the read of the written streams that follows it, with `next_coef` and `next_norm` into `rows`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_block_next16(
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
    tail: &mut Tail,
    state: &mut State,
    result: &mut Written,
    rows: &mut RowsHidden,
) {
    let (ends, tables) = ((coef, streams_norm, keep, put), (weights, taps, scales, decays, norm, wo));
    let mut coef: wide::Line = DmTensor::new();
    let out = block(
        device,
        ends,
        tables,
        streams,
        tail,
        state,
        |device, state| state.to_dm(&mut device.tdma),
        (false, |device, tail| {
            let mut window: front::Window = DmTensor::new();
            tail.view().to_dm_view(
                &mut device.tdma,
                window.view_mut().tile::<m![Tap], 3, m![Tap = 3 #{!} 4, Grp, Col, Row]>(0),
            );
            window
        }),
        |device, x, taps, window| front::convolve(device, x, window, taps, |_, _| ()),
        |device, window, tail| front::keep_tail(device, &window, tail),
        Some((&next_coef, &mut coef)),
        |device, s, keys, all, points| {
            let (s, o) = flat(device, s, &keys, &all, |device, at| points.fire(device, at));
            (o, s)
        },
        |device, s, state| s.view().to_hbm_view(&mut device.tdma, state.view_mut()),
    );
    let read = wide::read_lines(device, &coef, &out, next_norm, |device, at| {
        if at == 0 {
            out.view().to_hbm_view(&mut device.tdma, result.view_mut());
        }
    });
    read.view().to_hbm_view(&mut device.tdma, rows.view_mut());
}

/// The block's work up to the written streams; the projections' weights come in five parts under everything that does
/// not wait for them. The three places where [`super::mistral5_gdp_one4`]'s block of four users of four tokens differs
/// take a hook each: the state's load (`state_load`, under the first group's last projection, with `state` for the
/// 16-user block and none for the four), the window's (`window`, at the second group's end, or right after the
/// state with `early`: the four users' gather takes 21,500 cycles, which everything waited for at the end), and the convolution
/// (`conv`, after all ten projections, returning what the tail store keeps). `late`'s lines load under the
/// recurrence's passes, as do the up-projection's four parts; `core` is the recurrence itself, `flat` or four
/// `flat4`; `final` takes the state the core left, under the back's projection.
#[allow(clippy::too_many_arguments)]
pub(super) fn block<St, W, T, Ta, S, C, F>(
    device: &mut Device,
    (coef, streams_norm, keep, put): Ends<'_>,
    (weights, taps, scales, decays, norm, wo): Tables<'_>,
    streams: &RowsWide,
    mut tail: Ta,
    mut state: S,
    state_load: impl FnOnce(&mut Device, &mut S) -> St,
    (early, window): (bool, impl FnOnce(&mut Device, &mut Ta) -> W),
    conv: impl FnOnce(
        &mut Device,
        &front::Dm<bf16, m![Grp, Col, Row]>,
        &front::Dm<f32, m![Tap, Col, Same]>,
        W,
    ) -> (front::Dm<f32, m![Grp, Row, Col]>, front::Dm<f32, m![Grp, Row, Col % 8]>, T),
    prepared: impl FnOnce(&mut Device, T, Ta),
    late: Option<(&RowsWide, &mut wide::Line)>,
    core: C,
    finish: F,
) -> wide::Line
where
    C: FnOnce(
        &mut Device,
        St,
        Dm<m![Four, Round, Kd]>,
        Dm<m![Many, Round, Vr]>,
        &mut Points,
    ) -> (Dm<m![Round, Vr]>, St),
    F: FnOnce(&mut Device, St, S),
{
    let from = wide::lines_of(device, streams);
    let coef = wide::lines_of(device, coef);
    let mut w0: Weights8 = DmTensor::new();
    let mut w1: Weights8 = DmTensor::new();
    let read = wide::read_lines(device, &coef, &from, streams_norm, |device, at| {
        if at == 0 {
            part(device, weights, &mut w0, 0);
        } else {
            part(device, weights, &mut w1, 1);
        }
    });
    drop(coef);
    // The sub unit rests until the rows come.
    let b0 = beside(device, &w0);
    let b1 = beside(device, &w1);
    // Through HBM: slice to slice took 10,684 cycles.
    let read: HbmTensor<bf16, Chip, m![Rows, Hidden]> = read.to_hbm(&mut device.tdma);
    // SAFETY: row 8 Grp + Row, the same order.
    let read: RowsIn = unsafe { read.reshape() };
    let pieces: front::Pieces = read.to_dm(&mut device.tdma);
    // Tensors of their own: a projection waits for its part only. Asking for a transfer holds the core until the engine
    // is free, so each is asked for when the one before is about done.
    let mut w2: Weights8 = DmTensor::new();
    let mut w3: Weights8 = DmTensor::new();
    let mut w4: Weights8 = DmTensor::new();
    part(device, weights, &mut w2, 2);
    let rows = front::to_all(device, &pieces);
    let mut x: front::Dm<bf16, m![Grp, Col, Row]> = DmTensor::new();
    let lanes = front::lanes(device, &rows, 0);
    front::project8(device, &b0, &lanes, &mut x, (0, 0));
    front::project8(device, &b1, &lanes, &mut x, (0, 1));
    part(device, weights, &mut w3, 3);
    let b2 = beside(device, &w2);
    front::project8(device, &b2, &lanes, &mut x, (0, 2));
    part(device, weights, &mut w4, 4);
    let b3 = beside(device, &w3);
    front::project8(device, &b3, &lanes, &mut x, (0, 3));
    let b4 = beside(device, &w4);
    let s = state_load(device, &mut state);
    let mut window = Some(window);
    let mut gathered = None;
    if early {
        gathered = window.take().map(|window| window(device, &mut tail));
    }
    front::project8(device, &b4, &lanes, &mut x, (0, 4));
    drop(lanes);
    let lanes = front::lanes(device, &rows, 1);
    front::project8(device, &b0, &lanes, &mut x, (1, 0));
    front::project8(device, &b1, &lanes, &mut x, (1, 1));
    front::project8(device, &b2, &lanes, &mut x, (1, 2));
    if let Some(window) = window.take() {
        gathered = Some(window(device, &mut tail));
    }
    let gathered = gathered.expect("the window comes at one of two places");
    front::project8(device, &b3, &lanes, &mut x, (1, 3));
    let taps: front::Dm<f32, m![Tap, Col, Same]> = taps.to_dm(&mut device.tdma);
    front::project8(device, &b4, &lanes, &mut x, (1, 4));
    drop(lanes);
    drop((w0, w1, w2, w3, w4, b0, b1, b2, b3, b4));
    let (silu, last, carried) = conv(device, &x, &taps, gathered);
    let prepared = move |device: &mut Device| prepared(device, carried, tail);
    let mut kept: wide::Line = DmTensor::new();
    let mut added: wide::Line = DmTensor::new();
    let y = rest(
        device,
        (&silu, &last),
        s,
        (keep, put),
        (scales, decays, norm, wo),
        prepared,
        late,
        (&mut kept, &mut added),
        state,
        core,
        finish,
    );
    // Through HBM: a row goes to its three lines.
    let y: HbmTensor<bf16, Chip, m![UGrp, User, Out]> = y.to_hbm(&mut device.tdma);
    // SAFETY: row 8 UGrp + User, the same order.
    let y: RowsHidden = unsafe { y.reshape() };
    let u: wide::Line = y.to_dm(&mut device.tdma);
    wide::write_lines(device, &kept, &added, &from, &u)
}

/// Eight of the slices' 40 outputs' weights.
type Weights8 = front::Dm<f8e4m3, m![Col % 8, In]>;

/// FP8 weights as BF16, on the sub unit beside the main one's passes and under the next part's load: through the fetch's
/// table a projection takes 4,433 cycles, from BF16 2,131.
fn beside(device: &mut Device, weights: &Weights8) -> front::Dm<bf16, m![Col % 8, In]> {
    device
        .sub
        .begin(weights.view())
        .fetch::<m![Col % 8, In / 8], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Col % 8, In / 8], m![In % 8]>()
        .cast::<bf16, m![In % 8 # 16]>()
        .commit_trim::<m![In % 8]>()
        .commit()
}

fn part(device: &mut Device, weights: &front::Weights, to: &mut Weights8, block: usize) {
    weights
        .view()
        .tile::<m![Col / 8], 1, m![Half, Part, 1 # 5, Col % 8, In]>(block)
        .to_dm_view(&mut device.tdma, to.view_mut());
}

/// Three of a slice's 12 outputs' weights, one quarter of `wo`, into its place under a pass.
pub(super) fn part_of_wo(device: &mut Device, wo: &back::Weights, up: &mut Up<f8e4m3, m![Out % 12, XIn]>, at: usize) {
    wo.view()
        .tile::<m![Out % 12 / 3], 1, m![Out / 12, 1 # 4, Out % 3, XIn]>(at)
        .to_dm_view(&mut device.tdma, up.view_mut().tile::<m![Out % 12 / 3], 1, m![1 #{!} 4, Out % 3, XIn]>(at));
}

/// The loads under the recurrence's passes: [`flat`]'s six points, in their order, each with the load it
/// carried in a block of sixteen users -- three of a slice's 12 outputs' weights at a time, and the
/// three streams' lines. A block of four users of four tokens fires the same points under its turns'
/// passes, through [`flat4`]'s own.
pub(super) struct Points<'a> {
    wo: &'a back::Weights,
    up: &'a mut Up<f8e4m3, m![Out % 12, XIn]>,
    keep: &'a RowsWide,
    put: &'a RowsWide,
    kept: &'a mut wide::Line,
    added: &'a mut wide::Line,
    late: Option<(&'a RowsWide, &'a mut wide::Line)>,
}

impl<'a> Points<'a> {
    pub(super) fn fire(&mut self, device: &mut Device, at: usize) {
        match at {
            3 => part_of_wo(device, self.wo, self.up, 1),
            4 => wide::lines_view(self.keep).to_dm_view(&mut device.tdma, self.kept.view_mut()),
            0 => {
                part_of_wo(device, self.wo, self.up, 2);
                wide::lines_view(self.put).to_dm_view(&mut device.tdma, self.added.view_mut());
            }
            1 => (),
            5 => {
                if let Some((src, dst)) = self.late.as_mut() {
                    wide::lines_view(src).to_dm_view(&mut device.tdma, dst.view_mut());
                }
            }
            _ => part_of_wo(device, self.wo, self.up, 3),
        }
    }
}

/// Everything after the projections: the block's result; the state the core leaves goes to `final`,
/// under the back's projection.
fn rest<St, S, C, F>(
    device: &mut Device,
    (silu, last): (&front::Dm<f32, m![Grp, Row, Col]>, &front::Dm<f32, m![Grp, Row, Col % 8]>),
    s: St,
    (keep, put): (&RowsWide, &RowsWide),
    (scales, decays, norm, wo): (&Scales, &Decays, &back::Norm, &back::Weights),
    prepared: impl FnOnce(&mut Device),
    late: Option<(&RowsWide, &mut wide::Line)>,
    kept_added: (&mut wide::Line, &mut wide::Line),
    state: S,
    core: C,
    finish: F,
) -> DmTensor<bf16, Chip, m![UGrp], m![User # 256], m![Out]>
where
    C: FnOnce(
        &mut Device,
        St,
        Dm<m![Four, Round, Kd]>,
        Dm<m![Many, Round, Vr]>,
        &mut Points,
    ) -> (Dm<m![Round, Vr]>, St),
    F: FnOnce(&mut Device, St, S),
{
    // Through HBM, from where the slices' views load in 8,100 cycles against 25,100 from slice to slice.
    let silu: HbmTensor<f32, Chip, m![Half, Part, Grp, Row, Col]> = silu.to_hbm(&mut device.tdma);
    let last: HbmTensor<f32, Chip, m![Half, Part, Grp, Row, Col % 8]> = last.to_hbm(&mut device.tdma);
    // SAFETY (all): the 512 slices of 40 outputs as `mistral5_gdp_prep` counts them, users 2 Round + Two in order.
    let heads = unsafe {
        silu.view().reshape::<Chip, m![Hg, Hh # 16, Four, Quarter, Round, Two, Block, Vr]>()
    };
    let raw: P<m![Four, Quarter, Block = 4, Vr]> = heads
        .tile::<m![Block], 4, m![Hg, Hh # 16, Four, Quarter, Round, Two, Block = 4 # 5, Vr]>(0)
        .to_dm(&mut device.tdma);
    let raw: P<m![Four, Kd]> = unsafe { raw.reshape() };
    let lengths: P<m![Four, Eight]> = scales.to_dm(&mut device.tdma);
    let rates: P<m![Duo, Eight]> = decays.to_dm(&mut device.tdma);
    let plain = unsafe { last.view().reshape::<Chip, m![Hg, Third, Hh # 16, Four, Round, Two, Eight]>() };
    let ones: P<m![Four, Eight]> =
        plain.tile::<m![Third], 1, m![Hg, 1 # 4, Hh # 16, Four, Round, Two, Eight]>(3).to_dm(&mut device.tdma);
    let normed = normalise(device, &raw, &lengths);
    let mut all: Dm<m![Many, Round, Vr]> = DmTensor::new();
    let first = unsafe {
        silu.view().reshape::<Chip, m![Hg, Hh # 16, Many = 2, Vc, Round, Two, Block, Vr]>()
    };
    first
        .tile::<m![Block], 1, m![Hg, Hh # 16, Many = 2, Vc, Round, Two, 1 # 5, Vr]>(4)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 2, m![Many = 2 #{!} 8, Round, Vr]>(0));
    let rest = unsafe {
        silu.view().reshape::<Chip, m![Hg, Third, Hh / 4 # 4, Duo, Vc, Round, Two, Hh % 4 # 5, Vr]>()
    };
    let rest = rest.tile::<m![Third], 1, m![Hg, 1 # 4, Hh / 4 # 4, Duo, Vc, Round, Two, Hh % 4 # 5, Vr]>(3);
    rest.tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Round, Two, Hh % 4 # 5, Vr]>(0)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Many], 1, m![1 #{!} 8, Round, Vr]>(2));
    let z: Dm<m![Round, Vr]> = rest
        .tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Round, Two, Hh % 4 # 5, Vr]>(1)
        .to_dm(&mut device.tdma);
    let few = scalars(device, &ones, &rates, &lengths, &normed);
    prepared(device);
    let keys = to_heads(device, &normed, &few, &mut all);

    // Three of a slice's 12 outputs' weights at a time, each under a pass as long as their load (the sums over the state),
    // and the short loads under the shorter passes: whole they kept the passes waiting for 14,000 cycles.
    let mut up: Up<f8e4m3, m![Out % 12, XIn]> = DmTensor::new();
    part_of_wo(device, wo, &mut up, 0);
    let (kept_line, added_line) = kept_added;
    let mut points = Points {
        wo,
        up: &mut up,
        keep,
        put,
        kept: kept_line,
        added: added_line,
        late,
    };
    let (o, s) = core(device, s, keys, all, &mut points);
    back::back(device, &up, &o, &z, norm, |device| finish(device, s, state))
}
