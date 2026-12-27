//! The recurrence's last rows of a whole decode batch, kept side by side (innergate, E7-87).
//!
//! [`gdn_tokens16_r`] takes the three history rows of all sixteen users from the last three steps'
//! `in_proj_qkv` buffers instead of from every user's own ring. This module owns those buffers, four
//! a layer in turn, and says whose rows they hold. While a user's rows are here, its own ring is
//! behind and `GdnSequence::away` says where they are; every reader of the ring refuses such a
//! sequence ([`GdnSequence::at_home`]). A user that leaves or changes its row has its rows copied home
//! ([`history_home1`], [`history_home4`]); one that comes to a row has them loaded ([`history_load1`],
//! [`history_load4`]). The others stay as they are, so a batch keeps its users' rows ([`keep_rows`]).

use std::collections::HashMap;
use std::io;

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{launch, HbmBuffer};

use super::qwen4_arena::{pending, tensor, Pending};
use super::qwen4_gdn::{
    Chip, GdnSequence, GdnUsers, GdnWeights, Kd, KeyRow, Kh, OutputChunkT, Qkv, QkvHalf, State,
    ValueRow, Vc, Vg, Vr, QKV_ROW,
};
use super::qwen4_front16::{Rows, StreamRows};
use super::qwen4_gdn_layer16::gdn_layer16;
use super::qwen4_gdn_tok::{gdn_tokens16_r, StepGates, StepRows};
use super::qwen4_hc::Gates;
use super::qwen4_head16::WideRows;
use super::qwen4_project::{Experts, Half, Hidden, Wide};

axes![U4 = 4];

/// Four users' rows of a [`StepRows`].
pub type QuadRows = HbmTensor<bf16, Chip, m![U4, Qkv, Kh, Kd]>;

type KeysMut<'a> = (&'a mut KeyRow, &'a mut KeyRow, &'a mut KeyRow);
type ValuesMut<'a> = (&'a mut ValueRow, &'a mut ValueRow, &'a mut ValueRow);
type Keys<'a> = (&'a KeyRow, &'a KeyRow, &'a KeyRow);
type Values<'a> = (&'a ValueRow, &'a ValueRow, &'a ValueRow);

/// User `u`'s q, k and v of one step into the user's own ring.
fn row_home(
    device: &mut Device,
    rows: &QuadRows,
    u: usize,
    q: &mut KeyRow,
    k: &mut KeyRow,
    v: &mut ValueRow,
) {
    rows.view()
        .tile::<m![U4], 1, m![U4 = 1 # U4, Qkv, Kh, Kd]>(u)
        .tile::<m![Qkv], 1, m![U4 = 1 # U4, Qkv = 1 # Qkv, Kh, Kd]>(0)
        .to_hbm_view(&mut device.tdma, q.view_mut());
    rows.view()
        .tile::<m![U4], 1, m![U4 = 1 # U4, Qkv, Kh, Kd]>(u)
        .tile::<m![Qkv], 1, m![U4 = 1 # U4, Qkv = 1 # Qkv, Kh, Kd]>(1)
        .to_hbm_view(&mut device.tdma, k.view_mut());
    // SAFETY: half 1 of a row is its v part, [Kh, Vg, Vc, Vr].
    let halves: HbmTensorView<'_, bf16, Chip, m![U4, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.view().reshape() };
    halves
        .tile::<m![U4], 1, m![U4 = 1 # U4, QkvHalf, Kh, Vg, Vc, Vr]>(u)
        .tile::<m![QkvHalf], 1, m![U4 = 1 # U4, QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_hbm_view(&mut device.tdma, v.view_mut());
}

/// User `u`'s q, k and v of one step from the user's own ring.
fn row_load(
    device: &mut Device,
    rows: &mut QuadRows,
    u: usize,
    q: &KeyRow,
    k: &KeyRow,
    v: &ValueRow,
) {
    q.view().to_hbm_view(
        &mut device.tdma,
        rows.view_mut()
            .tile::<m![U4], 1, m![U4 = 1 #{!} U4, Qkv, Kh, Kd]>(u)
            .tile::<m![Qkv], 1, m![U4 = 1 #{!} U4, Qkv = 1 #{!} Qkv, Kh, Kd]>(0),
    );
    k.view().to_hbm_view(
        &mut device.tdma,
        rows.view_mut()
            .tile::<m![U4], 1, m![U4 = 1 #{!} U4, Qkv, Kh, Kd]>(u)
            .tile::<m![Qkv], 1, m![U4 = 1 #{!} U4, Qkv = 1 #{!} Qkv, Kh, Kd]>(1),
    );
    // SAFETY: as in [`row_home`].
    let halves: HbmTensorViewMut<'_, bf16, Chip, m![U4, QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.view_mut().reshape() };
    v.view().to_hbm_view(
        &mut device.tdma,
        halves
            .tile::<m![U4], 1, m![U4 = 1 #{!} U4, QkvHalf, Kh, Vg, Vc, Vr]>(u)
            .tile::<m![QkvHalf], 1, m![U4 = 1 #{!} U4, QkvHalf = 1 #{!} QkvHalf, Kh, Vg, Vc, Vr]>(1),
    );
}

/// Four users' last three rows, oldest first, from the steps' buffers into the users' own rings.
#[device(chip = 1)]
pub fn history_home4(
    device: &mut Device,
    rows: (&QuadRows, &QuadRows, &QuadRows),
    q: (KeysMut<'_>, KeysMut<'_>, KeysMut<'_>, KeysMut<'_>),
    k: (KeysMut<'_>, KeysMut<'_>, KeysMut<'_>, KeysMut<'_>),
    v: (ValuesMut<'_>, ValuesMut<'_>, ValuesMut<'_>, ValuesMut<'_>),
) {
    row_home(device, rows.0, 0, q.0.0, k.0.0, v.0.0);
    row_home(device, rows.1, 0, q.0.1, k.0.1, v.0.1);
    row_home(device, rows.2, 0, q.0.2, k.0.2, v.0.2);
    row_home(device, rows.0, 1, q.1.0, k.1.0, v.1.0);
    row_home(device, rows.1, 1, q.1.1, k.1.1, v.1.1);
    row_home(device, rows.2, 1, q.1.2, k.1.2, v.1.2);
    row_home(device, rows.0, 2, q.2.0, k.2.0, v.2.0);
    row_home(device, rows.1, 2, q.2.1, k.2.1, v.2.1);
    row_home(device, rows.2, 2, q.2.2, k.2.2, v.2.2);
    row_home(device, rows.0, 3, q.3.0, k.3.0, v.3.0);
    row_home(device, rows.1, 3, q.3.1, k.3.1, v.3.1);
    row_home(device, rows.2, 3, q.3.2, k.3.2, v.3.2);
}

/// [`history_home4`] the other way: four users' last three rows from their own rings.
#[device(chip = 1)]
pub fn history_load4(
    device: &mut Device,
    rows: (&mut QuadRows, &mut QuadRows, &mut QuadRows),
    q: (Keys<'_>, Keys<'_>, Keys<'_>, Keys<'_>),
    k: (Keys<'_>, Keys<'_>, Keys<'_>, Keys<'_>),
    v: (Values<'_>, Values<'_>, Values<'_>, Values<'_>),
) {
    row_load(device, rows.0, 0, q.0.0, k.0.0, v.0.0);
    row_load(device, rows.1, 0, q.0.1, k.0.1, v.0.1);
    row_load(device, rows.2, 0, q.0.2, k.0.2, v.0.2);
    row_load(device, rows.0, 1, q.1.0, k.1.0, v.1.0);
    row_load(device, rows.1, 1, q.1.1, k.1.1, v.1.1);
    row_load(device, rows.2, 1, q.1.2, k.1.2, v.1.2);
    row_load(device, rows.0, 2, q.2.0, k.2.0, v.2.0);
    row_load(device, rows.1, 2, q.2.1, k.2.1, v.2.1);
    row_load(device, rows.2, 2, q.2.2, k.2.2, v.2.2);
    row_load(device, rows.0, 3, q.3.0, k.3.0, v.3.0);
    row_load(device, rows.1, 3, q.3.1, k.3.1, v.3.1);
    row_load(device, rows.2, 3, q.3.2, k.3.2, v.3.2);
}

/// One user's rows of a [`StepRows`].
pub type OneRows = HbmTensor<bf16, Chip, m![Qkv, Kh, Kd]>;

/// One user's q, k and v of one step into its own ring.
fn one_home(device: &mut Device, rows: &OneRows, q: &mut KeyRow, k: &mut KeyRow, v: &mut ValueRow) {
    rows.view()
        .tile::<m![Qkv], 1, m![Qkv = 1 # Qkv, Kh, Kd]>(0)
        .to_hbm_view(&mut device.tdma, q.view_mut());
    rows.view()
        .tile::<m![Qkv], 1, m![Qkv = 1 # Qkv, Kh, Kd]>(1)
        .to_hbm_view(&mut device.tdma, k.view_mut());
    // SAFETY: as in [`row_home`].
    let halves: HbmTensorView<'_, bf16, Chip, m![QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.view().reshape() };
    halves
        .tile::<m![QkvHalf], 1, m![QkvHalf = 1 # QkvHalf, Kh, Vg, Vc, Vr]>(1)
        .to_hbm_view(&mut device.tdma, v.view_mut());
}

/// One user's q, k and v of one step from its own ring.
fn one_load(device: &mut Device, rows: &mut OneRows, q: &KeyRow, k: &KeyRow, v: &ValueRow) {
    q.view().to_hbm_view(
        &mut device.tdma,
        rows.view_mut().tile::<m![Qkv], 1, m![Qkv = 1 #{!} Qkv, Kh, Kd]>(0),
    );
    k.view().to_hbm_view(
        &mut device.tdma,
        rows.view_mut().tile::<m![Qkv], 1, m![Qkv = 1 #{!} Qkv, Kh, Kd]>(1),
    );
    // SAFETY: as in [`row_home`].
    let halves: HbmTensorViewMut<'_, bf16, Chip, m![QkvHalf, Kh, Vg, Vc, Vr]> =
        unsafe { rows.view_mut().reshape() };
    v.view().to_hbm_view(
        &mut device.tdma,
        halves.tile::<m![QkvHalf], 1, m![QkvHalf = 1 #{!} QkvHalf, Kh, Vg, Vc, Vr]>(1),
    );
}

/// [`history_home4`] for one user.
#[device(chip = 1)]
pub fn history_home1(
    device: &mut Device,
    rows: (&OneRows, &OneRows, &OneRows),
    q: KeysMut<'_>,
    k: KeysMut<'_>,
    v: ValuesMut<'_>,
) {
    one_home(device, rows.0, q.0, k.0, v.0);
    one_home(device, rows.1, q.1, k.1, v.1);
    one_home(device, rows.2, q.2, k.2, v.2);
}

/// [`history_load4`] for one user.
#[device(chip = 1)]
pub fn history_load1(
    device: &mut Device,
    rows: (&mut OneRows, &mut OneRows, &mut OneRows),
    q: Keys<'_>,
    k: Keys<'_>,
    v: Values<'_>,
) {
    one_load(device, rows.0, q.0, k.0, v.0);
    one_load(device, rows.1, q.1, k.1, v.1);
    one_load(device, rows.2, q.2, k.2, v.2);
}

/// Where a sequence's last three rows are while its own ring is behind: row `row` of the layer's
/// buffers, as long as that row's load is still number `load`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Away {
    row: usize,
    load: u64,
}

/// One layer's four step buffers. Step `clock` writes buffer `clock % 4`; the three before it hold
/// the history of the sequence whose load is `loads[row]`; 0 is nobody's.
struct StepRing {
    bufs: [HbmBuffer; 4],
    clock: usize,
    loads: [u64; 16],
}

impl Away {
    pub fn row(&self) -> usize {
        self.row
    }
}

/// Every layer's [`StepRing`], made on first use.
#[derive(Default)]
pub struct StepRings {
    layers: HashMap<usize, StepRing>,
    loads: u64,
}

/// `QWEN4_TOKENS16R=0`: every user's rows stay in its own ring. Read once.
pub fn tokens16r() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_TOKENS16R").map_or(true, |v| v != "0"))
}

/// `QWEN4_LAYER16=0`: a layer's front, projection, token and back as four launches. Read once.
pub fn layer16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("QWEN4_LAYER16").map_or(true, |v| v != "0")
            && super::qwen4_front16::front16()
            && super::qwen4_front16::front16_split()
            && super::qwen4_front16_lap::front16_lap()
            && super::qwen4_back16::back16()
    })
}

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

fn four<T>(items: Vec<T>) -> io::Result<(T, T, T, T)> {
    let [a, b, c, d]: [T; 4] = items
        .try_into()
        .map_err(|_| io::Error::other("a launch takes four users"))?;
    Ok((a, b, c, d))
}

impl StepRing {
    /// Rows `4 group..4 group + 4` of the three history buffers, oldest first.
    fn quads(&self, group: usize) -> io::Result<[QuadRows; 3]> {
        let quad = |age: usize| -> io::Result<QuadRows> {
            let rows = 4 * group * QKV_ROW..4 * (group + 1) * QKV_ROW;
            tensor(&self.bufs[(self.clock + 1 + age) % 4].alias(rows).map_err(other)?)
        };
        Ok([quad(0)?, quad(1)?, quad(2)?])
    }

    /// To the next step, after one of `users` users: it wrote nothing of use into the rows past theirs.
    fn advance(&mut self, users: usize) {
        self.clock += 1;
        self.loads[users..].fill(0);
    }

    /// Row `row` of the three history buffers, oldest first.
    fn ones(&self, row: usize) -> io::Result<[OneRows; 3]> {
        let one = |age: usize| -> io::Result<OneRows> {
            let rows = row * QKV_ROW..(row + 1) * QKV_ROW;
            tensor(&self.bufs[(self.clock + 1 + age) % 4].alias(rows).map_err(other)?)
        };
        Ok([one(0)?, one(1)?, one(2)?])
    }
}

/// The ring slots of the last three tokens of a sequence that has seen `seen`, oldest first.
fn last3(seen: usize) -> [usize; 3] {
    [(seen + 1) % 4, (seen + 2) % 4, (seen + 3) % 4]
}

type FourStates<'a> = (&'a mut State, &'a mut State, &'a mut State, &'a mut State);

/// The states of one token of `sequences`, each one token further, and of spares up to sixteen.
fn states16<'a>(
    sequences: &'a mut [&mut GdnSequence],
    spares: &'a mut [GdnSequence; 3],
) -> io::Result<(FourStates<'a>, FourStates<'a>, FourStates<'a>, FourStates<'a>)> {
    let missing = 16 - sequences.len();
    let mut states: Vec<&mut State> = Vec::with_capacity(16);
    for sequence in sequences.iter_mut() {
        sequence.seen += 1;
        states.push(&mut sequence.state);
    }
    states.extend(spares.iter_mut().map(|s| &mut s.state).take(missing));
    let mut states = states.into_iter();
    let mut quad = || four(states.by_ref().take(4).collect());
    Ok((quad()?, quad()?, quad()?, quad()?))
}

/// Three of four slots mutably, in the order of `at` (distinct).
fn three_mut<T>(slots: &mut [T; 4], at: [usize; 3]) -> io::Result<(&mut T, &mut T, &mut T)> {
    let [a, b, c] = slots
        .get_disjoint_mut(at)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok((a, b, c))
}

impl GdnUsers {
    /// The rows of those of `sequences` whose rows of layer `layer` are in its step buffers, home into
    /// their own rings, queued into `work`. The others are left as they are.
    pub fn rows_home<'a>(
        &mut self,
        device: &mut Device,
        layer: usize,
        sequences: impl Iterator<Item = &'a mut GdnSequence>,
        work: &mut Vec<Pending>,
    ) -> io::Result<()> {
        let mut by_row: [Option<&mut GdnSequence>; 16] = Default::default();
        let mut any = false;
        for sequence in sequences {
            let Some(away) = sequence.away else { continue };
            let ring = self.rings.layers.get(&layer);
            let held = ring.is_some_and(|ring| ring.loads[away.row] == away.load);
            if !held || by_row[away.row].is_some() {
                return Err(io::Error::other(format!(
                    "layer {layer}: the recurrence rows of a sequence are gone from the step buffers"
                )));
            }
            by_row[away.row] = Some(sequence);
            any = true;
        }
        if !any {
            return Ok(());
        }
        let ring = &self.rings.layers[&layer];
        for (group, rows) in by_row.chunks_exact_mut(4).enumerate() {
            // One launch of four users costs as much as three or four of one.
            if rows.iter().flatten().count() < 3 {
                for (i, slot) in rows.iter_mut().enumerate() {
                    let Some(sequence) = slot.take() else { continue };
                    let [r0, r1, r2] = ring.ones(4 * group + i)?;
                    sequence.away = None;
                    let at = last3(sequence.seen);
                    let args = (
                        &mut *device,
                        (&r0, &r1, &r2),
                        three_mut(&mut sequence.q, at)?,
                        three_mut(&mut sequence.k, at)?,
                        three_mut(&mut sequence.v, at)?,
                    );
                    work.push(pending(launch(history_home1, args).submit()));
                }
                continue;
            }
            let [r0, r1, r2] = ring.quads(group)?;
            let mut spares = self.spares.iter_mut();
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for row in rows {
                let sequence = match row.take() {
                    Some(sequence) => {
                        sequence.away = None;
                        sequence
                    }
                    None => spares.next().ok_or_else(|| io::Error::other("three spares"))?,
                };
                let at = last3(sequence.seen);
                q.push(three_mut(&mut sequence.q, at)?);
                k.push(three_mut(&mut sequence.k, at)?);
                v.push(three_mut(&mut sequence.v, at)?);
            }
            let args = (&mut *device, (&r0, &r1, &r2), four(q)?, four(k)?, four(v)?);
            work.push(pending(launch(history_home4, args).submit()));
        }
        Ok(())
    }

    /// Layer `layer`'s step buffers made ready for `sequences` (user `u` on row `u`), and the buffer
    /// this step's `in_proj_qkv` rows go into; [`Self::ring_step`] with the same sequences is next.
    pub fn ring_front(
        &mut self,
        device: &mut Device,
        layer: usize,
        sequences: &mut [&mut GdnSequence],
        work: &mut Vec<Pending>,
    ) -> io::Result<HbmBuffer> {
        if !(13..=16).contains(&sequences.len()) {
            return Err(io::Error::other("the step buffers take 13 to 16 users"));
        }
        if !self.rings.layers.contains_key(&layer) {
            let buffer = || HbmBuffer::alloc(device, StepRows::size()).map_err(other);
            let bufs = [buffer()?, buffer()?, buffer()?, buffer()?];
            let ring = StepRing { bufs, clock: 0, loads: [0; 16] };
            self.rings.layers.insert(layer, ring);
        }
        let loads = self.rings.layers[&layer].loads;
        let stays: Vec<bool> = (sequences.iter().enumerate())
            .map(|(row, s)| s.away == Some(Away { row, load: loads[row] }))
            .collect();
        if stays.contains(&false) {
            // Whoever changes its row goes home first: another may be loaded over its old one.
            let moving = sequences.iter_mut().zip(&stays).filter(|(_, stays)| !**stays);
            self.rows_home(device, layer, moving.map(|(s, _)| &mut **s), work)?;
            for group in 0..4 {
                let rows = 4 * group..(4 * group + 4).min(sequences.len());
                let coming: Vec<usize> = rows.clone().filter(|&row| !stays[row]).collect();
                for &row in &coming {
                    sequences[row].at_home()?;
                }
                if coming.len() < 3 || coming.len() < rows.len() {
                    for &row in &coming {
                        let [mut r0, mut r1, mut r2] = self.rings.layers[&layer].ones(row)?;
                        let sequence: &GdnSequence = &*sequences[row];
                        let [a, b, c] = last3(sequence.seen);
                        let args = (
                            &mut *device,
                            (&mut r0, &mut r1, &mut r2),
                            (&sequence.q[a], &sequence.q[b], &sequence.q[c]),
                            (&sequence.k[a], &sequence.k[b], &sequence.k[c]),
                            (&sequence.v[a], &sequence.v[b], &sequence.v[c]),
                        );
                        work.push(pending(launch(history_load1, args).submit()));
                    }
                } else {
                    let [mut r0, mut r1, mut r2] = self.rings.layers[&layer].quads(group)?;
                    let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
                    let mut spares = self.spares.iter();
                    for row in 4 * group..4 * group + 4 {
                        let sequence: &GdnSequence = match sequences.get(row) {
                            Some(sequence) => sequence,
                            None => spares.next().ok_or_else(|| io::Error::other("three spares"))?,
                        };
                        let [a, b, c] = last3(sequence.seen);
                        q.push((&sequence.q[a], &sequence.q[b], &sequence.q[c]));
                        k.push((&sequence.k[a], &sequence.k[b], &sequence.k[c]));
                        v.push((&sequence.v[a], &sequence.v[b], &sequence.v[c]));
                    }
                    let args = (&mut *device, (&mut r0, &mut r1, &mut r2), four(q)?, four(k)?, four(v)?);
                    work.push(pending(launch(history_load4, args).submit()));
                }
                for row in coming {
                    self.rings.loads += 1;
                    let load = self.rings.loads;
                    sequences[row].away = Some(Away { row, load });
                    self.rings.layers.get_mut(&layer).expect("made above").loads[row] = load;
                }
            }
        }
        let ring = &self.rings.layers[&layer];
        ring.bufs[ring.clock % 4].alias(..).map_err(other)
    }

    /// A whole layer for every user of [`Self::ring_front`] in one launch, [`gdn_layer16`]: its front,
    /// the projection into the step's buffer, [`Self::ring_step`]'s token and the back.
    #[allow(clippy::too_many_arguments)]
    pub fn ring_layer(
        &mut self,
        device: &mut Device,
        layer: usize,
        sequences: &mut [&mut GdnSequence],
        parts: &super::qwen4_prefill::GdnParts<'_>,
        offsets: &Rows<Wide>,
        h: &mut StreamRows,
        between: (&mut Rows<Hidden>, &mut Rows<Gates>, &mut Rows<Half>, &mut Rows<Experts>),
        out: &HbmBuffer,
        work: &mut Vec<Pending>,
    ) -> io::Result<()> {
        let (codes, scales) = (parts.wide16.as_ref())
            .ok_or_else(|| io::Error::other("the step buffers take the rows of `wide16`"))?;
        let ring = (self.rings.layers.get_mut(&layer))
            .ok_or_else(|| io::Error::other("a step without its buffers"))?;
        let step = |age: usize| -> io::Result<StepRows> { tensor(&ring.bufs[(ring.clock + 1 + age) % 4]) };
        let (r0, r1, r2) = (step(0)?, step(1)?, step(2)?);
        let mut newest: WideRows = tensor(&ring.bufs[ring.clock % 4])?;
        let mut o: OutputChunkT = tensor(out)?;
        let states = states16(sequences, &mut self.spares)?;
        let weights = parts.conv;
        let args = (
            &mut *device,
            offsets,
            parts.mixer,
            (parts.inputs.1, parts.inputs.2),
            (codes, *scales),
            states,
            (&r0, &r1, &r2),
            (&weights.q_taps, &weights.k_taps, &weights.v_taps),
            (&weights.shift, &weights.sign, &weights.factor),
            (parts.tiled, parts.out),
            h,
            between,
            &mut newest,
            &mut o,
        );
        work.push(pending(launch(gdn_layer16, args).submit()));
        ring.advance(sequences.len());
        Ok(())
    }

    /// One token of every user of [`Self::ring_front`], whose buffer holds the step's rows by now.
    #[allow(clippy::too_many_arguments)]
    pub fn ring_step(
        &mut self,
        device: &mut Device,
        weights: &GdnWeights,
        layer: usize,
        sequences: &mut [&mut GdnSequence],
        ab: &HbmBuffer,
        out: &HbmBuffer,
        work: &mut Vec<Pending>,
    ) -> io::Result<()> {
        let ring = (self.rings.layers.get_mut(&layer))
            .ok_or_else(|| io::Error::other("a step without its buffers"))?;
        let step = |age: usize| -> io::Result<StepRows> { tensor(&ring.bufs[(ring.clock + 1 + age) % 4]) };
        let (r0, r1, r2, r3) = (step(0)?, step(1)?, step(2)?, step(3)?);
        let gates: StepGates = tensor(&ab.alias(0..StepGates::size()).map_err(other)?)?;
        let mut o: OutputChunkT = tensor(out)?;
        let states = states16(sequences, &mut self.spares)?;
        let args = (
            &mut *device,
            states,
            (&r0, &r1, &r2, &r3),
            &gates,
            (&weights.q_taps, &weights.k_taps, &weights.v_taps),
            (&weights.shift, &weights.sign, &weights.factor),
            &mut o,
        );
        work.push(pending(launch(gdn_tokens16_r, args).submit()));
        ring.advance(sequences.len());
        Ok(())
    }
}

/// `users` with those whose rows are in the step buffers on the same rows as before, `row` telling
/// which, and the others in the places left: a change of the batch then moves few rows.
pub fn keep_rows<T>(users: Vec<T>, row: impl Fn(&T) -> Option<usize>) -> Vec<T> {
    let n = users.len();
    let mut placed: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let mut rest = Vec::new();
    for user in users {
        match row(&user) {
            Some(at) if at < n && placed[at].is_none() => placed[at] = Some(user),
            _ => rest.push(user),
        }
    }
    let mut rest = rest.into_iter();
    placed.into_iter().filter_map(|user| user.or_else(|| rest.next())).collect()
}

/// The step buffers against every user's own ring over batches that change (innergate): two sets of
/// the same sixteen sequences, one stepped by [`super::qwen4_gdn::submit_tokens4`], the other through
/// the buffers wherever 13 to 16 users run. Users leave, come back, swap rows, start afresh, and run
/// in a small batch in between. Every step's outputs are compared in bits, at the end every state
/// and every ring row the next token reads. Then a batch change is timed against a step.
pub async fn ring_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let mut seed = 0x51ab_77c1_90d3_2e4fu64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut small = |n: usize| (0..n).map(|_| 0.5 * next() - 0.25).collect::<Vec<f32>>();
    let (q, k) = (small(Kh::SIZE * Kd::SIZE * 4), small(Kh::SIZE * Kd::SIZE * 4));
    let v = small(Kh::SIZE * Vg::SIZE * Vc::SIZE * 4 * Vr::SIZE);
    let (mut shift, mut sign, mut factor) = (vec![0f32; 256], vec![0f32; 256], vec![0f32; 256]);
    for head in 0..32 {
        shift[head * 8] = 2.0 * next();
        (sign[head * 8], sign[head * 8 + 1]) = (1.0, -1.0);
        (factor[head * 8], factor[head * 8 + 1]) = (-(4.0 * next()).exp(), -1.0);
    }
    let weights = GdnWeights::new(device, q, k, v, shift, sign, factor).await?;
    let (mut old, mut new) = (Vec::new(), Vec::new());
    for _ in 0..16 {
        old.push(GdnSequence::new(device).await?);
        new.push(GdnSequence::new(device).await?);
    }
    let zero = new[0].snapshot(device).await?;
    let (mut users_o, mut users_n) = (GdnUsers::new(device).await?, GdnUsers::new(device).await?);
    let qkv = HbmBuffer::alloc(device, StepRows::size()).map_err(other)?;
    let ab = HbmBuffer::alloc(device, StepGates::size()).map_err(other)?;
    let out_o = HbmBuffer::alloc(device, OutputChunkT::size()).map_err(other)?;
    let out_n = HbmBuffer::alloc(device, OutputChunkT::size()).map_err(other)?;
    let all: Vec<usize> = (0..16).collect();
    let without = |gone: &[usize]| (0..16).filter(|u| !gone.contains(u)).collect::<Vec<usize>>();
    let mut swapped = all.clone();
    swapped.swap(2, 11);
    // (what, the users by row, steps, a sequence cleared before). The first phase runs every kernel
    // image once and does not count.
    let phases: Vec<(&str, Vec<usize>, usize, Option<usize>)> = vec![
        ("warm", all.clone(), 2, None),
        ("warm", without(&[5]), 1, None),
        ("warm", (0..16).map(|u| match u { 5 => 15, 15 => 5, u => u }).collect(), 1, None),
        ("warm", all[..8].to_vec(), 1, None),
        ("16 users", all.clone(), 6, None),
        ("user 5 left, 15 on its row", (0..15).map(|u| if u == 5 { 15 } else { u }).collect(), 2, None),
        ("user 5 back on the last row", (0..16).map(|u| match u { 5 => 15, 15 => 5, u => u }).collect(), 5, None),
        ("user 12 starts afresh, 5 and 15 swap", all.clone(), 1, Some(12)),
        ("user 5 left", without(&[5]), 2, None),
        ("user 5 back", all.clone(), 1, None),
        ("users 0, 7 and 15 left", without(&[0, 7, 15]), 5, None),
        ("8 users", all[..8].to_vec(), 2, None),
        ("16 users again", all.clone(), 3, None),
        ("user 9 starts afresh", all.clone(), 5, Some(9)),
        ("users 2 and 11 swap rows", swapped, 5, None),
    ];
    let mut report = Vec::new();
    for (index, (what, batch, steps, cleared)) in phases.into_iter().enumerate() {
        if index == 4 {
            for (o, n) in old.iter_mut().zip(&mut new) {
                o.restore(device, &zero).await?;
                n.restore(device, &zero).await?;
            }
        }
        if let Some(u) = cleared {
            old[u].restore(device, &zero).await?;
            new[u].restore(device, &zero).await?;
        }
        let (mut differ, mut count) = (0usize, 0usize);
        for _ in 0..steps {
            let mut bytes = |n: usize| -> Vec<u8> {
                (0..n / 2)
                    .flat_map(|_| bf16::from_f32(2.0 * next() - 1.0).to_bits().to_le_bytes())
                    .collect()
            };
            let (rows, gates) = (bytes(StepRows::size()), bytes(StepGates::size()));
            let mut work = Vec::new();
            // Those that leave go home first, as the engine does.
            let staying = |u: &usize| batch.contains(u);
            let leaving = new.iter_mut().enumerate().filter(|(u, _)| !staying(u)).map(|(_, s)| s);
            users_n.rows_home(device, 0, leaving, &mut work)?;
            let pick = |set: &'_ mut Vec<GdnSequence>| -> Vec<*mut GdnSequence> {
                batch.iter().map(|&u| &mut set[u] as *mut GdnSequence).collect()
            };
            let (po, pn) = (pick(&mut old), pick(&mut new));
            // SAFETY: a batch names distinct sequences, and nothing else touches the sets meanwhile.
            let mut so: Vec<&mut GdnSequence> = po.into_iter().map(|p| unsafe { &mut *p }).collect();
            let mut sn: Vec<&mut GdnSequence> = pn.into_iter().map(|p| unsafe { &mut *p }).collect();
            let ring = batch.len() > 12;
            let target = if ring {
                users_n.ring_front(device, 0, &mut sn, &mut work)?
            } else {
                users_n.rows_home(device, 0, sn.iter_mut().map(|s| &mut **s), &mut work)?;
                qkv.alias(..).map_err(other)?
            };
            super::qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
            let mut places = [qkv.alias(..).map_err(other)?, target, ab.alias(..).map_err(other)?];
            let [a, b, c] = &mut places;
            let pairs = vec![
                (rows.as_slice(), a.slice_mut(0, ..).map_err(other)?),
                (gates.as_slice(), c.slice_mut(0, ..).map_err(other)?),
            ];
            device.pdma.to_hbm(pairs).await.map_err(other)?;
            if ring {
                let pairs = vec![(rows.as_slice(), b.slice_mut(0, ..).map_err(other)?)];
                device.pdma.to_hbm(pairs).await.map_err(other)?;
            }
            super::qwen4_gdn::submit_tokens4(
                device, &weights, &mut users_o, &mut so, &qkv, &ab, &out_o, &mut work,
            )?;
            if ring {
                users_n.ring_step(device, &weights, 0, &mut sn, &ab, &out_n, &mut work)?;
            } else {
                super::qwen4_gdn::submit_tokens4(
                    device, &weights, &mut users_n, &mut sn, &qkv, &ab, &out_n, &mut work,
                )?;
            }
            let read = super::qwen4_arena::finish(device, work, &[&out_o, &out_n]).await?;
            for (i, (x, y)) in read[0].iter().zip(&read[1]).enumerate() {
                // [Kh, Vg, Vc, Chunk = 128, Vr = 8]: the row is `(i / 8) % 128`.
                if (i / 8) % 128 < batch.len() {
                    count += 1;
                    differ += usize::from(x.to_bits() != y.to_bits());
                }
            }
        }
        if index >= 4 {
            report.push((format!("ring {what}, {steps} steps, out differ of {count}"), differ as f64));
        }
    }
    let mut work = Vec::new();
    users_n.rows_home(device, 0, new.iter_mut(), &mut work)?;
    super::qwen4_arena::finish(device, work, &[]).await?;
    let (mut states, mut state_count, mut rows, mut row_count, mut seen) = (0, 0, 0, 0, 0);
    let mut bad = 0;
    for (o, n) in old.iter().zip(&new) {
        let (o, n) = (o.snapshot(device).await?, n.snapshot(device).await?);
        seen += usize::from(o.seen != n.seen);
        state_count += o.state.len();
        bad += n.state.iter().filter(|x| !x.is_finite()).count();
        states += o.state.iter().zip(&n.state).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        for slot in last3(o.seen) {
            for (a, b) in [(&o.q, &n.q), (&o.k, &n.k), (&o.v, &n.v)] {
                row_count += a[slot].len();
                rows += (a[slot].iter().zip(&b[slot])).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
        }
    }
    report.push((format!("ring states differ of {state_count}"), states as f64));
    report.push((format!("ring history rows differ of {row_count}"), rows as f64));
    report.push(("ring token counts differ of 16".into(), seen as f64));
    report.push((format!("ring states of {state_count} non-finite"), bad as f64));
    // A sequence whose rows are away is refused by its other readers.
    let mut work = Vec::new();
    let mut refs: Vec<&mut GdnSequence> = new.iter_mut().collect();
    users_n.ring_front(device, 0, &mut refs, &mut work)?;
    super::qwen4_arena::finish(device, std::mem::take(&mut work), &[]).await?;
    let refused = new[3].snapshot(device).await.is_err();
    report.push(("ring away sequence read, wrong bytes".into(), f64::from(u8::from(!refused))));
    // Time: steps of one batch, then the same with every row going home and back before each step.
    for (what, changing) in [("step", 0), ("step and 1 user", 1), ("step and 16 users", 16), ("step", 0), ("step and 1 user", 1), ("step and 16 users", 16)] {
        let mut work = Vec::new();
        let t = std::time::Instant::now();
        for _ in 0..n {
            let mut refs: Vec<&mut GdnSequence> = new.iter_mut().collect();
            users_n.rows_home(device, 0, refs.iter_mut().take(changing).map(|s| &mut **s), &mut work)?;
            users_n.ring_front(device, 0, &mut refs, &mut work)?;
            users_n.ring_step(device, &weights, 0, &mut refs, &ab, &out_n, &mut work)?;
        }
        super::qwen4_arena::finish(device, work, &[]).await?;
        report.push((format!("ring {what} us"), t.elapsed().as_secs_f64() * 1e6 / n as f64));
    }
    Ok(report)
}
