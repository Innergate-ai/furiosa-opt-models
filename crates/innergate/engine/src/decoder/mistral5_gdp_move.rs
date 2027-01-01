//! NemoChonk (Mistral 5)'s users moving between the two kinds of step (innergate, 2027-01-01).
//!
//! The decode step of sixteen users keeps each user's state in [`super::mistral5_gdp16::State`] and
//! the last three projections before the convolution in [`super::mistral5_gdp_front::Tail`]. The
//! guessing step keeps the same per-user bytes elsewhere in the HBM pools, at places named by byte
//! offsets. These three kernels move the users between the two: a state home from its place, a tail
//! out to the guessing step's runs, and a tail home from its place.
//!
//! The values are moved, never computed: the bits stay. A state's place is a row of
//! `[Hg, Hh, Vc, Kd, Vr]` f32, the bytes of one user's part of `State`; the gather
//! ([`state_home16`]) takes each slice's eight rounds' `[Kd, Vr]` from the place `of` names, as
//! [`super::mistral5_gdp_flat::gdp_flat4x4`] gathers the guessing step's starts. A tail's guessing
//! place is one user's three projections `[Three, Col]` in a run of 240 bytes, oldest first;
//! [`tail_home16`] gathers those runs as [`super::mistral5_gdp_front4`]'s front gathers its old
//! three, and [`tail_out16`] lays the tail out the same way for the guessing step to read.
//!
//! The tail's `[Tap, Grp, Col, Row]` and the runs' `[User16, Three, Col]` name the same bytes in
//! different orders (user `u = 8 Grp + Row`, `Three` the `Tap`), so the order is turned with the
//! transpose engine, as [`super::mistral5_gdp_front::convolve`] turns it, and the views and stores
//! are reshaped so both sides name the same axes.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp16::{Chip, Dm, Round, State, Two};
use super::mistral5_gdp_front::{Col, Grp, Half, Part, Row, Tail};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![User16 = 16, Three = 3, Raw = 128];

/// The tail kernels' data memory: the two clusters of the front, the 256 slices.
type TailDm<E> = DmTensor<bf16, Chip, m![Half], m![Part], E>;

/// [`state_home16`]' table: the byte offset of the `[Kd, Vr]` of the place each user starts from,
/// one a (slice, round). The table's axes are the gather's domain, `[Two, Hg, Hh, Vc, Round]`;
/// entry `(t, h, j, c, r)` is user `2r + t`'s place's bytes at `(h, j, c)`.
pub type StatePlaces = HbmTensor<i32, Chip, m![Two, Hg, Hh, Vc, Round]>;

/// [`tail_home16`]' table: the byte offset of every slice's and user's 240 bytes, `[Half, Part,
/// User16]`.
pub type OldPlaces = HbmTensor<i32, Chip, m![Half, Part, User16]>;

/// The guessing step's tails: a slice's and user's three projections `[Three, Col]` in one run of
/// 240 bytes, oldest first.
pub type Olds = HbmTensor<bf16, Chip, m![Half, Part, User16, Three, Col]>;

/// [`StatePlaces`]' contents: user `2r + t` starting at place `of[2r + t]`. A place is one user's
/// `[Hg, Hh, Vc, Kd, Vr]` f32; entry `(t, h, j, c, r)` is that place's `(h, j, c)` block's bytes.
pub(super) fn state_places(of: &[usize; 16]) -> Vec<i32> {
    let per_place = Hg::SIZE * Hh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE;
    let per_block = Kd::SIZE * Vr::SIZE;
    let mut out = Vec::with_capacity(Two::SIZE * Hg::SIZE * Hh::SIZE * Vc::SIZE * Round::SIZE);
    for t in 0..Two::SIZE {
        for h in 0..Hg::SIZE {
            for j in 0..Hh::SIZE {
                for c in 0..Vc::SIZE {
                    for r in 0..Round::SIZE {
                        let block = ((h * Hh::SIZE + j) * Vc::SIZE + c) * per_block;
                        out.push(((of[2 * r + t] * per_place + block) * 4) as i32);
                    }
                }
            }
        }
    }
    out
}

/// [`state_home16`]: every user's state becomes the state at its place of the pool. Each slice's
/// eight rounds' `[Kd, Vr]` is gathered from the place `from` names, all the loads before the one
/// store.
#[device(chip = 1)]
pub fn state_home16(device: &mut Device, pool: &HbmBuffer, from: &StatePlaces, state: &mut State) {
    let gathered: Dm<m![Round, Kd, Vr]> = HbmTensorView::<f32, Chip, m![Kd, Vr]>::gather_buffer(pool)
        .by_byte_offsets(from)
        .to_dm(&mut device.tdma);
    gathered.view().to_hbm_view(&mut device.tdma, state.view_mut());
}

/// [`tail_out16`]: the tail's `[Tap, Grp, Col, Row]` turned into `[User16, Three, Col]`, a user's three projections in
/// one run of 240 bytes; a slice's 16 users are 3,840 bytes, whole 256s as a store wants them.
#[device(chip = 1)]
pub fn tail_out16(device: &mut Device, tail: &Tail, olds: &mut Olds) {
    // SAFETY: the tail's three taps under the name of the three.
    let tail = unsafe { tail.view().reshape::<Chip, m![Half, Part, Three, Grp, Col, Row]>() };
    let tail: TailDm<m![Three, Grp, Col, Row]> = tail.to_dm(&mut device.tdma);
    let turned: TailDm<m![Grp, Row, Three, Col]> = device
        .main
        .begin(tail.view())
        .fetch::<m![Three, Grp, Col], m![Row]>()
        .collect::<m![Three, Grp, Col], m![Row # 16]>()
        .transpose::<m![Three, Grp, Col / 4, Row], m![Col % 4 # 16]>()
        .commit_trim::<m![Col % 4]>()
        .commit();
    // SAFETY: user 8 Grp + Row, the same order.
    let turned: TailDm<m![User16, Three, Col]> = unsafe { turned.reshape() };
    turned.view().to_hbm_view(&mut device.tdma, olds.view_mut());
}

/// [`tail_home16`]: user `u`'s 240 bytes `[Three, Col]` come from the byte offset the table names and are turned into
/// the tail's `[Tap, Grp, Col, Row]`.
#[device(chip = 1)]
pub fn tail_home16(device: &mut Device, pool: &HbmBuffer, from: &OldPlaces, tail: &mut Tail) {
    // 256 bytes, the last 16 for nothing: the firmware stops at a gather of pieces of 240. So the pool goes on by 16
    // bytes after the last place.
    let old: TailDm<m![User16, Raw]> = HbmTensorView::<bf16, Chip, m![Raw]>::gather_buffer(pool)
        .by_byte_offsets(from)
        .to_dm(&mut device.tdma);
    // SAFETY: user 8 Grp + Row, the same order.
    let old: TailDm<m![Grp, Row, (Three, Col) # 128]> = unsafe { old.reshape() };
    let turned: TailDm<m![Three, Grp, Col, Row]> = device
        .main
        .begin(old.view())
        .fetch::<m![Three, Grp, Col / 8, Row], m![Col % 8]>()
        .collect::<m![Three, Grp, Col / 8, Row], m![Col % 8 # 16]>()
        .transpose::<m![Three, Grp, Col / 8, Row / 4, Col % 8], m![Row % 4 # 16]>()
        .commit_trim::<m![Row % 4]>()
        .commit();
    // SAFETY: the three under the name of the tail's taps.
    let tail = unsafe { tail.view_mut().reshape::<Chip, m![Half, Part, Three, Grp, Col, Row]>() };
    turned.view().to_hbm_view(&mut device.tdma, tail);
}

/// [`OldPlaces`]' contents: user `u`'s projections `first[u]` and the two after it, of the run `u` of `per_user`
/// projections a slice, in a part of the pool that begins at byte `base[u]`.
pub(super) fn old_places(base: &[usize; 16], users: usize, per_user: usize, place: &[(usize, usize); 16]) -> Vec<i32> {
    let one = Col::SIZE * 2;
    (0..Half::SIZE * Part::SIZE)
        .flat_map(|slice| (0..16).map(move |u| (base[u] + ((slice * users + place[u].0) * per_user + place[u].1) * one) as i32))
        .collect()
}

/// Writes `bytes` over the whole buffer.
async fn fill(device: &mut Device, buffer: &HbmBuffer, bytes: Vec<u8>) -> io::Result<()> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut all = buffer.alias(..).map_err(other)?;
    device.pdma.to_hbm(vec![(&bytes[..], all.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)
}

/// The three kernels against the host's own moves: the values that differ, those that differ after a tail went out and
/// home, and the microseconds of each kernel's third launch.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use super::mistral5_gdp_block::{alloc, upload};
    use super::mistral5_layer::read;
    use super::qwen4_arena::tensor;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |bytes: usize| -> Vec<u8> {
        let mut all = Vec::with_capacity(bytes);
        while all.len() < bytes {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            all.extend_from_slice(&seed.to_le_bytes());
        }
        all
    };
    let table = |values: Vec<i32>| values.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<u8>>();
    let differ = |a: &[u8], b: &[u8], size: usize| {
        if a.len() != b.len() { f64::INFINITY } else { a.chunks(size).zip(b.chunks(size)).filter(|(a, b)| a != b).count() as f64 }
    };
    let of = [40, 1, 17, 3, 47, 0, 21, 33, 8, 9, 10, 11, 12, 13, 14, 46];
    let mut report = Vec::new();

    let place = Hg::SIZE * Hh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE * 4;
    let states = random(48 * place);
    let (pool, from) = (upload(device, states.clone()).await?, upload(device, table(state_places(&of))).await?);
    let home = alloc(device, 16 * place)?;
    let mut us = 0.0;
    for _ in 0..3 {
        fill(device, &home, vec![0xff; 16 * place]).await?;
        let (from, mut state): (StatePlaces, State) = (tensor(&from)?, tensor(&home)?);
        let started = Instant::now();
        launch(state_home16, (&mut *device, &pool, &from, &mut state)).await.map_err(other)?;
        us = started.elapsed().as_secs_f64() * 1e6;
    }
    let want: Vec<u8> = of.iter().flat_map(|&at| states[at * place..][..place].iter().copied()).collect();
    report.push(("gdpmove states that differ".to_string(), differ(&read(device, &home).await?, &want, 4)));
    report.push(("gdpmove state_home16 third launch us".to_string(), us));
    drop((pool, home));

    // The tail [slice, tap, group, column, row], the olds [slice, user, tap, column].
    let (slices, columns) = (Half::SIZE * Part::SIZE, Col::SIZE);
    let size = slices * 3 * 16 * columns * 2;
    let turn = |olds: &[u8]| -> Vec<u8> {
        let mut tail = vec![0; olds.len()];
        for (at, value) in olds.chunks_exact(2).enumerate() {
            let (column, tap, user, slice) = (at % columns, at / columns % 3, at / columns / 3 % 16, at / columns / 48);
            let to = (((slice * 3 + tap) * 2 + user / 8) * columns + column) * 8 + user % 8;
            tail[to * 2..][..2].copy_from_slice(value);
        }
        tail
    };
    let olds = random(size);
    let (tail, out) = (upload(device, turn(&olds)).await?, alloc(device, size)?);
    for _ in 0..3 {
        fill(device, &out, vec![0xff; size]).await?;
        let (tail, mut out): (Tail, Olds) = (tensor(&tail)?, tensor(&out)?);
        let started = Instant::now();
        launch(tail_out16, (&mut *device, &tail, &mut out)).await.map_err(other)?;
        us = started.elapsed().as_secs_f64() * 1e6;
    }
    report.push(("gdpmove tails out that differ".to_string(), differ(&read(device, &out).await?, &olds, 2)));
    report.push(("gdpmove tail_out16 third launch us".to_string(), us));

    // Home again from there, then from runs of eight behind them, users and projections mixed.
    let runs = random(slices * 4 * 8 * columns * 2);
    let pool = upload(device, [&olds[..], &runs].concat()).await?;
    let plain = std::array::from_fn(|u| (u, 0));
    let mixed: [(usize, usize); 16] = std::array::from_fn(|u| (u * 7 % 4, u % 5));
    for (name, base, users, per_user, place, from) in [
        ("gdpmove tails home that differ", 0, 16, 3, plain, &olds),
        ("gdpmove tails home from runs that differ", size, 4, 8, mixed, &runs),
    ] {
        let places = upload(device, table(old_places(&[base; 16], users, per_user, &place))).await?;
        let home = alloc(device, size)?;
        for _ in 0..3 {
            fill(device, &home, vec![0xff; size]).await?;
            let (places, mut home): (OldPlaces, Tail) = (tensor(&places)?, tensor(&home)?);
            let started = Instant::now();
            launch(tail_home16, (&mut *device, &pool, &places, &mut home)).await.map_err(other)?;
            us = started.elapsed().as_secs_f64() * 1e6;
        }
        let mut want = Vec::with_capacity(size);
        for slice in 0..slices {
            for (user, first) in place {
                want.extend_from_slice(&from[((slice * users + user) * per_user + first) * columns * 2..][..3 * columns * 2]);
            }
        }
        report.push((name.to_string(), differ(&read(device, &home).await?, &turn(&want), 2)));
    }
    report.push(("gdpmove tail_home16 third launch us".to_string(), us));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_state_places_by_slice() {
        let of = std::array::from_fn(|u| 47 - u);
        let table = state_places(&of);
        let place = Hg::SIZE * Hh::SIZE * Vc::SIZE * Kd::SIZE * Vr::SIZE * 4;
        assert_eq!(table.len(), Two::SIZE * Hg::SIZE * Hh::SIZE * Vc::SIZE * Round::SIZE);
        // The first slice's rounds are users 0, 2, ...; the other side's first slice has the odd ones.
        assert_eq!(table[1], (45 * place) as i32);
        assert_eq!(table[table.len() / 2 + 7], (32 * place) as i32);
        assert_eq!(table[Round::SIZE], (47 * place + Kd::SIZE * Vr::SIZE * 4) as i32);
    }
}
