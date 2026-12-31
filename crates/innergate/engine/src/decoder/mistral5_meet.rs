//! Where two chips meet in a MoE block that shares the experts (innergate, 2026-12-31): each chip has its own 16 users, the
//! whole weights of all but the experts, and half of every expert (`mistral5_experts_half`), through which go the rows of
//! all 32 users. [`gather32`] brings either chip's latent rows to both; [`meet32`] adds up the halves' partial sums and
//! leaves each chip those of its own users. Each chip counts its own users first, so that both do the same.

use super::mistral5_gdp_block::{Times, timed};
use furiosa_opt_std::prelude::*;
use std::io;

axes![Duo = 2, Blk = 96, Latent = 768, UGrp = 4, User = 8, Whose = 2, Own = 16];

type Both = m![Duo];
/// One launch's partial sums on either chip, `mistral5_experts_half::Partial`.
pub type Partials = HbmTensor<f32, Both, m![Blk % 32, Latent % 256 / 16, UGrp, User, Latent / 256, Latent % 16]>;
/// `mistral5_join::Total` of either chip's own users.
pub type Totals = HbmTensor<f32, Both, m![UGrp % 2, User, Latent]>;
/// Either chip's own latent rows, and all: its own, then the other's.
pub type OwnRows = HbmTensor<bf16, Both, m![Own, Latent]>;
pub type AllRows = HbmTensor<bf16, Both, m![Whose, Own, Latent]>;

type Dm<S, E> = DmTensor<f32, Both, m![1 # 2], S, E>;
type Users = m![Latent % 256 / 16, User, UGrp % 2];
type Values = m![Latent / 256, Latent % 16];

/// Both chips' latent rows on both chips.
#[device(chip = 2)]
pub fn gather32(device: &mut Device, own: &OwnRows, all: &mut AllRows) {
    let mine: DmTensor<bf16, Both, m![1 # 2], m![Own, Latent / 128 # 16], m![Latent % 128]> = own.to_dm(&mut device.tdma);
    let theirs: DmTensor<bf16, Both, m![1 # 2], m![Own, Latent / 128 # 16], m![Latent % 128]> =
        mine.view().chip_shuffle([1, 0]).to_dm::<m![Latent % 128]>(&mut device.tdma);
    mine.view().to_hbm_view(&mut device.tdma, all.view_mut().tile::<m![Whose], 1, m![1 #{!} 2, Own, Latent]>(0));
    theirs.view().to_hbm_view(&mut device.tdma, all.view_mut().tile::<m![Whose], 1, m![1 #{!} 2, Own, Latent]>(1));
}

/// Every chip's own users' sums over up to three launches' blocks and both chips' halves of the experts.
#[device(chip = 2)]
pub fn meet32(device: &mut Device, first: &Partials, second: &Partials, third: &Partials, out: &mut Totals) {
    let mut parts: Dm<
        m![Latent % 256 / 16, Blk % 16],
        m![Blk / 16, UGrp, User, Latent / 256, Latent % 16],
    > = DmTensor::new();
    first.view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 32], 1, m![1 #{!} 3, Blk / 16 % 2, UGrp, User, Latent / 256, Latent % 16]>(0),
    );
    second.view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 32], 1, m![1 #{!} 3, Blk / 16 % 2, UGrp, User, Latent / 256, Latent % 16]>(1),
    );
    third.view().to_dm_view(
        &mut device.tdma,
        parts.view_mut().tile::<m![Blk / 32], 1, m![1 #{!} 3, Blk / 16 % 2, UGrp, User, Latent / 256, Latent % 16]>(1),
    );
    let sums: Dm<Users, m![UGrp / 2, Latent / 256, Latent % 16]> = device
        .main
        .begin(parts.view())
        .fetch::<m![UGrp, User, Latent / 256, Latent % 16 / 8, Blk / 16], m![Latent % 8]>()
        .collect::<m![UGrp, User, Latent / 256, Latent % 16 / 8, Blk / 16], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![UGrp, User, Latent / 256, Latent % 16 / 8, Blk / 16, Latent % 8 / 4], m![Latent % 4]>()
        .vector_intra_slice_reduce::<Blk, m![UGrp, User, Latent / 256, Latent % 16 / 8, Latent % 8 / 4], m![Latent % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![UGrp, User, Latent / 256, Latent % 16 / 8], m![Latent % 8]>()
        .vector_inter_slice_reduce::<Users, m![UGrp / 2, Latent / 256, Latent % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();
    // The second half of a chip's users are the other's own.
    let of = |whose: usize| sums.view().tile::<m![UGrp / 2], 1, m![1 # 2, Latent / 256, Latent % 16]>(whose);
    let (mut mine, mut others): (Dm<Users, Values>, Dm<Users, Values>) = (DmTensor::new(), DmTensor::new());
    of(0).to_dm_view(&mut device.tdma, mine.view_mut());
    of(1).to_dm_view(&mut device.tdma, others.view_mut());
    let theirs: Dm<Users, Values> = others.view().chip_shuffle([1, 0]).to_dm::<Values>(&mut device.tdma);
    let total: Dm<Users, Values> = device
        .main
        .begin_interleaved::<Whose, _, _, _, _, _>(mine.view(), theirs.view())
        .fetch::<m![Latent / 256, Latent % 16 / 8, Whose], m![Latent % 8]>()
        .collect::<m![Latent / 256, Latent % 16 / 8, Whose], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Whose, m![Latent / 256, Latent % 16 / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();
    let mut rows: Dm<m![UGrp % 2, User, Latent / 128 # 16], m![Latent % 128]> = DmTensor::new();
    total.view().to_dm_view(&mut device.tdma, rows.view_mut());
    rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

/// Random numbers through both kernels against the host's sums, and their third launch's microseconds. Needs a device of
/// two chips.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 32) % 65536) as f32 / 32768.0 - 1.0
    };
    const BLOCKS: usize = 32;
    let mut report = Vec::new();
    let one = Own::SIZE * Latent::SIZE;
    let own: Vec<bf16> = (0..2 * one).map(|_| bf16::from_f32(random())).collect();
    let own_rows: OwnRows = HostTensor::<bf16, m![Duo, Own, Latent]>::from_vec(own.clone()).to_hbm(&mut device.pdma).await.map_err(other)?;
    let mut all: AllRows =
        HostTensor::<bf16, m![Duo, Whose, Own, Latent]>::from_vec(vec![bf16::from_f32(9.0); 4 * one]).to_hbm(&mut device.pdma).await.map_err(other)?;
    let mut us = 0.0;
    for _ in 0..3 {
        let mut times = Times::new();
        timed!(times, "gather", gather32, (&mut *device, &own_rows, &mut all));
        us = times.spans[0].1;
    }
    let got = all.to_host::<m![Duo, Whose, Own, Latent]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let wrong = got.iter().enumerate().filter(|&(at, got)| {
        let (chip, whose, at) = (at / (2 * one), at / one % 2, at % one);
        got.to_bits() != own[(chip ^ whose) * one + at].to_bits()
    });
    report.push((format!("gather32: values that differ of {}", 4 * one), wrong.count() as f64));
    report.push(("gather32 us".into(), us));

    // [launch][chip, block, latent % 256 / 16, user, latent / 256, latent % 16]
    let size = 2 * BLOCKS * 32 * Latent::SIZE;
    let parts: Vec<Vec<f32>> = (0..3).map(|_| (0..size).map(|_| random()).collect()).collect();
    let mut on_chip = Vec::new();
    for parts in &parts {
        type Host = m![Duo, Blk % 32, Latent % 256 / 16, UGrp, User, Latent / 256, Latent % 16];
        let part: Partials = HostTensor::<f32, Host>::from_vec(parts.clone()).to_hbm(&mut device.pdma).await.map_err(other)?;
        on_chip.push(part);
    }
    let mut out: Totals =
        HostTensor::<f32, m![Duo, UGrp % 2, User, Latent]>::from_vec(vec![9.0; 2 * one]).to_hbm(&mut device.pdma).await.map_err(other)?;
    for _ in 0..3 {
        let mut times = Times::new();
        timed!(times, "meet", meet32, (&mut *device, &on_chip[0], &on_chip[1], &on_chip[2], &mut out));
        us = times.spans[0].1;
    }
    let got = out.to_host::<m![Duo, UGrp % 2, User, Latent]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let sum = |chip: usize, user: usize, value: usize| -> f64 {
        let mut sum = 0.0;
        for from in 0..2 {
            // Its own users are the other chip's second half.
            let user = if from == chip { user } else { user + 16 };
            for parts in &parts {
                for block in 0..BLOCKS {
                    let at = ((from * BLOCKS + block) * 16 + value % 256 / 16) * 32 + user;
                    sum += f64::from(parts[(at * 3 + value / 256) * 16 + value % 16]);
                }
            }
        }
        sum
    };
    let far = |shift: usize| {
        got.iter().enumerate().fold(0f64, |most, (at, &got)| {
            let off = (f64::from(got) - sum(at / one, (at % one / Latent::SIZE + shift) % 16, at % Latent::SIZE)).abs();
            if off.is_nan() { f64::INFINITY } else { most.max(off) }
        })
    };
    report.push(("meet32: largest error (sums of 192 values within 1)".into(), far(0)));
    report.push(("meet32: control, the next user's (must be large)".into(), far(1)));
    report.push(("meet32 us".into(), us));
    Ok(report)
}
