//! Where two chips meet in a MoE block of prompts whose experts they share (innergate, 2026-12-31), as `mistral5_meet` for
//! a decode step: each chip reads its own prompts, up to 2,048 rows, and runs its half of every expert on the rows of both
//! (`mistral5_experts_half_prompt`). [`theirs512`] and [`theirs2048`] bring the other chip's latent rows; [`meet512`] adds
//! up a chip's halves for its own rows and the other's, trades the latter and norms the whole sums.

use super::mistral5_experts_sum::{ChipDm, Latent, Token, Top, normalise, weigh};
use super::mistral5_gdp_block::{Times, timed};
use furiosa_opt_std::prelude::*;
use std::io;

axes![Duo = 2, Whose = 2, Place = 57344, R512 = 512, R2048 = 2048];

type Both = m![Duo];
type Dm<D, E> = ChipDm<D, Both, E>;
/// The order of a row's values that `mistral5_experts_half_prompt::RowsOut` leaves.
type Order = m![Latent % 256 / 16, Latent / 256, Latent % 16];

pub type Rows<R> = HbmTensor<bf16, Both, m![R, Latent]>;
/// Up to 14 launches' rows.
pub type Pool = HbmTensor<bf16, Both, m![Place, { Order }]>;
/// The byte offsets in `Pool` of ten outputs a token.
pub type At = HbmTensor<i32, Both, m![Token, Top]>;
/// `mistral5_experts_sum::Weights` of a chip's own tokens.
pub type Weights = HbmTensor<f32, Both, m![Token, Top, 1 # 8]>;
pub type Norm = HbmTensor<bf16, Both, m![Latent]>;
pub type Normed = HbmTensor<bf16, Both, m![Token, Latent]>;

macro_rules! theirs {
    ($name:ident, $R:ident) => {
        /// The other chip's rows.
        #[device(chip = 2)]
        pub fn $name(device: &mut Device, own: &Rows<$R>, out: &mut Rows<$R>) {
            let own: DmTensor<bf16, Both, m![$R / 256 % 2], m![$R % 256], m![$R / 512, Latent]> = own.to_dm(&mut device.tdma);
            let theirs: DmTensor<bf16, Both, m![$R / 256 % 2], m![$R % 256], m![$R / 512, Latent]> =
                own.view().chip_shuffle([1, 0]).to_dm::<m![$R / 512, Latent]>(&mut device.tdma);
            theirs.view().to_hbm_view(&mut device.tdma, out.view_mut());
        }
    };
}
theirs!(theirs512, R512);
theirs!(theirs2048, R2048);

/// 512 tokens of either chip: their weighed sums over both halves of the experts, normed. `at` is of a chip's own tokens,
/// `at_others` of the other's.
#[device(chip = 2)]
pub fn meet512(device: &mut Device, pool: &Pool, at: &At, at_others: &At, weights: &Weights, norm: &Norm, out: &mut Normed) {
    let mine: Dm<f32, m![Top, 1 # 8]> = weights.to_dm(&mut device.tdma);
    let others: Dm<f32, m![Top, 1 # 8]> = mine.view().chip_shuffle([1, 0]).to_dm::<m![Top, 1 # 8]>(&mut device.tdma);
    let y: Dm<bf16, m![Top, { Order }]> = pool.gather::<m![Place], Order>().by_byte_offsets(at_others).to_dm(&mut device.tdma);
    let sent = weigh(device, &y, &others);
    let y: Dm<bf16, m![Top, { Order }]> = pool.gather::<m![Place], Order>().by_byte_offsets(at).to_dm(&mut device.tdma);
    let theirs: Dm<f32, m![Latent]> = sent.view().chip_shuffle([1, 0]).to_dm::<m![Latent]>(&mut device.tdma);
    let own = weigh(device, &y, &mine);
    let z: Dm<f32, m![Latent]> = device
        .main
        .begin_interleaved::<Whose, _, _, _, _, _>(own.view(), theirs.view())
        .fetch::<m![Latent / 8, Whose], m![Latent % 8]>()
        .collect::<m![Latent / 8, Whose], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Whose, m![Latent / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit();
    let norm: Dm<bf16, m![Latent]> = norm.to_dm(&mut device.tdma);
    let x = normalise(device, &z, &norm);
    x.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Both, A>> {
    HostTensor::<D, m![Duo, { A }]>::from_vec(values).to_hbm(&mut device.pdma).await.map_err(other)
}

/// Random rows and outputs through the kernels against the host's f64, and their microseconds. Needs a device of two chips.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let (width, tokens, top, places) = (Latent::SIZE, Token::SIZE, Top::SIZE, Place::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as usize
    };
    let mut report = Vec::new();
    macro_rules! theirs_check {
        ($kernel:ident, $R:ident) => {{
            let count = <$R as AxisName>::SIZE * width;
            let values: Vec<bf16> = (0..2 * count).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
            let own: Rows<$R> = put(device, values.clone()).await?;
            let mut out: Rows<$R> = put(device, vec![bf16::from_f32(9.0); 2 * count]).await?;
            let mut us = Vec::new();
            for _ in 0..10 {
                let mut times = Times::new();
                timed!(times, "theirs", $kernel, (&mut *device, &own, &mut out));
                us.push(times.spans[0].1);
            }
            us.remove(0);
            us.sort_by(f64::total_cmp);
            let got = out.to_host::<m![Duo, $R, Latent]>(&mut device.pdma).await.map_err(other)?.into_vec();
            let wrong = (0..2 * count).filter(|&i| got[i].to_bits() != values[(i + count) % (2 * count)].to_bits()).count();
            report.push((format!("{}: values that differ of {}", stringify!($kernel), 2 * count), wrong as f64));
            report.push((format!("{} us", stringify!($kernel)), us[4]));
        }};
    }
    theirs_check!(theirs512, R512);
    theirs_check!(theirs2048, R2048);

    let pool: Vec<bf16> = (0..2 * places * width).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    // [chip, whose, token, top]
    let at: Vec<usize> = (0..4 * tokens * top).map(|_| next() % places).collect();
    let weights: Vec<f32> = (0..2 * tokens * top).map(|_| (next() % 4096) as f32 / 4096.0).collect();
    let norm: Vec<bf16> = (0..width).map(|_| bf16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0)).collect();
    // A row's place of value `v`.
    let inside = |v: usize| (v % 256 / 16 * 3 + v / 256) * 16 + v % 16;
    let mut want = vec![0f64; 2 * tokens * width];
    for (at_row, want) in want.chunks_exact_mut(width).enumerate() {
        let (chip, token) = (at_row / tokens, at_row % tokens);
        for half in 0..2 {
            let whose = usize::from(half != chip);
            for pick in 0..top {
                let weight = f64::from(weights[(chip * tokens + token) * top + pick]);
                let place = at[((half * 2 + whose) * tokens + token) * top + pick];
                let row = &pool[(half * places + place) * width..][..width];
                want.iter_mut().enumerate().for_each(|(v, z)| *z += weight * f64::from(row[inside(v)].to_f32()));
            }
        }
        let mean = want.iter().map(|z| z * z).sum::<f64>() / width as f64;
        want.iter_mut().zip(&norm).for_each(|(z, n)| *z *= f64::from(n.to_f32()) / (mean + 1e-5).sqrt());
    }
    let p: Pool = put(device, pool).await?;
    let offsets = |whose: usize| -> Vec<i32> {
        let of = |chip: usize| &at[(chip * 2 + whose) * tokens * top..][..tokens * top];
        [of(0), of(1)].concat().iter().map(|&at| (at * width * 2) as i32).collect()
    };
    let (a, b): (At, At) = (put(device, offsets(0)).await?, put(device, offsets(1)).await?);
    // Only the first of eight counts.
    let w: Weights = put(device, weights.iter().flat_map(|&w| [w, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]).collect()).await?;
    let n: Norm = put(device, norm.repeat(2)).await?;
    let mut x: Normed = put(device, vec![bf16::from_f32(9.0); 2 * tokens * width]).await?;
    let mut us = Vec::new();
    for _ in 0..10 {
        let mut times = Times::new();
        timed!(times, "meet", meet512, (&mut *device, &p, &a, &b, &w, &n, &mut x));
        us.push(times.spans[0].1);
    }
    us.remove(0);
    us.sort_by(f64::total_cmp);
    let got = x.to_host::<m![Duo, Token, Latent]>(&mut device.pdma).await.map_err(other)?.into_vec();
    // A BF16 result may round to the neighbour, 1 / 256 of the value.
    let far = |want: &[f64]| {
        let off = |(got, want): (&bf16, &f64)| !((f64::from(got.to_f32()) - want).abs() <= want.abs() / 200.0 + 1e-5);
        got.iter().zip(want).filter(|&pair| off(pair)).count() as f64
    };
    report.push((format!("meet512: values off, of {}", want.len()), far(&want)));
    report.push(("meet512: control, the next token's (must be nearly all)".into(), far(&want[width..])));
    report.push(("meet512 us, 512 tokens a chip".into(), us[4]));
    Ok(report)
}
