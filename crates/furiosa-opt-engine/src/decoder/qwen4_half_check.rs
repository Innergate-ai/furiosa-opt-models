//! Can two chips each read their half of an expert from the one-chip weight bank (innergate, test only)? A kernel that
//! shares the experts between two chips needs, on chip `c`, the inner features `256 c .. 256 c + 256` of 32 experts at a
//! time (the mixture of Furiosa's PR #157, `layers/experts/blocks.rs`, whose slice layout this follows). `half_bank`
//! gathers them from our bank (`qwen4_pair`'s order, a whole expert a chip) by byte offsets that differ by chip;
//! `half_own` gathers the same bytes from halves stored alone, half the memory again. Both store what they gathered, so
//! the check compares every byte with the host's and the two launches differ in the gathers only.

use super::qwen4_project::{EXPERT_STRIDE, PART_STRIDE, SCALES_AT};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;

// 32 experts of a pass: 4 PEs of 8. Gate and up: 128 pairs of rows, 16 blocks of 128 inputs. Down: 1,024 pairs of rows,
// the chip's 2 of 4 blocks of 128 inputs.
axes![
    Duo = 2, Pe = 4, Slot = 8, Pairs = 128, InBlk = 16, Two = 2, G = 128,
    DownPairs = 1024, Halves = 2, HalfBlk = 2,
    // The banks of 32 experts, in steps of a payload; rounded up, so that a last payload lies inside.
    BankGu = 208, BankDown = 104, OwnGu = 64, OwnDown = 32
];
type Chips = m![Duo];
type At = HbmTensor<i32, Chips, m![Pe, Slot]>;
type GuPay = m![Pairs, InBlk, Two, G];
type DownPay = m![DownPairs, Halves = 1 # 2, HalfBlk, Two, G];
type DownOwnPay = m![DownPairs, HalfBlk, Two, G];
pub type BankBytes = HbmTensor<f8e4m3, Chips, m![BankGu, Pairs, InBlk, Two, G]>;
type GuDm = DmTensor<f8e4m3, Chips, m![Pairs / 64], m![Pe, Slot, InBlk / 2], m![Pairs % 64, InBlk % 2, Two, G]>;
type DownDm = DmTensor<f8e4m3, Chips, m![DownPairs / 512], m![Pe, Slot, DownPairs % 512 / 128, HalfBlk], m![DownPairs % 128, Two, G]>;
type GuOut = HbmTensor<f8e4m3, Chips, m![Pe, Slot, Pairs, InBlk, Two, G]>;
type DownOut = HbmTensor<f8e4m3, Chips, m![Pe, Slot, DownPairs, HalfBlk, Two, G]>;

const EXPERTS: usize = 32;
const HALF: usize = 1 << 19;
const _: () = assert!(BankGu::SIZE * HALF >= EXPERTS * EXPERT_STRIDE + HALF && BankDown::SIZE * 2 == BankGu::SIZE);

#[device(chip = 2)]
pub fn half_bank(device: &mut Device, bank: &BankBytes, at: (&At, &At, &At), out: (&mut GuOut, &mut GuOut, &mut DownOut)) {
    let gate: GuDm = bank.gather::<m![BankGu], GuPay>().by_byte_offsets(at.0).to_dm(&mut device.tdma);
    let up: GuDm = bank.gather::<m![BankGu], GuPay>().by_byte_offsets(at.1).to_dm(&mut device.tdma);
    // SAFETY: the same bytes, named as the down projections lie.
    let table: HbmTensorView<'_, f8e4m3, Chips, m![BankDown, DownPairs, Halves, HalfBlk, Two, G]> = unsafe { bank.view().reshape() };
    let table = table.tile::<m![Halves], 1, m![BankDown, DownPairs, Halves = 1 # 2, HalfBlk, Two, G]>(0);
    let down: DownDm = table.gather::<m![BankDown], DownPay>().by_byte_offsets(at.2).to_dm(&mut device.tdma);
    gate.view().to_hbm_view(&mut device.tdma, out.0.view_mut());
    up.view().to_hbm_view(&mut device.tdma, out.1.view_mut());
    down.view().to_hbm_view(&mut device.tdma, out.2.view_mut());
}

#[device(chip = 2)]
pub fn half_own(
    device: &mut Device,
    gu: &HbmTensor<f8e4m3, Chips, m![OwnGu, Pairs, InBlk, Two, G]>,
    down: &HbmTensor<f8e4m3, Chips, m![OwnDown, DownPairs, HalfBlk, Two, G]>,
    at: (&At, &At, &At),
    out: (&mut GuOut, &mut GuOut, &mut DownOut),
) {
    let gate: GuDm = gu.gather::<m![OwnGu], GuPay>().by_byte_offsets(at.0).to_dm(&mut device.tdma);
    let up: GuDm = gu.gather::<m![OwnGu], GuPay>().by_byte_offsets(at.1).to_dm(&mut device.tdma);
    let down: DownDm = down.gather::<m![OwnDown], DownOwnPay>().by_byte_offsets(at.2).to_dm(&mut device.tdma);
    gate.view().to_hbm_view(&mut device.tdma, out.0.view_mut());
    up.view().to_hbm_view(&mut device.tdma, out.1.view_mut());
    down.view().to_hbm_view(&mut device.tdma, out.2.view_mut());
}

/// The launch without its gathers' sources: what the three stores and an empty launch cost.
#[device(chip = 2)]
pub fn half_none(device: &mut Device, zeros: (&GuOut, &GuOut, &DownOut), out: (&mut GuOut, &mut GuOut, &mut DownOut)) {
    let gate: GuDm = zeros.0.to_dm(&mut device.tdma);
    let up: GuDm = zeros.1.to_dm(&mut device.tdma);
    let down: DownDm = zeros.2.to_dm(&mut device.tdma);
    gate.view().to_hbm_view(&mut device.tdma, out.0.view_mut());
    up.view().to_hbm_view(&mut device.tdma, out.1.view_mut());
    down.view().to_hbm_view(&mut device.tdma, out.2.view_mut());
}

// SAFETY: both ways, a value is its one byte, and every byte is a value.
fn code(b: u8) -> f8e4m3 {
    const { assert!(size_of::<f8e4m3>() == 1) };
    unsafe { std::mem::transmute(b) }
}
fn byte(c: f8e4m3) -> u8 {
    unsafe { std::mem::transmute(c) }
}

/// Bytes that are not the host's halves, and the microseconds of a launch, `n` queued back to back, from the bank and from
/// halves of their own; `straight` loads the same bytes without an index. Needs a device of two chips.
pub async fn half_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut bank: Vec<u8> = Vec::with_capacity(BankBytes::size());
    while bank.len() < BankGu::SIZE * HALF {
        bank.extend_from_slice(&next().to_le_bytes());
    }
    let codes = |v: &[u8]| -> Vec<f8e4m3> { v.iter().map(|&b| code(b)).collect() };
    // A pass's experts in another order than they lie, one of them twice.
    let mut picks: Vec<usize> = (0..EXPERTS).map(|i| (i * 13 + 5) % EXPERTS).collect();
    picks[7] = picks[3];
    let part = |e: usize, p: usize| e * EXPERT_STRIDE + p * PART_STRIDE;
    let down_half = |c: usize, e: usize| -> Vec<u8> {
        (0..DownPairs::SIZE).flat_map(|r| bank[part(e, 2) + r * 1024 + c * 512..][..512].to_vec()).collect()
    };
    let (mut own_gu, mut own_down) = (Vec::new(), Vec::new());
    for c in 0..2 {
        for e in 0..EXPERTS {
            for p in 0..2 {
                own_gu.extend_from_slice(&bank[part(e, p) + c * HALF..][..HALF]);
            }
        }
        for e in 0..EXPERTS {
            own_down.extend(down_half(c, e));
        }
    }
    let mut want: [Vec<u8>; 3] = Default::default();
    let (mut bank_at, mut own_at): ([Vec<i32>; 3], [Vec<i32>; 3]) = Default::default();
    for c in 0..2 {
        for &e in &picks {
            for p in 0..2 {
                bank_at[p].push((part(e, p) + c * HALF) as i32);
                own_at[p].push(((2 * e + p) * HALF) as i32);
                want[p].extend_from_slice(&bank[part(e, p) + c * HALF..][..HALF]);
            }
            bank_at[2].push((part(e, 2) + c * 512) as i32);
            own_at[2].push((e * SCALES_AT / 2) as i32);
            want[2].extend(down_half(c, e));
        }
    }
    let twice: Vec<u8> = bank.iter().chain(&bank).copied().collect();
    let bank_t: BankBytes = HostTensor::<f8e4m3, m![Duo, BankGu, Pairs, InBlk, Two, G]>::from_vec(codes(&twice))
        .to_hbm(&mut device.pdma).await.map_err(other)?;
    let gu_t = HostTensor::<f8e4m3, m![Duo, OwnGu, Pairs, InBlk, Two, G]>::from_vec(codes(&own_gu))
        .to_hbm(&mut device.pdma).await.map_err(other)?;
    let down_t = HostTensor::<f8e4m3, m![Duo, OwnDown, DownPairs, HalfBlk, Two, G]>::from_vec(codes(&own_down))
        .to_hbm(&mut device.pdma).await.map_err(other)?;
    macro_rules! table {
        ($v:expr) => {
            HostTensor::<i32, m![Duo, Pe, Slot]>::from_vec($v.clone()).to_hbm(&mut device.pdma).await.map_err(other)?
        };
    }
    let (b0, b1, b2): (At, At, At) = (table!(bank_at[0]), table!(bank_at[1]), table!(bank_at[2]));
    let (o0, o1, o2): (At, At, At) = (table!(own_at[0]), table!(own_at[1]), table!(own_at[2]));
    macro_rules! blank {
        () => {{
            let g = vec![f8e4m3::from_f32(0.0); 2 * EXPERTS * HALF];
            let a: GuOut = HostTensor::<f8e4m3, m![Duo, Pe, Slot, Pairs, InBlk, Two, G]>::from_vec(g.clone())
                .to_hbm(&mut device.pdma).await.map_err(other)?;
            let b: GuOut = HostTensor::<f8e4m3, m![Duo, Pe, Slot, Pairs, InBlk, Two, G]>::from_vec(g.clone())
                .to_hbm(&mut device.pdma).await.map_err(other)?;
            let c: DownOut = HostTensor::<f8e4m3, m![Duo, Pe, Slot, DownPairs, HalfBlk, Two, G]>::from_vec(g)
                .to_hbm(&mut device.pdma).await.map_err(other)?;
            (a, b, c)
        }};
    }
    let source = blank!();
    let mut report = Vec::new();
    macro_rules! run {
        ($name:literal, $compare:expr, $f:ident, ($($a:expr),*)) => {{
            let mut out = blank!();
            launch($f, (&mut *device, $($a,)* (&mut out.0, &mut out.1, &mut out.2))).await.map_err(other)?;
            if $compare {
                let a = out.0.to_host::<m![Duo, Pe, Slot, Pairs, InBlk, Two, G]>(&mut device.pdma).await.map_err(other)?.into_vec();
                let b = out.1.to_host::<m![Duo, Pe, Slot, Pairs, InBlk, Two, G]>(&mut device.pdma).await.map_err(other)?.into_vec();
                let c = out.2.to_host::<m![Duo, Pe, Slot, DownPairs, HalfBlk, Two, G]>(&mut device.pdma).await.map_err(other)?.into_vec();
                for (part, got, want) in [("gate", a, &want[0]), ("up", b, &want[1]), ("down", c, &want[2])] {
                    let bad = got.iter().zip(want).filter(|(g, w)| byte(**g) != **w).count();
                    report.push((format!("half {} {part} differ of {}", $name, want.len()), bad as f64));
                }
            }
            let t = std::time::Instant::now();
            let mut work = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending(
                    launch($f, (&mut *device, $($a,)* (&mut out.0, &mut out.1, &mut out.2))).submit(),
                ));
            }
            for w in work {
                w.await?;
            }
            report.push((format!("half {} queued us", $name), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    run!("bank", true, half_bank, (&bank_t, (&b0, &b1, &b2)));
    run!("own", true, half_own, (&gu_t, &down_t, (&o0, &o1, &o2)));
    run!("straight", false, half_none, ((&source.0, &source.1, &source.2)));
    Ok(report)
}
