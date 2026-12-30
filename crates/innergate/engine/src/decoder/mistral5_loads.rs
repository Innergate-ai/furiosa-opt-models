//! Timing probe (innergate, 2026-12-29): how fast one chip loads the up matrices of 64 4-bit experts (98 MB, 16 at a
//! time, 48 KB a slice) with the experts in order or picked by offsets, and with a slice's codes in one run or in
//! pieces beside the other slices'. Every kernel stores the first output's codes of each slice, which `check` compares.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::io;

axes![Expert = 64, Blk = 16, Four = 4, Part = 32, MidPart = 128, In = 768];

type Chip = m![1];
type Codes = DmTensor<f4e2m1, Chip, m![Blk / 8], m![Blk % 8, Part], m![MidPart, In]>;
type Bank<E> = HbmTensor<f4e2m1, Chip, E>;
type Whole = m![Expert, Part, MidPart, In];
type Pieces3k = m![Expert, MidPart / 8, Part, MidPart % 8, In];
type Pieces384 = m![Expert, MidPart, Part, In];
type EachSlice = HbmTensor<i32, Chip, m![Blk, Part]>;
type EachBlock = HbmTensor<i32, Chip, m![Blk]>;
type First = HbmTensor<f4e2m1, Chip, m![Four, Blk, Part, In]>;

fn keep(device: &mut Device, codes: &Codes, out: &mut First, pass: usize) {
    codes.view().tile::<m![MidPart], 1, m![1 # 128, In]>(0).to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Four], 1, m![1 #{!} 4, Blk, Part, In]>(pass),
    );
}

macro_rules! ordered {
    ($name:ident, $bank:ty, $tile:ty) => {
        /// The experts in the bank's order.
        #[device(chip = 1)]
        pub fn $name(device: &mut Device, bank: &Bank<$bank>, out: &mut First) {
            let c0: Codes = ordered!(bank, device, $tile, 0);
            let c1: Codes = ordered!(bank, device, $tile, 1);
            let c2: Codes = ordered!(bank, device, $tile, 2);
            let c3: Codes = ordered!(bank, device, $tile, 3);
            keep(device, &c0, out, 0);
            keep(device, &c1, out, 1);
            keep(device, &c2, out, 2);
            keep(device, &c3, out, 3);
        }
    };
    ($bank:ident, $device:ident, $tile:ty, $i:literal) => {{
        // SAFETY: 16 experts in a row are the 16 blocks.
        let tile = unsafe { $bank.view().tile::<m![Expert / 16], 1, m![1 # 4, Expert % 16, { $tile }]>($i).reshape::<Chip, m![1 # 4, Blk, { $tile }]>() };
        tile.to_dm(&mut $device.tdma)
    }};
}

macro_rules! picked {
    ($name:ident, $bank:ty, $key:ty, $payload:ty, $at:ty) => {
        /// The experts the offsets name.
        #[device(chip = 1)]
        pub fn $name(device: &mut Device, bank: &Bank<$bank>, a0: &$at, a1: &$at, a2: &$at, a3: &$at, out: &mut First) {
            let c0: Codes = bank.gather::<$key, $payload>().by_byte_offsets(a0).to_dm(&mut device.tdma);
            let c1: Codes = bank.gather::<$key, $payload>().by_byte_offsets(a1).to_dm(&mut device.tdma);
            let c2: Codes = bank.gather::<$key, $payload>().by_byte_offsets(a2).to_dm(&mut device.tdma);
            let c3: Codes = bank.gather::<$key, $payload>().by_byte_offsets(a3).to_dm(&mut device.tdma);
            keep(device, &c0, out, 0);
            keep(device, &c1, out, 1);
            keep(device, &c2, out, 2);
            keep(device, &c3, out, 3);
        }
    };
}

ordered!(ordered_whole, Whole, m![Part, MidPart, In]);
ordered!(ordered_3k, Pieces3k, m![MidPart / 8, Part, MidPart % 8, In]);
ordered!(ordered_384, Pieces384, m![MidPart, Part, In]);
picked!(picked_whole, Whole, m![Expert, Part], m![MidPart, In], EachSlice);
picked!(picked_3k, Pieces3k, m![Expert], m![MidPart / 8, Part, MidPart % 8, In], EachBlock);
picked!(picked_384, Pieces384, m![Expert], m![MidPart, Part, In], EachBlock);

async fn put<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma)).await.map_err(io::Error::other)
}

/// Microseconds of each kernel's second to fourth launch (the fastest) and the codes that differ from the bank's.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let expert = Part::SIZE * MidPart::SIZE * In::SIZE;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let codes: Vec<u8> = (0..Expert::SIZE * expert)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8 & 15
        })
        .collect();
    // Every expert once, scattered.
    let picks: Vec<usize> = (0..Expert::SIZE).map(|b| (b * 37 + 11) % Expert::SIZE).collect();
    let mut slices = Vec::new();
    let mut blocks = Vec::new();
    for pass in picks.chunks_exact(Blk::SIZE) {
        let at = pass.iter().flat_map(|&e| (0..Part::SIZE).map(move |p| ((e * Part::SIZE + p) * MidPart::SIZE * In::SIZE / 2) as i32));
        slices.push(put::<i32, m![Blk, Part]>(device, at.collect()).await?);
        blocks.push(put::<i32, m![Blk]>(device, pass.iter().map(|&e| (e * expert / 2) as i32).collect()).await?);
    }
    let mut out: First = put(device, vec![f4e2m1::from_bits(0); Expert::SIZE * Part::SIZE * In::SIZE]).await?;
    let in_order: Vec<usize> = (0..Expert::SIZE).collect();
    let mut report = Vec::new();
    macro_rules! time {
        // `$run`: codes of a run a slice holds unbroken, in outputs.
        ($name:expr, $kernel:ident, $layout:ty, $run:expr, $order:expr, ($($at:expr),*)) => {{
            let run: usize = $run;
            let mut laid = Vec::with_capacity(codes.len());
            for e in 0..Expert::SIZE {
                for piece in 0..MidPart::SIZE / run {
                    for p in 0..Part::SIZE {
                        let at = e * expert + (p * MidPart::SIZE + piece * run) * In::SIZE;
                        laid.extend(codes[at..at + run * In::SIZE].iter().map(|&c| f4e2m1::from_bits(c)));
                    }
                }
            }
            let bank: Bank<$layout> = put(device, laid).await?;
            let mut us = f64::INFINITY;
            for i in 0..4 {
                let started = std::time::Instant::now();
                launch($kernel, (&mut *device, &bank, $($at,)* &mut out)).await.map_err(other)?;
                if i > 0 {
                    us = us.min(started.elapsed().as_secs_f64() * 1e6);
                }
            }
            let got = out.to_host::<m![Four, Blk, Part, In]>(&mut device.pdma).await.map_err(other)?.into_vec();
            let order: &[usize] = $order;
            let differ = got.iter().enumerate().filter(|&(i, c)| {
                let (row, x) = (i / In::SIZE, i % In::SIZE);
                let (e, p) = (order[row / Part::SIZE], row % Part::SIZE);
                c.to_bits() != codes[e * expert + p * MidPart::SIZE * In::SIZE + x]
            }).count();
            report.push((format!("{} codes that differ", $name), differ as f64));
            report.push((format!("{} us", $name), us));
        }};
    }
    time!("in order, 48 KB runs", ordered_whole, Whole, 128, &in_order, ());
    time!("in order, 3 KB runs", ordered_3k, Pieces3k, 8, &in_order, ());
    time!("in order, 384-byte runs", ordered_384, Pieces384, 1, &in_order, ());
    time!("picked, 48 KB runs", picked_whole, Whole, 128, &picks, (&slices[0], &slices[1], &slices[2], &slices[3]));
    time!("picked, 3 KB runs", picked_3k, Pieces3k, 8, &picks, (&blocks[0], &blocks[1], &blocks[2], &blocks[3]));
    time!("picked, 384-byte runs", picked_384, Pieces384, 1, &picks, (&blocks[0], &blocks[1], &blocks[2], &blocks[3]));
    Ok(report)
}
