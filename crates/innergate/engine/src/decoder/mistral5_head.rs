//! NemoChonk (Mistral 5)'s LM head for 32 rows in one launch (innergate): `logits = h * W^T` with
//! `W` [262144 out, 3072 in] BF16 and 32 rows `h` of 3072 BF16; the sums are FP32 and kept FP32.
//!
//! One chip, 2 clusters x 256 slices, the 32 rows `Grp = 4` x `Row = 8`. A slice holds 512 of the 262,144 outputs in one
//! HBM run; a tile is 16 of them (96 KB of weights), so a slice sees 32 tiles. The switch brings the rows to every
//! slice's data memory; a TRF holds one group of 8, a row a lane. The next tile's weights load beside the four groups'
//! sums: 1.6 GB of loads are what the launch costs, for 32 rows as for one.

use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![High = 512, Low = 512, In = 3072, Grp = 4, Row = 8];

/// The outputs: `High * 512 + Low`.
const VOCAB: usize = High::SIZE * Low::SIZE;

type Chip = m![1];
/// Cluster `c` takes outputs `131072 c ..`: two clusters.
type Cl = m![High / 256];
/// 256 slices a cluster, a slice holding 512 outputs in one run.
type Sl = m![High % 256];

/// The head's weights, a tile's in one piece: with a slice's 512 outputs in one run the 512 loads of a tile start 3 MB
/// apart, and the chip read them at 500 GB/s.
pub type Weights = HbmTensor<bf16, Chip, m![Low / 16, High, Low % 16, In]>;
/// The 32 rows, [Grp, Row, In] BF16.
pub type HeadRows = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// The logits, [High, Grp, Row, Low] FP32: one run a slice.
pub type HeadLogits = HbmTensor<f32, Chip, m![High, Grp, Row, Low]>;

/// Every slice's largest logit of each row, [High, Grp, Row] FP32, padded to two: what the host reads to find a row's
/// best token, before the 512 logits of one slice.
pub type HeadBest = HbmTensor<f32, Chip, m![High, Grp, Row, 1 # 2]>;

/// The FP32 sums a slice, [Grp, Row, 512], 64 KB.
type Sums = DmTensor<f32, Chip, Cl, Sl, m![Grp, Row, Low]>;
/// All rows a slice, 192 KB.
type Rows = DmTensor<bf16, Chip, Cl, Sl, m![Grp, Row, In]>;
/// One tile's weights a slice, [16, In], 96 KB.
type TileWeights = DmTensor<bf16, Chip, Cl, Sl, m![Low % 16, In]>;
/// One group's rows in every slice's TRF, the rows as lanes.
type Lanes = TrfTensor<bf16, Chip, Cl, Sl, m![Row], m![In]>;

/// Every row in all slices' data memory: 32 rows x 8 pieces lie over a cluster's 256 slices, the switch brings them to
/// all of them.
fn load_rows(device: &mut Device, rows: &HeadRows) -> Rows {
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In % 256 / 32], m![In / 256, In % 32]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256, In % 32 / 16], m![In % 16]>()
        .switch::<Sl, m![In / 256, In % 32 / 16, Grp, Row, In % 256 / 32]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, In % 32 / 16, Grp, Row, In % 256 / 32], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// A tile's sums for the 8 rows of `group`.
fn contract(device: &mut Device, weights: &TileWeights, rows: &Rows, sums: &mut Sums, group: usize, tile: usize) {
    let lanes: Lanes = device
        .sub
        .begin(rows.view().tile::<m![Grp], 1, m![1 # 4, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Low % 16, In / 16], m![In % 16]>()
        .collect::<m![Low % 16, In / 16], m![In % 16]>()
        .contract_outer::<m![Low % 16, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Low % 16]>()
        .contract_lane::<m![Low % 16], m![Row]>(LaneMode::Interleaved)
        .transpose::<m![Low % 16 / 2, Row], m![Low % 2 # 8]>()
        .commit_trim::<m![Low % 2]>()
        .commit_view(
            sums.view_mut()
                .tile::<m![Grp], 1, m![1 #{!} 4, Row, Low]>(group)
                .tile::<m![Low / 16], 1, m![1 #{!} 4, Row, Low % 16 #{!} 512]>(tile),
        );
}

/// 32 rows' logits. A tile's weights load beside the sums of the tile before.
#[device(chip = 1)]
pub fn head32(device: &mut Device, w: &Weights, rows: &HeadRows, out: &mut HeadLogits, best: &mut HeadBest) {
    let rows = load_rows(device, rows);
    let mut sums: Sums = DmTensor::new();
    let mut weights: TileWeights =
        w.view().tile::<m![Low / 16], 1, m![1 # 32, High, Low % 16, In]>(0).to_dm(&mut device.tdma);
    #[unroll]
    for tile in 0..31 {
        contract(device, &weights, &rows, &mut sums, 0, tile);
        let next: TileWeights = w
            .view()
            .tile::<m![Low / 16], 1, m![1 # 32, High, Low % 16, In]>(tile + 1)
            .to_dm(&mut device.tdma);
        contract(device, &weights, &rows, &mut sums, 1, tile);
        contract(device, &weights, &rows, &mut sums, 2, tile);
        contract(device, &weights, &rows, &mut sums, 3, tile);
        weights = next;
    }
    contract(device, &weights, &rows, &mut sums, 0, 31);
    contract(device, &weights, &rows, &mut sums, 1, 31);
    contract(device, &weights, &rows, &mut sums, 2, 31);
    contract(device, &weights, &rows, &mut sums, 3, 31);
    let largest: DmTensor<f32, Chip, Cl, Sl, m![Grp, Row, 1 # 2]> = device
        .main
        .begin(sums.view())
        .fetch::<m![Grp, Row, Low / 8], m![Low % 8]>()
        .collect::<m![Grp, Row, Low / 8], m![Low % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Row, Low / 4], m![Low % 4]>()
        .vector_intra_slice_reduce::<Low, m![Grp, Row], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
    largest.view().to_hbm_view(&mut device.tdma, best.view_mut());
}

/// Random rows against the host's f64 sums: the largest error over a row's root mean square, the logits off by more
/// than 1e-5 of 32 times that, and the median microseconds of launches 2 to 10. The weights are 4,096 random rows, each
/// 64 times under powers of two.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (inp, users, base) = (In::SIZE, Grp::SIZE * Row::SIZE, 4096usize);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |range: f32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        bf16::from_f32((((state >> 32) % 65536) as f32 / 32768.0 - 1.0) * range)
    };
    let first: Vec<bf16> = (0..base * inp).map(|_| next(0.05)).collect();
    let rows: Vec<bf16> = (0..users * inp).map(|_| next(4.0)).collect();
    let factor = |v: usize| 1.0 / (1u32 << (v / 4096 % 5)) as f32;
    let mut weights = Vec::with_capacity(VOCAB * inp);
    for at in 0..VOCAB {
        // [tile, slice, output in the tile]
        let v = at / 16 % 512 * 512 + at / 8192 * 16 + at % 16;
        let f = factor(v);
        weights.extend(first[v % base * inp..][..inp].iter().map(|w| bf16::from_f32(w.to_f32() * f)));
    }
    let w: Weights =
        HostTensor::<bf16, m![Low / 16, High, Low % 16, In]>::from_vec(weights).to_hbm(&mut device.pdma).await.map_err(other)?;
    let h: HeadRows =
        HostTensor::<bf16, m![Grp, Row, In]>::from_vec(rows.clone()).to_hbm(&mut device.pdma).await.map_err(other)?;
    let size = VOCAB * users * 4;
    let buffer = HbmBuffer::alloc(device, size).map_err(other)?;
    let mut out: HeadLogits = tensor(&buffer)?;
    let best_buffer = HbmBuffer::alloc(device, High::SIZE * users * 8).map_err(other)?;
    let mut best: HeadBest = tensor(&best_buffer)?;
    let mut times = Vec::new();
    for _ in 0..10 {
        let started = std::time::Instant::now();
        launch(head32, (&mut *device, &w, &h, &mut out, &mut best)).await.map_err(other)?;
        times.push(started.elapsed().as_secs_f64() * 1e6);
    }
    times.remove(0);
    times.sort_by(f64::total_cmp);
    drop(out);
    let mut bytes = vec![0u8; size];
    buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut bytes).await.map_err(other)?;
    drop(best);
    let mut largest = vec![0u8; High::SIZE * users * 8];
    best_buffer.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut largest).await.map_err(other)?;
    let float = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    // A slice's maximum of a row has the bits of the largest logit the launch stored.
    let unlike = (bytes.chunks_exact(Low::SIZE * 4).zip(largest.chunks_exact(8)))
        .filter(|(run, best)| run.chunks_exact(4).map(float).fold(f32::NEG_INFINITY, f32::max) != float(best))
        .count();
    let (mut worst, mut off) = (0f64, 0f64);
    let (first, bytes) = (&first, &bytes);
    let results: Vec<(f64, f64)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (rows.chunks_exact(inp).enumerate())
            .map(|(r, x)| {
                scope.spawn(move || {
                    let sums: Vec<f64> = (first.chunks_exact(inp))
                        .map(|w| w.iter().zip(x).map(|(w, x)| f64::from(w.to_f32()) * f64::from(x.to_f32())).sum())
                        .collect();
                    let want = |v: usize| sums[v % base] * f64::from(factor(v));
                    let rms = ((0..VOCAB).map(|v| want(v) * want(v)).sum::<f64>() / VOCAB as f64).sqrt();
                    let (mut worst, mut off) = (0f64, 0f64);
                    for v in 0..VOCAB {
                        let at = ((v / 512 * users + r) * 512 + v % 512) * 4;
                        let got = f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                        let error = (f64::from(got) - want(v)).abs();
                        // A NaN counts as wrong.
                        off += f64::from(u8::from(!(error <= 32e-5 * rms)));
                        worst = if error.is_nan() { f64::INFINITY } else { worst.max(error / rms) };
                    }
                    (worst, off)
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().expect("a host row")).collect()
    });
    for (w, o) in results {
        (worst, off) = (worst.max(w), off + o);
    }
    Ok(vec![
        ("head32 largest error over rms".into(), worst),
        (format!("head32 logits off (of {})", VOCAB * users), off),
        (format!("head32 slices' maxima off (of {})", High::SIZE * users), unlike as f64),
        ("head32 us, median of 9".into(), times[4]),
    ])
}
