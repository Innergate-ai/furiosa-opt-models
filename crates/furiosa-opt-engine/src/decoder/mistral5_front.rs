//! NemoChonk (Mistral 5)'s expert fronts over 16 rows in one launch (innergate): the router's
//! logits and the down-projection's latent, `logits = r gate^T` and `x = r down^T` with FP32 sums,
//! the logits kept FP32 and `x` rounded once to BF16. `gate` is [512 out, 3072 in], `down`
//! [768 out, 3072 in], BF16, no bias.
//!
//! One cluster, 16 rows = `Grp` x `Row`. The weights load once, and a load moves every byte of a
//! DM tensor's 256-slice grid: a slice axis with few live slices pays for the whole grid (the
//! gate's 3 MB took 25,021 cycles over 32 live slices, against 5,733 over all 256). So the gate
//! takes 256 slices, 2 outputs a slice, all live, and the down-projection 192 slices, 4 outputs a
//! slice -- 768 = 3 x 256, and the contraction's packet transpose wants an even count, so the
//! down-projection's 3 a slice it cannot have. Each weight's rows are one HBM run a slice.
//!
//! The rows load once, spread over a cluster's slices and switch-broadcast to all of them, as
//! `mistral5_shared::load_rows` does; a TRF holds one group of 8 rows, a row a lane. Each group's
//! contraction reduces the 3072 inputs inside the contraction, so the sums commit straight after
//! the packet-level transpose, as `mistral5_shared::up_tile` does. The sums' few bytes a row a
//! slice would store in pieces that each pay a read-modify-write in HBM: they regroup into slices
//! holding whole rows before the store, as `qwen4_gemv::gemv_wide_body` does. The slice's outputs
//! are named `Gate % 2` and `Latent % 4`, not `Front % ...`: a DM copy's destination must name the
//! source's axes, and the outputs' axes are `Gate` and `Latent`.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Front = 1280, In = 3072, Grp = 2, Row = 8, Gate = 512, Latent = 768];

type Chip = m![1];
type Cl = m![1 # 2];
/// The gate's 256 slices, 2 outputs a slice, all live.
type SlG = m![Gate / 2];
/// The down-projection's 192 slices, 4 outputs a slice.
type SlD = m![Latent / 4 # 256];
/// The regrouped sums, one whole row a slice, the cluster's other 240 slices padding.
type RunSl = m![Grp, Row, 1 # 16];

/// The gate's weights, [512, 3072]: a slice's 2 rows are one 12 KB run.
pub type GateW = HbmTensor<bf16, Chip, m![Gate, In]>;
/// The down-projection's weights, [768, 3072]: a slice's 4 rows are one 24 KB run.
pub type DownW = HbmTensor<bf16, Chip, m![Latent, In]>;
/// The 16 rows, two groups of 8.
pub type RowsIn = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// The logits, [Grp, Row, 512] FP32, one run a row.
pub type Logits = HbmTensor<f32, Chip, m![Grp, Row, Gate]>;
/// The latent, [Grp, Row, 768] BF16, one run a row.
pub type LatentOut = HbmTensor<bf16, Chip, m![Grp, Row, Latent]>;

/// One gate slice's weights, [2, 3072], 12 KB.
type Wg = DmTensor<bf16, Chip, Cl, SlG, m![Gate % 2, In]>;
/// One down slice's weights, [4, 3072], 24 KB.
type Wd = DmTensor<bf16, Chip, Cl, SlD, m![Latent % 4, In]>;
/// The 16 rows in every gate slice's DM.
type SpreadG = DmTensor<bf16, Chip, Cl, SlG, m![Grp, Row, In]>;
/// The 16 rows in every down slice's DM.
type SpreadD = DmTensor<bf16, Chip, Cl, SlD, m![Grp, Row, In]>;
/// One group's rows in every slice's TRF, the rows as lanes.
type LanesG = TrfTensor<bf16, Chip, Cl, SlG, m![Row], m![In]>;
/// One group's rows in every slice's TRF, the rows as lanes.
type LanesD = TrfTensor<bf16, Chip, Cl, SlD, m![Row], m![In]>;
/// The gate's FP32 sums, a row's 2 outputs next to each other.
type Hg = DmTensor<f32, Chip, Cl, SlG, m![Grp, Row, Gate % 2]>;
/// The down-projection's sums, rounded once to BF16 by the cast at the contraction's end.
type Hd = DmTensor<bf16, Chip, Cl, SlD, m![Grp, Row, Latent % 4]>;

/// The 16 rows in every slice's DM: loaded once, spread over the cluster's slices, then
/// switch-broadcast to all of them, as `mistral5_shared::load_rows` does.
fn load_rows_g(device: &mut Device, rows: &RowsIn) -> SpreadG {
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<SlG, m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// The same over the down-projection's slices.
fn load_rows_d(device: &mut Device, rows: &RowsIn) -> SpreadD {
    let pieces: DmTensor<bf16, Chip, Cl, m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<SlD, m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// One group's 8 rows into the TRF as lanes, a row a lane.
fn rows_trf_g(device: &mut Device, spread: &SpreadG, group: usize) -> LanesG {
    device
        .sub
        .begin(spread.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// The same over the down-projection's slices.
fn rows_trf_d(device: &mut Device, spread: &SpreadD, group: usize) -> LanesD {
    device
        .sub
        .begin(spread.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// One group's gate sums: the contraction over the 3072 inputs, the rows out of the packet, the
/// FP32 sums committed to the group's slice of `h`, as `mistral5_shared::up_tile` does.
fn front_tile_g(device: &mut Device, w: &Wg, rows: &LanesG, h: &mut Hg, group: usize) {
    device
        .main
        .begin(w.view())
        .fetch::<m![Gate % 2, In / 16], m![In % 16]>()
        .collect::<m![Gate % 2, In / 16], m![In % 16]>()
        .contract_outer::<m![Gate % 2, In / 32], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Gate % 2]>()
        .contract_lane::<m![Gate % 2], m![Row]>(LaneMode::Interleaved)
        .transpose::<m![Gate % 2 / 2, Row], m![Gate % 2 % 2 # 8]>()
        .commit_trim::<m![Gate % 2 % 2]>()
        .commit_view(h.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Gate % 2]>(group));
}

/// One group's down sums: the FP32 sums, the one rounding of `x` at the cast engine right after
/// the lane contraction, committed to the group's slice of `h` as BF16.
fn down_tile_d(device: &mut Device, w: &Wd, rows: &LanesD, h: &mut Hd, group: usize) {
    device
        .main
        .begin(w.view())
        .fetch::<m![Latent % 4, In / 16], m![In % 16]>()
        .collect::<m![Latent % 4, In / 16], m![In % 16]>()
        .contract_outer::<m![Latent % 4, In / 32, 1], m![In % 32], _, _, _>(rows)
        .contract_packet::<m![1]>()
        .contract_time::<m![Latent % 4, 1]>()
        .contract_lane::<m![Latent % 4, 1], m![Row]>(LaneMode::Interleaved)
        .cast::<bf16, m![Row # 16]>()
        .transpose::<m![Latent % 4 / 4, Row], m![Latent % 4 % 4 # 16]>()
        .commit_trim::<m![Latent % 4 % 4]>()
        .commit_view(h.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Latent % 4]>(group));
}

/// The expert fronts over 16 rows in one launch.
#[device(chip = 1)]
pub fn front16(
    device: &mut Device,
    gate: &GateW,
    down: &DownW,
    rows: &RowsIn,
    logits: &mut Logits,
    latent: &mut LatentOut,
) {
    let w_g: Wg = gate.to_dm(&mut device.tdma);
    let spread = load_rows_g(device, rows);
    let mut h_g: Hg = DmTensor::new();
    let lanes0 = rows_trf_g(device, &spread, 0);
    front_tile_g(device, &w_g, &lanes0, &mut h_g, 0);
    // The down weights' load queued behind the first contraction: a load overlaps only the pass
    // written just before it.
    let w_d: Wd = down.to_dm(&mut device.tdma);
    let lanes1 = rows_trf_g(device, &spread, 1);
    front_tile_g(device, &w_g, &lanes1, &mut h_g, 1);
    let spread_d = load_rows_d(device, rows);
    let mut h_d: Hd = DmTensor::new();
    let lanes_d0 = rows_trf_d(device, &spread_d, 0);
    down_tile_d(device, &w_d, &lanes_d0, &mut h_d, 0);
    let lanes_d1 = rows_trf_d(device, &spread_d, 1);
    down_tile_d(device, &w_d, &lanes_d1, &mut h_d, 1);
    // The sums' few bytes a row a slice regroup into whole rows before the store.
    let mut runs: DmTensor<f32, Chip, Cl, RunSl, m![Gate]> = DmTensor::new();
    h_g.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(&mut device.tdma, logits.view_mut());
    let mut runs_x: DmTensor<bf16, Chip, Cl, RunSl, m![Latent]> = DmTensor::new();
    h_d.view().to_dm_view(&mut device.tdma, runs_x.view_mut());
    runs_x.view().to_hbm_view(&mut device.tdma, latent.view_mut());
}
async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

/// The expert fronts against the host's f64 of the same products: for the logits and for `x`, the
/// largest error over the row's root mean square and the values off by more than a 1000th of it
/// (the logits) or a 200th (the BF16 `x`), and the median microseconds of launches 2 to 10. The
/// weights are about +-0.02 and the rows about +-2.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let (inp, gate_n, lat_n) = (In::SIZE, Gate::SIZE, Latent::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 32
    };
    let mut uniform = |lo: f32, hi: f32| bf16::from_f32(lo + (hi - lo) * ((next() % 65536) as f32 / 65536.0));
    let gate_v: Vec<bf16> = (0..gate_n * inp).map(|_| uniform(-0.02, 0.02)).collect();
    let down_v: Vec<bf16> = (0..lat_n * inp).map(|_| uniform(-0.02, 0.02)).collect();
    let rows_v: Vec<bf16> = (0..Grp::SIZE * Row::SIZE * inp).map(|_| uniform(-2.0, 2.0)).collect();
    let gate = put(device, gate_v.clone()).await?;
    let down = put(device, down_v.clone()).await?;
    let rows = put(device, rows_v.clone()).await?;
    let logit_size = Grp::SIZE * Row::SIZE * gate_n * 4;
    let latent_size = Grp::SIZE * Row::SIZE * lat_n * 2;
    let logit_buffer = HbmBuffer::alloc(device, logit_size).map_err(other)?;
    let mut logits: Logits = tensor(&logit_buffer)?;
    let latent_buffer = HbmBuffer::alloc(device, latent_size).map_err(other)?;
    let mut latent: LatentOut = tensor(&latent_buffer)?;
    let mut us = Vec::new();
    for n in 0..10 {
        let started = std::time::Instant::now();
        launch(front16, (&mut *device, &gate, &down, &rows, &mut logits, &mut latent))
            .await
            .map_err(other)?;
        if n >= 1 {
            us.push(started.elapsed().as_secs_f64() * 1e6);
        }
    }
    drop(logits);
    drop(latent);
    let mut logit_bytes = vec![0u8; logit_size];
    logit_buffer
        .slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut logit_bytes)
        .await
        .map_err(other)?;
    let mut latent_bytes = vec![0u8; latent_size];
    latent_buffer
        .slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut latent_bytes)
        .await
        .map_err(other)?;

    // A row's reference: the FP32-summed logits, and `x` with its one BF16 rounding.
    let gate_ref = &gate_v;
    let down_ref = &down_v;
    let row = |x: &[bf16]| -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = x.iter().map(|x| f64::from(x.to_f32())).collect();
        let mut logits = vec![0f64; gate_n];
        for o in 0..gate_n {
            logits[o] = (0..inp)
                .map(|i| f64::from(gate_ref[o * inp + i].to_f32()) * x[i])
                .sum();
        }
        let mut latent = vec![0f64; lat_n];
        for o in 0..lat_n {
            let s: f64 = (0..inp)
                .map(|i| f64::from(down_ref[o * inp + i].to_f32()) * x[i])
                .sum();
            latent[o] = f64::from(bf16::from_f32(s as f32).to_f32());
        }
        (logits, latent)
    };
    let want: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|scope| {
        let threads: Vec<_> = rows_v
            .chunks_exact(inp)
            .map(|x| scope.spawn(move || row(x)))
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a host row"))
            .collect()
    });
    let (mut worst_l, mut off_l, mut worst_x, mut off_x) = (0f64, 0f64, 0f64, 0f64);
    for (r, (want_l, want_x)) in want.iter().enumerate() {
        let rms_l = (want_l.iter().map(|y| y * y).sum::<f64>() / gate_n as f64).sqrt();
        let rms_x = (want_x.iter().map(|y| y * y).sum::<f64>() / lat_n as f64).sqrt();
        for (o, want) in want_l.iter().enumerate() {
            let at = (r * gate_n + o) * 4;
            let got = f64::from(f32::from_le_bytes([
                logit_bytes[at],
                logit_bytes[at + 1],
                logit_bytes[at + 2],
                logit_bytes[at + 3],
            ]));
            let error = (got - want).abs();
            // A NaN counts as wrong.
            off_l += f64::from(u8::from(!(error <= rms_l / 1000.0)));
            worst_l = if error.is_nan() { f64::INFINITY } else { worst_l.max(error / rms_l) };
        }
        for (o, want) in want_x.iter().enumerate() {
            let at = (r * lat_n + o) * 2;
            let got = f64::from(
                bf16::from_bits(u16::from_le_bytes([latent_bytes[at], latent_bytes[at + 1]])).to_f32(),
            );
            let error = (got - want).abs();
            off_x += f64::from(u8::from(!(error <= rms_x / 200.0)));
            worst_x = if error.is_nan() { f64::INFINITY } else { worst_x.max(error / rms_x) };
        }
    }
    us.sort_by(f64::total_cmp);
    let median = us[us.len() / 2];
    Ok(vec![
        ("front logits largest error over rms".into(), worst_l),
        (
            format!("front logits off (of {})", Grp::SIZE * Row::SIZE * gate_n),
            off_l,
        ),
        ("front x largest error over rms".into(), worst_x),
        (
            format!("front x off (of {})", Grp::SIZE * Row::SIZE * lat_n),
            off_x,
        ),
        ("front16 us of launches 2 to 10, median".into(), median),
    ])
}
