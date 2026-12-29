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