//! NemoChonk (Mistral 5)'s front of the recurrence for 16 users in one launch (innergate, 2026-12-29): the projections
//! of a normed row `a` [3072] to q, k, v, the output gate z, the decay d and the betas b (18,528 outputs), the
//! convolution of q, k and v over the last four tokens, and SiLU.
//!
//! The 114 MB of weights decide the time, so every slice of both clusters holds 40 outputs, five blocks of 8, and the
//! projection, the convolution and SiLU of an output never leave its slice. The host lays the outputs into the blocks
//! (`mistral5_gdp_front::block`): 384 slices take 32 neighbouring values of a key or query, four blocks of a slice, so
//! the next kernel moves them in one piece. An output without a convolution has the taps 0, 0, 0, 1. z needs SiLU too;
//! d and b, alone in the last block of their slices, are also stored without it.

use furiosa_opt_std::prelude::*;

axes![Half = 2, Part = 256, Col = 40, In = 3072, Grp = 2, Row = 8, Tap = 4, Eight = 8];

type Chip = m![1];
pub(super) type Dm<D, E> = DmTensor<D, Chip, m![Half], m![Part], E>;

/// A slice's 40 outputs, one run of 240 KB.
pub type Weights = HbmTensor<f8e4m3, Chip, m![Half, Part, Col, In]>;
/// The convolution's taps, eight equal values each; tap 3 takes the current token.
pub type Taps = HbmTensor<f32, Chip, m![Half, Part, Tap, Col, Eight]>;
/// `mistral5_shared::RowsIn`.
pub type RowsIn = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// The last three tokens' outputs before the convolution.
pub type Tail = HbmTensor<bf16, Chip, m![Half, Part, Tap = 3, Grp, Col, Row]>;
/// Every output after SiLU.
pub type Activated = HbmTensor<f32, Chip, m![Half, Part, Grp, Row, Col]>;
/// The last block without SiLU: d and b.
pub type Plain = HbmTensor<f32, Chip, m![Half, Part, Grp, Row, Col % 8]>;

/// The rows in pieces, once in each cluster.
pub(super) type Pieces = DmTensor<bf16, Chip, m![Half], m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]>;

pub(super) fn load_rows(device: &mut Device, rows: &RowsIn) -> Dm<bf16, m![Grp, Row, In]> {
    let pieces: Pieces = rows.to_dm(&mut device.tdma);
    to_all(device, &pieces)
}

/// Every row in every slice.
pub(super) fn to_all(device: &mut Device, pieces: &Pieces) -> Dm<bf16, m![Grp, Row, In]> {
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<m![Part], m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// Eight users' rows into the registers.
pub(super) fn lanes(device: &mut Device, rows: &Dm<bf16, m![Grp, Row, In]>, group: usize) -> Lanes {
    device
        .sub
        .begin(rows.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

pub(super) type Lanes = TrfTensor<bf16, Chip, m![Half], m![Part], m![Row], m![In]>;

/// [`project`] of eight of a slice's outputs.
pub(super) fn project8(
    device: &mut Device,
    weights: &Dm<f8e4m3, m![Col % 8, In]>,
    lanes: &Lanes,
    x: &mut Dm<bf16, m![Grp, Col, Row]>,
    (group, block): (usize, usize),
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Col % 8, In / 32], m![In % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Col % 8, In / 16], m![In % 16]>()
        .contract_outer::<m![Col % 8, In / 32], m![In % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Col % 8]>()
        .contract_lane::<m![Col % 8], m![Row]>(LaneMode::Interleaved)
        .cast::<bf16, m![Row # 16]>()
        .commit_trim::<m![Row]>()
        .commit_view(
            x.view_mut()
                .tile::<m![Grp], 1, m![1 #{!} 2, Col, Row]>(group)
                .tile::<m![Col / 8], 1, m![1 #{!} 2, 1 #{!} 5, Col % 8, Row]>(block),
        );
}

/// Eight users' projections, rounded, into the convolution's last tap.
pub(super) fn project(
    device: &mut Device,
    weights: &Dm<f8e4m3, m![Col, In]>,
    rows: &Dm<bf16, m![Grp, Row, In]>,
    x: &mut Dm<bf16, m![Grp, Col, Row]>,
    group: usize,
) {
    let lanes: TrfTensor<bf16, Chip, m![Half], m![Part], m![Row], m![In]> = device
        .sub
        .begin(rows.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf();
    device
        .main
        .begin(weights.view())
        .fetch::<m![Col, In / 32], m![In % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Col, In / 16], m![In % 16]>()
        .contract_outer::<m![Col, In / 32], m![In % 32], _, _, _>(&lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Col]>()
        .contract_lane::<m![Col], m![Row]>(LaneMode::Interleaved)
        .cast::<bf16, m![Row # 16]>()
        .commit_trim::<m![Row]>()
        .commit_view(x.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Col, Row]>(group));
}

/// The front of the recurrence for 16 users.
#[device(chip = 1)]
pub fn gdp_front16(
    device: &mut Device,
    weights: &Weights,
    taps: &Taps,
    rows: &RowsIn,
    tail: &mut Tail,
    activated: &mut Activated,
    plain: &mut Plain,
) {
    let (silu, last) = front(device, weights, taps, rows, tail, |_| ());
    silu.view().to_hbm_view(&mut device.tdma, activated.view_mut());
    last.view().to_hbm_view(&mut device.tdma, plain.view_mut());
}

/// [`gdp_front16`] up to its results on the slices; `ahead` runs once the weights are asked for, so that what it loads
/// comes in under the projections.
pub(super) fn front(
    device: &mut Device,
    weights: &Weights,
    taps: &Taps,
    rows: &RowsIn,
    tail: &mut Tail,
    ahead: impl FnOnce(&mut Device),
) -> (Dm<f32, m![Grp, Row, Col]>, Dm<f32, m![Grp, Row, Col % 8]>) {
    let rows = load_rows(device, rows);
    let weights: Dm<f8e4m3, m![Col, In]> = weights.to_dm(&mut device.tdma);
    ahead(device);
    let mut x: Dm<bf16, m![Grp, Col, Row]> = DmTensor::new();
    project(device, &weights, &rows, &mut x, 0);
    let mut window: Dm<bf16, m![Tap, Grp, Col, Row]> = DmTensor::new();
    tail.view().to_dm_view(
        &mut device.tdma,
        window.view_mut().tile::<m![Tap], 3, m![Tap = 3 #{!} 4, Grp, Col, Row]>(0),
    );
    let taps: Dm<f32, m![Tap, Col, Eight]> = taps.to_dm(&mut device.tdma);
    project(device, &weights, &rows, &mut x, 1);
    let (silu, last, _) = convolve(device, &x, window, &taps, |device, window| keep_tail(device, window, tail));
    (silu, last)
}

/// The last three tokens' projections, for the next token.
pub(super) fn keep_tail(device: &mut Device, window: &Window, tail: &mut Tail) {
    window
        .view()
        .tile::<m![Tap], 3, m![Tap = 3 # 4, Grp, Col, Row]>(1)
        .to_hbm_view(&mut device.tdma, tail.view_mut());
}

pub(super) type Window = Dm<bf16, m![Tap, Grp, Col, Row]>;

/// The convolution and SiLU of the projections `x`; `window` holds the last tokens' and takes `x`; `store` can put it
/// away under the passes after.
pub(super) fn convolve(
    device: &mut Device,
    x: &Dm<bf16, m![Grp, Col, Row]>,
    mut window: Window,
    taps: &Dm<f32, m![Tap, Col, Eight]>,
    mut store: impl FnMut(&mut Device, &Window),
) -> (Dm<f32, m![Grp, Row, Col]>, Dm<f32, m![Grp, Row, Col % 8]>, Window) {
    x.view().to_dm_view(&mut device.tdma, window.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Grp, Col, Row]>(3));
    // SAFETY: eight equal values, read as one that every lane takes.
    let taps = unsafe { taps.view().reshape::<Chip, m![Half], m![Part], m![Tap, Col, 1 # 8]>() };
    let taps: VrfTensor<f32, Chip, m![Half], m![Part], m![Tap, Col, 1 # 8]> = device
        .sub
        .begin(taps)
        .fetch::<m![Tap, Col], m![1 # 8]>()
        .collect::<m![Tap, Col], m![1 # 8]>()
        .to_vrf();
    let mixed: Dm<f32, m![Grp, Row, Col]> = device
        .main
        .begin(window.view())
        .fetch::<m![Grp, Col, Tap], m![Row]>()
        .fetch_cast::<f32>()
        .collect::<m![Grp, Col, Tap], m![Row]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Col, Tap, Row / 4], m![Row % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &taps)
        .vector_intra_slice_reduce::<Tap, m![Grp, Col, Row / 4], m![Row % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Grp, Col], m![Row]>()
        .vector_final()
        .transpose::<m![Grp, Col / 2, Row], m![Col % 2 # 8]>()
        .commit_trim::<m![Col % 2]>()
        .commit();
    store(device, &window);
    let silu: Dm<f32, m![Grp, Row, Col]> = device
        .main
        .begin(mixed.view())
        .fetch::<m![Grp, Row, Col / 8], m![Col % 8]>()
        .collect::<m![Grp, Row, Col / 8], m![Col % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Grp, Row, Col / 4], m![Col % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Stash)
        .vector_widen_concat::<m![Grp, Row, Col / 8], m![Col % 8]>()
        .vector_final()
        .commit_trim::<m![Col % 8]>()
        .commit();
    // One run a slice: stored from between the other blocks, 32 bytes at a time, it counted 73,391 cycles.
    let last: Dm<f32, m![Grp, Row, Col % 8]> = device
        .main
        .begin(mixed.view().tile::<m![Col / 8], 1, m![Grp, Row, 1 # 5, Col % 8]>(4))
        .fetch::<m![Grp, Row], m![Col % 8]>()
        .collect::<m![Grp, Row], m![Col % 8]>()
        .commit_trim::<m![Col % 8]>()
        .commit();
    (silu, last, window)
}
