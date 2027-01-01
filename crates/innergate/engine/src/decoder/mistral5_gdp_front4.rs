//! NemoChonk (Mistral 5)'s front of the recurrence for four users of four consecutive tokens each
//! (innergate, 2027-01-01): the front of [`super::mistral5_gdp_front::gdp_front16`] for speculative
//! decoding, where tokens one to three of each user are guesses that may be undone.
//!
//! A slice holds, per user, a run of seven projections in order: the three before this step, then
//! this step's four. Row `r = 8 Grp + Row = 4 v + u` is token `v = 2 Grp + Row / 4` of user
//! `u = Row % 4`, and the convolution of token `v` reads the run at `v + tap`, tap three the
//! current token. A step that kept tokens `0..=a` of a user makes the next step's three old ones
//! the run at `a + 1 .. a + 4`, 240 bytes a user at one offset, so undoing a guess copies nothing:
//! the host only moves the offsets in [`Froms`].
//!
//! The old three are gathered into every slice by their byte offsets, as
//! [`super::mistral5_index_scores::index_scores_slots`] gathers; the projections run exactly as in
//! [`super::mistral5_gdp_front::front`]; the run takes them at three in one transposed pass; a
//! window `[Tap, v, User, Col]` is a copy a tap of the run; and the convolution, the SiLU and the
//! plain last block are [`super::mistral5_gdp_front::convolve`]'s own arithmetic, the packet being
//! `Col % 8` here, so the taps ride as `[Tap, Col]`, one value a lane.

use super::mistral5_gdp_front::{
    self as front, Activated, Col, Dm, Eight, Grp, Half, In, Part, Plain, Row, RowsIn, Tap, Taps, Weights,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

axes![User = 4, Seven = 8, Raw = 128, Four = 4];

type Chip = m![1];

/// A slice's and a user's seven projections: the three old, then this step's four. The eighth place means nothing: with
/// it a slice's run is 2,560 bytes; its 2,240 bytes, no whole number of 256, took 53,780 cycles to store.
pub type Runs = HbmTensor<bf16, Chip, m![Half, Part, User, Seven, Col]>;
/// The byte offsets into `before`, which holds a [`Runs`], of every slice's and user's 240 bytes.
pub type Froms = HbmTensor<i32, Chip, m![Half, Part, User]>;

/// The offsets of the run at `a + 1 .. a + 4` of every slice's and user's, one a (slice, user):
/// `kept[u] = a` is how many tokens of user `u` the step kept, and the next step's three old ones
/// are the run at `a + 1 .. a + 4`.
pub(super) fn froms(kept: &[usize; 4]) -> Vec<i32> {
    let slice = User::SIZE * Seven::SIZE * Col::SIZE * 2;
    let user = Seven::SIZE * Col::SIZE * 2;
    let projection = Col::SIZE * 2;
    (0..Half::SIZE * Part::SIZE * User::SIZE)
        .map(|at| {
            let (u, s) = (at % User::SIZE, at / User::SIZE);
            (s * slice + u * user + (kept[u] + 1) * projection) as i32
        })
        .collect()
}

/// The front of the recurrence for four users of four consecutive tokens each.
#[device(chip = 1)]
pub fn gdp_front4x4(
    device: &mut Device,
    weights: &Weights,
    taps: &Taps,
    rows: &RowsIn,
    before: &HbmBuffer,
    from: &Froms,
    after: &mut Runs,
    activated: &mut Activated,
    plain: &mut Plain,
) {
    let rows = front::load_rows(device, rows);
    let weights: Dm<bf16, m![Col, In]> = weights.to_dm(&mut device.tdma);
    let mut x: Dm<bf16, m![Grp, Col, Row]> = DmTensor::new();
    front::project(device, &weights, &rows, &mut x, 0);
    // The old three of every user, 240 bytes, and 16 of what follows: the firmware stops at a gather of pieces of 240
    // bytes (`slice->length % 240 == 0` failed). A run has a fourth after any three that a step begins with.
    let old: Dm<bf16, m![User, Raw]> = HbmTensorView::<bf16, Chip, m![Raw]>::gather_buffer(before)
        .by_byte_offsets(from)
        .to_dm(&mut device.tdma);
    // SAFETY: the run's first three places, then what nobody reads.
    let old: Dm<bf16, m![User, (Seven = 3, Col) # 128]> = unsafe { old.reshape() };
    let mut run: Dm<bf16, m![User, Seven, Col]> = DmTensor::new();
    // A pass and no copy: the DMA refuses these strides.
    device
        .main
        .begin(old.view())
        .fetch::<m![User, Seven = 3, Col / 8], m![Col % 8]>()
        .collect::<m![User, Seven = 3, Col / 8], m![Col % 8 # 16]>()
        .commit_trim::<m![Col % 8]>()
        .commit_view(run.view_mut().tile::<m![Seven], 3, m![User, Seven = 3 #{!} 8, Col]>(0));
    let taps: Dm<f32, m![Tap, Col, Eight]> = taps.to_dm(&mut device.tdma);
    front::project(device, &weights, &rows, &mut x, 1);
    let (silu, last, _) = conv4(device, &x, &taps, run, |device, run| {
        run.view().to_hbm_view(&mut device.tdma, after.view_mut())
    });
    silu.view().to_hbm_view(&mut device.tdma, activated.view_mut());
    last.view().to_hbm_view(&mut device.tdma, plain.view_mut());
}

/// [`gdp_front4x4`] from the projections on: the run's new four at three to seven, the window a tap of
/// the run, the convolution, the SiLU and the plain last block. `store` takes the run under the passes
/// after, where a block of sixteen users keeps its tail. Returns the activated and the plain as
/// [`super::mistral5_gdp_front::Activated`] and `Plain` hold them, row `4 v + u`, and the run.
pub(super) fn conv4(
    device: &mut Device,
    x: &Dm<bf16, m![Grp, Col, Row]>,
    taps: &Dm<f32, m![Tap, Col, Eight]>,
    mut run: Dm<bf16, m![User, Seven, Col]>,
    store: impl FnOnce(&mut Device, &Dm<bf16, m![User, Seven, Col]>),
) -> (Dm<f32, m![Grp, Row, Col]>, Dm<f32, m![Grp, Row, Col % 8]>, Dm<bf16, m![User, Seven, Col]>) {
    into_run(device, x, &mut run);
    // A window a tap of the run: the run at `tap .. tap + 4` is the window at `tap`, in order. Four copies, the
    // `#[unroll]` of `gdp_front4x4` by hand: a plain function may not carry the attribute.
    let mut window: Dm<bf16, m![Tap, Four, User, Col]> = DmTensor::new();
    window_tap(device, &run, &mut window, 0);
    window_tap(device, &run, &mut window, 1);
    window_tap(device, &run, &mut window, 2);
    window_tap(device, &run, &mut window, 3);
    let taps = taps_vrf(device, taps);
    let mixed: Dm<f32, m![Four, User, Col]> = convolve(device, &window, &taps);
    store(device, &run);
    let silu: Dm<f32, m![Four, User, Col]> = device
        .main
        .begin(mixed.view())
        .fetch::<m![Four, User, Col / 8], m![Col % 8]>()
        .collect::<m![Four, User, Col / 8], m![Col % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Four, User, Col / 4], m![Col % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Stash)
        .vector_widen_concat::<m![Four, User, Col / 8], m![Col % 8]>()
        .vector_final()
        .commit_trim::<m![Col % 8]>()
        .commit();
    let last: Dm<f32, m![Four, User, Col % 8]> = device
        .main
        .begin(mixed.view().tile::<m![Col / 8], 1, m![Four, User, 1 # 5, Col % 8]>(4))
        .fetch::<m![Four, User], m![Col % 8]>()
        .collect::<m![Four, User], m![Col % 8]>()
        .commit_trim::<m![Col % 8]>()
        .commit();
    // SAFETY: row `4 v + u` is row `8 Grp + Row` in the same wire order.
    let silu: Dm<f32, m![Grp, Row, Col]> = unsafe { silu.reshape() };
    let last: Dm<f32, m![Grp, Row, Col % 8]> = unsafe { last.reshape() };
    (silu, last, run)
}

/// One window copy: the run at `tap .. tap + 4` into the window at `tap`.
fn window_tap(
    device: &mut Device,
    run: &Dm<bf16, m![User, Seven, Col]>,
    window: &mut Dm<bf16, m![Tap, Four, User, Col]>,
    tap: usize,
) {
    let four = run.view().tile::<m![Seven], 4, m![User, Seven = 4 # 8, Col]>(tap);
    // SAFETY: four of the seven in order, under the window's name for them.
    unsafe { four.reshape::<Chip, m![Half], m![Part], m![User, Four # 8, Col]>() }.to_dm_view(
        &mut device.tdma,
        window.view_mut().tile::<m![Tap], 1, m![1 #{!} 4, Four, User, Col]>(tap),
    );
}

/// The projections `x` into the run at three, in the run's order: row `4 v + u` is `(Grp, Row)`,
/// the run's new part `(User, v)`, with `u = Row % 4` and `v = 2 Grp + Row / 4`. The pass commits
/// `[Row % 4, Grp, Row / 4, Col]` — the run's order in the projection's own names — which is
/// `(User, Seven = 4, Col)` in the same wire order, and a DMA writes it into the run at three.
fn into_run(device: &mut Device, x: &Dm<bf16, m![Grp, Col, Row]>, run: &mut Dm<bf16, m![User, Seven, Col]>) {
    let proj: Dm<bf16, m![Row % 4, Grp, Row / 4, Col]> = device
        .main
        .begin(x.view())
        .fetch::<m![Grp, Col], m![Row]>()
        .collect::<m![Grp, Col], m![Row # 16]>()
        .transpose::<m![Grp, Col / 4, Row], m![Col % 4 # 16]>()
        .commit_trim::<m![Col % 4]>()
        .commit();
    // SAFETY: (Row % 4, Grp, Row / 4, Col) is (User, v, Col) = (User, Seven = 4, Col) in order.
    let proj = unsafe { proj.reshape::<Chip, m![Half], m![Part], m![User, Seven = 4, Col]>() };
    proj.view().to_dm_view(
        &mut device.tdma,
        run.view_mut().tile::<m![Seven], 4, m![User, Seven = 4 #{!} 8, Col]>(3),
    );
}

/// The taps as `[Tap, Col]`, one value a lane, taken from the eight equal values of [`Taps`].
fn taps_vrf(
    device: &mut Device,
    taps: &Dm<f32, m![Tap, Col, Eight]>,
) -> VrfTensor<f32, Chip, m![Half], m![Part], m![Tap, Col]> {
    // The eight equal values go outermost: a packet then has eight columns next to each other.
    let turned: Dm<f32, m![Eight, Tap, Col]> = device
        .main
        .begin(taps.view())
        .fetch::<m![Tap, Col], m![Eight]>()
        .collect::<m![Tap, Col], m![Eight]>()
        .transpose::<m![Tap, Col / 2, Eight], m![Col % 2 # 8]>()
        .commit_trim::<m![Col % 2]>()
        .commit();
    device
        .sub
        .begin(turned.view().tile::<m![Eight], 1, m![1 # 8, Tap, Col]>(0))
        .fetch::<m![Tap, Col / 8], m![Col % 8]>()
        .collect::<m![Tap, Col / 8], m![Col % 8]>()
        .to_vrf()
}

/// The convolution of the window, as [`front::convolve`]'s: tap reduced innermost in time, tap zero
/// first, the products then the sum, in FP32.
fn convolve(
    device: &mut Device,
    window: &Dm<bf16, m![Tap, Four, User, Col]>,
    taps: &VrfTensor<f32, Chip, m![Half], m![Part], m![Tap, Col]>,
) -> Dm<f32, m![Four, User, Col]> {
    device
        .main
        .begin(window.view())
        .fetch::<m![Four, User, Col / 8, Tap], m![Col % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Four, User, Col / 8, Tap], m![Col % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Four, User, Col / 8, Tap, Col % 8 / 4], m![Col % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), taps)
        .vector_intra_slice_reduce::<Tap, m![Four, User, Col / 4], m![Col % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Four, User, Col / 8], m![Col % 8]>()
        .vector_final()
        .commit_trim::<m![Col % 8]>()
        .commit()
}

/// Fills an output with `nan`, as a check fills its outputs before a launch.
pub(super) async fn fill<D: MaterializableScalar, A: M>(
    device: &mut Device,
    out: &mut HbmTensor<D, Chip, A>,
    nan: D,
) -> io::Result<()> {
    HostTensor::<D, A>::from_vec(vec![nan; A::SIZE])
        .to_hbm::<Chip, A>(&mut device.pdma)
        .output(out)
        .await
        .map_err(|e| io::Error::other(e.to_string()))
}

/// [`gdp_front4x4`] against [`super::mistral5_gdp_front::gdp_front16`] on the chip: random weights
/// (about `1 / sqrt(3072)`), taps, rows and a random `before`, kept = `[0, 3, 1, 2]`. The kernel
/// runs three times, its outputs filled with NaN first; the reference is `gdp_front16` launched
/// four times, token `v` a time, user `u` in row `u` and the other rows zero, the tail made on the
/// host from the same three old projections and carried from launch to launch as the kernel leaves
/// it. Reported: the bits of the activated, the plain and the stored run (against the tail
/// `gdp_front16` left) that differ — all must be zero — the largest error over the reference's
/// root mean square, and the microseconds of the third launch of either.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use furiosa_opt_std::runtime::launch;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f64 / (1u64 << 24) as f64;
    let bf16_bytes = |values: f64| bf16::from_f32(values as f32).to_bits().to_le_bytes();

    // The weights, about 1 / sqrt(3072) a value; the taps, eight equal values a (tap, column);
    // the rows, row `4 v + u` the normed row of user `u`'s token `v`; the `before`, a random run.
    let scale = 1.0 / (In::SIZE as f64).sqrt();
    let weights: Vec<u8> = (0..Half::SIZE * Part::SIZE * Col::SIZE * In::SIZE)
        .flat_map(|_| bf16_bytes((2.0 * unit(next()) - 1.0) * scale))
        .collect();
    let taps: Vec<u8> = (0..Half::SIZE * Part::SIZE * Tap::SIZE * Col::SIZE)
        .flat_map(|_| {
            let tap = (2.0 * unit(next()) - 1.0) as f32;
            std::iter::repeat_n(tap.to_le_bytes(), Eight::SIZE).flatten()
        })
        .collect();
    let grid: Vec<u8> = (0..Grp::SIZE * Row::SIZE * In::SIZE)
        .flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0))
        .collect();
    let before_bytes: Vec<u8> = (0..Half::SIZE * Part::SIZE * User::SIZE * Seven::SIZE * Col::SIZE)
        .flat_map(|_| bf16_bytes(2.0 * unit(next()) - 1.0))
        .collect();
    let kept = [0usize, 3, 1, 2];
    let froms: Vec<u8> = froms(&kept).into_iter().flat_map(i32::to_le_bytes).collect();
    // The tail `gdp_front16` starts from: the same three old projections, user `u` in row `u`.
    let mut tail_bytes = vec![0u8; Half::SIZE * Part::SIZE * 3 * Grp::SIZE * Col::SIZE * Row::SIZE * 2];
    for h in 0..Half::SIZE {
        for p in 0..Part::SIZE {
            for t in 0..3 {
                for u in 0..User::SIZE {
                    let from =
                        ((((h * Part::SIZE + p) * User::SIZE + u) * Seven::SIZE + kept[u] + 1 + t) * Col::SIZE) * 2;
                    // [Half, Part, Tap, Grp, Col, Row]: a user's columns lie a group of rows apart.
                    let to = ((((h * Part::SIZE + p) * 3 + t) * Grp::SIZE * Col::SIZE) * Row::SIZE + u) * 2;
                    for col in 0..Col::SIZE {
                        tail_bytes[to + col * Row::SIZE * 2..][..2].copy_from_slice(&before_bytes[from + col * 2..][..2]);
                    }
                }
            }
        }
    }

    // The chip's tables.
    let weights_buf = super::mistral5_gdp_block::upload(device, weights).await?;
    let taps_buf = super::mistral5_gdp_block::upload(device, taps).await?;
    let before = super::mistral5_gdp_block::upload(device, before_bytes).await?;
    let from_buf = super::mistral5_gdp_block::upload(device, froms).await?;
    let rows_buf = super::mistral5_gdp_block::upload(device, grid.clone()).await?;
    let (weights, taps, from, rows): (front::Weights, front::Taps, Froms, front::RowsIn) = (
        super::qwen4_arena::tensor(&weights_buf)?,
        super::qwen4_arena::tensor(&taps_buf)?,
        super::qwen4_arena::tensor(&from_buf)?,
        super::qwen4_arena::tensor(&rows_buf)?,
    );

    // The kernel three times, its outputs NaN first.
    let (act4, plain4, after) = (
        super::mistral5_gdp_block::alloc(device, Half::SIZE * Part::SIZE * Grp::SIZE * Row::SIZE * Col::SIZE * 4)?,
        super::mistral5_gdp_block::alloc(device, Half::SIZE * Part::SIZE * Grp::SIZE * Row::SIZE * 8 * 4)?,
        super::mistral5_gdp_block::alloc(device, Half::SIZE * Part::SIZE * User::SIZE * Seven::SIZE * Col::SIZE * 2)?,
    );
    let (mut act4, mut plain4, mut after): (front::Activated, front::Plain, Runs) = (
        super::qwen4_arena::tensor(&act4)?,
        super::qwen4_arena::tensor(&plain4)?,
        super::qwen4_arena::tensor(&after)?,
    );
    let mut us4 = Vec::new();
    for _ in 0..3 {
        fill(device, &mut act4, f32::NAN).await?;
        fill(device, &mut plain4, f32::NAN).await?;
        fill(device, &mut after, bf16::from_f32(f32::NAN)).await?;
        let started = Instant::now();
        launch(
            gdp_front4x4,
            (&mut *device, &weights, &taps, &rows, &before, &from, &mut after, &mut act4, &mut plain4),
        )
        .await
        .map_err(other)?;
        us4.push(started.elapsed().as_secs_f64() * 1e6);
    }

    // The reference: `gdp_front16` four times, token `v` a time, the tail carried as the kernel
    // leaves it, the other rows zero.
    let tail_buf = super::mistral5_gdp_block::upload(device, tail_bytes).await?;
    let mut tail: front::Tail = super::qwen4_arena::tensor(&tail_buf)?;
    let (act16, plain16) = (
        super::mistral5_gdp_block::alloc(device, Half::SIZE * Part::SIZE * Grp::SIZE * Row::SIZE * Col::SIZE * 4)?,
        super::mistral5_gdp_block::alloc(device, Half::SIZE * Part::SIZE * Grp::SIZE * Row::SIZE * 8 * 4)?,
    );
    let (mut act16, mut plain16): (front::Activated, front::Plain) = (
        super::qwen4_arena::tensor(&act16)?,
        super::qwen4_arena::tensor(&plain16)?,
    );
    let (mut act_ref, mut plain_ref, mut us16) = (Vec::new(), Vec::new(), Vec::new());
    for v in 0..4 {
        let mut rows_v = vec![0u8; Grp::SIZE * Row::SIZE * In::SIZE * 2];
        for u in 0..User::SIZE {
            let from = (4 * v + u) * In::SIZE * 2;
            rows_v[u * In::SIZE * 2..][..In::SIZE * 2].copy_from_slice(&grid[from..from + In::SIZE * 2]);
        }
        let rows16_buf = super::mistral5_gdp_block::upload(device, rows_v).await?;
        let rows16: front::RowsIn = super::qwen4_arena::tensor(&rows16_buf)?;
        fill(device, &mut act16, f32::NAN).await?;
        fill(device, &mut plain16, f32::NAN).await?;
        let started = Instant::now();
        launch(
            front::gdp_front16,
            (&mut *device, &weights, &taps, &rows16, &mut tail, &mut act16, &mut plain16),
        )
        .await
        .map_err(other)?;
        us16.push(started.elapsed().as_secs_f64() * 1e6);
        act_ref.push(act16.to_host::<m![Half, Part, Grp, Row, Col]>(&mut device.pdma).await.map_err(other)?.into_vec());
        plain_ref.push(
            plain16
                .to_host::<m![Half, Part, Grp, Row, Col % 8]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        );
    }
    let tail_left = super::mistral5_layer::halves(&super::mistral5_layer::read(device, &tail_buf).await?);

    // The comparisons: the bits that differ, and the largest error over the reference's rms.
    let act4 = act4.to_host::<m![Half, Part, Grp, Row, Col]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let plain4 = plain4
        .to_host::<m![Half, Part, Grp, Row, Col % 8]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let after4 = after.to_host::<m![Half, Part, User, Seven, Col]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let (part, grp_n, row_n, col_n) = (Part::SIZE, Grp::SIZE, Row::SIZE, Col::SIZE);
    let act_n = Half::SIZE * part * grp_n * row_n * col_n;
    let (mut act_differ, mut plain_differ, mut run_differ) = (0f64, 0f64, 0f64);
    let (mut worst, mut squares) = (0f64, 0f64);
    for h in 0..Half::SIZE {
        for p in 0..part {
            let slice = h * part + p;
            for grp in 0..grp_n {
                for row in 0..row_n {
                    let r = 8 * grp + row;
                    let (v, u) = (r / User::SIZE, r % User::SIZE);
                    let (want_row, got_row) = (slice * grp_n * row_n + u, (slice * grp_n + grp) * row_n + row);
                    for col in 0..col_n {
                        let got = act4[got_row * col_n + col];
                        let want = act_ref[v][want_row * col_n + col];
                        if got.to_bits() != want.to_bits() {
                            act_differ += 1.0;
                        }
                        let (g, w) = (f64::from(got), f64::from(want));
                        let error = (g - w).abs();
                        if error.is_nan() {
                            worst = f64::INFINITY;
                        } else {
                            worst = worst.max(error);
                        }
                        squares += w * w;
                    }
                    for col in 0..8 {
                        let got = plain4[got_row * 8 + col];
                        let want = plain_ref[v][want_row * 8 + col];
                        if got.to_bits() != want.to_bits() {
                            plain_differ += 1.0;
                        }
                    }
                }
            }
            for u in 0..User::SIZE {
                for t in 0..3 {
                    // The tail `gdp_front16` left: [Half, Part, Tap, Grp, Col, Row], user `u` in row `u`.
                    let want_at = ((slice * 3 + t) * grp_n * col_n) * row_n + u;
                    let got_at = ((slice * User::SIZE + u) * Seven::SIZE + 4 + t) * col_n;
                    for col in 0..col_n {
                        let got = after4[got_at + col];
                        let want = tail_left[want_at + col * row_n];
                        if got.to_bits() != want.to_bits() {
                            run_differ += 1.0;
                        }
                    }
                }
            }
        }
    }
    let rms = (squares / (act_n as f64)).sqrt();

    Ok(vec![
        ("gdpfront4 activated bits that differ".into(), act_differ),
        ("gdpfront4 plain bits that differ".into(), plain_differ),
        ("gdpfront4 run bits that differ".into(), run_differ),
        ("gdpfront4 largest error over rms".into(), worst / rms),
        ("gdpfront4 third launch us".into(), us4[2]),
        ("gdpfront16 third launch us".into(), us16[2]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offsets of the run at `a + 1 .. a + 4` of every slice's and user's, in slice-major
    /// order: a slice's run is 2560 bytes, a user's 640, and the old three start at `(a + 1) * 80`.
    #[test]
    fn froms_offsets() {
        let kept = [0, 3, 1, 2];
        let froms = froms(&kept);
        assert_eq!(froms.len(), Half::SIZE * Part::SIZE * User::SIZE);
        let at = |slice: usize, user: usize| froms[slice * User::SIZE + user] as usize;
        assert_eq!(at(0, 0), 1 * 80);
        assert_eq!(at(0, 1), 1 * 640 + 4 * 80);
        assert_eq!(at(0, 2), 2 * 640 + 2 * 80);
        assert_eq!(at(0, 3), 3 * 640 + 3 * 80);
        assert_eq!(at(1, 2), 2560 + 2 * 640 + 2 * 80);
        let last = Half::SIZE * Part::SIZE - 1;
        assert_eq!(at(last, 3), 511 * 2560 + 3 * 640 + 3 * 80);
    }
}