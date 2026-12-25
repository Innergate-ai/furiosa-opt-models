//! PLE's key and value projections, gated streams and dilated convolution over a chunk of 16 rows
//! (innergate): the same arithmetic as the 128-row [`super::qwen4_prefill::ple_proj_rows`],
//! [`super::qwen4_ple::ple_gate_rows`] and [`super::qwen4_ple::ple_conv_rows`], over a single
//! decode step's at-most-16 users, so a decode step's rows no longer copy 112 empty rows. Only the
//! number of rows changes: the inputs split over slices and packets, the order of sums and the
//! casts are those of the 128-row kernels, so the first 16 rows come out bit-equal.
//!
//! The 128-row kernels split the rows into two 64-row clusters (`Chunk / 64`) and put one stream
//! line of one row a slice (`[Chunk % 64, Streams]`), looping over the four streams. Here 16 rows
//! split into two 8-row clusters (`Chunk / 8`), and a slice still holds one stream line of one
//! row — `[Chunk % 8, Streams]`, the streams padded up so the slice mapping is a whole 256 (as
//! `qwen4_back16::inject_rows16`). All four streams sit side by side on the slice axis, so the
//! 128-row kernels' `for stream in 0..4` loops disappear: one pass does all streams. The
//! reductions stay inside a slice, in the 128-row kernels' order, so every value is the same sum
//! in the same order.

use super::qwen4_back16::rows_panel16;
use super::qwen4_front16::{
    half_op, half_vrf, project_panel_split, store_panel_rows, Chunk, Panel, Rows, StreamRows,
};
use super::qwen4_hc::{Rank, Streams};
use super::qwen4_ple::{ConvWeight, NormWeight, Tap};
use super::qwen4_project::{Dense, Hidden, Square, Wide};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

type Chip = m![1];
type One = m![1 # 8];
type PCl = m![Chunk / 8];
type PSl = m![Chunk % 8, Streams # 32];
/// One stream line of one row: 2048 values, the slice holding the row's line for one stream.
type PLine<D = bf16> = DmTensor<D, Chip, PCl, PSl, m![Hidden]>;


/// Half `h` of each line into the VRF in FP32 (an f32 line; [`super::qwen4_front16::half_vrf`]
/// casts a bf16 line).
fn half_vrf_f32<C: M, S: M>(
    device: &mut Device,
    line: &DmTensor<f32, Chip, C, S, m![Hidden]>,
    half: usize,
) -> VrfTensor<f32, Chip, C, S, m![Hidden % 1024]> {
    device
        .sub
        .begin(
            line.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # 2048]>(half),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

/// [`super::qwen4_ple::norm_lines`] over 16 rows: `bf16(bf16(x / rms(x)) w)` per line, the
/// variance a slice's in-slice sum over `Hidden` as the 128-row kernel's.
fn norm_lines16(device: &mut Device, x: &PLine, w: &PLine<f32>) -> PLine {
    const EPS: f32 = 1e-6;
    let variance: DmTensor<f32, Chip, PCl, PSl, One> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: VrfTensor<f32, Chip, PCl, PSl, One> = device
        .sub
        .begin(variance.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let mut out: PLine = DmTensor::new();
    for half in 0..2 {
        let w = half_vrf_f32(device, w, half);
        device
            .main
            .begin(
                x.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
        drop(w);
    }
    drop(inverse);
    out
}

/// [`super::qwen4_ple::stream_gates`] over 16 rows: `bf16(sigmoid(sign(g) sqrt(max(|g|, 0.001))))`
/// with `g = bf16(bf16(dot) / sqrt(2048))`, the dot the slice's in-slice sum over `Hidden` of the
/// bf16 products, as the 128-row kernel's.
fn stream_gates16(device: &mut Device, key: &PLine, query: &PLine) -> DmTensor<bf16, Chip, PCl, PSl, One> {
    const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);
    let mut product: PLine = DmTensor::new();
    for half in 0..2 {
        let kv = half_vrf(device, key, half);
        half_op(
            device,
            query,
            &kv,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut product,
            half,
        );
        drop(kv);
    }
    // The host rounds the dot product to BF16 before the division: g = bf16(bf16(dot) / sqrt(2048)).
    let dot: DmTensor<bf16, Chip, PCl, PSl, One> = device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let g: DmTensor<bf16, Chip, PCl, PSl, One> = device
        .main
        .begin(dot.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(45.254_834f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let root: DmTensor<bf16, Chip, PCl, PSl, One> = device
        .main
        .begin(g.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, 0.001f32)
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let negative = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    let zero = TagGuard::matches([BitReq::Ignore, BitReq::One, BitReq::Ignore, BitReq::Ignore]);
    let sign: VrfTensor<f32, Chip, PCl, PSl, One> = device
        .sub
        .begin(g.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(negative, -1.0f32)
                .imm(zero, 0.0f32)
                .imm(TagGuard::all(), 1.0f32),
        )
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(root.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sign)
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit()
}

/// [`super::qwen4_ple::add_lines`] over 16 rows: `bf16(x + y)`.
fn add_lines16(device: &mut Device, x: &PLine, y: &PLine) -> PLine {
    let mut out: PLine = DmTensor::new();
    for half in 0..2 {
        let y = half_vrf(device, y, half);
        half_op(device, x, &y, FpBinaryOp::AddF, &mut out, half);
        drop(y);
    }
    out
}

/// One tap's weights of [`super::qwen4_ple::select_tap`], loaded straight from the HBM tensor:
/// the tap's tile of `conv`, copied to every row like the 128-row kernel's `conv.to_dm`.
fn tap_weights16(device: &mut Device, conv: &ConvWeight, tap: usize) -> PLine<f32> {
    let mut out: PLine<f32> = DmTensor::new();
    conv.view()
        .tile::<m![Tap], 1, m![Streams, Tap = 1 # Tap, Hidden]>(tap)
        .to_dm_view(&mut device.tdma, out.view_mut());
    out
}

/// One tap's contribution to the running sum, as [`super::qwen4_ple::conv_sum`]'s tap loop:
/// `sum += bf16(x) w` in FP32, the halves of the line through the VRF.
fn conv_tap16(device: &mut Device, x: &PLine, w: &PLine<f32>, sum: &mut PLine<f32>) {
    for half in 0..2 {
        let previous = half_vrf_f32(device, sum, half);
        let w = half_vrf_f32(device, w, half);
        device
            .main
            .begin(
                x.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
            .vector_fp_binary(FpBinaryOp::AddF, &previous)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                sum.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
        drop(previous);
        drop(w);
    }
}

/// A history alias's lines: 16 rows of four streams as 64 lines.
fn tap_of16(device: &mut Device, rows: &Rows<Wide>) -> PLine {
    // SAFETY: the 64 lines are 16 rows of four streams in order.
    let lines: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { rows.view().reshape() };
    lines.to_dm(&mut device.tdma)
}

/// Whether a batched decode step injects its n-grams on the chip (default) or on the host (`QWEN4_PLE16=0`).
pub(crate) fn ple16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PLE16").map_or(true, |v| v != "0"))
}

/// Rows of history the convolution reaches back.
const PAST: usize = 9;
const RING: usize = PAST + 1;
const ROW_BYTES: usize = Wide::SIZE * 2;
const STEP_BYTES: usize = Chunk::SIZE * ROW_BYTES;

/// A sequence's last nine normed rows, oldest first, as the host keeps them.
pub(crate) type History = Vec<Vec<f32>>;

/// The batched step's convolution history on the chip: ten steps of 16 rows, row `u` the batch's user `u`. A slot's
/// history is here (its row in `users`), or in `stash` when its batch went on without it, or with the slot itself;
/// the slot's `conv_away` tells the last case from the first two. Rows of absent users are zero.
pub(crate) struct PleRing {
    steps: HbmBuffer,
    embeddings: HbmBuffer,
    /// The slots of rows 0, 1, ..
    users: Vec<usize>,
    /// The step slot of the oldest of the nine rows.
    oldest: usize,
    stash: std::collections::HashMap<usize, History>,
    /// `QWEN4_PLE16_CHECK=1`: every slot's history kept apart, row by row as the steps leave them, and the counts of
    /// histories compared with it and found different.
    shadow: Option<(std::collections::HashMap<usize, History>, usize, usize)>,
}

impl PleRing {
    pub(crate) fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            steps: HbmBuffer::alloc(device, RING * STEP_BYTES).map_err(io::Error::other)?,
            embeddings: HbmBuffer::alloc(device, Chunk::SIZE * Hidden::SIZE * 2).map_err(io::Error::other)?,
            users: Vec::new(),
            oldest: 0,
            stash: std::collections::HashMap::new(),
            shadow: std::env::var_os("QWEN4_PLE16_CHECK").map(|_| Default::default()),
        })
    }

    /// The history rows of the ring's rows `rows`, a history each.
    async fn read(&self, device: &mut Device, rows: std::ops::Range<usize>) -> io::Result<Vec<History>> {
        let bytes = rows.len() * ROW_BYTES;
        let mut host = vec![0u8; PAST * bytes];
        let places = (0..PAST)
            .map(|back| {
                let at = (self.oldest + back) % RING * STEP_BYTES + rows.start * ROW_BYTES;
                self.steps.alias(at..at + bytes).map_err(io::Error::other)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut pairs = Vec::with_capacity(PAST);
        for (place, target) in places.iter().zip(host.chunks_exact_mut(bytes)) {
            pairs.push((place.slice(0, ..).map_err(io::Error::other)?, target));
        }
        device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
        let row = |back: usize, r: usize| -> Vec<f32> {
            host[back * bytes + r * ROW_BYTES..][..ROW_BYTES]
                .chunks_exact(2)
                .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect()
        };
        Ok((0..rows.len()).map(|r| (0..PAST).map(|back| row(back, r)).collect()).collect())
    }

    /// Slot `at`'s history, which its `conv_away` says is not with the slot.
    pub(crate) async fn take(&mut self, device: &mut Device, at: usize) -> io::Result<History> {
        let history = match self.users.iter().position(|&user| user == at) {
            Some(u) => self.read(device, u..u + 1).await?.remove(0),
            None => self
                .stash
                .remove(&at)
                .ok_or_else(|| io::Error::other(format!("slot {at}'s n-gram history is nowhere")))?,
        };
        self.compare("hand-back", at, &history);
        Ok(history)
    }

    fn compare(&mut self, place: &str, at: usize, history: &History) {
        if let Some((kept, compared, wrong)) = &mut self.shadow {
            *compared += 1;
            if kept.get(&at) != Some(history) {
                *wrong += 1;
                eprintln!("qwen4 ple ring check: slot {at} differs at a {place}");
            }
            if *compared % 200 == 0 {
                eprintln!("qwen4 ple ring check: {compared} histories compared, {wrong} different");
            }
        }
    }

    /// Whether the ring's rows are these slots', in order.
    pub(crate) fn holds(&self, users: &[usize]) -> bool {
        self.users == users
    }

    /// Keeps the rows of the slots that are not in `next` for [`Self::take`], before [`Self::fill`].
    pub(crate) async fn retire(&mut self, device: &mut Device, next: &[usize]) -> io::Result<()> {
        if self.users.iter().any(|user| !next.contains(user)) {
            let rows = self.read(device, 0..self.users.len()).await?;
            for (user, history) in self.users.iter().zip(rows) {
                if !next.contains(user) {
                    self.stash.insert(*user, history);
                }
            }
        }
        Ok(())
    }

    /// Makes the ring's rows `histories`, the slots `users`'.
    pub(crate) async fn fill(&mut self, device: &mut Device, users: Vec<usize>, histories: &[&History]) -> io::Result<()> {
        if users.len() > Chunk::SIZE
            || histories.len() != users.len()
            || histories.iter().any(|h| h.len() != PAST || h.iter().any(|row| row.len() != Wide::SIZE))
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "nine rows of history for each of at most 16 users"));
        }
        // Every row: an absent user's must be zero, whatever an earlier batch left there.
        let mut bytes = vec![0u8; RING * STEP_BYTES];
        for (u, history) in histories.iter().enumerate() {
            for (back, row) in history.iter().enumerate() {
                let place = &mut bytes[back * STEP_BYTES + u * ROW_BYTES..][..ROW_BYTES];
                for (b, v) in place.chunks_exact_mut(2).zip(row) {
                    b.copy_from_slice(&bf16::from_f32(*v).to_bits().to_le_bytes());
                }
            }
        }
        // Nobody's until the transfer ends.
        self.users.clear();
        let mut place = self.steps.alias(..).map_err(io::Error::other)?;
        let target = place.slice_mut(0, ..).map_err(io::Error::other)?;
        device.pdma.to_hbm(vec![(bytes.as_slice(), target)]).await.map_err(io::Error::other)?;
        for user in &users {
            self.stash.remove(user);
        }
        if let Some((kept, ..)) = &mut self.shadow {
            for (user, history) in users.iter().zip(histories) {
                kept.insert(*user, (*history).clone());
            }
            eprintln!("qwen4 ple ring check: filled for slots {users:?}");
        }
        self.users = users;
        self.oldest = 0;
        Ok(())
    }

    /// Uploads the users' n-gram embeddings, queues their injection into the first 16 rows of `h` and moves the ring
    /// one step on.
    pub(crate) async fn step(
        &mut self,
        device: &mut Device,
        projections: (&Dense<Hidden, Wide>, &Dense<Hidden, Square>),
        weights: &super::qwen4_ple::PleWeights,
        embeddings: &[Vec<bf16>],
        h: &mut StreamRows,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        if embeddings.len() != self.users.len() || embeddings.iter().any(|e| e.len() != Hidden::SIZE) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "one n-gram embedding for each of the ring's users"));
        }
        if self.shadow.is_some() {
            let rows = self.read(device, 0..self.users.len()).await?;
            for (user, history) in self.users.clone().into_iter().zip(&rows) {
                self.compare("step", user, history);
            }
        }
        let mut bytes: Vec<u8> = embeddings.iter().flatten().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        bytes.resize(Chunk::SIZE * Hidden::SIZE * 2, 0);
        {
            let mut place = self.embeddings.alias(..).map_err(io::Error::other)?;
            let target = place.slice_mut(0, ..).map_err(io::Error::other)?;
            device.pdma.to_hbm(vec![(bytes.as_slice(), target)]).await.map_err(io::Error::other)?;
        }
        let rows = |back: usize| -> io::Result<Rows<Wide>> {
            let at = (self.oldest + back) % RING * STEP_BYTES;
            super::qwen4_arena::tensor(&self.steps.alias(at..at + STEP_BYTES).map_err(io::Error::other)?)
        };
        let e: Rows<Hidden> = super::qwen4_arena::tensor(&self.embeddings)?;
        let (h9, h6, h3, mut now) = (rows(0)?, rows(3)?, rows(6)?, rows(PAST)?);
        work.push(super::qwen4_arena::pending(
            launch(
                ple_rows16,
                (
                    &mut *device,
                    projections,
                    (&weights.norm_key, &weights.norm_query, &weights.norm_conv),
                    &weights.conv,
                    &e,
                    (&h9, &h6, &h3),
                    &mut now,
                    h,
                ),
            )
            .submit(),
        ));
        if self.shadow.is_some() {
            super::qwen4_arena::finish(device, std::mem::take(work), &[]).await?;
            // This step's rows from where the kernel was told to put them.
            let left = super::qwen4_prefill::fetch::<m![Chunk, Wide]>(device, rows(PAST)?).await?;
            if let Some((kept, ..)) = &mut self.shadow {
                for (user, row) in self.users.iter().zip(left.chunks_exact(Wide::SIZE)) {
                    let history = kept.get_mut(user).expect("filled with the ring");
                    history.remove(0);
                    history.push(row.iter().map(|v| v.to_f32()).collect());
                }
            }
        }
        self.oldest = (self.oldest + 1) % RING;
        Ok(())
    }
}

/// [`super::qwen4_prefill::ple_proj_rows`], [`super::qwen4_ple::ple_gate_rows`] and
/// [`super::qwen4_ple::ple_conv_rows`] over 16 rows: the key and value projections of the
/// embeddings, the gated normed streams, and the dilated convolution over the history aliases
/// (`h9`, `h6`, `h3` the taps' rows, `now` the normed rows of this step).
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn ple_rows16(
    device: &mut Device,
    (key_w, value_w): (&Dense<Hidden, Wide>, &Dense<Hidden, Square>),
    (norm_key, norm_query, norm_conv): (&NormWeight, &NormWeight, &NormWeight),
    conv: &ConvWeight,
    e: &Rows<Hidden>,
    (h9, h6, h3): (&Rows<Wide>, &Rows<Wide>, &Rows<Wide>),
    now: &mut Rows<Wide>,
    h: &mut StreamRows,
) {
    // The key and value projections: each weight loaded once, its outputs split between the
    // clusters, as `qwen4_back16::gdn_back_rows16`.
    let e_panel: Panel<Hidden, Rank> = rows_panel16(device, e);
    let key_p = project_panel_split(device, key_w, &e_panel);
    let mut key: Rows<Wide> = HbmTensor::new();
    store_panel_rows(device, &key_p, key.view_mut());
    let value_p = project_panel_split(device, value_w, &e_panel);
    let mut value_rows: Rows<Square> = HbmTensor::new();
    store_panel_rows(device, &value_p, value_rows.view_mut());
    // The gate: one line (row, stream) a slice, all four streams side by side.
    let keys: PLine = {
        // SAFETY: the 64 lines are 16 rows of four streams in order.
        let lines: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { key.view().reshape() };
        lines.to_dm(&mut device.tdma)
    };
    let hs: PLine = {
        // SAFETY: the 64 lines are 16 rows of four streams in order.
        let lines: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { h.view().reshape() };
        lines.to_dm(&mut device.tdma)
    };
    let value: PLine = {
        // SAFETY: Square and Hidden are both 2048 features in row-major order; every stream of a
        // row reads the row's value line.
        let values: HbmTensorView<'_, bf16, Chip, m![Chunk, Hidden]> =
            unsafe { value_rows.view().reshape() };
        values.to_dm(&mut device.tdma)
    };
    // Each stream's norm weights, copied to every row like the conv taps.
    let nw_key: PLine<f32> = norm_key.to_dm(&mut device.tdma);
    let nw_query: PLine<f32> = norm_query.to_dm(&mut device.tdma);
    let nw_conv: PLine<f32> = norm_conv.to_dm(&mut device.tdma);
    // The convolution's inputs load under the gate's passes: the taps' history rows and the four
    // taps' weights, the last tap being the normed rows the gate computes below.
    let w0 = tap_of16(device, h9);
    let w1 = tap_of16(device, h6);
    let w2 = tap_of16(device, h3);
    let wt0 = tap_weights16(device, conv, 0);
    let wt1 = tap_weights16(device, conv, 1);
    let wt2 = tap_weights16(device, conv, 2);
    let wt3 = tap_weights16(device, conv, 3);
    let kn = norm_lines16(device, &keys, &nw_key);
    let qn = norm_lines16(device, &hs, &nw_query);
    let gates = stream_gates16(device, &kn, &qn);
    let gate: VrfTensor<f32, Chip, PCl, PSl, One> = device
        .sub
        .begin(gates.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .to_vrf();
    let gated: PLine = device
        .main
        .begin(value.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gate)
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(gate);
    let normed = norm_lines16(device, &gated, &nw_conv);
    // The normed rows leave in DM only: the convolution's last tap reads them here, and `now`
    // records them for the next step's history.
    {
        // SAFETY: the normed lines are 16 rows of four streams in order.
        let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
            unsafe { now.view_mut().reshape() };
        normed.view().to_hbm_view(&mut device.tdma, out);
    }
    // The convolution: taps from the history aliases loaded above, the last tap the normed rows.
    let mut sum: PLine<f32> = DmTensor::new();
    // The 128-row kernel starts the sum at `bf16(x0) * 0.0`, then adds every tap, tap 0 included.
    for half in 0..2 {
        device
            .main
            .begin(
                w0.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                sum.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
    }
    conv_tap16(device, &w0, &wt0, &mut sum);
    conv_tap16(device, &w1, &wt1, &mut sum);
    conv_tap16(device, &w2, &wt2, &mut sum);
    conv_tap16(device, &normed, &wt3, &mut sum);
    let mut rounded: PLine = DmTensor::new();
    for half in 0..2 {
        device
            .main
            .begin(
                sum.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                rounded
                    .view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
    }
    let activated: PLine = device
        .main
        .begin(rounded.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let q = add_lines16(device, &gated, &activated);
    let out = add_lines16(device, &hs, &q);
    // SAFETY: the output lines are 16 rows of four streams in order.
    let h_out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { h.view_mut().reshape() };
    out.view().to_hbm_view(&mut device.tdma, h_out);
}
/// The 16-row PLE kernel against the three 128-row ones, on the first 16 rows of random inputs:
/// the streams `h` it updates and the normed rows `now` whose bits differ, non-finite values, the
/// largest magnitude, and microseconds a launch over `n` of the new kernel and of the three old
/// ones together. Each run starts from a freshly uploaded copy of the streams; the history buffer's
/// first nine rows stay random, the rest the old gate kernel writes.
pub async fn ple16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
    use super::qwen4_front16::{first, Lines as Lines16};
    use super::qwen4_prefill::{self as p, Chunk as Chunk128, Lines as Lines512};
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    macro_rules! rnd {
        ($count:expr, $scale:expr) => {{
            (0..$count)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    $scale * (2.0 * ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0)
                })
                .collect::<Vec<f32>>()
        }};
    }
    macro_rules! up_b {
        ($t:ty, $e:ty, $count:expr, $scale:expr) => {{
            let v: Vec<bf16> = rnd!($count, $scale).into_iter().map(bf16::from_f32).collect();
            let t: $t = HostTensor::<bf16, $e>::from_vec(v)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    macro_rules! up_vec {
        ($t:ty, $e:ty, $vec:expr) => {{
            let t: $t = HostTensor::<bf16, $e>::from_vec($vec)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    // The weights: the projections at 0.03, the norm weights around 1 (as `PleWeights` offsets
    // them), the convolution taps at 0.03.
    let key_w = up_b!(Dense<Hidden, Wide>, m![Wide, Hidden], Wide::SIZE * Hidden::SIZE, 0.03);
    let value_w =
        up_b!(Dense<Hidden, Square>, m![Square, Hidden], Square::SIZE * Hidden::SIZE, 0.03);
    macro_rules! up_norm {
        () => {{
            let v: Vec<f32> = rnd!(Streams::SIZE * Hidden::SIZE, 0.05)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let t: NormWeight = HostTensor::<f32, m![Streams, Hidden]>::from_vec(v)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            t
        }};
    }
    let norm_key: NormWeight = up_norm!();
    let norm_query: NormWeight = up_norm!();
    let norm_conv: NormWeight = up_norm!();
    let conv: ConvWeight = HostTensor::<f32, m![Streams, Tap, Hidden]>::from_vec(
        rnd!(Streams::SIZE * Tap::SIZE * Hidden::SIZE, 0.03),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    // The 128-row embeddings and streams; the 16-row kernels read their first 16 rows.
    let e = up_b!(p::Rows<Hidden>, m![Chunk128, Hidden], Chunk128::SIZE * Hidden::SIZE, 1.0);
    let h_base: Vec<bf16> = rnd!(Lines512::SIZE * Hidden::SIZE, 1.0)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    // The history: 9 + 128 rows, the first nine random.
    let row_bytes = Wide::SIZE * 2;
    let history = HbmBuffer::alloc(device, (9 + Chunk128::SIZE) * row_bytes).map_err(other)?;
    {
        let init: Vec<u8> = rnd!(9 * Wide::SIZE, 1.0)
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let mut target = history.alias(..9 * row_bytes).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(init.as_slice(), target.slice_mut(0, ..).map_err(other)?)])
            .await
            .map_err(other)?;
    }
    let mut key: p::Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
    let mut value: p::Rows<Square> = HbmTensor::alloc(device).map_err(other)?;
    let mut gated: p::Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
    let e16: Rows<Hidden> = first(&e)?;
    // The convolution taps of the first 16 rows: history rows 0..16, 3..19, 6..22, and the normed
    // rows of this step the new kernel computes.
    let h9: Rows<Wide> = tensor(&history.alias(0..16 * row_bytes).map_err(other)?)?;
    let h6: Rows<Wide> = tensor(&history.alias(3 * row_bytes..19 * row_bytes).map_err(other)?)?;
    let h3: Rows<Wide> = tensor(&history.alias(6 * row_bytes..22 * row_bytes).map_err(other)?)?;
    let mut now: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
    let mut report: Vec<(String, f64)> = Vec::new();
    macro_rules! differ {
        ($name:literal, $a:expr, $b:expr, $kept:expr) => {{
            let a = $a;
            let b = $b;
            let count = a.iter().zip(&b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad = a.iter().chain(&b).filter(|v| !v.to_f32().is_finite()).count();
            let largest = a.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
            report.push((format!("{} differ of {}", $name, $kept), count as f64));
            report.push((format!("{} non-finite", $name), bad as f64));
            report.push((format!("{} largest", $name), f64::from(largest)));
        }};
    }
    // The old three as the prefill launches them, then the new kernel; each run from fresh streams.
    for _ in 0..2 {
        let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
        let mut h_new =
            up_vec!(StreamRows, m![Lines16, Hidden], h_base[..Lines16::SIZE * Hidden::SIZE].to_vec());
        launch(
            p::ple_proj_rows,
            (&mut *device, &key_w, &value_w, &e, &mut key, &mut value),
        )
        .await
        .map_err(other)?;
        let mut history_out =
            history
                .alias(9 * row_bytes..(9 + Chunk128::SIZE) * row_bytes)
                .map_err(other)?;
        launch(
            super::qwen4_ple::ple_gate_rows,
            (
                &mut *device,
                &norm_key,
                &norm_query,
                &norm_conv,
                &key,
                &value,
                &h_old,
                &mut history_out,
                &mut gated,
            ),
        )
        .await
        .map_err(other)?;
        launch(
            super::qwen4_ple::ple_conv_rows,
            (&mut *device, &conv, &history, &gated, &mut h_old),
        )
        .await
        .map_err(other)?;
        launch(
            ple_rows16,
            (
                &mut *device,
                (&key_w, &value_w),
                (&norm_key, &norm_query, &norm_conv),
                &conv,
                &e16,
                (&h9, &h6, &h3),
                &mut now,
                &mut h_new,
            ),
        )
        .await
        .map_err(other)?;
        let a = h_old
            .to_host::<m![Lines512, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let b = h_new
            .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let kept = Lines16::SIZE * Hidden::SIZE;
        let a = a[..kept].to_vec();
        differ!("ple h", a, b, kept);
        // The normed rows against the old gate kernel's history rows 9..25.
        let mid: Rows<Wide> =
            tensor(&history.alias(9 * row_bytes..25 * row_bytes).map_err(other)?)?;
        let c = mid
            .to_host::<m![Chunk, Wide]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let d = now
            .to_host::<m![Chunk, Wide]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let kept = Chunk::SIZE * Wide::SIZE;
        differ!("ple now", c, d, kept);
    }
    macro_rules! time {
        ($name:literal, $run:expr) => {{
            let t = std::time::Instant::now();
            let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
            for _ in 0..n {
                work.push(super::qwen4_arena::pending($run.submit()));
            }
            for w in work {
                w.await?;
            }
            report.push(($name.into(), t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64));
        }};
    }
    let mut h_old = up_vec!(p::StreamRows, m![Lines512, Hidden], h_base.clone());
    let mut h_new =
        up_vec!(StreamRows, m![Lines16, Hidden], h_base[..Lines16::SIZE * Hidden::SIZE].to_vec());
    let mut history_out =
        history
            .alias(9 * row_bytes..(9 + Chunk128::SIZE) * row_bytes)
            .map_err(other)?;
    time!(
        "ple 16 us",
        launch(
            ple_rows16,
            (
                &mut *device,
                (&key_w, &value_w),
                (&norm_key, &norm_query, &norm_conv),
                &conv,
                &e16,
                (&h9, &h6, &h3),
                &mut now,
                &mut h_new,
            )
        )
    );
    let t = std::time::Instant::now();
    let mut work: Vec<super::qwen4_arena::Pending> = Vec::new();
    for _ in 0..n {
        work.push(super::qwen4_arena::pending(
            launch(
                p::ple_proj_rows,
                (&mut *device, &key_w, &value_w, &e, &mut key, &mut value),
            )
            .submit(),
        ));
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_ple::ple_gate_rows,
                (
                    &mut *device,
                    &norm_key,
                    &norm_query,
                    &norm_conv,
                    &key,
                    &value,
                    &h_old,
                    &mut history_out,
                    &mut gated,
                ),
            )
            .submit(),
        ));
        work.push(super::qwen4_arena::pending(
            launch(
                super::qwen4_ple::ple_conv_rows,
                (&mut *device, &conv, &history, &gated, &mut h_old),
            )
            .submit(),
        ));
    }
    for w in work {
        w.await?;
    }
    report.push((
        "ple 128 x3 us".into(),
        t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
    ));
    Ok(report)
}
