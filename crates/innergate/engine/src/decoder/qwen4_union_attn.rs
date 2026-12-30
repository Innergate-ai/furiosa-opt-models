//! Sparse prefill attention over the union of a chunk's selected QSA blocks. Each 512-block
//! window uses the matrix-engine chunk attention, and FP32 log-sum-exp merges join the windows.

use super::qwen4_attn::{Cache, D, G, Kv};
use super::qwen4_chunk_attn::{
    ChunkAttended, Half2, Identity, Queries, StatLanes, WindowAccum, WindowStats, Zeros, ZerosD,
};
use super::qwen4_hugebuf::HugeBuf;
use super::qwen4_project::Hidden;
use super::qwen4_kvpool::{PageTable, QSA_BLOCK};
use super::qwen4_prefill::{Chunk, Lines};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::collections::HashMap;
use std::io;
use std::time::Instant;

axes![UnionBlocks = 512, UnionPages = 256, E2 = 2, B4 = 4];

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![UnionPages];
type MCl = m![Lines / 256];
type MSl = m![Lines % 256];
type One = m![1 # 8];
type BlockPayload = m![B4, Kv, D];
type Positions = m![E2, B4];
type Gathered<T> = DmTensor<T, Chip, Cl, Sl, m![{ Positions }, D]>;
type Stat = DmTensor<f32, Chip, MCl, MSl, One>;
type StatV = VrfTensor<f32, Chip, MCl, MSl, One>;
type Values = DmTensor<f32, Chip, MCl, MSl, m![D]>;
type ValuesV = VrfTensor<f32, Chip, MCl, MSl, m![D]>;

/// The 512 block byte offsets of one union window.
pub type BlockOffsets = HbmTensor<i32, Chip, m![UnionPages, E2]>;
/// One window's BF16 row-by-position additive mask.
pub type WindowBias = super::qwen4_chunk_attn::ChunkBias;

/// Gathers 512 four-token blocks from the native FP8 pools into dense BF16 cache windows.
#[device(chip = 1)]
pub fn gather_blocks(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    offsets: &BlockOffsets,
    keys: &mut Cache,
    values: &mut Cache,
) {
    let gathered: Gathered<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
    // SAFETY: 512 blocks of four rows are the dense cache's 2,048 rows in offset order.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![UnionPages, E2, B4, Kv, D]> =
        unsafe { keys.view_mut().reshape() };
    Convert::<bf16>::default()
        .forward(device, gathered)
        .view()
        .to_hbm_view(&mut device.tdma, out);
    let gathered: Gathered<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
    // SAFETY: the value window has the key window's layout.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![UnionPages, E2, B4, Kv, D]> =
        unsafe { values.view_mut().reshape() };
    Convert::<bf16>::default()
        .forward(device, gathered)
        .view()
        .to_hbm_view(&mut device.tdma, out);
}

type StatRows = DmTensor<f32, Chip, MCl, MSl, m![StatLanes]>;

fn stat_view(device: &mut Device, stats: &WindowStats, h: usize, half: usize) -> Stat {
    let stat: StatRows = stats
        .view()
        .tile::<m![Kv], 1, m![Kv = 1 # 2, Half2, Lines, StatLanes]>(h)
        .tile::<m![Half2], 1, m![Half2 = 1 # 2, Lines # 1024, StatLanes]>(half)
        .to_dm(&mut device.tdma);
    // SAFETY: a statistic is lane 0 of its eight.
    unsafe { stat.reshape() }
}

fn store_stat(device: &mut Device, stat: Stat, stats: &mut WindowStats, h: usize, half: usize) {
    // SAFETY: the padding lanes are allocated.
    let stat: StatRows = unsafe { stat.reshape() };
    stat.view().to_hbm_view(
        &mut device.tdma,
        stats
            .view_mut()
            .tile::<m![Kv], 1, m![Kv = 1 #{!} 2, Half2, Lines, StatLanes]>(h)
            .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines #{!} 1024, StatLanes]>(half),
    );
}

fn values_view(device: &mut Device, values: &WindowAccum, h: usize, half: usize) -> Values {
    values
        .view()
        .tile::<m![Kv], 1, m![Kv = 1 # 2, Half2, Lines, D]>(h)
        .tile::<m![Half2], 1, m![Half2 = 1 # 2, Lines # 1024, D]>(half)
        .to_dm(&mut device.tdma)
}

fn stat_vrf(device: &mut Device, x: &Stat) -> StatV {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

fn values_vrf(device: &mut Device, x: &Values) -> ValuesV {
    device
        .sub
        .begin(x.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .to_vrf()
}

fn present(device: &mut Device, mass: &Stat) -> Stat {
    const EMPTY: TagGuard =
        TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    device
        .main
        .begin(mass.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(EMPTY, 0.0f32).imm(TagGuard::all(), 1.0f32),
        )
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn scale(device: &mut Device, peak: &Stat, mass: &Stat, top: &StatV) -> Stat {
    let present = present(device, mass);
    let present = stat_vrf(device, &present);
    device
        .main
        .begin(peak.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, top)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &present)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn weighted_stat(device: &mut Device, mass: &Stat, share: &StatV) -> Stat {
    device
        .main
        .begin(mass.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), share)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn weighted_values(device: &mut Device, values: &Values, share: &StatV) -> Values {
    device
        .main
        .begin(values.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), share)
        .vector_widen_concat::<m![D / 8], m![D % 8]>()
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn merge_window_half(
    device: &mut Device,
    old: (&WindowAccum, &WindowStats, &WindowStats),
    new: (&WindowAccum, &WindowStats, &WindowStats),
    out: (&mut WindowAccum, &mut WindowStats, &mut WindowStats),
    h: usize,
    half: usize,
) {
    let old_peak = stat_view(device, old.1, h, half);
    let new_peak = stat_view(device, new.1, h, half);
    let new_peak_v = stat_vrf(device, &new_peak);
    let top: Stat = device
        .main
        .begin(old_peak.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &new_peak_v)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let top_v = stat_vrf(device, &top);
    let old_mass = stat_view(device, old.2, h, half);
    let new_mass = stat_view(device, new.2, h, half);
    let old_scale = scale(device, &old_peak, &old_mass, &top_v);
    let new_scale = scale(device, &new_peak, &new_mass, &top_v);
    let old_scale_v = stat_vrf(device, &old_scale);
    let new_scale_v = stat_vrf(device, &new_scale);
    let old_weighted = weighted_stat(device, &old_mass, &old_scale_v);
    let new_weighted = weighted_stat(device, &new_mass, &new_scale_v);
    let new_weighted_v = stat_vrf(device, &new_weighted);
    let mass: Stat = device
        .main
        .begin(old_weighted.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &new_weighted_v)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let old_values = values_view(device, old.0, h, half);
    let new_values = values_view(device, new.0, h, half);
    let old_weighted = weighted_values(device, &old_values, &old_scale_v);
    let new_weighted = weighted_values(device, &new_values, &new_scale_v);
    let new_weighted_v = values_vrf(device, &new_weighted);
    let accum: Values = device
        .main
        .begin(old_weighted.view())
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &new_weighted_v)
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit();
    store_stat(device, top, out.1, h, half);
    store_stat(device, mass, out.2, h, half);
    accum.view().to_hbm_view(
        &mut device.tdma,
        out.0
            .view_mut()
            .tile::<m![Kv], 1, m![Kv = 1 #{!} 2, Half2, Lines, D]>(h)
            .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines #{!} 1024, D]>(half),
    );
}

/// Merges one unnormalized union window into a running state, at the running maximum's scale.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn merge_windows(
    device: &mut Device,
    old_accum: &WindowAccum,
    old_peak: &WindowStats,
    old_mass: &WindowStats,
    new_accum: &WindowAccum,
    new_peak: &WindowStats,
    new_mass: &WindowStats,
    out_accum: &mut WindowAccum,
    out_peak: &mut WindowStats,
    out_mass: &mut WindowStats,
) {
    for h in 0..2 {
        for half in 0..2 {
            merge_window_half(
                device,
                (old_accum, old_peak, old_mass),
                (new_accum, new_peak, new_mass),
                (out_accum, out_peak, out_mass),
                h,
                half,
            );
        }
    }
}

/// Normalizes a merged union state and stores the row-major BF16 layout the gate reads.
#[device(chip = 1)]
pub fn normalize_windows(
    device: &mut Device,
    accum: &WindowAccum,
    mass: &WindowStats,
    out: &mut ChunkAttended,
) {
    for h in 0..2 {
        let mut o: HbmTensor<bf16, Chip, m![1024, D]> = HbmTensor::new();
        for half in 0..2 {
            let mass = stat_view(device, mass, h, half);
            let positive: Stat = device
                .main
                .begin(mass.view())
                .fetch::<m![1], One>()
                .collect::<m![1], One>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Max, 1e-30f32)
                .vector_final()
                .commit_trim::<One>()
                .commit();
            let inverse: StatV = device
                .main
                .begin(positive.view())
                .fetch::<m![1], One>()
                .collect::<m![1], One>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                .vector_widen_pad::<One>()
                .vector_final()
                .to_vrf(&mut device.sub);
            let values = values_view(device, accum, h, half);
            let normalized: DmTensor<bf16, Chip, MCl, MSl, m![D]> = device
                .main
                .begin(values.view())
                .fetch::<m![D / 8], m![D % 8]>()
                .collect::<m![D / 8], m![D % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![D / 4], m![D % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
                .vector_widen_concat::<m![D / 8], m![D % 8]>()
                .vector_final()
                .cast::<bf16, m![D % 8 # 16]>()
                .commit_trim::<m![D % 8]>()
                .commit();
            let normalized: HbmTensor<bf16, Chip, m![Lines, D]> =
                normalized.to_hbm(&mut device.tdma);
            // SAFETY: the two 512-line halves are 1,024 rows in order.
            let oh: HbmTensorViewMut<'_, bf16, Chip, m![Half2, Lines, D]> =
                unsafe { o.view_mut().reshape() };
            normalized.view().to_hbm_view(
                &mut device.tdma,
                oh.tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, Lines, D]>(half),
            );
        }
        // SAFETY: 1,024 rows are [8, 128] in group-major order.
        let o: HbmTensorView<'_, bf16, Chip, m![G, Chunk, D]> = unsafe { o.view().reshape() };
        o.to_hbm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![Kv], 1, m![Chunk, Kv = 1 #{!} 2, G, D]>(h),
        );
    }
}

/// Worker threads for the host half of a union chunk-layer (selection and masks), kept alive so a
/// chunk-layer does not spawn its own.
/// Half the processors (innergate, 2026-12-26; a quarter before): 131k tokens 65.5 -> 64.2 s, 260k 152.6 -> 149.9.
pub(super) fn host_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(
                (std::env::var("QWEN4_UNION_THREADS").ok().and_then(|v| v.parse().ok()))
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| (n.get() / 2).clamp(4, 32))),
            )
            .thread_name(|i| format!("qwen4-union-{i}"))
            .build()
            .expect("union host pool")
    })
}

/// One window's upload image in hugepage memory: the bias rows, then the block offsets. The masks
/// are written straight into it and pdma reads it in place, with no Vec and no staging copy.
/// Buffers are recycled across chunk-layers; a recycled one holds stale bytes, so every builder
/// writes the whole image.
struct WindowImage(Option<HugeBuf>);

static FREE_IMAGES: std::sync::Mutex<Vec<HugeBuf>> = std::sync::Mutex::new(Vec::new());

impl WindowImage {
    fn take() -> Self {
        let free = FREE_IMAGES.lock().unwrap().pop();
        Self(Some(free.unwrap_or_else(|| {
            HugeBuf::new(WindowBias::size() + BlockOffsets::size())
        })))
    }

    fn bias(&self) -> &[u8] {
        &self.0.as_ref().unwrap()[..WindowBias::size()]
    }

    fn offsets(&self) -> &[u8] {
        &self.0.as_ref().unwrap()[WindowBias::size()..]
    }

    fn parts_mut(&mut self) -> (&mut [u8], &mut [u8]) {
        self.0.as_mut().unwrap().split_at_mut(WindowBias::size())
    }

    fn fill(&mut self, bias: &[bf16], offsets: &[i32]) {
        let (bias_bytes, offset_bytes) = self.parts_mut();
        assert_eq!(bias.len() * 2, bias_bytes.len(), "window bias image");
        assert_eq!(offsets.len() * 4, offset_bytes.len(), "window offsets image");
        for (word, value) in bias_bytes.chunks_exact_mut(2).zip(bias) {
            word.copy_from_slice(&value.to_bits().to_le_bytes());
        }
        for (word, value) in offset_bytes.chunks_exact_mut(4).zip(offsets) {
            word.copy_from_slice(&value.to_le_bytes());
        }
    }
}

impl Drop for WindowImage {
    fn drop(&mut self) {
        if let Some(buffer) = self.0.take() {
            FREE_IMAGES.lock().unwrap().push(buffer);
        }
    }
}

/// Host offsets and masks for one 512-block window.
pub struct WindowPlan {
    image: Option<WindowImage>,
}

/// The sorted union and all of its windows for one sparse chunk-layer.
pub struct UnionPlan {
    pub union: usize,
    pub bytes: usize,
    windows: Vec<WindowPlan>,
}

/// The sorted, distinct blocks the chunk's rows can see, plus the chunk's own 32 blocks.
fn union_blocks(start: usize, picked: &[[usize; super::qwen4_kvpool::PICKED]]) -> Vec<usize> {
    let first = start / QSA_BLOCK;
    let mut words = vec![0u64; (first + 32).div_ceil(64)];
    let mut mark = |block: usize| words[block / 64] |= 1 << (block % 64);
    (first..first + 32).for_each(&mut mark);
    let mut dense = 0;
    for (row, picked) in picked.iter().enumerate().take(ROWS) {
        let complete = (start + row + 1) / QSA_BLOCK;
        if complete <= super::qwen4_kvpool::PICKED {
            dense = dense.max(complete);
        } else {
            picked.iter().copied().for_each(&mut mark);
        }
    }
    (0..dense).for_each(&mut mark);
    let mut union = Vec::with_capacity(words.iter().map(|w| w.count_ones() as usize).sum());
    for (at, mut word) in words.into_iter().enumerate() {
        while word != 0 {
            union.push(at * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
    union
}

const ROWS: usize = 128;
/// Bytes of one row's bias in a window: 2,048 BF16 tokens.
const BIAS_ROW: usize = 2048 * 2;
/// Bytes of one block's bias: its four tokens.
const BIAS_BLOCK: usize = QSA_BLOCK * 2;

/// Writes one row's bias over a window's sorted `blocks`: 0 for visible tokens, -1e30 elsewhere.
fn bias_row(out: &mut [u8], position: usize, picked: &[usize], blocks: &[usize]) {
    let hidden = bf16::from_f32(-1e30).to_bits().to_le_bytes();
    for word in out.chunks_exact_mut(2) {
        word.copy_from_slice(&hidden);
    }
    let (Some(&low), Some(&high)) = (blocks.first(), blocks.last()) else {
        return;
    };
    let complete = (position + 1) / QSA_BLOCK;
    if complete > super::qwen4_kvpool::PICKED {
        // Both lists ascend, and the union holds every picked block.
        let from = picked.partition_point(|&block| block < low);
        let mut at = 0;
        for &block in picked[from..].iter().take_while(|&&block| block <= high) {
            while blocks[at] < block {
                at += 1;
            }
            out[at * BIAS_BLOCK..][..BIAS_BLOCK].fill(0);
        }
    } else {
        let dense = blocks.partition_point(|&block| block < complete);
        out[..dense * BIAS_BLOCK].fill(0);
    }
    // The row's own unfinished block, up to the row itself.
    let seen = (position + 1) % QSA_BLOCK;
    if seen != 0 {
        if let Ok(at) = blocks.binary_search(&(position / QSA_BLOCK)) {
            out[at * BIAS_BLOCK..][..seen * 2].fill(0);
        }
    }
}

impl UnionPlan {
    /// Builds the sorted picked-block union plus the chunk's own 32 blocks and all per-row masks.
    pub fn new(
        start: usize,
        picked: &[[usize; super::qwen4_kvpool::PICKED]],
        table: &PageTable,
        max_windows: usize,
    ) -> Self {
        use rayon::prelude::*;
        let union = union_blocks(start, picked);
        let count = union.len().div_ceil(UnionBlocks::SIZE);
        if count > max_windows {
            return Self {
                union: union.len(),
                bytes: 0,
                windows: (0..count).map(|_| WindowPlan { image: None }).collect(),
            };
        }
        let mut images: Vec<WindowImage> = (0..count).map(|_| WindowImage::take()).collect();
        host_pool().install(|| {
            images
                .par_iter_mut()
                .zip(union.par_chunks(UnionBlocks::SIZE))
                .for_each(|(image, blocks)| {
                    let (bias, offsets) = image.parts_mut();
                    for (at, word) in offsets.chunks_exact_mut(4).enumerate() {
                        // The hidden tail repeats the window's blocks in turn: hundreds of reads of
                        // one block (the sink) make the gather several times slower.
                        let offset = table.block_offset(blocks[at % blocks.len()]);
                        word.copy_from_slice(&offset.to_le_bytes());
                    }
                    bias.par_chunks_mut(32 * BIAS_ROW).enumerate().for_each(|(group, rows)| {
                        for (local, out) in rows.chunks_exact_mut(BIAS_ROW).enumerate() {
                            let row = group * 32 + local;
                            bias_row(out, start + row, &picked[row], blocks);
                        }
                    });
                });
        });
        // QWEN4_PLAN_CHECK=1: compare every byte with the original builder.
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CHECK.get_or_init(|| std::env::var_os("QWEN4_PLAN_CHECK").is_some_and(|v| v == "1")) {
            let want = reference::plan(start, picked, table);
            assert_eq!(want.len(), count, "union plan check: windows at {start}");
            for (w, (image, (bias, offsets))) in images.iter().zip(&want).enumerate() {
                let mut expected = WindowImage::take();
                expected.fill(bias, offsets);
                assert!(
                    image.bias() == expected.bias() && image.offsets() == expected.offsets(),
                    "union plan check: window {w} differs at {start}"
                );
            }
            static CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n % 100 == 0 {
                eprintln!("qwen4 union plan check: {n} plans identical");
            }
        }
        Self {
            union: union.len(),
            bytes: count * (BlockOffsets::size() + WindowBias::size()),
            windows: images
                .into_iter()
                .map(|image| WindowPlan { image: Some(image) })
                .collect(),
        }
    }

    /// Builds union operands from raw per-row tables for the device binding's differential check.
    pub fn from_tables(
        entries: &[i32],
        biases: &[f32],
        offsets: Vec<i32>,
        union: usize,
    ) -> io::Result<Self> {
        let entries_per_row = super::qwen4_kvpool::ENTRIES;
        if entries.len() != 128 * entries_per_row
            || biases.len() != 128 * entries_per_row * QSA_BLOCK
            || union == 0
            || offsets.len() != union.div_ceil(UnionBlocks::SIZE) * UnionBlocks::SIZE
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "union tables, biases, offsets or union size have the wrong shape",
            ));
        }
        let mut visible = Vec::with_capacity(128);
        for row in 0..128 {
            let mut map = HashMap::with_capacity(entries_per_row);
            for entry in 0..entries_per_row {
                let at = (row * entries_per_row + entry) * QSA_BLOCK;
                let mut bias = [0.0f32; QSA_BLOCK];
                bias.copy_from_slice(&biases[at..at + QSA_BLOCK]);
                map.entry(entries[row * entries_per_row + entry])
                    .and_modify(|old: &mut [f32; QSA_BLOCK]| {
                        for (old, new) in old.iter_mut().zip(bias) {
                            *old = old.max(new);
                        }
                    })
                    .or_insert(bias);
            }
            visible.push(map);
        }
        let windows_len = offsets.len() / UnionBlocks::SIZE;
        let windows: Vec<WindowPlan> = offsets
            .chunks_exact(UnionBlocks::SIZE)
            .enumerate()
            .map(|(w, offsets)| {
                let valid = (union - w * UnionBlocks::SIZE).min(UnionBlocks::SIZE);
                let mut values = vec![bf16::from_f32(-1e30); 128 * 2048];
                for row in 0..128 {
                    for at in 0..valid {
                        if let Some(bias) = visible[row].get(&offsets[at]) {
                            for token in 0..QSA_BLOCK {
                                values[row * 2048 + at * 4 + token] = bf16::from_f32(bias[token]);
                            }
                        }
                    }
                }
                let mut image = WindowImage::take();
                image.fill(&values, offsets);
                WindowPlan { image: Some(image) }
            })
            .collect();
        let bytes = windows_len * (BlockOffsets::size() + WindowBias::size());
        Ok(Self {
            union,
            bytes,
            windows,
        })
    }

    pub fn windows(&self) -> usize {
        self.windows.len()
    }
}

/// The original plan builder, kept for `QWEN4_PLAN_CHECK=1`.
mod reference {
    use super::*;

    pub fn plan(
        start: usize,
        picked: &[[usize; crate::decoder::qwen4_kvpool::PICKED]],
        table: &PageTable,
    ) -> Vec<(Vec<bf16>, Vec<i32>)> {
        const PICKED: usize = crate::decoder::qwen4_kvpool::PICKED;
        let first = start / QSA_BLOCK;
        let mut union: Vec<usize> = (first..first + 32).collect();
        for row in 0..ROWS {
            let complete = (start + row + 1) / QSA_BLOCK;
            if complete > PICKED {
                union.extend(picked[row].iter().copied());
            } else {
                union.extend(0..complete);
            }
        }
        union.sort_unstable();
        union.dedup();
        union
            .chunks(UnionBlocks::SIZE)
            .map(|blocks| {
                let offsets: Vec<i32> = (0..UnionBlocks::SIZE)
                    .map(|at| table.block_offset(blocks[at % blocks.len()]))
                    .collect();
                let mut bias = vec![bf16::from_f32(-1e30); ROWS * 2048];
                for row in 0..ROWS {
                    let position = start + row;
                    let complete = (position + 1) / QSA_BLOCK;
                    let tail = position / QSA_BLOCK;
                    let incomplete = (position + 1) % QSA_BLOCK != 0;
                    let mut picked_i = 0;
                    for (at, &block) in blocks.iter().enumerate() {
                        let selected = if complete > PICKED {
                            let row_picked = &picked[row];
                            while picked_i < row_picked.len() && row_picked[picked_i] < block {
                                picked_i += 1;
                            }
                            picked_i < row_picked.len() && row_picked[picked_i] == block
                        } else {
                            block < complete
                        };
                        let base = row * 2048 + at * 4;
                        if selected {
                            bias[base..base + 4].fill(bf16::from_f32(0.0));
                        } else if incomplete && block == tail {
                            bias[base..base + position % QSA_BLOCK + 1].fill(bf16::from_f32(0.0));
                        }
                    }
                }
                (bias, offsets)
            })
            .collect()
    }
}

/// Reused device operands and two running merge states.
pub struct UnionScratch {
    offsets: Vec<BlockOffsets>,
    bias: Vec<WindowBias>,
    partial_accum: WindowAccum,
    partial_peak: WindowStats,
    partial_mass: WindowStats,
    accum: [WindowAccum; 2],
    peak: [WindowStats; 2],
    mass: [WindowStats; 2],
}

fn alloc<D: MaterializableScalar, A: M>(device: &mut Device) -> io::Result<HbmTensor<D, Chip, A>> {
    HbmTensor::alloc(device).map_err(io::Error::other)
}

/// The default of QWEN4_UNION_WINDOWS_MAX.
pub(crate) const WINDOWS_MAX: usize = 64;

impl UnionScratch {
    pub fn new(device: &mut Device) -> io::Result<Self> {
        // One offsets/bias slot per possible window so attend_overlapped can queue
        // every window before awaiting any. QWEN4_UNION_WINDOWS_MAX (default 64)
        // bounds a plan's windows; the floor also covers the differential-check
        // path, which allows 24 windows regardless of that variable. Allocated
        // once with the scratch, not per call.
        let slots = std::env::var("QWEN4_UNION_WINDOWS_MAX")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(WINDOWS_MAX)
            .max(24);
        let mut offsets = Vec::with_capacity(slots);
        let mut bias = Vec::with_capacity(slots);
        for _ in 0..slots {
            offsets.push(alloc(device)?);
            bias.push(alloc(device)?);
        }
        Ok(Self {
            offsets,
            bias,
            partial_accum: alloc(device)?,
            partial_peak: alloc(device)?,
            partial_mass: alloc(device)?,
            accum: [alloc(device)?, alloc(device)?],
            peak: [alloc(device)?, alloc(device)?],
            mass: [alloc(device)?, alloc(device)?],
        })
    }
}

/// Wall time of one union chunk-layer's device stages, in milliseconds.
#[derive(Default)]
pub struct UnionTiming {
    pub upload: f64,
    pub gather: f64,
    pub attention: f64,
    pub merge: f64,
}

fn two<T>(values: &mut [T; 2], old: usize, _new: usize) -> (&T, &mut T) {
    if old == 0 {
        let (a, b) = values.split_at_mut(1);
        (&a[0], &mut b[0])
    } else {
        let (a, b) = values.split_at_mut(1);
        (&b[0], &mut a[0])
    }
}

fn elapsed(at: Instant) -> f64 {
    at.elapsed().as_secs_f64() * 1e3
}

async fn await_pending(
    pending: super::qwen4_arena::Pending,
    start: Instant,
    acc: &mut f64,
) -> io::Result<()> {
    pending.await?;
    *acc += elapsed(start);
    Ok(())
}

async fn upload_window(
    device: &mut Device,
    window: &mut WindowPlan,
    offsets: &mut BlockOffsets,
    bias: &mut WindowBias,
) -> io::Result<f64> {
    let start = Instant::now();
    // Read in place from hugepage memory; the image goes back to the free list once both are done.
    let image = window.image.take().expect("window uploaded once");
    // The pair tuple must be uniform, so the two slots transfer in separate calls.
    device
        .pdma
        .to_hbm(vec![(image.offsets(), offsets)])
        .await
        .map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm(vec![(image.bias(), bias)])
        .await
        .map_err(io::Error::other)?;
    Ok(elapsed(start))
}

/// Window 0's operands uploaded ahead of the chunk's prologue/commit kernels, consumed in place
/// of `attend_overlapped`'s own window-0 upload.
pub struct PrefetchedWindow0 {
    upload_ms: f64,
}

/// Uploads window 0's offsets and bias into the scratch's window-0 slot. The upload depends only
/// on the already-built plan, so the caller can run it while the chunk's prologue and commit
/// kernels execute instead of after them. The caller must hold the union scratch for the whole
/// prefetch-to-attend span, and every earlier union kernel must be awaited before the prefetch
/// (each chunk-layer's attend_overlapped awaits all window work and the normalize launch before
/// returning, and normalize never touches the offsets/bias slots), so the slot is free.
pub async fn prefetch_window0(
    device: &mut Device,
    plan: &mut UnionPlan,
    scratch: &mut UnionScratch,
) -> io::Result<PrefetchedWindow0> {
    assert!(
        !plan.windows.is_empty(),
        "union attention requires at least one window"
    );
    let upload_ms = upload_window(
        device,
        &mut plan.windows[0],
        &mut scratch.offsets[0],
        &mut scratch.bias[0],
    )
    .await?;
    Ok(PrefetchedWindow0 { upload_ms })
}

fn submit_gather(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    offsets: &BlockOffsets,
    keys: &mut Cache,
    values: &mut Cache,
) -> super::qwen4_arena::Pending {
    super::qwen4_arena::pending(
        launch(
            gather_blocks,
            (device, key_pool, value_pool, offsets, keys, values),
        )
        .submit(),
    )
}

fn submit_attention(
    device: &mut Device,
    keys: &mut Cache,
    values: &mut Cache,
    queries: &Queries,
    bias: &WindowBias,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    accum: &mut WindowAccum,
    peak: &mut WindowStats,
    mass: &mut WindowStats,
) -> super::qwen4_arena::Pending {
    // V2 on by default (2026-12-20: short gate 80/80 equal to F3b, long set 42/42 GPU top-1;
    // 32k 57.7 -> 47.8 s, 131k 347 -> 262 s). QWEN4_ATTN_WINDOW_V2=0 selects V1.
    if std::env::var_os("QWEN4_ATTN_WINDOW_V2").as_deref() == Some(std::ffi::OsStr::new("0")) {
        super::qwen4_arena::pending(
            launch(
                super::qwen4_chunk_attn::attn_window,
                (
                    device, keys, values, queries, bias, identity, zeros, zeros_d, accum, peak, mass,
                ),
            )
            .submit(),
        )
    } else {
        super::qwen4_arena::pending(
            launch(
                super::qwen4_chunk_attn::attn_window_v2,
                (
                    device, keys, values, queries, bias, identity, zeros, zeros_d, accum, peak, mass,
                ),
            )
            .submit(),
        )
    }
}

/// Whether a window after the first merges into the running state in its own launch (default; the arithmetic is
/// `merge_windows`'). `QWEN4_ATTN_MERGE_IN_WINDOW=0`, or the V1 window, runs the two kernels.
fn merge_in_window() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ["QWEN4_ATTN_MERGE_IN_WINDOW", "QWEN4_ATTN_WINDOW_V2"]
            .iter()
            .all(|name| std::env::var(name).map_or(true, |v| v != "0"))
    })
}

fn submit_merge(
    device: &mut Device,
    old_accum: &WindowAccum,
    old_peak: &WindowStats,
    old_mass: &WindowStats,
    new_accum: &WindowAccum,
    new_peak: &WindowStats,
    new_mass: &WindowStats,
    out_accum: &mut WindowAccum,
    out_peak: &mut WindowStats,
    out_mass: &mut WindowStats,
) -> super::qwen4_arena::Pending {
    super::qwen4_arena::pending(
        launch(
            merge_windows,
            (
                device,
                old_accum,
                old_peak,
                old_mass,
                new_accum,
                new_peak,
                new_mass,
                out_accum,
                out_peak,
                out_mass,
            ),
        )
        .submit(),
    )
}

pub type DeviceFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send + 'a>>;

pub trait DeviceOverlap: Send {
    fn call<'a>(&'a mut self, device: &'a mut Device) -> DeviceFuture<'a>;
}

/// Runs every window and returns its merged BF16 output in the row path's layout.
#[allow(clippy::too_many_arguments)]
pub async fn attend(
    device: &mut Device,
    plan: &mut UnionPlan,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    queries: &Queries,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    keys: &mut Cache,
    values: &mut Cache,
    scratch: &mut UnionScratch,
    out: &mut ChunkAttended,
) -> io::Result<UnionTiming> {
    attend_overlapped(
        device, plan, key_pool, value_pool, queries, identity, zeros, zeros_d, keys, values,
        scratch, out, None, None, None,
    )
    .await
}

/// Queues what reads the attention's output, behind it.
pub type QueueAfter<'a> =
    dyn FnMut(&mut Device, &mut Vec<super::qwen4_arena::Pending>) -> io::Result<()> + Send + 'a;

/// The overlap callback runs after every window's device work is queued, before any waits.
/// With `tail`, the normalize launch and the launches its closure adds are queued before the callback too
/// and left in its list, not awaited: only the windows are done on return.
#[allow(clippy::too_many_arguments)]
pub async fn attend_overlapped(
    device: &mut Device,
    plan: &mut UnionPlan,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    queries: &Queries,
    identity: &Identity,
    zeros: &Zeros,
    zeros_d: &ZerosD,
    keys: &mut Cache,
    values: &mut Cache,
    scratch: &mut UnionScratch,
    out: &mut ChunkAttended,
    mut overlap: Option<&mut dyn DeviceOverlap>,
    mut prefetched: Option<PrefetchedWindow0>,
    tail: Option<(&mut Vec<super::qwen4_arena::Pending>, &mut QueueAfter<'_>)>,
) -> io::Result<UnionTiming> {
    let mut queued = false;
    let mut timing = UnionTiming::default();
    let windows = &mut plan.windows;
    assert!(!windows.is_empty(), "union attention requires at least one window");

    // When set to "1", time each stage serially instead of overlapping uploads with device work.
    let await_each = std::env::var("QWEN4_UNION_AWAIT_EACH")
        .map(|v| v == "1")
        .unwrap_or(false);

    if await_each {
        // Window 0 may already be uploaded by the caller's prefetch, ahead of this chunk's
        // prologue/commit kernels.
        let w0_prefetched = prefetched.take();
        if let Some(p) = &w0_prefetched {
            timing.upload += p.upload_ms;
        }
        for w in 0..windows.len() {
            let slot = w % 2;

            if w > 0 || w0_prefetched.is_none() {
                timing.upload += upload_window(
                    device,
                    &mut windows[w],
                    &mut scratch.offsets[slot],
                    &mut scratch.bias[slot],
                )
                .await?;
            }

            let (attn_accum, attn_peak, attn_mass) = if w == 0 {
                (&mut scratch.accum[0], &mut scratch.peak[0], &mut scratch.mass[0])
            } else {
                (
                    &mut scratch.partial_accum,
                    &mut scratch.partial_peak,
                    &mut scratch.partial_mass,
                )
            };

            let start = Instant::now();
            let pending = submit_gather(
                device,
                key_pool,
                value_pool,
                &scratch.offsets[slot],
                keys,
                values,
            );
            await_pending(pending, start, &mut timing.gather).await?;

            let start = Instant::now();
            let pending = submit_attention(
                device,
                keys,
                values,
                queries,
                &scratch.bias[slot],
                identity,
                zeros,
                zeros_d,
                attn_accum,
                attn_peak,
                attn_mass,
            );
            await_pending(pending, start, &mut timing.attention).await?;

            if w > 0 {
                let old = (w - 1) % 2;
                let new = slot;
                let (old_accum, out_accum) = two(&mut scratch.accum, old, new);
                let (old_peak, out_peak) = two(&mut scratch.peak, old, new);
                let (old_mass, out_mass) = two(&mut scratch.mass, old, new);
                let start = Instant::now();
                let pending = submit_merge(
                    device,
                    old_accum,
                    old_peak,
                    old_mass,
                    &scratch.partial_accum,
                    &scratch.partial_peak,
                    &scratch.partial_mass,
                    out_accum,
                    out_peak,
                    out_mass,
                );
                await_pending(pending, start, &mut timing.merge).await?;
            }
        }
    } else {
        // Upload window 0 into its own slot before any device work starts, unless the caller
        // already prefetched it ahead of this chunk's prologue/commit kernels.
        if let Some(p) = prefetched {
            timing.upload += p.upload_ms;
        } else {
            timing.upload += upload_window(
                device,
                &mut windows[0],
                &mut scratch.offsets[0],
                &mut scratch.bias[0],
            )
            .await?;
        }

        // Every window has its own offsets/bias slot, so all windows are submitted
        // before any is awaited; the device queue executes launches in submission
        // order, which the merge chain and the partial_* reuse already rely on.
        // Timing note: gather/attention/merge are submit-to-complete latencies,
        // but their waits now happen after the overlap callback and the remaining
        // uploads, so their values include the callback's runtime. Uploads stay
        // the wall time of the host-to-device copies, overlapped with the device
        // work queued so far.
        let mut pending: Vec<super::qwen4_arena::Pending> =
            Vec::with_capacity(windows.len() * 3);
        let mut gather_starts = Vec::with_capacity(windows.len());
        let mut attention_starts = Vec::with_capacity(windows.len());
        let mut merge_starts = Vec::with_capacity(windows.len());
        for w in 0..windows.len() {
            // Submit gather for window w into the dense cache.
            let gather_start = Instant::now();
            pending.push(submit_gather(
                device,
                key_pool,
                value_pool,
                &scratch.offsets[w],
                keys,
                values,
            ));
            gather_starts.push(gather_start);

            // Submit window w; after the first, merged into the running state in the same launch.
            if w > 0 && merge_in_window() {
                let attention_start = Instant::now();
                let (old_accum, out_accum) = two(&mut scratch.accum, (w - 1) % 2, w % 2);
                let (old_peak, out_peak) = two(&mut scratch.peak, (w - 1) % 2, w % 2);
                let (old_mass, out_mass) = two(&mut scratch.mass, (w - 1) % 2, w % 2);
                pending.push(super::qwen4_arena::pending(
                    launch(
                        super::qwen4_chunk_attn::attn_window_merge,
                        (
                            &mut *device,
                            &*keys,
                            &*values,
                            queries,
                            &scratch.bias[w],
                            old_accum,
                            old_peak,
                            old_mass,
                            out_accum,
                            out_peak,
                            out_mass,
                        ),
                    )
                    .submit(),
                ));
                attention_starts.push(attention_start);
            } else {
                // Submit attention for window w.
                let attention_start = Instant::now();
                let (attn_accum, attn_peak, attn_mass) = if w == 0 {
                    (&mut scratch.accum[0], &mut scratch.peak[0], &mut scratch.mass[0])
                } else {
                    (
                        &mut scratch.partial_accum,
                        &mut scratch.partial_peak,
                        &mut scratch.partial_mass,
                    )
                };
                pending.push(submit_attention(
                    device,
                    keys,
                    values,
                    queries,
                    &scratch.bias[w],
                    identity,
                    zeros,
                    zeros_d,
                    attn_accum,
                    attn_peak,
                    attn_mass,
                ));
                attention_starts.push(attention_start);

                // Submit the running-state merge for window w if there is a previous window.
                if w > 0 {
                    let merge_start = Instant::now();
                    let old = (w - 1) % 2;
                    let new = w % 2;
                    let (old_accum, out_accum) = two(&mut scratch.accum, old, new);
                    let (old_peak, out_peak) = two(&mut scratch.peak, old, new);
                    let (old_mass, out_mass) = two(&mut scratch.mass, old, new);
                    pending.push(submit_merge(
                        device,
                        old_accum,
                        old_peak,
                        old_mass,
                        &scratch.partial_accum,
                        &scratch.partial_peak,
                        &scratch.partial_mass,
                        out_accum,
                        out_peak,
                        out_mass,
                    ));
                    merge_starts.push(merge_start);
                }
            }

            // Upload window w+1 into its own slot; the awaited host copy overlaps
            // the device work queued above.
            if w + 1 < windows.len() {
                timing.upload += upload_window(
                    device,
                    &mut windows[w + 1],
                    &mut scratch.offsets[w + 1],
                    &mut scratch.bias[w + 1],
                )
                .await?;
            }
        }

        if let Some((tail, after)) = tail {
            let state = (windows.len() - 1) % 2;
            tail.push(super::qwen4_arena::pending(
                launch(
                    normalize_windows,
                    (&mut *device, &scratch.accum[state], &scratch.mass[state], &mut *out),
                )
                .submit(),
            ));
            after(device, tail)?;
            queued = true;
        }

        // Every window is queued: run the overlap callback once, then await the
        // device work in submission order.
        if let Some(callback) = overlap.as_deref_mut() {
            callback.call(device).await?;
        }

        let mut pending = pending.into_iter();
        for w in 0..windows.len() {
            pending.next().unwrap().await.map_err(io::Error::other)?;
            timing.gather += elapsed(gather_starts[w]);
            pending.next().unwrap().await.map_err(io::Error::other)?;
            timing.attention += elapsed(attention_starts[w]);
            if w > 0 && !merge_in_window() {
                pending.next().unwrap().await.map_err(io::Error::other)?;
                timing.merge += elapsed(merge_starts[w - 1]);
            }
        }
    }
    if queued {
        return Ok(timing);
    }
    let stage = Instant::now();
    let state = (windows.len() - 1) % 2;
    launch(
        normalize_windows,
        (
            &mut *device,
            &scratch.accum[state],
            &scratch.mass[state],
            out,
        ),
    )
    .await
    .map_err(io::Error::other)?;
    timing.merge += elapsed(stage);
    Ok(timing)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::qwen4_kvpool::{PICKED, QSA_BLOCK};
    use super::union_blocks;

    fn union_blocks_btree(start: usize, picked: &[[usize; PICKED]]) -> Vec<usize> {
        let first = start / QSA_BLOCK;
        let mut union: BTreeSet<usize> = (first..first + 32).collect();
        for row in 0..128 {
            let complete = (start + row + 1) / QSA_BLOCK;
            if complete > PICKED {
                union.extend(picked[row].iter().copied());
            } else {
                union.extend(0..complete);
            }
        }
        union.into_iter().collect()
    }

    #[test]
    fn union_matches_btree() {
        let start = 20_000 * 4;
        let mut picked = [[0usize; PICKED]; 128];
        for row in 0..128 {
            for i in 0..PICKED {
                picked[row][i] = (row * 71 + i * 39) % 20_000;
            }
            picked[row].sort_unstable();
        }
        assert_eq!(union_blocks(start, &picked), union_blocks_btree(start, &picked));
    }
}
