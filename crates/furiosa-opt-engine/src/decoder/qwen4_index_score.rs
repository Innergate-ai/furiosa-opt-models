//! Qwen4 QSA indexer scores over one tile of a layer's paged BF16 block keys.
//!
//! A tile gathers 256 pages once, 1,024 block keys in logical order. The 128-row kernel casts its
//! BF16-valued FP32 queries exactly, contracts all 512 query heads with the gathered matrix and
//! reduces the four positive FP32 products of each query. The one-row kernel uses the vector
//! engine directly: padding its four rows to a matrix-engine block would repeat every key product
//! 32 times. Both divide the head sum by `sqrt(128)` as an FP32 division. Entries past a slot's
//! complete blocks are left for the host to mask.
//!
//! The 1,024-block tile is retained: it fills the row projection's output width and amortizes the
//! gather, query conversion and launch over 256 pages. Smaller tiles repeat those costs; a larger
//! one needs more scratch without reducing the 256-gather tile's already small offset overhead.

use furiosa_opt_models::Op;
use furiosa_opt_models::ops::linear::{Affine, Unrounded};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![
    R1 = 1,
    R128 = 128,
    Heads = 4,
    Dim = 128,
    TilePages = 256,
    PageBlocks = 4,
    Blocks = 1024,
    QueryRows = 512
];

type Chip = m![1];
type Cl = m![1 # 2];
type GatherSlices = Padding<m![TilePages], Broadcast<256>>;
type PagePayload = m![PageBlocks, Dim];
type Gathered = DmTensor<bf16, Chip, Cl, GatherSlices, PagePayload>;
type One = m![1 # 8];
type Dots = DmTensor<f32, Chip, Cl, GatherSlices, m![PageBlocks, 1 # 8]>;
type Keys = HbmTensor<bf16, Chip, m![Blocks, Dim]>;
type Zeros = HbmTensor<f32, Chip, m![Blocks]>;

/// Normed and rotated BF16-valued queries in FP32, `[R, 4, 128]`.
pub type Queries<R> = HbmTensor<f32, Chip, m![R, Heads, Dim]>;
/// A tile's 256 page byte offsets in its layer's block-key pool.
pub type PageOffsets = HbmTensor<i32, Chip, m![TilePages]>;
/// FP32 indexer scores, `[R, 1024]`.
pub type Scores<R> = HbmTensor<f32, Chip, m![R, Blocks]>;
/// Decode scores in the gather's page and block axes (one flat row of 1,024 values).
pub type Scores1 = HbmTensor<f32, Chip, m![TilePages, PageBlocks, 1 # 8]>;

const BLOCK_SCALE: f32 = 11.3137085;

fn gather(device: &mut Device, pool: &HbmBuffer, offsets: &PageOffsets) -> Keys {
    let gathered: Gathered = HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma);
    let gathered: HbmTensor<bf16, Chip, m![TilePages, PageBlocks, Dim]> =
        gathered.to_hbm(&mut device.tdma);
    // SAFETY: 256 pages of four contiguous keys are the matrix's 1,024 rows in the same order.
    unsafe { gathered.reshape::<Chip, m![Blocks, Dim]>() }
}

fn positive(
    device: &mut Device,
    keys: &Gathered,
    query: &VrfTensor<f32, Chip, Cl, GatherSlices, m![Dim]>,
) -> Dots {
    device
        .main
        .begin(keys.view())
        .fetch::<m![PageBlocks, Dim / 8], m![Dim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![PageBlocks, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PageBlocks, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), query)
        .vector_intra_slice_reduce::<Dim, m![PageBlocks], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn add(device: &mut Device, sum: &Dots, term: &Dots) -> Dots {
    let term: VrfTensor<f32, Chip, Cl, GatherSlices, m![PageBlocks, 1 # 8]> = device
        .sub
        .begin(term.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .to_vrf();
    device
        .main
        .begin(sum.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Add, &term)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

fn query1(
    device: &mut Device,
    queries: &DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]>,
    head: usize,
) -> VrfTensor<f32, Chip, Cl, GatherSlices, m![Dim]> {
    device
        .sub
        .begin(queries.view().tile::<m![Heads], 1, m![1 # 4, Dim]>(head))
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf()
}

/// One query row's four ReLU'd dot products per block, summed and scaled.
#[device(chip = 1)]
pub fn index_scores1(
    device: &mut Device,
    queries: &Queries<R1>,
    pool: &HbmBuffer,
    offsets: &PageOffsets,
) -> Scores1 {
    let gathered: Gathered = HbmTensorView::<bf16, Chip, PagePayload>::gather_buffer(pool)
        .by_byte_offsets(offsets)
        .to_dm(&mut device.tdma);
    let queries: DmTensor<f32, Chip, Cl, GatherSlices, m![Heads, Dim]> = queries
        .view()
        .tile::<m![R1], 1, m![R1 = 1 # 1, Heads, Dim]>(0)
        .to_dm(&mut device.tdma);
    let q0 = query1(device, &queries, 0);
    let mut sum = positive(device, &gathered, &q0);
    let q1 = query1(device, &queries, 1);
    let term = positive(device, &gathered, &q1);
    sum = add(device, &sum, &term);
    let q2 = query1(device, &queries, 2);
    let term = positive(device, &gathered, &q2);
    sum = add(device, &sum, &term);
    let q3 = query1(device, &queries, 3);
    let term = positive(device, &gathered, &q3);
    sum = add(device, &sum, &term);
    let scaled: Dots = device
        .main
        .begin(sum.view())
        .fetch::<m![PageBlocks], One>()
        .collect::<m![PageBlocks], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    scaled.to_hbm(&mut device.tdma)
}

type RowDots<R> = DmTensor<f32, Chip, Cl, m![R # 256], m![Heads, Blocks]>;
type RowScores<R> = DmTensor<f32, Chip, Cl, m![R # 256], m![Blocks]>;

fn positive_row<R: AxisName>(device: &mut Device, dots: &RowDots<R>, head: usize) -> RowScores<R> {
    device
        .main
        .begin(
            dots.view()
                .tile::<m![Heads], 1, m![Heads = 1 # 4, Blocks]>(head),
        )
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

fn add_row<R: AxisName>(
    device: &mut Device,
    sum: &RowScores<R>,
    term: &RowScores<R>,
) -> RowScores<R> {
    let term: VrfTensor<f32, Chip, Cl, m![R # 256], m![Blocks]> = device
        .sub
        .begin(term.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .to_vrf();
    device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &term)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit()
}

fn reduce_rows<R: AxisName>(
    device: &mut Device,
    dots: &HbmTensor<f32, Chip, m![R, Heads, Blocks]>,
) -> Scores<R> {
    let dots: RowDots<R> = dots.to_dm(&mut device.tdma);
    let mut sum = positive_row(device, &dots, 0);
    for head in 1..Heads::SIZE {
        let term = positive_row(device, &dots, head);
        sum = add_row(device, &sum, &term);
    }
    let scores: RowScores<R> = device
        .main
        .begin(sum.view())
        .fetch::<m![Blocks / 8], m![Blocks % 8]>()
        .collect::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blocks / 4], m![Blocks % 4]>()
        .vector_fp_div(BLOCK_SCALE)
        .vector_widen_concat::<m![Blocks / 8], m![Blocks % 8]>()
        .vector_final()
        .commit_trim::<m![Blocks % 8]>()
        .commit();
    scores.to_hbm(&mut device.tdma)
}

/// One hundred twenty-eight query rows scoring one gathered tile on the matrix engine.
#[device(chip = 1)]
pub fn index_scores128(
    device: &mut Device,
    queries: &Queries<R128>,
    pool: &HbmBuffer,
    offsets: &PageOffsets,
    zeros: &Zeros,
) -> Scores<R128> {
    let queries: DmTensor<f32, Chip, Cl, m![R128 # 256], m![Heads, Dim]> =
        queries.to_dm(&mut device.tdma);
    let queries: DmTensor<bf16, Chip, Cl, m![R128 # 256], m![Heads, Dim]> = device
        .main
        .begin(queries.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let queries: HbmTensor<bf16, Chip, m![R128, Heads, Dim]> = queries.to_hbm(&mut device.tdma);
    // SAFETY: each row's four heads are consecutive rows of the contraction's input.
    let queries: HbmTensor<bf16, Chip, m![QueryRows, Dim]> =
        unsafe { queries.reshape::<Chip, m![QueryRows, Dim]>() };
    let keys = gather(device, pool, offsets);
    let dots: HbmTensor<f32, Chip, m![QueryRows, Blocks]> =
        Unrounded::<Dim, Blocks, Chip, &Keys, &Zeros>(
            Affine::new(&keys, zeros),
            core::marker::PhantomData,
        )
        .forward(device, &queries);
    // SAFETY: the contraction's 512 rows are 128 query rows of four heads in the same order.
    let dots: HbmTensor<f32, Chip, m![R128, Heads, Blocks]> =
        unsafe { dots.reshape::<Chip, m![R128, Heads, Blocks]>() };
    reduce_rows(device, &dots)
}

/// Host oracle: FP32 `[R, 4, 128]` queries against raw BF16 pool bytes and 256 page byte offsets.
pub fn scores_reference(q: &[f32], block_keys: &[u8], page_offsets: &[i32]) -> Vec<f32> {
    assert_eq!(q.len() % (Heads::SIZE * Dim::SIZE), 0);
    assert_eq!(page_offsets.len(), TilePages::SIZE);
    assert_eq!(block_keys.len() % 2, 0);
    let rows = q.len() / (Heads::SIZE * Dim::SIZE);
    let mut scores = vec![0.0; rows * Blocks::SIZE];
    for row in 0..rows {
        for block in 0..Blocks::SIZE {
            let base = page_offsets[block / PageBlocks::SIZE] as usize
                + block % PageBlocks::SIZE * Dim::SIZE * 2;
            let mut sum = 0.0;
            for head in 0..Heads::SIZE {
                let mut dot = 0.0;
                for d in 0..Dim::SIZE {
                    let at = base + d * 2;
                    let key =
                        bf16::from_bits(u16::from_le_bytes([block_keys[at], block_keys[at + 1]]));
                    dot += q[(row * Heads::SIZE + head) * Dim::SIZE + d] * key.to_f32();
                }
                sum += dot.max(0.0);
            }
            scores[row * Blocks::SIZE + block] = sum / BLOCK_SCALE;
        }
    }
    scores
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

async fn upload<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    if values.len() != A::SIZE {
        return Err(invalid(format!(
            "expected {} values, not {}",
            A::SIZE,
            values.len()
        )));
    }
    HostTensor::<D, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

/// One layer's runtime-sized BF16 block-key pool for checking indexer score tiles.
pub struct IndexScores {
    pool: HbmBuffer,
    zeros: Zeros,
    pages: usize,
}

impl IndexScores {
    /// Allocates a pool of `pages` 1 KiB block-key pages and the contraction's zero bias.
    pub async fn new(device: &mut Device, pages: usize) -> io::Result<Self> {
        if pages == 0 || pages > (i32::MAX as usize + 1) / 1024 {
            return Err(invalid("block-key pool page count out of range"));
        }
        let pool = HbmBuffer::alloc(device, pages * 1024).map_err(io::Error::other)?;
        let zeros = upload(device, vec![0.0; Blocks::SIZE]).await?;
        Ok(Self { pool, zeros, pages })
    }

    /// Replaces the complete raw BF16 `[pages, 4, 128]` block-key pool.
    pub async fn upload(&self, device: &mut Device, block_keys: &[u8]) -> io::Result<()> {
        let expected = self.pages * 1024;
        if block_keys.len() != expected {
            return Err(invalid(format!(
                "the block-key pool must hold exactly {expected} bytes"
            )));
        }
        let mut pool = self.pool.alias(..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![(
                block_keys,
                pool.slice_mut(0, ..).map_err(io::Error::other)?,
            )])
            .await
            .map_err(io::Error::other)
    }

    /// Scores one tile for 1 or 128 query rows and returns FP32 `[R, 1024]` values.
    pub async fn run(
        &self,
        device: &mut Device,
        q: Vec<f32>,
        page_offsets: Vec<i32>,
    ) -> io::Result<Vec<f32>> {
        if q.len() % (Heads::SIZE * Dim::SIZE) != 0 || page_offsets.len() != TilePages::SIZE {
            return Err(invalid("expected [R, 4, 128] queries and 256 page offsets"));
        }
        let rows = q.len() / (Heads::SIZE * Dim::SIZE);
        let offsets: PageOffsets = upload(device, page_offsets).await?;
        match rows {
            R1::SIZE => {
                let q: Queries<R1> = upload(device, q).await?;
                launch(index_scores1, (&mut *device, &q, &self.pool, &offsets))
                    .await
                    .map_err(io::Error::other)?
                    .to_host::<m![TilePages, PageBlocks, 1 # 8]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)
                    .map(HostTensor::into_vec)
            }
            R128::SIZE => {
                let q: Queries<R128> = upload(device, q).await?;
                launch(
                    index_scores128,
                    (&mut *device, &q, &self.pool, &offsets, &self.zeros),
                )
                .await
                .map_err(io::Error::other)?
                .to_host::<m![R128, Blocks]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)
                .map(HostTensor::into_vec)
            }
            _ => Err(invalid("index scores take 1 or 128 query rows")),
        }
    }
}
