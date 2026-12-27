//! The joined attention chunk kernels of [`super::qwen4_attn_joined`] against the eight launches they
//! replace, on random rows (innergate). Two full sets of buffers with equal contents, their outputs
//! prefilled with different bytes, three chunks in a row at positions 0, 128 and 256 with page
//! offsets that differ from chunk to chunk and are not in order: the eight old launches on set A and
//! [`super::qwen4_attn_joined::attn_chunk_joined`] on set B, compared in bits after each chunk. Then
//! each of the three smaller kernels alone against the launches it replaces, and the microseconds of
//! `n` rounds of the launches queued back to back against `n` of the joined kernel.

use super::qwen4_attn::{Cache, CacheChunk};
use super::qwen4_chunk_attn::{ChunkAttended, ChunkBias, Identity, Queries, Zeros, ZerosD};
use super::qwen4_chunk_attn as ca;
use super::qwen4_hc::Gates;
use super::qwen4_indexer as ix;
use super::qwen4_kvcommit::{PageOffsets as CommitPageOffsets, WindowOffsets};
use super::qwen4_kvcommit as kc;
use super::qwen4_prefill::{Rows, StreamRows};
use super::qwen4_prefill as pf;
use super::qwen4_project::{Dense, Half, Hidden};
use super::qwen4_rope as rope;
use super::qwen4_tail as tail;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

type Chip = m![1];

fn other(e: furiosa_opt_std::Error) -> io::Error {
    io::Error::other(e.to_string())
}

/// The xorshift of the other checks, uniform in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }
    fn unit(&mut self) -> f32 {
        2.0 * ((self.next() >> 40) as f32 / (1u64 << 24) as f32) - 1.0
    }
    fn bf16(&mut self, scale: f32) -> bf16 {
        bf16::from_f32(scale * self.unit())
    }
    fn vec_bf16(&mut self, n: usize, scale: f32) -> Vec<bf16> {
        (0..n).map(|_| self.bf16(scale)).collect()
    }
    /// FP32 holding BF16 values, as the angle tables are.
    fn vec_angles(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.bf16(1.0).to_f32()).collect()
    }
    fn vec_f32(&mut self, n: usize, scale: f32, center: f32) -> Vec<f32> {
        (0..n).map(|_| center + scale * self.unit()).collect()
    }
    fn vec_bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() & 0xff) as u8).collect()
    }
}

/// `values` uploaded as an `HbmTensor` of mapping `A`.
async fn put<D: MaterializableScalar, A: M>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    if values.len() != A::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected {} values, not {}", A::SIZE, values.len()),
        ));
    }
    HostTensor::<D, A>::from_vec(values)
        .to_hbm::<Chip, A>(&mut device.pdma)
        .await
        .map_err(other)
}

/// `bytes` uploaded into a fresh `HbmBuffer`.
async fn put_bytes(device: &mut Device, bytes: &[u8]) -> io::Result<HbmBuffer> {
    let buffer = HbmBuffer::alloc(device, bytes.len()).map_err(other)?;
    let mut place = buffer.alias(..).map_err(other)?;
    device
        .pdma
        .to_hbm(vec![(
            bytes,
            place.slice_mut(0, ..).map_err(other)?,
        )])
        .await
        .map_err(other)?;
    Ok(buffer)
}

/// Reads a whole `HbmBuffer` back as bytes.
async fn get_bytes(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<u8>> {
    let bytes = buffer
        .alias(..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .await
        .map_err(other)?;
    Ok(bytes.to_vec())
}

use super::qwen4_kvpool::{PAGE_BYTES, PAGE_KEY_BYTES};

/// Pages in each pool. The three chunks at 0, 128 and 256 commit the logical pages 0..24.
const NPG: usize = 32;
/// The physical page the window's unheld logical pages name; it is zeroed, as `submit_gather_window`'s sink.
const SINK_PAGE: usize = 31;
/// Logical page to physical page: out of order and a permutation of 0..24, so the offsets differ
/// from chunk to chunk and are not in order.
const fn phys(page: usize) -> usize {
    (5 * page + 3) % 24
}

/// One chunk's inputs and outputs: the buffers the eight launches and the joined kernels read and
/// write for a single 128-row chunk. The outputs are prefilled with the set's poison bytes so an
/// unwritten write differs between the two sets.
struct Chunk {
    // Inputs.
    projected: ix::ProjectedRows,
    split_q: ix::SplitQueryRows,
    split_raw: ix::SplitRawRows,
    q: rope::QChunk,
    k: rope::KChunk,
    v: CacheChunk,
    iq_cos: ix::AngleRows,
    iq_sin: ix::AngleRows,
    ik_cos: ix::BlockAngles,
    ik_sin: ix::BlockAngles,
    rq_cos: rope::AngleRows<rope::Qh>,
    rq_sin: rope::AngleRows<rope::Qh>,
    rk_cos: rope::AngleRows<rope::Kh>,
    rk_sin: rope::AngleRows<rope::Kh>,
    gates: Rows<Gates>,
    bias: ChunkBias,
    block_offsets: ix::PageOffsets,
    page_offsets: CommitPageOffsets,
    window_offsets: WindowOffsets,
    // Outputs.
    index_query: ix::QueryChunk,
    query: Queries,
    key: CacheChunk,
    value: CacheChunk,
    win_keys: Cache,
    win_values: Cache,
    attended: ChunkAttended,
    core: Rows<Half>,
}

/// One full set of the buffers the joined kernels and the eight launches read and write. The
/// weights, constants, the three pools and the stream `h` stay for the whole run and are equal on
/// both sides; `chunk` is re-uploaded (and re-poisoned) for each of the three chunks.
struct Set {
    iq_norm: ix::NormRows<ix::Ih>,
    ik_norm: ix::NormRows<ix::Kh>,
    rq_norm: rope::NormRows<rope::Qh>,
    rk_norm: rope::NormRows<rope::Kh>,
    out: Dense<Half, Hidden>,
    identity: Identity,
    zeros: Zeros,
    zeros_d: ZerosD,
    key_pool: HbmBuffer,
    value_pool: HbmBuffer,
    block_key_pool: HbmBuffer,
    h: StreamRows,
    chunk: Chunk,
}

/// The causal bias of a chunk at `start`: 0 for a visible position, -1e30 past the diagonal, as
/// `chunk_bias` builds it.
fn bias_for(start: usize) -> Vec<bf16> {
    use super::qwen4_attn::POSITIONS;
    let mut bias = vec![bf16::from_f32(0.0); 128 * POSITIONS];
    let masked = bf16::from_f32(-1e30);
    for r in 0..128 {
        let from = (start + r + 1).min(POSITIONS);
        bias[r * POSITIONS + from..(r + 1) * POSITIONS].fill(masked);
    }
    bias
}

impl Chunk {
    /// Uploads one chunk's inputs at `start` and fills its outputs with the poison bytes, so an
    /// unwritten write differs between the two sets. `rng` feeds the random rows; the offsets and the
    /// bias follow from `start` and the page permutation.
    async fn load(device: &mut Device, start: usize, rng: &mut Rng, poison: u16) -> io::Result<Self> {
        let pb = bf16::from_bits(poison);
        let pf = f32::from_bits(0x3f80_0000 | u32::from(poison));
        let written = start / 16 + 8;
        let block_offsets: Vec<i32> = (0..8)
            .map(|page| (phys(start / 16 + page) * PAGE_KEY_BYTES) as i32)
            .collect();
        let page_offsets: Vec<i32> = (0..8)
            .map(|page| (phys(start / 16 + page) * PAGE_BYTES) as i32)
            .collect();
        let window_offsets: Vec<i32> = (0..128)
            .map(|page| {
                if page < written {
                    (phys(page) * PAGE_BYTES) as i32
                } else {
                    (SINK_PAGE * PAGE_BYTES) as i32
                }
            })
            .collect();
        Ok(Chunk {
            projected: put(device, rng.vec_bf16(128 * 8 * 128, 1.0)).await?,
            split_q: put(device, vec![pb; 128 * 4 * 128]).await?,
            split_raw: put(device, vec![pb; 128 * 1 * 128]).await?,
            q: put(device, rng.vec_bf16(128 * 16 * 2 * 256, 1.0)).await?,
            k: put(device, rng.vec_bf16(128 * 2 * 256, 1.0)).await?,
            v: put(device, rng.vec_bf16(128 * 2 * 256, 1.0)).await?,
            iq_cos: put(device, rng.vec_angles(128 * 4 * 32)).await?,
            iq_sin: put(device, rng.vec_angles(128 * 4 * 32)).await?,
            ik_cos: put(device, rng.vec_angles(32 * 1 * 32)).await?,
            ik_sin: put(device, rng.vec_angles(32 * 1 * 32)).await?,
            rq_cos: put(device, rng.vec_angles(128 * 16 * 32)).await?,
            rq_sin: put(device, rng.vec_angles(128 * 16 * 32)).await?,
            rk_cos: put(device, rng.vec_angles(128 * 2 * 32)).await?,
            rk_sin: put(device, rng.vec_angles(128 * 2 * 32)).await?,
            gates: put(device, rng.vec_bf16(128 * 256, 1.0)).await?,
            bias: put(device, bias_for(start)).await?,
            block_offsets: put(device, block_offsets).await?,
            page_offsets: put(device, page_offsets).await?,
            window_offsets: put(device, window_offsets).await?,
            index_query: put(device, vec![pf; 128 * 4 * 128]).await?,
            query: put(device, vec![pf; 128 * 2 * 8 * 256]).await?,
            key: put(device, vec![pb; 128 * 2 * 256]).await?,
            value: put(device, vec![pb; 128 * 2 * 256]).await?,
            win_keys: put(device, vec![pb; 256 * 8 * 2 * 256]).await?,
            win_values: put(device, vec![pb; 256 * 8 * 2 * 256]).await?,
            attended: put(device, vec![pb; 128 * 2 * 8 * 256]).await?,
            core: put(device, vec![pb; 128 * 4096]).await?,
        })
    }
}

/// A key or value pool of `NPG` pages of random bytes, the unused high pages (the sink's) zeroed.
async fn put_pool(device: &mut Device, rng: &mut Rng, page_bytes: usize) -> io::Result<HbmBuffer> {
    let mut bytes = rng.vec_bytes(NPG * page_bytes);
    for b in bytes.iter_mut().skip(24 * page_bytes) {
        *b = 0;
    }
    put_bytes(device, &bytes).await
}

impl Set {
    /// One side's set: the weights, constants, pools and stream from `seed` (equal on both sides),
    /// then the buffers of the chunk at 0.
    async fn new(device: &mut Device, seed: u64, poison: u16) -> io::Result<Self> {
        let mut wr = Rng::new(seed);
        let iq_norm = put(device, wr.vec_f32(4 * 128, 0.1, 1.0)).await?;
        let ik_norm = put(device, wr.vec_f32(1 * 128, 0.1, 1.0)).await?;
        let rq_norm = put(device, wr.vec_f32(16 * 256, 0.1, 1.0)).await?;
        let rk_norm = put(device, wr.vec_f32(2 * 256, 0.1, 1.0)).await?;
        let out = put(device, wr.vec_bf16(2048 * 4096, 0.125)).await?;
        let mut eye = vec![bf16::from_f32(0.0); 256 * 256];
        for i in 0..256 {
            eye[i * 257] = bf16::from_f32(1.0);
        }
        let identity = put(device, eye).await?;
        let zeros = put(device, vec![0f32; 2048]).await?;
        let zeros_d = put(device, vec![0f32; 256]).await?;
        let key_pool = put_pool(device, &mut wr, PAGE_BYTES).await?;
        let value_pool = put_pool(device, &mut wr, PAGE_BYTES).await?;
        let block_key_pool = put_pool(device, &mut wr, PAGE_KEY_BYTES).await?;
        let h = put(device, wr.vec_bf16(512 * 2048, 1.0)).await?;
        let chunk = Chunk::load(device, 0, &mut Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15), poison).await?;
        Ok(Set {
            iq_norm,
            ik_norm,
            rq_norm,
            rk_norm,
            out,
            identity,
            zeros,
            zeros_d,
            key_pool,
            value_pool,
            block_key_pool,
            h,
            chunk,
        })
    }

    /// The buffers of the chunk at `start`, over the same pools and stream.
    async fn advance(&mut self, device: &mut Device, start: usize, seed: u64, poison: u16) -> io::Result<()> {
        self.chunk = Chunk::load(device, start, &mut Rng::new(seed), poison).await?;
        Ok(())
    }
}

/// The eight old launches over `set`'s current chunk, in the order the engine queues them: the split,
/// the indexer prep, the RoPE prologue, the commit, the window gather, the attention, the output gate
/// and the inject. Each is awaited before the next, so the reads follow the writes.
async fn run_old(device: &mut Device, set: &mut Set) -> io::Result<()> {
    launch(
        ix::split_index_chunk,
        (&mut *device, &set.chunk.projected, &mut set.chunk.split_q, &mut set.chunk.split_raw),
    )
    .await
    .map_err(other)?;
    // SAFETY: the split allocations are contiguous and have exactly the prep input sizes.
    let q: ix::QueryRows = unsafe { set.chunk.split_q.view().alias() };
    let raw_k: ix::RawKeyRows = unsafe { set.chunk.split_raw.view().alias() };
    launch(
        ix::index_prep_chunk,
        (
            &mut *device,
            &q,
            &raw_k,
            &set.iq_norm,
            &set.ik_norm,
            &set.chunk.iq_cos,
            &set.chunk.iq_sin,
            &set.chunk.ik_cos,
            &set.chunk.ik_sin,
            &set.chunk.block_offsets,
            &mut set.chunk.index_query,
            &mut set.block_key_pool,
        ),
    )
    .await
    .map_err(other)?;
    // SAFETY: the 16 heads of 256 values are the [Kv, G, D] rows in order.
    let mut q16: rope::QueryChunk = unsafe { set.chunk.query.view().alias() };
    // SAFETY: the key heads' [Rows, Kh, Hd] is the cache row's [ChunkRows, Kv, D] in order.
    let mut k128: rope::KChunk = unsafe { set.chunk.key.view().alias() };
    launch(
        rope::prologue_rows2,
        (
            &mut *device,
            &set.chunk.q,
            &set.chunk.k,
            &set.chunk.v,
            &set.rq_norm,
            &set.rk_norm,
            (&set.chunk.rq_cos, &set.chunk.rq_sin),
            (&set.chunk.rk_cos, &set.chunk.rk_sin),
            &mut q16,
            &mut k128,
            &mut set.chunk.value,
        ),
    )
    .await
    .map_err(other)?;
    launch(
        kc::commit_chunk,
        (
            &mut *device,
            &set.chunk.key,
            &set.chunk.value,
            &set.chunk.page_offsets,
            &mut set.key_pool,
            &mut set.value_pool,
        ),
    )
    .await
    .map_err(other)?;
    launch(
        kc::gather_window,
        (
            &mut *device,
            &set.key_pool,
            &set.value_pool,
            &set.chunk.window_offsets,
            &mut set.chunk.win_keys,
            &mut set.chunk.win_values,
        ),
    )
    .await
    .map_err(other)?;
    launch(
        ca::attn_chunk_v2,
        (
            &mut *device,
            &set.chunk.win_keys,
            &set.chunk.win_values,
            &set.chunk.query,
            &set.chunk.bias,
            &set.identity,
            &set.zeros,
            &set.zeros_d,
            &mut set.chunk.attended,
        ),
    )
    .await
    .map_err(other)?;
    // SAFETY: the attended and query rows relabel into the head layouts the gate reads; `core` is the
    // gate's output and the inject's input.
    let att: tail::ChunkHeadRows = unsafe { set.chunk.attended.view().alias() };
    let qg: tail::ChunkQRows = unsafe { set.chunk.q.view().alias() };
    let mut core: tail::ChunkHeadRows = unsafe { set.chunk.core.view().alias() };
    launch(tail::gate_out_rows2, (&mut *device, &att, &qg, &mut core)).await.map_err(other)?;
    launch(
        pf::out_inject_rows,
        (&mut *device, &set.chunk.core, &set.out, &set.chunk.gates, &mut set.h),
    )
    .await
    .map_err(other)?;
    Ok(())
}

/// The whole chunk in one launch, [`super::qwen4_attn_joined::attn_chunk_joined`], over `set`.
async fn run_joined(device: &mut Device, set: &mut Set) -> io::Result<()> {
    launch(
        super::qwen4_attn_joined::attn_chunk_joined,
        (
            &mut *device,
            &set.chunk.projected,
            (&set.iq_norm, &set.ik_norm),
            (&set.chunk.iq_cos, &set.chunk.iq_sin),
            (&set.chunk.ik_cos, &set.chunk.ik_sin),
            (&mut set.chunk.index_query, &mut set.block_key_pool),
            (&set.chunk.q, &set.chunk.k, &set.chunk.v),
            (&set.rq_norm, &set.rk_norm),
            (&set.chunk.rq_cos, &set.chunk.rq_sin),
            (&set.chunk.rk_cos, &set.chunk.rk_sin),
            (&mut set.chunk.query, &mut set.chunk.key, &mut set.chunk.value),
            (
                &set.chunk.block_offsets,
                &set.chunk.page_offsets,
                &set.chunk.window_offsets,
            ),
            (&mut set.key_pool, &mut set.value_pool),
            (&mut set.chunk.win_keys, &mut set.chunk.win_values),
            &set.chunk.bias,
            (&mut set.chunk.attended, &mut set.chunk.core),
            (&set.out, &set.chunk.gates),
            &mut set.h,
        ),
    )
    .await
    .map_err(other)?;
    Ok(())
}

/// Reads an `HbmTensor` to the host as its values.
async fn fetch_t<D: MaterializableScalar, A: M>(
    device: &mut Device,
    t: &HbmTensor<D, Chip, A>,
) -> io::Result<Vec<D>> {
    Ok(t.to_host::<A>(&mut device.pdma).await.map_err(other)?.into_vec())
}

/// (differ, non-finite) of two BF16 runs, compared in bits.
fn cmp_bf16(a: &[bf16], b: &[bf16]) -> (usize, usize) {
    (
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count(),
        b.iter().filter(|x| !x.to_f32().is_finite()).count(),
    )
}

/// (differ, non-finite) of two FP32 runs, compared in bits.
fn cmp_f32(a: &[f32], b: &[f32]) -> (usize, usize) {
    (
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count(),
        b.iter().filter(|x| !x.is_finite()).count(),
    )
}

/// Compares every output the eight launches and the joined kernel write, in bits, and pushes one
/// differ line and one non-finite line per name. `c` names the chunk.
async fn compare_chunk(
    device: &mut Device,
    a: &Set,
    b: &Set,
    c: usize,
    report: &mut Vec<(String, f64)>,
) -> io::Result<()> {
    macro_rules! push {
        ($name:expr, $d:expr, $nf:expr, $n:expr) => {{
            report.push((
                format!("attnjoin chunk {c} {} differ of {}", $name, $n),
                $d as f64,
            ));
            report.push((
                format!("attnjoin chunk {c} {} non-finite", $name),
                $nf as f64,
            ));
        }};
    }
    macro_rules! cmp_t {
        ($name:literal, $field:ident, $cmp:path) => {{
            let x = fetch_t(device, &a.chunk.$field).await?;
            let y = fetch_t(device, &b.chunk.$field).await?;
            let (d, nf) = $cmp(&x, &y);
            push!($name, d, nf, x.len());
        }};
    }
    cmp_t!("index query", index_query, cmp_f32);
    cmp_t!("query", query, cmp_f32);
    cmp_t!("key", key, cmp_bf16);
    cmp_t!("value", value, cmp_bf16);
    cmp_t!("window keys", win_keys, cmp_bf16);
    cmp_t!("window values", win_values, cmp_bf16);
    cmp_t!("attended", attended, cmp_bf16);
    cmp_t!("core", core, cmp_bf16);
    let x = fetch_t(device, &a.h).await?;
    let y = fetch_t(device, &b.h).await?;
    let (d, nf) = cmp_bf16(&x, &y);
    push!("h", d, nf, x.len());
    for (name, pa, pb) in [
        ("block key pool", &a.block_key_pool, &b.block_key_pool),
        ("key pool", &a.key_pool, &b.key_pool),
        ("value pool", &a.value_pool, &b.value_pool),
    ] {
        let x = get_bytes(device, pa).await?;
        let y = get_bytes(device, pb).await?;
        let d = x.iter().zip(&y).filter(|(p, q)| p != q).count();
        push!(name, d, 0, x.len());
    }
    Ok(())
}

type Pending = super::qwen4_arena::Pending;

/// Queues `n` rounds of `queue` back to back, awaits them all, and returns the mean microseconds a
/// round. The launches of a round touch the same buffers, so the runtime orders them by the bytes.
async fn timed(
    device: &mut Device,
    set: &mut Set,
    n: usize,
    queue: impl Fn(&mut Device, &mut Set, &mut Vec<Pending>),
) -> io::Result<f64> {
    let t = std::time::Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        queue(&mut *device, &mut *set, &mut work);
    }
    for w in work {
        w.await?;
    }
    Ok(t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64)
}

/// The eight old launches of one round, submitted back to back.
fn queue_old8(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            ix::split_index_chunk,
            (&mut *device, &set.chunk.projected, &mut set.chunk.split_q, &mut set.chunk.split_raw),
        )
        .submit(),
    ));
    // SAFETY: the split allocations are contiguous and have exactly the prep input sizes.
    let q: ix::QueryRows = unsafe { set.chunk.split_q.view().alias() };
    let raw_k: ix::RawKeyRows = unsafe { set.chunk.split_raw.view().alias() };
    work.push(pending(
        launch(
            ix::index_prep_chunk,
            (
                &mut *device,
                &q,
                &raw_k,
                &set.iq_norm,
                &set.ik_norm,
                &set.chunk.iq_cos,
                &set.chunk.iq_sin,
                &set.chunk.ik_cos,
                &set.chunk.ik_sin,
                &set.chunk.block_offsets,
                &mut set.chunk.index_query,
                &mut set.block_key_pool,
            ),
        )
        .submit(),
    ));
    // SAFETY: the query, key and attended rows relabel into the layouts the kernels read and write.
    let mut q16: rope::QueryChunk = unsafe { set.chunk.query.view().alias() };
    let mut k128: rope::KChunk = unsafe { set.chunk.key.view().alias() };
    work.push(pending(
        launch(
            rope::prologue_rows2,
            (
                &mut *device,
                &set.chunk.q,
                &set.chunk.k,
                &set.chunk.v,
                &set.rq_norm,
                &set.rk_norm,
                (&set.chunk.rq_cos, &set.chunk.rq_sin),
                (&set.chunk.rk_cos, &set.chunk.rk_sin),
                &mut q16,
                &mut k128,
                &mut set.chunk.value,
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            kc::commit_chunk,
            (
                &mut *device,
                &set.chunk.key,
                &set.chunk.value,
                &set.chunk.page_offsets,
                &mut set.key_pool,
                &mut set.value_pool,
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            kc::gather_window,
            (
                &mut *device,
                &set.key_pool,
                &set.value_pool,
                &set.chunk.window_offsets,
                &mut set.chunk.win_keys,
                &mut set.chunk.win_values,
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            ca::attn_chunk_v2,
            (
                &mut *device,
                &set.chunk.win_keys,
                &set.chunk.win_values,
                &set.chunk.query,
                &set.chunk.bias,
                &set.identity,
                &set.zeros,
                &set.zeros_d,
                &mut set.chunk.attended,
            ),
        )
        .submit(),
    ));
    let att: tail::ChunkHeadRows = unsafe { set.chunk.attended.view().alias() };
    let qg: tail::ChunkQRows = unsafe { set.chunk.q.view().alias() };
    let mut core: tail::ChunkHeadRows = unsafe { set.chunk.core.view().alias() };
    work.push(pending(
        launch(tail::gate_out_rows2, (&mut *device, &att, &qg, &mut core)).submit(),
    ));
    work.push(pending(
        launch(
            pf::out_inject_rows,
            (&mut *device, &set.chunk.core, &set.out, &set.chunk.gates, &mut set.h),
        )
        .submit(),
    ));
}

/// The joined whole-chunk kernel of one round, submitted.
fn queue_joined(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            super::qwen4_attn_joined::attn_chunk_joined,
            (
                &mut *device,
                &set.chunk.projected,
                (&set.iq_norm, &set.ik_norm),
                (&set.chunk.iq_cos, &set.chunk.iq_sin),
                (&set.chunk.ik_cos, &set.chunk.ik_sin),
                (&mut set.chunk.index_query, &mut set.block_key_pool),
                (&set.chunk.q, &set.chunk.k, &set.chunk.v),
                (&set.rq_norm, &set.rk_norm),
                (&set.chunk.rq_cos, &set.chunk.rq_sin),
                (&set.chunk.rk_cos, &set.chunk.rk_sin),
                (&mut set.chunk.query, &mut set.chunk.key, &mut set.chunk.value),
                (
                    &set.chunk.block_offsets,
                    &set.chunk.page_offsets,
                    &set.chunk.window_offsets,
                ),
                (&mut set.key_pool, &mut set.value_pool),
                (&mut set.chunk.win_keys, &mut set.chunk.win_values),
                &set.chunk.bias,
                (&mut set.chunk.attended, &mut set.chunk.core),
                (&set.out, &set.chunk.gates),
                &mut set.h,
            ),
        )
        .submit(),
    ));
}

/// The joined whole-chunk kernel with the weight loaded early, of one round, submitted.
fn queue_joined_early(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            super::qwen4_attn_joined::attn_chunk_joined_early,
            (
                &mut *device,
                &set.chunk.projected,
                (&set.iq_norm, &set.ik_norm),
                (&set.chunk.iq_cos, &set.chunk.iq_sin),
                (&set.chunk.ik_cos, &set.chunk.ik_sin),
                (&mut set.chunk.index_query, &mut set.block_key_pool),
                (&set.chunk.q, &set.chunk.k, &set.chunk.v),
                (&set.rq_norm, &set.rk_norm),
                (&set.chunk.rq_cos, &set.chunk.rq_sin),
                (&set.chunk.rk_cos, &set.chunk.rk_sin),
                (&mut set.chunk.query, &mut set.chunk.key, &mut set.chunk.value),
                (
                    &set.chunk.block_offsets,
                    &set.chunk.page_offsets,
                    &set.chunk.window_offsets,
                ),
                (&mut set.key_pool, &mut set.value_pool),
                (&mut set.chunk.win_keys, &mut set.chunk.win_values),
                &set.chunk.bias,
                (&mut set.chunk.attended, &mut set.chunk.core),
                (&set.out, &set.chunk.gates),
                &mut set.h,
            ),
        )
        .submit(),
    ));
}

/// K1's two old launches: the split and the indexer prep.
fn queue_k1_old(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            ix::split_index_chunk,
            (&mut *device, &set.chunk.projected, &mut set.chunk.split_q, &mut set.chunk.split_raw),
        )
        .submit(),
    ));
    // SAFETY: the split allocations are contiguous and have exactly the prep input sizes.
    let q: ix::QueryRows = unsafe { set.chunk.split_q.view().alias() };
    let raw_k: ix::RawKeyRows = unsafe { set.chunk.split_raw.view().alias() };
    work.push(pending(
        launch(
            ix::index_prep_chunk,
            (
                &mut *device,
                &q,
                &raw_k,
                &set.iq_norm,
                &set.ik_norm,
                &set.chunk.iq_cos,
                &set.chunk.iq_sin,
                &set.chunk.ik_cos,
                &set.chunk.ik_sin,
                &set.chunk.block_offsets,
                &mut set.chunk.index_query,
                &mut set.block_key_pool,
            ),
        )
        .submit(),
    ));
}

/// K1 alone: [`super::qwen4_attn_joined::index_prep_direct`].
fn queue_k1_new(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            super::qwen4_attn_joined::index_prep_direct,
            (
                &mut *device,
                &set.chunk.projected,
                &set.iq_norm,
                &set.ik_norm,
                &set.chunk.iq_cos,
                &set.chunk.iq_sin,
                &set.chunk.ik_cos,
                &set.chunk.ik_sin,
                &set.chunk.block_offsets,
                &mut set.chunk.index_query,
                &mut set.block_key_pool,
            ),
        )
        .submit(),
    ));
}

/// K2's two old launches: the output gate and the inject.
fn queue_k2_old(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    // SAFETY: the attended and query rows relabel into the head layouts the gate reads.
    let att: tail::ChunkHeadRows = unsafe { set.chunk.attended.view().alias() };
    let qg: tail::ChunkQRows = unsafe { set.chunk.q.view().alias() };
    let mut core: tail::ChunkHeadRows = unsafe { set.chunk.core.view().alias() };
    work.push(pending(
        launch(tail::gate_out_rows2, (&mut *device, &att, &qg, &mut core)).submit(),
    ));
    work.push(pending(
        launch(
            pf::out_inject_rows,
            (&mut *device, &set.chunk.core, &set.out, &set.chunk.gates, &mut set.h),
        )
        .submit(),
    ));
}

/// K2 alone: [`super::qwen4_attn_joined::gate_inject`].
fn queue_k2_new(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    // SAFETY: the attended and query rows relabel into the head layouts the gate reads.
    let att: tail::ChunkHeadRows = unsafe { set.chunk.attended.view().alias() };
    let qg: tail::ChunkQRows = unsafe { set.chunk.q.view().alias() };
    work.push(pending(
        launch(
            super::qwen4_attn_joined::gate_inject,
            (
                &mut *device,
                &att,
                &qg,
                &mut set.chunk.core,
                &set.out,
                &set.chunk.gates,
                &mut set.h,
            ),
        )
        .submit(),
    ));
}

/// K3's two old launches: the RoPE prologue and the commit.
fn queue_k3_old(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    // SAFETY: the query and key rows relabel into the prologue's layouts.
    let mut q16: rope::QueryChunk = unsafe { set.chunk.query.view().alias() };
    let mut k128: rope::KChunk = unsafe { set.chunk.key.view().alias() };
    work.push(pending(
        launch(
            rope::prologue_rows2,
            (
                &mut *device,
                &set.chunk.q,
                &set.chunk.k,
                &set.chunk.v,
                &set.rq_norm,
                &set.rk_norm,
                (&set.chunk.rq_cos, &set.chunk.rq_sin),
                (&set.chunk.rk_cos, &set.chunk.rk_sin),
                &mut q16,
                &mut k128,
                &mut set.chunk.value,
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            kc::commit_chunk,
            (
                &mut *device,
                &set.chunk.key,
                &set.chunk.value,
                &set.chunk.page_offsets,
                &mut set.key_pool,
                &mut set.value_pool,
            ),
        )
        .submit(),
    ));
}

/// K3 alone: [`super::qwen4_attn_joined::prologue_commit`].
fn queue_k3_new(device: &mut Device, set: &mut Set, work: &mut Vec<Pending>) {
    use super::qwen4_arena::pending;
    work.push(pending(
        launch(
            super::qwen4_attn_joined::prologue_commit,
            (
                &mut *device,
                &set.chunk.q,
                &set.chunk.k,
                &set.chunk.v,
                &set.rq_norm,
                &set.rk_norm,
                (&set.chunk.rq_cos, &set.chunk.rq_sin),
                (&set.chunk.rk_cos, &set.chunk.rk_sin),
                &mut set.chunk.query,
                &mut set.chunk.key,
                &mut set.chunk.value,
                &set.chunk.page_offsets,
                &mut set.key_pool,
                &mut set.value_pool,
            ),
        )
        .submit(),
    ));
}

/// The microseconds of the eight launches against the joined kernel, twice alternating, and of each
/// of K1, K2 and K3 against the launches they replace.
async fn timing(
    device: &mut Device,
    a: &mut Set,
    b: &mut Set,
    n: usize,
    report: &mut Vec<(String, f64)>,
) -> io::Result<()> {
    let mut eight = 0.0;
    let mut joined = 0.0;
    let mut early = 0.0;
    for _ in 0..2 {
        eight += timed(&mut *device, &mut *a, n, queue_old8).await?;
        joined += timed(&mut *device, &mut *b, n, queue_joined).await?;
        early += timed(&mut *device, &mut *b, n, queue_joined_early).await?;
    }
    report.push(("eight us".into(), eight / 2.0));
    report.push(("joined us".into(), joined / 2.0));
    report.push(("joined, weight early us".into(), early / 2.0));
    report.push(("K1 old us".into(), timed(&mut *device, &mut *a, n, queue_k1_old).await?));
    report.push(("K1 new us".into(), timed(&mut *device, &mut *b, n, queue_k1_new).await?));
    report.push(("K2 old us".into(), timed(&mut *device, &mut *a, n, queue_k2_old).await?));
    report.push(("K2 new us".into(), timed(&mut *device, &mut *b, n, queue_k2_new).await?));
    report.push(("K3 old us".into(), timed(&mut *device, &mut *a, n, queue_k3_old).await?));
    report.push(("K3 new us".into(), timed(&mut *device, &mut *b, n, queue_k3_new).await?));
    Ok(())
}

/// K1, K2 and K3 each alone against the launches they replace, on a fresh chunk whose outputs are poisoned
/// differently on the two sides (on a finished chunk a kernel that writes nothing would pass). K2's attended
/// rows are random, equal on both sides. One chunk each, compared in bits.
async fn k_alone(
    device: &mut Device,
    a: &mut Set,
    b: &mut Set,
    report: &mut Vec<(String, f64)>,
) -> io::Result<()> {
    macro_rules! push {
        ($name:expr, $d:expr, $nf:expr, $n:expr) => {{
            report.push((format!("attnjoin {} differ of {}", $name, $n), $d as f64));
            report.push((format!("attnjoin {} non-finite", $name), $nf as f64));
        }};
    }
    macro_rules! run {
        ($queue:ident, $set:expr) => {{
            let mut work: Vec<Pending> = Vec::new();
            $queue(&mut *device, $set, &mut work);
            for w in work {
                w.await?;
            }
        }};
    }
    let fresh = 0x5851_f42d_4c95_7f2du64;
    a.advance(device, 128, fresh, 0xAAAA).await?;
    b.advance(device, 128, fresh, 0x5555).await?;
    for set in [&mut *a, &mut *b] {
        set.chunk.attended = put(device, Rng::new(fresh ^ 0xff51).vec_bf16(128 * 2 * 8 * 256, 1.0)).await?;
    }
    // K1: index_prep_direct against the split and the indexer prep.
    {
        run!(queue_k1_old, a);
        run!(queue_k1_new, b);
        let x = fetch_t(device, &a.chunk.index_query).await?;
        let y = fetch_t(device, &b.chunk.index_query).await?;
        let (d, nf) = cmp_f32(&x, &y);
        push!("K1 index query", d, nf, x.len());
        let x = get_bytes(device, &a.block_key_pool).await?;
        let y = get_bytes(device, &b.block_key_pool).await?;
        let d = x.iter().zip(&y).filter(|(p, q)| p != q).count();
        push!("K1 block key pool", d, 0, x.len());
    }
    // K3: prologue_commit against the prologue and the commit.
    {
        run!(queue_k3_old, a);
        run!(queue_k3_new, b);
        let x = fetch_t(device, &a.chunk.query).await?;
        let y = fetch_t(device, &b.chunk.query).await?;
        let (d, nf) = cmp_f32(&x, &y);
        push!("K3 query", d, nf, x.len());
        let x = fetch_t(device, &a.chunk.key).await?;
        let y = fetch_t(device, &b.chunk.key).await?;
        let (d, nf) = cmp_bf16(&x, &y);
        push!("K3 key", d, nf, x.len());
        let x = fetch_t(device, &a.chunk.value).await?;
        let y = fetch_t(device, &b.chunk.value).await?;
        let (d, nf) = cmp_bf16(&x, &y);
        push!("K3 value", d, nf, x.len());
        for (name, pa, pb) in [
            ("K3 key pool", &a.key_pool, &b.key_pool),
            ("K3 value pool", &a.value_pool, &b.value_pool),
        ] {
            let x = get_bytes(device, pa).await?;
            let y = get_bytes(device, pb).await?;
            let d = x.iter().zip(&y).filter(|(p, q)| p != q).count();
            push!(name, d, 0, x.len());
        }
    }
    // K2: gate_inject against the output gate and the inject.
    {
        run!(queue_k2_old, a);
        run!(queue_k2_new, b);
        let x = fetch_t(device, &a.chunk.core).await?;
        let y = fetch_t(device, &b.chunk.core).await?;
        let (d, nf) = cmp_bf16(&x, &y);
        push!("K2 core", d, nf, x.len());
        let x = fetch_t(device, &a.h).await?;
        let y = fetch_t(device, &b.h).await?;
        let (d, nf) = cmp_bf16(&x, &y);
        push!("K2 h", d, nf, x.len());
    }
    Ok(())
}

/// The joined attention chunk kernels against the eight launches they replace: three chunks in a row
/// compared in bits, each of K1, K2 and K3 alone, a control that must differ, and the microseconds.
pub async fn attn_joined_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let mut report = Vec::new();
    let seed = 0x2545_f491_4f6c_dd1du64;
    // Two full sets with equal contents: the same seed feeds both, only the poison bytes differ.
    let mut a = Set::new(device, seed, 0xAAAA).await?;
    let mut b = Set::new(device, seed, 0x5555).await?;
    let mut hs: Vec<Vec<bf16>> = Vec::new();
    for (c, start) in [0usize, 128, 256].into_iter().enumerate() {
        if c > 0 {
            let cseed = seed ^ (c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            a.advance(device, start, cseed, 0xAAAA).await?;
            b.advance(device, start, cseed, 0x5555).await?;
        }
        run_old(device, &mut a).await?;
        run_joined(device, &mut b).await?;
        compare_chunk(device, &a, &b, c, &mut report).await?;
        hs.push(fetch_t(device, &b.h).await?);
    }
    // The control: chunk 0's stream against chunk 1's, which differ by the second chunk's inject.
    let (d, _) = cmp_bf16(&hs[0], &hs[1]);
    report.push((
        format!("attnjoin control chunk 0 h unlike chunk 1 h of {}", hs[0].len()),
        d as f64,
    ));
    k_alone(device, &mut a, &mut b, &mut report).await?;
    timing(device, &mut a, &mut b, n, &mut report).await?;
    Ok(report)
}