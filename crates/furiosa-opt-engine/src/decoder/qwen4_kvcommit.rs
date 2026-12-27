//! Qwen4's paged FP8 cache storage and commit kernels (innergate, 2026-12-17): BF16 prefill chunks
//! and decode rows convert to E4M3 on the chip, then write by page-table byte offset. Batched row
//! commits hold 64 rows, with padding rows written to the reserved sink page; [`commit_row`] commits
//! one staged row. Every token store is one contiguous 512-byte payload in each pool.

use super::qwen4_attn::{Cache, CacheChunk, ChunkRows, D, Kv, Row};
use super::qwen4_gdn::GdnSequence;
use super::qwen4_kvpool::{
    ATTN_LAYERS, PAGE_BLOCKS, PAGE_BYTES, PAGE_KEY_BYTES, PAGE_TOKENS, PagePool, PageTable,
    QSA_BLOCK, TOKEN_BYTES, fp8_e4m3_bits,
};
use super::qwen4_prefix::{CHUNK, PrefixIndex};
use super::qwen4_prefill::BATCH_CHUNKS;
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::sync::{Mutex, MutexGuard, PoisonError};

axes![
    ChunkPages = 8,
    WindowPages = 128,
    PageTokens = 16,
    DecodeRows = 64
];

type Chip = m![1];
type Cl = m![1 # 2];
type ChunkSlices = m![ChunkPages, PageTokens / 2];
type ChunkLocal<T> =
    DmTensor<T, Chip, Cl, Padding<ChunkSlices, Broadcast<256>>, m![PageTokens % 2, Kv, D]>;
type WindowLocal<T> = DmTensor<T, Chip, Cl, Padding<m![WindowPages], Broadcast<256>>, PagePayload>;
type Token = m![Kv, D];
type DecodeLocal<T> = DmTensor<T, Chip, Cl, m![DecodeRows # 256], Token>;
type RowLocal<T> = DmTensor<T, Chip, Cl, m![1 # 256], Token>;
type PagePayload = m![PageTokens, Kv, D];
pub(crate) type PageOffsets = HbmTensor<i32, Chip, m![ChunkPages]>;
/// Byte offsets of a slot's 128 logical pages, with unheld pages naming the sink.
pub type WindowOffsets = HbmTensor<i32, Chip, m![WindowPages]>;
type DecodeChunk = HbmTensor<bf16, Chip, m![DecodeRows, Kv, D]>;
type RowOffsets = HbmTensor<i32, Chip, m![DecodeRows]>;
pub(crate) type RowOffset = HbmTensor<i32, Chip, m![1]>;

/// Rows one [`commit_rows`] launch holds.
pub const ROW_BATCH: usize = 64;
const TOKEN_VALUES: usize = TOKEN_BYTES;
const CHUNK_VALUES: usize = 128 * TOKEN_VALUES;

/// Saturating BF16-to-E4M3 conversion, bit-exact with the device cast.
pub fn fp8_e4m3(x: bf16) -> u8 {
    fp8_e4m3_bits(x.to_bits())
}

pub(crate) fn convert<C: M, S: M, E: M + 'static>(
    device: &mut Device,
    input: DmTensor<bf16, Chip, C, S, E>,
) -> DmTensor<f8e4m3, Chip, C, S, E> {
    Convert::<f8e4m3>::default().forward(device, input)
}

/// Converts 128 key and value rows and writes their eight pages at `page_offsets`.
pub(crate) fn commit_chunk_body(
    device: &mut Device,
    keys: &CacheChunk,
    values: &CacheChunk,
    page_offsets: &PageOffsets,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    // SAFETY: 128 contiguous rows are eight pages of 16 rows in the same physical order.
    let keys = unsafe {
        keys.view()
            .reshape::<Chip, m![ChunkPages, PageTokens, Kv, D]>()
    };
    let keys: ChunkLocal<bf16> = keys.to_dm(&mut device.tdma);
    // SAFETY: the value rows have the key rows' layout.
    let values = unsafe {
        values
            .view()
            .reshape::<Chip, m![ChunkPages, PageTokens, Kv, D]>()
    };
    let values: ChunkLocal<bf16> = values.to_dm(&mut device.tdma);
    let keys = convert(device, keys);
    let values = convert(device, values);
    HbmTensorViewMut::<f8e4m3, Chip, PagePayload>::scatter_buffer(key_pool)
        .by_byte_offsets(page_offsets.view())
        .from_dm(&mut device.tdma, keys);
    HbmTensorViewMut::<f8e4m3, Chip, PagePayload>::scatter_buffer(value_pool)
        .by_byte_offsets(page_offsets.view())
        .from_dm(&mut device.tdma, values);
}

/// Converts 128 key and value rows and writes their eight pages at `page_offsets`.
#[device(chip = 1)]
pub fn commit_chunk(
    device: &mut Device,
    keys: &CacheChunk,
    values: &CacheChunk,
    page_offsets: &PageOffsets,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    commit_chunk_body(device, keys, values, page_offsets, key_pool, value_pool);
}

/// Gathers a slot's 2,048 positions from the FP8 pools and converts them into dense BF16 windows.
/// Pages the slot does not hold name the zeroed sink. Each converted pool is stored as long runs.
pub(crate) fn gather_window_body(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    page_offsets: &WindowOffsets,
    keys: &mut Cache,
    values: &mut Cache,
) {
    let gathered: WindowLocal<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, PagePayload>::gather_buffer(key_pool)
            .by_byte_offsets(page_offsets)
            .to_dm(&mut device.tdma);
    // SAFETY: 128 pages of 16 key rows are the dense cache's 2,048 rows in the same order.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![WindowPages, PageTokens, Kv, D]> =
        unsafe { keys.view_mut().reshape() };
    Convert::<bf16>::default()
        .forward(device, gathered)
        .view()
        .to_hbm_view(&mut device.tdma, out);
    let gathered: WindowLocal<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, PagePayload>::gather_buffer(value_pool)
            .by_byte_offsets(page_offsets)
            .to_dm(&mut device.tdma);
    // SAFETY: the value window has the key window's layout.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![WindowPages, PageTokens, Kv, D]> =
        unsafe { values.view_mut().reshape() };
    Convert::<bf16>::default()
        .forward(device, gathered)
        .view()
        .to_hbm_view(&mut device.tdma, out);
}

/// Gathers a slot's 2,048 positions from the FP8 pools and converts them into dense BF16 windows.
/// Pages the slot does not hold name the zeroed sink. Each converted pool is stored as long runs.
#[device(chip = 1)]
pub fn gather_window(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    page_offsets: &WindowOffsets,
    keys: &mut Cache,
    values: &mut Cache,
) {
    gather_window_body(device, key_pool, value_pool, page_offsets, keys, values);
}

/// Converts 64 key and value rows and writes each at its token byte offset; padding offsets name the sink.
#[device(chip = 1)]
pub fn commit_rows(
    device: &mut Device,
    keys: &DecodeChunk,
    values: &DecodeChunk,
    token_offsets: &RowOffsets,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    let keys: DecodeLocal<bf16> = keys.to_dm(&mut device.tdma);
    let values: DecodeLocal<bf16> = values.to_dm(&mut device.tdma);
    let keys = convert(device, keys);
    let values = convert(device, values);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(key_pool)
        .by_byte_offsets(token_offsets.view())
        .from_dm(&mut device.tdma, keys);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(value_pool)
        .by_byte_offsets(token_offsets.view())
        .from_dm(&mut device.tdma, values);
}

/// Converts one key and value row and writes each at its token byte offset.
#[device(chip = 1)]
pub fn commit_row(
    device: &mut Device,
    keys: &Row,
    values: &Row,
    token_offset: &RowOffset,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    let keys: RowLocal<bf16> = keys.to_dm(&mut device.tdma);
    let values: RowLocal<bf16> = values.to_dm(&mut device.tdma);
    let keys = convert(device, keys);
    let values = convert(device, values);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(key_pool)
        .by_byte_offsets(token_offset.view())
        .from_dm(&mut device.tdma, keys);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(value_pool)
        .by_byte_offsets(token_offset.view())
        .from_dm(&mut device.tdma, values);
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

async fn write_i32(device: &mut Device, buffer: &HbmBuffer, values: &[i32]) -> io::Result<()> {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let mut place = buffer.alias(..bytes.len()).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm(vec![(
            bytes.as_slice(),
            place.slice_mut(0, ..).map_err(io::Error::other)?,
        )])
        .await
        .map_err(io::Error::other)
}

/// The state of one sequence after a prefix: `deltas` one per delta-net layer as in `Slot`, the
/// last two tokens oldest first, and the PLE convolution's rows.
pub struct SavedState {
    pub deltas: Vec<GdnSequence>,
    pub context: [i64; 2],
    pub conv: Vec<Vec<f32>>,
}

/// The shared physical pages and each sequence slot's logical-to-physical table.
pub struct KvPool {
    keys: Vec<HbmBuffer>,
    values: Vec<HbmBuffer>,
    block_keys: Vec<HbmBuffer>,
    /// Each layer's key, value and block-key pools again, to lend launches that write them: a
    /// launch uploads a buffer object's address table (~125 us, waited for) the first time it takes
    /// the object, so an alias made for one launch pays that on every launch.
    writers: Vec<[Mutex<HbmBuffer>; 3]>,
    chunk_offsets: Vec<HbmBuffer>,
    row_offsets: Vec<HbmBuffer>,
    window_offsets: Vec<HbmBuffer>,
    pages: PagePool,
    tables: Vec<PageTable>,
    sink_offset: i32,
    block_key_sink_offset: i32,
    /// The known prefixes and the recurrent states saved at their ends.
    prefixes: PrefixIndex<SavedState>,
    /// Allocated states not in use, waiting for a prefix to be saved into.
    spare: Vec<SavedState>,
}

impl KvPool {
    /// A host-only placeholder used between dropping the warm-up pool and allocating the real pool.
    pub fn empty(slots: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            block_keys: Vec::new(),
            writers: Vec::new(),
            chunk_offsets: Vec::new(),
            row_offsets: Vec::new(),
            window_offsets: Vec::new(),
            pages: PagePool::new(1).expect("one host page"),
            tables: vec![PageTable::default(); slots],
            sink_offset: 0,
            block_key_sink_offset: 0,
            prefixes: PrefixIndex::new(0),
            spare: Vec::new(),
        }
    }

    /// Allocates all ten attention layers with `pages - 1` usable pages; the last page is the row-padding
    /// sink, which the allocator never hands out. Every pool is zeroed, including every sink page.
    pub async fn new(device: &mut Device, pages: usize, slots: usize) -> io::Result<Self> {
        if pages < 2 {
            return Err(invalid("a pool needs a usable page and a sink page"));
        }
        let pool = PagePool::new(pages - 1)?;
        let sink_offset = ((pages - 1) * PAGE_BYTES) as i32;
        let mut keys = Vec::with_capacity(ATTN_LAYERS);
        let mut values = Vec::with_capacity(ATTN_LAYERS);
        let mut block_keys = Vec::with_capacity(ATTN_LAYERS);
        let mut chunk_offsets = Vec::with_capacity(ATTN_LAYERS);
        let mut row_offsets = Vec::with_capacity(ATTN_LAYERS);
        let mut window_offsets = Vec::with_capacity(ATTN_LAYERS);
        for _ in 0..ATTN_LAYERS {
            keys.push(HbmBuffer::alloc(device, pages * PAGE_BYTES).map_err(io::Error::other)?);
            values.push(HbmBuffer::alloc(device, pages * PAGE_BYTES).map_err(io::Error::other)?);
            block_keys
                .push(HbmBuffer::alloc(device, pages * PAGE_KEY_BYTES).map_err(io::Error::other)?);
            for _ in 0..BATCH_CHUNKS {
                chunk_offsets.push(HbmBuffer::alloc(device, 8 * 4).map_err(io::Error::other)?);
                window_offsets.push(
                    HbmBuffer::alloc(device, WindowOffsets::size()).map_err(io::Error::other)?,
                );
            }
            // row_offsets keeps its own index: 16 * 128 a layer, allocated in the same order.
            for _ in 0..16 {
                for _ in 0..128 {
                    row_offsets.push(HbmBuffer::alloc(device, 4).map_err(io::Error::other)?);
                }
            }
        }
        let zeros = vec![0u8; pages * PAGE_BYTES];
        let pairs = keys
            .iter_mut()
            .chain(values.iter_mut())
            .map(|buffer| {
                buffer
                    .slice_mut(0, ..)
                    .map(|slice| (zeros.as_slice(), slice))
            })
            .chain(block_keys.iter_mut().map(|buffer| {
                buffer
                    .slice_mut(0, ..)
                    .map(|slice| (&zeros[..pages * PAGE_KEY_BYTES], slice))
            }))
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        device.pdma.to_hbm(pairs).await.map_err(io::Error::other)?;
        let writer =
            |buffer: &HbmBuffer| buffer.alias(..).map(Mutex::new).map_err(io::Error::other);
        let writers = (0..ATTN_LAYERS)
            .map(|layer| {
                Ok([
                    writer(&keys[layer])?,
                    writer(&values[layer])?,
                    writer(&block_keys[layer])?,
                ])
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            keys,
            values,
            block_keys,
            writers,
            chunk_offsets,
            row_offsets,
            window_offsets,
            pages: pool,
            tables: vec![PageTable::default(); slots],
            sink_offset,
            block_key_sink_offset: ((pages - 1) * PAGE_KEY_BYTES) as i32,
            prefixes: PrefixIndex::new(0),
            spare: Vec::new(),
        })
    }

    /// Takes pages until `slot` holds positions `0..positions`. Before giving up for lack of free
    /// pages it evicts prefix entries, least recently used first, each state to the spares, until
    /// the slot's request fits or the index is empty.
    pub fn reserve(&mut self, slot: usize, positions: usize) -> io::Result<()> {
        let Self {
            pages,
            tables,
            prefixes,
            spare,
            ..
        } = self;
        let table = tables.get_mut(slot).ok_or_else(|| invalid("slot out of range"))?;
        let need = positions
            .div_ceil(PAGE_TOKENS)
            .saturating_sub(table.pages().len());
        while need > pages.free() {
            let Some(state) = prefixes.evict(pages) else {
                break;
            };
            spare.push(state);
        }
        table.reserve(pages, positions).map_err(|error| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "Qwen4 KV pool full: slot {slot} cannot reserve through position {positions}: {error}"
                ),
            )
        })
    }

    /// The prefix index takes `saves` states: its limit is their count and they are all spare.
    pub fn set_saves(&mut self, saves: Vec<SavedState>) {
        self.prefixes = PrefixIndex::new(saves.len());
        self.spare = saves;
    }

    /// Whether the prefix index holds saves: its limit is above 0.
    pub fn has_saves(&self) -> bool {
        self.prefixes.limit() > 0
    }

    /// Whether a stored entry starts with `tokens` (or is them).
    pub fn covers(&self, tokens: &[i64]) -> bool {
        self.prefixes.covers(tokens)
    }

    /// Whether a stored entry has exactly `tokens`.
    pub fn holds(&self, tokens: &[i64]) -> bool {
        self.prefixes.holds(tokens)
    }

    /// The longest common beginning of `tokens` and any stored entry, rounded down to a multiple
    /// of 128; 0 when none.
    pub fn shared(&self, tokens: &[i64]) -> usize {
        self.prefixes.shared(tokens)
    }

    /// Restores the longest stored prefix of `tokens` into `slot`'s empty table: the entry's pages
    /// become the table's first logical pages, every delta copies the entry's state in one finish,
    /// and the token count, context and conv come back. `None` when no entry is a strict prefix of
    /// `tokens`, which changes nothing.
    pub async fn restore_prefix(
        &mut self,
        device: &mut Device,
        slot: usize,
        tokens: &[i64],
        deltas: &mut [GdnSequence],
    ) -> io::Result<Option<(usize, [i64; 2], Vec<Vec<f32>>)>> {
        let Some((count, pages, state)) = self.prefixes.find(tokens) else {
            return Ok(None);
        };
        let table = self
            .tables
            .get_mut(slot)
            .ok_or_else(|| invalid("slot out of range"))?;
        table.adopt(&mut self.pages, pages)?;
        let mut work: Vec<super::qwen4_arena::Pending> = Vec::with_capacity(deltas.len());
        for (target, source) in deltas.iter_mut().zip(&state.deltas) {
            work.push(target.submit_copy_from(device, source)?);
        }
        super::qwen4_arena::finish(device, work, &[]).await?;
        Ok(Some((count, state.context, state.conv.clone())))
    }

    /// A state for a prefix to be saved into: a spare, else the least recently used entry's, else
    /// `None` when there is no prefix and no spare.
    pub fn take_save(&mut self) -> Option<SavedState> {
        if let Some(state) = self.spare.pop() {
            return Some(state);
        }
        self.prefixes.evict(&mut self.pages)
    }

    /// A state back for reuse.
    pub fn give_save(&mut self, state: SavedState) {
        self.spare.push(state);
    }

    /// Stores `state` under `tokens`, retaining the slot's first `tokens.len() / 16` pages. The
    /// state a displaced entry held goes back to the spares; so does `state` on an error.
    pub fn store_prefix(
        &mut self,
        slot: usize,
        tokens: &[i64],
        state: SavedState,
    ) -> io::Result<()> {
        let Self {
            pages,
            prefixes,
            spare,
            tables,
            ..
        } = self;
        let Some(table) = tables.get(slot) else {
            spare.push(state);
            return Err(invalid("slot out of range"));
        };
        let need = tokens.len() / PAGE_TOKENS;
        if tokens.is_empty() || tokens.len() % CHUNK != 0 || table.pages().len() < need {
            spare.push(state);
            return Err(invalid(
                "prefix tokens are not a nonzero multiple of 128 within the slot's pages",
            ));
        }
        // Validated above, so `insert` cannot refuse.
        let displaced = prefixes
            .insert(pages, tokens, &table.pages()[..need], state)
            .expect("store_prefix validated the tokens");
        if let Some(state) = displaced {
            spare.push(state);
        }
        Ok(())
    }

    /// Returns every page `slot` holds to the shared free list.
    pub fn release(&mut self, slot: usize) -> io::Result<()> {
        let Self { pages, tables, .. } = self;
        tables
            .get_mut(slot)
            .ok_or_else(|| invalid("slot out of range"))?
            .release(pages);
        Ok(())
    }

    /// Usable physical pages, excluding the sink.
    pub fn pages(&self) -> usize {
        self.pages.pages()
    }

    /// Usable physical pages not held by a slot.
    pub fn free(&self) -> usize {
        self.pages.free()
    }

    /// A layer's FP8 key pool.
    pub fn key_pool(&self, layer: usize) -> io::Result<&HbmBuffer> {
        self.keys
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))
    }

    /// A layer's FP8 value pool.
    pub fn value_pool(&self, layer: usize) -> io::Result<&HbmBuffer> {
        self.values
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))
    }

    /// A layer's BF16 block-key pool.
    pub fn block_key_pool(&self, layer: usize) -> io::Result<&HbmBuffer> {
        self.block_keys
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))
    }

    /// A layer's key and value pools, to write in a launch submitted while the guards are held.
    pub(crate) fn cache_writers(
        &self,
        layer: usize,
    ) -> io::Result<(MutexGuard<'_, HbmBuffer>, MutexGuard<'_, HbmBuffer>)> {
        let [keys, values, _] =
            (self.writers.get(layer)).ok_or_else(|| invalid("layer out of range"))?;
        Ok((
            keys.lock().unwrap_or_else(PoisonError::into_inner),
            values.lock().unwrap_or_else(PoisonError::into_inner),
        ))
    }

    /// A layer's block-key pool, to write in a launch submitted while the guard is held.
    pub fn block_key_writer(&self, layer: usize) -> io::Result<MutexGuard<'_, HbmBuffer>> {
        let [_, _, keys] =
            (self.writers.get(layer)).ok_or_else(|| invalid("layer out of range"))?;
        Ok(keys.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The key/value pool's zeroed sink byte offset, shared by every layer.
    pub fn sink_offset(&self) -> i32 {
        self.sink_offset
    }

    /// The block-key pool's sink byte offset, shared by every layer.
    pub fn block_key_sink_offset(&self) -> i32 {
        self.block_key_sink_offset
    }

    /// The eight block-key page offsets of a 128-row chunk at 16-row-aligned `start`.
    pub fn block_key_chunk_offsets(&self, slot: usize, start: usize) -> io::Result<Vec<i32>> {
        let table = self.table(slot)?;
        if start % PAGE_TOKENS != 0
            || start
                .checked_add(128)
                .is_none_or(|end| end > table.capacity())
        {
            return Err(invalid("block-key chunk start out of range"));
        }
        Ok((0..8)
            .map(|page| table.block_key_offset(start / QSA_BLOCK + page * PAGE_BLOCKS))
            .collect())
    }

    /// A slot's page table.
    pub fn table(&self, slot: usize) -> io::Result<&PageTable> {
        self.tables
            .get(slot)
            .ok_or_else(|| invalid("slot out of range"))
    }

    /// The offsets [`Self::submit_commit_chunk`] and [`Self::submit_gather_window`] write for the chunk at `start`,
    /// into the same control buffers, for the kernel that does both.
    pub(crate) async fn chunk_and_window_offsets(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        start: usize,
        place: usize,
    ) -> io::Result<(PageOffsets, WindowOffsets)> {
        let table = self.table(slot)?;
        if start % PAGE_TOKENS != 0
            || start
                .checked_add(128)
                .is_none_or(|end| end > table.capacity())
        {
            return Err(invalid("cache chunk start out of range"));
        }
        let chunk = (0..8)
            .map(|page| table.page_offset(start / PAGE_TOKENS + page))
            .collect::<Vec<_>>();
        let window = (0..WindowPages::SIZE)
            .map(|page| {
                table
                    .pages()
                    .get(page)
                    .map_or(self.sink_offset, |_| table.page_offset(page))
            })
            .collect::<Vec<_>>();
        let control = layer * BATCH_CHUNKS + place;
        write_i32(device, &self.chunk_offsets[control], &chunk).await?;
        write_i32(device, &self.window_offsets[control], &window).await?;
        Ok((
            super::qwen4_arena::tensor(&self.chunk_offsets[control])?,
            super::qwen4_arena::tensor(&self.window_offsets[control])?,
        ))
    }

    /// Submits a commit of the staged 128-row chunk at 16-row-aligned `start` of `slot` in `layer`.
    /// Only the eight page offsets cross from the host; the launch reads `keys` and `values`.
    /// `place` (0 to `BATCH_CHUNKS - 1`) picks the control buffer: one per chunk of a batch, so two
    /// runs at the same start do not overwrite each other's offsets before the queued launches read them.
    pub async fn submit_commit_chunk(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        start: usize,
        place: usize,
        keys: &CacheChunk,
        values: &CacheChunk,
    ) -> io::Result<super::qwen4_arena::Pending> {
        let table = self.table(slot)?;
        if start % PAGE_TOKENS != 0
            || start
                .checked_add(128)
                .is_none_or(|end| end > table.capacity())
        {
            return Err(invalid("cache chunk start out of range"));
        }
        let offsets = (0..8)
            .map(|page| table.page_offset(start / PAGE_TOKENS + page))
            .collect::<Vec<_>>();
        let control = layer * BATCH_CHUNKS + place;
        write_i32(device, &self.chunk_offsets[control], &offsets).await?;
        let offsets: PageOffsets = super::qwen4_arena::tensor(&self.chunk_offsets[control])?;
        let (mut key_pool, mut value_pool) = self.cache_writers(layer)?;
        Ok(super::qwen4_arena::pending(
            launch(
                commit_chunk,
                (
                    &mut *device,
                    keys,
                    values,
                    &offsets,
                    &mut *key_pool,
                    &mut *value_pool,
                ),
            )
            .submit(),
        ))
    }

    /// Submits a gather of `slot`'s first 2,048 positions in `layer` into the reused BF16 windows.
    /// Logical pages the slot does not hold read the zeroed sink. `place` (0 to `BATCH_CHUNKS - 1`)
    /// picks the control buffer as in [`Self::submit_commit_chunk`].
    pub async fn submit_gather_window(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        start: usize,
        place: usize,
        keys: &mut Cache,
        values: &mut Cache,
    ) -> io::Result<super::qwen4_arena::Pending> {
        let (key_pool, value_pool) = (self.key_pool(layer)?, self.value_pool(layer)?);
        let table = self.table(slot)?;
        let offsets = (0..WindowPages::SIZE)
            .map(|page| {
                table
                    .pages()
                    .get(page)
                    .map_or(self.sink_offset, |_| table.page_offset(page))
            })
            .collect::<Vec<_>>();
        let control = layer * BATCH_CHUNKS + place;
        write_i32(device, &self.window_offsets[control], &offsets).await?;
        let offsets: WindowOffsets = super::qwen4_arena::tensor(&self.window_offsets[control])?;
        Ok(super::qwen4_arena::pending(
            launch(
                gather_window,
                (&mut *device, key_pool, value_pool, &offsets, keys, values),
            )
            .submit(),
        ))
    }

    /// Submits a commit of the staged key and value row at `position` of `slot` in `layer`.
    /// Only the token offset crosses from the host; the launch reads `key` and `value`.
    pub async fn submit_commit_row(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        position: usize,
        key: &Row,
        value: &Row,
    ) -> io::Result<super::qwen4_arena::Pending> {
        let table = self.table(slot)?;
        if position >= table.capacity() {
            return Err(invalid("row position out of range"));
        }
        let offset_value = [table.token_offset(position)];
        let control = (layer * 16 + (position / 128) % 16) * 128 + position % 128;
        write_i32(device, &self.row_offsets[control], &offset_value).await?;
        self.submit_commit_row_at(device, layer, &self.row_offsets[control], key, value)
    }

    /// [`Self::submit_commit_row`] with the token's byte offset already in `offset` on the device:
    /// every layer's pool has the same layout, so a token's layers share one upload.
    pub fn submit_commit_row_at(
        &self,
        device: &mut Device,
        layer: usize,
        offset: &HbmBuffer,
        key: &Row,
        value: &Row,
    ) -> io::Result<super::qwen4_arena::Pending> {
        let offset: RowOffset = super::qwen4_arena::tensor(offset)?;
        let (mut key_pool, mut value_pool) = self.cache_writers(layer)?;
        Ok(super::qwen4_arena::pending(
            launch(
                commit_row,
                (
                    &mut *device,
                    key,
                    value,
                    &offset,
                    &mut *key_pool,
                    &mut *value_pool,
                ),
            )
            .submit(),
        ))
    }

    /// [`super::qwen4_index4::index_commit4`] on `layer`'s pools.
    pub fn submit_index_commit4(
        &self,
        device: &mut Device,
        layer: usize,
        norms: (
            &super::qwen4_indexer::NormRows<super::qwen4_indexer::Ih>,
            &super::qwen4_indexer::NormRows<super::qwen4_indexer::Kh>,
        ),
        users: Vec<super::qwen4_index4::User>,
    ) -> io::Result<super::qwen4_arena::Pending> {
        let (mut key_pool, mut value_pool) = self.cache_writers(layer)?;
        let mut block_key_pool = self.block_key_writer(layer)?;
        super::qwen4_index4::submit(device, norms, (&mut *block_key_pool, &mut *key_pool, &mut *value_pool), users)
    }

    /// [`super::qwen4_index16::index_commit16`] on `layer`'s pools.
    pub fn submit_index_commit16(
        &self,
        device: &mut Device,
        layer: usize,
        norms: (
            &super::qwen4_indexer::NormRows<super::qwen4_indexer::Ih>,
            &super::qwen4_indexer::NormRows<super::qwen4_indexer::Kh>,
        ),
        positions: &super::qwen4_index16::Positions,
        rows: (&HbmBuffer, &HbmBuffer, &HbmBuffer),
        slots: &[&super::qwen4_indexer::IndexSlot],
    ) -> io::Result<super::qwen4_arena::Pending> {
        let (mut key_pool, mut value_pool) = self.cache_writers(layer)?;
        let mut block_key_pool = self.block_key_writer(layer)?;
        let pools = (&mut *block_key_pool, &mut *key_pool, &mut *value_pool);
        super::qwen4_index16::submit(device, norms, pools, positions, rows, slots)
    }

    /// Commits a 128-row chunk starting at 16-row-aligned `start` of `slot` in `layer`.
    pub async fn commit_chunk(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        start: usize,
        keys: Vec<bf16>,
        values: Vec<bf16>,
    ) -> io::Result<()> {
        let (key_pool, value_pool) = (self.key_pool(layer)?, self.value_pool(layer)?);
        let table = self.table(slot)?;
        if start % PAGE_TOKENS != 0
            || start
                .checked_add(128)
                .is_none_or(|end| end > table.capacity())
            || keys.len() != CHUNK_VALUES
            || values.len() != CHUNK_VALUES
        {
            return Err(invalid("cache chunk, start or row count out of range"));
        }
        let offsets = (0..8)
            .map(|page| table.page_offset(start / PAGE_TOKENS + page))
            .collect();
        let keys = upload::<bf16, m![ChunkRows, Kv, D]>(device, keys).await?;
        let values = upload::<bf16, m![ChunkRows, Kv, D]>(device, values).await?;
        let offsets = upload::<i32, m![ChunkPages]>(device, offsets).await?;
        let mut key_pool = key_pool.alias(..).map_err(io::Error::other)?;
        let mut value_pool = value_pool.alias(..).map_err(io::Error::other)?;
        launch(
            commit_chunk,
            (
                &mut *device,
                &keys,
                &values,
                &offsets,
                &mut key_pool,
                &mut value_pool,
            ),
        )
        .await
        .map_err(io::Error::other)
    }

    /// Commits `rows.len()` rows, where each `(slot, position)` names its destination token.
    pub async fn commit_rows(
        &self,
        device: &mut Device,
        layer: usize,
        rows: &[(usize, usize)],
        mut keys: Vec<bf16>,
        mut values: Vec<bf16>,
    ) -> io::Result<()> {
        let (key_pool, value_pool) = (self.key_pool(layer)?, self.value_pool(layer)?);
        if rows.is_empty()
            || rows.len() > ROW_BATCH
            || keys.len() != rows.len() * TOKEN_VALUES
            || values.len() != rows.len() * TOKEN_VALUES
        {
            return Err(invalid("row count or row data out of range"));
        }
        let mut offsets = Vec::with_capacity(rows.len());
        for &(slot, position) in rows {
            let table = self.table(slot)?;
            if position >= table.capacity() {
                return Err(invalid("row position out of range"));
            }
            offsets.push(table.token_offset(position));
        }
        keys.resize(ROW_BATCH * TOKEN_VALUES, bf16::from_bits(0));
        values.resize(ROW_BATCH * TOKEN_VALUES, bf16::from_bits(0));
        offsets.resize(ROW_BATCH, self.sink_offset);
        let keys = upload::<bf16, m![DecodeRows, Kv, D]>(device, keys).await?;
        let values = upload::<bf16, m![DecodeRows, Kv, D]>(device, values).await?;
        let offsets = upload::<i32, m![DecodeRows]>(device, offsets).await?;
        let mut key_pool = key_pool.alias(..).map_err(io::Error::other)?;
        let mut value_pool = value_pool.alias(..).map_err(io::Error::other)?;
        launch(
            commit_rows,
            (
                &mut *device,
                &keys,
                &values,
                &offsets,
                &mut key_pool,
                &mut value_pool,
            ),
        )
        .await
        .map_err(io::Error::other)
    }

    /// Downloads the slot's first `blocks` block keys of `layer` for `QWEN4_INDEX_CHECK`.
    pub async fn read_block_keys(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        blocks: usize,
    ) -> io::Result<Vec<bf16>> {
        use super::qwen4_kvpool::BLOCK_KEY_BYTES;
        let pool = self.block_key_pool(layer)?;
        let table = self.table(slot)?;
        if blocks * QSA_BLOCK > table.capacity() {
            return Err(invalid("block-key read-back range out of range"));
        }
        if blocks == 0 {
            return Ok(Vec::new());
        }
        let offsets: Vec<i32> = (0..blocks)
            .map(|block| table.block_key_offset(block))
            .collect();
        let aliases = offsets
            .iter()
            .map(|&offset| {
                let at = offset as usize;
                pool.alias(at..at + BLOCK_KEY_BYTES)
                    .map_err(io::Error::other)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut host = vec![0u8; blocks * BLOCK_KEY_BYTES];
        let pairs = aliases
            .iter()
            .zip(host.chunks_exact_mut(BLOCK_KEY_BYTES))
            .map(|(buffer, bytes)| buffer.slice(0, ..).map(|slice| (slice, bytes)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
        Ok(host
            .chunks_exact(2)
            .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
            .collect())
    }

    /// Downloads `slot`'s keys and values at positions `from..to` of `layer`, decoded to FP32.
    pub async fn read_back(
        &self,
        device: &mut Device,
        layer: usize,
        slot: usize,
        from: usize,
        to: usize,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let (key_pool, value_pool) = (self.key_pool(layer)?, self.value_pool(layer)?);
        let table = self.table(slot)?;
        if from > to || to > table.capacity() {
            return Err(invalid("read-back range out of range"));
        }
        let offsets: Vec<i32> = (from..to).map(|at| table.token_offset(at)).collect();
        let keys = Self::download(device, key_pool, &offsets).await?;
        let values = Self::download(device, value_pool, &offsets).await?;
        let decode = |bytes: Vec<u8>| {
            bytes
                .into_iter()
                .map(|byte| <f8e4m3 as Scalar>::load(&[byte], 0).to_f32())
                .collect()
        };
        Ok((decode(keys), decode(values)))
    }

    async fn download(
        device: &mut Device,
        buffer: &HbmBuffer,
        offsets: &[i32],
    ) -> io::Result<Vec<u8>> {
        if offsets.is_empty() {
            return Ok(Vec::new());
        }
        let aliases = offsets
            .iter()
            .map(|&offset| {
                let at = offset as usize;
                buffer.alias(at..at + TOKEN_BYTES).map_err(io::Error::other)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut host = vec![0u8; offsets.len() * TOKEN_BYTES];
        let pairs = aliases
            .iter()
            .zip(host.chunks_exact_mut(TOKEN_BYTES))
            .map(|(buffer, bytes)| buffer.slice(0, ..).map(|slice| (slice, bytes)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
        Ok(host)
    }
}
