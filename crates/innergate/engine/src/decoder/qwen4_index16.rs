//! [`super::qwen4_index4::index_commit4`] for SIXTEEN users in one launch (innergate). A decode
//! step launches [`index_commit4`] four times a layer for sixteen users; the chip idles ~9 us
//! before each launch and every transfer costs ~0.4 us however small. The sixteen users' inputs
//! lie side by side here: the packed projection (a user's row: 1,024 bytes of q, 256 of the raw
//! key, 768 unused), the angles (q_cos, q_sin, k_cos, k_sin), the key and value rows. The query
//! heads of all sixteen users sit on slices `m![U16, Ih]` padded to 256 and the pooled keys and
//! commit rows on slices `m![U16]` padded to 256, so one `norm_rotate_views`, one `to_f32`, one
//! `pool4` and one `convert` serve all sixteen. Per user remain the ring store and load (the
//! rings stay separate buffers), and the query store; one
//! scatter a pool writes every user's row at its own offset. Every value is computed by the same operations in the
//! same order as [`super::qwen4_index4::index_commit4`].

use super::qwen4_attn::{D, Kv, Row};
use super::qwen4_indexer::{
    Angles, Block, BlockKeyOffset, Chip, Cl, Full, HeadsS, Hd, Ih, IndexQuery, Kh, NormRows, One,
    QueryRow, RawBlocks, RawKeyRing, RawKeyRow, RingSlot, Rot, pool4, to_f32, norm_rotate_views,
};
use super::qwen4_kvcommit::{RowOffset, convert};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{launch, HbmBuffer};
use std::io;

axes![
    U16 = 16,
    // The projected row's two halves of 512 values: q `[Ih, Hd]`, then the raw key and unused.
    RowHalf = 2,
    // The angle row's chunks of `Rot` values: 4 q_cos, 4 q_sin, k_cos, k_sin.
    AngleChunks = 10
];

/// One commit row's elements, as [`super::qwen4_kvcommit::commit_row`] holds them.
type Token = m![Kv, D];
/// One commit row in DM for one user of the side-by-side rows.
type RowLocal<T> = DmTensor<T, Chip, Cl, KSl16, Token>;

/// The sixteen users' packed index projection: a user's row is 1,024 bytes of q (`[Ih, Hd]`) and
/// 256 bytes of the raw key plus 768 unused, as two halves of 512 values (2,048 bytes a row). The
/// q half is `RowHalf` 0, the raw key `RowHalf` 1's first `[Hd]` (the ranges
/// [`super::qwen4_index4::User::new`] shows).
pub type Projected16 = HbmTensor<bf16, Chip, m![U16, RowHalf, Ih, Hd]>;
/// The sixteen users' angle rows of 1,280 bytes: q_cos and q_sin for each of four heads, all four the same, then the
/// block start's k_cos and k_sin.
pub type Angles16 = HbmTensor<f32, Chip, m![U16, AngleChunks, Rot]>;
/// The sixteen users' key (or value) rows: one [`Row`] each, side by side (1,024 bytes a row).
pub type Rows16 = HbmTensor<bf16, Chip, m![U16, Kv, D]>;

/// The sixteen users' ring slots in one word, two bits each, user 0 lowest: a core read stalls the launch ~3 us.
pub type RingSlots = HbmTensor<i32, Chip, m![One]>;
/// A byte offset into a pool for each of the sixteen users.
pub type Offsets16 = HbmTensor<i32, Chip, m![U16]>;

/// The sixteen users' query heads: `U16` users by `Ih` heads, 64 live slices padded to 256.
type QSl16 = Full<m![U16, Ih]>;
/// One user of the pooled keys and the commit rows: `U16` live slices padded to 256.
type KSl16 = Full<m![U16]>;
/// A user's query slices, written (`#{!}`: the other users' slices are not reached).
type QSlW16 = m![Ih #{!} 64 # 256];
/// A user's query slices, read.
type QSlR16 = m![Ih # 64 # 256];
/// A user of the key slices, written.
type KSlW16 = m![1 #{!} U16 # 256];
/// A user of the key slices, read.
type KSlR16 = m![1 # U16 # 256];

/// User `u`'s query from its slices into its output, as [`super::qwen4_index4::index_commit4`]
/// stores it.
fn store_query_u(device: &mut Device, u: usize, out: &HeadsS<f32, QSl16>, query: &mut IndexQuery) {
    out.view()
        .slice_tile::<m![U16], 1, QSlR16>(u)
        .to_hbm_view(&mut device.tdma, query.view_mut());
}

/// User `u`'s raw key from its slice of the side-by-side raw keys into its ring at `slot`, before the ring is loaded
/// (as in [`super::qwen4_indexer::index_prep_row`]).
fn store_raw_ring_u(device: &mut Device, u: usize, raw: &HeadsS<bf16, KSl16>, slot: usize, ring: &mut RawKeyRing) {
    raw.view().slice_tile::<m![U16], 1, KSlR16>(u).to_hbm_view(
        &mut device.tdma,
        ring.view_mut().tile::<m![Block], 1, m![1 #{!} Block, Hd]>(slot),
    );
}

/// User `u`'s ring into its slice of the side-by-side raw blocks, after its store (the store
/// must be visible: store all, then load all, as [`super::qwen4_index4::index_commit4`] has it).
fn load_ring_u(device: &mut Device, u: usize, ring: &RawKeyRing, raw16: &mut RawBlocks<U16>) {
    // SAFETY: the ring's four rows are one block's raw keys in slot order.
    let raw: HbmTensorView<'_, bf16, Chip, m![One, Block, Hd]> = unsafe { ring.view().reshape() };
    raw.to_dm_view(
        &mut device.tdma,
        raw16.view_mut().slice_tile::<m![U16], 1, KSlW16>(u),
    );
}

/// The four users of one group of [`index_commit16`], per-user operands as
/// [`super::qwen4_index4::index_commit4`] takes them.
type Four<T> = (T, T, T, T);
/// Sixteen users' operands as four groups of four, as [`index_commit16`] takes them.
type Sixteen<T> = (Four<T>, Four<T>, Four<T>, Four<T>);

/// [`super::qwen4_indexer::index_prep_row`] and [`super::qwen4_kvcommit::commit_row`] for sixteen
/// users in one launch, the users side by side. The query heads of every user sit on slices
/// `m![U16, Ih]` padded to 256 and the pooled keys and commit rows on slices `m![U16]` padded to
/// 256, so one `norm_rotate_views`, one `to_f32`, one `pool4` and one `convert` serve all
/// sixteen. The q, the raw keys, the angles, the key rows and the value rows of all sixteen users
/// lie side by side and load in one transfer each; the two norm weights load once and broadcast
/// to every user's slices. Per user remain the ring store and load and the query store.
/// Every value is
/// computed by the same operations in the same order as [`super::qwen4_index4::index_commit4`]:
/// the norm, the pooling and the conversion are per slice (per user head, per user block, per
/// row), and batching only changes which slice holds a user's data and how many transfers move
/// it.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_commit16(
    device: &mut Device,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    block_key_pool: &mut HbmBuffer,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
    projected: &Projected16,
    angles: &Angles16,
    keys: &Rows16,
    values: &Rows16,
    ring_slots: &RingSlots,
    ring: Sixteen<&mut RawKeyRing>,
    block_key_offsets: &Offsets16,
    query: Sixteen<&mut IndexQuery>,
    token_offsets: &Offsets16,
) {
    // The commit rows on slices m![U16]: their loads depend on nothing of the index part, so
    // they run under the passes below.
    let mut keys4: RowLocal<bf16> = DmTensor::new();
    let mut values4: RowLocal<bf16> = DmTensor::new();
    keys.view().to_dm_view(&mut device.tdma, keys4.view_mut());
    values.view().to_dm_view(&mut device.tdma, values4.view_mut());

    // The raw keys of all sixteen in one transfer (the raw key is `RowHalf` 1's first `[Hd]`),
    // independent of the index part, so the load runs under the passes below.
    let mut raw_dm: HeadsS<bf16, KSl16> = DmTensor::new();
    projected
        .view()
        .tile::<m![RowHalf], 1, m![U16, RowHalf = 1 # RowHalf, Ih, Hd]>(1)
        .tile::<m![Ih], 1, m![U16, RowHalf = 1 # RowHalf, Ih = 1 # Ih, Hd]>(0)
        .to_dm_view(&mut device.tdma, raw_dm.view_mut());

    // The queries: the sixteen users' 4 heads on slices m![U16, Ih], one norm and rotation for
    // all. A user's four heads turn by the same angles (the engine writes them four times), so
    // the first head's are broadcast to all four.
    let angles_view = angles.view();
    let mut q_all: HeadsS<bf16, QSl16> = DmTensor::new();
    let mut qc: DmTensor<f32, Chip, Cl, QSl16, m![Rot]> = DmTensor::new();
    let mut qs: DmTensor<f32, Chip, Cl, QSl16, m![Rot]> = DmTensor::new();
    projected
        .view()
        .tile::<m![RowHalf], 1, m![U16, RowHalf = 1 # RowHalf, Ih, Hd]>(0)
        .to_dm_view(&mut device.tdma, q_all.view_mut());
    angles_view
        .tile::<m![AngleChunks], 1, m![U16, AngleChunks = 1 # AngleChunks, Rot]>(0)
        .to_dm_view(&mut device.tdma, qc.view_mut());
    angles_view
        .tile::<m![AngleChunks], 1, m![U16, AngleChunks = 1 # AngleChunks, Rot]>(4)
        .to_dm_view(&mut device.tdma, qs.view_mut());
    // The query norm weights, broadcast to every user's slices by this load.
    let qw: HeadsS<f32, QSl16> = q_norm.to_dm(&mut device.tdma);
    let qh = norm_rotate_views(device, q_all.view(), &qw, qc.view(), qs.view());
    let out = to_f32(device, &qh);
    store_query_u(device, 0, &out, query.0.0);
    store_query_u(device, 1, &out, query.0.1);
    store_query_u(device, 2, &out, query.0.2);
    store_query_u(device, 3, &out, query.0.3);
    store_query_u(device, 4, &out, query.1.0);
    store_query_u(device, 5, &out, query.1.1);
    store_query_u(device, 6, &out, query.1.2);
    store_query_u(device, 7, &out, query.1.3);
    store_query_u(device, 8, &out, query.2.0);
    store_query_u(device, 9, &out, query.2.1);
    store_query_u(device, 10, &out, query.2.2);
    store_query_u(device, 11, &out, query.2.3);
    store_query_u(device, 12, &out, query.3.0);
    store_query_u(device, 13, &out, query.3.1);
    store_query_u(device, 14, &out, query.3.2);
    store_query_u(device, 15, &out, query.3.3);


    // The raw keys into their rings first, as index_prep_row stores before it loads: every
    // store precedes every ring load, so each ring load sees its user's store.
    let slots = ring_slots.view().to_spm(&mut device.tdma) as u32 as usize;
    store_raw_ring_u(device, 0, &raw_dm, slots / 1 % 4, ring.0.0);
    store_raw_ring_u(device, 1, &raw_dm, slots / 4 % 4, ring.0.1);
    store_raw_ring_u(device, 2, &raw_dm, slots / 16 % 4, ring.0.2);
    store_raw_ring_u(device, 3, &raw_dm, slots / 64 % 4, ring.0.3);
    store_raw_ring_u(device, 4, &raw_dm, slots / 256 % 4, ring.1.0);
    store_raw_ring_u(device, 5, &raw_dm, slots / 1024 % 4, ring.1.1);
    store_raw_ring_u(device, 6, &raw_dm, slots / 4096 % 4, ring.1.2);
    store_raw_ring_u(device, 7, &raw_dm, slots / 16384 % 4, ring.1.3);
    store_raw_ring_u(device, 8, &raw_dm, slots / 65536 % 4, ring.2.0);
    store_raw_ring_u(device, 9, &raw_dm, slots / 262144 % 4, ring.2.1);
    store_raw_ring_u(device, 10, &raw_dm, slots / 1048576 % 4, ring.2.2);
    store_raw_ring_u(device, 11, &raw_dm, slots / 4194304 % 4, ring.2.3);
    store_raw_ring_u(device, 12, &raw_dm, slots / 16777216 % 4, ring.3.0);
    store_raw_ring_u(device, 13, &raw_dm, slots / 67108864 % 4, ring.3.1);
    store_raw_ring_u(device, 14, &raw_dm, slots / 268435456 % 4, ring.3.2);
    store_raw_ring_u(device, 15, &raw_dm, slots / 1073741824 % 4, ring.3.3);

    // The rings on slices m![U16], one pool and one key norm and rotation for all sixteen.
    let mut raw16: RawBlocks<U16> = DmTensor::new();
    load_ring_u(device, 0, ring.0.0, &mut raw16);
    load_ring_u(device, 1, ring.0.1, &mut raw16);
    load_ring_u(device, 2, ring.0.2, &mut raw16);
    load_ring_u(device, 3, ring.0.3, &mut raw16);
    load_ring_u(device, 4, ring.1.0, &mut raw16);
    load_ring_u(device, 5, ring.1.1, &mut raw16);
    load_ring_u(device, 6, ring.1.2, &mut raw16);
    load_ring_u(device, 7, ring.1.3, &mut raw16);
    load_ring_u(device, 8, ring.2.0, &mut raw16);
    load_ring_u(device, 9, ring.2.1, &mut raw16);
    load_ring_u(device, 10, ring.2.2, &mut raw16);
    load_ring_u(device, 11, ring.2.3, &mut raw16);
    load_ring_u(device, 12, ring.3.0, &mut raw16);
    load_ring_u(device, 13, ring.3.1, &mut raw16);
    load_ring_u(device, 14, ring.3.2, &mut raw16);
    load_ring_u(device, 15, ring.3.3, &mut raw16);
    let pooled = pool4(device, &raw16);
    // The key norm weights, broadcast to every user's slice by this load.
    let kw: HeadsS<f32, KSl16> = k_norm.to_dm(&mut device.tdma);
    let mut kc: DmTensor<f32, Chip, Cl, KSl16, m![Rot]> = DmTensor::new();
    let mut ks: DmTensor<f32, Chip, Cl, KSl16, m![Rot]> = DmTensor::new();
    angles_view
        .tile::<m![AngleChunks], 1, m![U16, AngleChunks = 1 # AngleChunks, Rot]>(8)
        .to_dm_view(&mut device.tdma, kc.view_mut());
    angles_view
        .tile::<m![AngleChunks], 1, m![U16, AngleChunks = 1 # AngleChunks, Rot]>(9)
        .to_dm_view(&mut device.tdma, ks.view_mut());
    let block_keys = norm_rotate_views(device, pooled.view(), &kw, kc.view(), ks.view());
    // Users whose block is not complete share the sink's offset, which nothing reads.
    HbmTensorViewMut::<bf16, Chip, m![Hd]>::scatter_buffer(block_key_pool)
        .by_byte_offsets(block_key_offsets.view())
        .from_dm(&mut device.tdma, block_keys);

    // One conversion for all sixteen, then a scatter a pool.
    let keys4 = convert(device, keys4);
    let values4 = convert(device, values4);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(key_pool)
        .by_byte_offsets(token_offsets.view())
        .from_dm(&mut device.tdma, keys4);
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(value_pool)
        .by_byte_offsets(token_offsets.view())
        .from_dm(&mut device.tdma, values4);
}

/// Whether a decode step of 16 users takes [`index_commit16`] (`QWEN4_INDEX16=0`: four launches of `index_commit4`).
pub fn index16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::qwen4_index4::index4() && std::env::var("QWEN4_INDEX16").map_or(true, |v| v != "0"))
}

/// What [`index_commit16`] takes of a step's positions, the users side by side: written once a step, read by every
/// attention layer.
pub struct Positions {
    /// A row of 1,280 bytes a user; the engine's places are these rows.
    pub angles: HbmBuffer,
    ring_slots: HbmBuffer,
    block_key_offsets: HbmBuffer,
    token_offsets: HbmBuffer,
}

impl Positions {
    pub fn new(arena: &mut super::qwen4_arena::Arena) -> io::Result<Self> {
        Ok(Self {
            angles: arena.take(Angles16::size())?,
            ring_slots: arena.take(4)?,
            block_key_offsets: arena.take(Offsets16::size())?,
            token_offsets: arena.take(Offsets16::size())?,
        })
    }

    /// Each buffer but the angles with its bytes, from every user's ring slot, block key offset and token offset.
    pub fn parts(&self, controls: &[[i32; 3]; 16]) -> io::Result<Vec<(Vec<u8>, HbmBuffer)>> {
        let slots = controls.iter().enumerate().fold(0u32, |word, (u, c)| word | (c[0] as u32) << (2 * u));
        let column = |i: usize| controls.iter().flat_map(|c| c[i].to_le_bytes()).collect::<Vec<u8>>();
        let whole = |buffer: &HbmBuffer| buffer.alias(..).map_err(io::Error::other);
        Ok(vec![
            (slots.to_le_bytes().to_vec(), whole(&self.ring_slots)?),
            (column(1), whole(&self.block_key_offsets)?),
            (column(2), whole(&self.token_offsets)?),
        ])
    }
}

/// Submits [`index_commit16`] for the 16 users whose rows `projected`, `keys` and `values` begin with.
pub fn submit(
    device: &mut Device,
    (q_norm, k_norm): (&NormRows<Ih>, &NormRows<Kh>),
    (block_key_pool, key_pool, value_pool): (&mut HbmBuffer, &mut HbmBuffer, &mut HbmBuffer),
    positions: &Positions,
    (projected, keys, values): (&HbmBuffer, &HbmBuffer, &HbmBuffer),
    slots: &[&super::qwen4_indexer::IndexSlot],
) -> io::Result<super::qwen4_arena::Pending> {
    use super::qwen4_arena::tensor;
    let head = |buffer: &HbmBuffer, bytes: usize| buffer.alias(..bytes).map_err(io::Error::other);
    let rings = slots.iter().map(|slot| tensor(&slot.ring)).collect::<io::Result<Vec<RawKeyRing>>>()?;
    let queries = slots.iter().map(|slot| tensor(&head(&slot.query, IndexQuery::size())?));
    let queries = queries.collect::<io::Result<Vec<IndexQuery>>>()?;
    let sixteen = |_| io::Error::other("index_commit16 takes sixteen users");
    let mut rings: [RawKeyRing; 16] = rings.try_into().map_err(|v: Vec<_>| sixteen(v.len()))?;
    let mut queries: [IndexQuery; 16] = queries.try_into().map_err(|v: Vec<_>| sixteen(v.len()))?;
    macro_rules! fours {
        ($all:ident) => {{
            let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = &mut $all;
            ((a, b, c, d), (e, f, g, h), (i, j, k, l), (m, n, o, p))
        }};
    }
    let projected: Projected16 = tensor(&head(projected, Projected16::size())?)?;
    let keys: Rows16 = tensor(&head(keys, Rows16::size())?)?;
    let values: Rows16 = tensor(&head(values, Rows16::size())?)?;
    let angles: Angles16 = tensor(&positions.angles)?;
    let ring_slots: RingSlots = tensor(&positions.ring_slots)?;
    let block_key_offsets: Offsets16 = tensor(&positions.block_key_offsets)?;
    let token_offsets: Offsets16 = tensor(&positions.token_offsets)?;
    let args = (
        &mut *device,
        q_norm,
        k_norm,
        block_key_pool,
        key_pool,
        value_pool,
        &projected,
        &angles,
        &keys,
        &values,
        &ring_slots,
        fours!(rings),
        &block_key_offsets,
        fours!(queries),
        &token_offsets,
    );
    Ok(super::qwen4_arena::pending(launch(index_commit16, args).submit()))
}

/// One group of four users through [`super::qwen4_index4::index_commit4`], submitted as work not
/// yet awaited: the old path's launch for a group of [`index16_check`].
#[allow(clippy::too_many_arguments)]
fn old_group(
    device: &mut Device,
    q_norm: &NormRows<Ih>,
    k_norm: &NormRows<Kh>,
    block_key_pool: &mut HbmBuffer,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
    q: (&QueryRow, &QueryRow, &QueryRow, &QueryRow),
    raw_k: (&RawKeyRow, &RawKeyRow, &RawKeyRow, &RawKeyRow),
    q_cos: (&Angles<Ih>, &Angles<Ih>, &Angles<Ih>, &Angles<Ih>),
    q_sin: (&Angles<Ih>, &Angles<Ih>, &Angles<Ih>, &Angles<Ih>),
    k_cos: (&Angles<Kh>, &Angles<Kh>, &Angles<Kh>, &Angles<Kh>),
    k_sin: (&Angles<Kh>, &Angles<Kh>, &Angles<Kh>, &Angles<Kh>),
    ring_slot: (&RingSlot, &RingSlot, &RingSlot, &RingSlot),
    ring: (&mut RawKeyRing, &mut RawKeyRing, &mut RawKeyRing, &mut RawKeyRing),
    block_key_offset: (&BlockKeyOffset, &BlockKeyOffset, &BlockKeyOffset, &BlockKeyOffset),
    query: (&mut IndexQuery, &mut IndexQuery, &mut IndexQuery, &mut IndexQuery),
    keys: (&Row, &Row, &Row, &Row),
    values: (&Row, &Row, &Row, &Row),
    token_offset: (&RowOffset, &RowOffset, &RowOffset, &RowOffset),
) -> super::qwen4_arena::Pending {
    super::qwen4_arena::pending(
        launch(
            super::qwen4_index4::index_commit4,
            (
                device,
                q_norm,
                k_norm,
                block_key_pool,
                key_pool,
                value_pool,
                q,
                raw_k,
                q_cos,
                q_sin,
                k_cos,
                k_sin,
                ring_slot,
                ring,
                block_key_offset,
                query,
                keys,
                values,
                token_offset,
            ),
        )
        .submit(),
    )
}
/// The check's pools: one MB of a byte pattern each, for the block keys, the keys and the values.
const POOL: usize = 1 << 20;
/// The rounds of new rows the check runs.
const ROUNDS: usize = 5;
/// The sink bytes of an incomplete block's block key: one 256-byte region per user at the
/// block-key pool's end, so every write of a round lands somewhere distinct.
const BK_SINK: usize = POOL - 4096;

/// [`super::qwen4_index4::index_commit4`] (four launches for the sixteen users) against
/// [`index_commit16`] (one launch), on random inputs: two full sets of buffers with the same
/// contents (drawn once, uploaded twice), outputs and pools prefilled alike in both, five rounds
/// of new rows with the ring slot and the pool offsets one token on a round (user `u` at
/// position `t + u`, slot `position % 4`, a real block-key offset only where a block completes
/// and its own sink region otherwise). Both images launch once before anything counts, every
/// buffer is put back after it. After every round, in bits: all sixteen queries, all sixteen
/// rings and the whole of the three pools. Then a control that must be large: users 0 and 1
/// exchanged in `projected` before a launch, and then `n` rounds of the four old launches against
/// `n` of the new, twice alternating.
pub async fn index16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, tensor};
    use furiosa_opt_std::runtime::HostBuffer;
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    struct Rng(std::cell::Cell<u64>);
    impl Rng {
        fn unit(&self) -> f32 {
            let s = self.0.get();
            let s = s ^ (s << 13);
            let s = s ^ (s >> 7);
            let s = s ^ (s << 17);
            self.0.set(s);
            2.0 * ((s >> 40) as f32 / (1u64 << 24) as f32) - 1.0
        }
    }
    let rng = Rng(std::cell::Cell::new(0x51ed_2701_9e37_79b9));
    let unit = || rng.unit();
    let bf16v = |scale: f32| bf16::from_f32(scale * unit());
    let angle = || bf16::from_f32(unit()).to_f32();

    async fn up<D: MaterializableScalar, A: M>(
        device: &mut Device,
        values: Vec<D>,
    ) -> io::Result<HbmTensor<D, Chip, A>> {
        HostTensor::<D, A>::from_vec(values)
            .to_hbm::<Chip, A>(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn reup<D: MaterializableScalar, A: M>(
        device: &mut Device,
        values: Vec<D>,
        to: &mut HbmTensor<D, Chip, A>,
    ) -> io::Result<()> {
        HostTensor::<D, A>::from_vec(values)
            .to_hbm::<Chip, A>(&mut device.pdma)
            .output(to)
            .await
            .map_err(io::Error::other)
    }
    async fn filled(device: &mut Device, size: usize, byte: u8) -> io::Result<HbmBuffer> {
        let host = HostBuffer::from_vec(vec![byte; size]);
        host.slice(..)
            .map_err(io::Error::other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn filled_pattern(device: &mut Device, pattern: &[u8]) -> io::Result<HbmBuffer> {
        let host = HostBuffer::from_vec(pattern.to_vec());
        host.slice(..)
            .map_err(io::Error::other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn read_bytes(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<u8>> {
        let bytes = buffer
            .alias(..)
            .map_err(io::Error::other)?
            .to_host(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(bytes.to_vec())
    }

    // The shared weights: the two norms, FP32 `1 + w` in 0.5..1.5.
    let q_norm: NormRows<Ih> = up(
        device,
        (0..Ih::SIZE * Hd::SIZE).map(|_| 1.0 + 0.5 * unit()).collect(),
    )
    .await?;
    let k_norm: NormRows<Kh> =
        up(device, (0..Kh::SIZE * Hd::SIZE).map(|_| 1.0 + 0.5 * unit()).collect()).await?;

    // The ring prefills: one block of random BF16 per user, all different; the pools' prefill: a
    // byte pattern, never zero, so every written byte shows.
    let ring_vals: Vec<Vec<bf16>> = (0..16)
        .map(|_| (0..Block::SIZE * Hd::SIZE).map(|_| bf16v(1.0)).collect())
        .collect();
    let pattern: Vec<u8> = (0..POOL).map(|i| (i % 251) as u8).collect();

    // The old set: the per-user tensors [`super::qwen4_index4::index_commit4`] takes, four groups
    // of four users; the rings start as their prefills, the queries as 0xff bytes, so a value
    // that is not written shows as non-finite.
    let mut q_o_v: Vec<QueryRow> = Vec::new();
    let mut raw_k_o_v: Vec<RawKeyRow> = Vec::new();
    let mut q_cos_o_v: Vec<Angles<Ih>> = Vec::new();
    let mut q_sin_o_v: Vec<Angles<Ih>> = Vec::new();
    let mut k_cos_o_v: Vec<Angles<Kh>> = Vec::new();
    let mut k_sin_o_v: Vec<Angles<Kh>> = Vec::new();
    let mut keys_o_v: Vec<Row> = Vec::new();
    let mut values_o_v: Vec<Row> = Vec::new();
    let mut ring_slot_o_v: Vec<RingSlot> = Vec::new();
    let mut block_key_offset_o_v: Vec<BlockKeyOffset> = Vec::new();
    let mut token_offset_o_v: Vec<RowOffset> = Vec::new();
    let mut ring_o_v: Vec<RawKeyRing> = Vec::new();
    let mut query_o_v: Vec<IndexQuery> = Vec::new();
    // The new set: the side-by-side tensors [`index_commit16`] takes, and the same per-user
    // controls, rings and queries.
    let mut projected_n: Projected16 =
        up(device, vec![bf16::from_bits(0); 16 * 8 * 128]).await?;
    // The angle rows: one buffer, the sixteen users side by side (1,280 bytes a row).
    let mut angles_n: Angles16 = up(device, vec![0f32; 16 * 10 * Rot::SIZE]).await?;
    let mut keys_n: Rows16 = up(device, vec![bf16::from_bits(0); 16 * Kv::SIZE * D::SIZE]).await?;
    let mut values_n: Rows16 = up(device, vec![bf16::from_bits(0); 16 * Kv::SIZE * D::SIZE])
        .await?;
    let mut ring_n_v: Vec<RawKeyRing> = Vec::new();
    let mut query_n_v: Vec<IndexQuery> = Vec::new();
    for u in 0..16 {
        q_o_v.push(
            up::<bf16, m![Ih, Hd]>(device, vec![bf16::from_bits(0); Ih::SIZE * Hd::SIZE]).await?,
        );
        raw_k_o_v.push(
            up::<bf16, m![Hd]>(device, vec![bf16::from_bits(0); Hd::SIZE]).await?,
        );
        q_cos_o_v.push(
            up::<f32, m![Ih, Rot]>(device, vec![0.0; Ih::SIZE * Rot::SIZE]).await?,
        );
        q_sin_o_v.push(
            up::<f32, m![Ih, Rot]>(device, vec![0.0; Ih::SIZE * Rot::SIZE]).await?,
        );
        k_cos_o_v.push(
            up::<f32, m![Kh, Rot]>(device, vec![0.0; Kh::SIZE * Rot::SIZE]).await?,
        );
        k_sin_o_v.push(
            up::<f32, m![Kh, Rot]>(device, vec![0.0; Kh::SIZE * Rot::SIZE]).await?,
        );
        keys_o_v.push(
            up::<bf16, m![Kv, D]>(device, vec![bf16::from_bits(0); Kv::SIZE * D::SIZE]).await?,
        );
        values_o_v.push(
            up::<bf16, m![Kv, D]>(device, vec![bf16::from_bits(0); Kv::SIZE * D::SIZE]).await?,
        );
        ring_slot_o_v.push(up::<i32, m![One]>(device, vec![0]).await?);
        block_key_offset_o_v.push(up::<i32, m![One]>(device, vec![0]).await?);
        token_offset_o_v.push(up::<i32, m![1]>(device, vec![0]).await?);
        ring_o_v.push(up(device, ring_vals[u].clone()).await?);
        query_o_v.push(tensor(&filled(device, IndexQuery::size(), 0xff).await?)?);
        ring_n_v.push(up(device, ring_vals[u].clone()).await?);
        query_n_v.push(tensor(&filled(device, IndexQuery::size(), 0xff).await?)?);
    }
    let mut q_o: Vec<QueryRow> = q_o_v;
    let mut raw_k_o: Vec<RawKeyRow> = raw_k_o_v;
    let mut q_cos_o: Vec<Angles<Ih>> = q_cos_o_v;
    let mut q_sin_o: Vec<Angles<Ih>> = q_sin_o_v;
    let mut k_cos_o: Vec<Angles<Kh>> = k_cos_o_v;
    let mut k_sin_o: Vec<Angles<Kh>> = k_sin_o_v;
    let mut keys_o: Vec<Row> = keys_o_v;
    let mut values_o: Vec<Row> = values_o_v;
    let mut ring_slot_o: Vec<RingSlot> = ring_slot_o_v;
    let mut block_key_offset_o: Vec<BlockKeyOffset> = block_key_offset_o_v;
    let mut token_offset_o: Vec<RowOffset> = token_offset_o_v;
    let mut ring_slots_n: RingSlots = up(device, vec![0]).await?;
    let mut block_key_offsets_n: Offsets16 = up(device, vec![0; 16]).await?;
    let mut token_offsets_n: Offsets16 = up(device, vec![0; 16]).await?;
    let mut ring_o: [RawKeyRing; 16] =
        ring_o_v.try_into().map_err(|_| io::Error::other("ring_o"))?;
    let mut query_o: [IndexQuery; 16] =
        query_o_v.try_into().map_err(|_| io::Error::other("query_o"))?;
    let mut ring_n: [RawKeyRing; 16] =
        ring_n_v.try_into().map_err(|_| io::Error::other("ring_n"))?;
    let mut query_n: [IndexQuery; 16] =
        query_n_v.try_into().map_err(|_| io::Error::other("query_n"))?;
    let mut bk_o = filled_pattern(device, &pattern).await?;
    let mut kp_o = filled_pattern(device, &pattern).await?;
    let mut vp_o = filled_pattern(device, &pattern).await?;
    let mut bk_n = filled_pattern(device, &pattern).await?;
    let mut kp_n = filled_pattern(device, &pattern).await?;
    let mut vp_n = filled_pattern(device, &pattern).await?;

    /// The four old launches (a group of four users each), submitted and not awaited.
    macro_rules! old_run {
        () => {{
            let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                &mut ring_o;
            let [q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15] =
                &mut query_o;
            let mut work: Vec<Pending> = Vec::new();
            work.push(old_group(
                device,
                &q_norm,
                &k_norm,
                &mut bk_o,
                &mut kp_o,
                &mut vp_o,
                (&q_o[0], &q_o[1], &q_o[2], &q_o[3]),
                (&raw_k_o[0], &raw_k_o[1], &raw_k_o[2], &raw_k_o[3]),
                (&q_cos_o[0], &q_cos_o[1], &q_cos_o[2], &q_cos_o[3]),
                (&q_sin_o[0], &q_sin_o[1], &q_sin_o[2], &q_sin_o[3]),
                (&k_cos_o[0], &k_cos_o[1], &k_cos_o[2], &k_cos_o[3]),
                (&k_sin_o[0], &k_sin_o[1], &k_sin_o[2], &k_sin_o[3]),
                (
                    &ring_slot_o[0],
                    &ring_slot_o[1],
                    &ring_slot_o[2],
                    &ring_slot_o[3],
                ),
                (r0, r1, r2, r3),
                (
                    &block_key_offset_o[0],
                    &block_key_offset_o[1],
                    &block_key_offset_o[2],
                    &block_key_offset_o[3],
                ),
                (q0, q1, q2, q3),
                (&keys_o[0], &keys_o[1], &keys_o[2], &keys_o[3]),
                (&values_o[0], &values_o[1], &values_o[2], &values_o[3]),
                (
                    &token_offset_o[0],
                    &token_offset_o[1],
                    &token_offset_o[2],
                    &token_offset_o[3],
                ),
            ));
            work.push(old_group(
                device,
                &q_norm,
                &k_norm,
                &mut bk_o,
                &mut kp_o,
                &mut vp_o,
                (&q_o[4], &q_o[5], &q_o[6], &q_o[7]),
                (&raw_k_o[4], &raw_k_o[5], &raw_k_o[6], &raw_k_o[7]),
                (&q_cos_o[4], &q_cos_o[5], &q_cos_o[6], &q_cos_o[7]),
                (&q_sin_o[4], &q_sin_o[5], &q_sin_o[6], &q_sin_o[7]),
                (&k_cos_o[4], &k_cos_o[5], &k_cos_o[6], &k_cos_o[7]),
                (&k_sin_o[4], &k_sin_o[5], &k_sin_o[6], &k_sin_o[7]),
                (
                    &ring_slot_o[4],
                    &ring_slot_o[5],
                    &ring_slot_o[6],
                    &ring_slot_o[7],
                ),
                (r4, r5, r6, r7),
                (
                    &block_key_offset_o[4],
                    &block_key_offset_o[5],
                    &block_key_offset_o[6],
                    &block_key_offset_o[7],
                ),
                (q4, q5, q6, q7),
                (&keys_o[4], &keys_o[5], &keys_o[6], &keys_o[7]),
                (&values_o[4], &values_o[5], &values_o[6], &values_o[7]),
                (
                    &token_offset_o[4],
                    &token_offset_o[5],
                    &token_offset_o[6],
                    &token_offset_o[7],
                ),
            ));
            work.push(old_group(
                device,
                &q_norm,
                &k_norm,
                &mut bk_o,
                &mut kp_o,
                &mut vp_o,
                (&q_o[8], &q_o[9], &q_o[10], &q_o[11]),
                (&raw_k_o[8], &raw_k_o[9], &raw_k_o[10], &raw_k_o[11]),
                (&q_cos_o[8], &q_cos_o[9], &q_cos_o[10], &q_cos_o[11]),
                (&q_sin_o[8], &q_sin_o[9], &q_sin_o[10], &q_sin_o[11]),
                (&k_cos_o[8], &k_cos_o[9], &k_cos_o[10], &k_cos_o[11]),
                (&k_sin_o[8], &k_sin_o[9], &k_sin_o[10], &k_sin_o[11]),
                (
                    &ring_slot_o[8],
                    &ring_slot_o[9],
                    &ring_slot_o[10],
                    &ring_slot_o[11],
                ),
                (r8, r9, r10, r11),
                (
                    &block_key_offset_o[8],
                    &block_key_offset_o[9],
                    &block_key_offset_o[10],
                    &block_key_offset_o[11],
                ),
                (q8, q9, q10, q11),
                (&keys_o[8], &keys_o[9], &keys_o[10], &keys_o[11]),
                (&values_o[8], &values_o[9], &values_o[10], &values_o[11]),
                (
                    &token_offset_o[8],
                    &token_offset_o[9],
                    &token_offset_o[10],
                    &token_offset_o[11],
                ),
            ));
            work.push(old_group(
                device,
                &q_norm,
                &k_norm,
                &mut bk_o,
                &mut kp_o,
                &mut vp_o,
                (&q_o[12], &q_o[13], &q_o[14], &q_o[15]),
                (&raw_k_o[12], &raw_k_o[13], &raw_k_o[14], &raw_k_o[15]),
                (&q_cos_o[12], &q_cos_o[13], &q_cos_o[14], &q_cos_o[15]),
                (&q_sin_o[12], &q_sin_o[13], &q_sin_o[14], &q_sin_o[15]),
                (&k_cos_o[12], &k_cos_o[13], &k_cos_o[14], &k_cos_o[15]),
                (&k_sin_o[12], &k_sin_o[13], &k_sin_o[14], &k_sin_o[15]),
                (
                    &ring_slot_o[12],
                    &ring_slot_o[13],
                    &ring_slot_o[14],
                    &ring_slot_o[15],
                ),
                (r12, r13, r14, r15),
                (
                    &block_key_offset_o[12],
                    &block_key_offset_o[13],
                    &block_key_offset_o[14],
                    &block_key_offset_o[15],
                ),
                (q12, q13, q14, q15),
                (&keys_o[12], &keys_o[13], &keys_o[14], &keys_o[15]),
                (&values_o[12], &values_o[13], &values_o[14], &values_o[15]),
                (
                    &token_offset_o[12],
                    &token_offset_o[13],
                    &token_offset_o[14],
                    &token_offset_o[15],
                ),
            ));
            work
        }};
    }
    /// The one new launch, submitted and not awaited.
    macro_rules! new_run {
        () => {{
            let [rn0, rn1, rn2, rn3, rn4, rn5, rn6, rn7, rn8, rn9, rn10, rn11, rn12, rn13, rn14,
                rn15] = &mut ring_n;
            let [qn0, qn1, qn2, qn3, qn4, qn5, qn6, qn7, qn8, qn9, qn10, qn11, qn12, qn13, qn14,
                qn15] = &mut query_n;
            vec![super::qwen4_arena::pending(
                launch(
                    index_commit16,
                    (
                        &mut *device,
                        &q_norm,
                        &k_norm,
                        &mut bk_n,
                        &mut kp_n,
                        &mut vp_n,
                        &projected_n,
                        &angles_n,
                        &keys_n,
                        &values_n,
                        &ring_slots_n,
                        (
                            (rn0, rn1, rn2, rn3),
                            (rn4, rn5, rn6, rn7),
                            (rn8, rn9, rn10, rn11),
                            (rn12, rn13, rn14, rn15),
                        ),
                        &block_key_offsets_n,
                        (
                            (qn0, qn1, qn2, qn3),
                            (qn4, qn5, qn6, qn7),
                            (qn8, qn9, qn10, qn11),
                            (qn12, qn13, qn14, qn15),
                        ),
                        &token_offsets_n,
                    ),
                )
                .submit(),
            )]
        }};
    }
    /// Puts every output and pool back to its prefill, so the rounds start alike and the
    /// warm-up counts for nothing.
    macro_rules! restore {
        () => {{
            for u in 0..16 {
                HostTensor::<bf16, m![Block, Hd]>::from_vec(ring_vals[u].clone())
                    .to_hbm::<Chip, m![Block, Hd]>(&mut device.pdma)
                    .output(&mut ring_o[u])
                    .await
                    .map_err(other)?;
                HostTensor::<bf16, m![Block, Hd]>::from_vec(ring_vals[u].clone())
                    .to_hbm::<Chip, m![Block, Hd]>(&mut device.pdma)
                    .output(&mut ring_n[u])
                    .await
                    .map_err(other)?;
                HostBuffer::from_vec(vec![0xffu8; IndexQuery::size()])
                    .slice(..)
                    .map_err(other)?
                    .to_hbm(&mut device.pdma)
                    .output(&mut query_o[u])
                    .await
                    .map_err(other)?;
                HostBuffer::from_vec(vec![0xffu8; IndexQuery::size()])
                    .slice(..)
                    .map_err(other)?
                    .to_hbm(&mut device.pdma)
                    .output(&mut query_n[u])
                    .await
                    .map_err(other)?;
            }
            for buf in [&mut bk_o, &mut kp_o, &mut vp_o, &mut bk_n, &mut kp_n, &mut vp_n] {
                HostBuffer::from_vec(pattern.clone())
                    .slice(..)
                    .map_err(other)?
                    .to_hbm(&mut device.pdma)
                    .output(buf)
                    .await
                    .map_err(other)?;
            }
        }};
    }

    let mut report = Vec::new();

    // Warm both kernel images once, then put every buffer back, so nothing counts that the
    // warm-up wrote. The controls are still zero: every write lands inside the pools.
    {
        let [r0, r1, r2, r3, ..] = &mut ring_o;
        let [q0, q1, q2, q3, ..] = &mut query_o;
        let mut work: Vec<Pending> = Vec::new();
        work.push(old_group(
            device,
            &q_norm,
            &k_norm,
            &mut bk_o,
            &mut kp_o,
            &mut vp_o,
            (&q_o[0], &q_o[1], &q_o[2], &q_o[3]),
            (&raw_k_o[0], &raw_k_o[1], &raw_k_o[2], &raw_k_o[3]),
            (&q_cos_o[0], &q_cos_o[1], &q_cos_o[2], &q_cos_o[3]),
            (&q_sin_o[0], &q_sin_o[1], &q_sin_o[2], &q_sin_o[3]),
            (&k_cos_o[0], &k_cos_o[1], &k_cos_o[2], &k_cos_o[3]),
            (&k_sin_o[0], &k_sin_o[1], &k_sin_o[2], &k_sin_o[3]),
            (
                &ring_slot_o[0],
                &ring_slot_o[1],
                &ring_slot_o[2],
                &ring_slot_o[3],
            ),
            (r0, r1, r2, r3),
            (
                &block_key_offset_o[0],
                &block_key_offset_o[1],
                &block_key_offset_o[2],
                &block_key_offset_o[3],
            ),
            (q0, q1, q2, q3),
            (&keys_o[0], &keys_o[1], &keys_o[2], &keys_o[3]),
            (&values_o[0], &values_o[1], &values_o[2], &values_o[3]),
            (
                &token_offset_o[0],
                &token_offset_o[1],
                &token_offset_o[2],
                &token_offset_o[3],
            ),
        ));
        work.extend(new_run!());
        for w in &mut work {
            w.await?;
        }
    }
    restore!();

    let mut last_queries: Vec<f32> = Vec::new();
    let mut proj: Vec<bf16> = Vec::new();
    let mut ang: Vec<f32> = Vec::new();
    let mut krows: Vec<bf16> = Vec::new();
    let mut vrows: Vec<bf16> = Vec::new();
    for t in 0..ROUNDS {
        // New rows for every user: the packed projection (the q, the raw key, then the unused
        // bytes), the angle row, the key and the value rows.
        proj.clear();
        ang.clear();
        krows.clear();
        vrows.clear();
        for _u in 0..16 {
            for _ in 0..8 * 128 {
                proj.push(bf16v(1.0));
            }
            // As the engine's rows: a table for the query, the same for its four heads, and one for the block.
            for heads in [4, 4, 1, 1] {
                let table: Vec<f32> = (0..Rot::SIZE).map(|_| angle()).collect();
                ang.extend(table.repeat(heads));
            }
            for _ in 0..Kv::SIZE * D::SIZE {
                krows.push(bf16v(1.0));
            }
            for _ in 0..Kv::SIZE * D::SIZE {
                vrows.push(bf16v(1.0));
            }
        }
        // The ring slots and the pool offsets, one token on from the last round: user `u` at
        // position `t + u`, its block key real only where a block completes and at its own sink
        // region otherwise; every token offset distinct and inside the pools.
        let mut ring_slot = Vec::new();
        let mut bk_offset = Vec::new();
        let mut tok_offset = Vec::new();
        for u in 0..16 {
            let pos = t + u;
            ring_slot.push((pos % Block::SIZE) as i32);
            bk_offset.push(if pos % Block::SIZE == Block::SIZE - 1 {
                (256 * (u + 1)) as i32
            } else {
                (BK_SINK + 256 * u) as i32
            });
            tok_offset.push((512 * (pos + 1)) as i32);
        }
        // Drawn once, uploaded twice: the same contents to both sets.
        reup(device, proj.clone(), &mut projected_n).await?;
        reup(device, ang.clone(), &mut angles_n).await?;
        let packed = ring_slot.iter().enumerate().fold(0u32, |w, (u, &slot)| w | (slot as u32) << (2 * u));
        reup(device, vec![packed as i32], &mut ring_slots_n).await?;
        reup(device, bk_offset.clone(), &mut block_key_offsets_n).await?;
        reup(device, tok_offset.clone(), &mut token_offsets_n).await?;
        reup(device, krows.clone(), &mut keys_n).await?;
        reup(device, vrows.clone(), &mut values_n).await?;
        for u in 0..16 {
            let p = &proj[u * 8 * 128..(u + 1) * 8 * 128];
            reup(
                device,
                p[..Ih::SIZE * Hd::SIZE].to_vec(),
                &mut q_o[u],
            )
            .await?;
            reup(
                device,
                p[Ih::SIZE * Hd::SIZE..Ih::SIZE * Hd::SIZE + Hd::SIZE].to_vec(),
                &mut raw_k_o[u],
            )
            .await?;
            let a = &ang[u * 10 * Rot::SIZE..(u + 1) * 10 * Rot::SIZE];
            reup(
                device,
                a[..Ih::SIZE * Rot::SIZE].to_vec(),
                &mut q_cos_o[u],
            )
            .await?;
            reup(
                device,
                a[Ih::SIZE * Rot::SIZE..2 * Ih::SIZE * Rot::SIZE].to_vec(),
                &mut q_sin_o[u],
            )
            .await?;
            reup(
                device,
                a[2 * Ih::SIZE * Rot::SIZE..2 * Ih::SIZE * Rot::SIZE + Rot::SIZE].to_vec(),
                &mut k_cos_o[u],
            )
            .await?;
            reup(
                device,
                a[2 * Ih::SIZE * Rot::SIZE + Rot::SIZE..].to_vec(),
                &mut k_sin_o[u],
            )
            .await?;
            reup(
                device,
                krows[u * Kv::SIZE * D::SIZE..(u + 1) * Kv::SIZE * D::SIZE].to_vec(),
                &mut keys_o[u],
            )
            .await?;
            reup(
                device,
                vrows[u * Kv::SIZE * D::SIZE..(u + 1) * Kv::SIZE * D::SIZE].to_vec(),
                &mut values_o[u],
            )
            .await?;
            reup(device, vec![ring_slot[u]], &mut ring_slot_o[u]).await?;
            reup(device, vec![bk_offset[u]], &mut block_key_offset_o[u]).await?;
            reup(device, vec![tok_offset[u]], &mut token_offset_o[u]).await?;
        }
        // The old path: four launches; the new path: one.
        let mut work = old_run!();
        for w in &mut work {
            w.await?;
        }
        let mut work = new_run!();
        for w in &mut work {
            w.await?;
        }
        // In bits: all sixteen queries, all sixteen rings, the whole of the three pools.
        let mut query_differ = 0usize;
        let mut ring_differ = 0usize;
        for u in 0..16 {
            let a: Vec<f32> = query_o[u]
                .to_host::<m![Ih, Hd]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let b: Vec<f32> = query_n[u]
                .to_host::<m![Ih, Hd]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            query_differ += a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            if t == ROUNDS - 1 {
                last_queries.extend_from_slice(&b);
            }
            let a: Vec<bf16> = ring_o[u]
                .to_host::<m![Block, Hd]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            let b: Vec<bf16> = ring_n[u]
                .to_host::<m![Block, Hd]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec();
            ring_differ += a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
        }
        let (bk_a, bk_b) = (read_bytes(device, &bk_o).await?, read_bytes(device, &bk_n).await?);
        let (kp_a, kp_b) = (read_bytes(device, &kp_o).await?, read_bytes(device, &kp_n).await?);
        let (vp_a, vp_b) = (read_bytes(device, &vp_o).await?, read_bytes(device, &vp_n).await?);
        let bk_differ = bk_a.iter().zip(&bk_b).filter(|(x, y)| x != y).count();
        let kp_differ = kp_a.iter().zip(&kp_b).filter(|(x, y)| x != y).count();
        let vp_differ = vp_a.iter().zip(&vp_b).filter(|(x, y)| x != y).count();
        report.push((
            format!(
                "index16 round {t} query differ of {}",
                16 * Ih::SIZE * Hd::SIZE
            ),
            query_differ as f64,
        ));
        report.push((
            format!(
                "index16 round {t} ring differ of {}",
                16 * Block::SIZE * Hd::SIZE
            ),
            ring_differ as f64,
        ));
        report.push((
            format!("index16 round {t} block key pool differ of {POOL}"),
            bk_differ as f64,
        ));
        report.push((
            format!("index16 round {t} kv keys pool differ of {POOL}"),
            kp_differ as f64,
        ));
        report.push((
            format!("index16 round {t} kv values pool differ of {POOL}"),
            vp_differ as f64,
        ));
    }
    // Non-finite among the new set's last-round queries: the prefill was 0xff bytes, so a value
    // the kernel did not write shows here.
    let nonfinite = last_queries.iter().filter(|v| !v.is_finite()).count();
    report.push((
        format!("index16 of {} values non-finite", last_queries.len()),
        nonfinite as f64,
    ));
    // The pools' bytes changed from their prefill: must not be 0, or nothing was written.
    let mut changed = 0usize;
    for buf in [&bk_n, &kp_n, &vp_n] {
        let bytes = read_bytes(device, buf).await?;
        changed += bytes.iter().zip(&pattern).filter(|(x, y)| x != y).count();
    }
    report.push((
        format!("index16 round {} pool bytes changed", ROUNDS - 1),
        changed as f64,
    ));

    // The control: users 0 and 1 exchanged in `projected` before a launch on the restored set.
    // The queries must be unlike the last round's, or the control proves nothing.
    restore!();
    let mut swapped = proj.clone();
    let (row0, rest) = swapped.split_at_mut(8 * 128);
    let (row1, _) = rest.split_at_mut(8 * 128);
    row0.swap_with_slice(row1);
    reup(device, swapped, &mut projected_n).await?;
    let mut work = new_run!();
    for w in &mut work {
        w.await?;
    }
    let mut control_differ = 0usize;
    for u in 0..16 {
        let b: Vec<f32> = query_n[u]
            .to_host::<m![Ih, Hd]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        control_differ += b
            .iter()
            .zip(&last_queries)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    }
    report.push((
        format!(
            "index16 control, queries unlike of {}",
            last_queries.len()
        ),
        control_differ as f64,
    ));

    // `n` rounds of the four old launches queued back to back against `n` of the new, twice
    // alternating; the microseconds of a round (four old launches, or one new).
    let mut old_us = 0.0;
    let mut new_us = 0.0;
    for _rep in 0..2 {
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            work.extend(old_run!());
        }
        for w in work {
            w.await?;
        }
        old_us += t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            work.extend(new_run!());
        }
        for w in work {
            w.await?;
        }
        new_us += t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
    }
    report.push(("index16 old us".into(), old_us / 2.0));
    report.push(("index16 new us".into(), new_us / 2.0));
    Ok(report)
}
