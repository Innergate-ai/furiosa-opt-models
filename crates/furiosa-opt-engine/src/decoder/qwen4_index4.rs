//! [`super::qwen4_indexer::index_prep_row`] and [`super::qwen4_kvcommit::commit_row`] for FOUR users
//! in one launch (innergate). A decode step launches both per user per layer; this halves the launch
//! count a step's indexer/commit pair and loads the two norm weights once for all four users.
//!
//! Step 1 ([`index_commit4_seq`]): the two old bodies, four times one after the other in one launch,
//! the shared weights (`q_norm`, `k_norm`) loaded once. Every value is computed by the same
//! operations in the same order as the old kernels.
//!
//! Step 2 ([`index_commit4`]): the four users side by side. A new axis `U4` of 4 holds the four
//! users; the four query heads of each user sit on slices `m![U4, Ih]` padded to 256, so one
//! `norm_rotate_views` and one `to_f32` serve all four, and the pooled keys and the commit rows sit
//! on slices `m![U4]` padded to 256. Per-user loads, stores and scatters come from that user's
//! slices. A user's raw key is stored into its ring before the ring is loaded, as in
//! [`super::qwen4_indexer::index_prep_row`].

use super::qwen4_attn::{D, Kv, Row};
use super::qwen4_indexer::{
    Angles, Block, BlockKeyOffset, Chip, Cl, Full, Heads, HeadsS, Hd, Ih, IndexQuery, Kh,
    NormRows, One, QueryRow, RawBlocks, RawKeyRing, RawKeyRow, RingSlot, Rot, Slices, pool4,
    to_f32, norm_rotate_views,
};
use super::qwen4_kvcommit::{RowOffset, convert};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

axes![U4 = 4];

/// One commit row's elements, as [`super::qwen4_kvcommit::commit_row`] holds them.
type Token = m![Kv, D];
/// One commit row in DM, as [`super::qwen4_kvcommit::commit_row`] holds it.
type RowLocal<T> = DmTensor<T, Chip, Cl, m![1 # 256], Token>;

/// The body of [`super::qwen4_indexer::index_prep_row`] for one user, the two norm weights already
/// in DM: the same operations in the same order.
#[allow(clippy::too_many_arguments)]
fn index_row_body(
    device: &mut Device,
    qw: &Heads<f32, Ih>,
    kw: &HeadsS<f32, Full<m![One]>>,
    q: &QueryRow,
    raw_k: &RawKeyRow,
    q_cos: &Angles<Ih>,
    q_sin: &Angles<Ih>,
    k_cos: &Angles<Kh>,
    k_sin: &Angles<Kh>,
    ring_slot: &RingSlot,
    ring: &mut RawKeyRing,
    block_key_offset: &BlockKeyOffset,
    query: &mut IndexQuery,
    block_key_pool: &mut HbmBuffer,
) {
    let qx: Heads<bf16, Ih> = q.to_dm(&mut device.tdma);
    let qc: DmTensor<f32, Chip, Cl, Slices<Ih>, m![Rot]> = q_cos.to_dm(&mut device.tdma);
    let qs: DmTensor<f32, Chip, Cl, Slices<Ih>, m![Rot]> = q_sin.to_dm(&mut device.tdma);
    let qh = norm_rotate_views(device, qx.view(), qw, qc.view(), qs.view());
    to_f32(device, &qh)
        .view()
        .to_hbm_view(&mut device.tdma, query.view_mut());

    let ring_slot = ring_slot.view().to_spm(&mut device.tdma) as usize;
    raw_k.view().to_hbm_view(
        &mut device.tdma,
        ring.view_mut()
            .tile::<m![Block], 1, m![1 #{!} Block, Hd]>(ring_slot),
    );
    // SAFETY: the four ring rows are one block's four raw keys in slot order.
    let raw: HbmTensorView<'_, bf16, Chip, m![One, Block, Hd]> = unsafe { ring.view().reshape() };
    let raw: super::qwen4_indexer::RawBlocks<One> = raw.to_dm(&mut device.tdma);
    let pooled = pool4(device, &raw);
    let kc: DmTensor<f32, Chip, Cl, Full<m![One]>, m![Rot]> = k_cos.to_dm(&mut device.tdma);
    let ks: DmTensor<f32, Chip, Cl, Full<m![One]>, m![Rot]> = k_sin.to_dm(&mut device.tdma);
    let key = norm_rotate_views(device, pooled.view(), kw, kc.view(), ks.view());
    HbmTensorViewMut::<bf16, Chip, m![Hd]>::scatter_buffer(block_key_pool)
        .by_byte_offsets(block_key_offset.view())
        .from_dm(&mut device.tdma, key);
}

/// The body of [`super::qwen4_kvcommit::commit_row`] for one user: the same operations in the same
/// order.
fn commit_row_body(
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

/// Step 1: [`super::qwen4_indexer::index_prep_row`] and [`super::qwen4_kvcommit::commit_row`] for
/// four users in one launch, each user's two kernels one after the other, the shared weights loaded
/// once. The shared operands are passed once; every per-user operand is a tuple of four references.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_commit4_seq(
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
    query: (
        &mut IndexQuery,
        &mut IndexQuery,
        &mut IndexQuery,
        &mut IndexQuery,
    ),
    keys: (&Row, &Row, &Row, &Row),
    values: (&Row, &Row, &Row, &Row),
    token_offset: (&RowOffset, &RowOffset, &RowOffset, &RowOffset),
) {
    let qw: Heads<f32, Ih> = q_norm.to_dm(&mut device.tdma);
    let kw: HeadsS<f32, Full<m![One]>> = k_norm.to_dm(&mut device.tdma);
    index_row_body(
        device,
        &qw,
        &kw,
        q.0,
        raw_k.0,
        q_cos.0,
        q_sin.0,
        k_cos.0,
        k_sin.0,
        ring_slot.0,
        ring.0,
        block_key_offset.0,
        query.0,
        block_key_pool,
    );
    commit_row_body(device, keys.0, values.0, token_offset.0, key_pool, value_pool);
    index_row_body(
        device,
        &qw,
        &kw,
        q.1,
        raw_k.1,
        q_cos.1,
        q_sin.1,
        k_cos.1,
        k_sin.1,
        ring_slot.1,
        ring.1,
        block_key_offset.1,
        query.1,
        block_key_pool,
    );
    commit_row_body(device, keys.1, values.1, token_offset.1, key_pool, value_pool);
    index_row_body(
        device,
        &qw,
        &kw,
        q.2,
        raw_k.2,
        q_cos.2,
        q_sin.2,
        k_cos.2,
        k_sin.2,
        ring_slot.2,
        ring.2,
        block_key_offset.2,
        query.2,
        block_key_pool,
    );
    commit_row_body(device, keys.2, values.2, token_offset.2, key_pool, value_pool);
    index_row_body(
        device,
        &qw,
        &kw,
        q.3,
        raw_k.3,
        q_cos.3,
        q_sin.3,
        k_cos.3,
        k_sin.3,
        ring_slot.3,
        ring.3,
        block_key_offset.3,
        query.3,
        block_key_pool,
    );
    commit_row_body(device, keys.3, values.3, token_offset.3, key_pool, value_pool);
}
/// Whether a decode step takes [`index_commit4`] for its whole groups of four users (`QWEN4_INDEX4=0`: no).
pub fn index4() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_INDEX4").map_or(true, |v| v != "0"))
}

/// One user's operands of [`index_commit4`].
pub struct User {
    q: QueryRow,
    raw_k: RawKeyRow,
    q_cos: Angles<Ih>,
    q_sin: Angles<Ih>,
    k_cos: Angles<Kh>,
    k_sin: Angles<Kh>,
    ring_slot: RingSlot,
    ring: RawKeyRing,
    block_key_offset: BlockKeyOffset,
    query: IndexQuery,
    keys: Row,
    values: Row,
    token_offset: RowOffset,
}

impl User {
    /// The views the engine's `index_prep` and `submit_commit_row_at` take of the row's index projection, its place's
    /// index angles and controls, its slot's index state, and its key and value rows.
    pub fn new(
        projected: &HbmBuffer,
        (angles, control): (&HbmBuffer, &HbmBuffer),
        state: &super::qwen4_indexer::IndexSlot,
        (keys, values): (&HbmBuffer, &HbmBuffer),
    ) -> io::Result<Self> {
        use super::qwen4_arena::tensor;
        let at = |buffer: &HbmBuffer, range: std::ops::Range<usize>| buffer.alias(range).map_err(io::Error::other);
        Ok(Self {
            q: tensor(&at(projected, 0..1024)?)?,
            raw_k: tensor(&at(projected, 1024..1280)?)?,
            q_cos: tensor(&at(angles, 0..512)?)?,
            q_sin: tensor(&at(angles, 512..1024)?)?,
            k_cos: tensor(&at(angles, 1024..1152)?)?,
            k_sin: tensor(&at(angles, 1152..1280)?)?,
            ring_slot: tensor(&at(control, 0..4)?)?,
            ring: tensor(&state.ring)?,
            block_key_offset: tensor(&at(control, 4..8)?)?,
            query: tensor(&at(&state.query, 0..IndexQuery::size())?)?,
            keys: tensor(keys)?,
            values: tensor(values)?,
            token_offset: tensor(&at(control, 8..12)?)?,
        })
    }
}

/// Submits [`index_commit4`] for four users.
pub fn submit(
    device: &mut Device,
    (q_norm, k_norm): (&NormRows<Ih>, &NormRows<Kh>),
    (block_key_pool, key_pool, value_pool): (&mut HbmBuffer, &mut HbmBuffer, &mut HbmBuffer),
    users: Vec<User>,
) -> io::Result<super::qwen4_arena::Pending> {
    let Ok([mut a, mut b, mut c, mut d]) = <[User; 4]>::try_from(users) else {
        return Err(io::Error::other("index_commit4 takes four users"));
    };
    macro_rules! each {
        ($field:ident) => {
            (&a.$field, &b.$field, &c.$field, &d.$field)
        };
        (mut $field:ident) => {
            (&mut a.$field, &mut b.$field, &mut c.$field, &mut d.$field)
        };
    }
    Ok(super::qwen4_arena::pending(
        furiosa_opt_std::runtime::launch(
            index_commit4,
            (
                &mut *device,
                q_norm,
                k_norm,
                block_key_pool,
                key_pool,
                value_pool,
                each!(q),
                each!(raw_k),
                each!(q_cos),
                each!(q_sin),
                each!(k_cos),
                each!(k_sin),
                each!(ring_slot),
                each!(mut ring),
                each!(block_key_offset),
                each!(mut query),
                each!(keys),
                each!(values),
                each!(token_offset),
            ),
        )
        .submit(),
    ))
}

/// The check's pools: one MB of zeros each, for the block keys, the keys and the values.
const POOL: usize = 1 << 20;

/// The four users' block-key byte offsets (one block key is 256 bytes) and token byte offsets (one
/// token is 512 bytes): distinct, and well inside the pools.
const BK_OFFSETS: [i32; 4] = [256, 512, 768, 1024];
const TOK_OFFSETS: [i32; 4] = [512, 1024, 1536, 2048];

/// [`index_commit4_seq`] against the old per-user [`super::qwen4_indexer::index_prep_row`] and
/// [`super::qwen4_kvcommit::commit_row`] launches, on random inputs: values that differ (the whole
/// pools as bytes), non-finite queries, and microseconds a launch over `n` launches submitted
/// together. The old path is the eight launches; the new path is the one launch.
pub async fn index4_check(device: &mut Device, n: usize) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::{Pending, pending, tensor};
    use furiosa_opt_std::runtime::{HostBuffer, launch};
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
    ) -> std::io::Result<HbmTensor<D, Chip, A>> {
        HostTensor::<D, A>::from_vec(values)
            .to_hbm::<Chip, A>(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn filled(device: &mut Device, size: usize, byte: u8) -> std::io::Result<HbmBuffer> {
        let host = HostBuffer::from_vec(vec![byte; size]);
        host.slice(..)
            .map_err(io::Error::other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }
    async fn read_bytes(device: &mut Device, buffer: &HbmBuffer) -> std::io::Result<Vec<u8>> {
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

    // The per-user inputs: the queries and raw keys in BF16, the angles in FP32 holding BF16
    // values in -1..1, the ring slots 0, 1, 2 and 3, and the rows and offsets of the commit.
    let mut q = Vec::new();
    let mut raw_k = Vec::new();
    let mut q_cos = Vec::new();
    let mut q_sin = Vec::new();
    let mut k_cos = Vec::new();
    let mut k_sin = Vec::new();
    let mut ring_slot = Vec::new();
    let mut ring_vals: Vec<Vec<bf16>> = Vec::new();
    let mut block_key_offset = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut token_offset = Vec::new();
    for u in 0..4 {
        q.push(
            up::<bf16, m![Ih, Hd]>(device, (0..Ih::SIZE * Hd::SIZE).map(|_| bf16v(1.0)).collect())
                .await?,
        );
        raw_k.push(
            up::<bf16, m![Hd]>(device, (0..Hd::SIZE).map(|_| bf16v(1.0)).collect()).await?,
        );
        q_cos.push(
            up::<f32, m![Ih, Rot]>(device, (0..Ih::SIZE * Rot::SIZE).map(|_| angle()).collect())
                .await?,
        );
        q_sin.push(
            up::<f32, m![Ih, Rot]>(device, (0..Ih::SIZE * Rot::SIZE).map(|_| angle()).collect())
                .await?,
        );
        k_cos.push(
            up::<f32, m![Kh, Rot]>(device, (0..Kh::SIZE * Rot::SIZE).map(|_| angle()).collect())
                .await?,
        );
        k_sin.push(
            up::<f32, m![Kh, Rot]>(device, (0..Kh::SIZE * Rot::SIZE).map(|_| angle()).collect())
                .await?,
        );
        ring_slot.push(up::<i32, m![One]>(device, vec![u as i32]).await?);
        ring_vals.push((0..Block::SIZE * Hd::SIZE).map(|_| bf16v(1.0)).collect());
        block_key_offset.push(up::<i32, m![One]>(device, vec![BK_OFFSETS[u]]).await?);
        keys.push(
            up::<bf16, m![Kv, D]>(device, (0..Kv::SIZE * D::SIZE).map(|_| bf16v(1.0)).collect())
                .await?,
        );
        values.push(
            up::<bf16, m![Kv, D]>(device, (0..Kv::SIZE * D::SIZE).map(|_| bf16v(1.0)).collect())
                .await?,
        );
        token_offset.push(up::<i32, m![1]>(device, vec![TOK_OFFSETS[u]]).await?);
    }

    // The outputs: the rings start as the inputs (the old and the new path from the same values),
    // the queries as 0xff bytes, so a value that is not written shows as non-finite. The pools are
    // one set for the old kernels, one for the new, both uploaded with zeros.
    let mut ring_o: [RawKeyRing; 4] = [
        up(device, ring_vals[0].clone()).await?,
        up(device, ring_vals[1].clone()).await?,
        up(device, ring_vals[2].clone()).await?,
        up(device, ring_vals[3].clone()).await?,
    ];
    let mut ring_n: [RawKeyRing; 4] = [
        up(device, ring_vals[0].clone()).await?,
        up(device, ring_vals[1].clone()).await?,
        up(device, ring_vals[2].clone()).await?,
        up(device, ring_vals[3].clone()).await?,
    ];
    let mut query_o: [IndexQuery; 4] = [
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
    ];
    let mut query_n: [IndexQuery; 4] = [
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
        tensor(&filled(device, IndexQuery::size(), 0xff).await?)?,
    ];
    let mut bk_o = filled(device, POOL, 0).await?;
    let mut kp_o = filled(device, POOL, 0).await?;
    let mut vp_o = filled(device, POOL, 0).await?;
    let mut bk_n = filled(device, POOL, 0).await?;
    let mut kp_n = filled(device, POOL, 0).await?;
    let mut vp_n = filled(device, POOL, 0).await?;

    /// The eight old launches, submitted and not awaited.
    macro_rules! old_run {
        () => {{
            let mut work: Vec<Pending> = Vec::new();
            for u in 0..4 {
                work.push(pending(
                    launch(
                        super::qwen4_indexer::index_prep_row,
                        (
                            &mut *device,
                            &q[u],
                            &raw_k[u],
                            &q_norm,
                            &k_norm,
                            &q_cos[u],
                            &q_sin[u],
                            &k_cos[u],
                            &k_sin[u],
                            &ring_slot[u],
                            &mut ring_o[u],
                            &block_key_offset[u],
                            &mut query_o[u],
                            &mut bk_o,
                        ),
                    )
                    .submit(),
                ));
                work.push(pending(
                    launch(
                        super::qwen4_kvcommit::commit_row,
                        (
                            &mut *device,
                            &keys[u],
                            &values[u],
                            &token_offset[u],
                            &mut kp_o,
                            &mut vp_o,
                        ),
                    )
                    .submit(),
                ));
            }
            work
        }};
    }
    /// The one new launch, submitted and not awaited.
    macro_rules! new_run {
        () => {{
            // Split borrows of the four rings and queries, so one launch can hold them all.
            let [rn0, rn1, rn2, rn3] = &mut ring_n;
            let [qn0, qn1, qn2, qn3] = &mut query_n;
            vec![pending(
                launch(
                    index_commit4,
                    (
                        &mut *device,
                        &q_norm,
                        &k_norm,
                        &mut bk_n,
                        &mut kp_n,
                        &mut vp_n,
                        (&q[0], &q[1], &q[2], &q[3]),
                        (&raw_k[0], &raw_k[1], &raw_k[2], &raw_k[3]),
                        (&q_cos[0], &q_cos[1], &q_cos[2], &q_cos[3]),
                        (&q_sin[0], &q_sin[1], &q_sin[2], &q_sin[3]),
                        (&k_cos[0], &k_cos[1], &k_cos[2], &k_cos[3]),
                        (&k_sin[0], &k_sin[1], &k_sin[2], &k_sin[3]),
                        (&ring_slot[0], &ring_slot[1], &ring_slot[2], &ring_slot[3]),
                        (rn0, rn1, rn2, rn3),
                        (
                            &block_key_offset[0],
                            &block_key_offset[1],
                            &block_key_offset[2],
                            &block_key_offset[3],
                        ),
                        (qn0, qn1, qn2, qn3),
                        (&keys[0], &keys[1], &keys[2], &keys[3]),
                        (&values[0], &values[1], &values[2], &values[3]),
                        (
                            &token_offset[0],
                            &token_offset[1],
                            &token_offset[2],
                            &token_offset[3],
                        ),
                    ),
                )
                .submit(),
            )]
        }};
    }
    /// Puts the rings back to their inputs, so the two repeats start alike.
    macro_rules! reset_rings {
        () => {{
            for u in 0..4 {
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
            }
        }};
    }

    let mut report = Vec::new();
    let mut old_queries: Vec<Vec<f32>> = Vec::new();
    // Twice: a launch that differs from its repeat is a race, not a formula.
    for _ in 0..2 {
        reset_rings!();
        let mut work = old_run!();
        for w in &mut work {
            w.await?;
        }
        let mut work = new_run!();
        for w in &mut work {
            w.await?;
        }
        let mut query_differ = 0;
        let mut ring_differ = 0;
        old_queries.clear();
        for u in 0..4 {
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
            old_queries.push(a);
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
        let blocks = [
            ("block keys", &bk_o, &bk_n),
            ("kv keys", &kp_o, &kp_n),
            ("kv values", &vp_o, &vp_n),
        ];
        let mut pool_differ = Vec::new();
        for (name, a, b) in blocks {
            let (a, b) = (read_bytes(device, a).await?, read_bytes(device, b).await?);
            pool_differ.push((
                name,
                a.iter().zip(&b).filter(|(x, y)| x != y).count(),
                a.len(),
            ));
        }
        report.push((
            format!("index4 query differ of {}", 4 * Ih::SIZE * Hd::SIZE),
            query_differ as f64,
        ));
        report.push((
            format!("index4 ring differ of {}", 4 * Block::SIZE * Hd::SIZE),
            ring_differ as f64,
        ));
        let (block_name, block_count, block_len) = pool_differ[0];
        report.push((
            format!("index4 {block_name} differ of {block_len}"),
            block_count as f64,
        ));
        let kv_count: usize = pool_differ[1].1 + pool_differ[2].1;
        report.push((
            format!("index4 kv differ of {}", pool_differ[1].2 + pool_differ[2].2),
            kv_count as f64,
        ));
    }
    let old_query_vals: Vec<f32> = old_queries.concat();
    report.push((
        "index4 query non-finite".into(),
        old_query_vals
            .iter()
            .filter(|v| !v.is_finite())
            .count() as f64,
    ));
    report.push((
        "index4 query largest".into(),
        f64::from(old_query_vals.iter().fold(0f32, |m, v| m.max(v.abs()))),
    ));

    // n launches of each path, submitted together.
    let t = Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        work.extend(old_run!());
    }
    for w in work {
        w.await?;
    }
    report.push((
        "old us".into(),
        t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
    ));
    let t = Instant::now();
    let mut work: Vec<Pending> = Vec::new();
    for _ in 0..n {
        work.extend(new_run!());
    }
    for w in work {
        w.await?;
    }
    report.push((
        "new us".into(),
        t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
    ));
    Ok(report)
}

// ---------------------------------------------------------------------------
// Step 2: the four users side by side.
// ---------------------------------------------------------------------------

/// The four users' query heads: `U4` users by `Ih` heads, 16 live slices padded to 256.
type QSl = Full<m![U4, Ih]>;
/// One user of the pooled keys and the commit rows: `U4` live slices padded to 256.
type KSl = Full<m![U4]>;
/// A user's query slices, written (`#{!}`: the other users' slices are not reached).
type QSlW = m![Ih #{!} 16 # 256];
/// A user's query slices, read.
type QSlR = m![Ih # 16 # 256];
/// A user of the key slices, written.
type KSlW = m![1 #{!} U4 # 256];
/// A user of the key slices, read.
type KSlR = m![1 # U4 # 256];

/// User `u`'s query and its angles into their slices of the side-by-side tensors: the same loads
/// [`super::qwen4_indexer::index_prep_row`] does, into the slices this user owns.
#[allow(clippy::too_many_arguments)]
fn load_query_u(
    device: &mut Device,
    u: usize,
    q: &QueryRow,
    q_cos: &Angles<Ih>,
    q_sin: &Angles<Ih>,
    q_all: &mut HeadsS<bf16, QSl>,
    qc: &mut DmTensor<f32, Chip, Cl, QSl, m![Rot]>,
    qs: &mut DmTensor<f32, Chip, Cl, QSl, m![Rot]>,
) {
    q.view().to_dm_view(
        &mut device.tdma,
        q_all.view_mut().slice_tile::<m![U4], 1, QSlW>(u),
    );
    q_cos.view().to_dm_view(
        &mut device.tdma,
        qc.view_mut().slice_tile::<m![U4], 1, QSlW>(u),
    );
    q_sin.view().to_dm_view(
        &mut device.tdma,
        qs.view_mut().slice_tile::<m![U4], 1, QSlW>(u),
    );
}

/// User `u`'s raw key into its ring at its slot, before the ring is loaded (as in
/// [`super::qwen4_indexer::index_prep_row`]).
fn store_raw_ring(
    device: &mut Device,
    raw_k: &RawKeyRow,
    ring_slot: &RingSlot,
    ring: &mut RawKeyRing,
) {
    let slot = ring_slot.view().to_spm(&mut device.tdma) as usize;
    raw_k.view().to_hbm_view(
        &mut device.tdma,
        ring.view_mut()
            .tile::<m![Block], 1, m![1 #{!} Block, Hd]>(slot),
    );
}

/// User `u`'s ring into its slice of the side-by-side raw blocks.
fn load_ring_u(device: &mut Device, u: usize, ring: &RawKeyRing, raw4: &mut RawBlocks<U4>) {
    // SAFETY: the four ring rows are one block's four raw keys in slot order.
    let raw: HbmTensorView<'_, bf16, Chip, m![One, Block, Hd]> = unsafe { ring.view().reshape() };
    raw.to_dm_view(
        &mut device.tdma,
        raw4.view_mut().slice_tile::<m![U4], 1, KSlW>(u),
    );
}

/// User `u`'s block-start angles into their slices of the side-by-side key angles.
fn load_key_angles_u(
    device: &mut Device,
    u: usize,
    k_cos: &Angles<Kh>,
    k_sin: &Angles<Kh>,
    kc: &mut DmTensor<f32, Chip, Cl, KSl, m![Rot]>,
    ks: &mut DmTensor<f32, Chip, Cl, KSl, m![Rot]>,
) {
    k_cos.view().to_dm_view(
        &mut device.tdma,
        kc.view_mut().slice_tile::<m![U4], 1, KSlW>(u),
    );
    k_sin.view().to_dm_view(
        &mut device.tdma,
        ks.view_mut().slice_tile::<m![U4], 1, KSlW>(u),
    );
}

/// User `u`'s block key from its slice, scattered at its offset (as in
/// [`super::qwen4_indexer::index_prep_row`]).
fn scatter_block_key_u(
    device: &mut Device,
    u: usize,
    keys: &HeadsS<bf16, KSl>,
    block_key_offset: &BlockKeyOffset,
    block_key_pool: &mut HbmBuffer,
) {
    HbmTensorViewMut::<bf16, Chip, m![Hd]>::scatter_buffer(block_key_pool)
        .by_byte_offsets(block_key_offset.view())
        .from_dm_view(
            &mut device.tdma,
            keys.view().slice_tile::<m![U4], 1, KSlR>(u),
        );
}

/// User `u`'s commit key and value rows into their slices of the side-by-side rows.
fn load_commit_rows_u(
    device: &mut Device,
    u: usize,
    keys: &Row,
    values: &Row,
    keys4: &mut DmTensor<bf16, Chip, Cl, KSl, Token>,
    values4: &mut DmTensor<bf16, Chip, Cl, KSl, Token>,
) {
    keys.view().to_dm_view(
        &mut device.tdma,
        keys4.view_mut().slice_tile::<m![U4], 1, KSlW>(u),
    );
    values.view().to_dm_view(
        &mut device.tdma,
        values4.view_mut().slice_tile::<m![U4], 1, KSlW>(u),
    );
}

/// User `u`'s converted key and value rows from their slices, scattered at the token offset (as in
/// [`super::qwen4_kvcommit::commit_row`]).
fn scatter_commit_u(
    device: &mut Device,
    u: usize,
    keys4: &DmTensor<f8e4m3, Chip, Cl, KSl, Token>,
    values4: &DmTensor<f8e4m3, Chip, Cl, KSl, Token>,
    token_offset: &RowOffset,
    key_pool: &mut HbmBuffer,
    value_pool: &mut HbmBuffer,
) {
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(key_pool)
        .by_byte_offsets(token_offset.view())
        .from_dm_view(
            &mut device.tdma,
            keys4.view().slice_tile::<m![U4], 1, KSlR>(u),
        );
    HbmTensorViewMut::<f8e4m3, Chip, Token>::scatter_buffer(value_pool)
        .by_byte_offsets(token_offset.view())
        .from_dm_view(
            &mut device.tdma,
            values4.view().slice_tile::<m![U4], 1, KSlR>(u),
        );
}

/// Step 2: [`super::qwen4_indexer::index_prep_row`] and [`super::qwen4_kvcommit::commit_row`] for
/// four users in one launch, the four users side by side. The four query heads of each user sit on
/// slices `m![U4, Ih]` padded to 256, so one `norm_rotate_views` and one `to_f32` serve all four;
/// the pooled keys and the commit rows sit on slices `m![U4]` padded to 256, so one `pool4`, one
/// key `norm_rotate_views` and one `convert` serve all four. The two norm weights are loaded once
/// and broadcast to every user's slices by their load. Per-user loads, stores and scatters come
/// from that user's slices. Every value is computed by the same operations in the same order as
/// the old kernels: the norm, the pooling and the conversion are per slice (per user head, per
/// user block, per row), and batching only changes which slice holds a user's data and how many
/// transfers move it.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn index_commit4(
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
    query: (
        &mut IndexQuery,
        &mut IndexQuery,
        &mut IndexQuery,
        &mut IndexQuery,
    ),
    keys: (&Row, &Row, &Row, &Row),
    values: (&Row, &Row, &Row, &Row),
    token_offset: (&RowOffset, &RowOffset, &RowOffset, &RowOffset),
) {
    // The queries: the four users' 4 heads on slices m![U4, Ih], one norm and rotation for all.
    let mut q_all: HeadsS<bf16, QSl> = DmTensor::new();
    let mut qc: DmTensor<f32, Chip, Cl, QSl, m![Rot]> = DmTensor::new();
    let mut qs: DmTensor<f32, Chip, Cl, QSl, m![Rot]> = DmTensor::new();
    load_query_u(device, 0, q.0, q_cos.0, q_sin.0, &mut q_all, &mut qc, &mut qs);
    load_query_u(device, 1, q.1, q_cos.1, q_sin.1, &mut q_all, &mut qc, &mut qs);
    load_query_u(device, 2, q.2, q_cos.2, q_sin.2, &mut q_all, &mut qc, &mut qs);
    load_query_u(device, 3, q.3, q_cos.3, q_sin.3, &mut q_all, &mut qc, &mut qs);
    // The query norm weights, broadcast to every user's slices by this load.
    let qw: HeadsS<f32, QSl> = q_norm.to_dm(&mut device.tdma);
    let qh = norm_rotate_views(device, q_all.view(), &qw, qc.view(), qs.view());
    let out = to_f32(device, &qh);
    out.view()
        .slice_tile::<m![U4], 1, QSlR>(0)
        .to_hbm_view(&mut device.tdma, query.0.view_mut());
    out.view()
        .slice_tile::<m![U4], 1, QSlR>(1)
        .to_hbm_view(&mut device.tdma, query.1.view_mut());
    out.view()
        .slice_tile::<m![U4], 1, QSlR>(2)
        .to_hbm_view(&mut device.tdma, query.2.view_mut());
    out.view()
        .slice_tile::<m![U4], 1, QSlR>(3)
        .to_hbm_view(&mut device.tdma, query.3.view_mut());

    // The raw keys into their rings first, as index_prep_row stores before it loads.
    store_raw_ring(device, raw_k.0, ring_slot.0, ring.0);
    store_raw_ring(device, raw_k.1, ring_slot.1, ring.1);
    store_raw_ring(device, raw_k.2, ring_slot.2, ring.2);
    store_raw_ring(device, raw_k.3, ring_slot.3, ring.3);

    // The rings on slices m![U4], one pool and one key norm and rotation for all four.
    let mut raw4: RawBlocks<U4> = DmTensor::new();
    load_ring_u(device, 0, ring.0, &mut raw4);
    load_ring_u(device, 1, ring.1, &mut raw4);
    load_ring_u(device, 2, ring.2, &mut raw4);
    load_ring_u(device, 3, ring.3, &mut raw4);
    let pooled = pool4(device, &raw4);
    // The key norm weights, broadcast to every user's slice by this load.
    let kw: HeadsS<f32, KSl> = k_norm.to_dm(&mut device.tdma);
    let mut kc: DmTensor<f32, Chip, Cl, KSl, m![Rot]> = DmTensor::new();
    let mut ks: DmTensor<f32, Chip, Cl, KSl, m![Rot]> = DmTensor::new();
    load_key_angles_u(device, 0, k_cos.0, k_sin.0, &mut kc, &mut ks);
    load_key_angles_u(device, 1, k_cos.1, k_sin.1, &mut kc, &mut ks);
    load_key_angles_u(device, 2, k_cos.2, k_sin.2, &mut kc, &mut ks);
    load_key_angles_u(device, 3, k_cos.3, k_sin.3, &mut kc, &mut ks);
    let block_keys = norm_rotate_views(device, pooled.view(), &kw, kc.view(), ks.view());
    scatter_block_key_u(device, 0, &block_keys, block_key_offset.0, block_key_pool);
    scatter_block_key_u(device, 1, &block_keys, block_key_offset.1, block_key_pool);
    scatter_block_key_u(device, 2, &block_keys, block_key_offset.2, block_key_pool);
    scatter_block_key_u(device, 3, &block_keys, block_key_offset.3, block_key_pool);

    // The commit rows on slices m![U4], one conversion for all four.
    let mut keys4: DmTensor<bf16, Chip, Cl, KSl, Token> = DmTensor::new();
    let mut values4: DmTensor<bf16, Chip, Cl, KSl, Token> = DmTensor::new();
    load_commit_rows_u(device, 0, keys.0, values.0, &mut keys4, &mut values4);
    load_commit_rows_u(device, 1, keys.1, values.1, &mut keys4, &mut values4);
    load_commit_rows_u(device, 2, keys.2, values.2, &mut keys4, &mut values4);
    load_commit_rows_u(device, 3, keys.3, values.3, &mut keys4, &mut values4);
    let keys4 = convert(device, keys4);
    let values4 = convert(device, values4);
    scatter_commit_u(device, 0, &keys4, &values4, token_offset.0, key_pool, value_pool);
    scatter_commit_u(device, 1, &keys4, &values4, token_offset.1, key_pool, value_pool);
    scatter_commit_u(device, 2, &keys4, &values4, token_offset.2, key_pool, value_pool);
    scatter_commit_u(device, 3, &keys4, &values4, token_offset.3, key_pool, value_pool);
}
