//! Qwen4 decode attention over the shared paged FP8 cache, one query row a launch.
//!
//! This keeps [`super::qwen4_attn`]'s score, softmax and weighted-value structure. A slice holds
//! four four-token QSA blocks (16 positions): picked entries `2s` and `2s + 1`, then the tail in
//! slice 0 or hidden readable filler elsewhere, then a fourth hidden readable filler. Gathering the
//! fourth block defines every key and value, so hidden positions cannot introduce NaNs. Keys and
//! values convert exactly from E4M3 to BF16 and reduce over 256 slices.

use super::qwen4_attn::{AttendedRows, D, G, Kv, Ps, Query};
use super::qwen4_kvpool::{ATTN_LAYERS, ENTRIES, MAX_PAGES, PAGE_BYTES};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

mod host;
pub use host::{decode_bias, decode_table, reference};

axes![P16 = 16, E4 = 4, B4 = 4];

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![Ps];
type One = m![1 # 8];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type Reduced<E> = DmTensor<f32, Chip, Cl, m![1 # 256], E>;
type Positions = m![E4, B4];
type GatheredKeys<T> = DmTensor<T, Chip, Cl, Sl, m![{ Positions }, D]>;
type GatheredValues<T> = DmTensor<T, Chip, Cl, Sl, m![D / 32, { Positions }, D % 32]>;
type BlockPayload = m![B4, Kv, D];

/// The kernel's `[256, 4]` table of block byte offsets, built by [`decode_table`].
pub type Table = HbmTensor<i32, Chip, m![Ps, E4]>;
/// The kernel's `[256, 16]` additive position bias, built by [`decode_bias`].
pub type Bias = HbmTensor<f32, Chip, m![Ps, P16]>;

fn vrf_one(device: &mut Device, x: &Dm<One>) -> Vrf<One> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// Group `g`'s query of the slice's KV head.
fn query(device: &mut Device, q: &Dm<m![G, D]>, g: usize) -> Vrf<m![D]> {
    device
        .sub
        .begin(q.view().tile::<m![G], 1, m![1 # 8, D]>(g))
        .fetch::<m![D / 8], m![D % 8]>()
        .collect::<m![D / 8], m![D % 8]>()
        .to_vrf()
}

fn bias_vrf(device: &mut Device, b: &Dm<m![P16]>) -> Vrf<m![P16]> {
    device
        .sub
        .begin(b.view())
        .fetch::<m![P16 / 8], m![P16 % 8]>()
        .collect::<m![P16 / 8], m![P16 % 8]>()
        .to_vrf()
}

/// `q . k + bias` of the slice's 16 positions, including its hidden filler block.
fn scores(
    device: &mut Device,
    k: &DmTensor<bf16, Chip, Cl, Sl, m![P16, D]>,
    q: &Vrf<m![D]>,
    bias: &Vrf<m![P16]>,
) -> Dm<m![P16, 1 # 8]> {
    device
        .main
        .begin(k.view())
        .fetch::<m![P16, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![P16, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![P16, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
        // The bias joins each of the head's 256 terms: a hidden position sums to -2.56e32.
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_intra_slice_reduce::<D, m![P16], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The maximum (or sum) of `x` over the KV head's table positions, in every slice.
fn total(
    device: &mut Device,
    x: &Dm<m![P16, 1 # 8]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> Vrf<One> {
    let reduced: Reduced<One> = device
        .main
        .begin(x.view())
        .fetch::<m![P16], One>()
        .collect::<m![P16], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P16, m![1], m![1 # 4]>(op)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![1 # 256], m![1]>(across)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's total.
    let reduced: Dm<One> = unsafe { reduced.reshape() };
    vrf_one(device, &reduced)
}

/// `exp(x - m)`.
fn exponent(device: &mut Device, x: &Dm<m![P16, 1 # 8]>, m: &Vrf<One>) -> Dm<m![P16, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![P16], One>()
        .collect::<m![P16], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, m)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The softmax weights to a VRF: `e / l`.
fn weights(device: &mut Device, e: &Dm<m![P16, 1 # 8]>, l: &Vrf<One>) -> Vrf<m![P16, 1 # 8]> {
    let w: Dm<m![P16, 1 # 8]> = device
        .main
        .begin(e.view())
        .fetch::<m![P16], One>()
        .collect::<m![P16], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(l)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    device
        .sub
        .begin(w.view())
        .fetch::<m![P16], One>()
        .collect::<m![P16], One>()
        .to_vrf()
}

/// `sum_p w[p] v[p, :]`, rounded to BF16 in head order.
fn weighted_bf16(
    device: &mut Device,
    v: &DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P16, D % 32]>,
    w: &Vrf<m![P16, 1 # 8]>,
) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![D]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![D / 32, P16, D % 32 / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![D / 32, P16, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 32, P16, D % 32 / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_intra_slice_reduce::<P16, m![D / 32, D % 32 / 4], m![D % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![D / 32, D % 32 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// Gathers one row's keys and values from the native FP8 pools and attends its query. The output
/// is BF16 `[Kv, G, D]` in head order, ready for `qwen4_tail::gate_out`.
#[device(chip = 1)]
pub fn attend_rows(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table,
    query: &Query,
    bias: &Bias,
    out: &mut AttendedRows,
) {
    let gathered: GatheredKeys<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    let gathered = Convert::<bf16>::default().forward(device, gathered);
    // SAFETY: four gathered blocks define every one of the slice's 16 positions.
    let k: DmTensor<bf16, Chip, Cl, Sl, m![P16, D]> = unsafe { gathered.reshape() };
    let v: GatheredValues<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    let gathered = Convert::<bf16>::default().forward(device, v);
    // SAFETY: the panel and position labels retain the gather's physical element mapping.
    let v: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P16, D % 32]> = unsafe { gathered.reshape() };
    let q: Dm<m![G, D]> = query.to_dm(&mut device.tdma);
    let b: Dm<m![P16]> = bias.to_dm(&mut device.tdma);
    let b = bias_vrf(device, &b);
    for g in 0..G::SIZE {
        let qg = self::query(device, &q, g);
        let s = scores(device, &k, &qg, &b);
        let m = total(
            device,
            &s,
            IntraSliceReduceOpF32::Max,
            InterSliceReduceOpF32::Max,
        );
        let e = exponent(device, &s, &m);
        let l = total(
            device,
            &e,
            IntraSliceReduceOpF32::Add,
            InterSliceReduceOpF32::Add,
        );
        let w = weights(device, &e, &l);
        let o = weighted_bf16(device, &v, &w);
        o.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![G], 1, m![Kv, 1 #{!} 8, D]>(g),
        );
    }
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

/// Raw FP8 key and value pools for checking paged decode attention layer by layer.
pub struct KvDecodeAttention {
    keys: Vec<HbmBuffer>,
    values: Vec<HbmBuffer>,
    pages: usize,
}

impl KvDecodeAttention {
    /// Allocates every attention layer's key and value pools with `pages` physical pages.
    pub fn new(device: &mut Device, pages: usize) -> io::Result<Self> {
        if pages == 0 || pages > MAX_PAGES {
            return Err(invalid(format!(
                "a pool holds 1 to {MAX_PAGES} pages, not {pages}"
            )));
        }
        let mut keys = Vec::with_capacity(ATTN_LAYERS);
        let mut values = Vec::with_capacity(ATTN_LAYERS);
        for _ in 0..ATTN_LAYERS {
            keys.push(HbmBuffer::alloc(device, pages * PAGE_BYTES).map_err(io::Error::other)?);
            values.push(HbmBuffer::alloc(device, pages * PAGE_BYTES).map_err(io::Error::other)?);
        }
        Ok(Self {
            keys,
            values,
            pages,
        })
    }

    /// Uploads one layer's complete raw E4M3 key and value pool byte arrays.
    pub async fn upload(
        &self,
        device: &mut Device,
        layer: usize,
        keys: &[u8],
        values: &[u8],
    ) -> io::Result<()> {
        let expected = self.pages * PAGE_BYTES;
        if keys.len() != expected || values.len() != expected {
            return Err(invalid(format!(
                "key and value pools must each hold {expected} bytes"
            )));
        }
        let key_pool = self
            .keys
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let value_pool = self
            .values
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let mut key_pool = key_pool.alias(..).map_err(io::Error::other)?;
        let mut value_pool = value_pool.alias(..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm(vec![
                (keys, key_pool.slice_mut(0, ..).map_err(io::Error::other)?),
                (
                    values,
                    value_pool.slice_mut(0, ..).map_err(io::Error::other)?,
                ),
            ])
            .await
            .map_err(io::Error::other)
    }

    /// Runs one row and returns its BF16 output in `[Kv, G, D]` head order.
    pub async fn run(
        &self,
        device: &mut Device,
        layer: usize,
        query: Vec<f32>,
        entries: &[i32; ENTRIES],
        bias: Vec<f32>,
    ) -> io::Result<Vec<bf16>> {
        let key_pool = self
            .keys
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let value_pool = self
            .values
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let query: Query = upload(device, query).await?;
        let table: Table = upload(device, decode_table(entries)).await?;
        let bias: Bias = upload(device, decode_bias(&bias)).await?;
        let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(
            attend_rows,
            (
                &mut *device,
                key_pool,
                value_pool,
                &table,
                &query,
                &bias,
                &mut out,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        Ok(out
            .to_host::<m![Kv, G, D]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec())
    }
}
