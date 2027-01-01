//! Qwen4 decode attention over the shared paged FP8 cache, one query row a launch.
//!
//! This keeps [`super::qwen4_attn`]'s score, softmax and weighted-value structure. A slice holds
//! four four-token QSA blocks (16 positions): picked entries `2s` and `2s + 1`, then the tail in
//! slice 0 or hidden readable filler elsewhere, then a fourth hidden readable filler. Gathering the
//! fourth block defines every key and value, so hidden positions cannot introduce NaNs. Keys and
//! values convert exactly from E4M3 to BF16 and reduce over 256 slices.

use super::qwen4_attn::{AttendedRows, Cache, D, G, Kv, Ps, Query};
use super::qwen4_prefill::Chunk as UnionChunk;
use super::qwen4_kvpool::{ATTN_LAYERS, ENTRIES, MAX_PAGES, PAGE_BYTES, PICKED, QSA_BLOCK};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::pointwise::cast::Convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::sync::OnceLock;

mod host;
pub use host::{
    decode_bias, decode_bias2, decode_bias3, decode_table, decode_table2, decode_table3, reference,
};

axes![P16 = 16, E4 = 4, E2 = 2, E1 = 1, B4 = 4, R16 = 16, R128 = 128];
// The two- and three-block kernels: a slice gathers `E` blocks of four tokens.
axes![P12 = 12, P8 = 8, E3 = 3];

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
pub(super) type BlockPayload = m![B4, Kv, D];

/// The kernel's `[256, 4]` table of block byte offsets, built by [`decode_table`].
pub type Table = HbmTensor<i32, Chip, m![Ps, E4]>;
/// The kernel's `[256, 16]` additive position bias, built by [`decode_bias`].
pub type Bias = HbmTensor<f32, Chip, m![Ps, P16]>;
/// One launch's stacked per-row tables.
pub type Tables<R> = HbmTensor<i32, Chip, m![R, Ps, E4]>;
/// One launch's stacked per-row biases.
pub type Biases<R> = HbmTensor<f32, Chip, m![R, Ps, P16]>;
/// One launch's query rows in the same order as its tables and biases.
pub type Queries<R> = HbmTensor<f32, Chip, m![R, Kv, G, D]>;
/// One launch's BF16 outputs, each in the per-row kernel's head order.
pub type AttendedMany<R> = HbmTensor<bf16, Chip, m![R, Kv, G, D]>;
/// The three-block kernel's `[256, 3]` table of block byte offsets, built by [`decode_table3`].
pub type Table3 = HbmTensor<i32, Chip, m![Ps, E3]>;
/// The three-block kernel's `[256, 12]` additive position bias, built by [`decode_bias3`].
pub type Bias3 = HbmTensor<f32, Chip, m![Ps, P12]>;
/// The two-block kernel's `[256, 2]` table of block byte offsets, built by [`decode_table2`].
pub type Table2 = HbmTensor<i32, Chip, m![Ps, E2]>;
/// The two-block kernel's `[256, 8]` additive position bias, built by [`decode_bias2`].
pub type Bias2 = HbmTensor<f32, Chip, m![Ps, P8]>;

/// Whether rows take the two- and three-block kernels (`QWEN4_ATTN23=0` keeps [`attend_rows_g8`]
/// and its layouts for every row). Read once.
fn attn23() -> bool {
    static ATTN23: OnceLock<bool> = OnceLock::new();
    *ATTN23.get_or_init(|| std::env::var("QWEN4_ATTN23").as_deref() != Ok("0"))
}

/// The blocks a slice gathers for a row at `position`, and with it the row's table, bias and
/// kernel: two while the row's complete blocks plus the tail fit in 512 places (at most 511
/// complete), three otherwise, and four — [`attend_rows_g8`] — with the kernels off. Every place
/// that builds a table or a bias for `Place::decode_table`/`decode_bias` and the launch of
/// `submit_attention_row` ask this one function for the same position.
pub fn blocks_a_slice(position: usize) -> usize {
    if !attn23() {
        return 4;
    }
    let complete = (position + 1) / QSA_BLOCK;
    if complete < PICKED {
        2
    } else {
        3
    }
}

/// The buffer's first bytes as a tensor of mapping `A`: the e2 and e3 tables and biases are
/// smaller than the `decode_table` and `decode_bias` buffers and live at their start.
pub fn prefix_tensor<D: MaterializableScalar, A: M>(
    buffer: &HbmBuffer,
) -> io::Result<HbmTensor<D, Chip, A>> {
    HbmTensor::try_from(
        buffer
            .alias(..HbmTensor::<D, Chip, A>::size())
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)
}

/// A row's table at `position` as little-endian bytes for the front of its `decode_table` buffer:
/// [`blocks_a_slice`] picks the layout, so the bytes match the kernel the engine launches for the
/// row, and the buffer keeps its size behind them.
pub fn table_bytes(position: usize, entries: &[i32; ENTRIES]) -> Vec<u8> {
    let table: Vec<i32> = match blocks_a_slice(position) {
        2 => decode_table2(entries),
        3 => decode_table3(entries),
        _ => decode_table(entries),
    };
    le_bytes(&table, |v| v.to_le_bytes())
}

/// `values` as bytes, into one allocation of the right size.
pub(crate) fn le_bytes<T: Copy>(values: &[T], bytes: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; values.len() * 4];
    for (value, to) in values.iter().zip(out.chunks_exact_mut(4)) {
        to.copy_from_slice(&bytes(*value));
    }
    out
}

/// A row's 513 x 4 bias at `position` as little-endian bytes for the front of its `decode_bias`
/// buffer: [`blocks_a_slice`] picks the layout, as in [`table_bytes`].
pub fn bias_bytes(position: usize, bias: &[f32]) -> Vec<u8> {
    let bias: Vec<f32> = match blocks_a_slice(position) {
        2 => decode_bias2(bias),
        3 => decode_bias3(bias),
        _ => decode_bias(bias),
    };
    le_bytes(&bias, |v| v.to_le_bytes())
}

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

struct LoadedRow {
    keys: GatheredKeys<f8e4m3>,
    values: GatheredValues<f8e4m3>,
    query: Dm<m![G, D]>,
    bias: Dm<m![P16]>,
}

fn load_row(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table,
    query: Dm<m![G, D]>,
    bias: Dm<m![P16]>,
) -> LoadedRow {
    let keys: GatheredKeys<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    let values: GatheredValues<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    LoadedRow {
        keys,
        values,
        query,
        bias,
    }
}

fn attend_loaded_row(device: &mut Device, row: LoadedRow, out: &mut AttendedRows) {
    let gathered = Convert::<bf16>::default().forward(device, row.keys);
    // SAFETY: four gathered blocks define every one of the slice's 16 positions.
    let keys: DmTensor<bf16, Chip, Cl, Sl, m![P16, D]> = unsafe { gathered.reshape() };
    let gathered = Convert::<bf16>::default().forward(device, row.values);
    // SAFETY: the panel and position labels retain the gather's physical element mapping.
    let values: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P16, D % 32]> =
        unsafe { gathered.reshape() };
    let b = bias_vrf(device, &row.bias);
    for g in 0..G::SIZE {
        let qg = self::query(device, &row.query, g);
        let s = scores(device, &keys, &qg, &b);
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
        let o = weighted_bf16(device, &values, &w);
        o.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![G], 1, m![Kv, 1 #{!} 8, D]>(g),
        );
    }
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
    let query = query.to_dm(&mut device.tdma);
    let bias = bias.to_dm(&mut device.tdma);
    let row = load_row(device, key_pool, value_pool, table, query, bias);
    attend_loaded_row(device, row, out);
}

// ---- All eight query groups in one pass each (innergate, 2026-12-23). A pass that reduces over the
// 256 slices costs ~2.3k cycles whatever it carries, and `attend_loaded_row` runs three a group.

type Halves = m![G / 4];
type Gq = m![G % 4];

pub(in crate::decoder) fn query4(device: &mut Device, q: &Dm<m![G, D]>, h: usize) -> Vrf<m![G % 4, D]> {
    device
        .sub
        .begin(q.view().tile::<Halves, 1, m![1 # 2, G % 4, D]>(h))
        .fetch::<m![G % 4, D / 8], m![D % 8]>()
        .collect::<m![G % 4, D / 8], m![D % 8]>()
        .to_vrf()
}

/// `scores` of groups `4 h..4 h + 4` into their half of `out`.
fn scores4(
    device: &mut Device,
    k: &DmTensor<bf16, Chip, Cl, Sl, m![P16, D]>,
    q: &Vrf<m![G % 4, D]>,
    bias: &Vrf<m![P16]>,
    out: &mut Dm<m![G, P16, 1 # 8]>,
    h: usize,
) {
    device
        .main
        .begin(k.view())
        .fetch::<m![G % 4, P16, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G % 4, P16, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G % 4, P16, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_intra_slice_reduce::<D, m![G % 4, P16], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit_view(out.view_mut().tile::<Halves, 1, m![1 #{!} 2, G % 4, P16, 1 # 8]>(h));
}

/// `total` of every group, one value each, in every slice.
fn total8(
    device: &mut Device,
    x: &Dm<m![G, P16, 1 # 8]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> Vrf<m![G, 1 # 8]> {
    let reduced: Reduced<m![G, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![G, P16], One>()
        .collect::<m![G, P16], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P16, m![G], m![1 # 4]>(op)
        .vector_widen_pad::<One>()
        .vector_inter_slice_reduce::<m![1 # 256], m![G]>(across)
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: every slice of a cluster holds the cluster's totals.
    let reduced: Dm<m![G, 1 # 8]> = unsafe { reduced.reshape() };
    device
        .sub
        .begin(reduced.view())
        .fetch::<m![G], One>()
        .collect::<m![G], One>()
        .to_vrf()
}

fn exponent8(
    device: &mut Device,
    x: &Dm<m![G, P16, 1 # 8]>,
    m: &Vrf<m![G, 1 # 8]>,
) -> Dm<m![G, P16, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![G, P16], One>()
        .collect::<m![G, P16], One>()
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

fn weights8(
    device: &mut Device,
    e: &Dm<m![G, P16, 1 # 8]>,
    l: &Vrf<m![G, 1 # 8]>,
) -> Vrf<m![G, P16, 1 # 8]> {
    let w: Dm<m![G, P16, 1 # 8]> = device
        .main
        .begin(e.view())
        .fetch::<m![G, P16], One>()
        .collect::<m![G, P16], One>()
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
        .fetch::<m![G, P16], One>()
        .collect::<m![G, P16], One>()
        .to_vrf()
}

fn weighted8(
    device: &mut Device,
    v: &DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P16, D % 32]>,
    w: &Vrf<m![G, P16, 1 # 8]>,
) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![G, D]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![G, D / 32, P16, D % 32 / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![G, D / 32, P16, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G, D / 32, P16, D % 32 / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_intra_slice_reduce::<P16, m![G, D / 32, D % 32 / 4], m![D % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![G, D / 32, D % 32 / 8], m![D % 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![G, D / 32, D % 32 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// `attend_loaded_row` with the groups together.
fn attend_loaded_row8(device: &mut Device, row: LoadedRow, out: &mut AttendedRows) {
    let o = attend_groups(device, row);
    o.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn attend_groups(
    device: &mut Device,
    row: LoadedRow,
) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![G, D]> {
    let gathered = Convert::<bf16>::default().forward(device, row.keys);
    // SAFETY: as in `attend_loaded_row`.
    let keys: DmTensor<bf16, Chip, Cl, Sl, m![P16, D]> = unsafe { gathered.reshape() };
    let gathered = Convert::<bf16>::default().forward(device, row.values);
    // SAFETY: as in `attend_loaded_row`.
    let values: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P16, D % 32]> =
        unsafe { gathered.reshape() };
    let mut s: Dm<m![G, P16, 1 # 8]> = DmTensor::new();
    {
        let b = bias_vrf(device, &row.bias);
        let q = query4(device, &row.query, 0);
        scores4(device, &keys, &q, &b, &mut s, 0);
        drop(q);
        let q = query4(device, &row.query, 1);
        scores4(device, &keys, &q, &b, &mut s, 1);
    }
    let m = total8(device, &s, IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max);
    let e = exponent8(device, &s, &m);
    let l = total8(device, &e, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
    let w = weights8(device, &e, &l);
    weighted8(device, &values, &w)
}

/// The query in every slice, through the switch: a DMA to 256 slices writes 256 copies (4 MB, ~220 us
/// measured, though the mapping estimates 16k cycles).
fn spread_query(device: &mut Device, query: &Query) -> Dm<m![G, D]> {
    let pieces = query.to_dm(&mut device.tdma);
    spread_pieces(device, &pieces)
}

fn spread_pieces(
    device: &mut Device,
    pieces: &DmTensor<f32, Chip, Cl, m![G, D / 8], m![D % 8]>,
) -> Dm<m![G, D]> {
    device
        .main
        .begin(pieces.view())
        .fetch::<m![1], m![D % 8]>()
        .switch::<Sl, m![G, D / 8]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![G, D / 8], m![D % 8]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// `attend_rows` with the groups together.
#[device(chip = 1)]
pub fn attend_rows_g8(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table,
    query: &Query,
    bias: &Bias,
    out: &mut AttendedRows,
) {
    let query = spread_query(device, query);
    let bias = bias.to_dm(&mut device.tdma);
    let row = load_row(device, key_pool, value_pool, table, query, bias);
    attend_loaded_row8(device, row, out);
}

/// The decode attention passes for one block count, written once for any number of blocks: a
/// module per kernel with the `$P` position axis, the `$E` block axis, the `$Table` and `$Bias`
/// mappings and the `#[device]` entry `$kernel`. The passes and their order are `attend_groups`'s:
/// Convert keys, Convert values, scores4 twice, total8 Max, exponent8, total8 Add, weights8,
/// weighted8, with the query spread through the switch (`spread_query`).
macro_rules! attend_blocks {
    ($m:ident, $kernel:ident, $P:ident, $E:ident, $Table:ty, $Bias:ty) => {
        pub mod $m {
            use super::*;

            pub(in crate::decoder) type Positions = m![$E, B4];
            pub(in crate::decoder) type Keys<T> =
                DmTensor<T, Chip, Cl, Sl, m![{ Positions }, D]>;
            pub(in crate::decoder) type Values<T> =
                DmTensor<T, Chip, Cl, Sl, m![D / 32, { Positions }, D % 32]>;

            /// Four positions a flit: twelve are no whole number of eights.
            pub(in crate::decoder) fn bias_vrf(device: &mut Device, b: &Dm<m![$P]>) -> Vrf<m![$P / 4, $P % 4 # 8]> {
                device
                    .sub
                    .begin(b.view())
                    .fetch::<m![$P / 4], m![$P % 4]>()
                    .collect::<m![$P / 4], m![$P % 4 # 8]>()
                    .to_vrf()
            }

            /// `scores` of groups `4 h..4 h + 4` into their half of `out`.
            fn scores4(
                device: &mut Device,
                k: &DmTensor<bf16, Chip, Cl, Sl, m![$P, D]>,
                q: &Vrf<m![G % 4, D]>,
                bias: &Vrf<m![$P / 4, $P % 4 # 8]>,
                out: &mut Dm<m![G, $P, 1 # 8]>,
                h: usize,
            ) {
                device
                    .main
                    .begin(k.view())
                    .fetch::<m![G % 4, $P, D / 8], m![D % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![G % 4, $P, D / 8], m![D % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![G % 4, $P, D / 4], m![D % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
                    .vector_fp_binary(FpBinaryOp::AddF, bias)
                    .vector_intra_slice_reduce::<D, m![G % 4, $P], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<One>()
                    .vector_final()
                    .commit_trim::<One>()
                    .commit_view(
                        out.view_mut()
                            .tile::<Halves, 1, m![1 #{!} 2, G % 4, $P, 1 # 8]>(h),
                    );
            }

            /// `total` of every group, one value each, in every slice.
            fn total8(
                device: &mut Device,
                x: &Dm<m![G, $P, 1 # 8]>,
                op: IntraSliceReduceOpF32,
                across: InterSliceReduceOpF32,
            ) -> Vrf<m![G, 1 # 8]> {
                let reduced: Reduced<m![G, 1 # 8]> = device
                    .main
                    .begin(x.view())
                    .fetch::<m![G, $P], One>()
                    .collect::<m![G, $P], One>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_intra_slice_reduce::<$P, m![G], m![1 # 4]>(op)
                    .vector_widen_pad::<One>()
                    .vector_inter_slice_reduce::<m![1 # 256], m![G]>(across)
                    .vector_final()
                    .commit_trim::<One>()
                    .commit();
                // SAFETY: every slice of a cluster holds the cluster's totals.
                let reduced: Dm<m![G, 1 # 8]> = unsafe { reduced.reshape() };
                device
                    .sub
                    .begin(reduced.view())
                    .fetch::<m![G], One>()
                    .collect::<m![G], One>()
                    .to_vrf()
            }

            fn exponent8(
                device: &mut Device,
                x: &Dm<m![G, $P, 1 # 8]>,
                m: &Vrf<m![G, 1 # 8]>,
            ) -> Dm<m![G, $P, 1 # 8]> {
                device
                    .main
                    .begin(x.view())
                    .fetch::<m![G, $P], One>()
                    .collect::<m![G, $P], One>()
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

            fn weights8(
                device: &mut Device,
                e: &Dm<m![G, $P, 1 # 8]>,
                l: &Vrf<m![G, 1 # 8]>,
            ) -> Vrf<m![G, $P, 1 # 8]> {
                let w: Dm<m![G, $P, 1 # 8]> = device
                    .main
                    .begin(e.view())
                    .fetch::<m![G, $P], One>()
                    .collect::<m![G, $P], One>()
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
                    .fetch::<m![G, $P], One>()
                    .collect::<m![G, $P], One>()
                    .to_vrf()
            }

            pub(in crate::decoder) fn weighted8(
                device: &mut Device,
                v: &DmTensor<bf16, Chip, Cl, Sl, m![D / 32, $P, D % 32]>,
                w: &Vrf<m![G, $P, 1 # 8]>,
            ) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![G, D]> {
                device
                    .main
                    .begin(v.view())
                    .fetch::<m![G, D / 32, $P, D % 32 / 8], m![D % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![G, D / 32, $P, D % 32 / 8], m![D % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![G, D / 32, $P, D % 32 / 4], m![D % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
                    .vector_intra_slice_reduce::<$P, m![G, D / 32, D % 32 / 4], m![D % 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_concat::<m![G, D / 32, D % 32 / 8], m![D % 8]>()
                    .vector_inter_slice_reduce::<m![1 # 256], m![G, D / 32, D % 32 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_final()
                    .cast::<bf16, m![D % 8 # 16]>()
                    .commit_trim::<m![D % 8]>()
                    .commit()
            }

            /// `attend_groups` with `$E` blocks a slice: the same passes in the same order over
            /// the `$P` positions.
            pub(in crate::decoder) fn attend_groups(
                device: &mut Device,
                keys: Keys<f8e4m3>,
                values: Values<f8e4m3>,
                query: Dm<m![G, D]>,
                bias: Dm<m![$P]>,
            ) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![G, D]> {
                let gathered = Convert::<bf16>::default().forward(device, keys);
                // SAFETY: the gathered blocks define every one of the slice's positions.
                let keys: DmTensor<bf16, Chip, Cl, Sl, m![$P, D]> =
                    unsafe { gathered.reshape() };
                let gathered = Convert::<bf16>::default().forward(device, values);
                // SAFETY: the panel and position labels retain the gather's physical element mapping.
                let values: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, $P, D % 32]> =
                    unsafe { gathered.reshape() };
                let mut s: Dm<m![G, $P, 1 # 8]> = DmTensor::new();
                {
                    let b = bias_vrf(device, &bias);
                    let q = query4(device, &query, 0);
                    scores4(device, &keys, &q, &b, &mut s, 0);
                    drop(q);
                    let q = query4(device, &query, 1);
                    scores4(device, &keys, &q, &b, &mut s, 1);
                }
                let m = total8(
                    device,
                    &s,
                    IntraSliceReduceOpF32::Max,
                    InterSliceReduceOpF32::Max,
                );
                let e = exponent8(device, &s, &m);
                let l = total8(device, &e, IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add);
                let w = weights8(device, &e, &l);
                weighted8(device, &values, &w)
            }

            /// Gathers one row's keys and values with `$E` blocks a slice and attends its query.
            /// The output is BF16 `[Kv, G, D]` in head order, like [`attend_rows_g8`]'s.
            #[device(chip = 1)]
            pub fn $kernel(
                device: &mut Device,
                key_pool: &HbmBuffer,
                value_pool: &HbmBuffer,
                table: &$Table,
                query: &Query,
                bias: &$Bias,
                out: &mut AttendedRows,
            ) {
                let query = spread_query(device, query);
                let bias = bias.to_dm(&mut device.tdma);
                let keys: Keys<f8e4m3> =
                    HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
                        .by_byte_offsets(table)
                        .to_dm(&mut device.tdma);
                let values: Values<f8e4m3> =
                    HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
                        .by_byte_offsets(table)
                        .to_dm(&mut device.tdma);
                let o = attend_groups(device, keys, values, query, bias);
                o.view().to_hbm_view(&mut device.tdma, out.view_mut());
            }
        }
    };
}

// Three blocks a slice: the old layouts without the fourth block, the visible positions in the
// same places, so the output bits equal `attend_rows_g8`'s.
attend_blocks!(e3, attend_rows_e3, P12, E3, Table3, Bias3);
pub use e3::attend_rows_e3;
// Two blocks a slice: 8 positions for rows whose blocks all fit in 512 places, the tail in the
// last place. The tail is summed in another slice than before, so last bits may differ from g8.
attend_blocks!(e2, attend_rows_e2, P8, E2, Table2, Bias2);
pub use e2::attend_rows_e2;

fn load_row16(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    tables: &Tables<R16>,
    biases: &Biases<R16>,
    row: usize,
) -> (GatheredKeys<f8e4m3>, GatheredValues<f8e4m3>, Dm<m![P16]>) {
    let mut table = Table::new();
    tables
        .view()
        .tile::<m![R16], 1, m![R16 = 1 # R16, Ps, E4]>(row)
        .to_hbm_view(&mut device.tdma, table.view_mut());
    let bias: Dm<m![P16]> = biases
        .view()
        .tile::<m![R16], 1, m![R16 = 1 # R16, Ps, P16]>(row)
        .to_dm(&mut device.tdma);
    let keys: GatheredKeys<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(key_pool)
            .by_byte_offsets(&table)
            .to_dm(&mut device.tdma);
    let values: GatheredValues<f8e4m3> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(value_pool)
            .by_byte_offsets(&table)
            .to_dm(&mut device.tdma);
    (keys, values, bias)
}

fn attend_row16(
    device: &mut Device,
    (keys, values, bias): (GatheredKeys<f8e4m3>, GatheredValues<f8e4m3>, Dm<m![P16]>),
    queries: &Queries<R16>,
    out: &mut AttendedMany<R16>,
    row: usize,
) {
    let pieces: DmTensor<f32, Chip, Cl, m![G, D / 8], m![D % 8]> = queries
        .view()
        .tile::<m![R16], 1, m![R16 = 1 # R16, Kv, G, D]>(row)
        .to_dm(&mut device.tdma);
    let query = spread_pieces(device, &pieces);
    let o = attend_groups(
        device,
        LoadedRow {
            keys,
            values,
            query,
            bias,
        },
    );
    o.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![R16], 1, m![R16 = 1 #{!} R16, Kv, G, D]>(row),
    );
}

/// `attend_rows_g8` for 16 users in one launch, each row's compute over the next row's loads.
#[device(chip = 1)]
pub fn attend_rows16(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    tables: &Tables<R16>,
    queries: &Queries<R16>,
    biases: &Biases<R16>,
    out: &mut AttendedMany<R16>,
) {
    let mut a = load_row16(device, key_pool, value_pool, tables, biases, 0);
    let mut b = load_row16(device, key_pool, value_pool, tables, biases, 1);
    for pair in 0..R16::SIZE / 2 - 1 {
        let row = pair * 2;
        attend_row16(device, a, queries, out, row);
        a = load_row16(device, key_pool, value_pool, tables, biases, row + 2);
        attend_row16(device, b, queries, out, row + 1);
        b = load_row16(device, key_pool, value_pool, tables, biases, row + 3);
    }
    attend_row16(device, a, queries, out, R16::SIZE - 2);
    attend_row16(device, b, queries, out, R16::SIZE - 1);
}

/// Timing probe: `attend_rows`' two gathers alone, stored so they have a use.
#[device(chip = 1)]
pub fn gather_probe(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    table: &Table,
    query: &Query,
    bias: &Bias,
    keys_out: &mut HbmTensor<f8e4m3, Chip, m![Kv, Ps, { Positions }, D]>,
) {
    let query = query.to_dm(&mut device.tdma);
    let bias = bias.to_dm(&mut device.tdma);
    let row = load_row(device, key_pool, value_pool, table, query, bias);
    row.keys.view().to_hbm_view(&mut device.tdma, keys_out.view_mut());
}

/// Timing probe: one gather of four whole blocks a slice, stored so it has a use.
#[device(chip = 1)]
pub fn probe_whole4(
    device: &mut Device,
    pool: &HbmBuffer,
    table: &HbmTensor<i32, Chip, m![Ps, E4]>,
    out: &mut HbmTensor<f8e4m3, Chip, m![Kv, Ps, E4, B4, D]>,
) {
    let got: DmTensor<f8e4m3, Chip, Cl, Sl, m![E4, B4, D]> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    got.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Timing probe: one gather of four blocks a slice in 32-byte strips (the values today), stored so it has a use.
#[device(chip = 1)]
pub fn probe_strips4(
    device: &mut Device,
    pool: &HbmBuffer,
    table: &HbmTensor<i32, Chip, m![Ps, E4]>,
    out: &mut HbmTensor<f8e4m3, Chip, m![Kv, Ps, D / 32, E4, B4, D % 32]>,
) {
    let got: DmTensor<f8e4m3, Chip, Cl, Sl, m![D / 32, E4, B4, D % 32]> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    got.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Timing probe: one gather of two whole blocks a slice, stored so it has a use.
#[device(chip = 1)]
pub fn probe_whole2(
    device: &mut Device,
    pool: &HbmBuffer,
    table: &HbmTensor<i32, Chip, m![Ps, E2]>,
    out: &mut HbmTensor<f8e4m3, Chip, m![Kv, Ps, E2, B4, D]>,
) {
    let got: DmTensor<f8e4m3, Chip, Cl, Sl, m![E2, B4, D]> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    got.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Timing probe: one gather of one whole block a slice, stored so it has a use.
#[device(chip = 1)]
pub fn probe_whole1(
    device: &mut Device,
    pool: &HbmBuffer,
    table: &HbmTensor<i32, Chip, m![Ps, E1]>,
    out: &mut HbmTensor<f8e4m3, Chip, m![Kv, Ps, E1, B4, D]>,
) {
    let got: DmTensor<f8e4m3, Chip, Cl, Sl, m![E1, B4, D]> =
        HbmTensorView::<f8e4m3, Chip, BlockPayload>::gather_buffer(pool)
            .by_byte_offsets(table)
            .to_dm(&mut device.tdma);
    got.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn load_many_row(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    tables: &Tables<R128>,
    queries: &Queries<R128>,
    biases: &Biases<R128>,
    row: usize,
) -> LoadedRow {
    let mut table = Table::new();
    tables
        .view()
        .tile::<m![R128], 1, m![R128 = 1 # R128, Ps, E4]>(row)
        .to_hbm_view(&mut device.tdma, table.view_mut());
    let query: Dm<m![G, D]> = queries
        .view()
        .tile::<m![R128], 1, m![R128 = 1 # R128, Kv, G, D]>(row)
        .to_dm(&mut device.tdma);
    let bias: Dm<m![P16]> = biases
        .view()
        .tile::<m![R128], 1, m![R128 = 1 # R128, Ps, P16]>(row)
        .to_dm(&mut device.tdma);
    load_row(device, key_pool, value_pool, &table, query, bias)
}

fn store_many_row(device: &mut Device, row: LoadedRow, out: &mut AttendedMany<R128>, at: usize) {
    let mut attended = AttendedRows::new();
    attend_loaded_row(device, row, &mut attended);
    attended.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![R128], 1, m![R128 = 1 #{!} R128, Kv, G, D]>(at),
    );
}

/// Attends 128 independent rows in one launch, preserving [`attend_rows`]' arithmetic and output
/// layout for each row. Two live row buffers let each row's compute overlap the next row's DMA.
#[device(chip = 1)]
pub fn attend_rows128(
    device: &mut Device,
    key_pool: &HbmBuffer,
    value_pool: &HbmBuffer,
    tables: &Tables<R128>,
    queries: &Queries<R128>,
    biases: &Biases<R128>,
    out: &mut AttendedMany<R128>,
) {
    let mut a = load_many_row(device, key_pool, value_pool, tables, queries, biases, 0);
    let mut b = load_many_row(device, key_pool, value_pool, tables, queries, biases, 1);
    for pair in 0..R128::SIZE / 2 - 1 {
        let row = pair * 2;
        store_many_row(device, a, out, row);
        a = load_many_row(
            device,
            key_pool,
            value_pool,
            tables,
            queries,
            biases,
            row + 2,
        );
        store_many_row(device, b, out, row + 1);
        b = load_many_row(
            device,
            key_pool,
            value_pool,
            tables,
            queries,
            biases,
            row + 3,
        );
    }
    store_many_row(device, a, out, R128::SIZE - 2);
    store_many_row(device, b, out, R128::SIZE - 1);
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

    /// Runs 128 rows in one launch and returns BF16 `[R, Kv, G, D]` values in row-major order.
    pub async fn run_many(
        &self,
        device: &mut Device,
        layer: usize,
        queries: Vec<f32>,
        entries: Vec<i32>,
        biases: Vec<f32>,
    ) -> io::Result<Vec<bf16>> {
        let rows = R128::SIZE;
        if queries.len() != rows * Kv::SIZE * G::SIZE * D::SIZE
            || entries.len() != rows * ENTRIES
            || biases.len() != rows * ENTRIES * B4::SIZE
        {
            return Err(invalid(format!(
                "expected {rows} rows of queries, 513 table entries and 513x4 biases"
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
        let mut tables = Vec::with_capacity(rows * Table::size() / size_of::<i32>());
        let mut decoded_biases = Vec::with_capacity(rows * Bias::size() / size_of::<f32>());
        for (entries, bias) in entries
            .chunks_exact(ENTRIES)
            .zip(biases.chunks_exact(ENTRIES * B4::SIZE))
        {
            let entries: &[i32; ENTRIES] = entries.try_into().expect("exact table row");
            tables.extend(decode_table(entries));
            decoded_biases.extend(decode_bias(bias));
        }
        let queries: Queries<R128> = upload(device, queries).await?;
        let tables: Tables<R128> = upload(device, tables).await?;
        let biases: Biases<R128> = upload(device, decoded_biases).await?;
        let mut out: AttendedMany<R128> = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(
            attend_rows128,
            (
                &mut *device,
                key_pool,
                value_pool,
                &tables,
                &queries,
                &biases,
                &mut out,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        Ok(out
            .to_host::<m![R128, Kv, G, D]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec())
    }

    /// Runs the same 128 rows through union windows of 512 block offsets, for differential checks.
    pub async fn run_union(
        &self,
        device: &mut Device,
        layer: usize,
        queries: Vec<f32>,
        entries: Vec<i32>,
        biases: Vec<f32>,
        offsets: Vec<i32>,
        union: usize,
    ) -> io::Result<Vec<bf16>> {
        if queries.len() != R128::SIZE * Kv::SIZE * G::SIZE * D::SIZE || union.div_ceil(512) > 24 {
            return Err(invalid("union queries or window count out of range"));
        }
        let key_pool = self
            .keys
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let value_pool = self
            .values
            .get(layer)
            .ok_or_else(|| invalid("layer out of range"))?;
        let mut plan =
            super::qwen4_union_attn::UnionPlan::from_tables(&entries, &biases, offsets, union)?;
        let queries: super::qwen4_chunk_attn::Queries = upload(device, queries).await?;
        let mut eye = vec![bf16::from_f32(0.0); 256 * 256];
        for i in 0..256 {
            eye[i * 257] = bf16::from_f32(1.0);
        }
        let identity: super::qwen4_chunk_attn::Identity = upload(device, eye).await?;
        let zeros: super::qwen4_chunk_attn::Zeros = upload(device, vec![0.0; 2048]).await?;
        let zeros_d: super::qwen4_chunk_attn::ZerosD = upload(device, vec![0.0; 256]).await?;
        let mut keys: Cache = HbmTensor::alloc(device).map_err(io::Error::other)?;
        let mut values: Cache = HbmTensor::alloc(device).map_err(io::Error::other)?;
        let mut scratch = super::qwen4_union_attn::UnionScratch::new(device)?;
        let mut out: super::qwen4_chunk_attn::ChunkAttended =
            HbmTensor::alloc(device).map_err(io::Error::other)?;
        super::qwen4_union_attn::attend(
            device,
            &mut plan,
            key_pool,
            value_pool,
            &queries,
            &identity,
            &zeros,
            &zeros_d,
            &mut keys,
            &mut values,
            &mut scratch,
            &mut out,
        )
        .await?;
        Ok(out
            .to_host::<m![UnionChunk, Kv, G, D]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec())
    }
}

/// `attend_rows_g8` against `attend_rows` on random pools, for a scattered and a contiguous table:
/// values that differ (of 4096), non-finite values, and microseconds a launch of both and of the
/// gathers alone (innergate check).
pub async fn g8_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
    // 16,384 blocks: a user's cache at 64k tokens.
    const PAGES: usize = 16384 * BlockPayload::SIZE / PAGE_BYTES;
    let attention = KvDecodeAttention {
        keys: vec![HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?],
        values: vec![HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?],
        pages: PAGES,
    };
    let mut pool = || -> Vec<u8> {
        (0..PAGES * PAGE_BYTES)
            // E4M3 of either sign and magnitude 2^-3 to 2.
            .map(|_| {
                let r = next() >> 32;
                (0x20 + (r % 0x21) as u8) | ((r >> 20) as u8 & 0x80)
            })
            .collect()
    };
    let (keys, values) = (pool(), pool());
    attention.upload(device, 0, &keys, &values).await?;
    let blocks = PAGES * PAGE_BYTES / BlockPayload::SIZE;
    let mut report = Vec::new();
    for scattered in [true, false] {
        let name = if scattered { "scattered" } else { "contiguous" };
        let mut order: Vec<i32> = (0..blocks as i32).collect();
        if scattered {
            for i in (1..blocks).rev() {
                order.swap(i, next() as usize % (i + 1));
            }
        }
        let entries: Vec<i32> =
            order[..ENTRIES].iter().map(|b| b * BlockPayload::SIZE as i32).collect();
        let entries: [i32; ENTRIES] = entries.try_into().expect("entries");
        // The tail block holds two tokens; the other two are hidden.
        let mut bias = vec![0f32; ENTRIES * B4::SIZE];
        bias[ENTRIES * B4::SIZE - 2..].fill(-1e30);
        let query: Vec<f32> = (0..Kv::SIZE * G::SIZE * D::SIZE)
            .map(|_| 0.4 * unit(next()) - 0.2)
            .collect();
        let query: Query = upload(device, query).await?;
        let table: Table = upload(device, decode_table(&entries)).await?;
        let bias: Bias = upload(device, decode_bias(&bias)).await?;
        let (key_pool, value_pool) = (&attention.keys[0], &attention.values[0]);
        let mut rows: Vec<Vec<bf16>> = Vec::new();
        for groups_together in [false, true] {
            let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            // The first launch of a kernel is not timed: it loads its image.
            for round in 0..=n {
                let t = Instant::now();
                let args = (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out);
                if groups_together {
                    launch(attend_rows_g8, args).await.map_err(io::Error::other)?;
                } else {
                    launch(attend_rows, args).await.map_err(io::Error::other)?;
                }
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            let kernel = if groups_together { "attend_rows_g8" } else { "attend_rows" };
            report.push((format!("{name} {kernel} us"), us));
            rows.push(
                out.to_host::<m![Kv, G, D]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec(),
            );
        }
        let count = |f: &dyn Fn(f32, f32) -> bool| {
            rows[0].iter().zip(&rows[1]).filter(|(a, b)| f(a.to_f32(), b.to_f32())).count() as f64
        };
        report.push((format!("{name} values that differ"), count(&|a, b| a != b)));
        report.push((
            format!("{name} non-finite"),
            count(&|a, b| !a.is_finite() || !b.is_finite()),
        ));
        let worst = rows[0]
            .iter()
            .zip(&rows[1])
            .map(|(a, b)| f64::from((a.to_f32() - b.to_f32()).abs()))
            .fold(0.0, f64::max);
        let largest = rows[0].iter().map(|v| f64::from(v.to_f32().abs())).fold(0.0, f64::max);
        report.push((format!("{name} worst difference"), worst));
        report.push((format!("{name} largest value"), largest));
        let mut gathered = HbmTensor::alloc(device).map_err(io::Error::other)?;
        let mut us = 0.0;
        for round in 0..=n {
            let t = Instant::now();
            launch(
                gather_probe,
                (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut gathered),
            )
            .await
            .map_err(io::Error::other)?;
            if round > 0 {
                us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
            }
        }
        report.push((format!("{name} gathers alone us"), us));
        {
            let table: HbmTensor<i32, Chip, m![Ps, E4]> =
                upload(device, (0..256 * 4).map(|i| entries[i % ENTRIES]).collect()).await?;
            let mut out = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            for round in 0..=n {
                let t = Instant::now();
                launch(probe_whole4, (&mut *device, key_pool, &table, &mut out))
                    .await
                    .map_err(io::Error::other)?;
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            report.push((format!("{name} probe_whole4 us"), us));
        }
        {
            let table: HbmTensor<i32, Chip, m![Ps, E4]> =
                upload(device, (0..256 * 4).map(|i| entries[i % ENTRIES]).collect()).await?;
            let mut out = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            for round in 0..=n {
                let t = Instant::now();
                launch(probe_strips4, (&mut *device, key_pool, &table, &mut out))
                    .await
                    .map_err(io::Error::other)?;
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            report.push((format!("{name} probe_strips4 us"), us));
        }
        {
            let table: HbmTensor<i32, Chip, m![Ps, E2]> =
                upload(device, (0..256 * 2).map(|i| entries[i % ENTRIES]).collect()).await?;
            let mut out = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            for round in 0..=n {
                let t = Instant::now();
                launch(probe_whole2, (&mut *device, key_pool, &table, &mut out))
                    .await
                    .map_err(io::Error::other)?;
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            report.push((format!("{name} probe_whole2 us"), us));
        }
        {
            let table: HbmTensor<i32, Chip, m![Ps, E1]> =
                upload(device, (0..256 * 1).map(|i| entries[i % ENTRIES]).collect()).await?;
            let mut out = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            for round in 0..=n {
                let t = Instant::now();
                launch(probe_whole1, (&mut *device, key_pool, &table, &mut out))
                    .await
                    .map_err(io::Error::other)?;
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            report.push((format!("{name} probe_whole1 us"), us));
        }
    }
    // Where do the gathers' ~250 us go: how often one block repeats in a table.
    {
        let (key_pool, value_pool) = (&attention.keys[0], &attention.values[0]);
        let real: Vec<i32> = (0..1024).map(|i| (i * 7 % blocks * BlockPayload::SIZE) as i32).collect();
        for repeats in [1usize, 2, 16, 512, 1024] {
            // `repeats` entries on one block, the others distinct.
            let table: Vec<i32> = (0..1024)
                .map(|i| if i % 4 >= 2 && i / 4 * 2 + i % 4 - 2 < repeats || repeats == 1024 { real[0] } else { real[i] })
                .collect();
            let table: Table = upload(device, table).await?;
            let mut out = HbmTensor::alloc(device).map_err(io::Error::other)?;
            let mut us = 0.0;
            for round in 0..=n {
                let t = Instant::now();
                launch(probe_whole4, (&mut *device, key_pool, &table, &mut out))
                    .await
                    .map_err(io::Error::other)?;
                if round > 0 {
                    us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
                }
            }
            report.push((format!("keys gather, one block {repeats} times us"), us));
        }
        let query: Query = upload(device, vec![0.1; Kv::SIZE * G::SIZE * D::SIZE]).await?;
        let bias: Bias = upload(device, vec![0.0; Ps::SIZE * P16::SIZE]).await?;
        let table: Table = upload(device, real).await?;
        let mut us = [0.0; 3];
        let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
        let mut gathered = HbmTensor::alloc(device).map_err(io::Error::other)?;
        for round in 0..=n {
            let mut lap = [0.0; 3];
            let t = Instant::now();
            launch(attend_rows, (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out))
                .await
                .map_err(io::Error::other)?;
            lap[0] = t.elapsed().as_secs_f64();
            let t = Instant::now();
            launch(attend_rows_g8, (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out))
                .await
                .map_err(io::Error::other)?;
            lap[1] = t.elapsed().as_secs_f64();
            let t = Instant::now();
            launch(gather_probe, (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut gathered))
                .await
                .map_err(io::Error::other)?;
            lap[2] = t.elapsed().as_secs_f64();
            if round > 0 {
                for k in 0..3 {
                    us[k] += lap[k] * 1e6 / n as f64;
                }
            }
        }
        for (name, us) in ["attend_rows", "attend_rows_g8", "gather_probe (old query load)"].iter().zip(us) {
            report.push((format!("all entries distinct: {name} us"), us));
        }
    }
    // 16 users with their own tables, queries and biases, together and one by one.
    let (mut tables, mut biases, mut queries) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..R16::SIZE {
        let entries: Vec<i32> = (0..ENTRIES)
            .map(|_| (next() as usize % blocks * BlockPayload::SIZE) as i32)
            .collect();
        tables.push(decode_table(&entries.try_into().expect("entries")));
        let mut bias = vec![0f32; ENTRIES * B4::SIZE];
        let hidden = next() as usize % 4;
        bias[ENTRIES * B4::SIZE - hidden..].fill(-1e30);
        biases.push(decode_bias(&bias));
        queries.push(
            (0..Kv::SIZE * G::SIZE * D::SIZE)
                .map(|_| 0.4 * unit(next()) - 0.2)
                .collect::<Vec<f32>>(),
        );
    }
    let (key_pool, value_pool) = (&attention.keys[0], &attention.values[0]);
    let all_tables: Tables<R16> = upload(device, tables.concat()).await?;
    let all_biases: Biases<R16> = upload(device, biases.concat()).await?;
    let all_queries: Queries<R16> = upload(device, queries.concat()).await?;
    let mut all: AttendedMany<R16> = HbmTensor::alloc(device).map_err(io::Error::other)?;
    let mut us = 0.0;
    for round in 0..=n {
        let t = Instant::now();
        launch(
            attend_rows16,
            (
                &mut *device,
                key_pool,
                value_pool,
                &all_tables,
                &all_queries,
                &all_biases,
                &mut all,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        if round > 0 {
            us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
        }
    }
    {
        let distinct: Vec<i32> = (0..R16::SIZE * 1024)
            .map(|i| (i * 7 % blocks * BlockPayload::SIZE) as i32)
            .collect();
        let tables: Tables<R16> = upload(device, distinct).await?;
        let mut other: AttendedMany<R16> = HbmTensor::alloc(device).map_err(io::Error::other)?;
        let mut us = 0.0;
        for round in 0..=n {
            let t = Instant::now();
            launch(
                attend_rows16,
                (&mut *device, key_pool, value_pool, &tables, &all_queries, &all_biases, &mut other),
            )
            .await
            .map_err(io::Error::other)?;
            if round > 0 {
                us += t.elapsed().as_secs_f64() * 1e6 / n as f64;
            }
        }
        report.push(("16 users, all entries distinct: attend_rows16 us".into(), us));
    }
    let all = all
        .to_host::<m![R16, Kv, G, D]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_vec();
    let mut differ = 0;
    for (row, got) in all.chunks_exact(Kv::SIZE * G::SIZE * D::SIZE).enumerate() {
        let query: Query = upload(device, queries[row].clone()).await?;
        let table: Table = upload(device, tables[row].clone()).await?;
        let bias: Bias = upload(device, biases[row].clone()).await?;
        let mut out: AttendedRows = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(
            attend_rows,
            (&mut *device, key_pool, value_pool, &table, &query, &bias, &mut out),
        )
        .await
        .map_err(io::Error::other)?;
        let want = out
            .to_host::<m![Kv, G, D]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec();
        differ += got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    report.push(("16 users values that differ (of 65536)".into(), differ as f64));
    report.push(("16 users attend_rows16 us".into(), us));
    Ok(report)
}

/// `attend_rows_e2` and `attend_rows_e3` against `attend_rows_g8` on the same random pools with
/// the blocks scattered (innergate check), in the form of [`g8_check`]: three rows — a full sparse
/// one (512 scattered picks and a tail with two visible tokens, e3 only), a 511-complete-block
/// dense one and a 5-complete-block one whose other entries cycle over the five blocks hidden
/// (both built by [`super::qwen4_kvpool`]'s `dense_entries` and `dense_bias` rules, e3 and e2).
/// Every run starts from 0xff bytes and runs twice, so a value no kernel writes stays NaN. The
/// report carries the bits and values against g8, the non-finite counts, and the microseconds a
/// launch of each of the three takes on the 511 row (n launches submitted together and awaited,
/// the first launch of a kernel not timed).
pub async fn attn23_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;
    // 16,384 blocks: a user's cache at 64k tokens, as in g8_check.
    const PAGES: usize = 16384 * BlockPayload::SIZE / PAGE_BYTES;
    let attention = KvDecodeAttention {
        keys: vec![HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?],
        values: vec![HbmBuffer::alloc(device, PAGES * PAGE_BYTES).map_err(io::Error::other)?],
        pages: PAGES,
    };
    let mut pool = || -> Vec<u8> {
        (0..PAGES * PAGE_BYTES)
            // E4M3 of either sign and magnitude 2^-3 to 2.
            .map(|_| {
                let r = next() >> 32;
                (0x20 + (r % 0x21) as u8) | ((r >> 20) as u8 & 0x80)
            })
            .collect()
    };
    let (keys, values) = (pool(), pool());
    attention.upload(device, 0, &keys, &values).await?;
    let blocks = PAGES * PAGE_BYTES / BlockPayload::SIZE;
    let (key_pool, value_pool) = (&attention.keys[0], &attention.values[0]);
    let query: Vec<f32> = (0..Kv::SIZE * G::SIZE * D::SIZE)
        .map(|_| 0.4 * unit(next()) - 0.2)
        .collect();
    let query: Query = upload(device, query).await?;
    let total = Kv::SIZE * G::SIZE * D::SIZE;

    /// One kernel twice on one row: every run starts from 0xff bytes, so a value the kernel does
    /// not write stays NaN; the second run's output is the one returned.
    macro_rules! rows_of {
        ($device:expr, $key:expr, $value:expr, $query:expr, $kernel:expr, $table:expr, $bias:expr) =>
        {{
            let mut out: AttendedRows =
                HbmTensor::alloc($device).map_err(io::Error::other)?;
            for _ in 0..2 {
                let filler: HostTensor<bf16, m![Kv, G, D]> = HostTensor::from_vec(
                    vec![bf16::from_bits(0xffff); Kv::SIZE * G::SIZE * D::SIZE],
                );
                filler
                    .to_hbm::<Chip, m![Kv, G, D]>(&mut $device.pdma)
                    .output(&mut out)
                    .await
                    .map_err(io::Error::other)?;
                launch($kernel, (&mut *$device, $key, $value, $table, $query, $bias, &mut out))
                    .await
                    .map_err(io::Error::other)?;
            }
            out.to_host::<m![Kv, G, D]>(&mut $device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        }};
    }

    /// One kernel's microseconds a launch: the first launch is not timed (it loads the image),
    /// then `$n` launches are submitted together and awaited. The output starts as 0xff bytes.
    macro_rules! timed {
        ($device:expr, $n:expr, $key:expr, $value:expr, $query:expr, $name:expr, $kernel:expr, $table:expr, $bias:expr) =>
        {{
            let mut out: AttendedRows =
                HbmTensor::alloc($device).map_err(io::Error::other)?;
            let filler: HostTensor<bf16, m![Kv, G, D]> = HostTensor::from_vec(
                vec![bf16::from_bits(0xffff); Kv::SIZE * G::SIZE * D::SIZE],
            );
            filler
                .to_hbm::<Chip, m![Kv, G, D]>(&mut $device.pdma)
                .output(&mut out)
                .await
                .map_err(io::Error::other)?;
            launch($kernel, (&mut *$device, $key, $value, $table, $query, $bias, &mut out))
                .await
                .map_err(io::Error::other)?;
            // The chip starts on the first launch while the others are still submitted.
            let t = Instant::now();
            let mut submitted = Vec::with_capacity($n);
            for _ in 0..$n {
                submitted.push(
                    launch($kernel, (&mut *$device, $key, $value, $table, $query, $bias, &mut out))
                        .submit(),
                );
            }
            for work in submitted {
                work.await.map_err(io::Error::other)?;
            }
            (
                format!("{} us", $name),
                t.elapsed().as_secs_f64() * 1e6 / $n as f64,
            )
        }};
    }

    let bits = |a: &[bf16], b: &[bf16]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let nonfinite = |rows: &[bf16]| {
        rows.iter().filter(|v| !v.to_f32().is_finite()).count()
    };

    // "full": 512 scattered picks and a tail with two visible tokens, as g8_check scatters.
    let mut order: Vec<i32> = (0..blocks as i32).collect();
    for i in (1..blocks).rev() {
        order.swap(i, next() as usize % (i + 1));
    }
    let full_entries: [i32; ENTRIES] = order[..ENTRIES]
        .iter()
        .map(|b| b * BlockPayload::SIZE as i32)
        .collect::<Vec<_>>()
        .try_into()
        .expect("entries");
    let mut full_bias = vec![0f32; ENTRIES * B4::SIZE];
    full_bias[ENTRIES * B4::SIZE - 2..].fill(-1e30);

    // The dense rows' entries and biases, by qwen4_kvpool's dense_entries and dense_bias rules
    // over the pool's blocks in order: "511" is 511 complete blocks and a tail with two visible
    // tokens, "5" is five complete blocks and the tail, the other entries cycling over them.
    let dense_form = |position: usize| -> ([i32; ENTRIES], Vec<f32>) {
        let complete = (position + 1) / QSA_BLOCK;
        let mut entries: [i32; ENTRIES] =
            std::array::from_fn(|at| ((at % complete) * BlockPayload::SIZE) as i32);
        entries[PICKED] = ((position / QSA_BLOCK) * BlockPayload::SIZE) as i32;
        let mut bias = vec![-1e30f32; ENTRIES * B4::SIZE];
        bias[..complete * B4::SIZE].fill(0.0);
        if (position + 1) % B4::SIZE != 0 {
            let own = position % B4::SIZE;
            bias[PICKED * B4::SIZE..PICKED * B4::SIZE + own + 1].fill(0.0);
        }
        (entries, bias)
    };
    let (n511_entries, n511_bias) = dense_form(2045);
    let (n5_entries, n5_bias) = dense_form(21);

    let mut report = Vec::new();
    for (case, entries, bias513) in [
        ("full", &full_entries, full_bias.as_slice()),
        ("511", &n511_entries, n511_bias.as_slice()),
        ("5", &n5_entries, n5_bias.as_slice()),
    ] {
        let table: Table = upload(device, decode_table(entries)).await?;
        let bias: Bias = upload(device, decode_bias(bias513)).await?;
        let g8 = rows_of!(device, key_pool, value_pool, &query, attend_rows_g8, &table, &bias);
        let e3_table: Table3 = upload(device, decode_table3(entries)).await?;
        let e3_bias: Bias3 = upload(device, decode_bias3(bias513)).await?;
        let e3 = rows_of!(device, key_pool, value_pool, &query, attend_rows_e3, &e3_table, &e3_bias);
        report.push((format!("e3 {case} differ of {total}"), bits(&e3, &g8) as f64));
        // "full" is past the two-block bound: the engine gives it e3 alone.
        let e2_layout = if case == "full" {
            None
        } else {
            Some((
                upload(device, decode_table2(entries)).await?,
                upload(device, decode_bias2(bias513)).await?,
            ))
        };
        let e2 = if let Some((e2_table, e2_bias)) = &e2_layout {
            let e2 =
                rows_of!(device, key_pool, value_pool, &query, attend_rows_e2, e2_table, e2_bias);
            report.push((
                format!("e2 {case} values off of {total}"),
                bits(&e2, &g8) as f64,
            ));
            let worst = e2
                .iter()
                .zip(&g8)
                .map(|(a, b)| f64::from((a.to_f32() - b.to_f32()).abs()))
                .fold(0.0, f64::max);
            report.push((format!("e2 {case} worst difference"), worst));
            let largest = g8
                .iter()
                .map(|v| f64::from(v.to_f32().abs()))
                .fold(0.0, f64::max);
            report.push((format!("e2 {case} largest value"), largest));
            Some(e2)
        } else {
            None
        };
        report.push((format!("g8 {case} non-finite"), nonfinite(&g8) as f64));
        report.push((format!("e3 {case} non-finite"), nonfinite(&e3) as f64));
        if let Some(e2) = &e2 {
            report.push((format!("e2 {case} non-finite"), nonfinite(e2) as f64));
        }
        if case == "511" {
            report.push(timed!(
                device, n, key_pool, value_pool, &query, "g8", attend_rows_g8, &table, &bias
            ));
            report.push(timed!(
                device,
                n,
                key_pool,
                value_pool,
                &query,
                "e3",
                attend_rows_e3,
                &e3_table,
                &e3_bias
            ));
            if let Some((e2_table, e2_bias)) = &e2_layout {
                report.push(timed!(
                    device,
                    n,
                    key_pool,
                    value_pool,
                    &query,
                    "e2",
                    attend_rows_e2,
                    e2_table,
                    e2_bias
                ));
            }
        }
    }
    Ok(report)
}
