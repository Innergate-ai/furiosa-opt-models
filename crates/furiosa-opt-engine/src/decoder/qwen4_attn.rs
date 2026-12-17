//! Qwen4 MoE's full attention on one chip, one query row of one sequence a launch (innergate,
//! 2026-12-11): 16 query heads in 8 groups over 2 KV heads, 256 wide, over a 2048-position
//! history whose keys and values the sequence's cache holds.
//!
//! Layout: cluster = KV head, slice = 8 consecutive positions (256 slices hold 2048). Each group's
//! scores reduce over the head in time, the softmax's maximum and sum over the slices
//! (inter-slice), and the weighted values over the slice's 8 positions, then over the slices.
//! The host gives q already normed, rotated and scaled by 1/16, in FP32, and an additive bias that
//! hides the positions past the row's own (the cache there may hold anything finite).

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Kv = 2, Ps = 256, P8 = 8, D = 256, G = 8, ChunkRows = 128];

type Chip = m![1];
type Cl = m![Kv];
type Sl = m![Ps];
type One = m![1 # 8];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type Reduced<E> = DmTensor<f32, Chip, Cl, m![1 # 256], E>;

/// Positions a sequence's cache holds.
pub const POSITIONS: usize = 2048;
/// One layer's keys (or values) of a sequence: position-major, both KV heads a position.
pub type Cache = HbmTensor<bf16, Chip, m![Ps, P8, Kv, D]>;
/// One position's key (or value) row.
pub type Row = HbmTensor<bf16, Chip, m![Kv, D]>;
/// A prefill chunk's 128 contiguous key (or value) rows.
pub type CacheChunk = HbmTensor<bf16, Chip, m![ChunkRows, Kv, D]>;
/// A row's queries by KV head and group, scaled by 1/16.
pub type Query = HbmTensor<f32, Chip, m![Kv, G, D]>;
/// 0 for a visible position, a large negative number for a hidden one.
pub type Bias = HbmTensor<f32, Chip, m![Ps, P8]>;
/// The attended rows, group-major.
pub type Attended = HbmTensor<f32, Chip, m![G, Kv, D]>;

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

fn bias_vrf(device: &mut Device, b: &Dm<m![P8]>) -> Vrf<m![P8]> {
    device
        .sub
        .begin(b.view())
        .fetch::<m![1], m![P8]>()
        .collect::<m![1], m![P8]>()
        .to_vrf()
}

/// `q . k + bias` of the slice's 8 positions.
fn scores(
    device: &mut Device,
    k: &DmTensor<bf16, Chip, Cl, Sl, m![P8, D]>,
    q: &Vrf<m![D]>,
    bias: &Vrf<m![P8]>,
) -> Dm<m![P8, 1 # 8]> {
    device
        .main
        .begin(k.view())
        .fetch::<m![P8, D / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![P8, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![P8, D / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), q)
        // The bias joins each of the head's 256 terms: a hidden position sums to -2.56e32.
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_intra_slice_reduce::<D, m![P8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// The maximum (or sum) of `x` over the KV head's 2048 positions, in every slice.
fn total(
    device: &mut Device,
    x: &Dm<m![P8, 1 # 8]>,
    op: IntraSliceReduceOpF32,
    across: InterSliceReduceOpF32,
) -> Vrf<One> {
    let reduced: Reduced<One> = device
        .main
        .begin(x.view())
        .fetch::<m![P8], One>()
        .collect::<m![P8], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<P8, m![1], m![1 # 4]>(op)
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
fn exponent(device: &mut Device, x: &Dm<m![P8, 1 # 8]>, m: &Vrf<One>) -> Dm<m![P8, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![P8], One>()
        .collect::<m![P8], One>()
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
fn weights(device: &mut Device, e: &Dm<m![P8, 1 # 8]>, l: &Vrf<One>) -> Vrf<m![P8, 1 # 8]> {
    let w: Dm<m![P8, 1 # 8]> = device
        .main
        .begin(e.view())
        .fetch::<m![P8], One>()
        .collect::<m![P8], One>()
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
        .fetch::<m![P8], One>()
        .collect::<m![P8], One>()
        .to_vrf()
}

/// `sum_p w[p] v[p, :]` over the KV head's 2048 positions.
fn weighted(
    device: &mut Device,
    v: &DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P8, D % 32]>,
    w: &Vrf<m![P8, 1 # 8]>,
) -> Reduced<m![D]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![D / 32, P8, D % 32 / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![D / 32, P8, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 32, P8, D % 32 / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_intra_slice_reduce::<P8, m![D / 32, D % 32 / 4], m![D % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![D / 32, D % 32 / 8], m![D % 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![D / 32, D % 32 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// [`weighted`], rounded to BF16.
fn weighted_bf16(
    device: &mut Device,
    v: &DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P8, D % 32]>,
    w: &Vrf<m![P8, 1 # 8]>,
) -> DmTensor<bf16, Chip, Cl, m![1 # 256], m![D]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![D / 32, P8, D % 32 / 8], m![D % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![D / 32, P8, D % 32 / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![D / 32, P8, D % 32 / 4], m![D % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
        .vector_intra_slice_reduce::<P8, m![D / 32, D % 32 / 4], m![D % 4]>(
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

/// The attended rows in head order (head `kv * 8 + g`), BF16, as the output gate reads them.
pub type AttendedRows = HbmTensor<bf16, Chip, m![Kv, G, D]>;

/// [`attend`] into `out`, BF16 in head order (innergate, 2026-12-11): chained after a raw write of
/// the row's query, bias, key and value, with no host step between.
#[device(chip = 1)]
pub fn attend_rows(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    query: &Query,
    bias: &Bias,
    out: &mut AttendedRows,
) {
    let k: DmTensor<bf16, Chip, Cl, Sl, m![P8, D]> = keys.to_dm(&mut device.tdma);
    let v: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P8, D % 32]> = values.to_dm(&mut device.tdma);
    let q: Dm<m![G, D]> = query.to_dm(&mut device.tdma);
    let b: Dm<m![P8]> = bias.to_dm(&mut device.tdma);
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

/// One query row attends the history `keys` / `values` hold, the positions `bias` hides left out.
#[device(chip = 1)]
pub fn attend(
    device: &mut Device,
    keys: &Cache,
    values: &Cache,
    query: &Query,
    bias: &Bias,
) -> Attended {
    let mut out = Attended::new();
    let k: DmTensor<bf16, Chip, Cl, Sl, m![P8, D]> = keys.to_dm(&mut device.tdma);
    let v: DmTensor<bf16, Chip, Cl, Sl, m![D / 32, P8, D % 32]> = values.to_dm(&mut device.tdma);
    let q: Dm<m![G, D]> = query.to_dm(&mut device.tdma);
    let b: Dm<m![P8]> = bias.to_dm(&mut device.tdma);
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
        let o = weighted(device, &v, &w);
        o.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![G], 1, m![1 #{!} 8, Kv, D]>(g),
        );
    }
    out
}

/// Copies a row into the cache position `dst` aliases.
#[device(chip = 1)]
pub fn put_row(device: &mut Device, src: &Row, dst: &mut Row) {
    src.view().to_hbm_view(&mut device.tdma, dst.view_mut());
}

/// One sequence's attention cache, the 10 attention layers' keys and values.
pub struct AttnSequence {
    keys: Vec<HbmBuffer>,
    values: Vec<HbmBuffer>,
}

const ROW: usize = 2 * 256 * 2;

fn alias<A: M, D: Scalar>(
    buffer: &HbmBuffer,
    range: std::ops::Range<usize>,
) -> io::Result<HbmTensor<D, Chip, A>> {
    HbmTensor::try_from(buffer.alias(range).map_err(io::Error::other)?).map_err(io::Error::other)
}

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
    (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

impl AttnSequence {
    /// `layers` layers of zeroed keys and values.
    pub async fn new(device: &mut Device, layers: usize) -> io::Result<Self> {
        let mut arena = super::qwen4_arena::Arena::new(device, Self::bytes(layers))?;
        Self::new_in(device, &mut arena, layers).await
    }

    /// The bytes [`Self::new_in`] takes of an arena for `layers` layers.
    pub const fn bytes(layers: usize) -> usize {
        2 * layers * POSITIONS * ROW
    }

    /// `layers` layers of zeroed keys and values in ranges of `arena`.
    pub async fn new_in(
        device: &mut Device,
        arena: &mut super::qwen4_arena::Arena,
        layers: usize,
    ) -> io::Result<Self> {
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            for side in [&mut keys, &mut values] {
                let zeros: Cache = arena
                    .put(device, vec![bf16::from_bits(0); POSITIONS * 2 * 256])
                    .await?;
                side.push(zeros.into_buffer());
            }
        }
        Ok(Self { keys, values })
    }

    /// Layer `layer`'s whole key and value caches (innergate chunk prefill).
    pub fn layer_cache(&self, layer: usize) -> io::Result<(Cache, Cache)> {
        if layer >= self.keys.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer out of range",
            ));
        }
        let all = 0..POSITIONS * ROW;
        Ok((
            alias(&self.keys[layer], all.clone())?,
            alias(&self.values[layer], all)?,
        ))
    }

    /// Layer `layer`'s key and value cache rows at `position`.
    pub fn cache_rows(&self, layer: usize, position: usize) -> io::Result<(Row, Row)> {
        if layer >= self.keys.len() || position >= POSITIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer or position out of range",
            ));
        }
        let at = position * ROW..(position + 1) * ROW;
        Ok((
            alias(&self.keys[layer], at.clone())?,
            alias(&self.values[layer], at)?,
        ))
    }

    /// Layer `layer`'s 128 key and value cache rows from `start`.
    pub fn cache_chunk(&self, layer: usize, start: usize) -> io::Result<(CacheChunk, CacheChunk)> {
        if layer >= self.keys.len() || start > POSITIONS - ChunkRows::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer or cache chunk out of range",
            ));
        }
        let at = start * ROW..(start + ChunkRows::SIZE) * ROW;
        Ok((
            alias(&self.keys[layer], at.clone())?,
            alias(&self.values[layer], at)?,
        ))
    }

    /// Downloads `from..to` of `layer`'s dense keys and values as BF16, for the KV-pool check.
    pub async fn read_back(
        &self,
        device: &mut Device,
        layer: usize,
        from: usize,
        to: usize,
    ) -> io::Result<(Vec<bf16>, Vec<bf16>)> {
        if layer >= self.keys.len() || from > to || to > POSITIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer or read-back range out of range",
            ));
        }
        let range = from * ROW..to * ROW;
        let keys = self.keys[layer]
            .alias(range.clone())
            .map_err(io::Error::other)?
            .to_host(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let values = self.values[layer]
            .alias(range)
            .map_err(io::Error::other)?
            .to_host(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let decode = |bytes: &[u8]| {
            bytes
                .chunks_exact(2)
                .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        };
        Ok((decode(&keys), decode(&values)))
    }

    /// The bytes of a staging buffer for [`Self::write_token`]: the query (FP32 [2, 8, 256]) then the
    /// bias (FP32 [2048]).
    pub const STAGED: usize = 2 * 8 * 256 * 4 + POSITIONS * 4;

    /// Writes the row's `k` and `v` at `position` of `layer`, and its `q` and causal bias into
    /// `staged`, in one host transfer (innergate, 2026-12-11).
    pub async fn write_token(
        &self,
        device: &mut Device,
        layer: usize,
        position: usize,
        q: &[f32],
        k: &[bf16],
        v: &[bf16],
        staged: &HbmBuffer,
    ) -> io::Result<()> {
        if layer >= self.keys.len()
            || position >= POSITIONS
            || q.len() != 4096
            || k.len() != 512
            || v.len() != 512
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer, position or row out of range",
            ));
        }
        let halves = |x: &[bf16]| {
            x.iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let (k, v) = (halves(k), halves(v));
        let mut rest: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
        rest.extend(
            (0..POSITIONS).flat_map(|p| if p <= position { 0f32 } else { -1e30f32 }.to_le_bytes()),
        );
        let at = position * ROW..(position + 1) * ROW;
        let mut key = self.keys[layer]
            .alias(at.clone())
            .map_err(io::Error::other)?;
        let mut value = self.values[layer].alias(at).map_err(io::Error::other)?;
        let mut staged = staged.alias(..).map_err(io::Error::other)?;
        let pairs = vec![
            (
                k.as_slice(),
                key.slice_mut(0, ..).map_err(io::Error::other)?,
            ),
            (
                v.as_slice(),
                value.slice_mut(0, ..).map_err(io::Error::other)?,
            ),
            (
                rest.as_slice(),
                staged.slice_mut(0, ..).map_err(io::Error::other)?,
            ),
        ];
        device.pdma.to_hbm(pairs).await.map_err(io::Error::other)?;
        Ok(())
    }

    /// Submits [`attend_rows`] of `layer` over the query and bias `staged` holds, into `out`.
    pub fn submit_attend(
        &self,
        device: &mut Device,
        layer: usize,
        staged: &HbmBuffer,
        out: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        let keys: Cache = alias(&self.keys[layer], 0..POSITIONS * ROW)?;
        let values: Cache = alias(&self.values[layer], 0..POSITIONS * ROW)?;
        let query: Query = alias(staged, 0..2 * 8 * 256 * 4)?;
        let bias: Bias = alias(staged, 2 * 8 * 256 * 4..Self::STAGED)?;
        let mut out: AttendedRows = alias(out, 0..2 * 8 * 256 * 2)?;
        work.push(super::qwen4_arena::pending(
            launch(
                attend_rows,
                (&mut *device, &keys, &values, &query, &bias, &mut out),
            )
            .submit(),
        ));
        Ok(())
    }

    /// Writes `k` and `v` at `position` of `layer`, then attends the row's `q` (FP32, [2, 8, 256],
    /// scaled) over positions `0..=position`; the attended rows [8 groups, 2, 256] in FP32.
    pub async fn token(
        &mut self,
        device: &mut Device,
        layer: usize,
        position: usize,
        q: Vec<f32>,
        k: Vec<bf16>,
        v: Vec<bf16>,
    ) -> io::Result<Vec<f32>> {
        if layer >= self.keys.len() || position >= POSITIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer or position out of range",
            ));
        }
        let at = position * ROW..(position + 1) * ROW;
        for (side, row) in [(&self.keys[layer], k), (&self.values[layer], v)] {
            let src: Row = put(device, row).await?;
            let mut dst: Row = alias(side, at.clone())?;
            launch(put_row, (&mut *device, &src, &mut dst))
                .await
                .map_err(io::Error::other)?;
        }
        let bias: Vec<f32> = (0..POSITIONS)
            .map(|p| if p <= position { 0.0 } else { -1e30 })
            .collect();
        let bias: Bias = put(device, bias).await?;
        let query: Query = put(device, q).await?;
        let keys: Cache = alias(&self.keys[layer], 0..POSITIONS * ROW)?;
        let values: Cache = alias(&self.values[layer], 0..POSITIONS * ROW)?;
        let t = std::time::Instant::now();
        let out = launch(attend, (&mut *device, &keys, &values, &query, &bias))
            .await
            .map_err(io::Error::other)?;
        super::qwen4_profile::record("attn.launch", t);
        let host = out
            .to_host::<m![G, Kv, D]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Ok(host.into_vec())
    }
}
