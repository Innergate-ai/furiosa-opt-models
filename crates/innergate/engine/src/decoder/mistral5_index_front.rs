//! NemoChonk (Mistral 5)'s indexer front for 16 users in one launch (innergate, 2026-12-30).
//!
//! The host packs one matrix `P` [1024, 3072] BF16. For each user's row `a` [3072] BF16 the
//! projection `y = P a` is FP32: `y[0..512]` the raw queries (4 heads x 128), `y[512..640]` the raw
//! key, `y[640..644]` the four head weights `wi` (used as they are), `y[644]` the mean `m` of `a`
//! and `y[645..1024]` unused. Then, all in FP32, with `EPS = 1e-6` inside the roots:
//!
//! - `var = (sum a[i]^2) / 3072 - m^2`, `r = 1 / sqrt(var + EPS)`,
//!   `qi[j] = (y[j] - m * c1[j]) * r + c0[j]` for `j` in `0..512`;
//! - `km` the mean of `y[512..640]`, `kv` the mean of squares of `y[512..640] - km`,
//!   `s = 1 / sqrt(kv + EPS)`, `ki[d] = (y[512 + d] - km) * s * kw[d] + kb[d]` for `d` in `0..128`.
//!
//! The outputs: `qi` as FP32 queries `[Grp, Row, Heads, Dim]`; `wi` in the first four of eight
//! slots; `ki` rounded to BF16 and then FP8, scattered into the index pool at every user's own byte
//! offset.
//!
//! Step 1 is `mistral5_attn_ends::attn_front16`'s `load_rows` + `lanes` + `queries` over 1024
//! outputs: two clusters, 64 live slices each (`Out / 8 % 64` padded to 256), eight outputs a slice,
//! no 1/16 factor. Step 2 gathers each user's 1024 values into one slice (`to_dm_view`, as
//! `attn_front16` does for the heads) and loads the user's `a` [3072] to the same slice. Step 3 is
//! slice-local: the reductions and the two norms, the constants `c0`, `c1`, `kw`, `kb` in VRFs
//! loaded to every live slice.

use super::qwen4_kvcommit::convert;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![In = 3072, Out = 1024, Grp = 2, Row = 8, Heads = 4, Dim = 128, Eight = 8, Half = 2, Part = 64, Kind = 2];

type Chip = m![1];
/// The contraction's clusters: two, 64 live slices each.
type ClC = m![Half];
/// The contraction's slices: `Out / 8` groups of eight outputs, 64 live, padded to 256.
type SlC = m![Part # 256];
/// One user a slice: the users are `Grp` x `Row`, eight slices a cluster.
type ClU = m![Grp];
type SlU = m![Row # 256];
/// One value a slice, padded to 8.
type One = m![1 # 8];
/// The constant inside the roots.
const EPS: f32 = 1e-6;

/// `P`, [1024, 3072] BF16, packed by the host: a slice's [8, 3072] weights one 48 KB run.
pub type Proj = HbmTensor<bf16, Chip, m![Out, In]>;
/// The 16 users' rows `a`.
pub type RowsIn = HbmTensor<bf16, Chip, m![Grp, Row, In]>;
/// `c0` or `c1`, the query norm's [512] FP32, the same for every user.
pub type Coef = HbmTensor<f32, Chip, m![Heads, Dim]>;
/// `kw` or `kb`, the key norm's [128] FP32.
pub type KeyCoef = HbmTensor<f32, Chip, m![Dim]>;
/// Every user's byte offset into the index pool.
pub type Offsets = HbmTensor<i32, Chip, m![Grp, Row]>;
/// The 16 users' queries as `index_scores16` takes them.
pub type Query = HbmTensor<bf16, Chip, m![Heads, Grp, Row, Dim]>;
/// The 16 users' head weights, each eight times in a row, as `index_scores16` takes them.
pub type HeadWeights = HbmTensor<f32, Chip, m![Grp, Row, Dim % 32]>;

/// The 16 rows in every contraction slice's DM: loaded once, spread over the cluster's slices and
/// switch-broadcast to all 256, as `mistral5_attn_ends::load_rows` does.
fn load_rows(device: &mut Device, rows: &RowsIn) -> DmTensor<bf16, Chip, ClC, SlC, m![Grp, Row, In]> {
    let pieces: DmTensor<bf16, Chip, ClC, m![Grp, Row, In / 16 % 16], m![In / 256, In % 16]> =
        rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(pieces.view())
        .fetch::<m![In / 256], m![In % 16]>()
        .switch::<SlC, m![In / 256, Grp, Row, In / 16 % 16]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![In / 256, Grp, Row, In / 16 % 16], m![In % 16]>()
        .commit_trim::<m![In % 16]>()
        .commit()
}

/// One group's 8 rows into the TRF as lanes, a row a lane, as `mistral5_attn_ends::lanes` does.
type Lanes = TrfTensor<bf16, Chip, ClC, SlC, m![Row], m![In]>;

fn lanes(device: &mut Device, rows: &DmTensor<bf16, Chip, ClC, SlC, m![Grp, Row, In]>, group: usize) -> Lanes {
    device
        .sub
        .begin(rows.view().tile::<m![Grp], 1, m![1 # 2, Row, In]>(group))
        .fetch::<m![Row, In / 16], m![In % 16]>()
        .collect::<m![Row, In / 16], m![In % 16]>()
        .to_trf()
}

/// Eight outputs of a slice over the 16 users, no scaling: `mistral5_attn_ends::queries` without
/// its 1/16.
fn contract(
    device: &mut Device,
    weights: &DmTensor<bf16, Chip, ClC, SlC, m![Eight, In]>,
    lanes: &Lanes,
    out: &mut DmTensor<f32, Chip, ClC, SlC, m![Grp, Row, Eight]>,
    group: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Eight, In / 16], m![In % 16]>()
        .collect::<m![Eight, In / 16], m![In % 16]>()
        .contract_outer::<m![Eight, In / 32], m![In % 32], _, _, _>(lanes)
        .contract_packet::<m![1]>()
        .contract_time::<m![Eight]>()
        .contract_lane::<m![Eight], m![Row]>(LaneMode::Interleaved)
        .transpose::<m![Eight / 2, Row], m![Eight % 2 # 8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit_view(out.view_mut().tile::<m![Grp], 1, m![1 #{!} 2, Row, Eight]>(group));
}

/// One user a slice.
type Local<E> = DmTensor<f32, Chip, ClU, SlU, E>;
type Regs<E> = VrfTensor<f32, Chip, ClU, SlU, E>;

/// The mean of every slice's row.
macro_rules! mean {
    ($device:ident, $row:expr, $Axis:ident, $count:expr) => {{
        let mean: Local<One> = $device
            .main
            .begin($row)
            .fetch::<m![$Axis / 8], m![$Axis % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$Axis / 8], m![$Axis % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$Axis / 4], m![$Axis % 4]>()
            .vector_intra_slice_reduce::<$Axis, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div($count)
            .vector_widen_pad::<One>()
            .vector_final()
            .commit_trim::<One>()
            .commit();
        mean
    }};
}

/// One over the root of every slice's row's variance and [`EPS`].
macro_rules! spread {
    ($device:ident, $row:expr, $Axis:ident, $count:expr, $mean:expr) => {{
        let variance: Local<One> = $device
            .main
            .begin($row)
            .fetch::<m![$Axis / 8], m![$Axis % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$Axis / 8], m![$Axis % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$Axis / 4], m![$Axis % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<$Axis, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div($count)
            .vector_widen_pad::<One>()
            .vector_final()
            .commit_trim::<One>()
            .commit();
        let r: Regs<One> = $device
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
        r
    }};
}

fn one(device: &mut Device, value: &Local<One>) -> Regs<One> {
    device.sub.begin(value.view()).fetch::<m![1], One>().collect::<m![1], One>().to_vrf()
}

/// The indexer front for 16 users.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn indexfront(
    device: &mut Device,
    weights: &Proj,
    rows: &RowsIn,
    c0: &Coef,
    c1: &Coef,
    kw: &KeyCoef,
    kb: &KeyCoef,
    offsets: &Offsets,
    query: &mut Query,
    head_weights: &mut HeadWeights,
    index_pool: &mut HbmBuffer,
) {
    // --- step 1: y = P a, the contraction. ---
    let rows_dm = load_rows(device, rows);
    let weights: DmTensor<bf16, Chip, m![Out / 512], m![Out / 8 % 64 # 256], m![Out % 8, In]> =
        weights.to_dm(&mut device.tdma);
    // SAFETY: the same bytes under the slices' own names.
    let weights_dm: DmTensor<bf16, Chip, ClC, SlC, m![Eight, In]> = unsafe { weights.reshape() };
    let mut y: DmTensor<f32, Chip, ClC, SlC, m![Grp, Row, Eight]> = DmTensor::new();
    for group in 0..2 {
        let lanes = lanes(device, &rows_dm, group);
        contract(device, &weights_dm, &lanes, &mut y, group);
    }
    // --- step 2: one user's 1024 values into one slice; the user's a to the same slices. ---
    // SAFETY: back to the name of the outputs.
    let y: DmTensor<f32, Chip, m![Out / 512], m![Out / 8 % 64 # 256], m![Grp, Row, Out % 8]> = unsafe { y.reshape() };
    let mut per_y: DmTensor<f32, Chip, ClU, SlU, m![Out]> = DmTensor::new();
    y.view().to_dm_view(&mut device.tdma, per_y.view_mut());
    // SAFETY: the 1,024 values in their order: four heads' queries; the key; the weights and what nobody reads.
    let per_y: Local<m![Kind, Heads, Dim]> = unsafe { per_y.reshape() };
    let per_a: DmTensor<bf16, Chip, ClU, SlU, m![In]> = rows.to_dm(&mut device.tdma);
    // --- step 3: slice-local. A norm is one multiplication and one addition: x r + (c0 - m r c1). ---
    let c0: Local<m![Heads, Dim]> = c0.to_dm(&mut device.tdma);
    let c1: Local<m![Heads, Dim]> = c1.to_dm(&mut device.tdma);
    let kw: Local<m![Dim]> = kw.to_dm(&mut device.tdma);
    let kb: Local<m![Dim]> = kb.to_dm(&mut device.tdma);
    let mean = mean!(device, per_a.view(), In, 3072.0f32);
    let middle = one(device, &mean);
    let r = spread!(device, per_a.view(), In, 3072.0f32, &middle);
    // -m r
    let shift: Regs<One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), -1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let c0: Regs<m![Heads, Dim]> = device
        .sub
        .begin(c0.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .to_vrf();
    let offset: Regs<m![Heads, Dim]> = device
        .sub
        .begin(c1.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &shift)
        .vector_fp_binary(FpBinaryOp::AddF, &c0)
        .vector_widen_concat::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .to_vrf();
    let qi: DmTensor<bf16, Chip, ClU, SlU, m![Heads, Dim]> = device
        .main
        .begin(per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(0))
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_fp_binary(FpBinaryOp::AddF, &offset)
        .vector_widen_concat::<m![Heads, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();

    macro_rules! key {
        () => {
            (per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(1)).tile::<m![Heads], 1, m![1 # 2, 1 # 4, Dim]>(0)
        };
    }
    let mean = mean!(device, key!(), Dim, 128.0f32);
    let middle = one(device, &mean);
    let r = spread!(device, key!(), Dim, 128.0f32, &middle);
    // -m
    let shift: Regs<One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let kb: Regs<m![Dim]> = device
        .sub
        .begin(kb.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf();
    // kw r, then kb - m kw r.
    let gain: Local<m![Dim]> = device
        .main
        .begin(kw.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &r)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let offset: Regs<m![Dim]> = device
        .sub
        .begin(gain.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &shift)
        .vector_fp_binary(FpBinaryOp::AddF, &kb)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .to_vrf();
    let gain: Regs<m![Dim]> = device
        .sub
        .begin(gain.view())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .to_vrf();
    let ki: DmTensor<bf16, Chip, ClU, SlU, m![Dim]> = device
        .main
        .begin(key!())
        .fetch::<m![Dim / 8], m![Dim % 8]>()
        .collect::<m![Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
        .vector_fp_binary(FpBinaryOp::AddF, &offset)
        .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    // --- the stores. ---
    qi.view().to_hbm_view(&mut device.tdma, query.view_mut());
    // y[640..672]: `P` has every head's row eight times.
    let second = per_y.view().tile::<m![Kind], 1, m![1 # 2, Heads, Dim]>(1);
    second
        .tile::<m![Heads], 1, m![1 # 2, 1 # 4, Dim]>(1)
        .tile::<m![Dim / 32], 1, m![1 # 2, 1 # 4, 1 # 4, Dim % 32]>(0)
        .to_hbm_view(&mut device.tdma, head_weights.view_mut());
    let ki_fp8 = convert(device, ki);
    HbmTensorViewMut::<f8e4m3, Chip, m![Dim]>::scatter_buffer(index_pool)
        .by_byte_offsets(offsets.view())
        .from_dm(&mut device.tdma, ki_fp8);
}
/// Bytes of a user's entry in the index pool, and the entries of the check's pool.
const ENTRY: usize = Dim::SIZE;
const ENTRIES: usize = 64;

/// The kernel three times on random rows and weights, the last time's results against the same formulas in f64.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const USERS: usize = Grp::SIZE * Row::SIZE;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Even over -sqrt(3) to sqrt(3): variance 1.
        ((seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 12f64.sqrt()
    };
    let mut rounded = |count: usize, scale: f64, middle: f64| -> Vec<bf16> {
        (0..count).map(|_| bf16::from_f32((next() * scale + middle) as f32)).collect()
    };
    let mut p = rounded(Out::SIZE * In::SIZE, (In::SIZE as f64).powf(-0.5), 0.0);
    for row in 640..672 {
        p.copy_within((640 + (row - 640) / 8 * 8) * In::SIZE..(641 + (row - 640) / 8 * 8) * In::SIZE, row * In::SIZE);
    }
    let a = rounded(USERS * In::SIZE, 1.0, 0.1);
    let mut plain = |count, scale, middle| rounded(count, scale, middle).into_iter().map(bf16::to_f32).collect::<Vec<f32>>();
    let (c0, c1) = (plain(512, 0.3, 0.0), plain(512, 0.5, 0.0));
    let (kw, kb) = (plain(Dim::SIZE, 0.2, 1.0), plain(Dim::SIZE, 0.1, 0.0));
    let wide = |x: &[bf16]| x.iter().map(|x| f64::from(x.to_f32())).collect::<Vec<f64>>();
    let (wide_p, wide_a) = (wide(&p), wide(&a));

    let (mut want_q, mut want_w, mut want_k) = (Vec::new(), Vec::new(), Vec::new());
    for a in wide_a.chunks_exact(In::SIZE) {
        let y: Vec<f64> = wide_p.chunks_exact(In::SIZE).take(672).map(|p| p.iter().zip(a).map(|(p, a)| p * a).sum()).collect();
        let norm = |x: &[f64]| {
            let mean = x.iter().sum::<f64>() / x.len() as f64;
            (mean, (x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / x.len() as f64 + f64::from(EPS)).sqrt().recip())
        };
        let (m, r) = norm(a);
        want_q.extend((0..512).map(|j| (y[j] - m * f64::from(c1[j])) * r + f64::from(c0[j])));
        want_w.extend_from_slice(&y[640..672]);
        let (m, s) = norm(&y[512..640]);
        want_k.extend((0..Dim::SIZE).map(|d| (y[512 + d] - m) * s * f64::from(kw[d]) + f64::from(kb[d])));
    }

    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    // A user's entry lies anywhere in the pool, no two at the same place.
    let places: Vec<usize> = (0..USERS).map(|user| (user * 37 + 5) % ENTRIES).collect();
    let weights: Proj = upload(device, p).await?;
    let rows: RowsIn = upload(device, a).await?;
    let (c0, c1): (Coef, Coef) = (upload(device, c0).await?, upload(device, c1).await?);
    let (kw, kb): (KeyCoef, KeyCoef) = (upload(device, kw).await?, upload(device, kb).await?);
    let offsets: Offsets = upload(device, places.iter().map(|place| (place * ENTRY) as i32).collect()).await?;
    let mut pool = HbmBuffer::alloc(device, ENTRIES * ENTRY).map_err(other)?;
    let junk = f32::from_bits(0xffff_ffff);
    let (mut us, mut last) = (Vec::new(), None);
    for _ in 0..3 {
        let mut query: Query = upload(device, vec![bf16::from_bits(0xffff); want_q.len()]).await?;
        let mut head_weights: HeadWeights = upload(device, vec![junk; USERS * 32]).await?;
        let filler = vec![0xffu8; ENTRIES * ENTRY];
        device.pdma.to_hbm(vec![(&filler[..], pool.slice_mut(0, ..).map_err(other)?)]).await.map_err(other)?;
        let started = std::time::Instant::now();
        let args = (&mut *device, &weights, &rows, &c0, &c1, &kw, &kb, &offsets, &mut query, &mut head_weights, &mut pool);
        launch(indexfront, args).await.map_err(other)?;
        us.push(started.elapsed().as_secs_f64() * 1e6);
        last = Some((query, head_weights));
    }
    let (query, head_weights) = last.expect("three launches");
    let query = query.to_host::<m![Grp, Row, Heads, Dim]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let query = query.into_iter().map(bf16::to_f32);
    let head_weights = head_weights.to_host::<m![Grp, Row, Dim % 32]>(&mut device.pdma).await.map_err(other)?.into_vec();
    let mut keys = vec![0u8; ENTRIES * ENTRY];
    pool.slice(0, ..).map_err(other)?.to_host(&mut device.pdma).output(&mut keys).await.map_err(other)?;

    // A value that is not finite counts as an endless error.
    let worst = |got: &mut dyn Iterator<Item = f32>, want: &[f64]| {
        let rms = (want.iter().map(|x| x * x).sum::<f64>() / want.len() as f64).sqrt();
        got.zip(want).map(|(got, want)| (f64::from(got) - want).abs() / rms).fold(0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) })
    };
    // The byte of a value that FP8 has.
    let code = |value: f32| {
        let bits = value.abs().to_bits();
        let normal = value.abs() >= 1.0 / 64.0;
        let size = if normal { ((bits >> 23) - 120) << 3 | bits >> 20 & 7 } else { (value.abs() * 512.0) as u32 };
        size as u8 | u8::from(value.is_sign_negative()) << 7
    };
    let (mut differ, mut steps) = (0usize, 0i32);
    for (user, want) in want_k.chunks_exact(Dim::SIZE).enumerate() {
        for (&got, &want) in keys[places[user] * ENTRY..].iter().zip(want) {
            let want = code(f32::from(f8e4m3::from_f32(bf16::from_f32(want as f32).to_f32())));
            // The codes in rising order of their values.
            let line = |code: u8| if code & 0x80 == 0 { i32::from(code) } else { -i32::from(code & 0x7f) };
            differ += usize::from(got != want);
            steps = steps.max((line(got) - line(want)).abs());
        }
    }
    let elsewhere = keys.chunks_exact(ENTRY).enumerate().filter(|(place, _)| !places.contains(place));
    let elsewhere = elsewhere.map(|(_, entry)| entry.iter().filter(|&&byte| byte != 0xff).count()).sum::<usize>();
    Ok(vec![
        ("index front, queries: largest error over rms".into(), worst(&mut query.into_iter(), &want_q)),
        ("index front, head weights: largest error over rms".into(), worst(&mut head_weights.into_iter(), &want_w)),
        (format!("index front, keys that differ, of {}", want_k.len()), differ as f64),
        ("index front, keys: most steps of FP8 apart".into(), f64::from(steps)),
        ("index front, pool bytes changed elsewhere".into(), elsewhere as f64),
        ("index front us, second launch".into(), us[1]),
        ("index front us, third launch".into(), us[2]),
    ])
}

async fn upload<D: MaterializableScalar, A: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, Chip, A>> {
    assert_eq!(values.len(), A::SIZE);
    HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma).await.map_err(io::Error::other)
}
