//! NemoChonk (Mistral 5)'s indexer scores: sixteen users' eight thousand keys in one launch
//! (innergate).
//!
//! A user has a query `q[4, 128]` FP32, head weights `w[4]` FP32 and a tile of 8,192 keys in an
//! FP8 (f8e4m3) pool, one key a token of 128 bytes. For every token `s`:
//! `score[s] = sum over h of w[h] * max(0, sum over d of q[h, d] * k[s, d])`, weights possibly
//! negative, no other scaling; the output is FP32, one row a user.
//!
//! The keys of a user are 512 table offsets, each a 16-token group in a row (2,048 bytes), the
//! table `[Cluster2, 256 slices]` in one tensor `m![Users, ..]` a user's is taken from with
//! `.tile` as [`super::qwen4_kvattn_decode`]'s `load_row16` does: the tile copied to its own
//! tensor, then the gather fills `m![Cluster2, 256, Toks16, Dim]` -- the 512 slices of the two
//! clusters hold the user's 8,192 tokens sixteen a slice, the two clusters different tokens.
//!
//! The contraction engine has no FP32 operand (`ContractionWeight` pairs floats only with the
//! same type), so the query -- BF16 from FP32 is not fine for the final order -- keeps the FP32
//! path of [`super::qwen4_index_score::positive`]: the query of a user goes to every slice's DM
//! and VRF as `[Heads, Dim]`, and one pass a user walks the heads, the tokens and the dims on its
//! time axis (4 x 16 x 128 / 8 = 1,024 cycles), the keys read once per head as
//! [`super::qwen4_kvattn_decode`]'s `scores4` does, the dot reduced over `Dim` (innermost, so the
//! reduce's single accumulator slot holds it) and clipped at zero. The head weight joins the
//! second pass, which multiplies it and sums the four heads -- the heads innermost on its time
//! axis, as [`super::qwen4_scores_lap`]'s `sum_block` orders its reduce; the clip stage does not
//! lead into a float op, and a negative weight forbids the multiply before the clip.
//!
//! User i+1's gather and query load are written after user i's passes, so their transfers run
//! under those passes. The sixteen users' sums commit into tiles of one DM tensor and one store
//! writes [`Scores`] at the end: a store of a tile of the output leaves a write hole whose
//! leftover transaction pays a read-modify-write, and a user's tile is 2 KB a slice, the sums
//! 2 KB, all sixteen fit the data memory. The output keeps the reduce's lane padding (one live
//! value of every two); the host reads the live values with a step of two. [`check`] verifies it on the chip against an f64 host reference.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Users = 16, Heads = 4, Dim = 128, Toks16 = 16, Cls2 = 2, Slc256 = 256];

type Chip = m![1];
type Cl = m![Cls2];
type Sl = m![Slc256];
type One = m![1 # 8];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type Vrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;

/// The gather payload: 16 tokens in a row, 2,048 bytes.
type ToksDim = m![Toks16, Dim];
/// One user's keys gathered to DM: a slice's 16 tokens, FP8.
type Gathered = DmTensor<f8e4m3, Chip, Cl, Sl, ToksDim>;
/// A user's 512 table byte offsets, one a slice's 16-token group, the tensor's element.
type Table1 = HbmTensor<i32, Chip, m![Cls2, Slc256]>;
/// One launch's tables, a user a slice of the element.
pub type Tables = HbmTensor<i32, Chip, m![Users, Cls2, Slc256]>;
/// One launch's queries, `[Heads, Dim]` a user.
pub type Queries = HbmTensor<f32, Chip, m![Users, Heads, Dim]>;
/// One launch's head weights, each head's weight its eight lanes, `[Heads, 1 # 8]` a user.
pub type Weights = HbmTensor<f32, Chip, m![Users, Heads, 1 # 8]>;
/// One launch's scores, a user's row of 8,192 tokens with the reduce's lane padding innermost:
/// one live value of every two, as [`super::qwen4_index_score::Scores1`] keeps its eight. The
/// host reads the live values with a step of two. A store of a tile of this output leaves a write
/// hole whose leftover transaction pays a read-modify-write, so the sums commit into tiles of one
/// DM tensor and the one store writes it, as [`super::qwen4_scores_lap`] commits into `ILapDM`.
pub type Scores = HbmTensor<f32, Chip, m![Users, Cls2, Slc256, Toks16, 1 # 2]>;
/// All users' scores in DM while the kernel runs: the heads' sums commit into a user's tile of
/// the `Users` element axis, and one store writes [`Scores`] -- as [`super::qwen4_scores_lap`]
/// commits into `ILapDM` and stores it once, the store a tile of the output would leave a write
/// hole whose leftover transaction pays a read-modify-write.
type ScoresDM = Dm<m![Users, Toks16, 1 # 2]>;
/// All users' head weights in DM, the one broadcast of the whole `Weights` tensor: the 16
/// per-user broadcasts each cost the DMA command's fixed setup whatever they carry (5,708 cycles
/// for 64 KB, near the query's 5,308 for 1 MB), so one broadcast of all 16 serves the 16 VRF
/// loads, each tiling its user's row.
type WeightsDM = Dm<m![Users, Heads, 1 # 8]>;

/// One user's loads, as [`super::qwen4_scores_users::load_user`] does: the table's tile copied to
/// its own tensor (the gather takes an `HbmTensor`, not a view) and the keys gathered to DM. The
/// weights are the one broadcast before every user, not a per-user load. Written after the
/// previous user's passes, so their transfers run under those passes; the keys are consumed by
/// this user's [`score_user`] before the next user's loads, so one user's sits in DM at a time.
fn load_user(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    user: usize,
) -> (Gathered, Dm<m![Heads, Dim]>) {
    let mut table: Table1 = HbmTensor::new();
    tables
        .view()
        .tile::<m![Users], 1, m![Users = 1 # Users, Cls2, Slc256]>(user)
        .to_hbm_view(&mut device.tdma, table.view_mut());
    let keys: Gathered = HbmTensorView::<f8e4m3, Chip, ToksDim>::gather_buffer(pool)
        .by_byte_offsets(&table)
        .to_dm(&mut device.tdma);
    let query: Dm<m![Heads, Dim]> = queries
        .view()
        .tile::<m![Users], 1, m![Users = 1 # Users, Heads, Dim]>(user)
        .to_dm(&mut device.tdma);
    (keys, query)
}

/// The query to every slice's VRF, `[Heads, Dim]`, as [`super::qwen4_kvattn_decode::query`] does
/// for one head.
fn query_vrf(device: &mut Device, query: &Dm<m![Heads, Dim]>) -> Vrf<m![Heads, Dim]> {
    device
        .sub
        .begin(query.view())
        .fetch::<m![Heads, Dim / 8], m![Dim % 8]>()
        .collect::<m![Heads, Dim / 8], m![Dim % 8]>()
        .to_vrf()
}

/// The head weights to every slice's VRF, each head's weight its eight lanes: this user's row of
/// the one [`WeightsDM`], tiled as [`super::qwen4_kvattn_decode::query`] tiles one head.
fn weights_vrf(device: &mut Device, weights: &WeightsDM, user: usize) -> Vrf<m![Heads, 1 # 8]> {
    device
        .sub
        .begin(
            weights
                .view()
                .tile::<m![Users], 1, m![Users = 1 # Users, Heads, 1 # 8]>(user),
        )
        .fetch::<m![Heads], One>()
        .collect::<m![Heads], One>()
        .to_vrf()
}

/// One user's dot pass, the heads, the tokens and the dims on its time axis: the keys fetched once
/// per head as `scores4` fetches its key groups, cast to FP32 and multiplied by the query, the dot
/// reduced over `Dim` -- innermost, so the reduce's single accumulator slot holds it -- and
/// clipped at zero as `positive` clips. The head weight cannot join this pass: the clip stage does
/// not lead into a float op, and the weight may not precede the clip (a negative weight flips the
/// ReLU), so [`head_pass`] multiplies it. A slice's result: its 16 tokens' four ReLU'd dots, the
/// lane padding of the reduce.
fn dot_pass(
    device: &mut Device,
    keys: &Gathered,
    query: &Vrf<m![Heads, Dim]>,
) -> Dm<m![Toks16, Heads, 1 # 8]> {
    device
        .main
        .begin(keys.view())
        .fetch::<m![Toks16, Heads, Dim / 8], m![Dim % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Toks16, Heads, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Toks16, Heads, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), query)
        .vector_intra_slice_reduce::<Dim, m![Toks16, Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<One>()
        .commit()
}

/// One user's head sum: the head weight multiplied -- the trim makes the packet's four lanes the
/// float ops read, the weight's live lane the one every lane takes -- and the four weighted
/// ReLU'd dots summed over the heads, the heads innermost on the time axis as `sum_block` orders
/// its reduce, so the reduce's single accumulator slot holds the sum. A slice's result: its 16
/// tokens' scores.
fn head_pass(
    device: &mut Device,
    clipped: &Dm<m![Toks16, Heads, 1 # 8]>,
    weights: &Vrf<m![Heads, 1 # 8]>,
    target: DmTensorViewMut<'_, f32, Chip, Cl, Sl, m![Users = 1 #{!} Users, Toks16, 1 # 2]>,
) {
    device
        .main
        .begin(clipped.view())
        .fetch::<m![Toks16, Heads], One>()
        .collect::<m![Toks16, Heads], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weights)
        .vector_intra_slice_reduce::<Heads, m![Toks16], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(target);
}

/// One user's passes: the query and the weights to their VRFs, then the dot pass and the head sum,
/// the sum committing into this user's tile of [`ScoresDM`].
fn score_user(
    device: &mut Device,
    keys: &Gathered,
    query: &Dm<m![Heads, Dim]>,
    weights: &WeightsDM,
    scoresdm: &mut ScoresDM,
    user: usize,
) {
    let q = query_vrf(device, query);
    let w = weights_vrf(device, weights, user);
    let clipped = dot_pass(device, keys, &q);
    let target = scoresdm
        .view_mut()
        .tile::<m![Users], 1, m![Users = 1 #{!} Users, Toks16, 1 # 2]>(user);
    head_pass(device, &clipped, &w, target);
}

/// One user: its loads then its passes, written so the next user's loads follow.
macro_rules! user {
    ($device:ident, $pool:ident, $tables:ident, $queries:ident, $weights:ident, $dm:ident, $i:literal) => {{
        let (keys, query) = load_user($device, $pool, $tables, $queries, $i);
        score_user($device, &keys, &query, &$weights, &mut $dm, $i);
    }};
}

/// Sixteen users' scores in one launch: the weights broadcast once, then user i+1's loads after
/// user i's passes, the one store of [`ScoresDM`] after every pass.
#[device(chip = 1)]
pub fn index_scores16(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    out: &mut Scores,
) {
    let weightsdm: WeightsDM = weights.to_dm(&mut device.tdma);
    let mut scoresdm: ScoresDM = DmTensor::new();
    user!(device, pool, tables, queries, weightsdm, scoresdm, 0);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 1);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 2);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 3);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 4);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 5);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 6);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 7);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 8);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 9);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 10);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 11);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 12);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 13);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 14);
    user!(device, pool, tables, queries, weightsdm, scoresdm, 15);
    scoresdm.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Uploads a host-filled tensor to HBM, as the other decode checks do.
async fn upload<D: MaterializableScalar, A: M>(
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

/// Decodes one FP8 E4M3FN byte exactly into f64, as [`super::mistral5_attend::check`]'s does.
fn fp8_e4m3_f64(byte: u8) -> f64 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = (byte >> 3) & 0xf;
    let mantissa = byte & 7;
    if exponent == 0xf && mantissa == 7 {
        f64::NAN
    } else if exponent == 0 {
        sign * mantissa as f64 * 2f64.powi(-9)
    } else {
        sign * (1.0 + mantissa as f64 / 8.0) * 2f64.powi(exponent as i32 - 7)
    }
}

/// Tokens a user, groups of them in the pool, bytes a token and a group.
const TOKENS: usize = Cls2::SIZE * Slc256::SIZE * Toks16::SIZE;
const GROUPS: usize = Users::SIZE * TOKENS / Toks16::SIZE;
const GROUP_BYTES: usize = Toks16::SIZE * Dim::SIZE;
const TOKEN_BYTES: usize = Dim::SIZE;

/// [`index_scores16`] against an f64 host reference on the chip: 16 users' 8,192 tokens of random
/// FP8-exact keys (magnitude up to 5) at shuffled places of one pool, random queries (rms 0.15)
/// and head weights from -2 to 2, every output prefilled with 0xff bytes and the kernel run three
/// times (the first launch of an image can miscompute). The report carries, for the last launch:
/// the largest error over the reference's root mean square (worst of the users), the non-finite
/// count of the live scores, how many of a user's 2,048 best tokens the reference does not count
/// among its own 2,048 best (summed over the users), and the microseconds of launches two and
/// three.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    use std::time::Instant;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f64 / (1u64 << 24) as f64;

    // The pool: 8,192 groups of 16 random FP8-exact tokens of magnitude 0.125 to 3.75, and a
    // shuffle placing every user's 512 groups at distinct places: `place` names the pool slot of
    // each user's group `e` (tokens `e * 16 .. e * 16 + 16` of its row).
    let pool_bytes: Vec<u8> = (0..GROUPS * GROUP_BYTES)
        .map(|_| {
            let r = next() >> 32;
            (0x20 + (r % 0x28) as u8) | ((r >> 20) as u8 & 0x80)
        })
        .collect();
    let mut place: Vec<usize> = (0..GROUPS).collect();
    for at in (1..GROUPS).rev() {
        let pick = (next() % (at as u64 + 1)) as usize;
        place.swap(at, pick);
    }
    let queries_values: Vec<f32> = (0..Users::SIZE * Heads::SIZE * Dim::SIZE)
        .map(|_| (0.5196 * unit(next()) - 0.2598) as f32)
        .collect();
    // The weights: one value a head, its eight lanes equal.
    let heads_w: Vec<f32> = (0..Users::SIZE * Heads::SIZE)
        .map(|_| (4.0 * unit(next()) - 2.0) as f32)
        .collect();
    let weights_values: Vec<f32> = heads_w
        .iter()
        .flat_map(|&w| std::iter::repeat_n(w, 8))
        .collect();
    // The host reference in f64, one user a thread: each decodes its slots' keys once, before the
    // queries move to the chip.
    let want: Vec<Vec<f64>> = {
        let (place_ref, pool_ref, q_ref, w_ref) = (&place, &pool_bytes, &queries_values, &heads_w);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..Users::SIZE)
                .map(|user| {
                    scope.spawn(move || {
                        let keys: Vec<f64> = (0..TOKENS * TOKEN_BYTES)
                            .map(|at| {
                                let token = at / TOKEN_BYTES;
                                let slot =
                                    place_ref[user * Cls2::SIZE * Slc256::SIZE + token / Toks16::SIZE];
                                let inside =
                                    (token % Toks16::SIZE) * TOKEN_BYTES + at % TOKEN_BYTES;
                                fp8_e4m3_f64(pool_ref[slot * GROUP_BYTES + inside])
                            })
                            .collect();
                        let q = &q_ref[user * Heads::SIZE * Dim::SIZE
                            ..(user + 1) * Heads::SIZE * Dim::SIZE];
                        let w = &w_ref[user * Heads::SIZE..(user + 1) * Heads::SIZE];
                        let mut scores = vec![0f64; TOKENS];
                        for token in 0..TOKENS {
                            let key =
                                &keys[token * TOKEN_BYTES..(token + 1) * TOKEN_BYTES];
                            let mut sum = 0.0;
                            for head in 0..Heads::SIZE {
                                let mut dot = 0.0;
                                for d in 0..Dim::SIZE {
                                    dot += f64::from(q[head * Dim::SIZE + d]) * key[d];
                                }
                                sum += f64::from(w[head]) * dot.max(0.0);
                            }
                            scores[token] = sum;
                        }
                        scores
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a host score"))
                .collect()
        })
    };

    // The pool to the chip and the tables, queries and weights: a user's table entry is its
    // group's slot.
    let pool = HbmBuffer::alloc(device, pool_bytes.len()).map_err(other)?;
    {
        let mut pool_view = pool.alias(..).map_err(other)?;
        let target = pool_view.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(pool_bytes.as_slice(), target)])
            .await
            .map_err(other)?;
    }
    let mut tables_values = vec![0i32; Users::SIZE * Cls2::SIZE * Slc256::SIZE];
    for user in 0..Users::SIZE {
        for entry in 0..Cls2::SIZE * Slc256::SIZE {
            tables_values[user * Cls2::SIZE * Slc256::SIZE + entry] =
                place[user * Cls2::SIZE * Slc256::SIZE + entry] as i32 * GROUP_BYTES as i32;
        }
    }
    let tables: Tables = upload(device, tables_values).await?;
    let queries: Queries = upload(device, queries_values).await?;
    let weights: Weights = upload(device, weights_values).await?;
    let mut out: Scores = HbmTensor::alloc(device).map_err(other)?;

    // The filler: every output byte 0xff.
    let filler = || -> HostTensor<f32, m![Users, Cls2, Slc256, Toks16, 1 # 2]> {
        HostTensor::from_vec(vec![
            f32::from_bits(0xffff_ffff);
            Users::SIZE * Cls2::SIZE * Slc256::SIZE * Toks16::SIZE * 2
        ])
    };
    let mut us = Vec::new();
    for _ in 0..3 {
        filler()
            .to_hbm::<Chip, m![Users, Cls2, Slc256, Toks16, 1 # 2]>(&mut device.pdma)
            .output(&mut out)
            .await
            .map_err(other)?;
        let started = Instant::now();
        launch(
            index_scores16,
            (&mut *device, &pool, &tables, &queries, &weights, &mut out),
        )
        .await
        .map_err(other)?;
        us.push(started.elapsed().as_secs_f64() * 1e6);
    }
    // The live values, a user's 8,192 tokens in the table's order.
    let got: Vec<f32> = out
        .to_host::<m![Users, Cls2, Slc256, Toks16, 1 # 2]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec()
        .chunks_exact(2)
        .map(|lane| lane[0])
        .collect();

    // The report of the last launch: the largest error over a user's reference rms, the
    // non-finite count, the best-2,048 tokens the reference does not agree on and the launch times.
    let mut worst = 0f64;
    let mut nonfinite = 0f64;
    let mut disagreeing = 0f64;
    for user in 0..Users::SIZE {
        let got = &got[user * TOKENS..(user + 1) * TOKENS];
        let want = &want[user];
        let rms = (want.iter().map(|y| y * y).sum::<f64>() / TOKENS as f64).sqrt();
        let got64: Vec<f64> = got.iter().map(|&y| f64::from(y)).collect();
        for (&y, &w) in got.iter().zip(want) {
            if !y.is_finite() {
                nonfinite += 1.0;
            }
            let error = (f64::from(y) - w).abs();
            if error.is_nan() {
                worst = f64::INFINITY;
            } else {
                worst = worst.max(error / rms);
            }
        }
        let rank = |scores: &[f64]| {
            let mut order: Vec<usize> = (0..TOKENS).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            order
        };
        let best = rank(&got64);
        let reference = rank(want);
        let mut marked = [false; 8_192];
        for &token in reference.iter().take(2_048) {
            marked[token] = true;
        }
        disagreeing += best.iter().take(2_048).filter(|&&t| !marked[t]).count() as f64;
    }

    Ok(vec![
        ("indexscores largest error over rms".into(), worst),
        ("indexscores non-finite".into(), nonfinite),
        (
            "indexscores best 2048 not the reference's".into(),
            disagreeing,
        ),
        ("indexscores second launch us".into(), us[1]),
        ("indexscores third launch us".into(), us[2]),
    ])
}