//! NemoChonk (Mistral 5)'s indexer scores: sixteen users' eight thousand keys in one launch
//! (innergate).
//!
//! A user has a query `q[4, 128]` (BF16), head weights `w[4]` and a tile of 8,192 keys in an FP8
//! (f8e4m3) pool, one key a token of 128 bytes. For every token `s`:
//! `score[s] = sum over h of w[h] * max(0, sum over d of q[h, d] * k[s, d])`, weights possibly
//! negative, no other scaling; the output is FP32.
//!
//! Every user rides the time axis of the same passes -- no loop over users. The keys of all
//! sixteen users are gathered with ONE gather: the table `[Cls2, Slc256, Users]` holds, per slice
//! and user, the byte offset of a 16-token group, and the gather fills
//! `m![Users, Toks16, Dim]` FP8 in every slice (32 KB). The queries `[Heads, Users, Dim]` BF16 go
//! to every slice by ONE load into pieces and ONE `SwitchConfig::Broadcast01` pass, then into the
//! TRF by ONE sub pass with the four heads as the lanes: `m![Heads, Users, Dim]`.
//!
//! The dot is ONE main pass: the keys are fetched with the FP8 -> BF16 fetch table cast and
//! contracted against the query TRF -- `Users` and `Dim` on the stream's time axis index the TRF,
//! `Toks16` does not (it is the stream's output row, as `Eight` is in
//! [`super::mistral5_attn_ends::queries`]) -- so the contraction pairs each user's keys with that
//! same user's query and broadcasts the query over the tokens. The ReLU clip joins the pass, and
//! the transpose leaves each packet holding two tokens of one head. The head sum is ONE main
//! pass: the weight (held eight times, every lane) multiplies and the four heads reduce, two
//! tokens' scores a packet. ONE store writes `[Cls2, Slc256, Users, Toks16]`: a slice's 1 KB in
//! one unbroken run, the order the host wants, no padding anywhere.
//!
//! [`check`] verifies it on the chip against an f64 host reference with the queries rounded to
//! BF16.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Users = 16, Heads = 4, Dim = 128, Toks16 = 16, Cls2 = 2, Slc256 = 256];

type Chip = m![1];
type Cl = m![Cls2];
type Sl = m![Slc256];
type Dm<E> = DmTensor<f32, Chip, Cl, Sl, E>;

/// The gather payload: 16 tokens in a row, 128 bytes, FP8.
type ToksDim = m![Toks16, Dim];
/// All users' keys gathered to DM: a slice's `[Users, Toks16, Dim]` FP8, 32 KB.
type Gathered = DmTensor<f8e4m3, Chip, Cl, Sl, m![Users, Toks16, Dim]>;
/// One launch's tables: a user's 512 byte offsets, one a slice's 16-token group, `[Cls2,
/// Slc256, Users]`.
pub type Tables = HbmTensor<i32, Chip, m![Cls2, Slc256, Users]>;
/// One launch's queries, `[Heads, Users, Dim]` BF16: the heads outermost so the TRF's lanes are
/// the heads.
pub type Queries = HbmTensor<bf16, Chip, m![Heads, Users, Dim]>;
/// One launch's head weights, each head's weight its eight lanes, `[Users, Heads, 1 # 8]`.
pub type Weights = HbmTensor<f32, Chip, m![Users, Heads, 1 # 8]>;
/// One launch's scores, a slice's `[Users, Toks16]` FP32 in one unbroken 1 KB run.
pub type Scores = HbmTensor<f32, Chip, m![Cls2, Slc256, Users, Toks16]>;

/// The query in every slice's TRF: the four heads the lanes, `[Users, Dim]` the element.
type QueryLanes = TrfTensor<bf16, Chip, Cl, Sl, m![Heads], m![Users, Dim]>;
/// The clipped dots, a packet two tokens of one head: the transpose engine takes no more rows of 32-bit values.
type Dots = Dm<m![Users, Toks16 / 2, Heads, Toks16 % 2]>;
/// All users' head weights in DM, the one broadcast of the whole [`Weights`] tensor.
type WeightsDM = DmTensor<f32, Chip, Cl, Sl, m![Users, Heads, 1 # 8]>;
/// All users' head weights in a VRF, each weight in every lane.
type WeightsVrf = VrfTensor<f32, Chip, Cl, Sl, m![Users, Heads, 1 # 8]>;

/// The query to every slice's TRF: one load into pieces, one `Broadcast01` pass, one sub pass. The
/// pieces spread `Dim` over the slices (`Dim / 32` a slice, its chunk `[Dim % 32 / 16, Dim % 16]`
/// so the fetch's packet is one flit), the broadcast gathers them, and the sub pass lays the heads
/// out as the lanes.
fn query_lanes(device: &mut Device, queries: &Queries) -> QueryLanes {
    let pieces: DmTensor<bf16, Chip, Cl, m![Heads, Users, Dim / 32], m![Dim % 32 / 16, Dim % 16]> =
        queries.to_dm(&mut device.tdma);
    let spread: DmTensor<bf16, Chip, Cl, Sl, m![Heads, Users, Dim]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![Dim % 32 / 16], m![Dim % 16]>()
        .switch::<Sl, m![Dim % 32 / 16, Heads, Users, Dim / 32]>(SwitchConfig::Broadcast01 {
            slice1: 256,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Dim % 32 / 16, Heads, Users, Dim / 32], m![Dim % 16]>()
        .commit_trim::<m![Dim % 16]>()
        .commit();
    device
        .sub
        .begin(spread.view())
        .fetch::<m![Heads, Users, Dim / 16], m![Dim % 16]>()
        .collect::<m![Heads, Users, Dim / 16], m![Dim % 16]>()
        .to_trf()
}

/// The head weights to a VRF: the one DM broadcast, then one VRF load for all users.
fn weights_vrf(device: &mut Device, weights: &WeightsDM) -> WeightsVrf {
    device
        .sub
        .begin(weights.view())
        .fetch::<m![Users, Heads], m![1 # 8]>()
        .collect::<m![Users, Heads], m![1 # 8]>()
        .to_vrf()
}

/// The dot pass: the keys fetched FP8 -> BF16 and contracted against the query TRF, the ReLU
/// clip, the transpose. `Users` and `Dim` index the TRF, `Toks16` does not.
fn dot_pass(device: &mut Device, keys: &Gathered, query: &QueryLanes) -> Dots {
    device
        .main
        .begin(keys.view())
        .fetch::<m![Users, Toks16, Dim / 32], m![Dim % 32]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![Users, Toks16, Dim / 16], m![Dim % 16]>()
        .contract_outer::<m![Users, Toks16, Dim / 32], m![Dim % 32], _, _, _>(query)
        .contract_packet::<m![1]>()
        .contract_time::<m![Users, Toks16]>()
        .contract_lane::<m![Users, Toks16], m![Heads # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .transpose::<m![Users, Toks16 / 2, Heads], m![Toks16 % 2 # 8]>()
        .commit_trim::<m![Toks16 % 2]>()
        .commit()
}

/// The head pass: the weight multiplies (every lane holds it) and the four heads reduce to two
/// tokens' scores, committed side by side to `[Users, Toks16]`.
fn head_pass(device: &mut Device, dots: &Dots, weights: &WeightsVrf) -> Dm<m![Users, Toks16]> {
    device
        .main
        .begin(dots.view())
        .fetch::<m![Users, Toks16 / 2, Heads], m![Toks16 % 2]>()
        .collect::<m![Users, Toks16 / 2, Heads], m![Toks16 % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Toks16 % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weights)
        .vector_intra_slice_reduce::<Heads, m![Users, Toks16 / 2], m![Toks16 % 2 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![Toks16 % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![Toks16 % 2]>()
        .commit()
}

/// Sixteen users' scores in one launch: the keys gathered once, the query and the weights
/// broadcast once, the dot and the head passes, the one store.
#[device(chip = 1)]
pub fn index_scores16(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &Queries,
    weights: &Weights,
    out: &mut Scores,
) {
    let keys: Gathered = HbmTensorView::<f8e4m3, Chip, ToksDim>::gather_buffer(pool)
        .by_byte_offsets(tables)
        .to_dm(&mut device.tdma);
    let query = query_lanes(device, queries);
    let weightsdm: WeightsDM = weights.to_dm(&mut device.tdma);
    let w = weights_vrf(device, &weightsdm);
    let dots = dot_pass(device, &keys, &query);
    let scores = head_pass(device, &dots, &w);
    scores.view().to_hbm_view(&mut device.tdma, out.view_mut());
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
pub(super) fn fp8_e4m3_f64(byte: u8) -> f64 {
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
/// FP8-exact keys (magnitude up to 5) at shuffled places of one pool, random queries (rms 0.15,
/// rounded to BF16 as the kernel reads them) and head weights from -2 to 2, every output prefilled
/// with 0xff bytes and the kernel run three times (the first launch of an image can miscompute).
/// The report carries, for the last launch: the largest error over the reference's root mean square
/// (worst of the users), the non-finite count of the scores, how many of a user's 2,048 best
/// tokens the reference does not count among its own 2,048 best (summed over the users), and the
/// microseconds of launches two and three.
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

    // The pool: 8,192 groups of 16 random FP8-exact tokens, and a shuffle placing every user's 512
    // groups at distinct places: `place` names the pool slot of each user's group `e`.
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
    // The queries, rounded to BF16 as the kernel reads them, `[Heads, Users, Dim]`.
    let queries_values: Vec<bf16> = (0..Heads::SIZE * Users::SIZE * Dim::SIZE)
        .map(|_| bf16::from_f32((0.5196 * unit(next()) - 0.2598) as f32))
        .collect();
    // The weights: one value a head, its eight lanes equal.
    let heads_w: Vec<f32> = (0..Users::SIZE * Heads::SIZE)
        .map(|_| (4.0 * unit(next()) - 2.0) as f32)
        .collect();
    let weights_values: Vec<f32> = heads_w
        .iter()
        .flat_map(|&w| std::iter::repeat_n(w, 8))
        .collect();
    // The host reference in f64, one user a thread: each decodes its slots' keys once. The query a
    // head reads is the BF16 rounding above.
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
                        let q_at = |head: usize, d: usize| -> f64 {
                            f64::from(q_ref[head * Users::SIZE * Dim::SIZE + user * Dim::SIZE + d].to_f32())
                        };
                        let mut scores = vec![0f64; TOKENS];
                        for token in 0..TOKENS {
                            let key = &keys[token * TOKEN_BYTES..(token + 1) * TOKEN_BYTES];
                            let mut sum = 0.0;
                            for head in 0..Heads::SIZE {
                                let mut dot = 0.0;
                                for d in 0..Dim::SIZE {
                                    dot += q_at(head, d) * key[d];
                                }
                                sum += f64::from(w_ref[user * Heads::SIZE + head]) * dot.max(0.0);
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

    // The pool to the chip and the tables, queries and weights: a user's table entry is its group's
    // slot.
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
    let mut tables_values = vec![0i32; Cls2::SIZE * Slc256::SIZE * Users::SIZE];
    for entry in 0..Cls2::SIZE * Slc256::SIZE {
        for user in 0..Users::SIZE {
            tables_values[entry * Users::SIZE + user] =
                place[user * Cls2::SIZE * Slc256::SIZE + entry] as i32 * GROUP_BYTES as i32;
        }
    }
    let tables: Tables = upload(device, tables_values).await?;
    let queries: Queries = upload(device, queries_values).await?;
    let weights: Weights = upload(device, weights_values).await?;
    let mut out: Scores = HbmTensor::alloc(device).map_err(other)?;

    // The filler: every output byte 0xff.
    let filler = || -> HostTensor<f32, m![Cls2, Slc256, Users, Toks16]> {
        HostTensor::from_vec(vec![
            f32::from_bits(0xffff_ffff);
            Cls2::SIZE * Slc256::SIZE * Users::SIZE * Toks16::SIZE
        ])
    };
    let mut us = Vec::new();
    for _ in 0..3 {
        filler()
            .to_hbm::<Chip, m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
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
    // The scores read back flat: `[Cls2, Slc256, Users, Toks16]`, so user `u`'s token `t` (group
    // `t / Toks16` at slice entry `t / Toks16`, inside `t % Toks16`) is at
    // `((t / Toks16) * Users + u) * Toks16 + t % Toks16`.
    let flat: Vec<f32> = out
        .to_host::<m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let mut worst = 0f64;
    let mut nonfinite = 0f64;
    let mut disagreeing = 0f64;
    for user in 0..Users::SIZE {
        let got: Vec<f32> = (0..TOKENS)
            .map(|token| {
                let entry = token / Toks16::SIZE;
                flat[(entry * Users::SIZE + user) * Toks16::SIZE + token % Toks16::SIZE]
            })
            .collect();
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