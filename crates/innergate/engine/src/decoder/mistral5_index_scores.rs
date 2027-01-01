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
//! [`index_scores_slots`] is the same launch with the slots free: a gather takes each of the
//! sixteen slots' query and head weights from any user, so the thirteen tiles of one user fit one
//! launch instead of sixteen users' worth riding the time axis.
//!
//! [`check`] verifies it on the chip against an f64 host reference with the queries rounded to
//! BF16.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;

axes![Users = 16, Heads = 4, Dim = 128, Toks16 = 16, Cls2 = 2, Slc256 = 256, W8 = 8, Q4 = 4, XW = 64];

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
/// [`index_scores_slots`]' query table: the byte offset of a 64-byte query piece, one a
/// (cluster, head, slot, part), `[Cls2, Heads, Users, Dim / 32]`.
pub type QueryTable = HbmTensor<i32, Chip, m![Cls2, Heads, Users, Dim / 32]>;
/// [`index_scores_slots`]' weight table: the byte offset of a head's eight lanes of a slot's
/// user, one a (cluster, quarter, slot, head), `[Cls2, Q4, Users, Heads]`; the quarter does not
/// move the offset, the gather reads the same head four times, once a sub-ring.
pub type WeightTable = HbmTensor<i32, Chip, m![Cls2, Q4, Users, Heads]>;
/// One launch's scores, a slice's `[Users, Toks16]` FP32 in one unbroken 1 KB run.
pub type Scores = HbmTensor<f32, Chip, m![Cls2, Slc256, Users, Toks16]>;

/// One query piece: 32 values of a row, 64 bytes, as the pieces tensor holds them.
type Piece = m![Dim % 32 / 16, Dim % 16];
/// The query pieces in DM: `[Heads, Users, Dim / 32]` slices of one piece each. In
/// [`index_scores16`] they are the whole queries; in [`index_scores_slots`] a slot's slices are
/// gathered from the slot's user.
type Pieces = DmTensor<bf16, Chip, Cl, m![Heads, Users, Dim / 32], Piece>;
/// The query in every slice's TRF: the four heads the lanes, `[Users, Dim]` the element.
type QueryLanes = TrfTensor<bf16, Chip, Cl, Sl, m![Heads], m![Users, Dim]>;
/// The clipped dots, a packet two tokens of one head: the transpose engine takes no more rows of 32-bit values.
type Dots = Dm<m![Users, Toks16 / 2, Heads, Toks16 % 2]>;
/// All users' head weights in DM, the one broadcast of the whole [`Weights`] tensor.
type WeightsDM = DmTensor<f32, Chip, Cl, Sl, m![Users, Heads, 1 # 8]>;
/// All users' head weights in a VRF, each weight in every lane.
type WeightsVrf = VrfTensor<f32, Chip, Cl, Sl, m![Users, Heads, 1 # 8]>;
/// The slot weights as the gather fills them: `[Q4, Users, Heads]` slices of one head's eight
/// lanes. A gather of the padded `[Heads, 1 # 8]` payload leaves a four-byte live stride the
/// gather DMA refuses, and gathering it into every slice reads the same bytes 256 times over.
type WeightPieces = DmTensor<f32, Chip, Cl, m![Q4, Users, Heads], m![W8]>;

/// The query to every slice's TRF: one load into pieces, then the shared [`query_lanes_from`].
fn query_lanes(device: &mut Device, queries: &Queries) -> QueryLanes {
    let pieces: Pieces = queries.to_dm(&mut device.tdma);
    query_lanes_from(device, &pieces)
}

/// The pieces to every slice's TRF: one `Broadcast01` pass and one sub pass. The pieces spread
/// `Dim` over the slices (`Dim / 32` a slice, its chunk `[Dim % 32 / 16, Dim % 16]` so the
/// fetch's packet is one flit), the broadcast gathers them, and the sub pass lays the heads out as
/// the lanes.
fn query_lanes_from(device: &mut Device, pieces: &Pieces) -> QueryLanes {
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

/// The slot weights to every slice's DM: the gather brings the eight lanes of every slot's user's
/// heads to one quarter a slice, one `Broadcast01` pass of four sub-rings of 64 gives every slice
/// the whole `[Users, Heads, W8]`, and the reshape relabels the slices and the eight lanes as
/// [`WeightsDM`] holds them.
fn weights_spread(
    device: &mut Device,
    weights: &HbmBuffer,
    weight_table: &WeightTable,
) -> WeightsDM {
    let pieces: WeightPieces = HbmTensorView::<f32, Chip, m![W8]>::gather_buffer(weights)
        .by_byte_offsets(weight_table)
        .to_dm(&mut device.tdma);
    let spread: DmTensor<f32, Chip, Cl, m![Q4, XW], m![Users, Heads, W8]> = device
        .main
        .begin(pieces.view())
        .fetch::<m![1], m![W8]>()
        .switch::<m![Q4, XW], m![Users, Heads]>(SwitchConfig::Broadcast01 {
            slice1: 64,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![Users, Heads], m![W8]>()
        .commit_trim::<m![W8]>()
        .commit();
    // SAFETY: the four and the 64 are the 256 slices in order; the eight lanes are the 1 # 8's cells.
    unsafe { spread.reshape() }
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

/// Sixteen slots' scores in one launch: every slot takes any user's query and head weights, so
/// the tiles of one user all fit one launch. The keys are gathered as in [`index_scores16`]; the
/// queries are gathered piece a (cluster, head, slot, part) by [`QueryTable`] and the head weights
/// gathered head a (cluster, quarter, slot, head) and broadcast by [`WeightTable`], and the passes
/// after the loads are the same.
#[device(chip = 1)]
pub fn index_scores_slots(
    device: &mut Device,
    pool: &HbmBuffer,
    tables: &Tables,
    queries: &HbmBuffer,
    query_table: &QueryTable,
    weights: &HbmBuffer,
    weight_table: &WeightTable,
    out: &mut Scores,
) {
    let keys: Gathered = HbmTensorView::<f8e4m3, Chip, ToksDim>::gather_buffer(pool)
        .by_byte_offsets(tables)
        .to_dm(&mut device.tdma);
    let pieces: Pieces = HbmTensorView::<bf16, Chip, Piece>::gather_buffer(queries)
        .by_byte_offsets(query_table)
        .to_dm(&mut device.tdma);
    let query = query_lanes_from(device, &pieces);
    let weightsdm: WeightsDM = weights_spread(device, weights, weight_table);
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

/// The query and weight tables of one slot map, for [`index_scores_slots`]: slot `s` takes user
/// `users[s]`' query row and head weights. The query table's entry of a (cluster, head, slot,
/// part) is the byte offset of that part's 64 bytes among the queries; the weight table's entry of
/// a (cluster, quarter, slot, head) is the byte offset of that head's eight lanes among the slot's
/// user's head weights.
pub(super) fn slot_tables(users: &[usize; 16]) -> (Vec<i32>, Vec<i32>) {
    let parts = Dim::SIZE / 32;
    let mut query_table = vec![0i32; Cls2::SIZE * Heads::SIZE * Users::SIZE * parts];
    let mut weight_table = vec![0i32; Cls2::SIZE * Q4::SIZE * Users::SIZE * Heads::SIZE];
    let mut at = 0;
    for _cluster in 0..Cls2::SIZE {
        for head in 0..Heads::SIZE {
            for slot in 0..Users::SIZE {
                for part in 0..parts {
                    // The (head, slot)'s query row starts 256 bytes a row in; a part is 32 values
                    // of two bytes.
                    query_table[at] =
                        ((head * Users::SIZE + users[slot]) * Dim::SIZE * 2 + part * 32 * 2) as i32;
                    at += 1;
                }
            }
        }
    }
    for (at, entry) in weight_table.iter_mut().enumerate() {
        // The slot's user's head: four heads of eight lanes of four bytes; the quarter does not
        // move it.
        let head = at % Heads::SIZE;
        let slot = at / Heads::SIZE % Users::SIZE;
        *entry = (users[slot] * Heads::SIZE * 8 * 4 + head * 8 * 4) as i32;
    }
    (query_table, weight_table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_tables_offsets() {
        let users = [3, 3, 3, 7, 0, 15, 3, 3, 9, 9, 1, 3, 3, 3, 12, 3];
        let (query_table, weight_table) = slot_tables(&users);
        let parts = Dim::SIZE / 32;
        assert_eq!(query_table.len(), Cls2::SIZE * Heads::SIZE * Users::SIZE * parts);
        assert_eq!(
            weight_table.len(),
            Cls2::SIZE * Q4::SIZE * Users::SIZE * Heads::SIZE
        );
        // The query table in cluster, head, slot, part order: the 64 bytes of the part of the
        // slot's user's query row.
        let q = |cluster: usize, head: usize, slot: usize, part: usize| {
            query_table[((cluster * Heads::SIZE + head) * Users::SIZE + slot) * parts + part]
        };
        assert_eq!(q(0, 2, 5, 3), ((2 * 16 + 15) * 256 + 3 * 64) as i32);
        assert_eq!(q(1, 0, 10, 0), ((0 * 16 + 1) * 256) as i32);
        assert_eq!(q(1, 3, 4, 3), ((3 * 16 + 0) * 256 + 3 * 64) as i32);
        // The weight table in cluster, quarter, slot, head order: the eight lanes of the slot's
        // user's head.
        let w = |cluster: usize, quarter: usize, slot: usize, head: usize| {
            weight_table[((cluster * Q4::SIZE + quarter) * Users::SIZE + slot) * Heads::SIZE + head]
        };
        assert_eq!(w(0, 0, 5, 2), 15 * 128 + 2 * 32);
        assert_eq!(w(1, 3, 10, 0), 1 * 128);
        assert_eq!(w(0, 2, 4, 3), 0 * 128 + 3 * 32);
    }
}

/// [`index_scores16`] against an f64 host reference on the chip: 16 users' 8,192 tokens of random
/// FP8-exact keys (magnitude up to 5) at shuffled places of one pool, random queries (rms 0.15,
/// rounded to BF16 as the kernel reads them) and head weights from -2 to 2, every output prefilled
/// with 0xff bytes and the kernel run three times (the first launch of an image can miscompute).
/// The report carries, for the last launch: the largest error over the reference's root mean square
/// (worst of the users), the non-finite count of the scores, how many of a user's 2,048 best
/// tokens the reference does not count among its own 2,048 best (summed over the users), and the
/// microseconds of launches two and three. It then runs [`index_scores_slots`] on the same data
/// three times with the identity slot map, whose scores must be [`index_scores16`]'s to the bit,
/// and three times with the map `[3, 3, 3, 7, 0, 15, 3, 3, 9, 9, 1, 3, 3, 3, 12, 3]` over the
/// same keys, against the reference made for each slot's (keys' user, query's user) pairing.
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
    // The host reference in f64: a (keys' user, query's user) pair, one a thread, each decoding
    // its keys' user's slots once. The query a head reads is the BF16 rounding above.
    let (place_ref, pool_ref, q_ref, w_ref) = (&place, &pool_bytes, &queries_values, &heads_w);
    let reference = |keys_user: usize, query_user: usize| -> Vec<f64> {
        let keys: Vec<f64> = (0..TOKENS * TOKEN_BYTES)
            .map(|at| {
                let token = at / TOKEN_BYTES;
                let slot = place_ref[keys_user * Cls2::SIZE * Slc256::SIZE + token / Toks16::SIZE];
                let inside = (token % Toks16::SIZE) * TOKEN_BYTES + at % TOKEN_BYTES;
                fp8_e4m3_f64(pool_ref[slot * GROUP_BYTES + inside])
            })
            .collect();
        let q_at = |head: usize, d: usize| -> f64 {
            f64::from(q_ref[head * Users::SIZE * Dim::SIZE + query_user * Dim::SIZE + d].to_f32())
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
                sum += f64::from(w_ref[query_user * Heads::SIZE + head]) * dot.max(0.0);
            }
            scores[token] = sum;
        }
        scores
    };
    let want: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..Users::SIZE)
            .map(|user| scope.spawn(move || reference(user, user)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a host score"))
            .collect()
    });
    // The mapped run pairs slot s's keys with user `mapped[s]`' query and head weights.
    let mapped: [usize; 16] = [3, 3, 3, 7, 0, 15, 3, 3, 9, 9, 1, 3, 3, 3, 12, 3];
    let want_mapped: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..Users::SIZE)
            .map(|slot| scope.spawn(move || reference(slot, mapped[slot])))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a host score"))
            .collect()
    });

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

    // The slots kernel on the same data, first with the identity map: its scores must be
    // index_scores16's to the bit.
    let identity: [usize; 16] = std::array::from_fn(|slot| slot);
    let (identity_queries, identity_weights) = slot_tables(&identity);
    let identity_query_table: QueryTable = upload(device, identity_queries).await?;
    let identity_weight_table: WeightTable = upload(device, identity_weights).await?;
    let queries_buf = queries.into_buffer();
    let weights_buf = weights.into_buffer();
    let mut out_slots: Scores = HbmTensor::alloc(device).map_err(other)?;
    for _ in 0..3 {
        filler()
            .to_hbm::<Chip, m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
            .output(&mut out_slots)
            .await
            .map_err(other)?;
        launch(
            index_scores_slots,
            (
                &mut *device,
                &pool,
                &tables,
                &queries_buf,
                &identity_query_table,
                &weights_buf,
                &identity_weight_table,
                &mut out_slots,
            ),
        )
        .await
        .map_err(other)?;
    }
    let flat_slots: Vec<f32> = out_slots
        .to_host::<m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let other_bits = flat
        .iter()
        .zip(&flat_slots)
        .filter(|&(a, b)| a.to_bits() != b.to_bits())
        .count() as f64;

    // Then the mapped run, against the reference made for each slot's pairing.
    let (mapped_queries, mapped_weights) = slot_tables(&mapped);
    let mapped_query_table: QueryTable = upload(device, mapped_queries).await?;
    let mapped_weight_table: WeightTable = upload(device, mapped_weights).await?;
    let mut us_mapped = Vec::new();
    for _ in 0..3 {
        filler()
            .to_hbm::<Chip, m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
            .output(&mut out_slots)
            .await
            .map_err(other)?;
        let started = Instant::now();
        launch(
            index_scores_slots,
            (
                &mut *device,
                &pool,
                &tables,
                &queries_buf,
                &mapped_query_table,
                &weights_buf,
                &mapped_weight_table,
                &mut out_slots,
            ),
        )
        .await
        .map_err(other)?;
        us_mapped.push(started.elapsed().as_secs_f64() * 1e6);
    }
    let flat_mapped: Vec<f32> = out_slots
        .to_host::<m![Cls2, Slc256, Users, Toks16]>(&mut device.pdma)
        .await
        .map_err(other)?
        .into_vec();
    let mut worst_mapped = 0f64;
    for slot in 0..Users::SIZE {
        let got: Vec<f32> = (0..TOKENS)
            .map(|token| {
                let entry = token / Toks16::SIZE;
                flat_mapped[(entry * Users::SIZE + slot) * Toks16::SIZE + token % Toks16::SIZE]
            })
            .collect();
        let want = &want_mapped[slot];
        let rms = (want.iter().map(|y| y * y).sum::<f64>() / TOKENS as f64).sqrt();
        for (&y, &w) in got.iter().zip(want) {
            let error = (f64::from(y) - w).abs();
            if error.is_nan() {
                worst_mapped = f64::INFINITY;
            } else {
                worst_mapped = worst_mapped.max(error / rms);
            }
        }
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
        ("indexslots values other than index_scores16's".into(), other_bits),
        ("indexslots mapped, largest error over rms".into(), worst_mapped),
        ("indexslots third launch us".into(), us_mapped[2]),
    ])
}