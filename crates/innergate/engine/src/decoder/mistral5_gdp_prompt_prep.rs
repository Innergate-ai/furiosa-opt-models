//! NemoChonk (Mistral 5)'s second half of the recurrence's front for prompts (innergate, 2026-12-30):
//! `mistral5_gdp_prep` for 128 tokens of two prompts in one launch, from what `mistral5_gdp_prompt` stores to what the
//! recurrence by blocks of 8 tokens (24 sub-steps) reads.
//!
//! The norms, the gate and the betas run with two of a prompt's 16 blocks a slice, the 16 tokens on the time axis; the
//! values v and the output gate z only move. A block's sub-steps carry the decay `gate, 1, 1` a token.

use super::mistral5_gdp::{Hg, Hh, Kd, Vc, Vr};
use super::mistral5_gdp16::{Chip, Cl, Two};
use super::mistral5_gdp_block::{self as block, Gdp, Memory, Times, alloc, front_tables, le, timed, upload};
use super::mistral5_gdp_prompt::{self as front, gdp_prompt_front, random_rows};
use super::mistral5_layer::{floats, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

axes![
    Blk = 16, Tok = 8, Step = 3, Four = 4, Quarter = 4, Block = 5, Third = 4, Duo = 2, Eight = 8, Few = 4,
    By3 = 3, Eq8 = 8, Ln8 = 8
];

/// Blocks `b` and `b + 8` of a prompt's head a slice.
type Sl = m![Two, Hh # 16, Blk % 8];
type P<E> = DmTensor<f32, Chip, Cl, Sl, E>;
type PVrf<E> = VrfTensor<f32, Chip, Cl, Sl, E>;
type One = m![1 # 8];
/// The slices of the recurrence.
type R<E> = DmTensor<f32, Chip, Cl, m![Two, Hh # 16, Vc], E>;

/// `mistral5_gdp_prompt::PromptActivated` as the heads' slices see it.
pub type Heads = HbmTensor<f32, Chip, m![Hg, Hh # 16, Four, Quarter, Two, Blk, Tok, Block, Vr]>;
/// The same bytes as the last 64 slices of a cluster see them.
pub type Rest = HbmTensor<f32, Chip, m![Hg, Third, Hh / 4 # 4, Duo, Vc, Two, Blk, Tok, Hh % 4 # 5, Vr]>;
/// `mistral5_gdp_prompt::PromptPlain` as the last 64 slices of a cluster see it: d, b0, b1, b2, eight times each.
pub type Scalars = HbmTensor<f32, Chip, m![Hg, Third, Hh # 16, Four, Two, Blk, Tok, Eight]>;
/// `mistral5_gdp_prep::Scales` and `Decays`, whose rounds are blocks here.
pub type Scales = HbmTensor<f32, Chip, m![Hg, Two, Hh # 16, Blk % 8, Four, Eight]>;
pub type Decays = HbmTensor<f32, Chip, m![Hg, Two, Hh # 16, Blk % 8, Duo, Eight]>;
/// The 8 x 8 unit table, once a slice.
pub type Units = HbmTensor<f32, Chip, m![Hg, Two, Hh # 16, Blk % 8, Eq8, Ln8]>;

pub type BlockQueries = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Tok, Kd]>;
pub type BlockKeys = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Tok, Step, Kd]>;
pub type BlockValues = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, Tok, Step, Vr]>;
/// Row 0 the decay before every sub-step, row 1 the betas; rows 2 and 3 are not written.
pub type BlockGates = HbmTensor<f32, Chip, m![Two, Hg, Hh, Blk, Few, By3, Ln8]>;
/// The output gate z.
pub type BlockZ = HbmTensor<f32, Chip, m![Two, Hg, Hh, Vc, Blk, Tok, Vr]>;

/// q, k0, k1, k2 at length 1, q also times 128^-0.5.
fn normalise(
    device: &mut Device,
    x: &P<m![Blk / 8, Tok, Four, Kd]>,
    scales: &P<m![Four, Eight]>,
) -> P<m![Blk / 8, Tok, Four, Kd]> {
    let squares: P<m![Blk / 8, Tok, Four, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<m![Blk / 8, Tok, Four, Kd / 8], m![Kd % 8]>()
        .collect::<m![Blk / 8, Tok, Four, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Four, Kd / 4], m![Kd % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Kd, m![Blk / 8, Tok, Four], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    // SAFETY: eight equal values, read as one that every lane takes.
    let scales = unsafe { scales.view().reshape::<Chip, Cl, Sl, m![Four, 1 # 8]>() };
    let scales: PVrf<m![Four, 1 # 8]> =
        device.sub.begin(scales).fetch::<m![Four], One>().collect::<m![Four], One>().to_vrf();
    let grown: P<m![Blk / 8, Tok, Four, 1 # 8]> = device
        .main
        .begin(squares.view())
        .fetch::<m![Blk / 8, Tok, Four], One>()
        .collect::<m![Blk / 8, Tok, Four], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &scales)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    drop(scales);
    let inverse: PVrf<m![Blk / 8, Tok, Four, 1 # 8]> = device
        .sub
        .begin(grown.view())
        .fetch::<m![Blk / 8, Tok, Four], One>()
        .collect::<m![Blk / 8, Tok, Four], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(x.view())
        .fetch::<m![Blk / 8, Tok, Four, Kd / 8], m![Kd % 8]>()
        .collect::<m![Blk / 8, Tok, Four, Kd / 8], m![Kd % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Four, Kd / 4], m![Kd % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_widen_concat::<m![Blk / 8, Tok, Four, Kd / 8], m![Kd % 8]>()
        .vector_final()
        .commit_trim::<m![Kd % 8]>()
        .commit()
}

fn one(device: &mut Device, decays: &P<m![Duo, Eight]>, which: usize) -> PVrf<One> {
    // SAFETY: eight equal values, read as one that every lane takes.
    let decays = unsafe { decays.view().reshape::<Chip, Cl, Sl, m![Duo, 1 # 8]>() };
    device
        .sub
        .begin(decays.tile::<m![Duo], 1, m![1 # 2, 1 # 8]>(which))
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .to_vrf()
}

/// `[decay or beta, sub-step]` of a slice's two blocks, eight times each: `exp(rate softplus(d + bias))`, 1, 1 a token,
/// and the betas.
fn sub_steps(
    device: &mut Device,
    plain: &P<m![Blk / 8, Tok, Four, Eight]>,
    scales: &P<m![Four, Eight]>,
    decays: &P<m![Duo, Eight]>,
) -> P<m![Duo, Blk / 8, Tok, Step, Eight]> {
    let bias = one(device, decays, 0);
    let rate = one(device, decays, 1);
    // softplus(x) = log(1 + exp(x)), an exponential or a logarithm a pass.
    let grown: P<m![Blk / 8, Tok, Eight]> = device
        .main
        .begin(plain.view().tile::<m![Four], 1, m![Blk / 8, Tok, 1 # 4, Eight]>(0))
        .fetch::<m![Blk / 8, Tok], m![Eight]>()
        .collect::<m![Blk / 8, Tok], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk / 8, Tok], m![Eight]>()
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    let soft: P<m![Blk / 8, Tok, Eight]> = device
        .main
        .begin(grown.view())
        .fetch::<m![Blk / 8, Tok], m![Eight]>()
        .collect::<m![Blk / 8, Tok], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_widen_concat::<m![Blk / 8, Tok], m![Eight]>()
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    let mut out: P<m![Duo, Blk / 8, Tok, Step, Eight]> = DmTensor::new();
    device
        .main
        .begin(soft.view())
        .fetch::<m![Blk / 8, Tok], m![Eight]>()
        .collect::<m![Blk / 8, Tok], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Eight / 4], m![Eight % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rate)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Blk / 8, Tok], m![Eight]>()
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Duo], 1, m![1 #{!} 2, Blk / 8, Tok, Step, Eight]>(0)
                .tile::<m![Step], 1, m![1 #{!} 2, Blk / 8, Tok, 1 #{!} 3, Eight]>(0),
        );
    // Ones: the keys' scale.
    let mut ones = |step: usize| {
        device
            .main
            .begin(scales.view().tile::<m![Four], 1, m![1 # 4, Eight]>(1))
            .fetch::<m![Blk / 8, Tok], m![Eight]>()
            .collect::<m![Blk / 8, Tok], m![Eight]>()
            .commit_trim::<m![Eight]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Duo], 1, m![1 #{!} 2, Blk / 8, Tok, Step, Eight]>(0)
                    .tile::<m![Step], 1, m![1 #{!} 2, Blk / 8, Tok, 1 #{!} 3, Eight]>(step),
            );
    };
    ones(1);
    ones(2);
    // SAFETY: three of `Four` take the names of the sub-steps.
    let betas = unsafe {
        plain
            .view()
            .tile::<m![Four], 3, m![Blk / 8, Tok, Four = 3 # 4, Eight]>(1)
            .reshape::<Chip, Cl, Sl, m![Blk / 8, Tok, Step # 4, Eight]>()
    };
    device
        .main
        .begin(betas)
        .fetch::<m![Blk / 8, Tok, Step], m![Eight]>()
        .collect::<m![Blk / 8, Tok, Step], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Blk / 8, Tok, Step, Eight / 4], m![Eight % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Blk / 8, Tok, Step], m![Eight]>()
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit_view(out.view_mut().tile::<m![Duo], 1, m![1 #{!} 2, Blk / 8, Tok, Step, Eight]>(1));
    out
}

/// One value a sub-step, packed: every value weighs its row of the unit table.
fn pack(
    device: &mut Device,
    x: &P<m![Duo, Blk / 8, Tok, Step, Eight]>,
    units: &P<m![Eq8, Ln8]>,
) -> P<m![Duo, Blk / 8, By3, Ln8]> {
    // SAFETY: a block's 24 sub-steps are 3 eights in order; eight equal values, read as one that every lane takes.
    let x = unsafe { x.view().reshape::<Chip, Cl, Sl, m![Duo, Blk / 8, By3, Eq8, 1 # 8]>() };
    let x: PVrf<m![Duo, Blk / 8, By3, Eq8, 1 # 8]> = device
        .sub
        .begin(x)
        .fetch::<m![Duo, Blk / 8, By3, Eq8], One>()
        .collect::<m![Duo, Blk / 8, By3, Eq8], One>()
        .to_vrf();
    device
        .main
        .begin(units.view())
        .fetch::<m![Duo, Blk / 8, By3, Eq8], m![Ln8]>()
        .collect::<m![Duo, Blk / 8, By3, Eq8], m![Ln8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Duo, Blk / 8, By3, Eq8, Ln8 / 4], m![Ln8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x)
        .vector_intra_slice_reduce::<Eq8, m![Duo, Blk / 8, By3, Ln8 / 4], m![Ln8 % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Duo, Blk / 8, By3], m![Ln8]>()
        .vector_final()
        .commit_trim::<m![Ln8]>()
        .commit()
}

/// The second half of the recurrence's front for 128 tokens of two prompts.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gdp_prompt_prep(
    device: &mut Device,
    heads: &Heads,
    rest: &Rest,
    plain: &Scalars,
    scales: &Scales,
    decays: &Decays,
    units: &Units,
    queries: &mut BlockQueries,
    keys: &mut BlockKeys,
    values: &mut BlockValues,
    gates: &mut BlockGates,
    z: &mut BlockZ,
) {
    let raw: P<m![Blk / 8, Tok, Four, Quarter, Block = 4, Vr]> = heads
        .view()
        .tile::<m![Block], 4, m![Hg, Hh # 16, Four, Quarter, Two, Blk, Tok, Block = 4 # 5, Vr]>(0)
        .to_dm(&mut device.tdma);
    // SAFETY: 128 values are 4 quarters of 4 blocks of 8 in order.
    let raw: P<m![Blk / 8, Tok, Four, Kd]> = unsafe { raw.reshape() };
    let scales: P<m![Four, Eight]> = scales.to_dm(&mut device.tdma);
    let normed = normalise(device, &raw, &scales);
    let decays: P<m![Duo, Eight]> = decays.to_dm(&mut device.tdma);
    let units: P<m![Eq8, Ln8]> = units.to_dm(&mut device.tdma);
    let plain: P<m![Blk / 8, Tok, Four, Eight]> = plain
        .view()
        .tile::<m![Third], 1, m![Hg, 1 # 4, Hh # 16, Four, Two, Blk, Tok, Eight]>(3)
        .to_dm(&mut device.tdma);
    let steps = sub_steps(device, &plain, &scales, &decays);
    normed
        .view()
        .tile::<m![Four], 1, m![Blk / 8, Tok, 1 # 4, Kd]>(0)
        .to_hbm_view(&mut device.tdma, queries.view_mut());
    let packed = pack(device, &steps, &units);
    // SAFETY: three of `Four` take the names of the sub-steps.
    let three = unsafe {
        normed
            .view()
            .tile::<m![Four], 3, m![Blk / 8, Tok, Four = 3 # 4, Kd]>(1)
            .reshape::<Chip, Cl, Sl, m![Blk / 8, Tok, Step # 4, Kd]>()
    };
    three.to_hbm_view(&mut device.tdma, keys.view_mut());
    // SAFETY: the two kinds take the names of two of `Few`.
    let packed = unsafe { packed.view().reshape::<Chip, Cl, Sl, m![Few = 2, Blk / 8, By3, Ln8]>() };
    packed.to_hbm_view(
        &mut device.tdma,
        gates.view_mut().tile::<m![Few], 2, m![Two, Hg, Hh, Blk, Few = 2 #{!} 4, By3, Ln8]>(0),
    );

    // v0 and v1, then v2 and z; SAFETY: a head's 16 slices count [v0 or v1, Vc] as they count [Four, Quarter].
    let mut all: R<m![Blk, Tok, Step, Vr]> = DmTensor::new();
    let first = unsafe {
        heads
            .view()
            .tile::<m![Block], 1, m![Hg, Hh # 16, Four, Quarter, Two, Blk, Tok, 1 # 5, Vr]>(4)
            .reshape::<Chip, m![Hg, Hh # 16, Step = 2, Vc, Two, Blk, Tok, 1 # 5, Vr]>()
    };
    first.to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Step], 2, m![Blk, Tok, Step = 2 #{!} 3, Vr]>(0));
    let last =
        rest.view().tile::<m![Third], 1, m![Hg, 1 # 4, Hh / 4 # 4, Duo, Vc, Two, Blk, Tok, Hh % 4 # 5, Vr]>(3);
    last.tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Two, Blk, Tok, Hh % 4 # 5, Vr]>(0)
        .to_dm_view(&mut device.tdma, all.view_mut().tile::<m![Step], 1, m![Blk, Tok, 1 #{!} 3, Vr]>(2));
    let gate: R<m![Blk, Tok, Vr]> = last
        .tile::<m![Duo], 1, m![Hg, 1 # 4, Hh / 4 # 4, 1 # 2, Vc, Two, Blk, Tok, Hh % 4 # 5, Vr]>(1)
        .to_dm(&mut device.tdma);
    all.view().to_hbm_view(&mut device.tdma, values.view_mut());
    gate.view().to_hbm_view(&mut device.tdma, z.view_mut());
}

/// What the two kernels leave, in the recurrence's layouts.
pub(super) struct Prepared {
    pub(super) queries: HbmBuffer,
    pub(super) keys: HbmBuffer,
    pub(super) values: HbmBuffer,
    pub(super) gates: HbmBuffer,
    pub(super) z: HbmBuffer,
}

/// Two prompts of 256 random rows over block 0's real weights (NEMO_GDP), in two rounds of both kernels, against the
/// decode step a token at a time with the prompts as users 0 and 9.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const TOKENS: usize = 256;
    const HEADS: usize = 24;
    let run = 3072 * 2;
    let rows = random_rows(2 * TOKENS);
    let row = |prompt: usize, token: usize| &rows[(prompt * TOKENS + token) * run..][..run];

    // --- a token at a time: every part as [prompt][token, ...] ---
    let gdp = Gdp::load(device, &block::bytes).await?.0;
    let (room, memory) = (block::Room::new(device)?, Memory::empty(device).await?);
    let out = alloc(device, 16 * run)?;
    // Queries [head, 128]; keys [head, step, 128]; values [head, Vc, step, 8]; gates [head, decay and 3 betas]; z.
    let names = ["queries", "keys", "values", "decay and betas", "output gate"];
    let mut want: [[Vec<f32>; 2]; 5] = Default::default();
    for token in 0..TOKENS {
        let mut users = vec![0u8; 16 * run];
        users[..run].copy_from_slice(row(0, token));
        users[9 * run..][..run].copy_from_slice(row(1, token));
        let users = upload(device, users).await?;
        gdp.run(device, &room, &memory, &users, &out, &mut Times::new()).await?;
        let keys = floats(&read(device, &room.keys).await?);
        let channels = floats(&read(device, &room.channels).await?);
        let z = floats(&read(device, &room.gate).await?);
        for (p, (two, round)) in [(0, 0), (1, 4)].into_iter().enumerate() {
            // [Two, head, Vc, Four, Round, Kd], [Two, head, Vc, Many, Round, Vr], [Two, head, Vc, Round, Vr]
            let key = |h: usize, i: usize| &keys[((((two * HEADS + h) * 8) * 4 + i) * 8 + round) * 128..][..128];
            let channel =
                |h: usize, c: usize, i: usize| &channels[((((two * HEADS + h) * 8 + c) * 8 + i) * 8 + round) * 8..][..8];
            for h in 0..HEADS {
                want[0][p].extend_from_slice(key(h, 0));
                (1..4).for_each(|i| want[1][p].extend_from_slice(key(h, i)));
                (0..8).for_each(|c| (0..3).for_each(|i| want[2][p].extend_from_slice(channel(h, c, i))));
                (3..7).for_each(|i| want[3][p].push(channel(h, 0, i)[0]));
                (0..8).for_each(|c| want[4][p].extend_from_slice(&z[(((two * HEADS + h) * 8 + c) * 8 + round) * 8..][..8]));
            }
        }
    }

    // --- 128 tokens at a time ---
    let few = le(floats(&front_tables(&block::bytes)?.1).into_iter().step_by(8));
    let few = upload(device, few).await?;
    let unit = (0..64).map(|at| f32::from(u8::from(at / 8 == at % 8)));
    let units = upload(device, le(unit).repeat(512)).await?;
    let mut tail = upload(device, vec![0; 512 * 2 * 4 * 40 * 4]).await?;
    let (activated, plain) = (alloc(device, 512 * 256 * 40 * 4)?, alloc(device, 512 * 256 * 8 * 4)?);
    let values = 2 * HEADS * 128 * 8 * 8 * 4;
    let made = Prepared {
        queries: alloc(device, 2 * HEADS * 128 * 128 * 4)?,
        keys: alloc(device, 2 * HEADS * 128 * 3 * 128 * 4)?,
        values: alloc(device, values * 3)?,
        gates: alloc(device, 2 * HEADS * 16 * 4 * 24 * 4)?,
        z: alloc(device, values)?,
    };
    let mut got: [[Vec<f32>; 2]; 5] = Default::default();
    let mut us: [Vec<f64>; 2] = Default::default();
    for half in 0..TOKENS / 128 {
        let part: Vec<u8> = (0..2)
            .flat_map(|p| (0..128).map(move |t| (p, t)))
            .flat_map(|(p, t)| row(p, half * 128 + t))
            .copied()
            .collect();
        let part = upload(device, part).await?;
        let before = read(device, &tail).await?;
        for _ in 0..10 {
            tail = upload(device, before.clone()).await?;
            let mut times = Times::new();
            let (w, t, r): (front::Weights, front::PromptTaps, front::PromptRows) =
                (tensor(&gdp.weights)?, tensor(&few)?, tensor(&part)?);
            let mut at: front::PromptTail = tensor(&tail)?;
            let (mut a, mut b): (front::PromptActivated, front::PromptPlain) = (tensor(&activated)?, tensor(&plain)?);
            timed!(times, "front", gdp_prompt_front, (&mut *device, &w, &t, &r, &mut at, &mut a, &mut b));
            let (heads, rest, scalars): (Heads, Rest, Scalars) =
                (tensor(&activated)?, tensor(&activated)?, tensor(&plain)?);
            let (scales, decays, unit): (Scales, Decays, Units) =
                (tensor(&gdp.scales)?, tensor(&gdp.decays)?, tensor(&units)?);
            let (mut q, mut k): (BlockQueries, BlockKeys) = (tensor(&made.queries)?, tensor(&made.keys)?);
            let (mut v, mut g): (BlockValues, BlockGates) = (tensor(&made.values)?, tensor(&made.gates)?);
            let mut z: BlockZ = tensor(&made.z)?;
            let args = (
                &mut *device, &heads, &rest, &scalars, &scales, &decays, &unit, &mut q, &mut k, &mut v, &mut g, &mut z,
            );
            timed!(times, "prep", gdp_prompt_prep, args);
            us.iter_mut().zip(&times.spans).for_each(|(us, (_, time))| us.push(*time));
        }
        let parts = [&made.queries, &made.keys, &made.values, &made.gates, &made.z];
        let mut all = Vec::new();
        for part in parts {
            all.push(floats(&read(device, part).await?));
        }
        for p in 0..2 {
            for t in 0..128 {
                for h in 0..HEADS {
                    let head = p * HEADS + h;
                    got[0][p].extend_from_slice(&all[0][(head * 128 + t) * 128..][..128]);
                    got[1][p].extend_from_slice(&all[1][(head * 128 + t) * 3 * 128..][..3 * 128]);
                    let gate = |row: usize, step: usize| all[3][((head * 16 + t / 8) * 4 + row) * 24 + t % 8 * 3 + step];
                    // The decays before the second and third sub-step must be 1.
                    let ones = if gate(0, 1) == 1.0 && gate(0, 2) == 1.0 { gate(0, 0) } else { f32::NAN };
                    got[3][p].extend([ones, gate(1, 0), gate(1, 1), gate(1, 2)]);
                    for c in 0..8 {
                        got[2][p].extend_from_slice(&all[2][((head * 8 + c) * 128 + t) * 24..][..24]);
                        got[4][p].extend_from_slice(&all[4][((head * 8 + c) * 128 + t) * 8..][..8]);
                    }
                }
            }
        }
    }
    let mut report = Vec::new();
    for ((name, got), want) in names.iter().zip(&got).zip(&want) {
        for p in 0..2 {
            let far = |want: &[f32]| {
                assert_eq!(got[p].len(), want.len());
                let rms = (want.iter().map(|w| f64::from(*w).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
                got[p].iter().zip(want).fold(0f64, |worst, (g, w)| {
                    let off = f64::from(g - w).abs();
                    if off.is_nan() { f64::INFINITY } else { worst.max(off) }
                }) / rms
            };
            report.push((format!("prompt prep, {name}, prompt {p}: largest error over rms"), far(&want[p])));
            report.push((format!("prompt prep, {name}, prompt {p}: control (must be large)"), far(&want[1 - p])));
        }
    }
    for (what, us) in ["front", "prep"].iter().zip(&mut us) {
        us.remove(0);
        us.sort_by(f64::total_cmp);
        report.push((format!("prompt {what} us, 2 x 128 tokens"), us[us.len() / 2]));
    }
    Ok(report)
}
