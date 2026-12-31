//! NemoChonk (Mistral 5)'s sums over the experts for prompts (innergate, 2026-12-30): 512 tokens in one launch, a token
//! a slice. A token's ten outputs come from wherever `mistral5_experts_prompt` left them, by a gather; `z` is their sum
//! by the router's weights in FP32 and `x = bf16(z rsqrt(mean z^2 + 1e-5) norm)`, as `mistral5_join` has it.

use super::mistral5_gdp_block::{Times, alloc, le, timed, upload};
use super::mistral5_layer::{halves, read};
use super::qwen4_arena::tensor;
use furiosa_opt_std::prelude::*;
use std::io;

axes![Token = 512, Top = 10, Place = 36864, Latent = 768];

type Chip = m![1];
type One = m![1 # 8];
pub(super) type ChipDm<D, C, E> = DmTensor<D, C, m![Token / 256], m![Token % 256], E>;
type ChipVrf<C, E> = VrfTensor<f32, C, m![Token / 256], m![Token % 256], E>;
type Dm<D, E> = ChipDm<D, Chip, E>;

/// Up to 18 launches' rows of `mistral5_experts_prompt::RowsOut`, whose order of a row's values this is.
pub type Pool = HbmTensor<bf16, Chip, m![Place, Latent % 256 / 8, Latent / 256, Latent % 8]>;
/// The byte offset in `Pool` of every token's ten outputs.
pub type At = HbmTensor<i32, Chip, m![Token, Top]>;
/// 32 times `mistral5_route::RouteWeights`.
pub type Weights = HbmTensor<f32, Chip, m![Token, Top, 1 # 8]>;
pub type Norm = HbmTensor<bf16, Chip, m![Latent]>;
pub type Normed = HbmTensor<bf16, Chip, m![Token, Latent]>;

/// Every token's outputs `y` by the router's weights, added up; `E` is a row's order.
pub(super) fn weigh<C: M, E: M>(
    device: &mut Device,
    y: &ChipDm<bf16, C, m![Top, { E }]>,
    weights: &ChipDm<f32, C, m![Top, 1 # 8]>,
) -> ChipDm<f32, C, m![Latent]> {
    let weights: ChipVrf<C, m![Top, 1 # 8]> =
        device.sub.begin(weights.view()).fetch::<m![Top], One>().collect::<m![Top], One>().to_vrf();
    // The fetch puts the values into their own order.
    device
        .main
        .begin(y.view())
        .fetch::<m![Latent / 8, Top], m![Latent % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Latent / 8, Top], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Latent / 8, Top, Latent % 8 / 4], m![Latent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weights)
        .vector_intra_slice_reduce::<Top, m![Latent / 4], m![Latent % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![Latent / 8], m![Latent % 8]>()
        .vector_final()
        .commit_trim::<m![Latent % 8]>()
        .commit()
}

/// The sums `z`, normed.
pub(super) fn normalise<C: M>(
    device: &mut Device,
    z: &ChipDm<f32, C, m![Latent]>,
    norm: &ChipDm<bf16, C, m![Latent]>,
) -> ChipDm<bf16, C, m![Latent]> {
    let mean: ChipDm<f32, C, One> = device
        .main
        .begin(z.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Latent / 4], m![Latent % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Latent, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(768.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: ChipVrf<C, One> = device
        .sub
        .begin(mean.view())
        .fetch::<m![1], One>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    let norm: ChipVrf<C, m![Latent]> = device
        .sub
        .begin(norm.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .to_vrf();
    device
        .main
        .begin(z.view())
        .fetch::<m![Latent / 8], m![Latent % 8]>()
        .collect::<m![Latent / 8], m![Latent % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Latent / 4], m![Latent % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &norm)
        .vector_widen_concat::<m![Latent / 8], m![Latent % 8]>()
        .vector_final()
        .cast::<bf16, m![Latent % 8 # 16]>()
        .commit_trim::<m![Latent % 8]>()
        .commit()
}

/// 512 tokens' weighed sums, normed.
#[device(chip = 1)]
pub fn experts_sum512(device: &mut Device, pool: &Pool, at: &At, weights: &Weights, norm: &Norm, out: &mut Normed) {
    let y: Dm<bf16, m![Top, Latent % 256 / 8, Latent / 256, Latent % 8]> = pool
        .gather::<m![Place], m![Latent % 256 / 8, Latent / 256, Latent % 8]>()
        .by_byte_offsets(at)
        .to_dm(&mut device.tdma);
    let weights: Dm<f32, m![Top, 1 # 8]> = weights.to_dm(&mut device.tdma);
    let norm: Dm<bf16, m![Latent]> = norm.to_dm(&mut device.tdma);
    let z = weigh(device, &y, &weights);
    let x = normalise(device, &z, &norm);
    x.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// Random outputs all over the pool, weights and norm, against the host's f64: a BF16 result may round to the
/// neighbour, 1 / 256 of the value.
pub async fn check(device: &mut Device) -> io::Result<Vec<(String, f64)>> {
    const WIDTH: usize = 768;
    let (tokens, top, places) = (Token::SIZE, Top::SIZE, Place::SIZE);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as usize
    };
    let bytes = |values: &[bf16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    let pool: Vec<bf16> =
        (0..places * WIDTH).map(|_| bf16::from_f32((next() % 65536) as f32 / 32768.0 - 1.0)).collect();
    let at: Vec<usize> = (0..tokens * top).map(|_| next() % places).collect();
    let weights: Vec<f32> = (0..tokens * top).map(|_| (next() % 4096) as f32 / 4096.0).collect();
    let norm: Vec<bf16> = (0..WIDTH).map(|_| bf16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0)).collect();
    // A row's place of value `v`.
    let inside = |v: usize| (v % 256 / 8 * 3 + v / 256) * 8 + v % 8;
    let mut want = vec![0f64; tokens * WIDTH];
    for (token, want) in want.chunks_exact_mut(WIDTH).enumerate() {
        for pick in token * top..(token + 1) * top {
            let row = &pool[at[pick] * WIDTH..][..WIDTH];
            want.iter_mut()
                .enumerate()
                .for_each(|(v, z)| *z += f64::from(weights[pick]) * f64::from(row[inside(v)].to_f32()));
        }
        let mean = want.iter().map(|z| z * z).sum::<f64>() / WIDTH as f64;
        want.iter_mut().zip(&norm).for_each(|(z, n)| *z *= f64::from(n.to_f32()) / (mean + 1e-5).sqrt());
    }

    let pool = upload(device, bytes(&pool)).await?;
    let offsets = at.iter().flat_map(|&at| ((at * WIDTH * 2) as i32).to_le_bytes()).collect();
    let offsets = upload(device, offsets).await?;
    // Only the first of eight counts.
    let weights = upload(device, le(weights.iter().flat_map(|&w| [w, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]))).await?;
    let norm = upload(device, bytes(&norm)).await?;
    let out = alloc(device, tokens * WIDTH * 2)?;
    let mut us = Vec::new();
    for _ in 0..10 {
        let mut times = Times::new();
        let (p, a, w, n): (Pool, At, Weights, Norm) = (tensor(&pool)?, tensor(&offsets)?, tensor(&weights)?, tensor(&norm)?);
        let mut x: Normed = tensor(&out)?;
        timed!(times, "sum", experts_sum512, (&mut *device, &p, &a, &w, &n, &mut x));
        us.push(times.spans[0].1);
    }
    us.remove(0);
    us.sort_by(f64::total_cmp);
    let got: Vec<f64> = halves(&read(device, &out).await?).into_iter().map(|x| f64::from(x.to_f32())).collect();
    let far = |want: &[f64], got: &[f64]| {
        got.iter().zip(want).filter(|(g, w)| !((*g - *w).abs() <= w.abs() / 200.0 + 1e-5)).count() as f64
    };
    Ok(vec![
        (format!("experts sum, values off, of {}", want.len()), far(&want, &got)),
        ("experts sum, control, the next token's (must be nearly all)".into(), far(&want[WIDTH..], &got)),
        ("experts sum us, 512 tokens".into(), us[us.len() / 2]),
    ])
}
