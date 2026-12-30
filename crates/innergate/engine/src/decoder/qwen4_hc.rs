//! Qwen4 MoE's hyper-connection mixer (`Qwen4MoeTextGatedResidual`) on one chip, one row a call
//! (innergate, 2026-12-11). The host program that runs the rest of the model supplies the weights
//! and keeps the residual `hyper_input + mixed_out x gates`.
//!
//! For a row `x` of 4 streams x 2048:
//! - `n = x / rms(x) per stream x (1 + w)`: a unit RMS norm per stream, then `u + u w` (two
//!   roundings more than the reference's one; `1 + w` itself would lose `w`'s bits in BF16);
//! - `mixed = mean_streams(sigmoid(up(silu(down(n) / 4))) n)`: `down` arrives divided by 4 (exact),
//!   the mean is a constant projection with 0.25 on each stream's diagonal, one FP32 sum rounded once;
//! - `gates = sigmoid(inject(n) / 4)`, `inject` divided by 4 and padded to 256 outputs; the host
//!   doubles the first 4.

use super::qwen4_arena::{Arena, Pending, pending, tensor};
use super::qwen4_project::{Dense, Hidden, Row, Wide, download};
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::ops::normalization::{Epsilon, Rms};
use furiosa_opt_models::ops::pointwise::activation::{Sigmoid, Silu};
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use furiosa_opt_std::runtime::launch;
use std::collections::HashMap;
use std::io;

// Gates: the 4 inject rows padded to 256, the fewest fom's one-row projection takes;
// `qwen4_fused` reads only the first 4.
axes![Streams = 4, Rank = 256, Gates = 256];

type Chip = m![1];
pub(crate) type Streamed = HbmTensor<bf16, Chip, m![Streams, Hidden]>;
pub(crate) type Norm = Rms<(), Epsilon<Chip>>;

/// `x / rms(x) (1 + w)` per stream of `input`, `offset` holding `w`.
#[device(chip = 1)]
pub fn hc_norm(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    input: &Streamed,
) -> Row<Wide> {
    hc_norm_body(device, norm, offset, input)
}

pub fn hc_norm_body(
    device: &mut Device,
    norm: &Norm,
    offset: &Row<Wide>,
    input: &Streamed,
) -> Row<Wide> {
    let unit: Streamed = norm.forward(device, input);
    // SAFETY: 4 x 2048 regroups into 8192 in the same order.
    let unit: Row<Wide> = unsafe { unit.reshape::<Chip, m![Wide]>() };
    let scaled = Multiply.forward(device, (&unit, offset));
    Add.forward(device, (&unit, &scaled))
}

/// The mixed row of the normalized streams `normed`.
#[device(chip = 1)]
pub fn hc_mix(
    device: &mut Device,
    down: &Dense<Wide, Rank>,
    up: &Dense<Rank, Wide>,
    mean: &Dense<Wide, Hidden>,
    normed: &Row<Wide>,
) -> Row<Hidden> {
    let low = Affine::new(down, ()).forward(device, normed);
    let low = Silu.forward(device, &low);
    let weights = Affine::new(up, ()).forward(device, &low);
    let weights = Sigmoid.forward(device, &weights);
    let product = Multiply.forward(device, (&weights, normed));
    let _ = mean;
    stream_mean(device, product)
}

/// The mean of a row's 4 streams: one FP32 sum of the quarters, rounded once to BF16, as
/// Transformers' BF16 mean over the stream axis rounds it. 16 features a slice on 128 slices.
fn stream_mean(device: &mut Device, product: Row<Wide>) -> Row<Hidden> {
    type Slices = m![Hidden / 16 # 256];
    // SAFETY: 8192 is the 4 streams of 2048 in order.
    let product: Streamed = unsafe { product.reshape::<Chip, m![Streams, Hidden]>() };
    let product: DmTensor<bf16, Chip, m![1 # 2], Slices, m![Streams, Hidden % 16]> =
        product.to_dm(&mut device.tdma);
    let mean: DmTensor<bf16, Chip, m![1 # 2], Slices, m![Hidden % 16]> = device
        .main
        .begin(product.view())
        .fetch::<m![Streams, Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams, Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Streams, Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.25_f32)
        .vector_intra_slice_reduce::<Streams, m![Hidden % 16 / 8, Hidden % 8 / 4], m![Hidden % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    let mut out: Row<Hidden> = HbmTensor::new();
    mean.view().to_hbm_view(&mut device.tdma, out.view_mut());
    out
}

/// `sigmoid(inject(normed) / 4)`, the first 4 of 256 defined.
#[device(chip = 1)]
pub fn hc_gates(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
) -> Row<Gates> {
    hc_gates_body(device, inject, normed)
}

pub fn hc_gates_body(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
) -> Row<Gates> {
    let gates = Affine::new(inject, ()).forward(device, normed);
    Sigmoid.forward(device, &gates)
}

/// The 4 inject gates `bf16(sigmoid(bf16(w_s . normed)))` from the first 4 rows of the padded
/// inject weight, into `gates[0..4]` (the rest unwritten; `inject` reads only those): `hc_gates`
/// loads all 256 rows, 4 MB for 64 KB of weights. One cluster, 32 inputs a slice.
pub fn gates4_body(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
    gates: &mut Row<Gates>,
) {
    type Cl = m![1 # 2];
    type Sl = m![Wide / 32];
    // SAFETY: [256, 8192] is [64, 4, 8192] in order; tile 0 holds the 4 real rows.
    let rows: HbmTensorView<'_, bf16, Chip, m![Gates / 4, Streams, Wide]> =
        unsafe { inject.view().reshape() };
    let w: DmTensor<bf16, Chip, Cl, Sl, m![Streams, Wide % 32]> = rows
        .tile::<m![Gates / 4], 1, m![1 # 64, Streams, Wide]>(0)
        .to_dm(&mut device.tdma);
    let x: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 32]> = normed.to_dm(&mut device.tdma);
    let x: VrfTensor<f32, Chip, Cl, Sl, m![Wide % 32]> = device
        .sub
        .begin(x.view())
        .fetch::<m![Wide % 32 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Wide % 32 / 8], m![Wide % 8]>()
        .to_vrf();
    let logits: DmTensor<bf16, Chip, Cl, m![1 # 256], m![Streams, 1 # 8]> = device
        .main
        .begin(w.view())
        .fetch::<m![Streams, Wide % 32 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams, Wide % 32 / 8], m![Wide % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Streams, Wide % 32 / 4], m![Wide % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x)
        .vector_intra_slice_reduce::<Wide, m![Streams], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<m![1 # 256], m![Streams]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let four: DmTensor<bf16, Chip, Cl, m![1 # 256], m![Streams]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .transpose::<m![1], m![Streams # 16]>()
        .commit_trim::<m![Streams]>()
        .commit();
    // SAFETY: [256] is [64, 4] in order.
    let mut out: HbmTensorViewMut<'_, bf16, Chip, m![Gates / 4, Streams]> =
        unsafe { gates.view_mut().reshape() };
    four.view().to_hbm_view(
        &mut device.tdma,
        out.tile::<m![Gates / 4], 1, m![1 #{!} 64, Streams]>(0),
    );
}

/// `gates4_body` as a kernel (for checks against `hc_gates`).
#[device(chip = 1)]
pub fn hc_gates4(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
    gates: &mut Row<Gates>,
) {
    gates4_body(device, inject, normed, gates)
}

fn fom_mix() -> bool {
    std::env::var_os("QWEN4_FOM_MIX").is_some()
}

struct Mixer {
    norm: Norm,
    offset: Row<Wide>,
    down: Dense<Wide, Rank>,
    up: Dense<Rank, Wide>,
    inject: Option<Dense<Wide, Gates>>,
}

/// Hyper-connection mixers in HBM by module name, and the stream mean they share.
pub struct HyperConnections {
    epsilon: f32,
    mean: Dense<Wide, Hidden>,
    mixers: HashMap<String, Mixer>,
}

async fn put<A: M>(device: &mut Device, values: Vec<bf16>) -> io::Result<HbmTensor<bf16, Chip, A>> {
    (HostTensor::<bf16, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

fn check(name: &str, values: &[bf16], len: usize) -> io::Result<()> {
    if values.len() == len {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name} takes {len} values, not {}", values.len()),
        ))
    }
}

/// The device rows one mix writes, reused by every call.
pub struct HcScratch {
    input: HbmBuffer,
    normed: HbmBuffer,
    /// The mixed row, [Hidden] BF16.
    pub x: HbmBuffer,
    /// The gates, [256] BF16, the first 4 defined.
    pub gates: HbmBuffer,
}

impl HcScratch {
    /// The residual streams, [Streams, Hidden] BF16.
    pub fn h(&self) -> &HbmBuffer {
        &self.input
    }

    /// The same `normed`, `x` and `gates` buffers over another owner of the streams: a batch's row
    /// `u`'s streams (the same layout) as this scratch's, for the single-user kernels.
    pub fn with_streams(&self, streams: HbmBuffer) -> io::Result<Self> {
        Ok(Self {
            input: streams,
            normed: self.normed.alias(..).map_err(io::Error::other)?,
            x: self.x.alias(..).map_err(io::Error::other)?,
            gates: self.gates.alias(..).map_err(io::Error::other)?,
        })
    }

    /// [`Self::with_streams`] with the mixed row going to `x` instead.
    pub fn with_row(&self, streams: HbmBuffer, x: HbmBuffer) -> io::Result<Self> {
        Ok(Self {
            x,
            ..self.with_streams(streams)?
        })
    }

    pub fn new(arena: &mut Arena) -> io::Result<Self> {
        Ok(Self {
            input: arena.take(Wide::SIZE * 2)?,
            normed: arena.take(Wide::SIZE * 2)?,
            x: arena.take(Hidden::SIZE * 2)?,
            gates: arena.take(Gates::SIZE * 2)?,
        })
    }
}

impl HyperConnections {
    /// Uploads `input` and submits mixer `name` into `scratch` (the mixed row, and the gates
    /// unless it is the final mixer, which this returns false for); `pending` gets the work.
    pub async fn submit(
        &self,
        device: &mut Device,
        name: &str,
        input: Vec<bf16>,
        scratch: &HcScratch,
        work: &mut Vec<Pending>,
    ) -> io::Result<bool> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let _ = mixer;
        Self::upload(device, input, scratch).await?;
        self.submit_resident(device, name, scratch, work)
    }

    /// Uploads the residual streams `input` into `scratch`.
    pub async fn upload(
        device: &mut Device,
        input: Vec<bf16>,
        scratch: &HcScratch,
    ) -> io::Result<()> {
        check("input", &input, Wide::SIZE)?;
        let t = std::time::Instant::now();
        let mut streams: Streamed = tensor(&scratch.input)?;
        (HostTensor::<bf16, m![Streams, Hidden]>::from_vec(input)
            .to_hbm::<Chip, m![Streams, Hidden]>(&mut device.pdma))
        .output(&mut streams)
        .await
        .map_err(io::Error::other)?;
        super::qwen4_profile::record("hc.upload", t);
        Ok(())
    }

    /// Submits mixer `name` of the residual streams already in `scratch`, as `submit` does.
    pub fn submit_resident(
        &self,
        device: &mut Device,
        name: &str,
        scratch: &HcScratch,
        work: &mut Vec<Pending>,
    ) -> io::Result<bool> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let streams: Streamed = tensor(&scratch.input)?;
        let mut normed: Row<Wide> = tensor(&scratch.normed)?;
        work.push(pending(
            launch(
                hc_norm,
                (&mut *device, &mixer.norm, &mixer.offset, &streams),
            )
            .output(&mut normed)
            .submit(),
        ));
        let mut x: Row<Hidden> = tensor(&scratch.x)?;
        work.push(pending(if fom_mix() {
            launch(
                hc_mix,
                (&mut *device, &mixer.down, &mixer.up, &self.mean, &normed),
            )
            .output(&mut x)
            .submit()
        } else {
            launch(
                super::qwen4_mix::mix,
                (&mut *device, &mixer.down, &mixer.up, &normed),
            )
            .output(&mut x)
            .submit()
        }));
        match &mixer.inject {
            Some(inject) => {
                let mut gates: Row<Gates> = tensor(&scratch.gates)?;
                work.push(pending(
                    launch(hc_gates, (&mut *device, inject, &normed))
                        .output(&mut gates)
                        .submit(),
                ));
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Mixer `name`'s norm, offset, down, up and inject weights (for fused kernels).
    #[allow(clippy::type_complexity)]
    pub fn parts(
        &self,
        name: &str,
    ) -> io::Result<(
        &Norm,
        &Row<Wide>,
        &Dense<Wide, Rank>,
        &Dense<Rank, Wide>,
        Option<&Dense<Wide, Gates>>,
    )> {
        let m = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        Ok((&m.norm, &m.offset, &m.down, &m.up, m.inject.as_ref()))
    }

    /// Mixer `name` on the normalized row in `scratch`, fused and as fom's chain (innergate check):
    /// (mismatching values, worst relative difference, first mismatch as (index, fused, fom)).
    pub async fn mix_check(
        &self,
        device: &mut Device,
        name: &str,
        scratch: &HcScratch,
    ) -> io::Result<(usize, f32, Option<(usize, f32, f32)>)> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let normed: Row<Wide> = tensor(&scratch.normed)?;
        let fast = launch(
            super::qwen4_mix::mix,
            (&mut *device, &mixer.down, &mixer.up, &normed),
        )
        .await
        .map_err(io::Error::other)?;
        let slow = launch(
            hc_mix,
            (&mut *device, &mixer.down, &mixer.up, &self.mean, &normed),
        )
        .await
        .map_err(io::Error::other)?;
        let fast = download(device, fast).await?;
        let slow = download(device, slow).await?;
        let (mut count, mut worst, mut first) = (0, 0f32, None);
        for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
            let (a, b) = (a.to_f32(), b.to_f32());
            if a != b {
                count += 1;
                worst = worst.max((a - b).abs() / b.abs().max(1e-2));
                first.get_or_insert((i, a, b));
            }
        }
        Ok((count, worst, first))
    }

    /// Mixer `name` over a chunk of 128 rows (the streams in `scratch` times a factor per row) by
    /// `qwen4_prefill::hc_rows` against the one-row chain per row (innergate check):
    /// for x and the 4 gates, (differing values, worst relative difference, first (index, rows, one)).
    #[allow(clippy::type_complexity)]
    pub async fn rows_check(
        &self,
        device: &mut Device,
        name: &str,
        scratch: &HcScratch,
    ) -> io::Result<[(usize, f32, Option<(usize, f32, f32)>); 2]> {
        use super::qwen4_prefill::{Chunk, Lines, Rows, StreamRows};
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let Some(inject) = &mixer.inject else {
            return Ok([(0, 0.0, None), (0, 0.0, None)]);
        };
        let streams: Streamed = tensor(&scratch.input)?;
        let h: Vec<bf16> = streams
            .to_host::<m![Streams, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let offset: Vec<bf16> = mixer
            .offset
            .to_host::<m![Wide]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let rows: Vec<Vec<bf16>> = (0..128)
            .map(|r| {
                let f = (if r % 2 == 0 { 1.0 } else { -1.0 }) * (0.25 + r as f32 / 32.0);
                h.iter().map(|v| bf16::from_f32(v.to_f32() * f)).collect()
            })
            .collect();
        let (mut want_x, mut want_g) = (Vec::new(), Vec::new());
        for row in &rows {
            let mut one: Streamed = HbmTensor::alloc(device).map_err(other)?;
            (HostTensor::<bf16, m![Streams, Hidden]>::from_vec(row.clone())
                .to_hbm::<Chip, m![Streams, Hidden]>(&mut device.pdma))
            .output(&mut one)
            .await
            .map_err(other)?;
            let normed = launch(hc_norm, (&mut *device, &mixer.norm, &mixer.offset, &one))
                .await
                .map_err(other)?;
            let x = launch(
                hc_mix,
                (&mut *device, &mixer.down, &mixer.up, &self.mean, &normed),
            )
            .await
            .map_err(other)?;
            let g = launch(hc_gates, (&mut *device, inject, &normed))
                .await
                .map_err(other)?;
            want_x.extend(download(device, x).await?);
            want_g.extend(download(device, g).await?[..4].iter().copied());
        }
        let mut input: StreamRows = HbmTensor::alloc(device).map_err(other)?;
        (HostTensor::<bf16, m![Lines, Hidden]>::from_vec(rows.concat())
            .to_hbm::<Chip, m![Lines, Hidden]>(&mut device.pdma))
        .output(&mut input)
        .await
        .map_err(other)?;
        let mut offsets: Rows<Wide> = HbmTensor::alloc(device).map_err(other)?;
        (HostTensor::<bf16, m![Chunk, Wide]>::from_vec(offset.repeat(128))
            .to_hbm::<Chip, m![Chunk, Wide]>(&mut device.pdma))
        .output(&mut offsets)
        .await
        .map_err(other)?;
        let mut x: Rows<Hidden> = HbmTensor::alloc(device).map_err(other)?;
        let mut g: Rows<Gates> = HbmTensor::alloc(device).map_err(other)?;
        launch(
            super::qwen4_prefill::hc_rows,
            (
                &mut *device,
                &mixer.norm,
                &offsets,
                &mixer.down,
                &mixer.up,
                &self.mean,
                inject,
                &input,
                &mut x,
                &mut g,
            ),
        )
        .await
        .map_err(other)?;
        let got_x = x
            .to_host::<m![Chunk, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let got_g: Vec<bf16> = g
            .to_host::<m![Chunk, Gates]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec()
            .chunks(256)
            .flat_map(|c| c[..4].to_vec())
            .collect();
        let compare = |a: &[bf16], b: &[bf16]| {
            let (mut count, mut worst, mut first) = (0, 0f32, None);
            for (i, (p, q)) in a.iter().zip(b).enumerate() {
                let (p, q) = (p.to_f32(), q.to_f32());
                if p.to_bits() != q.to_bits() {
                    count += 1;
                    worst = worst.max((p - q).abs() / q.abs().max(1e-2));
                    first.get_or_insert((i, p, q));
                }
            }
            (count, worst, first)
        };
        Ok([compare(&got_x, &want_x), compare(&got_g, &want_g)])
    }

    /// Mixer `name`'s 4 inject gates on the normalized row in `scratch` by `hc_gates4` and by
    /// `hc_gates` (innergate check): (ours, fom's).
    pub async fn gates_check(
        &self,
        device: &mut Device,
        name: &str,
        scratch: &HcScratch,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let Some(inject) = &mixer.inject else {
            return Ok((vec![], vec![]));
        };
        let normed: Row<Wide> = tensor(&scratch.normed)?;
        let mut fast: Row<Gates> = HbmTensor::alloc(device).map_err(io::Error::other)?;
        launch(hc_gates4, (&mut *device, inject, &normed, &mut fast))
            .await
            .map_err(io::Error::other)?;
        let slow = launch(hc_gates, (&mut *device, inject, &normed))
            .await
            .map_err(io::Error::other)?;
        let fast = download(device, fast).await?;
        let slow = download(device, slow).await?;
        Ok((
            fast[..4].iter().map(|v| v.to_f32()).collect(),
            slow[..4].iter().map(|v| v.to_f32()).collect(),
        ))
    }

    /// Mixer `name` on the streams in `scratch` (innergate check): `hc_norm2` against the
    /// `normed` row there, and `gates_inject` against `hc_gates` + `qwen4_tail::inject` (y =
    /// stream 0); the differing values of each.
    pub async fn norm_inject_check(
        &self,
        device: &mut Device,
        name: &str,
        scratch: &HcScratch,
    ) -> io::Result<(usize, Option<usize>)> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        let input: Streamed = tensor(&scratch.input)?;
        let normed: Row<Wide> = tensor(&scratch.normed)?;
        let differ = |a: &[bf16], b: &[bf16]| {
            a.iter()
                .zip(b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count()
        };
        let ours = launch(hc_norm2, (&mut *device, &mixer.offset, &input))
            .await
            .map_err(io::Error::other)?;
        let ours = download::<Wide>(device, ours).await?;
        let theirs = download::<Wide>(device, tensor(&scratch.normed)?).await?;
        let norm = differ(&ours, &theirs);
        let Some(inject) = &mixer.inject else {
            return Ok((norm, None));
        };
        let host = download::<Wide>(device, tensor(&scratch.input)?).await?;
        let y = put::<m![Hidden]>(device, host[..Hidden::SIZE].to_vec()).await?;
        let mut h1 = put::<m![Streams, Hidden]>(device, host.clone()).await?;
        let mut h2 = put::<m![Streams, Hidden]>(device, host.clone()).await?;
        let gates = launch(hc_gates, (&mut *device, inject, &normed))
            .await
            .map_err(io::Error::other)?;
        launch(
            super::qwen4_tail::inject,
            (&mut *device, &mut h1, &y, &gates),
        )
        .await
        .map_err(io::Error::other)?;
        launch(gates_inject, (&mut *device, inject, &normed, &y, &mut h2))
            .await
            .map_err(io::Error::other)?;
        // SAFETY: 4 x 2048 regroups into 8192 in the same order.
        let a = download::<Wide>(device, unsafe { h1.reshape::<Chip, m![Wide]>() }).await?;
        let b = download::<Wide>(device, unsafe { h2.reshape::<Chip, m![Wide]>() }).await?;
        let g = download::<Gates>(device, gates).await?;
        for (i, (p, q)) in a
            .iter()
            .zip(&b)
            .enumerate()
            .filter(|(_, (p, q))| p.to_bits() != q.to_bits())
            .take(4)
        {
            eprintln!(
                "qwen4 inject differ {name} at {i}: fom {:e} ours {:e} h {:e} y {:e} g {:e}",
                p.to_f32(),
                q.to_f32(),
                host[i].to_f32(),
                host[i % Hidden::SIZE].to_f32(),
                g[i / Hidden::SIZE].to_f32()
            );
        }
        Ok((norm, Some(differ(&a, &b))))
    }

    /// No mixers yet; `epsilon` is the norms' epsilon.
    pub async fn new(device: &mut Device, epsilon: f32) -> io::Result<Self> {
        let mut mean = vec![bf16::from_f32(0.0); Hidden::SIZE * Wide::SIZE];
        for out in 0..Hidden::SIZE {
            for stream in 0..Streams::SIZE {
                mean[out * Wide::SIZE + stream * Hidden::SIZE + out] = bf16::from_f32(0.25);
            }
        }
        let mean = put::<m![Hidden, Wide]>(device, mean).await?;
        Ok(Self {
            epsilon,
            mean,
            mixers: HashMap::new(),
        })
    }

    /// Adds mixer `name`: `offset` its norm's `w` (8192), `down` [256, 8192] already divided by 4,
    /// `up` [8192, 256], `inject` [256, 8192] already divided by 4 and padded with zero rows, or none
    /// for the final mixer.
    pub async fn add(
        &mut self,
        device: &mut Device,
        name: String,
        offset: Vec<bf16>,
        down: Vec<bf16>,
        up: Vec<bf16>,
        inject: Option<Vec<bf16>>,
    ) -> io::Result<()> {
        check("offset", &offset, Wide::SIZE)?;
        check("down", &down, Rank::SIZE * Wide::SIZE)?;
        check("up", &up, Wide::SIZE * Rank::SIZE)?;
        if let Some(inject) = &inject {
            check("inject", inject, Gates::SIZE * Wide::SIZE)?;
        }
        let epsilon: Epsilon<Chip> =
            (HostTensor::<f32, m![1 # 8]>::from_vec(std::iter::once(self.epsilon).chain([0.0; 7]))
                .to_hbm(&mut device.pdma))
            .await
            .map_err(io::Error::other)?;
        let mixer = Mixer {
            norm: Rms::new((), epsilon),
            offset: put::<m![Wide]>(device, offset).await?,
            down: put::<m![Rank, Wide]>(device, down).await?,
            up: put::<m![Wide, Rank]>(device, up).await?,
            inject: match inject {
                Some(inject) => Some(put::<m![Gates, Wide]>(device, inject).await?),
                None => None,
            },
        };
        self.mixers.insert(name, mixer);
        Ok(())
    }

    /// Mixer `name` of the row `input` (8192): the mixed row (2048) and, unless it is the final
    /// mixer, its 256 gates (the first 4 defined).
    pub async fn forward(
        &self,
        device: &mut Device,
        name: &str,
        input: Vec<bf16>,
    ) -> io::Result<(Vec<bf16>, Option<Vec<bf16>>)> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        check("input", &input, Wide::SIZE)?;
        let t = std::time::Instant::now();
        let input = put::<m![Streams, Hidden]>(device, input).await?;
        super::qwen4_profile::record("hc.upload", t);
        let t = std::time::Instant::now();
        let normed = (launch(hc_norm, (&mut *device, &mixer.norm, &mixer.offset, &input)))
            .await
            .map_err(io::Error::other)?;
        super::qwen4_profile::record("hc.launch.norm", t);
        let mixed = if fom_mix() {
            launch(
                hc_mix,
                (&mut *device, &mixer.down, &mixer.up, &self.mean, &normed),
            )
            .await
        } else {
            launch(
                super::qwen4_mix::mix,
                (&mut *device, &mixer.down, &mixer.up, &normed),
            )
            .await
        }
        .map_err(io::Error::other)?;
        let gates = match &mixer.inject {
            Some(inject) => {
                let gates = (launch(hc_gates, (&mut *device, inject, &normed)))
                    .await
                    .map_err(io::Error::other)?;
                Some(download::<Gates>(device, gates).await?)
            }
            None => None,
        };
        Ok((download::<Hidden>(device, mixed).await?, gates))
    }

    /// The normalized streams of mixer `name` for `input`, for checks.
    pub async fn normed(
        &self,
        device: &mut Device,
        name: &str,
        input: Vec<bf16>,
    ) -> io::Result<Vec<bf16>> {
        let mixer = (self.mixers.get(name))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no mixer {name}")))?;
        check("input", &input, Wide::SIZE)?;
        let input = put::<m![Streams, Hidden]>(device, input).await?;
        let normed = (launch(hc_norm, (&mut *device, &mixer.norm, &mixer.offset, &input)))
            .await
            .map_err(io::Error::other)?;
        download::<Wide>(device, normed).await
    }
}

/// `hc_norm_body` with no HBM round trips (innergate, 2026-12-13); the same passes and roundings
/// (adapted from fom's `rms_norm::normalize`, Apache-2.0): `unit = bf16(x / rms(x))` per stream,
/// `scaled = bf16(unit offset)`, `bf16(unit + scaled)`, all in DM. The constant epsilon replaces
/// fom's loaded one (3.3k cycles for 8 bytes), and the result is regrouped into 256-byte runs
/// before its one store (fom's ops stored three 16 KB rows in 32-byte pieces, 16k cycles).
pub fn hc_norm2_body(device: &mut Device, offset: &Row<Wide>, input: &Streamed) -> Row<Wide> {
    type Cl = m![1 # 2];
    type NSl = m![Hidden / 16 # 256];
    type T = m![Streams, Hidden % 16 / 8];
    type P = m![Hidden % 8];
    type Nw = m![Streams, Hidden % 16 / 8, Hidden % 8 / 4 % 2];
    type Hf = m![Hidden % 4];
    const EPS: f32 = 1e-6;
    let x: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = input.to_dm(&mut device.tdma);
    // SAFETY: 8192 values are the 4 streams of 2048 in order.
    let off4: HbmTensorView<'_, bf16, Chip, m![Streams, Hidden]> =
        unsafe { offset.view().reshape() };
    let off: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = off4.to_dm(&mut device.tdma);
    let variance: DmTensor<f32, Chip, Cl, m![256], m![Streams, 1 # 8]> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![Streams], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 0.0f32)
        .vector_inter_slice_reduce::<m![256], m![Streams]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every slice holds the same stream sums.
    let variance: DmTensor<f32, Chip, Cl, NSl, m![Streams, 1 # 8]> = unsafe { variance.reshape() };
    let inverse: VrfTensor<f32, Chip, Cl, NSl, m![Streams, 1 # 8]> = device
        .sub
        .begin(variance.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let unit: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .main
        .begin(x.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1.0f32)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let offv: VrfTensor<f32, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .sub
        .begin(off.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let scaled: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .main
        .begin(unit.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &offv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let sv: VrfTensor<f32, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .sub
        .begin(scaled.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let sum: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .main
        .begin(unit.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::AddF, &sv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Streams, Hidden / 128 # 64], m![Hidden % 128]> =
        DmTensor::new();
    sum.view().to_dm_view(&mut device.tdma, runs.view_mut());
    let out: Streamed = runs.to_hbm(&mut device.tdma);
    // SAFETY: 4 x 2048 regroups into 8192 in the same order.
    unsafe { out.reshape::<Chip, m![Wide]>() }
}

/// `hc_norm2_body` as a kernel, for `QWEN4_NORM_CHECK`.
#[device(chip = 1)]
pub fn hc_norm2(device: &mut Device, offset: &Row<Wide>, input: &Streamed) -> Row<Wide> {
    hc_norm2_body(device, offset, input)
}

/// The 4 inject gates `sigmoid(bf16(w n))` (`gates4_body`'s roundings) in every slice of cluster 0
/// (innergate, 2026-12-13): the inter-slice reduce leaves each sum in all 256 slices, so
/// `inject_dm_body` needs no 512-slice broadcast DMA of 16 bytes each (5.7k cycles).
pub fn gates4_all(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
) -> DmTensor<bf16, Chip, m![1 # 2], m![256], m![Streams, 1 # 8]> {
    type Cl = m![1 # 2];
    type Sl = m![Wide / 32];
    // SAFETY: [256, 8192] is [64, 4, 8192] in order; tile 0 holds the 4 real rows.
    let rows: HbmTensorView<'_, bf16, Chip, m![Gates / 4, Streams, Wide]> =
        unsafe { inject.view().reshape() };
    let w: DmTensor<bf16, Chip, Cl, Sl, m![Streams, Wide % 32]> = rows
        .tile::<m![Gates / 4], 1, m![1 # 64, Streams, Wide]>(0)
        .to_dm(&mut device.tdma);
    let x: DmTensor<bf16, Chip, Cl, Sl, m![Wide % 32]> = normed.to_dm(&mut device.tdma);
    let x: VrfTensor<f32, Chip, Cl, Sl, m![Wide % 32]> = device
        .sub
        .begin(x.view())
        .fetch::<m![Wide % 32 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Wide % 32 / 8], m![Wide % 8]>()
        .to_vrf();
    let logits: DmTensor<bf16, Chip, Cl, m![256], m![Streams, 1 # 8]> = device
        .main
        .begin(w.view())
        .fetch::<m![Streams, Wide % 32 / 8], m![Wide % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams, Wide % 32 / 8], m![Wide % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Streams, Wide % 32 / 4], m![Wide % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x)
        .vector_intra_slice_reduce::<Wide, m![Streams], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<m![256], m![Streams]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    device
        .main
        .begin(logits.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// `qwen4_tail::inject_body` with gates from `gates4_all` (innergate, 2026-12-13), the same
/// roundings: `h + bf16(y g 2)` per stream, in the norm's layout (a slice holds 16 positions of
/// all 4 streams), the sum regrouped into 256-byte runs before its store.
pub fn inject_dm_body(
    device: &mut Device,
    h: &mut Streamed,
    y: &Row<Hidden>,
    gates: DmTensor<bf16, Chip, m![1 # 2], m![256], m![Streams, 1 # 8]>,
) {
    // SAFETY: every slice holds the same 4 gates.
    inject_with_load(device, h, y, unsafe { gates.reshape() });
}

/// The streams in `inject_dm_body`'s layout, loaded ahead (`inject_loaded_body`).
pub type StreamsDm =
    DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 16 # 256], m![Streams, Hidden % 16]>;
pub fn inject_load(device: &mut Device, h: &Streamed) -> StreamsDm {
    h.to_dm(&mut device.tdma)
}

/// `inject_dm_body` with the streams from `inject_load` (the same values as `h`).
pub fn inject_loaded_body(
    device: &mut Device,
    h: &mut Streamed,
    hs: StreamsDm,
    y: &Row<Hidden>,
    gates: DmTensor<bf16, Chip, m![1 # 2], m![256], m![Streams, 1 # 8]>,
) {
    // SAFETY: every slice holds the same 4 gates.
    inject_core(device, h, hs, y, unsafe { gates.reshape() });
}

/// `inject_dm_body` with the gates in HBM (`gates4_body`'s), loaded into the 128 slices of one
/// cluster (`qwen4_tail::inject_body` broadcast them into 512 slices, 5.7k cycles).
pub fn inject_hbm_body(device: &mut Device, h: &mut Streamed, y: &Row<Hidden>, gates: &Row<Gates>) {
    // SAFETY: [256] is [64, 4] in order.
    let quads: HbmTensorView<'_, bf16, Chip, m![Gates / 4, Streams]> =
        unsafe { gates.view().reshape() };
    let mut four: HbmTensor<bf16, Chip, m![Streams]> = HbmTensor::new();
    quads
        .tile::<m![Gates / 4], 1, m![1 # 64, Streams]>(0)
        .to_hbm_view(&mut device.tdma, four.view_mut());
    let padded: HbmTensor<bf16, Chip, m![Streams, 1 # 8]> = four.to_hbm(&mut device.tdma);
    let g: DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 16 # 256], m![Streams, 1 # 8]> =
        padded.to_dm(&mut device.tdma);
    inject_with_load(device, h, y, g);
}

/// `h + bf16(y g 2)` per stream, the gates `g` in every slice of the norm's layout.
fn inject_with_load(
    device: &mut Device,
    h: &mut Streamed,
    y: &Row<Hidden>,
    gates: DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 16 # 256], m![Streams, 1 # 8]>,
) {
    let hs = inject_load(device, h);
    inject_core(device, h, hs, y, gates)
}

fn inject_core(
    device: &mut Device,
    h: &mut Streamed,
    hs: StreamsDm,
    y: &Row<Hidden>,
    gates: DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 16 # 256], m![Streams, 1 # 8]>,
) {
    type Cl = m![1 # 2];
    type NSl = m![Hidden / 16 # 256];
    type T = m![Streams, Hidden % 16 / 8];
    type P = m![Hidden % 8];
    type Nw = m![Streams, Hidden % 16 / 8, Hidden % 8 / 4 % 2];
    type Hf = m![Hidden % 4];
    let ys: DmTensor<bf16, Chip, Cl, NSl, m![Hidden % 16]> = y.to_dm(&mut device.tdma);
    // 2 g: exact in FP32, so `y (2 g)` is `inject_body`'s `(y g) 2`.
    let g2: VrfTensor<f32, Chip, Cl, NSl, m![Streams, 1 # 8]> = device
        .sub
        .begin(gates.view())
        .fetch::<m![Streams], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Streams], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 2.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let yv: VrfTensor<f32, Chip, Cl, NSl, m![Hidden % 16]> = device
        .sub
        .begin(ys.view())
        .fetch::<m![Hidden % 16 / 8], P>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], P>()
        .to_vrf();
    // y as a 4-stream row: h 0 + y (exact for finite h).
    let branch: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .main
        .begin(hs.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(FpBinaryOp::AddF, &yv)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &g2)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let bv: VrfTensor<f32, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .sub
        .begin(branch.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .to_vrf();
    let sum: DmTensor<bf16, Chip, Cl, NSl, m![Streams, Hidden % 16]> = device
        .main
        .begin(hs.view())
        .fetch::<T, P>()
        .fetch_cast::<f32>()
        .collect::<T, P>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Nw, Hf>()
        .vector_fp_binary(FpBinaryOp::AddF, &bv)
        .vector_widen_concat::<T, P>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<P>()
        .commit();
    let mut runs: DmTensor<bf16, Chip, Cl, m![Streams, Hidden / 128 # 64], m![Hidden % 128]> =
        DmTensor::new();
    sum.view().to_dm_view(&mut device.tdma, runs.view_mut());
    runs.view().to_hbm_view(&mut device.tdma, h.view_mut());
}

/// `gates4_all` then `inject_dm_body`, as a kernel for `QWEN4_INJECT_CHECK`.
#[device(chip = 1)]
pub fn gates_inject(
    device: &mut Device,
    inject: &Dense<Wide, Gates>,
    normed: &Row<Wide>,
    y: &Row<Hidden>,
    h: &mut Streamed,
) {
    let g = gates4_all(device, inject, normed);
    inject_dm_body(device, h, y, g);
}

// --- Device cost probes (innergate, 2026-12-13): N dependent tiny vector passes or small DMAs. ---
type ProbeRow = DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 16 # 256], m![Hidden % 16]>;
type ProbeRuns = DmTensor<bf16, Chip, m![1 # 2], m![Hidden / 128 # 256], m![Hidden % 128]>;
fn probe_pass(device: &mut Device, x: &ProbeRow) -> ProbeRow {
    device
        .main
        .begin(x.view())
        .fetch::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 16 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Hidden % 16 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}
fn probe_copy(device: &mut Device, x: &ProbeRow) -> ProbeRow {
    let mut runs: ProbeRuns = DmTensor::new();
    x.view().to_dm_view(&mut device.tdma, runs.view_mut());
    let mut back: ProbeRow = DmTensor::new();
    runs.view().to_dm_view(&mut device.tdma, back.view_mut());
    back
}

#[device(chip = 1)]
pub fn probe_vec10(device: &mut Device, x: &Row<Hidden>, out: &mut Row<Hidden>) {
    let r0: ProbeRow = x.to_dm(&mut device.tdma);
    let r1 = probe_pass(device, &r0);
    let r2 = probe_pass(device, &r1);
    let r3 = probe_pass(device, &r2);
    let r4 = probe_pass(device, &r3);
    let r5 = probe_pass(device, &r4);
    let r6 = probe_pass(device, &r5);
    let r7 = probe_pass(device, &r6);
    let r8 = probe_pass(device, &r7);
    let r9 = probe_pass(device, &r8);
    let r10 = probe_pass(device, &r9);
    r10.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn probe_vec40(device: &mut Device, x: &Row<Hidden>, out: &mut Row<Hidden>) {
    let r0: ProbeRow = x.to_dm(&mut device.tdma);
    let r1 = probe_pass(device, &r0);
    let r2 = probe_pass(device, &r1);
    let r3 = probe_pass(device, &r2);
    let r4 = probe_pass(device, &r3);
    let r5 = probe_pass(device, &r4);
    let r6 = probe_pass(device, &r5);
    let r7 = probe_pass(device, &r6);
    let r8 = probe_pass(device, &r7);
    let r9 = probe_pass(device, &r8);
    let r10 = probe_pass(device, &r9);
    let r11 = probe_pass(device, &r10);
    let r12 = probe_pass(device, &r11);
    let r13 = probe_pass(device, &r12);
    let r14 = probe_pass(device, &r13);
    let r15 = probe_pass(device, &r14);
    let r16 = probe_pass(device, &r15);
    let r17 = probe_pass(device, &r16);
    let r18 = probe_pass(device, &r17);
    let r19 = probe_pass(device, &r18);
    let r20 = probe_pass(device, &r19);
    let r21 = probe_pass(device, &r20);
    let r22 = probe_pass(device, &r21);
    let r23 = probe_pass(device, &r22);
    let r24 = probe_pass(device, &r23);
    let r25 = probe_pass(device, &r24);
    let r26 = probe_pass(device, &r25);
    let r27 = probe_pass(device, &r26);
    let r28 = probe_pass(device, &r27);
    let r29 = probe_pass(device, &r28);
    let r30 = probe_pass(device, &r29);
    let r31 = probe_pass(device, &r30);
    let r32 = probe_pass(device, &r31);
    let r33 = probe_pass(device, &r32);
    let r34 = probe_pass(device, &r33);
    let r35 = probe_pass(device, &r34);
    let r36 = probe_pass(device, &r35);
    let r37 = probe_pass(device, &r36);
    let r38 = probe_pass(device, &r37);
    let r39 = probe_pass(device, &r38);
    let r40 = probe_pass(device, &r39);
    r40.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn probe_dma10(device: &mut Device, x: &Row<Hidden>, out: &mut Row<Hidden>) {
    let r0: ProbeRow = x.to_dm(&mut device.tdma);
    let r1 = probe_copy(device, &r0);
    let r2 = probe_copy(device, &r1);
    let r3 = probe_copy(device, &r2);
    let r4 = probe_copy(device, &r3);
    let r5 = probe_copy(device, &r4);
    r5.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn probe_dma40(device: &mut Device, x: &Row<Hidden>, out: &mut Row<Hidden>) {
    let r0: ProbeRow = x.to_dm(&mut device.tdma);
    let r1 = probe_copy(device, &r0);
    let r2 = probe_copy(device, &r1);
    let r3 = probe_copy(device, &r2);
    let r4 = probe_copy(device, &r3);
    let r5 = probe_copy(device, &r4);
    let r6 = probe_copy(device, &r5);
    let r7 = probe_copy(device, &r6);
    let r8 = probe_copy(device, &r7);
    let r9 = probe_copy(device, &r8);
    let r10 = probe_copy(device, &r9);
    let r11 = probe_copy(device, &r10);
    let r12 = probe_copy(device, &r11);
    let r13 = probe_copy(device, &r12);
    let r14 = probe_copy(device, &r13);
    let r15 = probe_copy(device, &r14);
    let r16 = probe_copy(device, &r15);
    let r17 = probe_copy(device, &r16);
    let r18 = probe_copy(device, &r17);
    let r19 = probe_copy(device, &r18);
    let r20 = probe_copy(device, &r19);
    r20.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
