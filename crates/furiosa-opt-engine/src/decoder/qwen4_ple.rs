//! PLE's gated streams and dilated convolution over one prefill chunk.

use super::qwen4_hc::Streams;
use super::qwen4_prefill::{Chunk, Rows, StreamRows};
use super::qwen4_project::{Hidden, Square, Wide};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

axes![Tap = 4];

type Chip = m![1];
type One = m![1 # 8];
type LCl = m![Chunk / 64];
type LSl = m![Chunk % 64 # 256];
type FSl = m![Chunk % 64, Streams];
type SSl = m![Chunk % 64, 1 # Streams];
type MSSl = m![Chunk % 64, 1 #{!} Streams];
type Line<D = bf16> = DmTensor<D, Chip, LCl, LSl, m![Hidden]>;
type FullLine<D = bf16> = DmTensor<D, Chip, LCl, FSl, m![Hidden]>;
type Scalar<D = bf16> = DmTensor<D, Chip, LCl, LSl, One>;
type Window<D = bf16> = DmTensor<D, Chip, LCl, LSl, m![Tap, Hidden]>;
type FullWindow<D = bf16> = DmTensor<D, Chip, LCl, FSl, m![Tap, Hidden]>;

/// One norm weight per stream (8,192 values, as the checkpoint stores them).
pub type NormWeight = HbmTensor<f32, Chip, m![Streams, Hidden]>;
pub type ConvWeight = HbmTensor<f32, Chip, m![Streams, Tap, Hidden]>;

pub struct PleWeights {
    pub norm_key: NormWeight,
    pub norm_query: NormWeight,
    pub norm_conv: NormWeight,
    pub conv: ConvWeight,
}

impl PleWeights {
    pub async fn new(
        device: &mut Device,
        norm_key: &[f32],
        norm_query: &[f32],
        norm_conv: &[f32],
        conv: &[f32],
    ) -> io::Result<Self> {
        async fn put<A: M>(
            device: &mut Device,
            values: Vec<f32>,
        ) -> io::Result<HbmTensor<f32, Chip, A>> {
            if values.len() != A::SIZE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("expected {} PLE weights, got {}", A::SIZE, values.len()),
                ));
            }
            HostTensor::<f32, A>::from_vec(values)
                .to_hbm::<Chip, A>(&mut device.pdma)
                .await
                .map_err(io::Error::other)
        }
        let offset = |w: &[f32]| w.iter().map(|v| 1.0 + v).collect();
        let norm_key = put(device, offset(norm_key)).await?;
        let norm_query = put(device, offset(norm_query)).await?;
        let norm_conv = put(device, offset(norm_conv)).await?;
        let mut taps = Vec::with_capacity(Streams::SIZE * Tap::SIZE * Hidden::SIZE);
        for stream in 0..Streams::SIZE {
            for tap in 0..Tap::SIZE {
                for feature in 0..Hidden::SIZE {
                    taps.push(conv[(stream * Hidden::SIZE + feature) * Tap::SIZE + tap]);
                }
            }
        }
        let conv = put(device, taps).await?;
        Ok(Self {
            norm_key,
            norm_query,
            norm_conv,
            conv,
        })
    }
}

fn lines_of(device: &mut Device, rows: &Rows<Wide>) -> FullLine {
    // SAFETY: 128 rows of four streams are 512 lines in row-major order.
    let lines: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { rows.view().reshape() };
    lines.to_dm(&mut device.tdma)
}

fn stream_lines_of(device: &mut Device, rows: &StreamRows) -> FullLine {
    // SAFETY: the 512 lines are 128 rows of four streams.
    let lines: HbmTensorView<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { rows.view().reshape() };
    lines.to_dm(&mut device.tdma)
}

fn select_line<D: furiosa_opt_std::prelude::Scalar>(
    device: &mut Device,
    rows: &FullLine<D>,
    stream: usize,
) -> Line<D> {
    let mut out: Line<D> = DmTensor::new();
    rows.view()
        .slice_tile::<m![Streams], 1, SSl>(stream)
        .to_dm_view(&mut device.tdma, out.view_mut());
    out
}

fn select_window<D: furiosa_opt_std::prelude::Scalar>(
    device: &mut Device,
    rows: &FullWindow<D>,
    stream: usize,
) -> Window<D> {
    let mut out: Window<D> = DmTensor::new();
    rows.view()
        .slice_tile::<m![Streams], 1, SSl>(stream)
        .to_dm_view(&mut device.tdma, out.view_mut());
    out
}

fn half_vrf(
    device: &mut Device,
    line: &Line,
    half: usize,
) -> VrfTensor<f32, Chip, LCl, LSl, m![Hidden % 1024]> {
    device
        .sub
        .begin(
            line.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

fn half_vrf_f32(
    device: &mut Device,
    line: &DmTensor<f32, Chip, LCl, LSl, m![Hidden]>,
    half: usize,
) -> VrfTensor<f32, Chip, LCl, LSl, m![Hidden % 1024]> {
    device
        .sub
        .begin(
            line.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .to_vrf()
}

fn half_op(
    device: &mut Device,
    a: &Line,
    b: &VrfTensor<f32, Chip, LCl, LSl, m![Hidden % 1024]>,
    op: FpBinaryOp,
    out: &mut Line,
    half: usize,
) {
    device
        .main
        .begin(
            a.view()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
        )
        .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
        .vector_fp_binary(op, b)
        .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
        );
}

fn norm_lines(device: &mut Device, x: &Line, w: &Line<f32>) -> Line {
    const EPS: f32 = 1e-6;
    let variance: DmTensor<f32, Chip, LCl, LSl, One> = device
        .main
        .begin(x.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(2048.0f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .commit_trim::<One>()
        .commit();
    let inverse: VrfTensor<f32, Chip, LCl, LSl, One> = device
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
        let mut out: Line = DmTensor::new();
    for half in 0..2 {
        let w = half_vrf_f32(device, w, half);
        device
            .main
            .begin(
                x.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
        drop(w);
    }
    drop(inverse);
    out
}

fn stream_gates(device: &mut Device, key: &Line, query: &Line) -> Scalar {
    const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);
    let mut product: Line = DmTensor::new();
    for half in 0..2 {
        let kv = half_vrf(device, key, half);
        half_op(
            device,
            query,
            &kv,
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            &mut product,
            half,
        );
        drop(kv);
    }
        // The host rounds the dot product to BF16 before the division: g = bf16(bf16(dot) / sqrt(2048)).
    let dot: Scalar = device
        .main
        .begin(product.view())
        .fetch::<m![Hidden / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let g: Scalar = device
        .main
        .begin(dot.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(45.254_834f32)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let root: Scalar = device
        .main
        .begin(g.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_pad::<One>()
        .vector_clip(ClipBinaryOpF32::Max, 0.001f32)
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit();
    let negative = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
    let zero = TagGuard::matches([BitReq::Ignore, BitReq::One, BitReq::Ignore, BitReq::Ignore]);
    let sign: VrfTensor<f32, Chip, LCl, LSl, One> = device
        .sub
        .begin(g.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(negative, -1.0f32)
                .imm(zero, 0.0f32)
                .imm(TagGuard::all(), 1.0f32),
        )
        .vector_widen_pad::<One>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(root.view())
        .fetch::<m![1], One>()
        .fetch_cast::<f32>()
        .collect::<m![1], One>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sign)
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_pad::<One>()
        .vector_final()
        .cast::<bf16, m![1 # 16]>()
        .commit_trim::<One>()
        .commit()
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_rows(
    device: &mut Device,
    norm_key: &NormWeight,
    norm_query: &NormWeight,
    norm_conv: &NormWeight,
    keys: &Rows<Wide>,
    values: &Rows<Square>,
    h: &StreamRows,
    history: &mut HbmBuffer,
    gated: &mut Rows<Wide>,
) {
    let keys = lines_of(device, keys);
    let h = stream_lines_of(device, h);
    // SAFETY: Square and Hidden are both 2048 features in row-major order.
    let values: HbmTensorView<'_, bf16, Chip, m![Chunk, Hidden]> =
        unsafe { values.view().reshape() };
    let value: Line = values.to_dm(&mut device.tdma);
        // Each stream's norm weights, copied to every row like the conv taps.
    let norm_key: FullLine<f32> = norm_key.to_dm(&mut device.tdma);
    let norm_query: FullLine<f32> = norm_query.to_dm(&mut device.tdma);
    let norm_conv: FullLine<f32> = norm_conv.to_dm(&mut device.tdma);
    let mut gated_all: FullLine = DmTensor::new();
    let mut normed_all: FullLine = DmTensor::new();
    #[unroll]
    for stream in 0..Streams::SIZE {
        let key_lines = select_line(device, &keys, stream);
        let w = select_line(device, &norm_key, stream);
        let key = norm_lines(device, &key_lines, &w);
        let query_lines = select_line(device, &h, stream);
        let w = select_line(device, &norm_query, stream);
        let query = norm_lines(device, &query_lines, &w);
        let gates = stream_gates(device, &key, &query);
        let gate: VrfTensor<f32, Chip, LCl, LSl, One> = device
            .sub
            .begin(gates.view())
            .fetch::<m![1], One>()
            .fetch_cast::<f32>()
            .collect::<m![1], One>()
            .to_vrf();
        let product: Line = device
            .main
            .begin(value.view())
            .fetch::<m![Hidden / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gate)
            .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
                let w = select_line(device, &norm_conv, stream);
        let normed = norm_lines(device, &product, &w);
        product.view().to_dm_view(
            &mut device.tdma,
            gated_all
                .view_mut()
                .slice_tile::<m![Streams], 1, MSSl>(stream),
        );
        normed.view().to_dm_view(
            &mut device.tdma,
            normed_all
                .view_mut()
                .slice_tile::<m![Streams], 1, MSSl>(stream),
        );
    }
    // SAFETY: the product's lines are 128 rows of four streams.
    let out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { gated.view_mut().reshape() };
    gated_all.view().to_hbm_view(&mut device.tdma, out);
    let out = HbmTensorViewMut::<bf16, Chip, m![Chunk, Streams, Hidden]>::new(history, 0);
    normed_all.view().to_hbm_view(&mut device.tdma, out);
}

fn add_lines(device: &mut Device, x: &Line, y: &Line) -> Line {
    let mut out: Line = DmTensor::new();
    for half in 0..2 {
        let y = half_vrf(device, y, half);
        half_op(device, x, &y, FpBinaryOp::AddF, &mut out, half);
        drop(y);
    }
    out
}

fn select_tap<D: furiosa_opt_std::prelude::Scalar>(
    device: &mut Device,
    rows: &Window<D>,
    tap: usize,
) -> Line<D> {
    let mut out: Line<D> = DmTensor::new();
    rows.view()
        .tile::<m![Tap], 1, m![1 # Tap, Hidden]>(tap)
        .to_dm_view(&mut device.tdma, out.view_mut());
    out
}

fn conv_sum(device: &mut Device, window: &Window, weights: &Window<f32>) -> Line {
    let first = select_tap(device, window, 0);
    let mut sum: Line<f32> = DmTensor::new();
    for half in 0..2 {
        device
            .main
            .begin(
                first
                    .view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0f32)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                sum.view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
    }
    for tap in 0..Tap::SIZE {
        let x = select_tap(device, window, tap);
        let weights = select_tap(device, weights, tap);
        for half in 0..2 {
            let previous = half_vrf_f32(device, &sum, half);
            let w = half_vrf_f32(device, &weights, half);
            device
                .main
                .begin(
                    x.view()
                        .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
                )
                .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
                .vector_fp_binary(FpBinaryOp::AddF, &previous)
                .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit_view(
                    sum.view_mut()
                        .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
                );
            drop(previous);
            drop(w);
        }
    }
    let mut rounded: Line = DmTensor::new();
    for half in 0..2 {
        device
            .main
            .begin(
                sum.view()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 # Hidden]>(half),
            )
            .fetch::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 1024 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
            .vector_widen_concat::<m![Hidden % 1024 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(
                rounded
                    .view_mut()
                    .tile::<m![Hidden / 1024], 1, m![Hidden % 1024 #{!} Hidden]>(half),
            );
    }
    rounded
}

#[device(chip = 1)]
pub fn ple_conv_rows(
    device: &mut Device,
    conv: &ConvWeight,
    history: &HbmBuffer,
    gated: &Rows<Wide>,
    h: &mut StreamRows,
) {
    let mut window: FullWindow = DmTensor::new();
    for tap in 0..Tap::SIZE {
        let lag = 3 * tap;
        let rows = HbmTensorView::<bf16, Chip, m![Chunk, Streams, Hidden]>::new(
            history,
            lag * Wide::SIZE * 2,
        );
        rows.to_dm_view(
            &mut device.tdma,
            window
                .view_mut()
                .tile::<m![Tap], 1, m![Tap = 1 #{!} Tap, Hidden]>(tap),
        );
    }
    let taps: FullWindow<f32> = conv.to_dm(&mut device.tdma);
    let gated = lines_of(device, gated);
    let h_lines = stream_lines_of(device, h);
    let mut out_all: FullLine = DmTensor::new();
    #[unroll]
    for stream in 0..Streams::SIZE {
        let window = select_window(device, &window, stream);
        let taps = select_window(device, &taps, stream);
        let sum = conv_sum(device, &window, &taps);
        let activated: Line = device
            .main
            .begin(sum.view())
            .fetch::<m![Hidden / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden / 4], m![Hidden % 4]>()
            .vector_stash()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        let gated = select_line(device, &gated, stream);
        let q = add_lines(device, &gated, &activated);
        let h_line = select_line(device, &h_lines, stream);
        let out = add_lines(device, &h_line, &q);
        out.view().to_dm_view(
            &mut device.tdma,
            out_all
                .view_mut()
                .slice_tile::<m![Streams], 1, MSSl>(stream),
        );
    }
    // SAFETY: the output lines are 128 rows of four streams.
    let h_out: HbmTensorViewMut<'_, bf16, Chip, m![Chunk, Streams, Hidden]> =
        unsafe { h.view_mut().reshape() };
    out_all.view().to_hbm_view(&mut device.tdma, h_out);
}
