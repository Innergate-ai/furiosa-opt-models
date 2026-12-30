//! Qwen4 MoE's weight-heavy projections on one chip, one input row at a time (innergate, 2026-12-11).
//!
//! A stepping stone to the full decoder: a host program (Transformers on CPU) runs everything else
//! and calls these for the BF16 projections (attention, gated delta-net in/out, shared expert,
//! router, PLE key, LM head) and the block-FP8 routed experts, whose weights stay in HBM. Each
//! later device port of a host op is checked against that same host program.
//!
//! - BF16: the single-row `Affine` projection, FP32 sums rounded once to BF16.
//! - Block FP8: `BlockScaled` with 128 x 128 weight blocks; the BF16 input row quantizes to E4M3 in
//!   groups of 128 at run time, as the checkpoint's dynamic activation scheme prescribes.

use furiosa_opt_models::Op;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::ops::reduction::Argmax;
use furiosa_opt_models::tensor::form::BlockScaled;
use furiosa_opt_models::tensor::form::fp8::{Block, Scales};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::collections::HashMap;
use std::io;

// Distinct names for equal sizes, so that no mapping holds one axis twice.
axes![
    Hidden = 2048,
    Square = 2048,
    Wide = 8192,
    Half = 4096,
    Narrow = 512,
    IndexPadded = 1024,
    Experts = 256,
    Vocabulary = 248_320,
    Padded = 262_144
];

type Chip = m![1];
pub(crate) type Dense<I, O> = HbmTensor<bf16, Chip, m![O, I]>;
pub type Fp8<I, O> = BlockScaled<I, O, f8e4m3, f32, Scales<I, O>, Block>;
pub(crate) type Row<A> = HbmTensor<bf16, Chip, m![A]>;

/// `weight` times `input`, one row.
#[device(chip = 1)]
pub fn dense<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: &Row<I>,
) -> Row<O> {
    Affine::new(weight, ()).forward(device, input)
}

/// The QSA index projection, zero-padded from 640 to 1,024 outputs.
#[device(chip = 1)]
pub fn index(
    device: &mut Device,
    weight: &Dense<Hidden, IndexPadded>,
    input: &Row<Hidden>,
) -> Row<IndexPadded> {
    Affine::new(weight, ()).forward(device, input)
}

/// The block-FP8 `weight` times `input`, one row.
#[device(chip = 1)]
pub fn block_fp8<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &Fp8<I, O>,
    input: &Row<I>,
) -> Row<O> {
    weight.forward(device, input)
}

/// One feature chunk of a [`Narrow`] row on each of the first 32 slices, both clusters alike.
type Activations<D> = DmTensor<D, Chip, m![1 # 2], m![Narrow / 16 # 256], m![Narrow % 16]>;

/// `bf16(bf16(silu(g)) * u)` of one [`Narrow`] row, in HBM.
fn swiglu(device: &mut Device, g: Row<Narrow>, u: Row<Narrow>) -> Row<Narrow> {
    let g: Activations<bf16> = g.to_dm(&mut device.tdma);
    let u: Activations<bf16> = u.to_dm(&mut device.tdma);
    let activated: Activations<bf16> = device
        .main
        .begin(g.view())
        .fetch::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow % 16 / 8, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    let up: VrfTensor<f32, Chip, m![1 # 2], m![Narrow / 16 # 256], m![Narrow % 16]> = device
        .sub
        .begin(u.view())
        .fetch::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .to_vrf();
    let product: Activations<bf16> = device
        .main
        .begin(activated.view())
        .fetch::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow % 16 / 8, Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up)
        .vector_widen_concat::<m![Narrow % 16 / 8], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    let mut hidden: Row<Narrow> = HbmTensor::new();
    product
        .view()
        .to_hbm_view(&mut device.tdma, hidden.view_mut());
    hidden
}

/// fom's greedy pick over the vocabulary, padded to `Padded` (262144: its windows fit the
/// register file, 248320's do not): the first maximum's token ID.
pub type Greedy = Argmax<Padded>;
/// A token ID, in the first of four `i32` lanes.
pub type Token = HbmTensor<i32, Chip, m![1 # 4]>;

/// The first maximum of `logits` into `out` (innergate, 2026-12-12): the host reads 16 bytes
/// instead of the 497 KB logits row. `logits` is the head's row then a tail of the lowest finite
/// BF16, which never wins.
#[device(chip = 1)]
pub fn greedy(device: &mut Device, argmax: &Greedy, logits: &Row<Padded>, out: &mut Token) {
    let token = argmax.forward(device, logits);
    token.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The shared expert of one row, its projections in BF16, into `output`.
#[device(chip = 1)]
pub fn shared_expert(
    device: &mut Device,
    gate: &Dense<Hidden, Narrow>,
    up: &Dense<Hidden, Narrow>,
    down: &Dense<Narrow, Hidden>,
    input: &Row<Hidden>,
    output: &mut Row<Hidden>,
) {
    shared_expert_body(device, gate, up, down, input, output)
}

pub fn shared_expert_body(
    device: &mut Device,
    gate: &Dense<Hidden, Narrow>,
    up: &Dense<Hidden, Narrow>,
    down: &Dense<Narrow, Hidden>,
    input: &Row<Hidden>,
    output: &mut Row<Hidden>,
) {
    let g: Row<Narrow> = Affine::new(gate, ()).forward(device, input);
    let u: Row<Narrow> = Affine::new(up, ()).forward(device, input);
    let hidden = swiglu(device, g, u);
    let projected: Row<Hidden> = Affine::new(down, ()).forward(device, &hidden);
    projected
        .view()
        .to_hbm_view(&mut device.tdma, output.view_mut());
}

/// One routed expert of one row: `down(bf16(bf16(silu(gate x)) * up x))` into `output`, each
/// projection in block FP8 with BF16 rows, as Transformers' FP8 model rounds them.
#[device(chip = 1)]
pub fn routed_expert(
    device: &mut Device,
    gate: &Fp8<Hidden, Narrow>,
    up: &Fp8<Hidden, Narrow>,
    down: &Fp8<Narrow, Hidden>,
    input: &Row<Hidden>,
    output: &mut Row<Hidden>,
) {
    let g: Row<Narrow> = gate.forward(device, input);
    let u: Row<Narrow> = up.forward(device, input);
    let hidden = swiglu(device, g, u);
    let projected: Row<Hidden> = down.forward(device, &hidden);
    projected
        .view()
        .to_hbm_view(&mut device.tdma, output.view_mut());
}

/// One loaded projection, by shape.
enum Leaf {
    WideHidden(Dense<Hidden, Wide>),
    NarrowHidden(Dense<Hidden, Narrow>),
    HiddenHalf(Dense<Half, Hidden>),
    HalfHidden(Dense<Hidden, Half>),
    HiddenNarrow(Dense<Narrow, Hidden>),
    ExpertsHidden(Dense<Hidden, Experts>),
    VocabularyHidden(Dense<Hidden, Vocabulary>),
    HiddenHidden(Dense<Hidden, Square>),
    Fp8NarrowHidden(Box<Fp8<Hidden, Narrow>>),
    Fp8HiddenNarrow(Box<Fp8<Narrow, Hidden>>),
}

/// The projections of a Qwen4 MoE checkpoint in HBM, by checkpoint name without `.weight`.
/// The bank kernels' four experts with one gather, spread and regroup DMA each, unless
/// QWEN4_UNBATCHED.
pub(crate) fn batched() -> bool {
    std::env::var_os("QWEN4_UNBATCHED").is_none()
}

pub struct Projections {
    leaves: HashMap<String, Leaf>,
    /// Each expert's output row of one MoE call, the shared expert's last.
    rows: std::sync::Mutex<Vec<HbmBuffer>>,
    /// Each layer's routed experts in one buffer, expert `e` at `e * EXPERT_STRIDE` (innergate,
    /// 2026-12-12): the chip picks experts by index.
    banks: Vec<HbmBuffer>,
    /// Each layer's expert weight scale tables for `qwen4_batch` (gate/up, down).
    scale_tables: Vec<(HbmBuffer, HbmBuffer)>,
    /// Each layer's `qwen4_experts_wide` scale tables (gate/up, down).
    wide_tables: Vec<(HbmBuffer, HbmBuffer)>,
}

/// One block-FP8 projection's bytes in a bank: 1 MiB of codes, then 8 KiB of scales.
pub const PART_STRIDE: usize = (1 << 20) + (8 << 10);
/// One routed expert's bytes in a bank: its gate, up and down projections in that order.
pub const EXPERT_STRIDE: usize = 3 * PART_STRIDE;
/// A part's scales after its codes.
pub const SCALES_AT: usize = 1 << 20;

/// The most experts one MoE call runs: 8 routed and the shared one.
pub const EXPERT_ROWS: usize = 9;

/// The routed experts' codes are stored in pairs of rows now (`qwen4_pair`): a kernel that reads
/// an expert through its own leaf or through `load_pick` reads nonsense, so those paths refuse
/// before launching.
fn paired_rows() -> io::Result<()> {
    Err(io::Error::other(
        "routed experts are stored in pairs of rows: read them from the bank",
    ))
}

const PREFIX: &str = "model.language_model";
const LAYERS: usize = 40;
const EXPERT_COUNT: usize = 256;

impl Projections {
    /// Every projection this module serves, read from `checkpoint` into the HBM of `device`;
    /// `progress` hears each layer as it finishes.
    pub fn load(
        device: &mut Device,
        checkpoint: &Checkpoint,
        mut progress: impl FnMut(usize),
    ) -> Result<Self, LoadError> {
        let mut context = Context::new(device);
        // ~60k leaves: few large backings keep later allocations (each launch's output) fast.
        context.arena(1 << 30);
        let mut leaves = HashMap::new();
        let mut experts = Vec::new();
        let mut banks = Vec::with_capacity(LAYERS);
        let skip_fp8_dense = |name: &str| -> bool {
            std::env::var_os("QWEN4_FP8_DENSE").is_some()
                && (name.ends_with(".self_attn.q_proj")
                    || name.ends_with(".linear_attn.in_proj_qkv"))
        };
        let mut put = |cx: &mut Context<'_>, name: String, kind: &str| -> Result<(), LoadError> {
            let leaf = load_dense(cx, checkpoint, &name, kind)?;
            leaves.insert(name, leaf);
            Ok(())
        };
        for layer in 0..LAYERS {
            let at = format!("{PREFIX}.layers.{layer}");
            if layer % 4 == 3 {
                let q_proj = format!("{at}.self_attn.q_proj");
                if !skip_fp8_dense(&q_proj) {
                    put(&mut context, q_proj, "wide")?;
                }
                put(&mut context, format!("{at}.self_attn.k_proj"), "narrow")?;
                put(&mut context, format!("{at}.self_attn.v_proj"), "narrow")?;
                put(
                    &mut context,
                    format!("{at}.self_attn.o_proj"),
                    "hidden_half",
                )?;
            } else {
                let in_proj_qkv = format!("{at}.linear_attn.in_proj_qkv");
                if !skip_fp8_dense(&in_proj_qkv) {
                    put(
                        &mut context,
                        in_proj_qkv,
                        "wide",
                    )?;
                }
                put(&mut context, format!("{at}.linear_attn.in_proj_z"), "half")?;
                put(
                    &mut context,
                    format!("{at}.linear_attn.out_proj"),
                    "hidden_half",
                )?;
            }
            if layer == 1 {
                put(&mut context, format!("{at}.ple.key_proj"), "wide")?;
                put(&mut context, format!("{at}.ple.value_proj"), "hidden")?;
            }
            put(&mut context, format!("{at}.mlp.gate"), "experts")?;
            for part in ["gate_proj", "up_proj"] {
                put(
                    &mut context,
                    format!("{at}.mlp.shared_expert.{part}"),
                    "narrow",
                )?;
            }
            put(
                &mut context,
                format!("{at}.mlp.shared_expert.down_proj"),
                "hidden_narrow",
            )?;
        }
        if std::env::var_os("QWEN4_FOM_HEAD").is_some()
            || std::env::var_os("QWEN4_HEAD_CHECK").is_some()
        {
            put(&mut context, "lm_head".into(), "vocabulary")?;
        }
        for layer in 0..LAYERS {
            let at = format!("{PREFIX}.layers.{layer}");
            // A layer's experts fill one backing of exactly their size, in order: the bank.
            context.arena(EXPERT_COUNT * EXPERT_STRIDE);
            for expert in 0..EXPERT_COUNT {
                for part in ["gate_proj", "up_proj", "down_proj"] {
                    let name = format!("{at}.mlp.experts.{expert}.{part}");
                    let leaf = context.field(&name, &name, |cx| -> Result<Leaf, LoadError> {
                        Ok(match part {
                            "down_proj" => {
                                Leaf::Fp8HiddenNarrow(Box::new(Load::load(cx, checkpoint)?))
                            }
                            _ => Leaf::Fp8NarrowHidden(Box::new(Load::load(cx, checkpoint)?)),
                        })
                    })?;
                    experts.push((name, leaf));
                }
                let place = context.arena_place().map(|(_, used)| used);
                if place != Some((expert + 1) * EXPERT_STRIDE) {
                    return Err(LoadError::InvalidData {
                        name: format!("{at}.mlp.experts.{expert}"),
                        reason: format!(
                            "bank offset {place:?}, expected {}",
                            (expert + 1) * EXPERT_STRIDE
                        ),
                    });
                }
            }
            let (bank, _) = context.arena_place().expect("the experts were placed");
            banks.push(bank);
            progress(layer);
        }
        leaves.extend(experts);
        let mut rows = Vec::with_capacity(EXPERT_ROWS);
        for _ in 0..EXPERT_ROWS {
            let row = HbmBuffer::alloc(context.device(), Hidden::SIZE * 2).map_err(|source| {
                LoadError::Device {
                    path: "expert rows".into(),
                    source,
                }
            })?;
            rows.push(row);
        }
        Ok(Self {
            leaves,
            rows: std::sync::Mutex::new(rows),
            banks,
            scale_tables: Vec::new(),
            wide_tables: Vec::new(),
        })
    }

    /// Adds projection `name`, [256 outputs, 2048 inputs] BF16 built on the host.
    pub async fn insert_router_shaped(
        &mut self,
        device: &mut Device,
        name: String,
        values: Vec<bf16>,
    ) -> io::Result<()> {
        if values.len() != Experts::SIZE * Hidden::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "[256, 2048] values",
            ));
        }
        let weight: Dense<Hidden, Experts> =
            (HostTensor::<bf16, m![Experts, Hidden]>::from_vec(values)
                .to_hbm::<Chip, m![Experts, Hidden]>(&mut device.pdma))
            .await
            .map_err(io::Error::other)?;
        self.leaves.insert(name, Leaf::ExpertsHidden(weight));
        Ok(())
    }

    /// Appends the next layer's scale tables, built on the host: `qwen4_batch`'s (gate/up, down), then
    /// `qwen4_experts_wide`'s.
    pub async fn push_scale_tables(
        &mut self,
        device: &mut Device,
        (gate_up, down): (Vec<f32>, Vec<f32>),
        wide: (Vec<f32>, Vec<f32>),
    ) -> io::Result<()> {
        // One pair of tables a layer, in order: this call's layer.
        let layer = self.scale_tables.len();
        let mut put = async |values: Vec<f32>| -> io::Result<HbmBuffer> {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = HbmBuffer::alloc(device, bytes.len()).map_err(io::Error::other)?;
            let mut alias = buffer.alias(..).map_err(io::Error::other)?;
            let pairs = vec![(
                bytes.as_slice(),
                alias.slice_mut(0, ..).map_err(io::Error::other)?,
            )];
            device.pdma.to_hbm(pairs).await.map_err(io::Error::other)?;
            Ok(buffer)
        };
        let gu = put(gate_up).await?;
        let dn = put(down).await?;
        self.scale_tables.push((gu, dn));
        let wide = (put(wide.0).await?, put(wide.1).await?);
        self.wide_tables.push(wide);
        // The layer's weights are on the chip now (its scales are uploaded above): permute the
        // bank's expert codes to the pair order, once for this layer.
        super::qwen4_pair::pair_bank(device, &self.banks[layer]).await?;
        Ok(())
    }

    /// Each layer's routed experts in one buffer.
    pub fn banks(&self) -> &[HbmBuffer] {
        &self.banks
    }

    /// Layer `layer`'s `qwen4_batch` scale tables (gate/up, down).
    pub fn scale_tables(&self, layer: usize) -> Option<(&HbmBuffer, &HbmBuffer)> {
        self.scale_tables.get(layer).map(|(g, d)| (g, d))
    }

    /// Layer `layer`'s `qwen4_experts_wide` scale tables (gate/up, down).
    pub fn wide_tables(&self, layer: usize) -> Option<(&HbmBuffer, &HbmBuffer)> {
        self.wide_tables.get(layer).map(|(g, d)| (g, d))
    }

    /// Layer `layer`'s bank of routed experts.
    pub fn bank(&self, layer: usize) -> &HbmBuffer {
        &self.banks[layer]
    }

    /// The names this serves, each a checkpoint name without `.weight`.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.leaves.keys().map(String::as_str)
    }

    /// The input and output widths of `name`.
    pub fn shape(&self, name: &str) -> Option<(usize, usize)> {
        Some(match self.leaves.get(name)? {
            Leaf::WideHidden(_) => (Hidden::SIZE, Wide::SIZE),
            Leaf::NarrowHidden(_) | Leaf::Fp8NarrowHidden(_) => (Hidden::SIZE, Narrow::SIZE),
            Leaf::HiddenHalf(_) => (Half::SIZE, Hidden::SIZE),
            Leaf::HalfHidden(_) => (Hidden::SIZE, Half::SIZE),
            Leaf::HiddenNarrow(_) | Leaf::Fp8HiddenNarrow(_) => (Narrow::SIZE, Hidden::SIZE),
            Leaf::ExpertsHidden(_) => (Hidden::SIZE, Experts::SIZE),
            Leaf::VocabularyHidden(_) => (Hidden::SIZE, Vocabulary::SIZE),
            Leaf::HiddenHidden(_) => (Hidden::SIZE, Square::SIZE),
        })
    }

    /// Projection `name` of the BF16 row `input`, run on `device`.
    pub async fn project(
        &self,
        device: &mut Device,
        name: &str,
        input: Vec<bf16>,
    ) -> io::Result<Vec<bf16>> {
        let leaf = (self.leaves.get(name)).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("no projection {name}"))
        })?;
        let (inputs, _) = self.shape(name).expect("a held leaf has a shape");
        if input.len() != inputs {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name} takes {inputs} inputs, not {}", input.len()),
            ));
        }
        match leaf {
            Leaf::WideHidden(w) => run_dense::<Hidden, Wide>(device, w, input).await,
            Leaf::NarrowHidden(w) => run_dense::<Hidden, Narrow>(device, w, input).await,
            Leaf::HiddenHalf(w) => run_dense::<Half, Hidden>(device, w, input).await,
            Leaf::HalfHidden(w) => run_dense::<Hidden, Half>(device, w, input).await,
            Leaf::HiddenNarrow(w) => run_dense::<Narrow, Hidden>(device, w, input).await,
            Leaf::ExpertsHidden(w) => run_dense::<Hidden, Experts>(device, w, input).await,
            Leaf::VocabularyHidden(w) => run_dense::<Hidden, Vocabulary>(device, w, input).await,
            Leaf::HiddenHidden(w) => run_dense::<Hidden, Square>(device, w, input).await,
            Leaf::Fp8NarrowHidden(w) if !name.contains(".mlp.experts.") => {
                run_fp8::<Hidden, Narrow>(device, w, input).await
            }
            Leaf::Fp8NarrowHidden(_) => {
                Err(io::Error::other(
                    "routed experts are stored in pairs of rows: read them from the bank",
                ))
            }
            Leaf::Fp8HiddenNarrow(w) if !name.contains(".mlp.experts.") => {
                run_fp8::<Narrow, Hidden>(device, w, input).await
            }
            Leaf::Fp8HiddenNarrow(_) => {
                Err(io::Error::other(
                    "routed experts are stored in pairs of rows: read them from the bank",
                ))
            }
        }
    }
}

impl Projections {
    /// Submits projection `name` of the device row `input` into `output`, a buffer of exactly its
    /// output's bytes.
    /// Submits projection `name` (a [Half] input) of `input` into `output`.
    pub fn submit_half(
        &self,
        device: &mut Device,
        name: &str,
        input: &Row<Half>,
        output: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        match self.leaves.get(name) {
            Some(Leaf::HiddenHalf(w)) => {
                let mut o: Row<Hidden> = tensor(output)?;
                work.push(pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                ));
                Ok(())
            }
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Half] projection {name}"),
            )),
        }
    }

    /// Submits layer `layer`'s routed experts `routed` and its shared expert of `input`: expert `i`
    /// into row `i` of `rows` ([16, Hidden] BF16), the shared expert into the row after them.
    pub fn experts_submit(
        &self,
        device: &mut Device,
        layer: usize,
        routed: &[usize],
        input: &Row<Hidden>,
        rows: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::pending;
        // `routed_expert` reads the experts through their own leaves, which the pair order broke.
        paired_rows()?;
        if routed.len() + 1 > 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many experts",
            ));
        }
        let at = format!("{PREFIX}.layers.{layer}.mlp");
        let missing =
            |name: &str| io::Error::new(io::ErrorKind::NotFound, format!("no projection {name}"));
        let row = |i: usize| -> io::Result<Row<Hidden>> {
            let bytes = Hidden::SIZE * 2;
            HbmTensor::try_from(
                rows.alias(i * bytes..(i + 1) * bytes)
                    .map_err(io::Error::other)?,
            )
            .map_err(io::Error::other)
        };
        for (i, &e) in routed.iter().enumerate() {
            let name = format!("{at}.experts.{e}");
            let (g, u, d) = (
                format!("{name}.gate_proj"),
                format!("{name}.up_proj"),
                format!("{name}.down_proj"),
            );
            let (
                Some(Leaf::Fp8NarrowHidden(gate)),
                Some(Leaf::Fp8NarrowHidden(up)),
                Some(Leaf::Fp8HiddenNarrow(down)),
            ) = (
                self.leaves.get(&g),
                self.leaves.get(&u),
                self.leaves.get(&d),
            )
            else {
                return Err(missing(&name));
            };
            let mut output = row(i)?;
            work.push(pending(
                launch(
                    routed_expert,
                    (&mut *device, &**gate, &**up, &**down, input, &mut output),
                )
                .submit(),
            ));
        }
        let name = format!("{at}.shared_expert");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let (
            Some(Leaf::NarrowHidden(gate)),
            Some(Leaf::NarrowHidden(up)),
            Some(Leaf::HiddenNarrow(down)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(missing(&name));
        };
        let mut output = row(routed.len())?;
        work.push(pending(
            launch(
                shared_expert,
                (&mut *device, gate, up, down, input, &mut output),
            )
            .submit(),
        ));
        Ok(())
    }

    /// Submits layer `layer`'s routed experts as the chip picked them (`picked`, `weights`), then
    /// the shared expert's row `shared` by `gate`, into `output`; `partial` is FP32 scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_bank_submit(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
        (picked, weights): (&HbmBuffer, &HbmBuffer),
        (shared, gate): (&HbmBuffer, &HbmBuffer),
        partial: &HbmBuffer,
        output: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        if std::env::var_os("QWEN4_FOM_BANK").is_some() {
            return paired_rows();
        }
        let name = format!("{PREFIX}.layers.{layer}.mlp.experts.0");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let (
            Some(Leaf::Fp8NarrowHidden(gp)),
            Some(Leaf::Fp8NarrowHidden(up)),
            Some(Leaf::Fp8HiddenNarrow(dp)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no projection {name}"),
            ));
        };
        let bank = &self.banks[layer];
        let picked: Picked = tensor(picked)?;
        let weights: PickWeights = tensor(weights)?;
        let mut first: Partial = tensor(partial)?;
        let new_bank = std::env::var_os("QWEN4_FOM_BANK").is_none();
        work.push(pending(if new_bank && batched() {
            launch(
                super::qwen4_bank::bank_first_batched,
                (&mut *device, bank, &picked, &weights, input, &mut first),
            )
            .submit()
        } else if new_bank {
            launch(
                super::qwen4_bank::bank_first,
                (&mut *device, bank, &picked, &weights, input, &mut first),
            )
            .submit()
        } else {
            launch(
                moe_bank_first,
                (
                    &mut *device,
                    &**gp,
                    &**up,
                    &**dp,
                    bank,
                    &picked,
                    &weights,
                    input,
                    &mut first,
                ),
            )
            .submit()
        }));
        let first: Partial = tensor(partial)?;
        let shared: Row<Hidden> = tensor(shared)?;
        let gate: super::qwen4_route::SharedGate = tensor(gate)?;
        let mut out: Row<Hidden> = tensor(output)?;
        work.push(pending(if new_bank && batched() {
            launch(
                super::qwen4_bank::bank_rest_batched,
                (
                    &mut *device,
                    bank,
                    &picked,
                    &weights,
                    input,
                    &first,
                    &shared,
                    &gate,
                    &mut out,
                ),
            )
            .submit()
        } else if new_bank {
            launch(
                super::qwen4_bank::bank_rest,
                (
                    &mut *device,
                    bank,
                    &picked,
                    &weights,
                    input,
                    &first,
                    &shared,
                    &gate,
                    &mut out,
                ),
            )
            .submit()
        } else {
            launch(
                moe_bank_rest,
                (
                    &mut *device,
                    &**gp,
                    &**up,
                    &**dp,
                    bank,
                    &picked,
                    &weights,
                    input,
                    &first,
                    &shared,
                    &gate,
                    &mut out,
                ),
            )
            .submit()
        }));
        Ok(())
    }

    /// Launches `qwen4_bank::loads_probe` on layer `layer`'s bank (innergate timing probe).
    pub async fn load_probe(
        &self,
        device: &mut Device,
        layer: usize,
        picked: &HbmBuffer,
    ) -> io::Result<()> {
        use super::qwen4_arena::tensor;
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let picked: Picked = tensor(picked)?;
        let mut out: HbmTensor<f32, Chip, m![Hidden / 4, BankNBlk]> =
            HbmTensor::alloc(device).map_err(other)?;
        launch(
            super::qwen4_bank::loads_probe,
            (&mut *device, &self.banks[layer], &picked, &mut out),
        )
        .await
        .map_err(other)?;
        Ok(())
    }

    /// Layer `layer`'s routed sum by `qwen4_bank` and by fom's kernels on the same inputs (innergate
    /// check): per kernel, (values that differ of 2048, first difference as (index, ours, fom)).
    #[allow(clippy::type_complexity)]
    pub async fn bank_compare(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
        (picked, weights): (&HbmBuffer, &HbmBuffer),
        (shared, gate): (&HbmBuffer, &HbmBuffer),
    ) -> io::Result<[(usize, Option<(usize, f32, f32)>); 2]> {
        use super::qwen4_arena::tensor;
        // The fom path reads the experts through `load_pick`, which the pair order broke.
        paired_rows()?;
        let name = format!("{PREFIX}.layers.{layer}.mlp.experts.0");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let (
            Some(Leaf::Fp8NarrowHidden(gp)),
            Some(Leaf::Fp8NarrowHidden(up)),
            Some(Leaf::Fp8HiddenNarrow(dp)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no projection {name}"),
            ));
        };
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let bank = &self.banks[layer];
        let picked: Picked = tensor(picked)?;
        let weights: PickWeights = tensor(weights)?;
        let shared: Row<Hidden> = tensor(shared)?;
        let gate: super::qwen4_route::SharedGate = tensor(gate)?;
        let mut rows: Vec<Vec<bf16>> = Vec::new();
        for new in [true, false] {
            let mut first: Partial = HbmTensor::alloc(device).map_err(other)?;
            let mut out: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            if new && batched() {
                launch(
                    super::qwen4_bank::bank_first_batched,
                    (&mut *device, bank, &picked, &weights, input, &mut first),
                )
                .await
                .map_err(other)?;
                launch(
                    super::qwen4_bank::bank_rest_batched,
                    (
                        &mut *device,
                        bank,
                        &picked,
                        &weights,
                        input,
                        &first,
                        &shared,
                        &gate,
                        &mut out,
                    ),
                )
                .await
                .map_err(other)?;
            } else if new {
                launch(
                    super::qwen4_bank::bank_first,
                    (&mut *device, bank, &picked, &weights, input, &mut first),
                )
                .await
                .map_err(other)?;
                launch(
                    super::qwen4_bank::bank_rest,
                    (
                        &mut *device,
                        bank,
                        &picked,
                        &weights,
                        input,
                        &first,
                        &shared,
                        &gate,
                        &mut out,
                    ),
                )
                .await
                .map_err(other)?;
            } else {
                launch(
                    moe_bank_first,
                    (
                        &mut *device,
                        &**gp,
                        &**up,
                        &**dp,
                        bank,
                        &picked,
                        &weights,
                        input,
                        &mut first,
                    ),
                )
                .await
                .map_err(other)?;
                launch(
                    moe_bank_rest,
                    (
                        &mut *device,
                        &**gp,
                        &**up,
                        &**dp,
                        bank,
                        &picked,
                        &weights,
                        input,
                        &first,
                        &shared,
                        &gate,
                        &mut out,
                    ),
                )
                .await
                .map_err(other)?;
            }
            rows.push(
                first
                    .to_host::<m![Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
            rows.push(
                out.to_host::<m![Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
        }
        let diff = |a: &[bf16], b: &[bf16]| {
            let (mut count, mut first) = (0, None);
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if x != y {
                    count += 1;
                    first.get_or_insert((i, x.to_f32(), y.to_f32()));
                }
            }
            (count, first)
        };
        Ok([diff(&rows[0], &rows[2]), diff(&rows[1], &rows[3])])
    }

    /// Layer `layer`'s pick-0 gate and up rows of `input` by `qwen4_bank` and by fom (innergate
    /// check): (values that differ, of 1024; first difference as (index, ours, fom)).
    /// Eight rows (the row `input` times 1, -0.5, 2, ...) through `qwen4_rows8::gate_up8` against
    /// `qwen4_bank::gate_up_probe` one row at a time: the count of differing values and the first.
    pub async fn rows8_check(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
        picked: &HbmBuffer,
        weights: &HbmBuffer,
    ) -> io::Result<[(usize, Option<(usize, f32, f32)>); 2]> {
        use super::qwen4_arena::tensor;
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let bank = &self.banks[layer];
        let picked: Picked = tensor(picked)?;
        let weights: super::qwen4_route::PickWeights = tensor(weights)?;
        let x: Vec<bf16> = input
            .to_host::<m![Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        const FACTORS: [f32; 8] = [1.0, -0.5, 2.0, 0.25, -3.0, 1.5, 0.125, -1.0];
        let rows: Vec<Vec<bf16>> = FACTORS
            .iter()
            .enumerate()
            .map(|(r, f)| {
                x.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        // Row 7 also moves a few inputs, so no row is a scaled copy of another.
                        let shift = if r == 7 && i % 97 == 0 { 0.75 } else { 0.0 };
                        bf16::from_f32(v.to_f32() * f + shift)
                    })
                    .collect()
            })
            .collect();
        let mut expected: Vec<f32> = Vec::new();
        let mut terms1: Vec<bf16> = Vec::new();
        for row in &rows {
            let mut one: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            (HostTensor::<bf16, m![Hidden]>::from_vec(row.clone())
                .to_hbm::<Chip, m![Hidden]>(&mut device.pdma))
            .output(&mut one)
            .await
            .map_err(other)?;
            let mut out: HbmTensor<f32, Chip, m![BankProj, Narrow]> =
                HbmTensor::alloc(device).map_err(other)?;
            launch(
                super::qwen4_bank::gate_up_probe,
                (&mut *device, bank, &picked, &one, &mut out),
            )
            .await
            .map_err(other)?;
            expected.extend(
                out.to_host::<m![BankProj, Narrow]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
            let mut term: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            launch(
                super::qwen4_bank::expert1,
                (&mut *device, bank, &picked, &weights, &one, &mut term),
            )
            .await
            .map_err(other)?;
            terms1.extend(
                term.to_host::<m![Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
        }
        let mut x8: HbmTensor<bf16, Chip, m![Rows8, Hidden]> =
            HbmTensor::alloc(device).map_err(other)?;
        (HostTensor::<bf16, m![Rows8, Hidden]>::from_vec(rows.concat())
            .to_hbm::<Chip, m![Rows8, Hidden]>(&mut device.pdma))
        .output(&mut x8)
        .await
        .map_err(other)?;
        let mut out8: HbmTensor<f32, Chip, m![BankProj, Narrow / 2, Rows8, Narrow % 2]> =
            HbmTensor::alloc(device).map_err(other)?;
        launch(
            super::qwen4_rows8::gate_up8,
            (&mut *device, bank, &picked, &x8, &mut out8),
        )
        .await
        .map_err(other)?;
        let got = out8
            .to_host::<m![BankProj, Narrow / 2, Rows8, Narrow % 2]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let mut count = 0;
        let mut first = None;
        for r in 0..8 {
            for j in 0..2 * 512 {
                let want = expected[r * 1024 + j];
                let (p, n) = (j / 512, j % 512);
                let have = got[((p * 256 + n / 2) * 8 + r) * 2 + n % 2];
                if want.to_bits() != have.to_bits() {
                    count += 1;
                    first.get_or_insert((r * 1024 + j, want, have));
                }
            }
        }
        let w0: f32 = weights
            .to_host::<m![Picks, 1 # 8]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec()[0];
        let mut w8: HbmTensor<f32, Chip, m![Rows8, 1 # 8]> =
            HbmTensor::alloc(device).map_err(other)?;
        (HostTensor::<f32, m![Rows8, 1 # 8]>::from_vec(
            (0..64)
                .map(|i| if i % 8 == 0 { w0 } else { 0.0 })
                .collect::<Vec<f32>>(),
        )
        .to_hbm::<Chip, m![Rows8, 1 # 8]>(&mut device.pdma))
        .output(&mut w8)
        .await
        .map_err(other)?;
        let mut terms8: HbmTensor<bf16, Chip, m![Rows8, Hidden]> =
            HbmTensor::alloc(device).map_err(other)?;
        launch(
            super::qwen4_rows8::expert8,
            (&mut *device, bank, &picked, &x8, &w8, &mut terms8),
        )
        .await
        .map_err(other)?;
        let terms8 = terms8
            .to_host::<m![Rows8, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let (mut tcount, mut tfirst) = (0, None);
        for (i, (a, b)) in terms1.iter().zip(&terms8).enumerate() {
            if a.to_bits() != b.to_bits() {
                tcount += 1;
                tfirst.get_or_insert((i, a.to_f32(), b.to_f32()));
            }
        }
        Ok([(count, first), (tcount, tfirst)])
    }

    pub async fn bank_check(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
        picked: &HbmBuffer,
    ) -> io::Result<(usize, Option<(usize, f32, f32)>)> {
        use super::qwen4_arena::tensor;
        // `gate_up_fom_probe` reads the expert through `load_pick`, which the pair order broke.
        paired_rows()?;
        let name = format!("{PREFIX}.layers.{layer}.mlp.experts.0");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let (
            Some(Leaf::Fp8NarrowHidden(gp)),
            Some(Leaf::Fp8NarrowHidden(up)),
            Some(Leaf::Fp8HiddenNarrow(dp)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no projection {name}"),
            ));
        };
        let bank = &self.banks[layer];
        let picked: Picked = tensor(picked)?;
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let mut ours: HbmTensor<f32, Chip, m![BankProj, Narrow]> =
            HbmTensor::alloc(device).map_err(other)?;
        launch(
            super::qwen4_bank::gate_up_probe,
            (&mut *device, bank, &picked, input, &mut ours),
        )
        .await
        .map_err(other)?;
        let mut fg: Row<Narrow> = HbmTensor::alloc(device).map_err(other)?;
        let mut fu: Row<Narrow> = HbmTensor::alloc(device).map_err(other)?;
        launch(
            gate_up_fom_probe,
            (
                &mut *device,
                &**gp,
                &**up,
                &**dp,
                bank,
                &picked,
                input,
                &mut fg,
                &mut fu,
            ),
        )
        .await
        .map_err(other)?;
        let ours = ours
            .to_host::<m![BankProj, Narrow]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        let mut theirs = fg
            .to_host::<m![Narrow]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec();
        theirs.extend(
            fu.to_host::<m![Narrow]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        );
        let (mut count, mut first) = (0, None);
        for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            let a = bf16::from_f32(*a);
            if a != *b {
                count += 1;
                first.get_or_insert((i, a.to_f32(), b.to_f32()));
            }
        }
        Ok((count, first))
    }

    /// Submits layer `layer`'s shared expert of `input` into `output`, unweighted.
    /// Projection `name` as its typed weight (for fused kernels).
    pub fn wide(&self, name: &str) -> io::Result<&Dense<Hidden, Wide>> {
        match self.leaves.get(name) {
            Some(Leaf::WideHidden(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Wide, Hidden] projection {name}"),
            )),
        }
    }
    pub fn square(&self, name: &str) -> io::Result<&Dense<Hidden, Square>> {
        match self.leaves.get(name) {
            Some(Leaf::HiddenHidden(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Hidden, Hidden] projection {name}"),
            )),
        }
    }
    pub fn half(&self, name: &str) -> io::Result<&Dense<Hidden, Half>> {
        match self.leaves.get(name) {
            Some(Leaf::HalfHidden(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Half, Hidden] projection {name}"),
            )),
        }
    }
    pub fn experts_leaf(&self, name: &str) -> io::Result<&Dense<Hidden, Experts>> {
        match self.leaves.get(name) {
            Some(Leaf::ExpertsHidden(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Experts, Hidden] projection {name}"),
            )),
        }
    }
    pub fn narrow(&self, name: &str) -> io::Result<&Dense<Hidden, Narrow>> {
        match self.leaves.get(name) {
            Some(Leaf::NarrowHidden(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Narrow, Hidden] projection {name}"),
            )),
        }
    }
    pub fn from_half(&self, name: &str) -> io::Result<&Dense<Half, Hidden>> {
        match self.leaves.get(name) {
            Some(Leaf::HiddenHalf(w)) => Ok(w),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no [Hidden, Half] projection {name}"),
            )),
        }
    }

    /// Layer `layer`'s shared expert of `input` by `qwen4_bank::shared_fast` and by fom's
    /// `shared_expert` (innergate check): (values that differ of 2048, largest difference in ulps,
    /// first difference as (index, ours, fom)).
    pub async fn shared_compare(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
    ) -> io::Result<(usize, u32, Option<(usize, f32, f32)>)> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let (_, (sg, su, sd), _) = self.moe_parts(layer)?;
        let mut rows = Vec::new();
        for fast in [true, false] {
            let mut out: Row<Hidden> = HbmTensor::alloc(device).map_err(other)?;
            if fast {
                launch(
                    super::qwen4_bank::shared_fast,
                    (&mut *device, sg, su, sd, input, &mut out),
                )
                .await
                .map_err(other)?;
            } else {
                launch(shared_expert, (&mut *device, sg, su, sd, input, &mut out))
                    .await
                    .map_err(other)?;
            }
            rows.push(
                out.to_host::<m![Hidden]>(&mut device.pdma)
                    .await
                    .map_err(other)?
                    .into_vec(),
            );
        }
        let (mut count, mut ulps, mut first) = (0, 0u32, None);
        for (i, (a, b)) in rows[0].iter().zip(&rows[1]).enumerate() {
            if a != b {
                count += 1;
                ulps = ulps.max((a.to_bits() as i32 - b.to_bits() as i32).unsigned_abs());
                first.get_or_insert((i, a.to_f32(), b.to_f32()));
            }
        }
        Ok((count, ulps, first))
    }

    /// Layer `layer`'s router projection, shared expert (gate, up, down) and expert bank (for fused
    /// kernels).
    #[allow(clippy::type_complexity)]
    pub fn moe_parts(
        &self,
        layer: usize,
    ) -> io::Result<(
        &Dense<Hidden, Experts>,
        (
            &Dense<Hidden, Narrow>,
            &Dense<Hidden, Narrow>,
            &Dense<Narrow, Hidden>,
        ),
        &HbmBuffer,
    )> {
        let at = format!("{PREFIX}.layers.{layer}.mlp");
        let name = format!("{at}.shared_expert");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let missing =
            |n: &str| io::Error::new(io::ErrorKind::NotFound, format!("no projection {n}"));
        let Some(Leaf::ExpertsHidden(router)) = self.leaves.get(&format!("{at}.gate")) else {
            return Err(missing(&format!("{at}.gate")));
        };
        let (
            Some(Leaf::NarrowHidden(sg)),
            Some(Leaf::NarrowHidden(su)),
            Some(Leaf::HiddenNarrow(sd)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(missing(&name));
        };
        Ok((router, (sg, su, sd), &self.banks[layer]))
    }

    pub fn shared_submit(
        &self,
        device: &mut Device,
        layer: usize,
        input: &Row<Hidden>,
        output: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        let name = format!("{PREFIX}.layers.{layer}.mlp.shared_expert");
        let (g, u, d) = (
            format!("{name}.gate_proj"),
            format!("{name}.up_proj"),
            format!("{name}.down_proj"),
        );
        let (
            Some(Leaf::NarrowHidden(sg)),
            Some(Leaf::NarrowHidden(su)),
            Some(Leaf::HiddenNarrow(sd)),
        ) = (
            self.leaves.get(&g),
            self.leaves.get(&u),
            self.leaves.get(&d),
        )
        else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no projection {name}"),
            ));
        };
        let mut out: Row<Hidden> = tensor(output)?;
        work.push(pending(
            launch(shared_expert, (&mut *device, sg, su, sd, input, &mut out)).submit(),
        ));
        Ok(())
    }

    /// Submits layer `layer`'s fused MoE of `input`: routed experts `routed` (8) weighted by
    /// `weights[0..8]`, the shared expert by `weights[8]`, summed into `output`; `partial` holds
    /// the first four experts' sum between the two launches.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_submit(
        &self,
        device: &mut Device,
        layer: usize,
        routed: &[usize],
        input: &Row<Hidden>,
        weights: &RowWeights,
        shared: &HbmBuffer,
        partial: &HbmBuffer,
        output: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        // `moe_first` and `moe_rest` read the experts through their own leaves, which the pair
        // order broke.
        paired_rows()?;
        if routed.len() != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "eight routed experts",
            ));
        }
        let at = format!("{PREFIX}.layers.{layer}.mlp");
        let missing =
            |name: &str| io::Error::new(io::ErrorKind::NotFound, format!("no projection {name}"));
        let mut experts = Vec::with_capacity(8);
        for &e in routed {
            let name = format!("{at}.experts.{e}");
            let (g, u, d) = (
                format!("{name}.gate_proj"),
                format!("{name}.up_proj"),
                format!("{name}.down_proj"),
            );
            let (
                Some(Leaf::Fp8NarrowHidden(gate)),
                Some(Leaf::Fp8NarrowHidden(up)),
                Some(Leaf::Fp8HiddenNarrow(down)),
            ) = (
                self.leaves.get(&g),
                self.leaves.get(&u),
                self.leaves.get(&d),
            )
            else {
                return Err(missing(&name));
            };
            experts.push((&**gate, &**up, &**down));
        }
        let e = &experts;
        let shared: Row<Hidden> = tensor(shared)?;
        let mut first: Row<Hidden> = tensor(partial)?;
        work.push(pending(
            launch(
                moe_first,
                (
                    &mut *device,
                    e[0].0,
                    e[0].1,
                    e[0].2,
                    e[1].0,
                    e[1].1,
                    e[1].2,
                    e[2].0,
                    e[2].1,
                    e[2].2,
                    e[3].0,
                    e[3].1,
                    e[3].2,
                    input,
                    weights,
                    &mut first,
                ),
            )
            .submit(),
        ));
        let first: Row<Hidden> = tensor(partial)?;
        let mut out: Row<Hidden> = tensor(output)?;
        work.push(pending(
            launch(
                moe_rest,
                (
                    &mut *device,
                    e[4].0,
                    e[4].1,
                    e[4].2,
                    e[5].0,
                    e[5].1,
                    e[5].2,
                    e[6].0,
                    e[6].1,
                    e[6].2,
                    e[7].0,
                    e[7].1,
                    e[7].2,
                    &shared,
                    input,
                    weights,
                    &first,
                    &mut out,
                ),
            )
            .submit(),
        ));
        Ok(())
    }

    pub fn submit_into(
        &self,
        device: &mut Device,
        name: &str,
        input: &Row<Hidden>,
        output: &HbmBuffer,
        work: &mut Vec<super::qwen4_arena::Pending>,
    ) -> io::Result<()> {
        use super::qwen4_arena::{pending, tensor};
        let leaf = (self.leaves.get(name)).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("no projection {name}"))
        })?;
        work.push(match leaf {
            Leaf::WideHidden(w) => {
                let mut o: Row<Wide> = tensor(output)?;
                if std::env::var_os("QWEN4_FOM_DENSE").is_some() {
                    pending(
                        launch(dense, (&mut *device, w, input))
                            .output(&mut o)
                            .submit(),
                    )
                } else {
                    pending(
                        launch(super::qwen4_gemv::gemv_wide, (&mut *device, w, input))
                            .output(&mut o)
                            .submit(),
                    )
                }
            }
            Leaf::NarrowHidden(w) => {
                let mut o: Row<Narrow> = tensor(output)?;
                pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                )
            }
            Leaf::HalfHidden(w) => {
                let mut o: Row<Half> = tensor(output)?;
                pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                )
            }
            Leaf::ExpertsHidden(w) => {
                let mut o: Row<Experts> = tensor(output)?;
                pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                )
            }
            Leaf::VocabularyHidden(w) => {
                let mut o: Row<Vocabulary> = tensor(output)?;
                pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                )
            }
            Leaf::HiddenHidden(w) => {
                let mut o: Row<Square> = tensor(output)?;
                pending(
                    launch(dense, (&mut *device, w, input))
                        .output(&mut o)
                        .submit(),
                )
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{name} takes no hidden row"),
                ));
            }
        });
        Ok(())
    }

    /// Projections `names`, each taking the hidden row `input`: one upload, every launch submitted
    /// before any is awaited, one read of all outputs.
    pub async fn project_many(
        &self,
        device: &mut Device,
        names: &[&str],
        input: Vec<bf16>,
    ) -> io::Result<Vec<Vec<bf16>>> {
        let mut rows = self.project_many_rows(device, names, vec![input]).await?;
        Ok(rows.remove(0))
    }

    /// Each row of `inputs` projected by each of `names`, the result `[input][name]`: every input
    /// uploaded, every launch for every input and name submitted before any is awaited, and all
    /// outputs read in one transfer.
    pub async fn project_many_rows(
        &self,
        device: &mut Device,
        names: &[&str],
        inputs: Vec<Vec<bf16>>,
    ) -> io::Result<Vec<Vec<Vec<bf16>>>> {
        use std::future::Future;
        use std::pin::Pin;
        type Pending = Pin<Box<dyn Future<Output = io::Result<HbmBuffer>> + Send>>;
        fn pending<O: AxisName>(
            work: impl Future<Output = Result<Row<O>, furiosa_opt_std::Error>> + Send + 'static,
        ) -> Pending {
            Box::pin(async move {
                work.await
                    .map(Row::<O>::into_buffer)
                    .map_err(io::Error::other)
            })
        }
        for input in &inputs {
            if input.len() != Hidden::SIZE {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "a hidden row"));
            }
        }
        let t = std::time::Instant::now();
        let mut uploaded: Vec<Row<Hidden>> = Vec::with_capacity(inputs.len());
        {
            // Every row in one transfer: a transfer costs ~0.2 ms however small.
            const BYTES: usize = Hidden::SIZE * 2;
            let bytes: Vec<u8> = (inputs.iter().flatten())
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let mut buffer = HbmBuffer::alloc(device, bytes.len()).map_err(io::Error::other)?;
            for row in 0..inputs.len() {
                let row = buffer
                    .alias(row * BYTES..(row + 1) * BYTES)
                    .map_err(io::Error::other)?;
                uploaded.push(super::qwen4_arena::tensor(&row)?);
            }
            let whole = buffer.slice_mut(0, ..).map_err(io::Error::other)?;
            device
                .pdma
                .to_hbm(vec![(bytes.as_slice(), whole)])
                .await
                .map_err(io::Error::other)?;
        }
        super::qwen4_profile::record("many.upload", t);
        let t = std::time::Instant::now();
        let mut widths = Vec::with_capacity(names.len());
        let mut leaves = Vec::with_capacity(names.len());
        for name in names {
            let leaf = (self.leaves.get(*name)).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no projection {name}"))
            })?;
            if name.contains(".mlp.experts.")
                && matches!(leaf, Leaf::Fp8NarrowHidden(_) | Leaf::Fp8HiddenNarrow(_))
            {
                // `block_fp8` reads the expert through its own leaf, which the pair order broke.
                paired_rows()?;
            }
            let (input_width, outputs) = self.shape(name).expect("a held leaf has a shape");
            if input_width != Hidden::SIZE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{name} takes no hidden row"),
                ));
            }
            widths.push(outputs);
            leaves.push(leaf);
        }
        let mut works: Vec<Pending> = Vec::with_capacity(uploaded.len() * names.len());
        for input in uploaded.iter() {
            for leaf in leaves.iter().copied() {
                works.push(match leaf {
                    Leaf::WideHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::NarrowHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::HalfHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::ExpertsHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::VocabularyHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::HiddenHidden(w) => {
                        pending(launch(dense, (&mut *device, w, input)).submit())
                    }
                    Leaf::Fp8NarrowHidden(w) => {
                        pending(launch(block_fp8, (&mut *device, &**w, input)).submit())
                    }
                    _ => unreachable!("hidden-row inputs are matched above"),
                });
            }
        }
        let mut buffers = Vec::with_capacity(works.len());
        for work in works {
            buffers.push(work.await?);
        }
        super::qwen4_profile::record("many.run", t);
        let t = std::time::Instant::now();
        let mut host: Vec<Vec<Vec<u8>>> = uploaded
            .iter()
            .map(|_| widths.iter().map(|w| vec![0u8; w * 2]).collect())
            .collect();
        {
            let mut pairs = Vec::with_capacity(buffers.len());
            for (i, rows) in host.iter_mut().enumerate() {
                for (j, bytes) in rows.iter_mut().enumerate() {
                    let slice = buffers[i * names.len() + j]
                        .slice(0, ..)
                        .map_err(io::Error::other)?;
                    pairs.push((slice, bytes.as_mut_slice()));
                }
            }
            device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
        }
        super::qwen4_profile::record("many.download", t);
        Ok(host
            .into_iter()
            .map(|rows| {
                rows.into_iter()
                    .map(|bytes| {
                        bytes
                            .chunks(2)
                            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                            .collect()
                    })
                    .collect()
            })
            .collect())
    }
}

impl Projections {
    /// MoE layer `layer` of one BF16 row: each of `routed` experts' output, then the shared
    /// expert's, all launched before any is awaited and read back in one transfer.
    pub async fn experts(
        &self,
        device: &mut Device,
        layer: usize,
        routed: &[usize],
        input: Vec<bf16>,
    ) -> io::Result<Vec<Vec<bf16>>> {
        if input.len() != Hidden::SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "a hidden row"));
        }
        let t = std::time::Instant::now();
        let input = upload::<Hidden>(device, input).await?;
        super::qwen4_profile::record("moe.upload", t);
        self.experts_of(device, layer, routed, &input).await
    }

    /// [`Self::experts`] of a row already on the device.
    pub async fn experts_of(
        &self,
        device: &mut Device,
        layer: usize,
        routed: &[usize],
        input: &Row<Hidden>,
    ) -> io::Result<Vec<Vec<bf16>>> {
        // `routed_expert` reads the experts through their own leaves, which the pair order broke.
        paired_rows()?;
        if routed.len() + 1 > EXPERT_ROWS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many experts",
            ));
        }
        let at = format!("{PREFIX}.layers.{layer}.mlp");
        let fp8 = |name: String| -> io::Result<&Fp8<Hidden, Narrow>> {
            match self.leaves.get(&name) {
                Some(Leaf::Fp8NarrowHidden(w)) => Ok(w),
                _ => Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no projection {name}"),
                )),
            }
        };
        let fp8_down = |name: String| -> io::Result<&Fp8<Narrow, Hidden>> {
            match self.leaves.get(&name) {
                Some(Leaf::Fp8HiddenNarrow(w)) => Ok(w),
                _ => Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no projection {name}"),
                )),
            }
        };
        let dense_in = |name: String| -> io::Result<&Dense<Hidden, Narrow>> {
            match self.leaves.get(&name) {
                Some(Leaf::NarrowHidden(w)) => Ok(w),
                _ => Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no projection {name}"),
                )),
            }
        };
        let dense_out = |name: String| -> io::Result<&Dense<Narrow, Hidden>> {
            match self.leaves.get(&name) {
                Some(Leaf::HiddenNarrow(w)) => Ok(w),
                _ => Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("no projection {name}"),
                )),
            }
        };
        // Aliases, so that no lock is held across the awaits below (one call runs at a time).
        let rows = (self
            .rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter())
        .map(|row| row.alias(..))
        .collect::<Result<Vec<HbmBuffer>, _>>()
        .map_err(io::Error::other)?;
        let t = std::time::Instant::now();
        let mut outputs: Vec<Row<Hidden>> = Vec::with_capacity(routed.len() + 1);
        for row in rows.iter().take(routed.len() + 1) {
            outputs.push(
                HbmTensor::try_from(row.alias(..).map_err(io::Error::other)?)
                    .map_err(io::Error::other)?,
            );
        }
        let mut launched = Vec::with_capacity(routed.len() + 1);
        let (shared_out, routed_out) = outputs.split_last_mut().expect("one row at least");
        for (&e, output) in routed.iter().zip(routed_out.iter_mut()) {
            let name = format!("{at}.experts.{e}");
            let (gate, up, down) = (
                fp8(format!("{name}.gate_proj"))?,
                fp8(format!("{name}.up_proj"))?,
                fp8_down(format!("{name}.down_proj"))?,
            );
            launched.push(
                launch(routed_expert, (&mut *device, gate, up, down, input, output)).submit(),
            );
        }
        let shared = format!("{at}.shared_expert");
        let (gate, up, down) = (
            dense_in(format!("{shared}.gate_proj"))?,
            dense_in(format!("{shared}.up_proj"))?,
            dense_out(format!("{shared}.down_proj"))?,
        );
        let last = launch(
            shared_expert,
            (&mut *device, gate, up, down, input, shared_out),
        )
        .submit();
        super::qwen4_profile::record("moe.submit", t);
        let t = std::time::Instant::now();
        for work in launched {
            work.await.map_err(io::Error::other)?;
        }
        last.await.map_err(io::Error::other)?;
        drop(outputs);
        super::qwen4_profile::record("moe.run", t);
        let t = std::time::Instant::now();
        let count = routed.len() + 1;
        let mut host = vec![0u8; count * Hidden::SIZE * 2];
        {
            let pairs = rows
                .iter()
                .take(count)
                .zip(host.chunks_mut(Hidden::SIZE * 2))
                .map(|(row, bytes)| row.slice(0, ..).map(|slice| (slice, bytes)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(io::Error::other)?;
            device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
        }
        super::qwen4_profile::record("moe.download", t);
        Ok(host
            .chunks(Hidden::SIZE * 2)
            .map(|row| {
                row.chunks(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect()
            })
            .collect())
    }
}

/// The BF16 projection `name` (its `.weight`) of `checkpoint`, as the leaf of its `kind` of shape.
fn load_dense(
    cx: &mut Context<'_>,
    checkpoint: &Checkpoint,
    name: &str,
    kind: &str,
) -> Result<Leaf, LoadError> {
    let path = format!("{name}.weight");
    cx.field(&path, &path, |cx| -> Result<Leaf, LoadError> {
        Ok(match kind {
            "wide" => Leaf::WideHidden(Load::load(cx, checkpoint)?),
            "narrow" => Leaf::NarrowHidden(Load::load(cx, checkpoint)?),
            "hidden_half" => Leaf::HiddenHalf(Load::load(cx, checkpoint)?),
            "half" => Leaf::HalfHidden(Load::load(cx, checkpoint)?),
            "hidden_narrow" => Leaf::HiddenNarrow(Load::load(cx, checkpoint)?),
            "experts" => Leaf::ExpertsHidden(Load::load(cx, checkpoint)?),
            "vocabulary" => Leaf::VocabularyHidden(Load::load(cx, checkpoint)?),
            "hidden" => Leaf::HiddenHidden(Load::load(cx, checkpoint)?),
            _ => unreachable!("a listed kind"),
        })
    })
}

async fn upload<I: AxisName>(device: &mut Device, input: Vec<bf16>) -> io::Result<Row<I>> {
    (HostTensor::<bf16, m![I]>::from_vec(input).to_hbm::<Chip, m![I]>(&mut device.pdma))
        .await
        .map_err(io::Error::other)
}

pub(crate) async fn download<O: AxisName>(
    device: &mut Device,
    output: Row<O>,
) -> io::Result<Vec<bf16>> {
    Ok((output.to_host::<m![O]>(&mut device.pdma))
        .await
        .map_err(io::Error::other)?
        .into_vec())
}

async fn run_dense<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &Dense<I, O>,
    input: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let t = std::time::Instant::now();
    let input = upload::<I>(device, input).await?;
    super::qwen4_profile::record("proj.upload", t);
    let t = std::time::Instant::now();
    let output = (launch(dense, (&mut *device, weight, &input)))
        .await
        .map_err(io::Error::other)?;
    super::qwen4_profile::record("proj.launch.dense", t);
    let t = std::time::Instant::now();
    let out = download(device, output).await;
    super::qwen4_profile::record("proj.download", t);
    out
}

async fn run_fp8<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &Fp8<I, O>,
    input: Vec<bf16>,
) -> io::Result<Vec<bf16>> {
    let t = std::time::Instant::now();
    let input = upload::<I>(device, input).await?;
    super::qwen4_profile::record("proj.upload", t);
    let t = std::time::Instant::now();
    let output = (launch(block_fp8, (&mut *device, weight, &input)))
        .await
        .map_err(io::Error::other)?;
    super::qwen4_profile::record("proj.launch.fp8", t);
    let t = std::time::Instant::now();
    let out = download(device, output).await;
    super::qwen4_profile::record("proj.download", t);
    out
}

// ---- Fused MoE (innergate, 2026-12-11): a layer's routed experts and shared expert in two
// launches. The input row quantizes once for every gate/up projection; gate, up, SwiGLU and the
// weighted sum stay in DM, and only the hidden row of each expert moves (DM to DM) to the layout
// its down projection reads. The sum adds in order and rounds as the host combine does:
// `acc = bf16(acc + bf16(row[e] * weight[e]))`, the shared expert last.

use super::qwen4_tail::{RowWeights, Rows16, scalar};
use furiosa_opt_models::ops::linear::{ActivationScales, InputRow, Loaded, QuantizedRow};

type Cl = m![1 # 2];
/// A block projection's hidden output in DM: 32 values a slice on 64 slices.
type HiddenSlices = m![Hidden / 32, 1 # 2, 1 # 2];
type HiddenOut = DmTensor<bf16, Chip, Cl, HiddenSlices, m![Hidden % 32]>;
/// A block projection's narrow output in DM: 8 values a slice on 64 slices.
type NarrowSlices = m![Narrow / 8, 1 # 2, 1 # 2];
type NarrowOut = DmTensor<bf16, Chip, Cl, NarrowSlices, m![Narrow % 8]>;
type Weight = VrfTensor<f32, Chip, Cl, HiddenSlices, m![1 # 8]>;

/// `bf16(silu(g) * u)` of two narrow rows in DM.
fn swiglu_dm(device: &mut Device, g: &NarrowOut, u: &NarrowOut) -> NarrowOut {
    let activated: NarrowOut = device
        .main
        .begin(g.view())
        .fetch::<m![1], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![1], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    let up: VrfTensor<f32, Chip, Cl, NarrowSlices, m![Narrow % 8]> = device
        .sub
        .begin(u.view())
        .fetch::<m![1], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Narrow % 8]>()
        .to_vrf();
    device
        .main
        .begin(activated.view())
        .fetch::<m![1], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow % 8 / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up)
        .vector_widen_concat::<m![1], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit()
}

/// `bf16(y * weight)` of a hidden row in DM.
fn weighted(device: &mut Device, y: &HiddenOut, weight: &Weight) -> HiddenOut {
    device
        .main
        .begin(y.view())
        .fetch::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 32 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_widen_concat::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// `bf16(acc + term)` of two hidden rows in DM.
fn accumulate(device: &mut Device, acc: &HiddenOut, term: &HiddenOut) -> HiddenOut {
    let term: VrfTensor<f32, Chip, Cl, HiddenSlices, m![Hidden % 32]> = device
        .sub
        .begin(term.view())
        .fetch::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(acc.view())
        .fetch::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Hidden % 32 / 8, Hidden % 8 / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &term)
        .vector_widen_concat::<m![Hidden % 32 / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit()
}

/// Weight `e` of `weights` in every slice of a hidden row.
fn weight_of(device: &mut Device, weights: &RowWeights, e: usize) -> Weight {
    scalar::<HiddenSlices, _>(device, weights.view().tile::<m![Rows16], 1, m![1 # 16]>(e))
}

type GateLoaded = Loaded<Hidden, Narrow, Chip>;
type DownLoaded = Loaded<Narrow, Hidden, Chip>;
type DownInput = InputRow<Narrow, Hidden, Chip>;

/// An expert's SwiGLU row of the quantized input, laid out for its down projection: half the row
/// a slice, copied to all 64 slice groups.
fn expert_hidden(
    device: &mut Device,
    (gate, up): (&Fp8<Hidden, Narrow>, &Fp8<Hidden, Narrow>),
    (gate_codes, up_codes): (&GateLoaded, &GateLoaded),
    activation: &ActivationScales<Hidden, Narrow, Chip>,
    quantized: &QuantizedRow<Hidden, Narrow, Chip>,
) -> DownInput {
    // SAFETY: a block projection's output lies `Block` rows a slice on the first of each slice
    // pair of 64, which these mappings name directly (`Block` is 512 / 64 = 8 and 2048 / 64 = 32).
    let g: NarrowOut = unsafe {
        gate.project_loaded(device, gate_codes, activation, quantized)
            .reshape()
    };
    let u: NarrowOut = unsafe {
        up.project_loaded(device, up_codes, activation, quantized)
            .reshape()
    };
    let hidden = swiglu_dm(device, &g, &u);
    let hidden: DmTensor<bf16, Chip, Cl, m![64, 1 # 2, Narrow / 256], m![Narrow % 256]> =
        hidden.to_dm(&mut device.tdma);
    // SAFETY: the mapping fom's own one-row projection gives its input before quantizing.
    unsafe { hidden.reshape() }
}

/// An expert's output from its SwiGLU row, `bf16(down(hidden) * weight)`.
fn expert_out(
    device: &mut Device,
    down: &Fp8<Narrow, Hidden>,
    codes: &DownLoaded,
    hidden: DownInput,
    weight: &Weight,
) -> HiddenOut {
    let (activation, quantized) = down.quantize_dm(device, hidden);
    // SAFETY: as in `expert_hidden`.
    let y: HiddenOut = unsafe {
        down.project_loaded(device, codes, &activation, &quantized)
            .reshape()
    };
    weighted(device, &y, weight)
}

/// An expert's output from its SwiGLU row, `down(hidden)` in BF16.
fn expert_y(
    device: &mut Device,
    down: &Fp8<Narrow, Hidden>,
    codes: &DownLoaded,
    hidden: DownInput,
) -> HiddenOut {
    let (activation, quantized) = down.quantize_dm(device, hidden);
    // SAFETY: as in `expert_hidden`.
    unsafe {
        down.project_loaded(device, codes, &activation, &quantized)
            .reshape()
    }
}

/// The routed sum between the two bank kernels.
pub type Partial = HbmTensor<bf16, Chip, m![Hidden]>;
use super::qwen4_bank::NBlk as BankNBlk;
use super::qwen4_bank::Proj as BankProj;
use super::qwen4_route::Picks;
use super::qwen4_rows8::Row8 as Rows8;
type Picked = super::qwen4_route::Picked;
type PickWeights = super::qwen4_route::PickWeights;
type Loads = (
    Loaded<Hidden, Narrow, Chip>,
    Loaded<Hidden, Narrow, Chip>,
    Loaded<Narrow, Hidden, Chip>,
);

/// Pick `k`'s expert's three projections from layer `bank`, at `index * EXPERT_STRIDE`.
fn load_pick(
    device: &mut Device,
    (gate, up, down): (
        &Fp8<Hidden, Narrow>,
        &Fp8<Hidden, Narrow>,
        &Fp8<Narrow, Hidden>,
    ),
    bank: &HbmBuffer,
    picked: &Picked,
    k: usize,
) -> Loads {
    // SAFETY: one row: pick `k` is the `k`-th eight-byte pair.
    let pairs: HbmTensorView<'_, i32, Chip, m![Picks, 1 # 2]> = unsafe { picked.view().reshape() };
    let expert: i32 = pairs
        .tile::<m![Picks], 1, m![1 # 8, 1 # 2]>(k)
        .to_spm(&mut device.tdma);
    let base = expert as usize * EXPERT_STRIDE;
    (
        gate.load_at(device, bank, base, base + SCALES_AT),
        up.load_at(
            device,
            bank,
            base + PART_STRIDE,
            base + PART_STRIDE + SCALES_AT,
        ),
        down.load_at(
            device,
            bank,
            base + 2 * PART_STRIDE,
            base + 2 * PART_STRIDE + SCALES_AT,
        ),
    )
}

type AllWeights = DmTensor<f32, Chip, Cl, HiddenSlices, m![Picks, 1 # 8]>;

/// Pick `k`'s FP32 weight in every slice of a hidden row, from the picks' weights in DM.
fn pick_weight(device: &mut Device, weights: &AllWeights, k: usize) -> Weight {
    device
        .sub
        .begin(weights.view().tile::<m![Picks], 1, m![1 # 8, 1 # 8]>(k))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// Picks 0 to 3 of `input` from layer `bank` (innergate, 2026-12-12): each expert read at its
/// index's place, `bf16(y * weight)` summed in BF16 in choice order into `partial`, as
/// Transformers rounds each term (fom's FP32 sum moved forced agreement 46 -> 44 of 48). `gate`, `up`,
/// `down` are any expert of the layer, for the shapes.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_bank_first(
    device: &mut Device,
    gate: &Fp8<Hidden, Narrow>,
    up: &Fp8<Hidden, Narrow>,
    down: &Fp8<Narrow, Hidden>,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    input: &Row<Hidden>,
    partial: &mut Partial,
) {
    let parts = (gate, up, down);
    let (activation, quantized) = gate.quantize(device, input.view());
    let all: AllWeights = weights.to_dm(&mut device.tdma);
    let l0 = load_pick(device, parts, bank, picked, 0);
    let l1 = load_pick(device, parts, bank, picked, 1);
    let l2 = load_pick(device, parts, bank, picked, 2);
    let l3 = load_pick(device, parts, bank, picked, 3);
    let h0 = expert_hidden(device, (gate, up), (&l0.0, &l0.1), &activation, &quantized);
    let h1 = expert_hidden(device, (gate, up), (&l1.0, &l1.1), &activation, &quantized);
    let h2 = expert_hidden(device, (gate, up), (&l2.0, &l2.1), &activation, &quantized);
    let h3 = expert_hidden(device, (gate, up), (&l3.0, &l3.1), &activation, &quantized);
    let w = pick_weight(device, &all, 0);
    let y = expert_y(device, down, &l0.2, h0);
    let mut acc = weighted(device, &y, &w);
    let w = pick_weight(device, &all, 1);
    let y = expert_y(device, down, &l1.2, h1);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let w = pick_weight(device, &all, 2);
    let y = expert_y(device, down, &l2.2, h2);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let w = pick_weight(device, &all, 3);
    let y = expert_y(device, down, &l3.2, h3);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    acc.view().to_hbm_view(&mut device.tdma, partial.view_mut());
}

/// Test kernel (innergate): pick `0`'s gate and up rows by fom's path, as `qwen4_bank` checks.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn gate_up_fom_probe(
    device: &mut Device,
    gate: &Fp8<Hidden, Narrow>,
    up: &Fp8<Hidden, Narrow>,
    down: &Fp8<Narrow, Hidden>,
    bank: &HbmBuffer,
    picked: &Picked,
    input: &Row<Hidden>,
    g_out: &mut Row<Narrow>,
    u_out: &mut Row<Narrow>,
) {
    let (activation, quantized) = gate.quantize(device, input.view());
    let l = load_pick(device, (gate, up, down), bank, picked, 0);
    // SAFETY: as in `expert_hidden`.
    let g: NarrowOut = unsafe {
        gate.project_loaded(device, &l.0, &activation, &quantized)
            .reshape()
    };
    let u: NarrowOut = unsafe {
        up.project_loaded(device, &l.1, &activation, &quantized)
            .reshape()
    };
    g.view().to_hbm_view(&mut device.tdma, g_out.view_mut());
    u.view().to_hbm_view(&mut device.tdma, u_out.view_mut());
}

/// Picks 4 to 7 after [`moe_bank_first`]'s `partial`, then `out = bf16(routed +
/// bf16(shared * gate))`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_bank_rest(
    device: &mut Device,
    gate: &Fp8<Hidden, Narrow>,
    up: &Fp8<Hidden, Narrow>,
    down: &Fp8<Narrow, Hidden>,
    bank: &HbmBuffer,
    picked: &Picked,
    weights: &PickWeights,
    input: &Row<Hidden>,
    partial: &Partial,
    shared: &Row<Hidden>,
    shared_gate: &super::qwen4_route::SharedGate,
    output: &mut Row<Hidden>,
) {
    let parts = (gate, up, down);
    let (activation, quantized) = gate.quantize(device, input.view());
    let all: AllWeights = weights.to_dm(&mut device.tdma);
    let l4 = load_pick(device, parts, bank, picked, 4);
    let l5 = load_pick(device, parts, bank, picked, 5);
    let l6 = load_pick(device, parts, bank, picked, 6);
    let l7 = load_pick(device, parts, bank, picked, 7);
    let h4 = expert_hidden(device, (gate, up), (&l4.0, &l4.1), &activation, &quantized);
    let h5 = expert_hidden(device, (gate, up), (&l5.0, &l5.1), &activation, &quantized);
    let h6 = expert_hidden(device, (gate, up), (&l6.0, &l6.1), &activation, &quantized);
    let h7 = expert_hidden(device, (gate, up), (&l7.0, &l7.1), &activation, &quantized);
    let mut acc: HiddenOut = partial.to_dm(&mut device.tdma);
    let w = pick_weight(device, &all, 4);
    let y = expert_y(device, down, &l4.2, h4);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let w = pick_weight(device, &all, 5);
    let y = expert_y(device, down, &l5.2, h5);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let w = pick_weight(device, &all, 6);
    let y = expert_y(device, down, &l6.2, h6);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let w = pick_weight(device, &all, 7);
    let y = expert_y(device, down, &l7.2, h7);
    let term = weighted(device, &y, &w);
    acc = accumulate(device, &acc, &term);
    let routed = acc;
    let shared: HiddenOut = shared.to_dm(&mut device.tdma);
    let g = scalar::<HiddenSlices, _>(device, shared_gate.view());
    let term = weighted(device, &shared, &g);
    let out = accumulate(device, &routed, &term);
    out.view().to_hbm_view(&mut device.tdma, output.view_mut());
}

/// Routed experts 0 to 3 of `input`, weighted by `weights[0..4]` and summed in order into `partial`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_first(
    device: &mut Device,
    g0: &Fp8<Hidden, Narrow>,
    u0: &Fp8<Hidden, Narrow>,
    d0: &Fp8<Narrow, Hidden>,
    g1: &Fp8<Hidden, Narrow>,
    u1: &Fp8<Hidden, Narrow>,
    d1: &Fp8<Narrow, Hidden>,
    g2: &Fp8<Hidden, Narrow>,
    u2: &Fp8<Hidden, Narrow>,
    d2: &Fp8<Narrow, Hidden>,
    g3: &Fp8<Hidden, Narrow>,
    u3: &Fp8<Hidden, Narrow>,
    d3: &Fp8<Narrow, Hidden>,
    input: &Row<Hidden>,
    weights: &RowWeights,
    partial: &mut Row<Hidden>,
) {
    // Every weight load first, then each expert's SwiGLU row, then the down projections: the
    // loads and the row relayouts run while other experts compute.
    let (activation, quantized) = g0.quantize(device, input.view());
    let l0 = (g0.load(device), u0.load(device), d0.load(device));
    let l1 = (g1.load(device), u1.load(device), d1.load(device));
    let l2 = (g2.load(device), u2.load(device), d2.load(device));
    let l3 = (g3.load(device), u3.load(device), d3.load(device));
    let h0 = expert_hidden(device, (g0, u0), (&l0.0, &l0.1), &activation, &quantized);
    let h1 = expert_hidden(device, (g1, u1), (&l1.0, &l1.1), &activation, &quantized);
    let h2 = expert_hidden(device, (g2, u2), (&l2.0, &l2.1), &activation, &quantized);
    let h3 = expert_hidden(device, (g3, u3), (&l3.0, &l3.1), &activation, &quantized);
    let w = weight_of(device, weights, 0);
    let mut acc = expert_out(device, d0, &l0.2, h0, &w);
    let w = weight_of(device, weights, 1);
    let term = expert_out(device, d1, &l1.2, h1, &w);
    acc = accumulate(device, &acc, &term);
    let w = weight_of(device, weights, 2);
    let term = expert_out(device, d2, &l2.2, h2, &w);
    acc = accumulate(device, &acc, &term);
    let w = weight_of(device, weights, 3);
    let term = expert_out(device, d3, &l3.2, h3, &w);
    acc = accumulate(device, &acc, &term);
    acc.view().to_hbm_view(&mut device.tdma, partial.view_mut());
}

/// Routed experts 4 to 7 and the shared expert (weight 8) of `input` added in order to `partial`,
/// the layer's MoE output into `output`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_rest(
    device: &mut Device,
    g4: &Fp8<Hidden, Narrow>,
    u4: &Fp8<Hidden, Narrow>,
    d4: &Fp8<Narrow, Hidden>,
    g5: &Fp8<Hidden, Narrow>,
    u5: &Fp8<Hidden, Narrow>,
    d5: &Fp8<Narrow, Hidden>,
    g6: &Fp8<Hidden, Narrow>,
    u6: &Fp8<Hidden, Narrow>,
    d6: &Fp8<Narrow, Hidden>,
    g7: &Fp8<Hidden, Narrow>,
    u7: &Fp8<Hidden, Narrow>,
    d7: &Fp8<Narrow, Hidden>,
    shared: &Row<Hidden>,
    input: &Row<Hidden>,
    weights: &RowWeights,
    partial: &Row<Hidden>,
    output: &mut Row<Hidden>,
) {
    let (activation, quantized) = g4.quantize(device, input.view());
    let l4 = (g4.load(device), u4.load(device), d4.load(device));
    let l5 = (g5.load(device), u5.load(device), d5.load(device));
    let l6 = (g6.load(device), u6.load(device), d6.load(device));
    let l7 = (g7.load(device), u7.load(device), d7.load(device));
    let h4 = expert_hidden(device, (g4, u4), (&l4.0, &l4.1), &activation, &quantized);
    let h5 = expert_hidden(device, (g5, u5), (&l5.0, &l5.1), &activation, &quantized);
    let h6 = expert_hidden(device, (g6, u6), (&l6.0, &l6.1), &activation, &quantized);
    let h7 = expert_hidden(device, (g7, u7), (&l7.0, &l7.1), &activation, &quantized);
    let mut acc: HiddenOut = partial.to_dm(&mut device.tdma);
    let w = weight_of(device, weights, 4);
    let term = expert_out(device, d4, &l4.2, h4, &w);
    acc = accumulate(device, &acc, &term);
    let w = weight_of(device, weights, 5);
    let term = expert_out(device, d5, &l5.2, h5, &w);
    acc = accumulate(device, &acc, &term);
    let w = weight_of(device, weights, 6);
    let term = expert_out(device, d6, &l6.2, h6, &w);
    acc = accumulate(device, &acc, &term);
    let w = weight_of(device, weights, 7);
    let term = expert_out(device, d7, &l7.2, h7, &w);
    acc = accumulate(device, &acc, &term);
    let shared: HiddenOut = shared.to_dm(&mut device.tdma);
    let w = weight_of(device, weights, 8);
    let term = weighted(device, &shared, &w);
    acc = accumulate(device, &acc, &term);
    acc.view().to_hbm_view(&mut device.tdma, output.view_mut());
}
