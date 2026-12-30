//! Mistral 5 (NemoChonk), by published size: a size's constants are what its checkpoints declare,
//! and its [`Size`] refuses a value the size does not hold or a feature this composition does not
//! serve.
//!
//! Spike (innergate, 2026-12-27): the weight tree and the config check only; no kernel runs yet.
//! Read from the exact computation in `kernels-nemochonk/furiosa/nemochonk/ARCHITECTURE.md`, whose
//! source checkpoint is the Hugging Face repo `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Its
//! format is Mistral's consolidated safetensors (`consolidated-0000{1..4}-of-00004.safetensors`)
//! with a flat `params.json` (nested `dsa`, `moe`, `gdp` and `residual` objects), not a
//! Transformers `config.json`.
//!
//! - 72 sublayers in 40 blocks, from `hybrid_layer_pattern` (`M` a gated delta-product mixer, `*`
//!   a sparse attention mixer, `E` a latent MoE, `-` a dense FFN). Checkpoint names count
//!   sublayers: a mixer's weights sit under its own number, a dense FFN's under its `-` number, and
//!   a MoE's under its mixer's number (an `E` sublayer holds no tensors). That gives 12 GDP layers,
//!   20 GDP+MoE layers, 8 attention+MoE layers and 4 dense FFN layers.
//! - The residual is three wide streams: every block reads and writes through a gated
//!   read/write of the streams, and a MoE block also takes a read-only shortcut of the block's
//!   input streams. The final readout feeds the LM head.
//! - Attention is MQA (16 query heads, 1 KV head of 256, NoPE) with a DeepSeek-V3.2-style sparse
//!   indexer (4 heads of 128, top 2048). GDP is 24 heads, qk 128, v 64, 3 Householder steps and a
//!   4-tap causal convolution over q, k and v.
//! - Latent MoE: 512 experts, top 10, a 768 latent, expert width 4096, one shared expert. Routed
//!   experts are packed MXFP4 (two E2M1 values a byte with E8M0 row/32 scales); every projection
//!   with an FP32 `qscale_weight` is a BF16 value trained with MXFP8 fake quantization, served as
//!   BF16.
//! - Text only: the vision encoder, the vision-language adapter, the patch merger, the
//!   pre-projector norm and the MTP layer (`mtp_*`) are ignored.

use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::models::{Class, Family, Implements};
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use std::io;

/// The text model: the embedding, the 72 sublayers, the final norm and the LM head, reading the
/// three-stream residual out once at the end.
#[derive(Load)]
#[load(
    ignore = "vision_encoder",
    ignore = "vision_language_adapter",
    ignore = "patch_merger",
    ignore = "pre_mm_projector_norm",
    ignore = "mtp_layers",
    ignore = "mtp_linear",
    ignore = "mtp_norm",
    ignore = "mtp_norm_e",
    ignore = "mtp_norm_h"
)]
pub struct Weights<X: Memory = Hbm> {
    pub tok_embeddings: Linear<X, Vocabulary, Hidden>,
    pub layers: Sublayers<X>,
    pub norm: Vector<X, Hidden>,
    pub output: Linear<X, Vocabulary, Hidden>,
    pub wide_residual_readout: Reader<X>,
}

/// The tree is the served type of the NemoChonk causal LM: its text model, at one size.
impl<X: Memory> Implements for Weights<X> {
    const SIZE: &'static str = "Nano-95B-A7B";
    const CLASS: Class = Class {
        family: "mistral5",
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Size::<"Nano-95B-A7B">::parse(source.config()).map_err(|error| {
            let name = "params.json".into();
            let reason = error.to_string();
            match error.kind() {
                io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                _ => LoadError::InvalidData { name, reason },
            }
        })?;
        Ok("")
    }
}

/// The sublayers of the trunk, in the four collections the pattern yields. Each layer loads under
/// its checkpoint sublayer number, as [`Interleave`] loads its collections; the collections add no
/// segment, so this module names the layers by their position.
#[derive(Load)]
#[load(tree)]
pub struct Sublayers<X: Memory = Hbm> {
    pub gdp: [GdpLayer<X>; GDP_LAYERS],
    pub gdp_moe: [GdpMoeLayer<X>; GDP_MOE_LAYERS],
    pub attn_moe: [AttnMoeLayer<X>; ATTN_MOE_LAYERS],
    pub ffn: [FfnLayer<X>; FFN_LAYERS],
}

impl<X: Memory> Sublayers<X> {
    /// The checkpoint sublayer number of each layer, in each collection's storage order.
    pub const POSITIONS: (
        [usize; GDP_LAYERS],
        [usize; GDP_MOE_LAYERS],
        [usize; ATTN_MOE_LAYERS],
        [usize; FFN_LAYERS],
    ) = positions::<GDP_LAYERS, GDP_MOE_LAYERS, ATTN_MOE_LAYERS, FFN_LAYERS>(PATTERN);
}

/// Each layer under its sublayer number, as a checkpoint numbers the sublayers of the trunk
/// together; the collections add no segment, so a family names them.
impl<'a, X: Memory> Load<&'a Checkpoint> for Sublayers<X>
where
    GdpLayer<X>: Load<&'a Checkpoint>,
    GdpMoeLayer<X>: Load<&'a Checkpoint>,
    AttnMoeLayer<X>: Load<&'a Checkpoint>,
    FfnLayer<X>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let (gdp, gdp_moe, attn_moe, ffn) = Self::POSITIONS;
            let mut children = Children::default();
            let gdp = cx.field("gdp", "", |cx| {
                placed(gdp, |_, cx| GdpLayer::<X>::load(cx, from), cx)
            });
            let gdp = children.ask(gdp)?;
            let gdp_moe = cx.field("gdp_moe", "", |cx| {
                placed(gdp_moe, |_, cx| GdpMoeLayer::<X>::load(cx, from), cx)
            });
            let gdp_moe = children.ask(gdp_moe)?;
            let attn_moe = cx.field("attn_moe", "", |cx| {
                placed(attn_moe, |_, cx| AttnMoeLayer::<X>::load(cx, from), cx)
            });
            let attn_moe = children.ask(attn_moe)?;
            let ffn = cx.field("ffn", "", |cx| {
                placed(ffn, |_, cx| FfnLayer::<X>::load(cx, from), cx)
            });
            let ffn = children.ask(ffn)?;
            let layers = children.node(gdp.zip(gdp_moe).zip(attn_moe).zip(ffn))?;
            let (((gdp, gdp_moe), attn_moe), ffn) = layers;
            Ok(Self {
                gdp,
                gdp_moe,
                attn_moe,
                ffn,
            })
        })
    }
}

/// Each layer written in place under its sublayer number.
impl<'t, 's, X: Memory> Load<(&'t mut Sublayers<X>, &'s Checkpoint)> for &'t mut Sublayers<X>
where
    for<'u> &'u mut GdpLayer<X>: Load<(&'u mut GdpLayer<X>, &'s Checkpoint)>,
    for<'u> &'u mut GdpMoeLayer<X>: Load<(&'u mut GdpMoeLayer<X>, &'s Checkpoint)>,
    for<'u> &'u mut AttnMoeLayer<X>: Load<(&'u mut AttnMoeLayer<X>, &'s Checkpoint)>,
    for<'u> &'u mut FfnLayer<X>: Load<(&'u mut FfnLayer<X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Sublayers<X>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        let (gdp, gdp_moe, attn_moe, ffn) = Sublayers::<X>::POSITIONS;
        context.checkpoint(from, |cx| {
            cx.field("gdp", "", |cx| {
                into.gdp
                    .iter_mut()
                    .zip(gdp)
                    .enumerate()
                    .try_for_each(|(k, (layer, at))| {
                        cx.field(&k.to_string(), &at.to_string(), |cx| {
                            <&mut GdpLayer<X> as Load<_>>::load(cx, (layer, from)).map(drop)
                        })
                    })
            })?;
            cx.field("gdp_moe", "", |cx| {
                into.gdp_moe
                    .iter_mut()
                    .zip(gdp_moe)
                    .enumerate()
                    .try_for_each(|(k, (layer, at))| {
                        cx.field(&k.to_string(), &at.to_string(), |cx| {
                            <&mut GdpMoeLayer<X> as Load<_>>::load(cx, (layer, from)).map(drop)
                        })
                    })
            })?;
            cx.field("attn_moe", "", |cx| {
                into.attn_moe
                    .iter_mut()
                    .zip(attn_moe)
                    .enumerate()
                    .try_for_each(|(k, (layer, at))| {
                        cx.field(&k.to_string(), &at.to_string(), |cx| {
                            <&mut AttnMoeLayer<X> as Load<_>>::load(cx, (layer, from)).map(drop)
                        })
                    })
            })?;
            cx.field("ffn", "", |cx| {
                into.ffn
                    .iter_mut()
                    .zip(ffn)
                    .enumerate()
                    .try_for_each(|(k, (layer, at))| {
                        cx.field(&k.to_string(), &at.to_string(), |cx| {
                            <&mut FfnLayer<X> as Load<_>>::load(cx, (layer, from)).map(drop)
                        })
                    })
            })
        })?;
        Ok(into)
    }
}

/// A GDP layer: the gated delta-product mixer and its read/write of the residual streams.
#[derive(Load)]
pub struct GdpLayer<X: Memory = Hbm> {
    pub attention: Gdp<X>,
    pub attention_norm: Vector<X, Hidden>,
    pub attention_connection: Connection<X>,
}

/// A GDP layer followed by a latent MoE: the mixer, its connection, then the MoE flattened under
/// the same sublayer number.
#[derive(Load)]
pub struct GdpMoeLayer<X: Memory = Hbm> {
    pub attention: Gdp<X>,
    pub attention_norm: Vector<X, Hidden>,
    pub attention_connection: Connection<X>,
    pub gate: Linear<X, ExpertCount, Hidden>,
    pub router_biases: X::Tensor<f32, m![1], m![ExpertCount]>,
    pub routed_expert_down_proj: Linear<X, Latent, Hidden>,
    pub routed_expert_norm: Vector<X, Latent>,
    pub routed_expert_up_proj: Linear<X, Hidden, Latent>,
    pub shared_experts: SharedExpert<X>,
    pub experts: [Mxfp4Expert<X>; EXPERTS],
    pub shortcut_moe_pre_norm: Vector<X, Hidden>,
    pub shortcut_moe_reader: Reader<X>,
    pub ffn_norm: Vector<X, Hidden>,
    pub ffn_connection: Connection<X>,
}

/// A sparse attention layer followed by a latent MoE.
#[derive(Load)]
pub struct AttnMoeLayer<X: Memory = Hbm> {
    pub attention: Mqa<X>,
    pub attention_norm: Vector<X, Hidden>,
    pub attention_connection: Connection<X>,
    pub gate: Linear<X, ExpertCount, Hidden>,
    pub router_biases: X::Tensor<f32, m![1], m![ExpertCount]>,
    pub routed_expert_down_proj: Linear<X, Latent, Hidden>,
    pub routed_expert_norm: Vector<X, Latent>,
    pub routed_expert_up_proj: Linear<X, Hidden, Latent>,
    pub shared_experts: SharedExpert<X>,
    pub experts: [Mxfp4Expert<X>; EXPERTS],
    pub shortcut_moe_pre_norm: Vector<X, Hidden>,
    pub shortcut_moe_reader: Reader<X>,
    pub ffn_norm: Vector<X, Hidden>,
    pub ffn_connection: Connection<X>,
}

/// A dense FFN layer: the FFN and its read/write of the residual streams.
#[derive(Load)]
pub struct FfnLayer<X: Memory = Hbm> {
    pub ffn: Ffn<X>,
    pub ffn_norm: Vector<X, Hidden>,
    pub ffn_connection: Connection<X>,
}

/// Gated delta-product: 24 heads of qk 128 and v 64, three Householder steps, a 4-tap causal
/// convolution over q, k and v, and a gated RMSNorm of the value width before the output
/// projection.
#[derive(Load)]
pub struct Gdp<X: Memory = Hbm> {
    pub wq: Linear<X, GdpQ, Hidden>,
    pub wk: Linear<X, GdpK, Hidden>,
    pub wv: Linear<X, GdpV, Hidden>,
    pub wo_gate: Linear<X, GdpOut, Hidden>,
    pub wo: Linear<X, Hidden, GdpOut>,
    pub w_decay: Linear<X, GdpHeads, Hidden>,
    pub w_beta: Linear<X, GdpBetas, Hidden>,
    pub q_conv1d: Conv<X, GdpQ>,
    pub k_conv1d: Conv<X, GdpK>,
    pub v_conv1d: Conv<X, GdpV>,
    pub decay: Decay<X>,
    pub o_norm: Vector<X, GdpOut>,
}

/// Sparse attention: MQA of 16 query heads and one KV head of 256, NoPE, with the sparse indexer.
#[derive(Load)]
pub struct Mqa<X: Memory = Hbm> {
    pub wq: Mxfp8Linear<X, Queries, Hidden, Hidden32>,
    pub wk: Mxfp8Linear<X, KvWidth, Hidden, Hidden32>,
    pub wv: Mxfp8Linear<X, KvWidth, Hidden, Hidden32>,
    pub wo: Mxfp8Linear<X, Hidden, Queries, Queries32>,
    pub indexer: Indexer<X>,
}

/// The sparse indexer: 4 query heads and one key head of 128, each LayerNormed, scored into the
/// top-2048 selection.
#[derive(Load)]
pub struct Indexer<X: Memory = Hbm> {
    pub wq_b: Mxfp8Linear<X, IndexQueries, Hidden, Hidden32>,
    pub wk: Linear<X, IndexDim, Hidden>,
    pub weights_proj: Linear<X, IndexHeads, Hidden>,
    pub q_input_norm: Norm<X, Hidden>,
    pub k_norm: Norm<X, IndexDim>,
}

/// The decay of the gated delta rule: a log decay and its bias, one per head.
#[derive(Load)]
pub struct Decay<X: Memory = Hbm> {
    #[load(rename = "A_log")]
    pub a_log: X::Tensor<bf16, m![1], m![GdpHeads]>,
    pub dt_bias: X::Tensor<bf16, m![1], m![GdpHeads]>,
}

/// A depthwise causal convolution: one 4-tap filter a channel, stored [channels, taps].
#[derive(Load)]
pub struct Conv<X: Memory, C: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![C, Taps]>,
}

/// The latent MoE's shared expert: one MXFP8-wide up and down projection.
#[derive(Load)]
pub struct SharedExpert<X: Memory = Hbm> {
    pub w1: Mxfp8Linear<X, ExpertWidth, Hidden, Hidden32>,
    pub w2: Mxfp8Linear<X, Hidden, ExpertWidth, ExpertWidth32>,
}

/// One routed expert: a packed MXFP4 up and down projection through the latent.
#[derive(Load)]
pub struct Mxfp4Expert<X: Memory = Hbm> {
    pub w1: Mxfp4<X, ExpertWidth, Latent2, Latent32>,
    pub w2: Mxfp4<X, Latent, ExpertWidth2, ExpertWidth32>,
}

/// The dense FFN's block; the checkpoint nests the FFN under its own name (`ffn.ffn.w1`).
#[derive(Load)]
pub struct Ffn<X: Memory = Hbm> {
    pub ffn: DenseFfn<X>,
}

/// The dense FFN: an MXFP8-wide up and down projection of the hidden width.
#[derive(Load)]
pub struct DenseFfn<X: Memory = Hbm> {
    pub w1: Mxfp8Linear<X, FfnWidth, Hidden, Hidden32>,
    pub w2: Mxfp8Linear<X, Hidden, FfnWidth, FfnWidth32>,
}

/// A read of the three residual streams: one logit a stream.
#[derive(Load)]
pub struct Reader<X: Memory = Hbm> {
    pub read_logit: X::Tensor<bf16, m![1], m![Streams]>,
}

/// A read/write of the three residual streams.
#[derive(Load)]
pub struct Connection<X: Memory = Hbm> {
    pub reader: Reader<X>,
    pub writer: Writer<X>,
}

/// The write of a block's update into the streams.
#[derive(Load)]
pub struct Writer<X: Memory = Hbm> {
    pub write_logit: X::Tensor<bf16, m![1], m![Streams]>,
    pub discount: Discount<X>,
}

/// The write's discount: one retention logit a stream.
#[derive(Load)]
pub struct Discount<X: Memory = Hbm> {
    pub retention_logit: X::Tensor<bf16, m![1], m![Streams]>,
}

/// A BF16 matrix in [out, in] order.
#[derive(Load)]
pub struct Linear<X: Memory, O: AxisName, I: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![O, I]>,
}

/// A BF16 matrix trained with MXFP8 fake quantization, served as BF16: the weight in [out, in]
/// order and one FP32 scale per row and 32 inputs, [out, in / 32].
#[derive(Load)]
pub struct Mxfp8Linear<X: Memory, O: AxisName, I: AxisName, S: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![O, I]>,
    pub qscale_weight: X::Tensor<f32, m![1], m![O, S]>,
}

/// A packed MXFP4 matrix: two E2M1 values a byte, [out, in / 2], and one E8M0 scale per row and 32
/// contracted inputs, [out, in / 32].
#[derive(Load)]
pub struct Mxfp4<X: Memory, O: AxisName, H: AxisName, Q: AxisName> {
    pub weight: X::Tensor<u8, m![1], m![O, H]>,
    pub weight_scale: X::Tensor<u8, m![1], m![O, Q]>,
}

/// A BF16 norm or gain vector.
#[derive(Load)]
pub struct Vector<X: Memory, W: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![W]>,
}

/// A LayerNorm: a BF16 weight and bias.
#[derive(Load)]
pub struct Norm<X: Memory, W: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![W]>,
    pub bias: X::Tensor<bf16, m![1], m![W]>,
}

/// The sublayers of each collection, from `PATTERN`.
pub const GDP_LAYERS: usize = 12;
pub const GDP_MOE_LAYERS: usize = 20;
pub const ATTN_MOE_LAYERS: usize = 8;
pub const FFN_LAYERS: usize = 4;
/// The routed experts of every MoE sublayer.
pub const EXPERTS: usize = 512;
/// The trunk's `hybrid_layer_pattern`: `M` a GDP mixer, `*` a sparse attention mixer, `E` a MoE on
/// the mixer before it, `-` a dense FFN.
pub const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

axes![
    Hidden = 3072,
    Vocabulary = 262_144,
    ExpertCount = 512,
    Latent = 768,
    ExpertWidth = 4096,
    FfnWidth = 12_288,
    Queries = 4096,
    KvWidth = 256,
    IndexQueries = 512,
    IndexDim = 128,
    IndexHeads = 4,
    GdpQ = 3072,
    GdpK = 9216,
    GdpV = 4608,
    GdpOut = 1536,
    GdpHeads = 24,
    GdpBetas = 72,
    Taps = 4,
    Streams = 3,
    Hidden32 = 96,
    Queries32 = 128,
    ExpertWidth32 = 128,
    FfnWidth32 = 384,
    Latent2 = 384,
    ExpertWidth2 = 2048,
    Latent32 = 24
];

/// A published NemoChonk (Mistral 5) checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

impl Family for Size<"Nano-95B-A7B"> {
    type Hf = serde_json::Value;

    fn parse(document: &serde_json::Value) -> io::Result<Self> {
        Self::try_from(document.clone())
    }
}

/// A config is of the size when it declares every value the size fixes and none of the features
/// this composition does not serve.
impl TryFrom<serde_json::Value> for Size<"Nano-95B-A7B"> {
    type Error = io::Error;

    fn try_from(config: serde_json::Value) -> io::Result<Self> {
        check(&config)?;
        Ok(Size)
    }
}

/// `N` layers, layer `k` read by `read(k)` under the checkpoint segment `positions[k]` and the tree
/// segment `k`, absent names reported together.
fn placed<L, const N: usize>(
    positions: [usize; N],
    mut read: impl FnMut(usize, &mut Context<'_>) -> Result<L, LoadError>,
    context: &mut Context<'_>,
) -> Result<[L; N], LoadError> {
    let mut children = Children::default();
    let built = positions
        .into_iter()
        .enumerate()
        .map(|(index, position)| {
            let layer = |cx: &mut Context<'_>| read(index, cx);
            children.ask(context.field(&index.to_string(), &position.to_string(), layer))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let built = children.node(built.into_iter().collect::<Option<Vec<L>>>())?;
    Ok(built.try_into().ok().expect("one layer per position"))
}

/// The four collections' checkpoint sublayer numbers, from the pattern. A mixer character `M` or
/// `*` starts a block at its own index; `-` is a dense FFN at its own index; `E` adds the MoE to
/// the mixer before it, its own index holding no tensors.
const fn positions<const G: usize, const GM: usize, const AM: usize, const F: usize>(
    pattern: &str,
) -> ([usize; G], [usize; GM], [usize; AM], [usize; F]) {
    let bytes = pattern.as_bytes();
    let mut gdp = [0usize; G];
    let mut gdp_moe = [0usize; GM];
    let mut attn_moe = [0usize; AM];
    let mut ffn = [0usize; F];
    let (mut ng, mut ngm, mut nam, mut nf) = (0usize, 0usize, 0usize, 0usize);
    let mut cur = usize::MAX;
    let mut kind = 0u8;
    let mut moe = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'M' | b'*' => {
                if cur != usize::MAX {
                    close(cur, kind, moe, &mut gdp, &mut ng, &mut gdp_moe, &mut ngm, &mut attn_moe, &mut nam);
                }
                cur = i;
                kind = bytes[i];
                moe = false;
            }
            b'-' => {
                if cur != usize::MAX {
                    close(cur, kind, moe, &mut gdp, &mut ng, &mut gdp_moe, &mut ngm, &mut attn_moe, &mut nam);
                }
                ffn[nf] = i;
                nf += 1;
                cur = usize::MAX;
                kind = 0;
                moe = false;
            }
            b'E' => moe = true,
            _ => {}
        }
        i += 1;
    }
    if cur != usize::MAX {
        close(cur, kind, moe, &mut gdp, &mut ng, &mut gdp_moe, &mut ngm, &mut attn_moe, &mut nam);
    }
    (gdp, gdp_moe, attn_moe, ffn)
}

/// The closed mixer `at` joins its collection: a GDP one, or the MoE one, or the attention MoE one.
#[allow(clippy::too_many_arguments)]
const fn close(
    at: usize,
    kind: u8,
    moe: bool,
    gdp: &mut [usize],
    ng: &mut usize,
    gdp_moe: &mut [usize],
    ngm: &mut usize,
    attn_moe: &mut [usize],
    nam: &mut usize,
) {
    if kind == b'M' {
        if moe {
            gdp_moe[*ngm] = at;
            *ngm += 1;
        } else {
            gdp[*ng] = at;
            *ng += 1;
        }
    } else if moe {
        attn_moe[*nam] = at;
        *nam += 1;
    }
}

/// The value at a dotted key of the config.
fn value_at<'a>(config: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    let mut current = config;
    for part in key.split('.') {
        current = current.as_object()?.get(part)?;
    }
    Some(current)
}

fn mismatch(key: &str, declared: Option<&serde_json::Value>, held: impl ToString) -> io::Error {
    let declared = declared.map_or("absent".to_owned(), ToString::to_string);
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{key}: {declared}, the size Nano-95B-A7B holds {}", held.to_string()),
    )
}

fn expect_int(config: &serde_json::Value, key: &str, held: usize) -> io::Result<()> {
    let declared = value_at(config, key);
    if declared.and_then(|v| v.as_u64()).is_some_and(|n| n == held as u64) {
        Ok(())
    } else {
        Err(mismatch(key, declared, held))
    }
}

fn expect_float(config: &serde_json::Value, key: &str, held: f64) -> io::Result<()> {
    let declared = value_at(config, key);
    if declared.and_then(|v| v.as_f64()).is_some_and(|n| n == held) {
        Ok(())
    } else {
        Err(mismatch(key, declared, held))
    }
}

fn expect_bool(config: &serde_json::Value, key: &str, held: bool) -> io::Result<()> {
    let declared = value_at(config, key);
    if declared.and_then(|v| v.as_bool()) == Some(held) {
        Ok(())
    } else {
        Err(mismatch(key, declared, held))
    }
}

fn expect_str(config: &serde_json::Value, key: &str, held: &str) -> io::Result<()> {
    let declared = value_at(config, key);
    if declared.and_then(|v| v.as_str()) == Some(held) {
        Ok(())
    } else {
        Err(mismatch(key, declared, held))
    }
}

fn expect_unset(config: &serde_json::Value, key: &str, reason: &str) -> io::Result<()> {
    if value_at(config, key).is_some_and(|v| !v.is_null()) {
        Err(io::Error::new(io::ErrorKind::Unsupported, reason.to_owned()))
    } else {
        Ok(())
    }
}

/// Every value the size Nano-95B-A7B fixes, then the features it does not serve.
fn check(config: &serde_json::Value) -> io::Result<()> {
    expect_int(config, "dim", 3072)?;
    expect_int(config, "n_layers", 72)?;
    expect_int(config, "head_dim", 256)?;
    expect_int(config, "hidden_dim", 12288)?;
    expect_int(config, "n_heads", 16)?;
    expect_int(config, "n_kv_heads", 1)?;
    expect_int(config, "vocab_size", 262144)?;
    expect_float(config, "norm_eps", 1e-5)?;
    expect_bool(config, "tied_embeddings", false)?;
    expect_str(config, "nope", "nope")?;
    expect_str(config, "hybrid_layer_pattern", PATTERN)?;
    expect_str(config, "ffn_type", "squared_relu")?;
    expect_float(config, "squared_relu_tanh_clamp_scale", 16.0)?;
    expect_int(config, "dsa.topk", 2048)?;
    expect_int(config, "dsa.n_heads", 4)?;
    expect_int(config, "dsa.head_dim", 128)?;
    expect_int(config, "dsa.rope_head_dim", 0)?;
    expect_int(config, "moe.num_experts", 512)?;
    expect_int(config, "moe.num_experts_per_tok", 10)?;
    expect_int(config, "moe.expert_hidden_dim", 4096)?;
    expect_int(config, "moe.expert_latent_dim", 768)?;
    expect_int(config, "moe.num_shared_experts", 1)?;
    expect_float(config, "moe.routed_scale", 3.16)?;
    expect_str(config, "moe.renorm_strategy", "NORMALIZED_SIGMOID")?;
    expect_str(config, "moe.router_bias_space", "score")?;
    expect_int(config, "moe.num_expert_groups", 1)?;
    expect_bool(config, "moe.shortcut_moe_pos1", true)?;
    expect_int(config, "gdp.n_qk_heads", 24)?;
    expect_int(config, "gdp.n_v_heads", 24)?;
    expect_int(config, "gdp.qk_head_dim", 128)?;
    expect_int(config, "gdp.v_head_dim", 64)?;
    expect_int(config, "gdp.conv_kernel_size", 4)?;
    expect_int(config, "gdp.num_householder", 3)?;
    expect_str(config, "gdp.output_gate", "mamba2")?;
    expect_int(config, "residual.wide_residual.num_residuals", 3)?;
    expect_float(config, "residual.wide_residual.retention.max_forget", 0.1)?;
    expect_unset(config, "yarn", "yarn: this composition serves no rotary scaling")?;
    expect_unset(
        config,
        "kv_sharing",
        "kv_sharing: this composition serves no KV sharing",
    )?;
    expect_unset(
        config,
        "q_lora_rank",
        "q_lora_rank: this composition serves no Q LoRA",
    )?;
    expect_unset(
        config,
        "gdp.decay.lower_bound",
        "gdp.decay.lower_bound: this composition serves no decay lower bound",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::Shapes;

    /// The published checkpoint's tensor headers (60,861 tensors, values absent) and its
    /// `params.json`; `NEMOCHONK_HEADERS` names another folder of them.
    fn headers() -> Option<std::path::PathBuf> {
        let folder = std::env::var("NEMOCHONK_HEADERS")
            .unwrap_or_else(|_| "/mnt/data/models/nemochonk-nano-headers".into());
        let folder = std::path::PathBuf::from(folder);
        folder.join("params.json").exists().then_some(folder)
    }

    /// Every text tensor of the published checkpoint is read by the tree, with its dtype and
    /// shape, and every other name is one the tree ignores: a strict load of the headers alone.
    #[test]
    fn loads_the_published_headers_strictly() {
        let Some(folder) = headers() else {
            eprintln!("no NemoChonk headers here: skipped");
            return;
        };
        // `declared` reads `config.json`; the consolidated format names it `params.json`.
        let view = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                std::os::unix::fs::symlink(&path, view.path().join(path.file_name().unwrap()))
                    .unwrap();
            }
        }
        std::fs::copy(folder.join("params.json"), view.path().join("config.json")).unwrap();
        let declared = Checkpoint::declared(view.path()).unwrap();
        Size::<"Nano-95B-A7B">::try_from(declared.config().clone()).unwrap();
        let loaded = <Weights<Shapes> as Load<_>>::load(&mut Context::new(None), &declared);
        if let Err(error) = loaded {
            panic!("strict load of the headers: {error}");
        }
    }

    /// The sublayer numbers the pattern gives each collection, as the checkpoint stores them.
    #[test]
    fn positions_match_the_checkpoint() {
        let (gdp, gdp_moe, attn_moe, ffn) = Sublayers::<Shapes>::POSITIONS;
        assert_eq!(gdp, [0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70]);
        assert_eq!(
            gdp_moe,
            [7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66]
        );
        assert_eq!(attn_moe, [5, 12, 21, 30, 39, 48, 57, 64]);
        assert_eq!(ffn, [1, 3, 69, 71]);
    }
}
