//! Qwen4 MoE, by published size: a size's constants are what its checkpoints declare, and its
//! [`Config`] refuses a value the size does not hold or a feature this composition does not serve.
//!
//! Spike (innergate, 2026-12-10): the weight tree and the config check only; no kernel runs yet.
//! Ported knowledge from our Flash-Next vISA engine (`furiosa/visa` in innergate/kernels).
//!
//! - 40 layers: 10 periods of three gated delta-net (GDN) layers and one attention layer, each
//!   layer followed by a sparse MoE (256 experts, top 8, one gated shared expert).
//! - The residual is four hyper-connection streams of the hidden width (8192 = 4 x 2048): every
//!   mixer and MoE reads its input through a low-rank (256) gated read and writes back through
//!   `block_inject_weight`; `hyper_connection_mixer` reads the final rows (no `norm` tensor).
//! - Attention is Qwen Sparse Attention: dense up to the indexer budget (2048 tokens), then each
//!   query attends to its top 512 four-token blocks chosen by an MQA indexer (4 query heads, one
//!   key head of 128). Its `q_proj` is twice the query width: the sigmoid output gate rides in it.
//! - Layer 1 adds the n-gram embedding (PLE): 128 shards of 1,250,028 x 128 E4M3 rows (20.5 GB),
//!   gathered on the host by each token's bigram/trigram hashes, then projected on the device.
//!   The table and its hash constants stay out of this tree (`ple_embedding` is ignored).
//! - Routed experts are block-scaled E4M3 (128 x 128 blocks, FP32 `weight_scale_inv`); every other
//!   projection is BF16.
//! - Text only: the vision tower (`model.visual`) and the MTP layer (`mtp`) are ignored for now.

use crate::load::{Checkpoint, Load, LoadError};
use crate::models::{Class, Family, Implements};
use crate::{Branch, Interleave};
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

/// Source: the Hugging Face checkpoint `Qwen/Qwen4-35B-A3B-FP8` at
/// `96ea0a8503cae69ab63ba4710bce595e50d2998e` (config.json, safetensors headers); the reference
/// modeling code is Transformers' `qwen4_moe`.
#[derive(Load)]
#[load(
    ignore = "model.visual",
    ignore = "mtp",
    ignore = "model.language_model.layers.1.ple.ple_embedding"
)]
pub struct Weights<X: Memory = Hbm> {
    #[load(rename = "model.language_model")]
    pub model: Text<X>,
    pub lm_head: Linear<X, Vocabulary, Hidden>,
}

/// The tree is the served type of `Qwen4MoeForConditionalGeneration`: its text model, at one size.
impl<X: Memory> Implements for Weights<X> {
    const SIZE: &'static str = "35B-A3B";
    const CLASS: Class = Class {
        family: "qwen4_moe",
        name: "ForConditionalGeneration",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Size::<"35B-A3B">::parse(source.config()).map_err(|error| {
            let name = "config.json".into();
            let reason = error.to_string();
            match error.kind() {
                io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                _ => LoadError::InvalidData { name, reason },
            }
        })?;
        Ok("")
    }
}

/// The language model: embedding, the 40 layers, the n-gram injection of layer 1 and the final
/// hyper-connection read.
#[derive(Load)]
pub struct Text<X: Memory = Hbm> {
    pub embed_tokens: Linear<X, Vocabulary, Hidden>,
    pub layers: Interleave<([AttentionLayer<X>; ATTENTION], [DeltaLayer<X>; DELTA]), ORDER>,
    #[load(rename = "layers.1.ple")]
    pub ple: Ple<X>,
    pub hyper_connection_mixer: Mixer<X>,
}

/// A GDN layer: hyper-connection read, delta-net mixer, write; hyper-connection read, MoE, write.
#[derive(Load)]
pub struct DeltaLayer<X: Memory = Hbm> {
    pub attn_hyper_connection: Connection<X>,
    pub linear_attn: DeltaNet<X>,
    pub mlp_hyper_connection: Connection<X>,
    pub mlp: Moe<X>,
}

/// An attention layer: hyper-connection read, sparse attention, write; read, MoE, write.
#[derive(Load)]
pub struct AttentionLayer<X: Memory = Hbm> {
    pub attn_hyper_connection: Connection<X>,
    pub self_attn: SelfAttention<X>,
    pub mlp_hyper_connection: Connection<X>,
    pub mlp: Moe<X>,
}

/// One hyper-connection: RMSNorm over the four streams, the gated low-rank read and the write.
#[derive(Load)]
pub struct Connection<X: Memory = Hbm> {
    pub hc_norm: Vector<X, Streams>,
    pub input_mix_weight_down: Linear<X, Rank, Streams>,
    pub input_mix_weight_up: Linear<X, Streams, Rank>,
    pub block_inject_weight: Linear<X, StreamCount, Streams>,
}

/// The final read of the streams; no inject.
#[derive(Load)]
pub struct Mixer<X: Memory = Hbm> {
    pub hc_norm: Vector<X, Streams>,
    pub input_mix_weight_down: Linear<X, Rank, Streams>,
    pub input_mix_weight_up: Linear<X, Streams, Rank>,
}

/// Gated delta-net: 16 key heads and 32 value heads of 128, a 4-tap causal convolution over q, k
/// and v, a gated RMSNorm of 128 before the output projection.
#[derive(Load)]
pub struct DeltaNet<X: Memory = Hbm> {
    pub in_proj_qkv: Linear<X, DeltaQkv, Hidden>,
    pub in_proj_z: Linear<X, DeltaValues, Hidden>,
    pub in_proj_a: Linear<X, DeltaHeads, Hidden>,
    pub in_proj_b: Linear<X, DeltaHeads, Hidden>,
    pub conv1d: Convolution<X, DeltaQkv>,
    #[load(rename = "A_log")]
    pub a_log: X::Tensor<bf16, m![1], m![DeltaHeads]>,
    pub dt_bias: X::Tensor<bf16, m![1], m![DeltaHeads]>,
    pub norm: Vector<X, HeadDim128>,
    pub out_proj: Linear<X, Hidden, DeltaValues>,
}

/// Gated attention (16 query heads, 2 KV heads of 256, q/k head norms) with the QSA indexer.
#[derive(Load)]
pub struct SelfAttention<X: Memory = Hbm> {
    /// Queries and their sigmoid output gate, interleaved as the checkpoint stores them.
    pub q_proj: Linear<X, QueryGate, Hidden>,
    pub k_proj: Linear<X, KvWidth, Hidden>,
    pub v_proj: Linear<X, KvWidth, Hidden>,
    pub q_norm: Vector<X, HeadDim256>,
    pub k_norm: Vector<X, HeadDim256>,
    pub o_proj: Linear<X, Hidden, QueryWidth>,
    pub indexer: Indexer<X>,
}

/// The QSA indexer: 4 query heads and one key head of 128 from one projection, each normalized.
#[derive(Load)]
pub struct Indexer<X: Memory = Hbm> {
    pub index_qk_proj: Linear<X, IndexWidth, Hidden>,
    pub q_layernorm: Vector<X, HeadDim128>,
    pub k_layernorm: Vector<X, HeadDim128>,
}

/// The sparse MoE: router, 256 block-FP8 SwiGLU experts, a BF16 shared expert and its gate.
#[derive(Load)]
pub struct Moe<X: Memory = Hbm> {
    pub gate: Linear<X, ExpertCount, Hidden>,
    pub experts: [Expert<X>; EXPERTS],
    pub shared_expert: SharedExpert<X>,
    pub shared_expert_gate: Linear<X, Single, Hidden>,
}

#[derive(Load)]
pub struct Expert<X: Memory = Hbm> {
    pub gate_proj: BlockFp8<X, ExpertWidth, Hidden, ExpertBlocks, HiddenBlocks>,
    pub up_proj: BlockFp8<X, ExpertWidth, Hidden, ExpertBlocks, HiddenBlocks>,
    pub down_proj: BlockFp8<X, Hidden, ExpertWidth, HiddenBlocks, ExpertBlocks>,
}

#[derive(Load)]
pub struct SharedExpert<X: Memory = Hbm> {
    pub gate_proj: Linear<X, ExpertWidth, Hidden>,
    pub up_proj: Linear<X, ExpertWidth, Hidden>,
    pub down_proj: Linear<X, Hidden, ExpertWidth>,
}

/// The n-gram injection's device part: key/value projections of the gathered rows, the norms and
/// the 4-tap causal convolution. The gathered rows come from the host.
#[derive(Load)]
pub struct Ple<X: Memory = Hbm> {
    pub key_proj: Linear<X, Streams, Hidden>,
    /// [2048, 2048]: a mapping cannot name one axis twice, so the output axis is its own.
    pub value_proj: Linear<X, PleValue, Hidden>,
    pub norm_query: Vector<X, Streams>,
    pub norm_key: Vector<X, Streams>,
    pub norm_conv: Vector<X, Streams>,
    pub conv1d: Convolution<X, Streams>,
}

/// A BF16 matrix in [out, in] order.
#[derive(Load)]
pub struct Linear<X: Memory, O: AxisName, I: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![O, I]>,
}

/// An E4M3 matrix in [out, in] order with one FP32 scale per 128 x 128 block.
#[derive(Load)]
pub struct BlockFp8<X: Memory, O: AxisName, I: AxisName, BO: AxisName, BI: AxisName> {
    pub weight: X::Tensor<f8e4m3, m![1], m![O, I]>,
    pub weight_scale_inv: X::Tensor<f32, m![1], m![BO, BI]>,
}

/// A BF16 norm or gain vector.
#[derive(Load)]
pub struct Vector<X: Memory, W: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![W]>,
}

/// A depthwise causal convolution: one 4-tap filter a channel, stored [channels, 1, taps].
#[derive(Load)]
pub struct Convolution<X: Memory, C: AxisName> {
    pub weight: X::Tensor<bf16, m![1], m![C, Single, Taps]>,
}

pub const LAYERS: usize = 40;
pub const ATTENTION: usize = 10;
pub const DELTA: usize = 30;
pub const EXPERTS: usize = 256;
pub const SELECTED: usize = 8;
/// The checkpoint's `full_attention_interval`: layers 3, 7, .., 39 attend.
pub const INTERVAL: usize = 4;
pub const EPSILON: f64 = 1e-6;
/// The QSA indexer's budget in tokens: dense attention up to this many, sparse beyond.
pub const INDEX_BUDGET: usize = 2048;

/// Attention at every fourth layer, the delta net elsewhere, in checkpoint order.
pub const ORDER: &[Branch] = &{
    let mut order = [Branch::Second; LAYERS];
    let mut at = INTERVAL - 1;
    while at < LAYERS {
        order[at] = Branch::First;
        at += INTERVAL;
    }
    order
};

axes![
    Hidden = 2048,
    PleValue = 2048,
    Streams = 8192,
    StreamCount = 4,
    Rank = 256,
    Single = 1,
    Taps = 4,
    DeltaQkv = 8192,
    DeltaValues = 4096,
    DeltaHeads = 32,
    HeadDim128 = 128,
    HeadDim256 = 256,
    QueryGate = 8192,
    QueryWidth = 4096,
    KvWidth = 512,
    IndexWidth = 640,
    ExpertCount = 256,
    ExpertWidth = 512,
    ExpertBlocks = 4,
    HiddenBlocks = 16,
    Vocabulary = 248_320
];

/// A published Qwen4 MoE checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// What a Qwen4 MoE checkpoint's config declares: the text model's values, and the quantization.
#[derive(Deserialize)]
pub struct Config {
    text_config: TextConfig,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    quantization_config: Option<Quantization>,
}

#[derive(Deserialize)]
struct Quantization {
    quant_method: String,
    #[serde(default)]
    weight_block_size: Option<Vec<usize>>,
    #[serde(default)]
    activation_scheme: Option<String>,
}

#[derive(Deserialize)]
struct TextConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    full_attention_interval: usize,
    layer_types: Vec<String>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_compress_ratio: usize,
    indexer_budget: usize,
    ple_layer_ids: Vec<usize>,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    output_gate_type: Option<String>,
}

impl Family for Size<"35B-A3B"> {
    type Hf = Config;
}

/// A config is of the size when it declares every value the size fixes, the layer order, block-FP8
/// experts, and none of the features this composition does not serve.
impl TryFrom<Config> for Size<"35B-A3B"> {
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
        let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason.to_owned());
        let text = &config.text_config;
        let fixed = [
            ("hidden_size", text.hidden_size, Hidden::SIZE),
            ("num_hidden_layers", text.num_hidden_layers, LAYERS),
            ("full_attention_interval", text.full_attention_interval, INTERVAL),
            ("num_attention_heads", text.num_attention_heads, 16),
            ("num_key_value_heads", text.num_key_value_heads, 2),
            ("head_dim", text.head_dim, HeadDim256::SIZE),
            ("linear_num_key_heads", text.linear_num_key_heads, 16),
            ("linear_num_value_heads", text.linear_num_value_heads, DeltaHeads::SIZE),
            ("linear_key_head_dim", text.linear_key_head_dim, HeadDim128::SIZE),
            ("linear_value_head_dim", text.linear_value_head_dim, HeadDim128::SIZE),
            ("linear_conv_kernel_dim", text.linear_conv_kernel_dim, Taps::SIZE),
            ("num_experts", text.num_experts, EXPERTS),
            ("num_experts_per_tok", text.num_experts_per_tok, SELECTED),
            ("moe_intermediate_size", text.moe_intermediate_size, ExpertWidth::SIZE),
            (
                "shared_expert_intermediate_size",
                text.shared_expert_intermediate_size,
                ExpertWidth::SIZE,
            ),
            ("hc_count", text.hc_count, StreamCount::SIZE),
            ("hc_lowrank", text.hc_lowrank, Rank::SIZE),
            ("indexer_n_heads", text.indexer_n_heads, 4),
            ("indexer_kv_heads", text.indexer_kv_heads, 1),
            ("indexer_head_dim", text.indexer_head_dim, HeadDim128::SIZE),
            ("indexer_compress_ratio", text.indexer_compress_ratio, 4),
            ("indexer_budget", text.indexer_budget, INDEX_BUDGET),
            ("ple_conv_kernel_size", text.ple_conv_kernel_size, Taps::SIZE),
            ("ngram_size", text.ngram_size, 3),
        ];
        if let Some((key, declared, held)) = fixed.into_iter().find(|(_, d, h)| d != h) {
            return Err(invalid(format!(
                "text_config.{key}: {declared}, the size 35B-A3B holds {held}"
            )));
        }
        let order: Vec<Branch> = (text.layer_types.iter())
            .map(|kind| match kind.as_str() {
                "full_attention" => Branch::First,
                _ => Branch::Second,
            })
            .collect();
        if order.as_slice() != ORDER
            || text.layer_types.iter().any(|kind| {
                !matches!(kind.as_str(), "full_attention" | "linear_attention")
            })
        {
            return Err(invalid(
                "text_config.layer_types: another order than three linear, one full".into(),
            ));
        }
        if text.ple_layer_ids != [2] {
            return Err(invalid(format!(
                "text_config.ple_layer_ids: {:?}, the size injects n-grams at [2]",
                text.ple_layer_ids
            )));
        }
        if !(1..=Vocabulary::SIZE).contains(&text.vocab_size) {
            return Err(invalid(format!(
                "text_config.vocab_size: {}, the size compiles {} rows",
                text.vocab_size,
                Vocabulary::SIZE
            )));
        }
        if (text.rms_norm_eps as f32) != (EPSILON as f32) {
            return Err(invalid(format!(
                "text_config.rms_norm_eps: {}, another than the size's",
                text.rms_norm_eps
            )));
        }
        if config.tie_word_embeddings {
            return Err(invalid("tie_word_embeddings: the size holds its own head".into()));
        }
        let quantized = config.quantization_config.as_ref().is_some_and(|q| {
            q.quant_method == "fp8"
                && q.weight_block_size.as_deref() == Some(&[128, 128])
                && q.activation_scheme.as_deref().is_none_or(|s| s == "dynamic")
        });
        if !quantized {
            return Err(unsupported(
                "quantization_config: the size serves block-FP8 (128 x 128) experts only",
            ));
        }
        let features = [
            (
                text.hidden_act.as_deref().is_some_and(|act| act != "silu"),
                "text_config.hidden_act: the experts gate with SiLU",
            ),
            (text.attention_bias, "text_config.attention_bias: projects without biases"),
            (
                text.output_gate_type.as_deref().is_some_and(|gate| gate != "sigmoid"),
                "text_config.output_gate_type: the attention gates its output with a sigmoid",
            ),
        ];
        match features.into_iter().find(|(declared, _)| *declared) {
            Some((_, reason)) => Err(unsupported(reason)),
            None => Ok(Size),
        }
    }
}
