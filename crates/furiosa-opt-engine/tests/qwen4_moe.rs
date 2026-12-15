//! Qwen4 MoE reads its published checkpoint: the size parses its config and refuses what it does
//! not serve, and its weight tree loads strictly on host (every name by dtype and shape), with the
//! vision tower, the MTP layer and the n-gram table left out.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::decoder::{Kind, qwen4_moe};
use furiosa_opt_engine::registry::Implementation;
use furiosa_opt_models::load::{Context, Load, Shapes};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::hybrid::qwen4_moe::{Size, Weights};
use serde_json::json;

use common::Published;

const QWEN4_35B_A3B_FP8: Published = Published::new(
    "Qwen/Qwen4-35B-A3B-FP8",
    "96ea0a8503cae69ab63ba4710bce595e50d2998e",
);

/// The text model's tree loads strictly from the published headers.
#[test]
fn qwen4_35b_a3b_loads_strictly() {
    let checkpoint = QWEN4_35B_A3B_FP8.declared();
    if let Err(error) = <Weights<Shapes> as Load<_>>::load(&mut Context::new(None), &checkpoint) {
        panic!("{error}");
    }
}

/// The size parses its published checkpoint's config.
#[test]
fn size_reads_its_published_config() {
    Size::<"35B-A3B">::parse(&QWEN4_35B_A3B_FP8.config()).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason.
#[test]
fn size_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = QWEN4_35B_A3B_FP8.config();
    let text = |key: &str, value: serde_json::Value| {
        let mut config = published.clone();
        config["text_config"][key] = value;
        config
    };
    let cases = [
        (
            text("hidden_size", json!(2560)),
            InvalidData,
            "text_config.hidden_size: 2560, the size 35B-A3B holds 2048",
        ),
        (
            text("num_experts", json!(512)),
            InvalidData,
            "text_config.num_experts: 512, the size 35B-A3B holds 256",
        ),
        (
            text("hc_lowrank", json!(320)),
            InvalidData,
            "text_config.hc_lowrank: 320, the size 35B-A3B holds 256",
        ),
        (
            text("indexer_budget", json!(4096)),
            InvalidData,
            "text_config.indexer_budget: 4096, the size 35B-A3B holds 2048",
        ),
        (
            text("layer_types", json!(vec!["full_attention"; 40])),
            InvalidData,
            "text_config.layer_types: another order than three linear, one full",
        ),
        (
            text("output_gate_type", json!("swish")),
            Unsupported,
            "text_config.output_gate_type: the attention gates its output with a sigmoid",
        ),
        (
            {
                let mut config = published.clone();
                config["quantization_config"]["weight_block_size"] = json!([64, 64]);
                config
            },
            Unsupported,
            "quantization_config: the size serves block-FP8 (128 x 128) experts only",
        ),
    ];
    for (config, kind, reason) in cases {
        let error = Size::<"35B-A3B">::parse(&config).map(drop).unwrap_err();
        assert_eq!((error.kind(), error.to_string()), (kind, reason.into()));
    }
}

/// The registry serves the published checkpoint as its size, and refuses the causal-only name.
#[test]
fn registry_chooses_the_size() {
    let checkpoint = QWEN4_35B_A3B_FP8.checkpoint();
    let (name, implementations) =
        Implementation::listed(&["Qwen4MoeForConditionalGeneration"]).unwrap();
    let chosen = Implementation::choose(name, implementations, &checkpoint).unwrap();
    assert_eq!((chosen.size(), chosen.chips()), ("35B-A3B", 1));
    let refused = Implementation::listed(&["Qwen4MoeForCausalLM"]).map(drop);
    assert!(matches!(
        refused,
        Err(furiosa_opt_models::load::LoadError::Unsupported { .. })
    ));
}

/// Every page is one delta-net state, the attention pages 1072 positions; the attention layers come
/// first, then three state groups of 10 delta-net layers.
#[test]
fn cache_pages_are_one_size() {
    let spec = qwen4_moe::cache();
    assert!(spec.pools.iter().all(|pool| pool.bytes == 2_195_456));
    assert!(spec.pools.iter().all(|pool| pool.block == 1072));
    let groups: Vec<_> = (spec.groups.iter())
        .map(|group| (group.layers.clone(), group.kind == Kind::State))
        .collect();
    assert_eq!(
        groups,
        [
            (0..10, false),
            (10..20, true),
            (20..30, true),
            (30..40, true)
        ]
    );
}
