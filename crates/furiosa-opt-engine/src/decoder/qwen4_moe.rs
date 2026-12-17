//! Qwen4 MoE served as a decoder (M2 of innergate's plan, 2026-12-10): the weights load, the cache
//! is described and allocated, and a call is refused until the forward pass is ported.
//!
//! - The cache has two kinds of layer, each page one block of one layer: the 10 attention layers'
//!   keys and values, `BLOCK` positions a page, and the 30 gated delta-net layers' recurrent state,
//!   one sequence a page (the 4-tap convolution's last 3 inputs and the 32 x 128 x 128 FP32 state).
//! - Both pages are `PAGE` bytes: 1072 positions of 2 KV heads x 256 x (K, V) in BF16 are exactly one
//!   delta-net state, so vLLM's hybrid allocator needs no padding, and its 16-aligned attention block
//!   for this page size is 1072.
//! - The delta-net layers are three groups of 10, as vLLM's allocator groups a hybrid's layers into
//!   groups of one size; the engine's cache layers number the attention layers first.
//! - Placement: one chip (`Parallel<1>`, a DP replica); TP2 comes with a multi-chip loader.

use super::{Batch, CacheSpec, Decoder, Group, Kind, Limits, Output, Pool, Rows};
use furiosa_opt_models::models::decoder::hybrid::qwen4_moe::{ATTENTION, DELTA, Weights};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;
use std::io;

/// Positions an attention page holds.
pub const BLOCK: usize = 1072;
/// Bytes of one page of either kind.
pub const PAGE: usize = BLOCK * KV_HEADS * HEAD * 2 * 2;
/// Positions a request reaches: dense attention, which the sparse attention equals up to the
/// indexer's budget.
pub const WINDOW: usize = 2048;
/// Rows of one call, across its requests.
pub const ROWS: usize = 256;

const KV_HEADS: usize = 2;
const HEAD: usize = 256;
/// The delta-net layers per state group.
const GROUP: usize = 10;

const _: () = {
    // conv: (2 x 16 x 128 + 32 x 128) channels x 3 taps; state: 32 x 128 x 128; FP32.
    let state = (2 * 16 * 128 + 32 * 128) * 3 * 4 + 32 * 128 * 128 * 4;
    assert!(PAGE == state, "an attention page holds one delta-net state");
    assert!(DELTA % GROUP == 0 && ATTENTION == GROUP);
};

/// The cache: the attention layers (cache layers 0..10, paged by position), then the delta-net
/// layers in three state groups (cache layers 10..40, one page a sequence).
pub fn cache() -> CacheSpec {
    let mut groups = vec![Group {
        pool: 0,
        layers: 0..ATTENTION,
        kind: Kind::Paged,
        window: None,
    }];
    groups.extend((0..DELTA / GROUP).map(|at| Group {
        pool: 1,
        layers: ATTENTION + at * GROUP..ATTENTION + (at + 1) * GROUP,
        kind: Kind::State,
        window: None,
    }));
    CacheSpec {
        pools: vec![
            Pool {
                block: BLOCK,
                bytes: PAGE,
            },
            // vLLM gives every group one block size; a state page holds one sequence whatever it is.
            Pool {
                block: BLOCK,
                bytes: PAGE,
            },
        ],
        groups,
        blocks: None,
    }
}

/// The Qwen4 engine's decoder-owned cache, with its scheduler capacity in hybrid blocks.
pub fn cache_with_blocks(blocks: usize) -> CacheSpec {
    CacheSpec {
        blocks: Some(blocks),
        ..cache()
    }
}

impl Decoder for Weights<Hbm> {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Vec<HbmBuffer>;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        Limits {
            window: WINDOW,
            rows: ROWS,
            prompt_slots: None,
            cache: cache(),
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        (storage.iter())
            .map(|layer| layer.alias(..).map_err(io::Error::other))
            .collect()
    }

    fn call(
        &self,
        _: &mut Device,
        _: &mut Self::Layers,
        _: Batch<'_, Self::Adapter>,
        _: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        async {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "qwen4_moe: the forward pass is not ported yet",
            ))
        }
    }
}
