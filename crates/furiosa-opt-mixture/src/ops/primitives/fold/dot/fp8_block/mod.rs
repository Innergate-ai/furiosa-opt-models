//! FP8 block-scaled (`GROUP = 128`) 2-operand contraction: Weight-in-TRF (`Direct<Main>` and
//! `Switch<Main>`) and Act-in-TRF (`Direct<Main>`).

use furiosa_opt_std::prelude::*;

use crate::tensor::quant::scaled::{Fp8Block, ScaleFormat};

mod act;

pub use act::As;

pub(super) const FP8_BYTES: usize = 1;

pub(super) const GROUP: usize = Fp8Block::GROUP;

pub(super) struct ScaledView<'a, C, Sc> {
    pub(super) codes: C,
    pub(super) scales: &'a Sc,
}

pub(super) type DmView<'a, X, C, S, E, Sc> =
    ScaledView<'a, DmTensorView<'a, f8e4m3, X, C, S, E>, VrfTensor<f32, X, C, S, Sc>>;
