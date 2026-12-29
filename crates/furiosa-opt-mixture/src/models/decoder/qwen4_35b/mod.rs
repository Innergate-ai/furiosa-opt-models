//! Qwen4-35B on two chips: three gated-delta layers, then one attention layer, over four residual
//! streams, with 256 experts after every mixer and a per-token embedding added to every stream.
//!
//! - The tree below holds one tensor a checkpoint parameter; [`mapping`] is how each lies in memory.
//! - [`layers`] runs the layers over a launch's live rows.

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::quant::scaled::{Fp8Block, Scaled};

pub mod layers;
pub mod mapping;

pub use mapping::*;

pub type BlockWeight<Out, In, X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, C2, Blocks<Out, In>>,
    <X as Memory>::Tensor<f32, C2, BlockScales<Out, In>>,
    Fp8Block,
>;

pub type ExpGuWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, C2, ExpGuCodes>,
    <X as Memory>::Tensor<f32, C2, ExpGuScales>,
    Fp8Block,
>;

pub type ExpDnWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, C2, ExpDnCodes>,
    <X as Memory>::Tensor<f32, C2, ExpDnScales>,
    Fp8Block,
>;

pub type SharedDnWeight<X = Hbm> = BlockWeight<Hidden, Local, X>;

type Tensor<X, D, E> = <X as Memory>::Tensor<D, C2, E>;

/// The routed experts' output scales; their codes stay in the bank (innergate).
pub type ExpGuScalesHbm = HbmTensor<f32, C2, ExpGuScales>;
pub type ExpDnScalesHbm = HbmTensor<f32, C2, ExpDnScales>;

/// Top-8 of 256 experts, and one expert every row uses.
#[derive(DeviceSend)]
pub struct SparseExperts<X: Memory = Hbm> {
    pub gate: Tensor<X, bf16, RouterCodes>,
    pub gate_proj: ExpGuScalesHbm,
    pub up_proj: ExpGuScalesHbm,
    pub down_proj: ExpDnScalesHbm,
    pub shared_gate_proj: Tensor<X, bf16, SharedGuCodes>,
    pub shared_up_proj: Tensor<X, bf16, SharedGuCodes>,
    pub shared_down_proj: SharedDnWeight<X>,
    pub shared_expert_gate: Tensor<X, bf16, SharedGateCodes>,
}
