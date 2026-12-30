//! Device storage backends for weight trees.
//!
//! - A tree is generic over its memory `X: Memory`; its leaves are `X::Tensor<D, C, S>` (scalar
//!   `D`, chip mapping `C`, element mapping `S`).
//! - [`Hbm`] keeps every leaf in device memory; `&X` borrows the leaves of a tree in `X`.


use furiosa_opt_std::prelude::{HbmTensor, M, MaterializableScalar};

/// Where every leaf of a tree lives.
pub trait Memory {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static>;
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hbm;

impl Memory for Hbm {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = HbmTensor<D, C, S>;
}

impl<'a, X: Memory> Memory for &'a X {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = &'a X::Tensor<D, C, S>;
}
