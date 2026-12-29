//! Codes from scales in data memory: the Sub unit inverts them on their way to the registers, so the
//! encoding multiplies.

use furiosa_opt_std::prelude::*;

use super::pass::encode_bf16;
use super::{Dm, Encode};
use crate::Module;
use crate::ops::primitives::Map;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::tensor::map::ConstMapping;
use crate::tensor::quant::scaled::{Fp8Tensor, ScaleFormat};

impl<'a, 'b, F, X, C, S, Lead, Inner, Scales>
    Module<(
        &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
        &'b Dm<f32, X, C, S, Scales>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
where
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: ConstMapping + 'static,
    Scales: ConstMapping,
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scales): (
            &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
            &'b Dm<f32, X, C, S, Scales>,
        ),
    ) -> Self::Output {
        let inverse = Map::<VrfTensor<f32, X, C, S, Scales>>::on(Sub, |scale| scale.rdiv(1.0_f32))
            .forward(device, scales.view());
        encode_bf16::<{ Tu::Main }, Main, Fp8Tensor, _, _, _, _, _, _>(
            device,
            input.view(),
            &inverse,
        )
    }
}
