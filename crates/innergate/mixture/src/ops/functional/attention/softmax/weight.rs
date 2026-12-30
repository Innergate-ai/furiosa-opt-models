//! A score's softmax weight before the sum divides it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Float, Map, Packets};

const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `exp(score - max)` in FP32 with `-inf` scores yielding `0.0` even when `max == -inf`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShiftExp<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> ShiftExp<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for ShiftExp<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, max): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        Map::<Self::Output, Packets<m![{ E } / 8], m![{ E } % 8]>>::tagged(
            Main,
            [Cmp::Equal(f32::NEG_INFINITY); 4],
            |x| x.narrow().sub(Branched::rf(BIT0_ZERO, max)).exp().widen(),
        )
        .forward(device, scores.view())
    }
}
