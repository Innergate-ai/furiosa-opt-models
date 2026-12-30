//! Elementwise differences, computed in FP32 and rounded once to the source element type.

use super::arithmetic::{Op, held, streamed, widen};
use super::sum::Windowed;
use super::{Float, Registers, Rows};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub, Target};
use crate::ops::primitives::{Contramap, Interleave, ZipWith};
use furiosa_opt_std::prelude::*;

/// `left - right` in the operands' common layout and precision.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Subtract;

/// Each difference is narrowed before it reaches HBM or another pointwise operation.
impl<D: Float, S: M + 'static, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Subtract
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        operands: (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Windowed::<S>::map(operands, device, self)
    }
}

/// One window of each operand. The BF16 output is materialized before a following operation
/// reads it; a reduction of magnitudes must not sum unrounded FP32 differences.
impl<D: Float, S: M + 'static, Chips: M> Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)>
    for Subtract
{
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right = Contramap::<Registers<S, Chips>, Direct<Sub>>::new()
            .forward(&mut *device, right.view());
        let difference = ZipWith::<Rows<f32, S, Chips>>::on(Main, |x, y| x.sub(y))
            .forward(&mut *device, (left.view(), &right));
        D::narrow(device, difference)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        streamed::<{ Op::Subtract }, _, Main, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(
        &'a DmTensor<bf16, X, C, S, E>,
        &'b DmTensor<f32, X, C, S, E>,
    )> for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<bf16, X, C, S, E>,
            &'b DmTensor<f32, X, C, S, E>,
        ),
    ) -> Self::Output {
        let wide = widen::<_, Main, _, _, _, _>(&mut *device, lhs);
        streamed::<{ Op::Subtract }, _, Main, _, _, _, _, _, _>(device, &wide, rhs)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(
        &'a DmTensor<f32, X, C, S, E>,
        &'b DmTensor<bf16, X, C, S, E>,
    )> for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<f32, X, C, S, E>,
            &'b DmTensor<bf16, X, C, S, E>,
        ),
    ) -> Self::Output {
        let wide = widen::<_, Main, _, _, _, _>(&mut *device, rhs);
        streamed::<{ Op::Subtract }, _, Main, _, _, _, _, _, _>(device, lhs, &wide)
    }
}

impl<'a, 'b, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Subtract, DmTensor<DstD, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        held::<{ Op::Subtract }, _, Main, _, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>)>
    for Target<Subtract, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        ZipWith::<Self::Output, Interleave<m![{ E } / 8]>>::words(Main, |pair, ()| pair.zip_sub())
            .forward(device, (lhs.view(), rhs.view(), ()))
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(
        &'a DmTensor<i32, X, C, S, E>,
        &'b VrfTensor<i32, X, C, S, Y>,
    )> for Target<Subtract, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, X, C, S, E>,
            &'b VrfTensor<i32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        ZipWith::<Self::Output>::on(Main, |x, held| x.sub(held)).forward(device, (lhs.view(), rhs))
    }
}
