//! Per-chip sums of a checked, initialized whole-block prefix of a row allocation.
//!
//! A block defines the numerical window geometry independently of allocation capacity.
//! Only those windows are fetched; allocation rows after the prefix may be uninitialized.
//! The child's narrowing and the intra-slice, inter-slice and final-window reductions retain
//! the ordinary [`Sum`] order. Unused window-sum slots contribute initialized FP32 zeros.

use super::sum::{Sum, Total, Windowed};
use super::{Float, Rows, Window};
use crate::Module;
use crate::tensor::live::BlockPrefix;
use furiosa_opt_std::prelude::*;

type Shape<R, W> = m![R, W];
/// Reduce only the initialized prefix, passing each original DM window to the child module.
impl<D: Float, R: AxisName, W: AxisName, B: AxisName, Chips: M, F>
    Module<&BlockPrefix<&HbmTensor<D, Chips, Shape<R, W>>, R, B>> for Sum<F>
where
    F: for<'t> Module<&'t Rows<D, Shape<B, W>, Chips>, Output = Rows<D, Shape<B, W>, Chips>>,
{
    type Output = Total<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &BlockPrefix<&HbmTensor<D, Chips, Shape<R, W>>, R, B>,
    ) -> Self::Output {
        sum::<D, R, W, B, Chips, _>(device, input, |device, tile| self.0.forward(device, tile))
    }
}

/// Both operands share one checked prefix and the same row, feature and chip layout.
impl<D: Float, R: AxisName, W: AxisName, B: AxisName, Chips: M, F>
    Module<
        &BlockPrefix<
            (
                &HbmTensor<D, Chips, Shape<R, W>>,
                &HbmTensor<D, Chips, Shape<R, W>>,
            ),
            R,
            B,
        >,
    > for Sum<F>
where
    F: for<'t> Module<
            &'t (Rows<D, Shape<B, W>, Chips>, Rows<D, Shape<B, W>, Chips>),
            Output = Rows<D, Shape<B, W>, Chips>,
        >,
{
    type Output = Total<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &BlockPrefix<
            (
                &HbmTensor<D, Chips, Shape<R, W>>,
                &HbmTensor<D, Chips, Shape<R, W>>,
            ),
            R,
            B,
        >,
    ) -> Self::Output {
        sum::<D, R, W, B, Chips, _>(device, input, |device, tiles| self.0.forward(device, tiles))
    }
}

/// Use whole-block numerical geometry independently of the allocation capacity. The checked
/// block count and a compile-time windows-per-block ratio bound every source transfer.
fn sum<
    D: Float,
    R: AxisName,
    W: AxisName,
    B: AxisName,
    Chips: M,
    I: Windowed<Shape<R, W>, Shape<B, W>> + Copy,
>(
    device: &mut Device,
    input: &BlockPrefix<I, R, B>,
    mut formula: impl FnMut(&mut Device, &I::Tile) -> Rows<D, Shape<B, W>, Chips>,
) -> Total<Chips> {
    input
        .value()
        .sum_windows(device, windows::<R, W, B, _>(input), |device, tiles| {
            formula(device, tiles)
        })
}

/// Bound work in whole numerical windows using the same checked block geometry for every op.
pub(super) fn windows<R: AxisName, W: AxisName, B: AxisName, I>(
    input: &BlockPrefix<I, R, B>,
) -> usize {
    const {
        assert!(R::SIZE > 0 && W::SIZE > 0 && B::SIZE > 0);
        assert!(R::SIZE.is_multiple_of(B::SIZE));
        assert!(
            Shape::<R, W>::SIZE.is_multiple_of(8),
            "pointwise sums require complete eight-element vectors"
        );
        assert!(
            (B::SIZE * W::SIZE).is_multiple_of(Window::<Shape<B, W>>::SIZE),
            "pointwise prefix blocks must contain complete block windows"
        );
    }
    input.blocks() * const { B::SIZE * W::SIZE / Window::<Shape<B, W>>::SIZE }
}
