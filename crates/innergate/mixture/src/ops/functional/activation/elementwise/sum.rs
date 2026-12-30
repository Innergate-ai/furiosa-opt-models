//! Per-chip FP32 sums of a pointwise module's results, with its element-type rounding preserved.

use super::{Elements, Extent, Flat, Float, Rows, Width, Window};
use crate::Module;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Along, Everywhere, Fold, InOrder, Monoid, Packets};
use furiosa_opt_std::prelude::*;

/// Sum every element produced by `F`, independently on each chip.
///
/// `F` acts on one DM window at a time and returns that window in the source element type.
/// `Sum(Abs)` is an L1 norm; composing `Subtract` and `Abs` gives an L1 distance with each
/// difference rounded before taking its magnitude. Each window is reduced in FP32, its sum stored
/// in HBM, and the window sums reduced in a final pass. Only the first lane of each result is
/// defined.
#[derive(Clone, Default, DeviceSend)]
pub struct Sum<F>(pub F);

/// Each chip's sum in the first element of its eight-element vector.
pub type Total<Chips> = HbmTensor<f32, Chips, m![1 # 8]>;

impl<D: Float, S: M + 'static, Chips: M, F> Module<&HbmTensor<D, Chips, S>> for Sum<F>
where
    F: for<'t> Module<&'t Rows<D, S, Chips>, Output = Rows<D, S, Chips>>,
{
    type Output = Total<Chips>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Windowed::<S>::sum(input, device, |device, tile| self.0.forward(device, tile))
    }
}

impl<D: Float, S: M + 'static, Chips: M, F>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Sum<F>
where
    F: for<'t> Module<&'t (Rows<D, S, Chips>, Rows<D, S, Chips>), Output = Rows<D, S, Chips>>,
{
    type Output = Total<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        operands: (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Windowed::<S>::sum(operands, device, |device, tiles| {
            self.0.forward(device, tiles)
        })
    }
}

/// A window's index in the flattened input.
type Index<S, G = S> = m![{ Width<S> } / ({ Extent<G> })];
type Packet<S, G> = m![
    { Width<S> } / ({ Extent<G> }) = 1 # ({ Width<S> } / ({ Extent<G> })),
    { Width<S> } % ({ Extent<G> })
];
type Slot<S, G> = m![
    { Width<S> } / ({ Extent<G> }) = 1 #{!} ({ Width<S> } / ({ Extent<G> })),
    { Width<S> } % ({ Extent<G> })
];

/// One FP32 value per chip, in an eight-element vector on one slice of one cluster.
type LocalTotal<Chips> = DmTensor<f32, Chips, m![1 # 2], m![1 # 256], m![1 # 8]>;

/// A tensor or a tuple of tensors whose corresponding windows land in DM together.
/// `S` is the allocation shape; `G` determines numerical window geometry and defaults to `S`.
/// Checked prefixes use their whole-block geometry so capacity cannot change their tiling.
/// Kept private to pointwise operations; unary HBM mapping already uses `Window::map`.
pub(super) trait Windowed<S: M + 'static, G: M + 'static = S>: Sized {
    type Tile;

    fn land(&self, device: &mut Device, index: usize) -> Self::Tile;

    fn map<D, Chips, F>(self, device: &mut Device, op: &F) -> HbmTensor<D, Chips, S>
    where
        D: MaterializableScalar,
        Chips: M,
        F: for<'t> Module<&'t Self::Tile, Output = Rows<D, G, Chips>>,
    {
        self.map_windows(device, S::SIZE / Window::<G>::SIZE, op)
    }

    /// Map initialized whole windows without reading or filling source allocation tails.
    fn map_windows<D, Chips, F>(
        self,
        device: &mut Device,
        active: usize,
        op: &F,
    ) -> HbmTensor<D, Chips, S>
    where
        D: MaterializableScalar,
        Chips: M,
        F: for<'t> Module<&'t Self::Tile, Output = Rows<D, G, Chips>>,
    {
        const {
            assert!(S::SIZE.is_multiple_of(Window::<G>::SIZE));
            assert!(
                S::SIZE > 0 && S::SIZE.is_multiple_of(8),
                "pointwise tensors require complete eight-element vectors"
            );
        }
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..active {
            let tiles = self.land(device, index);
            op.forward(&mut *device, &tiles).view().to_hbm_view(
                &mut device.tdma,
                result.view_mut().tile::<Index<S, G>, 1, Slot<S, G>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order; no cells are padded.
        unsafe { result.reshape() }
    }

    /// The original reduction order: intra-slice, inter-slice, then a separate pass over the
    /// windows' FP32 sums. No HBM tensor of unrounded differences is introduced.
    fn sum<D: Float, Chips: M>(
        self,
        device: &mut Device,
        formula: impl FnMut(&mut Device, &Self::Tile) -> Rows<D, G, Chips>,
    ) -> Total<Chips> {
        self.sum_windows(device, S::SIZE / Window::<G>::SIZE, formula)
    }

    /// Reduce initialized whole windows; callers establish the bound before entering this
    /// private implementation. Inactive scalar slots are zero, without fetching source rows.
    fn sum_windows<D: Float, Chips: M>(
        self,
        device: &mut Device,
        active: usize,
        mut formula: impl FnMut(&mut Device, &Self::Tile) -> Rows<D, G, Chips>,
    ) -> Total<Chips> {
        const {
            assert!(S::SIZE.is_multiple_of(Window::<G>::SIZE));
            assert!(
                S::SIZE > 0 && S::SIZE.is_multiple_of(8),
                "pointwise sums require complete eight-element vectors"
            );
        }
        let mut sums = HbmTensor::<f32, Chips, m![{ Width<S> } / ({ Extent<G> }), 1 # 8]>::new();
        let windows = const { S::SIZE / Window::<G>::SIZE };
        if active < windows {
            let mut zero = LocalTotal::<Chips>::new();
            zero.view_mut().memset(0.0, &mut device.sub);
            for offset in 0..windows - active {
                zero.view().to_hbm_view(
                    &mut device.tdma,
                    sums.view_mut().tile::<Index<S, G>, 1, m![
                        { Width<S> } / ({ Extent<G> }) = 1 #{!} ({ Width<S> } / ({ Extent<G> })),
                        1 # 8
                    ]>(active + offset),
                );
            }
        }
        for index in 0..active {
            let tiles = self.land(device, index);
            let tile = formula(&mut *device, &tiles);
            let sum = Fold::<
                { Monoid::Sum },
                LocalTotal<Chips>,
                Along<Flat<G>, InOrder<D, Elements<G>>, m![1], m![1 # 8], Everywhere>,
            >::on(Main, |x| x.narrow(), |sum| sum.pad())
            .forward(&mut *device, tile.view());
            sum.view().to_hbm_view(
                &mut device.tdma,
                sums.view_mut().tile::<Index<S, G>, 1, m![
                    { Width<S> } / ({ Extent<G> }) = 1 #{!} ({ Width<S> } / ({ Extent<G> })),
                    1 # 8
                ]>(index),
            );
        }
        let sums: DmTensor<
            f32,
            Chips,
            m![1 # 2],
            m![1 # 256],
            m![{ Width<S> } / ({ Extent<G> }), 1 # 8],
        > = sums.to_dm(&mut device.tdma);
        let total = Fold::<
            { Monoid::Sum },
            LocalTotal<Chips>,
            Along<Flat<S>, Packets<Index<S, G>, m![1 # 8]>, m![1]>,
        >::on(Main, |x| x.first(), |sum| sum.pad())
        .forward(&mut *device, sums.view());
        total.to_hbm(&mut device.tdma)
    }
}

impl<D: MaterializableScalar, S: M + 'static, G: M + 'static, Chips: M> Windowed<S, G>
    for &HbmTensor<D, Chips, S>
{
    type Tile = Rows<D, G, Chips>;

    fn land(&self, device: &mut Device, index: usize) -> Self::Tile {
        // SAFETY: flattening preserves contiguous element order; callers require full vectors.
        let window = unsafe { self.view().reshape::<Chips, m![{ Width<S> }]>() }
            .tile::<Index<S, G>, 1, Packet<S, G>>(index);
        window.to_dm(&mut device.tdma)
    }
}

impl<S: M + 'static, G: M + 'static, A: Windowed<S, G>, B: Windowed<S, G>> Windowed<S, G>
    for (A, B)
{
    type Tile = (A::Tile, B::Tile);

    fn land(&self, device: &mut Device, index: usize) -> Self::Tile {
        (self.0.land(device, index), self.1.land(device, index))
    }
}
