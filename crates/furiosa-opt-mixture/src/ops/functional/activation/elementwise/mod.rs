//! Elementwise functions over bounded device-memory windows: FP32 arithmetic, rounded once to the
//! source element type.

use crate::Module;
pub(crate) use crate::ops::primitives::Float;
use crate::ops::primitives::method::{Direct, Main, SLICES, Sub};
use crate::ops::primitives::{Contramap, ZipWith};
pub(crate) use crate::tensor::mapping::Flat;
pub use add::{Add, Zero};
pub use arithmetic::Divide;
pub use cast::Convert;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;
pub use subtract::Subtract;
pub use transpose::Transpose2d;

pub mod add;
pub mod arithmetic;
pub mod cast;
mod prefix;
pub mod subtract;
pub mod sum;
mod transpose;

/// The flattened elements, a single one padded to a vector of eight.
#[derive(Clone, Debug)]
pub(crate) struct Vector<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Vector<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = if S::SIZE == 1 { 8 } else { S::SIZE };
}

/// Elements a part holds at most.
const PART: usize = 512;

/// Elements per slice, an eight-element multiple.
#[derive(Clone, Debug)]
pub struct Part<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Part<S> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = part(S::SIZE);
}

/// One transfer window covering equal slices and dividing the flattened input.
#[derive(Clone, Debug)]
pub struct Window<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Window<S> {
    const NAME: Ident = Ident::new("Window");
    const SIZE: usize = window(S::SIZE);
}

type Width<S> = Symbol<Vector<S>>;
type Extent<S> = Symbol<Window<Width<S>>>;
type Segment<S> = Symbol<Part<Width<S>>>;
type Batch<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 # ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type BatchMut<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 #{!} ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type Slices<S> = m![{ Width<S> } % ({ Extent<S> }) / ({ Segment<S> }) # 256];
pub(super) type Elements<S> = m![{ Width<S> } % ({ Segment<S> })];
pub(super) type Rows<D, S, Chips = m![1]> = DmTensor<D, Chips, m![1 # 2], Slices<S>, Elements<S>>;
pub(super) type Registers<S, Chips = m![1]> =
    VrfTensor<f32, Chips, m![1 # 2], Slices<S>, Elements<S>>;

impl<S: M + 'static> Window<S> {
    /// `input` through `formula` window by window, computed in FP32 in DM and rounded once to `D`
    /// on its way back; a single element pads to a vector of eight.
    pub(in crate::ops) fn map<D: Float, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        formula: impl Fn(&mut Device, Rows<D, S, Chips>) -> Rows<f32, S, Chips>,
    ) -> HbmTensor<D, Chips, S> {
        if const { S::SIZE == 1 } {
            // Padded to a part (eight cells here) rather than to 8: this branch is instantiated for
            // every `S`, and the reshape below asserts equal sizes for each.
            type Padded<S> = m![{ Symbol<Flat<S>> } = 1 # ({ Segment<S> })];
            // SAFETY: flattening preserves the contiguous element order.
            let input = unsafe { input.view().reshape::<Chips, m![{ Symbol<Flat<S>> }]>() };
            let input: DmTensor<D, Chips, m![1 # 2], m![1 # 256], Padded<S>> =
                input.pad::<Padded<S>>().to_dm(&mut device.tdma);
            // SAFETY: both mappings cover the same eight contiguous cells; only lane 0 reaches HBM.
            let input: Rows<D, S, Chips> = unsafe { input.reshape() };
            let mut result = HbmTensor::<D, Chips, m![{ Symbol<Flat<S>> }]>::new();
            let output = formula(&mut *device, input);
            D::narrow(device, output)
                .view()
                .tile::<m![{ Width<S> }], 1, m![{ Width<S> } = 1 # 8]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    result
                        .view_mut()
                        .tile::<m![{ Symbol<Flat<S>> }], 1, m![{ Symbol<Flat<S>> } = 1]>(0),
                );
            // SAFETY: flattening preserves the contiguous element order.
            return unsafe { result.reshape() };
        }

        let mut result = HbmTensor::<D, Chips, m![{ Symbol<Flat<S>> }]>::new();
        for index in 0..S::SIZE / Window::<Width<S>>::SIZE {
            let input: Rows<D, S, Chips> =
                unsafe { input.view().reshape::<Chips, m![{ Symbol<Flat<S>> }]>() }
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                    .to_dm(&mut device.tdma);
            let output = formula(&mut *device, input);
            D::narrow(device, output).view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }

    pub(in crate::ops) fn combine<D: Float, const MULTIPLY: bool, Chips: M>(
        device: &mut Device,
        lhs: &HbmTensor<D, Chips, S>,
        rhs: &HbmTensor<D, Chips, S>,
    ) -> HbmTensor<D, Chips, S> {
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let lhs: Rows<D, S, Chips> = unsafe { lhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                .to_dm(&mut device.tdma);
            let rhs: Rows<D, S, Chips> = unsafe { rhs.view().reshape::<Chips, m![{ Width<S> }]>() }
                .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                .to_dm(&mut device.tdma);
            let rhs = Contramap::<Registers<S, Chips>, Direct<Sub>>::new()
                .forward(&mut *device, rhs.view());
            let output = ZipWith::<Rows<f32, S, Chips>>::on(Main, |x, y| {
                if MULTIPLY { x.mul(y) } else { x.add(y) }
            })
            .forward(&mut *device, (lhs.view(), &rhs));
            D::narrow(device, output).view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }
}

/// Elements per slice for `elements` inputs: the smallest multiple of eight that spreads them
/// over the slices, at most [`PART`], lowered by eights until it divides them.
const fn part(elements: usize) -> usize {
    assert!(
        elements > 0 && elements.is_multiple_of(8),
        "pointwise tensors require complete eight-element vectors"
    );
    let minimum = elements.div_ceil(SLICES).next_multiple_of(8);
    let mut part = if minimum < PART { minimum } else { PART };
    while elements % part != 0 {
        part -= 8;
    }
    part
}

/// Elements per window for `elements` inputs: as many parts as divide them, at most one a slice.
const fn window(elements: usize) -> usize {
    let parts = elements / part(elements);
    let mut lanes = if parts < SLICES { parts } else { SLICES };
    while parts % lanes != 0 {
        lanes -= 1;
    }
    lanes * part(elements)
}

