//! Elementwise arithmetic over a checked, initialized prefix of a row allocation, plus generic
//! DM/VRF `Divide` and shared binary FP32 kernels.

use super::Float;
use super::add::Add;
use super::prefix::windows;
use super::subtract::Subtract;
use super::sum::Windowed;
use crate::Module;
use crate::ops::primitives::method::{Direct, Target, TensorUnit};
use crate::ops::primitives::{
    Contramap, Interleave, Lanes, Map, Ordered, Packets, Pairs, ZipWith, innermost_divisible,
};
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::map::ConstMapping;
use furiosa_opt_std::prelude::stage::{Standalone, Tag, VeOrder, Way::Way8, Widen, Zipped};
use furiosa_opt_std::prelude::*;

/// Elementwise quotient of two tensors in a common DM layout or DM by VRF.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Divide;

impl<'a, 'b, const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Unit>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        streamed::<{ Op::Divide }, T, Unit, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<'a, 'b, const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M, Unit>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        Map::<Self::Output, Packets<m![{ E } / 8], m![{ E } % 8]>>::on(Unit::default(), |x| {
            x.narrow().div(rhs).widen()
        })
        .forward(device, lhs.view())
    }
}

/// The padding of a row's columns is not read.
impl<
    'a,
    'b,
    const T: Tu,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    RowE: M + 'static,
    ColE: M + 'static,
    Pad: Count + 'static,
    const KIND: PaddingKind,
    Y: M,
    Unit,
>
    Module<(
        DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
        &'b VrfTensor<f32, X, C, S, Y>,
    )> for Target<Divide, DmTensor<DstD, X, C, S, Pair<RowE, ColE>>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, Pair<RowE, ColE>>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
            &'b VrfTensor<f32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        const { assert!(ColE::SIZE > 0 && ColE::SIZE.is_multiple_of(8)) };
        Map::<Self::Output, Packets<m![{ RowE }, { ColE } / 8], m![{ ColE } % 8]>>::on(
            Unit::default(),
            |x| x.narrow().div(rhs).widen(),
        )
        .forward(device, lhs)
    }
}

/// Fused elementwise `a * scale + b` with a VRF scale operand, widened to FP32 and rounded once.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ScaleAdd;

impl<'a, 'b, 'c, D: Float, X: M, C: M, S: M, E: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<D, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<D, X, C, S, E>,
    )> for ScaleAdd
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<D, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<D, X, C, S, E>,
        ),
    ) -> Self::Output {
        Target::<Self, Self::Output>::default().forward(device, (a, scale, b))
    }
}

impl<'a, 'b, 'c, const T: Tu, InD, DstD, X: M, C: M, S: M, E, Y: M, Unit>
    Module<(
        &'a DmTensor<InD, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<InD, X, C, S, E>,
    )> for Target<ScaleAdd, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    InD: Float,
    DstD: Float,
    E: ConstMapping + 'static,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<InD, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<InD, X, C, S, E>,
        ),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let (unit, terms) = (Unit::default(), (a.view(), b.view(), scale));
        if const { InD::BITS == 16 && innermost_divisible(E::MAP, 64) } {
            ZipWith::<Self::Output, Interleave<m![{ E } / 64], m![{ E } % 64 / 16], 16>>::on(
                unit,
                |pair, scale| pair.mul(scale, ()).zip_add(),
            )
            .forward(device, terms)
        } else if const { InD::BITS == 16 && innermost_divisible(E::MAP, 16) } {
            ZipWith::<Self::Output, Interleave<m![{ E } / 16], m![1], 16>>::on(
                unit,
                |pair, scale| pair.mul(scale, ()).zip_add(),
            )
            .forward(device, terms)
        } else {
            ZipWith::<Self::Output, Interleave<m![{ E } / 8]>>::on(unit, |pair, scale| {
                pair.mul(scale, ()).zip_add()
            })
            .forward(device, terms)
        }
    }
}

type Shape<R, W> = m![R, W];
type Operands<'a, D, R, W, C, B> = BlockPrefix<
    (
        &'a HbmTensor<D, C, Shape<R, W>>,
        &'a HbmTensor<D, C, Shape<R, W>>,
    ),
    R,
    B,
>;

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Subtract
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Add
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

/// A slice's elements in one axis, in their order.
type Flat<E> = m![{ Symbol<super::Flat<E>> }];

/// An operator of two FP32 values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub(in crate::ops::functional) enum Op {
    Add,
    Subtract,
    Divide,
}

/// `OP` of two tensors that both stream from data memory.
pub(in crate::ops::functional) fn streamed<
    const OP: Op,
    const T: Tu,
    Unit,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &DmTensor<D, X, C, S, E>,
) -> DmTensor<DstD, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    // SAFETY: flattening preserves slice ownership and the order of the elements.
    let lhs = unsafe { lhs.view().reshape::<X, C, S, Flat<E>>() };
    // SAFETY: as above.
    let rhs = unsafe { rhs.view().reshape::<X, C, S, Flat<E>>() };
    // Each change of operand opens a new row of data memory, so runs are as long as they divide.
    let (unit, terms) = (Unit::default(), (lhs, rhs, ()));
    let out: DmTensor<DstD, X, C, S, Flat<E>> = if const { D::BITS == 16 && E::SIZE.is_multiple_of(64) }
    {
        type Wide<E> = Interleave<m![{ Flat<E> } / 64], m![{ Flat<E> } % 64 / 16], 16>;
        ZipWith::<_, Wide<E>>::eights(unit, |pair, ()| combine::<OP, _, _, _, _, _, _>(pair))
            .forward(device, terms)
    } else if const { E::SIZE.is_multiple_of(64) } {
        type Runs<E> = Interleave<m![{ Flat<E> } / 64], m![{ Flat<E> } % 64 / 8]>;
        ZipWith::<_, Runs<E>>::eights(unit, |pair, ()| combine::<OP, _, _, _, _, _, _>(pair))
            .forward(device, terms)
    } else {
        type Single<E> = Interleave<m![{ Flat<E> } / 8]>;
        ZipWith::<_, Single<E>>::eights(unit, |pair, ()| combine::<OP, _, _, _, _, _, _>(pair))
            .forward(device, terms)
    };
    // SAFETY: inverse of the flattening above.
    unsafe { out.reshape() }
}

/// The sum of two tensors that both stream from data memory, on the unit that takes eight lanes.
pub(super) fn summed<
    'a,
    const T: Tu,
    Unit,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    lhs: DmTensorView<'a, D, X, C, S, E>,
    rhs: DmTensorView<'a, D, X, C, S, E>,
) -> DmTensor<DstD, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    // SAFETY: flattening preserves slice ownership and the order of the elements.
    let lhs = unsafe { lhs.reshape::<X, C, S, Flat<E>>() };
    // SAFETY: as above.
    let rhs = unsafe { rhs.reshape::<X, C, S, Flat<E>>() };
    let (unit, terms) = (Unit::default(), (lhs, rhs, ()));
    let out: DmTensor<DstD, X, C, S, Flat<E>> = if const { D::BITS == 16 && E::SIZE.is_multiple_of(64) }
    {
        type Wide<E> = Interleave<m![{ Flat<E> } / 64], m![{ Flat<E> } % 64 / 16], 16>;
        ZipWith::<_, Wide<E>>::eights(unit, |pair, ()| pair.zip_add()).forward(device, terms)
    } else if const { E::SIZE.is_multiple_of(64) } {
        type Runs<E> = Interleave<m![{ Flat<E> } / 64], m![{ Flat<E> } % 64 / 8]>;
        ZipWith::<_, Runs<E>>::eights(unit, |pair, ()| pair.zip_add()).forward(device, terms)
    } else {
        type Single<E> = Interleave<m![{ Flat<E> } / 8]>;
        ZipWith::<_, Single<E>>::eights(unit, |pair, ()| pair.zip_add()).forward(device, terms)
    };
    // SAFETY: inverse of the flattening above.
    unsafe { out.reshape() }
}

/// `OP` of every pair of two streams.
fn combine<'l, const OP: Op, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M>(
    pair: Pairs<'l, T, Tag, X, C, S, Time, Packet, f32, { Way8 }>,
) -> Lanes<'l, T, Widen, X, C, S, Time, Packet, f32, Fresh, Zipped, { VeOrder::IntraFirst }, { Way8 }>
{
    let pair = pair.narrow();
    match OP {
        Op::Add => pair.zip_add(),
        Op::Subtract => pair.zip_sub(),
        Op::Divide => pair.zip_div(),
    }
    .widen()
}

/// `OP` of a tensor in data memory and one in registers.
pub(super) fn held<
    const OP: Op,
    const T: Tu,
    Unit,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
    Y: M,
>(
    device: &mut Device,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
) -> DmTensor<DstD, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    const {
        assert!(
            !matches!(OP, Op::Divide),
            "`Divide` divides by registers itself"
        )
    };
    let unit = Unit::default();
    if const { D::BITS == 16 && E::SIZE.is_multiple_of(16) } {
        type Wide<E> =
            Packets<m![{ E } / 8], m![{ E } % 8], m![{ E } % 8], m![{ E } / 16], m![{ E } % 16]>;
        Map::<DmTensor<DstD, X, C, S, E>, Wide<E>>::on(unit, |x| {
            apply::<OP, _, _, _, _, _, _, _>(x, rhs)
        })
        .forward(device, lhs.view())
    } else {
        Map::<DmTensor<DstD, X, C, S, E>, Packets<m![{ E } / 8], m![{ E } % 8]>>::on(unit, |x| {
            apply::<OP, _, _, _, _, _, _, _>(x, rhs)
        })
        .forward(device, lhs.view())
    }
}

/// `OP` of every value of a stream and that of registers.
fn apply<'l, const OP: Op, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, Y: M>(
    x: Lanes<
        'l,
        T,
        Tag,
        X,
        C,
        S,
        Time,
        Packet,
        f32,
        Fresh,
        Standalone,
        { VeOrder::IntraFirst },
        { Way8 },
    >,
    rhs: &VrfTensor<f32, X, C, S, Y>,
) -> Lanes<
    'l,
    T,
    Widen,
    X,
    C,
    S,
    Time,
    Packet,
    f32,
    Fresh,
    Standalone,
    { VeOrder::IntraFirst },
    { Way8 },
> {
    let x = x.narrow();
    match OP {
        Op::Add => x.add(rhs),
        Op::Subtract => x.sub(rhs),
        Op::Divide => x.mul(rhs),
    }
    .widen()
}

/// `src` in FP32, past no stage of the vector engine.
pub(super) fn widen<const T: Tu, Unit, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    src: &DmTensor<bf16, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    Contramap::<_, Ordered<Packets<m![{ E } / 8], m![{ E } % 8]>, Unit>>::new()
        .forward(device, src.view())
}
