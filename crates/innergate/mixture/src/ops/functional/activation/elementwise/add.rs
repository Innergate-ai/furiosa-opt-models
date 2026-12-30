//! Elementwise sums, in FP32 and rounded once.

use core::marker::PhantomData;

use super::arithmetic::{Op, held, streamed, summed, widen};

use super::{Flat, Float, Registers, Rows, Window};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub, Target, TensorUnit};
use crate::ops::primitives::{
    Contramap, Interleave, ZipWith, innermost_divisible,
};
use crate::tensor::map::ConstMapping;
use furiosa_opt_std::prelude::*;

/// A zeroed data memory tensor, such as the start of a tiled reduction.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Zero<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Zero<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, Elem: M> Module<()>
    for Zero<DmTensor<D, Chips, Cluster, Slice, Elem>>
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(&self, device: &mut Device, (): ()) -> Self::Output {
        let mut out: DmTensor<D, Chips, Cluster, Slice, Elem> = DmTensor::new();
        out.view_mut().memset(D::ZERO, &mut device.sub);
        out
    }
}

type Elements<E> = m![{ Symbol<Flat<E>> }];

/// Elementwise sum of two tensors in the same layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Add;

/// FP32 partial sums in any common DM layout, streamed together without a VRF-sized
/// operand or a BF16 rounding. Flattening changes only local axis names.
impl<'a, 'b, Chips: M, Cluster: M, Slice: M, E: M + 'static>
    Module<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
    )> for Add
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
        ),
    ) -> Self::Output {
        Target::<Add, Self::Output>::default().forward(device, (left, right))
    }
}

/// One ordinary pointwise window from each operand, preserving the HBM mapper's rounding.
impl<D: Float, S: M + 'static, Chips: M> Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add {
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right = Contramap::<Registers<S, Chips>, Direct<Sub>>::new()
            .forward(&mut *device, right.view());
        let sum = ZipWith::<Rows<f32, S, Chips>>::on(Main, |x, y| x.add(y))
            .forward(&mut *device, (left.view(), &right));
        D::narrow(device, sum)
    }
}

// --8<-- [start:add]
/// HBM inputs and output retain their element type and physical layout.
impl<D: Float, S: M + 'static, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Add
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Window::<S>::combine::<_, false, Chips>(device, left, right)
    }
}

impl<'a, 'b, Chips: M, Cluster: M, Slice: M, Elem: M + 'static>
    Module<(
        &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<i32, Chips, Cluster, Slice, Elem>,
    )> for Add
{
    type Output = DmTensor<i32, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<i32, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        Target::<Add, Self::Output>::default().forward(device, (lhs, rhs))
    }
}

impl<'a, 'b, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Y: M>
    Module<(
        &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
        &'b VrfTensor<i32, Chips, Cluster, Slice, Y>,
    )> for Add
{
    type Output = DmTensor<i32, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
            &'b VrfTensor<i32, Chips, Cluster, Slice, Y>,
        ),
    ) -> Self::Output {
        Target::<Add, Self::Output>::default().forward(device, (lhs, rhs))
    }
}

impl<'a, 'b, const T: Tu, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, Elem>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, Elem>,
    )> for Target<Add, DmTensor<f32, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, Elem>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        summed::<T, Unit, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    D: Float,
    DstD: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
    Unit,
>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Target<Add, DmTensor<DstD, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
                "Add requires a positive multiple of 8 elements per slice"
            );
        }
        summed::<T, Unit, _, _, _, _, _, _>(device, lhs.view(), rhs.view())
    }
}

impl<'a, 'b, const T: Tu, DstD: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        &'a DmTensor<bf16, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<f32, Chips, Cluster, Slice, Elem>,
    )> for Target<Add, DmTensor<DstD, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<bf16, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<f32, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let lhs = widen::<T, Unit, _, _, _, _>(&mut *device, lhs);
        streamed::<{ Op::Add }, T, Unit, _, _, _, _, _, _>(device, &lhs, rhs)
    }
}

impl<'a, 'b, const T: Tu, DstD: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        &'a DmTensor<f32, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<bf16, Chips, Cluster, Slice, Elem>,
    )> for Target<Add, DmTensor<DstD, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<f32, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<bf16, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let rhs = widen::<T, Unit, _, _, _, _>(&mut *device, rhs);
        streamed::<{ Op::Add }, T, Unit, _, _, _, _, _, _>(device, lhs, &rhs)
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    D: Float,
    DstD: Float,
    Y: M,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
    Unit,
>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b VrfTensor<f32, Chips, Cluster, Slice, Y>,
    )> for Target<Add, DmTensor<DstD, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b VrfTensor<f32, Chips, Cluster, Slice, Y>,
        ),
    ) -> Self::Output {
        held::<{ Op::Add }, T, Unit, _, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<'a, 'b, const T: Tu, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<i32, Chips, Cluster, Slice, Elem>,
    )> for Target<Add, DmTensor<i32, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<i32, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<i32, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
                "Add requires a positive multiple of 8 elements per slice"
            );
        }
        // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
        let lhs = unsafe {
            lhs.view()
                .reshape::<Chips, Cluster, Slice, Elements<Elem>>()
        };
        // SAFETY: as above.
        let rhs = unsafe {
            rhs.view()
                .reshape::<Chips, Cluster, Slice, Elements<Elem>>()
        };
        let output = ZipWith::<
            DmTensor<i32, Chips, Cluster, Slice, Elements<Elem>>,
            Interleave<m![{ Elements<Elem> } / 8]>,
        >::words(Unit::default(), |pair, ()| pair.zip_add())
        .forward(device, (lhs, rhs, ()));
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

impl<'a, 'b, const T: Tu, Y: M, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
        &'b VrfTensor<i32, Chips, Cluster, Slice, Y>,
    )> for Target<Add, DmTensor<i32, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<i32, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, Chips, Cluster, Slice, Elem>,
            &'b VrfTensor<i32, Chips, Cluster, Slice, Y>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
                "Add requires a positive multiple of 8 elements per slice"
            );
        }
        // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
        let lhs = unsafe {
            lhs.view()
                .reshape::<Chips, Cluster, Slice, Elements<Elem>>()
        };
        let output = ZipWith::<DmTensor<i32, Chips, Cluster, Slice, Elements<Elem>>>::on(
            Unit::default(),
            |x, held| x.add(held),
        )
        .forward(device, (lhs, rhs));
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

impl<'a, 'b, 'c, Chips: M, Cluster: M, Slice: M, Elem: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<bf16, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<bf16, Chips, Cluster, Slice, Elem>,
        &'c VrfTensor<f32, Chips, Cluster, Slice, Y>,
    )> for Target<Add, DmTensor<bf16, Chips, Cluster, Slice, Elem>, Direct<Main>>
{
    type Output = DmTensor<bf16, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs, third): (
            &'a DmTensor<bf16, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<bf16, Chips, Cluster, Slice, Elem>,
            &'c VrfTensor<f32, Chips, Cluster, Slice, Y>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
                "3-operand Add requires a positive multiple of 8 elements per slice"
            );
        }
        if const { innermost_divisible(Elem::MAP, 64) } {
            ZipWith::<Self::Output, Interleave<m![{ Elem } / 64], m![{ Elem } % 64 / 16], 16>>::eights(
                Main,
                |pair, third| pair.narrow().zip_add().widen().plus(third),
            )
            .forward(device, (lhs.view(), rhs.view(), third))
        } else {
            ZipWith::<Self::Output, Interleave<m![{ Elem } / 8]>>::eights(Main, |pair, third| {
                pair.narrow().zip_add().widen().plus(third)
            })
            .forward(device, (lhs.view(), rhs.view(), third))
        }
    }
}

// --8<-- [end:add]
