//! Folds over slices next to each other, and over slices that each take a part of the result.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{CanTransitionTo, InterSliceReduce, IntraSliceStage, Tag};
use furiosa_opt_std::prelude::*;

use super::{Fold, Monoid, Reduced};
use crate::Module;
use crate::ops::primitives::Lanes;
use crate::ops::primitives::float::Stored;
use crate::ops::primitives::method::TensorUnit;
use crate::ops::primitives::pass::{
    Alone, Destination, Eight, Eights, Fetching, Keep, OfEights, Order, read, tagging,
};

/// Aligned blocks of `2^depth` slices, read in `Order`: all slices of a block hold its result. The
/// depth is known at run time.
///
/// `Fold::<{ Monoid::Sum }, Dst, Neighbors<InOrder<f32, Elem>>>::new(Main).forward(device, (part, depth))`
pub struct Neighbors<Order>(PhantomData<fn() -> Order>);

/// An axis held a value a slice, read in `Order`: the slices combine theirs, and the axes of the
/// packets that the destination's slices name go to a slice each. `Folds` packets of a slice are left.
pub struct Dealt<Order, Folds>(PhantomData<fn() -> (Order, Folds)>);

impl<const BY: Monoid, Dst: Destination, O: Order> Fold<BY, Dst, Neighbors<O>> {
    pub const fn new<Unit: TensorUnit>(unit: Unit) -> Fold<BY, Dst, Neighbors<O>, Unit> {
        Fold(unit, (), PhantomData)
    }
}

impl<'a, const BY: Monoid, const T: Tu, In, Out, Chip, Cluster, Slice, Source, Elem, O, Unit>
    Module<(DmTensorView<'a, In, Chip, Cluster, Slice, Source>, usize)>
    for Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Elem>, Neighbors<O>, Unit>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Stored<Lane = f32>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, depth): (DmTensorView<'a, In, Chip, Cluster, Slice, Source>, usize),
    ) -> Self::Output {
        let stream = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce_span(const { BY.across() }, depth)
            .vector_final();
        O::Kept::trim::<_, Out, _, _, _, _, _>(stream).commit()
    }
}

impl<const BY: Monoid, Dst: Destination, O: Order, Folds: M> Fold<BY, Dst, Dealt<O, Folds>> {
    /// Folds `f` of a stream of what the lanes of `Dst` hold.
    pub const fn on<const T: Tu, Slice: M, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, Dst, Dealt<O, Folds>, Unit, Eights<F, Alone, Dst::Lane>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                O::Time,
                O::Packet,
                Dst::Lane,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, Eights::new(None, f), PhantomData)
    }
}

impl<
    'a,
    const BY: Monoid,
    const T: Tu,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    O,
    Folds,
    Unit,
    F,
    Stage,
    Stashed,
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Dealt<O, Folds>,
        Unit,
        Eights<F, Alone, Out::Lane>,
    >
where
    In: MaterializableScalar + FetchCast<Out::Lane>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Folds: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, Out::Lane>,
    ) -> Eight<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        O::Time,
        O::Packet,
        Out::Lane,
        Stashed,
    >,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    type Output = DmTensor<Out, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let input = read::<T, O, _, _, _, _, _, _>(Unit::context(device), input);
        let mapped = (self.1.f)(Lanes(input.vector_intra_slice_tag(tagging(self.1.tags))));
        let folded = Out::Lane::across::<BY, T, _, _, _, _, To, _, Folds, _, _>(mapped);
        O::Kept::trim::<_, Out, _, _, _, _, _>(folded).commit()
    }
}
