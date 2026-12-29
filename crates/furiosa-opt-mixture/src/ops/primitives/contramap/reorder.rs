//! Values that a pass of a Tensor Unit moves: reordered within a slice, copied around a ring of
//! slices, or turned from rows to columns.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, Prefix};
use crate::Module;
use crate::ops::primitives::Term;
use crate::ops::primitives::method::{self, Direct, Main, Sub, TransferMethod};
use crate::tensor::mapping::Packet;

/// Reorders the values of every slice on `Main`, read in the order of `E`.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .main
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit()
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `E`.
impl<'a, 'b, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M, Place: M>
    Module<(
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorViewMut<'b, D, X, C, S, Place>,
    )> for Contramap<DmTensor<D, X, C, S, E>, Direct<Main>>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, D, X, C, S, Source>,
            DmTensorViewMut<'b, D, X, C, S, Place>,
        ),
    ) {
        device
            .main
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_view(place);
    }
}

/// Fills contraction registers with the first rows of `Row`, a number known at run time. The rest
/// keep what they held.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Lane: M, E: M, Row: M>
    Module<(DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>)>
    for Contramap<TrfTensor<D, X, C, S, Lane, E>, Direct<Sub>>
{
    type Output = TrfTensor<D, X, C, S, Lane, E>;

    fn forward(
        &self,
        device: &mut Device,
        (source, count): (DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .to_trf_prefix::<Row, _, _>(count.0)
    }
}

/// The pass of `Main` that lays the first values of two tensors beside each other, in each of `Rows`.
pub struct Woven<Rows>(PhantomData<fn() -> Rows>);

impl<Rows> Clone for Woven<Rows> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Rows> Copy for Woven<Rows> {}

impl<Rows> Default for Woven<Rows> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Rows> method::sealed::Sealed for Woven<Rows> {}
impl<Rows> TransferMethod for Woven<Rows> {}

impl<'a, 'b, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Rows: M, Two: M>
    Module<(
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorView<'b, D, X, C, S, Source>,
    )> for Contramap<DmTensor<D, X, C, S, m![{ Rows }, { Two }]>, Woven<Rows>>
{
    type Output = DmTensor<D, X, C, S, m![{ Rows }, { Two }]>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (
            DmTensorView<'a, D, X, C, S, Source>,
            DmTensorView<'b, D, X, C, S, Source>,
        ),
    ) -> Self::Output {
        const { assert!(Two::SIZE == Term::SIZE, "two tensors lie beside each other") };
        let pair: DmTensor<D, X, C, S, m![{ Rows }, Term]> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(first, second)
            .fetch::<m![{ Rows }, Term], m![1 # 8]>()
            .collect::<m![{ Rows }, Term], m![1 # ({ Symbol<Packet<D>> })]>()
            .transpose::<Rows, m![Term # ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![Term]>()
            .commit();
        // SAFETY: both name which of the two tensors a value is from.
        unsafe { pair.reshape() }
    }
}
