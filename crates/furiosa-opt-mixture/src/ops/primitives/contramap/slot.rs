//! Tiles of a slice's elements read and written by the Main unit, whole flits at a time.

use furiosa_opt_std::prelude::*;

use super::chunk::DmChunks;
use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::mapping::Packet;

/// Writes tile `.1` of the leading axis; the others keep what they hold.
impl<'a, D, X, C, S, Cap, Inner>
    Module<(
        DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, X, C, S, Inner>,
    )> for Contramap<DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, X, C, S, Inner>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot write requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = dst
            .view_mut()
            .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index);
        device
            .main
            .begin(src.view())
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit_view(view);
        dst
    }
}

/// Reads tile `.1` of the leading axis.
impl<'a, D, X, C, S, Cap, Inner> Module<(&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize)>
    for Contramap<DmTensor<D, X, C, S, Inner>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Inner>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot read requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = src
            .view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index)
            .unpad::<m![Cap = 1, { Inner }]>();
        device
            .main
            .begin(view)
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    }
}

/// Reads tile `.1` of `Lead` rows where the rows are the pairs `[Cap, Rest]`.
impl<'a, D, X, C, S, Cap, Rest, Lead, Inner>
    Module<(
        &'a DmTensor<D, X, C, S, Pair<Pair<Symbol<Cap>, Rest>, Inner>>,
        usize,
    )> for Contramap<DmTensor<D, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Rest: M + 'static,
    Lead: M + 'static,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, X, C, S, Pair<Pair<Symbol<Cap>, Rest>, Inner>>,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!((Cap::SIZE * Rest::SIZE).is_multiple_of(Lead::SIZE));
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot read requires a flit-aligned inner payload"
            );
        }
        type Tiles<Cap, Rest, Lead> = DmChunks<Pair<Symbol<Cap>, Rest>, Lead>;
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        // SAFETY: re-pairing keeps the element order.
        let view = unsafe {
            src.view()
                .reshape::<X, C, S, m![{ Tiles<Cap, Rest, Lead> }, { Lead }, { Inner }]>()
        };
        let view = view
            .tile::<Tiles<Cap, Rest, Lead>, 1, m![
                { Tiles<Cap, Rest, Lead> } = 1 # ({ Tiles<Cap, Rest, Lead> }),
                { Lead },
                { Inner }
            ]>(index)
            .unpad::<m![{ Tiles<Cap, Rest, Lead> } = 1, { Lead }, { Inner }]>();
        device
            .main
            .begin(view)
            .fetch::<m![{ Lead }, { Time<D, Inner> }], Pkt<D, Inner>>()
            .collect::<m![{ Lead }, { Time<D, Inner> }], Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    }
}

/// Reads tile `.1.1` of the axis behind the leading one, across all of that one.
impl<'a, D, X, C, S, Outer, Cap, Inner>
    Module<(
        &'a DmTensor<D, X, C, S, Pair<Outer, Pair<Symbol<Cap>, Inner>>>,
        ((), usize),
    )> for Contramap<DmTensor<D, X, C, S, Pair<Outer, Inner>>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Outer: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), index)): (
            &'a DmTensor<D, X, C, S, Pair<Outer, Pair<Symbol<Cap>, Inner>>>,
            ((), usize),
        ),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(
                Cap::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM inner chunk read requires a flit-aligned payload"
            );
        }
        type Time<D, O, I> = m![{ O }, { I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = src
            .view()
            .tile::<m![Cap], 1, m![{ Outer }, Cap = 1 # Cap, { Inner }]>(index);
        device
            .main
            .begin(view)
            .fetch::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    }
}
