//! One chunk of a slice's elements to its tensor register.

use furiosa_opt_std::prelude::*;

use super::DmChunks;
use crate::Module;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub, TRF};
use crate::tensor::map::{ConstMap, ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;

/// The elements of a source row in a chunk `E`: a chunk holds whole rows.
type Row<In> = Symbol<SizeOf<In>>;
type Chunks<Out, In, L, E> = DmChunks<Pair<Out, In>, Pair<L, E>>;
type Time<D, L, E> = m![{ L }, { E } / ({ Symbol<Packet<D>> })];
type Flit<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];

impl<D, X, SrcC, SrcS, Out, In, C, S, Lane, E>
    Module<(&DmTensor<D, X, SrcC, SrcS, Pair<Out, In>>, usize)>
    for Contramap<TrfTensor<D, X, C, S, Lane, E>, Direct<Sub>>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    SrcS: M,
    Out: ConstMapping + 'static,
    In: ConstMapping + 'static,
    C: M,
    S: M,
    Lane: ConstMapping + 'static,
    E: ConstMapping + 'static,
{
    type Output = TrfTensor<D, X, C, S, Lane, E>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&DmTensor<D, X, SrcC, SrcS, Pair<Out, In>>, usize),
    ) -> Self::Output {
        const {
            assert!(
                Lane::SIZE * E::SIZE * D::BITS / 8 <= TRF
                    && E::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "a chunk fits the tensor register in whole flits"
            );
            assert!(
                SrcC::SIZE == C::SIZE && SrcS::SIZE == S::SIZE,
                "every slice keeps its own elements"
            );
            assert!(
                keeps_rows(Out::MAP, In::MAP, Lane::MAP, E::MAP),
                "a chunk holds the source's rows, whole and in their order"
            );
        }
        let chunk = index % const { Out::SIZE * In::SIZE / (Lane::SIZE * E::SIZE) };
        // SAFETY: the source's rows are the chunks' in order.
        let chunks = unsafe {
            src.view().reshape::<X, C, S, m![
                { Chunks<Out, In, Lane, E> },
                { E } / ({ Row<In> }),
                { Lane },
                { E } % ({ Row<In> })
            ]>()
        };
        device
            .sub
            .begin(chunks.tile::<Chunks<Out, In, Lane, E>, 1, m![
                { Chunks<Out, In, Lane, E> } = 1 # ({ Chunks<Out, In, Lane, E> }),
                { E } / ({ Row<In> }),
                { Lane },
                { E } % ({ Row<In> })
            ]>(chunk))
            .fetch::<Time<D, Lane, E>, Flit<D, E>>()
            .collect::<Time<D, Lane, E>, Flit<D, E>>()
            .to_trf()
    }
}

/// Whether a chunk's rows `[E / In, Lane]` and their elements are the source's `Out` and `In`.
const fn keeps_rows(out: ConstMap, row: ConstMap, lane: ConstMap, elem: ConstMap) -> bool {
    let Some((head, tail)) = elem.try_split_tail(row.size()) else {
        return false;
    };
    let rows = head.concat(lane);
    head.disjoint(lane)
        && head.disjoint(tail)
        && lane.disjoint(tail)
        && out.size().is_multiple_of(rows.size())
        && out.descending_strides()
        && rows.descending_strides()
        && out.preserves_order(rows)
        && rows.preserves_order(out)
        && row.descending_strides()
        && tail.descending_strides()
        && row.preserves_order(tail)
        && tail.preserves_order(row)
}
