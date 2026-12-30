//! Rows gathered by byte offset or by position.

use crate::Module;
use crate::ops::primitives::flat_map::{check_dm, check_indexed};
use crate::ops::primitives::method::{Target, Tdma};
use furiosa_opt_std::prelude::*;


/// Rows selected by index: rows of a row list, a dense tensor or key and value storage at aligned
/// byte offsets, one lane group of at most eight rows a transfer, and the rows of a paged history.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Gather;

/// Derives the gather/scatter domain from an SPM index's `(cluster, pe, element)` placement.
pub trait PosDomain<Elem: M>: M + Sized {
    type Domain: M;
}

impl<const N: usize, Elem: M> PosDomain<Elem> for Broadcast<N> {
    type Domain = Elem;
}


impl<A: AxisName, Elem: M> PosDomain<Elem> for Symbol<A> {
    type Domain = Pair<Symbol<A>, Elem>;
}


impl<L: M, R: M, Elem: M> PosDomain<Elem> for Pair<L, R> {
    type Domain = Pair<Pair<L, R>, Elem>;
}


impl<L: PosDomain<Elem>, F: Count + 'static, const KIND: PaddingKind, Elem: M> PosDomain<Elem>
    for Padding<L, F, KIND>
{
    type Domain = L::Domain;
}






impl<'a, 'b, 'c, D, X, N, Payload, IdxC, IdxPe, IdxE, Batch, Sparse, C, S, E>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
        &'c HbmTensor<i32, X, Batch>,
    )> for Target<Gather, DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxPe: PosDomain<IdxE>,
    IdxC: PosDomain<IdxPe::Domain, Domain = Pair<Batch, Sparse>>,
    IdxE: M,
    Batch: M,
    Sparse: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, positions, lengths): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b SpmTensor<i32, X, IdxC, IdxPe, IdxE>,
            &'c HbmTensor<i32, X, Batch>,
        ),
    ) -> Self::Output {
        const { check_indexed::<D, X, N, Payload, X, Pair<Batch, Sparse>, false>() };
        check_dm::<C, S>();
        table
            .gather::<N, Payload>()
            .by_positions::<Pair<Batch, Sparse>>(positions)
            .prefix::<Sparse, _>(lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma)
    }
}


