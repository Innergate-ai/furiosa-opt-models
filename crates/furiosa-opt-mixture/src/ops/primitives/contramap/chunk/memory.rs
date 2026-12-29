//! One chunk of a slice's elements to data memory.

use furiosa_opt_std::prelude::*;

use super::{Contramap, copy_chunk};
use crate::Module;
use crate::ops::primitives::method::{Direct, Sub};

impl<'a, D, X, SrcC, SrcS, SrcE, C, S, Outer, Inner>
    Module<(&'a DmTensor<D, X, SrcC, SrcS, SrcE>, usize)>
    for Contramap<DmTensor<D, X, C, S, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    SrcS: M,
    SrcE: M + 'static,
    C: M,
    S: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = DmTensor<D, X, C, S, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (source, index): (&'a DmTensor<D, X, SrcC, SrcS, SrcE>, usize),
    ) -> Self::Output {
        copy_chunk(device, source, index)
    }
}
