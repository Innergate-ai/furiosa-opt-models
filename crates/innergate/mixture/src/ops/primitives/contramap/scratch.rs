//! Data memory to scratchpad memory, whole or one tile of the leading axis.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::SizeOf;

impl<D, Chips, Cluster, Slice, SrcElem, Pe, DstElem>
    Module<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Contramap<SpmTensor<D, Chips, Cluster, Pe, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Pe: M,
    DstElem: M,
{
    type Output = SpmTensor<D, Chips, Cluster, Pe, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        input.to_spm(&mut device.tdma)
    }
}

impl<'a, D, Chips, Cluster, Slice, TileAxis, Inner, Pe, DstElem>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Pair<TileAxis, Inner>>,
        usize,
    )> for Contramap<SpmTensor<D, Chips, Cluster, Pe, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    TileAxis: M + 'static,
    Inner: M,
    Pe: M,
    DstElem: M,
{
    type Output = SpmTensor<D, Chips, Cluster, Pe, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (
            &'a DmTensor<D, Chips, Cluster, Slice, Pair<TileAxis, Inner>>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                TileAxis::SIZE > 0,
                "DM->SPM tile axis must have non-zero size"
            );
        }
        input
            .view()
            .tile::<TileAxis, 1, m![{ TileAxis } = 1 # ({ Symbol<SizeOf<TileAxis>> }), { Inner }]>(
                index % TileAxis::SIZE,
            )
            .to_spm(&mut device.tdma)
    }
}
