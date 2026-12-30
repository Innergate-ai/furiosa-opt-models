//! Compile-time `SwitchConfig` resolution and switch-routed `Dm -> Dm|Trf|Vrf` transfers.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::Module;
use crate::ops::primitives::method::{Switch, TensorUnit};
use crate::tensor::map::{ConstMapping, SizeOf};

pub use config::Route;
use stream::switch_dm;

mod broadcast;
mod config;
mod permuted;
mod stream;

/// Relabels matching-size `Broadcast<N>` slice slots in `Self` to `Dst`'s axes before `.switch()`.
pub trait AlignSlice<Dst: M>: M + Sized {
    type Aligned: M;
}

impl<const SIZE: usize, Dst: M> AlignSlice<Dst> for Broadcast<SIZE> {
    type Aligned = Dst;
}

impl<A: AxisName, Dst: M> AlignSlice<Dst> for Symbol<A> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Stride<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Modulo<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, const KIND: PaddingKind, Dst: M> AlignSlice<Dst> for Padding<L, F, KIND> {
    type Aligned = Self;
}

impl<SL, SR, Dst> AlignSlice<Dst> for Pair<SL, SR>
where
    SL: AlignSlice<Stride<Dst, Symbol<SizeOf<SR>>>>,
    SR: AlignSlice<Modulo<Dst, Symbol<SizeOf<SR>>>> + 'static,
    Dst: M,
{
    type Aligned = Pair<SL::Aligned, SR::Aligned>;
}

impl<const T: Tu, Unit, D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(Unit::context(device), view)
    }
}
