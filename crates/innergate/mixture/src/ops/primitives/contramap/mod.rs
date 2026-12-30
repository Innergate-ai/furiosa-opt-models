//! [`Contramap`]: a tensor moved without computing, over any five-level mapping.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use collective::{Peer, Swap2};
pub use reorder::Woven;
pub(in crate::ops) use view::Prefix;

pub use tile::{LeadingAxis, SubRange};

use crate::Module;
use crate::ops::primitives::method::{SLICES, Tdma, TransferMethod};

use register::check_vrf;

mod chunk;
mod ordered;
pub mod route;
mod collective;
mod register;
mod scratch;
mod slot;
mod reorder;
mod view;
mod tile;

/// The values of a tensor at the places of `Dst`, moved by `Method`. It computes nothing: the
/// destination's mapping names where every value comes from.
///
/// - `Method` is the engine and its route: `Tdma`, `Direct<Sub>` and `Switch<Sub>` into data memory
///   or registers, and `AllGather<Pdma>`, `AllToAll<Pdma>` or `Peer` between chips.
/// - `Walk` names the axes an index picks a tile of, or how a source is read:
///   - `m![A]`: the slices whose digit `A` is the index, or the axis that names the moved rows.
///   - `(N,)`: tile `index` of the leading axis `N`, with the index as it is. A remainder would take
///     one of the few scratchpad words of a loop.
///   - `(Front, N)`: the same behind the digits `Front`.
///   - `Broadcast<COUNT>` in a pair: how many tiles a window takes.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Contramap<Dst, Method: TransferMethod, Walk = ()>(
    PhantomData<fn() -> (Dst, Method, Walk)>,
);

impl<Dst, Method: TransferMethod, Walk> Contramap<Dst, Method, Walk> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// A batch: `N` transfers issued one after the other.
impl<Source, Dst, Method, const N: usize> Module<[Source; N]> for Contramap<[Dst; N], Method>
where
    Method: TransferMethod,
    Contramap<Dst, Method>: Module<Source, Output = Dst>,
{
    type Output = [Dst; N];

    fn forward(&self, device: &mut Device, sources: [Source; N]) -> Self::Output {
        sources.map(|source| Contramap::<Dst, Method>::new().forward(device, source))
    }
}

impl<D, SrcChips, SrcElem, DstChips, DstElem> Module<&HbmTensor<D, SrcChips, SrcElem>>
    for Contramap<HbmTensor<D, DstChips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    SrcChips: M,
    SrcElem: M,
    DstChips: M,
    DstElem: M,
{
    type Output = HbmTensor<D, DstChips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, SrcElem>,
    ) -> Self::Output {
        let mut dst = HbmTensor::new();
        input.view().to_hbm_view(&mut device.tdma, dst.view_mut());
        dst
    }
}

impl<D, Chips, HbmElem, Cluster, Slice, Elem> Module<&HbmTensor<D, Chips, HbmElem>>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    HbmElem: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, HbmElem>) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        input.to_dm(&mut device.tdma)
    }
}

impl<D, Chips, Cluster, Slice, Elem, HbmElem> Module<&DmTensor<D, Chips, Cluster, Slice, Elem>>
    for Contramap<HbmTensor<D, Chips, HbmElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    HbmElem: M,
{
    type Output = HbmTensor<D, Chips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    ) -> Self::Output {
        input.to_hbm(&mut device.tdma)
    }
}

impl<D, SrcChips, SrcCluster, SrcSlice, SrcElem, DstChips, DstCluster, DstSlice, DstElem>
    Module<&DmTensor<D, SrcChips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, DstChips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    SrcChips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M,
    DstChips: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, DstChips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, SrcChips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        input.to_dm(&mut device.tdma)
    }
}

pub(super) fn check_dm_bounds<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}
