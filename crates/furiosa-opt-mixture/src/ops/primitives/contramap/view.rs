use furiosa_opt_std::prelude::*;

use core::marker::PhantomData;

use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::{Direct, Sub, Tdma};

use crate::tensor::mapping::Packet;

/// The first `.0` positions of `Row`, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<Row>(pub usize, PhantomData<fn() -> Row>);

impl<Row> Prefix<Row> {
    pub const fn new(count: usize) -> Self {
        Self(count, PhantomData)
    }
}

/// Loads the part of an HBM tensor that a view selects.
impl<'a, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M>
    Module<HbmTensorView<'a, D, X, Source>> for Contramap<DmTensor<D, X, C, S, E>, Tdma>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: HbmTensorView<'a, D, X, Source>,
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        source.to_dm(&mut device.tdma)
    }
}

/// Loads the first rows into a tensor whose other rows keep their values.
impl<'a, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M, Row: M>
    Module<(
        HbmTensorView<'a, D, X, Source>,
        Prefix<Row>,
        DmTensorViewMut<'a, D, X, C, S, E>,
    )> for Contramap<DmTensor<D, X, C, S, E>, Tdma>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, count, into): (
            HbmTensorView<'a, D, X, Source>,
            Prefix<Row>,
            DmTensorViewMut<'a, D, X, C, S, E>,
        ),
    ) {
        check_dm_bounds::<C, S>();
        source.to_dm_prefix::<Row, _, _, _, _>(&mut device.tdma, into, count.0);
    }
}



/// Fills registers from the part of a tensor that a view selects.
impl<'a, D, V, X: M, C: M, S: M, Source: M, E: M> Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<VrfTensor<V, X, C, S, E>, Direct<Sub>>
where
    D: MaterializableScalar + FetchCast<V>,
    V: VeScalar,
{
    type Output = VrfTensor<V, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<V>> })], m![{ E } % ({ Symbol<Packet<V>> })]>()
            .fetch_cast::<V>()
            .collect::<m![{ E } / ({ Symbol<Packet<V>> })], m![{ E } % ({ Symbol<Packet<V>> })]>()
            .to_vrf()
    }
}

/// Fills contraction registers, `Lane` by `Lane`, from the part of a tensor that a view selects.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Lane: M, E: M>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, E>, Direct<Sub>>
{
    type Output = TrfTensor<D, X, C, S, Lane, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .to_trf()
    }
}

/// Turns columns into rows: a packet across `Column` leaves as one value of each of its rows.
impl<'a, 'b, X: M, C: M, S: M, Source: M, Column, Pad, Row, const KIND: PaddingKind>
    Module<(
        DmTensorView<'a, bf16, X, C, S, Source>,
        DmTensorViewMut<'b, bf16, X, C, S, Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>>,
    )>
    for Contramap<
        DmTensor<bf16, X, C, S, Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>>,
        Direct<Sub>,
    >
where
    Column: AxisName,
    Pad: Count + 'static,
    Row: AxisName,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, into): (
            DmTensorView<'a, bf16, X, C, S, Source>,
            DmTensorViewMut<
                'b,
                bf16,
                X,
                C,
                S,
                Pair<Padding<Symbol<Column>, Pad, KIND>, Symbol<Row>>,
            >,
        ),
    ) {
        const {
            assert!(
                Column::SIZE.is_multiple_of(16) && Row::SIZE.is_multiple_of(4),
                "a turn moves 16 columns by 4 rows at a time"
            );
        }
        device
            .sub
            .begin(source)
            .fetch::<m![Column / 16, Row], m![Column % 16]>()
            .collect::<m![Column / 16, Row], m![Column % 16]>()
            .transpose::<m![Column / 16, Row / 4, Column % 16], m![Row % 4 # 16]>()
            .commit_trim::<m![Row % 4]>()
            .commit_view(into);
    }
}
