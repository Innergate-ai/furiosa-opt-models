//! Which rows of an HBM tensor a tile in data memory holds, read off the tile's own mapping.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::map::ConstMapping;

/// The leading named axis of a tile's element mapping, and the axis behind it if there is one.
pub trait LeadingAxis: M + Sized {
    type Axis: AxisName;
    type InnerAxis: AxisName;
    /// The mapping's part of the leading axis.
    type Rows: M;
}

/// The axis of a mapping that names none, or no second one.
#[derive(Clone, Debug)]
pub struct NoAxis;

impl AxisName for NoAxis {
    const NAME: Ident = Ident::new("NoAxis");
    const SIZE: usize = 0;
}

impl<const N: usize> LeadingAxis for Broadcast<N> {
    type Axis = NoAxis;
    type InnerAxis = NoAxis;
    type Rows = Self;
}

impl<A: AxisName> LeadingAxis for Symbol<A> {
    type Axis = A;
    type InnerAxis = NoAxis;
    type Rows = Self;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Modulo<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
    type Rows = Modulo<L::Rows, F>;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Stride<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
    type Rows = Stride<L::Rows, F>;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Resize<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
    type Rows = Resize<L::Rows, F>;
}

impl<L: LeadingAxis, F: Count, const KIND: PaddingKind> LeadingAxis for Padding<L, F, KIND> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
    type Rows = Padding<L::Rows, F, KIND>;
}

impl<L: LeadingAxis, R: LeadingAxis> LeadingAxis for Pair<L, R> {
    type Axis = L::Axis;
    type InnerAxis = R::Axis;
    type Rows = L::Rows;
}

/// What HBM holds of a row, under the name the tile gives it.
#[derive(Clone, Debug)]
pub(super) struct MatchedInner<E, I>(PhantomData<(E, I)>);

impl<E: LeadingAxis + 'static, I: M + 'static> AxisName for MatchedInner<E, I> {
    const NAME: Ident = if I::SIZE == E::InnerAxis::SIZE {
        E::InnerAxis::NAME
    } else {
        Ident::new("Inner")
    };
    const SIZE: usize = I::SIZE;
}

/// The axis whose rows a tile of `C`, `S` and `E` takes from HBM's `Cap`, `I` of each.
#[derive(Clone, Debug)]
pub(super) struct TileAxis<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

/// The rows of it the tile holds.
#[derive(Clone, Debug)]
pub(super) struct TileCount<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileAxis<Cap, C, S, E, I>
{
    const NAME: Ident = resolve::<Cap, C, S, E, I>().0;
    const SIZE: usize = resolve::<Cap, C, S, E, I>().1;
}

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileCount<Cap, C, S, E, I>
{
    const NAME: Ident = Ident::new("TileCount");
    const SIZE: usize = {
        let rows = resolve::<Cap, C, S, E, I>().2;
        assert!(
            rows > 0 && Cap::SIZE.is_multiple_of(rows),
            "a tile's rows divide the rows HBM holds"
        );
        rows
    };
}

/// The tiles HBM holds.
pub(super) type Tiles<Cap, C, S, E, I> = m![Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })];
/// The rows of one, as the tile names them.
pub(super) type TileRows<Cap, C, S, E, I> =
    m![({ Symbol<TileAxis<Cap, C, S, E, I>> }) % ({ Symbol<TileCount<Cap, C, S, E, I>> })];
/// One tile of those HBM holds, to read and to write.
pub(super) type ReadTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 # (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];
pub(super) type WriteTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 #{!} (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];

/// The rows of `Inner` each that an HBM tensor of `E` elements holds.
#[derive(Clone, Debug)]
pub(super) struct HbmRows<Cap, E, Inner>(PhantomData<(Cap, E, Inner)>);

impl<Cap: AxisName, E: M + 'static, Inner: M + 'static> AxisName for HbmRows<Cap, E, Inner> {
    const NAME: Ident = Ident::new("HbmRows");
    const SIZE: usize = if Inner::SIZE > 0 && E::SIZE.is_multiple_of(Inner::SIZE) {
        E::SIZE / Inner::SIZE
    } else {
        1
    };
}

/// The name, the size and the rows a tile holds of the axis HBM's rows run along.
const fn resolve<
    Cap: AxisName,
    C: ConstMapping,
    S: ConstMapping,
    E: LeadingAxis + ConstMapping,
    I: ConstMapping,
>() -> (Ident, usize, usize) {
    if E::Axis::SIZE > 1 && !I::MAP.has_axis(type_name::<E::Axis>()) {
        let all = E::MAP.concat(S::MAP).concat(C::MAP);
        let ext = all.axis_extent(type_name::<E::Axis>());
        if ext > 1 && Cap::SIZE.is_multiple_of(ext) {
            return (E::Axis::NAME, E::Axis::SIZE, ext);
        }
        if Cap::SIZE.is_multiple_of(E::Axis::SIZE) {
            return (E::Axis::NAME, E::Axis::SIZE, E::Axis::SIZE);
        }
    }
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.disjoint_axis_dividing(I::MAP, Cap::SIZE) {
        Some(info) => info,
        None => (Ident::new("Tile"), 1, 1),
    }
}
