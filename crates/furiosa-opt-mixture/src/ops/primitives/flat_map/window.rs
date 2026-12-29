//! Rows of a table to and from a run of a window in data memory, and rows by a row of offsets.

use furiosa_opt_std::prelude::*;

use super::{FlatMap, check_dm, check_indexed};
use crate::Module;
use crate::ops::primitives::contramap::SubRange;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::SizeOf;

/// Reads bank `.2.1` by row `.3.1` of an offset table into a run of the window.
impl<'a, 'b, const COUNT: usize, D, X, Bank, N, Rows, Rest, Cap, Inner, C, S, Outer, L>
    Module<(
        DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
        (
            &'a HbmTensor<D, X, Pair<Bank, Pair<N, Pair<Symbol<Rows>, Rest>>>>,
            usize,
        ),
        (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
    )> for FlatMap<DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    Bank: M + 'static,
    N: M + 'static,
    Rows: AxisName,
    Rest: M,
    Cap: AxisName,
    Inner: M,
    C: M,
    S: M,
    Outer: M + 'static,
    L: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, SubRange(start), (table, bank), (offsets, row)): (
            Self::Output,
            SubRange<COUNT>,
            (
                &'a HbmTensor<D, X, Pair<Bank, Pair<N, Pair<Symbol<Rows>, Rest>>>>,
                usize,
            ),
            (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
        ),
    ) -> Self::Output {
        const { assert!(Rows::SIZE == COUNT && COUNT <= Cap::SIZE) };
        let bank = table.view().tile::<Bank, 1, m![
            { Bank } = 1 # ({ Symbol<SizeOf<Bank>> }),
            { N },
            Rows,
            { Rest }
        ]>(bank % Bank::SIZE);
        // SAFETY: the bank's rows lead the padded table; count and layout stay.
        let bank = unsafe {
            bank.reshape::<X, m![{ N } # ({ Symbol<SizeOf<Pair<Bank, N>>> }), Rows, { Rest }]>()
        };
        // SAFETY: drops the padding behind the bank's rows.
        let bank = unsafe { bank.reshape::<X, m![{ N }, Rows, { Rest }]>() };
        let offsets = offsets
            .view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { L }]>(row % Outer::SIZE);
        // SAFETY: a read-only view of one row, used within this call.
        let offsets: HbmTensor<i32, X, L> = unsafe { offsets.alias() };
        let tile = dst
            .view_mut()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } #{!} Cap, { Inner }]>(start);
        // SAFETY: the tiles hold the gathered rows in order.
        let tile = unsafe { tile.reshape::<X, C, S, m![Rows #{!} Cap, { Inner }]>() };
        bank.gather::<N, m![Rows, { Rest }]>()
            .by_byte_offsets::<L>(&offsets)
            .to_dm_view(&mut device.tdma, tile);
        dst
    }
}

/// Reads the rows that row `.1.1` of an offset table names.
impl<'a, 'b, D, X, N, Payload, C, S, E, Outer, L>
    Module<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
    )> for FlatMap<DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    Outer: M + 'static,
    L: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, (offsets, row)): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
        ),
    ) -> Self::Output {
        let offsets = offsets
            .view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { L }]>(row % Outer::SIZE);
        // SAFETY: a read-only view of one row, used within this call.
        let offsets: HbmTensor<i32, X, L> = unsafe { offsets.alias() };
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(&offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Reads the first `lengths` rows of every lane.
impl<D: MaterializableScalar, X: M, N: M, Payload: M, Lane: M, Runs: M, C: M, S: M, E: M>
    Module<(
        &HbmTensor<D, X, Pair<N, Payload>>,
        (
            &HbmTensor<i32, X, Pair<Lane, Runs>>,
            &HbmTensor<i32, X, Lane>,
        ),
    )> for FlatMap<DmTensor<D, X, C, S, E>, Tdma>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, (offsets, lengths)): (
            &HbmTensor<D, X, Pair<N, Payload>>,
            (
                &HbmTensor<i32, X, Pair<Lane, Runs>>,
                &HbmTensor<i32, X, Lane>,
            ),
        ),
    ) -> Self::Output {
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<Pair<Lane, Runs>>(offsets)
            .prefix::<Runs, _>(lengths, 0)
            .to_dm(&mut device.tdma)
    }
}

/// Writes bank `.1` from a run of the window by row `.3.1` of an offset table.
impl<'a, 'b, const COUNT: usize, D, X, Bank, N, Rows, Rest, Cap, Inner, C, S, Outer, L>
    Module<(
        HbmTensor<D, X, Pair<Bank, Pair<N, Pair<Symbol<Rows>, Rest>>>>,
        usize,
        (
            &'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
        ),
        (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
    )> for FlatMap<HbmTensor<D, X, Pair<Bank, Pair<N, Pair<Symbol<Rows>, Rest>>>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    Bank: M + 'static,
    N: M + 'static,
    Rows: AxisName,
    Rest: M,
    Cap: AxisName,
    Inner: M,
    C: M,
    S: M,
    Outer: M + 'static,
    L: M,
{
    type Output = HbmTensor<D, X, Pair<Bank, Pair<N, Pair<Symbol<Rows>, Rest>>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, bank, (src, SubRange(start)), (offsets, row)): (
            Self::Output,
            usize,
            (
                &'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
                SubRange<COUNT>,
            ),
            (&'b HbmTensor<i32, X, Pair<Outer, L>>, usize),
        ),
    ) -> Self::Output {
        const { assert!(Rows::SIZE == COUNT && COUNT <= Cap::SIZE) };
        let view = dst.view_mut().tile::<Bank, 1, m![
            { Bank } = 1 #{!} ({ Symbol<SizeOf<Bank>> }),
            { N },
            Rows,
            { Rest }
        ]>(bank % Bank::SIZE);
        // SAFETY: the bank's rows lead the table's other, untouched banks; count and layout stay.
        let view = unsafe {
            view.reshape::<X, m![{ N } # ({ Symbol<SizeOf<Pair<Bank, N>>> }), Rows, { Rest }]>()
        };
        // SAFETY: drops the untouched banks behind the bank's rows.
        let view = unsafe { view.reshape::<X, m![{ N }, Rows, { Rest }]>() };
        let offsets = offsets
            .view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { L }]>(row % Outer::SIZE);
        let tile = src
            .view()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } # Cap, { Inner }]>(start);
        // SAFETY: the tiles hold the rows in order.
        let tile = unsafe { tile.reshape::<X, C, S, m![Rows # Cap, { Inner }]>() };
        view.scatter::<N, m![Rows, { Rest }]>()
            .by_byte_offsets(offsets)
            .from_dm_view(&mut device.tdma, tile);
        dst
    }
}

/// Reads into a run of the window; the others keep what they hold.
impl<const COUNT: usize, D, X, N, Rows, Rest, L, C, S, Cap, Inner>
    Module<(
        DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
        &HbmTensor<D, X, Pair<N, Pair<Symbol<Rows>, Rest>>>,
        &HbmTensor<i32, X, L>,
    )> for FlatMap<DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Rows: AxisName,
    Rest: M,
    L: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut window, SubRange(start), table, offsets): (
            DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
            &HbmTensor<D, X, Pair<N, Pair<Symbol<Rows>, Rest>>>,
            &HbmTensor<i32, X, L>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                COUNT == Rows::SIZE && COUNT <= Cap::SIZE,
                "a gather fills one position of the window's leading axis a gathered row"
            );
            check_indexed::<D, X, N, Pair<Symbol<Rows>, Rest>, X, L, false>();
        }
        check_dm::<C, S>();
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let run = window
            .view_mut()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } #{!} Cap, { Inner }]>(start);
        // SAFETY: `Rows` names the `COUNT` tiled positions; count, stride and padding stay.
        let run = unsafe { run.reshape::<X, C, S, m![Rows #{!} Cap, { Inner }]>() };
        table
            .gather::<N, Pair<Symbol<Rows>, Rest>>()
            .by_byte_offsets::<L>(offsets)
            .to_dm_view(&mut device.tdma, run);
        window
    }
}
