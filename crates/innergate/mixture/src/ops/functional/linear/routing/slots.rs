//! The block slot of every choice (`Slots`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::word::{Eights, InTurn, MISS, apart, either, mask};
use crate::Module;
use crate::ops::functional::activation::elementwise::{Flat, Transpose2d};
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{
    Columns, Contramap, Fold, Map, Monoid, Ordered, Packets, Slices, ZipWith,
};

use rows::row_slots;

mod lists;
mod rows;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Maps each live choice `(id, rank)` to its unique block slot `B * base[id] + rank`. `Lists` names
/// the axis of the choices when they are lists of rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Slots<const B: usize, Dst, Exec = Direct<Main>, Lists = ()>(
    PhantomData<fn() -> (Dst, Exec, Lists)>,
);

impl<const B: usize, Dst, Exec, Lists> Slots<B, Dst, Exec, Lists> {
    pub const fn new() -> Self {
        const { assert!(B > 0, "Slots requires positive B") };
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, 'd, const B: usize, X: M, C: M, SrcS: M, DstS: M, R: AxisName, K: AxisName, V: M>
    Module<(
        &'a Dm<i32, X, C, SrcS, m![R, K]>,
        &'b VrfTensor<i32, X, C, SrcS, V>,
        &'c Dm<i32, X, C, SrcS, m![R]>,
        &'d VrfTensor<i32, X, C, SrcS, V>,
    )> for Slots<B, Dm<i32, X, C, DstS, m![R, K]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, DstS, m![R, K]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target, excl_rank, base): (
            &'a Dm<i32, X, C, SrcS, m![R, K]>,
            &'b VrfTensor<i32, X, C, SrcS, V>,
            &'c Dm<i32, X, C, SrcS, m![R]>,
            &'d VrfTensor<i32, X, C, SrcS, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                B > 0
                    && SrcS::SIZE == DstS::SIZE
                    && R::SIZE > 0
                    && R::SIZE.is_multiple_of(8)
                    && K::SIZE > 0
                    && K::SIZE.is_multiple_of(8)
            );
        }
        if const { B == 1 } {
            return row_slots(d, (choices, target, excl_rank, base));
        }
        type FlatRK<R, K> = m![{ Symbol<Flat<m![R, K]>> }];
        let first =
            Map::<Dm<i32, X, C, SrcS, m![R]>>::on(Main, |x| x.and(0).add(base).mul(B as i32))
                .forward(d, excl_rank.view());
        let slots_r =
            ZipWith::<Dm<i32, X, C, SrcS, m![R]>, InTurn<m![R]>>::words(Main, |pair, ()| {
                pair.zip_add()
            })
            .forward(d, (first.view(), excl_rank.view(), ()));
        let slot_col = Transpose2d::<Dm<i32, X, C, SrcS, m![R, 1 # 8]>>::new().forward(d, &slots_r);
        type Repeated<R, K> =
            Packets<m![R, K / 2, K % 2], m![1 # 8], Columns<m![R, K / 2], m![K % 2]>>;
        let slot_bc_p =
            Contramap::<Dm<i32, X, C, SrcS, m![R, K / 2, K % 2]>, Ordered<Repeated<R, K>>>::new()
                .forward(d, slot_col.view());
        // SAFETY: flattening `[R, K]` preserves slice ownership and contiguous element order.
        let ch_f = unsafe { choices.view().reshape::<X, C, SrcS, FlatRK<R, K>>() };
        let diff_f = apart(d, ch_f, target);
        let missed = mask(d, diff_f.view(), Cmp::Equal(0), MISS);
        // SAFETY: flattening `[R, K / 2, K % 2]` preserves slice ownership and element order.
        let slot_bc_f = unsafe { slot_bc_p.view().reshape::<X, C, SrcS, FlatRK<R, K>>() };
        let cand = either(d, slot_bc_f, missed.view());
        let reduced = Fold::<
            { Monoid::Max },
            Dm<i32, X, C, DstS, FlatRK<R, K>>,
            Slices<Eights<FlatRK<R, K>>>,
        >::new(Main)
        .forward(d, cand.view());
        // SAFETY: inverse of `[R, K]` flattening above.
        unsafe { reduced.reshape() }
    }
}
