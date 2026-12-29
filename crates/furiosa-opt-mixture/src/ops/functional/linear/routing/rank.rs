//! Rank of every choice among the earlier choices of its expert (`Rank`), and the same from products
//! over blocks of rows.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::count::FlatRk;
use super::word::{HIT, InTurn, apart};
use crate::Module;
use crate::ops::functional::linear::prefix::PrefixSum;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Along, Dense, Fold, Map, Monoid, Packets, ZipWith};

pub use block::{Blocks, In32, Out32};

mod block;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Computes each live assignment's stable rank within its expert in `(choice, row)` order.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Rank<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> Rank<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, X: M, C: M, S: M, R: AxisName, K: AxisName, V: M>
    Module<(
        &'a Dm<i32, X, C, S, m![R, K]>,
        &'b VrfTensor<i32, X, C, S, V>,
        &'c VrfTensor<i32, X, C, S, V>,
    )> for Rank<Dm<i32, X, C, S, m![R]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![R]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target, prev_cnt): (
            &'a Dm<i32, X, C, S, m![R, K]>,
            &'b VrfTensor<i32, X, C, S, V>,
            &'c VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                K::SIZE > 0
                    && K::SIZE.is_multiple_of(8)
                    && R::SIZE > 0
                    && R::SIZE.is_multiple_of(8)
            );
        }
        // SAFETY: flattening `[R, K]` preserves slice ownership and contiguous element order.
        let flat: DmTensorView<'_, i32, X, C, S, FlatRk<R, K>> =
            unsafe { choices.view().reshape() };
        let diff = apart(d, flat, target);
        // SAFETY: inverse of `[R, K]` flattening above.
        let diff_2d = unsafe { diff.view().reshape::<X, C, S, m![R, K]>() };
        type PerRow<R, K> = Along<K, Packets<m![R, K / 8], m![K % 8]>, m![R], Dense>;
        let hit_r = Fold::<{ Monoid::Sum }, Dm<i32, X, C, S, m![R]>, PerRow<R, K>>::tagged(
            Main,
            [Cmp::Equal(0i32); 4],
            |x| x.and(0).or(Branched::imm(HIT, 1)).narrow(),
            |sum| sum.pad(),
        )
        .forward(d, diff_2d);
        let incl_r =
            PrefixSum::<R, Dm<i32, X, C, S, Symbol<R>>, Direct<Main>>::new().forward(d, &hit_r);
        let excl = ZipWith::<Self::Output, InTurn<m![R]>>::words(Main, |pair, ()| pair.zip_sub())
            .forward(d, (incl_r.view(), hit_r.view(), ()));
        Map::<Self::Output>::on(Main, |x| x.add(prev_cnt)).forward(d, excl.view())
    }
}
