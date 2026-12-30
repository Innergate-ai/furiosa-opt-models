//! The expert that owns every block (`Owners`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::word::{Eights, HIT, MISS, apart, both, mask, total};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Fold, Map, Monoid, Slices};

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Expands exclusive block bases and raw counts into `(block -> expert, live rows / block)`.
/// `Places` names the places of a packed table whose holders are asked for.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Owners<const B: usize, Dst, Exec = Direct<Main>, Places = ()>(
    PhantomData<fn() -> (Dst, Exec, Places)>,
);

impl<const B: usize, Dst, Exec, Places> Owners<B, Dst, Exec, Places> {
    pub const fn new() -> Self {
        const {
            assert!(
                B > 0 && B.is_power_of_two(),
                "Owners requires power-of-two B"
            )
        };
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, 'd, const B: usize, E: AxisName, X: M, C: M, S: M, V: M>
    Module<(
        &'a Dm<i32, X, C, S, Symbol<E>>,
        &'b Dm<i32, X, C, S, Symbol<E>>,
        &'c Dm<i32, X, C, S, Symbol<E>>,
        &'d VrfTensor<i32, X, C, S, V>,
    )> for Owners<B, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        d: &mut Device,
        (bases, ends, exp_ids, blk_id): (
            &'a Dm<i32, X, C, S, Symbol<E>>,
            &'b Dm<i32, X, C, S, Symbol<E>>,
            &'c Dm<i32, X, C, S, Symbol<E>>,
            &'d VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const { assert!(B > 0 && B.is_power_of_two() && E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let past = apart(d, bases.view(), blk_id);
        let begun = mask(d, past.view(), Cmp::Greater(0), MISS);
        let left = apart(d, ends.view(), blk_id);
        let open = mask(d, left.view(), Cmp::Greater(0), HIT);
        let hit = both(d, begun.view(), open.view());
        let own = both(d, exp_ids.view(), hit.view());
        total(d, own.view())
    }
}

impl<'a, 'b, const B: usize, X: M, C: M, S: M, DstS: M, G: AxisName, V: M>
    Module<(
        &'a Dm<i32, X, C, S, Symbol<G>>,
        &'b VrfTensor<i32, X, C, S, V>,
    )> for Owners<B, Dm<i32, X, C, DstS, Symbol<G>>, Direct<Main>>
{
    type Output = Dm<i32, X, C, DstS, Symbol<G>>;

    /// Expert `e` lies on slice `e`: a block's owner is the number of experts ending at or before it.
    fn forward(
        &self,
        d: &mut Device,
        (blocks, end): (
            &'a Dm<i32, X, C, S, Symbol<G>>,
            &'b VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const { assert!(G::SIZE > 0 && G::SIZE.is_multiple_of(8) && S::SIZE > 1) };
        let later = Fold::<{ Monoid::Sum }, Self::Output, Slices<Eights<m![G]>>>::on(Main, |x| {
            x.sub(end).shr1(31)
        })
        .forward(d, blocks.view());
        Map::<Self::Output>::on(Main, |x| {
            x.rsub(const { S::SIZE as i32 })
                .min(const { S::SIZE as i32 - 1 })
        })
        .forward(d, later.view())
    }
}
