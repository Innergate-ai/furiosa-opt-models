//! Block counts (`BlockCount`), first blocks (`Bases`) and run lengths (`RunLengths`) of routed
//! dispatch.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::block::{block_within, blocks_above};
use super::word::*;
use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Along, Dealt, Fold, Map, Monoid};

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// `ceil(count / B)` per expert for power-of-two block width `B`, zero for a count of at most `MIN`
/// or above `MAX`. A single destination value totals the counts when none is above one, else it is
/// zero.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BlockCount<
    const B: usize,
    Dst,
    Exec = Direct<Main>,
    const MIN: usize = 0,
    const MAX: usize = { usize::MAX },
>(PhantomData<fn() -> (Dst, Exec)>);

impl<const B: usize, Dst, Exec, const MIN: usize, const MAX: usize>
    BlockCount<B, Dst, Exec, MIN, MAX>
{
    pub const fn new() -> Self {
        const {
            assert!(
                B > 0 && B.is_power_of_two(),
                "BlockCount requires power-of-two B"
            )
        };
        Self(PhantomData)
    }
}

impl<'a, const B: usize, const MIN: usize, const MAX: usize, X: M, C: M, S: M, Elem: M + 'static>
    Module<&'a Dm<i32, X, C, S, Elem>>
    for BlockCount<B, Dm<i32, X, C, S, Elem>, Direct<Main>, MIN, MAX>
{
    type Output = Dm<i32, X, C, S, Elem>;

    fn forward(&self, d: &mut Device, counts: &'a Dm<i32, X, C, S, Elem>) -> Self::Output {
        const { assert!(MIN == 0 || MAX == usize::MAX, "one bound at a time") };
        if const { MIN > 0 } {
            blocks_above::<B, MIN, _, _, _, _>(d, counts.view())
        } else if const { MAX < usize::MAX } {
            block_within::<B, MAX, _, _, _, _>(d, counts.view())
        } else {
            ceil_div_b::<B, _, _, _, _>(d, counts.view())
        }
    }
}

/// How many entries are one when none is more, else zero.
impl<X: M, C: M, S: M, E: AxisName> Module<&DmTensor<i32, X, C, S, Symbol<E>>>
    for BlockCount<1, DmTensor<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<i32, X, C, S, Symbol<E>>,
    ) -> Self::Output {
        const { assert!(E::SIZE.is_multiple_of(8)) }
        let sum = Fold::<
            { Monoid::Sum },
            DmTensor<i32, X, C, S, m![1 # 8]>,
            Along<E, Eights<m![E]>, m![1]>,
        >::tagged(
            Main,
            only(Cmp::Greater(1)),
            |x| x.or(Branched::imm(HIT, -(1 << 20))).narrow(),
            |sum| sum.pad(),
        )
        .forward(device, input.view());
        Map::<Self::Output, Alone<m![1]>>::on(Main, |x| x.max(0)).forward(device, sum.view())
    }
}

/// Exclusive prefix sum of one count a slice: slice `e` receives the counts of slices `0..e`. With
/// `Sizes`, the first row of a slice's blocks of two sizes.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Bases<A, Dst, Exec = Direct<Main>, Sizes = ()>(
    PhantomData<fn() -> (A, Dst, Exec, Sizes)>,
);

impl<A, Dst, Exec, Sizes> Bases<A, Dst, Exec, Sizes> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, A: AxisName, X: M, C: M, V: M>
    Module<(
        &'a Dm<i32, X, C, Symbol<A>, Symbol<A>>,
        &'b VrfTensor<i32, X, C, Symbol<A>, V>,
        &'c VrfTensor<i32, X, C, Symbol<A>, V>,
    )> for Bases<A, Dm<i32, X, C, Symbol<A>, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, Symbol<A>, m![1 # 8]>;

    /// `ids` holds `0..A` on every slice, `own` a slice's index and `counts` its count.
    fn forward(
        &self,
        d: &mut Device,
        (ids, own, counts): (
            &'a Dm<i32, X, C, Symbol<A>, Symbol<A>>,
            &'b VrfTensor<i32, X, C, Symbol<A>, V>,
            &'c VrfTensor<i32, X, C, Symbol<A>, V>,
        ),
    ) -> Self::Output {
        const { assert!(A::SIZE > 1 && V::SIZE == 8) };
        type Later<A> = Symbol<Flat<Symbol<A>>>;
        // SAFETY: renaming the element axis keeps every slice's contents in place.
        let ids = unsafe { ids.view().reshape::<X, C, Symbol<A>, Later<A>>() };
        let bases = Fold::<
            { Monoid::Sum },
            Dm<i32, X, C, Later<A>, m![1 # 8]>,
            Dealt<Alone<Later<A>>, m![1]>,
        >::on(Main, |x| x.rsub(own).shr1(31).mul(counts))
        .forward(d, ids);
        // SAFETY: slice `e` holds the reduction of time step `e`.
        unsafe { bases.reshape() }
    }
}

/// Live entries `clamp(total - start, 0, N)` of each run of `N` slots beginning at `start`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RunLengths<const N: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const N: usize, Dst, Exec> RunLengths<N, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, const N: usize, X: M, C: M, S: M, Elem: M + 'static, V: M>
    Module<(&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>)>
    for RunLengths<N, Dm<i32, X, C, S, Elem>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, Elem>;

    fn forward(
        &self,
        d: &mut Device,
        (starts, total): (&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>),
    ) -> Self::Output {
        const { assert!(N > 0 && Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { starts.view().reshape::<X, C, S, FlatE<Elem>>() };
        let out = Map::<Dm<i32, X, C, S, FlatE<Elem>>>::on(Main, |x| {
            x.rsub(total).max(0).min(const { N as i32 })
        })
        .forward(d, flat);
        // SAFETY: inverse of flattening above.
        unsafe { out.reshape() }
    }
}
