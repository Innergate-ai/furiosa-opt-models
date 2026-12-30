//! Expert assignment counting (`Histogram`), row masking (`MaskActive`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::word::{apart, Eights, FlatE, HIT};
use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Along, Fold, Monoid};

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
pub(super) type FlatRk<R, K> = Symbol<Flat<m![R, K]>>;

/// Counts live `[0..n)` assignments per expert `0..E` into `I[E]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Histogram<E, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (E, Dst, Exec)>);

impl<E, Dst, Exec> Histogram<E, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, E: AxisName, X: M, C: M, S: M, Elem: M + 'static, V: M>
    Module<(&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>)>
    for Histogram<E, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target): (&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>),
    ) -> Self::Output {
        const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat: DmTensorView<'_, i32, X, C, S, FlatE<Elem>> = unsafe { choices.view().reshape() };
        let diff = apart(d, flat, target);
        type All<E> = Along<Flat<E>, Eights<FlatE<E>>, m![1]>;
        Fold::<{ Monoid::Sum }, Self::Output, All<Elem>>::tagged(
            Main,
            [Cmp::Equal(0i32); 4],
            |x| x.and(0).or(Branched::imm(HIT, 1)).narrow(),
            |sum| sum.pad(),
        )
        .forward(d, diff.view())
    }
}
