//! Word-wise passes the block planners share.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Along, Fold, Interleave, Map, Monoid, Packets, ZipWith};

/// The values that pass the first of a pass's comparisons, and those that do not.
pub(super) const HIT: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
pub(super) const MISS: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// The elements of a slice in their own order.
pub(super) type Eights<E> = Packets<m![{ E } / 8], m![{ E } % 8]>;
/// Rows of one value, a packet each.
pub(super) type Alone<R> = Packets<R, m![1 # 8]>;
/// The elements of a slice in one axis.
pub(super) type FlatE<E> = m![{ Symbol<Flat<E>> }];
/// Two tensors in turn, a packet of each.
pub(super) type InTurn<E> = Interleave<m![{ E } / 8]>;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Tags the values that pass `comparison`.
pub(super) const fn only(comparison: Cmp<i32>) -> [Cmp<i32>; 4] {
    [comparison, Cmp::False, Cmp::False, Cmp::False]
}

pub(super) fn ceil_div_b<const B: usize, X: M, C: M, S: M, Elem: M + 'static>(
    device: &mut Device,
    counts: DmTensorView<'_, i32, X, C, S, Elem>,
) -> Dm<i32, X, C, S, Elem> {
    const {
        assert!(B > 0 && B.is_power_of_two() && Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8));
    }
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { counts.reshape::<X, C, S, FlatE<Elem>>() };
    let clamped =
        Map::<Dm<i32, X, C, S, FlatE<Elem>>>::on(Main, |x| x.max(0)).forward(device, flat);
    let out = Map::<Dm<i32, X, C, S, FlatE<Elem>>>::on(Main, |x| {
        x.add((B - 1) as i32)
            .shr1(const { B.trailing_zeros() as i32 })
    })
    .forward(device, clamped.view());
    // SAFETY: inverse of flattening above.
    unsafe { out.reshape() }
}

/// The bits both tensors have set.
pub(super) fn both<X: M, C: M, S: M, E: M>(
    device: &mut Device,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
) -> Dm<i32, X, C, S, E> {
    ZipWith::<Dm<i32, X, C, S, E>, InTurn<E>>::words(Main, |pair, ()| pair.zip_and())
        .forward(device, (a, b, ()))
}

/// The bits either tensor has set.
pub(super) fn either<X: M, C: M, S: M, E: M>(
    device: &mut Device,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
) -> Dm<i32, X, C, S, E> {
    ZipWith::<Dm<i32, X, C, S, E>, InTurn<E>>::words(Main, |pair, ()| pair.zip_or())
        .forward(device, (a, b, ()))
}

/// The sum of a slice's values.
pub(super) fn total<E: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    src: DmTensorView<'_, i32, X, C, S, m![E]>,
) -> Dm<i32, X, C, S, m![1 # 8]> {
    Fold::<{ Monoid::Sum }, Dm<i32, X, C, S, m![1 # 8]>, Along<E, Eights<m![E]>, m![1]>>::on(
        Main,
        |x| x.narrow(),
        |sum| sum.pad(),
    )
    .forward(device, src)
}

/// All ones for the values whose tag matches `guard`, zero for the others.
pub(super) fn mask<X: M, C: M, S: M, E: M>(
    device: &mut Device,
    src: DmTensorView<'_, i32, X, C, S, E>,
    comparison: Cmp<i32>,
    guard: TagGuard,
) -> Dm<i32, X, C, S, E> {
    Map::<Dm<i32, X, C, S, E>>::tagged(Main, [comparison; 4], |x| {
        x.and(0).or(Branched::imm(guard, -1))
    })
    .forward(device, src)
}

/// How far each value is past the one in registers, held at the bounds of an I32.
pub(super) fn apart<X: M, C: M, S: M, E: M, V: M>(
    device: &mut Device,
    src: DmTensorView<'_, i32, X, C, S, E>,
    from: &VrfTensor<i32, X, C, S, V>,
) -> Dm<i32, X, C, S, E> {
    Map::<Dm<i32, X, C, S, E>>::on(Main, |x| x.sub_sat(from)).forward(device, src)
}
