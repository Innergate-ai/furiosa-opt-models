//! Selection by a mask, and the mask of a window (`Mask`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Interleave, Map, ZipWith};

const NONZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const INSIDE: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::One, BitReq::Ignore, BitReq::Ignore]);

/// Zeroes entries where `mask == 0` by bitwise selection so rejected `NaN`/`Inf` never leaks.
/// `Window` makes the mask instead: with `Broadcast<N>`, one for each entry from zero up to `N`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Mask<Dst, Exec = Direct<Main>, Window = ()>(PhantomData<fn() -> (Dst, Exec, Window)>);

impl<Dst, Exec, Window> Mask<Dst, Exec, Window> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<f32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>)>
    for Mask<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (values, mask): (&'a DmTensor<f32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>),
    ) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        let mask = Map::<DmTensor<i32, X, C, S, E>>::tagged(Main, [Cmp::Equal(0i32); 4], |x| {
            x.and(0).or(Branched::imm(NONZERO, -1))
        })
        .forward(device, mask.view());
        // SAFETY: `i32` and `f32` occupy identical 4-byte cells in identical order for bitwise
        // mask.
        let mask: DmTensorView<'_, f32, X, C, S, E> = unsafe { mask.view().reinterpret() };
        ZipWith::<Self::Output, Interleave<m![{ E } / 8]>>::eights(Main, |pair, ()| {
            pair.bits().zip_and().floats()
        })
        .forward(device, (values.view(), mask, ()))
    }
}

impl<const N: usize, X: M, C: M, S: M, E: AxisName> Module<&DmTensor<i32, X, C, S, Symbol<E>>>
    for Mask<DmTensor<i32, X, C, S, Symbol<E>>, Direct<Main>, Broadcast<N>>
{
    type Output = DmTensor<i32, X, C, S, Symbol<E>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<i32, X, C, S, Symbol<E>>,
    ) -> Self::Output {
        const { assert!(E::SIZE.is_multiple_of(8)) }
        Map::<Self::Output>::tagged(
            Main,
            [
                Cmp::Less(0),
                Cmp::Less(const { N as i32 }),
                Cmp::False,
                Cmp::False,
            ],
            |x| x.and(0).or(Branched::imm(INSIDE, 1)),
        )
        .forward(device, input.view())
    }
}
