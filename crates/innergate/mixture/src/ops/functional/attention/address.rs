//! Checked position-to-byte-offset conversion (`Offsets<STRIDE>`) without DMA.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::Map;
use crate::ops::primitives::method::{Direct, Main};

const NEGATIVE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const TOO_LARGE: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::One, BitReq::Ignore, BitReq::Ignore]);
const IN_RANGE: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

/// Converts valid positions `0 <= pos <= i32::MAX / STRIDE` into `pos * STRIDE` on `Main` VE,
/// mapping out-of-range inputs to negative sentinel `-1` instead of clamping to slot `0`.
/// `Keys`, `(Broadcast<SPAN>, Broadcast<MASK>)`, reads the positions from the bits `MASK` of keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Offsets<const STRIDE: usize, Dst, Exec = Direct<Main>, Keys = ()>(
    PhantomData<fn() -> (Dst, Exec, Keys)>,
);

impl<const STRIDE: usize, Dst, Exec, Keys> Offsets<STRIDE, Dst, Exec, Keys> {
    pub const fn new() -> Self {
        const { assert_stride::<STRIDE>() };
        Self(PhantomData)
    }
}

impl<'a, const STRIDE: usize, X: M, C: M, S: M, E: M + 'static>
    Module<&'a DmTensor<i32, X, C, S, E>>
    for Offsets<STRIDE, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        positions: &'a DmTensor<i32, X, C, S, E>,
    ) -> Self::Output {
        const {
            assert_stride::<STRIDE>();
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        let max_pos = (i32::MAX as usize / STRIDE) as i32;
        // SAFETY: flattening preserves slice ownership and contiguous slot coordinates.
        let flat = unsafe { positions.view().reshape::<X, C, S, FlatE<E>>() };
        let out = Map::<DmTensor<i32, X, C, S, FlatE<E>>>::tagged(
            Main,
            [
                Cmp::Less(0i32),
                Cmp::Greater(max_pos),
                Cmp::False,
                Cmp::False,
            ],
            |x| {
                x.or(Branched::imm(NEGATIVE, -1i32))
                    .mul(Branched::imm(IN_RANGE, STRIDE as i32))
                    .min(Branched::imm(TOO_LARGE, -1i32))
            },
        )
        .forward(device, flat);
        // SAFETY: inverse of the local flattening above, preserving every slot coordinate.
        unsafe { out.reshape() }
    }
}

const fn assert_stride<const STRIDE: usize>() {
    assert!(
        STRIDE > 0,
        "Offsets requires a positive physical byte stride"
    );
    assert!(
        STRIDE <= i32::MAX as usize,
        "Offsets stride exceeds signed 32-bit byte offset range"
    );
}
