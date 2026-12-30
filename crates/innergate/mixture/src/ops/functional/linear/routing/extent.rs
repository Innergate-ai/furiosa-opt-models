//! Loop bounds a device computed.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;

/// What a stored count, at most `Max::SIZE`, holds past its first `SKIP`, as a loop bound.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Extent<Max, const SKIP: usize = 0>(PhantomData<fn() -> Max>);

impl<Max, const SKIP: usize> Extent<Max, SKIP> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<X: M, Max: M, const SKIP: usize> Module<&HbmTensor<i32, X, m![1]>> for Extent<Max, SKIP> {
    type Output = usize;

    fn forward(&self, _: &mut Device, count: &HbmTensor<i32, X, m![1]>) -> Self::Output {
        let left = count.extent::<Max>() as i32 - SKIP as i32;
        if left > 0 { left as usize } else { 0 }
    }
}

/// What a count holds past its first `index` spans of `Max`, at most one span.
impl<Max: M, const SKIP: usize> Module<(usize, usize)> for Extent<Max, SKIP> {
    type Output = usize;

    fn forward(&self, _: &mut Device, (count, index): (usize, usize)) -> Self::Output {
        let left = count as i32 - (index * Max::SIZE + SKIP) as i32;
        if left <= 0 {
            0
        } else if (left as usize) < Max::SIZE {
            left as usize
        } else {
            Max::SIZE
        }
    }
}
