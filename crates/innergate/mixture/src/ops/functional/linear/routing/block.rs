//! Blocks of routed rows in two sizes: wide blocks above a row count, narrow ones at or under it.

use furiosa_opt_std::prelude::*;

use super::Bases;
use super::word::{Alone, HIT, MISS, only};
use crate::Module;
use crate::ops::primitives::Map;
use crate::ops::primitives::method::{Direct, Main};

/// Counts at or under the first bound and above the second.
const BETWEEN: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::One, BitReq::Ignore, BitReq::Ignore]);

/// The first row of a count's blocks: `HOT` rows a block above `MIN`, else `COLD` rows a block
/// behind row `AT`.
impl<X: M, C: M, S: M, const MIN: usize, const HOT: usize, const COLD: usize, const AT: usize>
    Module<(
        &DmTensor<i32, X, C, S, m![1 # 8]>,
        &VrfTensor<i32, X, C, S, m![1 # 8]>,
        &VrfTensor<i32, X, C, S, m![1 # 8]>,
    )>
    for Bases<
        (),
        DmTensor<i32, X, C, S, m![1 # 8]>,
        Direct<Main>,
        (
            Broadcast<MIN>,
            Broadcast<HOT>,
            Broadcast<COLD>,
            Broadcast<AT>,
        ),
    >
{
    type Output = DmTensor<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        (count, hot, cold): (
            &DmTensor<i32, X, C, S, m![1 # 8]>,
            &VrfTensor<i32, X, C, S, m![1 # 8]>,
            &VrfTensor<i32, X, C, S, m![1 # 8]>,
        ),
    ) -> Self::Output {
        Map::<Self::Output, Alone<m![1]>>::tagged(Main, only(Cmp::Greater(MIN as i32)), |x| {
            x.and(0)
                .or(Branched::rf(HIT, hot))
                .add(Branched::rf(MISS, cold))
                .mul(Branched::imm(HIT, HOT as i32).imm(MISS, COLD as i32))
                .plus(Branched::imm(HIT, 0).imm(MISS, AT as i32))
        })
        .forward(device, count.view())
    }
}

/// Blocks of `B` rows for a count above `MIN`, none otherwise.
pub(super) fn blocks_above<const B: usize, const MIN: usize, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    counts: DmTensorView<'_, i32, X, C, S, E>,
) -> DmTensor<i32, X, C, S, E> {
    const { assert!(B.is_power_of_two()) };
    Map::<DmTensor<i32, X, C, S, E>>::tagged(Main, only(Cmp::Greater(MIN as i32)), |x| {
        x.and(Branched::imm(MISS, 0).imm(HIT, -1))
            .add(Branched::imm(HIT, B as i32 - 1).imm(MISS, 0))
            .sar(const { B.trailing_zeros() as i32 })
    })
    .forward(device, counts)
}

/// One block for a count of one to `MAX`, none otherwise.
pub(super) fn block_within<const B: usize, const MAX: usize, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    counts: DmTensorView<'_, i32, X, C, S, E>,
) -> DmTensor<i32, X, C, S, E> {
    const { assert!(MAX <= B) };
    Map::<DmTensor<i32, X, C, S, E>>::tagged(
        Main,
        [
            Cmp::Greater(MAX as i32),
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
        ],
        |x| x.and(0).or(Branched::imm(BETWEEN, 1)),
    )
    .forward(device, counts)
}
