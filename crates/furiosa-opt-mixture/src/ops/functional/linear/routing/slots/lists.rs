//! The slot of every choice in one reduction over the experts' slices.

use furiosa_opt_std::prelude::*;

use super::super::word::{HIT, MISS, only};
use super::Slots;
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, Fold, Map, Monoid, Packets, Slices};

/// `K` lists of `R` rows: `base * B` plus the row's rank on the slice of the chosen expert.
impl<'a, 'b, 'c, 'd, const B: usize, K: AxisName, R: AxisName, X: M, C: M, SrcS: M, DstS: M, V: M>
    Module<(
        &'a DmTensor<i32, X, C, SrcS, m![K, R]>,
        &'b VrfTensor<i32, X, C, SrcS, V>,
        &'c DmTensor<i32, X, C, SrcS, m![R]>,
        &'d VrfTensor<i32, X, C, SrcS, V>,
    )> for Slots<B, DmTensor<i32, X, C, DstS, m![K, R]>, Direct<Main>, m![K]>
{
    type Output = DmTensor<i32, X, C, DstS, m![K, R]>;

    fn forward(
        &self,
        device: &mut Device,
        (choices, target, rank, base): (
            &'a DmTensor<i32, X, C, SrcS, m![K, R]>,
            &'b VrfTensor<i32, X, C, SrcS, V>,
            &'c DmTensor<i32, X, C, SrcS, m![R]>,
            &'d VrfTensor<i32, X, C, SrcS, V>,
        ),
    ) -> Self::Output {
        const { assert!(B > 0 && R::SIZE > 0 && R::SIZE.is_multiple_of(8)) };
        type Rows<X, C, S, R> = VrfTensor<i32, X, C, S, m![R]>;
        type OfList<K, R> = Packets<m![K, R / 8], m![R % 8]>;
        // `rank / B + base` never carries, so the base scales before the rank joins.
        let start =
            Map::<DmTensor<i32, X, C, SrcS, m![R]>>::on(Main, |x| x.and(0).add(base).mul(B as i32))
                .forward(device, rank.view());
        let start =
            Contramap::<Rows<X, C, SrcS, R>, Direct<Sub>>::new().forward(device, start.view());
        let slots = Map::<DmTensor<i32, X, C, SrcS, m![R]>>::on(Main, |x| x.add(&start))
            .forward(device, rank.view());
        let slots =
            Contramap::<Rows<X, C, SrcS, R>, Direct<Sub>>::new().forward(device, slots.view());
        let distance = Map::<DmTensor<i32, X, C, SrcS, m![K, R]>, OfList<K, R>>::on(Main, |x| {
            x.sub_sat(target)
        })
        .forward(device, choices.view());
        // A miss is -1 on its slice; the reduction keeps the one hit.
        Fold::<{ Monoid::Max }, Self::Output, Slices<OfList<K, R>>>::tagged(
            Main,
            only(Cmp::Equal(0)),
            |x| {
                x.and(0)
                    .or(Branched::rf(HIT, &slots))
                    .sub_sat(Branched::imm(MISS, 1))
            },
        )
        .forward(device, distance.view())
    }
}
