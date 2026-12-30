//! Ranks from two triangular products over blocks of 32 rows, and their triangles.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::word::{Alone, Eights, HIT};
use super::Rank;
use crate::Module;
use crate::ops::functional::activation::elementwise::Transpose2d;
use crate::ops::functional::attention::recurrent::Mask;
use crate::ops::primitives::fold::dot::Contract;
use crate::ops::primitives::fold::dot::products::{Repeated, Stay};
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{
    Along, Columns, Contramap, Dense, Fold, Map, Monoid, Ordered, Packets,
};
use crate::tensor::map::ConstMapping;

axes![In32 = 32, Out32 = 32];

type InBlock<X, C, S> = TrfTensor<bf16, X, C, S, m![Out32 % 8], m![Out32 / 8, In32]>;

type ByBlock<X, C, S, R> =
    TrfTensor<bf16, X, C, S, m![{ Symbol<Blocks<R>> } % 8], m![{ Symbol<Blocks<R>> } / 8, R]>;

/// The blocks of 32 rows of `R`.
#[derive(Clone, Debug)]
pub struct Blocks<R>(PhantomData<fn() -> R>);

impl<R: AxisName> AxisName for Blocks<R> {
    const NAME: Ident = Ident::new("Blocks");
    const SIZE: usize = R::SIZE / 32;
}

/// `[I, J]` ones where `j < i * STEP`, zeros elsewhere, from positions that count up from zero.
impl<'a, const STEP: usize, X: M, C: M, S: M, P: AxisName, I: AxisName, J: AxisName>
    Module<&'a DmTensor<i32, X, C, S, m![P]>>
    for Mask<DmTensor<bf16, X, C, S, m![I, J]>, Direct<Main>, Broadcast<STEP>>
{
    type Output = DmTensor<bf16, X, C, S, m![I, J]>;

    fn forward(
        &self,
        device: &mut Device,
        positions: &'a DmTensor<i32, X, C, S, m![P]>,
    ) -> Self::Output {
        const {
            assert!(I::SIZE.is_multiple_of(8) && J::SIZE.is_multiple_of(8));
            assert!(P::SIZE.is_multiple_of(I::SIZE) && P::SIZE.is_multiple_of(J::SIZE));
        }
        type Head<P, N> = m![P / ({ Symbol<N> }) = 1 # (P / ({ Symbol<N> })), P % ({ Symbol<N> })];
        type Starts<P, I> = Packets<
            m![P % ({ Symbol<I> }) / 8],
            m![P % ({ Symbol<I> }) % 8],
            Columns<m![P % ({ Symbol<I> })], m![1 # 8]>,
        >;
        let starts =
            Map::<DmTensor<i32, X, C, S, m![P % ({ Symbol<I> }), 1 # 8]>, Starts<P, I>>::on(
                Main,
                |x| x.mul(STEP as i32),
            )
            .forward(
                device,
                positions
                    .view()
                    .tile::<m![P / ({ Symbol<I> })], 1, Head<P, I>>(0),
            );
        // SAFETY: the first `I` positions are the rows of the matrix in order.
        let starts: DmTensor<i32, X, C, S, m![I, 1 # 8]> = unsafe { starts.reshape() };
        let starts =
            Contramap::<VrfTensor<i32, X, C, S, m![I, 1 # 8]>, Ordered<Alone<m![I]>, Sub>>::new()
                .forward(device, starts.view());
        type Entries<P, I, J> =
            Packets<m![I, P % ({ Symbol<J> }) / 8], m![P % ({ Symbol<J> }) % 8]>;
        // The sign bit of `j - start` is the entry.
        let ones =
            Map::<DmTensor<bf16, X, C, S, m![I, P % ({ Symbol<J> })]>, Entries<P, I, J>>::words(
                Main,
                |x| x.sub(&starts).shr1(31).from_fixed(31),
            )
            .forward(
                device,
                positions
                    .view()
                    .tile::<m![P / ({ Symbol<J> })], 1, Head<P, J>>(0),
            );
        // SAFETY: the first `J` positions are the columns of the matrix in order.
        unsafe { ones.reshape() }
    }
}

/// Each row's rank among the rows that picked a slice's expert: the picks before it in its block of
/// 32 rows, plus those of the blocks before.
impl<'a, 'b, 'c, 'd, R: AxisName, K: AxisName, X, C, S, V: M>
    Module<(
        &'a DmTensor<i32, X, C, S, m![R, K]>,
        &'b VrfTensor<i32, X, C, S, V>,
        &'c InBlock<X, C, S>,
        &'d ByBlock<X, C, S, R>,
    )> for Rank<DmTensor<i32, X, C, S, m![R]>, Direct<Main>>
where
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
{
    type Output = DmTensor<i32, X, C, S, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        (choices, target, in_block, by_block): (
            &'a DmTensor<i32, X, C, S, m![R, K]>,
            &'b VrfTensor<i32, X, C, S, V>,
            &'c InBlock<X, C, S>,
            &'d ByBlock<X, C, S, R>,
        ),
    ) -> Self::Output {
        const { assert!(K::SIZE == 8 && R::SIZE.is_multiple_of(256)) };
        type Grid<D, X, C, S, R, L> = DmTensor<D, X, C, S, m![{ Symbol<Blocks<R>> }, { L }]>;
        type Blocked<R> = m![{ Symbol<Blocks<R>> }];
        type Picks<R, K> = Along<K, Packets<m![R], m![K]>, m![R], Dense>;
        let distance =
            Map::<DmTensor<i32, X, C, S, m![R, K]>, Packets<m![R], m![K]>>::on(Main, |x| {
                x.sub_sat(target)
            })
            .forward(device, choices.view());
        let picks = Fold::<{ Monoid::Sum }, DmTensor<i32, X, C, S, m![R]>, Picks<R, K>>::tagged(
            Main,
            [Cmp::Equal(0i32); 4],
            |x| x.and(0).or(Branched::imm(HIT, 1)).narrow(),
            |sum| sum.pad(),
        )
        .forward(device, distance.view());
        let picks =
            Map::<DmTensor<bf16, X, C, S, m![R]>, Eights<m![R]>>::words(Main, |x| x.from_fixed(31))
                .forward(device, picks.view());
        type Before<R> = Repeated<
            m![R / 16],
            m![R % 16],
            m![R / 32, { Blocked<R> } / 8],
            m![R % 32],
            m![1],
            m![{ Blocked<R> } / 8],
            m![{ Blocked<R> } / 8],
            m![{ Blocked<R> } % 8],
        >;
        let ahead = Fold::<{ Monoid::Sum }, DmTensor<f32, X, C, S, Blocked<R>>, Before<R>>::mapped(
            Stay,
            LaneMode::Interleaved,
            |sums| sums,
        )
        .forward(device, (picks.view(), by_block, ()));
        // SAFETY: a row is its block and its place in the block, in order.
        let picks: Grid<bf16, X, C, S, R, m![In32]> = unsafe { picks.reshape() };
        let within = Contract::<Grid<f32, X, C, S, R, m![Out32]>, Direct<Main>>::new()
            .forward(device, (&picks, in_block));
        let ahead = Transpose2d::<Grid<f32, X, C, S, R, m![1 # 8]>>::new().forward(device, &ahead);
        let ahead = Contramap::<
            VrfTensor<f32, X, C, S, m![{ Blocked<R> }, 1 # 8]>,
            Ordered<Alone<Blocked<R>>, Sub>,
        >::new()
        .forward(device, ahead.view());
        type OfBlock<R> = Packets<m![{ Blocked<R> }, Out32 / 8], m![Out32 % 8]>;
        let rank = Map::<Grid<i32, X, C, S, R, m![Out32]>, OfBlock<R>>::floats(Main, |x| {
            x.narrow().add(&ahead).widen().to_fixed(31)
        })
        .forward(device, within.view());
        // SAFETY: a block and a place in it name a row, in order.
        unsafe { rank.reshape() }
    }
}
