//! The block row of every choice, from ranks spread one expert a slice.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::word::{Alone, HIT, MISS, only};
use crate::Module;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{Columns, Contramap, Fold, Map, Monoid, Ordered, Packets, Slices};

/// Rows of one register load of the slots.
#[derive(Clone, Debug)]
struct SlotRows<R>(PhantomData<R>);

impl<R: AxisName> AxisName for SlotRows<R> {
    const NAME: Ident = Ident::new("SlotRows");
    const SIZE: usize = if R::SIZE < 128 { R::SIZE } else { 128 };
}

/// Each choice's row in the blocks: its expert's first row plus its rank, -1 for no expert.
/// Slice `e` holds expert `e`'s ranks and first row.
#[allow(clippy::type_complexity)]
pub(super) fn row_slots<X: M, C: M, S: M, DstS: M, V: M, R: AxisName, K: AxisName>(
    device: &mut Device,
    (choices, own, rank, first): (
        &DmTensor<i32, X, C, S, m![R, K]>,
        &VrfTensor<i32, X, C, S, V>,
        &DmTensor<i32, X, C, S, m![R]>,
        &VrfTensor<i32, X, C, S, V>,
    ),
) -> DmTensor<i32, X, C, DstS, m![R, K]> {
    const { assert!(K::SIZE == 8 && R::SIZE.is_multiple_of(8)) };
    type Rows<R> = Symbol<SlotRows<R>>;
    type Spread<R> = Packets<m![R / 8], m![R % 8], Columns<m![R], m![1 # 8]>>;
    let slot = Map::<DmTensor<i32, X, C, S, m![R, 1 # 8]>, Spread<R>>::on(Main, |x| x.add(first))
        .forward(device, rank.view());
    let distance = Map::<DmTensor<i32, X, C, S, m![R, K]>, Packets<m![R], m![K]>>::on(Main, |x| {
        x.sub_sat(own)
    })
    .forward(device, choices.view());
    // One reduction covers every load: its latency over the slices is far above a load's pass.
    let mut own_slots: DmTensor<i32, X, C, S, m![R, K]> = DmTensor::new();
    #[unroll]
    for at in 0..const { R::SIZE / SlotRows::<R>::SIZE } {
        let slot = Contramap::<
            VrfTensor<i32, X, C, S, m![R % ({ Rows<R> }), 1 # 8]>,
            Ordered<Alone<m![R % ({ Rows<R> })]>, Sub>,
        >::new()
        .forward(
            device,
            slot.view().tile::<m![R / ({ Rows<R> })], 1, m![
                R / ({ Rows<R> }) = 1 # (R / ({ Rows<R> })),
                R % ({ Rows<R> }),
                1 # 8
            ]>(at),
        );
        let part = distance.view().tile::<m![R / ({ Rows<R> })], 1, m![
            R / ({ Rows<R> }) = 1 # (R / ({ Rows<R> })),
            R % ({ Rows<R> }),
            K
        ]>(at);
        let place = own_slots.view_mut().tile::<m![R / ({ Rows<R> })], 1, m![
            R / ({ Rows<R> }) = 1 #{!} (R / ({ Rows<R> })),
            R % ({ Rows<R> }),
            K
        ]>(at);
        Map::<
            DmTensor<
                i32,
                X,
                C,
                S,
                m![
                    R / ({ Rows<R> }) = 1 #{!} (R / ({ Rows<R> })),
                    R % ({ Rows<R> }),
                    K
                ],
            >,
            Packets<m![R % ({ Rows<R> })], m![K]>,
        >::tagged(Main, only(Cmp::Equal(0)), |x| {
            x.and(Branched::imm(HIT, 0).imm(MISS, -1))
                .or(Branched::rf(HIT, &slot))
                .min(Branched::imm(MISS, -1).imm(HIT, i32::MAX))
        })
        .forward(device, (part, place));
    }
    Fold::<
        { Monoid::Max },
        DmTensor<i32, X, C, DstS, m![R, K]>,
        Slices<Packets<m![R], m![K]>>,
    >::new(Main)
    .forward(device, own_slots.view())
}
