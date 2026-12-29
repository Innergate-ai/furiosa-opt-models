//! The `K` highest choices of every row (`TopK`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::word::{Alone, Eights, HIT, only};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Along, Columns, Contramap, Fold, Map, Monoid, Ordered, Packets};

const ZERO: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::One, BitReq::Ignore, BitReq::Ignore]);

/// The sort key of a score of `-2^100`: below every logit, and its softmax weight is zero.
const UNPICKED: i32 = (((-1.267_650_6e30_f32).to_bits() as i32 ^ i32::MAX) >> 9) << 9;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Fused single-pass exact top-`K` returning `(indices, values)` with lowest-ID tie-breaking.
/// Places of `Dst` past the `K`-th hold a score of `-2^100`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct TopK<const K: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const K: usize, Dst, Exec> TopK<K, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(K > 0, "TopK requires K > 0");
        }
        Self(PhantomData)
    }
}

impl<'a, 'b, const K: usize, E: AxisName, KAx: AxisName, X: M, C: M, S: M>
    Module<(
        &'a Dm<f32, X, C, S, Symbol<E>>,
        &'b Dm<i32, X, C, S, Symbol<E>>,
    )> for TopK<K, (Dm<i32, X, C, S, Symbol<KAx>>, Dm<f32, X, C, S, Symbol<KAx>>), Direct<Main>>
{
    type Output = (Dm<i32, X, C, S, Symbol<KAx>>, Dm<f32, X, C, S, Symbol<KAx>>);

    fn forward(
        &self,
        device: &mut Device,
        (scores, ids): (
            &'a Dm<f32, X, C, S, Symbol<E>>,
            &'b Dm<i32, X, C, S, Symbol<E>>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let sv = unsafe { scores.view().reshape::<X, C, S, m![1, E]>() };
        let (idx, val) = highest::<K, E, KAx, X, C, S, m![1]>(device, sv, ids.view());
        // SAFETY: inverse of the unit leading axis above.
        unsafe { (idx.reshape(), val.reshape()) }
    }
}

/// The bits of a key below its score, which hold its index.
const fn index_bits(choices: usize) -> i32 {
    if choices <= 256 { 8 } else { 9 }
}

fn highest<const K: usize, E: AxisName, KAx: AxisName, X: M, C: M, S: M, R: M>(
    device: &mut Device,
    scores: DmTensorView<'_, f32, X, C, S, m![{ R }, E]>,
    ids: DmTensorView<'_, i32, X, C, S, Symbol<E>>,
) -> (
    Dm<i32, X, C, S, Pair<R, Symbol<KAx>>>,
    Dm<f32, X, C, S, Pair<R, Symbol<KAx>>>,
) {
    const {
        assert!(K > 0 && KAx::SIZE >= K && KAx::SIZE.is_multiple_of(2));
        assert!(KAx::SIZE > K || K.is_multiple_of(2));
        assert!(E::SIZE >= K && E::SIZE <= 512 && E::SIZE.is_multiple_of(8));
    }
    type Keys<X, C, S, R, E> = Dm<i32, X, C, S, m![{ R }, E]>;
    type OfRow<R, E> = Packets<m![{ R }, E / 8], m![E % 8]>;
    let table = Map::<VrfTensor<i32, X, C, S, Symbol<E>>, Eights<m![E]>>::on(Sub, |id| {
        id.rsub(const { E::SIZE as i32 - 1 })
    })
    .forward(device, ids);
    // APPROX (9-bit index packing for E > 256): truncates 9 mantissa bits instead of 8.
    let mut cur = Map::<Keys<X, C, S, R, E>, OfRow<R, E>>::tagged(
        Main,
        [
            Cmp::Less(0.0_f32),
            Cmp::Equal(0.0_f32),
            Cmp::False,
            Cmp::False,
        ],
        |score| {
            score
                .bits()
                .xor(Branched::imm(HIT, i32::MAX))
                .and(Branched::imm(ZERO, 0))
                .sar(const { index_bits(E::SIZE) })
                .shl1(const { index_bits(E::SIZE) })
                .add(&table)
        },
    )
    .forward(device, scores);
    drop(table);
    // Two buffers take turns: a rebound tensor would cost a copy every round.
    let mut spare: Keys<X, C, S, R, E> = DmTensor::new();
    let mut picked: Dm<i32, X, C, S, m![{ R }, KAx, 1 # 8]> = DmTensor::new();
    if const { KAx::SIZE > K } {
        picked.view_mut().memset(UNPICKED, &mut device.sub);
    }
    #[unroll]
    for k in 0..K {
        let (from, to) = if k % 2 == 0 {
            (&cur, &mut spare)
        } else {
            (&spare, &mut cur)
        };
        type Place<R, A> = m![{ R }, A = 1 #{!} A, 1 # 8];
        Fold::<{ Monoid::Max }, Dm<i32, X, C, S, Place<R, KAx>>, Along<E, OfRow<R, E>, R>>::on(
            Main,
            |key| key.narrow(),
            |best| best.pad(),
        )
        .forward(
            device,
            (
                from.view(),
                picked.view_mut().tile::<m![KAx], 1, Place<R, KAx>>(k),
            ),
        );
        if k + 1 < K {
            let best = Contramap::<
                VrfTensor<i32, X, C, S, m![{ R }, 1 # 8]>,
                Ordered<Alone<R>, Sub>,
            >::new()
            .forward(
                device,
                picked
                    .view()
                    .tile::<m![KAx], 1, m![{ R }, KAx = 1 # (KAx), 1 # 8]>(k),
            );
            // A key at or above the best becomes the least I32.
            Map::<Keys<X, C, S, R, E>, OfRow<R, E>>::on(Main, |key| {
                key.stash().sub_sat(&best).sar(31).plus(i32::MIN).min(Stash)
            })
            .forward(device, (from.view(), to.view_mut()));
        }
    }
    type Pairs<R, A> = Packets<m![{ R }, A], m![1 # 8], Columns<m![{ R }, A / 2], m![A % 2]>>;
    let indices = Map::<Dm<i32, X, C, S, Pair<R, Symbol<KAx>>>, Pairs<R, KAx>>::on(Main, |key| {
        key.shl1(const { 32 - index_bits(E::SIZE) })
            .shr1(const { 32 - index_bits(E::SIZE) })
            .rsub(const { E::SIZE as i32 - 1 })
    })
    .forward(device, picked.view());
    let values = Map::<Dm<f32, X, C, S, Pair<R, Symbol<KAx>>>, Pairs<R, KAx>>::tagged(
        Main,
        only(Cmp::Less(0)),
        |key| {
            key.xor(Branched::imm(HIT, i32::MAX))
                .sar(const { index_bits(E::SIZE) })
                .shl1(const { index_bits(E::SIZE) })
                .floats()
        },
    )
    .forward(device, picked.view());
    (indices, values)
}
