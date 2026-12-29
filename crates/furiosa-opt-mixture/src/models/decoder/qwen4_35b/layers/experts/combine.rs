//! Each row's weighted sum of its experts' outputs, the shared expert's and the other chip's.

use furiosa_opt_std::prelude::*;

use super::super::{mapping::*, *};
use super::blocks::mapping::HalfOf;
use crate::Module;
use crate::ops::functional::activation::elementwise::{Add, Transpose2d};
use crate::ops::functional::linear::weighted::WeightedSum;
use crate::ops::primitives::FlatMap;
use crate::ops::primitives::contramap::{Peer, Swap2};
use crate::ops::primitives::method::{Direct, Main, Pdma, Target, Tdma};
use mapping::*;

mod mapping {
    use core::marker::PhantomData;

    use super::*;

    /// Features a slice sums: the rows of a pass fill a cluster's slices.
    #[derive(Clone, Debug)]
    pub(super) struct WidthOf<P>(PhantomData<P>);
    impl<P: AxisName> AxisName for WidthOf<P> {
        const NAME: Ident = Ident::new("WidthOf");
        const SIZE: usize = if P::SIZE < 64 { 256 } else { P::SIZE * 4 };
    }

    type SumCl<P> = m![P / ({ Symbol<HalfOf<P>> })];
    type SumSl<P, In> = m![[P % ({ Symbol<HalfOf<P>> }), { In }] # 256];
    pub(super) type SumDm<P, D, E> =
        DmTensor<D, C2, SumCl<P>, SumSl<P, m![Hidden / ({ Symbol<WidthOf<P>> })]>, E>;
    pub(super) type SumVrf<P, E> =
        VrfTensor<f32, C2, SumCl<P>, SumSl<P, m![Hidden / ({ Symbol<WidthOf<P>> })]>, E>;
    /// [`SumDm`] of values that every slice of a row holds alike.
    pub(super) type AlikeDm<P, E> =
        DmTensor<f32, C2, SumCl<P>, SumSl<P, m![2048 / ({ Symbol<WidthOf<P>> })]>, E>;
    pub(super) type InSlice<P> = m![Hidden % ({ Symbol<WidthOf<P>> })];
    pub(super) type SumRows<P> = SumDm<P, bf16, InSlice<P>>;
    pub(super) type SentHbm<P> = HbmTensor<bf16, C2, m![P, Hidden]>;
}

/// A pass's experts' outputs, their weights, and the shared expert's rows.
struct Landed<P: AxisName> {
    outs: SumDm<P, bf16, Pair<Symbol<TopK>, InSlice<P>>>,
    weights: SumDm<P, f32, m![TopK]>,
    shared: SumRows<P>,
}

/// The rows of `waves` waves of `R` rows, `P` rows a pass. A pass lands while the one before it is
/// summed.
///
/// `at` names each pick's row among the `blocks`, and `weights` weighs it.
#[inline]
pub(super) fn combine<R, P, Passes, Picks, Places>(
    device: &mut Device,
    waves: usize,
    (blocks, shared): (
        &PassHbm<Places, m![Hidden]>,
        &PassHbm<Passes, m![P, Hidden]>,
    ),
    (at, weights): (
        &PassHbm<Picks, m![P, TopK], i32>,
        &PassHbm<Picks, m![P, TopK], f32>,
    ),
) -> PassHbm<Passes, m![P, Hidden]>
where
    R: AxisName,
    P: AxisName,
    Passes: AxisName,
    Picks: AxisName,
    Places: AxisName,
{
    let land = |device: &mut Device, pass: usize| {
        let outs = FlatMap::new().forward(device, (blocks, (at, pass)));
        let weights = Move::<AlikeDm<P, m![TopK]>>::new().forward(device, (weights, pass));
        Landed::<P> {
            outs,
            weights: relabel(weights),
            shared: Move::<SumRows<P>>::new().forward(device, (shared, pass)),
        }
    };
    let store = Move::<PassHbm<Passes, m![P, Hidden]>>::new();
    let add = Target::<Add, SumRows<P>>::new(Add);
    let mut out = PassHbm::<Passes, m![P, Hidden]>::new();
    for wave in 0..waves {
        let first = wave * const { R::SIZE / P::SIZE };
        if const { R::SIZE == P::SIZE } {
            let landed = land(device, first);
            let own = sum(device, landed);
            let peer = Peer::<Swap2, SumRows<P>, Tdma>::new().forward(device, &own);
            let total = add.forward(device, (&own, &peer));
            out = store.forward(device, (out, first, &total));
            continue;
        }
        const { assert!(R::SIZE <= 2 * P::SIZE) };
        // Both passes of a wave trade their sums on the PCIe queue, one beside the next pass.
        let trade = |device: &mut Device, own: &SumRows<P>| {
            let sent = Move::<SentHbm<P>>::new().forward(device, own);
            Peer::<Swap2, SentHbm<P>, Pdma>::new().forward(device, &sent)
        };
        let landed = land(device, first);
        let next = land(device, first + 1);
        let own = sum(device, landed);
        let peer = trade(device, &own);
        let own_next = sum(device, next);
        let peer_next = trade(device, &own_next);
        let peer = Move::<SumRows<P>>::new().forward(device, &peer);
        let total = add.forward(device, (&own, &peer));
        out = store.forward(device, (out, first, &total));
        let peer = Move::<SumRows<P>>::new().forward(device, &peer_next);
        let total = add.forward(device, (&own_next, &peer));
        out = store.forward(device, (out, first + 1, &total));
    }
    out
}

fn sum<P: AxisName>(device: &mut Device, landed: Landed<P>) -> SumRows<P> {
    type Flits<P> = SumDm<P, f32, Pair<m![TopK], m![1 # 8]>>;
    let weights = Transpose2d::<Flits<P>, Direct<Main>>::new().forward(device, &landed.weights);
    let weights: SumDm<P, f32, m![TopK, 1 # 8]> = relabel(weights);
    let weights = Hold::<SumVrf<P, m![TopK, 1 # 8]>>::new().forward(device, &weights);
    let shared = Hold::<SumVrf<P, InSlice<P>>>::new().forward(device, &landed.shared);
    WeightedSum::<TopK, SumRows<P>>::new().forward(device, (&landed.outs, &weights, &shared))
}

/// All `R` rows on both chips from a buffer in which each chip wrote only its own and left the others zero (innergate).
#[inline]
pub(in super::super) fn exchange<R: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, C2, m![R, Hidden]>,
) -> HbmTensor<bf16, C2, m![R, Hidden]> {
    let own = Move::<SumRows<R>>::new().forward(device, rows);
    let peer = Peer::<Swap2, SumRows<R>, Tdma>::new().forward(device, &own);
    let all = Target::<Add, SumRows<R>>::new(Add).forward(device, (&own, &peer));
    Move::<SentHbm<R>>::new().forward(device, &all)
}
