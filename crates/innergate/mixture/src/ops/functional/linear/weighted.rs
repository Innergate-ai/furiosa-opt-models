//! Weighted sum across the slices of one named axis.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Down, Float, Fold, Monoid, Packets, Slices};
use crate::tensor::map::ConstMapping;

/// Sums the slices of `A`, each `Lead` row scaled by its slice's weight; non-finite elements count
/// as zero, so a slice without data needs only a zero weight. A table of weights gives a sum for
/// each of its rows; `Packet` names the values of a packet when `A` stands outside them.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct WeightedSum<A, Dst, Exec = Direct<Main>, Packet = ()>(
    PhantomData<fn() -> (A, Dst, Exec, Packet)>,
);

impl<A, Dst, Exec, Packet> WeightedSum<A, Dst, Exec, Packet> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<A, D, Out, X, C, SrcS, DstS, Lead, Inner>
    Module<(
        &DmTensor<D, X, C, SrcS, Pair<Lead, Inner>>,
        &VrfTensor<f32, X, C, SrcS, Pair<Lead, m![1 # 8]>>,
    )> for WeightedSum<A, DmTensor<Out, X, C, DstS, Pair<Lead, Inner>>, Direct<Main>>
where
    A: AxisName,
    D: Float,
    Out: Float,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    Inner: M,
{
    type Output = DmTensor<Out, X, C, DstS, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (parts, weights): (
            &DmTensor<D, X, C, SrcS, Pair<Lead, Inner>>,
            &VrfTensor<f32, X, C, SrcS, Pair<Lead, m![1 # 8]>>,
        ),
    ) -> Self::Output {
        const {
            assert!(Inner::SIZE.is_multiple_of(8));
            assert!(
                SrcS::MAP.reduces_only_axis(DstS::MAP, type_name::<A>()),
                "a weighted sum must reduce only the named axis"
            );
        }
        const FINITE: [TagGuard; 2] = [
            TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]),
            TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]),
        ];
        type OfRow<Lead, Inner> = Packets<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>;
        Fold::<{ Monoid::Sum }, Self::Output, Slices<OfRow<Lead, Inner>>>::tagged(
            Main,
            [
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ],
            |x| {
                let finite = x.and(Branched::imm(FINITE[0], 0.0).imm(FINITE[1], 0.0));
                finite.narrow().mul(weights).widen()
            },
        )
        .forward(device, parts.view())
    }
}

/// Sums a slice's leading axis `A`, each of its rows scaled by its own weight; the weights may
/// hold `A` padded, as `Held`.
impl<A, Held, D, Out, X, C, S, Lead, Inner>
    Module<(
        &DmTensor<D, X, C, S, Pair<Symbol<A>, Pair<Lead, Inner>>>,
        &VrfTensor<f32, X, C, S, Pair<Lead, Pair<Held, m![1 # 8]>>>,
    )> for WeightedSum<A, DmTensor<Out, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
where
    A: AxisName,
    Held: M,
    D: Float,
    Out: Float,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M,
{
    type Output = DmTensor<Out, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (parts, weights): (
            &DmTensor<D, X, C, S, Pair<Symbol<A>, Pair<Lead, Inner>>>,
            &VrfTensor<f32, X, C, S, Pair<Lead, Pair<Held, m![1 # 8]>>>,
        ),
    ) -> Self::Output {
        const {
            assert!(Inner::SIZE.is_multiple_of(8) && Held::SIZE >= A::SIZE);
        }
        type OverLead<A, Lead, Inner> = Down<
            A,
            Packets<m![{ Lead }, { Inner } / 8, A], m![{ Inner } % 8]>,
            m![{ Lead }, { Inner } / 8],
            m![{ Inner } % 8],
        >;
        Fold::<{ Monoid::Sum }, Self::Output, OverLead<A, Lead, Inner>>::on(
            Main,
            |x| x.narrow().mul(weights),
            |sum| sum.widen(),
        )
        .forward(device, parts.view())
    }
}
