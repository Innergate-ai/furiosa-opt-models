//! The mixture of waves of rows, over blocks of `B` rows that chose the same expert.
//!
//! 1. The router scores a wave's rows and picks each one's experts; the shared expert reads the same
//!    registers.
//! 2. Counting the picks an expert has gives each its blocks, and each pick its place in them.
//! 3. The rows scatter into their blocks, 32 blocks run at a time, each on a slice group that holds
//!    its expert, and the next group's experts land beside the group that runs.
//! 4. [`combine`] gathers each row's eight outputs and sums them by the row's weights.

use super::super::{mapping::*, *};
use super::{Tables, combine::combine, mapping::*};
use crate::Module;
use crate::ops::functional::activation::elementwise::{Add, Divide, Transpose2d};
use crate::ops::functional::activation::{Sigmoid, SwiGlu};
use crate::ops::functional::attention::ShiftExp;
use crate::ops::functional::attention::address::Offsets;
use crate::ops::functional::attention::recurrent::Mask;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::axis::{Max, Sum};
use crate::ops::functional::linear::routing;
use crate::ops::functional::linear::routing::{
    Bases, BlockCount, Blocks, Extent, Histogram, In32, Out32, Owners, Rank, RunLengths, Slots,
};
use crate::ops::functional::linear::scale::{Encode, Scale};
use crate::ops::primitives::fold::dot::Contract;
use crate::ops::primitives::method::{Direct, Main, Target, Tdma};
use crate::tensor::map::ConstMapping;
use crate::tensor::quant::scaled::Fp8Block;
use core::marker::PhantomData;
use mapping::*;
use crate::ops::primitives::fold::dot::As;

pub(super) mod mapping {
    use super::*;

    // # How a wave of `R` rows divides
    /// Rows a slice routes: a quarter of a cluster's, and at least eight, a lane each.
    #[derive(Clone, Debug)]
    pub(super) struct RouteRows<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for RouteRows<R> {
        const NAME: Ident = Ident::new("RouteRows");
        const SIZE: usize = if R::SIZE < 64 { 8 } else { R::SIZE / 8 };
    }

    /// Output groups of a cluster that routes; a group is sixteen slices of inputs.
    #[derive(Clone, Debug)]
    pub(super) struct OutGroups<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for OutGroups<R> {
        const NAME: Ident = Ident::new("OutGroups");
        const SIZE: usize = 16 / RowGroups::<R>::SIZE;
    }

    /// Row groups of a cluster that routes.
    #[derive(Clone, Debug)]
    pub(super) struct RowGroups<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for RowGroups<R> {
        const NAME: Ident = Ident::new("RowGroups");
        const SIZE: usize = R::SIZE / 2 / RouteRows::<R>::SIZE;
    }

    /// Outputs of the router, or of a shared matrix, a slice holds.
    #[derive(Clone, Debug)]
    pub(super) struct RouteOuts<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for RouteOuts<R> {
        const NAME: Ident = Ident::new("RouteOuts");
        const SIZE: usize = Expert::SIZE / OutGroups::<R>::SIZE;
    }

    /// Half of a wave's rows, one cluster's share.
    #[derive(Clone, Debug)]
    pub(in super::super) struct HalfOf<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for HalfOf<R> {
        const NAME: Ident = Ident::new("HalfOf");
        const SIZE: usize = R::SIZE / 2;
    }

    /// Rows a slice of the shared expert's down projection takes.
    #[derive(Clone, Debug)]
    pub(super) struct SharedRows<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for SharedRows<R> {
        const NAME: Ident = Ident::new("SharedRows");
        const SIZE: usize = match R::SIZE {
            ..64 => 8,
            64..=128 => 16,
            _ => 32,
        };
    }

    /// Rows of one combining pass: a wave's, at most 256.
    #[derive(Clone, Debug)]
    pub(in super::super) struct PassOf<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for PassOf<R> {
        const NAME: Ident = Ident::new("PassOf");
        const SIZE: usize = if R::SIZE < 256 { R::SIZE } else { 256 };
    }

    /// The combining passes of `W` waves.
    #[derive(Clone, Debug)]
    pub(in super::super) struct PassesOf<W, R>(PhantomData<(W, R)>);
    impl<W: AxisName, R: AxisName> AxisName for PassesOf<W, R> {
        const NAME: Ident = Ident::new("PassesOf");
        const SIZE: usize = W::SIZE * R::SIZE / PassOf::<R>::SIZE;
    }

    // # A plan, the blocks of `J` waves of `R` rows
    #[derive(Clone, Debug)]
    pub(super) struct Plan<J, R>(PhantomData<(J, R)>);
    impl<J: AxisName, R: AxisName> AxisName for Plan<J, R> {
        const NAME: Ident = Ident::new("Plan");
        const SIZE: usize = J::SIZE * R::SIZE;
    }

    #[derive(Clone, Debug)]
    pub(super) struct EighthOf<R>(PhantomData<R>);
    impl<R: AxisName> AxisName for EighthOf<R> {
        const NAME: Ident = Ident::new("EighthOf");
        const SIZE: usize = R::SIZE / 8;
    }

    /// The choices of each of `J` waves, waves innermost.
    #[derive(Clone, Debug)]
    pub(super) struct ChoiceWaves<J>(PhantomData<J>);
    impl<J: AxisName> AxisName for ChoiceWaves<J> {
        const NAME: Ident = Ident::new("ChoiceWaves");
        const SIZE: usize = TopK::SIZE * J::SIZE;
    }

    /// Groups of 32 blocks that hold the picks of `N` rows however they fall.
    #[derive(Clone, Debug)]
    pub(super) struct Groups<N>(PhantomData<N>);
    impl<N: AxisName> AxisName for Groups<N> {
        const NAME: Ident = Ident::new("Groups");
        const SIZE: usize = match N::SIZE {
            ..32 => 4,
            32..64 => 8,
            64..=512 => 12,
            _ => 16,
        };
    }

    #[derive(Clone, Debug)]
    pub(super) struct BlocksOf<N>(PhantomData<N>);
    impl<N: AxisName> AxisName for BlocksOf<N> {
        const NAME: Ident = Ident::new("BlocksOf");
        const SIZE: usize = 32 * Groups::<N>::SIZE;
    }

    #[derive(Clone, Debug)]
    pub(super) struct BlockRows<const B: usize>;
    impl<const B: usize> AxisName for BlockRows<B> {
        const NAME: Ident = Ident::new("BlockRows");
        const SIZE: usize = B;
    }

    /// Every row place of a plan's blocks.
    #[derive(Clone, Debug)]
    pub(super) struct Places<N, const B: usize>(PhantomData<N>);
    impl<N: AxisName, const B: usize> AxisName for Places<N, B> {
        const NAME: Ident = Ident::new("Places");
        const SIZE: usize = BlocksOf::<N>::SIZE * B;
    }

    // # Routing
    type RouteCl<R> = m![R / ({ Symbol<HalfOf<R>> })];
    type OutSl<R, O, In> = m![
        O / ({ Symbol<RouteOuts<R>> }),
        R % ({ Symbol<HalfOf<R>> }) / ({ Symbol<RouteRows<R>> }),
        { In }
    ];
    /// Rows of a routing slice.
    type RouteAt<R> = m![R % ({ Symbol<RouteRows<R>> }) / 8, R % ({ Symbol<RouteRows<R>> }) % 8];
    pub(super) type OutsOf<R, O> = m![O % ({ Symbol<RouteOuts<R>> })];
    /// A matrix of 256 outputs, a group of them a slice, landed for waves of `At` rows.
    pub(super) type OutsLanded<O, At> = DmTensor<
        bf16,
        C2,
        m![2],
        m![
            O / ({ Symbol<RouteOuts<At>> }),
            16 / ({ Symbol<OutGroups<At>> }),
            Hidden / 128
        ],
        m![O % ({ Symbol<RouteOuts<At>> }), Hidden % 128],
    >;
    pub(super) type GateLanded =
        DmTensor<bf16, C2, m![2], m![16, Hidden / 128], m![Copies, Hidden % 128]>;
    /// The same matrices for each row group of a cluster.
    pub(super) type Held<R, E> =
        DmTensor<bf16, C2, RouteCl<R>, OutSl<R, Expert, m![Hidden / 128]>, E>;
    pub(super) type OutsHeld<R> = Held<R, m![{ OutsOf<R, Expert> }, Hidden % 128]>;
    pub(super) type GateHeld<R> = Held<R, m![Copies, Hidden % 128]>;
    /// Rows beside their inputs, copied to every output group.
    pub(super) type RowsLanded<R> = DmTensor<
        bf16,
        C2,
        RouteCl<R>,
        m![
            16 / ({ Symbol<RowGroups<R>> }),
            R % ({ Symbol<HalfOf<R>> }) / ({ Symbol<RouteRows<R>> }),
            Hidden / 128
        ],
        m![R % ({ Symbol<RouteRows<R>> }), Hidden % 128],
    >;
    /// A wave's rows in the registers of every output group.
    pub(super) type RowsHeld<R> = TrfTensor<
        bf16,
        C2,
        RouteCl<R>,
        OutSl<R, Expert, m![Hidden / 128]>,
        m![R % ({ Symbol<RouteRows<R>> }) % 8],
        m![R % ({ Symbol<RouteRows<R>> }) / 8, Hidden % 128],
    >;
    /// Outputs `E` of each row of a routing slice.
    pub(super) type Outs<R, D, O, E> =
        DmTensor<D, C2, RouteCl<R>, OutSl<R, O, m![1 # 16]>, m![{ RouteAt<R> }, { E }]>;
    pub(super) type OutsVrf<R, E> =
        VrfTensor<f32, C2, RouteCl<R>, OutSl<R, Expert, m![1 # 16]>, m![{ RouteAt<R> }, { E }]>;
    /// A row a slice.
    pub(super) type ByRow<R, D, E> =
        DmTensor<D, C2, RouteCl<R>, m![R % ({ Symbol<HalfOf<R>> }) # 256], E>;
    pub(super) type ByRowVrf<R> =
        VrfTensor<f32, C2, RouteCl<R>, m![R % ({ Symbol<HalfOf<R>> }) # 256], m![1 # 8]>;
    /// Each row's chosen experts or their weights, in `J` waves of `R` rows.
    pub(super) type ChoicesHbm<J, R, D> = PassHbm<J, m![R, TopK], D>;
    pub(super) type PlanHbm<J, R, D> = HbmTensor<D, C2, m![{ Symbol<Plan<J, R>> }, TopK]>;

    // # The shared expert's down projection
    /// Its input, the gated activations of `W` waves of `R` rows.
    pub(super) type ActsHbm<W, R> = PassHbm<W, m![R, Local]>;
    pub(super) type DownCl = m![Hidden / 1024];
    pub(super) type DownFan<Fan> = Pair<Fan, m![Hidden % 1024 / 128, Local / 128]>;
    type DownSl<R, In> = m![R / ({ Symbol<SharedRows<R>> }) # 16, Hidden % 1024 / 128, { In }];
    pub(super) type DownDm<R, D, E> = DmTensor<D, C2, DownCl, DownSl<R, m![Local / 128]>, E>;
    pub(super) type DownVrf<R, E> = VrfTensor<f32, C2, DownCl, DownSl<R, m![Local / 128]>, E>;
    pub(super) type InDown<R> = m![R % ({ Symbol<SharedRows<R>> })];
    pub(super) type InDownLanes<R> =
        m![R % ({ Symbol<SharedRows<R>> }) / 8, R % ({ Symbol<SharedRows<R>> }) % 8];
    pub(super) type DownTrf<R> = TrfTensor<
        f8e4m3,
        C2,
        DownCl,
        DownSl<R, m![Local / 128]>,
        m![R % ({ Symbol<SharedRows<R>> }) % 8],
        m![R % ({ Symbol<SharedRows<R>> }) / 8, Local % 128],
    >;
    pub(super) type DownOuts<R> =
        DmTensor<bf16, C2, DownCl, DownSl<R, m![1 # 2]>, m![{ InDownLanes<R> }, Hidden % 128]>;

    // # Plans
    pub(super) type OwnersDm = Lone<i32, Pair<Symbol<Grp16>, Pair<m![Pe], m![Slot8]>>>;
    pub(super) type OwnersSpm = SpmTensor<i32, C2, m![2], m![1 # 4], Pair<m![Pe], m![Slot8]>>;
    pub(super) type LengthsHbm = HbmTensor<i32, C2, Pair<Symbol<Grp16>, m![Pe]>>;
    /// The rows of every block.
    pub(super) type PlacesHbm<N, const B: usize> = PassHbm<Places<N, B>, m![Hidden]>;
    pub(super) type GroupsHbm<N, const B: usize> =
        PassHbm<Groups<N>, m![Pe, Slot8, { Symbol<BlockRows<B>> }, Hidden]>;

    // # Routed experts, a block's on a slice group
    type WideCl = m![Local / 128];
    type WideSl = m![Pe, Slot8, Hidden / 256];
    type NarrowSl = m![Pe, Slot8, Hidden % 1024 / 256, Local / 128];
    /// Rows of a block, as groups of eight lanes.
    type InBlock<const B: usize> = m![{ Symbol<BlockRows<B>> } / 8, { Symbol<BlockRows<B>> } % 8];
    pub(super) type WideDm<D, E> = DmTensor<D, C2, WideCl, WideSl, E>;
    pub(super) type WideVrf<E> = VrfTensor<f32, C2, WideCl, WideSl, E>;
    pub(super) type WideIn<D, const B: usize> =
        WideDm<D, Pair<m![Hidden % 256 / 128, { Symbol<BlockRows<B>> }], m![Hidden % 128]>>;
    /// [`WideIn`] with its two input blocks as an axis of their own, over which a scale reduces.
    pub(super) type WideParts<D, const B: usize> =
        WideDm<D, Pair<m![Two, { Symbol<BlockRows<B>> }], m![Hidden % 128]>>;
    pub(super) type WideScales<const B: usize> = m![Hidden % 256 / 128, { InBlock<B> }];
    pub(super) type WideTrf<const B: usize> = TrfTensor<
        f8e4m3,
        C2,
        WideCl,
        WideSl,
        m![{ Symbol<BlockRows<B>> } % 8],
        Pair<m![Hidden % 256 / 64], Pair<m![{ Symbol<BlockRows<B>> } / 8], m![Hidden % 64]>>,
    >;
    pub(super) type WideOuts<const B: usize> =
        DmTensor<bf16, C2, WideCl, m![Pe, Slot8, 1 # 8], m![{ InBlock<B> }, Local % 128]>;
    pub(super) type NarrowDm<D, E> = DmTensor<D, C2, DownCl, NarrowSl, E>;
    pub(super) type NarrowVrf<E> = VrfTensor<f32, C2, DownCl, NarrowSl, E>;
    pub(super) type NarrowIn<D, const B: usize> =
        NarrowDm<D, m![{ Symbol<BlockRows<B>> }, Local % 128]>;
    pub(super) type NarrowScales<const B: usize> = InBlock<B>;
    pub(super) type NarrowTrf<const B: usize> = TrfTensor<
        f8e4m3,
        C2,
        DownCl,
        NarrowSl,
        m![{ Symbol<BlockRows<B>> } % 8],
        m![{ Symbol<BlockRows<B>> } / 8, Local % 128],
    >;
    pub(super) type NarrowOuts<const B: usize> = DmTensor<
        bf16,
        C2,
        DownCl,
        m![Pe, Slot8, Hidden % 1024 / 256, 1 # 2],
        m![{ InBlock<B> }, Hidden % 256],
    >;
    /// A scale of each of a slice's two input blocks.
    pub(super) type TwoScales<Fill> = m![Hidden % 256 / 128, { Fill }];
    /// An expert's gate or up projection.
    pub(super) type WideWeight = (
        // In pairs of rows, as the bank has them: 512 bytes in a row a slice (innergate).
        WideDm<f8e4m3, m![Local % 128 / 2, Hidden % 256 / 128, Local % 2, Hidden % 128]>,
        WideDm<f32, TwoScales<m![Copies]>>,
    );
    pub(super) type NarrowWeight = (
        NarrowDm<f8e4m3, m![Hidden % 256, Local % 128]>,
        NarrowDm<f32, TwoScales<m![Copies]>>,
    );
}

/// The matrices a mixture reads before it picks experts, landed for waves of `At` rows.
pub(in super::super) struct Heads<At: AxisName> {
    router: OutsLanded<Expert, At>,
    /// The shared expert's output gate, then its two projections.
    mix: GateLanded,
    gate: OutsLanded<Local, At>,
    up: OutsLanded<Local, At>,
}

impl<At: AxisName> Heads<At> {
    pub(in super::super) fn land(device: &mut Device, mlp: &SparseExperts) -> Self {
        let router = Move::<OutsLanded<Expert, At>>::new().forward(device, &mlp.gate);
        let mix = Move::<GateLanded>::new().forward(device, &mlp.shared_expert_gate);
        let shared = Move::<OutsLanded<Local, At>>::new();
        let gate = shared.forward(device, &mlp.shared_gate_proj);
        let up = shared.forward(device, &mlp.shared_up_proj);
        Self {
            router,
            mix,
            gate,
            up,
        }
    }
}

/// The shared expert's down projection, copied to `Fan` groups of rows.
pub(in super::super) struct Down<Fan: ConstMapping> {
    codes: DmTensor<f8e4m3, C2, DownCl, DownFan<Fan>, m![Hidden % 128, Local % 128]>,
    scales: DmTensor<f32, C2, DownCl, DownFan<Fan>, m![Copies]>,
}

impl<Fan: ConstMapping> Down<Fan> {
    pub(in super::super) fn land(device: &mut Device, mlp: &SparseExperts) -> Self {
        const { assert!(Fan::SIZE == 16) };
        type By<Fan, D, E> = DmTensor<D, C2, DownCl, DownFan<Fan>, E>;
        let down = &mlp.shared_down_proj;
        let scales = Move::<By<Fan, f32, m![Copies]>>::new().forward(device, &down.scales);
        let codes = Move::<By<Fan, f8e4m3, m![Hidden % 128, Local % 128]>>::new()
            .forward(device, &down.codes);
        Self { codes, scales }
    }
}

/// The matrices of the shared expert, held for waves of `R` rows.
struct SharedHeads<R: AxisName> {
    gate: OutsHeld<R>,
    up: OutsHeld<R>,
    mix: GateHeld<R>,
}

impl<R: AxisName> SharedHeads<R> {
    /// The shared expert's activations under its output gate.
    fn activate(
        &self,
        device: &mut Device,
        rows: RowsHeld<R>,
    ) -> Outs<R, bf16, Local, OutsOf<R, Local>> {
        type Parts<R> = Outs<R, bf16, Expert, OutsOf<R, Expert>>;
        type Gates<R> = Outs<R, f32, Expert, m![Copies]>;
        let project = Contract::<Parts<R>, Direct<Main>>::new();
        let gate = project.forward(device, (&rows, &self.gate));
        let up = project.forward(device, (&rows, &self.up));
        let act = Target::<SwiGlu, Parts<R>>::new(SwiGlu).forward(device, (&gate, &up));
        drop((gate, up));
        let mix = Contract::<Gates<R>, Direct<Main>>::new().forward(device, (&rows, &self.mix));
        drop(rows);
        let mix = Target::<Sigmoid, Gates<R>>::new(Sigmoid).forward(device, &mix);
        let mix: Outs<R, f32, Expert, m![1 # 8]> = relabel(mix);
        let mix = Hold::<OutsVrf<R, m![1 # 8]>>::new().forward(device, &mix);
        relabel(times(device, &act, &mix))
    }
}

struct SharedDown<R: AxisName> {
    codes: DownDm<R, f8e4m3, m![Hidden % 128, Local % 128]>,
    scales: DownDm<R, f32, m![1 # 8]>,
}

impl<R: AxisName> SharedDown<R> {
    fn project(
        &self,
        device: &mut Device,
        act: DownDm<R, bf16, m![{ InDown<R> }, Local % 128]>,
    ) -> DownOuts<R> {
        let by_out = Hold::<DownVrf<R, m![1 # 8]>>::new().forward(device, &self.scales);
        let scales = Scale::<Fp8Block, DownDm<R, f32, InDown<R>>>::new().forward(device, &act);
        let codes = Encode::<Fp8Block, DownDm<R, f8e4m3, m![{ InDown<R> }, Local % 128]>>::new()
            .forward(device, (&act, &scales));
        drop(act);
        let held = Hold::<DownTrf<R>>::new().forward(device, &codes);
        drop(codes);
        let scales: DownDm<R, f32, InDownLanes<R>> = relabel(scales);
        let by_row = Hold::<DownVrf<R, InDownLanes<R>>>::new().forward(device, &scales);
        Contract::<DownOuts<R>, Direct<Main>, Fp8Block>::new()
            .forward(device, ((&held, &by_row), (&self.codes, &by_out)))
    }
}

type CellVrf = VrfTensor<i32, C2, m![2], m![Expert], m![1 # 8]>;

/// How a plan's picks fill blocks.
struct Counted {
    /// Each expert's first block.
    first: CellVrf,
    /// Each block's expert.
    owners: OwnersDm,
    /// Live blocks of each group on each PE.
    lengths: LengthsHbm,
    blocks: usize,
    /// Each block's gate, up and down codes in the bank.
    codes_at: [OwnersDm; 3],
}

/// The experts of one group's blocks, how many a PE holds, and where this chip's halves of their gate, up and down codes
/// lie in the bank.
type Located = (OwnersSpm, HbmTensor<i32, C2, m![Pe]>, [HbmTensor<i32, C2, m![Pe, Slot8]>; 3]);

/// Every expert's codes, whole on each chip (innergate): expert `e`'s gate, up and down codes at `e * STRIDE` and
/// [`PARTS`] on, rows in pairs. A chip reads the half of the inner features that `bases` names: byte offsets of the
/// three parts of expert 0, its own on each chip.
#[derive(Clone, Copy)]
pub struct ExpertBank<'a> {
    pub codes: &'a BankCodes,
    pub bases: &'a HbmTensor<i32, C2, m![Parts, Copies]>,
}

/// The bank in steps of a gate's half.
pub type BankCodes = HbmTensor<f8e4m3, C2, m![StepsWide, Local / 2, Hidden / 128, Local % 2, Hidden % 128]>;

/// Bytes from one expert to the next.
pub const STRIDE: usize = 3 * ((1 << 20) + (8 << 10));
axes![Parts = 3, StepsWide = 1548, StepsNarrow = 774, Halves = 2];
const _: () = assert!(StepsWide::SIZE << 19 == Expert::SIZE * STRIDE && StepsNarrow::SIZE << 20 == Expert::SIZE * STRIDE);

impl Counted {
    fn new<N: AxisName, const B: usize>(
        device: &mut Device,
        chosen: &OnExperts<i32, m![{ Symbol<N> }, TopK]>,
        expert: &CellVrf,
        tables: &Tables,
        bank: ExpertBank<'_>,
    ) -> Self {
        let picks = Histogram::<Expert, ExpertCell>::new().forward(device, (chosen, expert));
        let count = BlockCount::<B, ExpertCell>::new().forward(device, &picks);
        drop(picks);
        let count = Hold::<CellVrf>::new().forward(device, &count);
        let first =
            Bases::<Expert, ExpertCell>::new().forward(device, (&tables.by_expert, expert, &count));
        let end = Target::<Add, ExpertCell>::new(Add).forward(device, (&first, &count));
        drop(count);
        let first = Hold::<CellVrf>::new().forward(device, &first);
        let ends = Hold::<CellVrf>::new().forward(device, &end);
        let total = Max::<Expert, Lone<i32, m![1 # 8]>, Direct<Main>>::new().forward(device, &end);
        drop(end);
        let owners =
            Owners::<B, Lone<i32, m![Blk512]>>::new().forward(device, (&tables.blocks, &ends));
        drop(ends);
        let held = Hold::<LoneVrf<i32, m![1 # 8]>>::new().forward(device, &total);
        let lengths = RunLengths::<8, Runs>::new().forward(device, (&tables.run_starts, &held));
        drop(held);
        let lengths = Move::<LengthsHbm>::new().forward(device, &lengths);
        let total = Move::<HbmTensor<i32, C2, m![1]>>::new().forward(device, &total);
        let owners: OwnersDm = relabel(owners);
        let codes_at = [0, 1, 2].map(|part| codes_at(device, &owners, bank, part));
        Self {
            first,
            codes_at,
            owners,
            lengths,
            blocks: Extent::<m![{ Symbol<BlocksOf<N>> }]>::new().forward(device, &total),
        }
    }

    #[inline]
    fn locate(&self, device: &mut Device, group: usize) -> Located {
        (
            Move::<OwnersSpm>::new().forward(device, (&self.owners, group)),
            Move::<HbmTensor<i32, C2, m![Pe]>>::new().forward(device, (&self.lengths, group)),
            [0, 1, 2].map(|part: usize| {
                let mut at: HbmTensor<i32, C2, m![Pe, Slot8]> = HbmTensor::new();
                self.codes_at[part]
                    .view()
                    .tile::<Symbol<Grp16>, 1, Pair<m![1 # 16], Pair<m![Pe], m![Slot8]>>>(group)
                    .to_hbm_view(&mut device.tdma, at.view_mut());
                at
            }),
        )
    }
}

/// `owner * STRIDE + base` of every block.
fn codes_at(device: &mut Device, owners: &OwnersDm, bank: ExpertBank<'_>, part: usize) -> OwnersDm {
    let base: Lone<i32, m![Copies]> = bank.bases.view().tile::<m![Parts], 1, m![1 # 3, Copies]>(part).to_dm(&mut device.tdma);
    // One number, a copy a lane.
    let base: Lone<i32, m![1 # 8]> = relabel(base);
    let base = Hold::<LoneVrf<i32, m![1 # 8]>>::new().forward(device, &base);
    device
        .main
        .begin(owners.view())
        .fetch::<Pair<Symbol<Grp16>, m![Pe]>, m![Slot8]>()
        .collect::<Pair<Symbol<Grp16>, m![Pe]>, m![Slot8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, const { STRIDE as i32 })
        .vector_fxp(FxpBinaryOp::AddFxp, &base)
        .vector_final()
        .commit_trim::<m![Slot8]>()
        .commit()
}

/// A group's rows in registers.
struct GroupHeld<const B: usize> {
    codes: WideTrf<B>,
    scales: WideVrf<WideScales<B>>,
}

impl<const B: usize> GroupHeld<B> {
    fn project(&self, device: &mut Device, (codes, scales): WideWeight) -> WideOuts<B> {
        let scales: WideDm<f32, TwoScales<m![1 # 8]>> = relabel(scales);
        let scales = Hold::<WideVrf<TwoScales<m![1 # 8]>>>::new().forward(device, &scales);
        Contract::<WideOuts<B>, Direct<Main>, Fp8Block>::new()
            .forward(device, ((&self.codes, &self.scales), (As::<_, m![Local % 128, Hidden % 256]>::new(&codes), &scales)))
    }
}

/// `waves` waves of `R` rows, `J` of them in a plan, in blocks of `B` rows.
#[inline]
pub(in super::super) fn mix<
    W: AxisName,
    J: AxisName,
    R: AxisName,
    At: AxisName,
    Fan: ConstMapping,
    const B: usize,
>(
    device: &mut Device,
    rows: RowsHbm<W, R>,
    waves: usize,
    mlp: &SparseExperts,
    (heads, down): (Heads<At>, Down<Fan>),
    tables: &Tables,
    bank: ExpertBank<'_>,
) -> RowsHbm<W, R> {
    const { assert!(RouteOuts::<R>::SIZE == RouteOuts::<At>::SIZE) };
    let router: OutsHeld<R> = relabel(heads.router);
    let shared = SharedHeads::<R> {
        gate: relabel(heads.gate),
        up: relabel(heads.up),
        mix: relabel(heads.mix),
    };
    let down = SharedDown::<R> {
        codes: relabel(down.codes),
        scales: relabel(down.scales),
    };

    let mut ids = ChoicesHbm::<J, R, i32>::new();
    if const { J::SIZE > 1 } {
        // A wave past the last routes no row, and its picks count for no expert.
        type Unrouted = DmTensor<i32, C2, m![2], m![256], m![TopK]>;
        let none = Move::<Unrouted>::new().forward(device, &tables.unrouted);
        let none: ByRow<R, i32, m![TopK]> = relabel(none);
        for wave in 0..J::SIZE {
            ids = Move::<ChoicesHbm<J, R, i32>>::new().forward(device, (ids, wave, &none));
        }
    }
    let mut picks = (ids, ChoicesHbm::<J, R, f32>::new());
    let mut acts = ActsHbm::<W, R>::new();
    // One wave's activations wait in data memory until its picks are on their way.
    let act = if const { J::SIZE == 1 } {
        let (held, logits) = score(device, &rows, 0, &router);
        picks = pick(device, logits, 0, tables, picks);
        Some(shared.activate(device, held))
    } else {
        for wave in 0..waves {
            let (held, logits) = score(device, &rows, wave, &router);
            picks = pick(device, logits, wave, tables, picks);
            let act = shared.activate(device, held);
            acts = keep(device, act, wave, acts);
        }
        None
    };
    drop((router, shared));
    let ids: PlanHbm<J, R, i32> = relabel_hbm(picks.0);

    // An eighth of the picks lands on a slice; the switch completes each group of eight.
    type Eighths<N> = DmTensor<
        i32,
        C2,
        m![2],
        m![32, N / ({ Symbol<EighthOf<N>> })],
        m![N % ({ Symbol<EighthOf<N>> }), TopK],
    >;
    let chosen = Move::<Eighths<Plan<J, R>>>::new().forward(device, &ids);
    let chosen =
        Route::<OnExperts<i32, m![{ Symbol<Plan<J, R>> }, TopK]>>::new().forward(device, &chosen);
    let expert = Hold::<CellVrf>::new().forward(device, &tables.expert);
    let zeros = Hold::<CellVrf>::new().forward(device, &tables.zeros);
    if let Some(act) = act {
        acts = keep(device, act, 0, acts);
    }
    let load = Move::<ByRow<R, bf16, m![Hidden]>>::new();
    // One wave's operands land here, ahead of the experts that fill the DMA queue.
    let early = const { J::SIZE == 1 }.then(|| {
        (
            load_acts::<W, R>(device, &acts, 0),
            load.forward(device, (&rows, 0)),
        )
    });

    let counted = Counted::new::<Plan<J, R>, B>(device, &chosen, &expert, tables, bank);

    // The first group's experts are known here.
    let at = counted.locate(device, 0);
    let mut gate = gather_wide(device, bank, 0, &mlp.gate_proj, &at);
    let mut up = gather_wide(device, bank, 1, &mlp.up_proj, &at);
    let mut narrow = gather_narrow(device, bank, &mlp.down_proj, &at);

    // The rest of the plan runs beside the first group's gathers.
    let rank = rank::<Plan<J, R>>(device, &chosen, (&expert, &zeros), tables);
    type Lists<N> = OnExperts<i32, m![TopK, { Symbol<N> }]>;
    type Lanes<N> = Lone<i32, m![TopK, { Symbol<N> }]>;
    let lists = Transpose2d::<Lists<Plan<J, R>>, Direct<Main>>::new().forward(device, &chosen);
    let slots = Slots::<B, Lanes<Plan<J, R>>, Direct<Main>, m![TopK]>::new()
        .forward(device, (&lists, &expert, &rank, &counted.first));
    drop((chosen, lists, expert, zeros, rank, ids));
    let offsets = Offsets::<{ Hidden::SIZE * 2 }, Lanes<Plan<J, R>>>::new().forward(device, &slots);
    drop(slots);
    let places =
        Move::<PassHbm<TopK, m![{ Symbol<Plan<J, R>> }], i32>>::new().forward(device, &offsets);
    let places: PassHbm<ChoiceWaves<J>, m![R], i32> = relabel_hbm(places);

    let mut shared = RowsHbm::<W, R>::new();
    let mut blocks = PlacesHbm::<Plan<J, R>, B>::new();
    let place = |device: &mut Device, wave: usize, landed, shared, mut blocks| {
        let (act, scattered): (DownDm<R, _, _>, ByRow<R, _, _>) = landed;
        // Issued first, the projection runs beside the scatters.
        let projected = down.project(device, act);
        #[unroll]
        for choice in 0..TopK::SIZE {
            blocks = Target::<Scatter, PlacesHbm<Plan<J, R>, B>, Tdma>::new(Scatter).forward(
                device,
                (blocks, &scattered, &places, wave + choice * J::SIZE),
            );
        }
        let shared = Move::<RowsHbm<W, R>>::new().forward(device, (shared, wave, &projected));
        (shared, blocks)
    };
    if let Some(landed) = early {
        (shared, blocks) = place(device, 0, landed, shared, blocks);
    } else {
        for wave in 0..waves {
            let act = load_acts::<W, R>(device, &acts, wave);
            let landed = (act, load.forward(device, (&rows, wave)));
            (shared, blocks) = place(device, wave, landed, shared, blocks);
        }
    }
    drop((down, acts, rows));

    let blocks: GroupsHbm<Plan<J, R>, B> = relabel_hbm(blocks);
    let mut outs = GroupsHbm::<Plan<J, R>, B>::new();
    let load = Move::<WideIn<bf16, B>>::new();
    let mut group = load.forward(device, (&blocks, 0));
    // Combining reads the picks row by row; they turn beside the first rows' landing.
    let turned = Transpose2d::<Lone<i32, m![{ Symbol<Plan<J, R>> }, TopK]>, Direct<Main>>::new()
        .forward(device, &offsets);
    drop(offsets);
    let places = Move::<PlanHbm<J, R, i32>>::new().forward(device, &turned);
    drop((turned, at));

    // Whole multiples of 32 blocks run one empty group, so the loop ends at the count itself.
    let last = (counted.blocks / 32).min(Groups::<Plan<J, R>>::SIZE - 1);
    for g in 0..last {
        let held = hold_group::<B>(device, group);
        let gated = held.project(device, gate);
        let at = counted.locate(device, g + 1);
        group = load.forward(device, (&blocks, g + 1));
        gate = gather_wide(device, bank, 0, &mlp.gate_proj, &at);
        let raised = held.project(device, up);
        drop(held);
        let act = narrow_input(device, gated, raised);
        // Behind the activations' move, so the down projection runs while the next `up` lands.
        up = gather_wide(device, bank, 1, &mlp.up_proj, &at);
        let out = project_narrow(device, act, narrow);
        outs = Move::<GroupsHbm<Plan<J, R>, B>>::new().forward(device, (outs, g, &out));
        narrow = gather_narrow(device, bank, &mlp.down_proj, &at);
    }
    let held = hold_group::<B>(device, group);
    let gated = held.project(device, gate);
    let raised = held.project(device, up);
    drop(held);
    let act = narrow_input(device, gated, raised);
    let out = project_narrow(device, act, narrow);
    outs = Move::<GroupsHbm<Plan<J, R>, B>>::new().forward(device, (outs, last, &out));
    drop((counted, blocks));

    let out = combine::<R, PassOf<R>, PassesOf<W, R>, PassesOf<J, R>, Places<Plan<J, R>, B>>(
        device,
        waves,
        (&relabel_hbm(outs), &relabel_hbm(shared)),
        (&relabel_hbm(places), &relabel_hbm(picks.1)),
    );
    relabel_hbm(out)
}

// # Routing

/// Lands a wave's rows and scores them; the shared expert reads the same registers.
fn score<W: AxisName, R: AxisName>(
    device: &mut Device,
    rows: &RowsHbm<W, R>,
    wave: usize,
    router: &OutsHeld<R>,
) -> (RowsHeld<R>, ByRow<R, f32, m![Expert]>) {
    let rows = Move::<RowsLanded<R>>::new().forward(device, (rows, wave));
    let rows: Held<R, m![R % ({ Symbol<RouteRows<R>> }), Hidden % 128]> = relabel(rows);
    let held = Hold::<RowsHeld<R>>::new().forward(device, &rows);
    drop(rows);
    let scores = Contract::<Outs<R, f32, Expert, OutsOf<R, Expert>>, Direct<Main>>::new()
        .forward(device, (&held, router));
    let logits = Move::<ByRow<R, f32, m![Expert]>>::new().forward(device, &scores);
    (held, logits)
}

/// The best eight of each row's logits, and their softmax.
fn pick<J: AxisName, R: AxisName>(
    device: &mut Device,
    logits: ByRow<R, f32, m![Expert]>,
    wave: usize,
    tables: &Tables,
    (ids_out, weights_out): (ChoicesHbm<J, R, i32>, ChoicesHbm<J, R, f32>),
) -> (ChoicesHbm<J, R, i32>, ChoicesHbm<J, R, f32>) {
    type Picks = (OnSlices<i32, m![TopK]>, OnSlices<f32, m![TopK]>);
    type Weights<R> = ByRow<R, f32, m![TopK]>;
    type Each<R> = ByRow<R, f32, m![1 # 8]>;
    let logits: OnSlices<f32, m![Expert]> = relabel(logits);
    let (ids, scores) =
        routing::TopK::<8, Picks, Direct<Main>>::new().forward(device, (&logits, &tables.by_slice));
    let ids: ByRow<R, i32, m![TopK]> = relabel(ids);
    let scores: Weights<R> = relabel(scores);
    drop(logits);
    let top = Max::<TopK, Each<R>, Direct<Main>>::new().forward(device, &scores);
    let top = Hold::<ByRowVrf<R>>::new().forward(device, &top);
    let odds = ShiftExp::<Weights<R>, Direct<Main>>::new().forward(device, (&scores, &top));
    drop((scores, top));
    let all = Sum::<TopK, Each<R>, Direct<Main>>::new().forward(device, &odds);
    let all = Hold::<ByRowVrf<R>>::new().forward(device, &all);
    let weights = Target::<Divide, Weights<R>>::new(Divide).forward(device, (&odds, &all));
    drop((odds, all));
    (
        Move::<ChoicesHbm<J, R, i32>>::new().forward(device, (ids_out, wave, &ids)),
        Move::<ChoicesHbm<J, R, f32>>::new().forward(device, (weights_out, wave, &weights)),
    )
}

/// Stores a wave's activations, a row a slice on the way.
fn keep<W: AxisName, R: AxisName>(
    device: &mut Device,
    act: Outs<R, bf16, Local, OutsOf<R, Local>>,
    wave: usize,
    out: ActsHbm<W, R>,
) -> ActsHbm<W, R> {
    let act = Move::<ByRow<R, bf16, m![Local]>>::new().forward(device, &act);
    Move::<ActsHbm<W, R>>::new().forward(device, (out, wave, &act))
}

// # The shared expert's down projection

fn load_acts<W: AxisName, R: AxisName>(
    device: &mut Device,
    acts: &ActsHbm<W, R>,
    wave: usize,
) -> DownDm<R, bf16, m![{ InDown<R> }, Local % 128]> {
    type Copied<R> = DmTensor<
        bf16,
        C2,
        m![2],
        m![R / ({ Symbol<SharedRows<R>> }) # 16, 8, Local / 128],
        m![{ InDown<R> }, Local % 128],
    >;
    relabel(Move::<Copied<R>>::new().forward(device, (acts, wave)))
}

// # Blocks

/// Each pick's place among those of its expert.
fn rank<N: AxisName>(
    device: &mut Device,
    chosen: &OnExperts<i32, m![{ Symbol<N> }, TopK]>,
    (expert, zeros): (&CellVrf, &CellVrf),
    tables: &Tables,
) -> OnExperts<i32, m![{ Symbol<N> }]> {
    type Ranks<N> = OnExperts<i32, m![{ Symbol<N> }]>;
    if const { N::SIZE != 256 && N::SIZE != 512 } {
        return Rank::<Ranks<N>>::new().forward(device, (chosen, expert, zeros));
    }
    // A pick counts for the rows behind it: lower triangles of rows and of blocks of rows.
    type Triangle<L, E> = TrfTensor<bf16, C2, m![2], m![Expert], L, E>;
    let rows = Mask::<OnExperts<bf16, m![Out32, In32]>, Direct<Main>, Broadcast<1>>::new()
        .forward(device, &tables.blocks);
    let rows = Hold::<Triangle<m![Out32 % 8], m![Out32 / 8, In32]>>::new().forward(device, &rows);
    let blocks = Mask::<
        OnExperts<bf16, m![{ Symbol<Blocks<N>> }, { Symbol<N> }]>,
        Direct<Main>,
        Broadcast<32>,
    >::new()
    .forward(device, &tables.blocks);
    let blocks = Hold::<
        Triangle<m![{ Symbol<Blocks<N>> } % 8], m![{ Symbol<Blocks<N>> } / 8, { Symbol<N> }]>,
    >::new()
    .forward(device, &blocks);
    Rank::<Ranks<N>>::new().forward(device, (chosen, expert, &rows, &blocks))
}

// # Routed experts

/// The codes of a group's experts from the bank, this chip's half of their inner features; their scales from a table.
#[inline]
fn gather_wide(device: &mut Device, bank: ExpertBank<'_>, part: usize, scales: &ExpGuScalesHbm, at: &Located) -> WideWeight {
    let codes = bank.codes
        .gather::<m![StepsWide], m![Local / 2, Hidden / 128, Local % 2, Hidden % 128]>()
        .by_byte_offsets(&at.2[part])
        .prefix::<m![Slot8], _>(&at.1, 0)
        .overfetch()
        .to_dm(&mut device.tdma);
    let scales = Target::<Gather, _, Tdma>::new(Gather).forward(device, (scales, &at.0, &at.1));
    (codes, scales)
}

#[inline]
fn gather_narrow(device: &mut Device, bank: ExpertBank<'_>, scales: &ExpDnScalesHbm, at: &Located) -> NarrowWeight {
    // SAFETY: the same bytes, named as the down projections lie.
    let table: HbmTensorView<'_, f8e4m3, C2, m![StepsNarrow, Hidden / 2, Halves, Local / 128, Hidden % 2, Local % 128]> =
        unsafe { bank.codes.view().reshape() };
    let codes = table
        .tile::<m![Halves], 1, m![StepsNarrow, Hidden / 2, 1 # 2, Local / 128, Hidden % 2, Local % 128]>(0)
        .gather::<m![StepsNarrow], m![Hidden / 2, 1 # 2, Local / 128, Hidden % 2, Local % 128]>()
        .by_byte_offsets(&at.2[2])
        .prefix::<m![Slot8], _>(&at.1, 0)
        .overfetch()
        .to_dm(&mut device.tdma);
    let scales = Target::<Gather, _, Tdma>::new(Gather).forward(device, (scales, &at.0, &at.1));
    (codes, scales)
}

fn hold_group<const B: usize>(device: &mut Device, rows: WideIn<bf16, B>) -> GroupHeld<B> {
    let rows: WideParts<bf16, B> = relabel(rows);
    let scales = Scale::<Fp8Block, WideDm<f32, m![Two, { Symbol<BlockRows<B>> }]>>::new()
        .forward(device, &rows);
    let codes = Encode::<Fp8Block, WideParts<f8e4m3, B>>::new().forward(device, (&rows, &scales));
    drop(rows);
    let codes: WideIn<f8e4m3, B> = relabel(codes);
    let held = Hold::<WideTrf<B>>::new().forward(device, &codes);
    drop(codes);
    let scales: WideDm<f32, WideScales<B>> = relabel(scales);
    GroupHeld {
        codes: held,
        scales: Hold::<WideVrf<WideScales<B>>>::new().forward(device, &scales),
    }
}

/// The activations of a group's experts, on the slices of their down projections.
fn narrow_input<const B: usize>(
    device: &mut Device,
    gate: WideOuts<B>,
    up: WideOuts<B>,
) -> NarrowIn<bf16, B> {
    let act = Target::<SwiGlu, WideOuts<B>>::new(SwiGlu).forward(device, (&gate, &up));
    drop((gate, up));
    Move::<NarrowIn<bf16, B>>::new().forward(device, &act)
}

fn project_narrow<const B: usize>(
    device: &mut Device,
    act: NarrowIn<bf16, B>,
    (weight, by_out): NarrowWeight,
) -> NarrowOuts<B> {
    let scales =
        Scale::<Fp8Block, NarrowDm<f32, m![{ Symbol<BlockRows<B>> }]>>::new().forward(device, &act);
    let codes = Encode::<Fp8Block, NarrowIn<f8e4m3, B>>::new().forward(device, (&act, &scales));
    drop(act);
    let held = Hold::<NarrowTrf<B>>::new().forward(device, &codes);
    drop(codes);
    let scales: NarrowDm<f32, NarrowScales<B>> = relabel(scales);
    let by_row = Hold::<NarrowVrf<NarrowScales<B>>>::new().forward(device, &scales);
    drop(scales);
    let by_out: NarrowDm<f32, TwoScales<m![1 # 8]>> = relabel(by_out);
    let by_out = Hold::<NarrowVrf<TwoScales<m![1 # 8]>>>::new().forward(device, &by_out);
    Contract::<NarrowOuts<B>, Direct<Main>, Fp8Block>::new()
        .forward(device, ((&held, &by_row), (&weight, &by_out)))
}
