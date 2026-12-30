use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::{InterFirst, IntraFirst};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, IntraSliceReduce, Narrow, Tag, Way::Way4, Way::Way8,
};
use furiosa_opt_std::prelude::*;

pub use along::{Along, Dense, Down, Everywhere, Folded, Slices};
use dot::Contract;
pub use neighbors::{Dealt, Neighbors};

use super::pass::Eight;
use super::{Fetched, Float, Lanes, Words};
use crate::Module;
use crate::ops::primitives::method::{ContractMethod, TensorUnit};
use crate::tensor::map::ConstMapping;

mod along;
pub mod dot;
mod neighbors;

/// How a [`Fold`] combines values: an associative operator and its identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub enum Monoid {
    Max,
    Min,
    Sum,
    /// A sum, over the number of values.
    Mean,
    /// Of I32 masks. The engine has no reduction for it, so it folds under [`Each`].
    BitOr,
}

impl Monoid {
    pub(super) const fn within(self) -> IntraSliceReduceOpF32 {
        match self {
            Self::Max => IntraSliceReduceOpF32::Max,
            Self::Min => IntraSliceReduceOpF32::Min,
            Self::Sum | Self::Mean => IntraSliceReduceOpF32::Add,
            Self::BitOr => panic!("masks are I32"),
        }
    }

    pub(super) const fn across(self) -> InterSliceReduceOpF32 {
        match self {
            Self::Max => InterSliceReduceOpF32::Max,
            Self::Min => InterSliceReduceOpF32::Min,
            Self::Sum | Self::Mean => InterSliceReduceOpF32::Add,
            Self::BitOr => panic!("masks are I32"),
        }
    }

    const fn seed(self) -> ClipBinaryOpF32 {
        match self {
            Self::Max => ClipBinaryOpF32::Max,
            Self::Min => ClipBinaryOpF32::Min,
            Self::Sum | Self::Mean => ClipBinaryOpF32::Add,
            Self::BitOr => panic!("masks are I32"),
        }
    }

    /// Within a slice, over slices, and onto a seed. A sum saturates.
    pub(super) const fn words(
        self,
    ) -> (
        IntraSliceReduceOpI32,
        InterSliceReduceOpI32,
        ClipBinaryOpI32,
    ) {
        match self {
            Self::Max => (
                IntraSliceReduceOpI32::Max,
                InterSliceReduceOpI32::Max,
                ClipBinaryOpI32::Max,
            ),
            Self::Min => (
                IntraSliceReduceOpI32::Min,
                InterSliceReduceOpI32::Min,
                ClipBinaryOpI32::Min,
            ),
            Self::Sum => (
                IntraSliceReduceOpI32::AddSat,
                InterSliceReduceOpI32::AddSat,
                ClipBinaryOpI32::AddFxpSat,
            ),
            Self::Mean => panic!("an I32 mean is not exact"),
            Self::BitOr => panic!("masks fold under `Each`"),
        }
    }
}

/// A scalar whose lanes the engine folds.
pub trait Reduced: VeScalar {
    /// Folds `Axis` within a slice, to `Rows` packets of `Lane`.
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> Lanes<'l, T, IntraSliceReduce, Chip, Cluster, Slice, Rows, Lane, Self, Stashed>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>;

    /// Folds the slices that `To` does not tell apart, to `Rows` packets, after the stages of each.
    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Rows, Packet>
    where
        Stage: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>;

    /// [`across`](Self::across) as the only stage of a pass.
    fn first_across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, Chip, Cluster, Slice, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Time, Packet>;
}

impl Reduced for f32 {
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> Lanes<'l, T, IntraSliceReduce, Chip, Cluster, Slice, Rows, Lane, Self, Stashed>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    {
        Lanes(
            stream
                .0
                .vector_intra_slice_reduce::<Axis, Rows, Lane>(const { BY.within() }),
        )
    }

    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Rows, Packet>
    where
        Stage: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    {
        stream
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final()
    }

    fn first_across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, Chip, Cluster, Slice, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Time, Packet> {
        stream
            .vector_inter_slice_reduce::<To, Time>(const { BY.across() })
            .vector_final()
    }
}

impl Reduced for i32 {
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Lanes<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> Lanes<'l, T, IntraSliceReduce, Chip, Cluster, Slice, Rows, Lane, Self, Stashed>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    {
        Lanes(
            stream
                .0
                .vector_intra_slice_reduce::<Axis, Rows, Lane>(const { BY.words().0 }),
        )
    }

    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Self, Stashed>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Rows, Packet>
    where
        Stage: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    {
        stream
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.words().1 })
            .vector_final()
    }

    fn first_across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Time: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, Chip, Cluster, Slice, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, Self, Chip, Cluster, To, Time, Packet> {
        stream
            .vector_inter_slice_reduce::<To, Time>(const { BY.words().1 })
            .vector_final()
    }
}

/// A function of every value of an axis, combined under `BY`, in one pass of `Unit` that ends in
/// `Dst`.
///
/// `Over` is what the fold removes:
///
/// - an axis that a slice holds whole, or a chunk of one, whose slices then combine theirs and all
///   hold the result. Both fold onto a seed;
/// - [`Across`]: an axis whose rows go to a slice each;
/// - [`Each`]: an axis taken a value at a time, a pass each;
/// - [`Parts`](super::Parts): the slices that hold the parts of a value;
/// - [`Dot`]: the inner axis of a contraction, which its operands name;
/// - [`Along`](super::Along), [`Down`](super::Down) and [`Slices`](super::Slices): an axis read in
///   packets that the fold names.
///
/// `Fold::<{ Monoid::Mean }, Dst, m![Width]>::on(Main, |x| x.square())`
pub struct Fold<const BY: Monoid, Dst, Over = Dot, Unit = (), F = ()>(
    pub(super) Unit,
    pub(super) F,
    pub(super) PhantomData<fn() -> (Dst, Over)>,
);

/// The products of a contraction, of BF16, FP8 or NVFP4 operands.
pub struct Dot;

/// What slices folded to, eight lanes wide.
pub(crate) type Joint<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Packet, Stashed = Fresh> =
    Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Stashed,
        stage::Standalone,
        { InterFirst },
        { Way8 },
    >;

/// A stream that a fold over `Over` maps: `Row` rows of it.
type Rows<
    'l,
    const T: Tu,
    Stage,
    Chip,
    Cluster,
    Slice,
    Row,
    Over,
    Stashed = Fresh,
    const ORDER: stage::VeOrder = { IntraFirst },
> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    m![{ Row }, { Over } / 4],
    m![{ Over } % 4],
    f32,
    Stashed,
    stage::Standalone,
    ORDER,
    { Way4 },
>;
type WordRows<'l, const T: Tu, Stage, Chip, Cluster, Slice, Row, Over, Stashed = Fresh> =
    Words<'l, T, Stage, Chip, Cluster, Slice, m![{ Row }, { Over } / 8], m![{ Over } % 8], Stashed>;

impl<Dst> Fold<{ Monoid::Sum }, Dst> {
    pub const fn dot<Method: ContractMethod>(
        method: Method,
    ) -> Fold<{ Monoid::Sum }, Dst, Dot, Method> {
        Fold(method, (), PhantomData)
    }
}

impl<Args, Dst, Method: ContractMethod> Module<Args> for Fold<{ Monoid::Sum }, Dst, Dot, Method>
where
    Contract<Dst, Method>: Module<Args>,
{
    type Output = <Contract<Dst, Method> as Module<Args>>::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        Contract::<Dst, Method>::new().forward(device, args)
    }
}

impl<const BY: Monoid, Chip: M, Cluster: M, Slice: M, Row: M, Over: M>
    Fold<BY, DmTensor<f32, Chip, Cluster, Slice, Row>, Over>
{
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, DmTensor<f32, Chip, Cluster, Slice, Row>, Over, Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Rows<'l, T, Narrow, Chip, Cluster, Slice, Row, Over>,
        ) -> Rows<'l, T, Stage, Chip, Cluster, Slice, Row, Over, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, f, PhantomData)
    }
}

impl<
    'a,
    const BY: Monoid,
    const T: Tu,
    In,
    Chip,
    Cluster,
    Slice,
    Row,
    Over,
    Unit,
    F,
    Stage,
    Stashed,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, m![{ Row }, Over]>,
        f32,
    )> for Fold<BY, DmTensor<f32, Chip, Cluster, Slice, Row>, Symbol<Over>, Unit, F>
where
    In: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Row: M,
    Over: AxisName + 'static,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Rows<'l, T, Narrow, Chip, Cluster, Slice, Row, Symbol<Over>>,
    ) -> Rows<'l, T, Stage, Chip, Cluster, Slice, Row, Symbol<Over>, Stashed>,
    Stage: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    Stashed: StashState,
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, Row>;

    fn forward(
        &self,
        device: &mut Device,
        (input, seed): (
            DmTensorView<'a, In, Chip, Cluster, Slice, m![{ Row }, Over]>,
            f32,
        ),
    ) -> Self::Output {
        within::<BY, T, In, Chip, Cluster, Slice, Row, Over, Symbol<Over>, _, _, _>(
            Unit::context(device),
            input,
            &self.1,
            seed,
        )
        .vector_final()
        .transpose::<m![{ Row } / 2], m![{ Row } % 2 # 8]>()
        .commit_trim::<m![{ Row } % 2]>()
        .commit()
    }
}

impl<const BY: Monoid, Chip: M, Cluster: M, Slice: M, Row: M, Over: M>
    Fold<BY, DmTensor<i32, Chip, Cluster, Slice, Row>, Over>
{
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, DmTensor<i32, Chip, Cluster, Slice, Row>, Over, Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            WordRows<'l, T, Tag, Chip, Cluster, Slice, Row, Over>,
        ) -> WordRows<'l, T, Stage, Chip, Cluster, Slice, Row, Over, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, f, PhantomData)
    }
}

/// A sum saturates.
impl<'a, const BY: Monoid, const T: Tu, Chip, Cluster, Slice, Row, Over, Unit, F, Stage, Stashed>
    Module<(
        DmTensorView<'a, i32, Chip, Cluster, Slice, m![{ Row }, Over]>,
        i32,
    )> for Fold<BY, DmTensor<i32, Chip, Cluster, Slice, Row>, Symbol<Over>, Unit, F>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Row: M,
    Over: AxisName + 'static,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        WordRows<'l, T, Tag, Chip, Cluster, Slice, Row, Symbol<Over>>,
    ) -> WordRows<'l, T, Stage, Chip, Cluster, Slice, Row, Symbol<Over>, Stashed>,
    Stage: stage::Stage + stage::CanTransitionTo<Narrow>,
    Stashed: StashState,
{
    type Output = DmTensor<i32, Chip, Cluster, Slice, Row>;

    fn forward(
        &self,
        device: &mut Device,
        (input, seed): (
            DmTensorView<'a, i32, Chip, Cluster, Slice, m![{ Row }, Over]>,
            i32,
        ),
    ) -> Self::Output {
        let stream = Unit::context(device)
            .begin(input)
            .fetch::<m![{ Row }, Over / 8], m![Over % 8]>()
            .collect::<m![{ Row }, Over / 8], m![Over % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        (self.1)(Lanes(stream))
            .0
            .vector_narrow_split::<m![{ Row }, Over / 4], m![Over % 4]>()
            .vector_intra_slice_reduce::<Over, Row, m![1 # 4]>(const { BY.words().0 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(const { BY.words().2 }, seed)
            .vector_final()
            .transpose::<m![{ Row } / 2], m![{ Row } % 2 # 8]>()
            .commit_trim::<m![{ Row } % 2]>()
            .commit()
    }
}

/// Each of the `Row` rows of `input`, `f` of its values `Part` of `Over` combined onto `seed`.
fn within<
    'l,
    const BY: Monoid,
    const T: Tu,
    In,
    Chip,
    Cluster,
    Slice,
    Row,
    Over,
    Part,
    F,
    Stage,
    Stashed,
>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, m![{ Row }, { Part }]>,
    f: &F,
    seed: f32,
) -> VectorClipTensor<'l, T, f32, Chip, Cluster, Slice, Row, m![1 # 8], Stashed, { IntraFirst }>
where
    In: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Row: M,
    Over: AxisName,
    Part: ConstMapping,
    F: Fn(
        Rows<'l, T, Narrow, Chip, Cluster, Slice, Row, Part>,
    ) -> Rows<'l, T, Stage, Chip, Cluster, Slice, Row, Part, Stashed>,
    Stage: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    Stashed: StashState,
{
    let rows = f(Lanes(
        unit.begin(input)
            .fetch::<m![{ Row }, { Part } / ({ Symbol<Fetched<In, Part>> })], m![{ Part } % ({ Symbol<Fetched<In, Part>> })]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Row }, { Part } / 8], m![{ Part } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Row }, { Part } / 4], m![{ Part } % 4]>(),
    ))
    .0
    .vector_intra_slice_reduce::<Over, Row, m![1 # 4]>(const { BY.within() });
    let rows = if const { matches!(BY, Monoid::Mean) } {
        rows.vector_fp_div(const { Over::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
    } else {
        rows.vector_widen_pad::<m![1 # 8]>()
    };
    rows.vector_clip(const { BY.seed() }, seed)
}
