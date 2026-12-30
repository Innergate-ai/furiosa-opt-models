//! A contraction in an order that the caller names, over one tensor that streams and one that lies
//! in the contraction's registers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{self, Tag};
use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::float::Float;
use crate::ops::primitives::fold::{Fold, Monoid};
use crate::ops::primitives::method::Main;
use crate::ops::primitives::pass::{Eight, Keep, Order, Packets, Sink};
use crate::ops::primitives::stream::Lanes;

/// How the products of a [`Fold`] are ordered, each a [`Packets`] of its packets in time and of one
/// packet's values:
///
/// - `Fetches`, as the tensor is read, and `Stream`, as the contraction takes it;
/// - `Steps`, a packet of products for every lane;
/// - `Added`, what a step's packet and then the steps leave of `Steps`;
/// - `Sums`, as the lanes leave.
///
/// `Fold::<{ Monoid::Sum }, Dst, Products<..>>::products(Stay, LaneMode::Interleaved, |x| x.abs())`
pub struct Products<Fetches, Stream, Steps, Added, Sums>(
    PhantomData<fn() -> (Fetches, Stream, Steps, Added, Sums)>,
);

/// The [`Products`] of BF16 packets `Fetch` in registers that hold more rows of the other operand
/// than one: `Time` packets of `Packet`, 32 values at most, may repeat a fetched one. The products of
/// a packet sum to `Sum`, those of `Time` to `Groups`, and the lanes leave as `Rows` packets of `Lane`.
pub type Repeated<FetchTime, Fetch, Time, Packet, Sum, Groups, Rows, Lane, Kept = Lane> = Products<
    Packets<FetchTime, Fetch>,
    Packets<m![{ FetchTime }, { Fetch } / 16], m![{ Fetch } % 16]>,
    Packets<Time, Packet>,
    Packets<Groups, Sum>,
    Packets<Rows, Lane, Kept>,
>;

/// The streamed tensor meets the registers of its own slice.
pub struct Stay;

/// The path of a stream from the slices `From` to the contraction of the slices `To`.
pub trait Path<From, To> {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order, Steps: Order>(
        &self,
        fetched: FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, From, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, To, S::Time, S::Packet>
    where
        From: M,
        To: M;
}

impl<Slice: M> Path<Slice, Slice> for Stay {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order, Steps: Order>(
        &self,
        fetched: FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, S::Time, S::Packet> {
        fetched.collect::<S::Time, S::Packet>()
    }
}

/// What a contraction does to its sums before it stores them in the slices `To`.
pub trait Finish<Chip, Cluster, Slice, To, Sums, Out> {
    type Time: M;
    type Kept: M;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Self::Time, Self::Kept>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Sums: Order,
        Out: Float;
}

/// The sums of a contraction.
pub(crate) type Summed<'l, Chip, Cluster, Slice, Sums> = ContractTensor<
    'l,
    { Tu::Main },
    f32,
    Chip,
    Cluster,
    Slice,
    <Sums as Order>::Time,
    <Sums as Order>::Packet,
>;

/// The stage function of a contraction's sums, eight lanes wide.
pub struct Mapped<F>(F);

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out, F, Stage, Stashed>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Mapped<F>
where
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> Eight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        Sums::Time,
        Sums::Packet,
        f32,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Time = <Sums::Kept as Keep>::Time<Sums::Time>;
    type Kept = <Sums::Kept as Keep>::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Self::Time, Self::Kept>
    where
        Out: Float,
    {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        Sums::Kept::trim::<_, Out, _, _, _, _, _>((self.0)(stream).0.vector_final())
    }
}

/// How a contraction reads, sums its lanes and finishes.
pub struct Contracted<Route, End> {
    route: Route,
    lanes: LaneMode,
    end: End,
}

impl<Out: Float, Chip: M, Cluster: M, To: M, Elem: M, Fetches, Stream, Steps, Added, Sums: Order>
    Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
    >
{
    /// The products read by `route`, and `end`, [`Plain`] or [`Between`] slices.
    pub const fn products<Route, End>(
        route: Route,
        lanes: LaneMode,
        end: End,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, End>,
    > {
        Fold(Main, Contracted { route, lanes, end }, PhantomData)
    }

    /// As [`products`](Self::products), with `f` of the sums of each slice.
    pub const fn mapped<Route, F, Stage, Stashed>(
        route: Route,
        lanes: LaneMode,
        f: F,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, Mapped<F>>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Sums::Time, Sums::Packet>,
        ) -> Eight<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            Sums::Time,
            Sums::Packet,
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self::products(route, lanes, Mapped(f))
    }
}

/// The streamed tensor, the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    D,
    Held,
    Out,
    Chip,
    Cluster,
    From,
    Slice,
    To,
    Source,
    Lane,
    Register,
    Elem,
    Fetches,
    Stream,
    Steps,
    AddedTime,
    AddedPacket,
    Sums,
    Route,
    End,
    S,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, From, Source>,
        &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
        S,
    )>
    for Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Packets<AddedTime, AddedPacket>, Sums>,
        Main,
        Contracted<Route, End>,
    >
where
    D: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
    Held: Scalar + ContractionWeight<D> + Cast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    From: M,
    Slice: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    Fetches: Order,
    Stream: Order,
    Steps: Order,
    AddedTime: M,
    AddedPacket: M,
    Sums: Order,
    Route: Path<From, Slice>,
    End: Finish<Chip, Cluster, Slice, To, Sums, Out>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, To, Elem>,
{
    type Output = S::Output;

    fn forward(
        &self,
        device: &mut Device,
        (input, held, sink): (
            DmTensorView<'a, D, Chip, Cluster, From, Source>,
            &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
            S,
        ),
    ) -> Self::Output {
        let Contracted { route, lanes, end } = &self.1;
        let fetched = device
            .main
            .begin(input)
            .fetch::<Fetches::Time, Fetches::Packet>();
        let sums = route
            .collect::<_, _, _, Fetches, Stream, Steps>(fetched)
            .contract_outer::<Steps::Time, Steps::Packet, _, _, _>(held)
            .contract_packet::<AddedPacket>()
            .contract_time::<AddedTime>()
            .contract_lane::<Sums::Time, Sums::Packet>(*lanes);
        sink.store(end.finish(sums))
    }
}
