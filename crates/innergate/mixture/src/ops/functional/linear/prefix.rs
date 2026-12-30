//! The inclusive running sum of an axis (`PrefixSum`), from rows of eight and the sums of their totals.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{
    Columns, Contramap, Interleave, Map, Ordered, Packets, Woven, ZipWith,
};

type Dm<X, C, S, E> = DmTensor<i32, X, C, S, E>;
type View<'a, X, C, S, E> = DmTensorView<'a, i32, X, C, S, E>;
type Place<'a, X, C, S, E> = DmTensorViewMut<'a, i32, X, C, S, E>;

axes![
    Scan4 = 4,
    Scan8Out = 8,
    Scan8 = 8,
    Scan16 = 16,
    Scan32 = 32,
    Scan64 = 64,
    Scan128 = 128
];

/// Inclusive prefix sum along named axis `A` into destination layout `Dst`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PrefixSum<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> PrefixSum<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a Dm<X, C, S, Symbol<A>>>
    for PrefixSum<A, Dm<X, C, S, Symbol<A>>, Direct<Main>>
{
    type Output = Dm<X, C, S, Symbol<A>>;

    fn forward(&self, device: &mut Device, input: &'a Dm<X, C, S, Symbol<A>>) -> Self::Output {
        const {
            assert!(
                A::SIZE >= 8 && A::SIZE.is_multiple_of(8),
                "PrefixSum requires an axis size divisible by 8"
            );
        }
        let input = input.view();
        // SAFETY: each grid has the elements of `A` in their order, in rows of eight, and so has its
        // result.
        unsafe {
            if const { A::SIZE == 8 } {
                of_rows::<Scan8, X, C, S, m![1]>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 32 } {
                of_four::<X, C, S>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 64 } {
                of_grid::<Scan8Out, X, C, S>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 128 } {
                of_grid::<Scan16, X, C, S>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 256 } {
                of_grids::<Scan32, Scan4, X, C, S>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 512 } {
                of_grids::<Scan64, Scan8Out, X, C, S>(device, input.reshape()).reshape()
            } else if const { A::SIZE == 1024 } {
                of_grids::<Scan128, Scan16, X, C, S>(device, input.reshape()).reshape()
            } else {
                one_by_one::<A, X, C, S>(device, input)
            }
        }
    }
}

/// `Outer` rows of eight, each summed alone and then raised by the total of those before it.
fn of_grid<Outer: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    input: View<'_, X, C, S, m![Outer, Scan8]>,
) -> Dm<X, C, S, m![Outer, Scan8]> {
    let sums = of_rows::<Scan8, _, _, _, m![Outer]>(device, input);
    let totals = last(device, &sums);
    let totals = packed(device, &totals);
    // SAFETY: a unit axis in front changes no element's place.
    let ends = of_rows::<Outer, X, C, S, m![1]>(device, unsafe { totals.view().reshape() });
    // SAFETY: as above.
    raised(device, &sums, unsafe { ends.reshape() }, &totals)
}

/// `Outer = 8 x Group` rows of eight, their totals `Group` rows of eight.
fn of_grids<Outer: AxisName, Group: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    input: View<'_, X, C, S, m![Outer, Scan8]>,
) -> Dm<X, C, S, m![Outer, Scan8]> {
    const { assert!(Outer::SIZE == Group::SIZE * Scan8::SIZE) };
    let sums = of_rows::<Scan8, _, _, _, m![Outer]>(device, input);
    let totals = last(device, &sums);
    let totals = packed(device, &totals);
    // SAFETY: the grids have the elements of `Outer` in their order, in rows of eight.
    let ends = unsafe {
        if const { Group::SIZE == Scan4::SIZE } {
            of_four::<X, C, S>(device, totals.view().reshape()).reshape()
        } else {
            of_grid::<Group, X, C, S>(device, totals.view().reshape()).reshape()
        }
    };
    raised(device, &sums, ends, &totals)
}

/// [`of_grid`] of four rows, whose totals fill no packet.
fn of_four<X: M, C: M, S: M>(
    device: &mut Device,
    input: View<'_, X, C, S, m![Scan4, Scan8]>,
) -> Dm<X, C, S, m![Scan4, Scan8]> {
    let sums = of_rows::<Scan8, _, _, _, m![Scan4]>(device, input);
    let cells = last(device, &sums);
    let totals = packed(device, &cells);
    // SAFETY: a unit axis in front changes no element's place.
    let ends = of_rows::<Scan4, X, C, S, m![1]>(device, unsafe { totals.view().reshape() });
    type Apart = Packets<m![1], m![Scan4 # 8], Columns<m![Scan4], m![1 # 8]>, m![1], m![Scan4]>;
    // SAFETY: as above.
    let ends: Dm<X, C, S, m![Scan4]> = unsafe { ends.reshape() };
    let ends = Contramap::<Dm<X, C, S, m![Scan4, 1 # 8]>, Ordered<Apart>>::new()
        .forward(device, ends.view());
    let before =
        ZipWith::<Dm<X, C, S, m![Scan4, 1 # 8]>, Interleave<m![Scan4]>>::words(Main, |pair, ()| {
            pair.zip_sub()
        })
        .forward(device, (ends.view(), cells.view(), ()));
    let before = spread(device, &before);
    added(device, sums.view(), before.view())
}

/// Rows of eight whose totals are summed one after another.
fn one_by_one<A: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    input: View<'_, X, C, S, Symbol<A>>,
) -> Dm<X, C, S, Symbol<A>> {
    type Cells<A> = m![A / 8, 1 # 8];
    type Cell<A> = m![A / 8 = 1 # (A / 8), 1 # 8];
    type Hole<A> = m![A / 8 = 1 #{!} (A / 8), 1 # 8];
    type One = Packets<m![1], m![1 # 8]>;
    // SAFETY: the rows of eight have the elements of `A` in their order.
    let sums = of_rows::<Scan8, X, C, S, m![A / 8]>(device, unsafe { input.reshape() });
    let totals: Dm<X, C, S, Cells<A>> = cells::<_, _, _, m![A / 8], _>(
        device,
        sums.view()
            .tile::<m![Scan8], 1, m![A / 8, Scan8 = 1 # Scan8]>(7),
    );
    let mut before: Dm<X, C, S, Cells<A>> = DmTensor::new();
    let first = totals.view().tile::<m![A / 8], 1, Cell<A>>(0);
    Map::<Dm<X, C, S, Hole<A>>, One>::on(Main, |x| x.and(0)).forward(
        device,
        (
            first.clone(),
            before.view_mut().tile::<m![A / 8], 1, Hole<A>>(0),
        ),
    );
    let mut running = cells::<_, _, _, m![1], _>(device, first);
    // The last total is stored alone: a branch in the loop would copy `running` by DMA.
    #[unroll]
    for row in 1..const { A::SIZE / 8 - 1 } {
        Contramap::<Dm<X, C, S, Hole<A>>, Ordered<One>>::new().forward(
            device,
            (
                running.view(),
                before.view_mut().tile::<m![A / 8], 1, Hole<A>>(row),
            ),
        );
        let total =
            cells::<_, _, _, m![1], _>(device, totals.view().tile::<m![A / 8], 1, Cell<A>>(row));
        running = step(device, &running, &total);
    }
    Contramap::<Dm<X, C, S, Hole<A>>, Ordered<One>>::new().forward(
        device,
        (
            running.view(),
            before
                .view_mut()
                .tile::<m![A / 8], 1, Hole<A>>(const { A::SIZE / 8 - 1 }),
        ),
    );
    let before = eightfold::<_, _, _, m![A / 8]>(device, &before);
    let sums = added(device, sums.view(), before.view());
    // SAFETY: as above.
    unsafe { sums.reshape() }
}

/// The running sums of every `Lead` row of `A`, two values at a time.
fn of_rows<A: AxisName, X: M, C: M, S: M, Lead: M>(
    device: &mut Device,
    input: View<'_, X, C, S, m![{ Lead }, A]>,
) -> Dm<X, C, S, m![{ Lead }, A]> {
    const { assert!(A::SIZE >= 2 && A::SIZE.is_multiple_of(2)) };
    let mut out: Dm<X, C, S, m![{ Lead }, A / 2, A % 2]> = DmTensor::new();
    let cell = |device: &mut Device, at: usize| {
        cells::<_, _, _, Lead, _>(
            device,
            input.clone().tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(at),
        )
    };
    let even = cell(device, 0);
    let second = cell(device, 1);
    let mut odd = step(device, &even, &second);
    store_pair::<A, _, _, _, _>(
        device,
        (&even, &odd),
        out.view_mut()
            .tile::<m![A / 2], 1, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>(0),
    );
    for pair in 1..const { A::SIZE / 2 } {
        let first = cell(device, 2 * pair);
        let even = step(device, &odd, &first);
        let second = cell(device, 2 * pair + 1);
        odd = step(device, &even, &second);
        store_pair::<A, _, _, _, _>(
            device,
            (&even, &odd),
            out.view_mut()
                .tile::<m![A / 2], 1, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>(pair),
        );
    }
    // SAFETY: the halves of an index name the same element.
    unsafe { out.reshape() }
}

/// The last sum of every row, one a packet.
fn last<Outer: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    sums: &Dm<X, C, S, m![Outer, Scan8]>,
) -> Dm<X, C, S, m![Outer, 1 # 8]> {
    cells::<_, _, _, m![Outer], _>(
        device,
        sums.view()
            .tile::<m![Scan8], 1, m![Outer, Scan8 = 1 # Scan8]>(7),
    )
}

/// `sums` raised by the total of the rows before each: `ends`, which holds a row's own too.
fn raised<Outer: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    sums: &Dm<X, C, S, m![Outer, Scan8]>,
    ends: Dm<X, C, S, m![Outer]>,
    totals: &Dm<X, C, S, m![Outer]>,
) -> Dm<X, C, S, m![Outer, Scan8]> {
    type Apart<R> = Packets<m![{ R } / 8], m![{ R } % 8], Columns<R, m![1 # 8]>>;
    let before =
        ZipWith::<Dm<X, C, S, m![Outer]>, Interleave<m![Outer / 8]>>::words(Main, |pair, ()| {
            pair.zip_sub()
        })
        .forward(device, (ends.view(), totals.view(), ()));
    let before = Contramap::<Dm<X, C, S, m![Outer, 1 # 8]>, Ordered<Apart<m![Outer]>>>::new()
        .forward(device, before.view());
    let before = spread(device, &before);
    added(device, sums.view(), before.view())
}

fn added<X: M, C: M, S: M, E: M + 'static>(
    device: &mut Device,
    left: View<'_, X, C, S, E>,
    right: View<'_, X, C, S, E>,
) -> Dm<X, C, S, E> {
    type F<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let (left, right) = unsafe {
        (
            left.reshape::<X, C, S, F<E>>(),
            right.reshape::<X, C, S, F<E>>(),
        )
    };
    let out =
        ZipWith::<Dm<X, C, S, F<E>>, Interleave<m![{ F<E> } / 8]>>::words(Main, |pair, ()| {
            pair.zip_add()
        })
        .forward(device, (left, right, ()));
    // SAFETY: inverse of flattening above.
    unsafe { out.reshape() }
}

/// The first value of every `Lead` row, one a packet.
fn cells<X: M, C: M, S: M, Lead: M, E: M>(
    device: &mut Device,
    source: View<'_, X, C, S, E>,
) -> Dm<X, C, S, m![{ Lead }, 1 # 8]> {
    Contramap::<_, Ordered<Packets<Lead, m![1 # 8]>>>::new().forward(device, source)
}

fn step<X: M, C: M, S: M, Lead: M>(
    device: &mut Device,
    sum: &Dm<X, C, S, m![{ Lead }, 1 # 8]>,
    next: &Dm<X, C, S, m![{ Lead }, 1 # 8]>,
) -> Dm<X, C, S, m![{ Lead }, 1 # 8]> {
    ZipWith::<Dm<X, C, S, m![{ Lead }, 1 # 8]>, Interleave<Lead>>::words(Main, |pair, ()| {
        pair.zip_add()
    })
    .forward(device, (sum.view(), next.view(), ()))
}

/// Two sums of every row beside each other: data memory takes eight bytes at least.
fn store_pair<A: AxisName, X: M, C: M, S: M, Lead: M>(
    device: &mut Device,
    (even, odd): (
        &Dm<X, C, S, m![{ Lead }, 1 # 8]>,
        &Dm<X, C, S, m![{ Lead }, 1 # 8]>,
    ),
    place: Place<'_, X, C, S, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>,
) {
    type Two<A, Lead> = Packets<Lead, m![A % 2 # 8], m![A % 2], Lead, m![A % 2]>;
    let pair = Contramap::<Dm<X, C, S, m![{ Lead }, A % 2]>, Woven<Lead>>::new()
        .forward(device, (even.view(), odd.view()));
    Contramap::<Dm<X, C, S, m![{ Lead }, A % 2]>, Ordered<Two<A, Lead>>>::new()
        .forward(device, (pair.view(), place));
}

/// The cells of `Outer`, two a packet.
fn packed<Outer: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    cells: &Dm<X, C, S, m![Outer, 1 # 8]>,
) -> Dm<X, C, S, m![Outer]> {
    type Twos<R> = Packets<R, m![1 # 8], Columns<m![{ R } / 2], m![{ R } % 2]>>;
    Contramap::<_, Ordered<Twos<m![Outer]>>>::new().forward(device, cells.view())
}

/// Each cell in all eight places of its row.
fn spread<Outer: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    cells: &Dm<X, C, S, m![Outer, 1 # 8]>,
) -> Dm<X, C, S, m![Outer, Scan8]> {
    eightfold::<_, _, _, m![Outer]>(device, cells)
}

fn eightfold<X: M, C: M, S: M, Rows: M>(
    device: &mut Device,
    cells: &Dm<X, C, S, m![{ Rows }, 1 # 8]>,
) -> Dm<X, C, S, m![{ Rows }, Scan8]> {
    type Copied<R> = Packets<
        m![{ R }, Scan8 / 2, Scan8 % 2],
        m![1 # 8],
        Columns<m![{ R }, Scan8 / 2], m![Scan8 % 2]>,
    >;
    Contramap::<_, Ordered<Copied<Rows>>>::new().forward(device, cells.view())
}
