use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;


use super::contramap::Prefix;
use crate::Module;
use crate::ops::primitives::method::Tdma;

mod window;


/// The rows of a table that indices name at run time. An index is the byte offset of its row.
///
/// - Into data memory it gathers: `Dst` holds the named rows one after another.
/// - Into HBM it scatters: the rows of the updates go where the offsets name, and the rest of the
///   table stays.
///
/// An expert's rows gathered before its projection and scattered after it are the two halves of a
/// dispatch.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct FlatMap<Dst, Method = Tdma>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method> FlatMap<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, D, Chip, Rows, Width, Index, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chip, m![{ Rows }, Width]>,
        &'a HbmTensor<i32, Chip, Index>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>>
where
    D: MaterializableScalar,
    Chip: M,
    Rows: M,
    Width: AxisName,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets): (
            &'a HbmTensor<D, Chip, m![{ Rows }, Width]>,
            &'a HbmTensor<i32, Chip, Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Rows, m![Width]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Gathers the first rows of the offsets, a number known at run time. The rows past it are not
/// written, but their offsets must still lie in the table.
impl<'a, D, Chip, Rows, Width, Index, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chip, m![{ Rows }, Width]>,
        &'a HbmTensor<i32, Chip, Index>,
        Prefix<Index>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>>
where
    D: MaterializableScalar,
    Chip: M,
    Rows: M,
    Width: AxisName,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets, count): (
            &'a HbmTensor<D, Chip, m![{ Rows }, Width]>,
            &'a HbmTensor<i32, Chip, Index>,
            Prefix<Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Rows, m![Width]>()
            .by_byte_offsets(offsets)
            .sparse_prefix(count.0 as i32)
            .to_dm(&mut device.tdma)
    }
}

/// Scatters `updates`, a row for every offset, into the table it returns. Two offsets that name one
/// row leave either row's values.
impl<'a, D, Chip, Rows, Width, Index, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chip, m![{ Rows }, Width]>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<HbmTensor<D, Chip, m![{ Rows }, Width]>>
where
    D: MaterializableScalar,
    Chip: M,
    Rows: M,
    Width: AxisName,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chip, m![{ Rows }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (mut table, offsets, updates): (
            HbmTensor<D, Chip, m![{ Rows }, Width]>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        table
            .view_mut()
            .scatter::<Rows, m![Width]>()
            .by_byte_offsets::<Index>(offsets.view())
            .from_dm_view(&mut device.tdma, updates);
        table
    }
}

pub(in crate::ops) fn check_dm<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= 256,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}

pub(in crate::ops) const fn check_indexed<
    D,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    const SCATTER: bool,
>() {
    assert!(N::SIZE > 0 && Payload::SIZE > 0 && L::SIZE > 0);
    assert!(
        IdxX::SIZE == X::SIZE,
        "indexed transfer index chip count must match table chips"
    );
    assert!(
        !SCATTER || L::SIZE <= N::SIZE,
        "Scatter live width exceeds destination slot capacity"
    );
    let stride = Payload::SIZE * core::mem::size_of::<D>();
    assert!(
        stride > 0 && stride.is_multiple_of(4),
        "indexed payload stride must be 4-byte aligned"
    );
    assert!(
        matches!(N::SIZE.checked_mul(stride), Some(bytes) if bytes <= i32::MAX as usize),
        "indexed table byte extent exceeds signed 32-bit offset range"
    );
}
