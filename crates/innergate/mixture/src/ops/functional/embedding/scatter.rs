//! Rows stored into HBM: whole from their projection feature slices, or by index into slots.

use crate::Module;
use crate::ops::primitives::flat_map::{check_dm, check_indexed};
use crate::ops::primitives::method::{Target, Tdma};
use crate::tensor::map::SizeOf;
use furiosa_opt_std::prelude::*;

/// Write key and value rows to distinct physical byte offsets, bounded by the supplied count.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Scatter;

impl<'a, 'b, D, X, N, Payload, C, S, E, IdxX, Outer, L>
    Module<(
        HbmTensor<D, X, Pair<N, Payload>>,
        &'a DmTensor<D, X, C, S, E>,
        &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
        usize,
    )> for Scatter
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    IdxX: M,
    Outer: M + 'static,
    L: M,
{
    type Output = HbmTensor<D, X, Pair<N, Payload>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, updates, offsets, index): (
            HbmTensor<D, X, Pair<N, Payload>>,
            &'a DmTensor<D, X, C, S, E>,
            &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE > 0,
                "Scatter offset bank outer axis must be non-empty"
            );
            check_indexed::<D, X, N, Payload, IdxX, L, true>();
        }
        check_dm::<C, S>();
        let row = index % Outer::SIZE;
        let offsets_row = offsets
            .view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { L }]>(row);
        dst.view_mut()
            .scatter::<N, Payload>()
            .by_byte_offsets(offsets_row)
            .from_dm_view(&mut device.tdma, updates.view());
        dst
    }
}





impl<'a, 'b, D, X, N, Payload, C, S, E, IdxX, Outer, L>
    Module<(
        HbmTensor<D, X, Pair<N, Payload>>,
        &'a DmTensor<D, X, C, S, E>,
        &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
        usize,
    )> for Target<Scatter, HbmTensor<D, X, Pair<N, Payload>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    IdxX: M,
    Outer: M + 'static,
    L: M,
{
    type Output = HbmTensor<D, X, Pair<N, Payload>>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            HbmTensor<D, X, Pair<N, Payload>>,
            &'a DmTensor<D, X, C, S, E>,
            &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
            usize,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}


