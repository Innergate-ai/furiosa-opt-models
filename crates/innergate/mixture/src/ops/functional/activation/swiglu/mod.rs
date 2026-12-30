//! The SwiGLU of two tensors on chip: `silu(gate) * up`, the SiLU of the gate rounded to BF16
//! before the up half multiplies it.

use crate::Module;
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::{Flat, Float};
use crate::ops::primitives::method::{Direct, Sub, Target, TensorUnit};
use crate::ops::primitives::{Contramap, Interleave, Map, Ordered, Packets, ZipWith};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

#[derive(Clone, Debug)]
struct SwiGluVrf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SwiGluVrf<E> {
    const NAME: Ident = Ident::new("SwiGluVrf");
    const SIZE: usize = {
        let mut step = E::SIZE;
        while step > 1536 || !E::SIZE.is_multiple_of(step) || !step.is_multiple_of(8) {
            if step <= 8 {
                break;
            }
            step -= 8;
        }
        step
    };
}

/// Elements a pass that zips two sources takes of one before the other: a pass that changes source
/// at every packet runs at a third of its rate.
#[derive(Clone, Debug)]
struct Run<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for Run<E> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = if E::SIZE.is_multiple_of(64) { 64 } else { 8 };
}

impl<'a, 'b, D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for SwiGlu
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        Target::<SwiGlu, Self::Output>::default().forward(device, (gate, up))
    }
}

impl<'a, 'b, const T: Tu, D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static, Unit>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Target<SwiGlu, DmTensor<D, Chips, Cluster, Slice, Elem>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        swiglu_vrf::<T, Unit, D, _, _, _, _>(device, gate, up)
    }
}

fn swiglu_vrf<const T: Tu, Unit, D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static>(
    device: &mut Device,
    gate: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    up: &DmTensor<D, Chips, Cluster, Slice, Elem>,
) -> DmTensor<D, Chips, Cluster, Slice, Elem>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "SwiGlu requires a positive multiple of 8 elements per slice"
        );
    }
    type Step<E> = Symbol<SwiGluVrf<E>>;
    type Chunks<E> = m![{ Symbol<Flat<E>> } / ({ Step<E> })];
    type Chunk<E> = m![{ Symbol<Flat<E>> } % ({ Step<E> })];

    if const {
        SwiGluVrf::<Elem>::SIZE <= 1536
            && Elem::SIZE.is_multiple_of(SwiGluVrf::<Elem>::SIZE)
            && SwiGluVrf::<Elem>::SIZE.is_multiple_of(8)
            && Elem::SIZE / SwiGluVrf::<Elem>::SIZE <= if matches!(T, Tu::Sub) { 8 } else { 4 }
    } {
        // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
        let gate = unsafe {
            gate.view()
                .reshape::<Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]>()
        };
        let up = unsafe {
            up.view()
                .reshape::<Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]>()
        };
        let mut out: DmTensor<D, Chips, Cluster, Slice, m![{ Chunks<Elem> }, { Chunk<Elem> }]> =
            DmTensor::new();
        #[unroll]
        for c in 0..const { Elem::SIZE / SwiGluVrf::<Elem>::SIZE } {
            let up_c = up
                .clone()
                .tile::<Chunks<Elem>, 1, m![{ Chunks<Elem> } = 1 # ({ Chunks<Elem> }), { Chunk<Elem> }]>(c)
                .unpad::<m![{ Chunk<Elem> }]>();
            let gate_c = gate
                .clone()
                .tile::<Chunks<Elem>, 1, m![{ Chunks<Elem> } = 1 # ({ Chunks<Elem> }), { Chunk<Elem> }]>(c)
                .unpad::<m![{ Chunk<Elem> }]>();
            type Eights<E> = Packets<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>;
            let up = Contramap::<
                VrfTensor<f32, Chips, Cluster, Slice, m![{ Chunk<Elem> }]>,
                Ordered<Eights<Elem>, Sub>,
            >::new()
            .forward(&mut *device, up_c);
            type Place<E> = m![{ Chunks<E> } = 1 #{!} ({ Chunks<E> }), { Chunk<E> }];
            Map::<DmTensor<D, Chips, Cluster, Slice, Place<Elem>>, Eights<Elem>>::on(
                Unit::default(),
                |x| x.narrow().silu().mul1(&up).widen(),
            )
            .forward(
                &mut *device,
                (
                    gate_c,
                    out.view_mut().tile::<Chunks<Elem>, 1, Place<Elem>>(c),
                ),
            );
        }
        // SAFETY: inverse of the local flattening above.
        return unsafe { out.reshape() };
    }
    swiglu_stream::<T, Unit, D, _, _, _, _>(device, gate, up)
}

fn swiglu_stream<const T: Tu, Unit, D: Float, Chips: M, Cluster: M, Slice: M, Elem: M + 'static>(
    device: &mut Device,
    gate: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    up: &DmTensor<D, Chips, Cluster, Slice, Elem>,
) -> DmTensor<D, Chips, Cluster, Slice, Elem>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const {
        assert!(
            Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8),
            "SwiGlu requires a positive multiple of 8 elements per slice"
        );
    }
    type Elements<E> = m![{ Symbol<Flat<E>> }];
    type Runs<E> = m![{ Elements<E> } / ({ Symbol<Run<E>> })];
    // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
    let gate = unsafe {
        gate.view()
            .reshape::<Chips, Cluster, Slice, Elements<Elem>>()
    };
    let up = unsafe { up.view().reshape::<Chips, Cluster, Slice, Elements<Elem>>() };
    type Values<D, Chips, Cluster, Slice, E> = DmTensor<D, Chips, Cluster, Slice, Elements<E>>;
    let activated = Map::<
        Values<D, Chips, Cluster, Slice, Elem>,
        Packets<m![{ Elements<Elem> } / 8], m![{ Elements<Elem> } % 8]>,
    >::on(Unit::default(), |x| x.narrow().silu().widen())
    .forward(&mut *device, gate);
    let product = ZipWith::<
        Values<D, Chips, Cluster, Slice, Elem>,
        Interleave<Runs<Elem>, m![{ Elements<Elem> } % ({ Symbol<Run<Elem>> }) / 8]>,
    >::on(Unit::default(), |pair, ()| pair.zip_mul())
    .forward(device, (activated.view(), up, ()));
    // SAFETY: inverse of the local flattening above.
    unsafe { product.reshape() }
}
