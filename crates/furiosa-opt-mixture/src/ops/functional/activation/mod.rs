//! Activation functions, each one function of one element, the gated MLP's SwiGLU, and the
//! elementwise arithmetic they share.

use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Target};
use crate::ops::primitives::Map;
use elementwise::{Flat, Float, Rows, Window};
use furiosa_opt_std::prelude::*;

pub mod elementwise;
pub mod swiglu;

/// `silu(gate) * up` of rows packed as their gate features followed by their up features.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SwiGlu;

type FlatE<E> = m![{ Symbol<Flat<E>> }];

/// 1 / (1 + exp(-x)), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Sigmoid;

impl<D: Float, S: M + 'static, Chips: M> Module<&HbmTensor<D, Chips, S>> for Sigmoid {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Map::<Rows<f32, S, Chips>>::on(Main, |x| x.sigmoid()).forward(device, input.view())
        })
    }
}

impl<'a, D: Float, Out: Float, X: M, C: M, S: M, E: M + 'static> Module<&'a DmTensor<D, X, C, S, E>>
    for Target<Sigmoid, DmTensor<Out, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, E>) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let output = Map::<DmTensor<Out, X, C, S, FlatE<E>>>::on(Main, |x| x.sigmoid())
            .forward(device, flat);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

