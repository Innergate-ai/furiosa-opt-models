//! Every layer of the decoder over a launch's live rows.
//!
//! - [`experts`] is the mixture behind every mixer.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::functional::activation::elementwise::Float;
use crate::ops::primitives::method::{Direct, Main, Sub, Switch, Tdma};
use crate::ops::primitives::{Contramap, ZipWith};
use crate::tensor::map::ConstMapping;

pub mod count;
mod experts;

/// The passes, waves and lots a launch's rows split into.
mod mapping {
    use furiosa_opt_std::prelude::*;

    use super::super::*;

    axes![
        Cl = 2,
        Row2 = 2,
        G1 = 1,
        G2 = 2,
        G8 = 8,
        G16 = 16,
        Out1 = 1,
        Out2 = 2,
        Out8 = 8,
        Out16 = 16,
        P1 = 1,
        P2 = 2,
        P4 = 4,
        P8 = 8,
        OneLot = 1,
        Lots64 = 64,
        Waves16 = 16,
        Waves32 = 32,
        Row8 = 8,
        W2 = 2,
        W4 = 4,
        W8 = 8,
    ];

    /// `P` passes of rows.
    pub(super) type PassHbm<P, E, D = bf16> = HbmTensor<D, C2, Pair<Symbol<P>, E>>;
}

// # Transfers by engine
type Move<Dst> = Contramap<Dst, Tdma>;
/// Whole flits through the Main unit.
type Load<Dst> = Contramap<Dst, Direct<Main>>;
/// Into the registers of the slices that hold the source.
type Hold<Dst> = Contramap<Dst, Direct<Sub>>;
/// Copies through the switch to other slices.
type Route<Dst> = Contramap<Dst, Switch<Sub>>;

/// Values times held factors, as BF16.
fn times<D: Float, C: M, S: M, E: ConstMapping, By: M>(
    device: &mut Device,
    values: &DmTensor<D, C2, C, S, E>,
    by: &VrfTensor<f32, C2, C, S, By>,
) -> DmTensor<bf16, C2, C, S, E> {
    ZipWith::<DmTensor<bf16, C2, C, S, E>>::on(Main, |x, by: &VrfTensor<f32, C2, C, S, By>| {
        x.mul(by)
    })
    .forward(device, (values.view(), by))
}

/// The same tensor under other names of its clusters, slices and elements.
fn relabel<D, C0, S0, E0, C1, S1, E1>(
    tensor: DmTensor<D, C2, C0, S0, E0>,
) -> DmTensor<D, C2, C1, S1, E1>
where
    D: MaterializableScalar,
    C0: M,
    S0: M,
    E0: M,
    C1: M,
    S1: M,
    E1: M,
{
    const { assert!(C0::SIZE == C1::SIZE && S0::SIZE == S1::SIZE && E0::SIZE == E1::SIZE) };
    // SAFETY: each level keeps its size, so every value keeps its place.
    unsafe { tensor.reshape() }
}

/// [`relabel`] of a tensor in device memory.
fn relabel_hbm<D: MaterializableScalar, E0: M, E1: M>(
    tensor: HbmTensor<D, C2, E0>,
) -> HbmTensor<D, C2, E1> {
    const { assert!(E0::SIZE == E1::SIZE) };
    // SAFETY: the elements keep their number, so every value keeps its place.
    unsafe { tensor.reshape() }
}

/// [`relabel_hbm`] of a table that a step only reads.
fn relabel_table<D: MaterializableScalar, E0: M, E1: M>(
    table: &HbmTensor<D, C2, E0>,
) -> HbmTensor<D, C2, E1> {
    const { assert!(E0::SIZE == E1::SIZE) };
    // SAFETY: the elements keep their number, and nothing writes a launch's tables.
    unsafe { table.view().alias() }
}
