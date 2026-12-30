//! The shared expert over four chunks, pipelined (innergate, 2026-12-26): the same arithmetic as
//! [`super::qwen4_prefill::moe_shared_rows_sw_x4`], the statements in another order so that one
//! block's transfers run while the next block's passes run. The chip trace of the old one: 162 us,
//! transfers 76, passes 58, never both at once.
//!
//! Every value is computed by the same operations in the same order as the old kernel; only the
//! statement order changes, and the `down` weight loads under `K0`'s contraction (as
//! [`super::qwen4_front_lap::gdn_front_rows_lap_x4`] loads `wz`) instead of between the passes and
//! the down panels. Stages of block i: `L(i)` lands the rows ([`land_hidden`]), `K(i)` contracts
//! the gate/up slab into `p(i)`, `A(i)` splits the panel, Silus, multiplies into `h(i)`, `D(i)`
//! lands `h(i)`, contracts with `down` into `y(i)` and stores it.
//!
//! The order written out is `L0 L1 K0 K1 A0 L2 K2 D0 A1 L3 K3 D1 A2 D2 A3 D3`: `L(i+1)`'s transfer
//! issues before `K(i)`'s, and `K(i+1)`'s contraction runs beside `A(i)`'s and `D(i-1)`'s stores.
//! The compiler's count: 173,898 cycles against the old kernel's 189,714 (-8.3%); the task's order
//! `L0 K0 L1 K1 A0 ...` counted 184,800 and a `D(i)` right after `A(i)` order 173,901.

use super::qwen4_prefill::{
    contract_landed_into, contract_landed_kept, land_hidden, land_panel, narrow_pair_slab, panel_first,
    panel_second, store_panel_rows, FWeight, FrontKeptOutputs, KeyValue, Panel, Rows,
};
use super::qwen4_project::{Dense, Hidden, Narrow};
use furiosa_opt_models::ops::pointwise::activation::Silu;
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_models::Op;
use furiosa_opt_std::prelude::*;

/// [`super::qwen4_prefill::moe_shared_rows_sw_x4`] with the statements reordered over the four
/// blocks (`L0 L1 K0 K1 A0 L2 K2 D0 A1 L3 K3 D1 A2 D2 A3 D3`, see the module note). Same
/// arithmetic, same order per value.
#[device(chip = 1)]
pub fn moe_shared_rows_lap_x4(
    device: &mut Device,
    (shared_gate, shared_up, shared_down): (
        &Dense<Hidden, Narrow>,
        &Dense<Hidden, Narrow>,
        &Dense<Narrow, Hidden>,
    ),
    x: (
        &Rows<Hidden>,
        &Rows<Hidden>,
        &Rows<Hidden>,
        &Rows<Hidden>,
    ),
    shared: (
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
        &mut Rows<Hidden>,
    ),
) {
    let slab = narrow_pair_slab(device, (shared_gate, shared_up));
    let l0 = land_hidden::<KeyValue>(device, x.0);
    let l1 = land_hidden::<KeyValue>(device, x.1);
    let mut p0: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    let mut down_dm: FWeight<Narrow, Hidden> = DmTensor::new();
    contract_landed_kept(device, &slab, &l0, &mut p0, |device| {
        shared_down.view().to_dm_view(&mut device.tdma, down_dm.view_mut());
    });
    let mut p1: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l1, &mut p1);
    let a0 = panel_first(&p0);
    let b0 = panel_second(&p0);
    let a0 = Silu.forward(device, &a0);
    let h0 = Multiply.forward(device, (&a0, &b0));
    let l2 = land_hidden::<KeyValue>(device, x.2);
    let mut p2: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l2, &mut p2);
    let dl0 = land_panel::<Narrow, Hidden, _>(device, &h0);
    let mut y0: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down_dm, &dl0, &mut y0);
    store_panel_rows(device, &y0, shared.0.view_mut());
    let a1 = panel_first(&p1);
    let b1 = panel_second(&p1);
    let a1 = Silu.forward(device, &a1);
    let h1 = Multiply.forward(device, (&a1, &b1));
    let l3 = land_hidden::<KeyValue>(device, x.3);
    let mut p3: Panel<KeyValue, FrontKeptOutputs<Hidden, KeyValue>> = HbmTensor::new();
    contract_landed_into(device, &slab, &l3, &mut p3);
    let dl1 = land_panel::<Narrow, Hidden, _>(device, &h1);
    let mut y1: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down_dm, &dl1, &mut y1);
    store_panel_rows(device, &y1, shared.1.view_mut());
    let a2 = panel_first(&p2);
    let b2 = panel_second(&p2);
    let a2 = Silu.forward(device, &a2);
    let h2 = Multiply.forward(device, (&a2, &b2));
    let dl2 = land_panel::<Narrow, Hidden, _>(device, &h2);
    let mut y2: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down_dm, &dl2, &mut y2);
    store_panel_rows(device, &y2, shared.2.view_mut());
    let a3 = panel_first(&p3);
    let b3 = panel_second(&p3);
    let a3 = Silu.forward(device, &a3);
    let h3 = Multiply.forward(device, (&a3, &b3));
    let dl3 = land_panel::<Narrow, Hidden, _>(device, &h3);
    let mut y3: Panel<Hidden, FrontKeptOutputs<Narrow, Hidden>> = HbmTensor::new();
    contract_landed_into(device, &down_dm, &dl3, &mut y3);
    store_panel_rows(device, &y3, shared.3.view_mut());
}