//! One launch per decode step's MoE half (innergate): the four launches of a decode step's
//! experts -- [`super::qwen4_front16_lap::moe_front_rows16_lap`],
//! [`super::qwen4_rows16::route_rows16`], [`super::qwen4_bank8h::bank_rows16_w`] (what
//! [`super::qwen4_bank8h::submit`] launches for 16 users) and
//! [`super::qwen4_back16::moe_combine_routed16`] -- with their bodies one after the other in a
//! single `#[device]` function. The chip stands idle 8 to 12 us before each launch, and one kernel
//! can never load what the next one needs; the join removes the three gaps and lets later parts'
//! loads issue while earlier parts run.
//!
//! The same passes in the same order, the results still going through HBM between them exactly as
//! today (`moe_half_users` in [`super::qwen4_prefill`] queues them the same way). The four bodies
//! are the old kernels' own, moved verbatim into `pub(super) fn NAME_body` in their modules, so
//! every value is computed by the same operations in the same order.
//!
//! Each intermediate is one typed `&mut` argument, written by one part and read by the next
//! through HBM, as in [`super::qwen4_gdn_layer16`]:
//! - `h` is read by part 1 and read and written by part 4 as the one argument, as in the decode
//!   step today.
//! - `x` is written by part 1 as [`super::qwen4_front16::Rows`] and read by part 3 as `RowsX`
//!   (the same 16 rows of 2048 under another axis name) through `view().alias()`.
//! - `logits` is written by part 1 and read by part 2 as the same 16 rows under the router's names.
//! - `picked` and `weights` are written by part 2 and read by part 3 as the same arguments.
//! - `routed` is written by part 3 as `RowsX` and read by part 4 as
//!   [`super::qwen4_front16::Rows`] (the same bytes under another axis name) through
//!   `view().alias()`.
//! - `shared`, `sgl` and `gates` are written by part 1 and read by part 4 as the same arguments.

use super::qwen4_bank::{RowsPicked, RowsWeights, RowsX, U16};
use super::qwen4_front16::{GateRows16, Rows as Rows16, StreamRows};
use super::qwen4_hc::{Gates, Rank};
use super::qwen4_prefill::G16;
use super::qwen4_project::{Dense, Experts, Hidden, Narrow, Wide};
use super::qwen4_rows16::{RowsRanks, RowsShifts};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;

type Chip = m![1];

/// How a step of 15 or 16 users runs its experts' half, `QWEN4_MOE_LAYER16`: 1 (the default) in one launch,
/// 2 in two, 0 in the four they replace. Read once.
pub(crate) fn joined(users: usize) -> u8 {
    static KIND: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let kind = *KIND.get_or_init(|| {
        let same_kernels = super::qwen4_front16::front16()
            && super::qwen4_front16::front16_split()
            && super::qwen4_front16_lap::front16_lap()
            && super::qwen4_bank8::bank8()
            && super::qwen4_bank8h::rows_w()
            && super::qwen4_back16::back16();
        match std::env::var("QWEN4_MOE_LAYER16").as_deref() {
            _ if !same_kernels => 0,
            Ok("0") => 0,
            Ok("2") => 2,
            _ => 1,
        }
    });
    // Fewer users have a bank kernel of fewer rows.
    if users > 14 { kind } else { 0 }
}

/// The front and the routing, then the results of both in HBM.
#[allow(clippy::too_many_arguments)]
fn pick_body(
    device: &mut Device,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    h: &StreamRows,
    (x, gates, logits, shared_rows, sgl): (
        &mut Rows16<Hidden>,
        &mut Rows16<Gates>,
        &mut Rows16<Experts>,
        &mut Rows16<Hidden>,
        &mut Rows16<G16>,
    ),
    (picked, weights): (&mut RowsPicked, &mut RowsWeights),
) {
    super::qwen4_front16_lap::moe_front_rows16_lap_body(
        device,
        offsets,
        mixer,
        router,
        gate16,
        shared,
        h,
        (x, gates, &mut *logits, shared_rows, sgl),
    );
    // SAFETY: the same 16 rows in the same order under another axis name.
    let logits: HbmTensorView<'_, bf16, Chip, m![U16, Experts]> = unsafe { logits.view().reshape() };
    let logits = logits.to_dm(&mut device.tdma);
    super::qwen4_rows16::route_rows16_body(device, ranks, shifts, logits, picked, weights);
}

/// The experts and the combine.
#[allow(clippy::too_many_arguments)]
fn bank_body(
    device: &mut Device,
    bank: &HbmBuffer,
    (picked, weights): (&RowsPicked, &RowsWeights),
    (x, gates, shared, sgl): (&Rows16<Hidden>, &Rows16<Gates>, &Rows16<Hidden>, &Rows16<G16>),
    routed: &mut RowsX,
    h: &mut StreamRows,
) {
    // SAFETY: both ways, the same 16 rows of 2048 in the same order under another axis name.
    let x: RowsX = unsafe { x.view().alias() };
    super::qwen4_bank8h::bank_rows16_w_body(device, bank, picked, weights, &x, routed);
    let routed: Rows16<Hidden> = unsafe { routed.view().alias() };
    super::qwen4_back16::moe_combine_routed16_body(device, &routed, shared, sgl, gates, h);
}

/// The experts' half of a decode step in one launch.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_layer16(
    device: &mut Device,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    bank: &HbmBuffer,
    h: &mut StreamRows,
    (x, gates, logits, shared_rows, sgl): (
        &mut Rows16<Hidden>,
        &mut Rows16<Gates>,
        &mut Rows16<Experts>,
        &mut Rows16<Hidden>,
        &mut Rows16<G16>,
    ),
    (picked, weights): (&mut RowsPicked, &mut RowsWeights),
    routed: &mut RowsX,
) {
    pick_body(
        device, offsets, mixer, router, gate16, shared, ranks, shifts, &*h,
        (&mut *x, &mut *gates, logits, &mut *shared_rows, &mut *sgl),
        (&mut *picked, &mut *weights),
    );
    bank_body(device, bank, (picked, weights), (x, gates, shared_rows, sgl), routed, h);
}

/// The first two launches of the experts' half in one: the front and the routing.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_pick16(
    device: &mut Device,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    h: &StreamRows,
    (x, gates, logits, shared_rows, sgl): (
        &mut Rows16<Hidden>,
        &mut Rows16<Gates>,
        &mut Rows16<Experts>,
        &mut Rows16<Hidden>,
        &mut Rows16<G16>,
    ),
    (picked, weights): (&mut RowsPicked, &mut RowsWeights),
) {
    pick_body(
        device, offsets, mixer, router, gate16, shared, ranks, shifts, h,
        (x, gates, logits, shared_rows, sgl),
        (picked, weights),
    );
}

/// The last two launches of the experts' half in one: the experts and the combine.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn moe_bank16(
    device: &mut Device,
    bank: &HbmBuffer,
    picks: (&RowsPicked, &RowsWeights),
    rows: (&Rows16<Hidden>, &Rows16<Gates>, &Rows16<Hidden>, &Rows16<G16>),
    routed: &mut RowsX,
    h: &mut StreamRows,
) {
    bank_body(device, bank, picks, rows, routed, h);
}
