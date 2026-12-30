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

// ---------------------------------------------------------------------------------------------
// [`moe_layer16_check`], the host check (innergate).
// ---------------------------------------------------------------------------------------------

use super::qwen4_arena::{pending, tensor, Pending};
use super::qwen4_front16::{first, Chunk as Chunk16, Lines as Lines16};
use super::qwen4_project::{EXPERT_STRIDE, PART_STRIDE, SCALES_AT};
use furiosa_opt_std::runtime::{launch, HostBuffer};
use std::io;
use std::time::Instant;

/// One unit in `[0, 1)`, as the other checks' generators do.
fn unit_of(r: u64) -> f32 {
    (r >> 40) as f32 / (1u64 << 24) as f32
}

fn rand_bf16(rand: &mut impl FnMut() -> u64, count: usize, scale: f32) -> Vec<bf16> {
    (0..count)
        .map(|_| bf16::from_f32(scale * (2.0 * unit_of(rand()) - 1.0)))
        .collect()
}

fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn differ_u16(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// `bytes` as one HBM buffer.
async fn upload_bytes(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let host = HostBuffer::from_vec(bytes);
    host.slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)
}

/// One path's (old or joined) buffers: the streams, the front's outputs, the routing's picks and
/// weights and the experts' routed rows, each over its own HBM allocation, plus every tensor view
/// the launches take. `logits` is the one 128-row buffer: [`super::qwen4_rows16::route_rows16`]
/// takes it whole, the fronts and the joined kernels its first 16 rows, as
/// [`super::qwen4_prefill::moe_half_users`] does.
struct MoeSet {
    h: HbmBuffer,
    x: HbmBuffer,
    gates: HbmBuffer,
    logits: HbmBuffer,
    shared: HbmBuffer,
    sgl: HbmBuffer,
    picked: HbmBuffer,
    weights: HbmBuffer,
    routed: HbmBuffer,
    // The tensor views, made once so no launch pays an alias's address table.
    h_t: StreamRows,
    x_rows: Rows16<Hidden>,
    x_x: RowsX,
    gates_t: Rows16<Gates>,
    logits128: super::qwen4_prefill::Rows<Experts>,
    logits16: Rows16<Experts>,
    shared_rows: Rows16<Hidden>,
    sgl_t: Rows16<G16>,
    picked_t: RowsPicked,
    weights_t: RowsWeights,
    routed_x: RowsX,
    routed16: Rows16<Hidden>,
}

/// One path's initial bytes: the streams and the fill every output starts with.
struct MoeInit {
    h: Vec<u8>,
    fill: u8,
}

/// One path's buffers over the contents drawn once: the streams `h_bytes`, every output filled
/// with `fill` (so a row a kernel does not write shows), as
/// [`super::qwen4_gdn_layer16::upload_layer`] builds them.
async fn upload_moe(device: &mut Device, h_bytes: &[u8], fill: u8) -> io::Result<MoeSet> {
    let h = upload_bytes(device, h_bytes.to_vec()).await?;
    let x = upload_bytes(device, vec![fill; Rows16::<Hidden>::size()]).await?;
    let gates = upload_bytes(device, vec![fill; Rows16::<Gates>::size()]).await?;
    let logits =
        upload_bytes(device, vec![fill; super::qwen4_prefill::Rows::<Experts>::size()]).await?;
    let shared = upload_bytes(device, vec![fill; Rows16::<Hidden>::size()]).await?;
    let sgl = upload_bytes(device, vec![fill; Rows16::<G16>::size()]).await?;
    let picked = upload_bytes(device, vec![fill; RowsPicked::size()]).await?;
    let weights = upload_bytes(device, vec![fill; RowsWeights::size()]).await?;
    let routed = upload_bytes(device, vec![fill; RowsX::size()]).await?;
    let logits128: super::qwen4_prefill::Rows<Experts> = tensor(&logits)?;
    let logits16: Rows16<Experts> = first(&logits128)?;
    let set = MoeSet {
        h_t: tensor(&h)?,
        x_rows: tensor(&x)?,
        x_x: tensor(&x)?,
        gates_t: tensor(&gates)?,
        logits128,
        logits16,
        shared_rows: tensor(&shared)?,
        sgl_t: tensor(&sgl)?,
        picked_t: tensor(&picked)?,
        weights_t: tensor(&weights)?,
        routed_x: tensor(&routed)?,
        routed16: tensor(&routed)?,
        h,
        x,
        gates,
        logits,
        shared,
        sgl,
        picked,
        weights,
        routed,
    };
    Ok(set)
}

/// Every buffer of a path put back to its initial bytes.
async fn restore_moe(device: &mut Device, set: &MoeSet, init: &MoeInit) -> io::Result<()> {
    async fn put_back(device: &mut Device, buf: &HbmBuffer, bytes: &[u8]) -> io::Result<()> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let mut tb = buf.alias(..).map_err(other)?;
        let tgt = tb.slice_mut(0, ..).map_err(other)?;
        device
            .pdma
            .to_hbm(vec![(bytes, tgt)])
            .await
            .map_err(other)?;
        Ok(())
    }
    put_back(device, &set.h, &init.h).await?;
    put_back(device, &set.x, &vec![init.fill; Rows16::<Hidden>::size()]).await?;
    put_back(device, &set.gates, &vec![init.fill; Rows16::<Gates>::size()]).await?;
    put_back(
        device,
        &set.logits,
        &vec![init.fill; super::qwen4_prefill::Rows::<Experts>::size()],
    )
    .await?;
    put_back(device, &set.shared, &vec![init.fill; Rows16::<Hidden>::size()]).await?;
    put_back(device, &set.sgl, &vec![init.fill; Rows16::<G16>::size()]).await?;
    put_back(device, &set.picked, &vec![init.fill; RowsPicked::size()]).await?;
    put_back(device, &set.weights, &vec![init.fill; RowsWeights::size()]).await?;
    put_back(device, &set.routed, &vec![init.fill; RowsX::size()]).await?;
    Ok(())
}

/// The old path's four launches of one step, submitted into `work` back to back, as
/// [`super::qwen4_prefill::moe_half_users`] queues them: the front, the routing, the experts and
/// the combine. The front and the new kernels read the 16-row `offsets` and `h` directly; the
/// routing reads the whole 128-row `logits` buffer and uses its first 16 rows, as there.
#[allow(clippy::too_many_arguments)]
fn old_step_launches(
    device: &mut Device,
    set: &mut MoeSet,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    bank: &HbmBuffer,
    work: &mut Vec<Pending>,
) {
    work.push(pending(
        launch(
            super::qwen4_front16_lap::moe_front_rows16_lap,
            (
                &mut *device,
                offsets,
                mixer,
                router,
                gate16,
                shared,
                &set.h_t,
                (
                    &mut set.x_rows,
                    &mut set.gates_t,
                    &mut set.logits16,
                    &mut set.shared_rows,
                    &mut set.sgl_t,
                ),
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_rows16::route_rows16,
            (&mut *device, ranks, shifts, &set.logits128, &mut set.picked_t, &mut set.weights_t),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_bank8h::bank_rows16_w,
            (&mut *device, bank, &set.picked_t, &set.weights_t, &set.x_x, &mut set.routed_x),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            super::qwen4_back16::moe_combine_routed16,
            (
                &mut *device,
                &set.routed16,
                &set.shared_rows,
                &set.sgl_t,
                &set.gates_t,
                &mut set.h_t,
            ),
        )
        .submit(),
    ));
}

/// The joined path's one launch of one step, submitted into `work`.
#[allow(clippy::too_many_arguments)]
fn a_launch(
    device: &mut Device,
    set: &mut MoeSet,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    bank: &HbmBuffer,
    work: &mut Vec<Pending>,
) {
    work.push(pending(
        launch(
            moe_layer16,
            (
                &mut *device,
                offsets,
                mixer,
                router,
                gate16,
                shared,
                ranks,
                shifts,
                bank,
                &mut set.h_t,
                (
                    &mut set.x_rows,
                    &mut set.gates_t,
                    &mut set.logits16,
                    &mut set.shared_rows,
                    &mut set.sgl_t,
                ),
                (&mut set.picked_t, &mut set.weights_t),
                &mut set.routed_x,
            ),
        )
        .submit(),
    ));
}

/// The two-launch path's launches of one step, submitted into `work`: the front and the routing,
/// then the experts and the combine.
#[allow(clippy::too_many_arguments)]
fn b_launches(
    device: &mut Device,
    set: &mut MoeSet,
    offsets: &Rows16<Wide>,
    mixer: (&Dense<Wide, Rank>, &Dense<Rank, Wide>, &Dense<Wide, Gates>),
    router: &Dense<Hidden, Experts>,
    gate16: &GateRows16,
    shared: (&Dense<Hidden, Narrow>, &Dense<Hidden, Narrow>, &Dense<Narrow, Hidden>),
    ranks: &RowsRanks,
    shifts: &RowsShifts,
    bank: &HbmBuffer,
    work: &mut Vec<Pending>,
) {
    work.push(pending(
        launch(
            moe_pick16,
            (
                &mut *device,
                offsets,
                mixer,
                router,
                gate16,
                shared,
                ranks,
                shifts,
                &set.h_t,
                (
                    &mut set.x_rows,
                    &mut set.gates_t,
                    &mut set.logits16,
                    &mut set.shared_rows,
                    &mut set.sgl_t,
                ),
                (&mut set.picked_t, &mut set.weights_t),
            ),
        )
        .submit(),
    ));
    work.push(pending(
        launch(
            moe_bank16,
            (
                &mut *device,
                bank,
                (&set.picked_t, &set.weights_t),
                (&set.x_rows, &set.gates_t, &set.shared_rows, &set.sgl_t),
                &mut set.routed_x,
                &mut set.h_t,
            ),
        )
        .submit(),
    ));
}

/// One path's nine compared buffers after a launch: the seven BF16 ones as bits and the routing's
/// picks and weights as their raw bytes, as [`super::qwen4_rows16::check`] reads them.
struct MoeOut {
    h: Vec<u16>,
    x: Vec<u16>,
    gates: Vec<u16>,
    logits: Vec<u16>,
    shared: Vec<u16>,
    sgl: Vec<u16>,
    routed: Vec<u16>,
    picked: Vec<u8>,
    weights: Vec<u8>,
}

/// An HBM buffer's bytes read back to the host.
async fn read_bytes(device: &mut Device, buf: &HbmBuffer) -> io::Result<Vec<u8>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut v = vec![0u8; buf.size()];
    buf.slice(0, ..)
        .map_err(other)?
        .to_host(&mut device.pdma)
        .output(&mut v)
        .await
        .map_err(other)?;
    Ok(v)
}

/// Read one path's nine buffers back to the host.
async fn read_moe_out(device: &mut Device, set: &MoeSet) -> io::Result<MoeOut> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let bits = |v: &[bf16]| -> Vec<u16> { v.iter().map(|x| x.to_bits()).collect() };
    Ok(MoeOut {
        h: bits(
            &set
                .h_t
                .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        x: bits(
            &set
                .x_rows
                .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        gates: bits(
            &set
                .gates_t
                .to_host::<m![Chunk16, Gates]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        logits: bits(
            &set
                .logits16
                .to_host::<m![Chunk16, Experts]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        shared: bits(
            &set
                .shared_rows
                .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        sgl: bits(
            &set
                .sgl_t
                .to_host::<m![Chunk16, G16]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        routed: bits(
            &set
                .routed16
                .to_host::<m![Chunk16, Hidden]>(&mut device.pdma)
                .await
                .map_err(other)?
                .into_vec(),
        ),
        picked: read_bytes(device, &set.picked).await?,
        weights: read_bytes(device, &set.weights).await?,
    })
}

/// Upload `bytes` over an HBM buffer, as the rounds and the control put `h` back.
async fn put_h(device: &mut Device, buf: &HbmBuffer, bytes: &[u8]) -> io::Result<()> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut tb = buf.alias(..).map_err(other)?;
    let tgt = tb.slice_mut(0, ..).map_err(other)?;
    device
        .pdma
        .to_hbm(vec![(bytes, tgt)])
        .await
        .map_err(other)?;
    Ok(())
}

/// [`moe_layer16`] and [`moe_pick16`]/[`moe_bank16`] against the four launches they join, on three
/// full sets of buffers with the same contents and outputs prefilled with different bytes, six
/// steps in a row with new random streams, every image launched once before anything counts and
/// every buffer put back after it, then a control that exchanges two users' streams of `h`, then
/// `n` rounds of the four launches queued back to back against `n` of each joined form, twice
/// alternating.
pub async fn moe_layer16_check(device: &mut Device, n: usize) -> io::Result<Vec<(String, f64)>> {
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x5d21_9f0a_c3e7_1b45u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // The weights, random in the ranges of the existing checks, uploaded once for all three paths.
    let offsets: Rows16<Wide> = HostTensor::<bf16, m![Chunk16, Wide]>::from_vec(rand_bf16(
        &mut next,
        Chunk16::SIZE * Wide::SIZE,
        0.1,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let down: Dense<Wide, Rank> = HostTensor::<bf16, m![Rank, Wide]>::from_vec(rand_bf16(
        &mut next,
        Rank::SIZE * Wide::SIZE,
        0.03,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let up_w: Dense<Rank, Wide> = HostTensor::<bf16, m![Wide, Rank]>::from_vec(rand_bf16(
        &mut next,
        Wide::SIZE * Rank::SIZE,
        0.1,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let inject: Dense<Wide, Gates> = HostTensor::<bf16, m![Gates, Wide]>::from_vec(rand_bf16(
        &mut next,
        Gates::SIZE * Wide::SIZE,
        0.03,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let router: Dense<Hidden, Experts> = HostTensor::<bf16, m![Experts, Hidden]>::from_vec(
        rand_bf16(&mut next, Experts::SIZE * Hidden::SIZE, 0.05),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let gate16: GateRows16 = HostTensor::<bf16, m![G16, Hidden]>::from_vec(rand_bf16(
        &mut next,
        G16::SIZE * Hidden::SIZE,
        0.05,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let sg: Dense<Hidden, Narrow> = HostTensor::<bf16, m![Narrow, Hidden]>::from_vec(rand_bf16(
        &mut next,
        Narrow::SIZE * Hidden::SIZE,
        0.05,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let su: Dense<Hidden, Narrow> = HostTensor::<bf16, m![Narrow, Hidden]>::from_vec(rand_bf16(
        &mut next,
        Narrow::SIZE * Hidden::SIZE,
        0.05,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let sd: Dense<Narrow, Hidden> = HostTensor::<bf16, m![Hidden, Narrow]>::from_vec(rand_bf16(
        &mut next,
        Narrow::SIZE * Hidden::SIZE,
        0.05,
    ))
    .to_hbm(&mut device.pdma)
    .await
    .map_err(other)?;
    let mixer = (&down, &up_w, &inject);
    let shared = (&sg, &su, &sd);

    // The routing's constant tables and the bank of 256 experts, as [`super::qwen4_rows16::tables`]
    // and [`super::qwen4_bank8h::bank8h_check`] build them: finite E4M3 codes without the two NaN
    // patterns and small positive scales that keep the sums near 1.
    let (ranks, shifts) = super::qwen4_rows16::tables(device).await?;
    let mut image = vec![0u8; Experts::SIZE * EXPERT_STRIDE];
    for part in image.chunks_exact_mut(PART_STRIDE) {
        let (codes, scales) = part.split_at_mut(SCALES_AT);
        for word in codes.chunks_exact_mut(8) {
            word.copy_from_slice(&next().to_le_bytes());
            for b in word {
                if *b & 0x7f == 0x7f {
                    *b ^= 1;
                }
            }
        }
        for scale in scales.chunks_exact_mut(4) {
            scale.copy_from_slice(&(3e-4 * (0.5 + unit_of(next()))).to_le_bytes());
        }
    }
    let bank: HbmBuffer = HostBuffer::from_vec(super::qwen4_bank::bank_image(image))
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;

    // The three sets of buffers, from the same contents drawn once; the outputs start filled with
    // different bytes on the three sides, so a row no kernel wrote shows.
    let h0 = bf16_bytes(&rand_bf16(&mut next, Lines16::SIZE * Hidden::SIZE, 1.0));
    let (mut old_set, mut a_set, mut b_set) = (
        upload_moe(device, &h0, 0x7f).await?,
        upload_moe(device, &h0, 0xff).await?,
        upload_moe(device, &h0, 0x5a).await?,
    );
    let (old_init, a_init, b_init) = (
        MoeInit {
            h: h0.clone(),
            fill: 0x7f,
        },
        MoeInit {
            h: h0.clone(),
            fill: 0xff,
        },
        MoeInit {
            h: h0,
            fill: 0x5a,
        },
    );

    // One launch of every image before anything counts, then every buffer put back.
    {
        let mut work: Vec<Pending> = Vec::new();
        old_step_launches(
            device,
            &mut old_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        a_launch(
            device,
            &mut a_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        b_launches(
            device,
            &mut b_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        for w in work {
            w.await?;
        }
    }
    restore_moe(device, &old_set, &old_init).await?;
    restore_moe(device, &a_set, &a_init).await?;
    restore_moe(device, &b_set, &b_init).await?;

    let mut report: Vec<(String, f64)> = Vec::new();

    // Six steps in a row, a new random stream each, drawn once and uploaded to the three sets;
    // every path launched on its own set, then compared in bits, old against a and old against b.
    let mut h_last: Vec<u8> = Vec::new();
    for t in 0..6 {
        let h_bytes = bf16_bytes(&rand_bf16(&mut next, Lines16::SIZE * Hidden::SIZE, 1.0));
        h_last = h_bytes.clone();
        for set in [&mut old_set, &mut a_set, &mut b_set] {
            let mut tb = set.h.alias(..).map_err(other)?;
            let tgt = tb.slice_mut(0, ..).map_err(other)?;
            device
                .pdma
                .to_hbm(vec![(h_bytes.as_slice(), tgt)])
                .await
                .map_err(other)?;
        }
        let mut work: Vec<Pending> = Vec::new();
        old_step_launches(
            device,
            &mut old_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        a_launch(
            device,
            &mut a_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        b_launches(
            device,
            &mut b_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        for w in work {
            w.await?;
        }
        let (old_out, a_out, b_out) = (
            read_moe_out(device, &old_set).await?,
            read_moe_out(device, &a_set).await?,
            read_moe_out(device, &b_set).await?,
        );
        // The picks and the weights hold one word in every 2 and every 8, the rest is padding that keeps the prefill:
        // the words a kernel writes are compared apart from the padding.
        let words = |v: &[u8], of: usize, padding: bool| -> Vec<u32> {
            let words = v.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")));
            words.enumerate().filter(|(i, _)| (i % of != 0) == padding).map(|(_, w)| w).collect()
        };
        let word_differ = |a: &[u8], b: &[u8], of: usize, padding: bool| {
            let (a, b) = (words(a, of, padding), words(b, of, padding));
            (a.len(), a.iter().zip(&b).filter(|(x, y)| x != y).count())
        };
        let names = [
            "h",
            "x",
            "gates",
            "logits",
            "shared",
            "sgl",
            "picked",
            "weights",
            "routed",
        ];
        for (side, out) in [("a", &a_out), ("b", &b_out)] {
            for name in names {
                let (n, d) = match name {
                    "h" => (old_out.h.len(), differ_u16(&old_out.h, &out.h)),
                    "x" => (old_out.x.len(), differ_u16(&old_out.x, &out.x)),
                    "gates" => (old_out.gates.len(), differ_u16(&old_out.gates, &out.gates)),
                    "logits" => (old_out.logits.len(), differ_u16(&old_out.logits, &out.logits)),
                    "shared" => (old_out.shared.len(), differ_u16(&old_out.shared, &out.shared)),
                    "sgl" => (old_out.sgl.len(), differ_u16(&old_out.sgl, &out.sgl)),
                    "routed" => (old_out.routed.len(), differ_u16(&old_out.routed, &out.routed)),
                    "picked" => word_differ(&old_out.picked, &out.picked, 2, false),
                    _ => word_differ(&old_out.weights, &out.weights, 8, false),
                };
                report.push((
                    format!("moe16 {side} round {t} {name} differ of {n}: {d}"),
                    d as f64,
                ));
            }
            // Not a result: how much of the padding still differs as the prefills do.
            let (n, d) = word_differ(&old_out.picked, &out.picked, 2, true);
            report.push((format!("moe16 {side} round {t} picks' padding unlike in {d} of {n}"), d as f64));
            let filled = |v: &[u8], byte: u8, of: usize| words(v, of, true).iter().all(|w| w.to_le_bytes() == [byte; 4]);
            let fill = if side == "a" { 0xff } else { 0x5a };
            let kept = filled(&old_out.picked, 0x7f, 2)
                && filled(&old_out.weights, 0x7f, 8)
                && filled(&out.picked, fill, 2)
                && filled(&out.weights, fill, 8);
            report.push((format!("moe16 {side} round {t} all padding still its prefill (1: yes)"), f64::from(u8::from(kept))));
        }
    }

    // After the six: the two joined sides counted for non-finite values, the BF16 ones by their
    // bits (an all-ones exponent is infinite or NaN) and the routing weights as the f32 lanes the
    // kernel writes.
    let mut checked = 0usize;
    let mut nonfinite = 0usize;
    for set in [&a_set, &b_set] {
        let out = read_moe_out(device, set).await?;
        for v in [
            &out.h,
            &out.x,
            &out.gates,
            &out.logits,
            &out.shared,
            &out.sgl,
            &out.routed,
        ] {
            checked += v.len();
            nonfinite += v.iter().filter(|b| (*b >> 7) & 0xff == 0xff).count();
        }
        for w in out.weights.chunks_exact(32) {
            checked += 1;
            let v = f32::from_le_bytes(w[..4].try_into().expect("4 bytes"));
            if !v.is_finite() {
                nonfinite += 1;
            }
        }
    }
    report.push((
        format!("moe16 of {checked} values non-finite: {nonfinite}"),
        nonfinite as f64,
    ));

    // The last round's 128 picks: distinct expert indices, which must differ between users.
    let picked = read_bytes(device, &old_set.picked).await?;
    let mut seen = std::collections::BTreeSet::new();
    for u in 0..16 {
        for k in 0..8 {
            seen.insert(picked[u * 16 + k / 4 * 8 + k % 4]);
        }
    }
    report.push((
        format!("moe16 distinct picks: {}", seen.len()),
        seen.len() as f64,
    ));

    // The control, which must be large: the first two rows of `h` exchanged before an (a) launch,
    // its h compared with the unchanged launch's. The front reads every stream of `h` as its first
    // statement, before the back overwrites any of it, so the exchange reaches the kernel.
    {
        // The launch without the exchange, on the last round's streams put back.
        put_h(device, &a_set.h, h_last.as_slice()).await?;
        let mut work: Vec<Pending> = Vec::new();
        a_launch(
            device,
            &mut a_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        for w in work {
            w.await?;
        }
        let h_plain: Vec<u16> = a_set
            .h_t
            .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        // The same launch with the first two rows of `h` exchanged: a row is its four streams.
        let mut swapped = h_last.clone();
        let row = 4 * Hidden::SIZE * 2;
        let (first_row, rest) = swapped.split_at_mut(row);
        let (second_row, _) = rest.split_at_mut(row);
        first_row.swap_with_slice(second_row);
        put_h(device, &a_set.h, swapped.as_slice()).await?;
        let mut work: Vec<Pending> = Vec::new();
        a_launch(
            device,
            &mut a_set,
            &offsets,
            mixer,
            &router,
            &gate16,
            shared,
            &ranks,
            &shifts,
            &bank,
            &mut work,
        );
        for w in work {
            w.await?;
        }
        let h_swap: Vec<u16> = a_set
            .h_t
            .to_host::<m![Lines16, Hidden]>(&mut device.pdma)
            .await
            .map_err(other)?
            .into_vec()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        report.push((
            format!("moe16 control, h unlike of {}:", h_plain.len()),
            differ_u16(&h_plain, &h_swap) as f64,
        ));
    }

    // The timing: n rounds of the four launches queued back to back against n of (a) and n of
    // (b), the three alternating twice.
    for _ in 0..2 {
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            old_step_launches(
                device,
                &mut old_set,
                &offsets,
                mixer,
                &router,
                &gate16,
                shared,
                &ranks,
                &shifts,
                &bank,
                &mut work,
            );
        }
        for w in work {
            w.await?;
        }
        report.push((
            "moe16 old us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            a_launch(
                device,
                &mut a_set,
                &offsets,
                mixer,
                &router,
                &gate16,
                shared,
                &ranks,
                &shifts,
                &bank,
                &mut work,
            );
        }
        for w in work {
            w.await?;
        }
        report.push((
            "moe16 a us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
        let t0 = Instant::now();
        let mut work: Vec<Pending> = Vec::new();
        for _ in 0..n {
            b_launches(
                device,
                &mut b_set,
                &offsets,
                mixer,
                &router,
                &gate16,
                shared,
                &ranks,
                &shifts,
                &bank,
                &mut work,
            );
        }
        for w in work {
            w.await?;
        }
        report.push((
            "moe16 b us".into(),
            t0.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64,
        ));
    }

    Ok(report)
}
