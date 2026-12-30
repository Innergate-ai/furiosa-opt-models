//! `qwen4_bank8`'s routed experts with every expert's scales gathered once a launch (innergate, 2026-12-25): there a
//! launch of 16 users has 256 transfers of 8 KB scales, about a quarter of its transfer cycles, each mostly fixed
//! cost. Here the packed picks become byte offsets on the chip and two gathers bring all users' scales; a user's
//! passes read its tile. On the chip 912 -> 751 us for 16 users, 360 -> 323 for 6. The codes in gathers as well gain
//! nothing (755 us; 949 with the gathers behind the passes): a gather keeps the passes on both sides apart. The passes are `qwen4_bank8::oct_early` itself, so the bits.

use super::qwen4_bank::{Blk, Chip, DCl, DSl, GCl, GSl, NBlk, PickHalf, Proj, RowsPicked, RowsWeights, RowsX, U16};
use super::qwen4_bank::{rows_word, store_row};
use super::qwen4_bank8::{DownScales, E8x, GuScales, OctLoads, QuadWeights, load_oct, load_x, oct_early, oct_in_place, oct_one_sum};
use super::qwen4_project::{EXPERT_STRIDE, Hidden, Narrow, PART_STRIDE, SCALES_AT};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBuffer, launch};

/// `QWEN4_BANK8H=0`: a transfer for every expert's scales.
pub(crate) fn bank8h() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BANK8H").map_or(true, |v| v != "0"))
}

/// `QWEN4_SUM8=0`: the experts' rows added one at a time.
fn sum8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SUM8").map_or(true, |v| v != "0"))
}

/// `QWEN4_SUM8=all`: also for one and two users, slower than their own kernel (tests).
fn sum8_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SUM8").is_ok_and(|v| v == "all"))
}

/// `QWEN4_BANK_INPLACE=0`: the experts' rows copied into runs before they are weighted and added.
fn in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_BANK_INPLACE").map_or(true, |v| v != "0"))
}

// A packed word's four picks; the bank of 256 experts in steps of one part's 8 KB of scales.
axes![Four = 4, Steps = 99072];
const _: () = assert!(Steps::SIZE * 8192 == 256 * EXPERT_STRIDE);

type Words = DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![PickHalf, 1 # 2]>;
type AllGu = DmTensor<f32, Chip, GCl, GSl, m![U16, E8x, Blk]>;
type AllDown = DmTensor<f32, Chip, DCl, DSl, m![U16, E8x, NBlk]>;

/// `expert * EXPERT_STRIDE + at` of every pick, in order.
fn offsets(device: &mut Device, words: &Words, at: i32) -> DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![E8x]> {
    // SAFETY: a word's four low bytes are its picks, lowest first; the word after it is padding.
    let picks = unsafe { words.view().reinterpret::<i8, m![PickHalf, Four # 8]>() };
    let out: DmTensor<i32, Chip, m![1 # 2], m![U16 # 256], m![PickHalf, Four]> = device
        .main
        .begin(picks)
        .fetch::<m![PickHalf], m![Four # 8]>()
        .fetch_cast::<i32>()
        .collect::<m![PickHalf], m![Four # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        // Experts from 128 on come sign-extended.
        .vector_logic(LogicBinaryOpI32::BitAnd, 255)
        .vector_fxp(FxpBinaryOp::MulInt, const { EXPERT_STRIDE as i32 })
        .vector_fxp(FxpBinaryOp::AddFxp, at)
        .vector_final()
        .commit_trim::<m![Four]>()
        .commit();
    // SAFETY: two words of four picks are the eight experts in order.
    unsafe { out.reshape() }
}

/// The scales of every user's experts.
fn all_scales(device: &mut Device, bank: &HbmBuffer, picked: &RowsPicked) -> (AllGu, AllDown) {
    let (gu_at, down_at) = scales_at(device, picked);
    // A gather fills one slice of each pair with the same scales; the copy gives the other its own.
    let one: DmTensor<f32, Chip, GCl, m![Narrow / 4, 1 # 2], m![U16, E8x, Blk]> =
        HbmTensorView::<f32, Chip, m![Steps, Narrow / 4, Blk]>::new(bank, 0)
            .gather::<m![Steps], m![Narrow / 4, Blk]>()
            .by_byte_offsets(&gu_at)
            .to_dm(&mut device.tdma);
    let mut gu: AllGu = DmTensor::new();
    one.view().to_dm_view(&mut device.tdma, gu.view_mut());
    let down: AllDown = HbmTensorView::<f32, Chip, m![Steps, Hidden / 4, NBlk]>::new(bank, 0)
        .gather::<m![Steps], m![Hidden / 4, NBlk]>()
        .by_byte_offsets(&down_at)
        .to_dm(&mut device.tdma);
    (gu, down)
}

/// [`all_scales`] gathered in runs of 512 bytes, four picks (down) or 16 (gate/up) a slice, each turned by one switch
/// pass: every slice takes 16 and 64 bytes of a pick, and gathered so they take 18 and 13 us on the chip.
fn all_scales_turned(device: &mut Device, bank: &HbmBuffer, picked: &RowsPicked) -> (AllGu, AllDown) {
    let (gu_at, down_at) = scales_at(device, picked);
    let one: DmTensor<f32, Chip, GCl, m![Narrow / 32, E8x, 1 # 2], m![U16, Narrow / 4 % 8, Blk]> =
        HbmTensorView::<f32, Chip, m![Steps, Narrow / 4, Blk]>::new(bank, 0)
            .gather::<m![Steps], m![Narrow / 4, Blk]>()
            .by_byte_offsets(&gu_at)
            .to_dm(&mut device.tdma);
    // The two slices of a pair, two rows of codes each, take the same scales.
    let mut both: DmTensor<f32, Chip, GCl, m![Narrow / 32, E8x, Narrow / 2 % 2], m![U16, Narrow / 4 % 8, Blk]> =
        DmTensor::new();
    one.view().to_dm_view(&mut device.tdma, both.view_mut());
    let gu: AllGu = device
        .main
        .begin(both.view())
        .fetch::<m![U16, Narrow / 4 % 8, Blk / 8], m![Blk % 8]>()
        .switch::<GSl, m![U16, Blk / 8, E8x]>(SwitchConfig::InterTranspose { slice1: 8, slice0: 2, time0: 2 })
        .collect::<m![U16, Blk / 8, E8x], m![Blk % 8]>()
        .commit_trim::<m![Blk % 8]>()
        .commit();
    let runs: DmTensor<f32, Chip, DCl, m![Hidden / 128 % 8, U16 % 4, E8x], m![U16 / 4, Hidden / 4 % 32, NBlk]> =
        HbmTensorView::<f32, Chip, m![Steps, Hidden / 4, NBlk]>::new(bank, 0)
            .gather::<m![Steps], m![Hidden / 4, NBlk]>()
            .by_byte_offsets(&down_at)
            .to_dm(&mut device.tdma);
    let down: AllDown = device
        .main
        .begin(runs.view())
        .fetch::<m![U16 / 4, Hidden / 4 % 32], m![NBlk]>()
        .switch::<DSl, m![U16 / 4, U16 % 4, E8x]>(SwitchConfig::InterTranspose { slice1: 32, slice0: 1, time0: 1 })
        .collect::<m![U16, E8x], m![NBlk # 8]>()
        .commit_trim::<m![NBlk]>()
        .commit();
    (gu, down)
}

/// Where every user's experts' scales are in the bank: gate/up, down.
#[allow(clippy::type_complexity)]
fn scales_at(
    device: &mut Device,
    picked: &RowsPicked,
) -> (HbmTensor<i32, Chip, m![Proj, U16, E8x]>, HbmTensor<i32, Chip, m![U16, E8x]>) {
    let words: Words = picked.view().to_dm(&mut device.tdma);
    let gate = offsets(device, &words, const { SCALES_AT as i32 });
    let up = offsets(device, &words, const { (PART_STRIDE + SCALES_AT) as i32 });
    let down = offsets(device, &words, const { (2 * PART_STRIDE + SCALES_AT) as i32 });
    let mut gu_at: HbmTensor<i32, Chip, m![Proj, U16, E8x]> = HbmTensor::new();
    gate.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![Proj = 1 #{!} 2, U16, E8x]>(0));
    up.view()
        .to_hbm_view(&mut device.tdma, gu_at.view_mut().tile::<m![Proj], 1, m![Proj = 1 #{!} 2, U16, E8x]>(1));
    let mut down_at: HbmTensor<i32, Chip, m![U16, E8x]> = HbmTensor::new();
    down.view().to_hbm_view(&mut device.tdma, down_at.view_mut());
    (gu_at, down_at)
}

/// User `u`'s part of them.
fn of_user((gu, down): &(AllGu, AllDown), u: usize) -> (GuScales<'_>, DownScales<'_>) {
    (
        gu.view().tile::<m![U16], 1, m![1 # U16, E8x, Blk]>(u).unpad::<m![E8x, Blk]>(),
        down.view().tile::<m![U16], 1, m![1 # U16, E8x, NBlk]>(u).unpad::<m![E8x, NBlk]>(),
    )
}

type AllWeights = DmTensor<f32, Chip, DCl, DSl, m![U16, E8x, 1 # 2]>;

/// [`all_scales`] and every user's weights.
fn all_operands(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
) -> ((AllGu, AllDown), AllWeights) {
    // SAFETY: 8 picks are the 8 experts in order.
    let w: HbmTensorView<'_, f32, Chip, m![U16, E8x, 1 # 8]> = unsafe { weights.view().reshape() };
    // In 8 bytes each, the least a fetch reads, instead of 32 before every slice takes a copy: 12 us on the chip with 32.
    let one: DmTensor<f32, Chip, m![1 # 2], m![1 # 256], m![U16, E8x, 1 # 8]> = w.to_dm(&mut device.tdma);
    let one: DmTensor<f32, Chip, m![1 # 2], m![1 # 256], m![U16, E8x, 1 # 2]> = device
        .main
        .begin(one.view())
        .fetch::<m![U16, E8x], m![1 # 8]>()
        .collect::<m![U16, E8x], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    // Through HBM: 512 copies out of one slice wait for that slice.
    // SAFETY: the pass wrote all 8 bytes; as padding the store would leave out 4 of each.
    let one: DmTensor<f32, Chip, m![1 # 2], m![1 # 256], m![U16, E8x, PickHalf]> = unsafe { one.reshape() };
    let mut packed: HbmTensor<f32, Chip, m![U16, E8x, PickHalf]> = HbmTensor::new();
    one.view().to_hbm_view(&mut device.tdma, packed.view_mut());
    let w: DmTensor<f32, Chip, DCl, DSl, m![U16, E8x, PickHalf]> = packed.to_dm(&mut device.tdma);
    // SAFETY: the same bytes, the second value of each pair not read.
    let w: AllWeights = unsafe { w.reshape() };
    (all_scales_turned(device, bank, picked), w)
}

/// User `u`'s part of them.
fn operands_of((scales, weights): &((AllGu, AllDown), AllWeights), u: usize) -> ((GuScales<'_>, DownScales<'_>), QuadWeights<'_>) {
    let w = weights.view().tile::<m![U16], 1, m![1 # U16, E8x, 1 # 2]>(u).unpad::<m![E8x, 1 # 2]>();
    (of_user(scales, u), w)
}

/// [`load_codes`] without the weights.
#[allow(clippy::too_many_arguments)]
fn load_codes_x(
    device: &mut Device,
    bank: &HbmBuffer,
    words: (usize, usize),
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut OctLoads,
    stage: usize,
) {
    if stage == 0 {
        load_x(device, x, u, q);
    } else if stage % 2 == 1 {
        load_oct(device, bank, words, weights, x, u, q, stage);
    }
}

fn scales_only(device: &mut Device, bank: &HbmBuffer, picked: &RowsPicked, _: &RowsWeights) -> (AllGu, AllDown) {
    all_scales(device, bank, picked)
}

/// `load_oct` without the scales' stages.
#[allow(clippy::too_many_arguments)]
fn load_codes(
    device: &mut Device,
    bank: &HbmBuffer,
    words: (usize, usize),
    weights: &RowsWeights,
    x: &RowsX,
    u: usize,
    q: &mut OctLoads,
    stage: usize,
) {
    if stage == 0 || stage % 2 == 1 {
        load_oct(device, bank, words, weights, x, u, q, stage);
    }
}

/// The statements of a kernel of [`bank_rows_h`].
macro_rules! bank_rows_passes {
    ($device:ident, $bank:ident, $picked:ident, $weights:ident, $x:ident, $out:ident,
     $rows:literal, $oct:ident, $all:ident, $of:ident, $load:ident) => {
            let scales = $all($device, $bank, $picked, $weights);
            let mut a = OctLoads::new();
            let w = (rows_word($device, $picked, 0, 0), rows_word($device, $picked, 0, 1));
            // Written out: in a macro `#[unroll]` leaves a loop with a branch for every stage.
            $load($device, $bank, w, $weights, $x, 0, &mut a, 0);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 1);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 3);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 5);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 7);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 9);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 11);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 13);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 15);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 17);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 19);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 21);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 23);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 25);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 27);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 29);
            $load($device, $bank, w, $weights, $x, 0, &mut a, 31);
            for u in 0..$rows / 2 - 1 {
                let mut b = OctLoads::new();
                let n = (rows_word($device, $picked, 2 * u + 1, 0), rows_word($device, $picked, 2 * u + 1, 1));
                let first = $oct($device, &a, $of(&scales, 2 * u), |device: &mut Device, stage| {
                    $load(device, $bank, n, $weights, $x, 2 * u + 1, &mut b, stage)
                });
                let mut c = OctLoads::new();
                let m = (rows_word($device, $picked, 2 * u + 2, 0), rows_word($device, $picked, 2 * u + 2, 1));
                let second = $oct($device, &b, $of(&scales, 2 * u + 1), |device: &mut Device, stage| {
                    $load(device, $bank, m, $weights, $x, 2 * u + 2, &mut c, stage)
                });
                store_row($device, &first, $out, 2 * u);
                store_row($device, &second, $out, 2 * u + 1);
                a = c;
            }
            let mut b = OctLoads::new();
            let n = (rows_word($device, $picked, $rows - 1, 0), rows_word($device, $picked, $rows - 1, 1));
            let first = $oct($device, &a, $of(&scales, $rows - 2), |device: &mut Device, stage| {
                $load(device, $bank, n, $weights, $x, $rows - 1, &mut b, stage)
            });
            store_row($device, &first, $out, $rows - 2);
            let second = $oct($device, &b, $of(&scales, $rows - 1), |_: &mut Device, _| {});
            store_row($device, &second, $out, $rows - 1);
    };
}

macro_rules! bank_rows_h {
    ($(#[$doc:meta])* $name:ident, $rows:literal, $oct:ident) => {
        bank_rows_h!($(#[$doc])* $name, $rows, $oct, scales_only, of_user, load_codes);
    };
    ($(#[$doc:meta])* $name:ident, $rows:literal, $oct:ident, $all:ident, $of:ident, $load:ident) => {
        $(#[$doc])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            bank: &HbmBuffer,
            picked: &RowsPicked,
            weights: &RowsWeights,
            x: &RowsX,
            out: &mut RowsX,
        ) {
            bank_rows_passes!(device, bank, picked, weights, x, out, $rows, $oct, $all, $of, $load);
        }
    };
}

/// [`bank_rows16_w`]'s statements, for the joined launches of [`super::qwen4_moe_layer16`].
pub(super) fn bank_rows16_w_body(
    device: &mut Device,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) {
    bank_rows_passes!(device, bank, picked, weights, x, out, 16, oct_in_place, all_operands, operands_of, load_codes_x);
}

bank_rows_h!(
    /// `bank_rows16_e8` with all scales gathered first.
    bank_rows16_h,
    16,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 14 rows.
    bank_rows14_h,
    14,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 12 rows.
    bank_rows12_h,
    12,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 10 rows.
    bank_rows10_h,
    10,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 8 rows.
    bank_rows8_h,
    8,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 6 rows.
    bank_rows6_h,
    6,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] over the first 4 rows.
    bank_rows4_h,
    4,
    oct_early
);
bank_rows_h!(
    /// [`bank_rows16_h`] with the experts' rows weighted and added in one pass.
    bank_rows16_s,
    16,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows14_h`] with the experts' rows weighted and added in one pass.
    bank_rows14_s,
    14,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows12_h`] with the experts' rows weighted and added in one pass.
    bank_rows12_s,
    12,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows10_h`] with the experts' rows weighted and added in one pass.
    bank_rows10_s,
    10,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows8_h`] with the experts' rows weighted and added in one pass.
    bank_rows8_s,
    8,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows6_h`] with the experts' rows weighted and added in one pass.
    bank_rows6_s,
    6,
    oct_one_sum
);
bank_rows_h!(
    /// [`bank_rows4_h`] with the experts' rows weighted and added in one pass.
    bank_rows4_s,
    4,
    oct_one_sum
);

bank_rows_h!(
    /// [`bank_rows16_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows16_w,
    16,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows14_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows14_w,
    14,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows12_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows12_w,
    12,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows10_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows10_w,
    10,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows8_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows8_w,
    8,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows6_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows6_w,
    6,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);
bank_rows_h!(
    /// [`bank_rows4_s`] with the rows added before their copy into runs, and all users' weights loaded at once.
    bank_rows4_w,
    4,
    oct_in_place,
    all_operands,
    operands_of,
    load_codes_x
);

/// `qwen4_bank8::submit` of these kernels: the smallest even count that covers `users`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit(
    device: &mut Device,
    users: usize,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) -> super::qwen4_arena::Pending {
    // The sums cover 4 users and up; for a test that feeds one at a time, 4 rows of which it reads its own.
    let users = if sum8() && sum8_always() { users.max(4) } else { users };
    submit_with(if !sum8() { 0 } else if in_place() { 2 } else { 1 }, device, users, bank, picked, weights, x, out)
}

/// Whether [`submit`] launches the `_w` kernels.
pub(crate) fn rows_w() -> bool {
    bank8h() && sum8() && in_place()
}

/// [`submit`] with the experts' rows added one at a time (0), in one pass (1), or in one pass before the copy (2).
#[allow(clippy::too_many_arguments)]
fn submit_with(
    kind: u8,
    device: &mut Device,
    users: usize,
    bank: &HbmBuffer,
    picked: &RowsPicked,
    weights: &RowsWeights,
    x: &RowsX,
    out: &mut RowsX,
) -> super::qwen4_arena::Pending {
    use super::qwen4_arena::pending;
    let args = (device, bank, picked, weights, x, out);
    if kind == 2 && users > 2 {
        return match users.div_ceil(2) * 2 {
            4 => pending(launch(bank_rows4_w, args).submit()),
            6 => pending(launch(bank_rows6_w, args).submit()),
            8 => pending(launch(bank_rows8_w, args).submit()),
            10 => pending(launch(bank_rows10_w, args).submit()),
            12 => pending(launch(bank_rows12_w, args).submit()),
            14 => pending(launch(bank_rows14_w, args).submit()),
            _ => pending(launch(bank_rows16_w, args).submit()),
        };
    }
    if kind == 1 && users > 2 {
        return match users.div_ceil(2) * 2 {
            4 => pending(launch(bank_rows4_s, args).submit()),
            6 => pending(launch(bank_rows6_s, args).submit()),
            8 => pending(launch(bank_rows8_s, args).submit()),
            10 => pending(launch(bank_rows10_s, args).submit()),
            12 => pending(launch(bank_rows12_s, args).submit()),
            14 => pending(launch(bank_rows14_s, args).submit()),
            _ => pending(launch(bank_rows16_s, args).submit()),
        };
    }
    match users.div_ceil(2) * 2 {
        // The scales of 16 users for two cost more than theirs alone: 152 us against 137.
        0..=2 => pending(launch(super::qwen4_bank8::bank_rows2_e8, args).submit()),
        4 => pending(launch(bank_rows4_h, args).submit()),
        6 => pending(launch(bank_rows6_h, args).submit()),
        8 => pending(launch(bank_rows8_h, args).submit()),
        10 => pending(launch(bank_rows10_h, args).submit()),
        12 => pending(launch(bank_rows12_h, args).submit()),
        14 => pending(launch(bank_rows14_h, args).submit()),
        _ => pending(launch(bank_rows16_h, args).submit()),
    }
}

/// The kernels here against `qwen4_bank8`'s on a random bank of 256 experts, 16, 6 and 4 users, every output prefilled,
/// twice: values whose bits differ, non-finite values, the largest magnitude, then microseconds a launch. The kernels with
/// one sum ("sum8") round less often: their values off, and the difference's rms over the values' rms, of all rows and of
/// the worst.
pub async fn bank8h_check(
    device: &mut Device,
    n: usize,
) -> std::io::Result<Vec<(String, f64)>> {
    use super::qwen4_arena::tensor;
    use std::{io, time::Instant};
    const EXPERTS: usize = 256;
    let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |r: u64| (r >> 40) as f32 / (1u64 << 24) as f32;

    // Finite E4M3 codes and scales that keep the sums near 1; the kernels share the layout.
    let mut image = vec![0u8; EXPERTS * EXPERT_STRIDE];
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
            scale.copy_from_slice(&(3e-4 * (0.5 + unit(next()))).to_le_bytes());
        }
    }
    let bank = HostBuffer::from_vec(super::qwen4_bank::bank_image(image));
    let bank = bank
        .slice(..)
        .map_err(other)?
        .to_hbm(&mut device.pdma)
        .await
        .map_err(other)?;

    let rows = U16::SIZE;
    let mut picks = vec![[0usize; 8]; rows];
    for (u, row) in picks.iter_mut().enumerate() {
        for k in 0..8 {
            row[k] = loop {
                let e = next() as usize % EXPERTS;
                if !row[..k].contains(&e) {
                    break e;
                }
            };
        }
        // The top bit of a packed word, and expert 0, in every position.
        row[u % 8] = if u < 8 { EXPERTS - 1 } else { 0 };
        // Experts from 128 on in every byte of a word: signed bytes.
        let k = (u + 3) % 8;
        row[k] = 128 + (u * 7 + 1) % 120;
    }
    let weights: Vec<f32> = (0..rows * 8).map(|_| 0.02 + 0.2 * unit(next())).collect();
    let x: Vec<bf16> = (0..rows * Hidden::SIZE)
        .map(|_| {
            let v = 2.0 * unit(next()) - 1.0;
            bf16::from_f32(v + 4.0 * v * v * v)
        })
        .collect();

    async fn upload(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
        let other = |e: furiosa_opt_std::Error| io::Error::other(e.to_string());
        let host = HostBuffer::from_vec(bytes);
        host.slice(..)
            .map_err(other)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)
    }
    let bf16s = |v: &[bf16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect() };
    // `[.., 1 # 8]` of FP32: the value first of eight lanes.
    let lanes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|v| {
                let mut lane = [0u8; 32];
                lane[..4].copy_from_slice(&v.to_le_bytes());
                lane
            })
            .collect()
    };
    let words: Vec<u8> = picks
        .iter()
        .flat_map(|row| [&row[..4], &row[4..]].map(<[usize]>::to_vec))
        .flat_map(|four| {
            let word = (0..4).fold(0u32, |w, k| w | (four[k] as u32) << (8 * k));
            (u64::from(word)).to_le_bytes()
        })
        .collect();

    let all_picked: RowsPicked = tensor(&upload(device, words).await?)?;
    let all_weights: RowsWeights = tensor(&upload(device, lanes(&weights)).await?)?;
    let all_x: RowsX = tensor(&upload(device, bf16s(&x)).await?)?;
    #[allow(clippy::too_many_arguments)]
    fn launch_of(
        kernel: u8,
        device: &mut Device,
        users: usize,
        bank: &HbmBuffer,
        picked: &RowsPicked,
        weights: &RowsWeights,
        x: &RowsX,
        out: &mut RowsX,
    ) -> super::qwen4_arena::Pending {
        match kernel {
            0 => super::qwen4_bank8::submit(device, users, bank, picked, weights, x, out),
            k => submit_with(k - 1, device, users, bank, picked, weights, x, out),
        }
    }
    let mut report = Vec::new();
    for users in [16usize, 14, 12, 10, 8, 6, 4] {
        // Twice: a launch that differs from its repeat is a race, not a formula.
        for _ in 0..2 {
            let mut outs = Vec::new();
            for new in 0..4u8 {
                // Different fill, so rows neither kernel wrote would differ.
                let fill = vec![if new > 0 { 0xff } else { 0x7f }; rows * Hidden::SIZE * 2];
                let mut out: RowsX = tensor(&upload(device, fill).await?)?;
                launch_of(new, device, users, &bank, &all_picked, &all_weights, &all_x, &mut out).await?;
                outs.push(out.to_host::<m![U16, Hidden]>(&mut device.pdma).await.map_err(other)?.into_vec());
            }
            let kept = users * Hidden::SIZE;
            let (old, new) = (&outs[0][..kept], &outs[1][..kept]);
            let differ = old.iter().zip(new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push((format!("bank8h {users} differ of {kept}"), differ as f64));
            report.push((format!("bank8h {users} non-finite"), new.iter().filter(|v| !v.to_f32().is_finite()).count() as f64));
            report.push((format!("bank8h {users} largest"), f64::from(new.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())))));
            let one = &outs[2][..kept];
            let moved = one.iter().zip(&outs[3][..kept]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push((format!("in place {users} differ of {kept}"), moved as f64));
            let off = old.iter().zip(one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push((format!("sum8 {users} values off of {kept}"), off as f64));
            report.push((format!("sum8 {users} non-finite"), one.iter().filter(|v| !v.to_f32().is_finite()).count() as f64));
            let distance = |a: &[bf16], b: &[bf16]| {
                let (mut error, mut size) = (0f64, 0f64);
                for (a, b) in a.iter().zip(b) {
                    let (a, b) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
                    error += (a - b) * (a - b);
                    size += a * a;
                }
                (error / size).sqrt()
            };
            report.push((format!("sum8 {users} relative rms"), distance(old, one)));
            let worst = old.chunks(Hidden::SIZE).zip(one.chunks(Hidden::SIZE)).map(|(a, b)| distance(a, b)).fold(0f64, f64::max);
            report.push((format!("sum8 {users} worst row"), worst));
        }
        for new in 0..4u8 {
            let mut out: RowsX = HbmTensor::alloc(device).map_err(other)?;
            let t = Instant::now();
            let mut work = Vec::new();
            for _ in 0..n {
                work.push(launch_of(new, device, users, &bank, &all_picked, &all_weights, &all_x, &mut out));
            }
            for w in work {
                w.await?;
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / n.max(1) as f64;
            report.push((format!("{} us {users}", ["old", "new", "sum8", "in place"][usize::from(new)]), us));
        }
    }
    Ok(report)
}
