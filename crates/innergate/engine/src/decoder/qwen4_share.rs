//! One layer's experts for the users of two chips in one launch (innergate, E7-98; `QWEN4_SHARE=1`).
//!
//! Each chip keeps its own engine, users and streams. In a decode step both mix their streams
//! ([`super::qwen4_front16_lap::moe_mix_rows16`]), then one launch over both chips trades the mixed rows and runs the
//! experts that any of the 32 users picked, half of each expert a chip ([`share_experts32`]), and each chip adds its own
//! rows back ([`share_back16`]). A chip whose partner does not decode runs its layers alone.
//!
//! The process opens the chips as shares of one pair (`FURIOSA_PAIR`, see `vendor/furiosa-opt-rt`): each engine's device is
//! one chip, [`Share`]'s is both. All three submit to the same queues, so launches run in the order they are submitted:
//! the joint launch of a layer goes in after both fronts and before both backs ([`Share::layer`]).

use super::qwen4_arena::{Pending, pending};
use super::qwen4_front16::{Rows, StreamRows};
use super::qwen4_hc::Gates;
use super::qwen4_project::{EXPERT_STRIDE, Hidden as Width};
use super::qwen4_share_weights::{Ordered, Raw, order};
use furiosa_opt_mixture::models::decoder::qwen4_35b::layers::count::*;
use furiosa_opt_mixture::models::decoder::qwen4_35b::{C2, Copies, Hidden, SparseExperts, TwoChips};
use furiosa_opt_mixture::tensor::quant::scaled::Scaled;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, Placement, launch};
use std::io;
use std::sync::{Condvar, Mutex, PoisonError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

axes![Once = 1, R32 = 32];

/// The rows of both chips' users, chip 0's first.
type Rows32 = HbmTensor<bf16, C2, m![R32, Hidden]>;
type Bases = HbmTensor<i32, C2, m![Parts, Copies]>;
/// The bytes of one chip's 16 rows.
const HALF: usize = 16 * 2048 * 2;

/// The routed and shared experts of 32 rows. Each chip wrote its own 16 rows of `rows`, and the others are zero.
/// Generic only so that `cargo furiosa-opt build` takes it in a library: the mixture does not evaluate on the host (plain
/// `cargo build` still fails), and a function that is not generic is always generated.
#[device(chip = 2)]
pub fn share_experts32<R: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, C2, m![R, Hidden]>,
    mlp: &SparseExperts,
    numbers: &Numbers,
    codes: &BankCodes,
    bases: &Bases,
) -> WaveHbm<Once, R> {
    exchanged_mixture::<Once, R, m![4 # 16], 8>(device, rows, mlp, numbers, ExpertBank { codes, bases })
}

/// Adds a chip's rows `y` of the joint launch, times their stream gates, to its streams.
#[device(chip = 1)]
pub fn share_back16(device: &mut Device, h: &mut StreamRows, y: &Rows<Width>, gates: &Rows<Gates>) {
    super::qwen4_back16::inject_rows16(device, h, y, gates)
}

/// Whether the server shares its experts between the two chips of `FURIOSA_PAIR`.
pub fn sharing() -> bool {
    std::env::var("QWEN4_SHARE").is_ok_and(|v| v == "1")
}

/// Whether a chip runs the joint launch without its partner (accuracy runs: one user judges the shared kernel).
fn alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_SHARE_ALONE").is_ok_and(|v| v == "1"))
}

fn other(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

/// What a chip's engine reads and writes of a joint launch: its own 16 rows of the pair's memory, by its own device.
struct Side {
    x: HbmBuffer,
    y: HbmBuffer,
    /// How far this side is: `round << 8 | layers whose front it submitted`; the low byte is [`GONE`] once it left.
    front: AtomicU64,
}

const GONE: u64 = 0xff;

/// What a chip does.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase {
    /// Nothing to do.
    Away,
    /// Host work between two runs.
    Between,
    /// It would step now, with the other chip.
    Ready,
    /// A step with the other chip: the round.
    Together(u64),
    /// A step of its own.
    Alone,
    Prompt,
}

/// The device over both chips, and what the joint launches read and write.
pub struct Share {
    pair: Mutex<Device>,
    layers: Vec<(SparseExperts, BankCodes)>,
    numbers: Numbers,
    bases: Bases,
    rows: Rows32,
    out: Mutex<WaveHbm<Once, R32>>,
    sides: [Side; 2],
    /// Where both chips are, and the last round of a shared step.
    meeting: Mutex<([Phase; 2], u64)>,
    moved: Condvar,
    /// `round << 8 | layers whose joint launch is submitted`.
    joint: AtomicU64,
}

/// `one` chip's values on both chips.
fn both<D: Clone>(one: Vec<D>) -> Vec<D> {
    [one.clone(), one].concat()
}

async fn put<D: MaterializableScalar, T: M>(device: &mut Device, values: Vec<D>) -> io::Result<HbmTensor<D, C2, T>> {
    if values.len() != 2 * T::SIZE {
        return Err(other(format!("{} values for {} on each of two chips", values.len(), T::SIZE)));
    }
    let host = HostTensor::<D, m![TwoChips, { T }]>::from_vec(values);
    host.to_hbm(&mut device.pdma).await.map_err(other)
}

/// The `len` bytes at `address` as memory of `device`, one of the pair's shares.
///
/// # Safety
/// As [`furiosa_opt_rt::at_address`].
unsafe fn named(device: &Device, address: usize, len: usize) -> io::Result<HbmBuffer> {
    unsafe { furiosa_opt_rt::at_address(address, || HbmBuffer::alloc(device, len)) }.map_err(other)
}

impl Share {
    /// Opens the pair over the chips of `engines` and loads what the joint launches need. `banks` are the layers' expert
    /// banks as each engine placed them, which must be at the same addresses; `weights` reads a layer's other weights.
    pub async fn load(
        chips: [&Device; 2],
        banks: Vec<[&HbmBuffer; 2]>,
        mut weights: impl FnMut(usize) -> io::Result<Ordered>,
    ) -> io::Result<Self> {
        let placement = Placement { chips: chips.iter().map(|chip| chip.placement().chips[0]).collect(), pes: 0..8 };
        let mut pair = Device::new(placement).map_err(other)?;
        let d = &mut pair;
        let numbers = Numbers {
            exp_tgt: put(d, both((0..2048).map(|i| i / 8).collect())).await?,
            zeros_tgt: put(d, both(vec![0; 2048])).await?,
            blocks: put(d, both((0..512).collect())).await?,
            run_starts: put(d, both((0..64).map(|run| 8 * run).collect())).await?,
            unrouted: put(d, both(vec![256; 8])).await?,
        };
        // Where each chip's half of an expert's three parts starts in a bank.
        let part = EXPERT_STRIDE / 3;
        let starts = (0..2).flat_map(|c| [c << 19, part + (c << 19), 2 * part + (c << 9)]);
        let bases = put(d, starts.flat_map(|at| [at as i32; 8]).collect()).await?;
        let mut layers = Vec::with_capacity(banks.len());
        for (layer, bank) in banks.into_iter().enumerate() {
            let [address, partner] = bank.map(HbmBuffer::addr);
            if address != partner {
                return Err(other(format!("layer {layer}'s experts lie at {address:#x} and {partner:#x}")));
            }
            // SAFETY: the engines keep their banks as long as this, and nothing writes them after the load.
            let codes = unsafe { named(d, address, bank[0].size()) }?;
            let w = weights(layer)?;
            let bf = |bits: Vec<u16>| bits.into_iter().map(bf16::from_bits).collect::<Vec<_>>();
            let codes8 = w.sd.into_iter().map(|code| f8e4m3::from_le_bytes(&[code])).collect();
            let mlp = SparseExperts {
                gate: put(d, bf(w.router)).await?,
                gate_proj: put(d, w.gate_s).await?,
                up_proj: put(d, w.up_s).await?,
                down_proj: put(d, w.down_s).await?,
                shared_gate_proj: put(d, bf(w.sg)).await?,
                shared_up_proj: put(d, bf(w.su)).await?,
                shared_down_proj: Scaled::new(put(d, codes8).await?, put(d, w.sd_s).await?),
                shared_expert_gate: put(d, bf(w.sq)).await?,
            };
            layers.push((mlp, BankCodes::try_from(codes).map_err(other)?));
        }
        let zeros = || vec![bf16::from_bits(0); 2 * 32 * 2048];
        let rows: Rows32 = put(d, zeros()).await?;
        let out: WaveHbm<Once, R32> = put(d, zeros()).await?;
        // A tensor's address shows only as a buffer's: both go through one and back.
        let (rows, out) = (rows.into_buffer(), out.into_buffer());
        let side = |c: usize| -> io::Result<Side> {
            Ok(Side {
                // SAFETY: the rows live as long as the sides, and only launches reach them from here on.
                x: unsafe { named(chips[c], rows.addr() + c * HALF, HALF) }?,
                y: unsafe { named(chips[c], out.addr() + c * HALF, HALF) }?,
                front: AtomicU64::new(0),
            })
        };
        let sides = [side(0)?, side(1)?];
        let share = Self {
            pair: Mutex::new(pair),
            layers,
            numbers,
            bases,
            rows: Rows32::try_from(rows).map_err(other)?,
            out: Mutex::new(WaveHbm::try_from(out).map_err(other)?),
            sides,
            meeting: Mutex::new(([Phase::Away; 2], 0)),
            moved: Condvar::new(),
            joint: AtomicU64::new(0),
        };
        // An image's first runs in a process can go wrong: they happen here.
        for _ in 0..3 {
            share.submit(0)?.await?;
        }
        Ok(share)
    }

    fn submit(&self, layer: usize) -> io::Result<Pending> {
        let mut pair = self.pair.lock().map_err(other)?;
        let mut out = self.out.lock().map_err(other)?;
        let (mlp, bank) = &self.layers[layer];
        let joint = launch(share_experts32, (&mut *pair, &self.rows, mlp, &self.numbers, bank, &self.bases));
        Ok(pending(joint.output(&mut *out).submit()))
    }

    /// The rows `side` writes for a joint launch and those it reads after it.
    pub fn rows(&self, side: usize) -> io::Result<(Rows<Width>, Rows<Width>)> {
        let side = &self.sides[side];
        Ok((super::qwen4_arena::tensor(&side.x)?, super::qwen4_arena::tensor(&side.y)?))
    }

    /// Says what the chip `side` does next.
    pub fn enter(&self, side: usize, phase: Phase) {
        self.meeting.lock().unwrap_or_else(PoisonError::into_inner).0[side] = phase;
        self.moved.notify_all();
    }

    /// The round of a step both chips run together, once the other is ready for it too; `None` to step alone. With
    /// `patient` it waits for a step the other runs alone; it never waits for a prompt.
    pub fn meet(&self, side: usize, patient: bool) -> Option<u64> {
        let partner = 1 - side;
        let mut meeting = self.meeting.lock().unwrap_or_else(PoisonError::into_inner);
        meeting.0[side] = Phase::Ready;
        self.moved.notify_all();
        loop {
            // The other one found this side ready.
            if let Phase::Together(round) = meeting.0[side] {
                return Some(round);
            }
            let wait = match meeting.0[partner] {
                Phase::Ready => {
                    meeting.1 += 1;
                    let round = meeting.1;
                    meeting.0 = [Phase::Together(round); 2];
                    self.moved.notify_all();
                    return Some(round);
                }
                Phase::Between | Phase::Together(_) => true,
                Phase::Alone => patient,
                Phase::Away | Phase::Prompt => false,
            };
            if !wait {
                meeting.0[side] = Phase::Alone;
                return None;
            }
            meeting = self.moved.wait(meeting).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Submits `layer`'s joint launch, once both sides of the round submitted their fronts: the caller's goes in before
    /// this call, its back after. Without a round the launch goes in at once.
    pub fn layer(&self, turn: &Turn<'_>, layer: usize, work: &mut Vec<Pending>) -> io::Result<()> {
        let (mine, partner) = (&self.sides[turn.side], &self.sides[1 - turn.side]);
        let Some(round) = turn.round else {
            work.push(self.submit(layer)?);
            return Ok(());
        };
        let (done, gone) = (round << 8 | (layer as u64 + 1), round << 8 | GONE);
        mine.front.store(done, Ordering::Release);
        if turn.side == 0 {
            wait(partner, gone, || (done..gone).contains(&partner.front.load(Ordering::Acquire)))?;
            work.push(self.submit(layer)?);
            self.joint.store(done, Ordering::Release);
            Ok(())
        } else {
            wait(partner, gone, || self.joint.load(Ordering::Acquire) >= done)
        }
    }
}

/// Spins until `ready`; an error once `partner` left the round or nothing moved for a minute.
fn wait(partner: &Side, gone: u64, ready: impl Fn() -> bool) -> io::Result<()> {
    let start = Instant::now();
    let mut spins = 0u32;
    while !ready() {
        // The partner may have finished its part and left in between: look once more.
        if partner.front.load(Ordering::Acquire) == gone && !ready() {
            return Err(other("the other chip left a step both take"));
        }
        spins = spins.wrapping_add(1);
        if spins < 1000 {
            std::hint::spin_loop();
            continue;
        }
        std::thread::yield_now();
        if spins % 1000 == 0 && start.elapsed() > Duration::from_secs(60) {
            return Err(other("the other chip did not reach the step both take"));
        }
    }
    Ok(())
}

/// One side's step or prompts: with a round of [`Share::meet`], its one decode step runs its experts with the other chip.
pub struct Turn<'a> {
    share: &'a Share,
    side: usize,
    round: Option<u64>,
}

impl<'a> Turn<'a> {
    pub fn new(share: &'a Share, side: usize, round: Option<u64>) -> Self {
        Self { share, side, round }
    }

    /// Whether the experts run in joint launches.
    pub fn decodes(&self) -> bool {
        self.round.is_some() || alone()
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if let Some(round) = self.round {
            self.share.sides[self.side].front.store(round << 8 | GONE, Ordering::Release);
        }
    }
}

/// A layer's weights in the joint kernel's orders, from the checkpoint's bytes.
pub fn weights(read: impl Fn(&str) -> io::Result<Vec<u8>>, scales: [Vec<f32>; 3]) -> io::Result<Ordered> {
    let bits = |name: &str| -> io::Result<Vec<u16>> {
        Ok(read(name)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    };
    let [gate_scales, up_scales, down_scales] = &scales;
    order(&Raw {
        router: &bits("gate.weight")?,
        shared_gate: &bits("shared_expert.gate_proj.weight")?,
        shared_up: &bits("shared_expert.up_proj.weight")?,
        shared_down: &bits("shared_expert.down_proj.weight")?,
        shared_expert_gate: &bits("shared_expert_gate.weight")?,
        gate_scales,
        up_scales,
        down_scales,
    })
    .map_err(other)
}
