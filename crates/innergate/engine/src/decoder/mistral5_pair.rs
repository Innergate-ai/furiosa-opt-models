//! Two chips as one (innergate, 2026-12-31): a device of both for the launches in which they exchange rows, and one of each
//! for all others, over the same memory and queues (`FURIOSA_PAIR`, see `vendor/furiosa-opt-rt`). Launches run in the order
//! they are submitted, whichever device they go through, so one thread submits all. A transfer waits for its own device's
//! launches only: what a joint launch wrote may be read once that launch was awaited.

use super::mistral5_layer::other;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, Placement};
use std::io;

pub(super) struct Pair {
    pub(super) joint: Device,
    pub(super) chips: [Device; 2],
}

impl Pair {
    /// The chips of `joint`, a device of the two that `FURIOSA_PAIR` names, and another handle of it.
    pub(super) fn open(joint: &Device) -> io::Result<Self> {
        let placement = joint.placement().clone();
        let numbers = placement.chips.clone();
        let [one, two] = numbers[..] else {
            return Err(io::Error::other(format!("{} chips, not a pair", numbers.len())));
        };
        let chip = |number| Device::new(Placement { chips: vec![number], pes: 0..8 }).map_err(other);
        let joint = furiosa_opt_rt::twin(|| Device::new(placement)).map_err(other)?;
        Ok(Self { chips: [chip(one)?, chip(two)?], joint })
    }
}

/// Memory that both kinds of launches reach: `len` bytes at one address of either chip.
pub(super) struct Both {
    /// Of the joint device; it owns the memory.
    pub(super) joint: HbmBuffer,
    /// Of either chip's.
    pub(super) sides: [HbmBuffer; 2],
}

impl Both {
    pub(super) fn new(pair: &mut Pair, len: usize) -> io::Result<Self> {
        let joint = HbmBuffer::alloc(&pair.joint, len).map_err(other)?;
        let address = joint.addr();
        // SAFETY: the memory lives as long as `joint`, beside which the sides are kept; one thread submits every launch.
        let side = |chip: &Device| unsafe { furiosa_opt_rt::at_address(address, || HbmBuffer::alloc(chip, len)) };
        let sides = [side(&pair.chips[0]).map_err(other)?, side(&pair.chips[1]).map_err(other)?];
        Ok(Self { joint, sides })
    }
}

/// `buffer`, of a joint device, as a launch's tensor on both chips.
pub(super) fn tensor<T>(buffer: &HbmBuffer) -> io::Result<T>
where
    T: TryFrom<HbmBuffer>,
    T::Error: std::fmt::Display,
{
    T::try_from(buffer.alias(..).map_err(other)?).map_err(|error| io::Error::other(error.to_string()))
}
