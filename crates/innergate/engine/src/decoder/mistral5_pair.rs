//! Two chips as one (innergate, 2026-12-31): a device of both for the launches in which they exchange rows, and one of each
//! for all others, over the same memory and queues (`FURIOSA_PAIR`, see `vendor/furiosa-opt-rt`). Launches run in the order
//! they are submitted, whichever device they go through. A transfer waits for its own device's
//! launches only: what a joint launch wrote may be read once that launch was awaited, or a later one of its own device.
//!
//! A thread feeds each chip: launches come so close that one for both kept them waiting. The two say to each other what
//! they must over a [`Link`], always in the same order, for both run the same blocks.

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

impl Pair {
    /// The two `chips` of `FURIOSA_PAIR`, the first of which is open already.
    pub(super) fn beside(first: &Device, chips: [u8; 2]) -> io::Result<Self> {
        let open = |chips: Vec<u8>| Device::new(Placement { chips, pes: 0..8 }).map_err(other);
        let own = furiosa_opt_rt::twin(|| Device::new(first.placement().clone())).map_err(other)?;
        Ok(Self { chips: [own, open(vec![chips[1]])?], joint: open(chips.to_vec())? })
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

/// What one chip's thread tells the other's.
enum Word {
    /// Everything a joint launch needs of this chip is submitted.
    Ready,
    /// The joint launch is submitted.
    Launched,
    /// A layer's picks, their weights, and which rows are filling.
    Picks(Vec<i32>, Vec<f32>, Vec<bool>),
}

/// One end of the talk between the chips' threads.
pub(super) struct Link {
    to: std::sync::mpsc::Sender<Word>,
    from: std::sync::mpsc::Receiver<Word>,
    /// Blocks whose state lies ready for the other chip, beside the words' order.
    posted: std::sync::mpsc::Sender<usize>,
    arrived: std::sync::mpsc::Receiver<usize>,
}

/// Spins: what comes is microseconds away, and a chip waits for it.
pub(super) fn heard<T>(from: &std::sync::mpsc::Receiver<T>) -> io::Result<T> {
    let started = std::time::Instant::now();
    let mut spins = 0u32;
    loop {
        match from.try_recv() {
            Ok(word) => return Ok(word),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(io::Error::other("the other chip's thread has ended"));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => (),
        }
        spins = spins.wrapping_add(1);
        if spins < 10_000 {
            std::hint::spin_loop();
            continue;
        }
        std::thread::yield_now();
        if spins % 1000 == 0 && started.elapsed().as_secs() > 60 {
            return Err(io::Error::other("the other chip's thread said nothing for a minute"));
        }
    }
}

impl Link {
    fn pair() -> [Self; 2] {
        let ((to_two, from_one), (to_one, from_two)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
        let ((post_two, have_one), (post_one, have_two)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
        [
            Self { to: to_two, from: from_two, posted: post_two, arrived: have_two },
            Self { to: to_one, from: from_one, posted: post_one, arrived: have_one },
        ]
    }

    fn say(&self, word: Word) -> io::Result<()> {
        self.to.send(word).map_err(|_| io::Error::other("the other chip's thread has ended"))
    }

    fn hear(&self) -> io::Result<Word> {
        heard(&self.from)
    }
}

/// A chip as its thread has it.
pub(super) struct Seat {
    /// 0 or 1.
    pub(super) side: usize,
    pub(super) chip: Device,
    /// The device of both, with the first thread.
    joint: Option<Device>,
    link: Link,
}

impl Pair {
    pub(super) fn seats(self) -> [Seat; 2] {
        let Self { joint, chips: [one, two] } = self;
        let [first, second] = Link::pair();
        [Seat { side: 0, chip: one, joint: Some(joint), link: first }, Seat { side: 1, chip: two, joint: None, link: second }]
    }
}

impl Seat {
    /// Runs `launch`, which submits a launch on both chips, once both threads came here: on the first one's thread.
    pub(super) async fn together(&mut self, launch: impl AsyncFnOnce(&mut Device) -> io::Result<()>) -> io::Result<()> {
        let wrong = || io::Error::other("the chips' threads are not at the same launch");
        match &mut self.joint {
            Some(joint) => {
                let Word::Ready = self.link.hear()? else { return Err(wrong()) };
                launch(joint).await?;
                self.link.say(Word::Launched)
            }
            None => {
                self.link.say(Word::Ready)?;
                let Word::Launched = self.link.hear()? else { return Err(wrong()) };
                Ok(())
            }
        }
    }

    /// Says that the state of `block` lies ready for the other chip.
    pub(super) fn post(&self, block: usize) -> io::Result<()> {
        self.link.posted.send(block).map_err(|_| io::Error::other("the other chip's thread has ended"))
    }

    /// Waits until the other chip's state of `block`, the next it posts, lies ready.
    pub(super) fn arrives(&self, block: usize) -> io::Result<()> {
        match heard(&self.link.arrived)? {
            other if other == block => Ok(()),
            other => Err(io::Error::other(format!("the other chip's state of block {other}, not of {block}"))),
        }
    }

    /// This chip's picks for the other's.
    #[allow(clippy::type_complexity)]
    pub(super) fn trade(&self, picks: Vec<i32>, weights: Vec<f32>, fill: Vec<bool>) -> io::Result<(Vec<i32>, Vec<f32>, Vec<bool>)> {
        self.link.say(Word::Picks(picks, weights, fill))?;
        match self.link.hear()? {
            Word::Picks(picks, weights, fill) => Ok((picks, weights, fill)),
            _ => Err(io::Error::other("the chips' threads are not at the same layer")),
        }
    }
}
