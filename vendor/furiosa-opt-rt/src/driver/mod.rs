//! The layer that touches the kernel driver and the device's memory.

use std::borrow::Cow;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Waker;
use std::time::{Duration, Instant};

use arrayvec::ArrayVec;
use furiosa_opt_ipc::{Launch, LaunchOption, Profile, Records, Staged, Status};

use crate::arch::rngd;
use crate::buffer::Ranges;
use crate::function::{Executable, Operand, Prepared};
use crate::{Error, Result, Topology};

mod boot;
pub(crate) mod chip;
pub(crate) mod cluster;
pub(crate) mod dma;
pub(crate) mod dram;
pub(crate) mod kernel;
pub(crate) mod link;
pub(crate) mod mailbox;

use chip::{Chip, Pdma};
use mailbox::{Mailbox, Sent};

/// The hardware one process reserved for a device.
pub(crate) struct Driver {
    /// One lock over every cluster's mailbox: a launch is admitted on all clusters or none, and its
    /// completion returns queue credit and SRAM together. Shared with the transfers, whose copies
    /// the clusters run too. Closed before the chips it runs on.
    pub(crate) mailboxes: Arc<Mutex<Vec<Mailbox>>>,
    /// Released after the clusters that run on it and before the chips it reserved.
    pub(crate) pdma: Option<Arc<Pdma>>,
    /// In rank order: a view's chip index is an index here.
    pub(crate) chips: Vec<Arc<Chip>>,
    pub(crate) dma: dma::DmaQueue,
    /// Set once a launch or transfer fails; shared with the transfers.
    pub(crate) poison: Arc<Poison>,
    pub(crate) topology: Topology,
    /// The device memory the open left free, which the device's allocator hands out.
    pub(crate) allocatable: Ranges,
    /// How long the host waits for a launch's answers: the kernel driver's IPC deadline.
    pub(crate) patience: Duration,
    /// Where this driver's clusters start among `mailboxes`: past zero only on a share of a later chip.
    pub(crate) first: usize,
    /// Counts the ordered owners of every device on these chips.
    pub(crate) owners: Arc<AtomicU64>,
    /// A bit for each share of this pair that is out, by rank, and the last for the whole.
    pub(crate) seats: AtomicU8,
    /// On a share: the pair it belongs to, released last.
    pub(crate) seat: Option<Seat>,
}

/// One share of a pair, given back when dropped.
pub(crate) struct Seat {
    pair: Arc<Driver>,
    bit: u8,
}

impl Seat {
    fn take(pair: &Arc<Driver>, bit: u32) -> Option<Self> {
        let bit = 1 << bit;
        let before = pair.seats.fetch_or(bit, Ordering::AcqRel);
        (before & bit == 0).then(|| Self {
            pair: Arc::clone(pair),
            bit,
        })
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.pair.seats.fetch_and(!self.bit, Ordering::AcqRel);
    }
}

impl Driver {
    /// Submits a prepared launch to every cluster, each recording `profile`; its ticket bounds how
    /// long answers may take.
    pub(crate) fn submit(
        &self,
        executable: &Executable,
        prepared: &Prepared<'_>,
        profile: Option<Profile>,
    ) -> Result<Option<Ticket>> {
        let mut mailboxes = self.mailboxes.lock().unwrap();
        if let Some(error) = self.poison.get() {
            return Err(error.clone());
        }
        if !prepared.belongs_to(&executable.device) {
            return Err(Error::ForeignBuffer);
        }
        let mut args = [0; furiosa_opt_ipc::MAX_SUBMISSION_WORDS];
        let clusters = mailboxes.len();
        let mut submissions = ArrayVec::<_, MAX_CLUSTERS>::new();
        let clusters = clusters.saturating_sub(self.first).min(self.topology.clusters());
        for (cluster, mailbox) in mailboxes.iter_mut().skip(self.first).take(clusters).enumerate() {
            let window = self.chip(cluster).base - DRAM_BASE;
            let args = prepared.encode(window, cluster, &mut args);
            let Some(submission) = mailbox
                .prepare(&Launch {
                    args,
                    executable: Staged {
                        addr: DRAM_BASE + window + executable.staging.addr() as u64,
                        len: executable.staging.len() as u64,
                        token: executable.token,
                    },
                    options: profile.map(LaunchOption::Record).into_iter().collect(),
                })
                .map_err(|why| Error::Device(format!("rank {cluster}: {why}")))?
            else {
                return Ok(None);
            };
            submissions.push(submission);
        }
        let reservation = executable.device.allocator.reserve(executable.sram_end)?;
        // Send together so frame writes and queue waits do not separate cluster starts.
        let mut sent = submissions.into_iter().map(|submission| submission.send());
        Ok(Some(Ticket {
            ids: std::array::from_fn(|_| sent.next()),
            replies: (0..clusters).map(|_| Records::new()).collect(),
            deadline: Instant::now() + self.patience,
            reservation: Some(reservation),
        }))
    }

    /// Advances `ticket`; once every cluster answered, releases its SRAM and returns what they
    /// replied. The caller retains possibly active memory after a failure.
    pub(crate) fn poll(&self, ticket: &mut Ticket) -> Result<Option<Replies>> {
        let mut mailboxes = self.mailboxes.lock().unwrap();
        if let Some(error) = self.poison.get() {
            return Err(error.clone());
        }
        let done = self.answers(&mut mailboxes, ticket).inspect_err(|error| {
            self.poison.set(error.clone());
        })?;
        Ok(done.then(|| {
            ticket.reservation = None;
            std::mem::take(&mut ticket.replies)
        }))
    }

    /// Writes every cluster's words for `operands`, one cluster after another.
    pub(crate) fn encode(&self, operands: &[Operand], words: &mut [u64]) {
        let clusters = self.topology.clusters();
        for (cluster, words) in words.chunks_mut(operands.len()).take(clusters).enumerate() {
            Operand::encode(operands, self.chip(cluster).base - DRAM_BASE, cluster, words);
        }
    }

    /// Each cluster's DMA segments for the dma-buf `fd`, in cluster order.
    pub(crate) fn register(&self, fd: RawFd) -> Result<Vec<Vec<rngd::dma::Segment>>> {
        let pdma = self.pdma()?;
        let mailboxes = self.mailboxes.lock().unwrap();
        (mailboxes.iter().skip(self.first).take(self.topology.clusters()).enumerate())
            .map(|(cluster, mailbox)| {
                let (rank, column) = self.place(cluster);
                mailbox
                    .cluster()
                    .register(fd, pdma.channels(rank + self.first / self.columns(), column, self.columns()))
            })
            .collect()
    }

    /// Closes every cluster, which stops its task code.
    pub(crate) fn stop(&self) {
        // The shares of a pair share its clusters, which close with the last of them.
        if self.seat.is_none() {
            self.mailboxes.lock().unwrap().clear();
        }
    }

    /// A driver of `ranks` of this pair's chips: all of them, over the first `kept` bytes of each, or one, over the rest.
    /// Each share is out once at a time.
    pub(crate) fn share(self: &Arc<Self>, ranks: std::ops::Range<usize>, kept: usize, worker: Waker) -> Result<Self> {
        let whole = ranks.len() == self.chips.len();
        let seat = Seat::take(self, if whole { u8::MAX.count_ones() - 1 } else { ranks.start as u32 })
            .ok_or(Error::Reserved(self.chips[ranks.start].index))?;
        let chips = self.chips[ranks.clone()].to_vec();
        let dma = dma::DmaQueue::open(chips.iter().map(|chip| chip.index), Arc::clone(&self.mailboxes), worker)?;
        let Ranges { dram, shared_end, .. } = self.allocatable.clone();
        let split = dram.start + kept;
        if split >= dram.end {
            return Err(Error::Invalid(format!("a pair cannot keep {kept} bytes of {}", dram.len())));
        }
        Ok(Self {
            poison: Arc::clone(dma.poison()),
            dma,
            mailboxes: Arc::clone(&self.mailboxes),
            pdma: self.pdma.clone(),
            topology: Topology {
                chips: chips.len() as u8,
                ..self.topology
            },
            chips,
            allocatable: if whole {
                Ranges::new(dram.start..split, shared_end)
            } else {
                Ranges::new(split..dram.end, dram.end)
            },
            patience: self.patience,
            first: ranks.start * self.columns(),
            owners: Arc::clone(&self.owners),
            seats: Default::default(),
            seat: Some(seat),
        })
    }

    /// What a cluster of this driver must be handed for an `executable` of its topology: a cluster picks its code by its
    /// number on the pair, so a later chip's image names the code under those numbers too.
    pub(crate) fn image<'a>(&self, executable: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        if self.first == 0 {
            return Ok(Cow::Borrowed(executable));
        }
        renumbered(executable, self.first / self.columns() + 1).map(Cow::Owned)
    }

    /// The firmware's DMA, or [`Error::Unsupported`] without it.
    pub(crate) fn pdma(&self) -> Result<&Pdma> {
        self.pdma
            .as_deref()
            .ok_or_else(|| Error::Unsupported(NO_FIRMWARE_DMA.into()))
    }

    fn answers(&self, mailboxes: &mut [Mailbox], ticket: &mut Ticket) -> Result<bool> {
        let timed_out = Instant::now() >= ticket.deadline;
        for (cluster, mailbox) in mailboxes.iter_mut().skip(self.first).take(self.topology.clusters()).enumerate() {
            let Some(sent) = ticket.ids[cluster] else { continue };
            let answer = mailbox
                .receive(sent)
                .map_err(|why| Error::Device(format!("rank {cluster}: {why}")))?;
            let Some(answer) = answer else {
                if timed_out {
                    return Err(Error::Device(format!(
                        "rank {cluster} left request {} unanswered for {}s",
                        sent.id(),
                        self.patience.as_secs()
                    )));
                }
                continue;
            };
            ticket.ids[cluster] = None;
            match answer {
                Ok(records) => ticket.replies[cluster] = records,
                // Firmware without PDMA channels fails the DMA a task issues with this bare status.
                Err(failure) if failure.status == Status::Internal as i32 && self.pdma.is_none() => {
                    return Err(Error::Unsupported(NO_FIRMWARE_DMA.into()));
                }
                Err(failure) => return Err(mailbox::refused::<Launch<'_>>(cluster, &failure)),
            }
        }
        Ok(ticket.ids.iter().all(Option::is_none))
    }

    /// The chip cluster `cluster` runs on.
    fn chip(&self, cluster: usize) -> &Chip {
        &self.chips[self.place(cluster).0]
    }

    /// The rank of the chip cluster `cluster` runs on, and its column there.
    fn place(&self, cluster: usize) -> (usize, usize) {
        (cluster / self.columns(), cluster % self.columns())
    }

    /// Clusters per chip.
    fn columns(&self) -> usize {
        Topology {
            chips: 1,
            ..self.topology
        }
        .clusters()
    }
}

/// `executable` with its clusters' code listed `times` times over, in the format of `furiosa_opt_abi::executable`.
fn renumbered(executable: &[u8], times: usize) -> Result<Vec<u8>> {
    use furiosa_opt_abi::executable::{ALIGNMENT, Executable};
    const HEADER: usize = 16;
    const ENTRY: usize = 16;
    let invalid = |_| Error::Invalid("the image's executable cannot be read".into());
    let parsed = Executable::parse(executable).map_err(invalid)?;
    let clusters = parsed.clusters();
    let codes = (0..clusters)
        .map(|cluster| Ok(parsed.code(cluster).map_err(invalid)?.collect::<Vec<_>>()))
        .collect::<Result<Vec<_>>>()?;
    let count = parsed.chunks() * clusters * times;
    let mut bytes = Vec::with_capacity(executable.len() * times);
    bytes.extend_from_slice(b"FOE1");
    bytes.extend_from_slice(&(HEADER as u16).to_le_bytes());
    bytes.extend_from_slice(&(ENTRY as u16).to_le_bytes());
    bytes.extend_from_slice(&(parsed.chunks() as u32).to_le_bytes());
    bytes.extend_from_slice(&((clusters * times) as u32).to_le_bytes());
    bytes.resize(HEADER + count * ENTRY, 0);
    let mut at = HEADER;
    for chunk in 0..parsed.chunks() {
        for cluster in 0..clusters * times {
            let part = &codes[cluster % clusters][chunk];
            bytes.resize(bytes.len().next_multiple_of(ALIGNMENT), 0);
            let start = bytes.len() as u64;
            bytes.extend_from_slice(&executable[part.code.clone()]);
            bytes[at..at + 8].copy_from_slice(&start.to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&(part.code.len() as u32).to_le_bytes());
            bytes[at + 12..at + 16].copy_from_slice(&(part.entry as u32).to_le_bytes());
            at += ENTRY;
        }
    }
    bytes.resize(bytes.len().next_multiple_of(ALIGNMENT), 0);
    Executable::parse(&bytes).map_err(invalid)?;
    Ok(bytes)
}

/// One submitted launch: the request id every cluster answers it under, what the clusters that
/// answered replied, and the SRAM its temporaries hold until every cluster answered.
pub(crate) struct Ticket {
    ids: [Option<Sent<Records>>; MAX_CLUSTERS],
    replies: Replies,
    deadline: Instant,
    reservation: Option<crate::buffer::Reservation>,
}

/// Every cluster's reply to one launch, in cluster order.
pub(crate) type Replies = ArrayVec<Records, MAX_CLUSTERS>;

/// The first failure that left the device unusable. A launch runs on every cluster together, so
/// once one fails the clusters' state and memory are unknown, and nothing short of reopening the
/// device recovers it: every later launch and transfer is refused with this error.
#[derive(Default)]
pub(crate) struct Poison(OnceLock<Error>);

impl Poison {
    pub(crate) fn get(&self) -> Option<&Error> {
        self.0.get()
    }

    /// Records `error` unless an earlier failure poisoned the device first; the one recorded.
    pub(crate) fn set(&self, error: Error) -> &Error {
        self.0.get_or_init(|| error)
    }
}

const DRAM_BASE: u64 = rngd::DEVICE_MEMORY.start;

/// Why mapping pinned memory, host operands and device code's DMA are refused when the kernel
/// driver reserves no PDMA channels for the firmware.
pub(crate) const NO_FIRMWARE_DMA: &str = "the kernel driver reserves no PDMA channels for the firmware (no NPU_PDMA_CAPS_RESERVE), \
     so device code cannot move host or peer memory";

/// Clusters one device has at most: every cluster of every chip.
const MAX_CLUSTERS: usize = Topology {
    chips: rngd::MAX_CHIPS,
    pes: rngd::PES,
}
.clusters();

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::function::Inline;
    use crate::memory::Kind;
    use furiosa_opt_ipc::Clock;

    use super::{Executable, Prepared};
    use crate::test::{chip, driver, mailbox};

    /// A later chip's image names each cluster's code and entry under its number on the pair too.
    #[test]
    fn renumbers_the_code_of_a_later_chip() {
        use furiosa_opt_abi::executable::Executable;
        let chunks = vec![vec![&b"abcd"[..], &b"efghijkl"[..]], vec![&b"mnop"[..], &b"qrst"[..]]];
        let mut bytes = Executable::encode(&chunks).unwrap();
        // The second cluster enters its first chunk at byte 4.
        bytes[16 + 16 + 12] = 4;
        let twice = super::renumbered(&bytes, 2).unwrap();
        let read = |bytes: &[u8], cluster| {
            let code = Executable::parse(bytes).unwrap().code(cluster).unwrap();
            code.map(|chunk| (bytes[chunk.code].to_vec(), chunk.entry)).collect::<Vec<_>>()
        };
        for cluster in 0..4 {
            assert_eq!(read(&twice, cluster), read(&bytes, cluster % 2));
        }
        assert_eq!(read(&twice, 3)[0].1, 4);
        assert!(super::renumbered(&bytes[..20], 2).is_err());
    }

    /// A launch is admitted on every cluster or on none.
    #[test]
    fn admission_commits_all_clusters_together() {
        let device = crate::test::device(&[0], 8);
        let executable = Executable {
            staging: Arc::new(device.alloc(Kind::Dram, 512).unwrap()),
            device: Arc::new(device),
            token: 9,
            sram_end: crate::arch::rngd::sram::WINDOW.end as usize,
        };
        let (first, _) = mailbox();
        let (mut second, file) = mailbox();
        let clock = second.prepare(&Clock).unwrap().unwrap().send();
        for _ in 1..crate::driver::mailbox::IN_FLIGHT {
            second.prepare(&Clock).unwrap().unwrap().send();
        }
        let driver = driver(vec![chip(0, 0)], 8, vec![first, second]);
        let prepared = Prepared::Inline(Inline::new(&executable.device, &[]).unwrap());
        let idle = || driver.mailboxes.lock().unwrap()[0].idle();
        assert!(driver.submit(&executable, &prepared, None).unwrap().is_none());
        assert!(idle());

        crate::test::respond(&file, &[(1, furiosa_opt_ipc::Answer(Ok(1_u64)))]);
        assert_eq!(driver.mailboxes.lock().unwrap()[1].receive(clock).unwrap(), Some(Ok(1)));
        let occupied = executable.device.alloc(Kind::Sram, 256).unwrap();
        assert!(driver.submit(&executable, &prepared, None).is_err());
        assert!(idle());
        drop(occupied);
        crate::test::without_allocations(|| driver.submit(&executable, &prepared, None).unwrap().unwrap());
    }
}
