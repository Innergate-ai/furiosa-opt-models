//! One device allocation that many tensors take aliased ranges of (innergate). The runtime's
//! allocator walks every live allocation on each new one, so thousands of small, long-lived tensors
//! (a sequence slot's states and rings) slow down every later upload and launch output.

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;

type Chip = m![1];

/// Where each range starts: the runtime's DRAM allocation alignment.
const ALIGNMENT: usize = 512;

pub struct Arena {
    backing: HbmBuffer,
    size: usize,
    used: usize,
}

impl Arena {
    /// `size` bytes of one new allocation.
    pub fn new(device: &mut Device, size: usize) -> io::Result<Self> {
        Ok(Self {
            backing: HbmBuffer::alloc(device, size).map_err(io::Error::other)?,
            size,
            used: 0,
        })
    }

    /// The next `bytes` of the backing.
    pub fn take(&mut self, bytes: usize) -> io::Result<HbmBuffer> {
        let len = bytes.next_multiple_of(ALIGNMENT);
        if self.used + len > self.size {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "the arena is full",
            ));
        }
        let at = self.used;
        self.used += len;
        self.backing.alias(at..at + bytes).map_err(io::Error::other)
    }

    /// `values` in the next range, as a tensor of mapping `A`.
    pub async fn put<D: MaterializableScalar, A: M>(
        &mut self,
        device: &mut Device,
        values: Vec<D>,
    ) -> io::Result<HbmTensor<D, Chip, A>> {
        if values.len() != A::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected {} values, not {}", A::SIZE, values.len()),
            ));
        }
        let mut tensor: HbmTensor<D, Chip, A> =
            HbmTensor::try_from(self.take(HbmTensor::<D, Chip, A>::size())?)
                .map_err(io::Error::other)?;
        (HostTensor::<D, A>::from_vec(values).to_hbm::<Chip, A>(&mut device.pdma))
            .output(&mut tensor)
            .await
            .map_err(io::Error::other)?;
        Ok(tensor)
    }
}

/// Device work submitted and not yet awaited.
pub type Pending = std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send>>;

/// `work`, submitted, as [`Pending`] work.
pub fn pending<T>(
    work: impl std::future::Future<Output = Result<T, furiosa_opt_std::Error>> + Send + 'static,
) -> Pending {
    Box::pin(async move { work.await.map(drop).map_err(io::Error::other) })
}

/// `buffer` as a tensor of mapping `A`, another owner of its bytes.
pub fn tensor<D: Scalar, A: M>(buffer: &HbmBuffer) -> io::Result<HbmTensor<D, Chip, A>> {
    HbmTensor::try_from(buffer.alias(..).map_err(io::Error::other)?).map_err(io::Error::other)
}

/// Awaits `pending`, then reads every buffer of `reads` as BF16 values in one transfer.
pub async fn finish(
    device: &mut Device,
    pending: Vec<Pending>,
    reads: &[&HbmBuffer],
) -> io::Result<Vec<Vec<bf16>>> {
    let t = std::time::Instant::now();
    for work in pending {
        work.await?;
    }
    super::qwen4_profile::record("chain.run", t);
    let t = std::time::Instant::now();
    let mut host: Vec<Vec<u8>> = reads
        .iter()
        .map(|buffer| vec![0u8; buffer.size()])
        .collect();
    {
        let pairs = (reads.iter().zip(host.iter_mut()))
            .map(|(buffer, bytes)| {
                buffer
                    .slice(0, ..)
                    .map(|slice| (slice, bytes.as_mut_slice()))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        device.pdma.to_host(pairs).await.map_err(io::Error::other)?;
    }
    super::qwen4_profile::record("chain.download", t);
    Ok(host
        .iter()
        .map(|row| {
            row.chunks(2)
                .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        })
        .collect())
}
