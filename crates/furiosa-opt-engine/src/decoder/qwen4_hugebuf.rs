//! Hugepage-backed host buffers for pdma staging. Measured 2026-12-20: pdma reads/writes from
//! `MAP_HUGETLB` memory run 30.8 GB/s to_host and 16.3 GB/s to_hbm, versus 1.85/4.6 GB/s from
//! ordinary `Vec<u8>` heap memory, because the per-page pinning cost of the pageable path
//! dominates. `HugeBuf` owns such a buffer and falls back to a plain `MAP_POPULATE` mmap, then to
//! a `Vec<u8>`, so callers never fail on a missing hugepage pool.

use std::ops::{Deref, DerefMut};

const HUGE: usize = 2 * 1024 * 1024;

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

const PROT_READ_WRITE: i32 = 1 | 2;
const MAP_PRIVATE_ANON_POPULATE: i32 = 0x02 | 0x20 | 0x8000;
const MAP_HUGETLB: i32 = 0x40000;

enum Storage {
    Mapped { ptr: *mut u8, len: usize, huge: bool },
    Heap(Vec<u8>),
}

/// Owns `len` bytes of host memory, preferably backed by 2 MiB hugepages. `QWEN4_HUGEBUF=0`
/// forces the `Vec<u8>` fallback. The kind used is logged to stderr once.
pub struct HugeBuf {
    storage: Storage,
    len: usize,
}

// SAFETY: the mapping is ordinary host memory reached only through `&mut [u8]` from `DerefMut`,
// so aliasing follows the same rules as `Vec<u8>`; the raw pointer itself is never handed out.
unsafe impl Send for HugeBuf {}
unsafe impl Sync for HugeBuf {}

impl HugeBuf {
    /// Allocates `len` zeroed bytes: hugepages first, then a populated anonymous mmap, then a Vec.
    pub fn new(len: usize) -> Self {
        if std::env::var_os("QWEN4_HUGEBUF").is_some_and(|value| value == "0") {
            return Self::log(Storage::Heap(vec![0; len]), len, false);
        }
        let rounded = len.next_multiple_of(HUGE);
        for huge in [true, false] {
            let flags = MAP_PRIVATE_ANON_POPULATE | if huge { MAP_HUGETLB } else { 0 };
            let ptr = unsafe { mmap(std::ptr::null_mut(), rounded, PROT_READ_WRITE, flags, -1, 0) };
            if ptr as isize != -1 {
                return Self::log(Storage::Mapped { ptr, len: rounded, huge }, len, huge);
            }
        }
        Self::log(Storage::Heap(vec![0; len]), len, false)
    }

    /// Whether the bytes are backed by 2 MiB hugepages.
    pub fn is_huge(&self) -> bool {
        matches!(self.storage, Storage::Mapped { huge: true, .. })
    }

    fn log(storage: Storage, len: usize, huge: bool) -> Self {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let kind = if huge {
                "2 MiB hugepages"
            } else if matches!(storage, Storage::Heap(_)) {
                "Vec fallback"
            } else {
                "plain mmap (MAP_POPULATE)"
            };
            eprintln!("qwen4 hugebuf: {kind} host staging for {len} bytes");
        }
        Self { storage, len }
    }
}

impl Deref for HugeBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.storage {
            Storage::Mapped { ptr, len, .. } => {
                // SAFETY: `ptr` names `len` bytes this buffer owns; `len` never exceeds it.
                unsafe { std::slice::from_raw_parts(*ptr, self.len) }
            }
            Storage::Heap(heap) => heap,
        }
    }
}

impl DerefMut for HugeBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.storage {
            Storage::Mapped { ptr, .. } => {
                // SAFETY: as in `Deref`, and `&mut self` is unique.
                unsafe { std::slice::from_raw_parts_mut(*ptr, self.len) }
            }
            Storage::Heap(heap) => heap,
        }
    }
}

impl Drop for HugeBuf {
    fn drop(&mut self) {
        if let Storage::Mapped { ptr, len, .. } = self.storage {
            // SAFETY: `ptr`/`len` came from one `mmap` and are unmapped exactly once, here.
            unsafe { munmap(ptr, len) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HugeBuf;

    #[test]
    fn write_read_back() {
        let mut buf = HugeBuf::new(3 * 1024 * 1024);
        assert_eq!(buf.len(), 3 * 1024 * 1024);
        for (at, byte) in buf.iter_mut().enumerate() {
            *byte = (at % 251) as u8;
        }
        assert!(buf.iter().enumerate().all(|(at, byte)| *byte == (at % 251) as u8));
    }
}