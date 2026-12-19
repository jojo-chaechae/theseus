//! Guest memory the host GPU reads in place, without a copy (VK_EXT_external_memory_host).
//!
//! Guest memory is host memory at the same address, so a draw can read its vertices and indices
//! where the guest wrote them. [`Imports`] imports each memory region of ordinary guest memory a
//! draw reads, cut at aligned windows of [`WINDOW`] bytes, and drops an import once the runtime
//! reports its pages unmapped or replaced. A draw reads such memory when the host GPU runs it, not
//! when it is recorded, so what the GPU itself writes to memory while work is queued (constant and
//! inline uploads, copies, all done on the CPU here) must not change memory that queued work still
//! reads: [`mark`] notes the pages queued work reads and [`read_in_flight`] says whether a write
//! has to wait for that work first.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vulkan::ash::vk;
use vulkan::{Gpu, HostBuffer};

/// Imports are made per aligned window of this many bytes.
const WINDOW: usize = 32 << 20;

unsafe extern "C" {
    fn gpu_host_seq() -> u64;
    fn gpu_host_changes(seq: *mut u64, out: *mut u64, max: i32) -> i32;
    fn gpu_host_region(addr: u64, lo: *mut u64, hi: *mut u64) -> i32;
    /// Makes mapped memory present before the GPU reads it (runtime/include/theseus/pal.h).
    fn pal_prefault(addr: *const u8, size: u64);
}

/// An import of the bytes from its key up to `hi`, or a record that they cannot be imported.
struct Import {
    hi: usize,
    buffer: Option<HostBuffer>,
}

pub struct Imports {
    gpu: Arc<Gpu>,
    align: Option<usize>,
    /// The runtime's mapping changes seen so far.
    seq: u64,
    /// By start address; imports do not overlap.
    imports: BTreeMap<usize, Import>,
    /// The import last found for each 1 MiB block (start, end, buffer; a null buffer for memory
    /// that cannot be imported), so draws, which read the same few regions over and over, skip the
    /// tree. Emptied whenever an import is dropped.
    recent: [(usize, usize, vk::Buffer); 64],
}

impl Imports {
    /// Imports of guest memory, unless the device cannot import host memory or
    /// THESEUS_NO_ZERO_COPY is set (everything is copied then).
    pub fn new(gpu: Arc<Gpu>) -> Imports {
        let align = HostBuffer::alignment(&gpu)
            .filter(|_| std::env::var_os("THESEUS_NO_ZERO_COPY").is_none())
            .map(|a| a as usize);
        // SAFETY: a plain read.
        let seq = unsafe { gpu_host_seq() };
        Imports { gpu, align, seq, imports: BTreeMap::new(), recent: [(0, 0, vk::Buffer::null()); 64] }
    }

    /// The buffer and offset that hold the `len` bytes at host address `host`, if they can be
    /// read in place. Imports dropped because their memory changed go to `retired`, to be kept
    /// until the GPU is done with what was recorded.
    pub fn get(&mut self, host: usize, len: usize, retired: &mut Vec<HostBuffer>) -> Option<(vk::Buffer, u64)> {
        let align = self.align?;
        if len == 0 {
            return None;
        }
        self.poll(retired);
        let slot = self.recent[(host >> 20) & 63];
        if slot.0 <= host && host < slot.1 {
            return (slot.2 != vk::Buffer::null() && host + len <= slot.1).then(|| (slot.2, (host - slot.0) as u64));
        }
        let found = self.imports.range(..=host).next_back().filter(|(_, i)| host < i.hi);
        let (lo, i) = match found {
            Some((&lo, i)) => (lo, i),
            None => {
                let (lo, i) = import(&self.gpu, host, align);
                // Never overlaps an existing import: those end at or before `host`, and the new
                // one ends at the next import's start at the latest, being cut at window bounds
                // and the region's, and imports never span a region boundary.
                let next = self.imports.range(host..).next().map_or(usize::MAX, |(&k, _)| k);
                let i = Import { hi: i.hi.min(next), ..i };
                (lo, &*self.imports.entry(lo).or_insert(i))
            }
        };
        self.recent[(host >> 20) & 63] = (lo, i.hi, i.buffer.as_ref().map_or(vk::Buffer::null(), |b| b.buffer));
        let b = i.buffer.as_ref()?;
        (host + len <= i.hi).then(|| (b.buffer, (host - lo) as u64))
    }

    /// Drops the imports over pages the runtime unmapped, replaced or mapped since the last poll.
    fn poll(&mut self, retired: &mut Vec<HostBuffer>) {
        // SAFETY: a plain read.
        if unsafe { gpu_host_seq() } == self.seq {
            return;
        }
        self.recent = [(0, 0, vk::Buffer::null()); 64];
        loop {
            let mut out = [0u64; 32];
            // SAFETY: room for 16 changes.
            let n = unsafe { gpu_host_changes(&mut self.seq, out.as_mut_ptr(), 16) };
            if n < 0 {
                // Changes were missed: none of the imports can be trusted.
                retired.extend(std::mem::take(&mut self.imports).into_values().filter_map(|i| i.buffer));
                continue;
            }
            if n == 0 {
                return;
            }
            for c in out[..2 * n as usize].chunks(2) {
                let (lo, hi) = (c[0] as usize, (c[0] + c[1]) as usize);
                let first = self.imports.range(..=lo).next_back().filter(|(_, i)| lo < i.hi).map_or(lo, |(&k, _)| k);
                let gone: Vec<usize> = self.imports.range(first..hi).map(|(&k, _)| k).collect();
                for k in gone {
                    retired.extend(self.imports.remove(&k).and_then(|i| i.buffer));
                }
            }
        }
    }
}

/// The import that starts at the returned address and holds `host`: the ordinary memory around
/// `host`, within the aligned window of [`WINDOW`] bytes that holds it.
fn import(gpu: &Arc<Gpu>, host: usize, align: usize) -> (usize, Import) {
    let page = host & !(align - 1);
    let none = (page, Import { hi: page + align, buffer: None });
    let (mut lo, mut hi) = (0u64, 0u64);
    // SAFETY: plain outputs.
    if unsafe { gpu_host_region(host as u64, &mut lo, &mut hi) } == 0 {
        return none;
    }
    let base = host & !(WINDOW - 1);
    let lo = (lo as usize).max(base).next_multiple_of(align);
    let hi = (hi as usize).min(base + WINDOW) & !(align - 1);
    if !(lo <= host && host < hi) {
        return none;
    }
    let usage = vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC;
    // SAFETY: guest memory the runtime has mapped. The GPU cannot fault pages in.
    unsafe { pal_prefault(lo as *const u8, (hi - lo) as u64) };
    // SAFETY: mapped guest memory; the import is dropped (and the buffer kept only until the GPU
    // is done with it) once the runtime reports the pages changed.
    match unsafe { HostBuffer::import(gpu, lo as *mut u8, (hi - lo) as u64, usage) } {
        Ok(b) => (lo, Import { hi, buffer: Some(b) }),
        Err(e) => {
            eprintln!("theseus: switch1: gpu: guest memory {lo:#x}..{hi:#x} is copied, not read in place: {e}");
            (lo, Import { hi, buffer: None })
        }
    }
}

/// The timeline value of the last queued work that reads each 4 KiB page in place. Pages 4 GiB
/// apart share an entry, which at worst makes a write wait for nothing.
static USED: [AtomicU64; 1 << 20] = [const { AtomicU64::new(0) }; 1 << 20];
/// The timeline value the host GPU is known to have reached.
static DONE: AtomicU64 = AtomicU64::new(0);

fn pages(host: usize, len: usize) -> impl Iterator<Item = &'static AtomicU64> {
    (host >> 12..=(host + len.max(1) - 1) >> 12).map(|p| &USED[p & ((1 << 20) - 1)])
}

/// Work that reaches timeline value `value` reads the `len` bytes at `host` in place.
/// Draws read the same vertex and index ranges over and over, so the ranges already marked with
/// `value` are remembered (by the render thread, the one caller) and skipped.
pub fn mark(host: usize, len: usize, value: u64) {
    thread_local! {
        static SEEN: std::cell::RefCell<[(usize, usize, u64); 256]> = const { std::cell::RefCell::new([(0, 0, 0); 256]) };
    }
    let slot = ((host >> 4) ^ (len << 7) ^ (host >> 13)) & 255;
    let fresh = SEEN.with_borrow_mut(|seen| {
        let e = &mut seen[slot];
        let fresh = *e != (host, len, value);
        *e = (host, len, value);
        fresh
    });
    if !fresh {
        return;
    }
    for p in pages(host, len) {
        if p.load(Relaxed) < value {
            p.fetch_max(value, Relaxed);
        }
    }
}

/// The host GPU reached timeline value `value`.
pub fn reached(value: u64) {
    DONE.fetch_max(value, Relaxed);
}

/// Whether queued work the host GPU has not finished reads any of the `len` bytes at `host` in
/// place.
pub fn read_in_flight(host: usize, len: usize) -> bool {
    let done = DONE.load(Relaxed);
    pages(host, len).any(|p| p.load(Relaxed) > done)
}
