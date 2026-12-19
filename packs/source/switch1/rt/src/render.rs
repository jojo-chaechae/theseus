//! The GPU's rendering on the host's, through Vulkan. The command processor ([`crate::gpu`])
//! decodes the 3D engine's registers into [`Surface`]s and operations; this module does them.
//!
//! A surface the GPU renders to lives in a host image ([`Target`]), found by its guest memory's
//! host address. A new target starts with what guest memory holds; after the GPU writes it, guest
//! memory is out of date until something reads it through [`Renderer::flush`] (vi, to show a
//! frame). Writes to guest memory by the CPU or by copies after a target is made are not seen by
//! it, and depth buffers never go back to guest memory (docs/dev/debt.md).
//!
//! A draw ([`Draw`]) runs the translated vertex and pixel programs ([`switch1_gpu::shader`]) in a
//! pipeline made from the 3D state ([`crate::pipeline`]). What it reads from guest memory, its
//! constant buffers, vertices and indices, is copied into a stream buffer when it is recorded; a
//! copy is reused until the submission ends or the GPU writes over its source.
//!
//! A texture a draw samples is the target at its address, if the GPU rendered one there, through
//! a view with the texture header's format and swizzle. Otherwise it is a host image made from
//! guest memory ([`Texture`]), kept by its header and made again from memory when a hash of that
//! memory changes, checked once a guest submission (less often when unchanged) (docs/dev/debt.md).
//!
//! Work is recorded into a command buffer and submitted at the end of each submission, or when a
//! flush needs it done. Every target stays in the GENERAL layout. Draws to the same attachments
//! share one dynamic rendering; everything else is fenced off from the operation before by a full
//! memory barrier.

use crate::gpu::fatal;
use crate::perf;
use crate::pipeline::{self, Key, Pipelines};
use crate::textures;
use std::collections::HashMap as StdMap;

/// The renderer's maps, keyed by addresses and texture headers: hashed with a multiply and
/// rotate (as rustc's FxHasher) instead of SipHash, which took a few percent of the render thread.
pub(crate) type HashMap<K, V> = StdMap<K, V, std::hash::BuildHasherDefault<Fx>>;
type HashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<Fx>>;

#[derive(Default)]
pub(crate) struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
}

impl std::hash::Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (c, r) = bytes.as_chunks::<8>();
        for w in c {
            self.add(u64::from_le_bytes(*w));
        }
        if !r.is_empty() {
            let mut w = [0u8; 8];
            w[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.add(x as u64);
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // The low bits of a product depend only on the low bits of its factors (addresses are
        // page aligned); the table indexes with them.
        self.0.rotate_left(26)
    }
}
use crate::ops::depth_format;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use switch1_gpu::shader::{self, AttribType, Options, Shader, Stage};
use switch1_gpu::texture::{self as tex, Tic, Tsc};
use vulkan::ash::vk;
use vulkan::{Buffer, Gpu, Image, ImageInfo, View};

pub(crate) use crate::ops::{
    ColorClear, DepthClear, Dispatch, Done, Draw, Kind, Layout, Surface, color_format, read_words,
};

/// A surface the GPU renders to and its host image.
/// How many pooled buffers and images to keep.
/// Whether an environment variable is set, read once per call site (these are asked in hot paths).
macro_rules! env_flag {
    ($name:literal) => {{
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

/// Bytes of transfer buffers each pool keeps. Breath of the Wild returns about 120 small compute
/// readbacks a frame (each at least 64 KiB), so a limit by count freed and remade most of them.
#[cfg(feature = "host")]
const BUFFER_POOL: u64 = 256 << 20;
#[cfg(not(feature = "host"))]
const BUFFER_POOL: u64 = 32 << 20;
#[cfg(feature = "host")]
const IMAGE_POOL: (usize, u64) = (96, u64::MAX);
/// The game makes about 50 transient color targets a frame (some 450 KiB each); fewer kept
/// images had most of them remade, at a direct memory mapping and unmapping each.
#[cfg(not(feature = "host"))]
const IMAGE_POOL: (usize, u64) = (256, 96 << 20);
/// Draws recorded before sending a command buffer to the queue.
const SPLIT: u32 = 300;

/// Draws per command buffer; `split` beside the image overrides it while tuning.
fn split_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        #[cfg(not(feature = "host"))]
        {
            use std::ffi::{CStr, c_char};
            unsafe extern "C" {
                fn beside_image(out: *mut c_char, size: usize, name: *const c_char);
            }
            let mut out = [0 as c_char; 4096];
            // SAFETY: the buffer's size is passed; the name is a C string.
            unsafe { beside_image(out.as_mut_ptr(), out.len(), c"split".as_ptr()) };
            // SAFETY: beside_image wrote a terminated string.
            let path = unsafe { CStr::from_ptr(out.as_ptr()) }.to_string_lossy().into_owned();
            if let Ok(v) = std::fs::read_to_string(&path).unwrap_or_default().trim().parse::<u32>() {
                return v.max(1);
            }
        }
        SPLIT
    })
}

/// Keep the most recently returned images, up to `limit` images and bytes in all. Otherwise
/// unused sizes from loading can occupy the whole pool and every image returned during gameplay
/// gets dropped.
fn trim_images(pool: &mut Vec<Image>, (count, bytes): (usize, u64)) {
    let mut total = 0;
    let keep = pool.iter().rev().take(count).take_while(|i| {
        total += i.bytes;
        total <= bytes
    });
    let drop = pool.len() - keep.count();
    pool.drain(..drop);
}

/// Keep the most recently returned buffers, up to `limit` bytes in all.
fn trim_buffers(pool: &mut Vec<Buffer>, limit: u64) {
    let mut total = 0;
    let keep = pool.iter().rev().take_while(|b| {
        total += b.size;
        total <= limit
    });
    let drop = pool.len() - keep.count();
    pool.drain(..drop);
}

/// A staging (or readback) buffer of at least `need` bytes: a pooled one, or a new one rounded up
/// to a power of two so that it fits similar later requests.
fn pooled(pool: &mut Vec<Buffer>, gpu: &Arc<Gpu>, need: u64, readback: bool) -> Buffer {
    if let Some(i) = pool.iter().rposition(|b| b.size >= need && b.size <= need.max(1 << 16) * 2) {
        return pool.remove(i);
    }
    let size = need.next_power_of_two().max(1 << 16);
    perf::add(&perf::DEVICE_SITES[usize::from(!readback)], 1);
    let b = if readback {
        Buffer::readback(gpu, size, vk::BufferUsageFlags::TRANSFER_DST)
    } else {
        Buffer::new(gpu, size, vk::BufferUsageFlags::TRANSFER_SRC)
    };
    b.unwrap_or_else(|e| fatal(e))
}

/// A color target's pixels being copied to a buffer, to be written to guest memory once the
/// submission `slot` is done.
struct Pending {
    surface: Surface,
    host: usize,
    size: usize,
    buf: Buffer,
    slot: usize,
}

struct Target {
    surface: Surface,
    /// The host address of its guest memory, and the memory's size.
    host: usize,
    size: usize,
    image: Image,
    /// The image holds what the GPU wrote and guest memory does not have yet.
    newer: bool,
    /// Changes with each write by the GPU ([`write_count`]).
    version: u64,
}

/// A unique version for each target write, texture upload or level copy.
fn write_count() -> u64 {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A texture header describes the memory of target `s` (`bpp` bytes per pixel), or the top left
/// of it: a block-linear surface's rows are as wide in GOBs with the same block height.
fn inside(s: &Surface, bpp: u32, tic: &Tic) -> bool {
    let fits = tic.width <= s.width && tic.height <= s.height;
    match (s.layout, tic.layout) {
        (Layout::Block(bh), tex::Layout::Block { width: 0, height, depth: 0 }) => {
            fits && bh == height && (s.width * bpp).div_ceil(64) == (tic.width * bpp).div_ceil(64)
        }
        (Layout::Pitch(p), tex::Layout::Pitch(q)) => fits && p == q,
        _ => false,
    }
}

/// A copy of the top left of a target, for a texture of a size the target is not: its image,
/// and the target (host address) and version it is a copy of.
struct Part {
    image: Image,
    host: usize,
    version: u64,
}

/// A texture made from guest memory: its image, the guest memory (host address and size) and
/// that memory's hash when it was copied, and the submission it was last checked in.
struct Texture {
    registration: u64,
    /// Changes on guest uploads and on each level copied from a target.
    version: u64,
    image: Image,
    host: usize,
    size: usize,
    hash: u64,
    checked: u64,
    /// The write scan ([`Renderer::last_write`]) the hash follows.
    seen: u64,
    /// Last ordinary view known to have no target or outstanding GPU write over any level.
    direct: Option<(u64, vk::ImageViewType, vk::ImageView)>,
    /// How many checks in a row found it unchanged: the longer, the less often it is checked.
    stable: u64,
    /// Levels (and layers, as indexes into the level list) holding a copy of a target: its host
    /// address and version.
    copied: HashMap<usize, (usize, u64)>,
    /// A check is with the [`Hasher`], or its hash came back and is not looked at yet.
    queued: bool,
    answer: Option<u64>,
}

/// Hashes textures that are due for a check on a thread of its own, where nothing tells which
/// memory was written (no write watch): the render thread only compares the hash it gets back,
/// at a later draw, and hashes again itself when it differs. Hashing took a twentieth of the
/// render thread on the PS4.
type Hashed = std::sync::Arc<std::sync::Mutex<Vec<([u32; 8], u64)>>>;

struct Hasher {
    jobs: Option<std::sync::mpsc::Sender<([u32; 8], usize, usize)>>,
    done: Hashed,
}

impl Hasher {
    fn new() -> Hasher {
        let (jobs, rx) = std::sync::mpsc::channel::<([u32; 8], usize, usize)>();
        let done = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
        let out = done.clone();
        // A small stack: hashing needs little, and the console refuses a default-sized
        // thread once the title's own threads are up (thread spawn failed with EAGAIN
        // under a second title but not the reference game). Without a thread at all,
        // hash inline: the answers are the same, only later.
        let spawned =
            std::thread::Builder::new().name("gpu texture hash".into()).stack_size(512 * 1024).spawn(move || {
                for (key, host, size) in rx {
                    let h = tex::hash(Renderer::mem(host, size));
                    out.lock().unwrap_or_else(|e| e.into_inner()).push((key, h));
                }
            });
        let jobs = match spawned {
            Ok(_) => Some(jobs),
            Err(e) => {
                eprintln!("theseus: switch1: gpu: texture hash thread unavailable ({e}), hashing inline");
                None
            }
        };
        Hasher { jobs, done }
    }

    fn queue(&self, key: [u32; 8], host: usize, size: usize) {
        let queued = self.jobs.as_ref().is_some_and(|jobs| jobs.send((key, host, size)).is_ok());
        if !queued {
            let h = tex::hash(Renderer::mem(host, size));
            self.done.lock().unwrap_or_else(|e| e.into_inner()).push((key, h));
        }
    }
}

/// A depth copy and the transfer buffer used to refresh it on the same queue.
struct CompareCopy {
    image: Image,
    buffer: Buffer,
    version: u64,
    color: Vec<vk::BufferImageCopy>,
    depth: Vec<vk::BufferImageCopy>,
}

/// What waits for the host GPU: each entry runs once the timeline reaches its value, in order.
/// The renderer adds to it; the completion thread ([`Completion::run`]) takes from it.
pub struct Completion {
    queue: Mutex<VecDeque<(u64, Done)>>,
    added: Condvar,
    gpu: Arc<Gpu>,
    timeline: vk::Semaphore,
}

impl Completion {
    /// The completion thread's loop: waits for the oldest entry's work, then `retire`s with the
    /// renderer `with` gives.
    pub fn run(&self, with: impl Fn(&mut dyn FnMut(&mut Renderer))) -> ! {
        loop {
            let want = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                while q.is_empty() {
                    q = self.added.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                q.front().unwrap().0
            };
            let sems = [self.timeline];
            let values = [want];
            let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values);
            // SAFETY: a timeline semaphore of the device; a host wait may come before the signal
            // is submitted (the renderer submits the work an entry follows by the end of the guest
            // submission that queued it).
            let tw = perf::start();
            match unsafe { self.gpu.device.wait_semaphores(&info, 10_000_000_000) } {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => fatal(format!("the host GPU has not reached submission {want} in 10 s")),
                Err(e) => fatal(format!("vkWaitSemaphores: {e}")),
            }
            perf::since(&perf::GPU_WAIT_NS, tw);
            with(&mut |r| r.retire());
        }
    }
}

/// Command buffers, their shared fence, and what must live until it signals: buffers and
/// images, stream buffers (filled up to `cursor`, chunk and offset) and descriptor pools.
struct Slot {
    cmd: vk::CommandBuffer,
    /// Earlier command buffers in the same slot, all covered by its final fence.
    sent: Vec<vk::CommandBuffer>,
    fence: vk::Fence,
    /// The timeline value its last submission signals.
    value: u64,
    keep: Vec<Buffer>,
    /// Imports of guest memory dropped while the slot was recorded.
    imports: Vec<vulkan::HostBuffer>,
    /// Pooled staging buffers and dropped targets' images in use until the slot is done.
    stage: Vec<Buffer>,
    dead: Vec<Image>,
    images: Vec<Image>,
    streams: Vec<Buffer>,
    cursor: (usize, u64),
    pools: Vec<vk::DescriptorPool>,
    /// Sets all use the same layout. Rewrite the active bindings after the fence signals.
    sets: Vec<vk::DescriptorSet>,
    next_set: usize,
}

/// A stream buffer's size; what is larger gets a buffer of its own.
#[cfg(feature = "host")]
const CHUNK: u64 = 16 << 20;
#[cfg(not(feature = "host"))]
const CHUNK: u64 = 4 << 20;
/// Alignment of what goes into a stream buffer (the most a device may ask for storage buffers).
const ALIGN: u64 = 256;
/// Descriptor sets per pool.
const SETS: u32 = 256;

/// The offsets in a shader's descriptor update template refer to this layout.
/// Only the bindings the shader reads have entries.
#[derive(Default, Clone, Copy)]
struct Bindings {
    buffers: [vk::DescriptorBufferInfo; shader::CBUFS as usize],
    storage: [vk::DescriptorBufferInfo; pipeline::STORAGE as usize],
    images: [vk::DescriptorImageInfo; pipeline::TEXTURES as usize],
}

impl Bindings {
    /// The entries a program of `cbufs` (a mask), `storage` and `textures` reads, as words in
    /// `out`: two sets written from the same words are the same.
    fn used(&self, cbufs: u32, storage: usize, textures: usize, out: &mut Vec<u64>) {
        use vk::Handle;
        out.clear();
        let buffer =
            |out: &mut Vec<u64>, b: &vk::DescriptorBufferInfo| out.extend([b.buffer.as_raw(), b.offset, b.range]);
        for n in (0..shader::CBUFS as usize).filter(|n| cbufs >> n & 1 != 0) {
            buffer(out, &self.buffers[n]);
        }
        for b in &self.storage[..storage] {
            buffer(out, b);
        }
        for i in &self.images[..textures] {
            out.extend([i.sampler.as_raw(), i.image_view.as_raw()]);
        }
    }

    fn template(gpu: &Gpu, layout: vk::DescriptorSetLayout, shader: &Shader) -> Option<vk::DescriptorUpdateTemplate> {
        use std::mem::{offset_of, size_of};
        let mut entries = vec![];
        let mut add = |binding, ty, offset| {
            entries.push(
                vk::DescriptorUpdateTemplateEntry::default()
                    .dst_binding(binding)
                    .descriptor_count(1)
                    .descriptor_type(ty)
                    .offset(offset),
            );
        };
        for n in 0..shader::CBUFS {
            if shader.cbufs >> n & 1 != 0 {
                add(
                    n,
                    vk::DescriptorType::STORAGE_BUFFER,
                    offset_of!(Self, buffers) + n as usize * size_of::<vk::DescriptorBufferInfo>(),
                );
            }
        }
        if shader.textures.len() > pipeline::TEXTURES as usize {
            fatal(format!("a program samples {} textures", shader.textures.len()));
        }
        for n in 0..shader.textures.len() {
            add(
                shader::CBUFS + n as u32,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                offset_of!(Self, images) + n * size_of::<vk::DescriptorImageInfo>(),
            );
        }
        for n in 0..shader.storage.len() {
            add(
                shader::CBUFS + pipeline::TEXTURES + n as u32,
                vk::DescriptorType::STORAGE_BUFFER,
                offset_of!(Self, storage) + n * size_of::<vk::DescriptorBufferInfo>(),
            );
        }
        if entries.is_empty() {
            return None;
        }
        let info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_set_layout(layout)
            .descriptor_update_entries(&entries);
        // SAFETY: each entry describes one binding in the shared layout.
        Some(check(
            unsafe { gpu.device.create_descriptor_update_template(&info, None) },
            "vkCreateDescriptorUpdateTemplate",
        ))
    }

    fn image(&mut self, n: usize, (image_view, sampler): (vk::ImageView, vk::Sampler)) {
        self.images[n] = vk::DescriptorImageInfo { sampler, image_view, image_layout: vk::ImageLayout::GENERAL };
    }
}

/// A translated program and what it was made from.
struct Compiled {
    stage: Stage,
    template: Option<vk::DescriptorUpdateTemplate>,
    opts: Options,
    code: Vec<u8>,
    module: vk::ShaderModule,
    shader: Shader,
    /// The [`Renderer::code_stamp`] it was last found unchanged in guest memory at.
    checked: u64,
}

/// The attachments of an open dynamic rendering: color views, depth view, render area.
#[derive(PartialEq)]
struct Pass {
    pipeline: Option<vk::Pipeline>,
    /// The descriptor sets bound for the graphics stages.
    sets: Option<[vk::DescriptorSet; 2]>,
    stencil: Option<[u32; 16]>,
    raster: Option<[u32; 17]>,
    depth_state: Option<[u32; 11]>,
    colors: Vec<vk::ImageView>,
    depth: Option<(vk::ImageView, vk::ImageAspectFlags)>,
    area: (u32, u32),
}

/// What a compute launch's program wrote: a storage buffer's copy in the stream (valid once the
/// slot is done) and the guest memory it was copied from, as it was then.
struct Writeback {
    slot: usize,
    host: usize,
    /// The program's copy (stream memory is write-combined: slow to read) and where it is copied
    /// to once the program is done, in memory the CPU reads fast.
    src: (vk::Buffer, u64),
    back: Option<Buffer>,
    /// A later launch of the same submission wrote the copy again: `back` is copied anew.
    again: bool,
    before: Vec<u8>,
}

/// Indices read in place: host address, bytes and restart index.
type IndexKey = (usize, usize, Option<u32>);

/// Guest memory copied into the submission's stream. Writes stamp each 64 KiB
/// page they touch. Pages 4 GiB apart share a stamp, which only costs a recopy.
struct Uploads {
    entries: HashMap<(usize, usize), (u64, (vk::Buffer, u64))>,
    /// The index range of indices read in place (host, bytes, restart index): instanced meshes
    /// draw the same indices many times in a submission.
    ranges: HashMap<IndexKey, (u64, (u32, u32))>,
    generation: u64,
    written: Box<[u64]>,
}

impl Default for Uploads {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            ranges: HashMap::default(),
            generation: 0,
            written: vec![0; 65536].into_boxed_slice(),
        }
    }
}

impl Uploads {
    fn get(&self, host: usize, len: usize) -> Option<(vk::Buffer, u64)> {
        let &(generation, binding) = self.entries.get(&(host, len))?;
        self.current(generation, host, len).then_some(binding)
    }

    fn range(&self, host: usize, len: usize, restart: Option<u32>) -> Option<(u32, u32)> {
        let &(generation, range) = self.ranges.get(&(host, len, restart))?;
        self.current(generation, host, len).then_some(range)
    }

    /// Whether nothing was written over `len` bytes at `host` since `generation`.
    fn current(&self, generation: u64, host: usize, len: usize) -> bool {
        generation == self.generation || WritePages::pages(host, len).all(|p| self.written[p & 0xffff] <= generation)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.ranges.clear();
    }

    fn invalidate(&mut self, host: usize, len: usize) {
        if self.entries.is_empty() && self.ranges.is_empty() || len == 0 {
            return;
        }
        self.generation += 1;
        for page in WritePages::pages(host, len).take(self.written.len()) {
            self.written[page & 0xffff] = self.generation;
        }
    }
}

#[test]
fn upload_invalidation_checks_the_last_page() {
    let mut uploads = Uploads::default();
    let binding = (vk::Buffer::null(), 4);
    uploads.entries.insert((65535, 2), (0, binding));
    uploads.invalidate(131072, 4);
    assert_eq!(uploads.get(65535, 2), Some(binding));
    assert_eq!(uploads.get(65535, 1), None);
    uploads.invalidate(65536, 1);
    assert_eq!(uploads.get(65535, 2), None);
    uploads.entries.insert((65535, 2), (uploads.generation, binding));
    assert_eq!(uploads.get(65535, 2), Some(binding));
}

/// Coarse rejection for the outstanding GPU writes: how many cover each 64 KiB page,
/// aliased every 4 GiB. A hit always goes through the exact range checks.
struct WritePages(Box<[u32; 65536]>, u64);

impl WritePages {
    fn pages(host: usize, len: usize) -> std::ops::RangeInclusive<usize> {
        host >> 16..=(host + len.saturating_sub(1)) >> 16
    }

    fn insert(&mut self, host: usize, len: usize) {
        self.1 += 1;
        for p in Self::pages(host, len) {
            self.0[p % self.0.len()] += 1;
        }
    }

    fn remove(&mut self, host: usize, len: usize) {
        self.1 += 1;
        for p in Self::pages(host, len) {
            self.0[p % self.0.len()] -= 1;
        }
    }

    fn overlaps(&self, host: usize, len: usize) -> bool {
        Self::pages(host, len).any(|p| self.0[p % self.0.len()] != 0)
    }
}

/// Ranges sorted by start, with the greatest end so far: an overlap check is a binary search.
#[derive(Default)]
struct Spans {
    starts: Vec<usize>,
    ends: Vec<usize>,
    /// Each range's own end and its index in the list it was built from.
    own: Vec<(usize, usize)>,
}

impl Spans {
    /// From (start, end) ranges in list order.
    fn build(&mut self, v: impl Iterator<Item = (usize, usize)>) {
        let mut v: Vec<_> = v.enumerate().map(|(i, (s, e))| (s, e, i)).collect();
        v.sort_unstable();
        self.starts.clear();
        self.ends.clear();
        self.own.clear();
        let mut end = 0;
        for (s, e, i) in v {
            end = end.max(e);
            self.starts.push(s);
            self.ends.push(end);
            self.own.push((e, i));
        }
    }

    fn overlaps(&self, host: usize, len: usize) -> bool {
        let k = self.starts.partition_point(|&s| s < host + len);
        k > 0 && self.ends[k - 1] > host
    }

    /// The greatest list index of a range overlapping `len` bytes at `host`.
    fn last(&self, host: usize, len: usize) -> Option<usize> {
        let mut k = self.starts.partition_point(|&s| s < host + len);
        let mut last = None;
        while k > 0 && self.ends[k - 1] > host {
            k -= 1;
            let (end, i) = self.own[k];
            if end > host {
                last = last.max(Some(i));
            }
        }
        last
    }
}

/// The outstanding GPU writes as [`Spans`], for the [`WritePages`] generation and recording
/// slot they were built at.
#[derive(Default)]
struct WriteSpans {
    key: Option<(u64, usize)>,
    pending: Spans,
    writebacks: Spans,
    /// Writebacks of earlier submissions.
    earlier: Spans,
}

/// A view of a whole target, of a copy of part of one, or of a guest texture. Recheck the address
/// mapping and the original texture's hash deadline even if the pool entries match.
#[derive(Clone)]
struct DirectView {
    host: usize,
    size: usize,
    until: u64,
    /// The targets (host address and version) the view was made from or over, which must not
    /// have been written since: a copy of part of one or of each layer, or the targets over a
    /// guest texture.
    sources: Box<[(usize, u64)]>,
}

/// A resolved ordinary texture and sampler. The guest may rewrite either pool entry
/// without changing the handle, so compare both entries before reusing the pair.
#[derive(Clone)]
struct Sample {
    registrations: [u64; 2],
    header: [u32; 8],
    sampler: [u32; 8],
    kind: shader::TextureKind,
    depth: bool,
    address: u64,
    direct: DirectView,
    generation: u64,
    /// The GPU page table's generation when made: while it holds, `address` still maps to
    /// `direct.host`.
    maps: u64,
    pair: (vk::ImageView, vk::Sampler),
}

/// Where a texture header or sampler pool is in guest memory, kept while
/// the GPU page table is unchanged: GPU address, page table generation, host address, and bytes
/// mapped in one piece from there.
#[derive(Clone, Copy, Default)]
struct Pinned {
    va: u64,
    maps: u64,
    host: usize,
    len: u64,
}

impl Pinned {
    /// The `N` words at `offset` from `va`, translating `want` bytes again if the last
    /// translation does not hold them.
    fn words<const N: usize>(&mut self, va: u64, maps: u64, offset: u64, want: u64) -> [u32; N] {
        let end = offset + 4 * N as u64;
        if self.va != va || self.maps != maps || end > self.len {
            let len = crate::gpu::mapped(va, want.max(end));
            if len < end {
                return read_words::<N>(va + offset);
            }
            *self = Pinned { va, maps, host: crate::gpu::translate(va, len) as usize, len };
        }
        // SAFETY: mapped guest memory, held still while the page table is; words may be unaligned.
        unsafe { std::ptr::read_unaligned((self.host + offset as usize) as *const [u32; N]) }
    }
}

/// The last draw's attachments as `draw_inner` found them, reused while its surfaces, the GPU
/// page table and the targets ([`Renderer::targets_changed`]) are the same. Every color target
/// is still `newer` then; the depth target's version is renewed per draw.
#[derive(Default)]
struct Attachments {
    surfaces: Vec<Option<Surface>>,
    depth_surface: Option<Surface>,
    changed: u64,
    maps: u64,
    colors: Vec<(vk::ImageView, vk::Format, Kind)>,
    depth: Option<(usize, (vk::ImageView, vk::Format, vk::ImageAspectFlags))>,
    area: (u32, u32),
    drawing: Vec<usize>,
}

/// Reuse the backing storage while rebuilding draw state. Cleared before each draw,
/// including after an early return. Only a cache miss copies the key into Pipelines.
/// The blend registers: per-target masks (0x3e4, 0x680-0x687), enables (0x4d8-0x4df), the
/// shared (0x4cf-0x4d7) and per-target (0x4b9, 0x780-0x7bf) equations.
const BLEND_REGS: [u64; 4] =
    crate::ops::reg_groups(&[(0x3e4, 0x3e4), (0x4b9, 0x4b9), (0x4cf, 0x4df), (0x680, 0x687), (0x780, 0x7bf)]);
/// The vertex attribute formats.
const ATTRIB_REGS: [u64; 4] = crate::ops::reg_groups(&[(0x458, 0x477)]);

/// Values derived from registers, kept while no draw writes those registers.
#[derive(Default)]
struct DrawMemo {
    /// The vertex attribute types.
    attribs: Option<[AttribType; 32]>,
    /// The blend states (in the scratch's `blends` and the key) and the formats and kinds of the
    /// attachments they were made for.
    blends: Option<Vec<(vk::Format, Kind)>>,
    /// The last pipeline and its key.
    pipeline: Option<(Key, vk::Pipeline)>,
}

#[derive(Default)]
struct DrawScratch {
    colors: Vec<(vk::ImageView, vk::Format, Kind)>,
    streams: Vec<Option<usize>>,
    extent: Vec<u64>,
    buffers: Vec<vk::Buffer>,
    offsets: Vec<u64>,
    strides: Vec<u64>,
    blends: Vec<vk::PipelineColorBlendAttachmentState>,
    key: Key,
    /// The stages' descriptors. Not cleared: a draw writes each one its programs read.
    bindings: Box<[Bindings; 2]>,
}

#[cfg(not(feature = "host"))]
struct DirectSwapchain {
    loader: vulkan::ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: (u32, u32),
    upload: Option<Image>,
}

pub struct Renderer {
    /// Taken for the length of a draw (a placeholder would be built and dropped each time).
    scratch: Option<Box<DrawScratch>>,
    gpu: Arc<Gpu>,
    #[cfg(not(feature = "host"))]
    swapchain: Option<DirectSwapchain>,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    /// Signalled with the count of submissions so far as each completes.
    timeline: vk::Semaphore,
    submitted: u64,
    completion: Arc<Completion>,
    current: usize,
    recording: bool,
    targets: HashMap<usize, Target>,
    /// Disjoint host ranges in address order, for textures spanning several targets.
    target_ranges: Vec<(usize, usize)>,
    pipelines: Pipelines,
    shaders: Vec<Compiled>,
    /// Programs by address.
    programs: HashMap<u64, Vec<usize>>,
    /// Compiled or AOT-cached shader store and miss fallback policy.
    binaries: crate::shader_cache::Cache,
    /// Programs that failed to translate, by address, stage and options.
    bad_programs: HashMap<u64, Vec<(Stage, Options)>>,
    uploads: Uploads,
    /// Guest memory read in place.
    imports: crate::host::Imports,
    /// The 64 KiB pages of host memory some texture covers: a write elsewhere needs no scan of
    /// the textures.
    texture_pages: HashSet<usize>,
    /// The last write scan that found a write in each 64 KiB block, and the scan count.
    block_writes: HashMap<usize, u64>,
    write_scans: u64,
    pass: Option<Pass>,
    /// Zeros, for attributes that read no vertex buffer.
    zero: Buffer,
    /// Textures by header, samplers by entry.
    textures: HashMap<[u32; 8], Texture>,
    hasher: Option<Hasher>,
    samples: Box<[Option<Sample>]>,
    /// The texture header and sampler pools.
    pinned: [Pinned; 2],
    mappings: crate::gpu::Mappings,
    parts: HashMap<[u32; 8], Part>,
    /// Depth copies of color textures sampled with depth comparison, by texture header.
    compare_copies: HashMap<[u32; 8], CompareCopy>,
    /// Buffers and target images to reuse: allocating is slow.
    stage_pool: Vec<Buffer>,
    read_pool: Vec<Buffer>,
    /// Writebacks of dropped targets, oldest first.
    pending: Vec<Pending>,
    write_pages: WritePages,
    spans: std::cell::RefCell<WriteSpans>,
    /// Storage buffers compute programs wrote, to be written to guest memory when done.
    writebacks: Vec<Writeback>,
    spare: Vec<Image>,
    /// Split command buffers whose slot's fence has signalled, shared by all slots. Each one
    /// holds the driver's whole command memory (4 MiB on the PS4), so one list for every slot
    /// keeps their number at what is in flight, not at each slot's worst frame.
    spare_cmds: Vec<vk::CommandBuffer>,
    samplers: HashMap<[u32; 8], vk::Sampler>,
    /// Submissions so far.
    epoch: u64,
    /// Programs found unchanged at the same stamp need no second comparison: it moves on with
    /// each guest submission (the CPU may have written) and each write of the GPU's over a
    /// program compared since (`code_pages`).
    code_stamp: u64,
    /// By descriptor update template: the entries last written with it, the set, and the
    /// submission it was recorded in.
    last_sets: HashMap<u64, (Vec<u64>, vk::DescriptorSet, u64)>,
    /// What the last draw derived from registers no draw wrote since, to reuse
    /// ([`Draw::changed`]).
    memo: DrawMemo,
    /// The words of the set being looked up ([`Bindings::used`]).
    set_words: Vec<u64>,
    /// The stamp each 64 KiB page (aliased every 4 GiB) last had a program compared in.
    code_pages: Box<[u64; 65536]>,
    /// The 64 KiB pages (aliased every 4 GiB) the command stream or a copy back ever wrote
    /// ([`written`](Self::written)): constant buffers there are copied, not read in place.
    stream_pages: Box<[bool; 65536]>,
    /// Changes whenever a new target or GPU write could overlap a cached texture view.
    hazards: u64,
    /// The host ranges of the latest changes of `hazards` (its value after, start, end), oldest
    /// first: a cached view none of them overlap is still good.
    hazard_log: Vec<(u64, usize, usize)>,
    /// Draws so far, and the draws whose color targets are written out after them
    /// (`THESEUS_DUMP_DRAWS`).
    draws: u64,
    /// Draws recorded since the last submission.
    since_submit: u32,
    dump: Option<(std::path::PathBuf, std::ops::Range<u64>)>,
    /// `THESEUS_DUMP_SECS=<first>-<last>` writes the draws of those seconds after start instead.
    dump_secs: Option<std::ops::Range<u64>>,
    /// Host addresses of the colour targets the draw being recorded renders to.
    drawing: Vec<usize>,
    /// Changes whenever a target is made, dropped or written back, which is what keeps the last
    /// draw's attachments ([`Attachments`]) current.
    targets_changed: u64,
    attachments: Option<Box<Attachments>>,
    started: std::time::Instant,
}

// Used with its lock held, by one thread at a time.
unsafe impl Send for Renderer {}

fn check<T>(r: Result<T, vk::Result>, what: &str) -> T {
    r.unwrap_or_else(|e| fatal(format!("{what}: {e}")))
}

/// Whether no change since `hazards` was `generation` overlaps `size` bytes at `host`.
fn range_unchanged(log: &[(u64, usize, usize)], hazards: u64, generation: u64, host: usize, size: usize) -> bool {
    if generation == hazards {
        return true;
    }
    if log.first().is_none_or(|&(g, ..)| g > generation + 1) {
        return false;
    }
    let end = host + size.max(1);
    log.iter().rev().take_while(|&&(g, ..)| g > generation).all(|&(_, lo, hi)| hi <= host || end <= lo)
}

#[test]
fn replaced_copy_invalidates_old_host_even_after_mapping_returns() {
    let log = [(2, 100, 101), (3, 200, 201)];
    assert!(!range_unchanged(&log, 3, 1, 100, 1));
    assert!(range_unchanged(&log, 3, 2, 100, 1));
    assert!(range_unchanged(&log, 3, 1, 101, 99));
    assert!(!range_unchanged(&log, 3, 0, 101, 99));
}

fn overlaps(ranges: &[(usize, usize)], host: usize, size: usize) -> &[(usize, usize)] {
    let start = ranges.partition_point(|&(_, end)| end <= host);
    let rest = &ranges[start..];
    &rest[..rest.partition_point(|&(lo, _)| lo < host + size)]
}

#[test]
fn target_range_boundaries() {
    let ranges = [(1, 4), (4, 8), (10, 20)];
    assert_eq!(overlaps(&ranges, 4, 4), &ranges[1..2]);
    assert_eq!(overlaps(&ranges, 3, 8), &ranges);
    assert!(overlaps(&ranges, 8, 2).is_empty());
    assert!(overlaps(&ranges, 20, 1).is_empty());
}

impl Renderer {
    pub fn new(gpu: Arc<Gpu>) -> Renderer {
        let d = &gpu.device;
        // SAFETY: valid device and create infos.
        let (pool, slots) = unsafe {
            let pool = check(
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                ),
                "vkCreateCommandPool",
            );
            let cmds = check(
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(6),
                ),
                "vkAllocateCommandBuffers",
            );
            let slots = cmds
                .into_iter()
                .map(|cmd| Slot {
                    cmd,
                    sent: vec![],
                    fence: check(
                        d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None),
                        "vkCreateFence",
                    ),
                    value: 0,
                    keep: vec![],
                    imports: vec![],
                    stage: vec![],
                    dead: vec![],
                    images: vec![],
                    streams: vec![],
                    cursor: (0, 0),
                    pools: vec![],
                    sets: vec![],
                    next_set: 0,
                })
                .collect();
            (pool, slots)
        };
        let mut zero = Buffer::new(&gpu, 64, vk::BufferUsageFlags::VERTEX_BUFFER).unwrap_or_else(|e| fatal(e));
        zero.bytes().fill(0);
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: valid create info.
        let timeline = check(
            unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) },
            "vkCreateSemaphore",
        );
        let completion = Arc::new(Completion {
            queue: Mutex::new(VecDeque::new()),
            added: Condvar::new(),
            gpu: gpu.clone(),
            timeline,
        });
        let imports = crate::host::Imports::new(gpu.clone());
        Renderer {
            timeline,
            submitted: 0,
            completion,
            scratch: None,
            pipelines: Pipelines::new(&gpu),
            #[cfg(not(feature = "host"))]
            swapchain: None,
            gpu,
            pool,
            slots,
            current: 0,
            recording: false,
            targets: HashMap::default(),
            target_ranges: vec![],
            shaders: vec![],
            programs: HashMap::default(),
            binaries: Default::default(),
            bad_programs: Default::default(),
            uploads: Uploads::default(),
            imports,
            texture_pages: Default::default(),
            block_writes: Default::default(),
            write_scans: 0,
            pass: None,
            zero,
            samples: vec![None; 16384].into_boxed_slice(),
            pinned: [Pinned::default(); 2],
            mappings: crate::gpu::Mappings::default(),
            textures: HashMap::default(),
            hasher: None,
            parts: HashMap::default(),
            compare_copies: HashMap::default(),
            stage_pool: vec![],
            read_pool: vec![],
            write_pages: WritePages(Box::new([0; 65536]), 0),
            spans: Default::default(),
            pending: vec![],
            writebacks: vec![],
            spare: vec![],
            samplers: HashMap::default(),
            epoch: 1,
            code_stamp: 1,
            last_sets: HashMap::default(),
            memo: DrawMemo::default(),
            set_words: vec![],
            code_pages: vec![0; 65536].into_boxed_slice().try_into().unwrap(),
            stream_pages: vec![false; 65536].into_boxed_slice().try_into().unwrap(),
            hazards: 0,
            hazard_log: Vec::new(),
            draws: 0,
            since_submit: 0,
            spare_cmds: vec![],
            dump: dump_draws(),
            drawing: vec![],
            targets_changed: 0,
            attachments: None,
            dump_secs: std::env::var("THESEUS_DUMP_SECS").ok().and_then(|v| {
                let (a, b) = v.split_once('-')?;
                Some(a.parse().ok()?..b.parse::<u64>().ok()? + 1)
            }),
            started: std::time::Instant::now(),
        }
    }

    /// The command buffer being recorded, begun if it was not, outside dynamic rendering.
    fn cmd(&mut self) -> vk::CommandBuffer {
        self.end_pass();
        self.begin()
    }

    /// Ends the open dynamic rendering, if there is one.
    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            // SAFETY: recording, inside the rendering begun by `draw`.
            unsafe { self.gpu.device.cmd_end_rendering(self.slots[self.current].cmd) };
        }
    }

    /// The command buffer being recorded, begun if it was not.
    fn begin(&mut self) -> vk::CommandBuffer {
        if !self.recording {
            let (slot, fence) = (self.current, self.slots[self.current].fence);
            let t = perf::start();
            // SAFETY: the slot's last submission is waited for before its buffer is reused.
            unsafe { check(self.gpu.device.wait_for_fences(&[fence], true, u64::MAX), "vkWaitForFences") };
            perf::since(&perf::SLOT_WAITS_NS, t);
            // What compute programs wrote is in the slot's buffers, which are reused now.
            self.apply_writebacks(|w| w.slot == slot);
        }
        let d = &self.gpu.device;
        let s = &mut self.slots[self.current];
        if !self.recording {
            // SAFETY: the slot's last submission was waited for above.
            unsafe {
                self.spare_cmds.append(&mut s.sent);
                s.keep.clear();
                s.imports.clear();
                self.stage_pool.append(&mut s.stage);
                trim_buffers(&mut self.stage_pool, BUFFER_POOL);
                self.spare.append(&mut s.dead);
                trim_images(&mut self.spare, IMAGE_POOL);
                s.images.clear();
                s.cursor = (0, 0);
                s.next_set = 0;
                check(d.reset_fences(&[s.fence]), "vkResetFences");
                check(
                    d.begin_command_buffer(
                        s.cmd,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    ),
                    "vkBeginCommandBuffer",
                );
            }
            self.recording = true;
            // What the slot's last submission copied out is in its buffers now.
            let slot = self.current;
            self.apply(|p| p.slot == slot);
        }
        self.slots[self.current].cmd
    }

    /// Writes the pending writebacks `f` selects to guest memory, which must be done on the GPU.
    fn apply(&mut self, f: impl Fn(&Pending) -> bool) {
        if self.pending.is_empty() {
            return;
        }
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending).into_iter().partition(|p| f(p));
        self.pending = later;
        for p in &now {
            self.write_pages.remove(p.host, p.size);
        }
        for mut p in now {
            perf::add(&perf::WRITEBACKS, 1);
            let rows = p.surface.width as usize * p.surface.bpp() as usize * p.surface.height as usize;
            // Memory under targets holding what the GPU wrote keeps what it has: every target
            // over a pending writeback was made after it, so what the target writes back later is
            // newer, and a reader that skipped this writeback (`settle_texture`) relied on that.
            // Transient targets are reused frame after frame, so usually newer targets cover all
            // of it and nothing is written.
            if self.newer_covers(p.host, p.host + p.size) {
                self.read_pool.push(p.buf);
                trim_buffers(&mut self.read_pool, BUFFER_POOL);
                continue;
            }
            let kept: Vec<(usize, Vec<u8>)> = overlaps(&self.target_ranges, p.host, p.size)
                .iter()
                .filter(|(a, _)| self.targets[a].newer)
                .map(|&(a, b)| {
                    let (lo, hi) = (a.max(p.host), b.min(p.host + p.size));
                    (lo, Self::mem(lo, hi - lo).to_vec())
                })
                .collect();
            let tw = perf::start();
            p.surface.write(&p.buf.bytes()[..rows], Self::mem(p.host, p.size));
            perf::since(&perf::WRITEBACK_NS, tw);
            for (lo, bytes) in kept {
                Self::mem(lo, bytes.len()).copy_from_slice(&bytes);
            }
            // A texture read before over memory a draw could not need yet is read again.
            self.written(p.host, p.size);
            self.read_pool.push(p.buf);
            trim_buffers(&mut self.read_pool, BUFFER_POOL);
        }
    }

    /// Writes what the compute programs wrote (in the buffers of the submissions `f` selects,
    /// which must be done) to guest memory: the words that differ from what the program started
    /// with, so memory the CPU changed meanwhile stays.
    fn apply_writebacks(&mut self, f: impl Fn(&Writeback) -> bool) {
        if self.writebacks.is_empty() {
            return;
        }
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.writebacks).into_iter().partition(|w| f(w));
        self.writebacks = later;
        for w in &now {
            self.write_pages.remove(w.host, w.before.len());
        }
        for w in now {
            let len = w.before.len();
            let Some(mut back) = w.back else { continue };
            let after = &back.bytes()[..len];
            let mem = Self::mem(w.host, len);
            let mut changed = false;
            // Blocks that are equal compare as one; the words of the others one by one.
            const BLOCK: usize = 4096;
            for start in (0..len).step_by(BLOCK) {
                let end = (start + BLOCK).min(len);
                if after[start..end] == w.before[start..end] {
                    continue;
                }
                let mut i = start;
                while i < end {
                    if after[i..i + 4] == w.before[i..i + 4] {
                        i += 4;
                        continue;
                    }
                    let first = i;
                    while i < end && after[i..i + 4] != w.before[i..i + 4] {
                        i += 4;
                    }
                    mem[first..i].copy_from_slice(&after[first..i]);
                    changed = true;
                }
            }
            if changed {
                self.written(w.host, len);
            }
            self.read_pool.push(back);
            trim_buffers(&mut self.read_pool, BUFFER_POOL);
        }
    }

    /// Makes guest memory current over `size` bytes at `host` for a reader of it.
    #[track_caller]
    pub fn settle(&mut self, host: usize, size: usize) {
        if !self.write_pages.overlaps(host, size) {
            return;
        }
        if env_flag!("THESEUS_TRACE_SETTLE") {
            let wait = self.pending.iter().any(|p| p.host < host + size && host < p.host + p.size);
            let wb = self.writebacks.iter().any(|w| w.host < host + size && host < w.host + w.before.len());
            if wait || wb {
                eprintln!(
                    "[settle] {} pending {wait} writeback {wb} size {size:#x} at {host:#x}",
                    std::panic::Location::caller()
                );
                for p in self.pending.iter().filter(|p| p.host < host + size && host < p.host + p.size) {
                    eprintln!(
                        "[settle]   pending {}x{} fmt {:#x} at {:#x} size {:#x} slot {} current {}",
                        p.surface.width, p.surface.height, p.surface.format, p.host, p.size, p.slot, self.current
                    );
                }
            }
        }
        let (pending, written) = {
            let s = self.spans();
            (s.pending.overlaps(host, size), s.writebacks.overlaps(host, size))
        };
        if pending {
            perf::add(&perf::WHY[0], 1);
            self.finish();
        } else if written {
            perf::add(&perf::WHY[1], 1);
            self.finish();
        }
    }

    /// `settle` for a texture read, which takes what targets holding what the GPU wrote cover
    /// from those targets, not from memory: a pending writeback under them is not waited for
    /// (`apply` leaves that memory alone when it lands).
    #[track_caller]
    fn settle_texture(&mut self, host: usize, size: usize) {
        if !self.write_pages.overlaps(host, size) {
            return;
        }
        let hidden = |p: &Pending| {
            let (lo, hi) = (p.host.max(host), (p.host + p.size).min(host + size));
            lo >= hi || self.newer_covers(lo, hi)
        };
        if self.pending.iter().all(hidden)
            && !self.writebacks.iter().any(|w| w.host < host + size && host < w.host + w.before.len())
        {
            return;
        }
        self.settle(host, size);
    }

    /// Orders everything recorded before against everything after.
    fn barrier(&mut self) {
        perf::add(&perf::BARRIERS, 1);
        let c = self.cmd();
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let b = vk::MemoryBarrier::default().src_access_mask(all).dst_access_mask(all);
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        // SAFETY: recording.
        unsafe { self.gpu.device.cmd_pipeline_barrier(c, stage, stage, vk::DependencyFlags::empty(), &[b], &[], &[]) };
    }

    /// Ends a guest submission. Guest memory can only change under a texture between the guest's
    /// submissions (it waits for the GPU's fence before it reuses what the GPU reads), so a texture
    /// is checked for changes once per epoch, not at each submission to the host GPU (a
    /// settle or flush makes one of those in the middle of a guest's).
    pub fn end_guest_submission(&mut self) {
        if let Some(h) = &self.hasher {
            for (key, hash) in std::mem::take(&mut *h.done.lock().unwrap_or_else(|e| e.into_inner())) {
                if let Some(t) = self.textures.get_mut(&key) {
                    (t.queued, t.answer) = (false, Some(hash));
                }
            }
        }
        self.epoch += 1;
        self.code_stamp += 1;
        self.submit();
    }

    /// Submits what was recorded.
    pub fn submit(&mut self) {
        perf::add(&perf::SUBMITS, 1);
        self.uploads.clear();
        self.since_submit = 0;
        if !self.recording {
            return;
        }
        self.submitted += 1;
        self.slots[self.current].value = self.submitted;
        self.send(self.slots[self.current].fence);
        self.recording = false;
        self.current = (self.current + 1) % self.slots.len();
    }

    /// Ends and submits the command buffer being recorded; the last one of a slot (with its
    /// fence) signals the timeline with the slot's value.
    fn send(&mut self, fence: vk::Fence) {
        self.end_pass();
        let cmd = self.slots[self.current].cmd;
        // SAFETY: the buffer is recording. Only the last send signals the slot's fence.
        unsafe { check(self.gpu.device.end_command_buffer(cmd), "vkEndCommandBuffer") };
        let cmds = [cmd];
        let (sems, values) = ([self.timeline], [self.slots[self.current].value]);
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let mut info = vk::SubmitInfo::default().command_buffers(&cmds);
        if fence != vk::Fence::null() {
            info = info.signal_semaphores(&sems).push_next(&mut timeline);
        }
        self.gpu.submit(&[info], fence).unwrap_or_else(|e| fatal(e));
    }

    /// The queue the completion thread serves ([`Completion::run`]).
    pub fn completion(&self) -> Arc<Completion> {
        self.completion.clone()
    }

    /// Whether what the guest sees of the GPU's progress has to wait for the host GPU: compute
    /// programs' writes are on their way to guest memory, or something waits already (which
    /// keeps the order).
    fn deferring(&self) -> bool {
        !self.writebacks.is_empty() || !self.completion.queue.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Queues `d` to run once the work recorded so far is done, if it has to wait
    /// ([`Self::deferring`]); otherwise hands it back to run now.
    pub fn later(&mut self, d: Done) -> Option<Done> {
        if !self.deferring() {
            return Some(d);
        }
        // What is being recorded is submitted by the end of the guest submission at the latest.
        let want = self.submitted + self.recording as u64;
        self.completion.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back((want, d));
        self.completion.added.notify_one();
        None
    }

    /// Writes what compute programs of finished submissions wrote to guest memory, then runs what
    /// waited for them.
    pub fn retire(&mut self) {
        // SAFETY: a timeline semaphore of the device.
        let done =
            check(unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }, "vkGetSemaphoreCounterValue");
        crate::host::reached(done);
        let (current, recording) = (self.current, self.recording);
        let finished: Vec<bool> =
            self.slots.iter().enumerate().map(|(i, s)| (i != current || !recording) && s.value <= done).collect();
        self.apply_writebacks(|w| finished[w.slot]);
        loop {
            let d = {
                let mut q = self.completion.queue.lock().unwrap_or_else(|e| e.into_inner());
                match q.front() {
                    Some(&(want, _)) if want <= done => q.pop_front().unwrap().1,
                    _ => break,
                }
            };
            d.run();
        }
    }

    /// Waits for all recorded work and runs everything that waited for it, for a reader that
    /// needs it now (a semaphore acquire).
    pub fn drain(&mut self) {
        perf::add(&perf::WHY[2], 1);
        self.finish();
        self.retire();
    }

    /// Start GPU work without recycling stream uploads or compute results used by later draws.
    /// The final fence covers all earlier submissions on the same queue.
    fn split(&mut self) {
        if !self.recording {
            return;
        }
        self.send(vk::Fence::null());
        perf::add(&perf::SUBMITS, 1);
        self.since_submit = 0;
        let s = &mut self.slots[self.current];
        s.sent.push(s.cmd);
        let d = &self.gpu.device;
        // SAFETY: spare buffers were returned after their slot's fence signalled. The pool
        // permits individual resets, including the implicit reset at begin.
        unsafe {
            s.cmd = self.spare_cmds.pop().unwrap_or_else(|| {
                check(
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
                    ),
                    "vkAllocateCommandBuffers",
                )[0]
            });
            check(
                d.begin_command_buffer(
                    s.cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
                "vkBeginCommandBuffer",
            );
        }
    }

    /// Submits what was recorded and waits for all of it.
    fn finish(&mut self) {
        let t = perf::start();
        self.finish_inner();
        perf::add(&perf::FINISHES, 1);
        perf::since(&perf::FINISH_NS, t);
    }

    fn finish_inner(&mut self) {
        self.submit();
        let fences: Vec<_> = self.slots.iter().map(|s| s.fence).collect();
        let tf = perf::start();
        // SAFETY: valid fences.
        unsafe { check(self.gpu.device.wait_for_fences(&fences, true, u64::MAX), "vkWaitForFences") };
        perf::since(&perf::FENCE_WAIT_NS, tf);
        crate::host::reached(self.submitted);
        self.apply(|_| true);
        self.apply_writebacks(|_| true);
    }

    /// The host memory of `size` bytes at `host`.
    fn mem(host: usize, size: usize) -> &'static mut [u8] {
        // SAFETY: guest memory, mapped for the program's life; the GPU's view of it (`translate`).
        unsafe { std::slice::from_raw_parts_mut(host as *mut u8, size) }
    }

    /// The target for `s`, made (from guest memory) if there is none. Targets it overlaps in any
    /// other way are written back and dropped first.
    fn target(&mut self, s: Surface) -> &mut Target {
        self.target_over(s, false)
    }

    /// [`target`](Self::target) for a writer that replaces all of it (`whole`): a new target
    /// does not read guest memory first.
    fn target_over(&mut self, s: Surface, whole: bool) -> &mut Target {
        let size = s.size();
        let host = crate::gpu::translate(s.va, size as u64) as usize;
        if self.targets.get(&host).is_some_and(|t| t.surface == s) {
            return self.targets.get_mut(&host).unwrap();
        }
        let stale: Vec<usize> = overlaps(&self.target_ranges, host, size).iter().map(|&(h, _)| h).collect();
        let replaced = stale.len();
        let (mut covered, mut inherit) = (false, None);
        // Views of the targets it replaces are stale too.
        let lo = stale.iter().fold(host, |lo, h| lo.min(*h));
        let hi = stale.iter().fold(host + size, |hi, h| hi.max(h + self.targets[h].size));
        if !stale.is_empty() {
            if env_flag!("THESEUS_TRACE_FLUSH")
                || (env_flag!("THESEUS_TRACE_RETARGET")
                    && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs())))
            {
                eprintln!(
                    "[retarget] {}x{} fmt {:#x} at {host:#x} over {} targets",
                    s.width,
                    s.height,
                    s.format,
                    stale.len()
                );
                for h in &stale {
                    let t = &self.targets[h];
                    eprintln!(
                        "[retarget]   old {}x{} fmt {:#x} at {:#x} size {:#x} newer {} depth {} (new size {size:#x})",
                        t.surface.width, t.surface.height, t.surface.format, t.host, t.size, t.newer, t.surface.depth
                    );
                }
            }
            // A color target the new one covers entirely is being given other memory contents (the
            // game reuses its pool of transient targets): what it holds is dead, so it is not
            // written back. One of the same shape at the same address is copied into the new image,
            // so a reinterpretation (the same bits under another format) still works.
            for &h in &stale {
                let t = &self.targets[&h];
                if t.surface.depth || !t.newer {
                    continue;
                }
                covered = true;
                if stale.len() == 1
                    && t.host == host
                    && (t.surface.width, t.surface.height, t.surface.bpp()) == (s.width, s.height, s.bpp())
                {
                    inherit = Some(t.image.image);
                }
            }
            // Memory depth buffers held all of has its contents on the host only (depth buffers
            // are not written back), so what other targets write back there is not waited for.
            let mut depth: Vec<(usize, usize)> = stale
                .iter()
                .map(|h| &self.targets[h])
                .filter(|t| t.surface.depth)
                .map(|t| (t.host, t.host + t.size))
                .collect();
            depth.sort_unstable();
            let mut reach = host;
            for &(a, b) in &depth {
                if a <= reach {
                    reach = reach.max(b);
                }
            }
            let in_depth = reach >= host + size;
            if !covered && !in_depth {
                self.settle(host, size);
            }
            // Written back later, without waiting: the GPU is still using it.
            let hit: Vec<usize> =
                stale.iter().copied().filter(|h| self.targets[h].newer && !self.targets[h].surface.depth).collect();
            self.flush_targets(hit, true);
            self.cmd();
            for h in stale {
                // Recorded work may still use the image.
                let t = self.targets.remove(&h).unwrap();
                self.targets_changed += 1;
                self.slots[self.current].dead.push(t.image);
            }
        }
        let g = self.gpu.clone();
        let usage =
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let spare = |pool: &mut Vec<Image>, f: vk::Format, a: vk::ImageAspectFlags| {
            let i = pool.iter().position(|i| (i.format, i.aspect, i.width, i.height) == (f, a, s.width, s.height))?;
            Some(pool.remove(i))
        };
        let image = if s.depth {
            let (formats, _, aspect) = depth_format(s.format).unwrap();
            let want = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            let Some(&f) = formats.iter().find(|&&f| g.format_features(f).contains(want)) else {
                fatal(format!("{} cannot render depth format {:#x}", g.name, s.format))
            };
            match spare(&mut self.spare, f, aspect) {
                Some(i) => Ok(i),
                None => {
                    Image::new(&g, f, aspect, s.width, s.height, usage | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                }
            }
        } else {
            let (f, _, _) = color_format(s.format).unwrap();
            if !g.format_features(f).contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                fatal(format!("{} cannot render color format {:#x} ({f:?})", g.name, s.format));
            }
            // Textures may read it with another format of the same size.
            if let Some(i) = spare(&mut self.spare, f, vk::ImageAspectFlags::COLOR) {
                Ok(i)
            } else {
                perf::add(&perf::DEVICE_SITES[4], 1);
                Image::with(
                    &g,
                    &ImageInfo {
                        format: f,
                        aspect: vk::ImageAspectFlags::COLOR,
                        width: s.width,
                        height: s.height,
                        depth: 1,
                        levels: 1,
                        layers: 1,
                        usage: usage | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
                    },
                )
            }
        }
        .unwrap_or_else(|e| fatal(e));
        let (img, aspect) = (image.image, image.aspect);

        // Into GENERAL, with what guest memory holds. Depth starts undefined: its guest layout
        // differs from the host's (S8Z24 against D24S8), and games clear it before use.
        let c = self.cmd();
        self.to_general(c, &image);
        if inherit.is_some() {
            self.barrier();
        }
        let d = &self.gpu.device;
        let mut newer = false;
        if !s.depth {
            if let Some(src) = inherit {
                let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
                let region = vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D { width: s.width, height: s.height, depth: 1 });
                // SAFETY: recording; both images are in GENERAL, and the old one lives until the slot is done.
                unsafe { d.cmd_copy_image(c, src, vk::ImageLayout::GENERAL, img, vk::ImageLayout::GENERAL, &[region]) };
                newer = true;
            } else if covered {
                // Memory the GPU owned: the old contents are a transient target's, and dead.
                let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
                // SAFETY: recording; the image is in GENERAL.
                unsafe {
                    d.cmd_clear_color_image(
                        c,
                        img,
                        vk::ImageLayout::GENERAL,
                        &vk::ClearColorValue { float32: [0.0; 4] },
                        &[range],
                    )
                };
                newer = true;
            } else if !whole {
                let rows = s.width as usize * s.bpp() as usize * s.height as usize;
                let mut staging = pooled(&mut self.stage_pool, &g, rows as u64, false);
                s.read(Self::mem(host, size), &mut staging.bytes()[..rows]);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: 1 });
                // SAFETY: recording; the staging buffer lives until the slot is done.
                unsafe { d.cmd_copy_buffer_to_image(c, staging.buffer, img, vk::ImageLayout::GENERAL, &[region]) };
                self.slots[self.current].stage.push(staging);
            }
        }
        let start = self.target_ranges.partition_point(|&(_, end)| end <= host);
        self.target_ranges.splice(start..start + replaced, [(host, host + size)]);
        self.hazard(lo, hi);
        self.targets_changed += 1;
        self.targets.insert(host, Target { surface: s, host, size, image, newer, version: write_count() });
        if newer {
            self.drop_covered(host, size);
        }
        self.targets.get_mut(&host).unwrap()
    }

    /// Whether targets holding what the GPU wrote cover all of host memory [lo, hi).
    fn newer_covers(&self, lo: usize, hi: usize) -> bool {
        let mut reach = lo;
        // The ranges are disjoint and sorted.
        for &(a, b) in overlaps(&self.target_ranges, lo, hi - lo) {
            if a > reach || !self.targets[&a].newer {
                return false;
            }
            reach = b;
        }
        reach >= hi
    }

    /// Drops the pending writebacks over `size` bytes at `host` whose memory lies entirely under
    /// targets holding what the GPU wrote: those write their own contents back before anything
    /// reads that memory (`flush`, `texture`, and their own writeback when dropped), so what the
    /// pending writeback would write is dead. The game cycles transient targets of many shapes
    /// through the same memory every frame; without this each is written back.
    fn drop_covered(&mut self, host: usize, size: usize) {
        if !self.pending.iter().any(|p| p.host < host + size && host < p.host + p.size) {
            return;
        }
        let mut k = 0;
        while k < self.pending.len() {
            let p = &self.pending[k];
            if p.host < host + size && host < p.host + p.size && self.newer_covers(p.host, p.host + p.size) {
                perf::add(&perf::WRITEBACKS_DROPPED, 1);
                // The copy into the buffer may still be running; a reuse is recorded after a
                // full barrier (`flush_targets`) and read after its own submission's fence.
                let p = self.pending.remove(k);
                self.write_pages.remove(p.host, p.size);
                self.read_pool.push(p.buf);
            } else {
                k += 1;
            }
        }
        trim_buffers(&mut self.read_pool, BUFFER_POOL);
    }

    /// Writes what the GPU rendered to color surfaces overlapping `size` bytes of host memory at
    /// `host` back to guest memory. Depth buffers stay on the host (docs/dev/debt.md).
    pub fn flush(&mut self, host: usize, size: usize) {
        let hit: Vec<usize> = overlaps(&self.target_ranges, host, size)
            .iter()
            .map(|(h, _)| &self.targets[h])
            .filter(|t| t.newer && !t.surface.depth)
            .map(|t| t.host)
            .collect();
        self.settle(host, size);
        self.flush_targets(hit, false);
    }

    /// Writes the color targets at the host addresses `hit` back to guest memory, once the work is
    /// done (waited for unless `defer`, which leaves it pending).
    fn flush_targets(&mut self, hit: Vec<usize>, defer: bool) {
        if hit.is_empty() {
            return;
        }
        let mut back = vec![];
        for h in hit {
            let t = &self.targets[&h];
            let s = t.surface;
            let rows = s.width as u64 * s.bpp() as u64 * s.height as u64;
            let buf = pooled(&mut self.read_pool, &self.gpu, rows, true);
            let (img, aspect) = (t.image.image, t.image.aspect);
            self.barrier();
            let c = self.cmd();
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: 1 });
            // SAFETY: recording; the buffer is read once the work is done.
            unsafe {
                self.gpu.device.cmd_copy_image_to_buffer(c, img, vk::ImageLayout::GENERAL, buf.buffer, &[region])
            };
            back.push((h, buf));
        }
        if defer {
            let slot = self.current;
            for (h, buf) in back {
                let t = &self.targets[&h];
                self.write_pages.insert(t.host, t.size);
                self.pending.push(Pending { surface: t.surface, host: t.host, size: t.size, buf, slot });
            }
            return;
        }
        self.barrier();
        perf::add(&perf::WHY[3], 1);
        self.finish();
        for (h, mut buf) in back {
            let t = self.targets.get_mut(&h).unwrap();
            if env_flag!("THESEUS_TRACE_FLUSH") {
                eprintln!(
                    "[flush] {}x{} fmt {:#x} depth {} host {:#x} size {:#x}",
                    t.surface.width, t.surface.height, t.surface.format, t.surface.depth, t.host, t.size
                );
            }
            perf::add(&perf::WRITEBACKS, 1);
            let rows = t.surface.width as usize * t.surface.bpp() as usize * t.surface.height as usize;
            let tw = perf::start();
            t.surface.write(&buf.bytes()[..rows], Self::mem(t.host, t.size));
            perf::since(&perf::WRITEBACK_NS, tw);
            t.newer = false;
            self.targets_changed += 1;
            self.read_pool.push(buf);
            trim_buffers(&mut self.read_pool, BUFFER_POOL);
        }
    }

    /// The image of the RGBA8 color target at host address `host` if it holds what the GPU wrote
    /// and guest memory does not have yet, and covers `area` (x, y, width, height), with what
    /// was recorded submitted, so a later submission can copy from it (in GENERAL layout).
    pub fn frame(&mut self, host: usize, area: [u32; 4]) -> Option<vk::Image> {
        let t = self.targets.get(&host)?;
        let rgba = matches!(t.image.format, vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB);
        let fits = area[0] + area[2] <= t.image.width && area[1] + area[3] <= t.image.height;
        if !t.newer || t.surface.depth || !rgba || !fits {
            return None;
        }
        let image = t.image.image;
        self.submit();
        Some(image)
    }

    /// Reads the cropped `area` (x, y, width, height) of an RGBA8 color target directly into
    /// tightly packed RGBA8 rows in `out` without swizzling to guest memory and back. Returns
    /// false when no newer GPU target covers `area`.
    #[cfg(not(feature = "host"))]
    pub fn read_frame(&mut self, host: usize, area: [u32; 4], flip_v: bool, out: &mut Vec<u8>) -> bool {
        let Some(t) = self.targets.get(&host) else {
            return false;
        };
        let rgba = matches!(t.image.format, vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB);
        let [x, y, cw, ch] = area;
        if !t.newer || t.surface.depth || !rgba || x + cw > t.image.width || y + ch > t.image.height {
            return false;
        }
        let (img, aspect) = (t.image.image, t.image.aspect);
        let bytes = cw as u64 * ch as u64 * 4;
        let mut buf = pooled(&mut self.read_pool, &self.gpu, bytes, true);
        self.barrier();
        let c = self.cmd();
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
            .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
            .image_extent(vk::Extent3D { width: cw, height: ch, depth: 1 });
        // SAFETY: recording; the buffer is read once the work is done.
        unsafe { self.gpu.device.cmd_copy_image_to_buffer(c, img, vk::ImageLayout::GENERAL, buf.buffer, &[region]) };
        self.barrier();
        perf::add(&perf::WHY[3], 1);
        self.finish();
        let row = cw as usize * 4;
        let src = &buf.bytes()[..bytes as usize];
        out.resize(bytes as usize, 0);
        if !flip_v {
            out.copy_from_slice(src);
        } else {
            for (i, line) in out.chunks_exact_mut(row).enumerate() {
                let from = (ch as usize - 1 - i) * row;
                line.copy_from_slice(&src[from..from + row]);
            }
        }
        self.read_pool.push(buf);
        trim_buffers(&mut self.read_pool, BUFFER_POOL);
        true
    }

    #[cfg(not(feature = "host"))]
    fn ensure_swapchain(&mut self) -> Option<&mut DirectSwapchain> {
        if self.swapchain.is_none() {
            let loader = vulkan::ash::khr::swapchain::Device::new(&self.gpu.instance, &self.gpu.device);
            let extent = vk::Extent2D { width: 1920, height: 1080 };
            let info = vk::SwapchainCreateInfoKHR::default()
                .min_image_count(3)
                .image_format(vk::Format::R8G8B8A8_UNORM)
                .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(vk::PresentModeKHR::FIFO);
            // SAFETY: valid device and swapchain create info on direct-display Vulkan driver.
            let Ok(swapchain) = (unsafe { loader.create_swapchain(&info, None) }) else {
                return None;
            };
            // SAFETY: swapchain just created.
            let Ok(images) = (unsafe { loader.get_swapchain_images(swapchain) }) else {
                // SAFETY: swapchain is unused.
                unsafe { loader.destroy_swapchain(swapchain, None) };
                return None;
            };
            if images.is_empty() {
                // SAFETY: swapchain is unused.
                unsafe { loader.destroy_swapchain(swapchain, None) };
                return None;
            }
            self.swapchain = Some(DirectSwapchain {
                loader,
                swapchain,
                images,
                extent: (extent.width, extent.height),
                upload: None,
            });
        }
        self.swapchain.as_mut()
    }

    #[cfg(not(feature = "host"))]
    fn blit_and_present(&mut self, src: vk::Image, area: [u32; 4], flip_v: bool) -> bool {
        let Some((sc_handle, sc_img, (dw, dh))) = self.ensure_swapchain().and_then(|sc| {
            // SAFETY: valid swapchain; GPU-side WaitUntilSafeForRendering synchronizes scanout.
            let (idx, _) = unsafe {
                sc.loader.acquire_next_image(sc.swapchain, u64::MAX, vk::Semaphore::null(), vk::Fence::null())
            }
            .ok()?;
            Some((sc.swapchain, (idx, sc.images[idx as usize]), sc.extent))
        }) else {
            return false;
        };
        let (idx, dst) = sc_img;
        let [x, y, cw, ch] = area;
        let (sy0, sy1) = if flip_v { ((y + ch) as i32, y as i32) } else { (y as i32, (y + ch) as i32) };
        let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let region = vk::ImageBlit::default()
            .src_subresource(sub)
            .src_offsets([
                vk::Offset3D { x: x as i32, y: sy0, z: 0 },
                vk::Offset3D { x: (x + cw) as i32, y: sy1, z: 1 },
            ])
            .dst_subresource(sub)
            .dst_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: dw as i32, y: dh as i32, z: 1 }]);
        let c = self.cmd();
        // SAFETY: recording, valid source and swapchain destination images.
        unsafe {
            self.gpu.device.cmd_blit_image(
                c,
                src,
                vk::ImageLayout::GENERAL,
                dst,
                vk::ImageLayout::GENERAL,
                &[region],
                vk::Filter::LINEAR,
            );
        }
        self.submit();
        let sc = self.swapchain.as_ref().unwrap();
        let swapchains = [sc_handle];
        let indices = [idx];
        let present = vk::PresentInfoKHR::default().swapchains(&swapchains).image_indices(&indices);
        self.gpu.present(&sc.loader, &present).unwrap_or_else(|e| fatal(e));
        true
    }

    /// Presents `area` of a newer GPU color target directly to the display swapchain via a GPU
    /// blit and asynchronous flip, avoiding CPU readback, GPU stalls, and software scaling.
    #[cfg(not(feature = "host"))]
    pub fn present_frame(&mut self, host: usize, area: [u32; 4], flip_v: bool) -> bool {
        let Some(t) = self.targets.get(&host) else {
            return false;
        };
        let rgba = matches!(t.image.format, vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB);
        let [x, y, cw, ch] = area;
        if !t.newer || t.surface.depth || !rgba || x + cw > t.image.width || y + ch > t.image.height {
            return false;
        }
        let img = t.image.image;
        self.blit_and_present(img, area, flip_v)
    }

    /// Uploads CPU RGBA8 pixels and presents them through the display swapchain so display
    /// ownership stays unified with GPU frames.
    #[cfg(not(feature = "host"))]
    pub fn present_pixels(&mut self, pixels: &[u8], width: u32, height: u32) -> bool {
        let bytes = width as u64 * height as u64 * 4;
        if bytes == 0 || pixels.len() < bytes as usize {
            return false;
        }
        let need_new = self
            .ensure_swapchain()
            .is_some_and(|sc| sc.upload.as_ref().is_none_or(|i| i.width != width || i.height != height));
        if self.swapchain.is_none() {
            return false;
        }
        if need_new {
            let img = Image::with(
                &self.gpu,
                &ImageInfo {
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect: vk::ImageAspectFlags::COLOR,
                    width,
                    height,
                    depth: 1,
                    levels: 1,
                    layers: 1,
                    usage: vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    flags: vk::ImageCreateFlags::empty(),
                },
            )
            .unwrap_or_else(|e| fatal(e));
            let c = self.cmd();
            self.to_general(c, &img);
            self.swapchain.as_mut().unwrap().upload = Some(img);
        }
        let mut stage = pooled(&mut self.stage_pool, &self.gpu.clone(), bytes, false);
        stage.bytes()[..bytes as usize].copy_from_slice(&pixels[..bytes as usize]);
        let dst = self.swapchain.as_ref().unwrap().upload.as_ref().unwrap().image;
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
            )
            .image_extent(vk::Extent3D { width, height, depth: 1 });
        let c = self.cmd();
        // SAFETY: recording, staging buffer kept in current slot until submission completes.
        unsafe {
            self.gpu.device.cmd_copy_buffer_to_image(c, stage.buffer, dst, vk::ImageLayout::GENERAL, &[region]);
        }
        self.slots[self.current].stage.push(stage);
        self.blit_and_present(dst, [0, 0, width, height], false)
    }

    /// Runs `f` inside dynamic rendering to `image` (a color or depth attachment) over `rect`.
    fn render_to(
        &mut self,
        image: (vk::ImageView, vk::ImageAspectFlags),
        rect: vk::Rect2D,
        f: impl FnOnce(vk::CommandBuffer),
    ) {
        self.barrier();
        let c = self.cmd();
        let att = vk::RenderingAttachmentInfo::default()
            .image_view(image.0)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colors = [att];
        let mut info = vk::RenderingInfo::default().render_area(rect).layer_count(1);
        if image.1.contains(vk::ImageAspectFlags::COLOR) {
            info = info.color_attachments(&colors);
        } else {
            if image.1.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&att);
            }
            if image.1.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&att);
            }
        }
        let d = &self.gpu.device;
        // SAFETY: recording, with a valid attachment in GENERAL.
        unsafe {
            d.cmd_begin_rendering(c, &info);
            f(c);
            d.cmd_end_rendering(c);
        }
    }

    /// `rect` clamped to a `w` x `h` image, or None if nothing is left.
    fn clamp(rect: [u32; 4], w: u32, h: u32) -> Option<vk::Rect2D> {
        let (x, y) = (rect[0].min(w), rect[1].min(h));
        let (cw, ch) = (rect[2].min(w - x), rect[3].min(h - y));
        (cw > 0 && ch > 0).then_some(vk::Rect2D {
            offset: vk::Offset2D { x: x as i32, y: y as i32 },
            extent: vk::Extent2D { width: cw, height: ch },
        })
    }

    pub fn clear_color(&mut self, c: ColorClear) {
        let (_, _, kind) = color_format(c.target.format)
            .unwrap_or_else(|| fatal(format!("color format {:#x} is not implemented", c.target.format)));
        let whole = Self::clamp(c.rect, c.target.width, c.target.height).is_some_and(|r| {
            r.offset.x == 0 && r.offset.y == 0 && (r.extent.width, r.extent.height) == (c.target.width, c.target.height)
        });
        let t = self.target_over(c.target, whole);
        t.newer = true;
        t.version = write_count();
        let (view, aspect, w, h) = (t.image.view, t.image.aspect, t.image.width, t.image.height);
        let Some(rect) = Self::clamp(c.rect, w, h) else { return };
        let v = c.values;
        let color = match kind {
            Kind::Float => vk::ClearColorValue { float32: v.map(f32::from_bits) },
            Kind::Uint => vk::ClearColorValue { uint32: v.map(|x| f32::from_bits(x) as u32) },
            Kind::Sint => vk::ClearColorValue { int32: v.map(|x| f32::from_bits(x) as i32) },
        };
        let att = [vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color },
        }];
        let rects = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
        let d = self.gpu.device.clone();
        // SAFETY: inside rendering to the target.
        self.render_to((view, aspect), rect, |cmd| unsafe { d.cmd_clear_attachments(cmd, &att, &rects) });
    }

    pub fn clear_depth(&mut self, c: DepthClear) {
        let t = self.target(c.target);
        t.newer = true;
        t.version = write_count();
        let (view, aspect, w, h) = (t.image.view, t.image.aspect, t.image.width, t.image.height);
        let Some(rect) = Self::clamp(c.rect, w, h) else { return };
        let mut mask = vk::ImageAspectFlags::empty();
        if c.depth.is_some() && aspect.contains(vk::ImageAspectFlags::DEPTH) {
            mask |= vk::ImageAspectFlags::DEPTH;
        }
        if c.stencil.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
            mask |= vk::ImageAspectFlags::STENCIL;
        }
        if mask.is_empty() {
            return;
        }
        let value = vk::ClearDepthStencilValue { depth: c.depth.unwrap_or(0.0), stencil: c.stencil.unwrap_or(0) };
        let att = [vk::ClearAttachment {
            aspect_mask: mask,
            color_attachment: 0,
            clear_value: vk::ClearValue { depth_stencil: value },
        }];
        let rects = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
        let d = self.gpu.device.clone();
        // SAFETY: inside rendering to the target.
        self.render_to((view, aspect), rect, |cmd| unsafe { d.cmd_clear_attachments(cmd, &att, &rects) });
    }

    /// Copies the `src` rectangle (x0, y0, x1, y1) of one color surface to the `dst` rectangle of
    /// another, scaling with `linear` or nearest filtering. A source that is a depth buffer of the
    /// same size and bytes per pixel copies depth: the destination becomes a depth buffer of the
    /// same format (titles copy depth through the 2D engine as 32-bit color).
    pub fn blit(&mut self, src: Surface, dst: Surface, from: [i32; 4], to: [i32; 4], linear: bool) {
        let host = crate::gpu::translate(src.va, src.size() as u64) as usize;
        let depth = self.targets.get(&host).map(|t| t.surface).filter(|d| {
            d.depth && (d.width, d.height, d.layout) == (src.width, src.height, src.layout) && d.bpp() == src.bpp()
        });
        let (src, dst) = match depth {
            Some(d) if dst.bpp() == d.bpp() && !linear => (d, Surface { depth: true, format: d.format, ..dst }),
            Some(d) => fatal(format!(
                "a blit of depth buffer {:#x} to format {:#x}{}",
                d.va,
                dst.format,
                if linear { " with linear filtering" } else { "" }
            )),
            None => (src, dst),
        };
        let host = self.target(src).host;
        let d = self.target(dst);
        d.newer = true;
        d.version = write_count();
        let (dimg, dformat, dw, dh, aspect) =
            (d.image.image, d.image.format, d.image.width, d.image.height, d.image.aspect);
        let Some(s) = self.targets.get(&host).filter(|t| t.surface == src) else {
            fatal(format!("a blit from {:#x} to {:#x}, which overlap", src.va, dst.va))
        };
        let (simg, sformat, sw, sh) = (s.image.image, s.image.format, s.image.width, s.image.height);
        let inside = |r: [i32; 4], w: u32, h: u32| {
            r[0].min(r[2]) >= 0 && r[1].min(r[3]) >= 0 && r[0].max(r[2]) <= w as i32 && r[1].max(r[3]) <= h as i32
        };
        if !inside(from, sw, sh) || !inside(to, dw, dh) {
            fatal(format!("a blit of {from:?} in {sw}x{sh} to {to:?} in {dw}x{dh} leaves its surfaces"));
        }
        let f = vk::FormatFeatureFlags::BLIT_SRC
            | if linear {
                vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            } else {
                vk::FormatFeatureFlags::empty()
            };
        let full_from = from == [0, 0, sw as i32, sh as i32];
        let flip_y = from == [0, sh as i32, sw as i32, 0] && to == [0, 0, dw as i32, dh as i32];
        let packed_to_srgb_subrect = sformat == vk::Format::B10G11R11_UFLOAT_PACK32
            && dformat == vk::Format::R8G8B8A8_SRGB
            && full_from
            && to == from
            && dw >= sw
            && dh >= sh;
        let convert_packed = (sformat == vk::Format::B10G11R11_UFLOAT_PACK32
            && matches!(dformat, vk::Format::R16G16B16A16_SFLOAT | vk::Format::R8G8B8A8_UNORM)
            && (linear || (sw, sh) == (dw, dh)))
            || packed_to_srgb_subrect;
        let missing_features = !self.gpu.format_features(sformat).contains(f)
            || !self.gpu.format_features(dformat).contains(vk::FormatFeatureFlags::BLIT_DST);
        if missing_features {
            // Some linked drivers provide a whole-surface copy for tiled depth images.
            // It accepts only matching layouts and returns false without recording on failure.
            let whole = aspect.contains(vk::ImageAspectFlags::DEPTH)
                && !linear
                && sformat == dformat
                && (sw, sh) == (dw, dh)
                && from == [0, 0, sw as i32, sh as i32]
                && to == from;
            if whole {
                // SAFETY: querying an optional driver entry point from the live device.
                let proc = unsafe {
                    self.gpu
                        .instance
                        .get_device_proc_addr(self.gpu.device.handle(), c"vkTheseusCopyWholeDepth".as_ptr())
                };
                if let Some(proc) = proc {
                    type Copy = unsafe extern "system" fn(vk::CommandBuffer, vk::Image, vk::Image) -> vk::Bool32;
                    // SAFETY: the private entry point has the signature above.
                    let copy: Copy = unsafe { std::mem::transmute(proc) };
                    self.barrier();
                    let cmd = self.cmd();
                    // SAFETY: command buffer and images are live; the driver validates both layouts.
                    if unsafe { copy(cmd, simg, dimg) } != 0 {
                        return;
                    }
                }
            }
            // A linked driver can resample a whole depth/stencil surface after the GPU finishes.
            if sformat == vk::Format::D24_UNORM_S8_UINT
                && sformat == dformat
                && !linear
                && sw == dw * 2
                && sh == dh * 2
                && from == [0, 0, sw as i32, sh as i32]
                && to == [0, 0, dw as i32, dh as i32]
            {
                // SAFETY: the device is live and this is an optional private entry point.
                let proc = unsafe {
                    self.gpu.instance.get_device_proc_addr(self.gpu.device.handle(), c"vkTheseusHalfDepth".as_ptr())
                };
                if let Some(proc) = proc {
                    type Half = unsafe extern "system" fn(vk::Image, vk::Image) -> vk::Bool32;
                    // SAFETY: the driver defines this entry point with the signature above.
                    let half: Half = unsafe { std::mem::transmute(proc) };
                    self.finish();
                    let th = perf::start();
                    // SAFETY: GPU work has finished and the driver validates the image layouts.
                    let ok = unsafe { half(simg, dimg) } != 0;
                    perf::add(&perf::HALF_DEPTH_CALLS, 1);
                    perf::since(&perf::HALF_DEPTH_NS, th);
                    if ok {
                        return;
                    }
                }
            }
            // An optional driver fallback can filter or convert this complete color image on the CPU.
            if matches!(sformat, vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R8G8B8A8_UNORM)
                && matches!(
                    dformat,
                    vk::Format::B10G11R11_UFLOAT_PACK32
                        | vk::Format::R8G8B8A8_UNORM
                        | vk::Format::R8G8B8A8_SRGB
                        | vk::Format::R16G16B16A16_SFLOAT
                )
                && (linear || convert_packed || flip_y)
                && (full_from || flip_y)
                && (to == [0, 0, dw as i32, dh as i32] || (full_from && packed_to_srgb_subrect))
            {
                // SAFETY: the device is live and these are optional private entry points.
                let blit = unsafe {
                    self.gpu.instance.get_device_proc_addr(self.gpu.device.handle(), c"vkTheseusBlitColor".as_ptr())
                };
                if let Some(proc) = blit {
                    type Blit = unsafe extern "system" fn(vk::Image, vk::Image, vk::Bool32) -> vk::Bool32;
                    // SAFETY: the driver defines this entry point with the signature above.
                    let blit: Blit = unsafe { std::mem::transmute(proc) };
                    self.finish();
                    let tb = perf::start();
                    // SAFETY: GPU work has finished and the driver validates the image layouts.
                    let ok = unsafe { blit(simg, dimg, u32::from(flip_y)) } != 0;
                    perf::add(&perf::BLIT_COLOR_CALLS, 1);
                    perf::since(&perf::BLIT_COLOR_NS, tb);
                    if ok {
                        return;
                    }
                } else if !flip_y {
                    // SAFETY: the device is live and this is an optional private entry point.
                    let proc = unsafe {
                        self.gpu.instance.get_device_proc_addr(self.gpu.device.handle(), c"vkTheseusHalfColor".as_ptr())
                    };
                    if let Some(proc) = proc {
                        type Half = unsafe extern "system" fn(vk::Image, vk::Image) -> vk::Bool32;
                        // SAFETY: the driver defines this entry point with the signature above.
                        let half: Half = unsafe { std::mem::transmute(proc) };
                        self.finish();
                        // SAFETY: GPU work has finished and the driver validates the image layouts.
                        if unsafe { half(simg, dimg) } != 0 {
                            return;
                        }
                    }
                }
            }
            if missing_features {
                fatal(format!(
                    "{} cannot blit {sformat:?} {sw}x{sh} {from:?} to {dformat:?} {dw}x{dh} {to:?} (linear: {linear})",
                    self.gpu.name
                ));
            }
        }
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let corners = |r: [i32; 4]| [vk::Offset3D { x: r[0], y: r[1], z: 0 }, vk::Offset3D { x: r[2], y: r[3], z: 1 }];
        let region = vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets(corners(from))
            .dst_subresource(layers)
            .dst_offsets(corners(to));
        let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        self.barrier();
        let c = self.cmd();
        // SAFETY: recording; both images are in GENERAL and the rectangles inside them.
        unsafe {
            self.gpu.device.cmd_blit_image(
                c,
                simg,
                vk::ImageLayout::GENERAL,
                dimg,
                vk::ImageLayout::GENERAL,
                &[region],
                filter,
            )
        };
        if let Some((dir, _)) = self.dump.clone()
            && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs()))
            && env_flag!("THESEUS_DUMP_BLITS")
        {
            self.write_out(&dst, &dir.join(format!("blit-{:06}-{:x}.png", self.draws, dst.va)));
        }
    }

    /// `len` bytes of the slot's stream buffers: the buffer, the offset, and the bytes to fill.
    fn stream(&mut self, len: u64) -> (vk::Buffer, u64, &'static mut [u8]) {
        self.begin();
        let len = len.max(4);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER;
        let s = &mut self.slots[self.current];
        let buf = if len > CHUNK {
            perf::add(&perf::DEVICE_SITES[2], 1);
            s.keep.push(Buffer::new(&self.gpu, len, usage).unwrap_or_else(|e| fatal(e)));
            (s.keep.len() - 1, 0)
        } else {
            loop {
                if s.cursor.0 == s.streams.len() {
                    perf::add(&perf::DEVICE_SITES[3], 1);
                    s.streams.push(Buffer::new(&self.gpu, CHUNK, usage).unwrap_or_else(|e| fatal(e)));
                }
                let off = s.cursor.1.next_multiple_of(ALIGN);
                if off + len <= CHUNK {
                    s.cursor.1 = off + len;
                    break (usize::MAX - s.cursor.0, off);
                }
                s.cursor = (s.cursor.0 + 1, 0);
            }
        };
        let b = if buf.0 > usize::MAX / 2 { &mut s.streams[usize::MAX - buf.0] } else { &mut s.keep[buf.0] };
        let (handle, ptr) = (b.buffer, b.bytes()[buf.1 as usize..].as_mut_ptr());
        // SAFETY: mapped memory of the slot's, which lives until the slot is reused; each range
        // is handed out once.
        (handle, buf.1, unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) })
    }

    /// `len` bytes of guest memory at host address `host`, in the stream.
    fn guest(&mut self, host: usize, len: usize) -> (vk::Buffer, u64) {
        // Most reads cannot intersect any GPU write. Avoid walking the writebacks
        // for forwarding, waiting and composing in that case.
        let gpu = if self.write_pages.overlaps(host, len) {
            if let Some(b) = self.forward(host, len) {
                return b;
            }
            let gpu = self.on_gpu(host, len);
            if !gpu {
                self.settle(host, len);
            }
            gpu
        } else {
            false
        };
        if let Some(b) = self.uploads.get(host, len) {
            return b;
        }
        let (buf, off, dst) = self.stream(len as u64);
        copy_guest(&mut dst[..len], host);
        if gpu {
            self.compose(host, len, (buf, off));
        }
        self.uploads.entries.insert((host, len), (self.uploads.generation, (buf, off)));
        (buf, off)
    }

    /// `len` bytes of guest memory at host address `host`, read in place by the work being
    /// recorded, if they can be: no GPU write is on its way there and the memory is imported.
    fn direct(&mut self, host: usize, len: usize) -> Option<(vk::Buffer, u64)> {
        // The bitmap is coarse and aliased: check the GPU writes themselves when it hits.
        if self.write_pages.overlaps(host, len) && {
            let s = self.spans();
            s.pending.overlaps(host, len) || s.writebacks.overlaps(host, len)
        } {
            return None;
        }
        self.begin();
        let b = self.imports.get(host, len, &mut self.slots[self.current].imports)?;
        crate::host::mark(host, len, self.submitted + 1);
        Some(b)
    }

    /// Waits for the queued work that reads the `len` bytes at `host` in place, before they
    /// change.
    pub fn before_write(&mut self, host: usize, len: usize) {
        if crate::host::read_in_flight(host, len) {
            perf::add(&perf::ZERO_COPY_WAITS, 1);
            self.finish();
        }
    }

    /// The copy of `len` bytes at host address `host` that a compute program recorded in the
    /// submission being recorded wrote, if one holds all of them (at an offset a binding allows).
    /// It is current for what is recorded after: a barrier follows each launch that writes.
    fn forward(&self, host: usize, len: usize) -> Option<(vk::Buffer, u64)> {
        let k = self.forward_index(host, len)?;
        let w = &self.writebacks[k];
        Some((w.src.0, w.src.1 + (host - w.host) as u64))
    }

    fn forward_index(&self, host: usize, len: usize) -> Option<usize> {
        if !self.recording {
            return None;
        }
        let k = self.spans().writebacks.last(host, len)?;
        let w = &self.writebacks[k];
        let inside = w.host <= host && host + len <= w.host + w.before.len();
        (w.slot == self.current && inside && ((host - w.host.min(host)) as u64).is_multiple_of(ALIGN)).then_some(k)
    }

    /// Whether what was written over `len` bytes at host address `host` is all on the GPU in this
    /// submission: no target's copy is on its way to guest memory there, and every compute
    /// program that wrote there was recorded in this submission ([`compose`](Self::compose)).
    fn on_gpu(&self, host: usize, len: usize) -> bool {
        self.recording && {
            let s = self.spans();
            !s.pending.overlaps(host, len) && !s.earlier.overlaps(host, len)
        }
    }

    /// The outstanding GPU writes as spans, rebuilt when they or the recording slot changed.
    fn spans(&self) -> std::cell::Ref<'_, WriteSpans> {
        let key = Some((self.write_pages.1, self.current));
        if self.spans.borrow().key != key {
            let mut s = self.spans.borrow_mut();
            s.key = key;
            s.pending.build(self.pending.iter().map(|p| (p.host, p.host + p.size)));
            s.writebacks.build(self.writebacks.iter().map(|w| (w.host, w.host + w.before.len())));
            let earlier = self.writebacks.iter().filter(|w| w.slot != self.current);
            s.earlier.build(earlier.map(|w| (w.host, w.host + w.before.len())));
        }
        self.spans.borrow()
    }

    /// Copies what the compute programs of this submission wrote over `len` bytes at host address
    /// `host` into `dst` (which holds guest memory's bytes), in the order they wrote, for what is
    /// recorded after.
    fn compose(&mut self, host: usize, len: usize, dst: (vk::Buffer, u64)) {
        let hits: Vec<_> = self
            .writebacks
            .iter()
            .filter(|w| w.host < host + len && host < w.host + w.before.len())
            .map(|w| {
                let (a, b) = (w.host.max(host), (w.host + w.before.len()).min(host + len));
                (
                    w.src.0,
                    vk::BufferCopy::default()
                        .src_offset(w.src.1 + (a - w.host) as u64)
                        .dst_offset(dst.1 + (a - host) as u64)
                        .size((b - a) as u64),
                )
            })
            .collect();
        if hits.is_empty() {
            return;
        }
        let c = self.cmd();
        for (src, region) in hits {
            // SAFETY: recording outside a rendering; the buffers live until the slot is done; the
            // barrier after each launch that writes orders this after it.
            unsafe { self.gpu.device.cmd_copy_buffer(c, src, dst.0, &[region]) };
        }
        self.barrier();
    }

    /// The GPU wrote `len` bytes of guest memory at host address `host`: copies of it are stale.
    pub fn written(&mut self, host: usize, len: usize) {
        self.uploads.invalidate(host, len);
        for p in WritePages::pages(host, len).take(65536) {
            self.stream_pages[p & 0xffff] = true;
        }
        if len != 0 && WritePages::pages(host, len).take(65536).any(|p| self.code_pages[p & 0xffff] == self.code_stamp)
        {
            self.code_stamp += 1;
        }
        if len == 0 || !(host >> 16..=(host + len - 1) >> 16).any(|p| self.texture_pages.contains(&p)) {
            return;
        }
        let mut hit = false;
        for t in self.textures.values_mut() {
            if t.host < host + len && host < t.host + t.size {
                t.checked = 0;
                t.direct = None;
                hit = true;
            }
        }
        if hit {
            self.hazard(host, host + len);
        }
    }

    /// Host memory from `lo` to `hi` changed in a way cached texture views over it must see.
    fn hazard(&mut self, lo: usize, hi: usize) {
        self.hazards += 1;
        if self.hazard_log.len() == 256 {
            self.hazard_log.drain(..128);
        }
        self.hazard_log.push((self.hazards, lo, hi));
    }

    fn unchanged(&self, generation: u64, host: usize, size: usize) -> bool {
        range_unchanged(&self.hazard_log, self.hazards, generation, host, size)
    }

    /// The program at `va`, translated for `stage` with `opts` if it was not.
    ///
    /// With THESEUS_SKIP_BAD_SHADERS set (a debugging aid), a program that does not translate is
    /// reported once and `None` is returned: the draw is skipped.
    fn shader(&mut self, stage: Stage, va: u64, opts: &Options) -> Option<usize> {
        if self.bad_programs.get(&va).is_some_and(|bad| bad.iter().any(|(s, o)| *s == stage && *o == *opts)) {
            return None;
        }
        // A known program whose code still is in guest memory, up to its end marker, needs no
        // second reading: the end is at the same place.
        let t0 = perf::start();
        let skip = if stage == Stage::Compute { 0x50 } else { 0 };
        if let Some(known) = self.programs.get(&va) {
            for &i in known {
                let sh = &self.shaders[i];
                if sh.stage != stage || sh.opts != *opts {
                    continue;
                }
                if sh.checked == self.code_stamp {
                    return (self.shaders[i].module != vk::ShaderModule::null()).then_some(i);
                }
                let len = (sh.code.len() - skip) as u64;
                if crate::gpu::mapped(va, len) == len {
                    let host = crate::gpu::translate(va, len);
                    // SAFETY: mapped guest memory.
                    let now = unsafe { std::slice::from_raw_parts(host, len as usize) };
                    if now == &sh.code[skip..] {
                        self.shaders[i].checked = self.code_stamp;
                        for p in WritePages::pages(host as usize, len as usize).take(65536) {
                            self.code_pages[p & 0xffff] = self.code_stamp;
                        }
                        perf::since(&perf::SHADER_NS, t0);
                        return (self.shaders[i].module != vk::ShaderModule::null()).then_some(i);
                    }
                }
            }
        }
        // A compute program has no header: it gets an empty one.
        let code = if stage == Stage::Compute {
            let mut code = vec![0u8; 0x50];
            code.extend(crate::gpu::read_code(va, 0));
            code
        } else {
            crate::gpu::read_program(va)
        };
        perf::since(&perf::SHADER_NS, t0);
        let known = self.programs.entry(va).or_default();
        if let Some(&i) = known
            .iter()
            .find(|&&i| self.shaders[i].stage == stage && self.shaders[i].opts == *opts && self.shaders[i].code == code)
        {
            return (self.shaders[i].module != vk::ShaderModule::null()).then_some(i);
        }
        let shader = match shader::translate(stage, &code, opts) {
            Ok(s) => s,
            // A compute program that does not translate is skipped: its launches are dropped.
            Err(e) if stage == Stage::Compute || env_flag!("THESEUS_SKIP_BAD_SHADERS") => {
                if let Some(dir) = std::env::var_os("THESEUS_DUMP_SHADERS") {
                    let _ = std::fs::write(std::path::Path::new(&dir).join(format!("bad-{va:x}.bin")), &code);
                }
                eprintln!("theseus: switch1: gpu: skipped the {stage:?} program at {va:#x}: {e}");
                self.bad_programs.entry(va).or_default().push((stage, opts.clone()));
                return None;
            }
            Err(e) => {
                if let Some(dir) = std::env::var_os("THESEUS_DUMP_SHADERS") {
                    let _ = std::fs::write(std::path::Path::new(&dir).join(format!("bad-{va:x}.bin")), &code);
                }
                fatal(format!("the {stage:?} program at {va:#x}: {e}"))
            }
        };
        // THESEUS_DUMP_SPIRV=<dir> writes each translated program as <dir>/<stage>-<address>.spv.
        if let Some(dir) = std::env::var_os("THESEUS_DUMP_SPIRV") {
            let bytes: Vec<u8> = shader.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stage:?}-{va:x}.spv")), bytes);
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{stage:?}-{va:x}.bin")), &code);
        }
        #[cfg(feature = "host")]
        let words_opt = self.binaries.spv_module(stage, &shader.spirv);
        #[cfg(not(feature = "host"))]
        let words_opt = self.binaries.module(stage, &shader.spirv);
        let Some(ref words) = words_opt else {
            // A missing binary stays missing until relaunch. Keep its translation so
            // subsequent draws still check for changed code but skip retranslation.
            known.push(self.shaders.len());
            self.shaders.push(Compiled {
                stage,
                template: None,
                opts: opts.clone(),
                code,
                module: vk::ShaderModule::null(),
                shader,
                checked: 0,
            });
            return None;
        };
        // SAFETY: the device accepts SPIR-V on desktop and precompiled words on the linked driver.
        let module = check(
            unsafe { self.gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) },
            "vkCreateShaderModule",
        );
        known.push(self.shaders.len());
        let template = Bindings::template(&self.gpu, self.pipelines.set_layout, &shader);
        self.shaders.push(Compiled { stage, template, opts: opts.clone(), code, module, shader, checked: 0 });
        Some(self.shaders.len() - 1)
    }

    /// A descriptor set from the slot's pools.
    fn descriptor_set(&mut self) -> vk::DescriptorSet {
        self.begin();
        let d = &self.gpu.device;
        let s = &mut self.slots[self.current];
        if s.next_set == s.sets.len() {
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(SETS * (shader::CBUFS + pipeline::STORAGE)),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(SETS * pipeline::TEXTURES),
            ];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
            // SAFETY: valid device and create info.
            let pool = check(unsafe { d.create_descriptor_pool(&info, None) }, "vkCreateDescriptorPool");
            s.pools.push(pool);
            let layouts = [self.pipelines.set_layout; SETS as usize];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
            // SAFETY: the fresh pool holds exactly SETS copies of this layout.
            s.sets.extend(check(unsafe { d.allocate_descriptor_sets(&info) }, "vkAllocateDescriptorSets"));
        }
        let set = s.sets[s.next_set];
        s.next_set += 1;
        set
    }

    /// The memory (host address and length) of the storage buffer whose descriptor is at byte
    /// `off` of the constant buffer at `cb0`, if it is set and mapped.
    fn storage_range(cb0: u64, off: u32) -> Option<(usize, usize)> {
        let [lo, hi, size, _] = read_words::<4>(cb0 + off as u64);
        let va = (hi as u64) << 32 | lo as u64;
        // Slots that are not descriptors (the shader names candidates) hold arbitrary words.
        if !va.is_multiple_of(4) {
            return None;
        }
        let len = if va == 0 { 0 } else { crate::gpu::mapped(va, size as u64) & !3 };
        (len != 0).then(|| (crate::gpu::translate(va, len) as usize, len as usize))
    }

    /// The descriptor set of program `i`, with the constant buffers it reads and its textures.
    fn descriptors(&mut self, i: usize, cbufs: &[(u64, u32)], data: &mut Bindings) -> vk::DescriptorSet {
        let mask = self.shaders[i].shader.cbufs;

        for (n, &(va, size)) in cbufs.iter().enumerate() {
            if mask >> n & 1 == 0 {
                continue;
            }
            if va == 0 || size == 0 {
                fatal(format!("a program reads constant buffer {n}, which is not bound"));
            }
            // Buffers are bound with their largest size (64 KiB) past the end of their memory;
            // only what the program can read is copied.
            let size = size.min(self.shaders[i].shader.cbuf_reach[n]);
            let (host, size) = self.mappings.span(va, size as u64);
            let size = size as u32;
            if size == 0 {
                fatal(format!("constant buffer {n} at {va:#x} is not mapped"));
            }
            let tcb = perf::start();
            // Read in place where only the program writes (between submissions, as on the
            // hardware): memory the command stream writes changes between the draws recorded
            // together, and in-place reads would make each such write wait for the GPU.
            let size = size as usize;
            let in_place = (host as u64).is_multiple_of(ALIGN)
                && !WritePages::pages(host, size).take(65536).any(|p| self.stream_pages[p & 0xffff]);
            let (buffer, offset) = match in_place.then(|| self.direct(host, size)).flatten() {
                Some(b) => b,
                None => self.guest(host, size),
            };
            let size = size as u32;
            perf::since(&perf::CBUF_NS, tcb);
            if env_flag!("THESEUS_TRACE_CBUF") {
                let words = Self::mem(host, (size as usize).min(0x1c0))
                    .chunks(4)
                    .map(|w| f32::from_le_bytes(w.try_into().unwrap()));
                eprintln!("[gpu]   cbuf {n} at {va:#x}: {:?}", words.collect::<Vec<_>>());
            }
            data.buffers[n] = vk::DescriptorBufferInfo { buffer, offset, range: size as u64 };
        }
        // Global memory: the storage buffers whose descriptors (address, size) the program finds
        // in constant buffer 0. One not set (or not mapped) is bound as a zeroed word, which the
        // program's address checks never select. A program that writes gets copies of its own,
        // whose changes are written to guest memory once it is done.
        let writes = self.shaders[i].shader.writes;
        let mut own: HashMap<(usize, usize), (vk::Buffer, u64)> = HashMap::default();
        for j in 0..self.shaders[i].shader.storage.len() {
            let off = self.shaders[i].shader.storage[j];
            let (buffer, offset, range) = match Self::storage_range(cbufs[0].0, off) {
                None => {
                    let (buffer, offset, dst) = self.stream(4);
                    dst.fill(0);
                    (buffer, offset, 4)
                }
                Some((host, len)) if writes && self.forward(host, len).is_some() => {
                    // A copy an earlier launch of this submission wrote: written in place, after
                    // what read it.
                    let k = self.forward_index(host, len).unwrap();
                    let (buffer, offset) = self.forward(host, len).unwrap();
                    self.barrier();
                    self.writebacks[k].again = true;
                    self.uploads.invalidate(host, len);
                    (buffer, offset, len as u64)
                }
                Some((host, len)) if writes => {
                    let (buffer, offset) = match own.get(&(host, len)) {
                        Some(&b) => b,
                        None => {
                            let gpu = self.on_gpu(host, len);
                            if !gpu {
                                self.settle(host, len);
                            }
                            let (buffer, offset, dst) = self.stream(len as u64);
                            copy_guest(&mut dst[..len], host);
                            let before = Self::mem(host, len).to_vec();
                            if gpu {
                                // What this submission's launches wrote there, which the program
                                // starts from (and writes back with its own changes).
                                self.compose(host, len, (buffer, offset));
                            }
                            let slot = self.current;
                            self.hazard(host, host + len);
                            self.write_pages.insert(host, len);
                            self.writebacks.push(Writeback {
                                slot,
                                host,
                                src: (buffer, offset),
                                back: None,
                                again: false,
                                before,
                            });
                            self.uploads.invalidate(host, len);
                            own.insert((host, len), (buffer, offset));
                            (buffer, offset)
                        }
                    };
                    (buffer, offset, len as u64)
                }
                Some((host, len)) => {
                    let (buffer, offset) = self.guest(host, len);
                    (buffer, offset, len as u64)
                }
            };
            data.storage[j] = vk::DescriptorBufferInfo { buffer, offset, range };
        }
        let Some(template) = self.shaders[i].template else { return self.descriptor_set() };
        // The set written last with this template, if it was made for the same entries in what
        // is being recorded (sets are not changed once written).
        let key = vk::Handle::as_raw(template);
        let sh = &self.shaders[i].shader;
        data.used(sh.cbufs, sh.storage.len(), sh.textures.len(), &mut self.set_words);
        if let Some((last, set, at)) = self.last_sets.get(&key)
            && *at == self.submitted
            && self.recording
            && *last == self.set_words
        {
            return *set;
        }
        let ttpl = perf::start();
        let set = self.descriptor_set();
        // SAFETY: the set is unused, and all entries in this shader's template
        // point at the corresponding initialized fields of data.
        unsafe { self.gpu.device.update_descriptor_set_with_template(set, template, std::ptr::from_ref(data).cast()) };
        perf::since(&perf::TPL_NS, ttpl);
        let at = self.submitted;
        match self.last_sets.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let e = e.get_mut();
                e.0.clone_from(&self.set_words);
                (e.1, e.2) = (set, at);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((self.set_words.clone(), set, at));
            }
        }
        set
    }

    /// The sampler of entry `w`, made if it was not.
    fn sampler(&mut self, w: &[u32; 8]) -> vk::Sampler {
        if let Some(&s) = self.samplers.get(w) {
            return s;
        }
        let tsc = Tsc::decode(w);
        let (mut info, custom) = textures::sampler(&self.gpu, &tsc)
            .unwrap_or_else(|e| fatal(format!("a sampler ({tsc:?}) with {e} is not implemented")));
        let mut border = vk::SamplerCustomBorderColorCreateInfoEXT::default();
        if let Some(c) = custom {
            border = border.custom_border_color(vk::ClearColorValue { float32: c });
            info = info.push_next(&mut border);
        }
        // SAFETY: valid device and create info.
        let s = check(unsafe { self.gpu.device.create_sampler(&info, None) }, "vkCreateSampler");
        self.samplers.insert(*w, s);
        s
    }

    /// The view and sampler of texture `t` of the program of `stage` (0 vertex, 1 fragment).
    fn sampled(&mut self, d: &Draw, stage: usize, t: &shader::Texture) -> (vk::ImageView, vk::Sampler) {
        self.sample(d.regs, &d.cbufs[stage], r_linked(d.regs), d.trace, stage, t)
    }

    /// The view and sampler of texture `t` of a program whose constant buffers are `cbufs`, with
    /// the pools the registers `r` point to.
    fn sample(
        &mut self,
        r: &[u32],
        cbufs: &[(u64, u32)],
        linked: bool,
        trace: bool,
        stage: usize,
        t: &shader::Texture,
    ) -> (vk::ImageView, vk::Sampler) {
        let slot = if t.cbuf == shader::TEXTURE_CBUF { r[0x982] as usize } else { t.cbuf as usize };
        let maps = crate::gpu::maps_generation();
        let mappings = &mut self.mappings;
        let mut word = |slot: usize, offset: u32| {
            let (cva, csize) = cbufs[slot.min(shader::CBUFS as usize - 1)];
            if slot >= shader::CBUFS as usize || cva == 0 || offset + 4 > csize {
                fatal(format!("a texture handle at {offset:#x} of constant buffer {slot}, which is not bound"));
            }
            match mappings.span(cva + offset as u64, 4) {
                // SAFETY: four bytes of mapped guest memory, maybe unaligned.
                (host, 4) => unsafe { std::ptr::read_unaligned(host as *const u32) },
                _ => read_words::<1>(cva + offset as u64)[0],
            }
        };
        let mut raw = word(slot, t.handle_offset);
        if let Some((slot, offset)) = t.or {
            raw |= word(slot as usize, offset);
        }
        let (ti, si) = tex::handle(raw, linked);
        if env_flag!("THESEUS_LIST_TEX")
            && (self.dump.as_ref().is_some_and(|(_, r)| r.contains(&self.draws))
                || self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs())))
        {
            // Debug: where each handle came from.
            eprintln!(
                "[handle] draw {} stage {stage} cbuf {} offset {:#x} or {:?} raw {raw:#x} linked {linked}",
                self.draws, t.cbuf as i32, t.handle_offset, t.or
            );
        }
        if ti > r[0x55f] || si > r[0x559] {
            fatal(format!(
                "texture handle {raw:#x} is past its pools ({:#x} headers, {:#x} samplers)",
                r[0x55f], r[0x559]
            ));
        }
        let header = va_of(r[0x55d], r[0x55e]);
        let sampler = va_of(r[0x557], r[0x558]);
        let tw = self.pinned[0].words::<8>(header, maps, ti as u64 * 32, (r[0x55f] as u64 + 1) * 32);
        let sw = self.pinned[1].words::<8>(sampler, maps, si as u64 * 32, (r[0x559] as u64 + 1) * 32);
        let registrations = if env_flag!("THESEUS_NVN_RECORD") {
            [textures::registration(header, ti, false, &tw), textures::registration(sampler, si, true, &sw)]
        } else {
            [0; 2]
        };
        // A header is often used with several samplers. Mix both indices and keep
        // two candidates per bucket, promoting the last hit to the front.
        let hash = ti.wrapping_mul(0x9e37_79b9) ^ si.wrapping_mul(0x85eb_ca6b);
        let slot = (hash >> 19) as usize * 2;
        let ordinary = !trace && !env_flag!("THESEUS_LIST_TEX") && !env_flag!("THESEUS_TRACE_CBUF");
        if ordinary {
            for index in slot..slot + 2 {
                let Some(hit) = &self.samples[index] else { continue };
                if hit.kind == t.kind
                    && hit.depth == t.depth
                    && hit.registrations == registrations
                    && hit.header == tw
                    && hit.sampler == sw
                    && self.epoch <= hit.direct.until
                    && self.unchanged(hit.generation, hit.direct.host, hit.direct.size)
                    && hit.direct.sources.iter().all(|(h, v)| self.targets.get(h).is_some_and(|t| t.version == *v))
                    // A remap to a smaller target may no longer hold the old guest texture.
                    && (hit.maps == maps
                        || crate::gpu::translate(hit.address, 1) as usize == hit.direct.host
                            && (hit.direct.size == 1
                                || crate::gpu::translate(hit.address, hit.direct.size as u64) as usize == hit.direct.host))
                {
                    let pair = hit.pair;
                    if index != slot {
                        self.samples.swap(slot, index);
                    }
                    let s = self.samples[slot].as_mut().unwrap();
                    s.generation = self.hazards;
                    s.maps = maps;
                    return pair;
                }
            }
        }
        let sampler_entry = sw;
        let tic = Tic::decode(&tw).unwrap_or_else(|e| fatal(format!("texture header {ti:#x}: {e}")));
        if !tic.normalized || tic.msaa != 0 {
            fatal(format!("a texture of unnormalized coordinates or multisamples ({tic:x?}) is not implemented"));
        }
        // The hardware ignores a sampler's comparison for a plain sample; Vulkan does not.
        let mut sw = sw;
        if !t.depth {
            sw[0] &= !(1 << 9);
        }
        if t.depth && Tsc::decode(&sw).compare.is_none() {
            fatal("a texture sampled with depth comparison by a sampler without it".to_string());
        }
        if trace {
            let live = self.targets.contains_key(&(crate::gpu::translate(tic.address, 1) as usize));
            let nonzero = textures::format(&tic).and_then(|f| {
                let (_, size) = tex::levels(&tic, f.bytes, f.block, 1).ok()?;
                let host = crate::gpu::translate(tic.address, size as u64) as usize;
                Some((size, Self::mem(host, size).iter().filter(|&&b| b != 0).count()))
            });
            eprintln!(
                "[gpu]   texture stage {stage} header {ti:#x} sampler {si:#x} {:#x} {}x{} {:?} fmt {:#x} types {:?} swizzle {:?} target {live} bytes/nonzero {nonzero:?}",
                tic.address, tic.width, tic.height, tic.kind, tic.format, tic.types, tic.swizzle
            );
        }
        let sampler = self.sampler(&sw);
        let ty = match t.kind {
            shader::TextureKind::D2 => vk::ImageViewType::TYPE_2D,
            shader::TextureKind::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            shader::TextureKind::Cube => vk::ImageViewType::CUBE,
            shader::TextureKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            shader::TextureKind::D3 => vk::ImageViewType::TYPE_3D,
            k => fatal(format!("{k:?} textures are not implemented")),
        };
        let tsc = Tsc::decode(&sw);
        let (view, direct) = self.texture(&tw, registrations[0], &tic, ty, t.depth, (tsc.min_lod, tsc.max_lod));
        if ordinary && let Some(direct) = direct {
            self.samples.swap(slot, slot + 1);
            self.samples[slot] = Some(Sample {
                registrations,
                header: tw,
                sampler: sampler_entry,
                kind: t.kind,
                depth: t.depth,
                address: tic.address,
                direct,
                generation: self.hazards,
                maps,
                pair: (view, sampler),
            });
        }
        (view, sampler)
    }

    /// A view of the texture of header `tw` (`tic`) of type `ty`, sampled with depth comparison
    /// if `compare`.
    /// `lods` is the sampler's level of detail range, which picks the levels that can be read.
    fn texture(
        &mut self,
        tw: &[u32; 8],
        registration: u64,
        tic: &Tic,
        ty: vk::ImageViewType,
        compare: bool,
        lods: (f32, f32),
    ) -> (vk::ImageView, Option<DirectView>) {
        use tex::Kind;
        let layers = match tic.kind {
            Kind::D2 | Kind::D2NoMipmap if tic.depth == 1 => 1,
            Kind::D2Array => tic.depth,
            Kind::D3 => 1,
            Kind::Cube if tic.depth == 1 => 6,
            Kind::CubeArray => 6 * tic.depth,
            _ => fatal(format!("a texture of type {:?} and depth {} is not implemented", tic.kind, tic.depth)),
        };
        if tic.base_layer != 0 {
            fatal(format!("a texture from layer {} is not implemented", tic.base_layer));
        }
        let view_layers = match ty {
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => (0, 1),
            vk::ImageViewType::CUBE => (0, 6),
            _ => (0, layers),
        };
        if view_layers.1 > layers {
            fatal(format!("a {ty:?} view of a texture of {layers} layers"));
        }
        let levels = |n: u32| {
            let first = tic.min_level.min(n - 1);
            (first, (tic.max_level.min(n - 1) + 1).saturating_sub(first).max(1))
        };

        // A target the GPU rendered there.
        let host = crate::gpu::translate(tic.address, 1) as usize;
        if env_flag!("THESEUS_LIST_TEX")
            && (self.dump.as_ref().is_some_and(|(_, r)| r.contains(&self.draws))
                || self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs())))
        {
            let t = self.targets.get(&host);
            eprintln!(
                "[tex] draw {} {:#x} fmt {:#x} {:?} {}x{} levels {} ({}..={}) depth {} types {:?} target {:?}",
                self.draws,
                tic.address,
                tic.format,
                tic.kind,
                tic.width,
                tic.height,
                tic.levels,
                tic.min_level,
                tic.max_level,
                tic.depth,
                tic.types,
                t.map(|t| (t.surface.width, t.surface.height, t.surface.depth))
            );
        }
        // A different sampler can reach different levels. Reuse only views whose entire
        // storage was clear of GPU writes, and only until the next hash check or new writer.
        if !compare
            && let Some(t) = self.textures.get(tw)
            && t.registration == registration
            && let Some((generation, kind, view)) = t.direct
            && ty == kind
            && t.host == host
            && self.epoch.wrapping_sub(t.checked) <= t.stable.min(23)
            && self.unchanged(generation, host, t.size)
            && crate::gpu::translate(tic.address, t.size as u64) as usize == host
        {
            let direct =
                DirectView { host, size: t.size, until: t.checked + t.stable.min(23), sources: Box::default() };
            self.textures.get_mut(tw).unwrap().direct = Some((self.hazards, ty, view));
            return (view, Some(direct));
        }
        // A texture of another shape than the color target at its address reads the target's
        // memory as the GPU would (below), with what the GPU rendered written back first.
        // (A depth buffer of the texture's size is its first layer and level: the rest is not
        // rendered to, see `part`.)
        // (An array or cube of color targets, one per layer, is copied together the same way.)
        let layered = layers > 1 && tic.levels == 1 && self.layered(host, tic, layers);
        let shaped = |s: &Surface| {
            (s.depth && ((s.width, s.height) == (tic.width, tic.height) || inside(s, s.bpp(), tic)))
                || ((tic.levels, layers) == (1, 1)
                    && ((s.width, s.height) == (tic.width, tic.height) || inside(s, s.bpp(), tic)))
                || layered
        };
        if let Some(target) = self.targets.get(&host).filter(|t| t.surface.depth || shaped(&t.surface)) {
            let s = target.surface;
            let whole = (s.width, s.height) == (tic.width, tic.height) && (tic.levels, layers) == (1, 1);
            if !shaped(&s) {
                fatal(format!("a texture ({tic:x?}) of a depth buffer ({s:x?}) of another shape"));
            }
            // A color target can only supply a single layer here, even for a cropped view.
            let version = target.version;
            let (image, span, sources) = if whole {
                (&mut self.targets.get_mut(&host).unwrap().image, 1, Box::default())
            } else {
                self.part(tw, host, tic, layers)
            };
            let (format, aspect, swizzle) = if s.depth {
                let z32 = (tic.format == 0x2f && image.format == vk::Format::D32_SFLOAT)
                    || (tic.format == 0x3a && image.format == vk::Format::D16_UNORM);
                if !z32
                    && (!textures::is_z24s8(tic)
                        || image.aspect != vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                {
                    fatal(format!("a texture ({tic:x?}) of depth buffer {s:x?} is not implemented"));
                }
                (image.format, vk::ImageAspectFlags::DEPTH, textures::swizzle(tic, true))
            } else {
                let f = textures::format(tic).filter(|f| !f.z24s8 && f.block == (1, 1) && f.bytes == s.bpp());
                let Some(f) = f else { fatal(format!("a texture ({tic:x?}) of target {s:x?} is not implemented")) };
                (f.vk, vk::ImageAspectFlags::COLOR, textures::swizzle(tic, false))
            };
            let v = View { ty, format, swizzle, aspect, levels: levels(tic.levels), layers: view_layers };
            if env_flag!("THESEUS_TRACE_CBUF") {
                eprintln!("[gpu]   target view {format:?} of {:?} swizzle {swizzle:?}", image.format);
            }
            if compare && !s.depth {
                let src = (image.image, image.format, image.width, image.height, image.levels, image.layers);
                return (self.compare_view(tw, src, version, &v), None);
            }
            // A whole target is sampled in place. A cropped or layered copy is current while
            // the targets it was copied from are, and no target was made or dropped over it.
            let view = image.view_of(&v).unwrap_or_else(|e| fatal(e));
            return (view, Some(DirectView { host, size: span, until: u64::MAX, sources }));
        }

        // Guest memory.
        let Some(f) = textures::format(tic) else {
            fatal(format!(
                "texture format {:#x} with components {:?}{} (at {:#x}) is not implemented",
                tic.format,
                tic.types,
                if tic.srgb { ", sRGB" } else { "" },
                tic.address
            ))
        };
        if f.z24s8 && compare {
            fatal(format!("depth comparison with a depth texture ({tic:x?}) no target holds is not implemented"));
        }
        let (list, size) = tex::levels(tic, f.bytes, f.block, layers)
            .unwrap_or_else(|e| fatal(format!("a texture with {e} is not implemented")));
        let host = crate::gpu::translate(tic.address, size as u64) as usize;
        // Targets over the texture: one that is exactly a level (and layer) of it, with what the GPU
        // rendered not in guest memory yet, is copied into the texture's image below; the rest are
        // written back first.
        let mut overlay = vec![];
        let over: Vec<usize> = overlaps(&self.target_ranges, host, size).iter().map(|&(h, _)| h).collect();
        let plain_guest = over.is_empty();
        let sources: Box<[(usize, u64)]> = over.iter().map(|h| (*h, self.targets[h].version)).collect();
        if !plain_guest {
            if over.iter().any(|h| self.targets[h].surface.depth) {
                fatal(format!("a texture ({tic:x?}) over part of a depth buffer is not implemented"));
            }
            let plain = f.astc.is_none() && !f.z24s8 && tic.kind != Kind::D3;
            for h in over {
                let t = &self.targets[&h];
                let s = t.surface;
                let at = plain
                    .then(|| {
                        list.iter().position(|l| {
                            // A block format's level is a target of one texel per block (the game
                            // compresses on the GPU): the copy is between size-compatible formats.
                            let (bw, bh) = f.block;
                            host + l.offset == t.host
                                && l.width % bw == 0
                                && l.height % bh == 0
                                && f.bytes == s.bpp()
                                && l.height / bh == s.height
                                // (A level narrower than its target: the pitch is rounded up to a
                                // gob, 64 bytes wide, and the game renders to the rounded size.)
                                && {
                                    let gob = (64 / f.bytes).max(1);
                                    (l.width / bw).div_ceil(gob) == s.width.div_ceil(gob)
                                }
                        })
                    })
                    .flatten();
                if self.drawing.contains(&h) {
                    if env_flag!("THESEUS_LIST_TEX")
                        && (self.dump.as_ref().is_some_and(|(_, r)| r.contains(&self.draws))
                            || self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs())))
                    {
                        eprintln!(
                            "[tex]   drawing to {h:#x} ({}x{}) over texture {host:#x}, levels at {:x?}",
                            t.surface.width,
                            t.surface.height,
                            list.iter().map(|l| (host + l.offset, l.width, l.height)).collect::<Vec<_>>()
                        );
                    }
                    if let Some(i) = at {
                        overlay.push((i, h, true));
                    }
                    continue;
                }
                if !t.newer {
                    continue;
                }
                match at {
                    Some(i) => overlay.push((i, h, false)),
                    None => {
                        if env_flag!("THESEUS_TRACE_FLUSH") {
                            eprintln!(
                                "[flush] for texture {}x{} fmt {:#x} {:?} levels {} layers {} at {:#x} (offset {:#x}, size {:#x}) over target {}x{} fmt {:#x} at {:#x}",
                                tic.width,
                                tic.height,
                                tic.format,
                                tic.kind,
                                tic.levels,
                                layers,
                                host,
                                0,
                                size,
                                s.width,
                                s.height,
                                s.format,
                                t.host
                            );
                        }
                        self.flush(t.host, t.size)
                    }
                }
            }
        }
        // Only the levels the sampler can reach have to hold what the GPU wrote there (a bloom
        // chain reads one level while it renders the next, over memory of targets of before); the
        // others are read again once the writes reach memory (`apply`).
        let first = tic.min_level + lods.0.max(0.0).floor() as u32;
        let last = (tic.min_level + lods.1.max(0.0).ceil() as u32).min(tic.max_level).min(tic.levels - 1);
        if first == 0 && last + 1 >= tic.levels {
            self.settle_texture(host, size);
        } else {
            for (k, l) in list.iter().enumerate() {
                let level = k as u32 % tic.levels;
                if level < first || level > last {
                    continue;
                }
                let end = list.get(k + 1).map_or(size, |n| n.offset);
                self.settle_texture(host + l.offset, end.saturating_sub(l.offset));
            }
        }
        let mem = Self::mem(host, size);
        let epoch = self.epoch;
        let fresh = !self.textures.contains_key(tw);
        if fresh {
            let g = self.gpu.clone();
            if !g.format_features(f.vk).contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                fatal(format!("{} cannot sample texture format {:?}", g.name, f.vk));
            }
            let cube = matches!(tic.kind, Kind::Cube | Kind::CubeArray);
            perf::add(&perf::DEVICE_SITES[5], 1);
            let image = Image::with(
                &g,
                &ImageInfo {
                    format: f.vk,
                    aspect: vk::ImageAspectFlags::COLOR,
                    width: tic.width,
                    height: tic.height,
                    depth: if tic.kind == Kind::D3 { tic.depth } else { 1 },
                    levels: tic.levels,
                    layers,
                    usage: vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    flags: if cube { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() },
                },
            )
            .unwrap_or_else(|e| fatal(e));
            self.texture_pages.extend((host >> 16)..=((host + size.max(1) - 1) >> 16));
            self.textures.insert(
                *tw,
                Texture {
                    registration,
                    image,
                    host,
                    size,
                    version: 0,
                    hash: 0,
                    checked: 0,
                    seen: 0,
                    direct: None,
                    stable: 0,
                    copied: HashMap::default(),
                    queued: false,
                    answer: None,
                },
            );
        }
        let t = &self.textures[tw];
        // A texture that has not changed for a while is checked every few submissions instead of at
        // each (up to 24): a change then shows up a fraction of a frame late, and re-hashing the
        // whole of memory every submission took a fifth of the render thread.
        if let Some(h) = t.answer.filter(|_| registration == t.registration) {
            let t = self.textures.get_mut(tw).unwrap();
            t.answer = None;
            if h == t.hash {
                t.stable += 1;
            } else {
                self.check_texture(tw, tic, &f, &list, mem, fresh, registration);
            }
        } else if !t.queued && (registration != t.registration || epoch.wrapping_sub(t.checked) > t.stable.min(23)) {
            let written = self.last_write(host, size);
            let t = self.textures.get_mut(tw).unwrap();
            if !fresh && registration == t.registration && written.is_some_and(|w| w <= t.seen) {
                (t.checked, t.stable) = (epoch, t.stable + 1);
                perf::add(&perf::HASHES_SKIPPED, 1);
            } else if !fresh && registration == t.registration && written.is_none() {
                (t.checked, t.queued) = (epoch, true);
                self.hasher.get_or_insert_with(Hasher::new).queue(*tw, host, size);
                perf::add(&perf::HASHES, 1);
                perf::add(&perf::HASH_BYTES, size as u64);
            } else {
                t.seen = self.write_scans;
                self.check_texture(tw, tic, &f, &list, mem, fresh, registration);
            }
        }
        // A level the draw renders to stays in the view, with what it held before the draw (as the
        // hardware reads it): the game builds a mip chain by rendering each level from another and
        // picks the level it reads with the sampler's LOD range (bloom: 1..1 to 4..4, the upsample
        // passes read the level below the one they draw), which a view cut short of the drawn level
        // would clamp to the wrong one. That copy is not kept as current: the draw changes it.
        let overlay_drawn = overlay.iter().any(|o| o.2);
        for (i, h, drawn) in overlay {
            let t = &self.targets[&h];
            if !t.newer {
                continue;
            }
            let (version, src, aspect) = (t.version, t.image.image, t.image.aspect);
            // (A target can be wider than its level: the pitch rounds up.)
            let (w, hh) =
                (t.surface.width.min(list[i].width / f.block.0), t.surface.height.min(list[i].height / f.block.1));
            if env_flag!("THESEUS_LIST_TEX")
                && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs()))
            {
                eprintln!(
                    "[tex]   overlay level {i} of {:#x} from target {h:#x} version {version} newer {} copied {:?}",
                    self.textures[tw].host,
                    t.newer,
                    self.textures[tw].copied.get(&i)
                );
            }
            if !drawn && self.textures[tw].copied.get(&i) == Some(&(h, version)) {
                continue;
            }
            self.barrier();
            let c = self.cmd();
            let region = vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .dst_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(i as u32 % tic.levels)
                        .base_array_layer(i as u32 / tic.levels)
                        .layer_count(1),
                )
                .extent(vk::Extent3D { width: w, height: hh, depth: 1 });
            let t = self.textures.get_mut(tw).unwrap();
            t.version = write_count();
            if drawn {
                t.copied.remove(&i);
            } else {
                t.copied.insert(i, (h, version));
            }
            // SAFETY: recording, outside rendering; both images are in GENERAL.
            unsafe {
                self.gpu.device.cmd_copy_image(
                    c,
                    src,
                    vk::ImageLayout::GENERAL,
                    t.image.image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                )
            };
        }
        let t = self.textures.get_mut(tw).unwrap();
        let v = View {
            ty,
            format: f.vk,
            swizzle: textures::swizzle(tic, f.z24s8),
            aspect: vk::ImageAspectFlags::COLOR,
            levels: levels(tic.levels),
            layers: view_layers,
        };
        if compare && !f.z24s8 {
            let i = &t.image;
            let src = (i.image, i.format, i.width, i.height, i.levels, i.layers);
            let version = t.version;
            return (self.compare_view(tw, src, version, &v), None);
        }
        let view = t.image.view_of(&v).unwrap_or_else(|e| fatal(e));
        // Pending target copies are queued only during target creation, which advances
        // hazards. Applying an existing write invalidates overlapping views in written().
        if !overlay_drawn
            && t.host == host
            && !compare
            && !self.pending.iter().any(|p| p.host < host + size && host < p.host + p.size)
            && !self.writebacks.iter().any(|w| w.host < host + size && host < w.host + w.before.len())
        {
            t.direct = Some((self.hazards, ty, view));
            return (view, Some(DirectView { host, size, until: t.checked + t.stable.min(23), sources }));
        }
        (view, None)
    }

    /// A view like `v` of a depth copy of color image `src` (image, format, width, height,
    /// levels, layers), for sampling with depth comparison: the hardware compares against an R16
    /// or R32F texture as it would against D16 or D32F. Vulkan compares only with depth formats.
    fn compare_view(
        &mut self,
        tw: &[u32; 8],
        src: (vk::Image, vk::Format, u32, u32, u32, u32),
        version: u64,
        v: &View,
    ) -> vk::ImageView {
        let (image, format, width, height, levels, layers) = src;
        let (depth, bpp) = match format {
            vk::Format::R16_UNORM => (vk::Format::D16_UNORM, 2u64),
            vk::Format::R32_SFLOAT => (vk::Format::D32_SFLOAT, 4),
            f => fatal(format!("depth comparison with a {f:?} texture is not implemented")),
        };
        let view = View {
            format: depth,
            aspect: vk::ImageAspectFlags::DEPTH,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            ..*v
        };
        if let Some(copy) = self.compare_copies.get_mut(tw)
            && copy.version == version
        {
            return copy.image.view_of(&view).unwrap_or_else(|e| fatal(e));
        }
        let compatible = self.compare_copies.get(tw).is_some_and(|copy| {
            let d = &copy.image;
            (d.format, d.width, d.height, d.levels, d.layers) == (depth, width, height, levels, layers)
        });
        if !compatible {
            let d = Image::with(
                &self.gpu,
                &ImageInfo {
                    format: depth,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    width,
                    height,
                    depth: 1,
                    levels,
                    layers,
                    usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    flags: vk::ImageCreateFlags::empty(),
                },
            )
            .unwrap_or_else(|e| fatal(e));
            let c = self.cmd();
            self.to_general(c, &d);
            let mut regions = vec![];
            let mut at = 0;
            for layer in 0..layers {
                for level in 0..levels {
                    let (w, h) = ((width >> level).max(1), (height >> level).max(1));
                    regions.push((at, level, layer, w, h));
                    at += (w as u64 * h as u64 * bpp).next_multiple_of(16);
                }
            }
            let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            perf::add(&perf::DEVICE_SITES[6], 1);
            let buf = Buffer::new(&self.gpu, at, usage).unwrap_or_else(|e| fatal(e));
            let copies = |aspect| {
                regions
                    .iter()
                    .map(|&(at, level, layer, w, h)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(at)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect)
                                    .mip_level(level)
                                    .base_array_layer(layer)
                                    .layer_count(1),
                            )
                            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    })
                    .collect::<Vec<_>>()
            };
            let copy = CompareCopy {
                image: d,
                buffer: buf,
                version,
                color: copies(vk::ImageAspectFlags::COLOR),
                depth: copies(vk::ImageAspectFlags::DEPTH),
            };
            if let Some(old) = self.compare_copies.insert(*tw, copy) {
                self.slots[self.current].images.push(old.image);
                self.slots[self.current].keep.push(old.buffer);
            }
        }
        // Order the previous buffer read and depth samples before reusing either resource.
        self.barrier();
        let c = self.cmd();
        let copy = &self.compare_copies[tw];
        // SAFETY: recording outside rendering, both images in GENERAL. Replaced resources
        // live until the slot completes.
        unsafe {
            self.gpu.device.cmd_copy_image_to_buffer(
                c,
                image,
                vk::ImageLayout::GENERAL,
                copy.buffer.buffer,
                &copy.color,
            )
        };
        self.barrier();
        let c = self.cmd();
        let copy = self.compare_copies.get_mut(tw).unwrap();
        // SAFETY: as above, with the transfer write visible to the transfer read.
        unsafe {
            self.gpu.device.cmd_copy_buffer_to_image(
                c,
                copy.buffer.buffer,
                copy.image.image,
                vk::ImageLayout::GENERAL,
                &copy.depth,
            )
        };
        copy.version = version;
        copy.image.view_of(&view).unwrap_or_else(|e| fatal(e))
    }

    /// Whether each of the `layers` layers of texture `tic` at `host` (of one level) is a color
    /// target of the texture's size, all of the same format.
    fn layered(&self, host: usize, tic: &Tic, layers: u32) -> bool {
        let Some(first) = self.targets.get(&host) else { return false };
        let s = first.surface;
        if s.depth || (s.width, s.height) != (tic.width, tic.height) {
            return false;
        }
        let Ok((list, _)) = tex::levels(tic, s.bpp(), (1, 1), layers) else { return false };
        (1..layers).all(|n| {
            list.get(n as usize).and_then(|l| self.targets.get(&(host + l.offset))).is_some_and(|o| {
                (o.surface.width, o.surface.height, o.surface.depth) == (s.width, s.height, false)
                    && o.image.format == first.image.format
            })
        })
    }

    /// The image of the top left of the target at `host` that texture header `tw` (`tic`)
    /// describes, copied again if the GPU wrote the target since. Each further layer of an array
    /// is the target where that layer lies in memory, when there is one of the same shape (the
    /// cascades of a shadow map are each rendered as a depth buffer of their own).
    /// Also the bytes of memory the texture covers (1 for a single layer) and the targets copied
    /// (host address and version).
    fn part(&mut self, tw: &[u32; 8], host: usize, tic: &Tic, layers: u32) -> (&mut Image, usize, Box<[(usize, u64)]>) {
        let t = &self.targets[&host];
        let (src, format, aspect) = (t.image.image, t.image.format, t.image.aspect);
        let first = t.surface;
        let mut srcs = vec![(0, src, t.version)];
        let mut hosts = vec![host];
        let mut span = 1;
        if layers > 1 {
            let (list, size) = tex::levels(tic, first.bpp(), (1, 1), layers).unwrap_or_default();
            span = size.max(1);
            for n in 1..layers {
                let Some(l) = list.get((n * tic.levels) as usize) else { break };
                let same = |o: &Target| {
                    (o.surface.width, o.surface.height, o.surface.depth) == (first.width, first.height, first.depth)
                        && o.image.format == format
                };
                if let Some(o) = self.targets.get(&(host + l.offset)).filter(|o| same(o)) {
                    srcs.push((n, o.image.image, o.version));
                    hosts.push(host + l.offset);
                }
            }
        }
        // Versions only grow: the newest write and the layer count change when any layer does.
        let version = srcs.iter().map(|s| s.2).max().unwrap_or(0) + srcs.len() as u64;
        let sources = hosts.iter().zip(&srcs).map(|(&h, s)| (h, s.2)).collect();
        let current = self.parts.get(tw).is_some_and(|p| p.host == host && p.image.format == format);
        if current && self.parts[tw].version == version {
            return (&mut self.parts.get_mut(tw).unwrap().image, span, sources);
        }
        if !current {
            let color = aspect == vk::ImageAspectFlags::COLOR;
            let cube = matches!(tic.kind, tex::Kind::Cube | tex::Kind::CubeArray);
            let mut flags = if color { vk::ImageCreateFlags::MUTABLE_FORMAT } else { vk::ImageCreateFlags::empty() };
            if cube {
                flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
            }
            perf::add(&perf::DEVICE_SITES[6], 1);
            let image = Image::with(
                &self.gpu,
                &ImageInfo {
                    format,
                    aspect,
                    width: tic.width,
                    height: tic.height,
                    depth: 1,
                    levels: tic.levels,
                    layers,
                    usage: vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    flags,
                },
            )
            .unwrap_or_else(|e| fatal(e));
            let c = self.cmd();
            self.to_general(c, &image);
            if let Some(old) = self.parts.insert(*tw, Part { image, host, version: 0 }) {
                // A remap can later restore the old host and target version.
                // Cached views must never name the retired copy in that case.
                self.hazard(old.host, old.host + 1);
                self.slots[self.current].images.push(old.image);
            }
        }
        self.barrier();
        let c = self.cmd();
        let sub = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let region = vk::ImageCopy::default().src_subresource(sub).dst_subresource(sub).extent(vk::Extent3D {
            width: tic.width,
            height: tic.height,
            depth: 1,
        });
        let p = self.parts.get_mut(tw).unwrap();
        p.version = version;
        for (n, src, _) in srcs {
            let dst = sub.base_array_layer(n);
            // SAFETY: recording, outside rendering; both images are in GENERAL.
            unsafe {
                self.gpu.device.cmd_copy_image(
                    c,
                    src,
                    vk::ImageLayout::GENERAL,
                    p.image.image,
                    vk::ImageLayout::GENERAL,
                    &[region.dst_subresource(dst)],
                )
            };
        }
        (&mut p.image, span, sources)
    }

    /// Records putting a new image into GENERAL into `c`.
    fn to_general(&self, c: vk::CommandBuffer, image: &Image) {
        let b = vk::ImageMemoryBarrier::default()
            .image(image.image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(image.range());
        let stage = (vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS);
        // SAFETY: recording; the image is new.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(c, stage.0, stage.1, vk::DependencyFlags::empty(), &[], &[], &[b])
        };
    }

    /// Copies the levels `list` of a texture out of guest memory `mem` into its image, Z24S8
    /// converted to floats and ASTC decoded as `f` says; a `fresh` image is put into GENERAL first.
    /// Hash a texture's memory and upload it again if it changed.
    #[allow(clippy::too_many_arguments)]
    fn check_texture(
        &mut self,
        tw: &[u32; 8],
        tic: &Tic,
        f: &textures::Format,
        list: &[tex::Level],
        mem: &[u8],
        fresh: bool,
        registration: u64,
    ) {
        let epoch = self.epoch;
        let t0 = perf::start();
        let h = tex::hash(mem);
        perf::add(&perf::HASHES, 1);
        perf::add(&perf::HASH_BYTES, mem.len() as u64);
        perf::since(&perf::HASH_NS, t0);
        if fresh || h != self.textures[tw].hash {
            let t0 = perf::start();
            self.upload(tw, tic, f, list, mem, fresh);
            perf::add(&perf::UPLOADS, 1);
            perf::since(&perf::UPLOAD_NS, t0);
        }
        let t = self.textures.get_mut(tw).unwrap();
        if fresh || h != t.hash {
            t.version = write_count();
            t.copied.clear();
            t.stable = 0;
        } else {
            t.stable += 1;
        }
        (t.hash, t.checked, t.registration) = (h, epoch, registration);
    }

    /// The last write scan that found a write in a 64 KiB block of the range, after scanning
    /// it (0: none yet), or `None` when the range is not watched.
    fn last_write(&mut self, host: usize, size: usize) -> Option<u64> {
        let mut ranges = [0u64; 32];
        // SAFETY: the buffer holds 16 pairs.
        let n = unsafe { write_watch_scan(host as u64, size.max(1) as u64, ranges.as_mut_ptr(), 16) };
        let n = usize::try_from(n).ok()?;
        self.write_scans += 1;
        for r in ranges[..2 * n].chunks(2) {
            for b in (r[0] as usize >> 16)..=((r[1] as usize - 1) >> 16) {
                self.block_writes.insert(b, self.write_scans);
            }
        }
        let blocks = (host >> 16)..=((host + size.max(1) - 1) >> 16);
        Some(blocks.filter_map(|b| self.block_writes.get(&b).copied()).max().unwrap_or(0))
    }

    fn upload(&mut self, tw: &[u32; 8], tic: &Tic, f: &textures::Format, list: &[tex::Level], mem: &[u8], fresh: bool) {
        let size = |l: &tex::Level| {
            if f.astc.is_some() {
                l.width as usize * l.height as usize * 4
            } else {
                l.row_bytes * l.rows * l.depth as usize
            }
        };
        let total: usize = list.iter().map(size).sum();
        let mut staging = pooled(&mut self.stage_pool, &self.gpu.clone(), total as u64, false);
        let bytes = staging.bytes();
        let mut regions = vec![];
        let mut at = 0;
        for (n, l) in list.iter().enumerate() {
            let len = size(l);
            if let Some(fp) = f.astc {
                let mut blocks = vec![0; l.row_bytes * l.rows];
                tex::read_level(tic, l, mem, &mut blocks);
                textures::astc_to_rgba8(&blocks, l.width, l.height, fp, &mut bytes[at..at + len]);
            } else {
                tex::read_level(tic, l, mem, &mut bytes[at..at + len]);
            }
            if f.z24s8 {
                textures::z24s8_to_float(&mut bytes[at..at + len]);
            }
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(at as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(n as u32 % tic.levels)
                            .base_array_layer(n as u32 / tic.levels)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: l.width, height: l.height, depth: l.depth }),
            );
            at += len;
        }
        if !fresh {
            self.barrier();
        }
        let c = self.cmd();
        let image = &self.textures[tw].image;
        if fresh {
            self.to_general(c, image);
        }
        // SAFETY: recording; the image is the texture's, the staging buffer lives until the slot
        // is done.
        unsafe {
            self.gpu.device.cmd_copy_buffer_to_image(c, staging.buffer, image.image, vk::ImageLayout::GENERAL, &regions)
        };
        self.slots[self.current].stage.push(staging);
    }

    /// Runs a compute launch. What its program writes to global memory reaches guest memory when
    /// the work is done (see [`Renderer::sync`]); programs that do not translate are skipped.
    pub fn dispatch(&mut self, d: &Dispatch) {
        perf::add(&perf::DISPATCHES, 1);
        if env_flag!("THESEUS_SKIP_COMPUTE") {
            return;
        }
        let count = d.grid.iter().map(|&n| n as u64).product::<u64>();
        if count == 0 || d.block.contains(&0) {
            return;
        }
        let opts = Options { descriptor_set: 0, local_size: d.block, shared_size: d.shared, ..Default::default() };
        let Some(i) = self.shader(Stage::Compute, d.program, &opts) else { return };
        if env_flag!("THESEUS_LIST_DRAWS")
            && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs()))
        {
            eprintln!(
                "[list] compute {:x} grid {:?} block {:?} shared {:#x} writes {} cbufs {:x?}",
                d.program,
                d.grid,
                d.block,
                d.shared,
                self.shaders[i].shader.writes,
                d.cbufs.iter().filter(|c| c.0 != 0).collect::<Vec<_>>()
            );
        }
        if d.grid.iter().any(|&n| n > 65535) || d.block.iter().product::<u32>() > 1024 || d.shared > 32768 {
            fatal(format!(
                "a compute launch of {:?} groups of {:?} with {:#x} bytes of shared memory",
                d.grid, d.block, d.shared
            ));
        }
        // What a launch of an earlier submission wrote to what this one reads has to be in guest
        // memory first; one of this submission's is read from its copy.
        let storage = self.shaders[i].shader.storage.clone();
        for &off in &storage {
            if let Some((host, len)) = Self::storage_range(d.cbufs[0].0, off)
                && !self.on_gpu(host, len)
            {
                self.settle(host, len);
            }
        }
        let mask = self.shaders[i].shader.cbufs;
        for (n, &(va, size)) in d.cbufs.iter().enumerate() {
            if mask >> n & 1 != 0 && va != 0 && size != 0 {
                let (host, len) = self.mappings.span(va, size as u64);
                let len = len as usize;
                if len != 0 && !self.on_gpu(host, len) {
                    self.settle(host, len);
                }
            }
        }
        let mut data = Bindings::default();
        for n in 0..self.shaders[i].shader.textures.len() {
            let t = self.shaders[i].shader.textures[n];
            data.image(n, self.sample(d.regs, &d.cbufs, d.linked, d.trace, 0, &t));
        }
        let set = self.descriptors(i, &d.cbufs, &mut data);
        let c = self.cmd();
        let pipe = self.pipelines.compute(&self.gpu, self.shaders[i].module);
        // SAFETY: recording outside a rendering; the set and what it binds live until the slot is
        // done.
        unsafe {
            let dev = &self.gpu.device;
            dev.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, self.pipelines.layout, 0, &[set], &[]);
            dev.cmd_dispatch(c, d.grid[0], d.grid[1], d.grid[2]);
        }
        if self.shaders[i].shader.writes {
            self.barrier();
            // Copies of what it wrote, to memory the CPU reads fast.
            for k in 0..self.writebacks.len() {
                let w = &mut self.writebacks[k];
                if w.back.is_some() && !w.again {
                    continue;
                }
                w.again = false;
                let (src, len) = (w.src, w.before.len() as u64);
                let back = match w.back.take() {
                    Some(b) => b,
                    None => {
                        let gpu = self.gpu.clone();
                        pooled(&mut self.read_pool, &gpu, len, true)
                    }
                };
                let region = vk::BufferCopy::default().src_offset(src.1).size(len);
                // SAFETY: recording; the buffers live until the slot is done; the barrier above
                // orders this copy after the launch and an earlier copy into `back`.
                unsafe { self.gpu.device.cmd_copy_buffer(c, src.0, back.buffer, &[region]) };
                self.writebacks[k].back = Some(back);
            }
        }
        if d.trace {
            eprintln!(
                "[gpu] dispatch {:?} x {:?} program {:#x} writes {}",
                d.grid, d.block, d.program, self.shaders[i].shader.writes
            );
        }
    }

    pub fn draw(&mut self, d: &Draw) {
        // THESEUS_SKIP_PROG=<hex>[,<hex>] drops the draws of those vertex programs, for debugging.
        static SKIP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        if let Some(v) = SKIP.get_or_init(|| std::env::var("THESEUS_SKIP_PROG").ok())
            && v.split(',').any(|p| p == format!("{:x}", d.vertex & 0xf_ffff_ffff))
        {
            return;
        }
        if d.touched(&ATTRIB_REGS) {
            self.memo.attribs = None;
        }
        if d.touched(&BLEND_REGS) {
            self.memo.blends = None;
        }
        let t = perf::start();
        let mut scratch = self.scratch.take().unwrap_or_default();
        self.draw_inner(d, &mut scratch);
        let tpost = perf::start();
        self.scratch = Some(scratch);
        self.since_submit += 1;
        if self.since_submit >= split_limit() {
            self.split();
        }
        perf::since(&perf::POST_NS, tpost);
        perf::add(&perf::DRAWS, 1);
        perf::since(&perf::DRAW_NS, t);
    }

    fn draw_inner(&mut self, d: &Draw, scratch: &mut DrawScratch) {
        let DrawScratch { colors, streams, extent, buffers, offsets, strides, blends, key, bindings } = scratch;
        colors.clear();
        streams.clear();
        extent.clear();
        buffers.clear();
        offsets.clear();
        strides.clear();
        key.attributes.clear();
        key.bindings.clear();
        key.colors.clear();
        let r = d.regs;
        // What compute programs wrote and this draw reads is waited for where it is read
        // (`settle`).
        for (reg, what) in [(0x4bb, "the alpha test"), (0x671, "logic operations"), (0x66f, "the depth bounds test")] {
            if r[reg] & 1 != 0 {
                fatal(format!("a draw with {what} is not implemented"));
            }
        }
        if r[0x286] != 0 && r[0x286] != 0x6420 {
            fatal(format!("viewport swizzle {:#x} is not implemented", r[0x286]));
        }

        // Programs.
        let vo = d.vertex_options_with(0, *self.memo.attribs.get_or_insert_with(|| d.attribs()));
        let fo = d.fragment_options(1);
        let (attribs, minus_one) = (vo.attribs, vo.depth_minus_one_to_one);
        let tprog = perf::start();
        let vi = self.shader(Stage::Vertex, d.vertex, &vo);
        let fi = d.fragment.map(|va| self.shader(Stage::Fragment, va, &fo));
        perf::since(&perf::PROG_NS, tprog);
        let (Some(vi), true) = (vi, fi != Some(None)) else {
            return;
        };
        let fi = fi.flatten();

        if env_flag!("THESEUS_SKIP_SMALL_TARGETS") && d.colors.iter().flatten().any(|s| s.width * s.height <= 256) {
            return;
        }
        // Attachments.
        let tatt = perf::start();
        let maps = crate::gpu::maps_generation();
        let memo = self.attachments.take().filter(|a| {
            (a.changed, a.maps, a.depth_surface) == (self.targets_changed, maps, d.depth) && a.surfaces == d.colors
        });
        let mut area = (u32::MAX, u32::MAX);
        let depth;
        if let Some(a) = memo {
            colors.extend_from_slice(&a.colors);
            self.drawing.clone_from(&a.drawing);
            area = a.area;
            depth = a.depth.map(|(host, out)| {
                self.targets.get_mut(&host).unwrap().version = write_count();
                out
            });
            self.attachments = Some(a);
        } else {
            let before = self.targets_changed;
            self.drawing.clear();
            for c in d.colors {
                colors.push(match *c {
                    Some(s) => {
                        let (_, _, kind) = color_format(s.format).unwrap();
                        let t = self.target(s);
                        t.newer = true;
                        area = (area.0.min(t.image.width), area.1.min(t.image.height));
                        let out = (t.image.view, t.image.format, kind);
                        let host = t.host;
                        self.drawing.push(host);
                        out
                    }
                    None => (vk::ImageView::null(), vk::Format::UNDEFINED, Kind::Float),
                });
            }
            let depth_at = d.depth.map(|s| {
                let t = self.target(s);
                t.newer = true;
                t.version = write_count();
                area = (area.0.min(t.image.width), area.1.min(t.image.height));
                (t.host, (t.image.view, t.image.format, t.image.aspect))
            });
            depth = depth_at.map(|d| d.1);
            // Finding a target may drop or write back another of this draw's: a lookup that changed
            // any is not remembered.
            let mut a = self.attachments.take().unwrap_or_default();
            a.changed = if self.targets_changed == before { self.targets_changed } else { u64::MAX };
            a.surfaces.clear();
            a.surfaces.extend_from_slice(d.colors);
            a.depth_surface = d.depth;
            (a.maps, a.area, a.depth) = (maps, area, depth_at);
            a.colors.clone_from(colors);
            a.drawing.clone_from(&self.drawing);
            self.attachments = Some(a);
        }
        if area.0 == u32::MAX {
            // Nothing to rasterize into: such a draw only has side effects through global stores,
            // which are not implemented (debt.md).
            static NOTED: std::sync::Once = std::sync::Once::new();
            NOTED.call_once(|| eprintln!("theseus: switch1: gpu: draws without color or depth targets are skipped"));
            return;
        }
        let has = |a| depth.is_some_and(|d| d.2.contains(a));
        perf::since(&perf::ATT_NS, tatt);

        // Textures, after the attachments (a draw may sample its depth buffer) and before what is
        // copied into the stream (finding one may submit what was recorded).
        let ttex = perf::start();
        let data = &mut **bindings;
        for (stage, i) in [Some(vi), fi].into_iter().flatten().enumerate() {
            for n in 0..self.shaders[i].shader.textures.len() {
                let t = self.shaders[i].shader.textures[n];
                data[stage].image(n, self.sampled(d, stage, &t));
            }
        }
        perf::since(&perf::TEX_NS, ttex);

        // Indices: copied, u8 widened to u16, the restart index made all ones; their range.
        let tind = perf::start();
        let topology = pipeline::topology(r[0x586] & 0xffff);
        let restart = r[0x591] & 1 != 0 && pipeline::restartable(topology);
        // Quads (topology 7) are drawn as two triangles each, through an index buffer.
        let quads = r[0x586] & 0xffff == 7;
        let (count, lo, hi, index) = if d.indexed || quads {
            let (count, first) = if d.indexed { (r[0x5f8], r[0x5f7] as u64) } else { (r[0x35e], r[0x35d] as u64) };
            let size = match r[0x5f6] {
                _ if !d.indexed => 4,
                0 => 1,
                1 => 2,
                2 => 4,
                f => fatal(format!("index format {f} is not implemented")),
            };
            if count == 0 {
                return;
            }
            let out_count = if quads { count / 4 * 6 } else { count };
            if out_count == 0 {
                return;
            }
            let (host, src): (usize, &[u8]) = if d.indexed {
                let bytes = count as u64 * size;
                let src = crate::gpu::translate(va_of(r[0x5f2], r[0x5f3]) + first * size, bytes) as usize;
                self.settle(src, bytes as usize);
                (src, Self::mem(src, bytes as usize))
            } else {
                (0, &[])
            };
            let wide = if d.indexed { size.max(2) as usize } else { 4 };
            let ty = if wide == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
            let base = if d.indexed { r[0x50d] as i32 as i64 } else { 0 };
            // Indices the host GPU reads as they are: 16 or 32 bits, aligned, with the restart
            // index Vulkan has (all ones) if any.
            let marker = restart.then_some(r[0x592]);
            let in_place = d.indexed
                && !quads
                && (size == 2 || size == 4)
                && host.is_multiple_of(size as usize)
                && marker.is_none_or(|m| m == u32::MAX >> (32 - 8 * size));
            if in_place && let Some((buf, off)) = self.direct(host, src.len()) {
                let (min, max) = match self.uploads.range(host, src.len(), marker) {
                    Some(range) => range,
                    None => {
                        let range = if size == 2 {
                            index_range(src, marker, |b| u16::from_le_bytes(b) as u32)
                        } else {
                            index_range(src, marker, u32::from_le_bytes)
                        };
                        self.uploads.ranges.insert((host, src.len(), marker), (self.uploads.generation, range));
                        range
                    }
                };
                if min > max {
                    return;
                }
                (count, min as i64 + base, max as i64 + base + 1, Some((buf, off, ty, -(min as i32))))
            } else {
                let (buf, off, dst) = self.stream(out_count as u64 * wide as u64);
                let (mut min, mut max) = (u32::MAX, 0);
                if !quads && size == 2 {
                    (min, max) = copy_indices(src, dst, marker, |b| u16::from_le_bytes(b) as u32);
                } else if !quads && size == 4 {
                    (min, max) = copy_indices(src, dst, marker, u32::from_le_bytes);
                } else {
                    let at = |i: usize| -> u32 {
                        if !d.indexed {
                            return (first as u32).wrapping_add(i as u32);
                        }
                        match size {
                            1 => src[i] as u32,
                            2 => u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32,
                            _ => u32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()),
                        }
                    };
                    for (k, out) in dst.chunks_exact_mut(wide).take(out_count as usize).enumerate() {
                        // A quad's vertices 0 1 2 3 make the triangles 0 1 2 and 0 2 3.
                        let i = if quads { k / 6 * 4 + [0, 1, 2, 0, 2, 3][k % 6] } else { k };
                        let mut v = at(i);
                        if restart && v == r[0x592] {
                            v = u32::MAX;
                        } else {
                            min = min.min(v);
                            max = max.max(v);
                        }
                        out.copy_from_slice(&v.to_le_bytes()[..wide]);
                    }
                }
                if min > max {
                    return;
                }
                (out_count, min as i64 + base, max as i64 + base + 1, Some((buf, off, ty, -(min as i32))))
            }
        } else {
            let (first, count) = (r[0x35d] as i64, r[0x35e]);
            if count == 0 {
                return;
            }
            (count, first, first + count as i64, None)
        };
        perf::since(&perf::INDICES_NS, tind);
        if lo < 0 {
            fatal(format!("a draw of vertices from {lo}"));
        }

        // Vertex attributes the program reads and the bindings they read from: a vertex stream,
        // or zeros (constant attributes and disabled streams).
        let tvb = perf::start();
        let reads = self.shaders[vi].shader.inputs;
        for loc in (0..32).filter(|l| reads >> l & 1 != 0) {
            let a = r[0x458 + loc];
            let s = (a & 0x1f) as usize;
            let (stream, format, offset) = if a >> 6 & 1 != 0 || r[0x700 + 4 * s] >> 12 & 1 == 0 {
                let f = match attribs[loc] {
                    AttribType::Float => vk::Format::R32_SFLOAT,
                    AttribType::Sint => vk::Format::R32_SINT,
                    AttribType::Uint => vk::Format::R32_UINT,
                };
                (None, f, 0)
            } else {
                let (f, bytes) = pipeline::attribute_format(a);
                let offset = a >> 7 & 0x3fff;
                (Some((s, offset + bytes)), f, offset)
            };
            let source = stream.map(|s| s.0);
            let b = streams.iter().position(|&x| x == source).unwrap_or_else(|| {
                streams.push(source);
                extent.push(0);
                streams.len() - 1
            });
            if let Some((_, end)) = stream {
                extent[b] = extent[b].max(end as u64);
            }
            key.attributes.push((loc as u32, b as u32, format, offset));
        }
        for (b, &stream) in streams.iter().enumerate() {
            let Some(s) = stream else {
                key.bindings.push(false);
                buffers.push(self.zero.buffer);
                offsets.push(0);
                strides.push(0);
                continue;
            };
            let v = &r[0x700 + 4 * s..];
            let (stride, addr) = (v[0] as u64 & 0xfff, va_of(v[1], v[2]));
            let limit = va_of(r[0x7c0 + 2 * s], r[0x7c1 + 2 * s]);
            let instanced = r[0x620 + s] & 1 != 0;
            if instanced && v[3] != 1 {
                fatal(format!("vertex stream {s} advances every {} instances, which is not implemented", v[3]));
            }
            // Per vertex from vertex `lo`; per instance from the base instance.
            let (first, n) =
                if instanced { (r[0x50e] as u64, d.instances as u64) } else { (lo as u64, (hi - lo) as u64) };
            let start = addr + first * stride;
            let end = (start + (n - 1) * stride + extent[b]).min(limit + 1);
            let (host, len) = self.mappings.span(start, end.saturating_sub(start));
            key.bindings.push(instanced);
            if len == 0 {
                buffers.push(self.zero.buffer);
                offsets.push(0);
                strides.push(0);
                continue;
            }
            let len = len as usize;
            let (buf, off) = match self.direct(host, len) {
                Some(b) => b,
                None => self.guest(host, len),
            };
            buffers.push(buf);
            offsets.push(off);
            strides.push(stride);
        }

        perf::since(&perf::VB_NS, tvb);
        let tdesc = perf::start();
        let mut sets = [vk::DescriptorSet::null(); 2];
        for (stage, i) in [Some(vi), fi].into_iter().flatten().enumerate() {
            sets[stage] = self.descriptors(i, &d.cbufs[stage], &mut data[stage]);
        }
        let sets = &sets[..1 + usize::from(fi.is_some())];
        perf::since(&perf::DESC_NS, tdesc);

        // The pipeline.
        let tpipe = perf::start();
        key.vertex = self.shaders[vi].module;
        key.fragment = fi.map(|f| self.shaders[f].module);
        key.class = pipeline::topology_class(topology);
        key.polygon = Key::polygon_mode(r);
        key.colors.extend(colors.iter().map(|c| c.1));
        key.depth = if has(vk::ImageAspectFlags::DEPTH) { depth.unwrap().1 } else { vk::Format::UNDEFINED };
        key.stencil = if has(vk::ImageAspectFlags::STENCIL) { depth.unwrap().1 } else { vk::Format::UNDEFINED };
        key.depth_clamp = Key::depth_clamp(r) && self.gpu.features.depth_clamp != 0;
        static NO_BLEND: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let no_blend = NO_BLEND
            .get_or_init(|| std::env::var("THESEUS_NO_BLEND").ok())
            .as_ref()
            .is_some_and(|v| *v == format!("{:x}", d.vertex & 0xf_ffff_ffff));
        // Blend states depend on the blend registers and the attachments' formats only.
        let same = |m: &Vec<(vk::Format, Kind)>| {
            m.len() == colors.len() && m.iter().zip(colors.iter()).all(|(m, c)| *m == (c.1, c.2))
        };
        if no_blend || !self.memo.blends.as_ref().is_some_and(same) {
            blends.clear();
            blends.extend(colors.iter().enumerate().map(|(i, c)| {
                let mut b = pipeline::blend_attachment(r, i);
                if no_blend {
                    b = b.blend_enable(false);
                }
                // Integer formats do not blend.
                if c.2 == Kind::Float || c.1 == vk::Format::UNDEFINED { b } else { b.blend_enable(false) }
            }));
            key.set_blends(blends);
            let m = self.memo.blends.get_or_insert_default();
            m.clear();
            m.extend(colors.iter().map(|c| (c.1, c.2)));
            if no_blend {
                self.memo.blends = None;
            }
        }
        let pipe = match &mut self.memo.pipeline {
            Some((k, p)) if *k == *key => *p,
            memo => {
                let p = self.pipelines.get(&self.gpu, key);
                match memo {
                    Some((k, old)) => {
                        k.clone_from(key);
                        *old = p;
                    }
                    None => *memo = Some((key.clone(), p)),
                }
                p
            }
        };
        perf::since(&perf::PIPE_NS, tpipe);

        let tcmd = perf::start();
        // The dynamic rendering, unless the last draw's is still open.
        let depth_view = depth.map(|d| (d.0, d.2));
        let views = colors.iter().map(|c| c.0);
        if !self
            .pass
            .as_ref()
            .is_some_and(|p| p.area == area && p.depth == depth_view && views.clone().eq(p.colors.iter().copied()))
        {
            let pass = Pass {
                pipeline: None,
                sets: None,
                stencil: None,
                raster: None,
                depth_state: None,
                colors: views.collect(),
                depth: depth_view,
                area,
            };
            self.barrier();
            let c = self.cmd();
            let att = |view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            };
            let catt: Vec<_> = pass.colors.iter().map(|&v| att(v)).collect();
            let datt = att(depth.map_or(vk::ImageView::null(), |d| d.0));
            let mut info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D { width: area.0, height: area.1 },
                })
                .layer_count(1)
                .color_attachments(&catt);
            if has(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&datt);
            }
            if has(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&datt);
            }
            // SAFETY: recording, with valid attachments in GENERAL.
            unsafe { self.gpu.device.cmd_begin_rendering(c, &info) };
            perf::add(&perf::PASSES, 1);
            self.pass = Some(pass);
        }
        let c = self.slots[self.current].cmd;

        let dev = &self.gpu.device;
        // Viewport 0 and scissor 0. With the origin at the lower left, both are flipped by the
        // surface clip's height.
        let f = |i: usize| f32::from_bits(r[i]);
        let (sx, sy, sz, tx, ty, tz) = (f(0x280), f(0x281), f(0x282), f(0x283), f(0x284), f(0x285));
        let clip_h = (r[0x3fe] >> 16) as f32;
        let lower_left = r[0x4eb] & 1 != 0;
        let (x, w) = (tx - sx, 2.0 * sx);
        let (mut y, mut h) = (ty - sy, 2.0 * sy);
        if lower_left {
            if sy < 0.0 && y >= clip_h {
                y = clip_h - y;
            } else {
                y += clip_h;
            }
            h = -h;
        }
        let reduce = if minus_one { 1.0 } else { 0.0 };
        let viewport = vk::Viewport {
            x,
            y,
            width: if w != 0.0 { w } else { 1.0 },
            height: if h != 0.0 { h } else { 1.0 },
            min_depth: (tz - sz * reduce).clamp(0.0, 1.0),
            max_depth: (tz + sz).clamp(0.0, 1.0),
        };
        let mut scissor = [0, 0, area.0, area.1];
        if r[0x380] & 1 != 0 {
            let (x0, x1, mut y0, mut y1) = (r[0x381] & 0xffff, r[0x381] >> 16, r[0x382] & 0xffff, r[0x382] >> 16);
            if lower_left {
                let ch = r[0x3fe] >> 16;
                (y0, y1) = (ch.saturating_sub(y1), ch.saturating_sub(y0));
            }
            scissor = [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)];
        }
        let scissor = vk::Rect2D {
            offset: vk::Offset2D {
                x: scissor[0].min(i32::MAX as u32) as i32,
                y: scissor[1].min(i32::MAX as u32) as i32,
            },
            extent: vk::Extent2D { width: scissor[2].min(1 << 16), height: scissor[3].min(1 << 16) },
        };

        let depth_test = has(vk::ImageAspectFlags::DEPTH) && r[0x4b3] & 1 != 0;
        let stencil_test = has(vk::ImageAspectFlags::STENCIL) && r[0x4e0] & 1 != 0;
        let bias_enable = match key.class {
            vk::PrimitiveTopology::POINT_LIST => r[0x370],
            vk::PrimitiveTopology::LINE_LIST => r[0x371],
            _ => r[0x372],
        } & 1
            != 0;
        let bias_clamp = f(0x61f);
        if bias_enable && bias_clamp != 0.0 && self.gpu.features.depth_bias_clamp == 0 {
            fatal(format!("{} cannot clamp depth bias", self.gpu.name));
        }

        // SAFETY: recording inside the rendering; the pipeline matches its attachments, and what
        // the draw reads lives until the slot is done.
        unsafe {
            let pass = self.pass.as_mut().unwrap();
            if pass.pipeline != Some(pipe) {
                dev.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipe);
                pass.pipeline = Some(pipe);
            }
            let bound = [sets[0], sets.get(1).copied().unwrap_or_default()];
            if pass.sets != Some(bound) {
                pass.sets = Some(bound);
                dev.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::GRAPHICS, self.pipelines.layout, 0, sets, &[]);
            }
            if !buffers.is_empty() {
                dev.cmd_bind_vertex_buffers2(c, 0, buffers, offsets, None, Some(strides));
            }
            // Compare the original bits so signed zero in viewport and bias inputs survives.
            let raster = [
                r[0x280],
                r[0x281],
                r[0x282],
                r[0x283],
                r[0x284],
                r[0x285],
                r[0x35f],
                r[0x3fe],
                r[0x4eb],
                r[0x380],
                r[0x381],
                r[0x382],
                topology.as_raw() as u32,
                restart as u32,
                r[0x646],
                r[0x647],
                r[0x648],
            ];
            if pass.raster != Some(raster) {
                pass.raster = Some(raster);
                dev.cmd_set_viewport(c, 0, &[viewport]);
                dev.cmd_set_scissor(c, 0, &[scissor]);
                dev.cmd_set_line_width(c, 1.0);
                dev.cmd_set_primitive_topology(c, topology);
                dev.cmd_set_primitive_restart_enable(c, restart);
                dev.cmd_set_cull_mode(c, pipeline::cull_mode(r[0x646], r[0x648]));
                dev.cmd_set_front_face(c, pipeline::front_face(r[0x647], r[0x4eb]));
            }
            // With the test off the hardware writes depth only from a program that exports it (a
            // full-screen pass that reads the depth it renders over would flatten it otherwise);
            // Vulkan writes only with the test on, which then always passes.
            let exports = fi.is_some_and(|f| self.shaders[f].shader.depth);
            let depth_write = has(vk::ImageAspectFlags::DEPTH) && r[0x4ba] & 1 != 0 && (depth_test || exports);
            let depth_state = [
                depth_test as u32,
                depth_write as u32,
                r[0x4c3],
                bias_enable as u32,
                r[0x56f],
                r[0x61f],
                r[0x55b],
                r[0x4c7],
                r[0x4c8],
                r[0x4c9],
                r[0x4ca],
            ];
            if pass.depth_state != Some(depth_state) {
                pass.depth_state = Some(depth_state);
                dev.cmd_set_depth_test_enable(c, depth_test || depth_write);
                dev.cmd_set_depth_write_enable(c, depth_write);
                dev.cmd_set_depth_compare_op(
                    c,
                    if depth_test { pipeline::compare(r[0x4c3]) } else { vk::CompareOp::ALWAYS },
                );
                dev.cmd_set_depth_bias_enable(c, bias_enable);
                dev.cmd_set_depth_bias(
                    c,
                    f(0x56f) / 2.0,
                    if self.gpu.features.depth_bias_clamp != 0 { bias_clamp } else { 0.0 },
                    f(0x55b),
                );
                dev.cmd_set_blend_constants(c, &[f(0x4c7), f(0x4c8), f(0x4c9), f(0x4ca)]);
            }
            // All graphics pipelines use dynamic stencil state. A new pass starts
            // with no remembered state, even after splitting a command buffer.
            let stencil = [
                stencil_test as u32,
                r[0x565],
                r[0x4e1],
                r[0x4e2],
                r[0x4e3],
                r[0x4e4],
                r[0x4e5],
                r[0x4e6],
                r[0x4e7],
                r[0x566],
                r[0x567],
                r[0x568],
                r[0x569],
                r[0x3d5],
                r[0x3d6],
                r[0x3d7],
            ];
            if pass.stencil != Some(stencil) {
                pass.stencil = Some(stencil);
                dev.cmd_set_stencil_test_enable(c, stencil_test);
                // Front: ops 0x4e1-0x4e4, reference 0x4e5, compare mask 0x4e6, write mask 0x4e7.
                // Back, with two-sided stencil (0x565): ops 0x566-0x569, reference, write and compare
                // masks 0x3d5-0x3d7.
                let two = r[0x565] & 1 != 0;
                let faces = [
                    (vk::StencilFaceFlags::FRONT, 0x4e1, [0x4e5, 0x4e6, 0x4e7]),
                    (
                        vk::StencilFaceFlags::BACK,
                        if two { 0x566 } else { 0x4e1 },
                        if two { [0x3d5, 0x3d7, 0x3d6] } else { [0x4e5, 0x4e6, 0x4e7] },
                    ),
                ];
                for (face, ops, [reference, compare_mask, write_mask]) in faces {
                    if stencil_test {
                        dev.cmd_set_stencil_op(
                            c,
                            face,
                            pipeline::stencil_op(r[ops]),
                            pipeline::stencil_op(r[ops + 2]),
                            pipeline::stencil_op(r[ops + 1]),
                            pipeline::compare(r[ops + 3]),
                        );
                    } else {
                        let k = vk::StencilOp::KEEP;
                        dev.cmd_set_stencil_op(c, face, k, k, k, vk::CompareOp::ALWAYS);
                    }
                    dev.cmd_set_stencil_reference(c, face, r[reference] & 0xff);
                    dev.cmd_set_stencil_compare_mask(c, face, r[compare_mask] & 0xff);
                    dev.cmd_set_stencil_write_mask(c, face, r[write_mask] & 0xff);
                }
            }
            match index {
                Some((buf, off, ty, vertex_offset)) => {
                    dev.cmd_bind_index_buffer(c, buf, off, ty);
                    dev.cmd_draw_indexed(c, count, d.instances, 0, vertex_offset, 0);
                }
                None => dev.cmd_draw(c, count, d.instances, 0, 0),
            }
        }
        perf::since(&perf::CMD_NS, tcmd);
        // A comparison or cropped view sampled by this draw holds the pre-draw pixels.
        // Publish the new color versions only after recording the draw.
        for host in &self.drawing {
            if let Some(target) = self.targets.get_mut(host) {
                target.version = write_count();
            }
        }
        if d.trace {
            eprintln!(
                "[gpu] draw {} {topology:?} {count} x{} {} vertices {lo}..{hi}, area {area:?}, programs {:#x} {:x?}",
                self.draws,
                d.instances,
                if d.indexed { "indexed" } else { "direct" },
                d.vertex,
                d.fragment
            );
            eprintln!(
                "[gpu]   regs scale {:?} translate {:?} origin {} clipheight {} reduce {} front {:#x}",
                (sx, sy, sz),
                (tx, ty, tz),
                r[0x4eb],
                r[0x3fe] >> 16,
                minus_one,
                r[0x647]
            );
            eprintln!(
                "[gpu]   viewport {:?} scissor {:?} cull {:#x}/{:#x}/{:#x} colors {:?} targets {:x?} blend {:?} depth {depth_test}",
                (viewport.x, viewport.y, viewport.width, viewport.height),
                (scissor.offset.x, scissor.offset.y, scissor.extent.width, scissor.extent.height),
                r[0x646],
                r[0x647],
                r[0x648],
                blends.iter().map(|b| b.color_write_mask.as_raw()).collect::<Vec<_>>(),
                d.colors.iter().map(|c| c.as_ref().map(|c| (c.va, c.format))).collect::<Vec<_>>(),
                blends
                    .iter()
                    .map(|b| (b.blend_enable, b.src_color_blend_factor.as_raw(), b.dst_color_blend_factor.as_raw()))
                    .collect::<Vec<_>>(),
            );
        }
        if env_flag!("THESEUS_LIST_DRAWS")
            && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs()))
        {
            eprintln!(
                "[list] {} {}x{} v{:x} f{:x} colors {:x?} {topology:?} n{count} x{} z{} s{} zc{:#x} zw{} blend {:?} mask {:?} sc {:?} vp {:?} zeta {:x?} zr {:?} bias {} clip {:#x}",
                self.draws,
                area.0,
                area.1,
                d.vertex & 0xf_ffff_ffff,
                d.fragment.map(|f| f & 0xf_ffff_ffff).unwrap_or(0),
                d.colors.iter().flatten().map(|c| (c.va & 0xf_ffff_ffff, c.format)).collect::<Vec<_>>(),
                d.instances,
                depth_test as u8,
                stencil_test as u8,
                r[0x4c3],
                r[0x4ba] & 1,
                blends.first().map(|b| (
                    b.blend_enable,
                    b.src_color_blend_factor.as_raw(),
                    b.dst_color_blend_factor.as_raw()
                )),
                blends.iter().map(|b| b.color_write_mask.as_raw()).collect::<Vec<_>>(),
                (scissor.offset.x, scissor.offset.y, scissor.extent.width, scissor.extent.height),
                (viewport.x, viewport.y, viewport.width, viewport.height),
                d.depth.as_ref().map(|z| (z.va & 0xf_ffff_ffff, z.format)),
                (viewport.min_depth, viewport.max_depth),
                bias_enable,
                r[0x64f]
            );
            for (st, set) in d.cbufs.iter().enumerate() {
                let mut h = 0xcbf29ce484222325u64;
                let mut vas = vec![];
                for &(va, size) in set {
                    if va == 0 || size == 0 {
                        continue;
                    }
                    let len = crate::gpu::mapped(va, size as u64).min(0x400) as usize;
                    vas.push(va);
                    if len != 0 {
                        // SAFETY: mapped guest memory.
                        let b = unsafe {
                            std::slice::from_raw_parts(crate::gpu::translate(va, len as u64) as *const u8, len)
                        };
                        for &x in b {
                            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
                        }
                    }
                }
                eprintln!("[list]   stage {st} cbuf hash {h:x} {:x?}", vas);
                if let Some(&(va, size)) = set.get(3).filter(|c| c.0 != 0 && c.1 != 0) {
                    let len = crate::gpu::mapped(va, size as u64).min(0x40) as usize;
                    if len != 0 {
                        // SAFETY: mapped guest memory.
                        let w = unsafe {
                            std::slice::from_raw_parts(crate::gpu::translate(va, len as u64) as *const f32, len / 4)
                        };
                        eprintln!("[list]   stage {st} cbuf 3 {:?}", w);
                    }
                }
            }
        }
        // THESEUS_DUMP_AREA=<width>x<height> keeps only the draws of that area.
        let only = || {
            std::env::var("THESEUS_DUMP_AREA").map_or(true, |v| v == format!("{}x{}", area.0, area.1))
                && std::env::var("THESEUS_DUMP_TARGET").map_or(true, |v| {
                    d.colors.iter().flatten().any(|c| v.split(',').any(|t| t == format!("{:x}", c.va & 0xf_ffff_ffff)))
                })
                && std::env::var("THESEUS_DUMP_PROG")
                    .map_or(true, |v| v.split(',').any(|p| p == format!("{:x}", d.vertex & 0xf_ffff_ffff)))
        };
        if let Some((dir, range)) = self.dump.clone()
            && self
                .dump_secs
                .as_ref()
                .map_or(range.contains(&self.draws), |r| r.contains(&self.started.elapsed().as_secs()))
                | crate::DUMP_ON.load(std::sync::atomic::Ordering::Relaxed)
            && only()
        {
            // THESEUS_DUMP_LIMIT=<n> stops after n draws.
            static DUMPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let limit =
                std::env::var("THESEUS_DUMP_LIMIT").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(u64::MAX);
            // THESEUS_DUMP_STEP=<n> writes every nth draw only.
            let step = std::env::var("THESEUS_DUMP_STEP").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1).max(1);
            // THESEUS_DUMP_FIRST=1 writes only the first draw of each vertex program.
            static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
            let first = !env_flag!("THESEUS_DUMP_FIRST") || {
                let mut seen = SEEN.lock().unwrap();
                let new = !seen.contains(&d.vertex);
                if new {
                    seen.push(d.vertex);
                }
                new
            };
            let n = if first { DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { u64::MAX };
            let skip = n >= limit || !n.is_multiple_of(step) || !first;
            let targets = std::env::var("THESEUS_DUMP_TARGET").ok();
            for (i, s) in d.colors.iter().enumerate().filter(|_| !skip) {
                // With THESEUS_DUMP_TARGET set, only those of the draw's targets are written.
                if let Some(s) = s.filter(|s| {
                    targets.as_ref().is_none_or(|v| v.split(',').any(|t| t == format!("{:x}", s.va & 0xf_ffff_ffff)))
                }) {
                    self.write_out(
                        &s,
                        &dir.join(format!("draw-{:06}-{i}-{:x}-v{:x}.png", self.draws, s.va, d.vertex & 0xf_ffff_ffff)),
                    );
                }
            }
        }
        // THESEUS_DUMP_DEPTH=1: the depth buffer of each dumped draw too.
        if let Some((dir, range)) = self.dump.clone()
            && env_flag!("THESEUS_DUMP_DEPTH")
            && self
                .dump_secs
                .as_ref()
                .map_or(range.contains(&self.draws), |r| r.contains(&self.started.elapsed().as_secs()))
            && only()
            && let Some(z) = d.depth
        {
            let step = std::env::var("THESEUS_DUMP_STEP").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1).max(1);
            if self.draws.is_multiple_of(step) {
                self.write_depth(&z, &dir.join(format!("depth-{:06}-{:x}.png", self.draws, z.va & 0xf_ffff_ffff)));
            }
        }
        // THESEUS_DUMP_CBUF=1: with the dump window and filters above, also prints the fragment
        // stage's constant buffer 0 and the first words of the global memory its descriptors name.
        if self.dump.is_some()
            && env_flag!("THESEUS_DUMP_CBUF")
            && self.dump_secs.as_ref().is_some_and(|r| r.contains(&self.started.elapsed().as_secs()))
            && only()
            && let (cb0, size) = d.cbufs[1][0]
            && cb0 != 0
        {
            let words = Self::mem(crate::gpu::translate(cb0, size as u64) as usize, size as usize)
                .chunks(4)
                .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>();
            eprintln!("[cbuf] draw {} cb0 {cb0:x} {size:#x}: {:?}", self.draws, &words[..words.len().min(64)]);
            let (c3, size3) = d.cbufs[1][3];
            if c3 != 0 {
                let w = Self::mem(crate::gpu::translate(c3, size3 as u64) as usize, (size3 as usize).min(160));
                let hex = w
                    .chunks(4)
                    .map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap())))
                    .collect::<Vec<_>>();
                eprintln!("[cbuf] draw {} c3 {c3:x}: {}", self.draws, hex.join(" "));
            }
            for k in 0..(size / 16) {
                if let Some((host, len)) = Self::storage_range(cb0, k * 16) {
                    let w = Self::mem(host, len.min(64))
                        .chunks(4)
                        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    eprintln!("[cbuf]   +{:#x} len {len:#x}: {w:?}", k * 16);
                }
            }
        }
        // THESEUS_DUMP_SAMPLED=<hex address>,..: with the dump window and filters above, also
        // writes those targets (what the draw samples, say) as they are before the draw is recorded.
        if let Some((dir, range)) = self.dump.clone()
            && let Ok(v) = std::env::var("THESEUS_DUMP_SAMPLED")
            && self
                .dump_secs
                .as_ref()
                .map_or(range.contains(&self.draws), |r| r.contains(&self.started.elapsed().as_secs()))
            && only()
        {
            for va in v.split(',').filter_map(|a| u64::from_str_radix(a, 16).ok()) {
                let host = crate::gpu::translate(va, 1) as usize;
                if let Some(t) = self.targets.get(&host).filter(|t| !t.surface.depth) {
                    let s = t.surface;
                    self.write_out(&s, &dir.join(format!("sampled-{:06}-{va:x}.png", self.draws)));
                } else {
                    eprintln!("[dump] draw {} {va:x} (host {host:x}) is not a color target", self.draws);
                }
            }
        }
        self.draws += 1;
    }

    /// Writes depth target `s` (D32F or D16) to a PNG file at `path` as grey, white near and black
    /// far on a logarithmic scale of 1 - depth, for debugging.
    fn write_depth(&mut self, s: &Surface, path: &std::path::Path) {
        let host = crate::gpu::translate(s.va, 1) as usize;
        let Some(t) = self.targets.get(&host) else { return };
        let (img, format, w, h) = (t.image.image, t.image.format, t.image.width, t.image.height);
        let bpp = match format {
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT => 4,
            vk::Format::D16_UNORM => 2,
            _ => return,
        };
        let mut buf = Buffer::readback(&self.gpu, w as u64 * h as u64 * bpp, vk::BufferUsageFlags::TRANSFER_DST)
            .unwrap_or_else(|e| fatal(e));
        self.barrier();
        let c = self.cmd();
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::DEPTH).layer_count(1),
            )
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        // SAFETY: recording; the buffer is read once the work is done.
        unsafe { self.gpu.device.cmd_copy_image_to_buffer(c, img, vk::ImageLayout::GENERAL, buf.buffer, &[region]) };
        self.barrier();
        self.finish();
        let d: Vec<f32> = if format == vk::Format::D24_UNORM_S8_UINT {
            buf.bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| (u32::from_le_bytes(*b) & 0x00ff_ffff) as f32 / 16777215.0)
                .collect()
        } else if bpp == 4 {
            buf.bytes().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
        } else {
            buf.bytes().as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b) as f32 / 65535.0).collect()
        };
        let mut rgba = Vec::with_capacity(d.len() * 4);
        for v in d {
            let g = (255.0 * (1.0 - (1.0 - v + 1e-7).ln() / 1e-7f32.ln())).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
        std::fs::write(path, crate::png::encode(&rgba, w, h))
            .unwrap_or_else(|e| fatal(format!("{}: {e}", path.display())));
    }

    /// Writes color target `s` to a PNG file at `path`, for debugging.
    fn write_out(&mut self, s: &Surface, path: &std::path::Path) {
        let host = crate::gpu::translate(s.va, 1) as usize;
        let t = &self.targets[&host];
        let (img, format, w, h) = (t.image.image, t.image.format, t.image.width, t.image.height);
        let bpp = s.bpp() as u64;
        let mut buf = Buffer::readback(&self.gpu, w as u64 * h as u64 * bpp, vk::BufferUsageFlags::TRANSFER_DST)
            .unwrap_or_else(|e| fatal(e));
        self.barrier();
        let c = self.cmd();
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
            )
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        // SAFETY: recording; the buffer is read once the work is done.
        unsafe { self.gpu.device.cmd_copy_image_to_buffer(c, img, vk::ImageLayout::GENERAL, buf.buffer, &[region]) };
        self.barrier();
        self.finish();
        if env_flag!("THESEUS_DUMP_STATS") {
            // The raw values of a float target: first channel's minimum, mean and maximum, and the number of NaNs.
            let half = |h: u16| {
                let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
                let v = if e == 0 {
                    m * 2f32.powi(-24)
                } else if e == 31 {
                    f32::INFINITY
                } else {
                    (1.0 + m / 1024.0) * 2f32.powi(e - 15)
                };
                if h & 0x8000 != 0 { -v } else { v }
            };
            if format == vk::Format::B10G11R11_UFLOAT_PACK32 {
                let f = |v: u32, m: u32| {
                    let (e, fr) = ((v >> m) as i32, (v & ((1 << m) - 1)) as f32 / (1 << m) as f32);
                    if e == 0 {
                        fr * 2f32.powi(-14)
                    } else if e == 31 {
                        f32::INFINITY
                    } else {
                        (1.0 + fr) * 2f32.powi(e - 15)
                    }
                };
                let (mut sum, mut max, mut zero) = ([0f64; 3], [0f32; 3], [0u64; 3]);
                let n = buf.bytes().len() / 4;
                let mut inf = (u32::MAX, 0u32, u32::MAX, 0u32, 0u64);
                for (k, p) in buf.bytes().as_chunks::<4>().0.iter().enumerate() {
                    let v = u32::from_le_bytes(*p);
                    let c = [f(v & 0x7ff, 6), f(v >> 11 & 0x7ff, 6), f(v >> 22, 5)];
                    if c.iter().any(|x| x.is_infinite()) {
                        let (x, y) = (k as u32 % w, k as u32 / w);
                        inf = (inf.0.min(x), inf.1.max(x), inf.2.min(y), inf.3.max(y), inf.4 + 1);
                    }
                    for k in 0..3 {
                        sum[k] += c[k] as f64;
                        max[k] = max[k].max(c[k]);
                        zero[k] += (c[k] == 0.0) as u64;
                    }
                }
                eprintln!(
                    "[raw] {} B10G11R11 mean {:.3} {:.3} {:.3} max {:.1} {:.1} {:.1} zero {:.0}% {:.0}% {:.0}%",
                    path.file_name().unwrap().to_string_lossy(),
                    sum[0] / n as f64,
                    sum[1] / n as f64,
                    sum[2] / n as f64,
                    max[0],
                    max[1],
                    max[2],
                    zero[0] as f64 * 100.0 / n as f64,
                    zero[1] as f64 * 100.0 / n as f64,
                    zero[2] as f64 * 100.0 / n as f64
                );
                if n <= 16 {
                    // Debug: a small table's every value.
                    let all: Vec<String> = buf
                        .bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| {
                            let v = u32::from_le_bytes(*p);
                            format!("({:.4} {:.4} {:.4})", f(v & 0x7ff, 6), f(v >> 11 & 0x7ff, 6), f(v >> 22, 5))
                        })
                        .collect();
                    eprintln!("[raw]   values {}", all.join(" "));
                }
                if inf.4 > 0 {
                    eprintln!(
                        "[raw]   {}x{}: {} infinite pixels, x {}..={} y {}..={}",
                        w, h, inf.4, inf.0, inf.1, inf.2, inf.3
                    );
                }
            }
            let raw: Option<Vec<f32>> = match format {
                vk::Format::R32_SFLOAT => {
                    Some(buf.bytes().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
                }
                vk::Format::R16G16B16A16_SFLOAT => Some(
                    buf.bytes().as_chunks::<8>().0.iter().map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect(),
                ),
                vk::Format::R16_SFLOAT => {
                    Some(buf.bytes().as_chunks::<2>().0.iter().map(|b| half(u16::from_le_bytes(*b))).collect())
                }
                _ => None,
            };
            if let Some(v) = raw {
                let (mut lo, mut hi, mut sum, mut nan) = (f32::MAX, f32::MIN, 0f64, 0);
                for &x in &v {
                    if x.is_nan() {
                        nan += 1;
                    } else {
                        lo = lo.min(x);
                        hi = hi.max(x);
                        sum += x as f64;
                    }
                }
                eprintln!(
                    "[raw] {} {format:?} min {lo} mean {} max {hi} nan {nan}",
                    path.file_name().unwrap().to_string_lossy(),
                    sum / v.len() as f64
                );
            }
        }
        let Some(rgba) = to_rgba(format, buf.bytes()) else {
            eprintln!("[gpu] cannot write out {format:?}");
            return;
        };
        if env_flag!("THESEUS_DUMP_STATS") {
            let n = (rgba.len() / 4) as f64;
            let mut mean = [0f64; 3];
            let mut sat = 0u64;
            for p in rgba.as_chunks::<4>().0 {
                for k in 0..3 {
                    mean[k] += p[k] as f64 / n;
                }
                sat += (p[0] == 255 || p[1] == 255 || p[2] == 255) as u64;
            }
            eprintln!(
                "[stats] {} mean {:.1} {:.1} {:.1} saturated {:.1}%",
                path.file_name().unwrap().to_string_lossy(),
                mean[0],
                mean[1],
                mean[2],
                sat as f64 * 100.0 / n
            );
            return;
        }
        std::fs::write(path, crate::png::encode(&rgba, w, h))
            .unwrap_or_else(|e| fatal(format!("{}: {e}", path.display())));
    }
}

/// `THESEUS_DUMP_DRAWS=<dir>:<first>-<last>`: the directory and the draws whose color targets are
/// written out after them.
fn dump_draws() -> Option<(std::path::PathBuf, std::ops::Range<u64>)> {
    let v = std::env::var("THESEUS_DUMP_DRAWS").ok()?;
    let parse = || {
        let (dir, range) = v.rsplit_once(':')?;
        let (a, b) = range.split_once('-')?;
        Some((dir, a.parse::<u64>().ok()?, b.parse::<u64>().ok()?))
    };
    let Some((dir, a, b)) = parse() else { fatal(format!("THESEUS_DUMP_DRAWS={v}: expected <dir>:<first>-<last>")) };
    std::fs::create_dir_all(dir).unwrap_or_else(|e| fatal(format!("{dir}: {e}")));
    Some((dir.into(), a..b + 1))
}

/// Pixels of `format` as RGBA8 (floats clamped to 0-1), for writing out.
fn to_rgba(format: vk::Format, bytes: &[u8]) -> Option<Vec<u8>> {
    use vk::Format as F;
    // Debug: THESEUS_DUMP_TONEMAP writes floats as v/(1+v), as the GNM backend's dumps do.
    // THESEUS_DUMP_TONEMAP=signed: 0.5 + 0.5 x/(1+|x|).
    let tonemap = std::env::var("THESEUS_DUMP_TONEMAP").ok();
    let unorm = |x: f32| {
        let y = match tonemap.as_deref() {
            Some("signed") => 0.5 + 0.5 * x / (1.0 + x.abs()),
            Some(_) => x.max(0.0) / (1.0 + x.max(0.0)),
            None => x,
        };
        (y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    // An unsigned float of `m` mantissa bits and 5 exponent bits.
    let small = |v: u32, m: u32| {
        let (e, f) = ((v >> m) as i32, (v & ((1 << m) - 1)) as f32 / (1 << m) as f32);
        if e == 0 { f * 2f32.powi(-14) } else { (1.0 + f) * 2f32.powi(e - 15) }
    };
    Some(match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::A8B8G8R8_UNORM_PACK32 => bytes.to_vec(),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => bytes.chunks(4).flat_map(|p| [p[2], p[1], p[0], p[3]]).collect(),
        F::R8_UNORM => bytes.iter().flat_map(|&x| [x, x, x, 255]).collect(),
        F::R16_UNORM => bytes.chunks(2).flat_map(|p| [p[1], p[1], p[1], 255]).collect(),
        F::B10G11R11_UFLOAT_PACK32 => bytes
            .chunks(4)
            .flat_map(|p| {
                let v = u32::from_le_bytes(p.try_into().unwrap());
                [unorm(small(v & 0x7ff, 6)), unorm(small(v >> 11 & 0x7ff, 6)), unorm(small(v >> 22, 5)), 255]
            })
            .collect(),
        F::A2B10G10R10_UNORM_PACK32 => bytes
            .chunks(4)
            .flat_map(|p| {
                let v = u32::from_le_bytes(p.try_into().unwrap());
                let c = |s: u32| ((v >> s & 0x3ff) as f32 / 1023.0 * 255.0 + 0.5) as u8;
                [c(0), c(10), c(20), 255]
            })
            .collect(),
        F::R16G16B16A16_SFLOAT => bytes
            .chunks(8)
            .flat_map(|p| {
                let h = |i: usize| {
                    let v = u16::from_le_bytes([p[2 * i], p[2 * i + 1]]) as u32;
                    let (s, e, m) = (v >> 15, (v >> 10 & 0x1f) as i32, (v & 0x3ff) as f32 / 1024.0);
                    let x = if e == 0 { m * 2f32.powi(-14) } else { (1.0 + m) * 2f32.powi(e - 15) };
                    if s != 0 { -x } else { x }
                };
                [unorm(h(0)), unorm(h(1)), unorm(h(2)), unorm(h(3))]
            })
            .collect(),
        // Single-channel floats are shown as grey of x / (1 + x), so any range stays ordered.
        F::R16_SFLOAT | F::R32_SFLOAT => {
            let grey = |x: f32| {
                if tonemap.is_some() {
                    return unorm(if x.is_nan() { 0.0 } else { x });
                }
                let x = if x.is_nan() { 0.0 } else { x.max(0.0) };
                unorm(if x.is_infinite() { 1.0 } else { x / (1.0 + x) })
            };
            if format == F::R32_SFLOAT {
                bytes
                    .chunks(4)
                    .flat_map(|p| [grey(f32::from_le_bytes(p.try_into().unwrap())); 3].into_iter().chain([255]))
                    .collect()
            } else {
                bytes
                    .chunks(2)
                    .flat_map(|p| {
                        let v = u16::from_le_bytes([p[0], p[1]]) as u32;
                        let (s, e, m) = (v >> 15, (v >> 10 & 0x1f) as i32, (v & 0x3ff) as f32 / 1024.0);
                        let x = if e == 0 { m * 2f32.powi(-14) } else { (1.0 + m) * 2f32.powi(e - 15) };
                        let g = grey(if s != 0 { -x } else { x });
                        [g, g, g, 255]
                    })
                    .collect()
            }
        }
        _ => return None,
    })
}

/// The 3D engine's registers say a texture handle's sampler index is its header index.
fn r_linked(r: &[u32]) -> bool {
    r[0x48d] & 1 != 0
}

fn va_of(hi: u32, lo: u32) -> u64 {
    ((hi & 0xff) as u64) << 32 | lo as u64
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.finish();
        self.targets.clear();
        self.textures.clear();
        self.texture_pages.clear();
        self.parts.clear();
        let g = self.gpu.clone();
        self.pipelines.destroy(&g);
        // SAFETY: the GPU is done with everything.
        unsafe {
            for (_, s) in self.samplers.drain() {
                g.device.destroy_sampler(s, None);
            }
            for c in self.shaders.drain(..) {
                if let Some(template) = c.template {
                    g.device.destroy_descriptor_update_template(template, None);
                }
                g.device.destroy_shader_module(c.module, None);
            }
            for s in self.slots.drain(..) {
                self.gpu.device.destroy_fence(s.fence, None);
                for p in s.pools {
                    self.gpu.device.destroy_descriptor_pool(p, None);
                }
            }
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}

unsafe extern "C" {
    fn write_watch_scan(addr: u64, size: u64, out: *mut u64, max: i64) -> i64;
    fn gpu_copy_normal(dst: *mut u8, addr: u64, size: u64) -> i32;
    fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
}

/// Whether the page at host address `page` is mapped.
fn page_mapped(page: usize) -> bool {
    let mut v = 0u8;
    // SAFETY: mincore only inspects the mapping of the page; `v` takes its one status byte.
    unsafe { mincore(page as *mut _, 0x1000, &mut v) == 0 }
}

/// Fixed-width copies let the compiler vectorize the range reduction alongside the
/// upload. Read each guest index just once so the range matches the copy.
fn copy_indices<const N: usize>(
    src: &[u8],
    dst: &mut [u8],
    restart: Option<u32>,
    decode: impl Fn([u8; N]) -> u32,
) -> (u32, u32) {
    let (mut min, mut max) = (u32::MAX, 0);
    for (&bytes, out) in src.as_chunks::<N>().0.iter().zip(dst.as_chunks_mut::<N>().0) {
        let v = decode(bytes);
        let skip = restart == Some(v);
        *out = if skip { [0xff; N] } else { bytes };
        min = min.min(if skip { u32::MAX } else { v });
        max = max.max(if skip { 0 } else { v });
    }
    (min, max)
}

/// The smallest and largest index in `src`, without the restart index.
fn index_range<const N: usize>(src: &[u8], restart: Option<u32>, decode: impl Fn([u8; N]) -> u32) -> (u32, u32) {
    let t = perf::start();
    let area = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                match (N, restart) {
                    // SAFETY: SSE4.1 is present.
                    (2, None) => Some(unsafe { index_range_u16_sse::<false>(src) }),
                    (2, Some(0xffff)) => Some(unsafe { index_range_u16_sse::<true>(src) }),
                    (4, None) => Some(unsafe { index_range_u32_sse::<false>(src) }),
                    (4, Some(u32::MAX)) => Some(unsafe { index_range_u32_sse::<true>(src) }),
                    _ => None,
                }
            } else {
                None
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    };
    let out = area.unwrap_or_else(|| index_range_any(src, restart, decode));
    perf::since(&perf::IDX_NS, t);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn index_range_u16_sse<const RESTART: bool>(src: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;
    let mut mn = _mm_set1_epi16(-1);
    let mut mx = _mm_setzero_si128();
    let ones = _mm_set1_epi16(-1);
    let body = src.len() / 16 * 16;
    let mut i = 0;
    while i < body {
        // SAFETY: 16 bytes remain in `src` and unaligned load is fine.
        let v = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        mn = _mm_min_epu16(mn, v);
        let vmax = if RESTART { _mm_andnot_si128(_mm_cmpeq_epi16(v, ones), v) } else { v };
        mx = _mm_max_epu16(mx, vmax);
        i += 16;
    }
    let (mut min, mut max) = (u32::MAX, 0u32);
    if body > 0 {
        let mut a = [0u16; 8];
        let mut b = [0u16; 8];
        // SAFETY: arrays are 16 bytes.
        unsafe {
            _mm_storeu_si128(a.as_mut_ptr() as *mut __m128i, mn);
            _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, mx);
        }
        for v in a {
            let v = v as u32;
            if !RESTART || v != 0xffff {
                min = min.min(v);
            }
        }
        for v in b {
            max = max.max(v as u32);
        }
    }
    for &c in src[body..].as_chunks::<2>().0 {
        let v = u16::from_le_bytes(c) as u32;
        if !RESTART || v != 0xffff {
            min = min.min(v);
            max = max.max(v);
        }
    }
    (min, max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn index_range_u32_sse<const RESTART: bool>(src: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;
    let mut mn = _mm_set1_epi32(-1);
    let mut mx = _mm_setzero_si128();
    let ones = _mm_set1_epi32(-1);
    let body = src.len() / 16 * 16;
    let mut i = 0;
    while i < body {
        // SAFETY: 16 bytes remain in `src` and unaligned load is fine.
        let v = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        mn = _mm_min_epu32(mn, v);
        let vmax = if RESTART { _mm_andnot_si128(_mm_cmpeq_epi32(v, ones), v) } else { v };
        mx = _mm_max_epu32(mx, vmax);
        i += 16;
    }
    let (mut min, mut max) = (u32::MAX, 0u32);
    if body > 0 {
        let mut a = [0u32; 4];
        let mut b = [0u32; 4];
        // SAFETY: arrays are 16 bytes.
        unsafe {
            _mm_storeu_si128(a.as_mut_ptr() as *mut __m128i, mn);
            _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, mx);
        }
        for v in a {
            min = min.min(v);
        }
        for v in b {
            max = max.max(v);
        }
    }
    for &c in src[body..].as_chunks::<4>().0 {
        let v = u32::from_le_bytes(c);
        if !RESTART || v != u32::MAX {
            min = min.min(v);
            max = max.max(v);
        }
    }
    (min, max)
}

#[inline(always)]
fn index_range_any<const N: usize>(src: &[u8], restart: Option<u32>, decode: impl Fn([u8; N]) -> u32) -> (u32, u32) {
    let (mut min, mut max) = (u32::MAX, 0);
    for &bytes in src.as_chunks::<N>().0 {
        let v = decode(bytes);
        let skip = restart == Some(v);
        min = min.min(if skip { u32::MAX } else { v });
        max = max.max(if skip { 0 } else { v });
    }
    (min, max)
}

/// Copies guest memory at host address `host` into `dst`. Pages the guest unmapped (a buffer
/// the GPU still maps can reach past what the program kept) read as zeros.
fn copy_guest(dst: &mut [u8], host: usize) {
    let len = dst.len();
    // SAFETY: dst holds len bytes. The runtime checks the source under its mapping lock.
    if unsafe { gpu_copy_normal(dst.as_mut_ptr(), host as u64, len as u64) } != 0 {
        return;
    }
    let first = host & !0xfff;
    let span = (host + len).next_multiple_of(0x1000) - first;
    let mut v = vec![0u8; span / 0x1000];
    // SAFETY: as above, over the whole range.
    if unsafe { mincore(first as *mut _, span, v.as_mut_ptr()) } == 0 {
        // SAFETY: mapped guest memory.
        dst.copy_from_slice(unsafe { std::slice::from_raw_parts(host as *const u8, len) });
        return;
    }
    let mut at = 0;
    while at < len {
        let n = (0x1000 - (host + at) % 0x1000).min(len - at);
        if page_mapped((host + at) & !0xfff) {
            // SAFETY: the page is mapped.
            dst[at..at + n].copy_from_slice(unsafe { std::slice::from_raw_parts((host + at) as *const u8, n) });
        } else {
            dst[at..at + n].fill(0);
        }
        at += n;
    }
}

#[cfg(test)]
mod index_range_tests {
    use super::*;

    fn u16s(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn index_range_u16_matches_any() {
        let cases: &[&[u16]] = &[
            &[],
            &[7],
            &[10, 2, 8, 3],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[0xffff],
            &[0x8000, 0x7fff, 0x1234, 0xabcd, 0, 0xffff],
            &[65535, 65534, 32768, 32767, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ];
        for &values in cases {
            let src = u16s(values);
            let expected = index_range_any::<2>(&src, None, |b| u16::from_le_bytes(b) as u32);
            assert_eq!(index_range::<2>(&src, None, |b| u16::from_le_bytes(b) as u32), expected, "{values:?}");
        }
    }

    #[test]
    fn index_range_u32_matches_any() {
        let cases: &[&[u32]] = &[
            &[],
            &[7],
            &[10, 2, 8, 3],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[u32::MAX],
            &[0x8000_0000, 0x7fff_ffff, 0x1234_5678, 0xdead_beef, 0, u32::MAX],
            &[u32::MAX, u32::MAX - 1, 0x8000_0000, 0x7fff_ffff, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ];
        for &values in cases {
            let src = u32s(values);
            let expected = index_range_any::<4>(&src, None, u32::from_le_bytes);
            assert_eq!(index_range::<4>(&src, None, u32::from_le_bytes), expected, "{values:?}");
        }
    }

    #[test]
    fn index_range_restart_skips_marker() {
        let cases: &[&[u16]] = &[
            &[],
            &[0xffff],
            &[0xffff; 16],
            &[5, 0xffff, 2, 9, 0xffff],
            &[0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 7, 3, 0xffff],
        ];
        for &values in cases {
            let src = u16s(values);
            let expected = index_range_any::<2>(&src, Some(0xffff), |b| u16::from_le_bytes(b) as u32);
            let got = index_range::<2>(&src, Some(0xffff), |b| u16::from_le_bytes(b) as u32);
            assert_eq!(got, expected, "{values:?}");
        }
    }

    #[test]
    fn index_range_u32_restart_skips_marker() {
        let cases: &[&[u32]] = &[
            &[],
            &[u32::MAX],
            &[u32::MAX; 8],
            &[5, u32::MAX, 2, 9, u32::MAX],
            &[u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, 7, 3, u32::MAX, 1, 0],
        ];
        for &values in cases {
            let src = u32s(values);
            let expected = index_range_any::<4>(&src, Some(u32::MAX), u32::from_le_bytes);
            let got = index_range::<4>(&src, Some(u32::MAX), u32::from_le_bytes);
            assert_eq!(got, expected, "{values:?}");
        }
    }
}
