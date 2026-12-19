# switch1 source pack

Nintendo Switch 1 titles. The loader (`src/`, crate `theseus-switch1`) reads a title's code from
its NSP in place and lays the modules out as Horizon's loader does; the OS layer (`runtime/`)
runs it. The OS layer is being built in 0.4.0: process start, memory, threads, IPC and the
services a title needs to start.

## Formats

- **NSP**: a PFS0 of NCAs and tickets (`<rights id>.tik`). Tickets must be common (title key
  encrypted with `titlekek_XX`); personalized tickets are refused.
- **NCA** (version 3 only): the 0xC00-byte header is AES-128-XTS with `header_key`, sectors of
  0x200, the tweak being the sector number big-endian. Key generation = max(header 0x206, 0x220),
  minus 1 if non-zero. Sections are AES-128-CTR: counter high half = the 8 bytes at fs header
  0x140 read little-endian, low half = absolute NCA offset / 16. The key is the key area's third
  entry (decrypted with `key_area_key_<application|ocean|system>_XX`), or the ticket's title key
  for NCAs with a rights ID.
- **ExeFS**: section 0 of the program NCA, a PFS0 at the offset and size in the fs header's
  hierarchical SHA-256 data (0x40, 0x48). Holds `main.npdm` and the NSOs. An update's ExeFS
  replaces the base's whole.
- **NSO**: three segments (text r-x, rodata r--, data rw- plus bss), each optionally LZ4 (block
  format). Build ID at 0x40. The NSO parser, the NPDM META header and the module layout below are
  shared with `switch2` in [packs/source/horizon](../horizon/src/lib.rs).

## Layout

By default modules are placed one after another from `CODE_BASE` (0x8000000, the start of the 39-bit code
region) in the order rtld, main, subsdk0-9, sdk, each rounded up to a page
([horizon/src/modules.rs](../horizon/src/modules.rs)). The image applies each
module's dynamic relocations (RELA, JMPREL, RELR; RELATIVE, ABS64, GLOB_DAT, JUMP_SLOT, symbols
resolved across modules in load order) as rtld would, and treats every relocated pointer into code
as a function start: vtables and function pointer tables are how most game code is reached.

- **RomFS**: the program NCA's RomFS section, the last level of its IVFC hash tree (fs header
  0x90, 0x98). An update's section is a BKTR patch: an AES-CTR-extended table (bucket tree of
  {offset, encrypted, counter generation}) over the patch data, and an indirect table (bucket
  tree of {virtual offset, physical offset, 0 = base section / 1 = patch data}) that ends where
  the AES-CTR-extended table's data ends. `build` writes the patched RomFS as `romfs.bin`.
- **Shared fonts**: the system data archives 0100000000000810-814 hold BFTTF files (TrueType,
  every 32-bit word XORed with 0x06186249 after an 8-byte header). `build --firmware <dir>`
  reads them from a folder of system NCAs and writes `fonts.bin`, the `pl:u` shared memory image.

## Keys

`theseus` reads `~/.switch/prod.keys` unless `--keys` names another file. Keys are never printed
or written anywhere. `--firmware` takes a folder of the console's installed system NCAs (an
installed firmware's `registered` contents), read in place.

## Runtime

The build hands the pack a 32-byte platform config (`theseus_platform_config`, all little-endian):
`"TSW1"`, version 1 (u32), program ID (u64), main thread stack size (u32), main thread priority,
ideal core, address space type and 64-bit flag (u8 each), system resource size (u32), zero (u32).
The image the executable maps is unrelocated (`Title::runtime_image`): rtld relocates it at run
time, as on the console.

The code region starts at `0x8000000`. Installed PS4 builds place the first module at
`0x40000000` to leave room for the host executable. The code region reported to the guest
stays the same. The other regions are fixed: alias region `0x1000000000` (64 GiB), heap
`0x2000000000` (6 GiB), stacks `0x2200000000` (2 GiB, the main stack at its base), thread local
regions from `0x2300000000`, up to 2^39. The process starts with x0 = 0, x1 = the main thread's
handle, TPIDRRO_EL0 = its 0x200-byte thread local region.
Host pages can be larger than Horizon's 4 KiB (16 KiB on the PS4): a host page is mapped while it
backs a guest page, MapMemory copies, and shared memory the host cannot map as itself (a size or
address not a multiple of the host page) is a copy that `shmem_store` keeps current.
`THESEUS_HOST_PAGE=16384` works in 16 KiB pages on a 4 KiB host.

Handles are `serial << 15 | index`; `0xffff8000` and `0xffff8001` are the current thread and
process. Guest threads are host threads (`rt_thread_spawn`); kernel waits follow Horizon's
mutex, condition variable and address arbiter semantics under one lock.

Services run in the same process: `SendSyncRequest` parses the HIPC message in the thread's
local region (descriptors, handles, CMIF header, domain header) into a `Req`, the service's
handler fills in the reply, and the reply is written back in place. Domain objects and
sessions both point at service objects (`SObj`). `THESEUS_TRACE_IPC=1` prints each request.
Any SVC, service or command not implemented stops the program with its name. `kill -USR1` on a
running title prints every guest thread and what it waits on (objects are labelled by what made
them).

Files: `horizon.c` (settings, address space, process start, memory and info SVCs, dispatch),
`kernel.c` (handles, threads, synchronization, events), `ipc.c`, `sm.c` (the service list) and
`srv_<service>.c`: `lm`, `apm`, `am` (`appletOE`), `aoc`, `pctl`, `nvdrv`, `vi`, `hid`, `audio`
(`audren:u`), `audout`, `mm` (`mm:u`), `time`, `fs` (`fsp-srv`), `acc`, `set`, `pl`. The Rust
half is `rt/`: the GPU's command processor (`gpu.rs`) and the display. `gpu/` holds the GPU as
data, without a host GPU: surface layouts, the macro engine and shader translation.

GPU work goes through `nvdrv`: nvmap handles, the GPU address space (`nvhost-as-gpu`, with a page
table from GPU addresses to guest memory), syncpoints and channels. A channel submission is queued
and the ioctl returns; the GPU thread in `rt/src/gpu.rs` decodes submissions in order and sends
the work they describe, with the register changes it reads, to a render thread
(`rt/src/replay.rs`), which runs it in order. Each holds the page table still while it reads it
(maps wait for it). The command lists bind engines to subchannels and set their registers,
3D macros run (NVN draws through them), and what touches memory the CPU reads is done (semaphore
releases and reports, inline uploads, pitch-linear copies), and clears and draws run on the host
GPU. vi shows a queued buffer once the render thread has run the submissions queued before it. What
the guest sees of the GPU's progress (semaphore releases, reports, the submission's syncpoint
increments) happens once the render thread has run it, unless compute results are still on their way to guest
memory; then it is queued behind the host GPU's work, and a completion thread runs the queue as
each Vulkan submission finishes (a timeline semaphore), after writing those results. Firmware call 4
(3D method 0x8c4), which macros wait on, sets scratch register 0 (0xd00) to 1 when done. The video engines (`nvhost-nvdec`, `nvhost-vic`) are host1x
channels whose command buffers `video.c` runs when they are submitted: NVDEC writes the VP9
frame's headers again from the picture info and probability tables and decodes it with libavcodec
(loaded at run time), VIC converts the next decoded frame to the output surface in memory.
`THESEUS_TRACE_VIDEO=1` prints each command buffer's methods and the frames decoded. `vi` serves a layer's buffer queue over
binder parcels; a 60 Hz thread takes queued buffers, hands the one it puts on screen to the
display (`rt/`, Rust: a window through SDL3, Vulkan) and signals vsync. Creating `pacing.enabled`
beside the title data makes `vi` log a per-120-display-tick `[vi pacing]` aggregate of display
tick spacing and late/missed deadlines, actual `QueueBuffer` intervals, queue depth and
queue-to-dequeue delay before GPU wait and presentation, the observed
`nvnWindowGetPresentInterval`/`nvnWindowSetPresentInterval` values, and main-thread
`WaitForAddress` blocked duration/count with wakeups near a display tick. Logging is off by
default. `hid` keeps the input
shared memory with one Pro Controller, driven by a gamepad or the window's keyboard. `audren:u` answers update requests and renders voices (PCM16, float, mono ADPCM) through the
mix graph on a thread paced by the sink's queue; `audout:u` plays appended PCM buffers. Both feed
an SDL3 audio stream (`sink.c`); with `THESEUS_HEADLESS` or no device the sink only keeps time.
`THESEUS_AUDIO=<prefix>` also writes each stream's samples to
`<prefix>.<n>.<rate>hz.<ch>ch.s16` (raw interleaved s16le). The title's
RomFS is read from `romfs.bin` and save data lives in `save/<program id>/` next to the build.
`THESEUS_TRACE_NV=1` prints every GPU driver ioctl, `THESEUS_TRACE_GPU=1` every command list
(`=2` every method), `THESEUS_TRACE_VI=1` every buffer queue transaction.
`THESEUS_INPUT` presses player 1's buttons on a schedule: space-separated `<seconds>:<buttons>`
steps, buttons joined by `+` (`a b x y l r zl zr plus minus left up right down lstick rstick`, and
`sleft sup sright sdown` for the left stick pushed all the way), each held 100 ms (or `*<seconds>`)
from that many seconds after `hid` starts, e.g. `THESEUS_INPUT="40:a 45:plus 50:sup+sleft*2.5"`.
`THESEUS_INPUT_RECORD=<file>` writes player 1's state as the game gets it (lines `<frame> <buttons
hex> <lx> <ly> <rx> <ry>`, one per change, `<frame>` counting the frames the game queued to `vi`),
and `THESEUS_INPUT_REPLAY=<file>` plays such a file back at the same frames, live input and
`THESEUS_INPUT` adding to it. Frames rather than seconds keep a replay in step when a run is
slower or faster than the recorded one (shader compilation, caches); the game is not
deterministic, so a long replay can still drift. Each recorded state is held for at least a frame.
Keys: X Z S A for A B X Y, Q W 1 2 for L R ZL ZR, Return and Backspace for plus and minus, I J K L
for the d-pad, the arrows for the left stick. A gamepad (SDL3, hot-pluggable, the first connected
one) works too, also while the window is not focused: the face buttons by position (the bottom one
is B), both sticks with a 12% dead zone, the triggers as ZL and ZR. `THESEUS_HEADLESS=1` opens no window;
`THESEUS_SCREENSHOT=<dir>` writes the frame on screen as `frame-<second>.png` each second it
changed. `THESEUS_DOCKED=1` reports docked mode (operation and performance mode 1, a 1920x1080
display) to the game; Breath of the Wild then renders at 1600x900 instead of 1280x720, which
removes the stepped edges around small glowing objects that the handheld resolution shows.

Without the desktop `host` feature, the command processor still handles semaphores,
syncpoints and copies. [portable.rs](rt/src/portable.rs) uses platform devices in installed
applications for display, player one and PCM output. It performs color clears and matching
RGBA8 or BGRA8 blits on the CPU. It skips shader draws, compute and depth operations. Loader
payloads stay headless and report every 600th frame.

Library applets (`srv_am.c`): the software keyboard (0x11) is created by `ILibraryAppletCreator`,
takes the config storage (0x3d4 bytes, then the initial text) and replies with the name: the
title's initial text, else `THESEUS_TEXT`, else a default. A title that asks to check the text
gets it as interactive data and its verdict decides the reply. `fsp-srv` command 202 opens system
data by id from `sysdata-<id>.bin` beside the image; the word filter archive is written by
`build` (`src/sysdata.rs`), holding no words.

The 3D engine issues draws (begin 0x586, end 0x585, indexed 0x5f8; an instanced begin adds an
instance to the draw before, which is issued when the next method that is not part of it arrives:
the state it was made with, not the next draw's) and takes constant buffer uploads (0x8e4-0x8f3 write at the address in
0x8e1/0x8e2 plus the offset in 0x8e3, bounded by the size in 0x8e0); other draw methods are fatal.
A stage's constant buffer slot is bound by BindGroups (0x904 + 8 per stage: vertex, two
tessellation stages, geometry, pixel; bit 0 valid, bits 4-8 the slot) to the buffer 0x8e0-0x8e2
select. NVN binds them with their largest size (64 KiB), past the end of the memory behind
them. Vertices and indices (16 or 32 bits, aligned, restart index none or all ones) are read where
the guest wrote them, through guest memory imported with VK_EXT_external_memory_host, unless a
GPU write is on its way there; `THESEUS_NO_ZERO_COPY=1` copies them instead.
Heap and physical memory are registered with userfaultfd for asynchronous write protection.
A texture check scans its range with PAGEMAP_SCAN, which also protects the pages again. It
hashes the memory only if a 64 KiB block saw a write. Writes from system calls count too.
`THESEUS_NO_WRITE_WATCH=1` hashes as before.
`THESEUS_DUMP_SHADERS=<dir>` writes each new program a draw uses as `<stage>-<offset>-<hash>.bin`
(stage 0 VertexA ... 5 Fragment, the offset from 0x582; local data, never committed).
`cargo run --release -p theseus-switch1-gpu --example dis -- <file>` lists its instructions.
Debug aids for rendering: `THESEUS_DUMP_DRAWS=<dir>:<first>-<last>` or `THESEUS_DUMP_SECS=<a>-<b>`
(seconds after start) write the color targets of draws, `THESEUS_DUMP_PROG=<hex[,hex...]>` limits
that to draws using those program offsets, `THESEUS_DUMP_BLITS=1` writes 2D blit destinations,
`THESEUS_TRACE_CBUF=1` prints the constant buffer words a draw reads, and
`THESEUS_SKIP_BAD_SHADERS=1` skips draws whose program does not translate instead of exiting.
`THESEUS_SKIP_SMALL_TARGETS=1` skips draws into color targets of at most 256 pixels (the slices of 3D
lookup textures, see docs/dev/debt.md). `THESEUS_TRACE_FLUSH=1` prints each target written back to
guest memory.
More: `THESEUS_DUMP_LIMIT=<n>` stops dumping after n draws, `THESEUS_DUMP_TARGET=<hex[,hex...]>` limits it to
draws rendering to those target addresses, `THESEUS_DUMP_STATS=1` prints per-channel statistics (raw values
of float targets) instead of writing images, `THESEUS_DUMP_SPIRV=<dir>` writes the SPIR-V of each translated
shader, `THESEUS_LIST_DRAWS=1` and `THESEUS_LIST_TEX=1` (with `THESEUS_DUMP_SECS`) list each draw, its
targets, programs, constant buffer 3 and sampled textures, `THESEUS_LIST_SAMPLERS=1` the samplers made,
`THESEUS_LIST_CLEARS=1` clears, `THESEUS_SKIP_PROG=<hex[,hex...]>` and `THESEUS_SKIP_COMPUTE=1` skip draws or
dispatches, `THESEUS_NO_BLEND=<vertex program hex>` draws with a program without blending,
`THESEUS_TRACE_PRESENT=1` prints each frame presented, `THESEUS_TRACE_PERF=1` per-second renderer
counters, `THESEUS_TRACE_SETTLE=1` each read of guest memory that waits for the GPU, with its caller.
`THESEUS_DUMP_STEP=<n>` writes every nth dumped draw only, `THESEUS_DUMP_SAMPLED=<hex[,hex...]>` also
writes those targets (what a filtered draw samples) before each dumped draw, and `THESEUS_TRACE_RETARGET=1`
prints the targets dropped for an overlapping one during the `THESEUS_DUMP_SECS` window. The draw list
ends with the depth buffer (address, format), the viewport's depth range and whether the polygon offset is on.
`THESEUS_DUMP_DEPTH=1` also writes each dumped draw's depth buffer as grey (white near, log scale) and
`THESEUS_DUMP_CBUF=1` prints the fragment stage's constant buffer 0 and the memory its descriptors name.
`THESEUS_DUMP_FIRST=1` dumps only the first draw of each vertex program, and `THESEUS_DUMP_TARGET` also
restricts which attachments of a dumped draw are written. The draw list shows every attachment's colour write mask.
`THESEUS_TRACE_SVC=1` prints each svc with the calling thread, `THESEUS_TRACE_CV=1` each condition variable
wait and signal, and `kill -USR1 <pid>` what each guest thread waits on.
`THESEUS_TRACE_NVN=1` prints, every 10 seconds, each NVN function the title called through the
addresses NVN handed out, with calls, time per call and whether more than one thread called it
(`runtime/nvn_trace.c`).

`THESEUS_TRACE_NVN_OPS=1` prints a summary on the first queue operation after each second
of activity. Divide presents by the interval in seconds to compare with `THESEUS_TRACE_PERF`
frames per second. Host waits and window acquires are process totals over that queue's
interval. Descriptor matches are global since the previous report. Other counters belong to
the queue. With `THESEUS_NVN_RECORD=1`, commands, draws, dispatches and gaps count the
submitted logs including nested calls. A guest submit can produce several host GPU submissions.

A vertex shader's position output starts as (0, 0, 0, 1), as on the hardware: the full-screen
passes only store x and y.

Rendering (`rt/src/render.rs`) happens on the host's Vulkan 1.3 device, picked by preference for
a discrete GPU or by `THESEUS_GPU=<part of its name>`. A render target (0x200 + 0x10 per target:
address, width, height, format, tile mode; a pitch-linear target's width is its pitch in bytes)
or the depth buffer (0x3f8: address, format, tile mode; size 0x48a/0x48b; enabled by 0x54e)
becomes a host image the first time it is used, keyed by where its memory is and loaded from it.
ClearSurface (0x674: bit 0 depth, 1 stencil, 2-5 RGBA, 6-9 target, 10-25 layer) clears the image
with ClearColor (0x360-0x363), ClearDepth (0x364) and ClearStencil (0x368), inside scissor 0 when
ClearControl (0x43e) bit 8 says so. When vi shows a frame, an image the GPU rendered to over its
memory is copied back and swizzled into it. The reference game renders its scene into a
B10G11R11 float target with a Z24S8 depth buffer and changes the size of both as it goes
(1024x576 to 1280x720: dynamic resolution; the passes after the scene blit it up to a
1280x720 target, and the last blit goes to the 1920x1080 framebuffer vi presents, of which the
title shows the top left 1280x720, the crop in the buffer's parcel).

Textures: the 3D engine holds the header pool (TIC, 0x55d/0x55e address, 32-byte entries) and the
sampler pool (TSC, 0x557/0x558); a program's texture handles are words of the bindless constant
buffer (slot in 0x982). A texture whose memory a render target covers samples the target's image
(the game samples its own passes, including a 1280x720 target through a 640x360 header).
Depth copies go through the 2D engine as color formats (cf for Z24S8). The 2D engine (class
0x902d) copies a rectangle between two surfaces (destination 0x80, source 0x8c: format, layout,
block height, size, address) when the high word of PixelsFromMemorySrcY0 (0x237) is written: the
destination rectangle is 0x22c-0x22f, the 32.32 fixed-point steps 0x230-0x233 and the start
0x234-0x237, with filter bit in 0x223; a negative step flips.
The 3D engine's WindowOrigin register 0x4eb has FlipY in bit 4, which only turns the front face
over (see `front_face`); the viewport is not flipped by it. The game draws with GL's y-up
matrices (the screen's Y scale is negative, an offscreen pass's positive: its targets hold
their content upright), so its frames are upside down in memory, and vi's QueueBuffer carries
transform 2 (flip vertically), which the display applies when it shows them. Showing frames
as they are, with a viewport flipped to make them upright, left every offscreen target upside
down.

The game plays its movies through `nvhost-nvdec` and `nvhost-vic` into a 1920x1080 texture that a
full-screen quad draws (the same program as the logo); the opening and the title screen's backdrop
are those movies. The logo draws as a quad of 728x364 (the 1092x546 BC4 texture at two thirds) offset
from the centre by (-234, 132) in the sprite's own matrix: that is the game's layout, not an
error.

A draw (`rt/src/render.rs`, `rt/src/pipeline.rs`) runs VertexB (0x811) and, if 0x850 bit 0 is
set, the pixel program (0x851) in a pipeline keyed by what Vulkan 1.3 cannot set while recording:
the programs, vertex input (attributes 0x458 + i: stream bits 0-4, constant bit 6, offset 7-20,
size 21-26, type 27-29, BGRA 31; streams 0x700 + 4 i: stride bits 0-11, enable bit 12, address,
divisor; per instance by 0x620 + i; end 0x7c0 + 2 i, inclusive), topology class, polygon mode
(0x36b/0x36c), attachment formats and blending (per target 0x780 + 8 i when 0x4b9 is set, else
0x4cf; enabled by 0x4d8 + i; write masks 0x680 + i, or 0x680 for all with 0x3e4). The rest is
dynamic: viewport 0 (0x280 scale and translate, flipped by the surface clip height
0x3fe when WindowOrigin 0x4eb puts the origin at the lower left, and depth halved when 0x35f
says -1..1), scissor 0 (0x380), culling (0x646-0x648), depth (0x4b3, 0x4ba, 0x4c3), stencil
(front 0x4e0-0x4e7; back 0x565-0x569 and 0x3d5-0x3d7), depth bias (0x370-0x372 by topology,
0x56f / 2, 0x55b, clamp 0x61f), blend constants (0x4c7), primitive restart (0x591/0x592).
Indexed draws read IndexBuffer (0x5f2: address, 0x5f6 format u8/u16/u32, 0x5f7 first, 0x5f8
count) with BaseVertex 0x50d; direct draws 0x35d first, 0x35e count; BaseInstance is 0x50e.

### NVN resources

`THESEUS_NVN_RECORD=1` enables `runtime/nvn_resources.c`. The guest still runs every function.
Setters update copyable guest values. Initialize reads the supplied builder and Register reads
the supplied view. Each slot owns its description even if the source is finalized. Each new
registration gets a revision. The renderer matches a slot by translated pool base, index,
kind and all 32 descriptor bytes. The driver's TIC and TSC feed the existing format, sampler
and mip layout code. Re-registering a texture invalidates the fast view and content check
even if the TIC is identical. Unmatched slots retain the original Maxwell checks.
`THESEUS_TRACE_NVN_OPS=1` adds global registered and unmatched descriptor reads since the
last report. An unchanged registration does not rule out CPU writes to texels.

ABI sizes here and below use the Peanuts Native study header. To locate the following fields,
run the original setters with distinct synthetic arguments on zeroed values and compare the
changed bytes. Offsets are hexadecimal, fields little endian.

| Value | Size | Fields |
|---|---:|---|
| Memory pool builder | 40 | flags 04, CPU base 10, size 18 |
| Buffer builder | 40 | pool 10, byte offset 18, size 20 |
| Texture builder | 80 | device 08, pool 10, offset 18, flags 20, target 24, width/height/depth 28/2c/30, levels 34, format 38, samples 3c, four 32-bit swizzles 40..4c, depth/stencil mode 50, packaged layout bits 54, stride 58 |
| Texture view | 28 | 16-bit first layer and count 00/02, byte first level and count 04/05, target 06, enables 07 (bits 0..5 for levels, layers, format, swizzle, depth/stencil, target), format 08, four byte swizzles 0c |
| Sampler builder | 60 | device 00, floats min/max LOD, bias and anisotropy 08..14, border 1c, packed wrap/reduction 2c..2d, min/mag nibbles 2e, comparison 2f |

Texture target determines whether depth is a spatial extent or an array count. The default
texture is target 1, one level, swizzles 2,3,4,5. Size2D also writes depth 1. The opaque
memory pool, buffer, texture and sampler occupy 100, 30, c0 and 30 hex bytes respectively.
TexturePool and SamplerPool are each 20 hex bytes. Initialize takes memory pool, byte offset
and signed slot count in x1..x3. Register takes slot and object in w1/x2 and an optional view
in x3 for textures. DeviceGetTextureHandle takes texture and sampler indices in w1/w2.
Separate handles take one index. Preserve all 64 result bits. The shader-visible low word
uses bits 0..19 for texture and 20..31 for sampler. The upper word can be nonzero.

Run `packs/source/switch1/tests/nvn.sh` from the repository root for synthetic dispatch,
lifetime, recording and queue tests. Set `SANITIZE=1` to enable AddressSanitizer and UBSan.

### NVN object and queue observations

`runtime/nvn_trace.c` wraps the guest bootstrap loader and device procedure lookup. A
nonzero returned address selects an adapter once, by name. An adapter gets the guest
context and the original function, including the interpreter fallback. It saves input
registers before calling the original and leaves the guest's output registers intact.
`runtime/nvn_ops.c` observes calls made through those addresses. It never writes an NVN
object or submits commands to the GPU.

The ABI uses x0 for the object pointer. Initialize takes the builder in x1 (the device for
a sync) and returns a boolean in the low byte of x0. Successful initialization starts a
new generation at that address. Finalize removes it. Builder setters operate on copyable
values, so initialization reads the supplied builder even if its address has never been
seen. The builder cache is direct mapped and diagnostic only.

| Guest object | ABI bytes | Largest observed changed extent in bytes |
|---|---:|---:|
| Device | 0x3000 | 0x1b72 |
| Queue | 0x2000 | 0x179b |
| Window | 0x180 | 0xe5 |
| Sync | 0x40 | 0x5 |
| Device builder | 0x40 | 0x18 |
| Queue builder | 0x40 | 0x3c |
| Window builder | 0x40 | 0x1d |

The ABI sizes follow the opaque types in the NVN header in the Peanuts Native study checkout.
For the three tested titles, comparing bytes within each span before and after Initialize
or BuilderSetDefaults gave the extents above (last differing offset plus one). These are
lower bounds. Unchanged padding and stores of the previous value are invisible. Consecutive
syncs also occur at stride 0x40. These three builders are copied at initialization.

| Entry point after the nvn prefix | Arguments after x0, in register order | Observation |
|---|---|---|
| QueueSubmitCommands | signed 32-bit count, pointer to 64-bit handles | Copy the array before the call, publish after return |
| QueueFenceSync | sync, condition, flags | Associate the sync with this queue and serial |
| QueueWaitSync | sync | Keep the boolean result, including failure |
| QueueFlush, QueueFinish | none | Each advances the queue serial |
| QueuePresentTexture | window, signed 32-bit slot | Record the window generation and slot |
| WindowAcquireTexture | sync, output pointer to signed 32-bit slot | Read the slot only on result zero |
| WindowSetCrop | x, y, width, height | Four signed 32-bit values |
| SyncWait | 64-bit timeout | Keep the raw 32-bit result separately from queue waits |

Each queue reserves a serial starting at one before the guest call. Returning marks the
operation ready. One caller drains the ready prefix outside the registry lock. Even a later
call returning first cannot overtake an earlier one. A consumer borrows each operation and
its retained logs until it returns. Delivery does not indicate GPU completion. In the
reference walk each frame normally has one submit with one handle, one fence, one flush
and one present, with one window acquire and two CPU sync waits. Another title omits flushes.

### NVN command recordings

`THESEUS_NVN_RECORD=1` enables `runtime/nvn_commands.c`. A successful Initialize opens a
recording because some callers emit commands without BeginRecording. Explicit BeginRecording
starts fresh. EndRecording returns a 64-bit handle in x0. Reuse is common. CallCommands and
CopyCommands take a count in w1 and an array of handles in x2. Both retain sealed versions,
so the caller can outlive the original lookup entry. A visitor sees each child at its call
site with the same state as the parent, including changes the child leaves behind.
DeviceFinalizeCommandHandle retires the x1 handle. Refills and callback accounting stay in
the guest. Unrecognized command methods stop recording with the name and arguments.

The 0xa0-byte command buffer holds 64-bit command and control cursors at 0x00 and 0x20
in the tested reference driver. AddControlMemory places the latter in the supplied range.
The former advanced on every observed direct draw. Both also change **between** wrapped
calls. In a local probe of the reference walk, 800,000 forward command spans shorter than
64 KiB parsed as complete Maxwell packets using the header rules in `rt/src/gpu.rs`.
They included over 210,000 macro headers. The recorded NVN draw calls alone do not
describe the rendered frame. The recorder emits a gap with both cursor pairs and the next
method and warns on the first submitted gap per queue. It never follows those cursors.
An unchanged cursor cannot prove the absence of in-place edits.

The gaps come from the driver's exported u32 `nvnPrivate0`, which titles reach through the GOT.
While it is nonzero, command buffer helpers the title inlined write packets themselves and
call the procedure only when space runs out or for the compute stage. The reference game has
47 such sites (uniform buffer binds and updates, counter reports and similar). Title settings
carry the flag's address, and the recorder clears it whenever a recording opens, so every
command goes through a wrapper. Afterwards two tested titles walked with no gaps (about 131,000
recorded draws per second in one). The third showed none after `SetCopyRowStride` and
`SetCopyImageStride` were recorded. Before, one reference walk interval had 37 submits,
36,866 recorded draws and 54,105 gaps. Driver preambles after BeginRecording still move the
cursors inside wrapped calls.

| Method or value | Recording ABI |
|---|---|
| Bind state | x1 points at a value. Blend and depth/stencil are 8 bytes, channel mask, color and polygon 4, multisample 24 |
| BindVertexAttribState, BindVertexStreamState | w1 count, x2 array with 4-byte attribute or 8-byte stream stride |
| SetShaders, SetShadersExt | w1 stage count, x2 array of 16-byte GPU address/control pointer pairs, 24 bytes with the extension word. Program object size 0xc0 |
| BindProgram | x1 program, w2 stage mask. Keep a revision of the stage descriptors |
| BindVertexBuffers | w1 first, w2 count, x3 array of 16-byte GPU address/size pairs. Uniform and storage arrays insert stage in w1 |
| BindTexturesDeferred | Keep the live address. Ordinary texture arrays copy 8 bytes per handle |
| DrawElementsInstanced | w1 primitive, w2 index type, w3 count, x4 index address, w5 base vertex, w6 base instance, w7 instance count |
| SetRenderTargets | w1 color count, x2 texture array, x3 optional view array, x4/x5 depth texture/view. Copy descriptions and views including the depth slot |
| Clear and copy regions | Six 32-bit offsets and extents. Clear colors occupy 16 bytes. Floating scalar arguments use s0 onward independently of the integer arguments |
| UpdateUniformBuffer | x1 address, x2 size, x3 offset, x4 byte count, x5 immediate source. Copy those bytes during the call |

The adapter tests exercise inherited state, child finalization, simultaneous readers,
handle reuse during submit, immediate data ownership and a queue call that returns after
300 later operations. Vulkan execution, guest-visible reports and fence completion still
use the Maxwell path.

### NVN state objects

Titles build state objects with the driver's setters and bind the packed words, so the replace
backends decode the driver's own packing (from the setters in the reference driver; enum values
as in the public NVN headers). Bits no setter owns hold whatever the title's stack held: decode
only the fields below. `runtime/nvn_draw.c` tracks queue state from the logs and decodes it;
`THESEUS_NVN_DRAWS` (null or gnm backend) decodes every draw and logs each distinct value once.

| Object (bytes) | Packing | SetDefaults |
|---|---|---|
| Blend (8) | word 0: target bits 0-2, advanced mode 8-13, overlap 16-17, premultiplied source 18, normalized destination 19, RGB equation 24-26, alpha equation 28-30. Word 1: source RGB, destination RGB, source alpha, destination alpha factors, one byte each (7 bits) | `0x01020102_110c0000` |
| Color (4) | per-target blend enable bits 8-15, logic op 16-23, alpha test function 24-27 | `0x08030000` |
| ChannelMask (4) | four bits per target, red in bit 0 | `0xffffffff` |
| DepthStencil (8) | word 0: depth test bit 0, depth write 1, stencil test 2, depth function 4-7. Word 1: front function 0-3, fail 4-7, depth pass 8-11, depth fail 12-15; back face the same from bit 16 | `0x11181118_00000022` |
| Polygon (4) | cull face bits 0-1, front face 2 (1 counterclockwise), mode 3-4 (point, line, fill), offset enables 15-18 | `0x14` |
| Multisample (24) | word 0: enable bit 0, alpha to coverage 1, its dither 2, sample locations 3, grid 4, samples 8-12, coverage modulation 13-14, raster samples 15-19, coverage to color 20, its output 21-23. Sample locations in bytes 4-19 | word 0 `5`, locations `0x88` |
| VertexAttrib (4) | stream bits 0-4, format set bit 6, offset 7-20, NVN format from bit 21 | `0` |
| VertexStream (8) | u32 stride, u32 divisor | `0` |

Enums: comparison 1 never .. 8 always; stencil op 1 keep, 2 zero, 3 replace, 4 increment,
5 decrement, 6 invert, 7 and 8 wrapping; blend equation 1 add, 2 subtract, 3 reverse subtract,
4 min, 5 max; blend factors 1-0xb (zero, one, source/destination color and alpha, saturate),
0x10-0x13 dual source, 0x61-0x64 constant color and alpha; face 1 front, 2 back, 3 both.

A program's stage pairs (SetShaders) give each stage's data address. It starts with a 0x30-byte
header (magic `0x12345678`, code size in word 1), then the SPH and code; the SPH shader type
(bits 10-13 of word 0: 1 vertex, 5 fragment) names the stage. The stage's constant pool,
which the driver binds as hardware constant buffer 1, follows the code at the next 256-byte
boundary (data address + 0x30 + code size, aligned up). The driver binds the title's uniform
buffer `i` at hardware slot `i + 3`. Texture handles go to the stage's texture constant buffer
at `0x20 + 8 * i` for binding `i` (BindTexture writes them through LOAD_CONSTANT_BUFFER).
Storage buffer `i` of a stage with SPH type `t` has its descriptor (address, size) in constant
buffer 0 at `(16 * t + 1 + i) * 16` (vertex storage buffer 0 at 0x110). With these, all 486 programs
the reference game bound in 90 s translate; only vertex and fragment stages occur.

The reference game in gameplay draws about 2,800 times per present, almost all indexed
triangle lists with 16- or 32-bit indices, a few strips, points and line strips; 4% instanced.
It uses no stencil test, advanced blend or multisampling, 18 vertex formats and constant-color,
min and max blending.

## Shaders

A program lives at the address in 0x582/0x583 plus its stage's offset (0x801 + 0x10 * stage;
0x800 bit 0 enables the stage, VertexB always runs). It is a 0x50-byte header (SPH) and 64-bit
instructions; every fourth word, at each 32-byte boundary counted from the end of the header, holds
scheduling controls. A program ends with a branch to itself. SPH word 0 bits 0-4: 1 vertex,
2 pixel. Pixel programs: generic input `i`'s interpolation is byte 0x18 + i (2 bits per component:
unused, constant, perspective, screen linear); the render targets written are the u32 at 0x48
(4 bits each), sample mask and depth bits 0 and 1 of 0x4c. At EXIT the colors are in R0 on, four
registers per enabled target (a disabled component still takes its register), then the sample
mask and, in the register after it, depth.

Branch targets are the branch's address + 8 + the signed 24-bit offset at bit 20, counted in
words including scheduling words; a target that lands on a scheduling word is the instruction
after it (Eden's `Location::Align`). A BRX adds its register to the unaligned address (the
compiler's tables hold absolute code addresses and the offset cancels the branch's own address)
and aligns the sum; SSY, PBK and PCNT push regardless of
their predicate field. Attributes are byte addresses: position 0x70,
generic `i` at 0x80 + 16i, instance and vertex IDs 0x2f8/0x2fc. Texture handles are words in the
bindless constant buffer (slot in 0x982): TIC index bits 0-19, TSC index bits 20-31.

`gpu/src/shader/translate.rs` turns a program into SPIR-V 1.3 for Vulkan: constant buffers are
storage buffers at bindings 0-17, textures combined image samplers from binding 18 (at most 32),
storage buffers for global memory from 50 (at most 16), generic attributes and render targets at
their own locations. Fragment output variables take each render target format's numeric type:
`vec4` for float, unorm and snorm, `uvec4` for unsigned integers and `ivec4` for signed ones,
with disabled components zeroed in the same type and integer outputs keeping the register bits.
`Options::outputs` holds one type per target and defaults to float. NVN keeps the descriptors of
the buffers a program reads with LDG in constant buffer 0 at 0x100-0x700 (address low, address
high, size; the title's text pass reads its glyph records that way), and the translator
dispatches each LDG over those by address.

A queued buffer is an NvGraphicBuffer, 0x16c bytes the title passes once per slot with
SetPreallocatedBuffer (transaction 14). As u32 words: 0 magic `GBFR`, 1 width, 2 height, 3 stride
(pixels), 4 Android format (1: RGBA8888), 5 usage, 7 slot, 13 magic 0xdaffcaff; then one surface
from word 23: width, height, color format (u64 at 25; 0x100532120 is A8B8G8R8), layout (27; 1
pitch, 3 block linear), pitch in bytes (28), nvmap handle (29), offset in it (30), kind (31),
block height log2 in GOBs (32), size in bytes (37). The reference title presents 1920x1080 frames
in handheld mode too, two of them in one nvmap allocation at offsets 0 and 0x870000, the height
padded to whole blocks (1152 rows).

### Depth comparison regression check

Replay a recording that repeatedly samples an R16 array with depth comparison while rendering
new shadow maps into its layers. Set `THESEUS_HEADLESS=1`, `THESEUS_TRACE_PERF=1` and
`THESEUS_SCREENSHOT` to a directory outside the checkout. Compare the same scene before and
after the change, including a moving shadow and a surface in shadow. Check that the shadow
updates and light stays behind the occluder. In a Vulkan call trace, repeated samples of the
same version should issue no further image-to-buffer copies. Updating one layer should issue
a fresh copy using the same buffer, with no new allocation.

### Resource pool regression check

Replay a loading sequence that fills the spare image and buffer pools, followed by repeated
frames using different target dimensions and upload sizes. Trace Vulkan allocations after the
frames repeat. A working set that fits in the pools should stop allocating target images and
transfer buffers once the submissions using them have completed. Compare screenshots across
the transition to check that recycled images are initialized for their new targets.
