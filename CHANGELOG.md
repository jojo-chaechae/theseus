# Changelog

Versions and milestones: [docs/roadmap.md](docs/roadmap.md).

## Unreleased

- Added the GNM NVN backend for PS4 (`packs/source/switch1/runtime/nvn_gnm.c`,
  `THESEUS_NVN_REPLACE=gnm`): NVN command logs become PM4 through opengnm with no Maxwell
  methods in between; command buffers pipeline through a ring submitted without waiting
  (`begin` waits for a slot's previous serial before reusing it), fenced syncs complete at
  `SyncWait` (and `QueueWaitSync`/`QueueFinish`) rather than at the fence, and flips are
  submitted by a worker once the display copy is done (`THESEUS_NVN_GNM_SYNC=1` restores
  waiting at every submit). `CopyTextureToTexture` is one DMA copy for whole-image
  equal-format copies and a staged CPU conversion otherwise; single-layer render-target
  views are normalized to layer 0 (one title's views carry 39/35 there, which split targets
  and blacked sampled frames), and the video-out crop wait is time-based so slow titles open
  the display. A second title (no game pack) now plays its intro film, menus, save creation
  and hut gameplay on the console (see `docs/dev/debt.md`).

- `theseus build --target android-arm64` and `--target android-x64` build static bionic executables
  (API 30) with the NDK named by `ANDROID_NDK_HOME`; `tools/difftest.py --target android-arm64` runs
  the test programs under qemu-aarch64.

- `theseus build --target android-arm64-apk` and `android-x64-apk` package the program as a
  debug-signed APK: a shared library that NativeActivity loads, with its stdout and stderr in
  logcat and in files. `tools/difftest.py --target android-x64-apk` runs the test programs on an
  x86-64 emulator (`tools/android-emulator.sh`). No Vulkan renderer or input for Android yet.

- AArch64 pointer authentication decodes: the hint forms (`PACIASP`, `AUTIBSP`, ...), the one-source
  `PACIA`..`AUTDZB` and `XPACI`/`XPACD`, `PACGA`, the `BRAA`/`BLRAB`/`BRAAZ`/`RETAA` branches and
  returns, and `LDRAA`/`LDRAB`. Pointers are never signed, so these are the identity (see
  debt.md). `difftest` covers them in `t_pauth.c`.

- AArch64 memory tagging decodes: IRG, GMI, ADDG, SUBG, LDG and the tag stores (STG, STZG, ST2G,
  STZ2G) with their addressing modes. No tags are stored (see debt.md); the zeroing stores clear
  their granules. `difftest` covers them in `t_mte.c`, which needs the Linux test runtime's
  anonymous `mmap`.

- AArch64 SIMD by-element saturating multiply-accumulates decode and lift: SQDMLAL, SQDMLSL and
  SQDMULL (vector, `2` forms, and scalar), and SQRDMLAH and SQRDMLSH (vector and scalar).
  `difftest` covers them in `t_simd.c`.

- `theseus title` and `theseus stats` take a `.nup`. `stats --rank` lists the undecoded words
  by count, with the first address each occurs at. `build` refuses `.nup` inputs for now.

- `horizon` NSO segments flagged ZBIC (bit 7 of the flags) are decoded with a clean-room ZBIC zstd
  decoder (`packs/source/horizon/src/zstd.rs`, from Longshot, GPL-3.0). Every segment's SHA-256 is
  checked against the decompressed bytes, for both codecs.

- `switch2` source pack (loader only): reads `.nup` title containers (superblock, SHA-256-checked
  TOC, raw and zstd members, per-file hashes), selects the program as Eglantine does (a standalone
  update boots alone; an update's ExeFS overrides the base's), and places its NSO modules as
  `switch1` does. Keys are not needed. See [packs/source/switch2](packs/source/switch2/README.md).

- `crates/vulkan::Gpu::headless` requests Vulkan 1.1 and enables `VK_EXT_custom_border_color`
  only after checking the extension, Vulkan 1.1 feature-query entrypoint and both feature bits.

- The Switch builder rejects identical base and update inputs and preserves the cached RomFS
  if extraction fails or produces a short image.

- `switch1` shaders: fragment outputs now match each attached render target format's numeric
  type (`vec4` for float/unorm/snorm, `uvec4` for unsigned, `ivec4` for signed, including mixed
  MRTs) and preserve integer register bits; typed options default to float, default-float SPIR-V
  hashes and AOT extraction are unchanged, and typed runtime variants have distinct cache and
  miss identities (`packs/source/switch1/gpu`, `packs/source/switch1/rt`).

- `switch1` shader translation marks written `R16_UNORM`, `R16G16_UNORM` and
  `R16G16B16A16_UNORM` fragment locations with one SPIR-V 1.3 `OpModuleProcessed`
  (`theseus.unorm16=XX`) record. These outputs keep `vec4` float semantics, and default-float
  modules remain byte-identical.

- PS4 package runner (`tools/ps4-pkg.py`): add `--first-install` for a title that is not installed
  yet, so the install skips the kill and uninstall and a failed install leaves a running
  application alone; the option conflicts with `--no-install`. Host-only mock tests cover the
  default and first-install paths.

- PS4 package runner (`tools/ps4-pkg.py`): add `--no-kill` to omit the kill command during
  replacement or relaunch. Replacement still uninstalls, installs and launches; `--no-install`
  sends only the launch URI. Host-only mock tests check exact control calls and install failure.

- Runtime: fold higher guest address bits into each thread's `rt_lookup` direct-mapped cache index,
  so functions at the same offset in nearby 16 KiB blocks no longer collapse into one cache slot.

- `switch1` vi frame pacing diagnostics: create `pacing.enabled` beside the title data to log one
  aggregate per 120 display ticks with display tick spacing and late/missed deadlines, actual guest
  `QueueBuffer` intervals, queue depth, queue-to-dequeue delay, observed
  `nvnWindowGetPresentInterval`/`nvnWindowSetPresentInterval` values, and main-thread
  `WaitForAddress` blocked duration/count and near-tick wakeups. Off by default; timing is unchanged
  without the marker (`srv_vi.c`, `vi_pacing.c`, `nvn_ops.c`, `kernel.c`).

- PS4 performance (`vulkan-ps4`, `crates/vulkan`, `switch1/rt`): present rendered GPU color targets
  directly through the display swapchain (GPU blit plus asynchronous VideoOut flip worker) instead
  of CPU readback and software scaling; deduplicate adjacent full GPU barriers; write descriptor-set
  entries and precomputed vertex-input tables directly in O(1); store single-mip, single-layer 2D
  color render targets in `1D_THIN` micro-tiled memory with GPU tile/untile compute copies,
  descriptor-table-based draw clears, and matching copy/blit paths; add GPU completion-wait timing
  to `THESEUS_TRACE_PERF`. During outdoor 3D gameplay the per-frame GPU wait fell from about 16.5 ms
  to 12.5 ms with unchanged visual parity against desktop Vulkan.

- `switch1` shader translator & PS4 graphics parity (`packs/source/switch1/gpu`,
  `tools/ps4_shaders.py`, experimental `vulkan-ps4` & `opengnm-psbc`): initialize generic
  `Stage::Vertex` outputs to `(0, 0, 0, 1)` to match Maxwell hardware defaults (fixing `NaN`
  shadow-map reference coordinates when a vertex shader leaves `.w` unwritten); switch
  `opengnm-psbc` fragment shaders to `SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS(0)` to match Mesa 25
  ACO `load_front_face` (`0.0 < front_face`), fixing inverted two-sided surface normals; map
  `D24_UNORM_S8_UINT` sampling to `IMG_DATA_FORMAT_8_24` (low 24-bit depth), fix `lodbias`
  fixed-point scaling (`s5.8`, `* 256.0f`), depth-bias format/slope registers, and `1D_THIN`
  cubemap layout in `vulkan-ps4`; parallelize offline `ps4_shaders.py` compilation across CPU
  cores. Outdoor 3D gameplay on PS4 hardware now matches desktop Vulkan lighting, cast shadows,
  colors, and post-processing.

- Generalized AOT shader pipeline (`crates/shaders`, `crates/cli`, `packs/source/switch1/gpu`,
  `packs/source/switch1/rt`): extract and translate static `BNSH`, `BAHS`, and `GLSLC` Maxwell
  shaders from Switch executable segments and RomFS containers (`Yaz0`, `SARC`, and `zstd` via
  external `zstd`) into `<work>/shaders/spv/*.spv` + `index.tsv` via `theseus shaders` and
  `theseus build` (with automatic `opengnm-psbc` compilation for PS4 targets when configured).
  Added `THESEUS_SHADER_FALLBACK` (`compile`, `miss`, `strict`) for runtime miss policy.

- `ps4-pkg` / `switch1` (`ps4-pkg.py`, `srv_hid.c`, experimental `vulkan-ps4`): add `--input`
  (`input.txt` beside image data) for scripted PS4 runs and latch live button rising edges
  across two presented frames; set `VGT_INSTANCE_STEP_RATE` to `1` for instanced UI/font
  glyphs; compute-tile `BC1`–`BC7` textures as `1D_THIN`; add `2_10_10_10` / scaled vertex
  formats, single-mip single-layer `2D` views of multi-mip arrays/cubemaps, and byte-aligned
  vertex attribute base addresses in `vk_ps4_command.c`. The reference title now passes save
  creation and enters indoor and outdoor 3D gameplay on PS4 hardware without GPU faults.

- `switch1` shader translator: optimize `BRX` translation to execute static basic blocks in
  a single `OpSwitch` case with a balanced-binary `default` dispatcher for mid-block dynamic
  jumps instead of single-instruction stepping. Eliminated a ~350x GPU stall (~44.8 ms to
  0.13 ms on a hotspot draw in the reference Switch title on PS4 hardware).

- `switch1` video & PS4 display (`video.c`, `orbis_media.c`): parallelize `vic` frame
  blending and block-linear ABGR swizzle across a 3-worker pthread pool (4 threads total)
  with aligned LUTs and hoisted SSE2 shifts (18.5 ms to ~6.5 ms per frame on PS4), and
  optimize `orbis_media` software scaling. Combined with linear `read_frame`, GPU blits,
  and `BRX` shader translation, the linked PS4 renderer reaches ~50 FPS pre-video and
  28–33 FPS through the reference title's intro movie and 3D title screen.

- Release the pixel buffer when the decoded-video queue drops its oldest frame.

- The linked PS4 renderer now renders full-screen, full-color intro movie frames of the
  reference Switch title on PS4 hardware without GPU faults, using guarded whole-surface
  depth copies and CPU fallbacks for selected depth and color blits (including packed
  B10G11R11 to RGBA8 sRGB conversion).

- `ps4-pkg`: `tools/ps4-pkg.py --shots DIR` captures 1 fps PNG screenshots from portable
  Switch builds (via `shots/` beside the title data or `THESEUS_SCREENSHOT`) and pulls them
  back after the run.

- Switch shader translation now handles register-form `HSETP2` half-float comparisons.

- Renderer errors for unsupported blits include surface sizes, rectangles and filtering.

- `ps4-pkg`: Switch modules now start at 1 GiB so large installed executables have room
  below them. Existing `--roots` files still work.

- `ps4-pkg`: `tools/ps4-vulkan.sh` builds an experimental linked Vulkan renderer with
  precompiled shader modules and platform input, audio and display. The runner replaces
  cached binaries on the console when the PC compiler changes.

- `ps4`: a standalone Vulkan test draws 600 frames with precompiled shaders, vertex buffers,
  fragment storage buffers, and a four-color texture on PS4 hardware.
  `theseus package` packages a standalone PS4 application ELF for tests like this.

- `ps4`: Switch movies are decoded on the console. `tools/ps4-ffmpeg.sh` builds FFmpeg's VP9
  decoder for it, and a build with `THESEUS_PS4_FFMPEG` set links it in. The reference game
  opened the decoder; its movies are not visible until shader draws are.

- `switch1`: block-linear frames are read in memory order, a GOB at a time, into a buffer kept
  between frames. On the PS4 a 1080p frame took 18.4 ms to read and now takes 5.7 ms. The
  reference game went from 13.9 to 25.1 frames per second.

- `ps4-pkg`: the log reports the frame rate and the time spent reading and showing each
  frame, each audio stream's underruns every 10 seconds, and the first controller button
  changes. The audio renderer logs its frame rate and cost.

- `ps4`: guest fused multiply-adds call an exact `fmaf` in the program instead of the console
  C library's, across a module boundary. The CPU has no FMA instruction.

- `ps4-pkg`: after a run, `tools/ps4-pkg.py` adds the console's log of interpreted code to
  `<work>/roots.txt` for the next build's `--roots`.

- `ps4`: a dropped FTP connection resumes the data upload where it stopped instead of sending
  the file again.

- `ps4-pkg`: look up precompiled shaders on the console. Translated programs are named by a
  SPIR-V hash and loaded from `shaders/<base|neo>/`. Missing ones are written out, and
  `tools/ps4-pkg.py` compiles them on the PC with opengnm-psbc for the next run. Draws are
  still not rendered.

- `ps4-pkg`: play PCM through AudioOut. Mix mono, stereo and six-channel sources into stereo,
  with conversion from 32 to 48 kHz.

- `ps4-pkg`: use the initial user's controller for player one, including both sticks, the d-pad,
  shoulders, triggers, Options and touchpad click.

- `ps4-pkg`: present guest framebuffers through VideoOut. The CPU renderer handles RGBA8 and
  BGRA8 color clears and matching-format blits. Shader draws remain unsupported.

- `ps4-pkg`: use 2 MiB host stacks for guest threads and direct memory for the runtime heap.
  The Switch graphics driver now allocates its 64 KiB ioctl buffer only during the call.

- `ps4-pkg`: the runner uploads Switch runtime data from the build's work directory. A package
  and a payload with the same base name share data and saves on the console.

- `ps4`: `--target ps4-pkg` builds a program as a fake package, which `tools/ps4-pkg.py` installs
  and runs. The Orbis PAL's application variant starts from OpenOrbis's crt1, sends the output to
  a TCP connection the PC makes, maps guest memory from direct memory (4.4 GiB, against the
  flexible memory's 440 MiB) and exits through the system service.

- `ps4`: `tools/ps4-pkg.py` installs a fake package on the console, starts it and prints its
  output from a TCP port it listens on, through nexHEN's installer service and a control payload
  ([tools/ps4/ctl.c](tools/ps4/ctl.c)). An installed application has 4.4 GiB of mappable direct
  memory, against 96 MiB for a loader payload ([docs/dev/ps4.md](docs/dev/ps4.md)).

- `ps4`: Switch titles build with `--target ps4` (the `switch1` runtime without its host GPU,
  display and audio), and `tools/ps4-run.py` uploads the RomFS and fonts, sends the payload and
  prints its output. On the console the reference game starts its services and threads and
  presents its first frame (not shown), then runs out of the ELF-loader process's memory.
  PAL: the host stack size for guest threads (8 MiB on the PS4); the Orbis PAL supplies
  `clock_nanosleep` and `pthread_setname_np` for Rust's standard library.

- `switch1`: guest memory works on hosts whose pages are larger than Horizon's 4 KiB (16 KiB on
  the PS4 and Apple arm64): a host page is mapped while it backs a guest page, MapMemory copies
  instead of moving pages, and shared memory the host cannot map as itself is a copy kept current
  by the services' stores. `THESEUS_HOST_PAGE=16384` tries this on Linux; the reference game runs
  the same with it. PAL: unmapping and anonymous shared memory (`memfd_create`, `shm_open`).

- PAL: a user signal handler (SIGUSR1, for the switch1 wait dump) and loading shared libraries
  (none on `ps4`); `rt_once` in place of `pthread_once`, whose type differs between the OpenOrbis
  headers and the console's C library. The switch1 runtime keeps its per-request IPC state under a
  thread key, not `__thread`, takes glibc's writer-preferring rwlock only on glibc, and builds its
  write watches only on Linux.

- `ps4` target for the CPU core: `theseus build --target ps4` makes a payload for the console's
  ELF loader (nexHEN, port 9021), with the OpenOrbis toolchain's headers and stubs and the
  console's own libkernel and C library, no Sony SDK. An Orbis platform layer
  ([orbis.c](runtime/pal/orbis.c)) declares the FreeBSD calls it uses itself, since the OpenOrbis
  headers carry Linux values; the runtime's Rust half is built with a rebuilt standard library
  ([ps4-rtlib.sh](tools/ps4-rtlib.sh)). The guest image is embedded in the payload. Notes:
  [docs/dev/ps4.md](docs/dev/ps4.md). `tools/difftest.py --target ps4` runs the test programs on
  the console (`local.toml`); all 195 pass on a PS4 on firmware 14.02, as on `linux-x64`.
  `--build-only` builds them without a console, which CI does for `ps4`.

- Runtime platform layer (PAL, [pal.h](runtime/include/theseus/pal.h)): page size, fixed
  mappings, file mappings, the clock, address-keyed waiting, fault reports and a per-thread
  pointer, with a POSIX (Linux) implementation. Outside it the runtime's C uses only calls that
  mean the same on every host, and no `__thread`, which the PS4's ELF loader does not set up. No
  change in speed on the reference game (about 92 fps either way, three interleaved runs each).

- `switch1`: the render thread keeps the GPU mappings it found last (by 64 KiB block, until the
  page table changes) and finds constant buffers, vertex buffers and texture handles through
  them, not through nvdrv; the page table generation is a shared counter, not a call. The
  reference game's walk goes from about 90.9 to about 95.3 fps (render thread 7.9 to 7.4 ms a
  frame, five interleaved runs each).

- `switch1`: nvdrv counts changes to the GPU page table, and a texture whose cached view was made
  under the same page table is not translated again to check for a remap; the texture header and
  sampler pools are translated once per page table, not per texture. The reference game's walk
  goes from about 91.7 to about 95.5 fps (render thread 7.8 to 7.4 ms a frame, three interleaved
  runs each).

- `switch1`: a render target's copy is not written to guest memory when newer targets cover all
  of its memory (the game reuses its transient targets every frame); before, it was swizzled in
  and the newer targets' bytes put back over it. The reference game's walk goes from about 90.4
  to about 94.6 fps (three interleaved runs each).

- `switch1`: finding the import that holds a range read in place asks a 64-slot cache of recent
  finds (by 1 MiB block, emptied when an import is dropped) before the import tree. The reference
  game's walk goes from about 88.5 to about 91 fps (render thread 7.8 to 7.5 ms a frame, three
  interleaved runs each).

- `switch1`: marking the pages a draw reads in place skips ranges already marked for the
  submission being recorded, and pages already at that mark, instead of an atomic maximum on
  every page of every vertex and index range. The reference game's walk goes from about 85 to
  about 88 fps (three interleaved runs each).

- Release builds use fat LTO with one codegen unit. The reference game's walk goes from about
  84 to about 89 fps (render thread 8.3 to 7.7 ms a frame, three interleaved runs each).

- `switch1`: the GPU thread only decodes; a render thread runs the draws, compute launches,
  clears, copies, memory writes and releases it sends, with its own copy of the registers kept
  current by the stream. Only a semaphore acquire waits for the render thread. The reference
  game's walk goes from about 76 to about 87 fps (render thread about 79% busy, decoder 23%).

- `switch1`: GPU submissions run on a GPU thread of their own. The guest's submit ioctl queues
  the entries and returns instead of decoding and rendering them before it does (about 21 ms a
  frame the guest's render thread waited). Fences are reached once the GPU thread has run the
  work; an asynchronous syncpoint wait that times out now arms an event slot that fires when the
  fence is reached; vi shows a queued buffer once the submissions before it have run. The
  reference game's walk stays at about 76 fps: the GPU thread is now about 89% busy and is the
  limit.

- `switch1`: a draw whose bindings match the last draw with the same descriptor layout in the
  same submission reuses that draw's descriptor set and skips the rebind. About 60% of
  descriptor writes were repeats; the reference game's draw time goes from about 8.2 to about
  7.8 ms per frame, with no measurable fps change (the guest's submit thread is the limit).

- `switch1`: a GPU write is matched against the programs compared this submission by 64 KiB
  page instead of against a list of every one, which each constant-buffer write walked. The
  reference game's walk goes from about 71 to about 76 fps.

- `switch1`: the resolved-texture cache also keeps depth samples, copies of layered targets
  (a shadow map's cascades) and guest textures over targets (cube maps the GPU renders), each
  checked against the versions of the targets it was made from. About 15% of texture lookups
  missed it and redid the whole resolution; the reference game's walk goes from about 67 to
  about 71 fps.

- `switch1`: a draw takes the renderer's scratch instead of swapping in a new one, which
  allocated and zeroed the descriptor scratch each draw (about 4% of the render thread). The
  reference game's walk goes from about 64 to about 67 fps.

- `switch1`: draws reuse their descriptor scratch instead of clearing two new ones each.
  With the two changes before, the reference game's walk goes from about 62 to about 64 fps.

- `switch1`: a program found unchanged in guest memory is not compared again until the next
  guest submission or a GPU write over it (about 4% of the render thread).

- `switch1`: macro calls collect their parameters in one reused buffer instead of a new one
  each (about 3% of the render thread in allocation).

- `switch1`: the range of an index buffer read in place is found with AVX2 when the CPU has
  it. The reference game's walk goes from about 60 to about 62 fps.

- `switch1`: finding the compute write a read forwards from uses the same sorted ranges.
  The reference game's walk goes from about 58 to about 60 fps.

- `switch1`: the renderer reads the clock for its per-second counters only with
  `THESEUS_TRACE_PERF=1` (about 2% of the render thread otherwise).

- `switch1`: a render target a clear replaces entirely is not first read from guest memory.
  The reference game's walk goes from about 57 to about 58 fps.

- `switch1`: reads of guest memory check outstanding GPU writes with a binary search over
  sorted ranges instead of a scan of every one. The reference game's walk goes from about 54
  to about 57 fps.

- `switch1`: vi releases a shown buffer once the display has copied it, instead of at the
  next frame, so a double-buffered title can render the next frame while this one is shown.
  The reference game's walk goes from about 44 to about 54 fps.

- `switch1`: texture checks hash guest memory only after a kernel write watch saw a write
  to it. In the reference game's walk, hashes drop from about 2,200 to about 5 per second.
  `THESEUS_NO_WRITE_WATCH=1` turns it off.

- `switch1`: GPU address lookups remember the last mapping per 64 KiB block. With the macro
  change the reference game's walk goes from about 40 to about 44 fps.

- `switch1`: macro calls no longer allocate and clear a copy of macro memory each (about 8%
  of the render thread).

- `switch1`: recording turns off the driver's inline command flag (`nvnPrivate0`, located
  from title settings) so every command goes through a wrapper. The tested titles record
  without gaps. Copy row and image strides are recorded.

- `switch1`: `THESEUS_NVN_RECORD=1` records immutable command lists and reports writes
  outside observed calls. Queue operations reach an ordered consumer without a history limit.
  `THESEUS_TRACE_NVN_OPS=1` counts submitted commands, draws, dispatches and recording gaps.
  Maxwell still renders all titles.

- `switch1`: `THESEUS_NVN_RECORD=1` tracks NVN resource lifetimes, handle mappings and
  descriptor registrations. The Maxwell renderer checks registration changes on view reuse.

- `switch1` records NVN object lifetimes and recent queue operations alongside the guest
  driver. `THESEUS_TRACE_NVN_OPS=1` reports per-queue serials and counts about once a second.

- `switch1` resolves host NVN wrappers by name at lookup. Optional call timing includes the
  wrapper and now covers device procedure lookup too.

- `switch1`: draws read vertices and indices where the guest wrote them, through guest memory
  imported with VK_EXT_external_memory_host, instead of copying them, unless a GPU write is on its
  way there. The runtime reports unmapped and replaced pages so stale imports are dropped; a
  constant, inline or copy write over memory that queued work reads waits for it.
  `THESEUS_NO_ZERO_COPY=1` copies as before. In the reference game the bytes copied per frame fall
  from 28 MB to 15 MB and the walk replay runs at about 41 fps instead of 38.5.

- `switch1` `audout:u`: Stop releases the buffers still appended, as Horizon does. A Unity title
  waited for them forever when it stopped its output.

- `switch1`: `THESEUS_TRACE_NVN=1` counts and times every NVN function the title calls through
  the addresses `nvnBootstrapLoader` and `nvnDeviceGetProcAddress` hand out, and prints the
  counts every 10 seconds. The title settings (version 2) carry `nvnBootstrapLoader`'s address.
  In the reference game, the guest's own NVN code takes about 1.2 million calls and 30 ms a
  second outside the queue: recording is cheap. `nvnQueueFlush` blocks for about 21 ms a frame
  while the GPU thread translates.

- Runtime: `rt_replace` puts a native function in place of a guest function for indirect calls
  and tail calls (calls across modules included), at any time: replacing empties every thread's
  lookup cache. `rt_lookup_guest` still reaches the guest function.

- `switch1` GPU: syncpoint increments, semaphore releases and reports that follow compute work
  now wait for the host GPU to finish it (a timeline semaphore and a completion thread), instead
  of the GPU thread waiting for all work at the end of each such submission and before each
  report. nvdrv hands out fences before they are reached and syncpoint waits block. In the
  reference game GPU waits drop from about 37 to 1 a second.

- `switch1` GPU: a texture read over a pending target writeback no longer waits for the GPU when
  newer targets cover the overlap; the writeback leaves memory under newer targets alone when it
  lands. This removes the GPU wait the reference game hit once per frame (a bloom texture over a
  dropped G-buffer target) and cuts the GPU thread's draw time per frame by about 12%.

- `switch1` GPU: a target dropped for another is no longer written back to guest memory when newer
  targets cover all of its memory before the writeback lands; their own writebacks replace it. In
  the reference game this skips about 70% of target writebacks (transient targets cycled through the
  same memory every frame) and cuts swizzling on the GPU thread by a third. `THESEUS_TRACE_PERF`
  counts writebacks done and dropped.

- Game pack for the reference game (1.6.0): dynamic frame rate. It presents every vblank at the
  host display's refresh rate and scales game time by the measured frame time (`THESEUS_SET_FPS=original`
  keeps 30 fps); about 36-40 fps in the opening area where it held 30.

- `switch1` vi ticks at the host display's refresh rate instead of 60 Hz when a game pack asks
  (`vi_follow_host_refresh`).

- Game packs, format v0: `packs/game/<name>/game.pack` names a title, the builds it supports by
  module build ID, native C hooks called on entry to guest functions, and settings
  (`THESEUS_SET_<NAME>`). The builder links the pack for a title it names and refuses builds it does
  not list.

- `theseus dump <image> -o <dir>` writes each loaded segment and the symbol list, for reading a
  title's code with other tools.

- `switch1` reports presentation intervals and draw recording time per frame in the performance trace.

- `switch1` invalidates sampled views when remapping replaces a cropped target copy.

- `switch1` borrows the GPU handle when allocating stream space.

- `switch1` skips repeated raster, depth and blend constant commands within a pass.

- `switch1` looks up stream uploads by address and size and checks page write stamps.

- `switch1` skips unchanged pipeline and stencil commands within a render pass.

- `switch1` searches sorted target ranges for texture overlaps and readback.

- `switch1` uses the renderer hash for graphics and compute pipeline lookups.

- `switch1` caches two sampled views per bucket keyed by texture and sampler indices.

- `switch1` reuses sampled single-layer target copies until their source changes.

- `switch1` keeps texture views across writes to unrelated host ranges.

- `switch1` checks the last GPU mapping first on repeated address translations.

- `switch1` reuses uploads across 300-draw batches sharing a fence.

- `switch1` uses a multiply and rotate hash for renderer lookups.

- `switch1` copies constant buffers only through the last word a shader can read.

- `switch1` writes back pairs of rows together for block-linear targets with whole 64-byte
  row segments and an even height.

- `switch1` copies uploads from live heap and physical regions under the memory map lock,
  avoiding a host page query for each buffer.

- `switch1` reuses storage for vertex bindings, blend state and pipeline keys across draws.

- `switch1` reuses resolved texture views and samplers for direct reads after checking both
  pool entries, the mapping and the texture’s next hash check.

- `switch1` builds a Vulkan descriptor update template once per shader and fills its bindings
  without allocating lists of descriptor writes on every draw.

- `switch1` skips searches through queued GPU writes when no marked page overlaps an upload
  or a guest memory read.

- `switch1` copies 16-bit and 32-bit draw indices in fixed-width loops that also find the
  vertex range and replace primitive restart markers.

- `switch1` allocates descriptor sets in batches and reuses them after the slot's fence signals.

- `switch1` reuses views of unchanged guest textures between draws when no render target
  or pending write overlaps any level, skipping repeated layout and overlap checks.

- `switch1` sends work to the GPU every 300 draws even after a compute launch. Later draws
  can still read the launch's results because the command buffers share a fence.

- `switch1` submits recorded work every 300 draws (not after a compute launch in the same
  submission), so the GPU runs while the rest is recorded, and keeps six command buffers in flight
  instead of three. Breath of the Wild's gameplay runs at 12 fps instead of 11.
- `switch1` does not wait for the GPU when a new color target lies inside memory several depth
  buffers held together. Breath of the Wild puts a 640x360 target across two 736x720 depth
  buffers each frame.
- `switch1` keeps up to 256 MiB of returned transfer buffers instead of 48 buffers. Breath of the
  Wild returns about 120 compute readbacks a frame, so most were freed and made again each frame
  (about 26 ms a frame); its gameplay runs at 11 fps instead of 6.
- `switch1` does not wait for the GPU when a new color target lies inside the memory of a depth
  buffer: what the depth buffer holds is not read as color.
- `switch1` copies a color array or cube texture whose layers are render targets of its size and
  format from those targets on the GPU, instead of waiting for them to reach guest memory. Breath
  of the Wild reads a two-layer 640x360 array and a 64x64 cube that way every frame.
- `switch1` waits for the GPU only for the levels of a texture its sampler's LOD range reaches;
  the other levels are read again once the GPU's writes reach memory. Breath of the Wild's bloom
  chain reads one level while it renders the next, and waited for the whole chain each time.
- `switch1` reads what a compute launch wrote from the GPU when a later launch or draw of the same
  submission reads it (as storage, a constant buffer or index data) instead of waiting for the GPU
  to finish and copying it back. Breath of the Wild's gameplay waited about 70 times a second.
- `switch1` keeps recently used render targets and transfer buffers available for reuse when
  the pools fill up.
- `switch1` reuses the transfer buffer for depth comparisons on color textures and skips the
  copy when the source is unchanged.
- `switch1` samples an R16 or R32F texture with depth comparison through a D16 or D32F copy of it.
  The hardware compares against those color formats as against depth; Vulkan compares only with
  depth formats and this GPU has no comparison for R16_UNORM, so the lookup was undefined. Breath
  of the Wild's volumetric light marches a half-size R16 copy of its shadow cascades that way.
- `switch1` clamps depth instead of clipping it when ViewportClipControl's geometry clip asks for
  it (WZero, FrustumXY and the other modes that leave z unclipped). Breath of the Wild renders its
  sun shadow cascades that way, so the casters between the sun and a cascade's near plane (the
  ceiling and walls of the Shrine of Resurrection) were clipped out of the shadow map and its
  volumetric light lit the whole room, a bright sun glow in the upper right. The room is blue and
  shadowed now. The draw list shows the register.
- `switch1` fills every layer of an array texture over depth buffers from the depth buffer
  rendered at that layer's address. Breath of the Wild renders its three sun shadow cascades as
  separate 896x896 depth buffers and samples them as one array; only the first layer was copied
  and the two farther cascades were undefined.
- `switch1` records and replays input: `THESEUS_INPUT_RECORD=<file>` writes player 1's buttons and
  sticks at each change with the frame the game was at, `THESEUS_INPUT_REPLAY=<file>` gives them
  back at the same frames, so a walk played once by hand can be repeated to compare builds at the
  same spot. `THESEUS_INPUT` can push the left stick (`sleft sup sright sdown`) and hold a step
  (`*<seconds>`).
- `switch1` samples the whole mip chain of a texture a draw renders into. Breath of the Wild builds
  its bloom by rendering each level of one texture from another and picks the level a pass reads
  with the sampler's LOD range; the view used to stop below the level being drawn, so the upsample
  passes (reading level 4 into 3, 3 into 2, 2 into 1) were clamped to the level above the one they
  draw and added that larger, sharper image instead of the blurred smaller one. Fireflies, orbs and the Sheikah terminal got cyan halos offset from
  their cores and hard rings; the bloom is soft and centred now, handheld and docked. The drawn
  level is copied in as it was before the draw. The draw list shows the viewport.
- `switch1` can run the game in docked mode: `THESEUS_DOCKED=1` makes `am`, `apm` and `vi` report
  docked mode and a 1920x1080 display. Breath of the Wild renders at 1600x900 then, and the stepped
  outlines around fireflies, glowing orbs and the Sheikah terminal runes that the 1280x720 handheld
  resolution shows are gone.
- `switch1` takes input from a gamepad (SDL3): buttons by position, both analog sticks, the
  triggers as ZL and ZR, hot-plugging, and it keeps working while the window is not focused. The
  keyboard still works.
- `switch1` no longer loses a condition variable wake-up: WaitProcessWideKey set the variable's
  waiter flag after it gave up the mutex, so a signaler that took the mutex in between skipped its
  signal and the waiter slept forever. Breath of the Wild stopped at boot in about half of the runs
  (the main thread waiting for workers that were never woken). The shader translator treats TMML
  as a result-writing instruction, which fixes a fatal error. Debug aids: `THESEUS_DUMP_STEP`,
  `THESEUS_DUMP_SAMPLED`, `THESEUS_TRACE_RETARGET`, `THESEUS_TRACE_CV`; the draw list shows the
  depth buffer, depth range and polygon offset.
- `switch1` writes depth with the depth test off when depth writes are enabled and the fragment
  program exports depth (Vulkan needs the test on, with an always-pass compare). Breath of the
  Wild's half-resolution depth downsample is such a draw: without its depth the clouds were drawn
  over the whole frame, so the Shrine of Resurrection showed an outdoor sky over its top half. A
  test-off draw that does not export depth leaves the buffer alone: the linear depth pass samples
  the depth buffer it is bound to, and flattening it hid the scene (and Link) behind the sky
  whenever the camera put geometry in view. More debug aids: `THESEUS_DUMP_DEPTH`, `THESEUS_DUMP_CBUF`, single-channel float targets in dumps, `THESEUS_DUMP_FIRST`; `THESEUS_DUMP_TARGET` also picks which attachments are written.
- `switch1` boots The Legend of Zelda: Breath of the Wild through its opening cutscene (the Shrine
  of Resurrection). A pass that renders a mip chain into the levels of the texture it samples no
  longer reads the level it writes (the bloom and depth-of-field chain turned the frame yellow with
  infinities), and a level narrower than its pitch-rounded target is matched. Added cube array
  textures, texture sample bias, custom border colours, layered colour and depth targets and
  clears, volatile polling loops in lifted code (the lifter hoisted the loads), growable nvdrv maps
  and memory regions, and stubs for the services the game asks for. Debug aids: `THESEUS_DUMP_STATS`,
  `THESEUS_DUMP_TARGET`, `THESEUS_DUMP_LIMIT`, `THESEUS_DUMP_SPIRV`, `THESEUS_LIST_DRAWS`,
  `THESEUS_LIST_TEX`, `THESEUS_LIST_SAMPLERS`, `THESEUS_SKIP_PROG`, `THESEUS_NO_BLEND`.
- `switch1` looks up a known shader program by comparing its code in guest memory instead of rescanning
  it for its end at every draw, and reads its debug environment variables once.
- `switch1` renders Tears of the Kingdom about 30% faster: textures are re-hashed once per guest
  submission (and less often when unchanged) instead of at every host submission, the hash is
  vectorized, the stale-copy bookkeeping no longer scans every texture and upload on each write, a
  draw waits for a compute program only where it reads what the program wrote, and indirect calls
  in lifted code go through a per-thread cache. Lifted code uses hardware FMA, and FRSQRTE is
  tabulated. `THESEUS_TRACE_PERF=1` prints per-second renderer counters.
- `switch1` audren reads a splitter's destination ids at the right offset: voices routed through splitters (most of Tears of the Kingdom's music and effects) were silent. `THESEUS_TRACE_AUDIO=1` prints per-second voice, mix and level statistics.
- `switch1` runs compute dispatches (QMD launch, constant buffers, textures, shared memory,
  barriers) and translates global stores, reductions and atomics in compute shaders; their buffer
  writes reach guest memory when the GPU finishes.
- `switch1` boots The Legend of Zelda: Tears of the Kingdom to its intro logo and loading spinner.
  Added 3D textures (block-linear deswizzle, `TYPE_3D` images), Z32/Z16 depth textures, `LOP3`,
  `TLD4S`, audren splitters, FPCR flush-to-zero, `GetInfo` 20/28, SetMemoryPermission,
  TIPC messages, `time` clock snapshots, and stubs for `ectx:aw`, `prepo:u`, `nfp:user` and
  `hwopus`. `THESEUS_SKIP_BAD_SHADERS=1` continues past untranslatable shader instructions and
  lists them. Also TLD4, TLDS, TMML, FCMP, FLO, POPC, VMNMX, VOTE and conditional branches on the
  condition codes; depth array textures; unmapped guest pages read as zero for the GPU; render
  target write-back through cached readback memory (about 3 times faster); a faster texture hash;
  an audren splitter chain that looped on itself no longer hangs the mixer. Render targets into
  mip levels, cube faces and array layers are copied on the GPU instead of through guest memory,
  and staging buffers and target images are pooled, which removes the multi-second freezes.
  A render target dropped for another over the same memory (Tears of the Kingdom reuses a pool of
  transient targets) is no longer waited for: its pixels are read back asynchronously, and the new
  target starts as a GPU copy of the old one when the shape matches (flush waits drop about 5
  times). A new audren voice no longer starts with its unused wave buffer slots counted as played
  buffers, which made Tears of the Kingdom's voice rings run empty and crash after 1 to 3 minutes.
  `docs/dev/references.md` lists the reference projects read.

- `switch1` runs Doki Doki Literature Club Plus (Unity, IL2CPP) to its title screen. Added
  MapPhysicalMemory/UnmapPhysicalMemory, SetThreadActivity and GetThreadContext3 (threads pause
  at their next svc, which is what the Unity garbage collector needs), offline `nifm`, `bsd` and
  `ssl`, `am` CreateManagedDisplaySeparableLayer, bindless `TEX_b` (handles read from constant
  buffer words, ORed halves included), a SHFL lane in RZ, and quad draws (two triangles per
  quad). Update patches whose AES-CTR-extended table runs past the indirect table now load.
  `THESEUS_TRACE_IPC=1` also prints failing results.

- `switch1` video: the host1x command buffers of `nvhost-nvdec` and `nvhost-vic` run when they are
  submitted. NVDEC decodes VP9 (the frame headers are rebuilt from the picture info and the
  probability tables, libavcodec decodes), VIC converts the decoded frame to the output surface
  (pitch or block linear RGBA). The opening movie plays. `THESEUS_TRACE_VIDEO=1` prints the
  command buffers and frames.

- `switch1` services: `nvdrv` (nvmap; nvhost-ctrl, -ctrl-gpu, -as-gpu with the GPU address space
  and its page table, -gpu channels whose submissions complete at once without running),
  `vi:u`/`vi:s`/`vi:m` with the buffer queue behind a layer (binder parcels, a 60 Hz display
  thread), `hid` (shared memory, one Pro Controller sampled every 4 ms, no input source yet),
  `audren:u` (the update protocol; voices are decoded, resampled, filtered and mixed through
  the mix graph and played through SDL3; effects not applied), `time:u`/`a`/`s` (UTC), `fsp-srv` (the title's RomFS; save data in host folders),
  `acc:u0`, `set`, `pl:u` (shared fonts). Kernel: shared memory, SetMemoryAttribute. `build`
  writes `romfs.bin` (the title's RomFS with the update's BKTR patch applied) and, with
  `--firmware <dir>`, `fonts.bin` (the shared fonts from the console's system archives) to the
  work folder. `THESEUS_TRACE_NV=1` prints every GPU driver ioctl.
- `switch1` library applets: the software keyboard (`am` creates it, takes its config, answers
  with `THESEUS_TEXT` or a default name and runs the title's text check) and `fsp-srv`
  `OpenDataStorageByDataId`; `build` writes the word filter system archive
  (`sysdata-<data id>.bin`) without the firmware. Shader branch tables (BRX) added their
  register to an already aligned target, so every dispatched block was skipped; instanced draws
  were issued with the next draw's state. Menu text now renders in full. Frames are shown with
  vi's buffer transform (the title queues them flipped vertically) and the viewport is no longer
  flipped by WindowOrigin's FlipY, which fixes text and images drawn through offscreen targets.
- `switch1` shaders: R2P, ICMP, IADD3, CSETP, SEL, XMAD, S2R, SHFL, FSWZADD, TXQ, half-float
  instructions, TEX with constant offsets and more translate; a vertex shader's unwritten
  position components default to (0, 0, 0, 1), which the full-screen post-process passes need.
  The reference game now renders its world (the intro room after the name entry) and the
  name entry no longer ends the process.
- `switch1` `hid`: scripted button presses (`THESEUS_INPUT="<seconds>:<button>[+<button>] ..."`),
  vibration devices (info, values, the active device list, mounted), and the style set event is
  signalled for a controller connected before the title asked for it, so titles see player 1.
- `switch1` GPU command processor in Rust (`rt/src/gpu.rs`, replacing `gpu.c`) with the 3D
  engine's macro processor (`gpu/src/mme.rs`): macro uploads and calls run, so the draws NVN
  issues through macros reach the 3D engine's registers. Firmware call 4 completes.
- `switch1` shaders: Maxwell programs translate to SPIR-V (`gpu/src/shader/`): the floating
  point, integer, logic, conversion, predicate, attribute (ALD/AST/IPA), constant buffer (LDC) and
  TEXS instructions, and control flow (BRA, BRX, SSY/SYNC, PBK/BRK, PCNT/CONT, EXIT, KIL) as a
  loop over the program's blocks. Anything else is an error naming the instruction. The 3D engine
  tracks draws (instanced, indexed) and constant buffer uploads; `THESEUS_DUMP_SHADERS=<dir>`
  writes each new program a draw uses, and `cargo run -p theseus-switch1-gpu --example spv --
  <dir> <out>` translates them and runs `spirv-val`. Nothing is drawn yet.
- `switch1` rendering: clears run on the host GPU (`rt/src/render.rs`) into images that stand for
  render targets and depth buffers, made from guest memory on first use; a frame vi shows is
  written back from its image first. `crates/vulkan` opens one Vulkan 1.3 device shared by
  rendering and the window, also without a window; `THESEUS_GPU=<text>` picks a device by name.
- `switch1` draws: pipelines from the 3D state (`rt/src/pipeline.rs`: vertex input, blending,
  depth and stencil, culling, polygon mode, depth bias, viewport and scissor 0; Vulkan 1.3
  dynamic state where it can be), the translated vertex and pixel programs, constant buffers
  bound per stage (0x904 + 8 per stage), vertices and indices copied into stream buffers. Draws
  whose programs sample textures are skipped until textures are bound. Shader vertex and
  instance IDs count from the draw's base (DrawParameters).
- `switch1` textures and more draws: texture and sampler headers bind 2D, array and cube textures
  (the common color formats and BC1-BC7, ASTC LDR decoded on the CPU) from guest memory, or a render target's image when one
  is there; the 2D engine's blits (dynamic resolution, depth copies, the final blit to the
  1920x1080 framebuffer); LDG through storage buffers found in constant buffer 0; viewport
  FlipY; branch targets that land on a scheduling word; vi's crop. The reference game's title
  screen logo and text render. Frames reach the window without a CPU read-back.
  `THESEUS_DUMP_DRAWS=<dir>:<first>-<last>` writes the colour targets after those draws as PNG
  (`THESEUS_DUMP_AREA=<w>x<h>` and `THESEUS_DUMP_PROG=<vertex program offset>` narrow it);
  `THESEUS_TRACE_GPU=1` also prints each draw's viewport, state and textures. Dumped shader
  files carry the program's offset in their names; `cargo run -p theseus-switch1-gpu --example
  dis -- <file>` lists a program's decoded instructions.
- `switch1` display: the frame vi puts on screen is shown in a window (SDL3) through Vulkan,
  deswizzled from block-linear or pitch-linear memory and scaled to fit; the keyboard stands in
  for player 1 (X/Z/S/A for A/B/X/Y, Q/W/1/2 for L/R/ZL/ZR, Return/Backspace for plus/minus,
  IJKL for the d-pad, arrows for the left stick). `THESEUS_HEADLESS=1` opens no window;
  `THESEUS_SCREENSHOT=<dir>` writes a changed frame each second as PNG. switch1 programs link
  `libtheseus_switch1_rt.a` (crates/rt with the pack's Rust runtime: `crates/sdl`,
  `crates/vulkan`) and the system's libSDL3.
- `switch1` kernel: neighbouring memory regions with the same state, attributes and permissions
  merge, so MapMemory accepts a thread stack that spans pieces split off by earlier maps.
- `switch1`: a Break prints the result it carries and the guest's return addresses;
  SetTerminateResult is reported.
- `switch1` GPU command processor (`gpu.c`): a channel submission's GPFIFO entries and command
  lists run at once: subchannel binding, channel semaphores, 3D/compute report semaphores, inline
  uploads and pitch-linear copies; no drawing. `nvhost-nvdec` and `nvhost-vic` channels (not
  run), `audout:u`, `mm:u`. vi: a dequeue blocks until the display releases a buffer, the reply
  always carries its fence. `THESEUS_TRACE_GPU=1`, `THESEUS_TRACE_VI=1`; `kill -USR1` prints each
  guest thread's wait.
- Lifted builds compile in shards: `build` emits the lifted program as 1 module per ~1500
  functions (a function stays in its shard across builds), recompiles only shards whose IR
  changed, in parallel, and links the objects; one large module ran clang out of source
  locations on a full game.
- A memory fault prints the address, the host pc and the guest function being interpreted.
  `disasm --func` decodes from any address, not only found function starts.
- `switch1` kernel: mutex arbitration, condition variables, the address arbiter,
  WaitSynchronization and CancelSynchronization, events, transfer memory, MapMemory and
  UnmapMemory. IPC: HIPC messages with CMIF requests, domains and control requests, handled in
  process by services written in the pack; the service manager and `lm`, `apm`, `appletOE`,
  `aoc:u`, `pctl`. `THESEUS_TRACE_IPC=1` prints every request. The pack runtime is split into
  `horizon.c`, `kernel.c`, `ipc.c`, `sm.c` and one `srv_*.c` per service.

- `switch1` OS layer, first steps on `linux-x64`: Horizon's process start from the NPDM (39-bit
  address space, main thread stack, priority and core, thread local regions), a handle table, and
  the memory and thread SVCs (SetHeapSize, QueryMemory, ExitProcess, CreateThread, StartThread,
  ExitThread, SleepThread, thread priority / core mask / id, GetCurrentProcessorNumber,
  CloseHandle, GetSystemTick, GetInfo, GetProcessId, Break, OutputDebugString). The pack runs the
  title unrelocated: rtld relocates at run time. Runtime ABI 5: `theseus_platform_config` (a blob
  from the source pack) and `rt_image_segment`; `build` writes the guest image it runs to
  `<work>/guest.elf`.
- Returns that do not go back to their call site: GIR `ret` carries its target and calls their
  return address; a callee that returns elsewhere unwinds the host frames to the caller that
  expects that address, or to the outermost loop, which dispatches there. Callers write
  callee-saved registers to the context before calls again (setjmp reads them). Difftest
  `t_unwind`.

- CRC32/CRC32C, AES, SHA-1, SHA-256, PMULL/PMULL2 and PMUL through a new GIR op, `helper`: pure
  functions the runtime computes for the front end (`rt_helper`, `Host::helper`); DC/IC cache
  maintenance decoded as no-ops; difftest `t_crypto`.

- `switch1` source pack loader: NSP, NCA3 decryption, ExeFS, NSO, updates, module layout, dynamic
  relocations and relocated code pointers as discovery roots. `theseus title`; `stats --all` and
  code coverage in `stats`; `--keys` and `--update` for NSPs.

- Roadmap: `switch1` first and `ps4` (jailbroken PS4) added as a Tier 2 target, brought up right
  after `linux-x64`: 0.3.0 `ps4` CPU core, 0.4.0 `switch1` OS layer, 0.5.0 `switch1` graphics, 0.6.0
  `ps4` graphics, 0.7.0 first game; Windows and Android move to 0.8.0, `switch2` and `ps5` to 0.9.0
  and 0.10.0.

- ABI-aware state sync: GIR `SyncPolicy`, AAPCS64 policy from the AArch64 front end (callee-saved
  registers kept across calls, flags dead at calls and returns); `theseus build --full-sync` for
  code that breaks the ABI.

- SIMD and floating point: scalar FP and Advanced SIMD (ARMv8.0, no FP16 arithmetic or crypto)
  in the AArch64 front end, the interpreter and the LLVM back end; GIR F16/F32/F64 and vector types
  with one explicit FP mode; FPCR/FPSR in the context (runtime ABI 4); new difftests `t_float` and
  `t_simd`.

- Atomics: exclusives, load-acquire / store-release, LDAPR and LSE (CAS, CASP, SWP, LDADD..LDUMIN);
  GIR atomic load/store, read-modify-write and compare-and-exchange with memory orders.
- Threads: `rt_thread_spawn` / `rt_thread_exit` in the core runtime; `clone`, `futex`,
  `set_tid_address`, `gettid`, `sched_yield` in the test pack. Runtime ABI 3 (the exclusive monitor
  in the context).
- Difftests: `t_atomic` and `t_thread`, each also built with LSE; test directives
  `difftest-variant` and `difftest-expect-misses`.

- Runtime fallback: code the build did not find is lifted at run time and run in the new GIR
  interpreter (`crates/interp`, `crates/rt`); misses are logged to `<exe>.misses` and fed back
  with `theseus build --roots`. `--interp-only` interprets everything. Runtime ABI 2: the context
  layout moved to `gir::abi`, the builder emits `theseus_miss_log`, `rt_sysread`/`rt_syswrite`
  handle TPIDR, and programs link `libtheseus_rt.a`.
- Difftests run every program lifted, interpreter-only and stripped (misses, then a rebuild from
  the miss log), in parallel; new `t_indirect` test.

- Jump tables: `br` targets resolved by dataflow over the function's code; GIR `switch`
  terminator; difftests build with jump tables (new `t_switch` test).
- Target tiers: linux-x64 and windows-x64 (Tier 1), android-arm64 (Tier 2); macOS, iOS, linux-arm64,
  windows-arm64 and android-x64 community-tested (Tier 3). Reference games per source.
- CI and checks: content guard, `tools/check.sh`, pre-commit hook.
- Project docs: conventions, technical debt list, CONTRIBUTING, AGENTS.md, THIRD_PARTY.md.

## 0.1.0 (2026-12-07): CPU core vertical slice

- GIR: SSA over guest state and memory, type-checked builder, text form.
- AArch64 front end: decoder for the base integer ISA, function discovery, lift to GIR.
- LLVM back end: guest state promoted to SSA, synced at calls, SVCs and exits; function table for
  indirect calls; runtime ABI version 1.
- Runtime: guest image mapped at its own addresses, guest stack, traps with the guest pc, ABI check.
- `theseus` builder: `disasm`, `lift`, `build`, `stats`, `--version`.
- Test source pack `a64-linux-test` and `tools/difftest.py`: 15/15 match qemu-aarch64.
