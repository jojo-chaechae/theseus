# Status

Current version: 0.1.0. Milestones and the v1.0.0 scope: [roadmap.md](roadmap.md).

## Done

- Workspace: GIR, AArch64 front end, LLVM back end, ELF images, the `theseus` builder, C runtime.
- AArch64 base integer ISA: arithmetic and logic (immediate, shifted and extended register), flags
  and conditional compare/select, bitfield and extract, multiply-high and widening multiplies,
  division with Arm semantics, bit and byte reversal, loads and stores (all addressing modes,
  pairs, sign extension), direct, indirect and tail calls, conditional branches, SVC, MRS/MSR of
  NZCV and TPIDR, barriers. Pointer authentication (PAuth): pointers are never signed, so PAC/AUT
  are the identity, and the branch, return and LDRAA/LDRAB forms are plain ones. Memory tagging
  (MTE): no tags are stored, so IRG/ADDG/SUBG/LDG/GMI and the tag stores are modelled without tag
  memory
  ([debt.md](dev/debt.md#cpu-front-end-aarch64)).
- Exclusives (LDXR/STXR and pairs, CLREX) through a per-thread monitor in the context and a
  compare-and-exchange; LDAR/STLR as sequentially consistent accesses, LDAPR as acquire; LSE CAS,
  CASP, SWP and LDADD..LDUMIN with their orderings. GIR has atomic load/store, read-modify-write and
  compare-and-exchange with an explicit memory order; 16-byte compare-and-exchange inline
  (`cmpxchg16b`).
- Threads: the core runtime runs each guest thread on its own host thread with its own context
  (`rt_thread_spawn`, `rt_thread_exit`); the test pack implements `clone` (threads),
  `set_tid_address`, `futex`, `gettid`, `sched_yield`. A cloned thread's first instruction starts
  in the interpreter and is logged like any other miss.
- Scalar floating point and Advanced SIMD (ARMv8.0 without FP16 arithmetic): FP
  arithmetic, fused multiply-add, min/max (FMIN/FMAX and the NM forms with Arm NaN rules), compares
  into NZCV, conditional compare and select, every rounding and conversion form (fixed point,
  binary16), the reciprocal and reciprocal square root estimates (bit-exact) and steps; integer
  vector arithmetic, saturating, halving, rounding, long/wide/narrow, pairwise and across-lanes
  forms, shifts by immediate and register, by-element forms, permutes, TBL/TBX, lane moves,
  immediates, and every SIMD&FP load and store (LD1-LD4/ST1-ST4, lane and replicate forms).
  CRC32/CRC32C, the AES, SHA-1 and SHA-256 instructions and PMULL/PMUL through GIR helper calls the
  runtime computes; DC/IC cache maintenance as no-ops.
  GIR has F16/F32/F64 and vector types (lane-wise casts, FP ops, shuffles, inserts, extracts) with
  one FP mode: round to nearest even, subnormals kept, quiet NaN results with unspecified payload.
  The runtime refuses FPCR writes that would change the rounding mode or enable traps (DN, FZ16 and FZ pass; FZ sets the host's FTZ and DAZ). Runtime
  ABI 4: FPCR, FPSR and the 32 V registers in the context.
- `switch2` loader, started ([packs/source/switch2](../packs/source/switch2/README.md)): NUP containers
  (raw and zstd members, per-file SHA-256, program selection as Eglantine does), NSO with ZBIC
  segments. `theseus title` and `theseus stats` run on four dumps: the modules load, every segment
  hash matches, and discovery reaches 85% to 95% of the executable words. The undecoded words are
  mostly zero words and data reached by traversal, plus the unidentified `6e83xxxx` SIMD words
  ([debt.md](dev/debt.md#cpu-front-end-aarch64)). No OS layer or NVN2 yet.
- `switch1` loader ([packs/source/switch1](../packs/source/switch1/README.md)): NSP, NCA3
  (header and section decryption, key area and common-ticket title keys), ExeFS, NSO (LZ4), an
  update's ExeFS over the base's; modules laid out as Horizon's loader does, dynamic relocations
  applied, relocated code pointers as discovery roots. `theseus title` lists a title's modules and
  build IDs; `stats`, `disasm` and `lift` take an NSP. On a reference game, discovery reaches 84% of
  the executable words, every instruction it reaches decodes (what does not is data after calls
  that never return), and the whole program lifts to LLVM IR in about 30 s.
- `switch1` OS layer (started, `linux-x64` only): the title runs unrelocated from Horizon's process
  start (NPDM address space, main thread stack, priority and core, TLS), rtld relocates it at run
  time; a handle table, memory, threads, synchronization, events and transfer memory; IPC (HIPC
  and CMIF, domains) to services implemented in the pack: `sm:`, `lm`, `apm`, `appletOE`,
  `aoc:u`, `pctl`, `nvdrv`, `vi`, `hid`, `audren:u`, `audout:u`, `mm:u`, `time`, `fsp-srv`,
  `acc:u0`, `set`, `pl:u`.
  The builder extracts the updated RomFS and shared fonts. It checks that base and update inputs
  are distinct and verifies the extracted size before replacing the cached RomFS. Anything
  else is fatal with the SVC's, service's or command's name. GPU command lists run for what the
  CPU reads back (semaphores, reports, inline uploads, linear copies), clears and draws that
  sample textures, 2D blits; video (VP9 movies) is decoded and composed; audio renderer voices are mixed and played (effects not applied). Frames vi puts on screen
  are shown in a window through Vulkan (or written as PNG screenshots), and the keyboard is
  player 1's controller. Lifted, the reference game runs past its startup and shows its title
  screen logo about 85 seconds in (the movie behind it is not decoded, so the backdrop is
  black), without a fatal error for at least two minutes. It sees player 1's controller and
  reacts to scripted presses (`THESEUS_INPUT`) and recorded input (`THESEUS_INPUT_REPLAY`).
- `switch1` vi frame pacing diagnostics: when `pacing.enabled` exists beside the title data, the
  display thread logs one `[vi pacing]` aggregate per 120 display ticks: display tick spacing and
  late/missed deadlines, actual guest `QueueBuffer` intervals (1/2/3+ tick bins with average and
  maximum), queue depth, queue-to-dequeue delay, the guest's
  `nvnWindowGetPresentInterval`/`nvnWindowSetPresentInterval` values (0/1/2/3+ bins and the last
  actual value), and main-thread `WaitForAddress` blocked duration and count (1/2/3+ tick bins
  with average and maximum) plus wakeups within 1/8 tick of a display tick. Timing and results are
  unchanged without the marker ([srv_vi.c](../packs/source/switch1/runtime/srv_vi.c),
  [vi_pacing.c](../packs/source/switch1/runtime/vi_pacing.c)).
- `switch1` intercepts NVN bootstrap and device procedure lookup. A registered host wrapper
  gets the guest registers and the original function. `THESEUS_TRACE_NVN=1` times calls through
  the returned addresses, including unregistered functions.
- `switch1` records NVN device, queue, window and sync lifetimes and builder snapshots.
  Queue operations get serials before calling the driver and are delivered in order after
  return. `THESEUS_NVN_RECORD=1` seals immutable command logs, snapshots state and immediate
  data, retains child logs across handle reuse and flags cursor changes outside wrapped
  calls. It turns off the driver flag that lets inlined title code write packets directly,
  so all three tested titles record without gaps. `THESEUS_TRACE_NVN_OPS=1` reports counts. The guest driver and Maxwell path still
  run all work, including synchronization.
- `switch1` with `THESEUS_NVN_RECORD=1` records memory pools, buffers, textures, samplers,
  views and descriptor slots. The renderer checks the registered slot revision and the
  driver-written descriptor bytes. A new texture registration forces a fresh content check.
- `switch1` graphics (started): Maxwell shader programs translate to SPIR-V
  ([gpu/src/shader](../packs/source/switch1/gpu/src/shader/mod.rs)) and can be extracted and
  translated ahead of time into the platform-neutral SPIR-V store
  ([crates/shaders](../crates/shaders/src/lib.rs)) via `theseus shaders` and `theseus build`
  from `ExeFS` segments and `RomFS` containers (`Yaz0`, `SARC`, external `zstd`, `BNSH`, `BAHS`,
  `GLSLC`), with optional offline `opengnm-psbc` compilation on PS4 builds and configurable miss
  handling (`THESEUS_SHADER_FALLBACK`); the 16 programs the reference
  game's intro draws with all translate and pass `spirv-val`; fragment outputs match each
  render target's numeric format (`vec4`, `uvec4` or `ivec4`, including mixed MRTs). R16_UNORM,
  R16G16_UNORM and R16G16B16A16_UNORM variants retain `vec4` semantics and carry one
  `OpModuleProcessed` location mask for PS4 shader compilation. Default-float SPIR-V hashes and
  AOT output stay unchanged, with typed variants fetched at runtime when missing. Clears and
  draws run on the host GPU (Vulkan 1.3, dynamic rendering) into images that stand for render
  targets and depth buffers; a frame vi shows is first written back from its image if the GPU
  rendered to it.
  Block-linear writebacks fill complete cache lines from pairs of rows when the width in bytes
  is a multiple of 64 and the height is even.
  Draws build pipelines from the 3D state (vertex input, blending, depth and stencil, raster
  state, viewport and scissor 0) with constant buffers copied from guest memory and vertices and
  indices read in place where they can be (VK_EXT_external_memory_host). Constant uploads stop at the last readable word unless indexed dynamically.
  For 16-bit and 32-bit indices the upload computes the vertex range in a single
  fixed-width pass, except when expanding quads. Textures (2D, array, cube, the common color
  formats, BC1-BC7, ASTC LDR decoded on the CPU) are made from guest
  memory or, over a render target, use its image. Ordinary views of unchanged guest textures
  can be reused until the next hash check, an overlapping guest write or GPU writer. A cache indexed
  by texture and sampler indices pairs these views and whole or versioned single-layer target
  views with samplers. Reuse checks both pool entries and the mapping. Replacing a cropped
  copy invalidates its old views. Depth comparisons on R16 and R32F reuse a depth
  copy and its transfer buffer. An address index finds overlapping targets. Target writes,
  texture uploads and layer or mip copies invalidate the cached contents. The renderer reuses completed target images and transfer buffers,
  evicting the oldest returns first. Batches of 300 draws share a fence
  so the GPU can start work while later draws still use the same buffers. Stream allocations
  borrow the device. Stream uploads check 64 KiB page write stamps. A bitmap tracks pages
  with pending target and compute writes to avoid scanning unrelated writes.
  GPU address translation checks the last mapping before searching the table.
  Uploads within one live normal region use the guest memory map. Other ranges still use
  host page checks to account for pages retained by the GPU.
  Renderer maps hash pipeline keys, addresses and headers with multiplication and rotation.
  Draws in a pass reuse the bound pipeline and unchanged dynamic state.
  The renderer rebuilds vertex and pipeline state in reusable arrays.
  `THESEUS_TRACE_PERF` reports mean presentation intervals and draw recording time per frame.
  Each slot reuses its descriptor sets. A Vulkan update template per shader selects the
  bindings to rewrite from fixed-size arrays. Global memory reads (LDG) go through storage
  buffers; the 2D engine's blits run on the GPU. The reference game's title logo and its text
  render, as do the file select and difficulty screens, and the name entry (a software keyboard
  applet that answers at once); frames are shown with the buffer transform the title queues
  (flip vertically). Its compute dispatches are missing.
- Game packs, format v0 ([gamepack.rs](../crates/cli/src/gamepack.rs)): `packs/game/<name>/game.pack`
  names the title, the builds it supports by module build ID, native entry hooks
  (`<module>+<offset>` to a C function in the pack's `src/`) and settings
  (`THESEUS_SET_<NAME>`, `th_game_setting`). A title with a pack builds only from a listed build.
  The first, for the reference game, gives it a dynamic frame rate (the host display's refresh
  rate when it keeps up, game time scaled by measured frame time; about 36-40 fps where it held
  30).
- Function discovery: entry, symbols, call targets to a fixed point; branches to other function
  starts are tail calls, fall-through into another function is a tail call.
- Jump tables: a forward dataflow over each function's discovered code evaluates `br` targets for
  every index under the compare-and-branch bound, reading the tables from the image; the lifted
  `br` becomes a GIR `switch` over the found blocks that falls back to `rt_lookup`.
- Runtime fallback: `rt_lookup` misses go to `rt_interp_enter` (`crates/rt`), which lifts the
  code at that address with the same front end at run time, caches the GIR and runs it in the GIR
  interpreter (`crates/interp`); calls and tail calls move freely between lifted and interpreted
  code. Each miss is appended to `<exe>.misses`, which `theseus build --roots` takes as extra
  discovery roots. `--interp-only` builds a program that interprets everything.
- Code generation: guest registers and flags in allocas promoted to SSA by LLVM, synced with the
  context at entry, calls, SVCs and exits; guest address = host address; a sorted function table
  for indirect calls behind a per-thread direct-mapped cache (`rt_lookup`) whose index folds higher
  address bits. Calls and returns follow the source ABI's sync policy (AAPCS64:
  callee-saved registers kept in SSA across calls, flags dead at calls and returns), which makes
  the lifted test programs 10-30% smaller; `--full-sync` turns it off. A return records its target
  in the context's `pc`; a call that comes back anywhere else leaves its function untouched, up to
  the caller expecting that address or the outermost loop, which dispatches there (hand-made return
  addresses, longjmp).
- Runtime: maps the original image's segments at their own addresses, guest stack, traps with the
  guest pc.
- Source pack `a64-linux-test` and `tools/difftest.py`: 11 test programs (2 of them also built with
  LSE, armv8.1-a) x 5 optimization levels x 3 build modes (lifted with no misses allowed; interpreter
  only; symbols stripped, then rebuilt from the miss log with no misses left), 195/195 matching
  qemu-aarch64 (stdout and exit code). Jump tables and SIMD enabled (`t_float`, `t_simd`, `t_crypto`).
- `android-arm64` and `android-x64` targets (`theseus build --target android-arm64`, `tools/difftest.py
  --target android-arm64`): static bionic executables at API 30, built with the NDK in
  `ANDROID_NDK_HOME`. `android-arm64` runs under qemu-aarch64 user mode: all 210 difftest runs match
  the qemu-aarch64 reference (stdout and exit code).
- `android-arm64-apk` and `android-x64-apk` targets: the program as a debug-signed APK whose
  NativeActivity loads the program's shared library (no Java, no Gradle). `tools/difftest.py --target
  android-x64-apk` runs the test programs on an x86-64 emulator (`tools/android-emulator.sh start`):
  210/210 difftest runs match the qemu-aarch64 reference (stdout and exit code). Not run on an arm64
  device or a 16 KiB-page kernel; no Vulkan renderer, input or audio for Android yet
  ([dev/debt.md](dev/debt.md#tests-and-ci)).

## Next: 0.2.0 (AArch64 front end complete for user code)

1. ~~Jump tables~~ (done).
2. ~~Runtime fallback for code discovery missed~~ (done).
3. ~~Exclusives, acquire/release, LSE atomics; threads in the test pack~~ (done).
4. ~~SIMD and floating point (GIR vector and FP types with explicit FP mode)~~ (done).
5. ~~ABI-aware state sync: flags dead at calls and returns, AAPCS64 callee-saved registers trusted~~
   (done).

## Toward a Switch game as a PS4 fpkg

The order to the 0.7.0 goal. The loader above is the first piece of 0.4.0, done early to measure
the front end on real code.

1. ~~Front end gaps the reference game uses: CRC32/CRC32C, AES/SHA/PMULL, DC/IC~~ (done).
2. ~~0.3.0: the `ps4` target for the CPU core~~ (done: platform layer with POSIX and Orbis
   implementations, `--target ps4` in the builder, all 195 test programs passing on the console
   through `tools/difftest.py --target ps4`, CI building them; [dev/ps4.md](dev/ps4.md)).
3. 0.4.0: the rest of the `switch1` OS layer (in progress on `linux-x64`: process start, memory and
   threads, synchronization, IPC and the startup services done; services one by one as the
   reference game asks, next whatever it asks after loading).

## Then

0.4.0, the `switch1` OS layer on `linux-x64` and `ps4` ([roadmap.md](roadmap.md#milestones)). On
`ps4` the `switch1` runtime builds and the reference game reaches its first frame headless in an
ELF-loader payload, where it runs out of memory; it needs an installed application's budget
(4.4 GiB of direct memory, measured). `--target ps4-pkg` builds one and `tools/ps4-pkg.py`
installs it with the runtime data; `--first-install` installs a title that is not installed yet
without ending or uninstalling anything first, and `--no-kill` omits the kill command while
replacing or relaunching a title. Installed Switch builds place guest code at 1 GiB to
leave room for the executable and accept discovery roots from both layouts.
The installed reference game reached frame 5,400 in a
100-second headless run on the console. The counter tracks guest submissions.
Installed apps now present frames through VideoOut with CPU color clears and 2D blits.
The initial user's pad supplies player one. The default CPU renderer still presents
uniform frames in the reference game because it skips shader draws. Shaders are compiled on the PC for the console's
GPU and looked up there by hash ([dev/ps4.md](dev/ps4.md#shaders)). A standalone
vulkan-ps4 test draws a textured triangle and clears a rectangle through dynamic rendering
on hardware. An experimental [linked renderer](dev/ps4.md#linked-renderer) uses the same
Vulkan draw code as the desktop build and loads precompiled modules from the cache.
Its headless Vulkan device requests Vulkan 1.1 and enables `VK_EXT_custom_border_color` only when
the extension, feature-query entrypoint and both custom-border feature bits are available.
On the console it initialized GNM, ran all cached shaders without GPU faults, and
rendered full-screen, full-color intro movie frames and the 3D title screen of the
reference game through VideoOut at 28–50 FPS (about 50 FPS before video playback and
29–33 FPS during the intro movie and title screen, with zero audio underruns, GPU blits,
and parallelized `vic` scaling). With `VGT_INSTANCE_STEP_RATE`, `1D_THIN` `BC1`–`BC7` textures,
`2_10_10_10` / scaled vertex formats, multi-mip array/cube `2D` default views, and unaligned
vertex attribute base addresses in `vulkan-ps4`, the reference game now passes save creation,
persists save files, and runs into indoor and outdoor 3D gameplay on the PS4 at ~22–32 FPS
without GPU faults, matching desktop Vulkan lighting, cast shadows, colors, and tilt-shift
post-processing (HDR/tonemap mean RGB within ~1% of desktop). With the CPU renderer the game's audio plays without underruns once its interpreted code is lifted
([dev/ps4.md](dev/ps4.md#audio)). It runs at 25 frames per second, limited by CPU work on the
render path ([dev/ps4.md](dev/ps4.md#frame-rate)). Its VP9 movies are decoded with FFmpeg linked
into the build ([dev/ps4.md](dev/ps4.md#movies)) but are not seen until draws are.
Link's Awakening (THES48962, no game pack) also runs on the GNM backend with
`THESEUS_PS4_FFMPEG` linked: its VP9 intro film and beach opening, the title screen
(L+R), file and difficulty select and name entry, save creation and loading, and
Marin's hut gameplay (dialogue, a controllable Link) render and play on the console
at ~40–56 presents/s through direct GPU present; audio is clean after a startup
burst of underruns ([dev/debt.md](dev/debt.md)).
