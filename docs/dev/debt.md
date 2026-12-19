# Technical debt

Every known limitation, shortcut, silent stub and test gap, in one place. The idea is borrowed from
AnyPS5's `TechnicalDebt.md`.

## Rules

- A change that adds a limitation, a shortcut, a stub or an untested path adds an entry here in the
  same commit. A change that removes one deletes its entry in the same commit.
- One entry per item, at most 600 characters: what is missing or wrong, where (a link to the
  file), and what it breaks. Labels at the end in brackets: `[correctness]`, `[perf]`, `[test-gap]`,
  `[portability]`, `[silent-stub]`, `[builder]`, `[docs]`.
- The project rule is that every function either does exactly what it is supposed to or fails
  loudly (a trap or a fatal error naming the cause). Anything that does neither is a **silent stub**
  and is listed under its section with the `[silent-stub]` label.
- Entries are facts about the code, not plans. Plans go in [../roadmap.md](../roadmap.md) and
  [../status.md](../status.md).

## CPU front end (AArch64)

- DC ZVA (DCZID_EL0 reports it prohibited), SYS instructions other than DC/IC cache maintenance,
  and the RCpc unscaled forms (LDAPUR, STLUR) decode as unknown and trap when reached
  ([decode.rs](../../crates/a64/src/decode.rs)). [correctness]
- Not decoded (trap when reached): FP16 arithmetic, SHA-512, SHA-3, SM3/SM4, FRECPX, FCVTXN,
  URECPE/URSQRTE, SUQADD/USQADD, SQRDMLAH/SQRDMLSH in the three-same forms (the by-element forms
  decode), scalar SQDMLAL/SQDMLSL/SQDMULL in the three-different form, and the ARMv8.1+ SIMD
  extensions (dot product, complex, BF16, FRINT32/64, FJCVTZS)
  ([simd.rs](../../crates/a64/src/simd.rs)). [correctness]
- CRC32, AES, SHA-1/SHA-256 and polynomial multiplies are runtime calls (`rt_helper`) computed in
  portable Rust, an instruction at a time; x86 hosts could use SSE4.2 `crc32`, AES-NI and
  PCLMULQDQ inline ([helpers.rs](../../crates/a64/src/helpers.rs)). [perf]
- `6ef8fxxx` is FMINP (2D) and decodes. `6e83xxxx` (Q=1, U=1, size 10, Rm=v3, bit 21 clear) is
  not identified: UDOT, FCMLA and FCADD all fit that prefix, and none is decoded. These trap when
  reached.
  Zero words and `00008002` are data reached by discovery, not instructions. [correctness]
- IC IVAU does not invalidate lifted code (see the runtime's code-at-run-time entry). [correctness]
- FPSR is stored and read back, but no instruction sets its exception flags or QC: saturation and
  FP exceptions are never recorded ([lift_simd.rs](../../crates/a64/src/lift_simd.rs)). [silent-stub]
- NaN payloads are unspecified in GIR (results are some quiet NaN); guest code that inspects the
  payload of a propagated NaN may see different bits than on Arm. [correctness]
- TBL/TBX are lowered as a compare and select per table byte, not a host shuffle. [perf]
- Store-exclusive is a compare-and-exchange against the value the load-exclusive saw (as in QEMU):
  a store of the same value by another thread in between goes unnoticed, and the monitor is not
  cleared by SVCs ([lift.rs](../../crates/a64/src/lift.rs) `store_exclusive`). [correctness]
- Plain guest loads and stores are non-atomic LLVM accesses. Racy guest code that relies on plain
  LDR/STR (C relaxed atomics, volatile flags) may be miscompiled, e.g. a load hoisted out of a spin
  loop ([llvm/lib.rs](../../crates/llvm/src/lib.rs)). [correctness]
- Misaligned atomic accesses fault on Arm and are fatal in the interpreter, but lifted code
  performs them (as split locked accesses on x86-64). [correctness]
- Every barrier (DMB, DSB, ISB) is a sequentially consistent fence, whatever its domain and type.
  [perf]
- Jump tables are resolved only when the `br` target is computable from the function's own code
  with a constant compare-and-branch bound on the index (`b.hi`/`b.ls`/`b.hs`/`b.lo`). Other
  computed branches (bounds from `and` masks, tables built at run time, `br` through a register
  loaded from memory the function did not compute) stay unresolved and fail in `rt_lookup` unless
  they target a function start ([jumptab.rs](../../crates/a64/src/jumptab.rs)). [correctness]
- Jump table tests come from clang only; GCC's table shapes (`ldrb` + `adr` + `add .., sxtb #2`)
  are handled by the same evaluator but untested. [test-gap]
- `RET` returns through the host's return, assuming the guest returns to its caller. Code that
  changes LR to return elsewhere (longjmp-style unwinding, coroutines, hand-written trampolines)
  is not supported ([llvm/lib.rs](../../crates/llvm/src/lib.rs)). [correctness]
- Memory tags are never set. IRG returns its source address, ADDG and SUBG move the address and keep
  the source tag (their uimm4 tag offset is not applied), LDG clears the tag bits of Xt, and STG and
  ST2G change no tag, so GMI of an untagged pointer is `Xm | 1`. The zeroing stores (STZG, STZ2G)
  clear their granules as Arm does. A program that reads a tag, or that uses a tagged pointer
  from IRG, sees the reference's random or stored tags differ
  ([lift.rs](../../crates/a64/src/lift.rs) `TAG_MASK`). [correctness]
- Pointers are never signed. PAC and AUT leave the register unchanged and XPAC clears nothing, so a
  signed value equals the pointer and authentication never fails. Branch and return forms
  (`BRAA`, `RETAA`, ...) are plain `BR`/`RET`, and `LDRAA`/`LDRAB` are plain loads from the
  authenticated base. A program that tests for a corrupt pointer, or that compares signed values
  with the reference, sees a difference ([decode.rs](../../crates/a64/src/decode.rs)). [correctness]
- `PACGA` returns a fixed deterministic mix of its two operands with the low 32 bits zero; it is not
  the keyed hash, so a value of `PACGA` that a program stores differs from the hardware
  ([helpers.rs](../../crates/a64/src/helpers.rs)). [correctness]
- The decoder is hand-written and checked only by a few unit tests and the difftests; it is not
  cross-checked against an instruction specification or llvm-mc over the encoding space. [test-gap]

## GIR and code generation

- Calls trust AAPCS64 ([a64/lib.rs](../../crates/a64/src/lib.rs) `aapcs64_sync`): NZCV is not
  written to the context before a BL/BLR, X19-X29, SP, V8-V15 and NZCV are not reloaded after it,
  and NZCV is not written back at a return. Code that breaks the ABI (flags passed into or out of
  a call, a callee that changes its caller's callee-saved registers and returns normally) needs
  `theseus build --full-sync`. [correctness]
- Every call loads and compares the context's `pc` after the callee returns, and every return
  stores it ([llvm/lib.rs](../../crates/llvm/src/lib.rs) `check_return`). [perf]
- After a longjmp, or any return no host frame expects, the code the guest lands in runs from the
  outermost loop: it was not discovered as a function start, so it is interpreted, and the host
  frames it skipped are gone (the guest's own stack is intact). [perf]
- Within the ABI, every location a function uses is still synced at SVCs, tail calls, traps and
  returns, and caller-saved registers around calls even when dead
  ([llvm/lib.rs](../../crates/llvm/src/lib.rs)). [perf]
- `--full-sync` is covered by a unit test only; the difftests build with the AAPCS64 policy.
  [test-gap]
- Flags come from AddWithCarry in 128-bit (64-bit ops) arithmetic, left to LLVM to simplify; the
  flags are still written to the context (so computed) before every SVC and tail call, read or not.
  [perf]
- Guest calls are host calls: guest recursion depth is bounded by the host stack (8 MiB main thread
  default), not the guest stack. [correctness]

## Runtime

- Platform layers for Linux, Android (bionic, static executables) and the PS4 only
  ([runtime/pal](../../runtime/pal)): no Windows or macOS yet. On Android the static libc has no
  `dlopen`, so a program that loads a shared library gets a load error
  ([posix.c](../../runtime/pal/posix.c)). [portability]
- On the PS4 the Orbis PAL's `dl_iterate_phdr` lists no objects, so a Rust panic's backtrace has
  no symbols ([orbis.c](../../runtime/pal/orbis.c)). [silent-stub]
- On the PS4 the exit code reaches the sender only as a last stderr line from the PAL, and stdout
  and stderr arrive merged: a program whose own stderr output matters cannot be told apart
  ([orbis.c](../../runtime/pal/orbis.c)). [correctness]
- On the PS4 the runtime's allocator ([orbis.c](../../runtime/pal/orbis.c)) never returns small
  blocks' memory to the system, rounds them up to a power of two, and takes one lock for every
  thread. [perf]
- On the PS4 the guest image is embedded in the payload: the runtime cannot load another image,
  and every image change means a new build. [builder]
- Guest thread exit longjmps to the thread's start, skipping the lifted and interpreted frames:
  the interpreter's per-call allocations on that stack leak, and skipping Rust frames is formally
  undefined behaviour ([rt.c](../../runtime/rt.c) `rt_thread_exit`). [correctness]
- Spawned guest threads get a fixed 64 MiB host stack, which bounds guest recursion depth. [correctness]
- The interpreter performs every atomic access as sequentially consistent
  ([rt/lib.rs](../../crates/rt/src/lib.rs)). [perf]
- The interpreter fallback lifts from the image file, not from guest memory: code written or
  patched at run time is not seen ([rt/lib.rs](../../crates/rt/src/lib.rs)). [correctness]
- The interpreter fallback always uses the AArch64 front end; the runtime has no notion of the
  source ISA yet ([rt/lib.rs](../../crates/rt/src/lib.rs)). [portability]
- The GIR interpreter walks the IR directly and allocates the value array per call; nothing is
  compiled or JIT-ed at run time, so heavily missed code runs slowly
  ([interp/lib.rs](../../crates/interp/src/lib.rs)). [perf]
- Guest segments are mapped read-write regardless of their ELF flags; guest code is never
  executed, but guest writes to read-only data are not caught ([rt.c](../../runtime/rt.c)). [correctness]
- FPCR writes that set anything but DN, FZ and FZ16 are fatal: guest code that changes the
  rounding mode or enables traps is refused, not emulated; DN and FZ16 are stored but have no
  effect, and FZ is the host's FTZ and DAZ (also applied to the runtime's own code on that thread;
  [rt.c](../../runtime/rt.c) `rt_syswrite`). [correctness]
- LLVM optimizes FP code assuming the default floating-point environment (the GIR FP mode), so
  host FP state changed by foreign code would not be honored. [correctness]
- `CTR_EL0` and `DCZID_EL0` return fixed values ([rt.c](../../runtime/rt.c) `rt_sysread`).
  [silent-stub]
- The guest stack is a fixed 8 MiB mapping. [correctness]

## Source pack: switch1

- NVN wrappers see calls through addresses handed out by the loader. Direct lifted calls inside
  the driver bypass them. Different adapters at one address cannot be distinguished. [correctness]

- [NVN resource recording](../../packs/source/switch1/runtime/nvn_resources.c) uses the tested
  builder layouts. Copied objects can lack an initialization record. Only CPU-backed descriptor
  pools resolve by address. Virtual mappings, storage writes and pending descriptor versions
  are not tracked. The renderer still reads descriptors and hashes texels because registration
  does not imply immutable contents. Two extra locked lookups per sample in recording mode.
  [correctness] [perf]
- [NVN recording](../../packs/source/switch1/runtime/nvn_commands.c) clears the driver's
  `nvnPrivate0` so inlined command helpers call the procedures, which removed every observed
  gap. Cursor changes between wrapped commands are still only flagged. Refills reset the
  observations and edits that leave cursors unchanged are invisible. Writes to the flag from
  outside a recording are only undone at the next recording start. The logs cannot yet replace
  Maxwell. [correctness]
- One recording-mode run of a tested title out of five faulted at guest address 0x10 while
  clearing a null event in a video decoder teardown outside NVN. Not reproduced since. Cause
  unknown. [correctness]
- Command logs own immediate data and nested recordings, but only shader descriptor arrays,
  raw addresses for deferred bindings, events and pools, and possibly incomplete image
  descriptions for copied objects. Handle entries live until finalization or reuse. Nesting
  beyond 128 is fatal. The queue consumer borrows logs synchronously. Replay, host completion
  tracking for these resources, and cross-queue and surface dependencies are missing.
  [correctness] [perf]
- `nvnSyncWait` in replace mode still ignores its timeout and answers `ALREADY_SIGNALED`
  after waiting; a guest polling with a zero timeout blocks until the fenced GPU serial
  passes (3 s is fatal) instead of seeing not-signaled ([nvn_ops.c](../../packs/source/switch1/runtime/nvn_ops.c)
  `sync_wait`, [nvn_gnm.c](../../packs/source/switch1/runtime/nvn_gnm.c) `nvn_gnm_fence_wait`). In-command-buffer
  `FenceSync`/`WaitSync` are not tracked (only `QueueFenceSync` records a serial), so a sync
  fenced only there answers at once. [correctness]
- Only NSP with NCA3 and common tickets: XCI, NSZ/NCZ, NCA0/NCA2 and personalized tickets are
  refused; only CTR, AES-CTR-extended (update patches) and unencrypted sections
  ([nca.rs](../../packs/source/switch1/src/nca.rs), [romfs.rs](../../packs/source/switch1/src/romfs.rs)).
  [correctness]
- Modules are always placed at `CODE_BASE`, and the alias, heap, stack and TLS regions at fixed
  addresses (no ASLR); only 64-bit titles with a 39-bit address space are accepted
  ([title.rs](../../packs/source/switch1/src/title.rs),
  [horizon.c](../../packs/source/switch1/runtime/horizon.c)). [correctness]
- Thread priorities and core masks are stored and reported but not honored: the host schedules
  every guest thread. GetCurrentProcessorNumber returns the thread's ideal core. [correctness]
- GetInfo answers are approximations: total and used memory, the core and priority masks, the
  entropy values (from the tick, not random) ([horizon.c](../../packs/source/switch1/runtime/horizon.c)
  `svc_get_info`). [correctness]
- ExitThread on the main thread ends the process; a closed thread handle whose thread is still
  running stays allocated until the process ends. [correctness]
- One kernel lock serializes every SVC that touches kernel objects, and waits scan every thread
  ([kernel.c](../../packs/source/switch1/runtime/kernel.c)). [perf]
- WaitSynchronization restarts its timeout after each wake-up that finds nothing signaled, so a
  timed wait can last longer than asked. [correctness]
- Thread objects and service objects are never freed; closing a session or a domain object
  drops the reference only. [correctness]
- Transfer memory does not restrict the owner's access while lent out; MapMemory only maps into
  the stack region (not the alias region), and copies the source's contents there and back, so
  the source stays accessible while it is locked. [correctness]
- Shared memory mapped where its pages cannot be shared (host pages over 4 KiB, a guest address
  or size not a multiple of them, as with the time service's 4 KiB object) is a copy the services'
  stores keep current; the title's writes to it do not reach the services
  ([horizon.c](../../packs/source/switch1/runtime/horizon.c)). [portability]
- IPC: no exchange (W) buffers, no TIPC, no SendAsyncRequestWithUserBuffer; replies carry no
  static descriptors for what they wrote to C buffers; the pointer buffer size is a fixed 0x8000
  ([ipc.c](../../packs/source/switch1/runtime/ipc.c)). [correctness]
- `appletOE`: always one application, in focus, in handheld mode at 1280x720 (docked at 1920x1080 with `THESEUS_DOCKED=1`, fixed for the run); the only message
  is the first FocusStateChanged; settings for screenshots, sleep, recording and focus handling
  are accepted and dropped; the only launch parameter is the preselected user, a fixed user ID
  shared with the account service; the language is en-US; the pseudo device ID is fixed
  ([srv_am.c](../../packs/source/switch1/runtime/srv_am.c)). [correctness]
- Library applets: only the software keyboard (0x11), in the foreground. It never shows a
  keyboard: it answers at once with the text the title started with, else `THESEUS_TEXT`, else a
  fixed default; no other applet can be created. The word filter archive (0x0100000000000823)
  is made by the builder with a list holding no words, so no name is ever rejected
  ([srv_am.c](../../packs/source/switch1/runtime/srv_am.c),
  [sysdata.rs](../../packs/source/switch1/src/sysdata.rs)). [correctness]
- `apm` reports handheld mode (docked with `THESEUS_DOCKED=1`) and stores configurations without effect; `aoc:u` reports no
  add-on content; `pctl` reports no restrictions; `lm` prints only the text of log packets.
  [correctness]
- The core runtime allocates an 8 MiB main stack this pack does not use (the title's stack comes
  from the NPDM). [perf]
- `build` writes the decrypted, unrelocated game code to `<exe>.work/guest.elf`, the title's
  decrypted RomFS to `romfs.bin` (as large as the game) and the console's shared fonts to
  `fonts.bin`, and the executable reads them at run time: local build artifacts that must never
  be shared or committed. Replacing a cached RomFS needs room for the old and new images
  at once. An interrupted build can leave a temporary file in the work directory. [builder]
- `nvdrv`: a submission's command lists are run by the GPU and render threads after the ioctl returns; its
  fence is reached once they have run, or once the host GPU finishes the work while compute
  results are on their way to guest memory. The synchronous syncpoint wait ignores its timeout;
  an asynchronous one that times out arms one of the first 16 registered event slots (fatal if
  none is free); a wait or submission on a fence no submission hands out is fatal; error notifier events never fire; the ZBC table
  is kept but unused; the GPU is always a GM20B
  ([srv_nvdrv.c](../../packs/source/switch1/runtime/srv_nvdrv.c)). [silent-stub]
- GPU: only what the CPU reads back runs: channel semaphores, 3D/compute report semaphores
  (counters report 0), inline-to-memory uploads to pitch-linear memory, pitch-linear copies and
  3D macros, clears of whole color targets (a clear of some channels or of a layer is fatal) and
  draws (below) and compute dispatches (a launch runs the QMD's program); every
  other engine method only sets registers (2D blits run, below); firmware call 4 only sets scratch register 0; copies with a block-linear side are
  dropped; syncpoint methods in command lists are ignored (the submission's fence flags count);
  semaphore releases and reports are written at once or, while compute results are on their
  way to guest memory, by the completion thread once the host GPU is done (the timestamp is taken
  then); an acquire that memory does not satisfy after waiting for all GPU work is fatal
  ([gpu.rs](../../packs/source/switch1/rt/src/gpu.rs)). [silent-stub]
- Shader translation: every float operation rounds to nearest whatever mode the instruction asks
  for (RZ, RM, RP), FTZ flags are ignored (denormals are what the host GPU does), MUFU results
  have the host's precision, and the SSY/PBK/PCNT stacks hold 16 entries each and wrap
  ([translate.rs](../../packs/source/switch1/gpu/src/shader/translate.rs)). [correctness]
- Shader translation: programs become a loop over a switch on the next block's address instead of
  structured control flow; host compilers may not optimize them well
  ([translate.rs](../../packs/source/switch1/gpu/src/shader/translate.rs)). [perf]
- Shader translation is tested on hand-made programs and by `spirv-val` on dumped ones; no
  test runs a translated program against the hardware's results
  ([translate.rs](../../packs/source/switch1/gpu/src/shader/translate.rs)). [test-gap]
- Build-time shader extraction covers `BNSH`, `BAHS` and `GLSLC` in `ExeFS` segments and `RomFS`
  (`Yaz0`, `SARC`, external `zstd`; no other archives), emits both depth variants for vertex
  shaders and default float types for vertex attributes and fragment outputs (typed fragment
  variants, including the `Unorm16` PS4 compilation variant, use runtime fallback), and skips
  unsupported shaders
  ([extract.rs](../../packs/source/switch1/gpu/src/extract.rs),
  [shader_cache.rs](../../packs/source/switch1/rt/src/shader_cache.rs)). [correctness] [builder]
- Render targets: a target's host image starts from guest memory and is not told of writes to that
  memory afterwards (CPU, inline uploads, copies); guest memory gets the image back only when vi
  shows it, and depth buffers never; a target overlapping another of a different size or format
  replaces it. Layered and multisampled targets are fatal
  ([render.rs](../../packs/source/switch1/rt/src/render.rs)). [correctness]
- Draws: only viewport and scissor 0 are used;
  vertex attributes of a disabled stream read zeros; vertex and instance IDs count from the
  draw's base; a restart index other than all ones is rewritten, so an index of all ones that is
  not the restart index restarts too. Tessellation, geometry and VertexA programs, the alpha test,
  logic operations, depth bounds, instance divisors other than 1, a non-identity render target
  map or viewport swizzle, quads and line loops are fatal
  ([render.rs](../../packs/source/switch1/rt/src/render.rs)). [silent-stub]
- Textures: a texture is read from guest memory and compared (hash) once per guest submission,
  and after it has been unchanged for a while only every few (up to 24) submissions, so a CPU
  write to it shows up that much late. A check hashes only when a write watch
  ([write_watch.c](../../packs/source/switch1/runtime/write_watch.c), Linux 6.7 or later)
  saw a write to one of the texture's 64 KiB blocks, or when its memory is not watched (only
  heap and physical memory are). GPU writes into imported guest memory would go unseen, but
  none are made today. Textures are never evicted, and one written by the CPU
  only between submissions is noticed; formats, kinds (1D, 3D,
  buffer), base layers and depth comparison against a texture no target holds that the host
  cannot sample as the guest says are fatal; a texture over part of a depth buffer is fatal
  ([render.rs](../../packs/source/switch1/rt/src/render.rs),
  [textures.rs](../../packs/source/switch1/rt/src/textures.rs)). [correctness]
- 2D blits (Fermi, class 0x902d) run as `vkCmdBlitImage` between render targets (or between a
  target and guest memory the CPU wrote) with the engine's filter; rotations, color keys, patterns
  and chroma formats are fatal ([gpu.rs](../../packs/source/switch1/rt/src/gpu.rs)). [correctness]
- Shader global memory: LDG finds its storage buffers only from descriptors in constant buffer 0
  at 0x100-0x700 (NVN's layout); reads past the end of a buffer return 0. Compute shaders
  translate STG, RED, ATOM, LDS/STS, BAR and SHFL; a writing shader's buffers are copied, and
  changed words are written back to guest memory when the GPU finishes. A launch or draw in the
  same submission reads them from the GPU copy; a read after the submission ends waits for it
  (`Renderer::sync`). A storage buffer slot that is not 4-byte
  aligned is treated as unbound. [correctness]
- The Maxwell renderer logs and skips compute programs that fail translation, including
  HSETP2_reg and multisampled TLDS in the comparison runs. `THESEUS_SKIP_BAD_SHADERS` extends
  this to graphics. This conflicts with the first-use policy in architecture section 4.6
  ([render.rs](../../packs/source/switch1/rt/src/render.rs)). [correctness]
- Shader translation: IADD.CC with .X, SHR.X, ISET.X, I2F and F2I other than 32-bit float
  operands are errors naming the instruction
  ([translate.rs](../../packs/source/switch1/gpu/src/shader/translate.rs)). [correctness]
- Draws still copy reachable constant buffer prefixes (whole bindings for indirect loads) from
  guest memory into a stream buffer, and vertices and indices too where a GPU write is on its way
  to them, the device cannot import host memory, or indices are 8-bit, quads or use a restart
  index other than all ones. A copy is reused within a submission
  until a write to the same 64 KiB page or one aliased 4 GiB away. A constant, inline or copy
  write the GPU makes over memory queued work reads in place waits for that work (whole
  renderer finish); semaphore and report writes do not check. Draws also re-read and compare each program's code to find its translation
  ([render.rs](../../packs/source/switch1/rt/src/render.rs)). [perf]
- Rendering: targets stay in the GENERAL layout and every operation waits for all before it with
  a full memory barrier; read-backs stall until the GPU is idle and swizzle on the CPU
  ([render.rs](../../packs/source/switch1/rt/src/render.rs)). [perf]
- `nvhost-nvdec` and `nvhost-vic`: command buffers run when submitted, on the submitting thread
  ([video.c](../../packs/source/switch1/runtime/video.c)): only VP9 (NVDEC, through libavcodec
  loaded at run time; without it the movies stay blank), only progressive 4:2:0 frames, VIC with
  the slot's colour matrix, no alpha blending, no scaling, outputs A8B8G8R8, A8R8G8B8 and
  X8B8G8R8 (pitch or block linear). Decoded frames are taken in order, whatever surface the VIC
  names. The syncpoints move at once; buffer pinning hands out 32-bit addresses that are never
  reused ([srv_nvdrv.c](../../packs/source/switch1/runtime/srv_nvdrv.c)). [partial]
- The GNM backend ([nvn_gnm.c](../../packs/source/switch1/runtime/nvn_gnm.c)) on a second
  title (no game pack): the VP9 intro film, beach opening, title/file/difficulty/name-entry
  menus, save creation and loading, and hut gameplay play at ~40–56 presents/s. Region and
  format-converting `CopyTextureToTexture` copies still run texel by texel on the CPU through
  a malloc staging buffer (bulk WC read plus convert, ~150 ms at 1024x576 when hit); a GPU
  blit would remove them. [correctness] [perf]
- The GNM backend samples only the first mip level of a detiled texture, ignores polygon
  offset and stencil state, skips region/layer copies and texels over 8 bytes and draws whose
  program has a non-vertex/fragment stage (each logged once), and still carries
  `THESEUS_NVN_GNM_*` debug env switches (e.g. forcing blend/depth/cull off) from the
  black-frame hunt ([nvn_gnm.c](../../packs/source/switch1/runtime/nvn_gnm.c)). [correctness]
- `vi`: queued buffers are taken in order at 60 Hz (the host refresh rate when a game pack asks)
  without waiting on their fences; the swap interval a title queues with is ignored; only one
  layer's frames are shown (a second is fatal) and only A8B8G8R8 surfaces; one display at
  1280x720; no producer listeners; closing a layer leaves it allocated
  ([srv_vi.c](../../packs/source/switch1/runtime/srv_vi.c)). [silent-stub]
- `vi` pacing diagnostics (`pacing.enabled`) start only with vi and aggregate all layers'
  `QueueBuffer`s and windows' present intervals into fixed 120-tick windows. Present values come
  from NVN adapters, not the builder. `WaitForAddress` covers blocked main-thread calls only;
  "near tick" is within 1/8 nominal tick of the last published display tick, a heuristic that
  does not name the wait or GPU fence that ended; layers/stages are not separated
  ([srv_vi.c](../../packs/source/switch1/runtime/srv_vi.c),
  [vi_pacing.c](../../packs/source/switch1/runtime/vi_pacing.c)). [correctness]
- Display: each frame is deswizzled on the CPU and uploaded, on vi's display thread, which also
  owns the window (SDL video is not on the main thread)
  ([rt/src/lib.rs](../../packs/source/switch1/rt/src/lib.rs)). [perf]
- `hid`: one Pro Controller as player 1 whose input is the first gamepad SDL finds (buttons by
  position, both sticks, triggers as ZL and ZR; no remapping, no more than one player), else the
  display window's keyboard (fixed keys, the left stick only at full deflection), and a press
  script (`THESEUS_INPUT`). The six-axis sensor is at rest, touch is not delivered, and vibration
  values are kept but nothing vibrates
  ([srv_hid.c](../../packs/source/switch1/runtime/srv_hid.c)). [silent-stub]
- `audout:u`: buffers are played through the sink at the output rate; without an audio device
  (or with `THESEUS_HEADLESS`) the sink only keeps time. Volume scales the samples; PCM16 only
  ([srv_audout.c](../../packs/source/switch1/runtime/srv_audout.c),
  [sink.c](../../packs/source/switch1/runtime/sink.c)). [correctness]
- `mm:u` records clock requests without changing anything
  ([srv_mm.c](../../packs/source/switch1/runtime/srv_mm.c)). [correctness]
- `audren:u`: voices are decoded (PCM16, float, mono ADPCM), resampled linearly, filtered and
  mixed through the mix graph to the first device sink. Effects are not applied (one warning on
  stderr when one is enabled), splitters are fatal, a non-mono ADPCM voice and other sample
  formats are fatal, performance has no history, voices are never dropped, the work buffer size
  is an estimate; manual execution mode is fatal. The device stream has the sink's channel count
  and SDL downmixes it
  ([srv_audio.c](../../packs/source/switch1/runtime/srv_audio.c)). [silent-stub]
- `time`: UTC only, the network clock is the user clock, the steady clock starts at boot
  ([srv_time.c](../../packs/source/switch1/runtime/srv_time.c)). [correctness]
- `fsp-srv`: save data lives in `save/` next to the build output, without size limits; commits
  are no-ops (writes go straight to the host) ([srv_fs.c](../../packs/source/switch1/runtime/srv_fs.c)).
  [correctness]
- `acc:u0` has one user, "Player", without a profile image; `set` reports en-US and the Americas;
  `pl:u` needs `--firmware` at build time. SetMemoryAttribute records "uncached" without effect.
  [correctness]
- Every relocated pointer into code becomes a function start; a pointer into the middle of a
  function splits it (still correct, as a tail call with a full sync). [perf]
- Discovery decodes past calls that never return, into padding and data (the `udf` and invalid
  words in `theseus stats`). [builder]
- STG (global store) and RED (global reduction) in a vertex or fragment shader are dropped:
  their storage buffers are bound read-only; a draw with no color or
  depth target is skipped ([translate.rs](../../packs/source/switch1/gpu/src/shader/translate.rs)).
  [silent-stub]
- S2R SR_THREAD_KILL always reads 0 (no helper invocations are modelled). [silent-stub]
- A render target is a 2D surface. Rendering into a mip level, cube face or array layer of an
  existing texture is copied into it on the GPU (an overlay copy, no wait), but a 3D texture slice
  target (the color lookup tables Tears of the Kingdom bakes while it loads) still writes back to
  guest memory and uploads the texture again at each use, about a frame per second there.
  `THESEUS_SKIP_SMALL_TARGETS=1` drops the draws into targets of at most 256 pixels. [perf]
- Multi-layer target copies still require checking each layer on reuse. [perf]
- An array texture over a depth buffer, or over a color target of another shape, takes each layer
  from the target rendered where that layer lies in memory; a layer no target of the same size
  and format holds is left undefined, and only the first level of each layer is copied
  ([render.rs](../../packs/source/switch1/rt/src/render.rs) `part`). [correctness]
- Color textures sampled with depth comparison support R16 and R32F. Other formats are fatal.
  Each cached depth copy keeps its transfer buffer until the entry is replaced or the renderer
  is dropped ([render.rs](../../packs/source/switch1/rt/src/render.rs) `compare_view`). [perf]
- A texture sampled while a draw renders to one of its levels holds that level as it was before
  the draw (copied in from the target); a draw that reads back what it writes itself (texel
  feedback) does not see its own output, and a drawn level of a layered, 3D, ASTC or Z24S8
  texture is not copied in, so the draw reads it as last uploaded or copied. [correctness]
- Three active texture and sampler pairs in one bucket can evict each other. [perf]
- A texture spanning targets still rebuilds the list of matching levels on each use. [perf]
- Texture views older than the range log (up to 256 writes or replacements) need a full check. [perf]
- The GPU write bitmap aliases pages 4 GiB apart and keeps bits until both write queues
  drain. False positives cost a range scan. [perf]
- Target writeback still rearranges rows on the CPU. Odd heights and partial 64-byte row
  segments use the general loop. [perf]
- Alternating GPU mappings still need a binary search at each translation. [perf]
- Uploads crossing guest regions or finding the memory map locked still call `mincore`
  to check the host pages. [perf]
- Draw timing includes nested waits and shader lookups. The trace counters overlap. [perf]
- Draws still compute viewport and scissor values before checking for changes. [perf]
- Draws reuse scratch space but still decode the vertex layout and hash the full pipeline key
  even when none of those registers changed. [perf]
- Index uploads still scan every index for the vertex range on each draw. Quads and 8-bit
  indices use the general conversion loop. [perf]
- Each slot retains descriptor sets in groups of 256 up to its peak usage. Draws still update
  every active binding through the template even if the previous draw used the same values. [perf]
- The spare target pool keeps up to 96 images and each transfer buffer pool keeps up to 256 MiB
  of buffers. The image limit counts images, so the memory it retains depends on the sizes used
  recently ([render.rs](../../packs/source/switch1/rt/src/render.rs) `trim_pool`). [perf]
- When compute results must be visible to the guest or a texture needs a pending target
  readback, `finish` waits for all slots. Batches within a slot share a fence, so their
  command buffers and stream allocations stay live until the last batch completes. Each slot
  keeps enough command buffers for the largest such group it has recorded. [perf]
- Breath of the Wild: the lit-scene passes of the Shrine of Resurrection draw full-screen triangles
  with an EQUAL depth test against a D16 "id" depth the previous draw wrote from a G-buffer
  channel; drawing them with ALWAYS lights the landscape, so those tests may reject pixels that
  should pass (the id channel holds only Link and a block, no terrain). Not rechecked since the
  half-resolution sky no longer covers the frame (see the changelog); the interior looked dark and
  Link was not cel-shaded before. [correctness]
- Real dumps are not part of any automated test. [test-gap]

## Source pack: switch2

- The `.nup` loader has no keys and reads the containers in place. Its TOC and member hashes are
  verified, and the ZBIC segment decoder is verified against the segment hashes of four dumps.
  Standalone update programs boot; add-on packages are not loaded. [correctness]
- No OS layer, NVN2 or SM86 shader path yet: `theseus build` refuses `.nup` inputs. [builder]

## Source pack: a64-linux-test

- Syscalls: `write`, `exit`, `exit_group`, `set_tid_address`, `futex` (wait with a relative
  timeout, and wake), `sched_yield`, `gettid`, and `clone` for threads only; anything else is
  fatal ([linux.c](../../packs/source/a64-linux-test/runtime/linux.c)). [correctness]
- `futex` wake returns 0, not the number of threads woken: the PAL's wake does not report it.
  [silent-stub]
- A failed `write` returns EIO whatever the host's error was. [silent-stub]
- `exit` on the main thread ends the process even while other threads run; thread ids are the
  pack's own (1000 up), not the host's. [correctness]
- The initial stack has argc 0, no argv, no environment and no auxv entries. [correctness]

## Builder

- The builder finds the runtime and the pack's runtime through `CARGO_MANIFEST_DIR`, and
  `libtheseus_rt.a` next to its own executable: it only works from a source checkout, not as an
  installed tool ([main.rs](../../crates/cli/src/main.rs)). [builder]
- The native libraries the Rust runtime needs are a fixed Linux list in the builder, not taken from
  the target ([main.rs](../../crates/cli/src/main.rs)). [builder] [portability]
- `--target android-arm64` and `android-x64` compile the lifted code with the host's `clang` (or
  `--cc`), because the NDK's LLVM 19 cannot select `llvm.canonicalize.v4f32`, which the lifter
  emits for quiet-NaN results. The runtime and the link use the NDK's clang. Two compilers build
  one executable, and the host clang's version is not pinned ([main.rs](../../crates/cli/src/main.rs)).
  [builder] [portability]
- The APK targets (`android-arm64-apk`, `android-x64-apk`) give every program the same package name,
  `org.theseus.guest`, so an installed program is replaced by the next one. They are signed with a
  debug key that the builder generates once into `~/.config/theseus` and never checks in; no
  release signing, no Gradle, no Java code (NativeActivity with no-op callbacks, see
  [android_activity.c](../../runtime/pal/android_activity.c)). The x86-64 build compiles with
  `-mfma`, so it needs a host and emulator CPU with FMA ([main.rs](../../crates/cli/src/main.rs)).
  [builder] [portability]
- `switch1` has no `android-arm64` build: its runtime needs SDL and Vulkan for that target, and the
  builder refuses it ([main.rs](../../crates/cli/src/main.rs)). [portability] Before it can run on
  Android it needs the Vulkan renderer on `VK_KHR_android_surface` (the window), input from the
  activity (today the callbacks in [android_activity.c](../../runtime/pal/android_activity.c) are
  no-ops), and audio. The APK packaging is done; the renderer is not started. [portability]
- `switch1` on `ps4` has about 1.47 GB in an ELF-loader process. There,
  the reference game presents its first frame and then fails to map physical memory (it maps
  about 1.5 GB in its first 40 s on Linux). `--target ps4-pkg` builds an installed application
  with 4.4 GiB of direct memory
  ([dev/ps4.md](ps4.md)). [portability]
- Installed Switch builds use a fixed module address of 1 GiB to leave space for the host
  executable. The layout is chosen at build time. A conflict at launch still fails the
  mapping, and the package's guest PCs differ from the default disassembly by 0x38000000.
  [portability]
- `crates/vulkan::Gpu::headless` does not import host allocations through `VK_EXT_external_memory_host`; linked-driver guest buffers use copies even when the extension is available ([lib.rs](../../crates/vulkan/src/lib.rs)). [perf] [portability]
- The default `ps4-pkg` renderer only collects shader cache misses. The optional linked
  renderer depends on local driver and compiler forks ([PS4](ps4.md#linked-renderer)).
  Missing modules skip the affected draws or dispatches until the next launch. Presentation
  still reads back the image into guest memory. [portability] [perf]
- `crates/vulkan::Gpu::headless` gates custom border colours on extension and feature support;
  the linked PS4 driver's extension enumeration and sampler behavior still need hardware
  validation. [test-gap]
- The experimental vulkan-ps4 driver uses linear-aligned uncompressed color images for multi-mip,
  multi-layer, compressed, or non-4/8/16-byte color targets, `1D_THIN` micro-tiled images for
  single-mip/single-layer 2D color targets and `BC1`–`BC7` textures, and linear memory for DMA
  copies (rows and addresses must be four-byte aligned). Tiled depth copies handle matching full
  surfaces via a private entry point; arbitrary GPU color/depth blits still rely on embedded
  shaders for common 2D cases, and sub-rect/mipmapped BC edge cases, array/3D views, and
  multi-layer dynamic rendering still need broader hardware coverage
  ([PS4 draw test](ps4.md#native-draw-test)). [portability] [perf] [test-gap]
- `ps4-pkg`: guest memory comes from direct memory in 16 KiB pages that are never given back to
  the system, only reused. The heap competes for direct memory and falls back to the
  440 MiB flexible pool shared with host stacks and shared memory. Only the runtime's own
  writes to stdout and stderr reach the log connection, not the
  C library's. The program waits for that connection before it starts, and its title ID is a
  hash of its name, which can collide ([orbis.c](../../runtime/pal/orbis.c),
  [main.rs](../../crates/cli/src/main.rs)). [portability]
- `ps4`: the files a Switch title's build writes beside the image are read from
  `/data/theseus/<exe name>/` on the console, a fixed path, and get there through
  [ps4-run.py](../../tools/ps4-run.py) or [ps4-pkg.py](../../tools/ps4-pkg.py) (without the
  `.pkg` suffix). Both skip files by size alone, so a same-size change can go unnoticed
  ([ps4_data.py](../../tools/ps4_data.py)). [builder]
- Host threads that run guest code get 2 MiB stacks in a PS4 app, 8 MiB in a payload and
  64 MiB on Linux. Deep guest recursion can overflow sooner on the console
  ([orbis.c](../../runtime/pal/orbis.c)). [portability]
- Shared libraries are not loaded on `ps4`: `pal_dlopen` finds only the VP9 decoder linked in
  with THESEUS_PS4_FFMPEG, so Opus audio is silent there, and so are movies in builds without
  it. Write watches are Linux-only, so elsewhere every texture check hashes
  ([orbis.c](../../runtime/pal/orbis.c),
  [write_watch.c](../../packs/source/switch1/runtime/write_watch.c)). [portability]
- Without the `renderer` feature, [portable.rs](../../packs/source/switch1/rt/src/portable.rs)
  skips shader draws, depth, compute, unsupported clears and format-converting blits. Its CPU
  copies handle matching four-byte RGBA and BGRA surfaces. Linear filtering interpolates stored
  bytes, without sRGB conversion. Installed PS4 apps can present guest memory, but titles that
  rely on shader draws can display a blank frame. Loader payloads stay headless. Installed apps read one pad, with no motion or
  rumble support. [graphics] [portability]
- Installed PS4 apps mix to stereo only. Six-channel input assumes front L/R, center, LFE,
  surround L/R and omits LFE. The device accepts 32 and 48 kHz source queues. Other formats
  use the timed sink. Streams remain allocated until process exit, including old queues after
  channel-count changes ([orbis_media.c](../../runtime/pal/orbis_media.c)). [audio]
- [ps4-pkg.py](../../tools/ps4-pkg.py) depends on nexHEN's package installer service (port
  12800) and on undocumented system calls in [ctl.c](../../tools/ps4/ctl.c) (the module handle
  scan, `sceSysmoduleLoadModuleInternal`, opening `psgm:play` through ShellUIUtil); it waits a
  fixed 6 s after ending an application. [builder]
- `ps4` builds depend on the OpenOrbis toolchain (v0.5.4) for headers and stubs, and on a
  nightly Rust (unpinned) for the runtime's Rust half ([ps4-rtlib.sh](../../tools/ps4-rtlib.sh)).
  [builder]
- The miss log path is the absolute `<exe>.misses` at build time; a moved executable writes to the
  old place, or warns and logs nothing if it cannot (`THESEUS_MISS_LOG` overrides). [builder]
- Discovery traverses every function to a fixed point, then the lift traverses each again, and
  `build` runs discovery a third time for the unsupported-instruction count. [builder] [perf]
- ELF64 AArch64 images and Switch NSPs (by file extension) are read; the source platform pack is chosen implicitly
  ([main.rs](../../crates/cli/src/main.rs)). [builder]
- Game packs (format v0, [gamepack.rs](../../crates/cli/src/gamepack.rs)) have build-ID keyed
  entry hooks and settings only: no GIR edits, function replacement, recovered types, asset rules
  or capability requirements. Settings are read from `THESEUS_SET_<NAME>`, with no menu. Packs are
  found through `CARGO_MANIFEST_DIR` (`THESEUS_GAME_PACKS` overrides). [builder]
- A game pack hook runs on entry to its lifted function: the builder refuses a hook on an address
  it did not lift, but code that reaches the address without entering that function (falling
  through into it, or a branch from inside another function's body) skips the hook
  ([lib.rs](../../crates/llvm/src/lib.rs)). [correctness]

## Game packs

- The reference game's pack scales game time by the previous frame's duration, unsmoothed and
  clamped to [0.1, 1] of a 30 fps frame: below 30 fps the game slows down as on the console.
  Whether every system follows the game's frame-time ratio (physics, animation, cutscenes, audio
  sync) at ratios other than 1 is not verified beyond walking in the opening area (its `fps.c`).
  [correctness] [test-gap]

## Tests and CI

- Difftests compare stdout and the exit code only, not the register state or memory at exit
  ([difftest.py](../../tools/difftest.py)). [test-gap]
- CI only builds the test programs for `ps4`; running them needs a console
  (`tools/difftest.py --target ps4`) and is done by hand. [test-gap]
- On arm64 CI only compiles the runtime and runs the Rust unit tests
  ([ci.yml](../../.github/workflows/ci.yml)). [test-gap]
- `android-arm64` is not built in CI (no NDK there), and its difftests run only under qemu-aarch64
  user mode. Its APK has never run on a device, and 16 KiB page kernels are untested. [test-gap]
- `android-x64-apk` difftests run on an x86-64 emulator (`tools/android-emulator.sh start`, then
  `tools/difftest.py --target android-x64-apk`), one APK at a time, with software GPU. The emulator
  is not in CI, so that runner is run by hand. Nothing is tested on real Android hardware. [test-gap]
- CI runs tests only on linux-x64; windows-x64 waits for the runtime's Windows platform layer
  ([ci.yml](../../.github/workflows/ci.yml)). [test-gap]
