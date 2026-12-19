# PS4 notes

What the `ps4` target can rely on, measured on a PS4 on firmware 14.02 with nexHEN, from
freestanding probe payloads sent to its ELF loader (raw FreeBSD system calls, no libraries). The
console's address and ports are in `local.toml` (`[consoles.ps4]`, see `local.example.toml`).

## Running code on the console

- The ELF loader (port 9021) takes the raw ELF over TCP and runs it as a new process.
- Payloads are position-independent executables with 16 KiB segment alignment
  (`-z max-page-size=0x4000 -z separate-code`). With 4 KiB alignment, code shares a page with
  data and is not executable. A segment with no file bytes (only `.bss`) was not mapped.
- `syscall` from payload code works. `rdx` holds a second return value.
- Results: files under the work directory, read back over FTP (passive mode; EPSV hangs). The
  kernel log stream (port 3232) carries crash reports: signal, fault address, registers, modules.

## The `ps4` target

`theseus build --target ps4` makes such a payload. It needs the OpenOrbis PS4 toolchain (v0.5.4,
`OO_PS4_TOOLCHAIN` pointing at its `PS4Toolchain` directory) for its headers and the stub
libraries it links against, and the runtime's Rust half built for the console first:
`tools/ps4-rtlib.sh` (nightly with `rust-src`; the standard library is rebuilt for
[x86_64-theseus-ps4.json](../../tools/ps4/x86_64-theseus-ps4.json)). `tools/difftest.py --target
ps4` runs the test programs on the console; `--build-only` builds them without one, as CI does.

A Switch title builds for `ps4` as a headless loader payload:
nothing is shown, played or read from a controller. The payload carries the guest image; the
RomFS, fonts and system data stay files, which the runtime reads from `/data/theseus/<exe
name>/`. `tools/ps4-run.py <exe>` uploads them there over FTP (once; 1.3 GB for the reference
game at about 6 MiB/s), sends the payload and prints its output. The reference game starts its
services and threads and presents its first frame, then runs out of memory (see Memory).

- The loader binds imports by symbol name, through the module names in `DT_NEEDED`:
  `libkernel_sys.sprx` (system calls, pthreads) and `libSceLibcInternal.sprx` (the C library)
  resolve; `libkernel.sprx` and `libkernel.so` do not. The builder links against the OpenOrbis
  stubs under those names.
- It runs no initializers and sets up no ELF TLS (`PT_TLS` is ignored), so the runtime keeps its
  per-thread state in a pthread key and the Rust standard library is built without
  `#[thread_local]`.
- The OpenOrbis headers are musl's, with Linux constants and structures, while the system
  libraries are FreeBSD's. The Orbis PAL ([orbis.c](../../runtime/pal/orbis.c)) includes none of
  them and declares the FreeBSD calls and values it uses.
- The C library's heap in an ELF-loader process is about 3 MB; a 192 KiB request already fails.
  The Orbis PAL defines `malloc` and the rest itself, on `mmap`.
- The payload's stdout and stderr, merged, come back on the TCP connection it was sent on; the
  exit code does not, so the PAL writes it last, as a line `\x1etheseus-exit N` on stderr.
- The guest image is embedded in the payload; `THESEUS_IMAGE` cannot be set. The miss log goes to
  `/data/theseus/<exe>.misses` (over FTP).
- Starting a payload takes about 10 to 16 seconds, whatever its size; builds strip debug info to
  keep sending fast (the test programs are about 670 KB).

## Installed applications (fpkg)

An installed application has far more memory than a loader payload (see Memory).
`tools/ps4-pkg.py <pkg>` installs one and runs it: it sends the package over FTP, ends the
running application and uninstalls the title with [ctl.c](../../tools/ps4/ctl.c) (a loader
payload), installs through the installer service (`installer_port`, nexHEN's), opens
`psgm:play?id=<title>` with ctl, then connects to the application's log port (9026) and prints
what it writes.

For a title that is not installed yet, `--first-install` skips the kill and uninstall and
installs directly. If that install fails, no kill has been sent, so an application that was
running is left alone. The option cannot be combined with `--no-install`.

`--no-kill` omits the kill command while retaining the selected action: replacement mode sends
only `uninstall <title>` before installing and launching, while `--no-install` sends only the
launch URI. It does not change `--first-install` behavior or the default kill sequence.

After the run it moves the program's miss log (`/data/theseus/<name>.pkg.misses`) into
`<work>/roots.txt` and says how many functions were new. Build again with
`--roots <work>/roots.txt`. Code the build did not lift runs in the interpreter, and on the
console that is slow enough to starve audio. On the reference game, 1,762 interpreted functions
made the title's audio stream run dry in about half of all blocks. After a build with them as
roots, no block ran dry.

`theseus build --target ps4-pkg -o <name>.pkg` builds a program as such a package: the
ps4 build's objects, linked as an OpenOrbis application and packed with OpenOrbis's
`create-fself`, `create-gp4` and `PkgTool.Core` (which needs a .NET runtime). Its title ID is THES
and five digits from the program's name. The PAL's application variant
(`THESEUS_PAL_ORBIS_APP` in [orbis.c](../../runtime/pal/orbis.c)) starts from OpenOrbis's
`crt1.o`, which calls its `__libc_start_main`, waits for the log connection on port 9026, takes
guest memory from direct memory, and exits through `sceSystemServiceLoadExec("exit")`. A test
program built this way prints on the console what it prints under qemu.

Keep the package's build name. For `<name>.pkg`, the runner reads `<name>.pkg.work/` (or pass
the builder's `--work DIR` to the runner too). It sends `romfs.bin`, `fonts.bin` and
`sysdata-*.bin` to `/data/theseus/<name>/`, where the runtime also stores saves. A payload
called `<name>` shares that directory. Use different names for different titles. Both runners
skip data files of the same size, so remove stale files on the console after a same-size
change. The package runner's `--no-upload` and `--no-install` both skip data transfer.
Pass `--shots DIR` to capture 1 fps PNG screenshots from the console into `DIR` (it creates
`shots/` beside the title's data before launch, downloads `frame-*.png` after the run, and
removes `shots/` so normal runs stay overhead-free), and `--input SCRIPT` to upload a temporary
`input.txt` (`THESEUS_INPUT` syntax) beside the title's data for scripted player 1 presses.

- Packages are built with the OpenOrbis toolchain: the program linked with its `crt1.o` and
  `link.x`, signed by `create-fself` (`--paid 0x3800000000000011`), and packed by `create-gp4`
  and `PkgTool.Core` with `param.sfo` (category `gd`), `sce_sys/about/right.sprx`,
  `sce_sys/icon0.png` and `sce_module/libc.prx` and `libSceFios2.prx`.
- The installer service refuses a package whose title is installed ("Conflicts with installed
  title"), so the old copy is uninstalled first (`sceAppInstUtilAppUnInstall`, 0 also when the
  title is not installed). Installing with `sceAppInstUtilAppInstallPkg` from a payload succeeds,
  but the application then fails to start (its game data does not mount, 0x8002000c); a package
  under `/data` is refused there (0x80020012), `/user/data` is the same folder and works.
- From a loader payload, `sceKernelLoadStartModule` hangs on the system libraries;
  `sceSysmoduleLoadModuleInternal` (from `libSceSysmodule.sprx`) starts them, SystemService
  (0x80000010) and UserService (0x80000011) before AppInstUtil (0x80000014). Their symbols are
  found by trying `sceKernelDlsym` on module handles below 0x200.
- `sceSystemServiceLaunchApp` from a payload starts the application as user -1, whatever the
  parameter's layout: the shell then crashes and the application is ended.
  `sceShellUIUtilLaunchByUri` (`libSceShellUIUtil.sprx`, which `sceKernelLoadStartModule` does
  start) with the foreground user from `sceUserServiceGetForegroundUser` starts it properly.
  `sceSystemServiceKillApp` on `sceSystemServiceGetAppIdOfBigApp` ends it, about 6 s later.
- An application's stdout and stderr (descriptors 0 to 3 are character devices) cannot be
  replaced: `dup`, `dup2` and `fcntl(F_DUPFD)` fail (EPERM, EINVAL). The PAL defines `write` and
  sends what the runtime writes to descriptors 1 and 2 to the log connection instead.
- The `exit` system call kills an application with SIGSYS (and a crash report);
  `sceSystemServiceLoadExec("exit", NULL)` ends it.
- Anonymous `mmap` in an application takes flexible memory. Direct memory is allocated with
  `sceKernelAllocateDirectMemory` and mapped with `sceKernelMapDirectMemory`, at a fixed address
  too (`MAP_FIXED | MAP_NO_OVERWRITE`, 0x10 | 0x80); `sceKernelVirtualQuery` tells which
  physical memory backs a mapping.
- In an application, `printf` reaches neither the kernel log nor anywhere else;
  `sceKernelDebugOutText` reaches the kernel log. musl's `socket` and `connect` from the
  OpenOrbis `libc.a` do not work; `libSceNet` does (`sceNetSocket`, `sceNetBind`, `sceNetListen`,
  `sceNetAccept`).
- The application listens and the PC connects, as the PC's firewall commonly refuses connections
  from the console.

## Memory

Measured in an ELF-loader process, unless said otherwise. In an installed application, direct
memory is 4608 MiB, of which 4544 MiB maps (in 64 MiB pieces), and flexible memory is 440 MiB; a
fixed flexible mapping at 0x1000000000 works there too. A loader process has 768 MiB of direct
memory, of which 96 MiB maps, and 755 MiB of flexible memory.

- Pages are 16 KiB (`hw.pagesize`).
- Fixed mappings work at the addresses the `switch1` layout uses (0x8000000, 0x1000000000,
  0x2000000000, 0x2200000000, 0x2300000000) and up to at least 0x7f00000000.
- A small installed Vulkan test had its entry code near 0x400000 and could map
  0x8000000–0xba34000. A 238 MiB installed build failed to map that same range on three
  launches (ENOMEM). At that load address the host executable would occupy the range.
  For Switch titles, `ps4-pkg` now starts the modules at 0x40000000 before resolving hooks,
  relocating the image and lifting code. The linked driver requests its 64 MiB descriptor
  arena at 0xc0000000. With the guest range mapped at 1 GiB, the standalone
  test completed 600 frames. The installed build then reached GNM initialization.
- Package builds accept `--roots` from either layout. A root outside executable code is
  shifted by 0x38000000 only if it then names executable code. Subtract that offset from
  package guest PCs when using the default `disasm` layout.
- A fixed mapping at an address that is 4 KiB but not 16 KiB aligned fails (EINVAL). Horizon maps
  in 4 KiB pages, so the `switch1` runtime counts the guest pages each host page backs and maps a
  host page while it backs any; `THESEUS_HOST_PAGE=16384` does the same on Linux, to try it there.
- Guest threads use 8 MiB host stacks in a loader payload and 2 MiB in an installed application.
  With 8 MiB stacks the installed reference build failed to create a guest thread before frame 1.
  With 2 MiB stacks it reached the controller sampling thread, where creation failed with
  `EAGAIN` even with 130 MiB of flexible memory free.
- Static TLS also limits thread creation. A test application with 66,592 bytes of TLS reached
  24 simultaneous 2 MiB threads with 117 MiB of flexible memory left. Without the TLS buffer
  the test reached 64. Moving the driver ioctl's 64 KiB scratch buffer onto the calling stack
  reduced the reference application's TLS to 1,056 bytes and let it reach frame 1.
- The application heap first tries direct memory for its 1 MiB chunks and individual large
  blocks. It falls back to flexible memory if allocation or mapping fails. Large blocks keep
  their physical offset in the header so freeing one can unmap it and release the exact run.
  With a flexible-only heap the reference build failed a 6 MiB allocation after frame 1.
  With the direct heap, `tools/ps4-pkg.py <name>.pkg --timeout 100` reported frame 5,400 at
  1920×1080 before the reader timed out (124). These are guest submissions, with no rendering.
  The timeout ends the log reader and does not request application shutdown.
- `shm_open` refuses `O_CLOEXEC` (EINVAL).
- Address space counts against the budget even when reserved `PROT_NONE`: 1 GiB maps, 2 GiB does
  not (ENOMEM), anonymous or fixed. The `switch1` runtime cannot reserve its whole 39-bit layout.
- Anonymous shared memory (`shm_open(SHM_ANON)`) maps twice and the views alias, the stand-in for
  `memfd_create`.

## Display

[orbis_media.c](../../runtime/pal/orbis_media.c) opens the main VideoOut bus and registers two
linear 1920×1080 RGBA8 buffers in write-combined direct memory. The display thread waits for
the last flip serial before reusing the previous buffer, scales the cropped image to the
display and submits a vsynced flip. A 640×360 test pattern submitted 180 flips and exited
normally on the console. Flip confirmation checks scanout, not the contents of the image.
The periodic RGB sample in the log helps distinguish a uniform image from rendered content.

The installed reference game confirmed the first 1280×720 flip. Samples through frame 1,440
were uniform. The default CPU renderer skips shader draws.

## Controller

The HID sampler reads the initial user's standard pad with `scePadReadState`. The console test
returned a connected pad at rest with both sticks centered. Match buttons by position. Circle
is A, Cross B, Triangle X, Square Y, Options Plus and touchpad click Minus. The d-pad, stick
clicks, shoulders and digital triggers map directly. Both sticks use a radial 12% dead zone.
Disconnected pads return neutral samples. Loader payloads do not open a pad.

## Audio

Installed apps open one AudioOut main port for the system user. It consumes 256 stereo frames
at 48 kHz per output call. [pcm.h](../../runtime/pal/pcm.h) keeps separate queues in source
frames so the guest renderer and PCM output service can pace themselves independently. It
mixes signed 16-bit mono, stereo and six-channel streams, interpolates 32 kHz inputs and clips
the stereo sum. The hardware test submitted a quiet 200 ms mono tone, observed a non-silent
block accepted by the port and verified that the queue drained while video flips continued.
The log cannot verify speaker volume or audible quality. Every 10 seconds it reports, for
each stream, the blocks in which the stream ran short and the fewest frames it had queued.
The audio renderer reports how many frames it rendered and how long each took.

The reference game plays audio. Built without its interpreted code as roots, its PCM output
stream ran short in about half of all blocks, and the audio sounded choppy and slow. Built with
them, no block ran short. The renderer kept up in both builds: 200 frames a second at 0.04 ms
each. A pad test registered each button separately.

## Movies

Switch movies are VP9, which [video.c](../../packs/source/switch1/runtime/video.c) decodes with
libavcodec. On the console there is nothing to load it from, so it is linked in:
[ps4-ffmpeg.sh](../../tools/ps4-ffmpeg.sh) builds FFmpeg's VP9 decoder and parser as static
libraries with the OpenOrbis toolchain and nasm, and `theseus build --target ps4` or `ps4-pkg`
links them when `THESEUS_PS4_FFMPEG` names their install folder. `pal_dlopen` then returns a
table of the functions video.c looks up. The FFmpeg version is the one the PC's libavcodec
headers are from (9.1, libavcodec 63), so video.c is the same on both. The reference game opened
the decoder on the console. Its movie frames need shader draws, which the CPU renderer skips.

## Frame rate

The log reports frames per second and the time spent reading and showing each frame. The
reference game ran at 25 frames per second with no draws. The game's threads were idle; the
render thread waited for GPU completion fences. Each frame took 5.6 ms to read (deswizzled
1920×1080), 5.6 ms to scale into VideoOut and about 12 ms of CPU renderer surface reads and
writes for about five partial clears. Rendering on the GPU removes all three costs.

Strided access is slow on this CPU. Reading a 1080p block-linear frame along its rows took
18.4 ms; reading it a GOB at a time takes 5.6 ms. The PC takes 0.4 ms either way. Writing a
GOB at a time was slower than writing along rows, so `swizzle` still writes along rows.

## Shaders

The console does not compile shaders: it would need Mesa's compiler in the runtime, and each
new program would stall a frame on the console's CPU. The PC compiles them instead, and a
title's compiled shaders can be kept and copied like any folder.

On a draw, the runtime translates the vertex and fragment programs to SPIR-V as the host
renderer does, with descriptor set 0 for vertices and 1 for fragments. It names each by a hash of its SPIR-V
([shader_cache.rs](../../packs/source/switch1/rt/src/shader_cache.rs)). It looks for
`/data/theseus/<name>/shaders/<mode>/<hash>.<stage>.sb`, where the mode is `base`, or `neo`
on a PS4 Pro in its Pro mode (`sceKernelIsNeoMode`). Without that binary it writes the
SPIR-V to `shaders/miss/<hash>.<stage>.spv`, once per hash. The linked renderer skips draws missing a binary until the next launch.
Fragment programs take each attached render target's numeric type from the draw's color formats:
`vec4` for float, unorm and snorm targets, `uvec4` for unsigned integer formats and `ivec4` for
signed ones, so mixed MRTs declare each output with its own type and integer outputs keep the
register's raw bits. Each typed variant hashes its SPIR-V separately and gets its own binary and
miss file. Build-time extraction emits only the default-float variant; a draw with another
attachment type records its typed variant in `miss/` for the PC to compile, instead of expanding
the AOT store combinatorially.
On the console, `create_dir_all` on a folder that exists fails (EEXIST), so the file is
written first and the folder made only when it is missing. In 150 s the installed reference
game used 32 vertex and fragment programs; all compiled for both modes.

`tools/ps4-pkg.py` fetches the misses after a run into a store on the PC (`<work>/shaders`,
or `--shaders DIR`), compiles each for both modes and sends the binaries before the next start
([ps4_shaders.py](../../tools/ps4_shaders.py)). A translator change changes the hash; a
different compiler binary compiles the whole store again. The compiler is
[opengnm-psbc](https://github.com/PS4-OpenGNM/opengnm-psbc) (MIT), built on the PC and set
as `[tools] psbc` in `local.toml`. Its Mesa ACO back end does not lower the translator's
indexed control-flow stack array: it needs `nir_lower_indirect_derefs_to_if_else_trees`
followed by `nir_lower_vars_to_ssa` again after `radv_postprocess_nir`, just before ACO.
With that change, all 37 of the reference game's early programs compile for both modes.
psbc lays out each descriptor set at 64 bytes per binding, using 16-byte buffer descriptors and
48-byte image-and-sampler pairs.

### Native draw test

An experimental [vulkan-ps4](https://github.com/PS4-OpenGNM/vulkan-ps4) build uses the
precompiled shader binaries. Use `theseus package <app.elf> -o <name>.pkg` to package
a standalone PS4 application linked with OpenOrbis. A PS4 base test drew a triangle for
600 frames in about ten seconds. The fragment shader reads a storage buffer, samples a texture in descriptor set 1,
and increments a storage-buffer counter. The counter advances by 259,200 per frame,
matching the triangle's area at 1920×1080. CPU readback of the display buffer verified
red, green, blue, and white in the four sampled quadrants.

The driver puts command buffers and shader code in GPU-visible memory. Shader code needs
256-byte alignment. The descriptor tables live below 4 GiB because the shader's table
pointers are 32-bit. Storage-buffer descriptors need a writable memory type for shader
atomics, and fence completion flushes GPU writes before CPU readback. Single-mip, single-layer
2D color render targets with 4-, 8-, or 16-byte pixels use `1D_THIN` micro-tiled memory; uploads
and readbacks use the tile compute shader, and draws/clears go through the hardware color block.

Texture uploads use linear-aligned color surfaces. The copy gets the padded row pitch and
mip offset from the image layout. The staging pitch comes from `bufferRowLength` and
`bufferImageHeight` when provided. A second run uploaded a 2×2 RGBA8 texture into mip 1 of
a 4×4 image using padded staging rows, read back all four texels, and sampled that mip
through an image view. A third run copied mip 1 to a second image, cleared mip 0 to yellow,
and read back both levels. The clear preserved the four colors in mip 1. A run using
`vkCmdBeginRendering` and `vkCmdEndRendering` also verified a 2×2 attachment clear. Both
samples inside the rectangle were red and both adjacent samples kept the background color.

### Linked renderer

The optional PS4 application build uses the Switch Vulkan renderer with a statically
linked driver. Audio, controller and VideoOut still go through the platform devices.
Presentation blits the GPU color target into a VideoOut swapchain image and submits the flip
asynchronously from a worker thread after an EOP completion label, without a CPU readback.
The renderer binds 18 constant buffers, 32 textures and 16 storage buffers per stage.
The driver needs at least 66 bindings per set. Depth and stencil use separate read and
write addresses in one allocation sized by `sceGnmDrtCalcByteSize`.

The experimental driver and compiler live outside this repository. The local test checkouts
use OpenGNM `e992657`, vulkan-ps4 `bc29a12` and opengnm-psbc `512543a`, with additional
uncommitted changes in each checkout. These revisions alone do not reproduce the test build.
Build opengnm-psbc on the PC and set `[tools] psbc` in `local.toml`. The driver build expects a directory
containing `vulkan-ps4/`, `opengnm/` with its OpenOrbis `libopengnm.a`, and Vulkan headers
under `vkh/vulkan/`. The default is `~/.cache/theseus/gnm-dev`.

```sh
tools/ps4-vulkan.sh
export THESEUS_PS4_VULKAN="$HOME/.cache/theseus/gnm-dev/out"
```

Rebuild the renderer runtime with the driver. An older `libtheseus_switch1_rt.a` can reject
custom sampler borders even when the driver advertises support. Keep host test libraries
separate from the Orbis archive that the build script picks up.

For vertex fetch, the compiler can encode 13 in the VS SGPRS field. This represents 112
allocated registers after rounding. OpenGNM must preserve the field while limiting fetch
descriptors to s0 through s103. Its `tests/test_helpers.c` decodes a second batch of loads
to check slot reuse. The vulkan-ps4 `fetch_shader_test` checks that fields 12 and 13 produce
a fetch shader and that fields 14 and 15 fail pipeline creation with a null handle. A shader
that calls the fetch routine cannot run safely if the driver silently omits that routine.

Use the usual `theseus build --target ps4-pkg` command with that variable set and
`THESEUS_RTLIB` unset. The script builds a separate Rust runtime with the `renderer`
feature. The default runtime from `tools/ps4-rtlib.sh` uses the CPU renderer.
The runner compares each mode's compiler stamp with the PC store before skipping
same-named binaries. A new compiler can change the GPU calling convention for the
same SPIR-V. Keep the stamp with the binaries when backing up a cache.

On hardware the first linked title run with the new layout initialized GNM, connected
the pad and opened stereo output at 48 kHz. It skipped a compute program using
`HSETP2_reg` and exited with code 70 at a `D24_UNORM_S8_UINT` depth/stencil blit.
The driver provides a guarded whole-surface tiled depth copy and GPU shader-based blits
for common 2D D24/S8 nearest downscales and filtered color scaling/conversion.
A standalone hardware test checked whole-depth bytes, scaled depth and stencil, color
conversion, downscaling and upscaling on the GPU. After eliminating CPU image fallbacks,
moving images to write-combined GPU memory (`WC_GARLIC`), optimizing `BRX` static-block
translation, and parallelizing `vic` YUV conversion/deswizzling across four threads, the
reference title runs at ~50 FPS pre-video and ~29–33 FPS across its intro movie and
real-time 3D title screen (0 audio underruns). Note some mid-block dynamic `BRX` jumps
still fall back to a structured dispatcher in `translate.rs`.

Setting `VGT_INSTANCE_STEP_RATE_0`/`1` to `1` fixed instanced glyph/UI draws on `VGPR1`
(`InstanceIndex`), and compute-tiling `BC1`–`BC7` uploads into `1D_THIN` micro-tiles
avoided `TC` linear-overread GPU page faults when entering the file select and difficulty
screens. Adding `2_10_10_10` (`SNORM`/`SINT`/scaled) and scaled vertex formats, allowing
single-mip single-layer `2D` views of multi-mip arrays/cubemaps, and writing sub-4-byte-aligned
vertex attribute base addresses directly into `GnmBuffer` (`table[i]`) carried execution past
save creation and into outdoor 3D gameplay on hardware at ~22–32 FPS with zero GPU faults
(though some geometry/lighting surfaces still appear dark). Live controller rising edges in
`srv_hid.c` are latched across two presented frames so brief taps survive slower frame periods.

A GPU hang right after the opening cutscene came from `DB_SHADER_CONTROL.KILL_ENABLE`.
A discarding, blended full-screen post-effect pass, with depth testing but no depth writes,
left every PS wave waiting at its colour export. The DB, SX, SPI and SC stayed busy even with
colour writes masked, the depth target unbound or late Z forced. Clearing `KILL_ENABLE` let the
same shader run. The driver now clears it at draw time when the effective depth/stencil state,
including dynamic state, writes neither depth nor stencil. With that change and the growable
low arena for descriptor tables, the title runs past the cutscene into the first shrine without
a GPU timeout. To map a hang to a draw, compare the kernel log's `GFX PS` address with the
driver breadcrumb's `PSDBG ... code=` lines. The breadcrumb also holds the last 8192 draws and
their render targets, written when the presenter times out.

## Write watch

- No `userfaultfd` (FreeBSD). `mprotect` read-only plus a SIGSEGV handler that unprotects and
  returns works: each write to a protected 16 KiB page faults once, then the write completes.
- `mincore` reports modified bits per page but they cannot be cleared from user space, so it does
  not replace the fault-based watch.
- It does not carry over to guest memory in the packaged app, which is direct memory mapped CPU
  and GPU read-write (0x33). Making texture pages there read-only for the CPU while keeping GPU
  access (`sceKernelMprotect` with 0x31), on the first scans, powered the console off twice at the
  same point (about 45 s in, as the first textures were watched). No log, no app crash: the whole
  console went down. So the PS4 has no write watch. Texture checks instead hash on a thread of
  their own ("gpu texture hash"), and the render thread only compares the result.
