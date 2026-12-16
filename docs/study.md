# Game-specific recomps / native ports: study of 9 repos

Snapshot: shallow clones taken 2026-12-07, in `repos/`. Everything below comes from their READMEs, architecture docs
and a look at the code.

## 1. The repos at a glance

| Repo | Source console → target | CPU strategy | OS boundary | Graphics | Lang |
|---|---|---|---|---|---|
| **totk-pc-recomp** (TotK 1.1/1.2.1/1.4.3) | Switch 1 → Win/Linux x86-64 | AArch64 lifted to **C** (Python lifter from LAS Recomp, rewritten to scale) | `nn::*` replaced by symbol (MacNativeGames' host); only `audren:u`, `sm:` real IPC | NVN front end (MacNativeGames) → own Vulkan back end; Ryujinx shader translator as NativeAOT exe | C, Python |
| **mkw-recomp** (Mario Kart World) | Switch 2 → Win/Linux x86-64 (+ARM Linux) | AArch64 → **C**, lifter forked from totk-pc-recomp, + ARMv8.1–8.3 (LSE, CAS, LDAPR; PAC = identity, MTE = 0) | `nn::*` by name; signatures from mangled import names; IPC SVCs fatal on purpose | NVN2 → Vulkan op-log replay; **own SM86 (Ampere) → GLSL → SPIR-V translator**, decoder generated from nvdisasm/ptxas | C, Python |
| **Longshot** (Ocarina of Time, Switch 2 edition) | Switch 2 → Win/Linux | AArch64 → **typed SSA mid IR (Rust) → LLVM IR → clang** | Horizon SVCs + HLE `nn::` in `host/` | Renderer is a separate DLL/so (`gpu/vk`), Eden's SM86 recompiler + Sirit | Rust, C, C++ |
| **Recompia** (Pokopia, Switch 2) | Switch 2 → Win/Linux/Android | AArch64 → **C++** (`nxrecomp`, two-tier lifter: bitfield decoder + Capstone fallback) | Full HLE **IPC services** (`services/`: bsd, nifm, ldn, hid, fs, vi, am...) | NVN on Vulkan, own .NET shader translator | Python, C++20, Rust (Tauri launcher) |
| **BananaNative** (nxnative Android port; ~229 title profiles) | Switch 1+2 → Android arm64 | **No translation.** Same ISA: NSO binary **rewritten** (SVC, TLS, x18, cntpct, exclusives), then executed natively | Horizon SVCs + SDK services in `dm/host` | NVN → Vulkan replay; Ryujinx shader translator, offline to SPIR-V | Python, C, Java, C# |
| **peanuts-native** (fork of BananaNative, Switch 1 only, ~218 profiles) | Switch 1 → Android dual-screen handhelds | Same as above | Same + companion layer (`dm/peanuts`) reading guest memory for a second-screen UI | Same | same |
| **TOTKDroid** (TotK 1.4.3) | Switch 1 → Android | Started as LAS Recomp static recomp; **switched to native execution with in-place rewriting** (recomp kept for dev, `LARECOMP_NATIVE=0`) | LAS Recomp's IPC services + SVCs | NVN → Vulkan, own translator lineage (LAS) | C, Python |
| **larp** (VIctory fork; a Rockstar Xbox Series title) | Xbox Series → Windows x64 / Proton | **No translation.** Xbox PE32+ is Zen 2 x86-64: loaded as a DLL with entry/imports/TLS callbacks stripped, imports bound by its own loader | Console DLLs (`xgameruntime`, `xmem`, `d3d12_xs`) reimplemented; Win32 API sets passed through | **D3D12.X → host D3D12** (put-pointer limits set to 0 so every inline packet write becomes a call); DXIL + embedded GFX10 code translated; 158 hand-replaced HLSL shaders | Rust |
| **Paleblood** (Bloodborne 1.09) | PS4 → Linux (macOS WIP) | **No translation** (PS4 is x86-64): executable mapped and run, **plus a functional decompilation** replacing functions one by one with readable C++ proven equivalent | `runtime/syslib`: each PS4 import answered "from public facts" | **Engine-level**: the game's draw layer is decompiled and redirected, no command-buffer replay; clean-room GCN → SPIR-V | C++, C, Python |

## 2. Three ways to run the game's CPU code

Which one a project picks depends on whether the source and target ISAs match.

**a) Same ISA: run the original code, rewrite only what can't run outside the console (Wine-style).**
- nxnative / BananaNative / Peanuts / TOTKDroid (ARM64 Switch → ARM64 phone/Mac), larp (x86-64 Xbox → x86-64 PC),
  Paleblood (x86-64 PS4 → x86-64 PC).
- What gets rewritten in a Switch NSO (`BananaNative/dm/tools/patch_nso.py`, 2.2k lines, Capstone 5):
  - `x18` read/writes → a thread slot (Apple's kernel clobbers x18; Android keeps it, so TOTKDroid leaves it alone)
  - `mrs/msr tpidr_el0`, `tpidrro_el0` → per-thread guest slots (Horizon's TLS / ThreadLocalRegion)
  - `svc #n`, `mrs cntpct_el0` → a "host gate" stub in a patch area appended after the image
  - misaligned `sub sp` → rounded to 16 (Apple faults, Horizon doesn't)
  - `ldxr/stxr` → acquire/release forms; stack spills inside exclusive loops removed (Apple's exclusive monitor is cleared by them)
  - spin-wait loops → copies whose back-edges pass a spin gate (busy polling costs nothing on the Switch, a lot on a phone)
- larp's equivalent on Windows: mark the PE a DLL, strip entry point / import directory / TLS callbacks, let
  `LoadLibrary` map and relocate it (so debuggers and crash dumps see a real module), then bind imports itself.
- Upside: no build step for code, original performance, no correctness gap from lifting. TOTKDroid measured it:
  recompiled build 27.7 fps with 7.4 ms frame-time stddev vs native 30.0 fps / 0.6 ms, plus hours of on-phone build.
- Downside: only possible when ISAs match; ARM64 Switch → x86 PC needs (b).

**b) Different ISA: static recompilation ahead of time.**
- Function-per-function lifting, `f_<addr>(Cpu*)`; direct `BL` → direct C call; indirect branches → `rt_dispatch` /
  `call_indirect` via a sorted address table; jump tables → bounded `switch`.
- **Guest address == host address**: modules mapped at their original addresses (`0x7000000000` in mkw,
  `0x80000000` in Longshot, below 2^39 in TotK) so loads/stores are raw pointer accesses; no memory translation.
- Register allocation tricks, since a naive `Cpu` struct is slow: keep NZCV and the N most-used X/V registers in C
  locals, sync to the struct only at calls/SVCs/exits, trust AAPCS64 callee-saved regs (totk `--v-locals`, Recompia
  `--locals exact|aapcs`). Longshot goes further: SSA mid IR where registers and flags are values and dead state
  reads/writes are removed before LLVM sees it.
- Lifter targets: C (totk, mkw), C++ (Recompia, for landing pads / C++ EH resume entries), LLVM IR (Longshot).
- Compile with clang only (`__int128`, `musttail`, vector extensions). Hot units -O2, cold -O1, never-run -O0
  (Longshot); optnone over N instructions (Recompia).
- Coverage oracles: MacNativeGames' NSO rewriter lists every OS-touching site (68,968 in TotK 1.4.3 `main`); the lifter
  must handle every one. Differential tests per instruction class vs Unicorn (test-only, keeps GPL out of the product).

**c) Decompilation on top (Paleblood only).**
- Functions are replaced by readable C++ registered in `game/hooks.csv`; `tools/verify.py` runs original and
  replacement side by side on recorded + generated inputs and compares return values, registers, every byte written
  and every library call; deliberately wrong versions must fail. Identical tiny functions are grouped as "families".
- Goal is a full source port; the native-exec runtime is the scaffold that lets it run in the meantime.

## 3. The OS boundary

Two schools:
- **Replace by symbol** (MacNativeGames, totk-pc-recomp, mkw-recomp): the SDK is statically linked into the game, so
  the host overrides `nn::fs::*`, `nn::hid::*`, `nn::audio::*` etc. by mangled name at import binding. Import order in
  mkw: observer → host override → module's own definition → other modules → weak=0 → fatal stub. Service IPC SVCs are
  made fatal on purpose. Much less code than emulating services.
- **Emulate Horizon services over IPC** (LAS Recomp lineage, Recompia, TOTKDroid): SVCs and `sm:`/service sessions
  implemented like an HLE emulator. More general, more code; Recompia uses it to get real LDN/local wireless and Link
  Play over the internet.
- larp/Paleblood are the console-DLL / import-table equivalent: implement console-only DLLs, pass through Win32 API
  sets that already exist on the host.

Horizon scheduler emulation (needed on both CPU strategies): one host thread per guest thread, but only N virtual
cores may run guest code at once (3 in TotK, 6 in mkw), with priority preemption checked at SVCs and at every indirect
call, async preemption via SuspendThread/SetThreadContext, and spin loops (857 found in TotK 1.4.3) routed through a
spin gate. The games keep per-core data without locks and break if you let every thread run freely.

## 4. Graphics: intercept at the API, not the GPU

None of them emulate a GPU. They implement the console's graphics API and replay on the host's:

- **NVN/NVN2 → Vulkan** (all Switch ports). The game calls `nvn*` through `nvnDeviceGetProcAddress`; the host answers
  with its own table. Command buffers are recorded into a host op log (`SET_RT`, `BIND_PROGRAM`, `DRAW`, ...) and
  replayed into Vulkan at `QueueSubmitCommands`, on worker threads, split into parts (every 64 draws / 2 ms) so the GPU
  starts early. NVN objects live inside the game's own structs.
- **D3D12.X → D3D12** (larp). Xbox D3D12 inlines packet writes into the title; setting the put-pointer limit to 0
  forces every command through a method call that larp handles.
- **Engine level** (Paleblood). Decompile the game's own draw layer and send draws straight to the renderer.

Unified-memory problem (consoles share CPU/GPU memory, PCs don't), solved the same way everywhere:
- Write-watch on guest memory (`MEM_WRITE_WATCH` / page marks from lifted stores) → re-upload only dirty pages.
- Shadow copies of CPU-visible pools before each submit; VRAM mirrors on discrete GPUs; GPU writes copied back to guest
  memory when the fence passes or when the CPU touches the page.
- Uniform snapshots: the game rewrites per-object UBOs right after submitting, while the replay is still reading them.
- "Frame ahead" (let the game build N+1 while the GPU runs N) needs a whole set of guards; totk-pc-recomp's
  architecture doc is the best write-up of this.

Shaders (the real per-game cost):
- Translators: Ryujinx's (`Ryujinx.Graphics.Shader` 1.3.2) for Maxwell (nxnative, totk-pc), Eden's SM86 recompiler
  (Longshot), own SM86 decoder from NVIDIA tooling downloaded at setup (mkw), DXIL + GFX10 (larp), clean-room GCN from
  AMD's ISA manuals (Paleblood).
- Shaders are extracted from RomFS containers (BNSH/BAHS) and NSOs, keyed by a hash of control block + code, translated
  **offline at install** (29,587 variants for TotK 1.4.3; 35,045 for Mario Tennis Fever on Android), packed.
- Pipeline stutter: graphics pipeline libraries for fast link + optimized monolithic pipeline built in the background;
  pipeline keys seen in play are logged and prewarmed on the next boot (players are even asked to send in their
  pipeline lists). A draw whose pipeline isn't ready is skipped (unless it's a one-shot pass) rather than stalling.
- Missing shader → logged and the draw skipped, never fatal.

## 5. The per-game layer

This is where "game specific" lives, and it is mostly data:

- **Patches keyed by build ID with original-byte assertions.** BananaNative `patches.py` `CUTS`: `(offset, original
  hex, new hex, why)`; any byte mismatch aborts. Same idea in `recomp/patches-v143.txt` (totk), `main.sites`
  (Recompia), hook-site tables in `game/` read by Longshot's lifter.
- **Observation gates**: replace one instruction with "call host callback → run original instruction → jump back".
  Used to read/rewrite camera aspect, FOV, HUD projection matrices, sead's frame-rate controller, without changing logic.
- **Function-matched cuts** for unknown builds: unique whole-function fingerprints instead of fixed offsets.
- Typical patch targets across all repos: internal resolution / dynamic-res scale, aspect ratio + HUD anchoring
  (ultrawide, 4:3, 16:10), frame-rate unlock (decouple the game's 60 Hz step from presents), skip intros, depth query
  latency, spin loops, native zstd/decoder replacements (TotK's lifted zstd was 3x slower than host libzstd).
- **Per-title profile** (nxnative family, `dm/games/<title id>/`): `game.tsv` (NSO build hashes per version, memory
  reserve/alias/stack/app pool sizes, fps limit), `shader_map.tsv` / `shader_pairs.tsv` / `pso_manifest.tsv`
  (shader inventory and pipeline prewarm list), `patches.py`, `readiness.tsv` (status). Because code needs no
  translation, adding a title is mostly memory layout + shader tables + a few fixes; that is how they reach ~220 titles.
- Strict generic/game split enforced by checks: Longshot `tests/test_game_boundary.py` over `game/game.h` /
  `host/game_host.h`; Recompia "no game name, address or tuned threshold outside `games/pkp/`".

## 6. Extras layered on (common to almost all)

DLSS/DLAA, FSR 1/3.1/4, XeSS, Snapdragon GSR, NIS (temporal ones need jitter + motion vectors: computed from camera
constant banks and a second per-object draw with last frame's bones/transform UBOs), frame generation (FSR3, lsfg-vk
port of Lossless Scaling — user's own DLL), HDR10 (swap the game's tonemap shader, recognized by constants), RenoDX
tone mapper, mods (RomFS overlays, ExeFS `.ips`/`.pchtxt` patches, Atmosphère cheats, emulator mod folders), save
import from Eden/Ryujinx, keyboard/mouse + DualSense, in-game ImGui menu, multiplayer (LDN over IP, relays).

## 7. Distribution and legal model (identical everywhere)

- Repo holds no game code, assets, keys or decryption; checks refuse game data in commits (`check_content.py`,
  `larp-core::policy`, Paleblood CI).
- User brings their own dump (loose exefs/romfs, `.nup`, `.nx`, NSP/XCI with own keys; Xbox unpacked folder; PS4 dump).
- **Build happens on the user's machine**: the launcher bundles the toolchain (llvm-mingw on Windows, Zig on phones,
  NVIDIA's nvdisasm downloaded at setup), lifts/compiles/translates, and the output is never shared. Builds take
  minutes for code, 20 min–2 h for shaders. Caches keyed by content so updates only rebuild what changed.
- Builds verify the dump by hashes of `main` / build IDs and refuse wrong versions; each project targets 1–3 exact
  game versions.

## 8. Engineering practices worth copying

- **Capture/replay**: record the graphics API stream (memory pages, pools, submits, presents) with zstd, replay
  without the game, one PNG per present, image-diff against another run (mkw `MKW_CAPTURE`, `mkw --replay`).
- **Simulated GPU** (`MKW_GPU_SIM`): finish submissions on a timing model to measure the CPU side alone.
- **A/B inside one run**, because two runs of the same build differ by up to 12 ms/frame (mkw).
- Translator tested off-GPU on every program the game has (11,561 in MKW).
- Every behavior behind an env switch (`TOTK_*`, `MKW_*`, `LARP_*`, `DM_*`, `NXRT_*`) for bisecting on user machines;
  exit-time summary lines counting each fallback/wait.
- Object hashing before link (totk: a bad RAM stick once flipped bits in cached objects).
- Flight recorders, per-pass frame dumps, one-button sanitized log zips (`larp zip-logs`, in-game bug report).

## 9. Lineage

```
d2r-mobile (Diablo II native on iOS) ──▶ nxnative (seedds; Mac/iOS, Metal) ──▶ BananaNative (Android) ──▶ peanuts-native
                                                       ▲                         └─ also kartnative, nx2android, switch2mac
MacNativeGames (TotK native on Apple, Metal) ──────────┤
LAS Recomp (Link's Awakening, lifter→C, Vulkan) ──┬──▶ totk-pc-recomp ──▶ mkw-recomp ──▶ Hookshot ──▶ Longshot
                                                  │       (+ SavageWindRecomp, smo-recomp by mkw's author)
                                                  └──▶ LASRecompAndroid ─▶ BOTWRecompAndroid ─▶ TOTKDroid
pokopia-native (xFractals) ──▶ Recompia
VIctory ──▶ CNF larp ──▶ larp (community fork; also Darner, XCL)
Paleblood: standalone (has an external "bbport" scaffold it is replacing)
Shared everywhere: Ryujinx/Eden/suyu shader recompilers, Atmosphère for kernel semantics, Mesa NAK for Ampere encoding.
```

Licensing follows the borrowed parts: MIT where only LAS/MacNativeGames/nxnative code is used (totk-pc-recomp keeps
Unicorn out of the shipped generator for this reason); GPL-3.0 once Eden/suyu/lsfg-vk code comes in (Longshot,
BananaNative APK, larp).

## 10. Meta observations

- Nearly all of them state they were written mostly by Claude Code under one maintainer's direction (mkw-recomp: ~10
  days, 489 commits). Each carries an `AGENTS.md`/`CLAUDE.md`/`PROJECT.md` with hard rules (no game data, no model
  names in commits, record every reverse-engineered address in a private map, measure before claiming a speedup).
- They borrow from each other heavily and credit specific fixes by commit (e.g. TOTKDroid takes packed 16-bit format
  ordering from totk-pc-recomp; Longshot takes Kokiri foliage culling from EvilOOT).
- Timeline is compressed: most started Oct–Nov 2026 and are at hundreds to thousands of PRs by early December.
- The "multi-game" repos are the same-ISA native-execution family. Cross-ISA static recomps stay one game each,
  because the expensive per-game work (shader coverage, unified memory sync, frame-ahead races, scheduler quirks) does
  not carry over automatically even though the lifter and host do.

## 11. If you wanted to build one

Rough order of what decides the design:
1. Source vs target ISA → native exec with rewriting (same ISA) or lift to C/LLVM (different).
2. Is the SDK statically linked with symbols? → replace by symbol (less work) vs emulate services.
3. Graphics API → reuse an existing NVN front end (MacNativeGames, mkw-recomp) and a translator (Ryujinx/Eden) or write one.
4. Start from the closest existing repo, not from scratch: totk-pc-recomp / mkw-recomp for Switch → PC,
   nxnative/BananaNative for Switch → ARM devices, larp/VIctory for Xbox Series → PC.
5. Budget most time for shaders, CPU↔GPU memory sync and frame pacing; the CPU lift is the smaller part.

## Addendum: AnyPS5 (studied 2026-12-07)

`boykopovar/AnyPS5`, GPL-2.0-only, C++ (about 6.4k .cpp files), very high commit rate. PS5 → Linux,
Windows, macOS (relinker only on macOS; Rosetta via `--to-rosetta`).

- **CPU:** no translation. The relinker converts the PS5 ELF into a native ELF or PE: reads imports by
  NID, checks syscalls, builds a SysV dynamic section, converts bundled `sce_module` modules, writes
  entry stubs per host. Optional lowering of AMD-only instructions for Intel hosts (`--to-intel`) and
  of BMI/AVX2-era instructions for Rosetta or AVX-only CPUs (`--to-rosetta`, `--to-avx`). Hosts need
  Zen 2's extensions (AVX2, FMA, F16C, BMI1/2, LZCNT, MOVBE).
- **OS:** 414 system libraries in `core/libs/prx`, each a host shared library whose exports are renamed
  to their NIDs after the build, so the OS loader binds the game's imports directly. Guest heap
  separate from the host allocator; FreeBSD libthr as the reference for pthread semantics.
- **Graphics:** AGC/PM4 command buffers (DCB/ACB) executed into Vulkan; RDNA2 shader recompiler
  (decoder, control-flow structurization, IR, SSA, SPIR-V back end); compiled variants cached.
- **Patches:** a strict TOML subset with expected bytes per range, applied before every later stage.
- Relevance to Theseus: the `ps5` source pack's reference for library behaviour, NIDs, PM4 and RDNA2.
  The license is incompatible with GPL-3.0-or-later, so no code is copied.

## Addendum: rpxrecomp (Wii U)

[sunryze-git/rpxrecomp](https://github.com/sunryze-git/rpxrecomp) is an experimental static
recompiler for Wii U software. It translates Espresso PowerPC code to C and binds Cafe OS
imports to a host runtime. See the [internals at c6affc7](https://github.com/sunryze-git/rpxrecomp/blob/c6affc7493e63fb69b49682d0286750ee9afd173/docs/internals.md)
and [license](https://github.com/sunryze-git/rpxrecomp/blob/c6affc7493e63fb69b49682d0286750ee9afd173/LICENSE)
(GPL-2.0-or-later).

For a future Theseus frontend, start with how the loader feeds function discovery.
`src/rpx.rs` decompresses RPX sections, resolves relocations and reads imports.
`src/analysis.rs` uses the entry point, call destinations and relocated code pointers to
discover functions in stripped executables. It also identifies jump tables. A Wii U source
pack could pass those entry addresses to a PowerPC frontend that lifts to GIR. Compare
`src/ppc.rs` and `runtime/ppc.h` for instruction decoding and paired-single semantics.

## Future backend references

This reading list follows the [ps3recomp README at e85647a](https://github.com/sp00nznet/ps3recomp/blob/e85647a33ce5f9391788f0e3f52ab395a7fe6a89/README.md).
The questions below are for future source packs and renderers. The list records upstream
documentation and repository metadata, without a code audit or a commitment to support a platform.

### PS3 and Cell

[ps3recomp](https://github.com/sp00nznet/ps3recomp) (MIT) separates PPU and SPU lifting.
Start with its [SPU strategy](https://github.com/sp00nznet/ps3recomp#spu-strategy) and
[porting guide](https://github.com/sp00nznet/ps3recomp/blob/e85647a33ce5f9391788f0e3f52ab395a7fe6a89/docs/GAME_PORTING_GUIDE.md).
Trace one job from a PPU submission through DMA into SPU local storage and back to a completion
event. That exercise should identify which state belongs in each CPU front end and which
ordering guarantees the source runtime must provide. Compare PRX imports, NIDs and syscall
behaviour with [RPCS3](https://github.com/RPCS3/rpcs3).

For graphics, follow an RSX draw through the shared draw engine to D3D12, Metal and Vulkan.
Compare how each handles a render target later sampled as a texture. Use the same sequence
as a capture/replay test when deciding which synchronization belongs in CIR.

### Related toolkits and ports

| Source | References | Question for Theseus |
|---|---|---|
| Xbox 360 | [XenonRecomp](https://github.com/hedge-dev/XenonRecomp), [ReXGlue SDK](https://github.com/rexglue/rexglue-sdk), [UnleashedRecomp](https://github.com/hedge-dev/UnleashedRecomp) | Which PowerPC operations can a Cell PPU and Xenon share? Compare the generated functions, runtime interfaces and port-specific patches. |
| Nintendo 64 | [N64Recomp](https://github.com/N64Recomp/N64Recomp) | How are relocations and calls across overlays resolved when guest addresses are reused? |
| PlayStation 2 | [PS2Recomp](https://github.com/ran-j/PS2Recomp) | Compare MIPS branch delay slots with the N64 case and isolate Emotion Engine extensions. |
| Original Xbox and PC | [burnout3](https://github.com/sp00nznet/burnout3), [pcrecomp](https://github.com/sp00nznet/pcrecomp) | Where does x86 code discovery end and platform-specific library replacement begin? |
| PlayStation 5 | [AnyPS5](https://github.com/boykopovar/AnyPS5) | Compare the relinker and PRX boundary with the x86-64 lift path. GPL-2.0-only, read for behaviour only. |

For PS3 integration examples, compare [tornado](https://github.com/sp00nznet/tornado) for DMA
and graphics resolves with [simpsonsarcade-ps3](https://github.com/sp00nznet/simpsonsarcade-ps3)
and its [psnr](https://github.com/sp00nznet/psnr) network service for multiplayer.
The README also links [rubberducky](https://github.com/sp00nznet/rubberducky) for symbol-based
validation, [tokyojungle](https://github.com/sp00nznet/tokyojungle) for SPURS jobs,
[vf5](https://github.com/sp00nznet/vf5), [flow](https://github.com/sp00nznet/flow),
[youdontknowjack](https://github.com/sp00nznet/youdontknowjack),
[twistedmetal](https://github.com/sp00nznet/twistedmetal) and a
[community fork](https://github.com/gnome41/ps3recomp-dbz-budokai-hd).
Use these to compare what stays in a port with what moves upstream into the runtime.

These are reading references. Check each file's license and follow the
[reuse rules](dev/conventions.md#legal) before bringing any code into Theseus.
