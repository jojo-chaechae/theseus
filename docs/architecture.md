# Universal recompilation framework: architecture draft

Working name below: **the framework**. Companion to `STUDY.md` (the nine reference repos).

## 1. Goal and non-goals

Goal: turn a user's own dump of a game from source platform S into a native program for target platform T, with
game-specific patches, through shared intermediate representations, so that adding a source or a target is a pack, not
a new project. Support pushing a single game from "lifted and running" all the way to "rewritten as native source".

Non-goals:
- Cycle-accurate or hardware-timing-dependent platforms (8/16-bit systems). Emulators already serve them.
- Shipping anything derived from a game. The framework ships tools; the user builds.
- Promising every S→T pair. The builder decides feasibility per pair and per game (section 6).

## 2. Shape

```
             SOURCE PLATFORM PACK                    CORE                         TARGET PACK
  dump ─▶ containers / decryption-free readers ─▶                       ┌─▶ codegen (LLVM triple | C toolchain)
          CPU front end (per ISA) ────────────▶ Guest IR (GIR) ─passes─┤
          OS/SDK layer (HLE) ─────────────────▶ runtime ABI ──────────┼─▶ platform layer (PAL)
          graphics API front end ─────────────▶ Command IR (CIR) ─────┼─▶ graphics back end
          shader front end (per GPU ISA) ─────▶ SPIR-V ──passes───────┼─▶ shader back end
          asset converters ───────────────────▶ asset store ──────────┴─▶ packager (exe, app, ipa, apk, fpkg, nro...)
                                                   ▲
                                              GAME PACK
                             patches, hooks, replacements, recovered types,
                             capability requirements, asset rules, settings
```

Three IRs, not one:

| IR | What it carries | Lowers to |
|---|---|---|
| **GIR** (guest IR) | Guest code: SSA over guest state (registers, flags, memory), explicit semantics for endianness, memory ordering, FP mode | LLVM IR, or C |
| **CIR** (command IR) | The game's GPU work: resources, passes, binds, draws, dispatches, copies, barriers, fences, presents | Vulkan, Metal, D3D12, GNM/AGC, GX2, deko3d... |
| **SPIR-V** | Shaders, plus framework extensions for console-only features (decorations, not new opcodes, where possible) | SPIR-V, MSL, HLSL/DXIL, GLSL, GCN/RDNA machine code |

## 3. Packs

### 3.1 Source platform pack

| Part | Examples |
|---|---|
| Container readers | NSO/NRO/NPDM, RomFS, `.nup`; ELF/SELF (decrypted dumps only); XEX; PE32+; RPX/RPL |
| CPU front end | AArch64, x86-64, PPC64/Cell PPU, SPU, MIPS, ARMv7/Thumb, SH-4 |
| Discovery hints | Where function boundaries, unwind tables, jump-table idioms and import tables live on this platform |
| OS/SDK layer | Horizon + `nn::` by symbol or services; Orbis syslibs; Xbox console DLLs; CellOS LV-2 + PRX |
| Graphics front end | NVN/NVN2, GNM/AGC, D3D12.X, RSX/GCM, GX/GX2, GXM, PICA200, RDP |
| Shader front end | Maxwell, Ampere, GCN, RDNA, Xenos, RSX vertex/fragment programs, TEV (fixed function → generated SPIR-V) |
| Hardware model (optional) | For hardware-level platforms: RSP microcode HLE, GX FIFO, SPU local store + DMA |
| Capability profile | What every game on this platform can assume (section 6) |

### 3.2 Target pack

| Part | Notes |
|---|---|
| Codegen | An LLVM target triple, or a C toolchain (GCC-only homebrew SDKs). Declares pointer width, endianness, page size, memory ordering |
| PAL | Fixed-address mapping, threads, TLS, futex/wait-on-address, files, time, input, audio, windowing, crash reporting |
| Graphics back end | Consumes CIR; declares features (compute, mesh, bindless, texture formats, max bindings, sparse) |
| Shader back end | SPIR-V passthrough, SPIRV-Cross, or a native compiler (Mesa ACO / LLVM AMDGPU for PS4/PS5) |
| Execution policy | JIT allowed? (iOS, PS5: no) → interpreter fallback only |
| Build location | On device (Android, desktop) or on a PC only (iOS signing, consoles) |
| Packager | `.exe`/AppImage/`.app` (+notarization), IPA (+signing, entitlements), APK (+signing), fpkg (`param.sfo`), NRO/NSP homebrew |

### 3.3 Game pack

Everything specific to one title, keyed by build identity (hash of each code module):

```yaml
game: 0100XXXXXXXX0000
builds:
  v1.4.3: { main: 8963a531..., sdk: 1483941... }
requires:            # merged over the source platform's profile
  ram_mib: 3800
  cores: 3
  gpu: [compute, bindless_textures, astc_or_transcode]
patches:   [patches/v1.4.3.edits]      # GIR edits, original-byte asserted
hooks:     [hooks/v1.4.3.sites]
replace:   [src/]                       # native replacement functions/subsystems
types:     [types/recovered.h]          # recovered struct layouts (section 5)
assets:    [assets/rules.yaml]          # build-time conversions
settings:  [settings.yaml]              # resolution, fps, aspect, extras; each with a menu row
```

## 4. Core

### 4.1 Guest IR (GIR)

- SSA values for registers and flags between sync points; guest memory is explicit loads/stores with width,
  endianness and ordering (`relaxed | acquire | release | seq_cst | exclusive`).
- FP operations carry the source's mode: rounding, denormal flush, NaN propagation, fused or not, and odd formats
  (x87 80-bit, SPU single precision without NaN/Inf). Lowering picks exact emulation or the native op, per game.
- Calls carry the source ABI, so register promotion can trust callee-saved registers (as totk-pc-recomp and Recompia
  already do) and sync guest state only where something else can observe it.
- Passes: dead state elimination, flag elimination, register promotion, byte-swap folding, barrier minimization,
  spin-loop marking, page-mark insertion for stores into GPU-visible memory.
- Implementation suggestion: MLIR, with one dialect per source ISA lowering into a shared `gir` dialect, then into LLVM;
  a separate C emitter for C-only targets.

### 4.2 Code discovery and the fallback

Static discovery is never complete (indirect jumps, code in data, embedded VMs). Every build ships:
- the lifted code for everything found;
- an **interpreter** over GIR (always allowed, every target) for code reached at run time that was not found;
- optionally a JIT where the target allows it;
- a log of every miss, which feeds the next build (profile-guided discovery), so misses go to zero for a game.

### 4.3 Execution modes

| Mode | When | What happens |
|---|---|---|
| **Lift** | Source ISA ≠ target ISA | Front end → GIR → codegen |
| **Rewrite** | Same ISA, compatible ABI | Original machine code kept; only platform-bound instructions rewritten to gates (nxnative, larp, Paleblood) |
| **Mixed** | Always available | Either of the above plus native replacements (section 5) |

### 4.4 Runtime ABI

The contract between generated code, the OS layer, native replacements and the PAL:
- guest context, guest memory base and mapping rules (identity when address widths allow; base+offset or software
  translation when they do not, flagged as slow by the capability check);
- `dispatch(addr)` for indirect calls (flat table), `gate_svc`, `gate_import`, `gate_hook`;
- page marks for CPU writes, read traps for GPU write-backs;
- virtual cores and the scheduler model (priorities, affinity, preemption at gates and dispatch, spin gate);
- the **bridge**: native code calls guest functions and guest code calls native ones with automatic marshalling
  (section 5).

### 4.5 Command IR (CIR)

A recorded stream, as in mkw-recomp's op log, plus the resource model needed to target memory-split hosts:
- resources reference guest memory ranges; the CIR consumer decides import, shadow, mirror or zero-copy per target;
- explicit hazards: which ranges the CPU writes after submit, which the GPU writes back, so frame-ahead guards
  (totk-pc-recomp) are generic, not per back end;
- capture/replay built in: every CIR stream can be recorded with its memory pages and replayed without the game
  (the single most useful test tool in the reference repos).

### 4.6 Shaders

- Extract at build time, key by hash of code + control data, translate to SPIR-V, compile for the target, pack.
- Pipeline lists from play are saved per game and fed back into prewarm and into the next build.
- Shader or pipeline not precompiled (the user skipped the build-time step, or play reached one the bake missed):
  translate and compile it on first use, save it to the disk cache, and log it, so the next build or prewarm
  includes it. The draw waits for it; it is never skipped.
- Shader that does not translate: fatal, naming the program.

## 5. Replacement levels: from lifted binary to native source

The framework treats a game as a mix of guest code and native code at every point, so one game can be pushed as far
as someone is willing to go. Levels are per function or subsystem, not per game.

| Level | What | Guest memory layout | Platform layer needed |
|---|---|---|---|
| L0 | Lifted or rewritten, untouched | Original | Full |
| L1 | Edits: byte/GIR patches (resolution, fps, aspect, bug fixes) | Original | Full |
| L2 | Function replacement: native C/C++/Rust registered for a guest address | Original, accessed through typed views | Full |
| L3 | Subsystem replacement: renderer at engine level, audio, file IO, input, SPU jobs as host jobs | Original | Only what L0–L2 code still calls |
| L4 | Full functional decompilation: no lifted code left | Original | Only what native code calls through compatibility shims |
| L5 | Layout liberation: native pointer width and endianness, own allocators, no guest address space | Native | None: the program is an ordinary native program reading the original assets |

What makes this progressive instead of a rewrite:
- **Typed guest views.** Recovered types in the game pack generate accessors (`be32<T>`, `gptr32<T>`, struct views at
  guest addresses), so native replacements read and write the original layout safely while lifted code still runs.
- **The bridge.** A replacement can call any not-yet-replaced guest function and vice versa; the build generates the
  marshalling from the recovered signatures.
- **Verification per replacement** (Paleblood's model): run original and replacement on recorded and generated inputs,
  compare return values, registers, every byte written and every outside call; mutants must fail. Whole-game
  regression from recorded input traces with deterministic replay and image diffs of captured frames.
- **Platform elimination at link time.** The linker reports which OS layer and graphics front-end entry points are
  still referenced. When nothing references a part, it drops out of the build. At L4 most of the source platform pack
  is gone; at L5 all of it.
- **The L4 → L5 step** is the hard one and cannot be fully automatic: assets bake the original layout in (32-bit
  offsets fixed up into pointers in place, big-endian fields). Either keep a 32-bit low-memory arena and 32-bit pointer
  types for the structures loaded from files, or write deserializers that build native structures. A game pack can
  migrate one structure family at a time behind the typed views.

## 6. Capability check

Each source platform and game declares requirements; each target declares capabilities. The builder computes, before
any work:

| Check | Outcome examples |
|---|---|
| RAM, cores | Refuse; or warn (Switch 2 game on a 12 GB phone) |
| Pointer width | 32-bit guest on 64-bit target → base+offset (cheap). 64-bit guest on 32-bit target → the runtime places every guest region (modules are position independent, heap and stacks are ours) inside one window below 4 GiB, so a guest address becomes a host address by truncation plus base, and 64-bit register math stays 64-bit; cheap for light games, refused when the game's footprint does not fit the window. Guest data layout is unchanged (pointers in guest structs stay 8 bytes) until L5 |
| Endianness | Mismatch → byte swaps in GIR (folded where possible) and in CIR data paths |
| Memory ordering | Weak source on strong target: free. Strong source (x86) on weak target (ARM): barriers in GIR, minimized by analysis |
| Page size | 4K guest on 16K host: protection-granularity fallbacks for write watch |
| JIT | Not allowed → interpreter fallback only, and discovery must be near-complete |
| GPU features | Mesh → compute emulation; ASTC → BC7/transcode; bindless → descriptor indexing or refuse; ray tracing → off |
| Build location | Target forbids on-device build → PC builder + packager |

The result is a per-pair report: **ok**, **ok with fallbacks (listed, with expected cost)**, or **refused (why)**.

## 7. Feasibility matrix (first estimate)

No pair is crossed out. A cell rates the **framework work** for the pair (packs, lowering, fallbacks); whether a given
game runs is decided per game by the capability check (section 6). A light game can cross a gap a heavy one cannot: a
light Switch 2 exclusive has been backported to Switch 1 by others, and a simple 2D PS4 game on a real 3DS is plausible
where a large 3D one is not.

P: done by a project in `STUDY.md` or a well-known public project. F: feasible with known techniques. H: hard
(research or very large effort). G: the pair works, but only light games fit the target's RAM/CPU/GPU. –: not
meaningful.

| Source ↓ / Target → | Win/Linux x64 | macOS arm64 | Android | iOS | PS4 fpkg | PS5 | Switch homebrew | 32-bit handhelds (Vita, 3DS) |
|---|---|---|---|---|---|---|---|---|
| Switch 1 | P | P | P | P | F | F | – | G |
| Switch 2 | P | P | P | H | G | H | G | G |
| PS4 | F | F | H | H | – | – | G | G |
| PS5 | F | H | H | H | G | – | G | G |
| Xbox One / Series | P | H | H | H | G | H | G | G |
| Xbox 360 | P | F | F | F | F | F | F | G |
| PS3 | H | H | H | H | H | H | H | G |
| Wii U | F | F | F | F | F | F | F | G |
| GameCube / Wii | F | F | F | F | F | F | F | F |
| 3DS / Vita | F | F | F | F | F | F | F | F |
| N64 | P | F | F | F | F | F | F | F |
| PS2 | H | H | H | H | H | H | H | H |

Reasons behind the hard cells: PS3 (SPUs, RSX), PS2 (VU microcode, GS, timing), x86 sources on ARM (memory ordering,
no JIT on iOS), PS4/PS5 targets (no public graphics SDK: a GNM/AGC back end and GCN/RDNA shader compilation via Mesa or
LLVM AMDGPU). Behind the G cells: RAM, CPU and GPU budget per game, plus feature fallbacks (shaders on fixed-function
or limited GPUs such as the 3DS's PICA200 need a per-game reduced renderer at L3, not automatic translation).

Priority: the G cells and the odd H pairs are the long tail. They are not worked on before the phase 1–3 pairs are
good; the framework only has to keep them possible (no 64-bit-host or Vulkan-only assumptions in the core).

## 8. Build model

- The builder runs on the user's PC (all targets) or on the device (desktop, Android).
- Every stage is cached by content: front-end output by module hash + front-end version; GIR units by function keys
  + patch set; objects by compiler identity + flags + source; shaders by translator stamp + target driver.
- Nothing derived from a game is ever in the repository or a release; content checks in CI refuse it.
- Dump verification: module hashes per supported build; refuse unknown builds unless the game pack has
  fingerprint-matched patches for them.

## 9. Roadmap with exit criteria

The versioned plan is [roadmap.md](roadmap.md); the phases here are the order of the big steps.

1. **Switch 1 → Linux and PS4.** Lift mode on both (both are x86-64 hosts). The PS4 needs its own GNM back end (PM4
   command buffers, SPIR-V → GCN via Mesa or LLVM) and an fpkg packager. Exit: a Switch 1 game playable on `linux-x64`
   and `ps4` from one game pack, no target-specific code in the game pack.
2. **Switch 1 → Windows and Android**, then iOS/macOS by community testers. Exit: the same game pack on all of them.
3. **Switch 2 and PS5 as further sources.** x86-64 front end, rewrite mode on x86 hosts, lift mode on ARM hosts, Orbis
   OS layer (shared with a later PS4 source), AGC/PM4 front end, RDNA2 shader front end. Exit: core, GIR, CIR and
   patch format unchanged except for additions; no `if platform == switch` in the core.
4. **Replacement levels.** Typed views, bridge, verification harness, platform elimination report. Exit: one subsystem
   of one game at L3 with the OS-layer entry points it used dropped from the link.
5. Then: more sources by demand (Xbox 360 and Wii U are the cheapest next ones), more targets by demand.
6. Long tail, not before phases 1–3 are good (realistically more than a year out): downward ports (G cells), 32-bit
   and big-endian targets, older homebrew platforms, reduced renderers for limited GPUs.

## 10. Open questions

- MLIR vs a hand-rolled IR (Longshot's Rust mid IR is a working reference for the latter).
- Licensing: borrowing from GPL emulators makes the framework GPL; a clean-room core with GPL packs is possible but
  needs discipline about what links with what.
- How much of type recovery to automate (symbols, RTTI, debug info where present; otherwise inference plus manual
  types in the game pack).
- Whether CIR should be close to Vulkan (easy main back end) or more abstract (easier console back ends).
- Determinism: record/replay of whole games needs a deterministic scheduler mode; how much performance that costs.

## 11. Reference implementations to read first

| Topic | Where |
|---|---|
| Lifter at scale, register locals | totk-pc-recomp `recomp/`, Recompia `recomp/nxrecomp/` |
| Typed mid IR, edits as IR, content-keyed caches | Longshot `builder/` |
| Binary rewrite mode, per-title profiles | BananaNative `dm/tools/patch_nso.py`, `dm/games/` |
| PE loader rewrite mode, console DLL layer, D3D12.X | larp `crates/larp-loader`, `larp-hle`, `larp-gpu` |
| Command op log, capture/replay, simulated GPU | mkw-recomp `runtime/gfx/` |
| Frame-ahead hazards, memory mirrors | totk-pc-recomp `docs/architecture.md` |
| Function replacement with verification | Paleblood `tools/verify.py`, `docs/VERIFY.md`, `game/hooks.csv` |
| Engine-level renderer replacement | Paleblood `docs/RENDERER.md` |
