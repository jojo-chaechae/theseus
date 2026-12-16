# Roadmap and versioning

## v1.0.0 scope

**Sources:** `switch1` (Nintendo Switch), `switch2` (Nintendo Switch 2), `ps5` (PlayStation 5).

**Priority:** `switch1` is the first source and `ps4` the first target after `linux-x64`. The
milestones below bring `switch1` up on `linux-x64` and `ps4` before Windows, Android and the other
sources.

**Targets.** The core team develops and tests four; the rest are built from the same code and
brought up by community testers who have the hardware:

| Target | OS / arch | Graphics | Tier | Notes |
|---|---|---|---|---|
| `linux-x64` | Linux x86-64 | Vulkan | 1 | First target; CI reference |
| `ps4` | PS4 (Orbis OS, FreeBSD-based) x86-64 | GNM (own back end: PM4 command buffers, GCN 2 shaders) | 2 | Jailbroken consoles; ELF payloads through a loader in development, fpkg for users. Jaguar CPU (`btver2`: AVX, no AVX2/FMA/BMI2), 16 KiB pages, about 5 GB for an application; no public graphics API |
| `windows-x64` | Windows x86-64 | Vulkan | 1 | |
| `android-arm64` | Android arm64 | Vulkan | 2 | APK; on-device build possible |
| `linux-arm64` | Linux arm64 | Vulkan | 3 | Asahi, ARM laptops/SBCs; Asahi's TSO mode helps x86 sources |
| `windows-arm64` | Windows arm64 | Vulkan | 3 | x18 is the TEB pointer: Switch code's x18 must be redirected in rewrite mode |
| `android-x64` | Android x86-64 | Vulkan | 3 | Emulators, ChromeOS; builds and runs the test programs as APKs on an emulator; no renderer yet |
| `macos-x64` | macOS x86-64 | Metal (via MoltenVK or native, see open decisions) | 3 | Intel Macs |
| `macos-arm64` | macOS arm64 | Metal | 3 | 16 KiB pages |
| `ios-arm64` | iOS / iPadOS arm64 | Metal | 3 | IPA; no JIT, so the runtime fallback is the interpreter; built and signed on a Mac |
| `ios-x64-sim` | iOS Simulator on Intel Macs | Metal | 3 | The only x86-64 iOS that exists; development use only |

**What "supported" means at v1.0.0**, per source × target pair:
- the conformance suite for that source passes on that target (CPU difftests, the source's homebrew/test
  programs, capture/replay image tests for its graphics front end);
- at least one reference game per source reaches gameplay on that target, built from a game pack, with
  the capability check reporting no refusal;
- stable and versioned: the game pack format, the runtime ABI, GIR serialization, the CLI.

Target tiers (a release blocker is a Tier 1 regression):
- **Tier 1:** built and tested in CI on every merge: `linux-x64`, `windows-x64`.
- **Tier 2:** built in CI, tested by the core team on real hardware before each release: `ps4`,
  `android-arm64`. The `ps4` reference console runs GoldHEN on firmware 14.02; other GoldHEN
  firmwares are community-tested.
- **Tier 3:** community-tested. Kept compiling where CI can cross-build, otherwise best effort; the
  core team avoids design choices that close them off (page size, x18, no-JIT, Metal) and reviews
  fixes, but does not develop or test on them. Platform-layer code for them lands from contributors.

v1.0.0 requires the full matrix only for Tier 1 and Tier 2. A Tier 3 target is listed as supported
in a release once a community tester reports the conformance suite and a reference game passing on
it for that release.

## Execution modes per pair

Lift mode works on any LLVM target, so every pair is first brought up lifted; rewrite mode (run the
original machine code, rewrite only platform-bound instructions) is a later optimization where the ISAs
match.

| Source ↓ / host CPU → | x86-64 host | arm64 host |
|---|---|---|
| `switch1`, `switch2` (AArch64) | lift (also on `ps4`) | lift, later rewrite |
| `ps5` (x86-64, Zen 2) | rewrite (as AnyPS5 / larp do), lift where the host lacks Zen 2 features | lift (x86-64 front end, TSO memory model on a weak host) |

PS5 code assumes Zen 2: AVX2, FMA, F16C, BMI1/2, LZCNT, MOVBE without checks, and some AMD-only
instructions (SSE4a and others) that Intel hosts lack and that need lowering (AnyPS5's `--to-intel`).

The PS4's Jaguar cores are the weakest host CPU among the Tier 1/2 targets (1.6 GHz, 2.1 GHz on the
Pro; no AVX2, FMA or BMI2), so code generation for `ps4` builds with `-mcpu=btver2`, and the
lowering of NEON and FP has to stay cheap on SSE4/AVX1.

## Milestones

Pre-1.0 versions are `0.MINOR.PATCH`: a minor version per milestone, patches in between. Each
milestone is a git tag `vX.Y.Z` and a `CHANGELOG.md` section. A milestone is done when its exit
criteria hold, not by date.

| Version | Milestone | Exit criteria |
|---|---|---|
| **0.1.0** | CPU core vertical slice | AArch64 base integer ISA → GIR → LLVM → native on `linux-x64`; difftest against qemu passes. *(done)* |
| 0.2.0 | AArch64 front end complete for user code | Jump tables; SIMD and FP with explicit FP mode; exclusives, acquire/release, LSE atomics; threads in the test pack; GIR interpreter as the runtime fallback, misses logged; ABI-aware state sync. Difftests cover all of it at -O0..-O3. |
| 0.3.0 | `ps4` target for the CPU core | Runtime platform layer (PAL) split out of the core runtime, with POSIX (`linux-x64`) and Orbis (`ps4`) implementations; `--target` in the builder; `ps4` builds use the OpenOrbis toolchain's libraries, no Sony SDK; the test programs pass on PS4 hardware, run as payloads through a remote runner in `tools/difftest.py`; CI builds `ps4`. The PAL keeps arm64 hosts possible. |
| 0.4.0 | `switch1` OS layer | NSO/NRO/NPDM/RomFS readers; Horizon kernel (memory, threads, sync, scheduler model with virtual cores, TLS); `nn::` replacement by symbol plus services where needed; own homebrew test programs (devkitPro/libnx) pass on `linux-x64` and `ps4`. |
| 0.5.0 | `switch1` graphics | Command IR (CIR) with capture/replay; NVN front end; Maxwell shader front end → SPIR-V; Vulkan back end; prepared shaders and pipeline lists. Capture/replay image tests pass on `linux-x64`. |
| 0.6.0 | `ps4` graphics, audio, input | GNM back end from CIR: PM4 command buffers submitted through the system GPU driver, GCN 2 shaders compiled from SPIR-V (LLVM AMDGPU or Mesa ACO, see open decisions); video out, pad and audio through the system libraries. Capture/replay image tests pass on PS4 hardware. |
| 0.7.0 | Game packs and the first game | Game pack format v0 (build-ID keyed GIR edits, hooks, settings, capability requirements); capability check, including the `ps4` RAM, CPU and GPU budget; fpkg packager; first `switch1` reference game reaches gameplay on `linux-x64`, then `ps4`. |
| 0.8.0 | Windows and Android | `windows-x64` PAL and CI for Tier 1 on both desktop targets; APK packager, on-device and PC build; the first game on `windows-x64` and `android-arm64`. |
| 0.9.0 | `switch2` | ARMv8.1–8.3 additions (LSE, LDAPR, PAC as identity); NVN2 front end; Ampere (SM86) shader front end incl. mesh/task (as compute where missing); first `switch2` game on Tier 1, then `android-arm64` and, where it fits, `ps4`. |
| 0.10.0 | `ps5` | ELF/SELF (decrypted) and prx readers, NID binding; PS5 OS layer (libkernel and the libraries games import); AGC/PM4 front end → CIR; RDNA2 shader front end; rewrite mode on x86-64 hosts; x86-64 front end (incl. SSE/AVX2/BMI) for arm64 hosts; first `ps5` game on Tier 1, then `android-arm64`. |
| 1.0.0 | Full matrix | Every source × Tier 1/2 target pair meets the v1.0.0 definition above, except pairs the capability check refuses for that source's reference games (`switch2` and `ps5` on `ps4` are budget-bound); formats and ABI frozen at version 1; Tier 3 targets listed with their community status. |

Tier 3 work (Apple graphics and packaging, Windows arm64 x18 handling, Linux arm64, Android x86-64)
runs alongside, as community testers take it up; it is not scheduled against a milestone.

After 1.0.0: replacement levels tooling (typed views, bridge, verification, platform elimination),
more sources (by demand: Xbox 360, Wii U, PS4), more targets (PS5 homebrew, Switch homebrew,
libretro core), downward ports.

## Version numbers inside the project

Each has its own number, bumped independently, and checked where two parts meet:

| Number | Where | Checked |
|---|---|---|
| Release version | `Cargo.toml` workspace version, `theseus --version`, git tag | Builds print it; game folders record it |
| Runtime ABI | `THESEUS_ABI_VERSION` in `runtime/include/theseus/rt.h`, `gir::abi::ABI_VERSION` | The runtime refuses lifted code of another ABI at start |
| GIR format | when GIR gets a serialized form (caches) | Cache keys include it |
| Game pack format | `format = N` in each game pack | The builder refuses unknown formats |
| Pack versions | each source/target pack's own version | Recorded in the build stamp |

## Open decisions

- Apple graphics: MoltenVK/KosmicKrisp first (one Vulkan back end, faster to v1.0) or a native Metal
  back end (what nxnative does; better control). Recommendation: Vulkan everywhere for v1.0, Metal
  back end after, unless MoltenVK blocks a feature a reference game needs.
- `ps4` shader compilation: SPIR-V → GCN 2 through LLVM's AMDGPU back end (already in the
  toolchain; needs a SPIR-V → LLVM IR step) or Mesa's ACO (the compiler RADV ships for GCN; needs
  Mesa's NIR front end built for the builder host). Decide in 0.6.0 by prototyping both on one
  shader set.
- `ps4` graphics base: our own GNM back end, or PS4-OpenGNM's vulkan-ps4 (a Vulkan 1.0 driver over
  their opengnm library, MIT) with opengnm-psbc (SPIR-V → GCN through Mesa NIR and ACO, MIT, run on
  firmware 9.00 hardware). Using it would let the existing Vulkan renderer run on the console, but
  the renderer needs Vulkan 1.3 and dynamic rendering, which vulkan-ps4 does not offer. At least,
  opengnm and opengnm-psbc are the reference for PM4 submission and shader compilation, and
  opengnm-psbc may settle the shader question above. Decide at the start of 0.6.0, after reading
  how complete vulkan-ps4 is then.
- Apple and arm64 desktop work waits for community testers (Tier 3); revisit if the core team gets
  the hardware.

## Reference games

Each is one the maintainer owns and has dumped; the dumps' locations are in `local.toml`.

| Source | First | Then | Why |
|---|---|---|---|
| `switch1` | The Legend of Zelda: Link's Awakening | Doki Doki Literature Club Plus | LA has a game-specific recomp to compare against; DDLC Plus is Unity (IL2CPP), a large engine family |
| `switch2` | Pokopia | Nintendo Switch 2 Welcome Tour | Pokopia is light and already has native ports to compare against; Welcome Tour is a first-party small title |
| `ps5` | to be chosen | | No dumps yet |

## Reference implementations by source

For future backends, see the [PS3 and related projects](study.md#future-backend-references)
reading list covering Cell, Xbox 360, N64, PS2, original Xbox, PC and PS5.

| Source | Read first | License note |
|---|---|---|
| `switch1` | totk-pc-recomp, nxnative/BananaNative, Recompia (`nxrecomp`), LAS Recomp lineage; Eden (git.eden-emu.dev/eden-emu/eden, yuzu lineage): `src/core/file_sys`, `src/core/loader` and `src/core/crypto` for NSP/XCI/NCA/NSO and keys, `src/core/hle` for kernel and service behaviour, `src/shader_recompiler` for Maxwell | MIT / GPL-3.0; Eden GPL-3.0-or-later: compatible (check per-file headers when copying) |
| `switch2` | mkw-recomp, Longshot, Recompia, Eden (SM86); Eglantine (github.com/Eglantine-Community/Eglantine, branch `nx2`, Eden/yuzu/Sudachi fork): Switch 2 loader, kernel and service changes on top of Eden's layout | GPL-3.0 / MIT; Eglantine GPL-3.0-or-later: compatible |
| `ps5` | AnyPS5 (relinker, prx libraries, PM4, RDNA2 → SPIR-V) | **GPL-2.0-only: incompatible with GPL-3.0-or-later.** Reference for facts and behaviour, or an external tool run as a separate program; no code copied into Theseus |
| Wii U (post-v1 candidate) | [rpxrecomp](https://github.com/sunryze-git/rpxrecomp) for RPX loading, function discovery and Espresso PowerPC decoding ([study notes](study.md#addendum-rpxrecomp-wii-u)) | GPL-2.0-or-later |

## Reference implementations by target

| Target | Read first | License note |
|---|---|---|
| `ps4` | shadPS4 (libkernel and system library behaviour, GNM/PM4 packet formats, GCN), OpenOrbis PS4 toolchain (system library stubs, fake SELF), PS4-OpenGNM's opengnm, opengnm-psbc and vulkan-ps4 (GNM submission, SPIR-V → GCN), Mesa RADV/ACO and LLVM AMDGPU (GCN code generation), AMD's GCN 2 ISA manual | shadPS4 sources are GPL-2.0-or-later, OpenOrbis GPL-3.0, PS4-OpenGNM MIT, Mesa MIT, LLVM Apache-2.0 with LLVM exception: all compatible |
