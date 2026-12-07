# Roadmap and versioning

## v1.0.0 scope

**Sources:** `switch1` (Nintendo Switch), `switch2` (Nintendo Switch 2), `ps5` (PlayStation 5).

**Targets** (x86-64 and arm64 on every OS). The core team develops and tests three; the rest are
built from the same code and brought up by community testers who have the hardware:

| Target | OS / arch | Graphics | Tier | Notes |
|---|---|---|---|---|
| `linux-x64` | Linux x86-64 | Vulkan | 1 | First target; CI reference |
| `windows-x64` | Windows x86-64 | Vulkan | 1 | |
| `android-arm64` | Android arm64 | Vulkan | 2 | APK; on-device build possible |
| `linux-arm64` | Linux arm64 | Vulkan | 3 | Asahi, ARM laptops/SBCs; Asahi's TSO mode helps x86 sources |
| `windows-arm64` | Windows arm64 | Vulkan | 3 | x18 is the TEB pointer: Switch code's x18 must be redirected in rewrite mode |
| `android-x64` | Android x86-64 | Vulkan | 3 | Emulators, ChromeOS |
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
- **Tier 2:** built in CI, tested by the core team on real hardware before each release: `android-arm64`.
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
| `switch1`, `switch2` (AArch64) | lift | lift, later rewrite |
| `ps5` (x86-64, Zen 2) | rewrite (as AnyPS5 / larp do), lift where the host lacks Zen 2 features | lift (x86-64 front end, TSO memory model on a weak host) |

PS5 code assumes Zen 2: AVX2, FMA, F16C, BMI1/2, LZCNT, MOVBE without checks, and some AMD-only
instructions (SSE4a and others) that Intel hosts lack and that need lowering (AnyPS5's `--to-intel`).

## Milestones

Pre-1.0 versions are `0.MINOR.PATCH`: a minor version per milestone, patches in between. Each
milestone is a git tag `vX.Y.Z` and a `CHANGELOG.md` section. A milestone is done when its exit
criteria hold, not by date.

| Version | Milestone | Exit criteria |
|---|---|---|
| **0.1.0** | CPU core vertical slice | AArch64 base integer ISA → GIR → LLVM → native on `linux-x64`; difftest against qemu passes. *(done)* |
| 0.2.0 | AArch64 front end complete for user code | Jump tables; SIMD and FP with explicit FP mode; exclusives, acquire/release, LSE atomics; threads in the test pack; GIR interpreter as the runtime fallback, misses logged; ABI-aware state sync. Difftests cover all of it at -O0..-O3. |
| 0.3.0 | Desktop targets for the CPU core | Runtime platform layer (PAL) split out; the test programs build and pass on `linux-x64` and `windows-x64`; `--target` in the builder; CI for Tier 1 on both. The PAL keeps 16 KiB pages and arm64 hosts possible (Tier 3). |
| 0.4.0 | `switch1` OS layer | NSO/NRO/NPDM/RomFS readers; Horizon kernel (memory, threads, sync, scheduler model with virtual cores, TLS); `nn::` replacement by symbol plus services where needed; own homebrew test programs (devkitPro/libnx) pass on Tier 1 targets. |
| 0.5.0 | `switch1` graphics | Command IR (CIR) with capture/replay; NVN front end; Maxwell shader front end → SPIR-V; Vulkan back end; prepared shaders and pipeline lists. Capture/replay image tests pass. |
| 0.6.0 | Game packs and the first game | Game pack format v0 (build-ID keyed GIR edits, hooks, settings, capability requirements); capability check; first `switch1` reference game reaches gameplay on `linux-x64`, then `windows-x64`. |
| 0.7.0 | Android | APK packager, on-device and PC build; the first game on `android-arm64`. |
| 0.8.0 | `switch2` | ARMv8.1–8.3 additions (LSE, LDAPR, PAC as identity); NVN2 front end; Ampere (SM86) shader front end incl. mesh/task (as compute where missing); first `switch2` game on Tier 1, then `android-arm64`. |
| 0.9.0 | `ps5` | ELF/SELF (decrypted) and prx readers, NID binding; PS5 OS layer (libkernel and the libraries games import); AGC/PM4 front end → CIR; RDNA2 shader front end; rewrite mode on x86-64 hosts; x86-64 front end (incl. SSE/AVX2/BMI) for arm64 hosts; first `ps5` game on Tier 1, then `android-arm64`. |
| 1.0.0 | Full matrix | Every source × Tier 1/2 target pair meets the v1.0.0 definition above; formats and ABI frozen at version 1; Tier 3 targets listed with their community status. |

Tier 3 work (Apple graphics and packaging, Windows arm64 x18 handling, Linux arm64, Android x86-64)
runs alongside, as community testers take it up; it is not scheduled against a milestone.

After 1.0.0: replacement levels tooling (typed views, bridge, verification, platform elimination),
more sources (by demand: Xbox 360, Wii U, PS4), more targets (PS4/PS5 homebrew, Switch homebrew,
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

| Source | Read first | License note |
|---|---|---|
| `switch1` | totk-pc-recomp, nxnative/BananaNative, Recompia (`nxrecomp`), LAS Recomp lineage | MIT / GPL-3.0: compatible |
| `switch2` | mkw-recomp, Longshot, Recompia, Eden (SM86) | GPL-3.0 / MIT: compatible |
| `ps5` | AnyPS5 (relinker, prx libraries, PM4, RDNA2 → SPIR-V) | **GPL-2.0-only: incompatible with GPL-3.0-or-later.** Reference for facts and behaviour, or an external tool run as a separate program; no code copied into Theseus |
