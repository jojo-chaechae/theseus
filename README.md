# Theseus

A static recompilation framework: a game's code from a source platform, lifted through shared
intermediate representations, compiled into a native program for a target platform, with game
packs that patch, hook and progressively replace it. Design: [docs/architecture.md](docs/architecture.md);
the projects it learns from: [docs/study.md](docs/study.md).

No game code, assets or keys are part of this repository. Everything Theseus builds from a game
is built on the user's machine from their own copy.

## Status

Version 0.1.0. v1.0.0 targets Linux and Windows (x86-64), PS4 (jailbroken) and Android (arm64) from
Switch, Switch 2 and PS5 sources; Switch on Linux and PS4 comes first. macOS, iOS and the other
arm64/x86-64 variants are community-tested ([docs/roadmap.md](docs/roadmap.md)).
Current state: [docs/status.md](docs/status.md); known gaps: [docs/dev/debt.md](docs/dev/debt.md).

Contributing: [CONTRIBUTING.md](CONTRIBUTING.md); rules: [docs/dev/conventions.md](docs/dev/conventions.md); AI agents: [AGENTS.md](AGENTS.md).

## Layout

| Path | What |
|---|---|
| `crates/gir` | Guest IR: SSA over guest state and guest memory |
| `crates/a64` | AArch64 front end: decoder, function discovery, lift to GIR |
| `crates/llvm` | GIR to LLVM IR |
| `crates/interp` | GIR interpreter (the runtime fallback, and a second reference for the back end) |
| `crates/rt` | The runtime's Rust half: lifts and interprets code the build missed, writes the miss log |
| `crates/image` | Executable images (ELF64 so far) |
| `crates/vulkan` | The host GPU through Vulkan: device setup, presenting frames to a window |
| `crates/sdl` | A window with a Vulkan surface and its keyboard, through the system's SDL3 |
| `crates/cli` | `theseus`, the builder |
| `runtime/` | Core runtime (C): guest image mapping, function lookup, traps, the runtime ABI (`include/theseus/rt.h`) |
| `packs/source/switch1/` | Switch 1 source pack: NSP/NCA/NSO loader (`theseus-switch1`), OS runtime (`runtime/`, C), GPU as data (`gpu/`), GPU command processor and display (`rt/`) |
| `packs/source/a64-linux-test/` | Test source platform: static AArch64 Linux programs, a few syscalls; its runtime half and the differential test programs |
| `tools/difftest.py` | Runs every test program under qemu-aarch64 and as a Theseus build, and compares |

## Build and test

Needs Rust, clang/lld with the AArch64 target, and qemu-aarch64 (user mode). Switch 1 builds also
need SDL3 and a Vulkan driver at run time.

    cargo build --release
    tools/difftest.py                      # all tests at -O0..-O3, -Os
    target/release/theseus build prog.elf -o prog
    target/release/theseus lift prog.elf --gir

## License

GPL-3.0-or-later ([LICENSE](LICENSE)).
