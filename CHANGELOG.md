# Changelog

Versions and milestones: [docs/roadmap.md](docs/roadmap.md).

## 0.1.0 (2026-12-07): CPU core vertical slice

- GIR: SSA over guest state and memory, type-checked builder, text form.
- AArch64 front end: decoder for the base integer ISA, function discovery, lift to GIR.
- LLVM back end: guest state promoted to SSA, synced at calls, SVCs and exits; function table for
  indirect calls; runtime ABI version 1.
- Runtime: guest image mapped at its own addresses, guest stack, traps with the guest pc, ABI check.
- `theseus` builder: `disasm`, `lift`, `build`, `stats`, `--version`.
- Test source pack `a64-linux-test` and `tools/difftest.py`: 15/15 match qemu-aarch64.
