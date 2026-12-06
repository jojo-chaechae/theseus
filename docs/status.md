# Status

Current version: 0.1.0. Milestones and the v1.0.0 scope: [roadmap.md](roadmap.md).

## Done

- Workspace: GIR, AArch64 front end, LLVM back end, ELF images, the `theseus` builder, C runtime.
- AArch64 base integer ISA: arithmetic and logic (immediate, shifted and extended register), flags
  and conditional compare/select, bitfield and extract, multiply-high and widening multiplies,
  division with Arm semantics, bit and byte reversal, loads and stores (all addressing modes,
  pairs, sign extension), direct, indirect and tail calls, conditional branches, SVC, MRS/MSR of
  NZCV and TPIDR, barriers. PAC branch forms treated as the identity.
- Function discovery: entry, symbols, call targets to a fixed point; branches to other function
  starts are tail calls, fall-through into another function is a tail call.
- Jump tables: a forward dataflow over each function's discovered code evaluates `br` targets for
  every index under the compare-and-branch bound, reading the tables from the image; the lifted
  `br` becomes a GIR `switch` over the found blocks that falls back to `rt_lookup`.
- Code generation: guest registers and flags in allocas promoted to SSA by LLVM, synced with the
  context at entry, calls, SVCs and exits; guest address = host address; a sorted function table
  for indirect calls (`rt_lookup`).
- Runtime: maps the original image's segments at their own addresses, guest stack, traps with the
  guest pc.
- Source pack `a64-linux-test` and `tools/difftest.py`: 4 test programs x 5 optimization levels,
  20/20 matching qemu-aarch64 (stdout and exit code), built with jump tables enabled.

## Next: 0.2.0 (AArch64 front end complete for user code)

1. ~~Jump tables~~ (done).
2. Runtime fallback for code discovery missed: a GIR interpreter, misses logged for the next build.
3. Exclusives, acquire/release, LSE atomics; threads in the test pack (`clone`, futex).
4. SIMD and floating point (GIR vector and FP types with explicit FP mode).
5. ABI-aware state sync: flags dead at calls and returns, AAPCS64 callee-saved registers trusted.
