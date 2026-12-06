# Status

## Done

- Workspace: GIR, AArch64 front end, LLVM back end, ELF images, the `theseus` builder, C runtime.
- AArch64 base integer ISA: arithmetic and logic (immediate, shifted and extended register), flags
  and conditional compare/select, bitfield and extract, multiply-high and widening multiplies,
  division with Arm semantics, bit and byte reversal, loads and stores (all addressing modes,
  pairs, sign extension), direct, indirect and tail calls, conditional branches, SVC, MRS/MSR of
  NZCV and TPIDR, barriers. PAC branch forms treated as the identity.
- Function discovery: entry, symbols, call targets to a fixed point; branches to other function
  starts are tail calls, fall-through into another function is a tail call.
- Code generation: guest registers and flags in allocas promoted to SSA by LLVM, synced with the
  context at entry, calls, SVCs and exits; guest address = host address; a sorted function table
  for indirect calls (`rt_lookup`).
- Runtime: maps the original image's segments at their own addresses, guest stack, traps with the
  guest pc.
- Source pack `a64-linux-test` and `tools/difftest.py`: 3 test programs x 5 optimization levels,
  15/15 matching qemu-aarch64 (stdout and exit code).

## Next (phase 1, in order)

1. Jump tables: resolve `br` through bounded tables (tests currently build with `-fno-jump-tables`).
2. Runtime fallback for code discovery missed: a GIR interpreter, misses logged for the next build.
3. Exclusives, acquire/release, LSE atomics; threads in the test pack (`clone`, futex).
4. SIMD and floating point (GIR vector and FP types with explicit FP mode).
5. ABI-aware state sync: flags dead at calls and returns, AAPCS64 callee-saved registers trusted.
6. Switch homebrew as the second test platform: NRO/NSO images, a minimal Horizon (SVCs for
   memory, threads, debug output, exit), built from our own homebrew test programs with devkitPro.
