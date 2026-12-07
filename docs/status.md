# Status

Current version: 0.1.0. Milestones and the v1.0.0 scope: [roadmap.md](roadmap.md).

## Done

- Workspace: GIR, AArch64 front end, LLVM back end, ELF images, the `theseus` builder, C runtime.
- AArch64 base integer ISA: arithmetic and logic (immediate, shifted and extended register), flags
  and conditional compare/select, bitfield and extract, multiply-high and widening multiplies,
  division with Arm semantics, bit and byte reversal, loads and stores (all addressing modes,
  pairs, sign extension), direct, indirect and tail calls, conditional branches, SVC, MRS/MSR of
  NZCV and TPIDR, barriers. PAC branch forms treated as the identity.
- Exclusives (LDXR/STXR and pairs, CLREX) through a per-thread monitor in the context and a
  compare-and-exchange; LDAR/STLR as sequentially consistent accesses, LDAPR as acquire; LSE CAS,
  CASP, SWP and LDADD..LDUMIN with their orderings. GIR has atomic load/store, read-modify-write and
  compare-and-exchange with an explicit memory order; 16-byte compare-and-exchange inline
  (`cmpxchg16b`).
- Threads: the core runtime runs each guest thread on its own host thread with its own context
  (`rt_thread_spawn`, `rt_thread_exit`); the test pack implements `clone` (threads),
  `set_tid_address`, `futex`, `gettid`, `sched_yield`. A cloned thread's first instruction starts
  in the interpreter and is logged like any other miss.
- Function discovery: entry, symbols, call targets to a fixed point; branches to other function
  starts are tail calls, fall-through into another function is a tail call.
- Jump tables: a forward dataflow over each function's discovered code evaluates `br` targets for
  every index under the compare-and-branch bound, reading the tables from the image; the lifted
  `br` becomes a GIR `switch` over the found blocks that falls back to `rt_lookup`.
- Runtime fallback: `rt_lookup` misses go to `rt_interp_enter` (`crates/rt`), which lifts the
  code at that address with the same front end at run time, caches the GIR and runs it in the GIR
  interpreter (`crates/interp`); calls and tail calls move freely between lifted and interpreted
  code. Each miss is appended to `<exe>.misses`, which `theseus build --roots` takes as extra
  discovery roots. `--interp-only` builds a program that interprets everything.
- Code generation: guest registers and flags in allocas promoted to SSA by LLVM, synced with the
  context at entry, calls, SVCs and exits; guest address = host address; a sorted function table
  for indirect calls (`rt_lookup`).
- Runtime: maps the original image's segments at their own addresses, guest stack, traps with the
  guest pc.
- Source pack `a64-linux-test` and `tools/difftest.py`: 7 test programs (2 of them also built with
  LSE, armv8.1-a) x 5 optimization levels x 3 build modes (lifted with no misses allowed; interpreter
  only; symbols stripped, then rebuilt from the miss log with no misses left), 135/135 matching
  qemu-aarch64 (stdout and exit code). Jump tables enabled.

## Next: 0.2.0 (AArch64 front end complete for user code)

1. ~~Jump tables~~ (done).
2. ~~Runtime fallback for code discovery missed~~ (done).
3. ~~Exclusives, acquire/release, LSE atomics; threads in the test pack~~ (done).
4. SIMD and floating point (GIR vector and FP types with explicit FP mode).
5. ABI-aware state sync: flags dead at calls and returns, AAPCS64 callee-saved registers trusted.

## Then

0.3.0, the `ps4` target for the CPU core (platform layer split, Orbis implementation, test programs
passing on PS4 hardware), then 0.4.0, the `switch1` OS layer on `linux-x64` and `ps4`
([roadmap.md](roadmap.md#milestones)).
