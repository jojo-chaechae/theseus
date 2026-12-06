# Technical debt

Every known limitation, shortcut, silent stub and test gap, in one place. The idea is borrowed from
AnyPS5's `TechnicalDebt.md`.

## Rules

- A change that adds a limitation, a shortcut, a stub or an untested path adds an entry here in the
  same commit. A change that removes one deletes its entry in the same commit.
- One entry per item, at most 600 characters: what is missing or wrong, where (a link to the
  file), and what it breaks. Labels at the end in brackets: `[correctness]`, `[perf]`, `[test-gap]`,
  `[portability]`, `[silent-stub]`, `[builder]`, `[docs]`.
- The project rule is that every function either does exactly what it is supposed to or fails
  loudly (a trap or a fatal error naming the cause). Anything that does neither is a **silent stub**
  and is listed under its section with the `[silent-stub]` label.
- Entries are facts about the code, not plans. Plans go in [../roadmap.md](../roadmap.md) and
  [../status.md](../status.md).

## CPU front end (AArch64)

- SIMD/FP, exclusives (LDXR/STXR), acquire/release loads and stores, LSE atomics, DC/IC cache
  maintenance and SYS instructions decode as unknown and trap when reached
  ([decode.rs](../../crates/a64/src/decode.rs)). [correctness]
- Jump tables are resolved only when the `br` target is computable from the function's own code
  with a constant compare-and-branch bound on the index (`b.hi`/`b.ls`/`b.hs`/`b.lo`). Other
  computed branches (bounds from `and` masks, tables built at run time, `br` through a register
  loaded from memory the function did not compute) stay unresolved and fail in `rt_lookup` unless
  they target a function start ([jumptab.rs](../../crates/a64/src/jumptab.rs)). [correctness]
- Jump table tests come from clang only; GCC's table shapes (`ldrb` + `adr` + `add .., sxtb #2`)
  are handled by the same evaluator but untested. [test-gap]
- `RET` returns through the host's return, assuming the guest returns to its caller. Code that
  changes LR to return elsewhere (longjmp-style unwinding, coroutines, hand-written trampolines)
  is not supported ([llvm/lib.rs](../../crates/llvm/src/lib.rs)). [correctness]
- Pointer-authentication branches (`BRAA`, `RETAA`, ...) and hints (`PACIASP`, `AUTIASP`) are the
  identity: authentication never fails ([decode.rs](../../crates/a64/src/decode.rs)). [silent-stub]
- The decoder is hand-written and checked only by a few unit tests and the difftests; it is not
  cross-checked against an instruction specification or llvm-mc over the encoding space. [test-gap]

## GIR and code generation

- Every guest location a function uses is written back to the context and reloaded around every
  call, SVC and exit, flags included; AAPCS64 (flags dead at calls, callee-saved registers) is not
  used ([llvm/lib.rs](../../crates/llvm/src/lib.rs)). [perf]
- Flags come from AddWithCarry in 128-bit (64-bit ops) arithmetic, left to LLVM to simplify; the
  generated code still computes flags nobody reads before a call. [perf]
- Guest calls are host calls: guest recursion depth is bounded by the host stack (8 MiB main thread
  default), not the guest stack. [correctness]

## Runtime

- POSIX only (`mmap`, `MAP_FIXED_NOREPLACE`, `clock_gettime`): no Windows platform layer yet
  ([rt.c](../../runtime/rt.c)). [portability]
- One guest thread: the context is a static in `main`; nothing is thread-safe
  ([rt.c](../../runtime/rt.c)). [correctness]
- No fallback for code discovery missed: a lookup miss is fatal ([rt.c](../../runtime/rt.c)
  `rt_lookup`). [correctness]
- Guest segments are mapped read-write regardless of their ELF flags; guest code is never
  executed, but guest writes to read-only data are not caught ([rt.c](../../runtime/rt.c)). [correctness]
- `FPCR`/`FPSR` reads return 0 and writes are ignored; `CTR_EL0` and `DCZID_EL0` return fixed
  values ([rt.c](../../runtime/rt.c) `rt_sysread`). [silent-stub]
- The guest stack is a fixed 8 MiB mapping. [correctness]

## Source pack: a64-linux-test

- Syscalls: `write`, `exit`, `exit_group` only; anything else is fatal
  ([linux.c](../../packs/source/a64-linux-test/runtime/linux.c)). [correctness]
- The initial stack has argc 0, no argv, no environment and no auxv entries. [correctness]

## Builder

- The builder finds the runtime and the pack's runtime through `CARGO_MANIFEST_DIR`: it only works
  from a source checkout, not as an installed tool ([main.rs](../../crates/cli/src/main.rs)). [builder]
- Discovery traverses every function to a fixed point, then the lift traverses each again, and
  `build` runs discovery a third time for the unsupported-instruction count. [builder] [perf]
- Only ELF64 AArch64 images are read; the source platform pack is chosen implicitly
  ([main.rs](../../crates/cli/src/main.rs)). [builder]

## Tests and CI

- Difftests compare stdout and the exit code only, not the register state or memory at exit
  ([difftest.py](../../tools/difftest.py)). [test-gap]
- CI runs only on linux-x64; windows-x64 waits for the runtime's Windows platform layer
  ([ci.yml](../../.github/workflows/ci.yml)). [test-gap]
- The repository has no remote yet, so CI has not run outside a local `tools/check.sh`. [test-gap]
