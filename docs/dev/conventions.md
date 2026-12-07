# Conventions

Project-wide rules for code, tests, docs and commits. [AGENTS.md](../../AGENTS.md) and
[CONTRIBUTING.md](../../CONTRIBUTING.md) point here.

## Boundaries

- **The core knows no platform and no game.** `crates/gir`, `crates/llvm` and the core of
  `runtime/` name no console, no game, no title ID and no game address. CPU front ends
  (`crates/a64`, later `crates/x64`) know an ISA, not a platform.
- **Source platform packs** (`packs/source/<name>/`) know a platform (its OS, graphics API, formats)
  and never name a game.
- **Game packs** hold everything about one game. Nothing game-specific goes anywhere else.
- **Target packs** know a host OS and CPU; nothing above the platform layer tests which host it is
  on.
- A feature that has no natural home under these rules is not bolted on: write down the refactor it
  needs and raise it first.

## Correctness

- **Do exactly the right thing or fail loudly.** A function either implements its behaviour or
  traps / exits with an error naming the cause and the guest pc. Returning a plausible default is
  a silent stub; if one is unavoidable, it is listed in [debt.md](debt.md) with `[silent-stub]`.
- Guest semantics come from the specification (the Arm ARM for AArch64), not from what a compiler
  happens to emit. Where a shortcut is taken, the debt list says so.
- No undefined behaviour in generated LLVM IR: shift amounts are masked, division is guarded,
  every block is terminated.

## Tests

- Every front-end feature lands with a difftest that reaches it at every optimization level.
- Every bug fix lands with a test that failed before it.
- `tools/check.sh` passes before every commit that changes code; CI runs the same script.
- Tests never need a game. Tests that use a real dump read its location from `local.toml`, are
  skipped when it is absent, and never write anything derived from the game into the repository.

## Rust

- Edition 2024, `rustfmt.toml` (width 120), clippy clean with `-D warnings`.
- Library crates return errors for bad input (images, packs, user options); `panic!`/`assert!` are
  for internal invariants only (a lifter producing ill-typed GIR is a bug, a malformed ELF is an
  error).
- No new dependencies without a reason in the commit message; prefer the standard library.
- Comments say why, or what a non-obvious piece of guest behaviour is. Module docs (`//!`) say
  what the module is for.

## C (runtime)

- C11 with GNU extensions, compiled by clang. Four-space indentation, `snake_case`, `th_`/`rt_`
  prefixes for runtime symbols, `plat_` for the source pack hooks.
- The context layout and every `rt_*` entry point are part of the runtime ABI: a change bumps
  `THESEUS_ABI_VERSION` in `rt.h` and `gir::abi::ABI_VERSION` together; the context layout is
  mirrored in `crates/gir/src/abi.rs` (`Ctx`, checked by its unit test).

## Docs

- Plain, specific sentences. Say what something does and where it is (`path/file.rs`), not how
  good it is.
- `docs/status.md` describes what works now; `docs/roadmap.md` what comes next; `docs/dev/debt.md`
  what is known to be missing or wrong. Keep them true in the same commit as the change.
- User-visible changes get a line under `## Unreleased` in `CHANGELOG.md`.

## Commits and versions

- One logical change per commit. Summary line in the imperative or as a noun phrase, at most 72
  characters; the body says why and what it affects. No emoji, no tool-attribution trailers.
- Versions follow [roadmap.md](../roadmap.md): a minor version per milestone before 1.0, a git tag
  `vX.Y.Z` per release, and the `CHANGELOG.md` section moved from `Unreleased` to the version.

## Legal

- Never commit anything derived from a game, a console's firmware or keys, or a decryption tool.
  `tools/check_content.py` enforces part of this; the rule applies beyond what it catches.
- Code from other projects only under a license compatible with GPL-3.0-or-later, recorded in
  [THIRD_PARTY.md](../../THIRD_PARTY.md) with its source and commit. GPL-2.0-only projects (AnyPS5)
  are references, never copied from.
