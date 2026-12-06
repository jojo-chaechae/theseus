# Agent instructions

Rules for AI coding agents working in this repository. Humans: see CONTRIBUTING.md.

## Read first

1. `README.md`, then `docs/status.md` (what works) and `docs/roadmap.md` (what is next).
2. `docs/dev/conventions.md`: the rules. They apply to you in full.
3. `docs/dev/debt.md` before touching an area: the known gaps there.
4. `docs/architecture.md` for the design, `docs/study.md` for the projects it learns from.

## Hard rules

- **No game data in the repository, ever**: no dumps, extracted files, keys, lifted code, shader
  caches, title-specific binary data. `tools/check_content.py` runs before each commit; it is a
  floor, not the rule.
- **Dumps and keys are read in place.** Their locations are in `local.toml` (git-ignored). Never
  copy them, never print key contents, never put their paths into committed files.
- **License**: copy code only from GPL-3.0-compatible sources and record it in `THIRD_PARTY.md`.
  AnyPS5 is GPL-2.0-only: read it, never copy from it.
- **Boundaries**: no platform names in the core (`crates/gir`, `crates/llvm`, core `runtime/`), no
  game names outside game packs. If a change has no clean home, stop and propose the refactor.
- **Fail loudly**: no silent stubs; if one is unavoidable it goes into `docs/dev/debt.md`.

## Workflow

- Run `tools/check.sh` (or `--quick` while iterating) before committing code. Do not claim
  something works without having run the check that shows it.
- Commit at logical points, one change per commit, message per the conventions (no emoji, no
  tool-attribution trailers). Do not push or tag unless asked.
- Keep `docs/status.md`, `docs/dev/debt.md` and `CHANGELOG.md` true in the same commit.
- Reverse-engineering findings (addresses, structures, behaviour of a game or platform) are written
  down where the code that uses them lives (the pack's docs), never only in a chat.
