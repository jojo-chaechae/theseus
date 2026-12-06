# Contributing

## Before you start

- Read [README.md](README.md), [docs/architecture.md](docs/architecture.md) for the design,
  [docs/roadmap.md](docs/roadmap.md) for what comes next and [docs/status.md](docs/status.md) for
  what works now.
- The rules for code, tests, docs and commits: [docs/dev/conventions.md](docs/dev/conventions.md).
- Known limitations: [docs/dev/debt.md](docs/dev/debt.md). Picking one off the list is a good start.

## Setup

Rust (stable), clang and lld with the AArch64 target, qemu-aarch64 (user mode), Python 3.

    git config core.hooksPath tools/hooks   # content guard and rustfmt before each commit
    cp local.example.toml local.toml        # only if you test with your own dumps
    tools/check.sh                          # everything CI runs

## A change is ready when

- `tools/check.sh` passes.
- New behaviour has a test (a difftest for front-end features), a bug fix has a test that failed before.
- `docs/status.md`, `docs/dev/debt.md` and `CHANGELOG.md` (`## Unreleased`) are updated where the
  change affects them.
- It respects the boundaries in the conventions: no platform in the core, no game outside a game pack.

## Testing games

Use only games you own, dumped from your own console. Never commit, upload or attach anything
derived from a game: dumps, keys, extracted files, lifted code, shader caches. Screenshots in bug
reports are fine when cropped to what shows the problem. Do not ask for or share games or keys.

## Community-tested targets

linux-arm64, windows-arm64, android-x64, macOS and iOS are Tier 3 targets
([roadmap](docs/roadmap.md#targets)): reports and fixes from people who have the hardware are
especially welcome.
