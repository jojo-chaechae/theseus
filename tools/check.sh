#!/usr/bin/env bash
# Everything CI runs, in the same order. Run before every commit that changes code.
#   tools/check.sh          all checks
#   tools/check.sh --quick  skip the differential tests
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n== %s\n' "$*"; }

step "content guard"
python3 tools/check_content.py

step "format"
cargo fmt --all --check

step "clippy"
cargo clippy --release --all-targets --quiet -- -D warnings
# The switch1 runtime without SDL and Vulkan, as for ps4.
cargo clippy --release --quiet -p theseus-switch1-rt --no-default-features -- -D warnings

step "unit tests"
cargo test --release --quiet

step "PS4 runner tests"
python3 -B tools/test_ps4_data.py

step "NVN adapter tests"
packs/source/switch1/tests/nvn.sh

if [[ "${1:-}" != "--quick" ]]; then
    step "differential tests (qemu-aarch64)"
    python3 tools/difftest.py
fi
printf '\nall checks passed\n'
