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
# The switch1 runtime without SDL and Vulkan (the portable presenter).
cargo clippy --release --quiet -p theseus-switch1-rt --no-default-features -- -D warnings

# The linked Vulkan renderer uses platform devices without SDL.
cargo clippy --release --quiet -p theseus-switch1-rt --no-default-features --features renderer -- -D warnings

step "unit tests"
cargo test --release --quiet

step "Indirect call lookup"
mkdir -p target/runtime-tests
clang -O2 -ffunction-sections -fdata-sections -Iruntime/include -DTHESEUS_PAL_POSIX -Dmain=theseus_runtime_main \
    -c runtime/rt.c -o target/runtime-tests/rt.o
clang -O2 -ffunction-sections -fdata-sections -Iruntime/include -DTHESEUS_PAL_POSIX -pthread \
    runtime/tests/test_lookup.c runtime/pal/posix.c target/runtime-tests/rt.o -Wl,--gc-sections -o target/runtime-tests/lookup
target/runtime-tests/lookup

step "Video frame queue"
mkdir -p target/test-tools
clang -O2 -ffunction-sections -fdata-sections -Iruntime/include tools/test_video_queue.c -Wl,--gc-sections -o target/test-tools/test-video-queue
target/test-tools/test-video-queue

step "NVN adapter tests"
packs/source/switch1/tests/nvn.sh
packs/source/switch1/tests/nvdrv-tls.sh

step "VI pacing tests"
packs/source/switch1/tests/vi_pacing.sh

if [[ "${1:-}" != "--quick" ]]; then
    step "differential tests (qemu-aarch64)"
    python3 tools/difftest.py
fi
printf '\nall checks passed\n'
