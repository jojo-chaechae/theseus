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
mkdir -p target/ps4-tools
clang -O2 -ffunction-sections -fdata-sections -Iruntime/include tools/test_video_queue.c -Wl,--gc-sections -o target/ps4-tools/test-video-queue
target/ps4-tools/test-video-queue

step "PS4 application heap"
# Keep the PAL libc replacements local to the test object.
mkdir -p target/ps4-tools
clang -O2 -ffreestanding -ffunction-sections -Iruntime/include -c tools/ps4/test_heap.c -o target/ps4-tools/test-heap.o
llvm-objcopy --keep-global-symbol=main target/ps4-tools/test-heap.o
clang -Wl,--gc-sections target/ps4-tools/test-heap.o -o target/ps4-tools/test-heap
target/ps4-tools/test-heap

step "Stereo mixer"
clang -O2 -Wall -Wextra -Werror tools/ps4/test_pcm.c -o target/ps4-tools/test-pcm

step "Fused multiply-add without FMA"
clang -O2 -mfma -Wall -Wextra -Werror tools/ps4/test_fmaf.c -lm -o target/ps4-tools/test-fmaf
target/ps4-tools/test-fmaf
target/ps4-tools/test-pcm

step "PS4 runner tests"
python3 -B tools/test_ps4_data.py
python3 -B tools/test_ps4_shaders.py
python3 -B tools/test_ps4_pkg.py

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
