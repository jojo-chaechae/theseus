#!/usr/bin/env bash
# Build a PS4 application renderer against a local vulkan-ps4 checkout with
# precompiled shader and dynamic rendering support. See docs/dev/ps4.md.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:-"$HOME/.cache/theseus/gnm-dev"}
root=$(realpath "$root")
tc=${OO_PS4_TOOLCHAIN:?set OO_PS4_TOOLCHAIN to the OpenOrbis toolchain}
driver="$root/vulkan-ps4"
out="$root/out"
for input in "$driver/src/vk_ps4_command.c" "$root/opengnm/libopengnm.a" "$root/vkh/vulkan/vulkan.h"; do
    if [[ ! -f "$input" ]]; then
        echo "ps4-vulkan: missing $input" >&2
        exit 1
    fi
done
if ! grep -q vk_ps4_CmdBeginRendering "$driver/src/vk_ps4_command.c"; then
    echo "ps4-vulkan: this driver lacks dynamic rendering" >&2
    exit 1
fi
mkdir -p "$out"
build=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
for src in "$driver"/src/vk_ps4_*.c; do
    clang --target=x86_64-pc-freebsd12-elf -march=btver2 -fPIC -fno-stack-protector -O2 -std=c11 \
        -DORBIS -D__ORBIS__ -D__PS4__ -DVK_USE_PLATFORM_PS4 \
        -I"$driver/include" -I"$root/vkh" -I"$root/opengnm/include" \
        -isystem "$tc/include" -isystem "$tc/include/orbis" --sysroot="$tc" \
        -c "$src" -o "$build/$(basename "$src" .c).o"
done
llvm-ar rcs "$build/libvulkan-ps4.a" "$build"/*.o
# Keep the regular runtime in target/ available for payloads and CPU builds.
tools/ps4-rtlib.sh --features renderer --target-dir "$root/target"
cp "$root/target/x86_64-theseus-ps4/release/libtheseus_switch1_rt.a" "$root/opengnm/libopengnm.a" "$build/"
mv "$build"/*.a "$out/"
rm -rf "$out/include"
cp -r "$root/opengnm/include" "$out/include"
echo "Use THESEUS_PS4_VULKAN=$out with theseus build --target ps4-pkg"
