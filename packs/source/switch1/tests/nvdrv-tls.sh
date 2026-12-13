#!/usr/bin/env bash
# The ioctl scratch buffer used to add 64 KiB of static TLS to every thread.
# Keep the driver's TLS within one 16 KiB host page (docs/dev/ps4.md).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
obj=$(mktemp)
trap 'rm -f "$obj"' EXIT
clang -std=gnu11 -pthread -I runtime/include -DTHESEUS_PAL_POSIX -c packs/source/switch1/runtime/srv_nvdrv.c -o "$obj"
bytes=$(llvm-size -A "$obj" | awk '$1 ~ /^\.t(bss|data)(\.|$)/ { n += $2 } END { print n+0 }')
if (( bytes > 16384 )); then
    echo "nvdrv: $bytes bytes of static thread-local storage exceeds one 16 KiB page" >&2
    exit 1
fi
