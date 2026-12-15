#!/usr/bin/env bash
# Run the synthetic VI frame-pacing statistics tests without lifted code or a GPU.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
flags=(-std=gnu11 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -pthread -I runtime/include -DTHESEUS_PAL_POSIX)
if [[ ${SANITIZE:-0} = 1 ]]; then flags+=(-fsanitize=address,undefined -fno-sanitize-recover=all); fi
clang "${flags[@]}" packs/source/switch1/tests/vi_pacing.c packs/source/switch1/runtime/vi_pacing.c \
    -Wl,--gc-sections -o "$dir/vi_pacing"
"$dir/vi_pacing"
