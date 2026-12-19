#!/usr/bin/env bash
# Run the NVN adapter tests without lifted code or a GPU.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
flags=(-std=gnu11 -Wall -Wextra -Werror -pthread -I runtime/include -DTHESEUS_PAL_POSIX)
if [[ ${SANITIZE:-0} = 1 ]]; then flags+=(-fsanitize=address,undefined -fno-sanitize-recover=all); fi
pack=packs/source/switch1
clang "${flags[@]}" "$pack"/{tests/nvn,runtime/nvn_trace,runtime/nvn_gnm,runtime/nvn_resources,runtime/nvn_commands,runtime/vi_pacing}.c runtime/pal/posix.c -o "$dir/nvn"
clang "${flags[@]}" "$pack"/tests/nvn_resources.c -o "$dir/resources"
clang "${flags[@]}" "$pack"/{tests/nvn_commands,runtime/nvn_ops,runtime/nvn_resources,runtime/nvn_commands,runtime/vi_pacing}.c runtime/pal/posix.c -o "$dir/commands"
"$dir/nvn"
"$dir/resources"
if ! "$dir/commands" 2>"$dir/log" || ! grep -q 'recording incomplete before nvnCommandBufferBindProgram' "$dir/log"; then
    cat "$dir/log" >&2
    exit 1
fi
