#!/bin/sh
# Builds the runtime's Rust half for the android targets: crates/rt for aarch64-linux-android (the
# default, or `arm64`) or x86_64-linux-android (`x64`), into target/<triple>/release/, where
# `theseus build --target android-...` looks. Other arguments go to cargo.
# Needs ANDROID_NDK_HOME: the NDK's clang is the linker cargo names for the triple. The standard
# library is the Rust toolchain's (rustup target add aarch64-linux-android x86_64-linux-android).
set -e
cd "$(dirname "$0")/.."
case "${1:-}" in
    x64) triple=x86_64-linux-android; shift ;;
    arm64) triple=aarch64-linux-android; shift ;;
    *) triple=aarch64-linux-android ;;
esac
: "${ANDROID_NDK_HOME:?ANDROID_NDK_HOME must name the Android NDK}"
ndk_clang="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/clang"
if [ ! -x "$ndk_clang" ]; then
    echo "ANDROID_NDK_HOME=$ANDROID_NDK_HOME: no $ndk_clang" >&2
    exit 1
fi
var=$(echo "$triple" | tr 'a-z-' 'A-Z_')
export "CARGO_TARGET_${var}_LINKER=$ndk_clang"
exec cargo build --release -p theseus-rt --target "$triple" "$@"
