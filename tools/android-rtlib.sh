#!/bin/sh
# Builds the runtime's Rust half for --target android-arm64: crates/rt for aarch64-linux-android,
# into target/aarch64-linux-android/release/, where `theseus build --target android-arm64` looks.
# Needs ANDROID_NDK_HOME: the NDK's clang is the linker cargo names for the triple. The standard
# library is the Rust toolchain's (rustup target add aarch64-linux-android).
set -e
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_HOME:?ANDROID_NDK_HOME must name the Android NDK}"
ndk_clang="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/clang"
if [ ! -x "$ndk_clang" ]; then
    echo "ANDROID_NDK_HOME=$ANDROID_NDK_HOME: no $ndk_clang" >&2
    exit 1
fi
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk_clang"
exec cargo build --release -p theseus-rt --target aarch64-linux-android "$@"
