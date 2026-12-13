#!/bin/sh
# Builds the runtime's Rust half for --target ps4: crates/rt, and switch1's (without SDL and
# Vulkan), into target/x86_64-theseus-ps4/release/, where `theseus build --target ps4` looks.
# Needs a nightly toolchain with rust-src: the standard library is built for the console's
# FreeBSD-based ABI (tools/ps4/x86_64-theseus-ps4.json), without ELF TLS, which the console's ELF
# loader does not set up.
set -e
cd "$(dirname "$0")/.."
exec cargo +nightly build --release -p theseus-rt -p theseus-switch1-rt --no-default-features -Z build-std=std,panic_abort -Z json-target-spec \
    --target tools/ps4/x86_64-theseus-ps4.json "$@"
