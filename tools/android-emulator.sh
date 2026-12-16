#!/bin/sh
# Creates and boots the x86_64 Android emulator that tools/difftest.py --target android-x64-apk
# runs on. The AVD is headless (-no-window -no-audio) with software GPU rendering.
#
#   tools/android-emulator.sh create   make the AVD (THESEUS_AVD, default theseus_x86_64_api34)
#   tools/android-emulator.sh start    create it if missing, boot it, wait until it is ready
#   tools/android-emulator.sh stop     power the emulator off
#
# Needs the SDK in ANDROID_HOME (or ANDROID_SDK_ROOT, or ~/Android/Sdk) with the emulator,
# platform-tools, cmdline-tools and the system image android-34 google_apis x86_64.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
AVD="${THESEUS_AVD:-theseus_x86_64_api34}"
IMAGE="system-images;android-34;google_apis;x86_64"
EMU="$SDK/emulator/emulator"
ADB="$SDK/platform-tools/adb"
AVDMANAGER="$SDK/cmdline-tools/latest/bin/avdmanager"
SDKMANAGER="$SDK/cmdline-tools/latest/bin/sdkmanager"
LOG="$ROOT/build/android-emulator.log"

create() {
    if ! "$SDKMANAGER" --list_installed 2>/dev/null | grep -q "system-images;android-34;google_apis;x86_64"; then
        yes | "$SDKMANAGER" --licenses >/dev/null 2>&1 || true
        "$SDKMANAGER" --install "$IMAGE"
    fi
    echo no | "$AVDMANAGER" create avd --force -n "$AVD" -k "$IMAGE" -d pixel_7
}

start() {
    if ! "$EMU" -list-avds | grep -qx "$AVD"; then
        create
    fi
    mkdir -p "$ROOT/build"
    "$ADB" start-server >/dev/null
    if ! "$ADB" devices | grep -q '^emulator-.*[[:space:]]device$'; then
        nohup "$EMU" -avd "$AVD" -no-window -no-audio -no-boot-anim -no-snapshot-save \
            -gpu swiftshader_indirect >"$LOG" 2>&1 &
    fi
    "$ADB" wait-for-device
    until [ "$("$ADB" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ]; do
        sleep 2
    done
    echo "emulator ready: $AVD ($("$ADB" shell getprop ro.product.cpu.abi | tr -d '\r'))"
}

stop() {
    "$ADB" emu kill
}

case "${1:-start}" in
    create) create ;;
    start) start ;;
    stop) stop ;;
    *) echo "usage: $0 create|start|stop" >&2; exit 2 ;;
esac
