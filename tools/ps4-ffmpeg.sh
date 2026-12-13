#!/bin/sh
# Builds FFmpeg's VP9 decoder for the console, as static libraries that `theseus build --target ps4`
# links when THESEUS_PS4_FFMPEG names the install folder this prints. Switch movies are VP9; the
# switch1 runtime (packs/source/switch1/runtime/video.c) decodes them with libavcodec.
#
#   tools/ps4-ffmpeg.sh [folder]     (default: ~/.cache/theseus/ps4-ffmpeg)
#
# Needs OO_PS4_TOOLCHAIN, clang and LLVM's binutils, curl and gpg; nasm is built here when it is
# not installed. The version is the one the host's libavcodec headers are from, so that the
# runtime's C sees the same structures on both targets.
set -e
VERSION=9.1
NASM=3.02
DIR=${1:-$HOME/.cache/theseus/ps4-ffmpeg}
TC=${OO_PS4_TOOLCHAIN:?set OO_PS4_TOOLCHAIN to the OpenOrbis PS4 toolchain}
KEY=FCF986EA15E6E293A5644F10B4322F04D67658D8 # FFmpeg release signing key
mkdir -p "$DIR/src" "$DIR/build" "$DIR/tmp"
export TMPDIR="$DIR/tmp"
cd "$DIR/src"

if [ ! -f ffmpeg-$VERSION.tar.xz ]; then
    curl -sSfLO https://ffmpeg.org/releases/ffmpeg-$VERSION.tar.xz
    curl -sSfLO https://ffmpeg.org/releases/ffmpeg-$VERSION.tar.xz.asc
fi
gpg --list-keys $KEY >/dev/null 2>&1 || gpg --keyserver hkps://keyserver.ubuntu.com --recv-keys $KEY
gpg --verify ffmpeg-$VERSION.tar.xz.asc ffmpeg-$VERSION.tar.xz

if ! command -v nasm >/dev/null; then
    if [ ! -x "$DIR/nasm/bin/nasm" ]; then
        [ -f nasm-$NASM.tar.xz ] || curl -sSfLO https://www.nasm.us/pub/nasm/releasebuilds/$NASM/nasm-$NASM.tar.xz
        rm -rf "$DIR/build/nasm-$NASM"
        tar xf nasm-$NASM.tar.xz -C "$DIR/build"
        (cd "$DIR/build/nasm-$NASM" && ./configure --prefix="$DIR/nasm" >/dev/null && make -j"$(nproc)" >/dev/null && make install >/dev/null)
    fi
    PATH="$DIR/nasm/bin:$PATH"
fi

# configure links its test programs as the console's applications are linked; the PAL's
# __libc_start_main, which OpenOrbis's crt1 calls, is a stand-in here.
printf 'int __libc_start_main(void) { return 0; }\n' >"$DIR/build/start.c"
clang --target=x86_64-pc-freebsd12-elf -fPIC -c "$DIR/build/start.c" -o "$DIR/build/start.o"

SRC="$DIR/build/ffmpeg-$VERSION"
rm -rf "$SRC" "$DIR/out"
tar xf ffmpeg-$VERSION.tar.xz -C "$DIR/build"
cd "$SRC"
./configure --prefix="$DIR/out" --enable-cross-compile --arch=x86_64 --cpu=btver2 --target-os=freebsd \
    --cc=clang --ar=llvm-ar --ranlib=llvm-ranlib --nm=llvm-nm --strip=llvm-strip \
    --extra-cflags="--target=x86_64-pc-freebsd12-elf -fPIC -fno-stack-protector -isystem $TC/include --sysroot=$TC" \
    --extra-ldflags="--target=x86_64-pc-freebsd12-elf -nostdlib -fuse-ld=lld -Wl,-pie,--no-dynamic-linker,-e,_start $TC/lib/crt1.o $TC/lib/crtlib.o $DIR/build/start.o -L$TC/lib" \
    --extra-libs="-lkernel -lSceLibcInternal $TC/lib/libclang_rt.builtins-x86_64.a" \
    --enable-static --disable-shared --enable-pic --disable-programs --disable-doc --disable-debug \
    --disable-everything --disable-autodetect --disable-network --enable-pthreads \
    --disable-avdevice --disable-avformat --disable-avfilter --disable-swscale --disable-swresample \
    --enable-decoder=vp9 --enable-parser=vp9 >"$DIR/configure.log"
# libkernel has sysctl, but OpenOrbis has no sys/sysctl.h; the CPU count comes from sysconf.
sed -i 's/^#define HAVE_SYSCTL 1$/#define HAVE_SYSCTL 0/' config.h
make -j"$(nproc)" >"$DIR/make.log"
make install >>"$DIR/make.log"
# The console's ELF loader sets up no thread-local storage.
if llvm-readelf -S "$DIR/out/lib/libavcodec.a" "$DIR/out/lib/libavutil.a" | grep -qE '\.t(bss|data)'; then
    echo "ps4-ffmpeg: the libraries use thread-local storage, which the console's ELF loader lacks" >&2
    exit 1
fi
echo "THESEUS_PS4_FFMPEG=$DIR/out"
