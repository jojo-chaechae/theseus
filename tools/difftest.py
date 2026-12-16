#!/usr/bin/env python3
"""Differential test of the AArch64 front end.

Each test program in packs/source/a64-linux-test/tests is compiled for AArch64 at several
optimization levels, run under qemu-aarch64 (the reference), recompiled with `theseus build`, run
natively, and compared: stdout and exit code must match. Each program is built in three modes:

  lift    the normal build; the runtime must not have had to interpret anything
  interp  --interp-only: every guest function runs in the runtime's GIR interpreter
  strip   symbols stripped, so functions reached only through pointers are missed and
          interpreted; then rebuilt with --roots from the miss log, which must leave no misses

Directives in a test's source:
  // difftest-variant: SUFFIX FLAGS...   also build the program with these compiler flags
  // difftest-expect-misses              the lift build may interpret code (e.g. a cloned thread's
                                         first instruction); its rebuild from the log may not

With --target ps4 the recompiled programs are built as PS4 payloads and run on the console named in
local.toml ([consoles.ps4], see docs/dev/ps4.md): each is sent to its ELF loader, its output comes
back over the same connection, and its miss log is read over FTP. qemu stays the reference. This
needs OO_PS4_TOOLCHAIN and builds the runtime library for the console (tools/ps4-rtlib.sh).

With --target android-arm64 the programs are built as static Android executables (bionic, API 30,
from the NDK in ANDROID_NDK_HOME; the runtime's Rust half from tools/android-rtlib.sh) and run under
qemu-aarch64 in user mode, which needs no device. The output is compared with the same reference.

With --target android-x64-apk each program is built as an APK (the program is a shared library that
NativeActivity loads; runtime/pal/android_activity.c) and run on the x86_64 emulator or device that
adb reaches (ANDROID_SERIAL picks one when there are several; tools/android-emulator.sh starts one).
The APKs run one at a time: every program is the same package, so each run installs its APK,
launches it, and reads the exit code, stdout, stderr and miss log back through run-as (the APK is
debuggable). Needs ANDROID_NDK_HOME and the SDK's build-tools. qemu stays the reference.

--build-only builds every program for the target without running anything (CI, which has no
console or emulator, checks the ps4 and android builds this way).

usage: tools/difftest.py [-k NAME] [-O LEVEL ...] [-m MODE ...] [-j JOBS]
                         [--target linux-x64|ps4|android-arm64|android-x64-apk] [--build-only]
"""

import argparse
import concurrent.futures
import ftplib
import io
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "packs/source/a64-linux-test/tests"
OUT = ROOT / "build/difftest"
CFLAGS = [
    "--target=aarch64-linux-gnu", "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-no-pie",
    "-fno-stack-protector", "-fuse-ld=lld",
    "-Wl,--image-base=0x7100000000", "-Wl,-e,_start", "-Wl,--build-id=none", "-w",
    "-mno-outline-atomics", "-fno-math-errno",
]
LEVELS = ["-O0", "-O1", "-O2", "-O3", "-Os"]
MODES = ["lift", "interp", "strip"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


class Ps4:
    """Runs payloads on the PS4 in local.toml. The output arrives merged (stdout and stderr on one
    connection) and ends with the exit code the runtime's PAL reports there."""

    EXIT = b"\x1etheseus-exit "

    def __init__(self, jobs):
        try:
            with open(ROOT / "local.toml", "rb") as f:
                cfg = tomllib.load(f)["consoles"]["ps4"]
        except (OSError, KeyError) as e:
            sys.exit(f"--target ps4 needs [consoles.ps4] in local.toml (see local.example.toml): {e}")
        if not cfg.get("host"):
            sys.exit("local.toml: [consoles.ps4] host is empty")
        self.host, self.elf_port, self.ftp_port = cfg["host"], cfg["elf_port"], cfg["ftp_port"]
        self.work_dir = cfg["work_dir"]
        # Each payload starts as a new process on the console, which takes about 10 s.
        self.slots = threading.Semaphore(jobs)

    def build_opts(self, exe):
        return ["--target", "ps4", "--miss-log", f"{self.work_dir}/{exe.name}.misses"]

    def ftp(self, op):
        """op(connection), on a new connection; again on a timeout or a dropped connection, which
        the console's FTP server has under load."""
        for attempt in range(3):
            try:
                with ftplib.FTP() as f:
                    f.connect(self.host, self.ftp_port, timeout=30)
                    f.login()
                    return op(f)
            except (OSError, EOFError, ftplib.error_temp):
                if attempt == 2:
                    raise

    def clear_misses(self, exe):
        def op(f):
            try:
                f.delete(f"{self.work_dir}/{exe.name}.misses")
            except ftplib.error_perm:
                pass

        self.ftp(op)

    def misses(self, exe):
        def op(f):
            buf = io.BytesIO()
            try:
                f.retrbinary(f"RETR {self.work_dir}/{exe.name}.misses", buf.write)
            except ftplib.error_perm:
                return []
            return buf.getvalue().decode().split()

        return self.ftp(op)

    def run(self, exe):
        out = b""
        with self.slots, socket.create_connection((self.host, self.elf_port), timeout=120) as s:
            s.sendall(exe.read_bytes())
            s.shutdown(socket.SHUT_WR)
            try:
                while d := s.recv(65536):
                    out += d
            except TimeoutError:
                pass
        at = out.rfind(self.EXIT)
        if at < 0:
            err = "no exit code: the program crashed or hung (the console's kernel log has the report)"
            return subprocess.CompletedProcess([exe], -1, out.decode(errors="replace"), err)
        code = int(out[at + len(self.EXIT):].split()[0])
        return subprocess.CompletedProcess([exe], code, out[:at].decode(errors="replace"), "")


class Android:
    """Runs APKs on the emulator or device adb reaches. The output files and the miss log are in the
    app's files directory, which run-as reads; the exit code is written last, so its presence means
    the program finished and the other files are complete."""

    PACKAGE = "org.theseus.guest"
    TIMEOUT = 300  # seconds for one program; the programs themselves take well under a second

    def __init__(self):
        serial = os.environ.get("ANDROID_SERIAL")
        self.adb_cmd = ["adb"] + (["-s", serial] if serial else [])
        state = self.adb("get-state")
        if state.returncode or state.stdout.strip() != "device":
            sys.exit("--target android-x64-apk needs a running emulator or device "
                     f"(tools/android-emulator.sh start): {(state.stderr or state.stdout).strip()}")
        abi = self.adb("shell", "getprop", "ro.product.cpu.abi").stdout.strip()
        if abi != "x86_64":
            sys.exit(f"--target android-x64-apk needs an x86_64 device; this one is {abi or 'unknown'}")
        self.lock = threading.Lock()  # one program on the device at a time
        self.misses_by_exe = {}

    def adb(self, *args, timeout=120):
        return subprocess.run(self.adb_cmd + list(args), capture_output=True, text=True, timeout=timeout)

    def read(self, name):
        """The bytes of a file in the app's files directory; empty if it is not there. (exec-out does
        not carry the device's exit status, so a missing file is told apart by its empty output.)"""
        r = subprocess.run(self.adb_cmd + ["exec-out", "run-as", self.PACKAGE, "sh", "-c",
                                           f"cat files/{name} 2>/dev/null"], capture_output=True, timeout=120)
        return r.stdout

    def install(self, apk):
        """None, or the error text. An APK signed with another key cannot update the installed one."""
        r = self.adb("install", "-r", str(apk), timeout=600)
        if r.returncode and "INSTALL_FAILED_UPDATE_INCOMPATIBLE" in r.stdout + r.stderr:
            self.adb("uninstall", self.PACKAGE)
            r = self.adb("install", "-r", str(apk), timeout=600)
        if r.returncode == 0 and "Success" in r.stdout:
            return None
        return (r.stdout + r.stderr).strip() or "adb install failed"

    def wait_for_exit(self):
        """The exit file's bytes once the program has written it, or b"" if the process ended without
        one or the program is still running after TIMEOUT."""
        deadline, seen = time.monotonic() + self.TIMEOUT, False
        while True:
            data = self.read("exit")
            if data:
                return data
            if self.adb("shell", "pidof", self.PACKAGE).stdout.strip():
                seen = True
            elif seen:
                return self.read("exit")  # it may have written the file just before it ended
            if time.monotonic() > deadline:
                return b""
            time.sleep(0.25)

    def run(self, exe):
        with self.lock:
            err = self.install(exe)
            if err:
                self.misses_by_exe[str(exe)] = []
                return subprocess.CompletedProcess([exe], -1, "", f"install failed: {err}")
            self.adb("shell", "run-as", self.PACKAGE, "rm", "-f", *[
                f"files/{n}" for n in ("exit", "stdout", "stderr", f"{exe.name}.misses")])
            self.adb("shell", "am", "force-stop", self.PACKAGE)
            self.adb("logcat", "-c")
            launch = self.adb("shell", "am", "start", "-W", "-n", f"{self.PACKAGE}/android.app.NativeActivity")
            if "Status: ok" not in launch.stdout:
                self.misses_by_exe[str(exe)] = []
                return subprocess.CompletedProcess([exe], -1, "", f"launch failed: {launch.stdout + launch.stderr}")
            data = self.wait_for_exit()
            if not data:
                self.misses_by_exe[str(exe)] = []
                log = self.adb("logcat", "-d", "-t", "300", "-s", "theseus:V", "AndroidRuntime:E",
                               "DEBUG:E", "libc:E").stdout[-3000:]
                return subprocess.CompletedProcess(
                    [exe], -1, "", "no exit code: the program crashed or hung; logcat:\n" + log)
            out = self.read("stdout")
            err_out = self.read("stderr")
            self.misses_by_exe[str(exe)] = self.read(f"{exe.name}.misses").decode().split()
            return subprocess.CompletedProcess(
                [exe], int(data.split()[0]), out.decode(errors="replace"), err_out.decode(errors="replace"))

    def misses(self, exe):
        return self.misses_by_exe.pop(str(exe), [])


PS4 = None  # set by --target ps4, unless --build-only
ANDROID = None  # set by --target android-x64-apk, unless --build-only
TARGET = "linux-x64"
BUILD_ONLY = False


def misses(exe):
    if PS4:
        return PS4.misses(exe)
    if ANDROID:
        return ANDROID.misses(exe)
    log = pathlib.Path(f"{exe}.misses")
    return log.read_text().split() if log.exists() else []


def target_opts(exe):
    """The builder options that name the target (and where the program logs its misses)."""
    if PS4:
        return PS4.build_opts(exe)
    if TARGET.endswith("-apk"):
        return ["--target", TARGET, "--miss-log", f"{exe.name}.misses"]
    return [] if TARGET == "linux-x64" else ["--target", TARGET]


def exe_path(out, mode):
    return out.with_suffix(f".{mode}.{'apk' if TARGET.endswith('-apk') else 'exe'}")


def execute(exe):
    """Runs a built program where its target runs it."""
    if PS4:
        return PS4.run(exe)
    if ANDROID:
        return ANDROID.run(exe)
    if TARGET == "android-arm64":
        return run(["qemu-aarch64", str(exe)])
    return run([str(exe)])


def build_run(theseus, elf, exe, *opts):
    """Build and run; returns (error text or None, run result, interpreted addresses)."""
    pathlib.Path(f"{exe}.misses").unlink(missing_ok=True)
    if PS4:
        PS4.clear_misses(exe)
    r = run([str(theseus), "build", str(elf), "-o", str(exe), *opts, *target_opts(exe)])
    if r.returncode:
        return r.stderr[-3000:], None, []
    got = execute(exe)
    return None, got, misses(exe)


def directives(src):
    """(variants as [(suffix, flags)], expect_misses) from the test's source."""
    variants, expect = [("", [])], False
    for line in src.read_text().splitlines():
        line = line.strip()
        if line.startswith("// difftest-variant:"):
            suffix, *flags = line.split(":", 1)[1].split()
            variants.append((suffix, flags))
        elif line == "// difftest-expect-misses":
            expect = True
    return variants, expect


def rebuild_from_log(theseus, elf, exe, out, got, m):
    """Rebuild with the misses as --roots: nothing may be interpreted, and the output must match."""
    roots = out.with_suffix(".roots")
    roots.write_text("".join(f"{a}\n" for a in m))
    err, again, m2 = build_run(theseus, elf, exe, "--roots", str(roots))
    if err:
        return err, again, ""
    if m2:
        return f"rebuilt with --roots, still interpreted {m2[:8]}", again, ""
    if (again.stdout, again.returncode) != (got.stdout, got.returncode):
        return "the rebuild with --roots behaves differently from the interpreted build", again, ""
    return None, got, f"{len(m)} missed, 0 after --roots"


def check_mode(theseus, mode, elf, out, expect_misses):
    """Returns (error text or None, run result, note)."""
    exe = exe_path(out, mode)
    if mode == "lift":
        err, got, m = build_run(theseus, elf, exe)
        if err or not m:
            return err, got, ""
        if not expect_misses:
            return f"interpreted {len(m)} functions discovery should have found: {m[:8]}", got, ""
        return rebuild_from_log(theseus, elf, exe, out, got, m)
    if mode == "interp":
        err, got, m = build_run(theseus, elf, exe, "--interp-only")
        return err, got, f"{len(m)} interpreted"
    stripped = out.with_suffix(".stripped.elf")
    r = run(["llvm-strip", "--strip-all", str(elf), "-o", str(stripped)])
    if r.returncode:
        return r.stderr, None, ""
    err, got, m = build_run(theseus, stripped, exe)
    if err:
        return err, got, ""
    return rebuild_from_log(theseus, stripped, exe, out, got, m)


def build_only(theseus, elf, name, modes):
    """--build-only: each mode's first build (strip mode's of the unstripped program)."""
    lines, passed, failed = [], 0, 0
    for mode in modes:
        opts = ["--target", TARGET, *(["--interp-only"] if mode == "interp" else [])]
        r = run([str(theseus), "build", str(elf), "-o", str(OUT / f"{name}.{mode}.{'apk' if TARGET.endswith('-apk') else 'exe'}"), *opts])
        lines.append(f"{'BUILT' if not r.returncode else 'FAIL '}  {name} [{mode}]")
        if r.returncode:
            lines.append("  " + r.stderr[-3000:].strip().replace("\n", "\n  "))
            failed += 1
        else:
            passed += 1
    return lines, passed, failed


def test_one(theseus, src, variant, lvl, modes, expect_misses):
    """Every mode of one program at one level; returns (output lines, passed, failed)."""
    suffix, flags = variant
    name = f"{src.stem}{suffix}{lvl}"
    elf = OUT / f"{name}.elf"
    r = run(["clang", *CFLAGS, *flags, lvl, str(src), str(TESTS / "lib.c"), str(TESTS / "start.S"), "-o", str(elf)])
    if r.returncode:
        return [f"BUILD-ERR {name}", r.stderr], 0, len(modes)
    if BUILD_ONLY:
        return build_only(theseus, elf, name, modes)
    ref = run(["qemu-aarch64", str(elf)])
    lines, passed, failed = [], 0, 0
    for mode in modes:
        err, got, note = check_mode(theseus, mode, elf, OUT / name, expect_misses)
        ok = not err and got.stdout == ref.stdout and got.returncode == ref.returncode
        label = f"{name} [{mode}]"
        lines.append(f"{'PASS' if ok else 'FAIL'}  {label:28} (exit {ref.returncode}){'  ' + note if ok and note else ''}")
        if ok:
            passed += 1
            continue
        failed += 1
        if err:
            lines.append("  " + err.strip().replace("\n", "\n  "))
        if got is not None:
            lines.append(f"  expected: {ref.stdout.splitlines()[:6]} exit {ref.returncode}")
            lines.append(f"  got:      {got.stdout.splitlines()[:6]} exit {got.returncode} {got.stderr.strip()[-500:]}")
    return lines, passed, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", help="only tests whose name contains this")
    ap.add_argument("-O", dest="levels", action="append", help="optimization levels (default: all)")
    ap.add_argument("-m", dest="modes", action="append", choices=MODES, help="build modes (default: all)")
    ap.add_argument("-j", type=int, default=os.cpu_count() or 1, help="parallel jobs (default: CPU count)")
    ap.add_argument(
        "--target", choices=["linux-x64", "ps4", "android-arm64", "android-x64-apk"], default="linux-x64",
        help="where the recompiled programs run (android-arm64: under qemu-aarch64; "
             "android-x64-apk: as APKs on the x86_64 emulator or device)",
    )
    ap.add_argument("--ps4-jobs", type=int, default=4, help="programs running on the console at once (default: 4)")
    ap.add_argument("--build-only", action="store_true", help="build for the target, run nothing")
    args = ap.parse_args()
    levels = ["-O" + l.lstrip("-O") for l in args.levels] if args.levels else LEVELS
    modes = args.modes or MODES

    r = run(["cargo", "build", "--release", "-q"], cwd=ROOT)
    if r.returncode:
        sys.exit(r.stderr)
    global PS4, ANDROID, TARGET, BUILD_ONLY
    TARGET, BUILD_ONLY = args.target, args.build_only
    if args.target == "ps4" and not BUILD_ONLY:
        PS4 = Ps4(args.ps4_jobs)
    if args.target == "android-x64-apk" and not BUILD_ONLY:
        ANDROID = Android()
    rtlib = {
        "ps4": ["tools/ps4-rtlib.sh", "-q"],
        "android-arm64": ["tools/android-rtlib.sh", "arm64", "-q"],
        "android-x64-apk": ["tools/android-rtlib.sh", "x64", "-q"],
    }.get(args.target)
    if rtlib:
        r = subprocess.run([str(ROOT / rtlib[0]), *rtlib[1:]], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
    theseus = ROOT / "target/release/theseus"
    global OUT
    if TARGET != "linux-x64" or BUILD_ONLY:
        OUT = OUT / (TARGET + ("-build" if BUILD_ONLY else ""))
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = []
    for src in sorted(TESTS.glob("t_*.c")):
        if args.k and args.k not in src.stem:
            continue
        variants, expect = directives(src)
        jobs += [(src, v, lvl, expect) for v in variants for lvl in levels]
    passed = failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.j) as pool:
        futures = [pool.submit(test_one, theseus, src, v, lvl, modes, expect) for src, v, lvl, expect in jobs]
        for f in futures:
            lines, p, fl = f.result()
            print("\n".join(lines), flush=True)
            passed += p
            failed += fl
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
