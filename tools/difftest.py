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

--build-only builds every program for the target without running anything (CI, which has no
console, checks the ps4 build this way).

usage: tools/difftest.py [-k NAME] [-O LEVEL ...] [-m MODE ...] [-j JOBS] [--target ps4|android-arm64]
                         [--build-only]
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


PS4 = None  # set by --target ps4, unless --build-only
TARGET = "linux-x64"
BUILD_ONLY = False


def misses(exe):
    if PS4:
        return PS4.misses(exe)
    log = pathlib.Path(f"{exe}.misses")
    return log.read_text().split() if log.exists() else []


def target_opts(exe):
    """The builder options that name the target (and, for ps4, where the program logs its misses)."""
    if PS4:
        return PS4.build_opts(exe)
    return [] if TARGET == "linux-x64" else ["--target", TARGET]


def execute(exe):
    """Runs a built program where its target runs it."""
    if PS4:
        return PS4.run(exe)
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
    exe = out.with_suffix(f".{mode}.exe")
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
        r = run([str(theseus), "build", str(elf), "-o", str(OUT / f"{name}.{mode}.exe"), *opts])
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
        "--target", choices=["linux-x64", "ps4", "android-arm64"], default="linux-x64",
        help="where the recompiled programs run (android-arm64: under qemu-aarch64)",
    )
    ap.add_argument("--ps4-jobs", type=int, default=4, help="programs running on the console at once (default: 4)")
    ap.add_argument("--build-only", action="store_true", help="build for the target, run nothing")
    args = ap.parse_args()
    levels = ["-O" + l.lstrip("-O") for l in args.levels] if args.levels else LEVELS
    modes = args.modes or MODES

    r = run(["cargo", "build", "--release", "-q"], cwd=ROOT)
    if r.returncode:
        sys.exit(r.stderr)
    global PS4, TARGET, BUILD_ONLY
    TARGET, BUILD_ONLY = args.target, args.build_only
    if args.target == "ps4" and not BUILD_ONLY:
        PS4 = Ps4(args.ps4_jobs)
    rtlib = {"ps4": "tools/ps4-rtlib.sh", "android-arm64": "tools/android-rtlib.sh"}.get(args.target)
    if rtlib:
        r = subprocess.run([str(ROOT / rtlib), "-q"], capture_output=True, text=True)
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
