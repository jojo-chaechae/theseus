#!/usr/bin/env python3
"""Differential test of the AArch64 front end.

Each test program in packs/source/a64-linux-test/tests is compiled for AArch64 at several
optimization levels, run under qemu-aarch64 (the reference), recompiled with `theseus build`, run
natively, and compared: stdout and exit code must match. Each program is built in three modes:

  lift    the normal build; the runtime must not have had to interpret anything
  interp  --interp-only: every guest function runs in the runtime's GIR interpreter
  strip   symbols stripped, so functions reached only through pointers are missed and
          interpreted; then rebuilt with --roots from the miss log, which must leave no misses

usage: tools/difftest.py [-k NAME] [-O LEVEL ...] [-m MODE ...] [-j JOBS]
"""

import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "packs/source/a64-linux-test/tests"
OUT = ROOT / "build/difftest"
CFLAGS = [
    "--target=aarch64-linux-gnu", "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-no-pie",
    "-mgeneral-regs-only", "-fno-stack-protector", "-fuse-ld=lld",
    "-Wl,--image-base=0x7100000000", "-Wl,-e,_start", "-Wl,--build-id=none", "-w",
]
LEVELS = ["-O0", "-O1", "-O2", "-O3", "-Os"]
MODES = ["lift", "interp", "strip"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


def misses(exe):
    log = pathlib.Path(f"{exe}.misses")
    return log.read_text().split() if log.exists() else []


def build_run(theseus, elf, exe, *opts):
    """Build and run; returns (error text or None, run result, interpreted addresses)."""
    pathlib.Path(f"{exe}.misses").unlink(missing_ok=True)
    r = run([str(theseus), "build", str(elf), "-o", str(exe), *opts])
    if r.returncode:
        return r.stderr[-3000:], None, []
    got = run([str(exe)])
    return None, got, misses(exe)


def check_mode(theseus, mode, elf, out):
    """Returns (error text or None, run result, note)."""
    exe = out.with_suffix(f".{mode}.exe")
    if mode == "lift":
        err, got, m = build_run(theseus, elf, exe)
        if not err and m:
            err = f"interpreted {len(m)} functions discovery should have found: {m[:8]}"
        return err, got, ""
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
    roots = out.with_suffix(".roots")
    roots.write_text("".join(f"{a}\n" for a in m))
    err, again, m2 = build_run(theseus, stripped, exe, "--roots", str(roots))
    if err:
        return err, again, ""
    if m2:
        return f"rebuilt with --roots, still interpreted {m2[:8]}", again, ""
    if (again.stdout, again.returncode) != (got.stdout, got.returncode):
        return "the rebuild with --roots behaves differently from the interpreted build", again, ""
    return None, got, f"{len(m)} missed, 0 after --roots"


def test_one(theseus, src, lvl, modes):
    """Every mode of one program at one level; returns (output lines, passed, failed)."""
    name = f"{src.stem}{lvl}"
    elf = OUT / f"{name}.elf"
    r = run(["clang", *CFLAGS, lvl, str(src), str(TESTS / "lib.c"), str(TESTS / "start.S"), "-o", str(elf)])
    if r.returncode:
        return [f"BUILD-ERR {name}", r.stderr], 0, len(modes)
    ref = run(["qemu-aarch64", str(elf)])
    lines, passed, failed = [], 0, 0
    for mode in modes:
        err, got, note = check_mode(theseus, mode, elf, OUT / name)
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
    args = ap.parse_args()
    levels = ["-O" + l.lstrip("-O") for l in args.levels] if args.levels else LEVELS
    modes = args.modes or MODES

    r = run(["cargo", "build", "--release", "-q"], cwd=ROOT)
    if r.returncode:
        sys.exit(r.stderr)
    theseus = ROOT / "target/release/theseus"
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = [(src, lvl) for src in sorted(TESTS.glob("t_*.c")) if not args.k or args.k in src.stem for lvl in levels]
    passed = failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.j) as pool:
        futures = [pool.submit(test_one, theseus, src, lvl, modes) for src, lvl in jobs]
        for f in futures:
            lines, p, fl = f.result()
            print("\n".join(lines), flush=True)
            passed += p
            failed += fl
    print(f"\n{passed}/{passed + failed} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
