#!/usr/bin/env python3
"""Differential test of the AArch64 front end.

Each test program in packs/source/a64-linux-test/tests is compiled for AArch64 at several
optimization levels, run under qemu-aarch64 (the reference), recompiled with `theseus build`, run
natively, and compared: stdout and exit code must match.

usage: tools/difftest.py [-k NAME] [-O LEVEL ...] [--keep]
"""

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "packs/source/a64-linux-test/tests"
OUT = ROOT / "build/difftest"
CFLAGS = [
    "--target=aarch64-linux-gnu", "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-no-pie",
    "-mgeneral-regs-only", "-fno-jump-tables", "-fno-stack-protector", "-fuse-ld=lld",
    "-Wl,--image-base=0x7100000000", "-Wl,-e,_start", "-Wl,--build-id=none", "-w",
]
LEVELS = ["-O0", "-O1", "-O2", "-O3", "-Os"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", help="only tests whose name contains this")
    ap.add_argument("-O", dest="levels", action="append", help="optimization levels (default: all)")
    ap.add_argument("--keep", action="store_true", help="keep going after a failure and print all")
    args = ap.parse_args()
    levels = ["-O" + l.lstrip("-O") for l in args.levels] if args.levels else LEVELS

    r = run(["cargo", "build", "--release", "-q"], cwd=ROOT)
    if r.returncode:
        sys.exit(r.stderr)
    theseus = ROOT / "target/release/theseus"
    OUT.mkdir(parents=True, exist_ok=True)

    failures = 0
    total = 0
    for src in sorted(TESTS.glob("t_*.c")):
        if args.k and args.k not in src.stem:
            continue
        for lvl in levels:
            total += 1
            name = f"{src.stem}{lvl}"
            elf = OUT / f"{name}.elf"
            exe = OUT / f"{name}.exe"
            r = run(["clang", *CFLAGS, lvl, str(src), str(TESTS / "lib.c"), str(TESTS / "start.S"), "-o", str(elf)])
            if r.returncode:
                print(f"BUILD-ERR {name}\n{r.stderr}")
                failures += 1
                continue
            ref = run(["qemu-aarch64", str(elf)])
            r = run([str(theseus), "build", str(elf), "-o", str(exe)])
            if r.returncode:
                print(f"LIFT-ERR  {name}\n{r.stderr[-3000:]}")
                failures += 1
                if not args.keep:
                    break
                continue
            got = run([str(exe)])
            ok = got.stdout == ref.stdout and got.returncode == ref.returncode
            print(f"{'PASS' if ok else 'FAIL'}      {name}  (exit {ref.returncode})")
            if not ok:
                failures += 1
                print("  expected:", ref.stdout.splitlines()[:6], "exit", ref.returncode)
                print("  got:     ", got.stdout.splitlines()[:6], "exit", got.returncode, got.stderr.strip()[-500:])
                if not args.keep:
                    break
    print(f"\n{total - failures}/{total} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
