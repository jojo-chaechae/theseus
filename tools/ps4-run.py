#!/usr/bin/env python3
"""Runs a program built with `theseus build --target ps4` on the PS4 in local.toml.

The files the build wrote beside the guest image that the runtime reads (a Switch title's
romfs.bin, fonts.bin and sysdata-*.bin) are uploaded over FTP to <work_dir>/<exe name>/ on the
console, where the program looks for them (save data is written there too); a file already there
with the same size is not sent again. Then the payload goes to the ELF loader and its output
(stdout and stderr together) is printed as it arrives, until the program exits, the connection
closes, or --timeout seconds pass. Closing the connection ends a program that is still running at
its next write to it.

usage: tools/ps4-run.py <exe> [--work DIR] [--timeout SECONDS] [--no-upload]
"""

import argparse
import pathlib
import socket
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from difftest import Ps4  # noqa: E402

BESIDE_IMAGE = ["romfs.bin", "fonts.bin", "sysdata-*.bin"]


def upload(ps4, local_dir, remote_dir):
    files = sorted({p for pat in BESIDE_IMAGE for p in local_dir.glob(pat)})

    def op(f):
        for part in remote_dir.strip("/").split("/"):
            try:
                f.cwd(part)
            except Exception:
                f.mkd(part)
                f.cwd(part)
        f.voidcmd("TYPE I")
        for p in files:
            size = p.stat().st_size
            try:
                there = f.size(p.name)
            except Exception:
                there = None
            if there == size:
                continue
            print(f"ps4-run: sending {p.name} ({size >> 20} MiB)", file=sys.stderr)
            sent, start = 0, time.monotonic()

            def progress(block):
                nonlocal sent
                sent += len(block)
                if sent % (64 << 20) < len(block):
                    rate = sent / max(time.monotonic() - start, 1e-3) / (1 << 20)
                    print(f"ps4-run:   {sent >> 20} MiB, {rate:.1f} MiB/s", file=sys.stderr)

            with p.open("rb") as fh:
                f.storbinary(f"STOR {p.name}", fh, blocksize=1 << 20, callback=progress)

    ps4.ftp(op)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exe", type=pathlib.Path)
    ap.add_argument("--work", type=pathlib.Path, help="the build's --work folder (default: <exe>.work)")
    ap.add_argument("--timeout", type=float, default=0, help="stop reading after this many seconds (0: never)")
    ap.add_argument("--no-upload", action="store_true", help="send only the payload")
    a = ap.parse_args()
    ps4 = Ps4(1)
    work = a.work or pathlib.Path(f"{a.exe}.work")
    if not a.no_upload:
        upload(ps4, work, f"{ps4.work_dir}/{a.exe.name}")

    print(f"ps4-run: starting {a.exe.name} ({a.exe.stat().st_size >> 20} MiB)", file=sys.stderr)
    deadline = time.monotonic() + a.timeout if a.timeout else None
    tail = b""
    with socket.create_connection((ps4.host, ps4.elf_port), timeout=60) as s:
        s.settimeout(None)  # a large payload takes minutes to send
        s.sendall(a.exe.read_bytes())
        s.shutdown(socket.SHUT_WR)
        s.settimeout(1)
        while deadline is None or time.monotonic() < deadline:
            try:
                d = s.recv(65536)
            except TimeoutError:
                continue
            if not d:
                break
            sys.stdout.buffer.write(d)
            sys.stdout.flush()
            tail = (tail + d)[-256:]
            at = tail.rfind(Ps4.EXIT)
            if at >= 0 and b"\n" in tail[at:]:
                sys.exit(int(tail[at + len(Ps4.EXIT):].split()[0]))
    if deadline is not None and time.monotonic() >= deadline:
        print(f"ps4-run: stopped reading after {a.timeout:g} s", file=sys.stderr)
        sys.exit(124)
    print("ps4-run: the connection closed without an exit code (the console's kernel log has the report)", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
