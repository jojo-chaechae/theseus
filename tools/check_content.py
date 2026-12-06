#!/usr/bin/env python3
"""Refuse game data, keys, large binaries and machine-local paths in the repository.

Checks every file git tracks or has staged (or the paths given). Exit 1 with a list of reasons
when something must not be committed. Run by tools/check.sh, CI and the pre-commit hook.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Containers and formats that only come from a console or a dump.
FORBIDDEN_EXT = {
    ".nsp", ".nsz", ".xci", ".xcz", ".nca", ".ncz", ".nup", ".nx", ".nso", ".nro", ".kip", ".npdm",
    ".tik", ".cert", ".pkg", ".self", ".sprx", ".prx", ".sfo", ".bin", ".keys", ".elf", ".exe", ".dll",
    ".so", ".dylib", ".ipa", ".apk",
}
FORBIDDEN_NAMES = {"prod.keys", "title.keys", "dev.keys", "local.toml"}
MAX_BYTES = 512 * 1024
# A line that looks like a console key: name = 32+ hex digits.
KEY_LINE = re.compile(rb"^\s*[a-z0-9_]+\s*=\s*[0-9a-fA-F]{32,}\s*$", re.M)
# Machine-local paths belong in local.toml, never in committed files.
LOCAL_PATH = re.compile(rb"/run/media/|/home/[a-z_][a-z0-9_-]*/|[A-Z]:\\\\Users\\\\")
ALLOW_LOCAL_PATH = {"tools/check_content.py"}


def tracked_files():
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, check=True,
    ).stdout
    return [p for p in out.decode().split("\0") if p]


def check(rel):
    problems = []
    path = ROOT / rel
    if not path.is_file():
        return problems
    name = path.name.lower()
    if path.suffix.lower() in FORBIDDEN_EXT or name in FORBIDDEN_NAMES:
        problems.append("file type that only comes from a console, a dump or a build")
    size = path.stat().st_size
    if size > MAX_BYTES:
        problems.append(f"{size} bytes (limit {MAX_BYTES}); large files are build output or game data")
    data = path.read_bytes()[:MAX_BYTES]
    if KEY_LINE.search(data):
        problems.append("contains a line that looks like a console key")
    if rel not in ALLOW_LOCAL_PATH and LOCAL_PATH.search(data):
        problems.append("contains a machine-local path (put it in local.toml)")
    return problems


def main():
    files = sys.argv[1:] or tracked_files()
    bad = 0
    for rel in files:
        for p in check(rel):
            print(f"{rel}: {p}")
            bad += 1
    if bad:
        print(f"\ncheck_content: {bad} problem(s); nothing derived from a game, no keys, no local paths.")
        sys.exit(1)


if __name__ == "__main__":
    main()
