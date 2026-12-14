"""Compiled shaders for the console's GPU, made on the PC (packs/source/switch1/rt/src/shader_cache.rs).

A store on the PC holds what a title's runs on the console asked for and the binaries made from
it, and can be kept or copied to another PC like any folder:

    <store>/spv/<hash>.<stage>.spv       SPIR-V the console translated and had no binary for
    <store>/base/<hash>.<stage>.sb       compiled for the PS4's GPU
    <store>/neo/<hash>.<stage>.sb        compiled for the PS4 Pro's GPU in its Pro mode
    <store>/compiler                     the compiler the binaries came from

On the console the same layout is in /data/theseus/<name>/shaders/, with the SPIR-V in miss/.
The compiler is opengnm-psbc ([tools] psbc in local.toml, or THESEUS_PSBC). A different compiler
binary makes every binary again; the SPIR-V hash already changes with the translator.
"""

import ftplib
import hashlib
import io
import os
import pathlib
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODES = {"base": "-4", "neo": "-n"}


def say(msg):
    print(f"ps4-shaders: {msg}", file=sys.stderr, flush=True)


def compiler(required=True):
    path = os.environ.get("THESEUS_PSBC")
    if not path:
        try:
            with open(ROOT / "local.toml", "rb") as f:
                path = tomllib.load(f).get("tools", {}).get("psbc")
        except FileNotFoundError:
            pass
    if not path and not required:
        return None
    if not path:
        sys.exit("ps4-shaders: no shader compiler: set [tools] psbc in local.toml or THESEUS_PSBC (docs/dev/ps4.md)")
    path = pathlib.Path(path).expanduser()
    if not path.is_file():
        sys.exit(f"ps4-shaders: {path}: not found")
    return path


def compile_store(store, psbc=None):
    """Compiles each SPIR-V in the store that lacks a binary for a mode. Returns the failures."""
    spvs = sorted((store / "spv").glob("*.spv"))
    if not spvs:
        return []
    psbc = psbc or compiler(required=False)
    if not psbc:
        say(f"{len(spvs)} programs wait for a compiler: set [tools] psbc in local.toml (docs/dev/ps4.md)")
        return []
    stamp = store / "compiler"
    build = hashlib.sha256(psbc.read_bytes()).hexdigest()[:16]
    if stamp.exists() and stamp.read_text().strip() != build:
        say(f"the compiler changed ({stamp.read_text().strip()} to {build}): compiling everything again")
        for mode in MODES:
            for sb in (store / mode).glob("*.sb"):
                sb.unlink()
    stamp.write_text(build + "\n")
    failed, made = [], 0
    jobs = []
    for spv in spvs:
        stage = spv.stem.rsplit(".", 1)[-1]
        for mode, flag in MODES.items():
            sb = store / mode / f"{spv.stem}.sb"
            if sb.exists():
                continue
            sb.parent.mkdir(exist_ok=True)
            jobs.append((spv, stage, mode, flag, sb))
    if jobs:
        from concurrent.futures import ThreadPoolExecutor
        import os

        def run_job(job):
            spv, stage, mode, flag, sb = job
            r = subprocess.run([psbc, flag, "-s", stage, "-f", spv, "-o", sb], capture_output=True, text=True)
            if r.returncode:
                sb.unlink(missing_ok=True)
                msg = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else str(r.returncode)
                return f"{spv.name} ({mode}): {msg}"
            return None

        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            for err in pool.map(run_job, jobs):
                if err:
                    failed.append(err)
                else:
                    made += 1
    say(f"compiled {made} binaries, {len(failed)} failed")
    for f in failed:
        say(f"  {f}")
    return failed


def _names(f):
    try:
        return [n.rsplit("/", 1)[-1] for n in f.nlst()]
    except ftplib.error_perm:  # an empty folder
        return []


def _cd(f, remote_dir, make):
    f.cwd("/")
    for part in remote_dir.strip("/").split("/"):
        try:
            f.cwd(part)
        except ftplib.error_perm:
            if not make:
                return False
            f.mkd(part)
            f.cwd(part)
    return True


def fetch_misses(ps4, name, store):
    """Moves the console's SPIR-V for programs it had no binary for into the store."""
    spv = store / "spv"
    spv.mkdir(parents=True, exist_ok=True)
    got = []

    def op(f):
        if not _cd(f, f"/data/theseus/{name}/shaders/miss", False):
            return
        f.voidcmd("TYPE I")
        for n in [n for n in _names(f) if n.endswith(".spv")]:
            with (spv / n).open("wb") as out:
                f.retrbinary(f"RETR {n}", out.write)
            f.delete(n)
            got.append(n)

    ps4.ftp(op)
    if got:
        say(f"fetched {len(got)} programs without binaries")
    return got


def send_binaries(ps4, name, store):
    """Uploads the store's binaries the console does not have."""
    local = {mode: sorted((store / mode).glob("*.sb")) for mode in MODES}
    if not any(local.values()):
        return

    stamp = store / "compiler"
    build = stamp.read_bytes() if stamp.exists() else None

    def op(f):
        sent = 0
        for mode, files in local.items():
            if not files:
                continue
            _cd(f, f"/data/theseus/{name}/shaders/{mode}", True)
            f.voidcmd("TYPE I")
            there = set(_names(f))
            # Binary names hash the SPIR-V. Replacing the compiler can change
            # the GPU ABI while leaving every name in the store unchanged.
            refresh = False
            if build is not None:
                previous = io.BytesIO()
                if "compiler" in there:
                    f.retrbinary("RETR compiler", previous.write)
                refresh = previous.getvalue() != build
            pending = [p for p in files if refresh or p.name not in there]
            if not pending:
                continue
            # An interrupted transfer may leave a partial file under the final
            # name. Keep the mode unstamped until all uploads have completed.
            if build is not None and "compiler" in there:
                f.delete("compiler")
            for p in pending:
                with p.open("rb") as fh:
                    f.storbinary(f"STOR {p.name}", fh)
                sent += 1
            if build is not None:
                f.storbinary("STOR compiler", io.BytesIO(build))
        if sent:
            say(f"sent {sent} binaries")

    ps4.ftp(op)
