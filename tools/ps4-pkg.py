#!/usr/bin/env python3
"""Installs a fake package (fpkg) on the PS4 in local.toml, starts it, and prints its output.

An installed application has far more memory than an ELF-loader payload (docs/dev/ps4.md). The
steps, each of which stops the run when it fails:

1. The package goes over FTP to <work_dir>/ on the console. For <name>.pkg the runtime data
   goes to /data/theseus/<name>/ as for a payload called <name>.
2. tools/ps4/ctl.c, run through the ELF loader, ends the running application and uninstalls the
   title: the installer refuses a package whose title is installed. --first-install omits this
   step for a title that is not installed yet; a failed install then leaves a running
   application alone.
3. The installer service (installer_port) installs the package and is polled until it is done.
4. ctl asks the shell to open psgm:play?id=<title>, which starts it as the foreground user.
5. The application's output comes from its log port (LOG_PORT): it listens there, and this
   connects, since the PC's firewall may refuse connections the other way. What arrives is
   printed until the exit code line the runtime's PAL writes, the connection closes, or --timeout
   seconds pass.
6. Programs the console had no compiled shader for are fetched into the shader store and compiled
   (tools/ps4_shaders.py); their binaries go to the console before the next start.
7. Code the program had to interpret (its <name>.pkg.misses log) joins <work>/roots.txt, for the
   next build's --roots: unlifted code runs many times slower in the interpreter.

The title ID is read from the package's content ID.

usage: tools/ps4-pkg.py <pkg> [--work DIR] [--shaders DIR] [--shots DIR] [--timeout SECONDS] [--no-upload] [--no-install] [--first-install] [--no-kill]
"""

import argparse
import ftplib
import io
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from difftest import Ps4  # noqa: E402
from ps4_data import upload_data  # noqa: E402
from ps4_shaders import compile_store, fetch_misses, send_binaries  # noqa: E402

LOG_PORT = 9026  # THESEUS_LOG_PORT in runtime/pal/orbis.c


def die(msg):
    sys.exit(f"ps4-pkg: {msg}")


def say(msg):
    print(f"ps4-pkg: {msg}", file=sys.stderr, flush=True)


def config():
    with open(ROOT / "local.toml", "rb") as f:
        cfg = tomllib.load(f)["consoles"]["ps4"]
    if "installer_port" not in cfg:
        die("local.toml: [consoles.ps4] needs installer_port (see local.example.toml)")
    return cfg


def title_id(pkg):
    """The title in a package's content ID (UP0000-TITLE0000_00-LABEL...), at offset 0x40."""
    with pkg.open("rb") as f:
        head = f.read(0x64)
    if head[:4] != b"\x7fCNT":
        die(f"{pkg}: not a PS4 package")
    content_id = head[0x40:0x64].decode("ascii", errors="replace")
    return content_id[7:16]


def ctl_payload(work_dir):
    """tools/ps4/ctl.c built for the ELF loader, again when it or the PAL changed."""
    tc = os.environ.get("OO_PS4_TOOLCHAIN")
    if not tc:
        die("OO_PS4_TOOLCHAIN is not set (the OpenOrbis PS4 toolchain)")
    tc = pathlib.Path(tc)
    out = ROOT / "target" / "ps4-tools"
    elf = out / "ctl.elf"
    srcs = [TOOLS / "ps4" / "ctl.c", ROOT / "runtime" / "pal" / "orbis.c"]
    ctl_file = f"{work_dir}/ctl.txt"
    stamp = out / "ctl.file"
    if elf.exists() and stamp.exists() and stamp.read_text() == ctl_file:
        if all(s.stat().st_mtime <= elf.stat().st_mtime for s in srcs):
            return elf
    stubs = out / "stubs"
    stubs.mkdir(parents=True, exist_ok=True)
    for module, stub in [("libkernel_sys.sprx", "libkernel.so"), ("libSceLibcInternal.sprx", "libSceLibcInternal.so")]:
        link = stubs / module
        link.unlink(missing_ok=True)
        link.symlink_to(tc / "lib" / stub)
    cmd = ["clang", "--target=x86_64-pc-freebsd12-elf", "-O2", "-fPIC", "-fno-stack-protector", "-ffreestanding"]
    cmd += ["-DTHESEUS_PAL_ORBIS", f'-DCTL_FILE="{ctl_file}"', f"-I{ROOT / 'runtime' / 'include'}"]
    cmd += ["-isystem", str(tc / "include"), f"--sysroot={tc}", "-nostdlib", "-fuse-ld=lld"]
    cmd += ["-Wl,-pie,--no-dynamic-linker,-e,_start,--gc-sections", "-Wl,-z,max-page-size=0x4000,-z,separate-code"]
    cmd += [str(s) for s in srcs] + ["-L", str(stubs), "-l:libkernel_sys.sprx", "-l:libSceLibcInternal.sprx"]
    cmd += [str(tc / "lib" / "libclang_rt.builtins-x86_64.a"), "-s", "-o", str(elf)]
    if subprocess.run(cmd).returncode:
        die("building tools/ps4/ctl.c failed")
    stamp.write_text(ctl_file)
    return elf


def ctl(ps4, elf, *commands):
    text = "".join(c + "\n" for c in commands)
    ps4.ftp(lambda f: f.storbinary(f"STOR {ps4.work_dir}/ctl.txt", io.BytesIO(text.encode())))
    r = ps4.run(elf)
    sys.stderr.write(r.stdout)
    if r.returncode:
        die(f"ctl failed ({r.stderr or f'exit {r.returncode}'})")


def upload(ps4, pkg):
    def op(f):
        f.voidcmd("TYPE I")
        size, sent, start = pkg.stat().st_size, 0, time.monotonic()
        say(f"sending {pkg.name} ({size >> 20} MiB)")

        def progress(block):
            nonlocal sent
            sent += len(block)
            if sent % (64 << 20) < len(block):
                rate = sent / max(time.monotonic() - start, 1e-3) / (1 << 20)
                say(f"  {sent >> 20} MiB, {rate:.1f} MiB/s")

        with pkg.open("rb") as fh:
            f.storbinary(f"STOR {ps4.work_dir}/{pkg.name}", fh, blocksize=1 << 20, callback=progress)

    ps4.ftp(op)


def install(ps4, port, path):
    """Through the installer service: POST /add with the package's path, then GET /state until the
    item is done or has failed. It installs from /user/data, which /data is a link to."""
    base = f"http://{ps4.host}:{port}"

    def call(what, body=None):
        req = urllib.request.Request(base + what, data=body, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    if path.startswith("/data/"):
        path = "/user" + path
    item = call("/add", path.encode())["items"][-1]["id"]
    last = None
    while True:
        time.sleep(1)
        st = next(i for i in call("/state")["items"] if i["id"] == item)
        if st["state"] != last:
            say(f"install: {st['state']} {st.get('msg', '')}".rstrip())
            last = st["state"]
        if st["state"] in ("done", "error"):
            break
    call("/clear", b"")
    if st["state"] != "done":
        die(f"the installer failed: {st.get('msg')}")


def output(ps4, port, timeout):
    """The application's output from its log port; returns its exit code."""
    end = time.monotonic() + 60
    while True:
        try:
            s = socket.create_connection((ps4.host, port), timeout=3)
            break
        except OSError:
            if time.monotonic() > end:
                die(f"nothing listens on port {port} a minute after the start (the kernel log may say why)")
            time.sleep(0.5)
    deadline = time.monotonic() + timeout if timeout else None
    tail = b""
    with s:
        s.settimeout(1)
        while deadline is None or time.monotonic() < deadline:
            try:
                d = s.recv(65536)
            except TimeoutError:
                continue
            if not d:
                say("the connection closed without an exit code (the console's kernel log has the report)")
                return 1
            sys.stdout.buffer.write(d)
            sys.stdout.flush()
            tail = (tail + d)[-256:]
            at = tail.rfind(Ps4.EXIT)
            if at >= 0 and b"\n" in tail[at:]:
                return int(tail[at + len(Ps4.EXIT) :].split()[0])
    say(f"stopped reading after {timeout:g} s")
    return 124


def fetch_roots(ps4, name, roots):
    """Moves the console's log of interpreted code into the roots file; says what is new."""
    got = io.BytesIO()

    def op(f):
        got.seek(0)
        got.truncate()
        try:
            f.retrbinary(f"RETR {ps4.work_dir}/{name}.misses", got.write)
        except ftplib.error_perm:  # nothing was interpreted
            return
        f.delete(f"{ps4.work_dir}/{name}.misses")

    ps4.ftp(op)

    def addresses(text):
        return {int(w, 16) for line in text.splitlines() for w in line.split("#")[0].split()}

    have = addresses(roots.read_text()) if roots.exists() else set()
    new = addresses(got.getvalue().decode()) - have
    if new:
        roots.write_text("".join(f"{r:#x}\n" for r in sorted(have | new)))
        say(f"{len(new)} interpreted functions added to {roots}: build again with --roots {roots}")


def _ftp_names(f):
    try:
        return [n.rsplit("/", 1)[-1] for n in f.nlst()]
    except ftplib.error_perm:
        return []


def _ftp_cd(f, remote_dir, make):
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


def prepare_shots(ps4, name, enable):
    """Creates or removes /data/theseus/<name>/shots/.enabled on the console to toggle PNG capture."""
    remote = f"/data/theseus/{name}/shots"

    def op(f):
        if not _ftp_cd(f, remote, enable):
            return
        for n in [n for n in _ftp_names(f) if n.endswith(".png") or n == ".enabled"]:
            f.delete(n)
        if enable:
            f.storbinary("STOR .enabled", io.BytesIO(b"1\n"))
        else:
            f.cwd("..")
            try:
                f.rmd("shots")
            except ftplib.error_perm:
                pass

    ps4.ftp(op)


def fetch_shots(ps4, name, out_dir):
    """Downloads captured PNG screenshots from the console into out_dir and cleans up."""
    out_dir.mkdir(parents=True, exist_ok=True)
    remote = f"/data/theseus/{name}/shots"
    got = []

    def op(f):
        if not _ftp_cd(f, remote, False):
            return
        f.voidcmd("TYPE I")
        for n in sorted(n for n in _ftp_names(f) if n.endswith(".png")):
            with (out_dir / n).open("wb") as out:
                f.retrbinary(f"RETR {n}", out.write)
            f.delete(n)
            got.append(n)
        try:
            f.delete(".enabled")
        except ftplib.error_perm:
            pass
        f.cwd("..")
        try:
            f.rmd("shots")
        except ftplib.error_perm:
            pass

    ps4.ftp(op)
    if got:
        say(f"saved {len(got)} screenshots to {out_dir}")
    return got


def prepare_perf(ps4, name, enable):
    """Creates or removes /data/theseus/<name>/perf.enabled on the console to toggle [perf] logging.
    `enable` is its content: the thread the sampling profiler samples ("1": the guest's main thread)."""
    remote = f"/data/theseus/{name}"

    def op(f):
        if not _ftp_cd(f, remote, enable):
            return
        if "perf.enabled" in _ftp_names(f):
            f.delete("perf.enabled")
        if enable:
            f.storbinary("STOR perf.enabled", io.BytesIO(f"{enable}\n".encode()))

    ps4.ftp(op)


def prepare_input(ps4, name, script):
    """Creates or removes /data/theseus/<name>/input.txt on the console for scripted HID input."""
    remote = f"/data/theseus/{name}"

    def op(f):
        if not _ftp_cd(f, remote, script is not None):
            return
        if "input.txt" in _ftp_names(f):
            f.delete("input.txt")
        if script is not None:
            f.storbinary("STOR input.txt", io.BytesIO(script.encode()))

    ps4.ftp(op)


def prepare_env(ps4, name, pairs):
    """Creates or removes /data/theseus/<name>/env.txt on the console: environment variables the
    app sets at start, one NAME=VALUE per line."""
    remote = f"/data/theseus/{name}"

    def op(f):
        if not _ftp_cd(f, remote, bool(pairs)):
            return
        if "env.txt" in _ftp_names(f):
            f.delete("env.txt")
        if pairs:
            f.storbinary("STOR env.txt", io.BytesIO("".join(f"{p}\n" for p in pairs).encode()))

    ps4.ftp(op)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pkg", type=pathlib.Path)
    ap.add_argument("--work", type=pathlib.Path, help="the build's --work folder (default: <pkg>.work)")
    ap.add_argument("--shaders", type=pathlib.Path, help="the shader store (default: <work>/shaders)")
    ap.add_argument("--shots", type=pathlib.Path, help="capture 1 fps PNG screenshots from the console into DIR")
    ap.add_argument("--perf", nargs="?", const="1", metavar="THREAD",
                    help="enable per-second [perf] renderer timing on the console; THREAD 'render' points the [pc] sampler at the renderer instead of the guest's main thread; 'fps' counts frames only, with no timers or sampler")
    ap.add_argument("--input", help="scripted player 1 input passed to the console (same syntax as THESEUS_INPUT)")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                    help="set an environment variable in the app (repeatable)")
    ap.add_argument("--timeout", type=float, default=0, help="stop reading after this many seconds (0: never)")
    ap.add_argument("--no-upload", action="store_true", help="install the package already on the console")
    ap.add_argument("--no-install", action="store_true", help="start the installed title again")
    ap.add_argument("--first-install", action="store_true",
                    help="install a title that is not installed yet without uninstalling it first")
    ap.add_argument("--no-kill", action="store_true",
                    help="do not end a running application before uninstalling or launching")
    a = ap.parse_args()
    if a.first_install and a.no_install:
        ap.error("--first-install cannot be combined with --no-install")
    if a.pkg.suffix != ".pkg" or a.pkg.stem in (".", ".."):
        die("expected <name>.pkg")
    cfg = config()
    ps4 = Ps4(1)
    tid = title_id(a.pkg)
    elf = ctl_payload(ps4.work_dir)
    work = a.work or pathlib.Path(f"{a.pkg}.work")
    if a.work and not work.is_dir():
        die(f"missing work directory: {work}")
    for p in a.env:
        if "=" not in p or p.startswith("="):
            sys.exit(f"ps4-pkg: --env {p}: expected NAME=VALUE")
    store = a.shaders or work / "shaders"
    compile_store(store)
    send_binaries(ps4, a.pkg.stem, store)
    prepare_shots(ps4, a.pkg.stem, a.shots is not None)
    prepare_perf(ps4, a.pkg.stem, a.perf)
    prepare_input(ps4, a.pkg.stem, a.input)
    prepare_env(ps4, a.pkg.stem, a.env)
    if a.no_install:
        commands = [] if a.no_kill else ["kill"]
        ctl(ps4, elf, *commands, f"uri psgm:play?id={tid}")
    else:
        if not a.no_upload:
            upload_data(ps4, work, a.pkg.stem)
            upload(ps4, a.pkg)
        if not a.first_install:
            commands = [] if a.no_kill else ["kill"]
            ctl(ps4, elf, *commands, f"uninstall {tid}")
        install(ps4, cfg["installer_port"], f"{ps4.work_dir}/{a.pkg.name}")
        ctl(ps4, elf, f"uri psgm:play?id={tid}")
    code = output(ps4, LOG_PORT, a.timeout)
    if a.shots is not None:
        fetch_shots(ps4, a.pkg.stem, a.shots)
    if a.perf:
        prepare_perf(ps4, a.pkg.stem, False)
    if a.input is not None:
        prepare_input(ps4, a.pkg.stem, None)
    if a.env:
        prepare_env(ps4, a.pkg.stem, [])
    if fetch_misses(ps4, a.pkg.stem, store) and not compile_store(store):
        say("the new binaries go to the console with the next start")
    fetch_roots(ps4, a.pkg.name, work / "roots.txt")
    sys.exit(code)


if __name__ == "__main__":
    main()
