"""Upload the data files used by both PS4 runners beside the embedded guest image."""

import ftplib
import sys
import time

BESIDE_IMAGE = ["romfs.bin", "fonts.bin", "sysdata-*.bin"]


def upload_data(ps4, local_dir, name):
    files = sorted({p for pat in BESIDE_IMAGE for p in local_dir.glob(pat)})

    if not files:
        return
    remote_dir = f"/data/theseus/{name}"

    def op(f):
        for part in remote_dir.strip("/").split("/"):
            try:
                f.cwd(part)
            except ftplib.error_perm:
                f.mkd(part)
                f.cwd(part)
        f.voidcmd("TYPE I")
        for p in files:
            size = p.stat().st_size
            try:
                there = f.size(p.name)
            except ftplib.error_perm:
                there = None
            if there == size:
                continue
            print(f"ps4: sending {p.name} ({size >> 20} MiB)", file=sys.stderr)
            sent, start = 0, time.monotonic()

            def progress(block):
                nonlocal sent
                sent += len(block)
                if sent % (64 << 20) < len(block):
                    rate = sent / max(time.monotonic() - start, 1e-3) / (1 << 20)
                    print(f"ps4:   {sent >> 20} MiB, {rate:.1f} MiB/s", file=sys.stderr)

            with p.open("rb") as fh:
                f.storbinary(f"STOR {p.name}", fh, blocksize=1 << 20, callback=progress)

    ps4.ftp(op)
