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
    # What this call has sent of each file, so that a retry after a dropped connection carries on
    # from there instead of from the start. A partial file from an earlier run is sent again.
    done = {}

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
            rest = there if there and done.get(p.name, 0) >= there else 0
            if rest:
                print(f"ps4: sending {p.name} from {rest >> 20} MiB", file=sys.stderr)
            else:
                print(f"ps4: sending {p.name} ({size >> 20} MiB)", file=sys.stderr)
            sent, start = rest, time.monotonic()

            def progress(block):
                nonlocal sent
                sent += len(block)
                done[p.name] = sent
                if sent % (64 << 20) < len(block):
                    rate = (sent - rest) / max(time.monotonic() - start, 1e-3) / (1 << 20)
                    print(f"ps4:   {sent >> 20} MiB, {rate:.1f} MiB/s", file=sys.stderr)

            with p.open("rb") as fh:
                fh.seek(rest)
                f.storbinary(f"STOR {p.name}", fh, blocksize=1 << 20, callback=progress, rest=rest or None)

    ps4.ftp(op)
