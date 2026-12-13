# PS4 notes

What the `ps4` target can rely on, measured on a PS4 on firmware 14.02 with nexHEN, from
freestanding probe payloads sent to its ELF loader (raw FreeBSD system calls, no libraries). The
console's address and ports are in `local.toml` (`[consoles.ps4]`, see `local.example.toml`).

## Running code on the console

- The ELF loader (port 9021) takes the raw ELF over TCP and runs it as a new process.
- Payloads are position-independent executables with 16 KiB segment alignment
  (`-z max-page-size=0x4000 -z separate-code`). With 4 KiB alignment, code shares a page with
  data and is not executable. A segment with no file bytes (only `.bss`) was not mapped.
- `syscall` from payload code works. `rdx` holds a second return value.
- Results: files under the work directory, read back over FTP (passive mode; EPSV hangs). The
  kernel log stream (port 3232) carries crash reports: signal, fault address, registers, modules.

## The `ps4` target

`theseus build --target ps4` makes such a payload. It needs the OpenOrbis PS4 toolchain (v0.5.4,
`OO_PS4_TOOLCHAIN` pointing at its `PS4Toolchain` directory) for its headers and the stub
libraries it links against, and the runtime's Rust half built for the console first:
`tools/ps4-rtlib.sh` (nightly with `rust-src`; the standard library is rebuilt for
[x86_64-theseus-ps4.json](../../tools/ps4/x86_64-theseus-ps4.json)). `tools/difftest.py --target
ps4` runs the test programs on the console; `--build-only` builds them without one, as CI does.

A Switch title builds for `ps4` with the `switch1` runtime's null renderer (no GNM back end yet):
nothing is shown, played or read from a controller. The payload carries the guest image; the
RomFS, fonts and system data stay files, which the runtime reads from `/data/theseus/<exe
name>/`. `tools/ps4-run.py <exe>` uploads them there over FTP (once; 1.3 GB for the reference
game at about 6 MiB/s), sends the payload and prints its output. The reference game starts its
services and threads and presents its first frame, then runs out of memory (see Memory).

- The loader binds imports by symbol name, through the module names in `DT_NEEDED`:
  `libkernel_sys.sprx` (system calls, pthreads) and `libSceLibcInternal.sprx` (the C library)
  resolve; `libkernel.sprx` and `libkernel.so` do not. The builder links against the OpenOrbis
  stubs under those names.
- It runs no initializers and sets up no ELF TLS (`PT_TLS` is ignored), so the runtime keeps its
  per-thread state in a pthread key and the Rust standard library is built without
  `#[thread_local]`.
- The OpenOrbis headers are musl's, with Linux constants and structures, while the system
  libraries are FreeBSD's. The Orbis PAL ([orbis.c](../../runtime/pal/orbis.c)) includes none of
  them and declares the FreeBSD calls and values it uses.
- The C library's heap in an ELF-loader process is about 3 MB; a 192 KiB request already fails.
  The Orbis PAL defines `malloc` and the rest itself, on `mmap`.
- The payload's stdout and stderr, merged, come back on the TCP connection it was sent on; the
  exit code does not, so the PAL writes it last, as a line `\x1etheseus-exit N` on stderr.
- The guest image is embedded in the payload; `THESEUS_IMAGE` cannot be set. The miss log goes to
  `/data/theseus/<exe>.misses` (over FTP).
- Starting a payload takes about 10 to 16 seconds, whatever its size; builds strip debug info to
  keep sending fast (the test programs are about 670 KB).

## Memory

Measured in an ELF-loader process. An installed application (fpkg) has a larger budget, about
5 GB, mostly direct memory; that is still to measure.

- Pages are 16 KiB (`hw.pagesize`).
- Fixed mappings work at the addresses the `switch1` layout uses (0x8000000, 0x1000000000,
  0x2000000000, 0x2200000000, 0x2300000000) and up to at least 0x7f00000000.
- A fixed mapping at an address that is 4 KiB but not 16 KiB aligned fails (EINVAL). Horizon maps
  in 4 KiB pages, so the `switch1` runtime counts the guest pages each host page backs and maps a
  host page while it backs any; `THESEUS_HOST_PAGE=16384` does the same on Linux, to try it there.
- A guest thread's host stack is 8 MiB here, not 64 MiB: about 20 threads at 64 MiB do not fit.
- `shm_open` refuses `O_CLOEXEC` (EINVAL).
- Address space counts against the budget even when reserved `PROT_NONE`: 1 GiB maps, 2 GiB does
  not (ENOMEM), anonymous or fixed. The `switch1` runtime cannot reserve its whole 39-bit layout.
- Anonymous shared memory (`shm_open(SHM_ANON)`) maps twice and the views alias, the stand-in for
  `memfd_create`.

## Write watch

- No `userfaultfd` (FreeBSD). `mprotect` read-only plus a SIGSEGV handler that unprotects and
  returns works: each write to a protected 16 KiB page faults once, then the write completes.
- `mincore` reports modified bits per page but they cannot be cleared from user space, so it does
  not replace the fault-based watch.
