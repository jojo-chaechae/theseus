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

## Memory

Measured in an ELF-loader process. An installed application (fpkg) has a larger budget, about
5 GB, mostly direct memory; that is still to measure.

- Pages are 16 KiB (`hw.pagesize`).
- Fixed mappings work at the addresses the `switch1` layout uses (0x8000000, 0x1000000000,
  0x2000000000, 0x2200000000, 0x2300000000) and up to at least 0x7f00000000.
- A fixed mapping at an address that is 4 KiB but not 16 KiB aligned fails (EINVAL). Horizon maps
  and protects in 4 KiB pages, so guest regions smaller than or misaligned to 16 KiB need their
  own handling.
- Address space counts against the budget even when reserved `PROT_NONE`: 1 GiB maps, 2 GiB does
  not (ENOMEM), anonymous or fixed. The `switch1` runtime cannot reserve its whole 39-bit layout.
- Anonymous shared memory (`shm_open(SHM_ANON)`) maps twice and the views alias, the stand-in for
  `memfd_create`.

## Write watch

- No `userfaultfd` (FreeBSD). `mprotect` read-only plus a SIGSEGV handler that unprotects and
  returns works: each write to a protected 16 KiB page faults once, then the write completes.
- `mincore` reports modified bits per page but they cannot be cleared from user space, so it does
  not replace the fault-based watch.
