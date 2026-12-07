# switch1 source pack

Nintendo Switch 1 titles. The loader (`src/`, crate `theseus-switch1`) reads a title's code from
its NSP in place and lays the modules out as Horizon's loader does; the OS layer (`runtime/`)
runs it. The OS layer is being built in 0.4.0: so far process start, memory and threads.

## Formats

- **NSP**: a PFS0 of NCAs and tickets (`<rights id>.tik`). Tickets must be common (title key
  encrypted with `titlekek_XX`); personalized tickets are refused.
- **NCA** (version 3 only): the 0xC00-byte header is AES-128-XTS with `header_key`, sectors of
  0x200, the tweak being the sector number big-endian. Key generation = max(header 0x206, 0x220),
  minus 1 if non-zero. Sections are AES-128-CTR: counter high half = the 8 bytes at fs header
  0x140 read little-endian, low half = absolute NCA offset / 16. The key is the key area's third
  entry (decrypted with `key_area_key_<application|ocean|system>_XX`), or the ticket's title key
  for NCAs with a rights ID.
- **ExeFS**: section 0 of the program NCA, a PFS0 at the offset and size in the fs header's
  hierarchical SHA-256 data (0x40, 0x48). Holds `main.npdm` and the NSOs. An update's ExeFS
  replaces the base's whole.
- **NSO**: three segments (text r-x, rodata r--, data rw- plus bss), each optionally LZ4 (block
  format). Build ID at 0x40.

## Layout

Modules are placed one after another from `CODE_BASE` (0x8000000, the start of the 39-bit code
region) in the order rtld, main, subsdk0-9, sdk, each rounded up to a page. The image applies each
module's dynamic relocations (RELA, JMPREL, RELR; RELATIVE, ABS64, GLOB_DAT, JUMP_SLOT, symbols
resolved across modules in load order) as rtld would, and treats every relocated pointer into code
as a function start: vtables and function pointer tables are how most game code is reached.

## Keys

`theseus` reads `~/.switch/prod.keys` unless `--keys` names another file. Keys are never printed
or written anywhere.

## Runtime

The build hands the pack a 32-byte platform config (`theseus_platform_config`, all little-endian):
`"TSW1"`, version 1 (u32), program ID (u64), main thread stack size (u32), main thread priority,
ideal core, address space type and 64-bit flag (u8 each), system resource size (u32), zero (u32).
The image the executable maps is unrelocated (`Title::runtime_image`): rtld relocates it at run
time, as on the console.

The address space is fixed: code from `0x8000000`, alias region `0x1000000000` (64 GiB), heap
`0x2000000000` (6 GiB), stacks `0x2200000000` (2 GiB, the main stack at its base), thread local
regions from `0x2300000000`, up to 2^39. The process starts with x0 = 0, x1 = the main thread's
handle, TPIDRRO_EL0 = its 0x200-byte thread local region.

Handles are `serial << 15 | index`; `0xffff8000` and `0xffff8001` are the current thread and
process. Guest threads are host threads (`rt_thread_spawn`); kernel waits follow Horizon's
mutex, condition variable and address arbiter semantics under one lock.

Services run in the same process: `SendSyncRequest` parses the HIPC message in the thread's
local region (descriptors, handles, CMIF header, domain header) into a `Req`, the service's
handler fills in the reply, and the reply is written back in place. Domain objects and
sessions both point at service objects (`SObj`). `THESEUS_TRACE_IPC=1` prints each request.
Any SVC, service or command not implemented stops the program with its name.

Files: `horizon.c` (settings, address space, process start, memory and info SVCs, dispatch),
`kernel.c` (handles, threads, synchronization, events), `ipc.c`, `sm.c` (the service list) and
`srv_<service>.c`.
