# switch1 source pack

Nintendo Switch 1 titles. So far the loader (`src/`, crate `theseus-switch1`): it reads a title's
code from its NSP in place and lays the modules out as Horizon's loader does. The OS layer
(kernel, services, `nn::`) comes in 0.4.0.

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
