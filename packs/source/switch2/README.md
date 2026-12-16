# switch2 source pack

Nintendo Switch 2 titles, read from `.nup` containers (crate `theseus-switch2`). The loader reads
a title's code in place and lays the modules out as Horizon's loader does, the same placement and
relocation code as `switch1` ([horizon](../horizon/src/lib.rs)). Only the loader exists so far:
no OS layer, no NVN2 and no SM86 shaders.

## Formats

- **NUP** (Eglantine/Eden layout, not Nintendo's format): a superblock at 0x00 (magic `NUP\x01`,
  header size 0x80, flags 0), then a table of contents at 0x80 with a SHA-256 in the superblock
  (0x18), then the blob region at a 16-byte aligned offset (0x38). The TOC holds package records
  (0x40 bytes: title ID, root and ExeFS directories, version, kind, flags, meta TLVs), directory
  records (0x18), file records (0x50: name, size, extent, codec, SHA-256 of the plain bytes), a
  children array and a string pool. Codec 0 is stored raw, codec 1 is zstd.
- **Package kinds**: base 0, update 1, add-on 2. A standalone update (flag 0x01 in the package
  flags) is a complete title on its own.
- **Program selection**: the base's ExeFS, replaced by the highest-version update's ExeFS when that
  update has one. With no base ExeFS, a standalone update's ExeFS boots alone. Add-ons are not
  loaded.
- **Meta TLVs**: NPDM (0x0001), icon (0x0003), display version (0x0004), title (0x0005), publisher
  (0x0006), source dump (0x0008) and the localized titles and icons (0x0009, 0x000A).
- **ExeFS** and **NSO**: as in `switch1`, with one difference. NSO flags bit 7 (0x80) marks a
  segment as ZBIC, a zstd frame whose FSE tables are binary-interpolative coded; LZ4 remains the
  other compression. Segment SHA-256 hashes (0xA0 + i * 0x20) cover the decompressed bytes, and a
  mismatch is an error.

There are no keys: NUP files are stored decrypted.

## Differences from switch1

| | switch1 | switch2 |
|---|---|---|
| Container | NSP (PFS0 of NCAs) | NUP (TOC, codecs, per-file SHA-256) |
| Encryption | AES-XTS headers, AES-CTR sections, title keys | none |
| Update | NCA in a second NSP, same program ID | a package in the same NUP, or a standalone program |
| NSO compression | LZ4 per segment | LZ4 or ZBIC (zstd with BIC tables) per segment |

## References

- NUP container layout and program selection: Eglantine (Eden fork, GPL-3.0-or-later):
  `src/core/file_sys/nup_container.h`, `src/core/loader/nup.cpp`. Read for the layout and the
  selection rules, then re-implemented in [nup.rs](src/nup.rs).
- ZBIC NSO segments: Eglantine `src/core/loader/nso.cpp` (flag bit 7 and the LZ4 branch). The
  decoder is Longshot's clean-room ZBIC reader, copied into the horizon crate with its
  attribution ([zstd.rs](../horizon/src/zstd.rs)). The Atmosphere-NX/zbic reference (GPLv2) was not
  read for code and not copied.
- Hashes: the TOC, each file and each NSO segment are checked on read. A mismatch is an error.

See [THIRD_PARTY.md](../../../THIRD_PARTY.md) for the copied code and its licenses.
