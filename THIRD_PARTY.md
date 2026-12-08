# Third-party code

Code taken or adapted from other projects, with its license and origin.

| Path in Theseus | From (project, commit) | License | What |
|---|---|---|---|
| `packs/source/switch1/gpu/src/shader/opcodes.rs` | Eden (https://git.eden-emu.dev/eden-emu/eden.git, 943f1fc76087adcfc893fb1ca3aea507df15d004), `src/shader_recompiler/frontend/maxwell/maxwell.inc` | GPL-2.0-or-later | The Maxwell opcode encoding table, converted to Rust |
| `packs/source/switch1/gpu/src/shader/translate.rs` | Eden (same commit), `src/shader_recompiler/frontend/maxwell/translate/impl/`, `program_header.h` | GPL-2.0-or-later | Instruction field layouts and semantics, re-implemented as a SPIR-V translation |

## License compatibility

Theseus is GPL-3.0-or-later. Compatible sources: MIT, BSD, Apache-2.0, zlib, ISC, LGPL,
GPL-3.0(-or-later), GPL-2.0-or-later. **Incompatible: GPL-2.0-only** (for example AnyPS5), which
may be read for facts and behaviour but not copied from.
