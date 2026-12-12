# Reference repositories

A running list of projects read for facts and behaviour, with their license and what in them is
worth looking at. Code copied from one goes in [THIRD_PARTY.md](../../THIRD_PARTY.md); the broader
comparison of approaches is in [../study.md](../study.md).

License rule (from [AGENTS.md](../../AGENTS.md)): GPL-3.0-compatible sources may be copied from
(MIT, BSD, Apache-2.0, zlib, ISC, LGPL, GPL-3.0, GPL-2.0-or-later); GPL-2.0-only is read, never copied.

| Project | License | Used for |
|---|---|---|
| [valentderah/totk-pc-recomp](https://github.com/valentderah/totk-pc-recomp) | MIT | Tears of the Kingdom on a Switch recompiler: Maxwell behaviours TotK depends on (`docs/maxwell.md`: conditional rendering, clears, block height, TXD, BFE/BFI/SHF, border colors, attachment barriers), frame-ahead and write-watch design (`docs/architecture.md`), kernel scheduling model (`runtime/kernel.c`), per-version game patch lists (`recomp/patches-*.txt`) |
| [Eden](https://git.eden-emu.dev/eden-emu/eden/) (clone: https://git.eden-emu.dev/eden-emu/eden.git) | GPL-2.0-or-later | Maxwell opcode table and instruction semantics, compute engine (QMD layout, S2R special registers, global memory and atomics), texture and surface layouts, audio renderer, host1x/NVDEC/VIC, software keyboard applet. Reference only; no code is copied |
| AnyPS5 | GPL-2.0-only | Technical debt log format, PS5 approach; read only |
| [Eglantine-Community/Eglantine](https://github.com/Eglantine-Community/Eglantine) (branch `nx2-experimental`) | GPL-3.0 | Switch 2 emulator. Direct NVN path: `src/core/hle/nvn/` (NVN entry points intercepted through a function table), `src/video_core/nvn/` (recorder, per-queue timeline scheduler, uniform snapshot), replay design in `src/video_core/renderer_vulkan/nvn/DESIGN.md` (threading, segment submission, per-draw lookup caches, imported-pool costs) |
| [zortos293/Lichii](https://github.com/zortos293/Lichii) (branches `capy/egla-619-nvn-*`) | GPL-3.0 | Eglantine fork. `src/video_core/nvn_direct/`: game NVN calls replayed to Vulkan, bypassing the NVN driver and the Maxwell path; VRAM-backed pools with dirty-page sync and demotion to host import, async present, coalesced transfer barriers, descriptor dedup |
| Peanuts Native | MIT | Native port with an NVN-to-Vulkan layer: render-thread performance techniques |
| [revivedx/SavageWindRecomp](https://github.com/revivedx/savagewindrecomp) | MIT | Static recompilation: render-thread performance techniques |
| [welcome-to-the-sunny-side/misa77](https://github.com/welcome-to-the-sunny-side/misa77) | MIT | Compression tuned for decode speed (faster than LZ4 and zstd). Not used yet; for much later (asset or shader caches) |

## totk-pc-recomp notes

Approach differs from Theseus: it lifts AArch64 to C and replaces `nn::*` SDK functions by name (only
`audren:u` and `sm:` are real IPC), and replays NVN command buffers into Vulkan, so nothing of nvdrv,
nvmap or vi is reusable. What carries over is what the game needs from the GPU and from scheduling:

- Conditional rendering (`SET_RENDER_ENABLE_*`, 0x1550-0x1558) wraps nearly every TotK clear; ignoring
  it blacks out the 3D scene.
- Clears honour scissor and the clear's channel and stencil mask; `vkCmdClearAttachments` ignores the
  color write mask.
- Texture block height is `height_in_blocks * 1.5 / 8` truncated before the GOB power of two.
- TXD reads its gradient register pairs in a different order than Vulkan `Grad`.
- BFE/BFI fields past bit 31, SHF by 0, registers read before written (zero), TLD4 sub-texel bias on
  non-NVIDIA drivers.
- Custom border color 0.5 on the grass interaction map; transparent black lays the grass flat.
- A texture that is also an attachment needs a barrier.
- Provoking vertex is last on NVN, first on Vulkan.
- TotK fills ASTC/BC textures from the CPU with no flush: write-watch the pages the GPU uses.
- Frame-ahead: the game builds frame N+1 while the GPU renders N, with guards for in-flight reads.
- Uniform blocks are rewritten by other threads right after submit; snapshot them.
- Kernel model: three application cores with a priority-ordered wait list, cooperative preemption at
  SVCs, spin loops routed through a gate, host work (submits, presents, translation) off-core.
