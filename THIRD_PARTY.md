# Third-party code

Code taken or adapted from other projects, with its license and origin.

| Path in Theseus | From (project, commit) | License | What |
|---|---|---|---|
| `packs/source/switch1/gpu/src/shader/opcodes.rs` | Eden (https://git.eden-emu.dev/eden-emu/eden.git, 943f1fc76087adcfc893fb1ca3aea507df15d004), `src/shader_recompiler/frontend/maxwell/maxwell.inc` | GPL-2.0-or-later | The Maxwell opcode encoding table, converted to Rust |
| `packs/source/switch1/gpu/src/shader/translate.rs` | Eden (same commit), `src/shader_recompiler/frontend/maxwell/translate/impl/`, `program_header.h` | GPL-2.0-or-later | Instruction field layouts and semantics, re-implemented as a SPIR-V translation |
| `packs/source/switch1/gpu/src/shader/translate.rs` | Eden (same commit), `src/shader_recompiler/frontend/maxwell/translate/impl/` (`integer_add`, `integer_scaled_add`, `integer_short_multiply_add`, `move_special_register`, `warp_shuffle`, `floating_point_swizzled_add`, `texture_fetch`, `predicate_set_predicate`, `half_floating_point_add`, `half_floating_point_multiply`, `half_floating_point_fused_multiply_add`, `half_floating_point_helper`, `register_to_predicate`, `integer_compare_and_select`, `integer_add_three_input`, `select_source_with_predicate`, `integer_shift_right`, `integer_set`, `integer_to_integer_conversion`, `integer_floating_point_conversion`, `floating_point_to_integer_conversion`, `texture_fetch_swizzled`, `load_store_memory`, `load_constant`), `frontend/maxwell/location.h` | GPL-2.0-or-later | Condition codes, the integer and conversion instructions, TEXS encodings, global memory reads, and branch targets aligned past scheduling words |
| `packs/source/switch1/gpu/src/shader/translate.rs` (HSETP2 register form) | Eden (https://github.com/eden-emulator/mirror, e6bedeeef9934bb639294124d77bb8c50a64b37e), `src/shader_recompiler/frontend/maxwell/translate/impl/half_floating_point_set_predicate.cpp` | GPL-2.0-or-later | Half-float comparison fields and predicate result semantics |
| `packs/source/switch1/gpu/src/texture.rs` | Eden (same commit), `src/video_core/textures/texture.h`, `decoders.cpp` | GPL-2.0-or-later | TIC and TSC field layouts, block-linear texture sizes |
| `packs/source/switch1/rt/src/textures.rs` | Eden (same commit), `src/video_core/surface.cpp`, `texture_cache/format_lookup_table.cpp` | GPL-2.0-or-later | Texture format and swizzle mapping to Vulkan |
| `packs/source/switch1/runtime/srv_audio.c` (voice, mix, channel resource and sink layouts; PCM16/ADPCM decode; mix order) | Eden (same commit), `src/audio_core/` (`voice_info.h`, `mix_info.h`, `voice_channel_resource.h`, `sink_info_base.h`, `renderer/command/`, `decode.cpp`) | GPL-2.0-or-later | Parameter structure layouts, feature gates by revision, sample decoding and the order mixes are rendered in |
| `packs/source/switch1/rt/Cargo.toml` (dependency `astc-decode` 0.3.1, from crates.io, not copied) | wwylele/astc-decode | Apache-2.0 | ASTC LDR block decoding on upload; the host GPU has no ASTC |
| `packs/source/switch1/rt/src/gpu.rs` (2D blit) | Eden (same commit), `src/video_core/engines/fermi_2d.cpp`, `fermi_2d.h` | GPL-2.0-or-later | Register layout and rectangle computation of the 2D engine's blit |
| `packs/source/switch1/rt/src/pipeline.rs` (depth clamp) | Eden (same commit), `src/video_core/engines/maxwell_3d.h` (`ViewportClipControl`), `renderer_vulkan/vk_rasterizer.cpp` (`UpdateDepthClampEnable`) | GPL-2.0-or-later | Which geometry clip modes clamp depth instead of clipping it |
| `packs/source/switch1/runtime/srv_am.c` (library applets) | Eden (same commit), `src/core/hle/service/am/frontend/applet_software_keyboard.cpp`, `applet_software_keyboard_types.h` | GPL-2.0-or-later | Software keyboard config layouts, the initial text, the reply and text check flow |
| `packs/source/switch1/runtime/video.c`, `video_probs.h` | Eden (same commit), `src/video_core/host1x/` (`nvdec.cpp`, `nvdec_common.h`, `vic.cpp`, `vic.h`, `ffmpeg.cpp`, `codec_types.h`), `cdma_pusher.cpp`, `codecs/vp9.cpp`, `codecs/decoder.cpp` | GPL-2.0-or-later | The host1x command stream, NVDEC and VIC register layouts, VP9 frame header reconstruction and default probabilities, VIC slot and output surface layouts and the YUV conversion |
| `tools/ps4-ffmpeg.sh` (downloaded and built, not copied; linked into ps4 builds that set `THESEUS_PS4_FFMPEG`) | FFmpeg 9.1 (https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz, release signature checked) | LGPL-2.1-or-later | The VP9 decoder and parser, for Switch movies on the console |
| `packs/source/switch1/src/sysdata.rs` | Eden (same commit), `src/core/file_sys/system_archive/ng_word.cpp` | GPL-2.0-or-later | The word filter archive's file names and an empty word list |
| `packs/source/switch1/gpu/src/extract.rs` (`Yaz0`, `SARC`, `BNSH`, `BAHS`, `GLSLC` layouts) | peanuts-native (`dm/gfx/tools/shader_split.py`, container format documentation and offsets) | MIT | Clean-room Rust container extraction following documented Nintendo/NVN shader container layouts |

## License compatibility

Theseus is GPL-3.0-or-later. Compatible sources: MIT, BSD, Apache-2.0, zlib, ISC, LGPL,
GPL-3.0(-or-later), GPL-2.0-or-later. **Incompatible: GPL-2.0-only** (for example AnyPS5), which
may be read for facts and behaviour but not copied from.
