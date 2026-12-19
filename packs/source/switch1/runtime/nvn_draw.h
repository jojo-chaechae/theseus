// The draw state an NVN queue holds, tracked from command logs, and the driver's packed state
// objects decoded. The packings are the guest driver's own (README.md, "NVN state objects"):
// titles build state with the driver's setters and bind the packed words.
#pragma once
#include "nvn_commands.h"

enum {
    NVN_STAGES = 6, // vertex, fragment, geometry, tess control, tess evaluation, compute
    NVN_TARGETS = 8,
    NVN_ATTRIBS = 16,
    NVN_STREAMS = 16,
    NVN_VIEWPORTS = 16,
    NVN_UNIFORMS = 18,
    NVN_STORAGE = 16,
    NVN_TEXTURES = 32,
    NVN_IMAGES = 8,
};

typedef struct {
    uint64_t address, size;
} NvnRange;

typedef struct {
    uint64_t blend[NVN_TARGETS], depth_stencil;
    uint32_t color, channel_mask, polygon, multisample[6];
    uint32_t attrib[NVN_ATTRIBS], attribs;
    uint32_t stream[NVN_STREAMS][2], streams; // stride, divisor
    NvnRange vertex[NVN_STREAMS], uniform[NVN_STAGES][NVN_UNIFORMS], storage[NVN_STAGES][NVN_STORAGE];
    uint64_t texture[NVN_STAGES][NVN_TEXTURES], image[NVN_STAGES][NVN_IMAGES];
    NvnProgram program;
    uint64_t target[NVN_TARGETS], depth; // texture addresses, 0 unbound
    uint32_t targets;
    NvnImage target_image[NVN_TARGETS], depth_image; // their descriptions and views
    float viewport[NVN_VIEWPORTS][4], depth_range[NVN_VIEWPORTS][2], blend_color[4];
    int32_t scissor[NVN_VIEWPORTS][4];
    uint32_t stencil_ref[2], stencil_value_mask[2], stencil_mask[2]; // front, back
    float polygon_offset[3], line_width, point_size, depth_bounds[2];
    uint8_t depth_clamp, rasterizer_discard, depth_bounds_enable, primitive_restart;
    uint32_t restart_index;
    uint64_t texture_pool, sampler_pool;
} NvnState;

typedef enum { DRAW_ARRAYS, DRAW_ELEMENTS } NvnDrawKind;

typedef struct {
    NvnDrawKind kind;
    uint32_t mode, index_type, count, first, instances, base_instance; // first: arrays only
    int32_t base_vertex;
    uint64_t indices; // GPU address, elements only
    uint64_t pc;
} NvnDraw;

typedef struct {
    NvnState state;
    void (*draw)(void *user, const NvnState *, const NvnDraw *);
    // Commands the tracker keeps no state for (clears, copies, barriers, ...), with the state.
    void (*other)(void *user, const NvnState *, const NvnCommand *, const void *payload);
    void *user;
} NvnTracker;

void nvn_tracker_reset(NvnTracker *t);
// An NvnVisit over a queue's logs: commands update t->state, draws call t->draw.
void nvn_track(void *tracker, const NvnCommand *cmd, const void *payload);

// Decoded state objects. Each decoder fails loudly at pc on a value outside the NVN enums.
typedef struct {
    uint8_t target, advanced, eq_rgb, eq_alpha, src_rgb, dst_rgb, src_alpha, dst_alpha;
} NvnBlend;
typedef struct {
    uint8_t func, fail, depth_fail, depth_pass;
} NvnStencilFace;
typedef struct {
    uint8_t depth_test, depth_write, stencil_test, depth_func;
    NvnStencilFace front, back;
} NvnDepthStencil;
typedef struct {
    uint8_t cull, front_ccw, mode, offset_enables;
} NvnPolygon;
typedef struct {
    uint8_t blend_enable, logic_op, alpha_func;
} NvnColor;
typedef struct {
    uint8_t stream, valid;
    uint32_t offset, format;
} NvnAttrib;
typedef struct {
    uint8_t enable, alpha_to_coverage, samples, raster_samples;
} NvnMultisample;

void nvn_decode_blend(uint64_t word, NvnBlend *out, uint64_t pc);
void nvn_decode_depth_stencil(uint64_t word, NvnDepthStencil *out, uint64_t pc);
void nvn_decode_polygon(uint32_t word, NvnPolygon *out, uint64_t pc);
void nvn_decode_color(uint32_t word, NvnColor *out, uint64_t pc);
void nvn_decode_attrib(uint32_t word, NvnAttrib *out);
void nvn_decode_multisample(const uint32_t words[6], NvnMultisample *out, uint64_t pc);
// Stage index of a bound program: its code's GPU address (the program header, SPH) and its
// SPH shader type (1 vertex, 2 tess control, 3 tess evaluation, 4 geometry, 5 fragment).
uint32_t nvn_program_stage(const NvnProgram *p, uint32_t index, uint64_t *code, uint64_t pc);
// The code's GPU address of a bound compute program (no program header) and its constant pool's.
uint64_t nvn_compute_stage(const NvnProgram *p, uint64_t *pool, uint64_t pc);
// Validates a draw's primitive mode and index type.
void nvn_check_draw(const NvnDraw *draw);
// THESEUS_NVN_DRAWS: run every submitted log through a tracker and the decoders.
void nvn_draws_check(const NvnOp *op);

// A program stage translated by the renderer's translator (rt/src/nvn_programs.rs).
typedef struct {
    uint64_t hash; // of its SPIR-V, naming its compiled binary
    uint32_t cbufs, inputs, outputs, textures, storage, depth;
    uint32_t texture_cbuf[32], texture_offset[32]; // UINT32_MAX: the texture constant buffer
    uint32_t storage_offset[16]; // descriptor offsets in constant buffer 0
    uint32_t cbuf_reach[18]; // bytes readable from each constant buffer's start, UINT32_MAX: all
    // A second constant buffer word each texture's handle is ORed with (the sampler half of a
    // bindless handle): buffer << 16 | byte offset, UINT32_MAX none.
    uint32_t texture_or[32];
} NvnShaderInfo;
// kind: SPH type (1 vertex, 5 fragment). attribs[32]: 0 float, 1 signed, 2 unsigned.
// outputs[8]: 0 float, 1 16-bit unorm, 2 signed, 3 unsigned.
void switch1_nvn_shader(uint32_t kind, uint64_t code, const uint8_t *attribs, const uint8_t *outputs,
                        uint32_t depth_minus_one_to_one, NvnShaderInfo *out);
// switch1_nvn_shader plus the stage's compiled binary for this console's GPU: 1 with *binary
// and *size set, 0 when the shader cache lacks it. The binary lives for the process.
int switch1_nvn_program(uint32_t kind, uint64_t code, const uint8_t *attribs, const uint8_t *outputs,
                        uint32_t depth_minus_one_to_one, NvnShaderInfo *out, const uint8_t **binary,
                        size_t *size);
// switch1_nvn_program for the compute program at `code`, launched with workgroup block[3] and
// `shared` bytes of shared memory.
int switch1_nvn_compute(uint64_t code, const uint32_t *block, uint32_t shared, NvnShaderInfo *out,
                        const uint8_t **binary, size_t *size);
// A texture header's first level (rt/src/nvn_textures.rs).
typedef struct {
    uint64_t address, guest_size; // GPU address, guest bytes of the first level
    uint32_t vk_format; // ASTC decodes to R8G8B8A8, Z24S8 to R32 float
    uint32_t width, height, bytes, block_width, block_height; // bytes per block, block texels
    uint32_t swizzle[4]; // sources of X-W: 0 zero, 2-5 R-A, 6 and 7 one
    uint32_t layers; // 1 for a single layer
    uint32_t min_level; // the first level sampled
    uint32_t depth; // slices of a 3D texture's first level, one after another; 1 for 2D
    uint32_t cube; // 1 for a cube map (layers counts faces, 6 per cube)
} NvnTexture;
// 1 and *out set, or 0 for a header the backend cannot sample.
int switch1_nvn_texture(const uint32_t *words, NvnTexture *out);
// The first level as rows of blocks `pitch` bytes apart, `rows` at most; 1, or 0.
int switch1_nvn_texture_read(const uint32_t *words, uint8_t *dst, uint32_t pitch, uint32_t rows);
// Screenshots for --shots (rt/src/portable.rs): whether one is due this second, and writing
// one from RGBA8 rows `pitch` bytes apart.
int switch1_shot_due(void);
void switch1_shot(const uint8_t *pixels, uint32_t width, uint32_t height, uint32_t pitch);
// Writes RGBA8 rows as <shots>/<name> when --shots capture is on.
void switch1_dump(const char *name, const uint8_t *pixels, uint32_t width, uint32_t height, uint32_t pitch);
// The attribute type code for an NVN vertex format.
uint8_t nvn_attrib_type(uint32_t format);
