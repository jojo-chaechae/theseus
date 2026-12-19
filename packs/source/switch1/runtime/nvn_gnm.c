// The GNM backend for THESEUS_NVN_REPLACE=gnm: NVN command logs become PM4 for the console's
// GPU through opengnm, with no Maxwell methods and no Vulkan in between. Built only where the
// build supplies opengnm (THESEUS_GNM). Counter reports and syncs behave as in the null backend.
//
// Each queue's logs run through a tracker (nvn_draw.c). A draw emits its whole state: the
// program's compiled stages (shader cache binaries, rt/src/nvn_programs.rs), descriptor
// tables in the translator's binding layout, a fetch shader and vertex table, render targets,
// fixed function state, then the draw. Draws collect in one of a ring of command buffers
// (each with its own transient arena), submitted at each queue submit, at present, and when
// the buffer or arena fills, without waiting: begin() waits for a slot's previous serial
// before reusing it, so the CPU builds the next buffer while the GPU runs earlier ones.
// Places that then touch GPU-written memory on the CPU, and the guest-visible completions
// (a fenced sync waited on, QueueFinish), wait for the relevant serial explicitly; see
// gpu_idle(), nvn_gnm_fence_wait() and the guest-write ranges below. THESEUS_NVN_GNM_SYNC=1
// (a debugging aid for A/B runs) restores waiting at every submit.
// Textures resolve through the pools the guest driver fills: one whose memory a render target
// covers samples the target, others are untiled once into linear memory (rt/src/
// nvn_textures.rs), first level only. THESEUS_NVN_GNM_PEEK=1 renders color targets
// as linear RGBA8 and shows the one drawn most in a frame at present.
#if defined(THESEUS_GNM) && defined(THESEUS_PAL_ORBIS)
#include "horizon.h"
#include "nvn_draw.h"
#include "theseus/pal.h"
#define PROF_T() __builtin_ia32_rdtsc() // debug

#include <gnm.h>
#include <gnm_helpers.h>
#include <gpuaddr.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int32_t sceVideoOutSubmitFlip(int32_t handle, int32_t buffer, uint32_t mode, int64_t arg);
uint64_t sceKernelGetDirectMemorySize(void);
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, uint64_t len, uint64_t align, int type, int64_t *phys);
int sceKernelMapDirectMemory(void **addr, uint64_t len, int prot, int flags, int64_t phys, uint64_t align);

enum {
    DISPLAY_BUFFERS = 4,
    DISPLAY_W = 1920,
    DISPLAY_H = 1080,
    DCB_BYTES = 0x3f0000, // under the 4 MiB a submit takes
    DCB_DRAW_RESERVE = 64 * 1024,
    RING_SLOTS = 12, // command buffers (and arenas) in flight at once
    ARENA_BYTES = 64 << 20, // per ring slot
    HEAP_BYTES = 32 << 20,
    ZEROS_BYTES = 64 * 1024,
    STAGES = 1024,
    TARGETS = 1024,
    FETCH_VARIANTS = 8,
    MAX_SLOTS = 32,
    MAX_SEMANTICS = 32,
    QUEUES = 8,
    PREFAULTED = 16384,
    BINDING = 64, // bytes per descriptor table binding
    TEXTURE_BINDING = 18,
    STORAGE_BINDING = 50,
    TEXTURE_ENTRIES = 16384,
    TEXTURE_CHUNK = 64 << 20,
};
#define TEXTURE_BUDGET (1024ull << 20)

// PM4 type 3 header, and the registers written directly.
#define PM4(op, n) (3u << 30 | ((uint32_t)(n) & 0x3fff) << 16 | (uint32_t)(op) << 8)
enum {
    OP_EVENT_WRITE = 0x46,
    OP_ACQUIRE_MEM = 0x58,
    OP_SET_CONTEXT_REG = 0x69,
    OP_SET_SH_REG = 0x76,
    REG_USER_DATA_PS_0 = 0xb030,
    REG_USER_DATA_VS_0 = 0xb130,
    REG_USER_DATA_CS_0 = 0xb900,
    REG_PA_SC_WINDOW_OFFSET = 0x28200,
    REG_PA_SC_WINDOW_SCISSOR_TL = 0x28204,
    REG_PA_SC_WINDOW_SCISSOR_BR = 0x28208,
    REG_PA_SC_GENERIC_SCISSOR_TL = 0x28240,
    REG_PA_SC_GENERIC_SCISSOR_BR = 0x28244,
    REG_PA_SC_VPORT_SCISSOR_0_TL = 0x28250,
    REG_PA_SC_VPORT_SCISSOR_0_BR = 0x28254,
    REG_VGT_INDX_OFFSET = 0x28408,
    REG_VGT_RESET_INDX = 0x2840c,
    REG_DB_SHADER_CONTROL = 0x2880c,
    REG_PA_CL_CLIP_CNTL = 0x28810,
    REG_VGT_RESET_EN = 0x28a94,
    REG_POLY_OFFSET_DB_FMT_CNTL = 0x28b78,
    // Usage slot API slots of the base vertex and start instance constants.
    APISLOT_BASE_VERTEX = 0xfe,
    APISLOT_START_INSTANCE = 0xff,
};

// ---- Formats --------------------------------------------------------------------------------

typedef enum { K_UNORM, K_SNORM, K_UINT, K_SINT, K_FLOAT, K_UFLOAT } Kind;

typedef struct {
    uint8_t surf, num; // GNM data and number format (buffer and image share 1-0xe)
    uint8_t n, bytes; // components, element bytes
    uint8_t bits[4]; // per component, from the lowest bits
    uint8_t kind, bgr, srgb;
} Fmt;

#define F(s, num, n, bytes, b0, b1, b2, b3, k) {s, num, n, bytes, {b0, b1, b2, b3}, k, 0, 0}
enum { NUM_UNORM = 0, NUM_SNORM = 1, NUM_UINT = 4, NUM_SINT = 5, NUM_FLOAT = 7, NUM_SRGB = 9 };

// NVN formats (README.md, "NVN state objects") as GNM formats; the three-component 8- and
// 16-bit ones fetch as four components with W one.
static int nvn_format(uint32_t f, Fmt *out) {
    static const Fmt table[] = {
        [0x01] = F(1, NUM_UNORM, 1, 1, 8, 0, 0, 0, K_UNORM),
        [0x02] = F(1, NUM_SNORM, 1, 1, 8, 0, 0, 0, K_SNORM),
        [0x03] = F(1, NUM_UINT, 1, 1, 8, 0, 0, 0, K_UINT),
        [0x04] = F(1, NUM_SINT, 1, 1, 8, 0, 0, 0, K_SINT),
        [0x05] = F(2, NUM_FLOAT, 1, 2, 16, 0, 0, 0, K_FLOAT),
        [0x06] = F(2, NUM_UNORM, 1, 2, 16, 0, 0, 0, K_UNORM),
        [0x07] = F(2, NUM_SNORM, 1, 2, 16, 0, 0, 0, K_SNORM),
        [0x08] = F(2, NUM_UINT, 1, 2, 16, 0, 0, 0, K_UINT),
        [0x09] = F(2, NUM_SINT, 1, 2, 16, 0, 0, 0, K_SINT),
        [0x0a] = F(4, NUM_FLOAT, 1, 4, 32, 0, 0, 0, K_FLOAT),
        [0x0b] = F(4, NUM_UINT, 1, 4, 32, 0, 0, 0, K_UINT),
        [0x0c] = F(4, NUM_SINT, 1, 4, 32, 0, 0, 0, K_SINT),
        [0x0d] = F(3, NUM_UNORM, 2, 2, 8, 8, 0, 0, K_UNORM),
        [0x0e] = F(3, NUM_SNORM, 2, 2, 8, 8, 0, 0, K_SNORM),
        [0x0f] = F(3, NUM_UINT, 2, 2, 8, 8, 0, 0, K_UINT),
        [0x10] = F(3, NUM_SINT, 2, 2, 8, 8, 0, 0, K_SINT),
        [0x11] = F(5, NUM_FLOAT, 2, 4, 16, 16, 0, 0, K_FLOAT),
        [0x12] = F(5, NUM_UNORM, 2, 4, 16, 16, 0, 0, K_UNORM),
        [0x13] = F(5, NUM_SNORM, 2, 4, 16, 16, 0, 0, K_SNORM),
        [0x14] = F(5, NUM_UINT, 2, 4, 16, 16, 0, 0, K_UINT),
        [0x15] = F(5, NUM_SINT, 2, 4, 16, 16, 0, 0, K_SINT),
        [0x16] = F(0xb, NUM_FLOAT, 2, 8, 32, 32, 0, 0, K_FLOAT),
        [0x17] = F(0xb, NUM_UINT, 2, 8, 32, 32, 0, 0, K_UINT),
        [0x18] = F(0xb, NUM_SINT, 2, 8, 32, 32, 0, 0, K_SINT),
        [0x19] = F(0xa, NUM_UNORM, 3, 3, 8, 8, 8, 0, K_UNORM),
        [0x1a] = F(0xa, NUM_SNORM, 3, 3, 8, 8, 8, 0, K_SNORM),
        [0x1b] = F(0xa, NUM_UINT, 3, 3, 8, 8, 8, 0, K_UINT),
        [0x1c] = F(0xa, NUM_SINT, 3, 3, 8, 8, 8, 0, K_SINT),
        [0x1d] = F(0xc, NUM_FLOAT, 3, 6, 16, 16, 16, 0, K_FLOAT),
        [0x1e] = F(0xc, NUM_UNORM, 3, 6, 16, 16, 16, 0, K_UNORM),
        [0x1f] = F(0xc, NUM_SNORM, 3, 6, 16, 16, 16, 0, K_SNORM),
        [0x20] = F(0xc, NUM_UINT, 3, 6, 16, 16, 16, 0, K_UINT),
        [0x21] = F(0xc, NUM_SINT, 3, 6, 16, 16, 16, 0, K_SINT),
        [0x22] = F(0xd, NUM_FLOAT, 3, 12, 32, 32, 32, 0, K_FLOAT),
        [0x23] = F(0xd, NUM_UINT, 3, 12, 32, 32, 32, 0, K_UINT),
        [0x24] = F(0xd, NUM_SINT, 3, 12, 32, 32, 32, 0, K_SINT),
        [0x25] = F(0xa, NUM_UNORM, 4, 4, 8, 8, 8, 8, K_UNORM),
        [0x26] = F(0xa, NUM_SNORM, 4, 4, 8, 8, 8, 8, K_SNORM),
        [0x27] = F(0xa, NUM_UINT, 4, 4, 8, 8, 8, 8, K_UINT),
        [0x28] = F(0xa, NUM_SINT, 4, 4, 8, 8, 8, 8, K_SINT),
        [0x29] = F(0xc, NUM_FLOAT, 4, 8, 16, 16, 16, 16, K_FLOAT),
        [0x2a] = F(0xc, NUM_UNORM, 4, 8, 16, 16, 16, 16, K_UNORM),
        [0x2b] = F(0xc, NUM_SNORM, 4, 8, 16, 16, 16, 16, K_SNORM),
        [0x2c] = F(0xc, NUM_UINT, 4, 8, 16, 16, 16, 16, K_UINT),
        [0x2d] = F(0xc, NUM_SINT, 4, 8, 16, 16, 16, 16, K_SINT),
        [0x2e] = F(0xe, NUM_FLOAT, 4, 16, 32, 32, 32, 32, K_FLOAT),
        [0x2f] = F(0xe, NUM_UINT, 4, 16, 32, 32, 32, 32, K_UINT),
        [0x30] = F(0xe, NUM_SINT, 4, 16, 32, 32, 32, 32, K_SINT),
        [0x37] = F(0xa, NUM_UNORM, 3, 4, 8, 8, 8, 8, K_UNORM), // RGBX8_SRGB
        [0x38] = F(0xa, NUM_UNORM, 4, 4, 8, 8, 8, 8, K_UNORM), // RGBA8_SRGB
        [0x3d] = F(9, NUM_UNORM, 4, 4, 10, 10, 10, 2, K_UNORM),
        [0x3e] = F(9, NUM_UINT, 4, 4, 10, 10, 10, 2, K_UINT),
        [0x3f] = F(6, NUM_FLOAT, 3, 4, 11, 11, 10, 0, K_UFLOAT),
        [0x69] = F(9, NUM_SNORM, 4, 4, 10, 10, 10, 2, K_SNORM),
        [0x9a] = F(0xa, NUM_UNORM, 4, 4, 8, 8, 8, 8, K_UNORM), // BGRA8
    };
    if (f >= sizeof table / sizeof table[0] || !table[f].surf) return 0;
    *out = table[f];
    out->srgb = f == 0x37 || f == 0x38;
    out->bgr = f == 0x9a;
    return 1;
}

static GnmDataFormat gnm_format(const Fmt *f, int image) {
    GnmDataFormat d;
    d.asuint = 0;
    d.surfacefmt = (GnmImageFormat)f->surf;
    d.chantype = (GnmImgNumFormat)(image && f->srgb ? NUM_SRGB : f->num);
    GnmChannel sel[4] = {GNM_CHAN_X, GNM_CHAN_Y, GNM_CHAN_Z, GNM_CHAN_W};
    for (int i = f->n; i < 4; i++) sel[i] = i == 3 ? GNM_CHAN_CONSTANT1 : GNM_CHAN_CONSTANT0;
    if (f->bgr) sel[0] = GNM_CHAN_Z, sel[2] = GNM_CHAN_X;
    d.chanx = sel[0], d.chany = sel[1], d.chanz = sel[2], d.chanw = sel[3];
    return d;
}

// Bits of an unsigned float with `mantissa` mantissa bits and a 5-bit exponent.
static uint32_t ufloat(float v, int mantissa) {
    if (!(v > 0)) return 0;
    uint32_t b;
    memcpy(&b, &v, 4);
    int e = (int)(b >> 23 & 0xff) - 127 + 15;
    if (e >= 31) return (31u << mantissa) - 1; // largest finite
    if (e <= 0) return 0;
    return (uint32_t)e << mantissa | (b & 0x7fffff) >> (23 - mantissa);
}

// FP16 bits to unsigned-float bits with `mbits` mantissa bits, ufloat(half) without the
// float round trip: both share exponent bias 15 and ufloat truncates the mantissa, so a
// normal half is (exp << mbits) | mantissa >> (10 - mbits); sign, subnormal (< 2^-14),
// inf (-> largest code) and nan (-> 0) follow ufloat's rules above.
static uint32_t half_ufloat(uint32_t h, int mbits) {
    if (h & 0x8000) return 0;
    uint32_t e = h >> 10 & 31, m = h & 1023;
    if (!e) return 0;
    if (e == 31) return m ? 0 : (31u << mbits) - 1;
    return e << mbits | m >> (10 - mbits);
}

static uint32_t half(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t sign = b >> 16 & 0x8000;
    int e = (int)(b >> 23 & 0xff) - 127 + 15;
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) return sign;
    return sign | (uint32_t)e << 10 | (b & 0x7fffff) >> 13;
}

static uint32_t channel_bits(float f, uint32_t i, int bits, Kind k) {
    uint64_t max = bits >= 32 ? 0xffffffffull : (1ull << bits) - 1;
    switch (k) {
    case K_UNORM: return (uint32_t)(f <= 0 ? 0 : f >= 1 ? max : (uint64_t)(f * (float)max + 0.5f));
    case K_SNORM: {
        float m = (float)(max >> 1);
        float v = f < -1 ? -1 : f > 1 ? 1 : f;
        return (uint32_t)(int32_t)lrintf(v * m) & (uint32_t)max;
    }
    case K_UINT: case K_SINT: return i & (uint32_t)max;
    case K_FLOAT: {
        if (bits == 32) {
            uint32_t b;
            memcpy(&b, &f, 4);
            return b;
        }
        return half(f);
    }
    case K_UFLOAT: return ufloat(f, bits - 5);
    }
    return 0;
}

// A clear color in a format's bits, as up to four words; 0 if the format has none.
static uint32_t pack(const Fmt *f, const float rgba[4], const uint32_t ints[4], uint32_t out[4]) {
    float c[4] = {rgba[0], rgba[1], rgba[2], rgba[3]};
    uint32_t n[4] = {ints[0], ints[1], ints[2], ints[3]};
    if (f->bgr) {
        float t = c[0];
        c[0] = c[2], c[2] = t;
        uint32_t u = n[0];
        n[0] = n[2], n[2] = u;
    }
    memset(out, 0, 16);
    uint32_t comps = f->bits[3] || f->n == 4 ? 4 : f->n;
    uint32_t bit = 0;
    for (uint32_t i = 0; i < comps; i++) {
        int b = f->bits[i];
        if (!b) continue;
        uint64_t v = channel_bits(c[i], n[i], b, (Kind)f->kind);
        out[bit / 32] |= (uint32_t)(v << (bit % 32));
        bit += (uint32_t)b;
    }
    return f->bytes;
}

// ---- State --------------------------------------------------------------------------------

typedef struct {
    uint8_t modes[MAX_SEMANTICS];
    uint32_t rate[2];
    GnmVsStageRegisters regs;
    void *fetch;
} Fetch;

typedef struct {
    uint64_t code;
    uint8_t kind, depth, used;
    uint8_t types[40]; // attributes (32) or outputs (8)
    int ok; // has a binary
    NvnShaderInfo info;
    uint64_t pool; // its constant pool's GPU address
    GnmVsStageRegisters vs;
    GnmPsStageRegisters ps;
    GnmCsStageRegisters cs;
    uint32_t block[3], shared; // a compute program's launch shape
    GnmInputUsageSlot slots[MAX_SLOTS];
    uint32_t nslots;
    GnmVertexInputSemantic inputs[MAX_SEMANTICS];
    uint32_t ninputs;
    GnmVertexExportSemantic exports[MAX_SEMANTICS];
    uint32_t nexports;
    GnmPixelInputSemantic psin[MAX_SEMANTICS];
    uint32_t npsin;
    Fetch fetch[FETCH_VARIANTS];
    uint32_t nfetch;
} Stage;

// A color texture with several levels: one GCN mip chain (every layer of level 0, then of
// level 1, ...) laid out by GPA. Its levels' and layers' render targets point into it and a
// header samples it whole, as titles read the levels a pass drew at explicit levels of detail.
typedef struct {
    uint64_t pool, offset;
    uint32_t format, width, height, layers, levels; // width and height of level 0
    uint8_t *block;
    uint64_t written; // as Target's, for any of its levels
    uint64_t sampled; // g.drain + 1 when sampled since the last drain (any level)
    GnmTexture tex; // every level and layer, base address set
} Chain;
#define CHAINS 64

typedef struct {
    uint64_t texture; // texture object address, 0 free
    uint64_t pool, offset; // its storage: titles reuse texture objects for other storage
    uint32_t format, width, height, depth_target;
    uint32_t level, layer; // the view's: width and height are the level's
    int32_t display; // display buffer, -1 none
    Fmt fmt;
    GnmRenderTarget rt;
    GnmDepthRenderTarget drt;
    uint8_t *base;
    uint64_t size, stencil_offset; // stencil_offset 0: none
    // Layered textures keep their layers in one block, `slice` bytes apart: the game samples
    // them as one array (layer `layer` is at block + layer * slice).
    uint8_t *block;
    uint32_t layers;
    uint64_t slice;
    uint32_t zbits; // depth bits written by clears: 16, 24 or 32 (float)
    uint32_t draws; // this frame
    const uint8_t *host; // the guest memory it stands for, NULL unknown
    uint64_t written; // g.flushed + 1 when drawn to since the last CB/DB flush
    uint64_t sampled; // g.drain + 1 when sampled since the last drain
    uint64_t stamp; // g.stamp when last drawn to or cleared
    uint16_t *aliases; // other targets at the same storage (pool+offset or host), built lazily
    uint32_t naliases;
    uint64_t aliases_epoch; // g.target_epoch when aliases was built
    Chain *chain; // the mip chain it is a level and layer of, NULL none
} Target;

// A texture header seen: what it samples.
typedef struct {
    uint32_t words[8], used, level;
    uint64_t epoch; // g.target_epoch when the render targets were last matched
    const Target *target; // the render target it samples, else decoded
    uint8_t tsharp[32], decoded[32]; // T# now, T# of the decoded copy
    int has_decoded, ok;
    // The decoded copy's memory, and a sampled hash of the guest bytes it was decoded from:
    // guest memory written since (by the CPU, say) decodes again into the same memory.
    uint8_t *mem;
    uint64_t mem_size, va, guest_size, print, checked; // checked: next g.frame at which to recompare the print
    uint64_t fit_aliasmax, fit_mine; // alias-fit memo: stamps the cached verdict was computed at
    int fit_stale, fit_valid;
} TextureEntry;

static struct {
    int open, out_open, dcb_open, peek, upper_left, zero_to_one, white_textures, sync;
    uint32_t chunk, chunk_draws;
    GnmVideoOut out;
    GnmDirectMemory dcbmem[RING_SLOTS], labels, heapmem, tsmem, tsdmem;
    volatile uint64_t *label;
    volatile uint64_t *tsclock; // debug: per-serial chunk-end GPU clocks (ring of 256)
    volatile uint64_t *tsdraw; // debug: TSDRAW timeline stamps
    uint64_t serial, frame; // serial: the last submitted serial, written to the one label
    uint64_t slot_serial[RING_SLOTS]; // the last serial submitted into each ring slot
    int ring_at; // the slot being built, -1 none
    GnmCommandBuffer cmd;
    uint8_t *arena; // the current slot's arena (arenas[])
    uint8_t *arenas[RING_SLOTS];
    uint64_t arena_used;
    uint8_t *heap;
    uint64_t heap_used;
    uint8_t *zeros, *white;
    uint8_t dummy_texture[48]; // T# and S#
    uint64_t uniform_updates;
    uint64_t drain, flushed, target_epoch, stamp; // drain/flushed: barrier epochs (see barrier_)
    int need_drain, need_inv; // a draw/dispatch ran since the last drain; a WRITE_DATA invalidate is owed
    int trace_draw, tracing; // tracing: the frame before a dump logs its passes
    TextureEntry *textures;
    uint8_t *texture_chunk;
    uint64_t texture_chunk_size, texture_chunk_used, texture_bytes, textures_decoded, textures_aliased,
        textures_redecoded;
    uint32_t display_waited; // display buffers waited for in this command buffer
    // Render targets bound in this command buffer, to rebind only on change.
    const Target *bound[NVN_TARGETS], *bound_depth;
    int bound_valid;
    // Fixed-function state emitted in this command buffer, to re-emit only on change
    // (draw bursts repeat it; each Set* packet costs a lib call and PM4 space).
    // Reset at begin(); the show/clear paths flush to a new buffer before drawing.
    struct {
        uint32_t filled; // per-group validity bits, cleared with the struct at begin()
        uint32_t prim, rate0, rate1, mask, db_control, clip_cntl, vgt_reset, vgt_indx, indx_offset, ninstances;
        const Stage *vs, *ps;
        const Fetch *fetch;
        uint32_t ud_vtab, ud_ptab, ud_bv, ud_si; // user-data emission cache
        const Stage *ud_vs, *ud_ps;
        const Fetch *ud_fetch;
        void *ud_vtable;
        uint64_t blend_word[NVN_TARGETS];
        uint32_t blend_en[NVN_TARGETS];
        uint8_t blend_valid[NVN_TARGETS];
        GnmBlendControl blend[NVN_TARGETS];
        int blend_orb; // orb blend override mode the cached blend controls were built with
        float blend_color[4];
        GnmDepthStencilControl dsc;
        GnmPrimitiveSetup psu;
        GnmSetViewportInfo vp;
        int32_t scissor[4];
        uint32_t scissor_br;
    } bst;
    Stage stages[STAGES];
    Target targets[TARGETS];
    Chain chains[CHAINS];
    uint64_t queue[QUEUES];
    NvnTracker tracker[QUEUES];
    struct {
        const void *p;
        uint64_t size;
    } prefaulted[PREFAULTED];
    uint64_t prefault_generation;
    // Per-frame and total counts.
    uint64_t draws, skipped_miss, skipped_target, skipped_other, flushes, clears, dispatches, skipped_compute;
} g;
static uint64_t white_hash; static int white_now; static uint32_t white_k = ~0u; // debug
static uint8_t pattern_textures[6][48]; // debug

static int first_time(uint64_t key) {
    static uint64_t seen[1024];
    uint64_t h = key * 0x9e3779b97f4a7c15ull | 1;
    for (uint32_t i = (uint32_t)(h >> 54), n = 0; n < 1024; i = (i + 1) % 1024, n++) {
        if (seen[i] == h) return 0;
        if (!seen[i]) {
            seen[i] = h;
            return 1;
        }
    }
    return 0;
}

#define ONCE(key, ...)                                                                                                 \
    do {                                                                                                               \
        if (first_time(key)) rt_log("theseus: switch1: GNM: " __VA_ARGS__);                                             \
    } while (0)

// ---- Memory ---------------------------------------------------------------------------------

static void *direct(uint64_t size, uint64_t align) {
    GnmDirectMemory m;
    if (sceGnmDirectMemoryAllocate(&m, (size + 0xffff) & ~0xffffull, align < 0x10000 ? 0x10000 : align,
                                   GNM_DIRECT_MEMORY_TYPE_WC_GARLIC, GNM_PROT_CPU_GPU_RW) != GNM_ERROR_OK)
        rt_fatal("switch1: GNM: no direct memory for %#" PRIx64 " bytes", size);
    return m.mapped;
}

static void *heap_alloc(uint64_t size, uint64_t align) {
    uint64_t at = (g.heap_used + align - 1) & ~(align - 1);
    if (at + size > HEAP_BYTES) rt_fatal("switch1: GNM: shader heap full (%#" PRIx64 " bytes)", at + size);
    g.heap_used = at + size;
    return g.heap + at;
}

// Transient data for the command buffer being built; draws reserve their worst case first.
static void *arena_alloc(uint64_t size) {
    uint64_t at = (g.arena_used + 255) & ~255ull;
    if (at + size > ARENA_BYTES) rt_fatal("switch1: GNM: arena overflow inside a draw (%#" PRIx64 ")", at + size);
    g.arena_used = at + size;
    return g.arena + at;
}

// An arena holds descriptor tables, which shaders address with 32 bits: below 4 GiB. Slot 0
// keeps the historical hint; the others step down by one arena each, and open_display()
// checks the mapped ranges are disjoint (the kernel may relocate a busy hint).
static uint8_t *low_arena(int slot) {
    int64_t phys;
    if (sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), ARENA_BYTES, 64 * 1024,
                                      GNM_DIRECT_MEMORY_TYPE_WC_GARLIC, &phys))
        rt_fatal("switch1: GNM: no direct memory for arena %d", slot);
    void *at = (void *)(uintptr_t)(0xd0000000u - slot * ARENA_BYTES);
    if (sceKernelMapDirectMemory(&at, ARENA_BYTES, 0x33, 0, phys, 64 * 1024))
        rt_fatal("switch1: GNM: arena %d map failed", slot);
    if ((uint64_t)(uintptr_t)at + ARENA_BYTES > 1ull << 32)
        rt_fatal("switch1: GNM: arena %d at %p is above 4 GiB", slot, at);
    return at;
}

// The page-table generation both memos below validate against: the pack's GPU
// page table (srv_nvdrv) plus the PAL's host decommit counter. Either changing
// invalidates cached host translations and prefault records alike (a decommitted
// page must never be touched, by the CPU or handed to the GPU).
static uint64_t maps_generation(void) {
    return __atomic_load_n(&gpu_maps_generation, __ATOMIC_ACQUIRE) +
           __atomic_load_n(&pal_maps_generation, __ATOMIC_ACQUIRE);
}

// Guest memory a draw reads, committed first: the GPU cannot fault pages in. Ranges done
// since the last page table change are remembered.
static void prefault(const void *p, uint64_t size) {
    uint64_t gen = maps_generation();
    if (g.prefault_generation != gen) {
        g.prefault_generation = gen;
        memset(g.prefaulted, 0, sizeof g.prefaulted);
    }
    uint64_t h = ((uint64_t)(uintptr_t)p ^ size * 0x9e3779b97f4a7c15ull) * 0xff51afd7ed558ccdull;
    for (uint32_t i = (uint32_t)(h >> 50), n = 0; n < 16; i = (i + 1) % PREFAULTED, n++) {
        if (g.prefaulted[i].p == p && g.prefaulted[i].size >= size) return;
        if (!g.prefaulted[i].p) {
            pal_prefault(p, size);
            g.prefaulted[i].p = p, g.prefaulted[i].size = size;
            return;
        }
    }
    pal_prefault(p, size);
}

// The host address of guest GPU memory at va, at most size bytes of it in one mapping
// (*avail); NULL when va is unmapped. Called with the page table held.
static uint8_t *guest(uint64_t va, uint64_t size, uint64_t *avail) {
    *avail = 0;
    if (!va || !size) return NULL;
    uint64_t n = gpu_mapped(va, size);
    if (!n) return NULL;
    uint8_t *p = gpu_translate(va, n);
    prefault(p, n);
    *avail = n;
    return p;
}

// ---- Command buffer -------------------------------------------------------------------------

static void emit(const uint32_t *w, uint32_t n) {
    memcpy(g.cmd.cmdptr, w, 4ull * n);
    g.cmd.cmdptr += n;
}

static void sh_reg(uint32_t reg, uint32_t value) {
    uint32_t w[] = {PM4(OP_SET_SH_REG, 1), (reg - 0xb000) >> 2, value};
    emit(w, 3);
}

static void ctx_reg(uint32_t reg, uint32_t value) {
    uint32_t w[] = {PM4(OP_SET_CONTEXT_REG, 1), (reg - 0x28000) >> 2, value};
    emit(w, 3);
}

// Waits for draws and dispatches, writes back and invalidates every GPU cache.
static uint64_t prof_bsite[4096]; // debug: barrier() calls by line
static int nobarrier(void) { // debug: THESEUS_NVN_GNM_NOBARRIER=<mask> skips barrier classes (1 drain, 2 flush, 4 inv, 8 full, 15 all)
    static int mask = -1;
    if (mask < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_NOBARRIER");
        mask = e ? (int)strtol(e, NULL, 0) : 0;
    }
    return mask;
}
static void barrier_(void) {
    uint32_t coher = 1u << 18 /* TC_WB */ | 1u << 22 /* TCL1 */ | 1u << 23 /* TC */ | 1u << 25 /* CB */ |
                     1u << 26 /* DB */ | 1u << 27 /* K$ */ | 1u << 29 /* I$ */ | 0x7fc0 /* CB0-7, DB bases */;
    uint32_t w[] = {PM4(OP_EVENT_WRITE, 0), 0x10 | 4u << 8, // PS_PARTIAL_FLUSH
                    PM4(OP_EVENT_WRITE, 0), 0x07 | 4u << 8, // CS_PARTIAL_FLUSH
                    PM4(OP_ACQUIRE_MEM, 5), coher, 0xffffffff, 0xff, 0, 0, 0xa};
    if (!(nobarrier() & 8)) emit(w, 11); // debug
    g.drain++, g.flushed++;
    g.need_drain = 0, g.need_inv = 0;
}
#define barrier() (prof_bsite[__LINE__ & 4095]++, barrier_()) // debug: count by callsite line

// Narrowed barriers. Two epochs gate target visibility, and a narrowed barrier must
// not bump the epoch it does not satisfy:
//   g.drain    bumped by any partial flush: prior shader reads are done (WAR: a target
//              sampled since the last drain must not be overwritten yet).
//   g.flushed  bumped only by barriers that flush color/depth and invalidate TC/TCL1:
//              prior target writes are visible to sampling (RAW).
// A full barrier_() bumps both. ~1430 full barriers/frame (uniform updates alone
// 780) each drain the pipes plus write back and invalidate all of L2; most sites
// need only one of the two effects.
static void drain_barrier_(void) { // WAR: stall the shader pipes, touch no caches
    uint32_t w[] = {PM4(OP_EVENT_WRITE, 0), 0x10 | 4u << 8, // PS_PARTIAL_FLUSH
                    PM4(OP_EVENT_WRITE, 0), 0x07 | 4u << 8}; // CS_PARTIAL_FLUSH
    if (!(nobarrier() & 1)) emit(w, 4); // debug
    g.drain++;
    g.need_drain = 0;
}
#define drain_barrier() (prof_bsite[__LINE__ & 4095]++, drain_barrier_()) // debug

static void flush_barrier_(void) { // RAW: flush CB/DB + invalidate TC/TCL1 (no K$, I$)
    uint32_t coher = 1u << 18 /* TC_WB */ | 1u << 22 /* TCL1 */ | 1u << 23 /* TC */ | 1u << 25 /* CB */ |
                     1u << 26 /* DB */ | 0x7fc0 /* CB0-7, DB bases */;
    if (nobarrier() & 16) coher &= ~(1u << 23); // debug: TC-strip bound
    uint32_t w[] = {PM4(OP_EVENT_WRITE, 0), 0x10 | 4u << 8, // PS_PARTIAL_FLUSH
                    PM4(OP_EVENT_WRITE, 0), 0x07 | 4u << 8, // CS_PARTIAL_FLUSH
                    PM4(OP_ACQUIRE_MEM, 5), coher, 0xffffffff, 0xff, 0, 0, 0xa};
    if (!(nobarrier() & 2)) emit(w, 11); // debug
    g.drain++, g.flushed++;
}
#define flush_barrier() (prof_bsite[__LINE__ & 4095]++, flush_barrier_()) // debug

static void inv_barrier_(void) { // invalidate shader caches only; bumps neither epoch
    uint32_t coher = 1u << 18 /* TC_WB */ | 1u << 22 /* TCL1 */ | 1u << 23 /* TC */ | 1u << 27 /* K$ */;
    if (nobarrier() & 16) coher &= ~(1u << 23); // debug: TC-strip bound
    uint32_t w[] = {PM4(OP_ACQUIRE_MEM, 5), coher, 0xffffffff, 0xff, 0, 0, 0xa};
    if (!(nobarrier() & 4)) emit(w, 7); // debug
}
#define inv_barrier() (prof_bsite[__LINE__ & 4095]++, inv_barrier_()) // debug

// debug: TSDRAW one-frame GPU timeline. E stamps (EVENT_WRITE_EOP bottom-of-pipe GPU
// clock) record when prior work completes; sites 1-6 are pre-barrier probes and 9-14
// the matching post-barrier probes (post = pre+8), 7 is post-draw. T stamps survive
// only at fills (DMA T->T timing; the T counter domain differs from E).
// Sites: 1 fill, 2 dispatch, 3 RAW flush, 4 WAR drain, 5 uniform pre-drain,
// 6 deferred inv, 7 draw. Gated by THESEUS_NVN_GNM_TSDRAW=<frame>.
#define TSDRAW_MAX 32768
static struct {
    uint8_t kind;
    uint16_t site;
    uint32_t count;
} tsd_tags[TSDRAW_MAX];
static uint32_t tsd_n, tsd_frame;
static int tsd_on, tsd_started, tsd_done;
static void tsd_stamp(int kind, uint32_t site, uint32_t count) {
    if (!tsd_on || !g.tsdraw) return;
    if (tsd_n >= TSDRAW_MAX) {
        tsd_on = 0;
        return;
    }
    uint32_t i = tsd_n++;
    tsd_tags[i].kind = kind, tsd_tags[i].site = site, tsd_tags[i].count = count;
    uint64_t a = (uint64_t)(uintptr_t)&g.tsdraw[i];
    if (kind == 'T') {
        uint32_t w[] = {PM4(0x40, 4), 9 | 5u << 8 | 1u << 16, 0, 0, (uint32_t)a, (uint32_t)(a >> 32)};
        emit(w, 6);
    } else
        sceGnmDrawCmdEventWriteEop(&g.cmd, GNM_BOTTOM_OF_PIPE_TS, a, GNM_DATA_SEL_SEND_GPU_CLOCK, 0);
}
static uint64_t ts_us(uint64_t ticks) { // debug: overflow-safe ticks -> us at the measured ~798.1MHz EOP clock
    return ticks / 798100000ull * 1000000 + (ticks % 798100000ull) * 1000000 / 798100000ull;
}
static void tsd_analyse(void) { // debug
    static const char *names[] = {"?", "fill", "dispatch", "raw", "war", "upre", "inv", "draw"};
    uint64_t blat[8] = {0}, bcnt[8] = {0}, draw_t = 0, gap_t = 0, fill_t = 0, filldma_t = 0, fillcopy_t = 0, disp_t = 0, other_t = 0, prev_t = 0;
    uint64_t dcnt = 0, dverts = 0, dmcnt = 0, dmcnt16 = 0, dmb15 = 0, dmb16 = 0, fill_bytes = 0, fill_dma = 0;
    uint32_t fill_n = 0, prev_site = 0;
    int have_e = 0;
    unsigned bsite = 0; // T-pair site for fill DMA timing, 0 = none
    uint64_t bsite_t = 0;
    for (uint32_t i = 0; i < tsd_n; i++) {
        uint64_t t = g.tsdraw[i];
        if (!t) continue;
        uint8_t kind = tsd_tags[i].kind;
        uint32_t site = tsd_tags[i].site;
        if (kind == 'T') { // fill DMA only: T->T within the T counter domain
            if (site == 1 && tsd_tags[i].count) {
                if (bsite == 1 && t >= bsite_t) fill_dma += t - bsite_t;
                fill_bytes += tsd_tags[i].count, fill_n++, bsite = 1, bsite_t = t;
            }
            continue;
        }
        bsite = 0;
        if (!have_e) { prev_t = t, prev_site = site, have_e = 1; continue; }
        if (t < prev_t) { prev_t = t, prev_site = site; continue; }
        uint64_t dt = t - prev_t;
        if (site >= 9 && site < 15 && prev_site == site - 8)
            blat[site - 8] += dt, bcnt[site - 8]++;
        else if (site == 15)
            filldma_t += dt, dmcnt++, dmb15 += tsd_tags[i].count;
        else if (site == 16)
            fillcopy_t += dt, dmcnt16++, dmb16 += tsd_tags[i].count;
        else if (site == 2)
            disp_t += dt;
        else if (site == 7)
            draw_t += dt, dcnt++, dverts += tsd_tags[i].count;
        else if (prev_site == 7 || prev_site == 14)
            gap_t += dt;
        else if (prev_site == 9 || prev_site == 15 || prev_site == 16)
            fill_t += dt;
        else
            other_t += dt;
        prev_t = t, prev_site = site;
    }
    uint64_t first = 0, last = 0;
    for (uint32_t i = 0; i < tsd_n; i++) {
        if (!g.tsdraw[i] || tsd_tags[i].kind != 'E') continue;
        if (!first) first = g.tsdraw[i];
        last = g.tsdraw[i];
    }
    rt_log("theseus: switch1: GNM: tsdraw2 stamps %u Espan %" PRIu64 " us draw %" PRIu64 " us (%u draws, %u verts) gap %" PRIu64 " us fillMem %" PRIu64 " us (%u, %" PRIu64 " KiB) fillCopy %" PRIu64 " us (%u, %" PRIu64 " KiB) fill-after %" PRIu64 " us dispatch %" PRIu64 " us other %" PRIu64 " us\n",
           tsd_n, ts_us(last - first), ts_us(draw_t), (unsigned)dcnt, (unsigned)dverts, ts_us(gap_t), ts_us(filldma_t), (unsigned)dmcnt, dmb15 >> 10, ts_us(fillcopy_t), (unsigned)dmcnt16, dmb16 >> 10, ts_us(fill_t), ts_us(disp_t), ts_us(other_t)); // debug
    for (int s = 1; s < 7; s++)
        if (bcnt[s])
            rt_log("theseus: switch1: GNM: tsdraw2 %s barrier: %" PRIu64 " us (%u, avg %" PRIu64 " ns)\n",
                   names[s], ts_us(blat[s]), (unsigned)bcnt[s], (uint64_t)(blat[s] * 1000000000ull / 798100000ull / (bcnt[s] ? bcnt[s] : 1))); // debug
}

// One label, monotonically increasing serials: command buffers run in submit order, so the
// label passing a serial proves every buffer up to it done (its EOP also flushes caches).
// Each ring slot remembers the serial last submitted into it; begin() waits for that one
// before the slot's command buffer and arena are reused.
static uint64_t prof_label_ns2, prof_site_ns[4096], prof_site_n[4096]; static int prof_site; // debug
static uint64_t prof_barriers_last; // debug
#define wait_label(s) (prof_site = __LINE__, wait_label_(s)) // debug
static void wait_label_(uint64_t serial) {
    if (!serial || *g.label >= serial) return;
    uint64_t prof_l0 = pal_now_ns(); // debug
    for (uint64_t since = pal_now_ns(); *g.label < serial; pal_sleep_ns(20000))
        if (pal_now_ns() - since > 3000000000ull)
            rt_fatal("switch1: GNM: command buffer %" PRIu64 " not done after 3 s", serial);
    prof_label_ns2 += pal_now_ns() - prof_l0; // debug
    prof_site_ns[prof_site & 4095] += pal_now_ns() - prof_l0, prof_site_n[prof_site & 4095]++; // debug
}

static void begin(void) {
    g.ring_at = (g.ring_at + 1) % RING_SLOTS;
    wait_label(g.slot_serial[g.ring_at]);
    g.arena = g.arenas[g.ring_at];
    g.arena_used = 0;
    g.cmd = sceGnmCmdInit(g.dcbmem[g.ring_at].mapped, DCB_BYTES, NULL, NULL);
    sceGnmDrawCmdInitDefaultHardwareState(&g.cmd);
    if (!g.serial) barrier(); // only the first buffer: later ones rely on per-resource checks (flush() bumps no epochs)
    g.dcb_open = 1;
    g.chunk_draws = 0;
    g.display_waited = 0;
    g.bound_valid = 0;
    memset(&g.bst, 0, sizeof g.bst);
}

static uint64_t prof_submit_ns, prof_done_ns, prof_label_ns; // debug
static uint64_t prof_wait_ns, prof_walk_ns, prof_present_ns, prof_dcb_bytes, prof_outside_ns, prof_last; // debug
static void flush(void) {
    if (!g.dcb_open) return;
    // No PM4 barrier here: the EOP below flushes at pipe bottom before signalling.
    // The epochs are NOT bumped and the need flags NOT cleared: the CP does not stall
    // at an EOP, so the next chunk's per-resource checks must still see this chunk's
    // writes/reads as unflushed and emit the barriers they need.
    __atomic_store_n(&g.serial, g.serial + 1, __ATOMIC_RELEASE);
    { // label EOP hand-built with L2 writeback + TCL1/TC invalidate (opengnm's sets
      // none; without it dirty L2 lines may not reach memory before the label
      // signals CPU readers in wait_guest_write)
        uint64_t la = (uint64_t)(uintptr_t)g.label;
        uint32_t w[] = {PM4(0x47, 4), 0x14 | 5u << 8 | 1u << 15 | 1u << 16 | 1u << 17,
                        (uint32_t)la, (uint32_t)(la >> 32) | 2u << 29 | 3u << 24,
                        (uint32_t)g.serial, (uint32_t)(g.serial >> 32)};
        emit(w, 6);
    }
    if (g.tsclock) // debug: chunk-end GPU clock (periods between chunks = busy + idle)
        sceGnmDrawCmdEventWriteEop(&g.cmd, GNM_BOTTOM_OF_PIPE_TS,
                                   (uint64_t)(uintptr_t)&g.tsclock[g.serial & 255], GNM_DATA_SEL_SEND_GPU_CLOCK, 0);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    void *dcb[] = {g.dcbmem[g.ring_at].mapped};
    uint32_t bytes[] = {(uint32_t)((uint8_t *)g.cmd.cmdptr - (uint8_t *)g.dcbmem[g.ring_at].mapped)};
    uint64_t prof_t0 = pal_now_ns(); // debug
    prof_dcb_bytes += bytes[0]; // debug
    int32_t r = sceGnmSubmitCommandBuffers(1, dcb, bytes, NULL, NULL);
    if (r) rt_fatal("switch1: GNM: submit failed (%#x)", (unsigned)r);
    prof_submit_ns += pal_now_ns() - prof_t0; // debug
    g.slot_serial[g.ring_at] = g.serial;
    g.dcb_open = 0;
    if (g.sync) wait_label(g.serial); // THESEUS_NVN_GNM_SYNC: wait at every submit, as before
    prof_wait_ns += pal_now_ns() - prof_t0; // debug
    g.flushes++;
}

// Submit any open buffer, then wait until everything submitted so far has finished. For
// places about to touch GPU-written memory on the CPU, and for guest-visible completion.
// Not usable in the middle of a draw (it closes the buffer being built); record-time
// waits inside a draw use wait_label(g.serial) directly, as the guest-write check does.
static void gpu_idle(void) {
    flush();
    wait_label(g.serial);
}

// ---- Fences and guest-memory writes -----------------------------------------------------------
//
// A QueueFenceSync records the GPU serial of everything submitted before it; the guest is
// only told the sync signaled when it waits on it (SyncWait via nvn_gnm_fence_wait, or
// QueueWaitSync in the consume switch), never at fence time. nvn_ops' delivered serial has
// no reader; adapter return timing is the guest-visible channel, and these waits are it.
#define FENCES 1024
static struct {
    uint64_t sync, generation, serial;
} fences[FENCES];
static unsigned fence_next;
static pthread_mutex_t fence_lock = PTHREAD_MUTEX_INITIALIZER;

static void fence_record(uint64_t sync, uint64_t generation, uint64_t serial) {
    pthread_mutex_lock(&fence_lock);
    for (int i = 0; i < FENCES; i++)
        if (fences[i].sync == sync && fences[i].generation == generation) {
            fences[i].serial = serial;
            pthread_mutex_unlock(&fence_lock);
            return;
        }
    unsigned i = fence_next++ % FENCES;
    fences[i] = (typeof(fences[i])){sync, generation, serial};
    pthread_mutex_unlock(&fence_lock);
}

// A sync the guest fenced but the table no longer (or not yet) holds waits for everything
// submitted so far: a miss must never read as done, or the guest acts on GPU results that
// are not written yet (masked in synchronous mode, where every submit already waited).
static uint64_t fence_misses; // debug
static uint64_t fence_lookup(uint64_t sync, uint64_t generation) {
    uint64_t serial = 0;
    pthread_mutex_lock(&fence_lock);
    for (int i = 0; i < FENCES; i++)
        if (fences[i].sync == sync && fences[i].generation == generation) serial = fences[i].serial;
    pthread_mutex_unlock(&fence_lock);
    if (!serial) serial = __atomic_load_n(&g.serial, __ATOMIC_ACQUIRE), fence_misses++; // debug count
    return serial;
}

// nvn_ops calls this from SyncWait (see nvn.h): block until the fenced work is done. The
// guest timeout is not honored (as before in replace mode, which returned at once); the
// wait is bounded by wait_label's fatal timeout. No lock is held while polling the label,
// so a submit on another thread proceeds meanwhile.
void nvn_gnm_fence_wait(uint64_t sync, uint64_t generation) {
    wait_label(fence_lookup(sync, generation));
}

// Whether the GPU serial recorded for this fence has passed, without waiting: the
// backend half of a zero-timeout SyncWait poll (nvn_ops.c).
int nvn_gnm_fence_signaled(uint64_t sync, uint64_t generation) {
    return *g.label >= fence_lookup(sync, generation);
}

// Guest ranges the GPU writes (UpdateUniformBuffer WRITE_DATA, compute storage): recorded
// with the serial of the buffer being built (g.serial + 1 until it is submitted). A CPU
// read at record time of a range a submitted buffer may still be writing must wait for the
// submitted serials first; writes in the still-open buffer are not waited for, exactly as
// within one buffer before pipelining (the read then sees the pre-write bytes). The table
// is round-robin; the oldest entries are overwritten first, and uniform ranges are
// rewritten every frame, so an evicted entry's range is normally re-recorded by the newer
// write that overlaps the same read.
#define GUEST_WRITES 2048
static struct {
    uint64_t serial, va, size;
} guest_writes[GUEST_WRITES];
static unsigned guest_write_next;

// Negative filter in front of the 2048-entry scan below: with the GPU a ring behind,
// wait_guest_write used to scan every entry for every texture handle word read
// (several per draw), which profiling showed as the largest single cost in table_for.
// The filter is a page hash bitset with two epochs rotating every GUEST_WRITES inserts:
// an entry lives in the table for at most one full rotation, so its bits are always in
// the current or previous epoch bitset. A lookup whose pages touch no set bit in either
// epoch has no overlapping entry and skips the scan; the scan stays the authority
// whenever a bit matches (hash collisions only cost a scan). A range too large to index
// sets its epoch's force flag, which scans while that epoch is live.
#define GW_BITS 16384
#define GW_WORDS (GW_BITS / 64)
static uint64_t gw_bits[2][GW_WORDS];
static int gw_force[2], gw_epoch, gw_fast = 1; // debug: THESEUS_NVN_GNM_GWFAST=0 disables
static unsigned gw_inserts;

static unsigned gw_hash(uint64_t page) {
    return (unsigned)((page * 0x9e3779b97f4a7c15ull) >> (64 - 14)); // 14 bits for GW_BITS
}

static void guest_write(uint64_t va, uint64_t size) {
    if (!va || !size) return;
    unsigned i = guest_write_next++ % GUEST_WRITES;
    guest_writes[i] = (typeof(guest_writes[i])){g.serial + 1, va, size};
    if (!gw_fast) return;
    if (++gw_inserts >= GUEST_WRITES) {
        gw_inserts = 0;
        gw_epoch ^= 1;
        memset(gw_bits[gw_epoch], 0, sizeof gw_bits[gw_epoch]);
        gw_force[gw_epoch] = 0;
    }
    uint64_t first = va >> 12, last = (va + size - 1) >> 12;
    if (last - first >= 512) {
        gw_force[gw_epoch] = 1;
        return;
    }
    for (uint64_t p = first; p <= last; p++) {
        unsigned h = gw_hash(p);
        gw_bits[gw_epoch][h >> 6] |= 1ull << (h & 63);
    }
}

static void wait_guest_write(uint64_t va, uint64_t size) {
    if (!va || !size || !g.serial || *g.label >= g.serial) return;
    if (gw_fast && !gw_force[0] && !gw_force[1]) {
        uint64_t first = va >> 12, last = (va + size - 1) >> 12;
        int touched = 0;
        if (last - first < 512)
            for (uint64_t p = first; p <= last && !touched; p++) {
                unsigned h = gw_hash(p);
                touched = (int)((gw_bits[0][h >> 6] | gw_bits[1][h >> 6]) >> (h & 63) & 1);
            }
        else
            touched = 1;
        if (!touched) return;
    }
    // g.label is uncached Garlic memory: read it once, and test the (cached) table's
    // address ranges first so the common no-overlap scan never touches it at all.
    uint64_t done = *g.label;
    if (done >= g.serial) return;
    for (int i = 0; i < GUEST_WRITES; i++) {
        const typeof(guest_writes[i]) *w = &guest_writes[i];
        if (w->size && w->serial <= g.serial && va < w->va + w->size && w->va < va + size &&
            done < w->serial) {
            wait_label(g.serial);
            return;
        }
    }
}

static int shadow_on(void) { // THESEUS_NVN_GNM_COPYUBO=1 enables UBO shadowing (off default: g181 A/B showed +10.6 ms/frame CPU walk and tabmemo collapse for no span gain)
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_COPYUBO");
        on = e && *e == '1';
    }
    return on;
}

// Any recorded GPU-written guest range overlapping [va, va+size)? Such ranges are
// excluded from UBO shadowing (their contents change on the GPU, in stream order).
static int guestwritten_overlap(uint64_t va, uint64_t size) {
    if (!va || !size) return 0;
    if (gw_fast && !gw_force[0] && !gw_force[1]) {
        uint64_t first = va >> 12, last = (va + size - 1) >> 12;
        int touched = 0;
        if (last - first < 512)
            for (uint64_t p = first; p <= last && !touched; p++) {
                unsigned h = gw_hash(p);
                touched = (int)((gw_bits[0][h >> 6] | gw_bits[1][h >> 6]) >> (h & 63) & 1);
            }
        else
            touched = 1;
        if (!touched) return 0;
    }
    for (int i = 0; i < GUEST_WRITES; i++) {
        const typeof(guest_writes[i]) *w = &guest_writes[i];
        if (w->size && va < w->va + w->size && w->va < va + size) return 1;
    }
    return 0;
}

// Room for one more draw or clear: a command buffer with `cmd` bytes and the arena `arena`.
static void reserve(uint64_t cmd, uint64_t arena) {
    if (g.dcb_open && ((uint64_t)((uint8_t *)g.cmd.endptr - (uint8_t *)g.cmd.cmdptr) < cmd + 4096 ||
                       ((g.arena_used + 255) & ~255ull) + arena > ARENA_BYTES))
        flush();
    if (!g.dcb_open) begin();
}

// ---- Flips ----------------------------------------------------------------------------------
//
// A present's display copy is the last buffer submitted; flipping before the GPU finishes
// it could show a half-copied buffer (the backlog is up to a ring of frames deep). So in
// pipelined mode the flip itself is queued to a worker that waits for the copy's serial,
// then submits it: present() returns at once and the CPU goes on building the next frame.
// Buffer reuse is still guarded in-stream by WaitUntilSafeForRendering in show(), and the
// ring bounds how many flips can be queued ahead of the GPU. In synchronous mode (g.sync)
// present() flips inline, as before.
#define FLIPS 8
static struct {
    int32_t buffer;
    uint64_t serial;
    int64_t arg;
} flip_ring[FLIPS];
static unsigned flip_head, flip_tail, flip_count;
static pthread_mutex_t flip_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t flip_cond = PTHREAD_COND_INITIALIZER, flip_room = PTHREAD_COND_INITIALIZER;

static void submit_flip(int32_t buffer, int64_t arg) {
    int32_t r;
    for (uint64_t since = pal_now_ns();
         (r = sceVideoOutSubmitFlip((int32_t)g.out.handle, buffer, GNM_VIDEO_OUT_FLIP_VSYNC, arg)) != 0;
         pal_sleep_ns(500000))
        if (pal_now_ns() - since > 2000000000) rt_fatal("switch1: GNM: flip failed (%#x)", (unsigned)r);
}

static void *flip_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&flip_lock);
        while (!flip_count) pthread_cond_wait(&flip_cond, &flip_lock);
        typeof(flip_ring[0]) f = flip_ring[flip_head];
        flip_head = (flip_head + 1) % FLIPS;
        flip_count--;
        pthread_cond_signal(&flip_room);
        pthread_mutex_unlock(&flip_lock);
        wait_label(f.serial);
        submit_flip(f.buffer, f.arg);
    }
    return NULL;
}

static void flip_start(void) {
    pthread_t t;
    if (pthread_create(&t, NULL, flip_worker, NULL)) rt_fatal("switch1: GNM: no flip thread");
    pthread_detach(t);
}

static void queue_flip(int32_t buffer, uint64_t serial, int64_t arg) {
    pthread_mutex_lock(&flip_lock);
    while (flip_count == FLIPS) pthread_cond_wait(&flip_room, &flip_lock);
    flip_ring[flip_tail] = (typeof(flip_ring[0])){buffer, serial, arg};
    flip_tail = (flip_tail + 1) % FLIPS;
    flip_count++;
    pthread_cond_signal(&flip_cond);
    pthread_mutex_unlock(&flip_lock);
}

// ---- Display --------------------------------------------------------------------------------

// The video out opens at the first present, at the size the game shows: the window's crop
// (a handheld-mode 1280x720 of a 1920x1080 window texture), which the console scales.
static void open_video_out(uint32_t width, uint32_t height) {
    GnmVideoOutCreateInfo info;
    sceGnmVideoOutInitDefaultCreateInfo(&info, width, height);
    info.numbuffers = DISPLAY_BUFFERS;
    GnmError err = sceGnmVideoOutOpen(&g.out, &info);
    if (err != GNM_ERROR_OK)
        rt_fatal("switch1: GNM: VideoOut open failed (%d, stage %u, code %#x)", (int)err, g.out.last_error_stage,
                 (unsigned)g.out.last_error_code);
    g.out_open = 1;
    flip_start();
    rt_log("theseus: switch1: GNM: video out %ux%u (pitch %u), %d buffers at %p\n", g.out.width, g.out.height,
           g.out.pitch, DISPLAY_BUFFERS, g.out.memory.mapped);
}

static void open_display(void) {
    for (int i = 0; i < RING_SLOTS; i++)
        if (sceGnmDirectMemoryAllocate(&g.dcbmem[i], DCB_BYTES + 0x10000, 64 * 1024, GNM_DIRECT_MEMORY_TYPE_WC_GARLIC,
                                       GNM_PROT_CPU_GPU_RW) != GNM_ERROR_OK)
            rt_fatal("switch1: GNM: no direct memory for command buffer %d", i);
    if (sceGnmDirectMemoryAllocate(&g.labels, 64 * 1024, 64 * 1024, GNM_DIRECT_MEMORY_TYPE_WC_GARLIC,
                                   GNM_PROT_CPU_GPU_RW) != GNM_ERROR_OK)
        rt_fatal("switch1: GNM: no direct memory for command buffers");
    g.label = g.labels.mapped;
    *g.label = 0;
    if (sceGnmDirectMemoryAllocate(&g.tsmem, 64 * 1024, 64 * 1024, GNM_DIRECT_MEMORY_TYPE_WC_GARLIC,
                                   GNM_PROT_CPU_GPU_RW) == GNM_ERROR_OK) { // debug: GPU-clock timestamps
        g.tsclock = g.tsmem.mapped;
        memset(g.tsclock, 0, 256 * sizeof *g.tsclock);
    }
    if (sceGnmDirectMemoryAllocate(&g.tsdmem, 256 * 1024, 64 * 1024, GNM_DIRECT_MEMORY_TYPE_WC_GARLIC,
                                   GNM_PROT_CPU_GPU_RW) == GNM_ERROR_OK) { // debug: TSDRAW timeline
        g.tsdraw = g.tsdmem.mapped;
        memset(g.tsdraw, 0, TSDRAW_MAX * sizeof *g.tsdraw);
    }
    { const char *e = getenv("THESEUS_NVN_GNM_TSDRAW"); tsd_frame = e ? (uint32_t)strtoul(e, NULL, 0) : 0; }
    // (GPU clock frequency is calibrated from the timestamps at prof-print time)
    g.ring_at = -1;
    for (int i = 0; i < RING_SLOTS; i++) {
        g.arenas[i] = low_arena(i);
        for (int j = 0; j < i; j++)
            if (g.arenas[i] < g.arenas[j] + ARENA_BYTES && g.arenas[j] < g.arenas[i] + ARENA_BYTES)
                rt_fatal("switch1: GNM: arenas %d (%p) and %d (%p) overlap", j, (void *)g.arenas[j], i,
                         (void *)g.arenas[i]);
    }
    g.arena = g.arenas[0];
    // Debugging aid for A/B runs: wait at every submit, as the backend did before pipelining.
    const char *sync_env = getenv("THESEUS_NVN_GNM_SYNC");
    g.sync = sync_env && *sync_env && *sync_env != '0';
    const char *chunk_env = getenv("THESEUS_NVN_GNM_CHUNK"); // debug: A/B of the piece size
    g.chunk = chunk_env ? (uint32_t)strtoul(chunk_env, NULL, 0) : 0; // debug
    g.heap = direct(HEAP_BYTES, 0x10000);
    g.zeros = heap_alloc(ZEROS_BYTES, 256);
    memset(g.zeros, 0, ZEROS_BYTES);
    // The placeholder texture: 1x1 opaque white, sampled bilinear with wrap.
    g.white = heap_alloc(0x10000, 0x10000);
    memset(g.white, 0xff, 0x10000);
    GnmTexture tex;
    uint64_t size;
    uint32_t align;
    if (sceGnmTexCreate2d(&tex, g.white, GNM_FMT_R8G8B8A8_UNORM, 1, 1, 1, GNM_TM_DISPLAY_LINEAR_ALIGNED, GNM_GPU_BASE,
                          &size, &align) != GNM_ERROR_OK || size > 0x10000)
        rt_fatal("switch1: GNM: placeholder texture");
    GnmSampler s;
    memset(&s, 0, sizeof s);
    s.clampx = s.clampy = s.clampz = GNM_TEX_CLAMP_WRAP;
    s.xymagfilter = s.xyminfilter = GNM_FILTER_BILINEAR;
    s.mipfilter = GNM_MIPFILTER_NONE;
    s.maxlod = 0xfff;
    memcpy(g.dummy_texture, &tex, 32);
    memcpy(g.dummy_texture + 32, &s, 16);
    { // debug: pattern texture, top-left quadrant white, rest transparent black
        uint8_t *pm = heap_alloc(0x10000, 0x10000); // debug
        for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) pm[(y * 64 + x) * 4] = (uint8_t)(x * 4 + 3), pm[(y * 64 + x) * 4 + 1] = (uint8_t)(y * 4 + 3), pm[(y * 64 + x) * 4 + 2] = 0, pm[(y * 64 + x) * 4 + 3] = 0xff; // debug: R = u, G = v
        GnmTexture pt; // debug
        if (sceGnmTexCreate2d(&pt, pm, GNM_FMT_R8G8B8A8_UNORM, 64, 64, 1, GNM_TM_DISPLAY_LINEAR_ALIGNED, GNM_GPU_BASE, &size, &align) != GNM_ERROR_OK || size > 0x10000) rt_fatal("pattern"); // debug
        rt_log("theseus: switch1: GNM: pattern texture size %#llx\n", (unsigned long long)size); // debug
        GnmSampler ps = s; // debug
        ps.clampx = ps.clampy = ps.clampz = GNM_TEX_CLAMP_CLAMP_LAST_TEXEL; // debug
        ps.xymagfilter = ps.xyminfilter = GNM_FILTER_POINT; // debug
        uint8_t *pw = heap_alloc(0x10000, 0x10000); // debug: 64x64 all white
        memset(pw, 0xff, 0x10000); // debug
        GnmTexture wt; // debug
        if (sceGnmTexCreate2d(&wt, pw, GNM_FMT_R8G8B8A8_UNORM, 64, 64, 1, GNM_TM_DISPLAY_LINEAR_ALIGNED, GNM_GPU_BASE, &size, &align) != GNM_ERROR_OK) rt_fatal("pattern"); // debug
        memcpy(pattern_textures[0], &wt, 32), memcpy(pattern_textures[0] + 32, &s, 16); // debug: white64 wrap bilinear
        memcpy(pattern_textures[1], &wt, 32), memcpy(pattern_textures[1] + 32, &ps, 16); // debug: white64 clamp point
        memcpy(pattern_textures[2], &pt, 32), memcpy(pattern_textures[2] + 32, &s, 16); // debug: gradient wrap bilinear
        memcpy(pattern_textures[3], &pt, 32), memcpy(pattern_textures[3] + 32, &ps, 16); // debug: gradient clamp point
        memcpy(pattern_textures[4], g.dummy_texture, 48); // debug: white 1x1; 5 = real
    } // debug
    g.textures = calloc(TEXTURE_ENTRIES, sizeof *g.textures);
    if (!g.textures) rt_fatal("switch1: GNM: no memory for the texture table");
    const char *peek = getenv("THESEUS_NVN_GNM_PEEK");
    g.peek = peek && *peek && *peek != '0';
    const char *white = getenv("THESEUS_NVN_GNM_WHITE");
    g.white_textures = white && *white && *white != '0';
    white_hash = white ? strtoull(white, NULL, 16) : 0; // debug: =<vertex hash> whites only its draws
    if (white_hash > 1) g.white_textures = 0; // debug
    if (getenv("THESEUS_NVN_GNM_WHITE_K")) white_k = (uint32_t)strtoul(getenv("THESEUS_NVN_GNM_WHITE_K"), NULL, 16); // debug: fragment texture mask
    { const char *e = getenv("THESEUS_NVN_GNM_GWFAST"); if (e && *e == '0') gw_fast = 0; } // debug: guest-write scan A/B
    nvn_device_modes(&g.zero_to_one, &g.upper_left);
    g.open = 1;
    rt_log("theseus: switch1: GNM backend: %d arenas at %p, heap at %p%s%s\n", RING_SLOTS, (void *)g.arenas[0],
           (void *)g.heap, g.peek ? ", peeking" : "", g.sync ? ", synchronous" : "");
}

// ---- Render targets -------------------------------------------------------------------------

static uint32_t builder_u32(const NvnImage *im, uint32_t offset) {
    uint32_t v;
    memcpy(&v, im->builder + offset, 4);
    return v;
}

static uint64_t builder_u64(const NvnImage *im, uint32_t offset) {
    uint64_t v;
    memcpy(&v, im->builder + offset, 8);
    return v;
}

static int place(Target *t, Target *sibling, uint64_t size, uint64_t align, uint32_t layers);
static int chain_place(Target *t, uint32_t target, uint32_t width, uint32_t height, uint32_t layers, uint32_t levels,
                       uint64_t size);

static Target *target_for(const NvnImage *im, int depth, uint64_t pc) {
    if (!im->address) return NULL;
    uint32_t format = builder_u32(im, 0x38), width = builder_u32(im, 0x28), height = builder_u32(im, 0x2c);
    uint32_t width0 = width, height0 = height, levels = builder_u32(im, 0x34);
    uint64_t pool = builder_u64(im, 0x10), offset = builder_u64(im, 0x18);
    // A texture view (40 bytes): word 0 bits 0-15 its first layer, 16-31 its layer count;
    // word 1 bits 0-7 its first level, 8-15 its level count, bit 26 set when word 2 is a format
    // that replaces the texture's (the display's RGBA8 is drawn as RGBA8_SRGB).
    uint32_t vw[3];
    memcpy(vw, im->view, sizeof vw);
    uint32_t level = vw[1] & 0xff, layer = vw[0] & 0xffff;
    if (vw[1] >> 26 & 1) format = vw[2];
    if (level > 15) level = 0;
    // A single-layer texture has no layer but 0: one title's render-target views carry 39 (color)
    // or 35 (depth) in the low word against a 1-layer builder, its copy views 1, so the
    // same texture allocated twice (draws in one block, the copy blit in another) and
    // neither matched a sampled header (target_fit rejects layer != 0): black frames.
    uint32_t layers = builder_u32(im, 0x30);
    if (layers <= 1) layer = 0;
    width = width >> level ? width >> level : 1, height = height >> level ? height >> level : 1;
    // Draws look their targets up thousands of times a frame and a scan of the table misses the
    // cache on every entry (measured on the PS4: most of a draw's CPU time), so a direct-mapped
    // table remembers where each one was found. A stale entry fails the comparison.
    uint64_t key = (pool ^ offset * 0x9e3779b97f4a7c15ull ^ (uint64_t)format << 40 ^ (uint64_t)width << 20 ^ height ^
                    (uint64_t)level << 56 ^ (uint64_t)layer << 48 ^ (uint64_t)depth << 63) * 0xff51afd7ed558ccdull;
    static uint16_t recent[4096];
    uint16_t *slot = &recent[key >> 52];
#define TARGET_IS(t) ((t)->texture && (t)->pool == pool && (t)->offset == offset && (t)->format == format && \
                      (t)->width == width && (t)->height == height && (t)->depth_target == (uint32_t)depth && \
                      (t)->level == level)
    if (*slot && TARGET_IS(&g.targets[*slot - 1]) && g.targets[*slot - 1].layer == layer) return &g.targets[*slot - 1];
    Target *sibling = NULL; // another layer of the same texture
    for (int i = 0; i < TARGETS; i++) {
        Target *t = &g.targets[i];
        if (!TARGET_IS(t)) continue;
        if (t->layer == layer) {
            *slot = (uint16_t)(i + 1);
            return t;
        }
        if (t->block) sibling = t;
    }
#undef TARGET_IS
    for (int i = 0; i < TARGETS; i++) { // debug
        Target *t = &g.targets[i];
        if (t->texture == im->address && t->level == level && first_time(0xc10000000ull ^ im->address ^ (uint64_t)level << 50))
            rt_log("theseus: switch1: GNM: DUP target %#" PRIx64 " level %u: pool %#" PRIx64 "/%#" PRIx64 " offset %#" PRIx64
                   "/%#" PRIx64 " format %#x/%#x size %ux%u/%ux%u depth %u/%d layer %u/%u\n", im->address, level, t->pool, pool,
                   t->offset, offset, t->format, format, t->width, t->height, width, height, t->depth_target, depth, t->layer, layer);
    }
    // The texture's layer count (builder word 0x30, its depth; read above).
    if (layers > 1 && first_time(0xce0000000ull ^ im->address))
        rt_log("theseus: switch1: GNM: target %#" PRIx64 " %ux%u format %#x has %u layers (view layer %u)\n",
               im->address, width, height, format, layers, layer);
    if (layers < 1 || layers > 256 || layer >= layers) {
        if (layers != 1 || layer) ONCE(0xcf0000000ull | format, "target %#" PRIx64 " layer %u of %u layers, "
                                       "allocated alone\n", im->address, layer, layers);
        layers = 1;
    }
    Target *t = NULL;
    for (int i = 0; i < TARGETS && !t; i++)
        if (!g.targets[i].texture) t = &g.targets[i];
    if (!t) rt_fatal("switch1: GNM: more than %d render targets", TARGETS);
    if (!width || !height || width > 16384 || height > 16384) {
        ONCE(0x100000000ull | format, "render target %#" PRIx64 " is %ux%u (format %#x), skipped\n", im->address,
             width, height, format);
        return NULL;
    }
    memset(t, 0, sizeof *t);
    t->format = format, t->width = width, t->height = height, t->depth_target = (uint32_t)depth, t->display = -1;
    t->pool = pool, t->offset = offset, t->level = level, t->layer = layer;
    uint64_t size;
    uint32_t align;
    if (depth) {
        GnmZFormat z;
        GnmStencilFormat st = GNM_STENCIL_INVALID;
        switch (format) {
        case 0x32: z = GNM_Z_16, t->zbits = 16; break;
        case 0x33: z = GNM_Z_24, t->zbits = 24; break;
        case 0x34: z = GNM_Z_32_FLOAT, t->zbits = 32; break;
        case 0x35: z = GNM_Z_24, st = GNM_STENCIL_8, t->zbits = 24; break;
        case 0x36: z = GNM_Z_32_FLOAT, st = GNM_STENCIL_8, t->zbits = 32; break;
        default:
            ONCE(0x200000000ull | format, "depth format %#x at %#" PRIx64 " unsupported, draws to it skipped\n",
                 format, pc);
            return NULL;
        }
        GnmDepthRenderTargetCreateInfo ci;
        memset(&ci, 0, sizeof ci);
        ci.width = width < 8 ? 8 : width, ci.height = height < 8 ? 8 : height, ci.pitch = (ci.width + 7) & ~7u;
        ci.numslices = 1;
        ci.zfmt = z, ci.stencilfmt = st, ci.tilemodehint = GNM_TM_DEPTH_1D_THIN, ci.mingpumode = GNM_GPU_BASE;
        ci.numfragments = 1;
        if (sceGnmCreateDepthRenderTarget(&t->drt, &ci) != GNM_ERROR_OK ||
            sceGnmDrtCalcByteSize(&size, &align, &t->drt) != GNM_ERROR_OK)
            rt_fatal("switch1: GNM: depth target %ux%u format %#x", width, height, format);
        uint64_t total = size;
        if (st != GNM_STENCIL_INVALID) {
            if (sceGnmDrtCalcStencilByteOffset(&t->stencil_offset, &t->drt) != GNM_ERROR_OK)
                rt_fatal("switch1: GNM: stencil offset");
            uint64_t need = t->stencil_offset + (uint64_t)ci.pitch * ((height + 7) & ~7u) + 0x10000;
            if (need > total) total = need;
        }
        if (st != GNM_STENCIL_INVALID) layers = 1; // the stencil plane follows each layer
        if (!place(t, sibling, total, align, layers)) return NULL;
        // A layer of a block: the whole block with a view of the one layer.
        uint8_t *zbase = t->block ? t->block : t->base;
        if (t->block) t->drt.depthview.slicestart = t->drt.depthview.slicemax = layer;
        sceGnmDrtSetZReadAddress(&t->drt, zbase);
        sceGnmDrtSetZWriteAddress(&t->drt, zbase);
        if (t->stencil_offset) {
            sceGnmDrtSetStencilReadAddress(&t->drt, t->base + t->stencil_offset);
            sceGnmDrtSetStencilWriteAddress(&t->drt, t->base + t->stencil_offset);
        }
    } else {
        if (!nvn_format(format, &t->fmt) || t->fmt.n < 1) {
            ONCE(0x300000000ull | format, "color format %#x at %#" PRIx64 " unsupported, draws to it skipped\n",
                 format, pc);
            return NULL;
        }
        int32_t slot = nvn_window_slot(im->address);
        int integer = t->fmt.kind == K_UINT || t->fmt.kind == K_SINT;
        GnmTileMode tile = GNM_TM_THIN_1D_THIN;
        if (slot >= 0 && slot < DISPLAY_BUFFERS) {
            t->display = slot;
            tile = GNM_TM_DISPLAY_LINEAR_ALIGNED;
        } else if (slot >= 0) {
            ONCE(0x400000000ull | (uint32_t)slot, "window texture %d is %ux%u, not the display's; drawn off screen\n",
                 slot, width, height);
        }
        if (g.peek && !integer && t->display < 0) {
            nvn_format(0x25, &t->fmt);
            tile = GNM_TM_DISPLAY_LINEAR_ALIGNED;
        }
        if (format == 0x3f && t->display < 0 && getenv("THESEUS_NVN_GNM_R11_16F")) nvn_format(getenv("THESEUS_NVN_GNM_R11_16F")[0] == '3' ? 0x2e : 0x29, &t->fmt); // debug: R11G11B10F targets as RGBA16F
        GnmRenderTargetCreateInfo ci;
        // opengnm sizes surfaces under 8 pixels wide or high as gigabytes: allocate at least
        // 8x8; viewports and scissors keep draws to the real size.
        sceGnmRtInitColorTargetCreateInfo(&ci, gnm_format(&t->fmt, 1), width < 8 ? 8 : width, height < 8 ? 8 : height,
                                          1, 1, 1, tile, GNM_GPU_BASE);
        if (sceGnmCreateRenderTarget(&t->rt, &ci) != GNM_ERROR_OK ||
            sceGnmRtCalcByteSize(&size, &align, &t->rt) != GNM_ERROR_OK)
            rt_fatal("switch1: GNM: color target %ux%u format %#x", width, height, format);
        if (size > (uint64_t)width * height * 16 * 4 + (1 << 20)) {
            ONCE(0x380000000ull | format, "color target %#" PRIx64 " %ux%u format %#x (target %u) needs %#" PRIx64
                 " bytes, skipped\n", im->address, width, height, format, builder_u32(im, 0x24), size);
            return NULL;
        }
        // Display targets render into their own memory too; present copies them to the
        // video-out buffer (the color block drew nothing into that buffer directly).
        if (t->display >= 0) layers = 1;
        int chained = levels > 1 && levels <= 15 && t->display < 0 && !g.peek &&
                      chain_place(t, builder_u32(im, 0x24), width0, height0, layers, levels, size);
        if (!chained && !place(t, sibling, size, align, layers)) return NULL;
        if (t->block) t->rt.view.slicestart = t->rt.view.slicemax = layer;
        sceGnmRtSetBaseAddr(&t->rt, t->block ? t->block : t->base);
    }
    t->texture = im->address;
    uint64_t storage = nvn_memory_storage(pool);
    t->host = storage ? (const uint8_t *)(uintptr_t)(storage + offset) : NULL;
    g.target_epoch++;
    rt_log("theseus: switch1: GNM: %s target %#" PRIx64 " %ux%u format %#x at %p (%#" PRIx64 " bytes)%s",
           depth ? "depth" : "color", im->address, width, height, format, (void *)t->base, t->size,
           t->display >= 0 ? ", the display" : "");
    if (t->block) rt_log(", layer %u of %u at %p\n", layer, t->layers, (void *)t->block);
    else if (t->chain) rt_log(", level %u layer %u of chain %p\n", level, layer, (void *)t->chain->block);
    else rt_log("\n");
    return t;
}

static void wait_display(const Target *t) { (void)t; }

// The barrier a DMA fill/copy into t needs before it overwrites: a CB/DB flush when
// draws wrote t since the last flush (their data must land before the DMA overwrites
// it), a drain when it was only sampled, else nothing. No post-barrier: the fill is
// CP_SYNC, and the written stamp below makes a later sample take its RAW flush.
static void fill_pre(const Target *t) {
    tsd_stamp('E', 1, 0); // debug: TSDRAW
    if (t->written > g.flushed || (t->chain && t->chain->written > g.flushed))
        flush_barrier();
    else if (t->sampled > g.drain || (t->chain && t->chain->sampled > g.drain))
        drain_barrier();
    tsd_stamp('E', 9, 0); // debug
}
static void fill_done(Target *t, uint64_t size, uint32_t site) {
    tsd_stamp('E', site, (uint32_t)size); // debug: TSDRAW post-fill (DMA completion)
    t->written = g.flushed + 1;
    if (t->chain) t->chain->written = g.flushed + 1;
    g.clears++;
}
static void fill_emit(Target *t, uint64_t offset, uint64_t size, uint32_t value) {
    wait_display(t);
    { // THESEUS_NVN_GNM_FILLCOPY=0 keeps the constant-source DMA fill. Default is a
      // pattern CopyMemory loop: TSDRAW measured FillMemory at 2.8 GB/s vs the copy
      // path at 19 GB/s on the same targets (g185/g186, 12.3 ms -> 1.9 ms per frame).
        static int fc = -1;
        if (fc < 0) { const char *e = getenv("THESEUS_NVN_GNM_FILLCOPY"); fc = !(e && *e == '0'); }
        if (fc) {
            enum { BLOCK = 0x10000 };
            // Pattern blocks cached on the persistent heap per value: the per-fill
            // arena memset starved the GPU (gap bucket +7.9 ms in the g186 capture).
            // Bounded: cache slots evict by abandoning the old block (never rewritten,
            // so in-flight DMAs stay valid); past the allocation cap, NULL -> arena path.
            static struct { uint32_t value; uint32_t *blk; } pcache[16];
            static int pcn, pnext, pnalloc;
            uint32_t *src = NULL;
            for (int i = 0; i < pcn; i++)
                if (pcache[i].value == value) { src = pcache[i].blk; break; }
            if (!src && pnalloc < 64) {
                src = heap_alloc(BLOCK, 256);
                for (uint32_t i = 0; i < BLOCK / 4; i++) src[i] = value;
                pnalloc++;
                if (pcn < 16) pcache[pcn].value = value, pcache[pcn].blk = src, pcn++;
                else pcache[pnext].value = value, pcache[pnext].blk = src, pnext = (pnext + 1) & 15;
            }
            reserve(4096 + 64 * (size / BLOCK + 1), BLOCK);
            if (!src) {
                src = arena_alloc(BLOCK);
                for (uint32_t i = 0; i < BLOCK / 4; i++) src[i] = value;
            }
            for (uint64_t at = 0; at < size; at += BLOCK) {
                uint32_t len = size - at < BLOCK ? (uint32_t)(size - at) : BLOCK;
                if (!sceGnmDrawCmdCopyMemory(&g.cmd, (uint64_t)(uintptr_t)(t->base + offset + at), (uint64_t)(uintptr_t)src, len))
                    rt_fatal("switch1: GNM: fillcopy of %#" PRIx64 " bytes does not fit its command buffer", size);
            }
            fill_done(t, size, 16);
            return;
        }
    }
    if (!sceGnmDrawCmdFillMemory(&g.cmd, (uint64_t)(uintptr_t)(t->base + offset), (uint32_t)size, value))
        rt_fatal("switch1: GNM: fill of %#" PRIx64 " bytes does not fit its command buffer", size);
    fill_done(t, size, 15);
}
static void fill(const Target *t, uint64_t offset, uint64_t size, uint32_t value) {
    fill_pre(t);
    fill_emit((Target *)t, offset, size, value);
}

// ---- Programs -------------------------------------------------------------------------------

static Stage *stage_for(uint32_t kind, uint64_t code, const uint8_t *types, uint32_t depth) {
    uint32_t ntypes = kind == 1 ? 32 : 8;
    uint64_t h = code * 0x9e3779b97f4a7c15ull ^ kind;
    for (uint32_t i = 0; i < ntypes; i++) h = (h ^ types[i]) * 0x100000001b3ull;
    h ^= depth;
    for (uint32_t i = (uint32_t)(h % STAGES), n = 0; n < STAGES; i = (i + 1) % STAGES, n++) {
        Stage *s = &g.stages[i];
        if (s->used) {
            if (s->code == code && s->kind == kind && s->depth == depth && !memcmp(s->types, types, ntypes)) return s;
            continue;
        }
        memset(s, 0, sizeof *s);
        s->used = 1, s->code = code, s->kind = (uint8_t)kind, s->depth = (uint8_t)depth;
        memcpy(s->types, types, ntypes);
        uint8_t attribs[32] = {0}, outputs[8] = {0};
        memcpy(kind == 1 ? attribs : outputs, types, ntypes);
        const uint8_t *binary;
        size_t size;
        s->ok = switch1_nvn_program(kind, code, attribs, outputs, depth, &s->info, &binary, &size);
        // The constant pool follows the code at the next 256 bytes (README.md).
        uint32_t head[2];
        gpu_maps_read(1);
        memcpy(head, gpu_translate(code - 0x30, sizeof head), sizeof head);
        gpu_maps_read(0);
        s->pool = (code + head[1] + 0xff) & ~0xffull;
        if (!s->ok) {
            ONCE(0x500000000ull ^ s->info.hash, "no binary for the %s program %016" PRIx64 " at %#" PRIx64
                 ", its draws skipped\n", kind == 1 ? "vertex" : "fragment", s->info.hash, code);
            return s;
        }
        GnmShaderMetadata md;
        if (sceGnmShaderBinaryGetMetadata(binary, size, &md) != GNM_ERROR_OK)
            rt_fatal("switch1: GNM: program %016" PRIx64 ": unreadable binary", s->info.hash);
        uint64_t off = (uint64_t)((const uint8_t *)md.shadercode - binary), pad = (256 - off % 256) % 256;
        uint8_t *copy = heap_alloc(size + pad, 256) ;
        memcpy(copy + pad, binary, size);
        if (sceGnmShaderBinaryGetMetadata(copy + pad, size, &md) != GNM_ERROR_OK || md.numinputusageslots > MAX_SLOTS ||
            md.numinputsemantics > MAX_SEMANTICS || md.numexportsemantics > MAX_SEMANTICS)
            rt_fatal("switch1: GNM: program %016" PRIx64 ": %u usage slots, %u inputs, %u exports", s->info.hash,
                     md.numinputusageslots, md.numinputsemantics, md.numexportsemantics);
        s->nslots = md.numinputusageslots;
        memcpy(s->slots, md.inputusageslots, 4ull * s->nslots);
        if (kind == 1) {
            if (md.type != GNM_SHADER_VERTEX) rt_fatal("switch1: GNM: program %016" PRIx64 " is not a vertex shader", s->info.hash);
            const GnmVsShader *vs = md.stage;
            s->vs = vs->registers;
            sceGnmVsRegsSetAddress(&s->vs, (void *)md.shadercode);
            s->ninputs = vs->numinputsemantics;
            s->nexports = vs->numexportsemantics;
            memcpy(s->inputs, sceGnmVsShaderInputSemanticTable(vs), 4ull * s->ninputs);
            memcpy(s->exports, sceGnmVsShaderExportSemanticTable(vs), 2ull * s->nexports);
        } else {
            if (md.type != GNM_SHADER_PIXEL) rt_fatal("switch1: GNM: program %016" PRIx64 " is not a pixel shader", s->info.hash);
            const GnmPsShader *ps = md.stage;
            s->ps = ps->registers;
            sceGnmPsRegsSetAddress(&s->ps, (void *)md.shadercode);
            s->npsin = ps->numinputsemantics;
            memcpy(s->psin, sceGnmPsShaderInputSemanticTable(ps), 2ull * s->npsin);
        }
        return s;
    }
    rt_fatal("switch1: GNM: more than %d program stages", STAGES);
}

// A compute program (Stage kind KIND_COMPUTE) for a launch shape.
enum { KIND_COMPUTE = 6 };
static Stage *compute_for(uint64_t code, uint64_t pool, const uint32_t block[3], uint32_t shared) {
    uint64_t h = code * 0x9e3779b97f4a7c15ull ^ KIND_COMPUTE;
    for (int i = 0; i < 3; i++) h = (h ^ block[i]) * 0x100000001b3ull;
    h = (h ^ shared) * 0x100000001b3ull;
    for (uint32_t i = (uint32_t)(h % STAGES), n = 0; n < STAGES; i = (i + 1) % STAGES, n++) {
        Stage *s = &g.stages[i];
        if (s->used) {
            if (s->code == code && s->kind == KIND_COMPUTE && !memcmp(s->block, block, 12) && s->shared == shared) return s;
            continue;
        }
        memset(s, 0, sizeof *s);
        s->used = 1, s->code = code, s->kind = KIND_COMPUTE, s->shared = shared;
        memcpy(s->block, block, 12);
        const uint8_t *binary;
        size_t size;
        s->ok = switch1_nvn_compute(code, block, shared, &s->info, &binary, &size);
        s->pool = pool;
        {
            uint32_t w[8];
            gpu_maps_read(1);
            memcpy(w, gpu_translate(pool, sizeof w), sizeof w);
            gpu_maps_read(0);
            rt_log("theseus: switch1: GNM: compute pool %#" PRIx64 ": %08x %08x %08x %08x %08x %08x %08x %08x\n", pool, w[0], w[1],
                   w[2], w[3], w[4], w[5], w[6], w[7]);
        }
        rt_log("theseus: switch1: GNM: compute program %016" PRIx64 " at %#" PRIx64 ", %ux%ux%u, %u shared bytes, %u storage at",
               s->info.hash, code, block[0], block[1], block[2], shared, s->info.storage);
        for (uint32_t j = 0; j < s->info.storage; j++) rt_log(" %#x", s->info.storage_offset[j]);
        rt_log("%s\n", s->ok ? "" : ", no binary: its launches skipped");
        if (!s->ok) return s;
        GnmShaderMetadata md;
        if (sceGnmShaderBinaryGetMetadata(binary, size, &md) != GNM_ERROR_OK)
            rt_fatal("switch1: GNM: program %016" PRIx64 ": unreadable binary", s->info.hash);
        uint64_t off = (uint64_t)((const uint8_t *)md.shadercode - binary), pad = (256 - off % 256) % 256;
        uint8_t *copy = heap_alloc(size + pad, 256);
        memcpy(copy + pad, binary, size);
        if (sceGnmShaderBinaryGetMetadata(copy + pad, size, &md) != GNM_ERROR_OK || md.numinputusageslots > MAX_SLOTS ||
            md.type != GNM_SHADER_COMPUTE)
            rt_fatal("switch1: GNM: program %016" PRIx64 ": type %u, %u usage slots", s->info.hash, md.type,
                     md.numinputusageslots);
        s->nslots = md.numinputusageslots;
        memcpy(s->slots, md.inputusageslots, 4ull * s->nslots);
        const GnmCsShader *cs = md.stage;
        s->cs = cs->registers;
        sceGnmCsRegsSetAddress(&s->cs, (void *)md.shadercode);
        return s;
    }
    rt_fatal("switch1: GNM: more than %d program stages", STAGES);
}

static const Fetch *fetch_for(Stage *s, const uint8_t *modes, const uint32_t rate[2]) {
    for (uint32_t i = 0; i < s->nfetch; i++)
        if (!memcmp(s->fetch[i].modes, modes, s->ninputs)) return &s->fetch[i];
    if (s->nfetch == FETCH_VARIANTS) rt_fatal("switch1: GNM: program %016" PRIx64 ": too many instancing patterns", s->info.hash);
    Fetch *f = &s->fetch[s->nfetch++];
    memcpy(f->modes, modes, s->ninputs);
    f->rate[0] = rate[0], f->rate[1] = rate[1];
    f->regs = s->vs;
    GnmFetchShaderInstancingMode m[MAX_SEMANTICS];
    for (uint32_t i = 0; i < s->ninputs; i++) m[i] = (GnmFetchShaderInstancingMode)modes[i];
    GnmFetchShaderCreateInfo ci;
    memset(&ci, 0, sizeof ci);
    ci.regs = &s->vs;
    ci.inputusages = s->slots, ci.numinputusages = s->nslots;
    ci.vtxinputs = s->inputs, ci.numvtxinputs = s->ninputs;
    ci.instancedata = m, ci.numinstancedata = s->ninputs;
    uint32_t size;
    GnmFetchShaderResults r;
    if (sceGnmFetchShaderCalcSize(&size, &ci) != GNM_ERROR_OK) rt_fatal("switch1: GNM: fetch shader size");
    f->fetch = heap_alloc(size, 256);
    if (sceGnmCreateFetchShader(f->fetch, size, &ci, &r) != GNM_ERROR_OK) rt_fatal("switch1: GNM: fetch shader");
    sceGnmVsRegsSetFetchShaderModifier(&f->regs, &r);
    return f;
}

// ---- Descriptors ----------------------------------------------------------------------------

static GnmBuffer raw_buffer(const void *p, uint64_t size) {
    GnmBuffer b = sceGnmCreateConstBuffer((void *)((uintptr_t)p & ~(uintptr_t)3), 16);
    b.stride = 0;
    b.numrecords = (uint32_t)(size > 0xffffffffull ? 0xffffffffull : size) + (uint32_t)((uintptr_t)p & 3);
    sceGnmBufSetMemoryType(&b, GNM_MEMORY_CACHE_UNCOHERENT, false, false);
    return b;
}

static void put_buffer(uint8_t *table, uint32_t binding, const void *p, uint64_t size) {
    GnmBuffer b = raw_buffer(p, size);
    memcpy(table + binding * BINDING, &b, 16);
}

static uint64_t reach(const Stage *s, uint32_t cbuf, uint64_t bound) {
    uint64_t r = s->info.cbuf_reach[cbuf];
    if (r == UINT32_MAX || r > 0x10000) r = 0x10000;
    return r < bound ? r : bound;
}

// ---- Textures -------------------------------------------------------------------------------

static GnmDataFormat data_format(uint32_t surf, uint32_t num, uint32_t n) {
    GnmDataFormat d;
    d.asuint = 0;
    d.surfacefmt = (GnmImageFormat)surf;
    d.chantype = (GnmImgNumFormat)num;
    GnmChannel sel[4] = {GNM_CHAN_X, GNM_CHAN_Y, GNM_CHAN_Z, GNM_CHAN_W};
    for (uint32_t i = n; i < 4; i++) sel[i] = i == 3 ? GNM_CHAN_CONSTANT1 : GNM_CHAN_CONSTANT0;
    d.chanx = sel[0], d.chany = sel[1], d.chanz = sel[2], d.chanw = sel[3];
    return d;
}

// The host formats the texture decoder hands out (VkFormat values) as GNM formats.
static int vk_gnm_format(uint32_t vk, GnmDataFormat *out) {
    enum { U = NUM_UNORM, S = NUM_SNORM, UI = NUM_UINT, SI = NUM_SINT, FL = NUM_FLOAT, SR = NUM_SRGB };
    static const uint8_t table[][4] = {
        // VkFormat, GNM data format, number format, components
        {9, 1, U, 1},     {10, 1, S, 1},     {13, 1, UI, 1},    {14, 1, SI, 1},    {16, 3, U, 2},
        {17, 3, S, 2},    {20, 3, UI, 2},    {21, 3, SI, 2},    {37, 10, U, 4},    {38, 10, S, 4},
        {41, 10, UI, 4},  {42, 10, SI, 4},   {43, 10, SR, 4},   {51, 10, U, 4},    {52, 10, S, 4},
        {55, 10, UI, 4},  {56, 10, SI, 4},   {57, 10, SR, 4},   {64, 9, U, 4},     {68, 9, UI, 4},
        {70, 2, U, 1},    {71, 2, S, 1},     {74, 2, UI, 1},    {75, 2, SI, 1},    {76, 2, FL, 1},
        {77, 5, U, 2},    {78, 5, S, 2},     {81, 5, UI, 2},    {82, 5, SI, 2},    {83, 5, FL, 2},
        {91, 12, U, 4},   {92, 12, S, 4},    {95, 12, UI, 4},   {96, 12, SI, 4},   {97, 12, FL, 4},
        {98, 4, UI, 1},   {99, 4, SI, 1},    {100, 4, FL, 1},   {101, 11, UI, 2},  {102, 11, SI, 2},
        {103, 11, FL, 2}, {107, 14, UI, 4},  {108, 14, SI, 4},  {109, 14, FL, 4},  {122, 6, FL, 3},
        {123, 34, FL, 3}, {124, 2, U, 1},    {126, 4, FL, 1},   {131, 35, U, 3},   {132, 35, SR, 3},
        {133, 35, U, 4},  {134, 35, SR, 4},  {135, 36, U, 4},   {136, 36, SR, 4},  {137, 37, U, 4},
        {138, 37, SR, 4}, {139, 38, U, 1},   {140, 38, S, 1},   {141, 39, U, 2},   {142, 39, S, 2},
        {143, 40, U, 3},  {144, 40, S, 3},   {145, 41, U, 4},   {146, 41, SR, 4},
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (table[i][0] == vk) {
            *out = data_format(table[i][1], table[i][2], table[i][3]);
            return 1;
        }
    if (vk == 44 || vk == 50) { // B8G8R8A8 UNORM, SRGB
        *out = data_format(10, vk == 50 ? NUM_SRGB : NUM_UNORM, 4);
        out->chanx = GNM_CHAN_Z, out->chanz = GNM_CHAN_X;
        return 1;
    }
    return 0;
}

// The header's swizzle over the format's own channel selects.
static void swizzle(GnmTexture *t, const uint32_t sw[4]) {
    GnmChannel base[4] = {t->dstselx, t->dstsely, t->dstselz, t->dstselw}, out[4];
    for (int i = 0; i < 4; i++)
        out[i] = sw[i] >= 2 && sw[i] <= 5 ? base[sw[i] - 2] : sw[i] >= 6 ? GNM_CHAN_CONSTANT1 : GNM_CHAN_CONSTANT0;
    t->dstselx = out[0], t->dstsely = out[1], t->dstselz = out[2], t->dstselw = out[3];
}

// Linear memory for decoded textures, in chunks up to TEXTURE_BUDGET; NULL past it.
static uint8_t *texture_alloc(uint64_t size, uint64_t align) {
    if (align < 256) align = 256;
    uint64_t at = (g.texture_chunk_used + align - 1) & ~(align - 1);
    if (!g.texture_chunk || at + size > g.texture_chunk_size) {
        uint64_t chunk = size > TEXTURE_CHUNK ? (size + 0xffff) & ~0xffffull : TEXTURE_CHUNK;
        if (g.texture_bytes + chunk > TEXTURE_BUDGET) return NULL;
        g.texture_chunk = direct(chunk, align);
        g.texture_chunk_size = chunk, g.texture_bytes += chunk, at = 0;
    }
    g.texture_chunk_used = at + size;
    return g.texture_chunk + at;
}

// The render target whose memory the header's level starts at: the same storage as the
// texture registered at its pool index, else the same host address.
// Memory pools' GPU addresses, learnt from registered textures: their storage's GPU address
// minus their offset.
static struct {
    uint64_t pool, va;
} pool_va[256];

static uint64_t pool_gpu(uint64_t pool) {
    for (int i = 0; i < 256 && pool_va[i].pool; i++)
        if (pool_va[i].pool == pool) return pool_va[i].va;
    return 0;
}

// How well target `t` fits header `n`: 0 not at all (another size: titles alias render
// targets of several sizes and formats in one memory). Exact size first, then same
// format (surface: the header's view may reinterpret one size's bits as another
// format), then the target drawn to last. Exact must outrank the stamp: the main
// 1280x720 target is drawn after a 620x132 text panel at the same pool offset in
// the same frame, and stamp-first ranked it above the panel, so the panel's header
// sampled the main target at the panel's size over its pitch (the first-seconds
// text smear: glyph rows sheared by the pitch mismatch). A header that is a smaller
// view of a larger live target has no exact-size entry at that memory in practice
// (the view's own entry is created by the draws that fill it), so the stamp still
// decides those.
static uint64_t target_fit(const Target *t, const NvnTexture *n, uint32_t level) {
    if (!n) return t->level || t->layer ? 0 : t->stamp & 0x1fffffffffffffull;
    uint32_t w = n->width >> level ? n->width >> level : 1, h = n->height >> level ? n->height >> level : 1;
    // A header no larger than the target reads its top-left corner (a 1x1 view of a 16x1
    // target, say): the target drawn last at that memory holds what the header sees.
    if (t->level != level || t->layer || t->width < w || t->height < h) return 0;
    int exact = t->width == w && t->height == h;
    GnmDataFormat view;
    int same = 0;
    if (t->depth_target)
        same = n->vk_format == 70 ? t->zbits == 16 : n->vk_format == 100 ? t->zbits != 16 : 0;
    else if (vk_gnm_format(n->vk_format, &view))
        same = view.surfacefmt == sceGnmRtBuildInfo(&t->rt).fmt.surfacefmt;
    return (uint64_t)exact << 62 | (uint64_t)same << 61 | (t->stamp & 0x1fffffffffffffull);
}

static const Target *texture_target(const NvnState *st, uint32_t index, uint64_t va, const uint8_t *host,
                                    const NvnTexture *n, uint32_t level) {
    uint64_t memory = 0, offset = 0;
    int registered = nvn_pool_texture(st->texture_pool, index, &memory, &offset);
    if (registered && !pool_gpu(memory) && va > offset)
        for (int i = 0; i < 256; i++)
            if (!pool_va[i].pool) {
                pool_va[i].pool = memory, pool_va[i].va = va - offset;
                g.target_epoch++; // headers seen before can match now
                break;
            }
    const Target *best = NULL;
    uint64_t fit = 0;
    for (int i = 0; i < TARGETS; i++) {
        const Target *t = &g.targets[i];
        if (!t->texture) continue;
        uint64_t base = pool_gpu(t->pool);
        int at = (registered && t->pool == memory && t->offset == offset) || (base && base + t->offset == va) ||
                 (host && t->host == host);
        uint64_t f = at ? target_fit(t, n, level) : 0;
        if (f > fit) best = t, fit = f;
    }
    return best;
}

static void log_texture(const char *what, const GnmTexture *t) {
    static uint32_t decoded, targets;
    if (*what == 'd' ? decoded++ >= 16 : targets++ >= 48) return;
    const uint32_t *w = (const uint32_t *)t;
    rt_log("theseus: switch1: GNM: %s texture %ux%u pitch %u format %u/%u tile %u sel %u%u%u%u at %p: %08x %08x %08x "
           "%08x %08x %08x %08x %08x\n", what, sceGnmTexGetWidth(t), sceGnmTexGetHeight(t), sceGnmTexGetPitch(t),
           t->dataformat, t->numformat, t->tilingindex, t->dstselx, t->dstsely, t->dstselz, t->dstselw,
           sceGnmTexGetBaseAddress(t), w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
}

// The T# over a render target's memory (base unset): its format, or the header's view of the
// same bits; `layers` > 1 a 2D array of that many layers.
static int target_texture(const Target *t, const NvnTexture *n, uint32_t layers, GnmTexture *tex,
                          uint32_t *pitch_out, GnmTileMode *tm_out) {
    GnmDataFormat f;
    GnmTileMode tm;
    uint32_t pitch;
    if (t->depth_target) {
        if (t->zbits == 24) {
            ONCE(0xc00000000ull | t->format, "sampling 24-bit depth target format %#x, white\n", t->format);
            return 0;
        }
        f = t->zbits == 16 ? GNM_FMT_R16_UNORM : GNM_FMT_R32_FLOAT;
        tm = (GnmTileMode)t->drt.zinfo.tilemodeindex;
        pitch = sceGnmDrtGetPaddedWidth(&t->drt);
    } else {
        GpaTextureInfo info = sceGnmRtBuildInfo(&t->rt);
        f = info.fmt, tm = info.tm, pitch = info.pitch;
        // The header's format views the same bits: the tiling depends on the element size only.
        GnmDataFormat view;
        if (n && vk_gnm_format(n->vk_format, &view) &&
            sceGnmDfGetTotalBitsPerElement(view) == sceGnmDfGetTotalBitsPerElement(f))
            f = view;
    }
    if (sceGnmTexCreate2d(tex, NULL, f, t->width, t->height, 1, tm, GNM_GPU_BASE, NULL, NULL) != GNM_ERROR_OK) {
        ONCE(0xc10000000ull | t->format, "no texture over target format %#x %ux%u, white\n", t->format, t->width,
             t->height);
        return 0;
    }
    sceGnmTexSetPitch(tex, pitch);
    if (layers > 1) {
        // A cube map's faces are array slices; the shader picks one from its direction.
        tex->type = n && n->cube && layers % 6 == 0 ? GNM_TEXTURE_CUBEMAP : GNM_TEXTURE_2D_ARRAY;
        sceGnmTexSetDepth(tex, layers);
        tex->basearray = 0, tex->lastarray = layers - 1;
    }
    *pitch_out = pitch, *tm_out = tm;
    return 1;
}

// The byte stride of the target's layers as the texture unit addresses an array of them (the
// tiled size of one layer: thin tilings keep layers apart), 0 when it has none. GPA sizes a 2D
// array's slices as if its depth were the layer count, so it is asked about one layer.
static uint64_t layer_stride(const Target *t, uint32_t layers, uint64_t *total) {
    GnmTexture tex;
    uint32_t pitch;
    GnmTileMode tm;
    if (!target_texture(t, NULL, 1, &tex, &pitch, &tm)) return 0;
    GpaTextureInfo ti = sceGnmTexBuildInfo(&tex);
    uint64_t size = 0, at = 0;
    if (sceGpaComputeSurfaceSizeOffset(&size, &at, &ti, 0, 0) != GPA_ERR_OK) return 0;
    *total = size * layers;
    return size;
}

// Gives a new target its memory: its own, or its layer of the texture's block (allocated with
// the first layer seen). 0 when the layers cannot share one.
static int place(Target *t, Target *sibling, uint64_t size, uint64_t align, uint32_t layers) {
    t->size = size;
    if (layers > 1 && sibling && sibling->layers == layers) {
        t->block = sibling->block, t->layers = layers, t->slice = sibling->slice;
        t->base = t->block + t->layer * t->slice;
        return 1;
    }
    if (layers > 1) {
        // The color and depth blocks address layer n at n times the size of one layer: the
        // texture unit must agree.
        uint64_t total = 0, slice = layer_stride(t, layers, &total);
        if (slice != size) {
            if (first_time(0xd00000000ull ^ (uint64_t)t->format << 40 ^ (uint64_t)t->width << 20 ^ t->height))
                rt_log("theseus: switch1: GNM: target %ux%u format %#x: layer stride %#" PRIx64 " is not its size %#"
                       PRIx64 ", %u layers allocated alone\n", t->width, t->height, t->format, slice, size, layers);
        } else {
            t->block = direct(total, align), t->layers = layers, t->slice = slice;
            t->base = t->block + t->layer * slice;
            return 1;
        }
    }
    t->base = direct(size, align);
    return 1;
}

// Where level `level`, layer `layer` of a mip chain lives: GCN keeps every (pow2-padded) layer of
// a level together. GPA sizes a 2D array's levels as if its depth were its layer count, so the
// layout is built from one layer's level sizes. 0 when GPA fails.
static int chain_offset(const GnmTexture *tex, uint32_t level, uint32_t layer, uint64_t *size, uint64_t *offset) {
    GnmTexture one = *tex;
    one.type = GNM_TEXTURE_2D, one.basearray = one.lastarray = 0;
    sceGnmTexSetDepth(&one, 1);
    GpaTextureInfo ti = sceGnmTexBuildInfo(&one);
    uint32_t slices = sceGnmTexBuildInfo(tex).numslices;
    uint64_t at = 0, s = 0, o = 0;
    for (uint32_t m = 0; m <= level; m++) {
        if (sceGpaComputeSurfaceSizeOffset(&s, &o, &ti, m, 0) != GPA_ERR_OK) return 0;
        if (m < level) at += s * slices;
    }
    *size = s, *offset = at + s * layer;
    return 1;
}

// Gives a new color target (its RT made) its level and layer of the texture's mip chain,
// allocated with the first seen; 0 when GPA's layout disagrees with the RT's (it is then
// placed alone). `target` is the builder's texture target (8 cube map, 9 cube map array).
static int chain_place(Target *t, uint32_t target, uint32_t width, uint32_t height, uint32_t layers, uint32_t levels,
                       uint64_t size) {
    Chain *c = NULL, *free_chain = NULL;
    for (int i = 0; i < CHAINS && !c; i++) {
        Chain *k = &g.chains[i];
        if (!k->block) free_chain = free_chain ? free_chain : k;
        else if (k->pool == t->pool && k->offset == t->offset && k->format == t->format && k->width == width &&
                 k->height == height && k->layers == layers && k->levels == levels)
            c = k;
    }
    if (!c) {
        if (!free_chain) {
            ONCE(0xd30000000ull, "more than %d mip chains, further levels allocated alone\n", CHAINS);
            return 0;
        }
        int cube = (target == 8 || target == 9) && layers % 6 == 0;
        GnmTextureCreateInfo ci;
        memset(&ci, 0, sizeof ci);
        ci.format = sceGnmRtBuildInfo(&t->rt).fmt;
        ci.texturetype = cube ? GNM_TEXTURE_CUBEMAP : layers > 1 ? GNM_TEXTURE_2D_ARRAY : GNM_TEXTURE_2D;
        ci.width = width, ci.height = height, ci.depth = 1, ci.nummiplevels = levels;
        ci.numslices = cube ? layers / 6 : layers, ci.numfragments = 1;
        ci.tilemodehint = GNM_TM_THIN_1D_THIN, ci.mingpumode = GNM_GPU_BASE;
        GnmTexture tex;
        uint64_t last = 0, at = 0;
        int made = sceGnmCreateTexture(&tex, &ci) == GNM_ERROR_OK;
        if (!made || !chain_offset(&tex, levels - 1, 0, &last, &at)) {
            ONCE(0xd40000000ull | t->format, "no mip chain for %ux%u format %#x, %u levels allocated alone\n", width,
                 height, t->format, levels);
            return 0;
        }
        uint64_t total = at + last * sceGnmTexBuildInfo(&tex).numslices;
        memset(free_chain, 0, sizeof *free_chain);
        c = free_chain;
        c->pool = t->pool, c->offset = t->offset, c->format = t->format;
        c->width = width, c->height = height, c->layers = layers, c->levels = levels;
        c->block = direct(total, 0x10000);
        tex.basearray = 0, tex.lastarray = layers - 1;
        sceGnmTexSetBaseAddress(&tex, c->block);
        c->tex = tex;
        rt_log("theseus: switch1: GNM: mip chain %ux%u format %#x, %u levels of %u %s at %p (%#" PRIx64
               " bytes, pitch %u, pow2pad %u)\n", width, height, t->format, levels, layers, cube ? "faces" : "layers",
               (void *)c->block, total, sceGnmTexGetPitch(&tex), tex.pow2pad);
    }
    uint64_t s = 0, at = 0;
    int ok = chain_offset(&c->tex, t->level, t->layer, &s, &at);
    if (ok && s != size && c->tex.pow2pad) {
        // Mip chains are laid out at power-of-two sizes: draw into the level with
        // that pitch and height; viewports and scissors keep draws to the real size.
        uint32_t w = 1, h = 1, lw = width >> t->level ? width >> t->level : 1, lh = height >> t->level ? height >> t->level : 1;
        while (w < lw) w <<= 1;
        while (h < lh) h <<= 1;
        GnmRenderTargetCreateInfo ci;
        GnmRenderTarget rt;
        uint64_t padded = 0;
        uint32_t align = 0;
        sceGnmRtInitColorTargetCreateInfo(&ci, gnm_format(&t->fmt, 1), w < 8 ? 8 : w, h < 8 ? 8 : h, 1, 1, 1,
                                          GNM_TM_THIN_1D_THIN, GNM_GPU_BASE);
        if (sceGnmCreateRenderTarget(&rt, &ci) == GNM_ERROR_OK && sceGnmRtCalcByteSize(&padded, &align, &rt) == GNM_ERROR_OK &&
            padded == s)
            t->rt = rt, size = s;
    }
    if (!ok || s != size) {
        ONCE(0xd50000000ull ^ (uint64_t)t->format << 40 ^ (uint64_t)t->width << 20 ^ t->height,
             "mip chain %ux%u format %#x level %u: GPA level size %#" PRIx64 " is not the target's %#" PRIx64
             ", allocated alone\n", width, height, t->format, t->level, s, size);
        return 0;
    }
    t->chain = c, t->base = c->block + at, t->size = s;
    return 1;
}

// A T# over a render target's memory, with the header's swizzle; an array of its layers when
// the header has them.
static int target_sharp(const Target *t, const NvnTexture *n, uint8_t out[32]) {
    GnmTexture tex;
    GnmTileMode tm;
    uint32_t pitch;
    if (t->chain) {
        // The whole chain from the header's first level: the sampler's level-of-detail range
        // and the shader's explicit levels pick within it.
        tex = t->chain->tex;
        GnmDataFormat view;
        if (n && vk_gnm_format(n->vk_format, &view) &&
            sceGnmDfGetTotalBitsPerElement(view) == sceGnmDfGetTotalBitsPerElement(sceGnmTexGetFormat(&tex)))
            sceGnmTexSetFormat(&tex, view);
        uint32_t first = n ? n->min_level : 0;
        tex.baselevel = first < t->chain->levels ? first : t->chain->levels - 1;
        if (n && n->depth > 1 && t->chain->layers == n->depth && !first) {
            // A 3D texture (the 8x8x8 color-grading LUT): level 0's slices lie like an
            // array's. Deeper levels would need a 3D mip layout the chain does not have.
            tex.type = GNM_TEXTURE_3D, tex.basearray = tex.lastarray = 0;
            sceGnmTexSetDepth(&tex, n->depth);
        } else if (!n || n->layers <= 1) {
            tex.type = GNM_TEXTURE_2D, tex.basearray = tex.lastarray = t->layer;
            sceGnmTexSetDepth(&tex, 1);
            if (n && n->depth > 1)
                ONCE(0xd80000000ull | n->vk_format, "3D header %ux%ux%u samples target %#" PRIx64 " as one 2D slice\n",
                     n->width, n->height, n->depth, t->texture);
        } else if (!n->cube && tex.type == GNM_TEXTURE_CUBEMAP) {
            tex.type = GNM_TEXTURE_2D_ARRAY;
            sceGnmTexSetDepth(&tex, t->chain->layers);
        }
        if (n) swizzle(&tex, n->swizzle);
        if (first_time(0xd60000000ull ^ (uint64_t)(uintptr_t)t->chain ^ (uint64_t)(n ? n->vk_format : 0) << 40))
            log_texture("chain", &tex);
        memcpy(out, &tex, 32);
        return 1;
    }
    uint32_t layers = n && n->layers > 1 && t->block && t->layers > 1 ? t->layers : 1;
    // A 3D texture over a layered target (the 8x8x8 color-grading LUT, written as eight
    // 8x8 layer targets of one block): bind the block as 3D so the shader's z picks the
    // slice. Without this the header sampled slice 0 as a 2D texture and blue graded
    // as if it were 0 (the yellow save-select background).
    uint32_t depth3d = n && n->depth > 1 && t->block && t->layers == n->depth ? n->depth : 1;
    if (depth3d > 1) layers = depth3d;
    else if (n && n->depth > 1)
        ONCE(0xd80000000ull | n->vk_format, "3D header %ux%ux%u samples target %#" PRIx64 " as one 2D slice\n",
             n->width, n->height, n->depth, t->texture);
    if (n && n->layers > 1 && layers == 1)
        ONCE(0xd10000000ull | t->format, "header of %u layers samples target %#" PRIx64 " format %#x with one\n",
             n->layers, t->texture, t->format);
    if (!target_texture(t, n, layers, &tex, &pitch, &tm)) return 0;
    if (depth3d > 1) tex.type = GNM_TEXTURE_3D, tex.basearray = tex.lastarray = 0;
    if (n) { // a smaller header: its own size over the target's pitch
        uint32_t w = n->width >> t->level ? n->width >> t->level : 1, h = n->height >> t->level ? n->height >> t->level : 1;
        if (w < t->width) sceGnmTexSetWidth(&tex, w);
        if (h < t->height) sceGnmTexSetHeight(&tex, h);
    }
    sceGnmTexSetBaseAddress(&tex, layers > 1 ? t->block : t->base);
    uint64_t room = layers > 1 ? t->slice * (layers - 1) + t->size : t->size;
    // The texture unit reads the whole tiled surface: it must fit the target's allocation.
    GpaTextureInfo ti = sceGnmTexBuildInfo(&tex);
    uint64_t need = 0, at = 0;
    // (An array's block was sized for its layers by place.)
    if (layers == 1 && (sceGpaComputeSurfaceSizeOffset(&need, &at, &ti, 0, 0) != GPA_ERR_OK ||
                        need > ((room + 0xffff) & ~0xffffull))) {
        if (first_time(0xcd0000000ull ^ (uint64_t)(uintptr_t)t))
            rt_log("theseus: switch1: GNM: texture over target %#" PRIx64 " %ux%u format %#x%s needs %#" PRIx64
                   " bytes of its %#" PRIx64 " (pitch %u, tile mode %u), white\n", t->texture, t->width, t->height,
                   t->format, t->depth_target ? " depth" : "", need, t->size, pitch, (unsigned)tm);
        return 0;
    }
    if (n) swizzle(&tex, n->swizzle);
    if (first_time(0xcb0000000ull ^ (uint64_t)(uintptr_t)t ^ (uint64_t)(n ? n->vk_format : 0) << 40))
        rt_log("theseus: switch1: GNM: sampling target %#" PRIx64 " %ux%u format %#x through header %ux%u host format %u"
               " swizzle %u%u%u%u\n", t->texture, t->width, t->height, t->format, n ? n->width : 0, n ? n->height : 0,
               n ? n->vk_format : 0, n ? n->swizzle[0] : 0, n ? n->swizzle[1] : 0, n ? n->swizzle[2] : 0,
               n ? n->swizzle[3] : 0);
    log_texture("target", &tex);
    memcpy(out, &tex, 32);
    return 1;
}

// The header's first level untiled into linear memory.
static float half_float(uint32_t h);

// A sampled hash of the guest bytes behind a texture: up to 1024 eight-byte samples.
static uint64_t guest_print(uint64_t va, uint64_t size) {
    uint64_t avail;
    const uint8_t *p = size ? guest(va, size, &avail) : NULL;
    if (!p) return 0;
    if (avail < size) size = avail;
    uint64_t step = size / 1024 > 256 ? (size / 1024 + 7) & ~7ull : 256, h = 0xcbf29ce484222325ull;
    for (uint64_t off = 0; off + 8 <= size; off += step) {
        uint64_t v;
        memcpy(&v, p + off, 8);
        h = (h ^ v) * 0x100000001b3ull;
    }
    return h;
}

static int decoded_sharp(const uint32_t *words, const NvnTexture *n, uint8_t out[32], TextureEntry *e) {
    GnmDataFormat f;
    if (!vk_gnm_format(n->vk_format, &f)) {
        ONCE(0xc20000000ull | n->vk_format, "texture host format %u unsupported, white\n", n->vk_format);
        return 0;
    }
    if (n->cube)
        ONCE(0xd20000000ull | n->vk_format, "cube texture %#" PRIx64 " %ux%u host format %u decoded as its first face\n",
             n->address, n->width, n->height, n->vk_format);
    GnmTexture tex;
    uint64_t size;
    uint32_t align;
    // Block-compressed textures cannot be linear: they go 1D-tiled (8x8 blocks per tile,
    // Morton order inside).
    int bc = f.surfacefmt >= 35 && f.surfacefmt <= 41;
    if (sceGnmTexCreate2d(&tex, NULL, f, n->width, n->height, 1, bc ? GNM_TM_THIN_1D_THIN : GNM_TM_DISPLAY_LINEAR_ALIGNED,
                          GNM_GPU_BASE, &size, &align) != GNM_ERROR_OK) {
        ONCE(0xc30000000ull | n->vk_format, "no %ux%u texture of host format %u, white\n", n->width, n->height,
             n->vk_format);
        return 0;
    }
    uint32_t bw = n->block_width ? n->block_width : 1, bh = n->block_height ? n->block_height : 1;
    uint64_t pitch = (uint64_t)sceGnmTexGetPitch(&tex) / bw * n->bytes, rows = (n->height + bh - 1) / bh;
    if (n->depth > 1) {
        // A 3D texture: linear slices of `rows` rows, one after another, 256-byte aligned.
        if (bc || (pitch * rows) % 256) {
            ONCE(0xc70000000ull | n->vk_format, "3D texture %ux%ux%u host format %u, white\n", n->width, n->height,
                 n->depth, n->vk_format);
            return 0;
        }
        tex.type = GNM_TEXTURE_3D;
        sceGnmTexSetDepth(&tex, n->depth);
        size = pitch * rows * n->depth;
        rows *= n->depth;
    }
    if (bc) {
        uint64_t bx = ((n->width + 3) / 4 + 7) & ~7ull, by = (rows + 7) & ~7ull;
        sceGnmTexSetPitch(&tex, (uint32_t)bx * 4);
        tex.tilingindex = GNM_TM_THIN_1D_THIN;
        pitch = bx * n->bytes;
        if (bx * by * n->bytes > size) size = bx * by * n->bytes;
    }
    if (pitch * rows > size) {
        ONCE(0xc40000000ull | n->vk_format, "texture %ux%u host format %u: pitch %" PRIu64 " x %" PRIu64
             " rows over %" PRIu64 " bytes, white\n", n->width, n->height, n->vk_format, pitch, rows, size);
        return 0;
    }
    uint8_t *mem = e->mem && e->mem_size == size ? e->mem : texture_alloc(size, align);
    // Re-decoding into the same memory: draws in submitted buffers may still sample it, so
    // wait for those (draws already emitted into the open buffer sample the new contents,
    // as within one buffer before pipelining).
    if (mem && mem == e->mem) wait_label(g.serial);
    if (mem != e->mem) e->mem = mem, e->mem_size = size;
    if (!mem) {
        ONCE(0xc50000000ull, "decoded textures past %llu MiB, further ones white\n", TEXTURE_BUDGET >> 20);
        return 0;
    }
    uint8_t *linear = mem;
    if (bc && !(linear = malloc(pitch * rows))) rt_fatal("switch1: GNM: no memory to tile a texture");
    if (!switch1_nvn_texture_read(words, linear, (uint32_t)pitch, (uint32_t)rows)) {
        ONCE(0xc60000000ull | n->vk_format, "texture %#" PRIx64 " %ux%u unreadable, white\n", n->address, n->width,
             n->height);
        if (bc) free(linear);
        return 0;
    }
    if (bc) {
        uint32_t eb = n->bytes, tiles_x = (uint32_t)(pitch / eb / 8);
        for (uint32_t y = 0; y < rows; y++)
            for (uint32_t x = 0; x < pitch / eb; x++) {
                uint32_t morton = (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2 | (x & 4) << 2 | (y & 4) << 3;
                uint64_t tile = (uint64_t)(y >> 3) * tiles_x + (x >> 3);
                memcpy(mem + (tile * 64 + morton) * eb, linear + y * pitch + (uint64_t)x * eb, eb);
            }
        free(linear);
    }
    static int logged3d;
    if (n->depth > 1 && n->vk_format == 97 && logged3d++ < 8) { // debug: a 3D RGBA16F texture's values
        float lo = INFINITY, hi = -INFINITY;
        double sum = 0;
        uint64_t count = 0;
        for (uint64_t y = 0; y < rows; y++)
            for (uint64_t x = 0; x < (uint64_t)n->width * 4; x++) {
                uint16_t h;
                memcpy(&h, mem + y * pitch + x * 2, 2);
                float v = half_float(h);
                if (v != v || fabsf(v) > 1e30f) continue;
                lo = v < lo ? v : lo, hi = v > hi ? v : hi, sum += v, count++;
            }
        rt_log("theseus: switch1: GNM: 3D texture %#" PRIx64 " %ux%ux%u: %g..%g mean %g, header %08x %08x %08x %08x"
               " %08x %08x %08x %08x\n", n->address, n->width, n->height, n->depth, lo, hi, count ? sum / count : 0,
               words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
    }
    sceGnmTexSetBaseAddress(&tex, mem);
    swizzle(&tex, n->swizzle);
    log_texture("decoded", &tex);
    memcpy(out, &tex, 32);
    g.textures_decoded++;
    return 1;
}

static TextureEntry *texture_entry(const uint32_t *words, uint32_t level) {
    uint64_t h = 0xcbf29ce484222325ull ^ level;
    for (int i = 0; i < 8; i++) h = (h ^ words[i]) * 0x100000001b3ull;
    for (uint32_t i = (uint32_t)(h >> 32) % TEXTURE_ENTRIES, n = 0; n < 64; i = (i + 1) % TEXTURE_ENTRIES, n++) {
        TextureEntry *e = &g.textures[i];
        if (e->used && e->level == level && !memcmp(e->words, words, 32)) return e;
        if (!e->used) {
            memset(e, 0, sizeof *e);
            memcpy(e->words, words, 32);
            e->used = 1, e->level = level;
            e->epoch = UINT64_MAX;
            return e;
        }
    }
    return NULL;
}

static uint64_t prof_tf2[8]; // debug: texture_for split (entry ticks, fit ticks, -, -, calls, newer, resolves, early returns)

// The T# for a texture header; NULL when it samples white.
static const TextureEntry *texture_for(const uint32_t *words, const NvnState *st, uint32_t index,
                                      uint32_t sampler_level) {
    prof_tf2[4]++; // debug
    uint64_t tf2t = PROF_T(); // debug
    TextureEntry *e = texture_entry(words, sampler_level);
    prof_tf2[0] += PROF_T() - tf2t; // debug: entry lookup
    if (!e) {
        ONCE(0xc70000000ull, "texture table full, further textures white\n");
        return NULL;
    }
    // The print recompare (guest_print samples up to 1024 texels) ran on the first
    // sample of every decoded texture every frame: 1081 ticks/1e6 measured. Guest
    // texels are written once at upload in practice; an in-place rewrite of an
    // already-decoded texture now appears up to 8 frames late instead of next frame.
    if (e->has_decoded > 0 && !e->target && e->checked <= g.frame) {
        e->checked = g.frame + 8;
        tf2t = PROF_T(), prof_tf2[3]++; // debug
        wait_guest_write(e->va, e->guest_size); // the print reads the guest texels on the CPU
        if (guest_print(e->va, e->guest_size) != e->print) e->has_decoded = 0, e->epoch = UINT64_MAX, g.textures_redecoded++;
        prof_tf2[2] += PROF_T() - tf2t; // debug: print recheck
    }
    if (e->epoch == g.target_epoch) {
        // A render target this header was matched to can go stale without any target
        // being created: titles alias several sizes and formats in one memory, and
        // the member drawn last holds what the header sees (target_fit's stamp rank).
        // If a sibling at the same storage now fits the header better than the bound
        // target, resolve again instead of sampling the previous alias. Comparing
        // fits (not just stamps) keeps chain levels of one texture -- drawn in turn
        // every frame -- from forcing a resolve on every hit.
        int stale = 0;
        if (e->target) {
            Target *mine = (Target *)e->target; // for its alias list; contents are the table's
            if (mine->aliases_epoch != g.target_epoch) {
                // Rebuild this target's alias list (other targets at the same storage).
                free(mine->aliases);
                mine->aliases = NULL, mine->naliases = 0;
                uint16_t *list = NULL;
                for (int i = 0; i < TARGETS; i++) {
                    const Target *t = &g.targets[i];
                    if (!t->texture || t == mine) continue;
                    if (!((mine->pool && t->pool == mine->pool && t->offset == mine->offset) ||
                          (mine->host && t->host == mine->host)))
                        continue;
                    uint16_t *grown = realloc(list, (mine->naliases + 1) * sizeof *grown);
                    if (!grown) break;
                    list = grown, list[mine->naliases++] = (uint16_t)i;
                }
                mine->aliases = list, mine->aliases_epoch = g.target_epoch;
            }
            int newer = 0;
            uint64_t aliasmax = 0;
            for (uint32_t i = 0; i < mine->naliases; i++) {
                uint64_t s = g.targets[mine->aliases[i]].stamp;
                if (s > aliasmax) aliasmax = s;
                if (s > mine->stamp) newer = 1;
            }
            if (newer) {
                // The fit comparison is static per (header, target set); only the stamps
                // move. Cache the verdict at the stamps it was computed with.
                if (e->fit_valid && e->fit_aliasmax == aliasmax && e->fit_mine == mine->stamp)
                    stale = e->fit_stale;
                else {
                    prof_tf2[5]++; // debug
                    tf2t = PROF_T(); // debug
                    NvnTexture n;
                    if (switch1_nvn_texture(words, &n)) {
                        uint32_t level = n.min_level + sampler_level;
                        level = level > 15 ? 15 : level;
                        uint64_t mine_fit = target_fit(mine, &n, level);
                        for (uint32_t i = 0; i < mine->naliases && !stale; i++)
                            if (target_fit(&g.targets[mine->aliases[i]], &n, level) > mine_fit) stale = 1;
                    }
                    prof_tf2[1] += PROF_T() - tf2t; // debug: fit check
                    e->fit_aliasmax = aliasmax, e->fit_mine = mine->stamp;
                    e->fit_stale = stale, e->fit_valid = 1;
                }
            }
        }
        if (!stale) { prof_tf2[7]++; return e->ok ? e : NULL; } // debug
    }
    prof_tf2[6]++; // debug: full resolve
    e->epoch = g.target_epoch;
    NvnTexture n;
    int known = switch1_nvn_texture(words, &n);
    // TIC words 1 and 2: the address's low 32 and high 16 bits.
    uint64_t va = known ? n.address : words[1] | (uint64_t)(words[2] & 0xffff) << 32, avail;
    const uint8_t *host = guest(va, 1, &avail);
    // Render targets hold one level each: the one the header and sampler start at.
    uint32_t level = (known ? n.min_level : 0) + sampler_level;
    const Target *t = texture_target(st, index, va, host, known ? &n : NULL, level > 15 ? 15 : level);
    e->target = t, e->fit_valid = 0;
    static uint32_t unmatched;
    if (!t && known && n.width >= 640 && n.width != 1024 && n.width != 2048 && unmatched < 16 &&
        first_time(0xca0000000ull ^ va) && ++unmatched) {
        rt_log("theseus: switch1: GNM: texture %#" PRIx64 " %ux%u (host %p) matches no target; targets:", va, n.width,
               n.height, (const void *)host);
        for (int i = 0; i < TARGETS; i++)
            if (g.targets[i].texture && g.targets[i].width >= 640)
                rt_log(" %ux%u pool %#" PRIx64 "+%#" PRIx64 " host %p;", g.targets[i].width, g.targets[i].height,
                       g.targets[i].pool, g.targets[i].offset, (const void *)g.targets[i].host);
        rt_log("\n");
    }
    if (t) {
        e->ok = target_sharp(t, known ? &n : NULL, e->tsharp);
        if (e->ok) g.textures_aliased++;
        return e->ok ? e : NULL;
    }
    if (!known) {
        ONCE(0xc80000000ull | (words[0] & 0x7f), "texture header %08x %08x %08x %08x unsupported, white\n", words[0],
             words[2], words[3], words[4]);
        return NULL;
    }
    if (!e->has_decoded) {
        e->va = n.address, e->guest_size = n.guest_size;
        wait_guest_write(e->va, e->guest_size); // the print and the decode read the guest texels
        e->print = guest_print(e->va, e->guest_size), e->checked = g.frame + 8;
        e->has_decoded = decoded_sharp(words, &n, e->decoded, e) ? 1 : -1;
    }
    e->ok = e->has_decoded > 0;
    if (e->ok) memcpy(e->tsharp, e->decoded, 32);
    return e->ok ? e : NULL;
}

// An S# from a sampler header (TSC).
static void sampler_sharp(const uint32_t *w, uint8_t out[16]) {
    static const uint8_t wrap[8] = {GNM_TEX_CLAMP_WRAP,
                                    GNM_TEX_CLAMP_MIRROR,
                                    GNM_TEX_CLAMP_CLAMP_LAST_TEXEL,
                                    GNM_TEX_CLAMP_CLAMP_BORDER,
                                    GNM_TEX_CLAMP_CLAMP_LAST_TEXEL,
                                    GNM_TEX_CLAMP_MIRROR_ONCE_LAST_TEXEL,
                                    GNM_TEX_CLAMP_MIRROR_ONCE_BORDER,
                                    GNM_TEX_CLAMP_MIRROR_ONCE_LAST_TEXEL};
    GnmSampler s;
    memset(&s, 0, sizeof s);
    s.clampx = (GnmTexClamp)wrap[w[0] & 7];
    s.clampy = (GnmTexClamp)wrap[w[0] >> 3 & 7];
    s.clampz = (GnmTexClamp)wrap[w[0] >> 6 & 7];
    if (w[0] >> 9 & 1) s.depthcomparefunc = (GnmDepthCompare)(w[0] >> 10 & 7);
    s.xymagfilter = (w[1] & 3) == 2 ? GNM_FILTER_BILINEAR : GNM_FILTER_POINT;
    s.xyminfilter = (w[1] >> 4 & 3) == 2 ? GNM_FILTER_BILINEAR : GNM_FILTER_POINT;
    // Word 1 bits 6-7 the mip filter (1 none, 2 point, 3 linear); word 2 the level-of-detail
    // clamp (4.8, bits 0-11 and 12-23). Only mip chains have levels past the first.
    s.mipfilter = (w[1] >> 6 & 3) == 3 ? GNM_MIPFILTER_LINEAR : (w[1] >> 6 & 3) == 2 ? GNM_MIPFILTER_POINT
                                                                                    : GNM_MIPFILTER_NONE;
    s.minlod = w[2] & 0xfff, s.maxlod = w[2] >> 12 & 0xfff;
    float b[4];
    memcpy(b, w + 4, 16);
    s.bordercolortype = b[3] == 0 ? GNM_BORDER_COLOR_TRANS_BLACK
                        : b[0] == 0 && b[1] == 0 && b[2] == 0 ? GNM_BORDER_COLOR_OPAQUE_BLACK
                                                              : GNM_BORDER_COLOR_OPAQUE_WHITE;
    memcpy(out, &s, 16);
}

static uint64_t prof_pe[2]; // debug: pool_entry cache hit, miss

// A pool entry's words: nvn_pool_entry takes a mutex and hashes per texture per
// draw (~13k/frame), while a pool's base/count only change on re-registration (the
// resources generation). Cache (base, count) per pool instead of per entry: the
// words stay in guest memory and are re-read on every call like before.
static const uint32_t *pool_entry(uint64_t pool, int sampler, uint32_t index) {
    static struct {
        uint64_t pool, gen;
        const uint8_t *base;
        uint32_t count;
        int sampler;
    } cache[256];
    uint64_t gen = nvn_resources_generation();
    uint64_t h = (pool * 0x9e3779b97f4a7c15ull) ^ (uint64_t)sampler << 40;
    typeof(cache[0]) *e = &cache[(h >> 56) & 255];
    if (e->gen == gen && e->pool == pool && e->sampler == sampler) {
        prof_pe[0]++; // debug
        return e->base && index < e->count ? (const uint32_t *)(e->base + 32ull * index) : NULL;
    }
    prof_pe[1]++; // debug
    const uint8_t *base = NULL;
    uint32_t count = 0;
    nvn_pool_info(pool, sampler, &base, &count);
    *e = (typeof(*e)){pool, gen, base, count, sampler};
    return base && index < count ? (const uint32_t *)(base + 32ull * index) : NULL;
}

static Target *samp_cap[32]; // debug: sampled targets of the table being built (table_cached)
static int samp_capn = -1; // debug: -1 off, else append count (999: overflow)
static uint64_t prof_td[3], prof_tdcalls; // debug: texture loop split (handle, texture_for, sampler)

// Binding `d` (T# and S#) for a texture handle: TIC index bits 0-19, TSC index 20-31.
static const TextureEntry *texture_descriptor(uint8_t *d, uint32_t handle, const NvnState *st) {
    if (g.white_textures || white_now) { // debug
        memcpy(d, g.dummy_texture, 48);
        return NULL;
    }
    uint64_t td1 = PROF_T(); // debug
    const uint32_t *tic = pool_entry(st->texture_pool, 0, handle & 0xfffff);
    const uint32_t *tsc = pool_entry(st->sampler_pool, 1, handle >> 20);
    uint32_t words[8]; // the guest can rewrite its pools meanwhile
    if (tic) memcpy(words, tic, sizeof words);
    // TSC word 2 bits 0-11: the minimum level of detail (4.8): titles pick a level with it.
    const TextureEntry *e = tic ? texture_for(words, st, handle & 0xfffff, tsc ? (tsc[2] & 0xfff) >> 8 : 0) : NULL;
    prof_td[1] += PROF_T() - td1, prof_tdcalls++; // debug: pools + texture_for
    if (g.trace_draw) {
        NvnTexture n = {0};
        int known = tic && switch1_nvn_texture(words, &n);
        rt_log("theseus: switch1: GNM:   samples %#x: %ux%u host format %u at %#" PRIx64 "%s -> target %#" PRIx64
               " %ux%u format %#x\n", handle, n.width, n.height, n.vk_format, n.address, known ? "" : " (unknown)",
               e && e->target ? e->target->texture : 0, e && e->target ? e->target->width : 0,
               e && e->target ? e->target->height : 0, e && e->target ? e->target->format : 0);
    }
    if (!tic || !tsc)
        ONCE(0xc90000000ull | !tic, "texture handle %#x outside its pools (%#" PRIx64 ", %#" PRIx64 "), white\n",
             handle, st->texture_pool, st->sampler_pool);
    if (e && e->target && (e->target->written > g.flushed || (e->target->chain && e->target->chain->written > g.flushed))) {
        tsd_stamp('E', 3, 0); // debug: TSDRAW
        flush_barrier(); // drawn to since the last CB/DB flush
        tsd_stamp('E', 11, 0); // debug
    }
    if (e && e->target) {
        // Remember the sampling for the write-after-read barrier in draw(): a later
        // draw into this target in the same command buffer must not overwrite texels
        // this draw's waves are still fetching (the blur ping-pong's hazard).
        Target *samp = (Target *)e->target; // entries hold targets const; the table is mutable
        samp->sampled = g.drain + 1;
        if (samp->chain) samp->chain->sampled = g.drain + 1;
        if (samp_capn >= 0 && samp_capn < 32) samp_cap[samp_capn++] = samp; // debug
        else if (samp_capn >= 0) samp_capn = 999; // debug
    }
    memcpy(d, e ? e->tsharp : g.dummy_texture, 32);
    if (tsc) {
        td1 = PROF_T(); // debug
        sampler_sharp(tsc, d + 32);
        prof_td[2] += PROF_T() - td1; // debug: sampler decode
    } else
        memcpy(d + 32, g.dummy_texture + 32, 16);
    return e;
}

// The buffer whose descriptor the driver keeps at `off` in constant buffer 0, 0 if none:
// graphics stages' storage buffers at 0x110 + 0x100 * (SPH type - 1); compute's uniform
// buffers at 0x210 and storage buffers at 0x310, as compute reads both from global memory
// (README.md).
static int descriptor_range(const Stage *s, uint32_t off, uint32_t nvn_stage, const NvnState *st, NvnRange *r) {
    int64_t i;
    if (s->kind != KIND_COMPUTE) i = (int64_t)(off / 16) - 1 - 16 * (int64_t)s->kind;
    else if (off >= 0x210 && off < 0x310) {
        i = (off - 0x210) / 16;
        if (i >= NVN_UNIFORMS) return 0;
        *r = st->uniform[nvn_stage][i];
        return 1;
    } else i = (int64_t)(off / 16) - 0x31;
    if (i < 0 || i >= NVN_STORAGE) return 0;
    *r = st->storage[nvn_stage][i];
    return 1;
}

// debug: constant-buffer-0 synthesis volume in table_for (bytes memset into the WC arena)
static uint64_t prof_c0, prof_c0n;
// debug: table_for sub-costs (rdtsc ticks): table memset, cbuf loop, texture loop, storage loop
static uint64_t prof_tf[4];

// Texture k's bindless handle from the state: BindTexture slots, or a word in a
// uniform cbuf (plus its sampler half from texture_or). 0 (unresolved, white) when none.
static int texture_handle(const Stage *s, uint32_t nvn_stage, const NvnState *st, uint32_t k, uint32_t *handle, int wait) {
    const NvnShaderInfo *in = &s->info;
    uint32_t cb = in->texture_cbuf[k], off = in->texture_offset[k];
    int have = 0;
    *handle = 0;
    if (cb == UINT32_MAX) {
        // BindTexture puts binding i's handle at 0x20 + 8i of the texture constant buffer.
        uint32_t i = (off - 0x20) / 8;
        if (off >= 0x20 && off % 8 == 0 && i < NVN_TEXTURES) *handle = (uint32_t)st->texture[nvn_stage][i], have = 1;
    } else if (cb == 1 || (cb >= 3 && cb < 3 + NVN_UNIFORMS)) {
        uint64_t avail, va = cb == 1 ? s->pool : st->uniform[nvn_stage][cb - 3].address;
        // The handle word is read on the CPU: a submitted WRITE_DATA or dispatch that
        // writes it must have landed first (within this buffer it still reads stale,
        // as before pipelining). The memo's validate passes wait=0: a stale read only
        // false-misses, and the build re-reads after waiting (the wait's linear scan
        // per texture per draw cost 200 ms/frame at high hit rates, g194).
        if (va && wait) wait_guest_write(va + off, 4);
        const uint8_t *p = va ? guest(va + off, 4, &avail) : NULL;
        if (p && avail >= 4) memcpy(handle, p, 4), have = 1;
    }
    uint32_t or = in->texture_or[k];
    if (have && or != UINT32_MAX) {
        // The sampler half of a bindless handle, from another word.
        uint32_t ocb = or >> 16, ooff = or & 0xffff, half = 0;
        uint64_t avail, va = ocb == 1 ? s->pool : ocb >= 3 && ocb < 3 + NVN_UNIFORMS ? st->uniform[nvn_stage][ocb - 3].address : 0;
        if (va && wait) wait_guest_write(va + ooff, 4);
        const uint8_t *p = va ? guest(va + ooff, 4, &avail) : NULL;
        if (p && avail >= 4) memcpy(&half, p, 4), *handle |= half;
        else have = 0, cb = ocb, off = ooff;
    }
    if (!have)
        ONCE(0xd00000000ull | (uint64_t)(cb & 0xff) << 16 | off, "texture handle at cbuf %d offset %#x unresolved, white\n",
             (int)cb, off);
    return have;
}

// The cbuf slots of a descriptor table (shared by table_for and the template memo's patch).
static void table_cbufs(const Stage *s, uint32_t nvn_stage, const NvnState *st, uint8_t *table) {
    const NvnShaderInfo *in = &s->info;
    for (uint32_t n = 0; n < NVN_UNIFORMS; n++) {
        if (!(in->cbufs >> n & 1)) continue;
        uint64_t avail = 0;
        const uint8_t *p = NULL;
        if (n == 0) {
            // The driver's constant buffer: the storage buffer descriptors the program's
            // global memory accesses are matched against, with guest addresses.
            uint64_t size = reach(s, 0, 0x10000);
            for (uint32_t j = 0; j < in->storage; j++)
                if (in->storage_offset[j] + 16 > size) size = in->storage_offset[j] + 16;
            size = (size + 15) & ~15ull;
            prof_c0 += size, prof_c0n++; // debug
            uint8_t *c0 = arena_alloc(size);
            memset(c0, 0, size);
            for (uint32_t j = 0; j < in->storage; j++) {
                uint32_t off = in->storage_offset[j];
                NvnRange r;
                if (!descriptor_range(s, off, nvn_stage, st, &r)) continue;
                uint32_t d[3] = {(uint32_t)r.address, (uint32_t)(r.address >> 32), (uint32_t)r.size};
                memcpy(c0 + off, d, 12);
            }
            p = c0, avail = size;
        } else if (n == 1) {
            p = guest(s->pool, reach(s, 1, 0x10000), &avail);
        } else if (n >= 3) {
            NvnRange r = st->uniform[nvn_stage][n - 3];
            p = guest(r.address, reach(s, n, r.size), &avail);
            if (p && shadow_on() && !guestwritten_overlap(r.address, avail)) {
                // UBO shadowing: snapshot into the arena (see update_uniforms). The
                // wait covers a dispatch write whose record was evicted from the
                // guest_writes ring (the overlap test above is the primary guard).
                wait_guest_write(r.address, avail);
                uint8_t *cpy = arena_alloc((avail + 15) & ~15ull);
                memcpy(cpy, p, avail);
                p = cpy;
            }
        }
        if (!p) p = g.zeros, avail = ZEROS_BYTES;
        if (white_now && nvn_stage == 1 && (n == 9 || n == 15)) { // debug: what the orb fragment program's buffers hold
            static int logged; // debug
            if (logged < 6) { // debug
                logged++; // debug
                NvnRange r = st->uniform[1][n - 3]; // debug
                const float *f = (const float *)p; // debug
                rt_log("theseus: switch1: GNM: orb fs SB%u at %#" PRIx64 " size %#" PRIx64 " reach %#" PRIx64 " avail %#" PRIx64 ": w378 %g w132-135 %g %g %g %g\n", n, r.address, r.size, reach(s, n, r.size), avail, avail > 378 * 4 ? f[378] : -1.0f, avail > 135 * 4 ? f[132] : -1.0f, avail > 135 * 4 ? f[133] : -1.0f, avail > 135 * 4 ? f[134] : -1.0f, avail > 135 * 4 ? f[135] : -1.0f); // debug
            } // debug
        } // debug
        if (white_now && nvn_stage == 1 && n == 9 && avail > 378 * 4 && getenv("THESEUS_NVN_GNM_ORBKILL")) { // debug: never discard
            uint8_t *c = arena_alloc((avail + 15) & ~15ull); // debug
            memcpy(c, p, avail); // debug
            ((float *)c)[378] = -1e30f; // debug
            p = c; // debug
        } // debug
        put_buffer(table, n, p, avail);
    }
}

// The storage slots of a descriptor table.
static void table_storage(const Stage *s, uint32_t nvn_stage, const NvnState *st, uint8_t *table) {
    const NvnShaderInfo *in = &s->info;
    for (uint32_t j = 0; j < in->storage; j++) {
        NvnRange r;
        uint64_t avail = 0;
        const uint8_t *p = NULL;
        if (descriptor_range(s, in->storage_offset[j], nvn_stage, st, &r)) p = guest(r.address, r.size, &avail);
        if (!p) p = g.zeros, avail = ZEROS_BYTES;
        put_buffer(table, STORAGE_BINDING + j, p, avail);
    }
}

// The stage's descriptor table: constant buffers, textures, storage buffers. 0 when a buffer
// it reads is unmapped.
static uint32_t table_for(const Stage *s, uint32_t nvn_stage, const NvnState *st) {
    const NvnShaderInfo *in = &s->info;
    uint32_t bindings = in->storage ? STORAGE_BINDING + in->storage : TEXTURE_BINDING + in->textures;
    uint64_t tf0 = PROF_T(); // debug
    uint8_t *table = arena_alloc((uint64_t)bindings * BINDING);
    memset(table, 0, (uint64_t)bindings * BINDING);
    prof_tf[0] += PROF_T() - tf0; // debug: alloc + memset
    { uint64_t tf1 = PROF_T(); table_cbufs(s, nvn_stage, st, table); prof_tf[1] += PROF_T() - tf1; } // debug: cbuf loop
    tf0 = PROF_T(); // debug: texture loop
    for (uint32_t k = 0; k < in->textures; k++) {
        uint64_t td0 = PROF_T(); // debug: handle resolve
        uint8_t *d = table + (TEXTURE_BINDING + k) * BINDING;
        uint32_t handle = 0;
        int have = texture_handle(s, nvn_stage, st, k, &handle, 1);
        if (!have) {
            memcpy(d, g.dummy_texture, 48);
            continue;
        }
        if (g.trace_draw)
            rt_log("theseus: switch1: GNM:   texture %u: stage %u cbuf %d offset %#x handle %#x\n", k, nvn_stage, (int)in->texture_cbuf[k],
                   in->texture_offset[k], handle);
        if (white_now) { // debug
            static uint32_t logged; // debug
            if (!(logged >> (k + 8 * nvn_stage) & 1)) logged |= 1u << (k + 8 * nvn_stage), rt_log("theseus: switch1: GNM: white-test stage %u texture %u handle %#x%s\n", nvn_stage, k, handle, nvn_stage == 1 && white_k >> k & 1 ? " (white)" : ""); // debug
            if (white_k != ~0u && !(nvn_stage == 1 && white_k >> k & 1)) { // debug: only the masked fragment textures white
                int keep = white_now; // debug
                white_now = 0; // debug
                texture_descriptor(d, handle, st); // debug
                if (nvn_stage == 1 && getenv("THESEUS_NVN_GNM_PATTERN_K") && strtoul(getenv("THESEUS_NVN_GNM_PATTERN_K"), NULL, 16) >> k & 1) { unsigned v = (unsigned)(g.frame / 150 % 6); if (v < 5) memcpy(d, pattern_textures[v], 48); } // debug
                if (nvn_stage == 1 && getenv("THESEUS_NVN_GNM_WRAP_K") && strtoul(getenv("THESEUS_NVN_GNM_WRAP_K"), NULL, 16) >> k & 1) { // debug: repeat addressing
                    uint32_t w0; // debug
                    memcpy(&w0, d + 32, 4), w0 &= ~0x1ffu, memcpy(d + 32, &w0, 4); // debug
                } // debug
                white_now = keep; // debug
                continue; // debug
            } // debug
        } // debug
        prof_td[0] += PROF_T() - td0; // debug: handle resolve
        texture_descriptor(d, handle, st);
    }
    prof_tf[2] += PROF_T() - tf0; // debug: texture loop
    { uint64_t tf1 = PROF_T(); table_storage(s, nvn_stage, st, table); prof_tf[3] += PROF_T() - tf1; } // debug: storage loop
    return (uint32_t)(uintptr_t)table;
}

// ---- Draws ----------------------------------------------------------------------------------

static int user_data(const Stage *s, uint32_t base_reg, uint32_t set, uint32_t table, const Fetch *f,
                     void *vertex_table, uint32_t base_vertex, uint32_t start_instance) {
    GnmShaderStage stage = s->kind == 1 ? GNM_STAGE_VS : s->kind == KIND_COMPUTE ? GNM_STAGE_CS : GNM_STAGE_PS;
    for (uint32_t i = 0; i < s->nslots; i++) {
        const GnmInputUsageSlot *u = &s->slots[i];
        switch (u->usagetype) {
        case GNM_SHINPUTUSAGE_PTR_INDIRECTRESOURCETABLE:
            if (u->apislot != set) goto bad;
            sh_reg(base_reg + 4u * u->startregister, table);
            break;
        case GNM_SHINPUTUSAGE_SUBPTR_FETCHSHADER:
            if (!f) goto bad;
            sceGnmDrawCmdSetPointerUserData(&g.cmd, stage, u->startregister, f->fetch);
            break;
        case GNM_SHINPUTUSAGE_PTR_VERTEXBUFFERTABLE:
            if (!vertex_table) goto bad;
            sceGnmDrawCmdSetPointerUserData(&g.cmd, stage, u->startregister, vertex_table);
            break;
        case GNM_SHINPUTUSAGE_IMM_ALUFLOATCONST:
            if (u->apislot == APISLOT_BASE_VERTEX) sh_reg(base_reg + 4u * u->startregister, base_vertex);
            else if (u->apislot == APISLOT_START_INSTANCE) sh_reg(base_reg + 4u * u->startregister, start_instance);
            else goto bad;
            break;
        default:
        bad:
            ONCE(0x600000000ull | (uint64_t)u->usagetype << 8 | u->apislot,
                 "program %016" PRIx64 ": usage slot type %#x API slot %#x unhandled, its draws skipped\n",
                 s->info.hash, u->usagetype, u->apislot);
            return 0;
        }
    }
    return 1;
}

static uint32_t primitive(uint32_t mode) {
    static const uint8_t map[] = {1, 2, 0x12, 3, 4, 6, 5, 0x13, 0x14, 0x15};
    return mode < sizeof map ? map[mode] : 0;
}

// flip 1 mirrors the viewport and scissor within the target (a lower-left origin); flip 2 only
// negates the Y scale (an upper-left origin: NDC +1 at the viewport's top).
static void viewport_scissor(const NvnState *st, uint32_t w, uint32_t h, int flip) {
    float vx = st->viewport[0][0], vy = st->viewport[0][1], vw = st->viewport[0][2], vh = st->viewport[0][3];
    if (vw <= 0 || vh <= 0) vx = 0, vy = 0, vw = (float)w, vh = (float)h;
    float n = st->depth_range[0][0], f = st->depth_range[0][1];
    GnmSetViewportInfo vp = {
        .dmin = n < f ? n : f,
        .dmax = n < f ? f : n,
        .scale = {vw / 2, flip ? -vh / 2 : vh / 2, f - n},
        .offset = {vx + vw / 2, flip == 1 ? (float)h - (vy + vh / 2) : vy + vh / 2, n},
    };
    int32_t sx = st->scissor[0][0], sy = st->scissor[0][1], sw = st->scissor[0][2], sh = st->scissor[0][3];
    if (sw <= 0 || sh <= 0) sx = 0, sy = 0, sw = (int32_t)w, sh = (int32_t)h;
    int32_t l = sx, t = flip == 1 ? (int32_t)h - (sy + sh) : sy, r = sx + sw, b = t + sh;
    if (l < 0) l = 0;
    if (t < 0) t = 0;
    if (r > (int32_t)w) r = (int32_t)w;
    if (b > (int32_t)h) b = (int32_t)h;
    if (r <= l || b <= t) l = t = r = b = 0;
    // The window, generic and viewport scissors otherwise keep whatever bounds were last
    // set (the display composite was cut to 1280x720 by them).
    uint32_t br = (w > 16384 ? 16384 : w) | (h > 16384 ? 16384 : h) << 16;
    if ((g.bst.filled & 32) && !memcmp(&g.bst.vp, &vp, sizeof vp) && g.bst.scissor[0] == l && g.bst.scissor[1] == t &&
        g.bst.scissor[2] == r && g.bst.scissor[3] == b && g.bst.scissor_br == br)
        return;
    sceGnmDrawCmdSetViewport(&g.cmd, 0, &vp);
    sceGnmDrawCmdSetScreenScissor(&g.cmd, l, t, r, b);
    ctx_reg(REG_PA_SC_WINDOW_OFFSET, 0);
    ctx_reg(REG_PA_SC_WINDOW_SCISSOR_TL, 1u << 31);
    ctx_reg(REG_PA_SC_WINDOW_SCISSOR_BR, br);
    ctx_reg(REG_PA_SC_GENERIC_SCISSOR_TL, 1u << 31);
    ctx_reg(REG_PA_SC_GENERIC_SCISSOR_BR, br);
    ctx_reg(REG_PA_SC_VPORT_SCISSOR_0_TL, 1u << 31);
    ctx_reg(REG_PA_SC_VPORT_SCISSOR_0_BR, br);
    g.bst.vp = vp, g.bst.scissor[0] = l, g.bst.scissor[1] = t, g.bst.scissor[2] = r, g.bst.scissor[3] = b;
    g.bst.scissor_br = br, g.bst.filled |= 32;
}

static void bind_targets(Target *const color[NVN_TARGETS], Target *depth) {
    int same = g.bound_valid && g.bound_depth == depth;
    for (int i = 0; i < NVN_TARGETS && same; i++) same = g.bound[i] == color[i];
    if (same) return;
    for (uint32_t i = 0; i < NVN_TARGETS; i++) {
        if (color[i]) wait_display(color[i]);
        sceGnmDrawCmdSetRenderTarget(&g.cmd, i, color[i] ? &color[i]->rt : NULL);
        g.bound[i] = color[i];
    }
    sceGnmDrawCmdSetDepthRenderTarget(&g.cmd, depth ? &depth->drt : NULL);
    if (depth)
        ctx_reg(REG_POLY_OFFSET_DB_FMT_CNTL,
                depth->zbits == 32 ? ((uint32_t)-23 & 0xff) | 1u << 8 : (uint32_t)-(int32_t)depth->zbits & 0xff);
    g.bound_depth = depth;
    g.bound_valid = 1;
}

static void dump_target(const Target *t, uint32_t index);

static uint64_t prof_sub[4]; // debug
static uint64_t prof_seg[8], prof_ndraw, prof_nother; // debug: rdtsc ticks
// debug: table-memo counters [vs hit, ps hit, vs miss, ps miss] and the GPU-write
// generation (bumped by uniform updates, dispatches and clears in other()).
static uint64_t prof_tgen;
static uint64_t prof_tab[4];
// debug: table_cached breakdown (rdtsc ticks) and hit-failure reasons (header, key,
// stamp, alias)
static uint64_t prof_tabtime[4], prof_tabfail[4];
static uint64_t prof_uu[2]; // debug: uniform pre-drains skipped, deferred invalidates emitted
static uint64_t shadow_version; // UBO shadowing: bumped by every CPU-applied uniform update
static uint64_t prof_pm[2]; // debug: program-parse memo hits, attrib-decode memo hits
static uint64_t prof_ud[2]; // debug: user-data emissions skipped, emitted
static uint64_t prof_verts; // debug: vertices launched (count x instances)
static uint64_t prof_st[5]; // debug: state segment split (indices, shaders+userdata, fixed state, draw calls, -)
// Per-stage memo of the last descriptor table built in draw(): consecutive draws in one
// command buffer usually re-bind identical tables (same program pair, same ranges and
// handles), and table_for re-derives them from scratch (~20 ms/frame). table_for's
// output bytes are a pure function of the stage, the st fields it actually consults
// (uniform/storage ranges, texture handle sources), the pools and the mappings; uniform
// *contents* matter only through bindless handle words read from guest memory, which
// only a GPU-writing command between draws can change (prof_tgen, strict hits only).
// Sampled render targets need more: texture_for re-resolves a header when an aliased
// sibling drawn later fits better, so a hit also requires the target epoch unchanged
// and every sampled target's (and its aliases') stamps unchanged since the build; the
// barrier/sampled-stamp side effects of texture_descriptor are replayed on a hit.
// Volatile memos (a sampled target whose alias list is stale) never hit.
// The consulted-subset key: uniform/storage ranges and texture handle SOURCES (not
// values). Per-object UBO addresses churn, so VS hits only ~20%; the template-memo
// alternative (g194-g198: validate handles + patch cbufs per hit, WC snapshot reads on
// miss) measured a wash at best, so the whole-table memo stands.
// Sampled render targets need more: texture_for re-resolves a header when an aliased
// sibling drawn later fits better, so a hit also requires the target epoch unchanged
// and every sampled target's (and its aliases') stamps unchanged since the build; the
// barrier/sampled-stamp side effects of texture_descriptor are replayed on a hit.
// Volatile memos (a sampled target whose alias list is stale) never hit.
#define TABKEY_MAX 192
struct TabMemo {
    const Stage *s;
    uint32_t table;
    uint64_t texpool, sampool, resgen, mapsgen, serial, genw, epoch, shadowv;
    uint32_t nkey, nsamp;
    int valid, volatile_;
    uint64_t key[TABKEY_MAX];
    struct {
        Target *t;
        uint64_t stamp, aliasmax;
    } samp[32];
};
static struct TabMemo tab_memo[2];
static uint32_t tab_key(const Stage *s, uint32_t nvn_stage, const NvnState *st, uint64_t *key) {
    const NvnShaderInfo *in = &s->info;
    uint32_t n = 0;
    for (uint32_t u = 0; u < NVN_UNIFORMS; u++) {
        if (!(in->cbufs >> u & 1) || u < 3) continue;
        NvnRange r = st->uniform[nvn_stage][u - 3];
        key[n++] = r.address, key[n++] = r.size;
    }
    for (uint32_t j = 0; j < in->storage; j++) {
        NvnRange r = {0, 0};
        descriptor_range(s, in->storage_offset[j], nvn_stage, st, &r);
        key[n++] = r.address, key[n++] = r.size;
    }
    for (uint32_t k = 0; k < in->textures; k++) {
        uint32_t cb = in->texture_cbuf[k], off = in->texture_offset[k];
        if (cb == UINT32_MAX) {
            uint32_t i = (off - 0x20) / 8;
            key[n++] = off >= 0x20 && off % 8 == 0 && i < NVN_TEXTURES ? st->texture[nvn_stage][i] : UINT64_MAX;
        } else {
            key[n++] = cb == 1 ? s->pool
                     : cb >= 3 && cb < 3 + NVN_UNIFORMS ? st->uniform[nvn_stage][cb - 3].address : 0;
            key[n++] = off;
        }
        uint32_t or = in->texture_or[k];
        if (or != UINT32_MAX) {
            uint32_t ocb = or >> 16, ooff = or & 0xffff;
            key[n++] = ocb == 1 ? s->pool
                     : ocb >= 3 && ocb < 3 + NVN_UNIFORMS ? st->uniform[nvn_stage][ocb - 3].address : 0;
            key[n++] = ooff;
        }
    }
    return n;
}
// draw()'s table_for, memoized per stage (nvn_stage == the draw stage index).
static uint32_t table_cached(int idx, const Stage *s, const NvnState *st) {
    static int enabled = -1; // debug: THESEUS_NVN_GNM_TABMEMO=0 disables
    if (enabled < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_TABMEMO");
        enabled = !(e && *e == '0');
    }
    struct TabMemo *m = &tab_memo[idx];
    if (!enabled || g.tracing || g.white_textures) {
        prof_tab[2 + idx]++;
        return table_for(s, idx, st);
    }
    uint64_t pt0 = PROF_T(), pt1; // debug
    uint64_t key[TABKEY_MAX];
    uint32_t nkey = tab_key(s, idx, st, key);
    pt1 = PROF_T(), prof_tabtime[0] += pt1 - pt0, pt0 = pt1; // debug: key build
    int hit = m->valid && m->s == s && m->nkey == nkey && m->texpool == st->texture_pool &&
              m->sampool == st->sampler_pool && m->resgen == nvn_resources_generation() &&
              m->mapsgen == maps_generation() && m->serial == g.serial &&
              m->epoch == g.target_epoch && m->shadowv == shadow_version && !m->volatile_; // genw dropped: within one serial the handle words a build read cannot change (open-buffer GPU writes are not CPU-visible, earlier serials were waited for at build); shadowv because CPU-applied updates change snapshot contents within a serial
    if (hit && memcmp(m->key, key, nkey * sizeof *key)) hit = 0, prof_tabfail[1]++; // debug
    else if (!hit) prof_tabfail[0]++; // debug
    pt1 = PROF_T(), prof_tabtime[1] += pt1 - pt0, pt0 = pt1; // debug: header + key compare
    for (uint32_t i = 0; hit && i < m->nsamp; i++) {
        const Target *t = m->samp[i].t;
        if (t->stamp != m->samp[i].stamp || t->aliases_epoch != g.target_epoch) hit = 0, prof_tabfail[2]++; // debug
        else {
            uint64_t mx = 0;
            for (uint32_t a = 0; a < t->naliases; a++)
                if (g.targets[t->aliases[a]].stamp > mx) mx = g.targets[t->aliases[a]].stamp;
            if (mx != m->samp[i].aliasmax) hit = 0, prof_tabfail[3]++; // debug
        }
    }
    pt1 = PROF_T(), prof_tabtime[1] += pt1 - pt0, pt0 = pt1; // debug: + signature check
    if (hit) {
        prof_tab[idx]++;
        // Replay texture_descriptor's barrier check and sampled stamps, in texture order.
        for (uint32_t i = 0; i < m->nsamp; i++) {
            Target *t = m->samp[i].t;
            if (t->written > g.flushed || (t->chain && t->chain->written > g.flushed)) {
                tsd_stamp('E', 3, 0); // debug: TSDRAW
                flush_barrier();
                tsd_stamp('E', 11, 0); // debug
            }
            t->sampled = g.drain + 1;
            if (t->chain) t->chain->sampled = g.drain + 1;
        }
        prof_tabtime[3] += PROF_T() - pt0; // debug: sampled-target replay
        return m->table;
    }
    prof_tab[2 + idx]++;
    samp_capn = 0;
    uint32_t table = table_for(s, idx, st);
    prof_tabtime[2] += PROF_T() - pt0; // debug: table_for build on miss
    uint32_t captured = samp_capn;
    samp_capn = -1;
    *m = (struct TabMemo){0};
    m->s = s, m->table = table, m->valid = 1;
    m->texpool = st->texture_pool, m->sampool = st->sampler_pool;
    m->resgen = nvn_resources_generation(), m->mapsgen = maps_generation();
    m->serial = g.serial, m->genw = prof_tgen, m->epoch = g.target_epoch, m->shadowv = shadow_version;
    m->nkey = nkey;
    memcpy(m->key, key, nkey * sizeof *key);
    if (captured > 32) m->volatile_ = 1;
    m->nsamp = captured < 32 ? captured : 32;
    for (uint32_t i = 0; i < m->nsamp; i++) {
        Target *t = samp_cap[i];
        m->samp[i].t = t, m->samp[i].stamp = t->stamp;
        if (t->aliases_epoch != g.target_epoch)
            m->volatile_ = 1;
        else
            for (uint32_t a = 0; a < t->naliases; a++)
                if (g.targets[t->aliases[a]].stamp > m->samp[i].aliasmax)
                    m->samp[i].aliasmax = g.targets[t->aliases[a]].stamp;
    }
    return table;
}
// Vertex-table memo: consecutive draws with the same vertex stage and the same
// attribute/stream bindings rebuild identical GnmBuffer descriptors (and re-ask
// fetch_for) per draw. Keyed on everything the vtable loop reads: the stage, each
// input's decoded attrib (format/offset/stream), the bound stream's vertex range and
// stride/divisor, base_instance, and the maps generation + serial (the vtable lives
// in the arena, so a hit may not cross a submit or a remap).
#define VTKEY_MAX 264
static uint64_t prof_vtab[2]; // debug: vtable memo hit, miss
struct VtMemo {
    const Stage *s;
    GnmBuffer *vtable;
    const Fetch *fetch;
    uint64_t mapsgen, serial;
    uint32_t nkey, rates, rate[2];
    uint8_t modes[MAX_SEMANTICS];
    uint64_t key[VTKEY_MAX];
    int valid;
};
static struct VtMemo vt_memo;
static int vt_memo_on(void) { // debug: THESEUS_NVN_GNM_VTABMEMO=0 disables
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_VTABMEMO");
        on = !(e && *e == '0');
    }
    return on;
}
static uint32_t vt_key(const Stage *vs, const NvnAttrib *attrib, const NvnState *st, const NvnDraw *d,
                       uint64_t *key) {
    uint32_t n = 0;
    key[n++] = vs->ninputs, key[n++] = d->base_instance, key[n++] = st->streams;
    for (uint32_t k = 0; k < vs->ninputs; k++) {
        uint32_t loc = vs->inputs[k].semantic;
        const NvnAttrib *a = loc < NVN_ATTRIBS ? &attrib[loc] : NULL;
        key[n++] = loc;
        if (a && a->valid) {
            key[n++] = a->format, key[n++] = a->offset, key[n++] = a->stream;
            if (a->stream < st->streams) {
                key[n++] = st->vertex[a->stream].address, key[n++] = st->vertex[a->stream].size;
                key[n++] = st->stream[a->stream][0], key[n++] = st->stream[a->stream][1];
            } else
                key[n++] = key[n++] = key[n++] = key[n++] = 0;
        } else
            key[n++] = key[n++] = key[n++] = key[n++] = key[n++] = key[n++] = key[n++] = 0;
    }
    return n;
}
static void draw(void *user, const NvnState *st, const NvnDraw *d) {
    (void)user;
    uint64_t pt0 = PROF_T(), pt1; // debug
    prof_ndraw++; // debug
    // The program's stages. Consecutive draws usually share one program binding, and
    // nvn_program_stage walks the guest program header per stage per draw; memoize
    // the last parse against the program snapshot and the maps/resources generations
    // (the in-place header rewrite risk is the same accepted class as pool words).
    static struct {
        NvnProgram prog;
        uint64_t maps, res, vcode, fcode;
        int valid;
    } pmemo;
    static int progmemo_on = -1; // debug: THESEUS_NVN_GNM_PROGMEMO=0 disables
    if (progmemo_on < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_PROGMEMO");
        progmemo_on = !(e && *e == '0');
    }
    uint64_t vcode = 0, fcode = 0;
    uint64_t pmaps = maps_generation(), pres = nvn_resources_generation();
    if (progmemo_on && pmemo.valid && pmemo.maps == pmaps && pmemo.res == pres &&
        !memcmp(&pmemo.prog, &st->program, sizeof(NvnProgram))) {
        vcode = pmemo.vcode, fcode = pmemo.fcode;
        prof_pm[0]++; // debug
    } else {
        for (uint32_t i = 0; i < st->program.count; i++) {
            uint64_t code;
            uint32_t type = nvn_program_stage(&st->program, i, &code, d->pc);
            if (type == 1) vcode = code;
            else if (type == 5) fcode = code;
            else {
                ONCE(0x700000000ull | type, "program stage type %u at %#" PRIx64 ", its draws skipped\n", type, d->pc);
                g.skipped_other++;
                return;
            }
        }
        if (!vcode || !fcode) {
            ONCE(0x700000010ull, "a program without vertex or fragment stage at %#" PRIx64 ", its draws skipped\n", d->pc);
            g.skipped_other++;
            return;
        }
        if (progmemo_on) pmemo = (typeof(pmemo)){st->program, pmaps, pres, vcode, fcode, 1};
    }
    prof_sub[0] += PROF_T() - pt0; // debug: program stages
    uint32_t prim = primitive(d->mode);
    if (!prim) {
        ONCE(0x700000100ull | d->mode, "primitive mode %u at %#" PRIx64 ", its draws skipped\n", d->mode, d->pc);
        g.skipped_other++;
        return;
    }
    // Targets, whose formats name the fragment program's output types.
    Target *color[NVN_TARGETS] = {0}, *depth = NULL;
    uint8_t outputs[8] = {0};
    int display_flip = 0;
    uint32_t w = 0, h = 0;
    for (uint32_t i = 0; i < st->targets; i++) {
        if (!st->target[i]) continue;
        color[i] = target_for(&st->target_image[i], 0, d->pc);
        if (!color[i]) {
            g.skipped_target++;
            return;
        }
        Fmt f;
        nvn_format(color[i]->format, &f);
        uint32_t fmt = color[i]->format;
        outputs[i] = (fmt == 0x06 || fmt == 0x12 || fmt == 0x2a) ? 1 : f.kind == K_SINT ? 2 : f.kind == K_UINT ? 3 : 0;
        if (color[i]->display >= 0 && !g.upper_left) display_flip = 1;
        if (!w) w = color[i]->width, h = color[i]->height;
    }
    if (st->depth) {
        depth = target_for(&st->depth_image, 1, d->pc);
        if (!depth) {
            g.skipped_target++;
            return;
        }
        if (!w) w = depth->width, h = depth->height;
    }
    for (uint32_t i = 0; i < st->targets; i++) // debug: who fills the FP16 copy source? (before the binary check)
        if (color[i] && color[i]->format == 0x29)
            ONCE(0x290000000ull ^ d->pc, "draw to FP16 target %#" PRIx64 " at pc %#" PRIx64 " frag %016" PRIx64 "\n",
                 color[i]->texture, d->pc, fcode);
    if (!w) {
        ONCE(0x700000200ull, "a draw with no render target at %#" PRIx64 ", skipped\n", d->pc);
        g.skipped_other++;
        return;
    }
    uint64_t pts = PROF_T(); // debug
    prof_sub[1] += pts - pt0; // debug: through targets
    uint8_t attribs[32] = {0};
    NvnAttrib attrib[NVN_ATTRIBS];
    // The raw attrib words repeat across consecutive draws as often as the program
    // does; memoize their decode against the words themselves (and the count).
    static struct {
        uint32_t raw[NVN_ATTRIBS], count;
        NvnAttrib attrib[NVN_ATTRIBS];
        uint8_t attribs[32];
        int valid;
    } amemo;
    static int attribmemo_on = -1; // debug: THESEUS_NVN_GNM_ATTRIBMEMO=0 disables
    if (attribmemo_on < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_ATTRIBMEMO");
        attribmemo_on = !(e && *e == '0');
    }
    if (attribmemo_on && amemo.valid && amemo.count == st->attribs &&
        !memcmp(amemo.raw, st->attrib, sizeof amemo.raw)) {
        memcpy(attrib, amemo.attrib, sizeof attrib);
        memcpy(attribs, amemo.attribs, sizeof attribs);
        prof_pm[1]++; // debug
    } else {
        for (uint32_t k = 0; k < NVN_ATTRIBS; k++) {
            if (k < st->attribs) nvn_decode_attrib(st->attrib[k], &attrib[k]);
            else memset(&attrib[k], 0, sizeof attrib[k]);
            if (attrib[k].valid) attribs[k] = nvn_attrib_type(attrib[k].format);
        }
        if (attribmemo_on) {
            memcpy(amemo.raw, st->attrib, sizeof amemo.raw);
            amemo.count = st->attribs;
            memcpy(amemo.attrib, attrib, sizeof attrib);
            memcpy(amemo.attribs, attribs, sizeof attribs);
            amemo.valid = 1;
        }
    }
    prof_sub[2] += PROF_T() - pts, pts = PROF_T(); // debug: attribs
    // Consecutive draws usually repeat the same program pair (per-object bursts):
    // stage_for hashes the type arrays and probes a cold cache line of the stage
    // table each time. Memoize the last pair (draw() runs under the consume lock,
    // and Stage entries outlive the process).
    static Stage *memo_vs, *memo_ps;
    static uint64_t memo_vcode, memo_fcode;
    static uint8_t memo_attribs[32], memo_outputs[8];
    static int memo_z2o = -1;
    Stage *vs, *ps;
    if (memo_vs && vcode == memo_vcode && !memcmp(attribs, memo_attribs, sizeof attribs) &&
        (!g.zero_to_one) == memo_z2o)
        vs = memo_vs;
    else {
        vs = stage_for(1, vcode, attribs, !g.zero_to_one);
        memo_vs = vs, memo_vcode = vcode, memo_z2o = !g.zero_to_one;
        memcpy(memo_attribs, attribs, sizeof attribs);
    }
    if (memo_ps && fcode == memo_fcode && !memcmp(outputs, memo_outputs, sizeof outputs))
        ps = memo_ps;
    else {
        ps = stage_for(5, fcode, outputs, 0);
        memo_ps = ps, memo_fcode = fcode;
        memcpy(memo_outputs, outputs, sizeof outputs);
    }
    prof_sub[3] += PROF_T() - pts; // debug: stage_for
    if (!vs->ok || !ps->ok) {
        g.skipped_miss++;
        return;
    }
    // Debug: THESEUS_NVN_GNM_SKIP=<hash>[,<hash>...] skips draws with those vertex or fragment programs.
    {
        static uint64_t skip[16];
        static int nskip = -1;
        if (nskip < 0) {
            nskip = 0;
            const char *e = getenv("THESEUS_NVN_GNM_SKIP");
            while (e && *e && nskip < 16) {
                char *end;
                skip[nskip++] = strtoull(e, &end, 16);
                e = *end == ',' ? end + 1 : "";
            }
        }
        for (int i = 0; i < nskip; i++)
            if (skip[i] == vs->info.hash || skip[i] == ps->info.hash) {
                g.skipped_other++;
                return;
            }
    }
    pt1 = PROF_T(), prof_seg[0] += pt1 - pt0, pt0 = pt1; // debug: programs, targets, stages
    // Index data.
    uint64_t index_bytes = d->kind == DRAW_ELEMENTS ? (uint64_t)d->count << (d->index_type == 2 ? 2 : 1) : 0;
    reserve(DCB_DRAW_RESERVE, 2ull * (STORAGE_BINDING + NVN_STORAGE) * BINDING + 2 * 0x10000 + 16 * MAX_SEMANTICS +
                                  index_bytes + 0x4000);
    gpu_maps_read(1);
    // Vertex fetch: one buffer descriptor per program input, at its attribute's stream.
    uint8_t modes[MAX_SEMANTICS] = {0};
    uint32_t rate[2] = {1, 1}, rates = 0;
    GnmBuffer *vtable = NULL;
    const Fetch *fetch = NULL;
    uint64_t vkey[VTKEY_MAX];
    uint32_t nvkey = 0;
    uint64_t vmaps = maps_generation();
    int vtenabled = vt_memo_on() && vs->ninputs;
    struct VtMemo *vm = &vt_memo;
    int vhit = 0;
    if (vtenabled) {
        nvkey = vt_key(vs, attrib, st, d, vkey);
        vhit = vm->valid && vm->s == vs && vm->nkey == nvkey && vm->mapsgen == vmaps &&
               vm->serial == g.serial && !memcmp(vm->key, vkey, nvkey * sizeof *vkey);
    }
    if (vhit) {
        prof_vtab[0]++;
        vtable = vm->vtable, fetch = vm->fetch;
        memcpy(modes, vm->modes, sizeof modes);
        rate[0] = vm->rate[0], rate[1] = vm->rate[1], rates = vm->rates;
    } else {
    prof_vtab[1]++;
    vtable = vs->ninputs ? arena_alloc(16ull * vs->ninputs) : NULL;
    for (uint32_t k = 0; k < vs->ninputs; k++) {
        uint32_t loc = vs->inputs[k].semantic;
        const NvnAttrib *a = loc < NVN_ATTRIBS ? &attrib[loc] : NULL;
        Fmt f;
        const uint8_t *p = NULL;
        uint64_t avail = 0;
        uint32_t stride = 0, divisor = 0;
        if (a && a->valid && nvn_format(a->format, &f) && a->stream < st->streams) {
            NvnRange vb = st->vertex[a->stream];
            stride = st->stream[a->stream][0];
            divisor = st->stream[a->stream][1];
            uint64_t skip = a->offset + (divisor ? (uint64_t)(d->base_instance / divisor) * stride : 0);
            if (vb.address && vb.size > skip) p = guest(vb.address + skip, vb.size - skip, &avail);
        } else if (a && a->valid) {
            ONCE(0x800000000ull | a->format, "vertex format %#x (stream %u of %u) unsupported, read as zero\n",
                 a->format, a->stream, st->streams);
        }
        if (!p) {
            nvn_format(0x2e, &f); // RGBA32F zeros
            p = g.zeros, avail = 16, stride = 0, divisor = 0;
        }
        { // debug: THESEUS_NVN_GNM_ZEROVB=1 points every vertex buffer at the zeros page
            // (SYNC diagnostic: how much GPU time is vertex fetch + the rasterization it feeds)
            static int zerovb = -1;
            if (zerovb < 0) {
                const char *e = getenv("THESEUS_NVN_GNM_ZEROVB");
                zerovb = e && *e && *e != '0';
            }
            if (zerovb) p = g.zeros, avail = 16;
        }
        uint32_t records = stride ? (avail >= f.bytes ? (uint32_t)((avail - f.bytes) / stride + 1) : 0) : f.bytes;
        GnmBuffer b;
        memset(&b, 0, sizeof b);
        uint64_t addr = (uint64_t)(uintptr_t)p;
        b.baseaddress = (uint32_t)addr;
        b.baseaddresshi = (uint32_t)(addr >> 32) & 0xfff;
        b.stride = stride;
        b.numrecords = records;
        GnmDataFormat df = gnm_format(&f, 0);
        b.dstselx = df.chanx, b.dstsely = df.chany, b.dstselz = df.chanz, b.dstselw = df.chanw;
        b.numformat = (GnmBufNumFormat)df.chantype;
        b.dataformat = (GnmBufferFormat)df.surfacefmt;
        sceGnmBufSetMemoryType(&b, GNM_MEMORY_READONLY, false, false);
        vtable[k] = b;
        if (!divisor) modes[k] = GNM_FETCH_MODE_VERTEXINDEX;
        else if (divisor == 1) modes[k] = GNM_FETCH_MODE_INSTANCEID;
        else {
            uint32_t r = 0;
            while (r < rates && rate[r] != divisor) r++;
            if (r == rates) {
                if (rates == 2) rt_fatal("switch1: GNM: a draw at %#" PRIx64 " with three instance divisors", d->pc);
                rate[rates++] = divisor;
            }
            modes[k] = r ? GNM_FETCH_MODE_INSTANCEID_OVERSTEPRATE1 : GNM_FETCH_MODE_INSTANCEID_OVERSTEPRATE0;
        }
    }
    if (vs->ninputs) {
        fetch = fetch_for(vs, modes, rate);
        if (vtenabled && vtable) {
            vm->s = vs, vm->vtable = vtable, vm->fetch = fetch;
            vm->mapsgen = vmaps, vm->serial = g.serial, vm->nkey = nvkey;
            memcpy(vm->key, vkey, nvkey * sizeof *vkey);
            memcpy(vm->modes, modes, sizeof modes);
            vm->rate[0] = rate[0], vm->rate[1] = rate[1], vm->rates = rates, vm->valid = 1;
        }
    }
    } // vtable memo miss
    pt1 = PROF_T(), prof_seg[1] += pt1 - pt0, pt0 = pt1; // debug: vertex fetch
    { // debug
        static uint64_t fr, n[2], inst[2], mx[2]; // debug
        if (fr != g.frame) { // debug
            // Accumulate over 500 presented frames before logging: resetting on every
            // g.frame change slices the particle series across present counts from
            // several queues and undercounts draws (the "1 draw" artifact).
            if (g.frame >= fr + 500) { // debug
                if (n[0] + n[1]) rt_log("theseus: switch1: GNM: particles frames %" PRIu64 "-%" PRIu64 ": dust %" PRIu64 " draws %" PRIu64 " inst (max %" PRIu64 "), orbs %" PRIu64 " draws %" PRIu64 " inst (max %" PRIu64 ")\n", fr, g.frame, n[0], inst[0], mx[0], n[1], inst[1], mx[1]); // debug
                fr = g.frame, n[0] = n[1] = inst[0] = inst[1] = mx[0] = mx[1] = 0; // debug
            } // debug
        } // debug
        int w = vs->info.hash == 0x0ea3c16b10530d65ull ? 0 : vs->info.hash == 0xa18f129e87f79449ull ? 1 : -1; // debug
        if (w >= 0) { n[w]++, inst[w] += d->instances; if (d->instances > mx[w]) mx[w] = d->instances; } // debug
        static int dumped; // debug
        if (w == 1 && d->instances >= 100 && g.frame % 200 == 0 && dumped < 3) { // debug
            dumped++; // debug
            flush(); // debug: the queued uniform updates before this draw have landed
            { // debug
                uint64_t avail = 0; // debug
                const float *c = (const float *)guest(st->uniform[0][7].address, 64, &avail); // debug
                const GnmBuffer *b1 = &vtable[1]; // debug
                const float *v1 = (const float *)(uintptr_t)((uint64_t)b1->baseaddress | (uint64_t)b1->baseaddresshi << 32); // debug
                rt_log("theseus: switch1: GNM: orbdump %d after flush: clock %g, spawn first %g last %g\n", dumped, c ? c[8] : -1.0f, v1[3], v1[(d->instances - 1) * b1->stride / 4 + 3]); // debug
            } // debug
            for (uint32_t k = 0; k < vs->ninputs; k++) { // debug
                const GnmBuffer *b = &vtable[k]; // debug
                const float *v = (const float *)(uintptr_t)((uint64_t)b->baseaddress | (uint64_t)b->baseaddresshi << 32); // debug
                for (uint32_t i = 0; i < 4 && i < b->numrecords; i++) // debug
                    rt_log("theseus: switch1: GNM: orbdump %d frame %" PRIu64 " inst %u/%u loc %u: %g %g %g %g\n", dumped, g.frame, i, d->instances, vs->inputs[k].semantic, v[i * b->stride / 4], v[i * b->stride / 4 + 1], v[i * b->stride / 4 + 2], v[i * b->stride / 4 + 3]); // debug
            } // debug
            static const uint32_t slots[] = {1, 8, 9, 10, 12}; // debug
            for (uint32_t j = 0; j < 5; j++) { // debug
                uint64_t avail = 0, addr = slots[j] == 1 ? vs->pool : st->uniform[0][slots[j] - 3].address; // debug
                uint64_t size = slots[j] == 1 ? 0x100 : st->uniform[0][slots[j] - 3].size; // debug
                if (size > 0x800) size = 0x800; // debug
                const uint32_t *u = (const uint32_t *)guest(addr, size, &avail); // debug
                for (uint32_t i = 0; u && i + 8 <= avail / 4; i += 8) // debug
                    rt_log("theseus: switch1: GNM: orbdump %d SB%u[%u]: %08x %08x %08x %08x %08x %08x %08x %08x\n", dumped, slots[j], i, u[i], u[i + 1], u[i + 2], u[i + 3], u[i + 4], u[i + 5], u[i + 6], u[i + 7]); // debug
            } // debug
        } // debug
    } // debug
    if (d->instances > 1 && first_time(0xf10000000000ull ^ vs->info.hash)) { // debug
        rt_log("theseus: switch1: GNM: instanced draw vs %016" PRIx64 " count %u instances %u base %u step %u/%u\n",
               vs->info.hash, d->count, d->instances, d->base_instance, rate[0], rate[1]);
        for (uint32_t k = 0; k < vs->ninputs; k++) {
            const GnmBuffer *b = &vtable[k];
            const float *v = (const float *)(uintptr_t)((uint64_t)b->baseaddress | (uint64_t)b->baseaddresshi << 32);
            rt_log("theseus: switch1: GNM:   input %u loc %u mode %u stride %u records %u fmt %u/%u: %g %g %g %g\n", k,
                   vs->inputs[k].semantic, modes[k], b->stride, b->numrecords, b->dataformat, b->numformat, v[0], v[1], v[2], v[3]);
        }
    }
    // Debug: one frame's passes (a target and fragment program's first draw), and what they sample.
    g.trace_draw = 0;
    int traced_pass = 0;
    if (g.tracing) {
        static uint32_t traced;
        if (traced < 400 && first_time(0xf00000000000ull ^ (uint64_t)(uintptr_t)color[0] ^ fcode << 8 ^
                                       (uint64_t)st->viewport[0][2] << 40) && ++traced) {
            g.trace_draw = traced_pass = 1;
            const Target *c = color[0] ? color[0] : depth;
            rt_log("theseus: switch1: GNM: pass to %#" PRIx64 " %ux%u format %#x%s (+%u more), viewport %.0f %.0f %.0f %.0f,"
                   " fragment %#" PRIx64 "\n", c ? c->texture : 0, c ? c->width : 0, c ? c->height : 0,
                   c ? c->format : 0, color[0] ? "" : " depth", st->targets ? st->targets - 1 : 0, st->viewport[0][0],
                   st->viewport[0][1], st->viewport[0][2], st->viewport[0][3], fcode);
        }
    }
    pt1 = PROF_T(), prof_seg[2] += pt1 - pt0, pt0 = pt1; // debug: debug blocks
    white_now = white_hash > 1 && vs->info.hash == white_hash; // debug
    uint32_t vtab = table_cached(0, vs, st), ptab = table_cached(1, ps, st);
    white_now = 0; // debug
    pt1 = PROF_T(), prof_seg[3] += pt1 - pt0, pt0 = pt1; // debug: tables
    g.trace_draw = 0;
    uint64_t st0 = PROF_T(); // debug: state segment split
    const void *indices = NULL;
    if (d->kind == DRAW_ELEMENTS) {
        uint64_t avail;
        uint64_t size = (uint64_t)d->count << d->index_type;
        const uint8_t *p = guest(d->indices, size, &avail);
        if (!p || avail < size) {
            gpu_maps_read(0);
            ONCE(0x900000000ull, "indices at %#" PRIx64 " unmapped, draw skipped\n", d->indices);
            g.skipped_other++;
            return;
        }
        if (d->index_type == 0) {
            uint16_t *wide = arena_alloc(2ull * d->count);
            for (uint32_t i = 0; i < d->count; i++) wide[i] = p[i];
            indices = wide;
        } else {
            indices = p;
        }
    }
    gpu_maps_read(0);
    prof_st[0] += PROF_T() - st0, st0 = PROF_T(); // debug: indices

    uint32_t base_vertex = d->kind == DRAW_ELEMENTS ? (uint32_t)d->base_vertex : d->first;
    // Shaders and their user data (deduplicated per command buffer: see bst in g).
    if (!(g.bst.filled & 1) || g.bst.vs != vs || g.bst.ps != ps || g.bst.fetch != fetch || g.bst.prim != prim) {
        sceGnmDrawCmdSetPrimitiveType(&g.cmd, (GnmPrimitiveType)prim);
        sceGnmDrawCmdSetVsShader(&g.cmd, fetch ? &fetch->regs : &vs->vs, 0);
        sceGnmDrawCmdSetPsShader(&g.cmd, &ps->ps);
        sceGnmDrawCmdSetPsInputUsage(&g.cmd, vs->exports, vs->nexports, ps->psin, ps->npsin);
        g.bst.vs = vs, g.bst.ps = ps, g.bst.fetch = fetch, g.bst.prim = prim, g.bst.filled |= 1;
    }
    // User-data registers persist in the stream: when both stages, both tables, the
    // fetch shader, the vertex table and the immediate slots repeat (table/vtable
    // memo hits make this common), re-emitting them is pure packet volume.
    if (!(g.bst.ud_vs == vs && g.bst.ud_ps == ps && g.bst.ud_fetch == fetch &&
          g.bst.ud_vtab == vtab && g.bst.ud_ptab == ptab && g.bst.ud_vtable == vtable &&
          g.bst.ud_bv == base_vertex && g.bst.ud_si == d->base_instance)) {
        if (!user_data(vs, REG_USER_DATA_VS_0, 0, vtab, fetch, vtable, base_vertex, d->base_instance) ||
            !user_data(ps, REG_USER_DATA_PS_0, 1, ptab, NULL, NULL, 0, 0)) {
            g.skipped_other++;
            return;
        }
        g.bst.ud_vtab = vtab, g.bst.ud_ptab = ptab, g.bst.ud_vtable = vtable;
        g.bst.ud_bv = base_vertex, g.bst.ud_si = d->base_instance;
        g.bst.ud_vs = vs, g.bst.ud_ps = ps, g.bst.ud_fetch = fetch;
        prof_ud[1]++; // debug
    } else
        prof_ud[0]++; // debug
    prof_st[1] += PROF_T() - st0, st0 = PROF_T(); // debug: shaders + user data
    // Always: the reset value 0 freezes the instance index (VGPR1) that shaders reading
    // InstanceIndex use, so every instance would draw instance 0.
    if (!(g.bst.filled & 2) || g.bst.rate0 != rate[0] || g.bst.rate1 != rate[1]) {
        sceGnmDrawCmdSetInstanceStepRate(&g.cmd, rate[0], rate[1]);
        g.bst.rate0 = rate[0], g.bst.rate1 = rate[1], g.bst.filled |= 2;
    }
    if (g.need_inv) { tsd_stamp('E', 6, 0); inv_barrier(); tsd_stamp('E', 14, 0); g.need_inv = 0; prof_uu[1]++; } // debug
    // Targets and fixed function state. Drawing into a target sampled since the last
    // barrier needs one first (write-after-read): the sampled texels may still be in
    // flight in this buffer (the separable blur ping-pong's first-seconds text smear).
    tsd_stamp('E', 4, 0); // debug: TSDRAW
    for (uint32_t i = 0; i < NVN_TARGETS; i++)
        if (color[i] && (color[i]->sampled > g.drain || (color[i]->chain && color[i]->chain->sampled > g.drain))) {
            drain_barrier();
            break;
        }
    if (depth && (depth->sampled > g.drain || (depth->chain && depth->chain->sampled > g.drain))) drain_barrier();
    tsd_stamp('E', 12, 0); // debug
    g.need_drain = 1; // this draw reads uniforms; the next overwrite must drain first
    bind_targets(color, depth);
    NvnColor cs;
    { // decode memo: the color word repeats across draws; decoders fail loudly on first sight
        static uint32_t last_word;
        static NvnColor last_val;
        static int last_valid;
        if (last_valid && last_word == st->color)
            cs = last_val;
        else {
            nvn_decode_color(st->color, &cs, d->pc);
            last_word = st->color, last_val = cs, last_valid = 1;
        }
    }
    // debug: THESEUS_NVN_GNM_ORBBLEND=one|const<k> overrides the orb FS's blend for its
    // draws only (one: ONE/ONE; const<k>: CONSTANT_ALPHA(k)/ONE), to locate whether the
    // missing discs are lost in the alpha product or never reach the blend unit.
    static int orb_blend; // debug: 0 off, 1 one, 2 const
    static float orb_blend_k; // debug
    if (!orb_blend) {
        const char *e = getenv("THESEUS_NVN_GNM_ORBBLEND");
        if (e && !strcmp(e, "one")) orb_blend = 1;
        else if (e && !strncmp(e, "const", 5)) orb_blend = 2, orb_blend_k = (float)strtod(e + 5, NULL);
    }
    int orb_override = orb_blend && ps->info.hash == 0x9bdf6215c05f6ad8ull; // debug
    if (orb_override) ONCE(0x900000000ull, "theseus: switch1: GNM: orb blend override mode %d k %g\n", orb_blend, (double)orb_blend_k); // debug
    // debug: THESEUS_NVN_GNM_NOBLEND / NODEPTH / NOCULL force the state off (a title's draws landed black)
    static int no_blend, no_depth, no_cull; // debug
    static int no_state_parsed; // debug
    if (!no_state_parsed) {
        no_state_parsed = 1;
        no_blend = getenv("THESEUS_NVN_GNM_NOBLEND") != NULL;
        no_depth = getenv("THESEUS_NVN_GNM_NODEPTH") != NULL;
        no_cull = getenv("THESEUS_NVN_GNM_NOCULL") != NULL;
        if (no_blend || no_depth || no_cull)
            ONCE(0x900000100ull, "theseus: switch1: GNM: state override blend %d depth %d cull %d (off)\n", no_blend, no_depth, no_cull);
    }
    uint32_t mask = 0;
    for (uint32_t i = 0; i < NVN_TARGETS; i++) {
        if (!color[i]) continue;
        mask |= (st->channel_mask >> (4 * i) & 15) << (4 * i);
        uint32_t en = no_blend ? 0 : cs.blend_enable >> i & 1; // debug: NOBLEND
        int omode = orb_override ? orb_blend : 0;
        if (g.bst.blend_valid[i] && g.bst.blend_word[i] == st->blend[i] && g.bst.blend_en[i] == en &&
            g.bst.blend_orb == omode)
            continue;
        NvnBlend b;
        nvn_decode_blend(st->blend[i], &b, d->pc);
        static const uint8_t eq[] = {0, 0, 1, 4, 2, 3};
        uint32_t f[4] = {b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha};
        for (int k = 0; k < 4; k++)
            f[k] = f[k] <= 0x13 ? f[k] - 1 : f[k] == 0x61 ? 0xd : f[k] == 0x62 ? 0xe : f[k] == 0x63 ? 0x13 : 0x14;
        GnmBlendControl bc = {
            .blendenabled = en,
            .colorfunc = (GnmCombFunc)eq[b.eq_rgb],
            .colorsrcmult = (GnmBlendOp)f[0],
            .colordstmult = (GnmBlendOp)f[1],
            .alphafunc = (GnmCombFunc)eq[b.eq_alpha],
            .alphasrcmult = (GnmBlendOp)f[2],
            .alphadstmult = (GnmBlendOp)f[3],
            .separatealphaenable = true,
        };
        if (orb_override) { // debug
            bc.colorsrcmult = orb_blend == 2 ? GNM_BLEND_CONSTANT_ALPHA : GNM_BLEND_ONE;
            bc.colordstmult = GNM_BLEND_ONE;
        } // debug
        sceGnmDrawCmdSetBlendControl(&g.cmd, i, &bc);
        g.bst.blend_word[i] = st->blend[i], g.bst.blend_en[i] = en, g.bst.blend[i] = bc;
        g.bst.blend_valid[i] = 1, g.bst.blend_orb = omode;
    }
    if (!(g.bst.filled & 8) || g.bst.mask != mask) {
        sceGnmDrawCmdSetRenderTargetMask(&g.cmd, mask);
        g.bst.mask = mask, g.bst.filled |= 8;
    }
    {
        float col[4] = {st->blend_color[0], st->blend_color[1], st->blend_color[2],
                        orb_override && orb_blend == 2 ? orb_blend_k : st->blend_color[3]}; // debug: orb const
        if (!(g.bst.filled & 8) || memcmp(g.bst.blend_color, col, sizeof col)) {
            sceGnmDrawCmdSetBlendColor(&g.cmd, col[0], col[1], col[2], col[3]);
            memcpy(g.bst.blend_color, col, sizeof col), g.bst.filled |= 8;
        }
    }
    NvnDepthStencil z;
    { // decode memo (see NvnColor above)
        static uint64_t last_word;
        static NvnDepthStencil last_val;
        static int last_valid;
        if (last_valid && last_word == st->depth_stencil)
            z = last_val;
        else {
            nvn_decode_depth_stencil(st->depth_stencil, &z, d->pc);
            last_word = st->depth_stencil, last_val = z, last_valid = 1;
        }
    }
    if (z.stencil_test) ONCE(0x700000300ull, "stencil test at %#" PRIx64 " ignored\n", d->pc);
    GnmDepthStencilControl dsc = {
        .zwrite = depth && z.depth_test && z.depth_write && !no_depth, // debug: NODEPTH
        .zfunc = (GnmDepthCompare)(z.depth_func - 1),
        .stencilfunc = GNM_DEPTH_COMPARE_ALWAYS,
        .stencilbackfunc = GNM_DEPTH_COMPARE_ALWAYS,
        .depthenable = depth && z.depth_test && !no_depth, // debug: NODEPTH
    };
    if (!(g.bst.filled & 8) || g.bst.dsc.zwrite != dsc.zwrite || g.bst.dsc.zfunc != dsc.zfunc ||
        g.bst.dsc.stencilfunc != dsc.stencilfunc || g.bst.dsc.stencilbackfunc != dsc.stencilbackfunc ||
        g.bst.dsc.depthenable != dsc.depthenable) {
        sceGnmDrawCmdSetDepthStencilControl(&g.cmd, &dsc);
        g.bst.dsc = dsc, g.bst.filled |= 8;
    }
    if (traced_pass && vs->info.cbufs >> 3 & 1) {
        // The vertex program's first uniform buffer as recorded (later updates in the queue
        // not yet applied).
        uint64_t avail = 0;
        const uint32_t *u = (const uint32_t *)guest(st->uniform[0][0].address, 32, &avail);
        if (u && avail >= 32)
            rt_log("theseus: switch1: GNM:   vertex c3 at %#" PRIx64 ": %08x %08x %08x %08x %08x %08x %08x %08x\n",
                   st->uniform[0][0].address, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
    }
    if (traced_pass) {
        uint64_t avail = 0;
        const uint32_t *c1 = (const uint32_t *)guest(vs->pool, 4, &avail);
        const uint32_t *c4 = (vs->info.cbufs >> 4 & 1) ? (const uint32_t *)guest(st->uniform[0][1].address + 416, 16, &avail) : NULL;
        rt_log("theseus: switch1: GNM:   depth range %g %g, vertex c1[0] %08x, c4[104..107] %08x %08x %08x %08x\n",
               st->depth_range[0][0], st->depth_range[0][1], c1 ? c1[0] : 0, c4 ? c4[0] : 0, c4 ? c4[1] : 0, c4 ? c4[2] : 0,
               c4 ? c4[3] : 0);
    }
    if (traced_pass)
        rt_log("theseus: switch1: GNM:   state: depth %#" PRIx64 " test %u write %u func %u stencil %u, blend %#x mask %#x,"
               " %u vertices, programs %016" PRIx64 " %016" PRIx64 "\n", depth ? depth->texture : 0, z.depth_test,
               z.depth_write, z.depth_func, z.stencil_test, cs.blend_enable, mask, d->count, vs->info.hash,
               ps->info.hash);
    if (traced_pass && cs.blend_enable)
        rt_log("theseus: switch1: GNM:   blend word %#" PRIx64 " color %.3f %.3f %.3f %.3f\n", st->blend[0],
               st->blend_color[0], st->blend_color[1], st->blend_color[2], st->blend_color[3]);
    if (traced_pass) { // debug: first-record vertex attrib values (a title's draws all landed black)
        for (uint32_t k = 0; k < vs->ninputs; k++) {
            const GnmBuffer *b = &vtable[k];
            const float *v = (const float *)(uintptr_t)((uint64_t)b->baseaddress | (uint64_t)b->baseaddresshi << 32);
            rt_log("theseus: switch1: GNM:   vinput %u loc %u stride %u records %u addr %#" PRIx64 ": %g %g %g %g\n", k,
                   vs->inputs[k].semantic, b->stride, b->numrecords,
                   (uint64_t)b->baseaddress | (uint64_t)b->baseaddresshi << 32, v[0], v[1], v[2], v[3]);
        }
        if (d->kind == DRAW_ELEMENTS && indices && d->count > 0) {
            uint32_t i0 = d->index_type == 0 ? ((const uint16_t *)indices)[0] : ((const uint32_t *)indices)[0];
            rt_log("theseus: switch1: GNM:   first index %u (base_vertex %u, first %u)\n", i0, d->base_vertex, d->first);
        }
    }
    if (traced_pass && ps->info.hash == 0x376ea250fab13bfcull) { // debug: save-select composite SB words
        rt_log("theseus: switch1: GNM:   composite fs storage %u offsets:", ps->info.storage);
        for (uint32_t j = 0; j < ps->info.storage; j++) rt_log(" %#x", ps->info.storage_offset[j]);
        rt_log("\n");
        for (uint32_t j = 0; j < ps->info.storage; j++) {
            uint64_t avail = 0;
            const float *f = (const float *)guest(st->storage[1][j].address, 64, &avail);
            if (f && avail >= 64)
                rt_log("theseus: switch1: GNM:   composite fs storage %u at %#" PRIx64 ": %g %g %g %g %g %g %g %g %g %g %g %g %g %g %g %g\n",
                       j, st->storage[1][j].address, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]);
            else
                rt_log("theseus: switch1: GNM:   composite fs storage %u at %#" PRIx64 " unavailable %#" PRIx64 "\n", j, st->storage[1][j].address, avail);
        }
    }
    { // debug: SX_PS_DOWNCONVERT (R_028754) MRT0 = SX_RT_EXPORT_10_11_11 for FP16 exports
      // into R11G11B10 targets (Mesa ac_set_sx_downconvert_state_for_mrt); opengnm never
      // writes it. THESEUS_NVN_GNM_DOWNCONVERT=1 tests whether the setting changes the
      // tiny-alpha additive loss (orbs) or is throughput-only, as in Mesa.
        static int dc = -1;
        if (dc < 0) { const char *e = getenv("THESEUS_NVN_GNM_DOWNCONVERT"); dc = e && *e && *e != '0'; }
        if (dc && color[0] && color[0]->format == 0x3f) ctx_reg(0x28754, 3);
    }
    // The kill bit with no depth or stencil write hangs this GPU (vulkan-ps4).
    {
        uint32_t dbc = dsc.zwrite ? ps->ps.dbshadercontrol : ps->ps.dbshadercontrol & ~0x40u;
        if (!(g.bst.filled & 8) || g.bst.db_control != dbc) {
            ctx_reg(REG_DB_SHADER_CONTROL, dbc);
            g.bst.db_control = dbc, g.bst.filled |= 8;
        }
        uint32_t clip = 1u << 19 /* DX_CLIP_SPACE_DEF */ |
                        (st->depth_clamp ? 3u << 26 : 0) /* ZCLIP_NEAR/FAR_DISABLE */ |
                        (st->rasterizer_discard ? 1u << 22 : 0) /* DX_RASTERIZATION_KILL */;
        if (!(g.bst.filled & 8) || g.bst.clip_cntl != clip) {
            ctx_reg(REG_PA_CL_CLIP_CNTL, clip);
            g.bst.clip_cntl = clip, g.bst.filled |= 8;
        }
    }
    NvnPolygon pg;
    { // decode memo (see NvnColor above)
        static uint32_t last_word;
        static NvnPolygon last_val;
        static int last_valid;
        if (last_valid && last_word == st->polygon)
            pg = last_val;
        else {
            nvn_decode_polygon(st->polygon, &pg, d->pc);
            last_word = st->polygon, last_val = pg, last_valid = 1;
        }
    }
    if (pg.offset_enables) ONCE(0x700000400ull, "polygon offset at %#" PRIx64 " ignored\n", d->pc);
    if (traced_pass)
        rt_log("theseus: switch1: GNM:   polygon cull %u front_ccw %u mode %u offset %u (word %#x)\n", pg.cull,
               pg.front_ccw, pg.mode, pg.offset_enables, st->polygon);
    { // debug: once per polygon word, with the front face this title's draws get (one title: culled black).
      // Own table: the shared ONCE table is full by the time a title draws in earnest.
        static uint32_t seen_poly[64];
        static int n_poly;
        int mirror0 = g.upper_left || !display_flip;
        int fresh = 1;
        for (int k = 0; k < n_poly; k++)
            if (seen_poly[k] == st->polygon) fresh = 0;
        if (fresh && n_poly < 64) {
            seen_poly[n_poly++] = st->polygon;
            rt_log("theseus: switch1: GNM: polygon %#x cull %u ccw %u mode %u mirror %d flip %d upper %d front %s\n",
                   st->polygon, pg.cull, pg.front_ccw, pg.mode, mirror0, display_flip, g.upper_left,
                   pg.front_ccw != mirror0 ? "CW" : "CCW");
        }
    }
    // With an upper-left window origin NDC +1 is the viewport's top row, as in GNM with a
    // negative Y scale (measured: every full-screen pass otherwise turned its input upside
    // down against the scene passes). The negated scale mirrors the winding; a lower-left
    // origin mirrors it too, unless the display viewport is flipped back. (Measured: the final
    // composite, a back-face-culled quad, draws only so.)
    int mirror = g.upper_left || !display_flip;
    GnmPrimitiveSetup psu = {
        .cullmode = no_cull ? GNM_CULL_NONE : (GnmCullMode)pg.cull, // debug: NOCULL
        .frontface = pg.front_ccw != mirror ? GNM_FACE_CW : GNM_FACE_CCW,
        .frontmode = (GnmFillMode)pg.mode,
        .backmode = (GnmFillMode)pg.mode,
        .provokemode = GNM_PROVOKINGVTX_LAST,
    };
    if (!(g.bst.filled & 16) || g.bst.psu.cullmode != psu.cullmode || g.bst.psu.frontface != psu.frontface ||
        g.bst.psu.frontmode != psu.frontmode || g.bst.psu.backmode != psu.backmode ||
        g.bst.psu.provokemode != psu.provokemode) {
        sceGnmDrawCmdSetPrimitiveSetup(&g.cmd, &psu);
        g.bst.psu = psu, g.bst.filled |= 16;
    }
    {
        uint32_t rst_en = st->primitive_restart;
        uint32_t rst_indx = d->index_type == 1 || d->index_type == 0 ? st->restart_index & 0xffff : st->restart_index;
        if (!(g.bst.filled & 16) || g.bst.vgt_reset != rst_en || g.bst.vgt_indx != rst_indx) {
            ctx_reg(REG_VGT_RESET_EN, rst_en);
            ctx_reg(REG_VGT_RESET_INDX, rst_indx);
            g.bst.vgt_reset = rst_en, g.bst.vgt_indx = rst_indx, g.bst.filled |= 16;
        }
    }
    viewport_scissor(st, w, h, g.upper_left ? 2 : display_flip);
    prof_st[2] += PROF_T() - st0, st0 = PROF_T(); // debug: fixed state + bind + viewport
    // The draw.
    {
        uint32_t ninst = d->instances ? d->instances : 1;
        if (!(g.bst.filled & 64) || g.bst.ninstances != ninst || g.bst.indx_offset != base_vertex) {
            sceGnmDrawCmdSetNumInstances(&g.cmd, ninst);
            ctx_reg(REG_VGT_INDX_OFFSET, base_vertex);
            g.bst.ninstances = ninst, g.bst.indx_offset = base_vertex, g.bst.filled |= 64;
        }
    }
    GnmDrawModifier mod = {0};
    if (d->kind == DRAW_ELEMENTS) {
        sceGnmDrawCmdSetIndexBuffer(&g.cmd, indices);
        sceGnmDrawCmdSetIndexSize(&g.cmd, d->index_type == 2 ? GNM_INDEX_32 : GNM_INDEX_16, GNM_POLICY_BYPASS);
        sceGnmDrawCmdDrawIndex2(&g.cmd, d->count, indices, mod);
    } else {
        sceGnmDrawCmdDrawIndexAuto2(&g.cmd, d->count, mod);
    }
    tsd_stamp('E', 7, d->count * (d->instances ? d->instances : 1)); // debug: TSDRAW
    if (color[0] && color[0]->display >= 0 && first_time(0xe00000000ull ^ vs->info.hash ^ ps->info.hash << 1)) {
        uint32_t *v = vs->ninputs ? (uint32_t *)vtable : NULL;
        rt_log("theseus: switch1: GNM: display draw at %#" PRIx64 ": kind %u mode %u count %u instances %u, vs %016"
               PRIx64 " (%u inputs, %u exports, %u slots) ps %016" PRIx64 " (%u inputs, %u slots, db %#x, cb mask %#x),"
               " mask %#x blend %#x, viewport %.0f %.0f %.0f %.0f, scissor %d %d %d %d, cull %u flip %d, zero_to_one %d,"
               " v# %08x %08x %08x %08x\n",
               d->pc, d->kind, d->mode, d->count, d->instances, vs->info.hash, vs->ninputs, vs->nexports, vs->nslots,
               ps->info.hash, ps->npsin, ps->nslots, ps->ps.dbshadercontrol, ps->ps.cbshadermask, mask,
               cs.blend_enable, st->viewport[0][0], st->viewport[0][1], st->viewport[0][2], st->viewport[0][3],
               st->scissor[0][0], st->scissor[0][1], st->scissor[0][2], st->scissor[0][3], pg.cull, display_flip,
               g.zero_to_one, v ? v[0] : 0, v ? v[1] : 0, v ? v[2] : 0, v ? v[3] : 0);
        for (uint32_t i = 0; i < vs->nslots; i++)
            rt_log("theseus: switch1: GNM:   vs slot type %#x api %#x reg %u\n", vs->slots[i].usagetype,
                   vs->slots[i].apislot, vs->slots[i].startregister);
        for (uint32_t i = 0; i < ps->nslots; i++)
            rt_log("theseus: switch1: GNM:   ps slot type %#x api %#x reg %u\n", ps->slots[i].usagetype,
                   ps->slots[i].apislot, ps->slots[i].startregister);
    }
    prof_st[3] += PROF_T() - st0; // debug: draw calls
    pt1 = PROF_T(), prof_seg[4] += pt1 - pt0, pt0 = pt1; // debug: state and draw packets
    for (uint32_t i = 0; i < NVN_TARGETS; i++)
        if (color[i]) {
            color[i]->draws++, color[i]->written = g.flushed + 1, color[i]->stamp = ++g.stamp;
            if (color[i]->chain) color[i]->chain->written = g.flushed + 1;
        }
    if (depth) depth->draws++, depth->written = g.flushed + 1, depth->stamp = ++g.stamp;
    prof_verts += (uint64_t)d->count * (d->instances ? d->instances : 1); // debug
    g.draws++;
    // Long command buffers submitted in pieces, so the GPU starts on a frame's first draws
    // while later ones are still being translated.
    if (g.chunk && ++g.chunk_draws >= g.chunk) flush();
    if (traced_pass && ps->info.cbufs >> 3 & 1 && st->uniform[1][0].address) {
        // Debug: the fragment program's first uniform buffer after the draw ran.
        flush();
        uint64_t avail = 0;
        const uint32_t *u = (const uint32_t *)guest(st->uniform[1][0].address, 160, &avail);
        if (u && avail >= 160) {
            char line[40 * 9 + 1];
            for (int i = 0; i < 40; i++) snprintf(line + 9 * i, 10, " %08x", u[i]);
            rt_log("theseus: switch1: GNM:   fragment c3 at %#" PRIx64 ":%s\n", st->uniform[1][0].address, line);
        }
    }
    // Debug: THESEUS_NVN_GNM_WATCH=<texture>: in the traced frame, that target after each pass.
    static uint64_t watch = 1;
    if (watch == 1) {
        const char *e = getenv("THESEUS_NVN_GNM_WATCH");
        watch = e && *e ? strtoull(e, NULL, 16) : 0;
    }
    if (traced_pass && watch && color[0] && color[0]->texture == watch) {
        static uint32_t n = 500;
        flush();
        rt_log("theseus: switch1: GNM: watch %u after fragment %#" PRIx64 "\n", n, fcode);
        dump_target(color[0], n++);
    }
}

// ---- Other commands -------------------------------------------------------------------------

// Fills a whole target with a clear color: every texel holds the same bytes, so the value
// repeats in any tiling.
static void fill_target(Target *t, const float rgba[4], const uint32_t ints[4]) {
    uint32_t words[4];
    uint32_t bytes = pack(&t->fmt, rgba, ints, words);
    uint32_t value;
    if (bytes == 1) value = (words[0] & 0xff) * 0x01010101u;
    else if (bytes == 2) value = (words[0] & 0xffff) * 0x00010001u;
    else if (bytes == 4) value = words[0];
    else {
        uint32_t n = bytes / 4, mixed = 0;
        for (uint32_t i = 1; i < n; i++) mixed |= words[i] != words[0];
        if (mixed) {
            // Every element holds the same bytes, so the value repeats in any tiling: copied
            // from a block of it.
            enum { BLOCK = 0x10000 };
            reserve(4096 + 64 * (t->size / BLOCK + 1), BLOCK);
            uint32_t *src = arena_alloc(BLOCK);
            for (uint32_t i = 0; i < BLOCK / 4; i++) src[i] = words[i % n];
            wait_display(t);
            fill_pre(t);
            for (uint64_t at = 0; at < t->size; at += BLOCK) {
                uint32_t len = t->size - at < BLOCK ? (uint32_t)(t->size - at) : BLOCK;
                if (!sceGnmDrawCmdCopyMemory(&g.cmd, (uint64_t)(uintptr_t)(t->base + at), (uint64_t)(uintptr_t)src, len))
                    rt_fatal("switch1: GNM: clear copy does not fit its command buffer");
            }
            fill_done(t, t->size, 16);
            return;
        }
        value = words[0];
    }
    reserve(4096, 0);
    fill(t, 0, t->size, value);
}

static void clear_color(const NvnState *st, const NvnCommand *cmd, const void *payload) {
    uint32_t index = (uint32_t)cmd->x[0], mask = (uint32_t)cmd->x[2] & 15;
    if (index >= st->targets || !st->target[index] || !mask) return;
    Target *t = target_for(&st->target_image[index], 0, cmd->pc);
    if (!t) return;
    t->stamp = ++g.stamp;
    if (mask != 15) ONCE(0xa00000000ull | mask, "partial clear mask %#x, cleared whole\n", mask);
    float rgba[4] = {0};
    uint32_t ints[4] = {0};
    if (cmd->code == NVN_ClearColor) memcpy(rgba, payload, 16);
    else memcpy(ints, payload, 16);
    fill_target(t, rgba, ints);
}

static void clear_depth(const NvnState *st, const NvnCommand *cmd) {
    if (!st->depth) return;
    Target *t = target_for(&st->depth_image, 1, cmd->pc);
    if (!t) return;
    t->stamp = ++g.stamp;
    float depth;
    memcpy(&depth, &cmd->s[0], 4);
    uint32_t depth_mask = (uint32_t)cmd->x[0], stencil = (uint32_t)cmd->x[1] & 0xff, stencil_mask = (uint32_t)cmd->x[2];
    reserve(8192, 0);
    fill_pre(t); // one decision for both fills below
    uint64_t zsize = t->stencil_offset ? t->stencil_offset : t->size;
    if (depth_mask) {
        float c = depth < 0 ? 0 : depth > 1 ? 1 : depth;
        uint32_t v;
        if (t->zbits == 32) memcpy(&v, &c, 4);
        else if (t->zbits == 24) v = (uint32_t)(c * 16777215.0f + 0.5f);
        else v = (uint32_t)(c * 65535.0f + 0.5f) * 0x00010001u;
        fill_emit(t, 0, zsize, v);
    }
    if (t->stencil_offset && (stencil_mask & 0xff))
        fill_emit(t, t->stencil_offset, t->size - t->stencil_offset, stencil * 0x01010101u);
}

static float half_float(uint32_t h); // below, with the target dumps
static float small_float(uint32_t v, uint32_t mbits);

// nvnCommandBufferCopyTextureToTexture(cmd, dst, src): payload is the two regions
// (destination first). A whole-image copy between identically laid-out targets is one
// DMA copy (the form titles blit their frame to the window texture with); a region
// copy goes texel by texel on the CPU like clear_rect.
static void copy_texture(const NvnRegion *regions, uint64_t pc) {
    const NvnRegion *dst = &regions[0], *src = &regions[1];
    Target *d = target_for(&dst->image, 0, pc);
    Target *s = target_for(&src->image, 0, pc);
    if (!d || !s) return;
    d->stamp = ++g.stamp;
    {
        static int logged;
        if (!logged++) rt_log("theseus: switch1: GNM: copy texture %ux%u fmt %#x -> %ux%u fmt %#x, dst region %d,%d,%d %dx%dx%d, src %d,%d,%d %dx%dx%d, sizes %" PRIu64 "/%" PRIu64 ", chains %p/%p levels %u/%u layers %u/%u\n",
                             s->width, s->height, s->format, d->width, d->height, d->format,
                             dst->region[0], dst->region[1], dst->region[2], dst->region[3], dst->region[4], dst->region[5],
                             src->region[0], src->region[1], src->region[2], src->region[3], src->region[4], src->region[5],
                             s->size, d->size, (void *)d->chain, (void *)s->chain, d->level, s->level, d->layers, s->layers);
    }
    s->sampled = g.drain + 1;
    if (s->chain) s->chain->sampled = g.drain + 1;
    int full = !dst->region[0] && !dst->region[1] && !dst->region[2] && !src->region[0] && !src->region[1] && !src->region[2]
               && dst->region[3] == (int32_t)d->width && dst->region[4] == (int32_t)d->height && dst->region[5] >= 1
               && src->region[3] == (int32_t)s->width && src->region[4] == (int32_t)s->height && src->region[5] >= 1
               && d->width == s->width && d->height == s->height && d->format == s->format && d->size == s->size && !d->chain && !s->chain;
    int whole = !dst->region[0] && !dst->region[1] && !src->region[0] && !src->region[1]
                && dst->region[3] == (int32_t)d->width && dst->region[4] == (int32_t)d->height
                && src->region[3] == (int32_t)s->width && src->region[4] == (int32_t)s->height;
    fill_pre(d); // overwrite barrier: flush when drawn to, drain when sampled
    if (full) {
        reserve(8192, 0);
        if (!sceGnmDrawCmdCopyMemory(&g.cmd, (uint64_t)(uintptr_t)d->base, (uint64_t)(uintptr_t)s->base, (uint32_t)d->size))
            rt_fatal("switch1: GNM: texture copy of %#" PRIx64 " bytes does not fit its command buffer", d->size);
        tsd_stamp('E', 16, (uint32_t)d->size); // debug: TSDRAW fill-copy bucket
        d->written = g.flushed + 1;
        if (d->chain) d->chain->written = g.flushed + 1;
        if (d->display >= 0) d->draws = 1; // show_display picks a target drawn this frame
        return;
    }
    // Region or format-converting copy on the CPU, texel by texel (single layer):
    // decode the source texel to float/uint channels by its format, re-encode with
    // pack() (one title's RGBA16F frame target blitted to its R11G11B10F one, ~6x per frame).
    if (d->chain || s->chain || dst->region[2] || src->region[2] || dst->region[5] != 1 || src->region[5] != 1) {
        ONCE(0xe00000000ull | pc, "texture copy region/format %#x -> %#x unsupported, skipped\n", s->format, d->format);
        return;
    }
    uint32_t sbytes = s->fmt.bytes;
    if (!sbytes || sbytes > 8 || dst->region[0] < 0 || dst->region[1] < 0 || src->region[0] < 0 || src->region[1] < 0) {
        ONCE(0xe100000000ull | pc, "texture copy with %u-byte texels skipped\n", sbytes);
        return;
    }
    gpu_idle(); // the CPU is about to read and write both targets
    GpaTextureInfo di = sceGnmRtBuildInfo(&d->rt), si = sceGnmRtBuildInfo(&s->rt);
    int dlin = di.tm == GNM_TM_DISPLAY_LINEAR_ALIGNED, slin = si.tm == GNM_TM_DISPLAY_LINEAR_ALIGNED;
    GpaTilingParams dtp, stp;
    GpaSurfaceContext dctx, sctx;
    if ((!dlin && (sceGpaTpInit(&dtp, &di, 0, 0) != GPA_ERR_OK || sceGpaInitSurfaceContext(&dctx, d->size, &dtp) != GPA_ERR_OK)) ||
        (!slin && (sceGpaTpInit(&stp, &si, 0, 0) != GPA_ERR_OK || sceGpaInitSurfaceContext(&sctx, s->size, &stp) != GPA_ERR_OK)))
        rt_fatal("switch1: GNM: texture copy at %#" PRIx64 ": no surface context", pc);
    int32_t w = dst->region[3] < src->region[3] ? dst->region[3] : src->region[3];
    int32_t h = dst->region[4] < src->region[4] ? dst->region[4] : src->region[4];
    // Per-texel GPA coords cost ~2 us each (1.4 s/frame at 1024x576, g-la4): cache the
    // offset tables per (target pair, region); geometry is fixed across frames.
    static struct {
        Target *d, *s;
        uint32_t dfmt, sfmt;
        uint64_t dsize, ssize;
        int32_t dx, dy, sx, sy, w, h;
        uint32_t *doff, *soff;
    } cc[16];
    static int cc_next;
    typeof(cc[0]) *c = NULL;
    for (int i = 0; i < 16; i++)
        if (cc[i].d == d && cc[i].s == s && cc[i].dfmt == d->format && cc[i].sfmt == s->format &&
            cc[i].dsize == d->size && cc[i].ssize == s->size && cc[i].dx == dst->region[0] && cc[i].dy == dst->region[1] &&
            cc[i].sx == src->region[0] && cc[i].sy == src->region[1] && cc[i].w == w && cc[i].h == h) { c = &cc[i]; break; }
    if (!c) { // window textures alternate slots per frame: keep a few pairs' tables
        c = &cc[cc_next];
        cc_next = (cc_next + 1) & 15;
        free(c->doff), free(c->soff);
        c->doff = malloc((size_t)w * h * sizeof *c->doff);
        c->soff = malloc((size_t)w * h * sizeof *c->soff);
        if (!c->doff || !c->soff) rt_fatal("switch1: GNM: no memory for a copy offset cache");
        for (int32_t y = 0; y < h; y++)
            for (int32_t x = 0; x < w; x++) {
                int32_t dx = dst->region[0] + x, dy = dst->region[1] + y, sx = src->region[0] + x, sy = src->region[1] + y;
                uint64_t doff = UINT64_MAX, soff = UINT64_MAX, dbits = 0, sbits = 0;
                if (dlin) doff = ((uint64_t)dy * di.pitch + dx) * d->fmt.bytes;
                else if (sceGpaComputeSurfaceCoord(&doff, &dbits, &dctx, dx, dy, 0, 0) != GPA_ERR_OK) dbits = 1;
                if (slin) soff = ((uint64_t)sy * si.pitch + sx) * sbytes;
                else if (sceGpaComputeSurfaceCoord(&soff, &sbits, &sctx, sx, sy, 0, 0) != GPA_ERR_OK) sbits = 1;
                c->doff[y * w + x] = dbits ? UINT32_MAX : (uint32_t)doff;
                c->soff[y * w + x] = sbits ? UINT32_MAX : (uint32_t)soff;
            }
        c->d = d, c->s = s, c->dfmt = d->format, c->sfmt = s->format, c->dsize = d->size, c->ssize = s->size;
        c->dx = dst->region[0], c->dy = dst->region[1];
        c->sx = src->region[0], c->sy = src->region[1], c->w = w, c->h = h;
    }
    // Stage both surfaces in malloc RAM: per-texel CPU access to WC garlic cost
    // ~180 ms at 1024x576 (g-la12), bulk memcpy streams and the convert loop then
    // runs on cached RAM. A partial-region copy pre-reads the destination too, so
    // texels outside the region survive the write-back.
    static uint8_t *cb_sbuf, *cb_dbuf;
    static uint64_t cb_scap, cb_dcap;
    if (cb_scap < s->size) {
        free(cb_sbuf);
        cb_sbuf = malloc(s->size);
        if (!cb_sbuf) rt_fatal("switch1: GNM: no memory for a copy staging buffer");
        cb_scap = s->size;
    }
    if (cb_dcap < d->size) {
        free(cb_dbuf);
        cb_dbuf = malloc(d->size);
        if (!cb_dbuf) rt_fatal("switch1: GNM: no memory for a copy staging buffer");
        cb_dcap = d->size;
    }
        memcpy(cb_sbuf, s->base, s->size);
        if (!whole) memcpy(cb_dbuf, d->base, d->size);
    for (int32_t y = 0; y < h; y++)
        for (int32_t x = 0; x < w; x++) {
            uint32_t doff = c->doff[y * w + x], soff = c->soff[y * w + x];
            if (doff == UINT32_MAX || soff == UINT32_MAX) continue;
            uint8_t *dp = cb_dbuf + doff;
            const uint8_t *sp = cb_sbuf + soff;
            if (x + 16 < w && c->soff[y * w + x + 16] != UINT32_MAX)
                __builtin_prefetch(cb_sbuf + c->soff[y * w + x + 16], 0, 1);
            // The frame blit: RGBA16F -> R11G11B10F, the one converting pair titles use
            // (the generic decode below says the same thing slower).
            if (s->format == 0x29 && d->format == 0x3f) {
                const uint16_t *hp = (const uint16_t *)sp;
                uint32_t word = half_ufloat(hp[0], 6) | half_ufloat(hp[1], 6) << 11 | half_ufloat(hp[2], 5) << 22;
                memcpy(dp, &word, 4);
                continue;
            }
            // Decode the source texel (mirror of pack: stored components low to high,
            // BGR swapped) to float + uint channels, re-encode into the destination.
            uint64_t raw = 0;
            memcpy(&raw, sp, sbytes < 8 ? sbytes : 8);
            float cf[4] = {0, 0, 0, 1};
            uint32_t cu[4] = {0};
            uint32_t comps = s->fmt.bits[3] || s->fmt.n == 4 ? 4 : s->fmt.n;
            uint64_t got[4] = {0};
            for (uint32_t i = 0, bit = 0; i < comps; i++) {
                int b = s->fmt.bits[i];
                if (!b) continue;
                got[i] = (raw >> bit) & (b >= 64 ? ~0ull : (1ull << b) - 1);
                bit += (uint32_t)b;
            }
            if (s->fmt.bgr && comps >= 3) {
                uint64_t t = got[0];
                got[0] = got[2], got[2] = t;
            }
            for (uint32_t i = 0; i < comps; i++) {
                int b = s->fmt.bits[i];
                if (!b) continue;
                uint64_t v = got[i], max = b >= 32 ? 0xffffffffull : (1ull << b) - 1;
                switch ((Kind)s->fmt.kind) {
                case K_UNORM: cf[i] = (float)((double)v / (double)max); cu[i] = (uint32_t)v; break;
                case K_SNORM: {
                    int64_t iv = (int64_t)(v << (64 - b)) >> (64 - b);
                    cf[i] = (float)((double)iv / (double)(max >> 1));
                    cu[i] = (uint32_t)iv;
                    break;
                }
                case K_UINT: cu[i] = (uint32_t)v; cf[i] = (float)v; break;
                case K_SINT: {
                    int64_t iv = (int64_t)(v << (64 - b)) >> (64 - b);
                    cu[i] = (uint32_t)iv;
                    cf[i] = (float)iv;
                    break;
                }
                case K_FLOAT:
                    if (b == 32) { uint32_t w32 = (uint32_t)v; memcpy(&cf[i], &w32, 4); }
                    else cf[i] = half_float((uint32_t)v);
                    cu[i] = (uint32_t)v;
                    break;
                case K_UFLOAT: cf[i] = small_float((uint32_t)v, (uint32_t)b - 5); cu[i] = (uint32_t)v; break;
                }
            }
            uint32_t outw[4];
            uint32_t dbytes = pack(&d->fmt, cf, cu, outw);
            memcpy(dp, outw, dbytes);
        }
    memcpy(d->base, cb_dbuf, d->size);
    reserve(4096, 0);
    inv_barrier(); // CPU-written texels: invalidate the shader caches only
    d->written = g.flushed + 1;
    if (d->chain) d->chain->written = g.flushed + 1;
    if (d->display >= 0) d->draws = 1; // show_display picks a target drawn this frame
}

// A clear rectangle of t->base on the CPU: FillMemory covers whole allocations only, and a
// tiled surface's texels are not contiguous rows, so GPA maps each texel (as dump_target
// reads them). Queued work is waited for first (the CPU is about to write the target) and
// fenced after, keeping the log's order.
static void clear_rect(Target *t, const float rgba[4], const uint32_t ints[4], uint32_t mask, uint32_t x0, uint32_t y0,
                       uint32_t w, uint32_t h, uint64_t pc) {
    uint32_t words[4];
    uint32_t bytes = pack(&t->fmt, rgba, ints, words);
    uint32_t comps = t->fmt.bits[3] || t->fmt.n == 4 ? 4 : t->fmt.n;
    int aligned = 1;
    for (uint32_t i = 0; i < comps; i++) aligned &= t->fmt.bits[i] && !(t->fmt.bits[i] % 8);
    if (mask != 15 && !aligned)
        ONCE(0xa200000000ull | mask, "partial texture clear mask %#x, cleared whole\n", mask);
    gpu_idle();
    GpaTextureInfo info = sceGnmRtBuildInfo(&t->rt);
    int linear = info.tm == GNM_TM_DISPLAY_LINEAR_ALIGNED;
    GpaTilingParams tp;
    GpaSurfaceContext ctx;
    if (!linear && (sceGpaTpInit(&tp, &info, 0, 0) != GPA_ERR_OK || sceGpaInitSurfaceContext(&ctx, t->size, &tp) != GPA_ERR_OK))
        rt_fatal("switch1: GNM: texture clear at %#" PRIx64 ": no surface context for %ux%u format %#x", pc, t->width,
                 t->height, t->format);
    if (!linear) {
        uint64_t off, bit;
        if (sceGpaComputeSurfaceCoord(&off, &bit, &ctx, x0, y0, 0, 0) != GPA_ERR_OK)
            rt_fatal("switch1: GNM: texture clear at %#" PRIx64 ": texel %u,%u unmapped", pc, x0, y0);
        if (bit) {
            ONCE(0xa500000000ull | t->format, "texture clear of format %#x: texels not byte aligned, skipped\n", t->format);
            return;
        }
    }
    for (uint32_t y = y0; y < y0 + h; y++)
        for (uint32_t x = x0; x < x0 + w; x++) {
            uint8_t *dst;
            if (linear) {
                dst = t->base + ((uint64_t)y * info.pitch + x) * bytes;
            } else {
                uint64_t off, bit;
                if (sceGpaComputeSurfaceCoord(&off, &bit, &ctx, x, y, 0, 0) != GPA_ERR_OK || bit || off + bytes > t->size)
                    rt_fatal("switch1: GNM: texture clear at %#" PRIx64 ": texel %u,%u outside its target", pc, x, y);
                dst = t->base + off;
            }
            if (mask == 15 || !aligned) {
                memcpy(dst, words, bytes);
            } else {
                // Byte-aligned components: keep the unmasked channels' bytes.
                uint8_t merged[16];
                memcpy(merged, dst, bytes);
                uint32_t at = 0;
                for (uint32_t i = 0; i < comps; i++) {
                    uint32_t chan = t->fmt.bgr && i < 3 ? (i == 0 ? 2 : i == 2 ? 0 : i) : i;
                    if (mask >> chan & 1) memcpy(merged + at, (const uint8_t *)words + at, t->fmt.bits[i] / 8);
                    at += t->fmt.bits[i] / 8;
                }
                memcpy(dst, merged, bytes);
            }
        }
    reserve(4096, 0);
    inv_barrier(); // CPU-written texels: invalidate the shader caches only
    g.clears++;
}

// nvnCommandBufferClearTexture(cmd, texture, view, region, color, mask): payload is the
// destination region (offsets x,y,z then extents w,h,d, relative to the view's level and
// layers) then the 16 clear-color bytes; cmd->x[4] is the channel mask (guest x5, recorded
// like every scalar in nvn_commands.c's append). The destination becomes a render target at
// the view's level/layer, as a bound target does; a whole level is filled like ClearColor,
// a rectangle is written texel by texel. Depth/stencil and compressed formats have no
// target here and are logged and skipped.
static void clear_texture(const NvnState *st, const NvnCommand *cmd, const void *payload) {
    (void)st;
    const NvnRegion *dst = payload;
    uint32_t mask = (uint32_t)cmd->x[4] & 15;
    if (!dst->image.address || !mask) return;
    uint32_t format = builder_u32(&dst->image, 0x38);
    uint32_t vw[3];
    memcpy(vw, dst->image.view, sizeof vw);
    if (vw[1] >> 26 & 1) format = vw[2];
    if (format >= 0x32 && format <= 0x36) {
        ONCE(0xa100000000ull | format, "depth/stencil texture clear of format %#x at %#" PRIx64 " unhandled\n", format,
             cmd->pc);
        return;
    }
    const int32_t *r = dst->region;
    uint32_t level = vw[1] & 0xff;
    if (level > 15) level = 0;
    uint32_t bw = builder_u32(&dst->image, 0x28), bh = builder_u32(&dst->image, 0x2c);
    uint32_t lw = bw >> level ? bw >> level : 1, lh = bh >> level ? bh >> level : 1;
    if (r[0] < 0 || r[1] < 0 || r[2] < 0 || r[3] <= 0 || r[4] <= 0 || r[5] <= 0 || (uint32_t)r[0] >= lw ||
        (uint32_t)r[1] >= lh) {
        ONCE(0xa300000000ull | format, "texture clear region %d,%d,%d %dx%dx%d of %ux%u format %#x at %#" PRIx64
             " invalid, skipped\n", r[0], r[1], r[2], r[3], r[4], r[5], lw, lh, format, cmd->pc);
        return;
    }
    uint32_t x0 = (uint32_t)r[0], y0 = (uint32_t)r[1];
    uint32_t w = (uint32_t)r[3] < lw - x0 ? (uint32_t)r[3] : lw - x0;
    uint32_t h = (uint32_t)r[4] < lh - y0 ? (uint32_t)r[4] : lh - y0;
    uint32_t first_layer = vw[0] & 0xffff, view_layers = vw[0] >> 16 & 0xffff;
    uint32_t builder_layers = builder_u32(&dst->image, 0x30);
    uint32_t layers_end = view_layers ? first_layer + view_layers
                                      : builder_layers >= 1 && builder_layers <= 256 ? builder_layers : first_layer + 1;
    uint32_t z0 = first_layer + (uint32_t)r[2], z1 = z0 + (uint32_t)r[5];
    if (w != (uint32_t)r[3] || h != (uint32_t)r[4] || z1 > layers_end) {
        ONCE(0xa400000000ull | format, "texture clear region %d,%d,%d %dx%dx%d of %ux%u format %#x at %#" PRIx64
             " clipped\n", r[0], r[1], r[2], r[3], r[4], r[5], lw, lh, format, cmd->pc);
        if (z1 > layers_end) z1 = layers_end;
    }
    if (z1 <= z0) return;
    // pack reads floats for float/unorm kinds and the same bytes as ints for integer kinds;
    // the format says which.
    float rgba[4] = {0};
    uint32_t ints[4] = {0};
    memcpy(rgba, (const uint8_t *)dst + sizeof *dst, 16);
    memcpy(ints, (const uint8_t *)dst + sizeof *dst, 16);
    for (uint32_t layer = z0; layer < z1; layer++) {
        NvnImage im = dst->image;
        uint32_t word0 = (vw[0] & ~0xffffu) | layer;
        memcpy(im.view, &word0, 4);
        Target *t = target_for(&im, 0, cmd->pc);
        if (!t) return;
        t->stamp = ++g.stamp;
        if (x0 == 0 && y0 == 0 && w == t->width && h == t->height) {
            if (mask != 15) ONCE(0xa200000000ull | mask, "partial texture clear mask %#x, cleared whole\n", mask);
            fill_target(t, rgba, ints);
        } else {
            clear_rect(t, rgba, ints, mask, x0, y0, w, h, cmd->pc);
        }
    }
}

// nvnCommandBufferUpdateUniformBuffer: the recorded bytes written in command order, after the
// draws before it and before the shader caches are read again.
static void update_uniforms(const NvnCommand *cmd, const void *payload) {
    uint64_t va = cmd->x[0] + cmd->x[2], size = cmd->x[3] & ~3ull, avail;
    uint8_t *dst = guest(va, size, &avail);
    if (!dst || avail < size)
        rt_fatal("switch1: GNM: uniform update of %#" PRIx64 " bytes at %#" PRIx64 " is not GPU memory", size, va);
    if (g.tracing && cmd->x[2] <= 0xf0 && cmd->x[2] + size > 0xf0) { // debug
        static int told;
        float v;
        memcpy(&v, (const uint8_t *)payload + (0xf0 - cmd->x[2]), 4);
        if (told++ < 60)
            rt_log("theseus: switch1: GNM: uniform update %#" PRIx64 "+%#" PRIx64 " size %#" PRIx64 ": word 60 %g\n",
                   cmd->x[0], cmd->x[2], size, v);
    }
    if (shadow_on() && !guestwritten_overlap(va, size)) {
        // UBO shadowing: apply the update on the CPU in stream order. Draws read arena
        // snapshots taken at table build, never guest UBO memory, so no drain,
        // WRITE_DATA or invalidate is owed and the GPU cannot race the write.
        // Ranges a dispatch writes keep the in-stream WRITE_DATA path below.
        wait_guest_write(va, size); // prior submitted GPU writes to this range must land first
        memcpy(dst, payload, size);
        shadow_version++;
        g.uniform_updates++;
        return;
    }
    reserve(size + 8192, 0);
    guest_write(va, size); // the GPU writes this guest range in the buffer being built
    { // debug: THESEUS_NVN_GNM_UUPRE=0 drops the pre-write barrier (390/frame of the
      // ~1500 barriers/frame: PS flush stalls). The post-write barrier stays, so
      // following draws still see the new contents; the risk is overwriting a range
      // earlier draws in this buffer are still reading.
        static int uupre = -1;
        if (uupre < 0) { const char *e = getenv("THESEUS_NVN_GNM_UUPRE"); uupre = !(e && *e == '0'); }
        if (uupre && g.need_drain) {
            tsd_stamp('E', 5, 0); // debug: TSDRAW
            drain_barrier(); // WAR only: earlier draws must stop reading before the overwrite
            tsd_stamp('E', 13, 0); // debug
        }
        else if (uupre)
            prof_uu[0]++; // debug: no draw/dispatch since the last drain, nothing new to protect
    }
    for (uint64_t done = 0; done < size;) {
        uint32_t n = (uint32_t)((size - done) / 4 < 2048 ? (size - done) / 4 : 2048);
        uint64_t a = (uint64_t)(uintptr_t)(dst + done);
        uint32_t head[] = {PM4(0x37 /* WRITE_DATA */, n + 2), 5u << 8 /* memory */ | 1u << 20 /* confirm */,
                           (uint32_t)a, (uint32_t)(a >> 32)};
        emit(head, 4);
        emit((const uint32_t *)((const uint8_t *)payload + done), n);
        done += 4ull * n;
    }
    g.need_inv = 1; // confirmed WRITE_DATA has landed (CP order); the shader-cache invalidate is deferred to the next draw/dispatch (back-to-back updates share one)
    g.uniform_updates++;
}

// A compute launch. Its storage writes go to guest memory, flushed before later work reads it.
static void dispatch(const NvnState *st, const NvnCommand *cmd) {
    uint32_t grid[3] = {(uint32_t)cmd->x[0], (uint32_t)cmd->x[1], (uint32_t)cmd->x[2]};
    if (!grid[0] || !grid[1] || !grid[2]) return;
    uint64_t pool;
    uint64_t code = nvn_compute_stage(&st->program, &pool, cmd->pc);
    Stage *s = compute_for(code, pool, st->program.local_size, (st->program.shared_size + 15) & ~15u);
    if (!s->ok) {
        g.skipped_compute++;
        return;
    }
    { // RE: the compute bindings behind constant buffer 0's descriptors.
        static uint64_t told[16]; static int ntold;
        int known = 0;
        for (int i = 0; i < ntold; i++) known |= told[i] == s->info.hash;
        if (!known && ntold < 16) {
            told[ntold++] = s->info.hash;
            rt_log("theseus: switch1: GNM: RE dispatch %016" PRIx64 " grid %ux%ux%u cbufs %#x\n", s->info.hash, grid[0], grid[1], grid[2],
                   s->info.cbufs);
            for (int i = 0; i < NVN_UNIFORMS; i++)
                if (st->uniform[5][i].address)
                    rt_log("theseus: switch1: GNM: RE  uniform %d %#" PRIx64 " +%#" PRIx64 "\n", i, st->uniform[5][i].address, st->uniform[5][i].size);
            for (int i = 0; i < NVN_STORAGE; i++)
                if (st->storage[5][i].address)
                    rt_log("theseus: switch1: GNM: RE  storage %d %#" PRIx64 " +%#" PRIx64 "\n", i, st->storage[5][i].address, st->storage[5][i].size);
            for (int i = 0; i < NVN_TEXTURES; i++)
                if (st->texture[5][i]) rt_log("theseus: switch1: GNM: RE  texture %d %#" PRIx64 "\n", i, st->texture[5][i]);
        }
    }
    reserve(DCB_DRAW_RESERVE, 2ull * (STORAGE_BINDING + NVN_STORAGE) * BINDING + 2 * 0x10000);
    gpu_maps_read(1);
    uint32_t table = table_for(s, 5, st);
    gpu_maps_read(0);
    // A writing launch's storage buffers are guest ranges the GPU writes in this buffer.
    for (uint32_t j = 0; j < s->info.storage; j++) {
        NvnRange r;
        if (descriptor_range(s, s->info.storage_offset[j], 5, st, &r)) guest_write(r.address, r.size);
    }
    tsd_stamp('E', 2, 0); // debug: TSDRAW
    if (g.need_drain) drain_barrier();
    tsd_stamp('E', 10, 0); // debug
    sceGnmDrawCmdSetCsShader(&g.cmd, &s->cs);
    if (!user_data(s, REG_USER_DATA_CS_0, 0, table, NULL, NULL, 0, 0)) {
        g.skipped_compute++;
        return;
    }
    if (g.need_inv) { tsd_stamp('E', 6, 0); inv_barrier(); tsd_stamp('E', 14, 0); g.need_inv = 0; prof_uu[1]++; } // debug
    sceGnmDrawCmdDispatchDirect(&g.cmd, grid[0], grid[1], grid[2], 0);
    tsd_stamp('E', 2, grid[0] * grid[1] * grid[2]); // debug: TSDRAW post-dispatch
    drain_barrier();
    inv_barrier();
    g.need_inv = 0; // CS storage writes published (TC_WB|TCL1|TC|K$), no CB/DB wait
    g.dispatches++;
}

static void other(void *user, const NvnState *st, const NvnCommand *cmd, const void *payload) {
    (void)user;
    uint64_t pt0 = PROF_T(); // debug
    prof_nother++; // debug
    switch (cmd->code) {
    case NVN_UpdateUniformBuffer: update_uniforms(cmd, payload); prof_tgen++; prof_seg[5] += PROF_T() - pt0; return; // debug
    case NVN_ClearColor: case NVN_ClearColori: case NVN_ClearColorui: clear_color(st, cmd, payload); prof_tgen++; break; // debug
    case NVN_ClearDepthStencil: clear_depth(st, cmd); prof_tgen++; break; // debug
    case NVN_ClearTexture: clear_texture(st, cmd, payload); prof_tgen++; break; // debug
    case NVN_CopyTextureToTexture: copy_texture(payload, cmd->pc); prof_tgen++; break; // debug
    // In-buffer syncs are not tracked: only QueueFenceSync records a serial for SyncWait
    // (stream order still holds within and across buffers). Before pipelining the
    // synchronous flush covered these too; titles are expected to fence through the queue.
    case NVN_WaitSync: case NVN_FenceSync:
        ONCE(0xb100000000ull | cmd->code, "%s in a command buffer at %#" PRIx64 " ignored (queue fences only)\n",
             nvn_command_name(cmd->code), cmd->pc);
        break;
    case NVN_Gap: { // debug: the trace-only count walk used to warn here; keep the warning in the visitor
        static int warned;
        if (!warned) {
            warned = 1;
            const NvnGap *gap = payload;
            rt_log("switch1: NVN recording incomplete before %s at %#" PRIx64
                   " (command %#" PRIx64 " -> %#" PRIx64 ", control %#" PRIx64 " -> %#" PRIx64
                   "). Maxwell still renders.\n", nvn_command_name(gap->next), cmd->pc,
                   gap->before.command, gap->after.command, gap->before.control, gap->after.control);
        }
        break;
    }
    case NVN_ReportCounter: { // as in the null backend: a plausible timestamp / data value at the counter address
        uint32_t type = (uint32_t)cmd->x[0];
        uint64_t ticks = pal_now_ns() * 12 / 625;
        uint64_t data[2] = {type == 0 ? ticks : 1u << 20, ticks};
        gpu_maps_read(1);
        memcpy(gpu_translate(cmd->x[1], sizeof data), data, sizeof data);
        gpu_maps_read(0);
        break;
    }
    // Nothing to do with work already ordered, or for state kept elsewhere.
    case NVN_Barrier: case NVN_SetTiledCacheAction: case NVN_SetTiledCacheTileSize: case NVN_DiscardColor:
    case NVN_DiscardDepthStencil: case NVN_SetShaderScratchMemory: case NVN_ReportValue:
    case NVN_ResetCounter: case NVN_SignalEvent:
    case NVN_SetCopyRowStride: case NVN_SetCopyImageStride:
    case NVN_SetConservativeRasterEnable: case NVN_SaveZCullData: case NVN_RestoreZCullData:
        break;
    case NVN_DispatchCompute: dispatch(st, cmd); prof_tgen++; break; // debug
    default: ONCE(0xb00000000ull | cmd->code, "%s unhandled (first at %#" PRIx64 ")\n", nvn_command_name(cmd->code), cmd->pc);
    }
    prof_seg[6] += PROF_T() - pt0; // debug: other commands
}

// ---- Present --------------------------------------------------------------------------------

// Rows y0..y0+rows of a color target from column x0 copied to a display buffer, unscaled;
// `reversed` takes them bottom row first.
static void show(const Target *src, uint32_t buffer, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, int reversed) {
    if (x0 >= src->width || y0 >= src->height) return;
    if (w > src->width - x0) w = src->width - x0;
    if (h > src->height - y0) h = src->height - y0;
    uint32_t rows = h < g.out.height ? h : g.out.height;
    uint32_t bytes = 4 * (w < g.out.width ? w : g.out.width);
    uint64_t src_pitch = 4ull * sceGnmRtGetPitch(&src->rt), dst_pitch = 4ull * g.out.pitch;
    uint8_t *dst = sceGnmVideoOutGetBuffer(&g.out, buffer);
    reserve(rows * 32 + 8192, 0);
    sceGnmDrawCmdWaitUntilSafeForRendering(&g.cmd, (int32_t)g.out.handle, buffer);
    flush_barrier();
    if (!reversed && !x0 && bytes == src_pitch && bytes == dst_pitch) {
        // The whole copy is contiguous in both surfaces: one DMA copy instead of a
        // packet per row (CopyMemory chunks at 2 MiB internally).
        if (!sceGnmDrawCmdCopyMemory(&g.cmd, (uint64_t)(uintptr_t)dst,
                                     (uint64_t)(uintptr_t)(src->base + (uint64_t)y0 * src_pitch), (uint32_t)(rows * bytes)))
            rt_fatal("switch1: GNM: display copy does not fit its command buffer");
        flush_barrier();
        return;
    }
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t from = y0 + (reversed ? h - 1 - r : r);
        if (!sceGnmDrawCmdCopyMemory(&g.cmd, (uint64_t)(uintptr_t)(dst + r * dst_pitch),
                                     (uint64_t)(uintptr_t)(src->base + from * src_pitch + 4ull * x0), bytes))
            rt_fatal("switch1: GNM: display copy does not fit its command buffer");
    }
    flush_barrier();
}

// THESEUS_NVN_GNM_PEEK: the color target drawn most this frame is shown instead.
static void peek(uint32_t buffer) {
    Target *best = NULL;
    for (int i = 0; i < TARGETS; i++) {
        Target *t = &g.targets[i];
        if (t->texture && !t->depth_target && t->display < 0 && t->fmt.bytes == 4 && t->draws &&
            (!best || t->draws > best->draws))
            best = t;
    }
    if (!best) return;
    if (first_time(0xc00000000ull ^ best->texture))
        rt_log("theseus: switch1: GNM: peeking at %#" PRIx64 " (%ux%u, %u draws)\n", best->texture, best->width,
               best->height, best->draws);
    // Offscreen targets are drawn bottom row first.
    show(best, buffer, 0, 0, best->width, best->height, 1);
}

// The presented window texture's target, else the display target drawn this frame, else the
// one shown last: a frame never shows an unwritten video-out buffer.
static void show_display(int32_t slot, uint32_t buffer, const int32_t crop[4]) {
    static const Target *last;
    const Target *pick = NULL;
    for (int i = 0; i < TARGETS && !pick; i++) {
        Target *t = &g.targets[i];
        if (t->texture && t->display == slot && t->draws) pick = t;
    }
    for (int i = 0; i < TARGETS && !pick; i++) {
        Target *t = &g.targets[i];
        if (t->texture && t->display >= 0 && t->draws) {
            pick = t;
            ONCE(0xe00000000ull | (uint32_t)slot, "present of window slot %d drew to slot %d's texture\n", slot,
                 t->display);
        }
    }
    if (!pick) pick = last;
    if (!pick) return;
    last = pick;
    if (crop[2] > 0 && crop[3] > 0)
        show(pick, buffer, (uint32_t)crop[0], (uint32_t)crop[1], (uint32_t)crop[2], (uint32_t)crop[3], 0);
    else
        show(pick, buffer, 0, 0, pick->width, pick->height, 0);
}


// THESEUS_NVN_GNM_DUMP=<frame>: every target drawn in that frame saved as a PNG (debugging).
static float half_float(uint32_t h) { // integer conversion (ldexpf per component cost 1.4 s/frame in the copy blit, g-la6)
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t e = h >> 10 & 31, m = h & 1023;
    uint32_t bits;
    if (!e) {
        if (!m) return h & 0x8000 ? -0.0f : 0.0f;
        e = 1;
        while (!(m & 0x400)) m <<= 1, e--;
        bits = sign | ((e + 112) << 23) | ((m & 0x3ff) << 13);
    } else if (e == 31)
        bits = sign | 0x7f800000u | (m << 13); // inf/nan
    else
        bits = sign | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float small_float(uint32_t v, uint32_t mbits) { // unsigned 11/10-bit floats: 5-bit exponent
    uint32_t e = v >> mbits & 31, m = v & ((1u << mbits) - 1);
    return e ? ldexpf((float)(m | 1u << mbits), (int)e - 15 - (int)mbits) : ldexpf((float)m, -14 - (int)mbits);
}

static uint8_t tone(float v) {
    if (!(v > 0)) return 0;
    return (uint8_t)(255.f * v / (1.f + v));
}

static void dump_target(const Target *t, uint32_t index) {
    GpaTextureInfo info;
    if (t->depth_target) {
        if (t->zbits == 24) return;
        memset(&info, 0, sizeof info);
        info.type = GNM_TEXTURE_2D;
        info.fmt = t->zbits == 16 ? GNM_FMT_R16_UNORM : GNM_FMT_R32_FLOAT;
        info.width = info.pitch = sceGnmDrtGetPaddedWidth(&t->drt);
        info.height = (t->height + 7) & ~7u;
        info.depth = info.numfrags = info.nummips = info.numslices = 1;
        info.tm = (GnmTileMode)t->drt.zinfo.tilemodeindex;
        info.mingpumode = GNM_GPU_BASE;
    } else {
        info = sceGnmRtBuildInfo(&t->rt);
    }
    uint32_t bits = sceGnmDfGetTotalBitsPerElement(info.fmt);
    GpaTilingParams tp;
    GpaSurfaceContext ctx;
    if (sceGpaTpInit(&tp, &info, 0, 0) != GPA_ERR_OK || sceGpaInitSurfaceContext(&ctx, t->size, &tp) != GPA_ERR_OK) {
        rt_log("theseus: switch1: GNM: dump of target %#" PRIx64 " failed\n", t->texture);
        return;
    }
    uint32_t w = t->width, h = t->height;
    uint8_t *px = malloc((size_t)w * h * 4);
    float *f = malloc((size_t)w * h * sizeof(float));
    if (!px || !f) rt_fatal("switch1: GNM: no memory for a dump");
    int scalar = t->depth_target || t->format == 0xa || bits == 16 || bits == 8;
    float lo = INFINITY, hi = -INFINITY;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            uint64_t off, bit;
            if (sceGpaComputeSurfaceCoord(&off, &bit, &ctx, x, y, 0, 0) != GPA_ERR_OK || off + 8 > t->size) {
                off = 0;
            }
            const uint8_t *e = t->base + off;
            uint8_t *o = px + ((size_t)y * w + x) * 4;
            uint32_t v32;
            memcpy(&v32, e, 4);
            o[3] = 255;
            if (scalar) {
                float v = bits == 8 ? e[0] / 255.f : bits == 16 ? (t->format == 0x5 ? half_float(v32 & 0xffff) : (v32 & 0xffff) / 65535.f) : 0;
                if (bits == 32) memcpy(&v, e, 4);
                f[(size_t)y * w + x] = v;
                if (v == v && fabsf(v) < 1e30f) lo = v < lo ? v : lo, hi = v > hi ? v : hi;
            } else if (t->format == 0x3f) { // R11G11B10F
                o[0] = tone(small_float(v32 & 0x7ff, 6)), o[1] = tone(small_float(v32 >> 11 & 0x7ff, 6));
                o[2] = tone(small_float(v32 >> 22, 5));
            } else if (bits == 64) { // RGBA16F
                uint32_t hiw;
                memcpy(&hiw, e + 4, 4);
                o[0] = tone(half_float(v32 & 0xffff)), o[1] = tone(half_float(v32 >> 16)), o[2] = tone(half_float(hiw & 0xffff));
            } else if (t->format == 0x3d) { // RGB10A2
                o[0] = (uint8_t)((v32 & 1023) >> 2), o[1] = (uint8_t)((v32 >> 10 & 1023) >> 2), o[2] = (uint8_t)((v32 >> 20 & 1023) >> 2);
            } else {
                memcpy(o, e, 3);
            }
        }
    if (scalar)
        for (size_t i = 0; i < (size_t)w * h; i++) {
            float v = f[i];
            uint8_t g8 = hi > lo && v == v ? (uint8_t)(255.f * ((v < lo ? lo : v > hi ? hi : v) - lo) / (hi - lo)) : 0;
            px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = g8, px[i * 4 + 3] = 255;
        }
    if (t->format == 0x3f && w * h <= 16) { // debug: a small table's every value
        char line[16 * 40 + 1];
        size_t at = 0;
        for (uint32_t x = 0; x < w * h; x++) {
            uint64_t off, bit;
            uint32_t v32;
            if (sceGpaComputeSurfaceCoord(&off, &bit, &ctx, x % w, x / w, 0, 0) != GPA_ERR_OK) off = 0;
            memcpy(&v32, t->base + off, 4);
            at += (size_t)snprintf(line + at, sizeof line - at, " (%.4f %.4f %.4f)", small_float(v32 & 0x7ff, 6),
                                   small_float(v32 >> 11 & 0x7ff, 6), small_float(v32 >> 22, 5));
        }
        rt_log("theseus: switch1: GNM: values of target %#" PRIx64 ":%s\n", t->texture, line);
    }
    char name[96];
    snprintf(name, sizeof name, "t%03u-%s%04x-%ux%u-f%02x-l%u.png", index, t->depth_target ? "z" : "c",
             (unsigned)(t->texture & 0xffff), w, h, t->format, t->level);
    rt_log("theseus: switch1: GNM: dump %s: target %#" PRIx64 " %u draws, range %g..%g\n", name, t->texture, t->draws,
           scalar ? lo : 0, scalar ? hi : 0);
    switch1_dump(name, px, w, h, w * 4);
    free(px);
    free(f);
}

static void dump_frame(void) {
    static long at = -2;
    static uint64_t start;
    if (at == -2) {
        const char *e = getenv("THESEUS_NVN_GNM_DUMP"); // seconds after the first present
        at = e && *e ? atol(e) : -1;
        start = pal_now_ns();
    }
    if (at < 0 || pal_now_ns() - start < (uint64_t)at * 1000000000ull) return;
    if (!g.tracing) { // trace this frame's passes, then dump what they drew
        g.tracing = 1;
        return;
    }
    g.tracing = 0, at = -1;
    gpu_idle(); // the dumps read target memory on the CPU
    uint32_t n = 0;
    for (int i = 0; i < TARGETS; i++)
        if (g.targets[i].texture && g.targets[i].draws) {
            rt_log("theseus: switch1: GNM: dumping target %u (%#" PRIx64 " %ux%u format %#x%s)\n", n,
                   g.targets[i].texture, g.targets[i].width, g.targets[i].height, g.targets[i].format,
                   g.targets[i].depth_target ? " depth" : "");
            dump_target(&g.targets[i], n++);
        }
    // Debug: cube chains not drawn this frame too.
    n = 700;
    for (int i = 0; i < TARGETS; i++) {
        const Target *t = &g.targets[i];
        if (t->texture && !t->draws && t->chain && t->chain->layers == 6 && t->format == 0x3f) {
            rt_log("theseus: switch1: GNM: dumping cube target %u (%#" PRIx64 " %ux%u level %u layer %u of chain %p)\n", n,
                   t->texture, t->width, t->height, t->level, t->layer, (void *)t->chain->block);
            dump_target(t, n++);
        }
    }
}

// THESEUS_NVN_GNM_PROBE: samples of each target drawn this frame, read back after the frame.
static void probe(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("THESEUS_NVN_GNM_PROBE");
        on = e && *e && *e != '0';
    }
    if (!on || (g.frame != 300 && g.frame % 1200)) return;
    gpu_idle(); // the probe reads target memory on the CPU
    for (int i = 0; i < TARGETS; i++) {
        Target *t = &g.targets[i];
        if (!t->texture || !t->draws) continue;
        const volatile uint32_t *w = (const volatile uint32_t *)t->base;
        uint64_t words = (t->stencil_offset ? t->stencil_offset : t->size) / 4;
        uint32_t nonzero = 0, first = 0, last = 0, samples = 4096;
        for (uint32_t k = 0; k < samples; k++) {
            uint32_t v = w[words * k / samples];
            if (v) {
                if (!nonzero++) first = v;
                last = v;
            }
        }
        rt_log("theseus: switch1: GNM probe: frame %" PRIu64 " %s %#" PRIx64 " %ux%u format %#x%s: %u draws, %u of %u"
               " samples nonzero (%08x .. %08x)\n", g.frame, t->depth_target ? "depth" : "color", t->texture,
               t->width, t->height, t->format, t->display >= 0 ? " (display)" : "", t->draws, nonzero, samples, first,
               last);
    }
}

static void present(const NvnOp *op) {
    int32_t buffer = nvn_window_slot(nvn_window_texture(op->target, op->slot));
    if (buffer < 0 || buffer >= DISPLAY_BUFFERS) {
        ONCE(0xd00000000ull | (uint32_t)op->slot, "present of window slot %d not shown\n", op->slot);
        flush();
        return;
    }
    int32_t crop[4];
    nvn_window_crop(op->target, crop);
    static int32_t last_crop[4];
    if (memcmp(crop, last_crop, sizeof crop)) {
        rt_log("theseus: switch1: GNM: window crop %d,%d %dx%d at present %" PRIu64 "\n", crop[0], crop[1], crop[2],
               crop[3], g.frame);
        memcpy(last_crop, crop, sizeof crop);
    }
    if (!g.out_open) {
        // Titles set the crop after their first presents: wait for it a while. Wall time,
        // not presents: a title presenting at 1 fps (a title under the CPU blit) would
        // otherwise wait out the whole run unshown (600 presents = 10 s at 60 fps).
        static uint64_t first_ns;
        uint32_t w = DISPLAY_W, h = DISPLAY_H;
        if (crop[2] > 0 && crop[3] > 0) w = (uint32_t)crop[2], h = (uint32_t)crop[3];
        else {
            if (!first_ns) first_ns = pal_now_ns();
            if (pal_now_ns() - first_ns < 10000000000ull) {
                flush();
                return;
            }
        }
        open_video_out(w, h);
    }
    // Video-out buffers rotate on their own: the window's slots need not alternate.
    static uint32_t flip;
    int32_t slot = buffer;
    buffer = (int32_t)(flip++ % DISPLAY_BUFFERS);
    if (g.peek) peek((uint32_t)buffer);
    else show_display(slot, (uint32_t)buffer, crop);
    flush(); // submits the display copy; the flip waits for its serial in the worker
    uint64_t copy_serial = g.serial;
    dump_frame(); // waits for the GPU itself before reading targets
    if (switch1_shot_due()) {
        rt_log("theseus: switch1: GNM: shot at frame %" PRIu64 " variant %u\n", g.frame, (unsigned)(g.frame / 150 % 6)); // debug
        gpu_idle(); // the shot reads the video-out buffer on the CPU
        switch1_shot(sceGnmVideoOutGetBuffer(&g.out, (uint32_t)buffer), g.out.width, g.out.height, 4 * g.out.pitch);
    }
    g.frame++;
    probe(); // waits for the GPU itself before reading targets
    if (g.sync)
        submit_flip(buffer, (int64_t)g.frame);
    else
        queue_flip(buffer, copy_serial, (int64_t)g.frame);
    if (g.frame % 300 == 0)
        rt_log("theseus: switch1: GNM: frame %" PRIu64 ": %" PRIu64 " draws, skipped %" PRIu64 " (no binary) %" PRIu64
               " (target) %" PRIu64 " (other), %" PRIu64 " dispatches (%" PRIu64 " skipped), %" PRIu64 " clears, %" PRIu64 " submits, arena %" PRIu64
               " KiB, heap %" PRIu64 " KiB, %" PRIu64 " uniform updates, %" PRIu64 " textures decoded (%" PRIu64
               " MiB, %" PRIu64 " again), %" PRIu64 " sample targets\n",
               g.frame, g.draws, g.skipped_miss, g.skipped_target, g.skipped_other, g.dispatches, g.skipped_compute, g.clears, g.flushes,
               g.arena_used >> 10, g.heap_used >> 10, g.uniform_updates, g.textures_decoded, g.texture_bytes >> 20,
               g.textures_redecoded, g.textures_aliased);
    for (int i = 0; i < TARGETS; i++) g.targets[i].draws = 0;
}

void nvn_gnm_consume(const NvnOp *op) {
    { static int draws = -1; if (draws < 0) draws = getenv("THESEUS_NVN_DRAWS") != NULL; if (draws) nvn_draws_check(op); } // debug: was nvn_null_consume; its ReportCounter walk is folded into other()
    // Queues on several threads submit and present; the GPU and the display are one.
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!g.open) open_display();
    switch (op->action) {
    case SUBMIT: {
        if (!op->logs) break;
        uint32_t q = 0;
        while (q < QUEUES && g.queue[q] && g.queue[q] != op->queue) q++;
        if (q == QUEUES) rt_fatal("switch1: GNM: more than %d queues", QUEUES);
        if (!g.queue[q]) {
            g.queue[q] = op->queue;
            nvn_tracker_reset(&g.tracker[q]);
            g.tracker[q].draw = draw;
            g.tracker[q].other = other;
        }
        uint64_t prof_w0 = pal_now_ns(); // debug
        for (int32_t i = 0; i < op->count; i++) nvn_walk(op->logs[i], nvn_track, &g.tracker[q]);
        prof_walk_ns += pal_now_ns() - prof_w0; // debug
        flush(); // submits without waiting; only begin() waits, for the slot it reuses
        break;
    }
    case FENCE:
        // Record what the sync will wait for and return at once: the guest is told it
        // signaled only when it waits on the sync (nvn_gnm_fence_wait from SyncWait).
        flush();
        fence_record(op->target, op->generation, g.serial);
        break;
    case WAIT:
        wait_label(fence_lookup(op->target, op->generation));
        break;
    case FLUSH:
        flush(); // pushes the open buffer to the GPU; not a completion
        break;
    case FINISH:
        gpu_idle();
        break;
    case PRESENT: { // debug
        uint64_t prof_p0 = pal_now_ns(); // debug
        present(op); // debug
        if (tsd_frame && !tsd_done) { // debug: TSDRAW capture window (present to present)
            if (!tsd_started && g.frame >= tsd_frame) {
                tsd_started = 1, tsd_on = 1, tsd_n = 0;
                reserve(8192, 0);
                tsd_stamp('E', 0, 0); // debug: capture start
            } else if (tsd_started == 1) {
                tsd_on = 0, tsd_started = 2, tsd_done = 1;
                gpu_idle();
                tsd_analyse();
            }
        }
        { // debug: once a frame, not per submit
            uint64_t prof_d0 = pal_now_ns(); // debug
            int32_t r = sceGnmSubmitDone(); // debug
            if (r) rt_fatal("switch1: GNM: submit done failed (%#x)", (unsigned)r); // debug
            prof_done_ns += pal_now_ns() - prof_d0; // debug
        } // debug
        prof_present_ns += pal_now_ns() - prof_p0; // debug
        if (g.frame % 100 == 0) { // debug
            uint64_t now = pal_now_ns(), span = prof_last ? now - prof_last : 0; // debug
            rt_log("theseus: switch1: GNM: prof 100 frames to %" PRIu64 ": span %" PRIu64 " ms, walk %" PRIu64 " ms (incl. waits), gpu wait %" PRIu64 " ms, present %" PRIu64 " ms, dcb %" PRIu64 " KiB\n", g.frame, span / 1000000, prof_walk_ns / 1000000, prof_wait_ns / 1000000, prof_present_ns / 1000000, prof_dcb_bytes >> 10); // debug
            { uint64_t dn, on; nvn_ops_prof(&dn, &on); rt_log("theseus: switch1: GNM: prof drain %" PRIu64 " ms, outside %" PRIu64 " ms\n", dn / 1000000, on / 1000000); } // debug
            rt_log("theseus: switch1: GNM: prof ticks/1e6: progs+targets %" PRIu64 " fetch %" PRIu64 " dbg %" PRIu64 " tables %" PRIu64 " state %" PRIu64 " uniforms %" PRIu64 " other %" PRIu64 ", %" PRIu64 " draws %" PRIu64 " others\n", prof_seg[0] / 1000000, prof_seg[1] / 1000000, prof_seg[2] / 1000000, prof_seg[3] / 1000000, prof_seg[4] / 1000000, prof_seg[5] / 1000000, prof_seg[6] / 1000000, prof_ndraw, prof_nother); // debug
            rt_log("theseus: switch1: GNM: prof sub ticks/1e6: stages %" PRIu64 " to targets %" PRIu64 " attribs %" PRIu64 " stage_for %" PRIu64 "\n", prof_sub[0] / 1000000, prof_sub[1] / 1000000, prof_sub[2] / 1000000, prof_sub[3] / 1000000); // debug
            rt_log("theseus: switch1: GNM: prof submit %" PRIu64 " ms, submit-done %" PRIu64 " ms, label waits %" PRIu64 " ms, barriers %" PRIu64 "\n", prof_submit_ns / 1000000, prof_done_ns / 1000000, prof_label_ns2 / 1000000, g.flushed - prof_barriers_last); // debug
            prof_barriers_last = g.flushed; // debug
            rt_log("theseus: switch1: GNM: prof tabmemo vs hit %" PRIu64 " miss %" PRIu64 ", ps hit %" PRIu64 " miss %" PRIu64 " of %" PRIu64 " draws\n", prof_tab[0], prof_tab[2], prof_tab[1], prof_tab[3], prof_ndraw); // debug
            rt_log("theseus: switch1: GNM: prof tabtime/1e6: key %" PRIu64 " hdr+sig %" PRIu64 " build %" PRIu64 " replay %" PRIu64 ", fail hdr %" PRIu64 " key %" PRIu64 " stamp %" PRIu64 " alias %" PRIu64 "\n", prof_tabtime[0] / 1000000, prof_tabtime[1] / 1000000, prof_tabtime[2] / 1000000, prof_tabtime[3] / 1000000, prof_tabfail[0], prof_tabfail[1], prof_tabfail[2], prof_tabfail[3]); // debug
            memset(prof_tab, 0, sizeof prof_tab), memset(prof_tabtime, 0, sizeof prof_tabtime), memset(prof_tabfail, 0, sizeof prof_tabfail); // debug
            rt_log("theseus: switch1: GNM: prof c0 %" PRIu64 " KiB/100f in %" PRIu64 " builds\n", prof_c0 >> 10, prof_c0n); // debug
            prof_c0 = prof_c0n = 0; // debug
            rt_log("theseus: switch1: GNM: prof tf/1e6: memset %" PRIu64 " cbufs %" PRIu64 " textures %" PRIu64 " storage %" PRIu64 "\n", prof_tf[0] / 1000000, prof_tf[1] / 1000000, prof_tf[2] / 1000000, prof_tf[3] / 1000000); // debug
            memset(prof_tf, 0, sizeof prof_tf); // debug
            rt_log("theseus: switch1: GNM: prof vtabmemo hit %" PRIu64 " miss %" PRIu64 "\n", prof_vtab[0], prof_vtab[1]); // debug
            memset(prof_vtab, 0, sizeof prof_vtab); // debug
            rt_log("theseus: switch1: GNM: prof td/1e6: handle %" PRIu64 " texture_for %" PRIu64 " sampler %" PRIu64 " calls %" PRIu64 "\n", prof_td[0] / 1000000, prof_td[1] / 1000000, prof_td[2] / 1000000, prof_tdcalls); // debug
            memset(prof_td, 0, sizeof prof_td), prof_tdcalls = 0; // debug
            rt_log("theseus: switch1: GNM: prof tf2/1e6: entry %" PRIu64 " fit %" PRIu64 " print %" PRIu64 ", calls %" PRIu64 " newer %" PRIu64 " resolves %" PRIu64 " early %" PRIu64 " rechecks %" PRIu64 "\n", prof_tf2[0] / 1000000, prof_tf2[1] / 1000000, prof_tf2[2] / 1000000, prof_tf2[4], prof_tf2[5], prof_tf2[6], prof_tf2[7], prof_tf2[3]); // debug
            memset(prof_tf2, 0, sizeof prof_tf2); // debug
            rt_log("theseus: switch1: GNM: prof pool_entry hit %" PRIu64 " miss %" PRIu64 "\n", prof_pe[0], prof_pe[1]); // debug
            memset(prof_pe, 0, sizeof prof_pe); // debug
            rt_log("theseus: switch1: GNM: prof uu predrain-skip %" PRIu64 " inv-emitted %" PRIu64 "\n", prof_uu[0], prof_uu[1]); // debug
            memset(prof_uu, 0, sizeof prof_uu); // debug
            rt_log("theseus: switch1: GNM: prof prog/attrib memo hits %" PRIu64 " %" PRIu64 "\n", prof_pm[0], prof_pm[1]); // debug
            memset(prof_pm, 0, sizeof prof_pm); // debug
            rt_log("theseus: switch1: GNM: prof userdata skip %" PRIu64 " emit %" PRIu64 "\n", prof_ud[0], prof_ud[1]); // debug
            memset(prof_ud, 0, sizeof prof_ud); // debug
            rt_log("theseus: switch1: GNM: prof verts %" PRIu64 "\n", prof_verts); // debug
            prof_verts = 0; // debug
            rt_log("theseus: switch1: GNM: prof st/1e6: indices %" PRIu64 " shaders+ud %" PRIu64 " fixed %" PRIu64 " drawcalls %" PRIu64 "\n", prof_st[0] / 1000000, prof_st[1] / 1000000, prof_st[2] / 1000000, prof_st[3] / 1000000); // debug
            memset(prof_st, 0, sizeof prof_st); // debug
            if (g.tsclock) { // debug: chunk periods from GPU clocks, calibrated by slope vs CPU time
                static uint64_t cal_tick, cal_cpu; // debug
                uint64_t done = *g.label, lo = done > 255 ? done - 255 : 1, sum = 0, mn = UINT64_MAX, mx = 0;
                int n = 0;
                for (uint64_t s = lo + 1; s <= done; s++) {
                    uint64_t a = g.tsclock[(s - 1) & 255], b = g.tsclock[s & 255];
                    if (a && b && b >= a) {
                        uint64_t d = b - a;
                        sum += d, n++;
                        if (d < mn) mn = d;
                        if (d > mx) mx = d;
                    }
                }
                uint64_t hz = 0, tick = done ? g.tsclock[done & 255] : 0, cpu = pal_now_ns();
                if (cal_tick && tick > cal_tick && cpu > cal_cpu)
                    hz = (tick - cal_tick) * 1000000000ull / (cpu - cal_cpu);
                cal_tick = tick, cal_cpu = cpu;
                rt_log("theseus: switch1: GNM: prof gpuclk chunks %d avg period %" PRIu64 " us min %" PRIu64 " max %" PRIu64 " ticks hz %" PRIu64 "\n",
                       n, n && hz ? sum * 1000000 / n / hz : 0, n && hz ? mn * 1000000 / hz : 0,
                       n && hz ? mx * 1000000 / hz : 0, hz); // debug
            }
            rt_log("theseus: switch1: GNM: prof fence misses %" PRIu64 "\n", fence_misses); // debug
            for (int i = 0; i < 4096; i++) if (prof_bsite[i]) rt_log("theseus: switch1: GNM: prof barrier site %d: %" PRIu64 "\n", i, prof_bsite[i]); // debug
            memset(prof_bsite, 0, sizeof prof_bsite); // debug
            for (int i = 0; i < 4096; i++) if (prof_site_n[i]) rt_log("theseus: switch1: GNM: prof wait site %d: %" PRIu64 " ms, %" PRIu64 " waits\n", i, prof_site_ns[i] / 1000000, prof_site_n[i]); // debug
            memset(prof_site_ns, 0, sizeof prof_site_ns), memset(prof_site_n, 0, sizeof prof_site_n); // debug
            prof_submit_ns = prof_done_ns = prof_label_ns2 = 0; // debug
            memset(prof_sub, 0, sizeof prof_sub); // debug
            memset(prof_seg, 0, sizeof prof_seg), prof_ndraw = prof_nother = 0; // debug
            prof_last = now, prof_walk_ns = prof_wait_ns = prof_present_ns = prof_dcb_bytes = 0; // debug
        } // debug
        break; // debug
    } // debug
    default: break;
    }
    pthread_mutex_unlock(&lock);
}
#else
#include "nvn.h"
#include "theseus/rt.h"

void nvn_gnm_consume(const NvnOp *op) {
    (void)op;
    rt_fatal("switch1: THESEUS_NVN_REPLACE=gnm needs a build with opengnm (THESEUS_PS4_VULKAN)");
}

void nvn_gnm_fence_wait(uint64_t sync, uint64_t generation) {
    (void)sync;
    (void)generation;
    rt_fatal("switch1: THESEUS_NVN_REPLACE=gnm needs a build with opengnm (THESEUS_PS4_VULKAN)");
}

int nvn_gnm_fence_signaled(uint64_t sync, uint64_t generation) {
    (void)sync;
    (void)generation;
    return 1;
}
#endif
