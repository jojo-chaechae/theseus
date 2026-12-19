// NVN queue draw state from command logs (nvn_draw.h). Operands follow the recording ABI in
// README.md: x[0] is guest x1, s[] the floating arguments from s0.
#include "nvn_draw.h"
#include "horizon.h"
#include "theseus/rt.h"

#include <inttypes.h>
#include <pthread.h>
#include <string.h>

// Driver defaults from the state objects' SetDefaults.
void nvn_tracker_reset(NvnTracker *t) {
    NvnState *s = &t->state;
    memset(s, 0, sizeof *s);
    for (uint32_t i = 0; i < NVN_TARGETS; i++) s->blend[i] = 0x01020102110c0000ull | i;
    s->depth_stencil = 0x1118111800000022ull;
    s->color = 0x08030000;
    s->channel_mask = 0xffffffff;
    s->polygon = 0x14;
    s->multisample[0] = 5;
    for (uint32_t i = 0; i < NVN_VIEWPORTS; i++) s->depth_range[i][1] = 1;
    s->stencil_value_mask[0] = s->stencil_value_mask[1] = 0xff;
    s->stencil_mask[0] = s->stencil_mask[1] = 0xff;
    s->line_width = s->point_size = 1;
    s->depth_bounds[1] = 1;
}

static void range(const NvnCommand *cmd, uint32_t first, uint32_t count, uint32_t limit) {
    if (first > limit || count > limit - first)
        rt_fatal("switch1: %s binds %u from %u past %u at %#" PRIx64, nvn_command_name(cmd->code), count, first,
                 limit, cmd->pc);
}

static uint32_t stage(const NvnCommand *cmd) {
    uint32_t s = (uint32_t)cmd->x[0];
    if (s >= NVN_STAGES) rt_fatal("switch1: %s stage %u at %#" PRIx64, nvn_command_name(cmd->code), s, cmd->pc);
    return s;
}

static void faces(uint32_t face, uint32_t out[2], uint32_t value, const NvnCommand *cmd) {
    if (!face || face > 3) rt_fatal("switch1: %s face %u at %#" PRIx64, nvn_command_name(cmd->code), face, cmd->pc);
    if (face & 1) out[0] = value;
    if (face & 2) out[1] = value;
}

void nvn_track(void *tracker, const NvnCommand *cmd, const void *payload) {
    NvnTracker *t = tracker;
    NvnState *s = &t->state;
    const uint64_t *x = cmd->x;
    switch (cmd->code) {
    case NVN_BindBlendState: {
        uint64_t word;
        memcpy(&word, payload, 8);
        s->blend[word & 7] = word;
        break;
    }
    case NVN_BindDepthStencilState: memcpy(&s->depth_stencil, payload, 8); break;
    case NVN_BindColorState: memcpy(&s->color, payload, 4); break;
    case NVN_BindChannelMaskState: memcpy(&s->channel_mask, payload, 4); break;
    case NVN_BindPolygonState: memcpy(&s->polygon, payload, 4); break;
    case NVN_BindMultisampleState: memcpy(s->multisample, payload, 24); break;
    case NVN_BindVertexAttribState:
        range(cmd, 0, (uint32_t)x[0], NVN_ATTRIBS);
        s->attribs = (uint32_t)x[0];
        memcpy(s->attrib, payload, 4ull * s->attribs);
        break;
    case NVN_BindVertexStreamState:
        range(cmd, 0, (uint32_t)x[0], NVN_STREAMS);
        s->streams = (uint32_t)x[0];
        memcpy(s->stream, payload, 8ull * s->streams);
        break;
    case NVN_BindVertexBuffer:
        range(cmd, (uint32_t)x[0], 1, NVN_STREAMS);
        s->vertex[(uint32_t)x[0]] = (NvnRange){x[1], x[2]};
        break;
    case NVN_BindVertexBuffers:
        range(cmd, (uint32_t)x[0], (uint32_t)x[1], NVN_STREAMS);
        memcpy(s->vertex + (uint32_t)x[0], payload, 16ull * (uint32_t)x[1]);
        break;
    case NVN_BindUniformBuffer: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], 1, NVN_UNIFORMS);
        s->uniform[st][(uint32_t)x[1]] = (NvnRange){x[2], x[3]};
        break;
    }
    case NVN_BindUniformBuffers: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], (uint32_t)x[2], NVN_UNIFORMS);
        memcpy(s->uniform[st] + (uint32_t)x[1], payload, 16ull * (uint32_t)x[2]);
        break;
    }
    case NVN_BindStorageBuffer: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], 1, NVN_STORAGE);
        s->storage[st][(uint32_t)x[1]] = (NvnRange){x[2], x[3]};
        break;
    }
    case NVN_BindStorageBuffers: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], (uint32_t)x[2], NVN_STORAGE);
        memcpy(s->storage[st] + (uint32_t)x[1], payload, 16ull * (uint32_t)x[2]);
        break;
    }
    case NVN_BindTexture: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], 1, NVN_TEXTURES);
        s->texture[st][(uint32_t)x[1]] = x[2];
        break;
    }
    case NVN_BindTextures: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], (uint32_t)x[2], NVN_TEXTURES);
        memcpy(s->texture[st] + (uint32_t)x[1], payload, 8ull * (uint32_t)x[2]);
        break;
    }
    case NVN_BindTexturesDeferred: {
        // Same operands as BindTextures, but the handle array is read when the commands run.
        uint32_t st = stage(cmd), first = (uint32_t)x[1], count = (uint32_t)x[2];
        range(cmd, first, count, NVN_TEXTURES);
        if (count && !x[3]) rt_fatal("switch1: BindTexturesDeferred without handles at %#" PRIx64, cmd->pc);
        static int logged;
        if (!logged++)
            rt_log("theseus: switch1: BindTexturesDeferred stage %u first %u count %u at %#" PRIx64 ": %#" PRIx64 "\n",
                   st, first, count, x[3], count ? *(const uint64_t *)x[3] : 0);
        if (count) memcpy(s->texture[st] + first, (const void *)x[3], 8ull * count);
        break;
    }
    case NVN_BindImage: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], 1, NVN_IMAGES);
        s->image[st][(uint32_t)x[1]] = x[2];
        break;
    }
    case NVN_BindImages: {
        uint32_t st = stage(cmd);
        range(cmd, (uint32_t)x[1], (uint32_t)x[2], NVN_IMAGES);
        memcpy(s->image[st] + (uint32_t)x[1], payload, 8ull * (uint32_t)x[2]);
        break;
    }
    case NVN_BindProgram: memcpy(&s->program, payload, sizeof s->program); break;
    case NVN_SetRenderTargets: {
        const NvnImage *images = payload;
        range(cmd, 0, (uint32_t)x[0], NVN_TARGETS);
        s->targets = (uint32_t)x[0];
        memset(s->target, 0, sizeof s->target);
        memset(s->target_image, 0, sizeof s->target_image);
        for (uint32_t i = 0; i < s->targets; i++) s->target[i] = images[i].address, s->target_image[i] = images[i];
        s->depth = images[s->targets].address;
        s->depth_image = images[s->targets];
        break;
    }
    case NVN_SetViewport:
        for (int i = 0; i < 4; i++) s->viewport[0][i] = (float)(int32_t)x[i];
        break;
    case NVN_SetViewports:
        range(cmd, (uint32_t)x[0], (uint32_t)x[1], NVN_VIEWPORTS);
        memcpy(s->viewport + (uint32_t)x[0], payload, 16ull * (uint32_t)x[1]);
        break;
    case NVN_SetScissor:
        for (int i = 0; i < 4; i++) s->scissor[0][i] = (int32_t)x[i];
        break;
    case NVN_SetScissors:
        range(cmd, (uint32_t)x[0], (uint32_t)x[1], NVN_VIEWPORTS);
        memcpy(s->scissor + (uint32_t)x[0], payload, 16ull * (uint32_t)x[1]);
        break;
    case NVN_SetDepthRange: memcpy(s->depth_range[0], cmd->s, 8); break;
    case NVN_SetDepthRanges:
        range(cmd, (uint32_t)x[0], (uint32_t)x[1], NVN_VIEWPORTS);
        memcpy(s->depth_range + (uint32_t)x[0], payload, 8ull * (uint32_t)x[1]);
        break;
    case NVN_SetBlendColor: memcpy(s->blend_color, payload, 16); break;
    case NVN_SetStencilRef: faces((uint32_t)x[0], s->stencil_ref, (uint32_t)x[1], cmd); break;
    case NVN_SetStencilValueMask: faces((uint32_t)x[0], s->stencil_value_mask, (uint32_t)x[1], cmd); break;
    case NVN_SetStencilMask: faces((uint32_t)x[0], s->stencil_mask, (uint32_t)x[1], cmd); break;
    case NVN_SetPolygonOffsetClamp: memcpy(s->polygon_offset, cmd->s, 12); break;
    case NVN_SetLineWidth: memcpy(&s->line_width, cmd->s, 4); break;
    case NVN_SetPointSize: memcpy(&s->point_size, cmd->s, 4); break;
    case NVN_SetDepthClamp: s->depth_clamp = (uint8_t)x[0] != 0; break;
    case NVN_SetRasterizerDiscard: s->rasterizer_discard = (uint8_t)x[0] != 0; break;
    case NVN_SetDepthBounds:
        s->depth_bounds_enable = (uint8_t)x[0] != 0;
        memcpy(s->depth_bounds, cmd->s, 8);
        break;
    case NVN_SetPrimitiveRestart:
        s->primitive_restart = (uint8_t)x[0] != 0;
        s->restart_index = (uint32_t)x[1];
        break;
    case NVN_SetTexturePool: s->texture_pool = x[0]; break;
    case NVN_SetSamplerPool: s->sampler_pool = x[0]; break;
    case NVN_DrawArrays: case NVN_DrawArraysInstanced: {
        NvnDraw d = {DRAW_ARRAYS, (uint32_t)x[0], 0, (uint32_t)x[2], (uint32_t)x[1], 1, 0, 0, 0, cmd->pc};
        if (cmd->code == NVN_DrawArraysInstanced) d.base_instance = (uint32_t)x[3], d.instances = (uint32_t)x[4];
        nvn_check_draw(&d);
        if (t->draw) t->draw(t->user, s, &d);
        break;
    }
    case NVN_DrawElements: case NVN_DrawElementsBaseVertex: case NVN_DrawElementsInstanced: {
        NvnDraw d = {DRAW_ELEMENTS, (uint32_t)x[0], (uint32_t)x[1], (uint32_t)x[2], 0, 1, 0, 0, x[3], cmd->pc};
        if (cmd->code != NVN_DrawElements) d.base_vertex = (int32_t)x[4];
        if (cmd->code == NVN_DrawElementsInstanced) d.base_instance = (uint32_t)x[5], d.instances = (uint32_t)x[6];
        nvn_check_draw(&d);
        if (t->draw) t->draw(t->user, s, &d);
        break;
    }
    default:
        if (t->other) t->other(t->user, s, cmd, payload);
        break;
    }
}

uint32_t nvn_program_stage(const NvnProgram *p, uint32_t index, uint64_t *code, uint64_t pc) {
    if (p->count > 6 || (p->stride != 16 && p->stride != 24))
        rt_fatal("switch1: NVN program at %#" PRIx64 ": %u stages of %u bytes", pc, p->count, p->stride);
    uint64_t va;
    memcpy(&va, p->stages + index * p->stride, 8);
    uint32_t head[16];
    gpu_maps_read(1);
    memcpy(head, gpu_translate(va, sizeof head), sizeof head);
    gpu_maps_read(0);
    // The stage's data: a 0x30-byte header (magic, code size, ...) and the program header (SPH).
    uint32_t type = head[12] >> 10 & 15;
    if (head[0] != 0x12345678 || !type || type > 6)
        rt_fatal("switch1: NVN program stage %u at %#" PRIx64 " (draw at %#" PRIx64 "): header %08x, SPH %08x", index,
                 va, pc, head[0], head[12]);
    *code = va + 0x30;
    return type;
}

uint64_t nvn_compute_stage(const NvnProgram *p, uint64_t *pool, uint64_t pc) {
    uint64_t va = 0;
    uint32_t magic = 0;
    if (p->count == 1) {
        memcpy(&va, p->stages, 8);
        gpu_maps_read(1);
        memcpy(&magic, gpu_translate(va, 4), 4);
        gpu_maps_read(0);
    }
    // A compute stage's data is its code (no program header; a 0x30-byte one with magic
    // 0x12345679 is skipped), its constant pool at the control section's offset.
    if (magic == 0x12345678 || !p->local_size[0] || !p->local_size[1] || !p->local_size[2] || !p->constants)
        rt_fatal("switch1: NVN dispatch at %#" PRIx64 ": %u stages, the first at %#" PRIx64 " (word %08x), workgroup "
                 "%ux%ux%u, constants at %#x", pc, p->count, va, magic, p->local_size[0], p->local_size[1],
                 p->local_size[2], p->constants);
    *pool = va + p->constants;
    return magic == 0x12345679 ? va + 0x30 : va;
}

uint8_t nvn_attrib_type(uint32_t format) {
    switch (format) {
    // The unsigned and signed integer formats of the NVN format list (R8UI .. RGBA32I, RGB10A2UI).
    case 0x03: case 0x08: case 0x0b: case 0x0f: case 0x14: case 0x17: case 0x1b: case 0x20: case 0x23:
    case 0x27: case 0x2c: case 0x2f: case 0x3e: return 2;
    case 0x04: case 0x09: case 0x0c: case 0x10: case 0x15: case 0x18: case 0x1c: case 0x21: case 0x24:
    case 0x28: case 0x2d: case 0x30: return 1;
    default: return 0;
    }
}

static int compare(uint32_t v) { return v >= 1 && v <= 8; }

static int blend_func(uint32_t v) {
    return (v >= 1 && v <= 0xb) || (v >= 0x10 && v <= 0x13) || (v >= 0x61 && v <= 0x64);
}

static void bad(const char *what, uint64_t word, uint64_t pc) {
    rt_fatal("switch1: NVN %s %#" PRIx64 " at %#" PRIx64 " is outside the decoded enums", what, word, pc);
}

void nvn_decode_blend(uint64_t word, NvnBlend *out, uint64_t pc) {
    uint32_t w0 = (uint32_t)word, w1 = (uint32_t)(word >> 32);
    *out = (NvnBlend){
        .target = w0 & 7,
        .advanced = w0 >> 8 & 0x3f,
        .eq_rgb = w0 >> 24 & 7,
        .eq_alpha = w0 >> 28 & 7,
        .src_rgb = w1 & 0x7f,
        .dst_rgb = w1 >> 8 & 0x7f,
        .src_alpha = w1 >> 16 & 0x7f,
        .dst_alpha = w1 >> 24 & 0x7f,
    };
    if (out->eq_rgb < 1 || out->eq_rgb > 5 || out->eq_alpha < 1 || out->eq_alpha > 5 || !blend_func(out->src_rgb) ||
        !blend_func(out->dst_rgb) || !blend_func(out->src_alpha) || !blend_func(out->dst_alpha))
        bad("blend state", word, pc);
}

static NvnStencilFace stencil_face(uint32_t bits) {
    return (NvnStencilFace){bits & 15, bits >> 4 & 15, bits >> 12 & 15, bits >> 8 & 15};
}

static int stencil_ok(NvnStencilFace f) {
    return compare(f.func) && f.fail >= 1 && f.fail <= 8 && f.depth_fail >= 1 && f.depth_fail <= 8 &&
           f.depth_pass >= 1 && f.depth_pass <= 8;
}

void nvn_decode_depth_stencil(uint64_t word, NvnDepthStencil *out, uint64_t pc) {
    uint32_t w0 = (uint32_t)word, w1 = (uint32_t)(word >> 32);
    *out = (NvnDepthStencil){w0 & 1, w0 >> 1 & 1, w0 >> 2 & 1, w0 >> 4 & 15, stencil_face(w1 & 0xffff),
                             stencil_face(w1 >> 16)};
    if (!compare(out->depth_func) || !stencil_ok(out->front) || !stencil_ok(out->back))
        bad("depth/stencil state", word, pc);
}

void nvn_decode_polygon(uint32_t word, NvnPolygon *out, uint64_t pc) {
    *out = (NvnPolygon){word & 3, word >> 2 & 1, word >> 3 & 3, word >> 15 & 15};
    if (out->mode > 2) bad("polygon state", word, pc);
}

void nvn_decode_color(uint32_t word, NvnColor *out, uint64_t pc) {
    *out = (NvnColor){word >> 8 & 0xff, word >> 16 & 0xff, word >> 24 & 15};
    if (out->logic_op > 15 || !compare(out->alpha_func)) bad("color state", word, pc);
}

void nvn_decode_attrib(uint32_t word, NvnAttrib *out) {
    *out = (NvnAttrib){word & 31, word >> 6 & 1, word >> 7 & 0x3fff, word >> 21};
}

void nvn_decode_multisample(const uint32_t words[6], NvnMultisample *out, uint64_t pc) {
    uint32_t w = words[0];
    *out = (NvnMultisample){w & 1, w >> 1 & 1, w >> 8 & 31, w >> 15 & 31};
    if (out->samples > 16 || out->raster_samples > 16) bad("multisample state", w, pc);
}

void nvn_check_draw(const NvnDraw *d) {
    // Primitive modes 0-14 (points .. patches); index types unsigned byte, short, int.
    if (d->mode > 14 || (d->kind == DRAW_ELEMENTS && d->index_type > 2))
        rt_fatal("switch1: NVN draw at %#" PRIx64 ": primitive %u, index type %u", d->pc, d->mode, d->index_type);
}

// THESEUS_NVN_DRAWS: decode the state of every draw on every queue and log each distinct
// state value once, with draw counts every 600 presents. Validates the decoders on any host.
enum { QUEUES = 8, SEEN = 4096 };

static struct {
    uint64_t queue[QUEUES];
    NvnTracker tracker[QUEUES];
    uint64_t seen[SEEN]; // hashes of logged values
    uint64_t draws, elements, instanced, presents, attribs[NVN_ATTRIBS + 1];
} check;

static int first_time(uint64_t kind, uint64_t value) {
    uint64_t h = (value ^ kind << 56) * 0x9e3779b97f4a7c15ull | 1;
    for (uint32_t i = (uint32_t)(h >> 52), n = 0; n < SEEN; i = (i + 1) % SEEN, n++) {
        if (check.seen[i] == h) return 0;
        if (!check.seen[i]) {
            check.seen[i] = h;
            return 1;
        }
    }
    return 0;
}

static void check_draw(void *user, const NvnState *s, const NvnDraw *d) {
    (void)user;
    check.draws++;
    check.elements += d->kind == DRAW_ELEMENTS;
    check.instanced += d->instances != 1;
    check.attribs[s->attribs]++;
    if (first_time(1, d->mode | (uint64_t)d->index_type << 8 | (uint64_t)d->kind << 16))
        rt_log("nvn draws: %s primitive %u index type %u at %#" PRIx64 "\n",
               d->kind == DRAW_ELEMENTS ? "elements" : "arrays", d->mode, d->index_type, d->pc);
    for (uint32_t i = 0; i < NVN_TARGETS; i++) {
        if (!(s->color >> (8 + i) & 1)) continue;
        NvnBlend b;
        nvn_decode_blend(s->blend[i], &b, d->pc);
        if (first_time(2, s->blend[i] & ~7ull))
            rt_log("nvn draws: blend %#" PRIx64 ": eq %u/%u rgb %#x,%#x alpha %#x,%#x advanced %u\n",
                   (uint64_t)(s->blend[i] & ~(uint64_t)7), b.eq_rgb, b.eq_alpha, b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha,
                   b.advanced);
    }
    NvnDepthStencil z;
    nvn_decode_depth_stencil(s->depth_stencil, &z, d->pc);
    // Titles fill state objects on the stack; bits no setter owns hold whatever was there.
    uint64_t ds = s->depth_stencil & 0xffffffff000000f7ull;
    uint32_t poly = s->polygon & 0x7801f;
    if (first_time(3, ds))
        rt_log("nvn draws: depth/stencil %#" PRIx64 ": test %u write %u func %u stencil %u (%u %u %u %u / %u %u %u %u)\n",
               ds, z.depth_test, z.depth_write, z.depth_func, z.stencil_test, z.front.func,
               z.front.fail, z.front.depth_fail, z.front.depth_pass, z.back.func, z.back.fail, z.back.depth_fail,
               z.back.depth_pass);
    NvnPolygon p;
    nvn_decode_polygon(s->polygon, &p, d->pc);
    NvnColor c;
    nvn_decode_color(s->color, &c, d->pc);
    NvnMultisample m;
    nvn_decode_multisample(s->multisample, &m, d->pc);
    if (first_time(4, poly | (uint64_t)s->color << 32))
        rt_log("nvn draws: polygon %#x (cull %u ccw %u mode %u offsets %#x), color %#x (blend %#x logic %u alpha %u)\n",
               poly, p.cull, p.front_ccw, p.mode, p.offset_enables, s->color, c.blend_enable, c.logic_op,
               c.alpha_func);
    if (first_time(5, s->multisample[0]))
        rt_log("nvn draws: multisample %#x (enable %u a2c %u samples %u raster %u)\n", s->multisample[0], m.enable,
               m.alpha_to_coverage, m.samples, m.raster_samples);
    for (uint32_t i = 0; i < s->program.count; i++) {
        uint64_t code;
        uint32_t type = nvn_program_stage(&s->program, i, &code, d->pc);
        if (!first_time(7, code)) continue;
        uint8_t attribs[32] = {0}, outputs[8] = {0};
        for (uint32_t k = 0; k < s->attribs; k++) {
            NvnAttrib a;
            nvn_decode_attrib(s->attrib[k], &a);
            if (a.valid) attribs[k] = nvn_attrib_type(a.format);
        }
        NvnShaderInfo info;
        switch1_nvn_shader(type, code, attribs, outputs, 0, &info);
        rt_log("nvn draws: program type %u at %#" PRIx64 ": %016" PRIx64 " cbufs %#x inputs %#x outputs %#x, %u textures",
               type, code, info.hash, info.cbufs, info.inputs, info.outputs, info.textures);
        for (uint32_t k = 0; k < info.textures; k++)
            rt_log(" %d:%#x", info.texture_cbuf[k] == UINT32_MAX ? -1 : (int)info.texture_cbuf[k], info.texture_offset[k]);
        rt_log(", reach %#x %#x %#x, %u storage", info.cbuf_reach[0], info.cbuf_reach[1], info.cbuf_reach[2], info.storage);
        for (uint32_t k = 0; k < info.storage; k++) rt_log(" %#x", info.storage_offset[k]);
        rt_log("\n");
    }
    for (uint32_t i = 0; i < s->attribs; i++) {
        NvnAttrib a;
        nvn_decode_attrib(s->attrib[i], &a);
        if (!a.valid) continue;
        if (a.stream >= s->streams)
            rt_fatal("switch1: NVN draw at %#" PRIx64 ": attribute %u reads stream %u of %u", d->pc, i, a.stream,
                     s->streams);
        if (first_time(6, a.format))
            rt_log("nvn draws: attribute format %#x (offset %u stride %u divisor %u)\n", a.format, a.offset,
                   s->stream[a.stream][0], s->stream[a.stream][1]);
    }
}

void nvn_draws_check(const NvnOp *op) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (op->action == PRESENT && ++check.presents % 600 == 0) {
        rt_log("nvn draws: %" PRIu64 " draws, %" PRIu64 " indexed, %" PRIu64 " instanced over %" PRIu64
               " presents; attribute counts", check.draws, check.elements, check.instanced, check.presents);
        for (uint32_t i = 0; i <= NVN_ATTRIBS; i++)
            if (check.attribs[i]) rt_log(" %u:%" PRIu64, i, check.attribs[i]);
        rt_log("\n");
    }
    if (op->action == SUBMIT && op->logs) {
        uint32_t q = 0;
        while (q < QUEUES && check.queue[q] && check.queue[q] != op->queue) q++;
        if (q == QUEUES) rt_fatal("switch1: NVN draw check over %d queues", QUEUES);
        if (!check.queue[q]) {
            check.queue[q] = op->queue;
            nvn_tracker_reset(&check.tracker[q]);
            check.tracker[q].draw = check_draw;
        }
        for (int32_t i = 0; i < op->count; i++) nvn_walk(op->logs[i], nvn_track, &check.tracker[q]);
    }
    pthread_mutex_unlock(&lock);
}
