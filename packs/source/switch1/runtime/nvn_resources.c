// Resource observations. The guest driver still owns the opaque objects and writes the
// descriptors. Copy builders at Initialize and views at Register, including guest-side copies.
#include "nvn.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t unused, device, pool, offset;
    uint32_t flags, target, width, height, depth, levels, format, samples;
    uint32_t swizzle[4], aspect, layout;
    uint64_t stride;
    unsigned char tail[32];
} TextureBuilder;

typedef struct {
    uint16_t layer, layers;
    uint8_t level, levels, target, enables;
    uint32_t format;
    uint8_t swizzle[4], tail[24];
} View;

typedef struct {
    uint64_t device;
    float min_lod, max_lod, bias, anisotropy;
    uint32_t reserved, border[4], modes;
    unsigned char tail[48];
} SamplerBuilder;

typedef union {
    TextureBuilder texture;
    SamplerBuilder sampler;
    struct {
        uint32_t reserved, flags;
        uint64_t device, base, size;
        unsigned char tail[32];
    } memory;
    struct {
        uint64_t unused, device, pool, offset, size;
        unsigned char tail[24];
    } buffer;
} Builder;

_Static_assert(sizeof(TextureBuilder) == 128 && sizeof(SamplerBuilder) == 96 && sizeof(View) == 40,
               "NVN builder and view ABI");

enum ResourceKind { MEMORY, BUFFER, TEXTURE, SAMPLER, TEXTURE_POOL, SAMPLER_POOL };
typedef struct {
    uint64_t address, generation, storage_generation;
    Builder builder;
} Description;

typedef struct {
    Description object;
    View view;
    uint64_t revision;
    uint32_t words[8];
} Registration;

typedef struct Resource {
    struct Resource *next, *next_pool;
    enum ResourceKind kind;
    Description desc;
    uint64_t memory, offset, base;
    uint32_t count;
    Registration **slots;
} Resource;

enum { BUCKETS = 4096 };
static Resource *resources[BUCKETS];
static uint64_t generation, hits, misses;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static Resource **lookup(uint64_t address, enum ResourceKind kind) {
    Resource **p = &resources[(address >> 4) % BUCKETS];
    while (*p && ((*p)->desc.address != address || (*p)->kind != kind)) p = &(*p)->next;
    return p;
}

// Titles initialize textures into scratch objects and copy them out (NVNtexture is a plain
// 192-byte value), so a texture can be used at an address no Initialize saw. Each Initialize's
// result is also kept by the object's bytes, which a copy repeats.
enum { COPIED = 128, COPIES = 65536 };
static struct {
    uint64_t hash, generation, storage_generation;
    TextureBuilder builder;
} copies[COPIES];
static uint64_t copy_hits, copy_misses;

static uint64_t object_hash(uint64_t address) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < COPIED / 8; i++) {
        uint64_t w;
        memcpy(&w, (const void *)(uintptr_t)(address + 8ull * i), sizeof w);
        h = (h ^ w) * 0x100000001b3ull;
    }
    return h | 1;
}

static void retire(Resource **p) {
    Resource *r = *p;
    if (!r) return;
    *p = r->next;
    for (uint32_t i = 0; i < r->count; i++) free(r->slots[i]);
    free(r->slots);
    free(r);
}

// Index the descriptor pools separately by CPU base. This also catches aliases of the
// same storage at different GPU addresses.
static Resource *pools[2][BUCKETS];

static Resource **by_base(uint64_t base, int sampler) {
    Resource **p = &pools[sampler][(base >> 5) % BUCKETS];
    while (*p && (*p)->base != base) p = &(*p)->next_pool;
    return p;
}

static void lifetime(ThCtx *c, ThGuestFn original, enum ResourceKind kind, int init) {
    uint64_t address = c->x[0], arg = c->x[1], offset = c->x[2];
    int32_t count = c->x[3];
    original(c);
    if (init && !(uint8_t)c->x[0]) return;
    pthread_mutex_lock(&lock);
    Resource **p = lookup(address, kind);
    if (*p && (*p)->base) {
        Resource **q = by_base((*p)->base, kind == SAMPLER_POOL);
        while (*q && *q != *p) q = &(*q)->next_pool;
        if (*q) *q = (*q)->next_pool;
    }
    retire(p);
    if (init) {
        Resource *r = calloc(1, sizeof *r);
        if (!r) rt_fatal("switch1: NVN resource allocation at %#" PRIx64, address);
        r->kind = kind;
        r->desc.address = address;
        r->desc.generation = ++generation;
        Builder *b = &r->desc.builder;
        if (kind == TEXTURE_POOL || kind == SAMPLER_POOL) {
            if (count < 0) rt_fatal("switch1: NVN negative pool size at %#" PRIx64, address);
            r->memory = arg;
            r->offset = offset;
            r->count = count;
            r->slots = calloc(count, sizeof *r->slots);
            if (count && !r->slots) rt_fatal("switch1: NVN descriptor allocation at %#" PRIx64, address);
        } else {
            size_t size = kind == TEXTURE ? sizeof b->texture : kind == SAMPLER ? sizeof b->sampler : 64;
            memcpy(b, (const void *)arg, size);
            if (kind == TEXTURE) r->memory = b->texture.pool;
            if (kind == BUFFER) r->memory = b->buffer.pool;
        }
        Resource *memory = *lookup(r->memory, MEMORY);
        if (memory) {
            r->desc.storage_generation = memory->desc.generation;
            const Builder *m = &memory->desc.builder;
            if (r->slots && m->memory.base && offset <= m->memory.size &&
                r->count <= (m->memory.size - offset) / 32 && !(m->memory.flags & 0x301)) {
                r->base = m->memory.base + offset;
                Resource **q = by_base(r->base, kind == SAMPLER_POOL);
                r->next_pool = *q;
                *q = r;
            }
        }
        r->next = *p;
        *p = r;
        if (kind == TEXTURE) {
            uint64_t h = object_hash(address);
            __typeof__(copies[0]) *e = &copies[(h >> 20) % COPIES];
            e->hash = h, e->generation = r->desc.generation, e->storage_generation = r->desc.storage_generation;
            e->builder = b->texture;
        }
    }
    pthread_mutex_unlock(&lock);
}

#define LIFETIME(name, kind) \
    static void name##_init(ThCtx *c, ThGuestFn fn) { lifetime(c, fn, kind, 1); } \
    static void name##_finalize(ThCtx *c, ThGuestFn fn) { lifetime(c, fn, kind, 0); }
LIFETIME(memory, MEMORY)
LIFETIME(buffer, BUFFER)
LIFETIME(texture, TEXTURE)
LIFETIME(sampler, SAMPLER)
LIFETIME(texture_pool, TEXTURE_POOL)
LIFETIME(sampler_pool, SAMPLER_POOL)

static void register_slot(ThCtx *c, ThGuestFn original, int sampler, int builder) {
    uint64_t pool = c->x[0], object = c->x[2], view = c->x[3];
    uint32_t index = c->x[1];
    original(c);
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(pool, sampler ? SAMPLER_POOL : TEXTURE_POOL);
    if (!r || index >= r->count)
        rt_fatal("switch1: NVN register slot %u outside pool %#" PRIx64, index, pool);
    Registration *s = r->slots[index];
    if (!s) s = r->slots[index] = malloc(sizeof *s);
    if (!s) rt_fatal("switch1: NVN slot allocation at %#" PRIx64, pool);
    *s = (Registration){.revision = ++generation};
    Resource *o = *lookup(object, sampler ? SAMPLER : TEXTURE);
    if (builder) {
        memcpy(&s->object.builder.sampler, (const void *)object, sizeof(SamplerBuilder));
        s->object.generation = s->revision;
    } else if (o) {
        s->object = o->desc;
    } else {
        // A driver-internal object or a byte copy can have no observed Initialize.
        s->object.address = object;
    }
    if (!sampler && view) memcpy(&s->view, (const void *)view, sizeof(View));
    if (r->base) {
        Resource *memory = *lookup(r->memory, MEMORY);
        if (!memory || memory->desc.generation != r->desc.storage_generation)
            rt_fatal("switch1: NVN register slot %u on retired pool storage %#" PRIx64, index, pool);
        memcpy(s->words, (const void *)(r->base + 32ull * index), sizeof s->words);
    }
    pthread_mutex_unlock(&lock);
}

static void register_texture(ThCtx *c, ThGuestFn fn) { register_slot(c, fn, 0, 0); }
static void register_sampler(ThCtx *c, ThGuestFn fn) { register_slot(c, fn, 1, 0); }
static void register_builder(ThCtx *c, ThGuestFn fn) { register_slot(c, fn, 1, 1); }

// Never hand out a borrowed slot. A later registration can run on another game thread.
uint64_t nvn_descriptor(uint64_t base, uint32_t index, int sampler, const uint32_t *words) {
    pthread_mutex_lock(&lock);
    Resource *r = *by_base(base, sampler);
    Registration *s = r && index < r->count ? r->slots[index] : NULL;
    uint64_t id = s && !memcmp(words, s->words, sizeof s->words) ? s->revision : 0;
    if (id) hits++;
    else misses++;
    pthread_mutex_unlock(&lock);
    return id;
}

// Bumped on every registration: pool bases cached against it (the GNM backend's
// pool-entry cache) stay valid between registrations, when no pool is re-registered.
uint64_t nvn_resources_generation(void) {
    return __atomic_load_n(&generation, __ATOMIC_ACQUIRE);
}

const uint32_t *nvn_pool_entry(uint64_t pool, int sampler, uint32_t index) {
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(pool, sampler ? SAMPLER_POOL : TEXTURE_POOL);
    const uint32_t *p = r && r->base && index < r->count ? (const uint32_t *)(r->base + 32ull * index) : NULL;
    pthread_mutex_unlock(&lock);
    return p;
}

// A pool's base and entry count in one locked lookup, for callers that index many
// entries (the GNM backend's pool_entry cache): entries are base + 32*index.
int nvn_pool_info(uint64_t pool, int sampler, const uint8_t **base, uint32_t *count) {
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(pool, sampler ? SAMPLER_POOL : TEXTURE_POOL);
    int ok = r && r->base;
    if (ok) *base = (const uint8_t *)(uintptr_t)r->base, *count = r->count;
    pthread_mutex_unlock(&lock);
    return ok;
}

int nvn_pool_texture(uint64_t pool, uint32_t index, uint64_t *memory, uint64_t *offset) {
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(pool, TEXTURE_POOL);
    Registration *s = r && r->base && index < r->count ? r->slots[index] : NULL;
    int ok = s && s->object.builder.texture.pool && !memcmp(s->words, (const void *)(r->base + 32ull * index), 32);
    if (ok) *memory = s->object.builder.texture.pool, *offset = s->object.builder.texture.offset;
    pthread_mutex_unlock(&lock);
    return ok;
}

uint64_t nvn_memory_storage(uint64_t pool) {
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(pool, MEMORY);
    uint64_t base = r ? r->desc.builder.memory.base : 0;
    pthread_mutex_unlock(&lock);
    return base;
}

void nvn_registration_counts(uint64_t *known, uint64_t *unknown) {
    pthread_mutex_lock(&lock);
    *known = hits;
    *unknown = misses;
    hits = misses = 0;
    pthread_mutex_unlock(&lock);
}

typedef struct Handle {
    struct Handle *next;
    uint64_t device, value;
    uint32_t texture, sampler;
} Handle;
static Handle *handles[BUCKETS];

static void handle(ThCtx *c, ThGuestFn original, int texture, int sampler) {
    uint64_t device = c->x[0];
    uint32_t ti = texture ? (uint32_t)c->x[1] : 0;
    uint32_t si = sampler ? (uint32_t)c->x[1 + texture] : 0;
    original(c);
    uint64_t value = c->x[0];
    pthread_mutex_lock(&lock);
    Handle **p = &handles[(value ^ (value >> 20)) % BUCKETS];
    while (*p && ((*p)->device != device || (*p)->value != value)) p = &(*p)->next;
    if (!*p) *p = calloc(1, sizeof **p);
    if (!*p) rt_fatal("switch1: NVN handle allocation at %#" PRIx64, device);
    **p = (Handle){(*p)->next, device, value, ti, si};
    pthread_mutex_unlock(&lock);
}

void nvn_forget_handles(uint64_t device) {
    pthread_mutex_lock(&lock);
    for (int i = 0; i < BUCKETS; i++) {
        Handle **p = &handles[i];
        while (*p) {
            Handle *h = *p;
            if (h->device == device) {
                *p = h->next;
                free(h);
            } else p = &h->next;
        }
    }
    pthread_mutex_unlock(&lock);
}

static void combined(ThCtx *c, ThGuestFn fn) { handle(c, fn, 1, 1); }
static void separate_texture(ThCtx *c, ThGuestFn fn) { handle(c, fn, 1, 0); }
static void separate_sampler(ThCtx *c, ThGuestFn fn) { handle(c, fn, 0, 1); }

// Setters mutate copyable guest values. Read the resulting value once at its use site.
static void value(ThCtx *c, ThGuestFn fn) { fn(c); }

NvnAdapter nvn_resource_adapter(const char *name) {
#define ENTRY(method, fn) if (!strcmp(name, "nvn" #method)) return fn;
#define OBJECT(method, fn) ENTRY(method##Initialize, fn##_init) ENTRY(method##Finalize, fn##_finalize)
    OBJECT(MemoryPool, memory)
    OBJECT(Buffer, buffer)
    OBJECT(Texture, texture)
    OBJECT(Sampler, sampler)
    OBJECT(TexturePool, texture_pool)
    OBJECT(SamplerPool, sampler_pool)
    ENTRY(TexturePoolRegisterTexture, register_texture)
    ENTRY(TexturePoolRegisterImage, register_texture)
    ENTRY(SamplerPoolRegisterSampler, register_sampler)
    ENTRY(SamplerPoolRegisterSamplerBuilder, register_builder)
    ENTRY(DeviceGetTextureHandle, combined)
    ENTRY(DeviceGetSeparateSamplerHandle, separate_sampler)
    ENTRY(DeviceGetSeparateTextureHandle, separate_texture)
    ENTRY(DeviceGetTexelFetchHandle, separate_texture)
    ENTRY(DeviceGetImageHandle, separate_texture)
    if (!strncmp(name, "nvnTextureBuilderSet", 20) || !strncmp(name, "nvnSamplerBuilderSet", 20) ||
        !strncmp(name, "nvnTextureViewSet", 17) || !strncmp(name, "nvnBufferBuilderSet", 19) ||
        !strncmp(name, "nvnMemoryPoolBuilderSet", 23)) return value;
    return NULL;
}

// Render target and copy views are values at the command, independent of pool registration.
void nvn_image(NvnImage *out, uint64_t address, uint64_t view) {
    *out = (NvnImage){.address = address};
    if (!address) return;
    pthread_mutex_lock(&lock);
    Resource *r = *lookup(address, TEXTURE);
    if (r) {
        out->generation = r->desc.generation;
        out->storage_generation = r->desc.storage_generation;
        memcpy(out->builder, &r->desc.builder.texture, sizeof out->builder);
    } else {
        uint64_t h = object_hash(address);
        __typeof__(copies[0]) *e = &copies[(h >> 20) % COPIES];
        if (e->hash == h) {
            out->generation = e->generation;
            out->storage_generation = e->storage_generation;
            memcpy(out->builder, &e->builder, sizeof out->builder);
            copy_hits++;
        } else {
            copy_misses++;
            if (!(copy_misses & (copy_misses - 1)))
                rt_log("theseus: switch1: NVN texture object %#" PRIx64 " is neither initialized nor a copy of one (%"
                       PRIu64 " such uses, %" PRIu64 " copies found)\n", address, copy_misses, copy_hits);
        }
    }
    pthread_mutex_unlock(&lock);
    if (view) memcpy(out->view, (const void *)view, sizeof out->view);
}
