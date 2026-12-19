// Synthetic NVN values. Run with packs/source/switch1/tests/nvn.sh.
#include "../runtime/nvn_resources.c"
#include <assert.h>

_Noreturn void rt_fatal(const char *fmt, ...) {
    (void)fmt;
    abort();
}

void rt_log(const char *fmt, ...) {
    (void)fmt;
}

static uint64_t result = 1;

static void guest(ThCtx *c) {
    memset(c->x, 0, sizeof c->x);
    c->x[0] = result;
}

static void invoke(const char *name, uint64_t a, uint64_t b, uint64_t d, uint64_t e) {
    ThCtx c = {.x = {a, b, d, e}};
    NvnAdapter fn = nvn_resource_adapter(name);
    assert(fn);
    fn(&c, guest);
    assert(c.x[0] == result);
}

int main(void) {
    uint32_t storage[32] = {0};
    uint64_t base = (uintptr_t)storage;
    Builder m = {.memory = {.flags = 0x22, .base = base, .size = sizeof storage}};
    invoke("nvnMemoryPoolInitialize", 1, (uintptr_t)&m, 0, 0);
    invoke("nvnTexturePoolInitialize", 2, 1, 32, 2);
    invoke("nvnSamplerPoolInitialize", 3, 1, 96, 1);
    Builder b = {.texture = {.pool = 1, .offset = 512, .width = 256, .levels = 8}};
    static uint64_t texobj[24]; // a texture object: Initialize hashes its bytes
    uint64_t tex = (uintptr_t)texobj;
    invoke("nvnTextureInitialize", tex, (uintptr_t)&b, 0, 0);
    uint64_t id = (*lookup(tex, TEXTURE))->desc.generation;
    b.texture.width = 0;
    result = 0;
    invoke("nvnTextureInitialize", tex, (uintptr_t)&b, 0, 0);
    result = 1;
    View view = {.level = 2, .levels = 3, .enables = 1};
    invoke("nvnTexturePoolRegisterTexture", 2, 1, tex, (uintptr_t)&view);
    view.level = 0;
    invoke("nvnTextureFinalize", tex, 0, 0, 0);
    Registration *s = (*lookup(2, TEXTURE_POOL))->slots[1];
    assert(s->object.generation == id && s->object.builder.texture.width == 256 && s->view.level == 2);
    assert(s->object.storage_generation == (*lookup(1, MEMORY))->desc.generation);
    uint64_t first = nvn_descriptor(base + 32, 1, 0, storage + 16);
    assert(first && first == s->revision);
    storage[16] = 42;
    assert(!nvn_descriptor(base + 32, 1, 0, storage + 16));
    storage[16] = 0;
    invoke("nvnTextureInitialize", tex, (uintptr_t)&b, 0, 0);
    invoke("nvnTexturePoolRegisterTexture", 2, 1, tex, 0);
    assert(nvn_descriptor(base + 32, 1, 0, storage + 16) > first && s->object.generation != id);
    assert(!s->view.enables);
    SamplerBuilder sampler = {.bias = 1.5f};
    invoke("nvnSamplerPoolRegisterSamplerBuilder", 3, 0, (uintptr_t)&sampler, 0);
    assert(nvn_descriptor(base + 96, 0, 1, storage + 24));
    assert(!nvn_descriptor(base + 96, 0, 0, storage + 24));
    assert((*lookup(3, SAMPLER_POOL))->slots[0]->object.builder.sampler.bias == 1.5f);
    result = 0x100200001;
    invoke("nvnDeviceGetTextureHandle", 5, 1, 2, 0);
    Handle *h = handles[(result ^ (result >> 20)) % BUCKETS];
    assert(h->device == 5 && h->texture == 1 && h->sampler == 2 && h->value == result);
    nvn_forget_handles(5);
    invoke("nvnTextureFinalize", tex, 0, 0, 0);
    invoke("nvnTexturePoolFinalize", 2, 0, 0, 0);
    invoke("nvnSamplerPoolFinalize", 3, 0, 0, 0);
    invoke("nvnMemoryPoolFinalize", 1, 0, 0, 0);
    assert(!nvn_descriptor(base + 32, 1, 0, storage + 16));
}
