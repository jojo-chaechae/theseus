// The app heap against a one-block direct memory pool. The host linker keeps
// these replacements local so the test executable still starts with its own libc.
#define THESEUS_PAL_ORBIS
#define THESEUS_PAL_ORBIS_APP
#define __libc_start_main app_start
#include "../../runtime/pal/orbis.c"

static _Alignas(DM_PAGE) char block[(6 << 20) + DM_PAGE];
static int64_t base;
static int allocated, mapped, refuse_map, flexible;

int getpagesize(void) { return DM_PAGE; }
uint64_t sceKernelGetDirectMemorySize(void) { return 1 << 30; }
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, uint64_t len, uint64_t align, int type, int64_t *phys) {
    if (allocated || len != sizeof block) return 12;
    *phys = base;
    allocated = 1;
    return 0;
}
int sceKernelMapDirectMemory(void **addr, uint64_t len, int prot, int flags, int64_t phys, uint64_t align) {
    if (refuse_map || phys != base || !allocated || mapped || len != sizeof block) return 12;
    *addr = block;
    mapped = 1;
    return 0;
}
int sceKernelReleaseDirectMemory(int64_t phys, uint64_t len) {
    if (phys != base || !allocated || mapped || len != sizeof block) __builtin_trap();
    allocated = 0;
    return 0;
}
void *mmap(void *addr, uint64_t len, int prot, int flags, int fd, int64_t off) {
    if (!flexible || allocated || mapped || len != sizeof block) return (void *)-1;
    mapped = 1;
    return block;
}
int munmap(void *p, uint64_t len) {
    if (p != block || !mapped || len != sizeof block) __builtin_trap();
    mapped = 0;
    return 0;
}

// A fatal error in the PAL fails the test.
fb_ssize_t _write(int fd, const void *buf, uint64_t n) { __builtin_trap(); }
int sceNetSocketClose(int fd) { __builtin_trap(); }
int sceSystemServiceLoadExec(const char *path, char *const *argv) { __builtin_trap(); }
int sceKernelUsleep(uint32_t us) { __builtin_trap(); }

int main(int argc, char **argv) {
    for (base = 0; base <= DM_PAGE; base += DM_PAGE) {
        void *p = malloc(6 << 20);
        if (!p || !mapped || !allocated) return 1;
        free(p);
        if (mapped || allocated) return 2;
    }
    refuse_map = 1;
    if (malloc(6 << 20) || allocated) return 3;
    flexible = 1;
    void *p = malloc(6 << 20);
    if (!p || !mapped || allocated) return 4;
    free(p);
    return mapped || allocated;
}
