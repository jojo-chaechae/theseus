// "pl:u": the system's shared fonts, in a 0x1100000-byte shared memory block. The builder writes
// the block's contents as fonts.bin (packs/source/switch1/src/fonts.rs, from the firmware given
// to it): for each font type in order, a header {magic, size: big-endian, XORed with 0x49621806}
// and the TrueType data the offsets point at.
#define _GNU_SOURCE // pread
#include "horizon.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { SHMEM_SIZE = 0x1100000, NFONTS = 6, MAGIC = 0x18029a7f, SIZE_KEY = 0x49621806 };

static struct {
    pthread_mutex_t lock;
    KObj *shmem;
    uint32_t offset[NFONTS], size[NFONTS];
} pl = {.lock = PTHREAD_MUTEX_INITIALIZER};

static void pl_load(void) {
    pthread_mutex_lock(&pl.lock);
    if (!pl.shmem) {
        char path[4096];
        beside_image(path, sizeof path, "fonts.bin");
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            rt_fatal("switch1: the title uses the shared fonts; build it with --firmware (%s: %s)", path, strerror(errno));
        struct stat st;
        fstat(fd, &st);
        if ((uint64_t)st.st_size > SHMEM_SIZE) rt_fatal("switch1: %s is larger than the shared font memory", path);
        uint8_t *view;
        pl.shmem = shmem_new(SHMEM_SIZE, (void **)&view);
        for (off_t done = 0; done < st.st_size;) {
            ssize_t n = pread(fd, view + done, (size_t)(st.st_size - done), done);
            if (n <= 0) rt_fatal("switch1: reading %s: %s", path, strerror(errno));
            done += n;
        }
        close(fd);
        uint64_t at = 0;
        for (int i = 0; i < NFONTS; i++) {
            uint32_t h[2];
            if (at + 8 > (uint64_t)st.st_size) rt_fatal("switch1: %s holds %d fonts, not %d", path, i, NFONTS);
            memcpy(h, view + at, 8);
            uint32_t size = __builtin_bswap32(h[1]) ^ SIZE_KEY;
            if (h[0] != MAGIC || at + 8 + size > (uint64_t)st.st_size) rt_fatal("switch1: %s: font %d is damaged", path, i);
            pl.offset[i] = (uint32_t)at + 8;
            pl.size[i] = size;
            at += 8 + (uint64_t)size;
        }
    }
    pthread_mutex_unlock(&pl.lock);
}

static uint32_t font_type(Req *r) {
    uint32_t t = in_u32(r, 0);
    if (t >= NFONTS) rt_fatal("switch1: pl:u: font type %u does not exist", t);
    return t;
}

static void pl_handle(SObj *self, Req *r) {
    pl_load();
    switch (r->cmd) {
    case 0: // RequestLoad(type): every font is loaded
        font_type(r);
        return;
    case 1: // GetLoadState(type): loaded
        font_type(r);
        out_u32(r, 1);
        return;
    case 2: // GetSize(type)
        out_u32(r, pl.size[font_type(r)]);
        return;
    case 3: // GetSharedMemoryAddressOffset(type)
        out_u32(r, pl.offset[font_type(r)]);
        return;
    case 4: // GetSharedMemoryNativeHandle
        out_copy_handle(r, handle_open(pl.shmem));
        return;
    case 5: { // GetSharedFontInOrderOfPriority(language) -> loaded, count; B types, offsets, sizes
        char lang[9] = {0};
        memcpy(lang, r->in, 8);
        int first = 0; // the font for the language's script first, the standard font next
        if (!strcmp(lang, "zh-CN") || !strcmp(lang, "zh-Hans")) first = 1;
        else if (!strcmp(lang, "zh-TW") || !strcmp(lang, "zh-Hant")) first = 3;
        else if (!strcmp(lang, "ko")) first = 4;
        uint32_t order[NFONTS], n = 0;
        order[n++] = (uint32_t)first;
        if (first == 1) order[n++] = 2;
        for (uint32_t t = 0; t < NFONTS; t++)
            if (t != (uint32_t)first && !(first == 1 && t == 2)) order[n++] = t;
        Buf types = buf_out(r, 0), offsets = buf_out(r, 1), sizes = buf_out(r, 2);
        uint32_t count = 0;
        for (; count < n && (count + 1) * 4 <= types.size && (count + 1) * 4 <= offsets.size && (count + 1) * 4 <= sizes.size; count++) {
            memcpy((void *)(types.addr + count * 4), &order[count], 4);
            memcpy((void *)(offsets.addr + count * 4), &pl.offset[order[count]], 4);
            memcpy((void *)(sizes.addr + count * 4), &pl.size[order[count]], 4);
        }
        *(uint8_t *)out_reserve(r, 4) = 1;
        out_u32(r, count);
        return;
    }
    }
    unknown_cmd(self, r);
}

SObj *srv_pl_open(void) { return sobj_new("pl:u", pl_handle, NULL); }
