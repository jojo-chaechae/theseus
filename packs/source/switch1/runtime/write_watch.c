// Write watches over guest memory: userfaultfd's asynchronous write protection marks the pages
// of a registered range, the kernel clears a page's mark on its first write (from the guest, a
// host copy or a system call alike, without a signal), and PAGEMAP_SCAN reports and marks again
// in one step. Without kernel support, and on hosts other than Linux, every range reads as written.
#include "horizon.h"

#if defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

static int uffd = -1, pagemap = -1;
static int once;

static void open_watch(void) {
    if (getenv("THESEUS_NO_WRITE_WATCH")) return;
    int fd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    if (fd < 0) return;
    struct uffdio_api api = {.api = UFFD_API, .features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED};
    int map = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (ioctl(fd, UFFDIO_API, &api) || map < 0) {
        close(fd);
        if (map >= 0) close(map);
        return;
    }
    uffd = fd, pagemap = map;
}

void write_watch_add(uint64_t addr, uint64_t size) {
    rt_once(&once, open_watch);
    if (uffd < 0) return;
    struct uffdio_register r = {.range = {.start = addr, .len = size}, .mode = UFFDIO_REGISTER_MODE_WP};
    if (ioctl(uffd, UFFDIO_REGISTER, &r))
        rt_log("theseus: switch1: write watch over %#llx+%#llx unavailable\n", (unsigned long long)addr,
                (unsigned long long)size);
}

void write_watch_remove(uint64_t addr, uint64_t size) {
    if (uffd < 0) return;
    struct uffdio_range r = {.start = addr, .len = size};
    ioctl(uffd, UFFDIO_UNREGISTER, &r);
}

long write_watch_scan(uint64_t addr, uint64_t size, uint64_t *out, long max) {
    rt_once(&once, open_watch);
    if (pagemap < 0 || max < 1) return -1;
    uint64_t start = addr & ~0xfffull, end = (addr + size + 0xfff) & ~0xfffull;
    struct page_region regions[32];
    long n = 0;
    while (start < end) {
        struct pm_scan_arg a = {
            .size = sizeof a,
            .flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
            .start = start,
            .end = end,
            .vec = (uintptr_t)regions,
            .vec_len = 32,
            .category_mask = PAGE_IS_WRITTEN,
            .return_mask = PAGE_IS_WRITTEN,
        };
        long got = ioctl(pagemap, PAGEMAP_SCAN, &a);
        if (got < 0) return -1; // a page outside a watched range
        for (long i = 0; i < got; i++) {
            if (n == max) out[2 * max - 1] = regions[i].end; // merged into the last range
            else out[2 * n] = regions[i].start, out[2 * n + 1] = regions[i].end, n++;
        }
        if (a.walk_end <= start) return -1;
        start = a.walk_end;
    }
    return n;
}

#else

void write_watch_add(uint64_t addr, uint64_t size) { (void)addr, (void)size; }

void write_watch_remove(uint64_t addr, uint64_t size) { (void)addr, (void)size; }

long write_watch_scan(uint64_t addr, uint64_t size, uint64_t *out, long max) {
    (void)addr, (void)size, (void)out, (void)max;
    return -1;
}

#endif
