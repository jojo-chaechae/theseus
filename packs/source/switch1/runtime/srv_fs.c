// "fsp-srv": the file system proxy. The title's RomFS is served from romfs.bin, which the builder
// writes next to the guest image (decrypted, update applied); the title's SDK parses it. Save
// data lives in host directories under save/ next to it.
#define _GNU_SOURCE // pread, pwrite
#include "horizon.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h> // mkdir
#include <unistd.h>

enum {
    FS_PATH_NOT_FOUND = 0x202,
    FS_PATH_ALREADY_EXISTS = 0x402,
    FS_DIRECTORY_NOT_EMPTY = 0x1002,
    FS_OUT_OF_RANGE = 0x2ee202,
    FS_INVALID_PATH = 0x2ee602,
};

// Emitted by the builder; THESEUS_IMAGE overrides it, as in the core runtime.
extern const char theseus_image_path[];

typedef struct {
    int fd;
    uint64_t size;
} RomFsFile; // a RomFS image the builder wrote next to the guest image

void beside_image(char *out, size_t size, const char *name) {
    const char *img = getenv("THESEUS_IMAGE");
    if (!img) img = theseus_image_path;
    const char *slash = strrchr(img, '/');
    int dir = slash ? (int)(slash - img) : 0;
    snprintf(out, size, "%.*s%s%s", dir, img, slash ? "/" : "", name);
}

// Opens `name` beside the image (once per file).
static RomFsFile *romfs_open(const char *name, const char *what) {
    static RomFsFile *files[8];
    static char names[8][64];
    for (int i = 0; i < 8 && files[i]; i++)
        if (!strcmp(names[i], name)) return files[i];
    char path[4096];
    beside_image(path, sizeof path, name);
    RomFsFile *f = calloc(1, sizeof *f);
    if (!f) rt_fatal("switch1: out of memory");
    f->fd = pal_open(path, PAL_OPEN_READ, 0);
    if (f->fd < 0 || pal_fstat(f->fd, &f->size) == PAL_NONE)
        rt_fatal("switch1: cannot open %s %s: %s", what, path, strerror(pal_errno()));
    for (int i = 0; i < 8; i++)
        if (!files[i]) {
            files[i] = f;
            snprintf(names[i], sizeof names[i], "%s", name);
            return f;
        }
    rt_fatal("switch1: too many RomFS images");
}

static void romfs_storage(SObj *self, Req *r) {
    RomFsFile *romfs = self->state;
    switch (r->cmd) {
    case 0: { // Read(offset, size) -> B buffer
        uint64_t off = in_u64(r, 0), size = in_u64(r, 8);
        Buf b = buf_out(r, 0);
        if (size > b.size || off > romfs->size || size > romfs->size - off) {
            r->rc = FS_OUT_OF_RANGE;
            return;
        }
        pal_prefault((const void *)b.addr, size);
        for (uint64_t done = 0; done < size;) {
            ssize_t n = pread(romfs->fd, (void *)(b.addr + done), size - done, (off_t)(off + done));
            if (n <= 0) rt_fatal("switch1: reading the RomFS: %s", n ? strerror(pal_errno()) : "unexpected end");
            done += (uint64_t)n;
        }
        return;
    }
    case 4: // GetSize
        out_u64(r, romfs->size);
        return;
    }
    unknown_cmd(self, r);
}

// ---- host directory file systems ------------------------------------------------------------

typedef struct {
    char root[4096]; // no trailing slash
} HostFs;

// The host path for a title path (X buffer 0..2, "/..."); 0 if it is not a valid path.
static int host_path(HostFs *fs, Req *r, int x, char *out, size_t size) {
    Buf b = r->x[x];
    char p[0x302] = {0};
    memcpy(p, (const char *)b.addr, b.size < 0x301 ? b.size : 0x301);
    if (p[0] != '/') return 0;
    for (const char *c = p; (c = strstr(c, "..")); c += 2)
        if ((c == p || c[-1] == '/') && (c[2] == '/' || c[2] == 0)) return 0;
    size_t n = strlen(p);
    while (n > 1 && p[n - 1] == '/') p[--n] = 0;
    snprintf(out, size, "%s%s", fs->root, n > 1 ? p : "");
    return 1;
}

static uint32_t errno_rc(void) {
    int e = pal_errno();
    switch (e) {
    case ENOENT:
    case ENOTDIR: return FS_PATH_NOT_FOUND;
    case EEXIST: return FS_PATH_ALREADY_EXISTS;
    case ENOTEMPTY: return FS_DIRECTORY_NOT_EMPTY;
    }
    rt_fatal("switch1: save data file system: %s", strerror(e));
}

static void mkdirs(const char *path) {
    char p[4096];
    snprintf(p, sizeof p, "%s", path);
    for (char *c = p + 1; *c; c++)
        if (*c == '/') {
            *c = 0;
            mkdir(p, 0755);
            *c = '/';
        }
    if (mkdir(p, 0755) != 0 && pal_errno() != EEXIST) rt_fatal("switch1: cannot create %s: %s", p, strerror(pal_errno()));
}

static int remove_tree(const char *path, int keep_top) {
    void *d = pal_dir_open(path);
    if (!d) return -1;
    for (const char *name; (name = pal_dir_next(d));) {
        if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
        char sub[4096];
        snprintf(sub, sizeof sub, "%s/%s", path, name);
        if (pal_stat(sub, 0, NULL) == PAL_DIR) remove_tree(sub, 0);
        else unlink(sub);
    }
    pal_dir_close(d);
    return keep_top ? 0 : rmdir(path);
}

typedef struct {
    int fd;
} HostFile;

static void file_handle(SObj *self, Req *r) {
    HostFile *f = self->state;
    switch (r->cmd) {
    case 0: { // Read(option, offset, size) -> B buffer, read size
        uint64_t off = in_u64(r, 8), size = in_u64(r, 16);
        Buf b = buf_out(r, 0);
        if (size > b.size) size = b.size;
        pal_prefault((const void *)b.addr, size);
        uint64_t done = 0;
        while (done < size) {
            ssize_t n = pread(f->fd, (void *)(b.addr + done), size - done, (off_t)(off + done));
            if (n < 0) rt_fatal("switch1: reading a save data file: %s", strerror(pal_errno()));
            if (n == 0) break;
            done += (uint64_t)n;
        }
        out_u64(r, done);
        return;
    }
    case 1: { // Write(option, offset, size) A buffer
        uint64_t off = in_u64(r, 8), size = in_u64(r, 16);
        Buf b = buf_in(r, 0);
        pal_prefault((const void *)b.addr, size < b.size ? size : b.size);
        if (size > b.size) size = b.size;
        for (uint64_t done = 0; done < size;) {
            ssize_t n = pwrite(f->fd, (const void *)(b.addr + done), size - done, (off_t)(off + done));
            if (n <= 0) rt_fatal("switch1: writing a save data file: %s", strerror(pal_errno()));
            done += (uint64_t)n;
        }
        return;
    }
    case 2: // Flush
        return;
    case 3: // SetSize
        if (ftruncate(f->fd, (off_t)in_u64(r, 0)) != 0) r->rc = errno_rc();
        return;
    case 4: { // GetSize
        uint64_t size = 0;
        pal_fstat(f->fd, &size);
        out_u64(r, size);
        return;
    }
    }
    unknown_cmd(self, r);
}

// DirectoryEntry: name[0x301], pad[3], type (u8 at 0x304: 0 directory, 1 file), pad, size (0x308).
typedef struct {
    uint8_t (*entries)[0x310];
    uint64_t count, next;
} HostDir;

static void dir_handle(SObj *self, Req *r) {
    HostDir *d = self->state;
    switch (r->cmd) {
    case 0: { // Read -> count, B buffer of entries
        Buf b = buf_out(r, 0);
        uint64_t n = 0;
        while (d->next < d->count && (n + 1) * 0x310 <= b.size) {
            memcpy((void *)(b.addr + n * 0x310), d->entries[d->next++], 0x310);
            n++;
        }
        out_u64(r, n);
        return;
    }
    case 1: // GetEntryCount
        out_u64(r, d->count);
        return;
    }
    unknown_cmd(self, r);
}

static void hostfs_handle(SObj *self, Req *r) {
    HostFs *fs = self->state;
    char p[4096], q[4096];
    if (r->cmd <= 9 || r->cmd == 13 || r->cmd == 14) {
        if (!host_path(fs, r, 0, p, sizeof p)) {
            r->rc = FS_INVALID_PATH;
            return;
        }
    }
    switch (r->cmd) {
    case 0: { // CreateFile(path, size, option)
        int fd = pal_open(p, PAL_OPEN_CREATE_NEW, 0644);
        if (fd < 0) {
            r->rc = errno_rc();
            return;
        }
        if (ftruncate(fd, (off_t)in_u64(r, 0)) != 0) rt_fatal("switch1: cannot size %s: %s", p, strerror(pal_errno()));
        close(fd);
        return;
    }
    case 1: // DeleteFile
        if (unlink(p) != 0) r->rc = errno_rc();
        return;
    case 2: // CreateDirectory
        if (mkdir(p, 0755) != 0) r->rc = errno_rc();
        return;
    case 3: // DeleteDirectory
        if (rmdir(p) != 0) r->rc = errno_rc();
        return;
    case 4: // DeleteDirectoryRecursively
        if (remove_tree(p, 0) != 0) r->rc = errno_rc();
        return;
    case 13: // CleanDirectoryRecursively
        if (remove_tree(p, 1) != 0) r->rc = errno_rc();
        return;
    case 5: // RenameFile(old, new)
    case 6: // RenameDirectory(old, new)
        if (!host_path(fs, r, 1, q, sizeof q)) {
            r->rc = FS_INVALID_PATH;
            return;
        }
        if (access(q, F_OK) == 0) r->rc = FS_PATH_ALREADY_EXISTS;
        else if (rename(p, q) != 0) r->rc = errno_rc();
        return;
    case 7: { // GetEntryType -> 0 directory, 1 file
        int kind = pal_stat(p, 1, NULL);
        if (kind == PAL_NONE) r->rc = errno_rc();
        else out_u32(r, kind == PAL_DIR ? 0 : 1);
        return;
    }
    case 8: { // OpenFile(path, mode: 1 read, 2 write, 4 append)
        uint32_t mode = in_u32(r, 0);
        if (pal_stat(p, 1, NULL) != PAL_FILE) {
            r->rc = FS_PATH_NOT_FOUND;
            return;
        }
        HostFile *f = calloc(1, sizeof *f);
        if (!f) rt_fatal("switch1: out of memory");
        f->fd = pal_open(p, mode & 6 ? PAL_OPEN_READ_WRITE : PAL_OPEN_READ, 0);
        if (f->fd < 0) rt_fatal("switch1: cannot open %s: %s", p, strerror(pal_errno()));
        out_object(r, sobj_new("fs:IFile", file_handle, f));
        return;
    }
    case 9: { // OpenDirectory(path, filter: 1 directories, 2 files)
        uint32_t filter = in_u32(r, 0);
        void *dd = pal_dir_open(p);
        if (!dd) {
            r->rc = errno_rc();
            return;
        }
        HostDir *d = calloc(1, sizeof *d);
        if (!d) rt_fatal("switch1: out of memory");
        uint64_t cap = 0;
        for (const char *name; (name = pal_dir_next(dd));) {
            if (!strcmp(name, ".") || !strcmp(name, "..") || strlen(name) > 0x300) continue;
            char sub[4096];
            uint64_t size = 0;
            snprintf(sub, sizeof sub, "%s/%s", p, name);
            int kind = pal_stat(sub, 1, &size);
            if (kind == PAL_NONE) continue;
            int is_dir = kind == PAL_DIR;
            if (!(filter & (is_dir ? 1 : 2))) continue;
            if (d->count == cap) {
                cap = cap ? cap * 2 : 16;
                d->entries = realloc(d->entries, cap * 0x310);
                if (!d->entries) rt_fatal("switch1: out of memory");
            }
            uint8_t *x = d->entries[d->count++];
            memset(x, 0, 0x310);
            memcpy(x, name, strlen(name));
            x[0x304] = is_dir ? 0 : 1;
            if (is_dir) size = 0;
            memcpy(x + 0x308, &size, 8);
        }
        pal_dir_close(dd);
        out_object(r, sobj_new("fs:IDirectory", dir_handle, d));
        return;
    }
    case 10: // Commit: writes go straight to the host
        return;
    case 11: // GetFreeSpaceSize
    case 12: // GetTotalSpaceSize
        out_u64(r, 512ull << 20);
        return;
    }
    unknown_cmd(self, r);
}

// SaveDataAttribute: program id, user id (u128), system save data id, type, rank, index.
static void open_save(Req *r) {
    uint8_t space = r->in[0];
    const uint8_t *a = r->in + 8;
    uint64_t program, user[2], system_id;
    memcpy(&program, a, 8);
    memcpy(user, a + 8, 16);
    memcpy(&system_id, a + 0x18, 8);
    uint8_t type = a[0x20];
    if (!program) program = cfg.program_id;
    HostFs *fs = calloc(1, sizeof *fs);
    if (!fs) rt_fatal("switch1: out of memory");
    char base[4096];
    beside_image(base, sizeof base, "save");
    snprintf(fs->root, sizeof fs->root, "%s/%016llx/%u-%u-%016llx%016llx-%016llx", base, (unsigned long long)program, space,
             type, (unsigned long long)user[1], (unsigned long long)user[0], (unsigned long long)system_id);
    mkdirs(fs->root);
    out_object(r, sobj_new("fs:IFileSystem(save)", hostfs_handle, fs));
}

// ISaveDataInfoReader: no save data is listed (the title's own save data is opened by attribute).
static void save_info_reader(SObj *self, Req *r) {
    if (r->cmd == 0) { // ReadSaveDataInfo(B buffer) -> entries read
        out_u64(r, 0);
        return;
    }
    unknown_cmd(self, r);
}

static void fsp_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 1: // SetCurrentProcess
        return;
    case 51: // OpenSaveDataFileSystem(space, attribute): created on first use
    case 53: // OpenReadOnlySaveDataFileSystem: the same directory
        open_save(r);
        return;
    case 62: // OpenSaveDataInfoReaderOnlyCacheStorage
        out_object(r, sobj_new("fs:ISaveDataInfoReader", save_info_reader, NULL));
        return;
    case 200: // OpenDataStorageByCurrentProcess
        out_object(r, sobj_new("fs:IStorage(romfs)", romfs_storage, romfs_open("romfs.bin", "the RomFS")));
        return;
    case 202: { // OpenDataStorageByDataId(storage, data id): system data, from the firmware
        char name[64];
        snprintf(name, sizeof name, "sysdata-%016llx.bin", (unsigned long long)in_u64(r, 8));
        out_object(r, sobj_new("fs:IStorage(system data)", romfs_storage, romfs_open(name, "system data (build with --firmware)")));
        return;
    }
    case 1005: // GetGlobalAccessLogMode: off
        out_u32(r, 0);
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_fs_open(void) { return sobj_new("fsp-srv", fsp_handle, NULL); }
