// A payload for the console's ELF loader that installs nothing itself but manages applications:
// tools/ps4-pkg.py writes commands to CTL_FILE, one per line, and runs this to carry them out.
//
//   kill            ends the running application, if there is one
//   uninstall TID   removes the installed application TID (0 when it is not installed)
//   uri URI         asks the shell to open URI, e.g. psgm:play?id=TID, as the foreground user
//
// It stops at the first command that fails, and exits 1. Built against the Orbis PAL
// (runtime/pal/orbis.c), which provides the entry point and reports the exit code.
//
// System libraries cannot be started with sceKernelLoadStartModule from a loader process (it
// hangs); libSceSysmodule's internal loader starts them, SystemService and UserService before
// AppInstUtil. An application started with sceSystemServiceLaunchApp from here runs as user -1
// and the shell crashes; opening psgm:play through ShellUIUtil starts it as the foreground user.

#include <stdint.h>

#ifndef CTL_FILE
#error CTL_FILE: the command file's path on the console
#endif

int snprintf(char *s, uint64_t n, const char *fmt, ...);
long write(int fd, const void *b, uint64_t n);
int open(const char *p, int f, ...);
long read(int fd, void *b, uint64_t n);
int close(int fd);
int strncmp(const char *a, const char *b, uint64_t n);
int sceKernelUsleep(uint32_t us);
int sceKernelLoadStartModule(const char *path, uint64_t argc, const void *argv, uint32_t flags, void *opt, int *res);
int sceKernelDlsym(int handle, const char *sym, void **addr);

static char out[512];
#define P(...) write(1, out, (uint64_t)snprintf(out, sizeof out, __VA_ARGS__))

enum { SYSTEM_SERVICE = 0x80000010, USER_SERVICE = 0x80000011, APP_INST_UTIL = 0x80000014 };

static int sysmodule(uint32_t id) {
    static int (*load)(uint32_t);
    if (!load) {
        int h = sceKernelLoadStartModule("/system/common/lib/libSceSysmodule.sprx", 0, 0, 0, 0, 0);
        if (h < 0 || sceKernelDlsym(h, "sceSysmoduleLoadModuleInternal", (void **)&load)) return -1;
    }
    return load(id);
}

// A symbol of a library started by sysmodule(), whose handle is not returned: the first loaded
// module that has it.
static void *sym(const char *name) {
    for (int h = 0; h < 0x200; h++) {
        void *a = 0;
        if (!sceKernelDlsym(h, name, &a) && a) return a;
    }
    P("ctl: no symbol %s\n", name);
    return 0;
}

static int (*by_uri)(const char *, void *);

static int load_shellui(void) {
    int h = sceKernelLoadStartModule("/system/common/lib/libSceShellUIUtil.sprx", 0, 0, 0, 0, 0);
    int (*init)(void) = 0;
    if (h < 0 || sceKernelDlsym(h, "sceShellUIUtilInitialize", (void **)&init) ||
        sceKernelDlsym(h, "sceShellUIUtilLaunchByUri", (void **)&by_uri)) {
        P("ctl: libSceShellUIUtil not loaded (%#x)\n", h);
        return -1;
    }
    int r = init();
    if (r) P("ctl: sceShellUIUtilInitialize: %#x\n", r);
    return r;
}

int main(void) {
    static char cmds[4096];
    int fd = open(CTL_FILE, 0);
    if (fd < 0) {
        P("ctl: %s not found\n", CTL_FILE);
        return 1;
    }
    long n = read(fd, cmds, sizeof cmds - 1);
    close(fd);
    if (n < 0) return 1;
    if (sysmodule(SYSTEM_SERVICE) || sysmodule(USER_SERVICE) || sysmodule(APP_INST_UTIL)) {
        P("ctl: system libraries not loaded\n");
        return 1;
    }
    int (*user_init)(void *) = sym("sceUserServiceInitialize");
    int (*foreground)(int *) = sym("sceUserServiceGetForegroundUser");
    int (*big_app)(void) = sym("sceSystemServiceGetAppIdOfBigApp");
    int (*kill)(int, int, int, int) = sym("sceSystemServiceKillApp");
    int (*inst_init)(void) = sym("sceAppInstUtilInitialize");
    int (*uninstall)(const char *) = sym("sceAppInstUtilAppUnInstall");
    if (!user_init || !foreground || !big_app || !kill || !inst_init || !uninstall) return 1;
    user_init(0);
    inst_init();
    for (char *c = cmds, *e; *c; c = e) {
        for (e = c; *e && *e != '\n'; e++) {}
        if (*e) *e++ = 0;
        if (!*c) continue;
        int r;
        if (!strncmp(c, "kill", 5)) {
            int app = big_app();
            r = app > 0 ? kill(app, -1, 0, 0) : 0;
            P("ctl: kill %#x: %#x\n", app, r);
            if (app > 0 && !r) sceKernelUsleep(6000000);  // the kill returns before the app is gone
        } else if (!strncmp(c, "uninstall ", 10)) {
            r = uninstall(c + 10);
            P("ctl: uninstall %s: %#x\n", c + 10, r);
        } else if (!strncmp(c, "uri ", 4)) {
            if (!by_uri && load_shellui()) return 1;
            struct { int size, user; } param = {sizeof param, -1};
            foreground(&param.user);
            r = by_uri(c + 4, &param);
            P("ctl: uri %s as user %#x: %#x\n", c + 4, param.user, r);
        } else {
            P("ctl: unknown command %s\n", c);
            r = 1;
        }
        if (r) return 1;
    }
    return 0;
}
