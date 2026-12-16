// The Android app shell of an APK build (--target android-arm64-apk, android-x64-apk). The program
// is a shared library that NativeActivity loads: ANativeActivity_onCreate starts the program's main
// on a thread with an 8 MiB stack (guest calls run on the host stack), and the program's stdout and
// stderr go to logcat (tag "theseus") and to files in the app's internal data directory: stdout,
// stderr, and the miss log. When the process ends, pal_exit (posix.c) calls theseus_android_exit,
// which drains the output and writes the exit code to the file `exit`. tools/difftest.py reads
// these through run-as, which works because the APK is debuggable.
//
// The window is never used: every activity callback is a no-op, so no Java code is needed.
#include <android/log.h>
#include <android/native_activity.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "theseus/pal.h"

#define TAG "theseus"

// The builder's miss log for this program: a file name, resolved in the files directory here.
extern const char theseus_miss_log[];
extern int main(int argc, char **argv);

static char files_dir[512];
static pthread_mutex_t exit_lock = PTHREAD_MUTEX_INITIALIZER;
static int capturing;

struct stream {
    int fd;   // the read end of the pipe that replaces fd 1 or 2
    int file; // the file the output also goes to
    int prio;
    pthread_t thread;
};
static struct stream streams[2];

static void write_all(int fd, const char *p, size_t n) {
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return;
        p += w;
        n -= (size_t)w;
    }
}

static void flush_line(int prio, char *line, size_t *n) {
    line[*n] = '\0';
    __android_log_write(prio, TAG, line);
    *n = 0;
}

// Copies one stream to its file, and each line to logcat, until the pipe's writers are closed.
static void *pump(void *arg) {
    struct stream *s = arg;
    char buf[4096], line[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(s->fd, buf, sizeof buf)) > 0) {
        write_all(s->file, buf, (size_t)r);
        for (ssize_t i = 0; i < r; i++) {
            if (buf[i] == '\n') {
                flush_line(s->prio, line, &n);
                continue;
            }
            if (n == sizeof line - 1) flush_line(s->prio, line, &n);
            line[n++] = buf[i];
        }
    }
    if (n) flush_line(s->prio, line, &n);
    close(s->fd);
    close(s->file);
    return NULL;
}

static void path_in_files(char *out, size_t size, const char *name) {
    snprintf(out, size, "%s/%s", files_dir, name);
}

static void start_capture(void) {
    static const char *names[2] = {"stdout", "stderr"};
    static const int prios[2] = {ANDROID_LOG_INFO, ANDROID_LOG_WARN};
    for (int i = 0; i < 2; i++) {
        char path[600];
        path_in_files(path, sizeof path, names[i]);
        int file = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        int p[2];
        if (file < 0 || pipe(p) != 0) {
            __android_log_print(ANDROID_LOG_FATAL, TAG, "cannot capture %s: %s", names[i], strerror(errno));
            pal_exit(70);
        }
        streams[i] = (struct stream){p[0], file, prios[i], 0};
        dup2(p[1], i + 1);
        close(p[1]);
        if (pthread_create(&streams[i].thread, NULL, pump, &streams[i]) != 0) pal_exit(70);
    }
    capturing = 1;
}

// The pipes' last writers are fds 1 and 2: closing them ends each pump at the end of its data.
static void finish_capture(void) {
    if (!capturing) return;
    capturing = 0;
    close(1);
    close(2);
    for (int i = 0; i < 2; i++) pthread_join(streams[i].thread, NULL);
}

static void write_exit_code(int code) {
    char tmp[600], path[600], text[32];
    path_in_files(tmp, sizeof tmp, "exit.tmp");
    path_in_files(path, sizeof path, "exit");
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    int n = snprintf(text, sizeof text, "%d\n", code);
    write_all(fd, text, (size_t)n);
    close(fd);
    rename(tmp, path); // the file appears whole, or not at all
}

// Called by pal_exit before the process ends.
void theseus_android_exit(int code) {
    pthread_mutex_lock(&exit_lock);
    if (files_dir[0]) {
        finish_capture();
        write_exit_code(code);
    }
}

static void *program_main(void *arg) {
    (void)arg;
    char *argv[] = {(char *)"theseus", NULL};
    pal_exit(main(1, argv));
}

static void on_start(ANativeActivity *a) { (void)a; }
static void on_resume(ANativeActivity *a) { (void)a; }
static void *on_save_instance_state(ANativeActivity *a, size_t *size) {
    (void)a;
    *size = 0;
    return NULL;
}
static void on_pause(ANativeActivity *a) { (void)a; }
static void on_stop(ANativeActivity *a) { (void)a; }
static void on_destroy(ANativeActivity *a) { (void)a; }
static void on_window_focus_changed(ANativeActivity *a, int focused) {
    (void)a;
    (void)focused;
}
static void on_native_window(ANativeActivity *a, ANativeWindow *w) {
    (void)a;
    (void)w;
}
static void on_input_queue(ANativeActivity *a, AInputQueue *q) {
    (void)a;
    (void)q;
}
static void on_configuration_changed(ANativeActivity *a) { (void)a; }
static void on_low_memory(ANativeActivity *a) { (void)a; }

__attribute__((visibility("default"))) void ANativeActivity_onCreate(ANativeActivity *activity, void *saved_state,
                                                                    size_t saved_state_size) {
    (void)saved_state;
    (void)saved_state_size;
    ANativeActivityCallbacks *cb = activity->callbacks;
    cb->onStart = on_start;
    cb->onResume = on_resume;
    cb->onSaveInstanceState = on_save_instance_state;
    cb->onPause = on_pause;
    cb->onStop = on_stop;
    cb->onDestroy = on_destroy;
    cb->onWindowFocusChanged = on_window_focus_changed;
    cb->onNativeWindowCreated = on_native_window;
    cb->onNativeWindowResized = on_native_window;
    cb->onNativeWindowRedrawNeeded = on_native_window;
    cb->onNativeWindowDestroyed = on_native_window;
    cb->onInputQueueCreated = on_input_queue;
    cb->onInputQueueDestroyed = on_input_queue;
    cb->onConfigurationChanged = on_configuration_changed;
    cb->onLowMemory = on_low_memory;

    snprintf(files_dir, sizeof files_dir, "%s", activity->internalDataPath);
    if (theseus_miss_log[0] != '/') {
        char log[600];
        path_in_files(log, sizeof log, theseus_miss_log);
        setenv("THESEUS_MISS_LOG", log, 1);
    }
    start_capture();

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    pthread_t th;
    if (pthread_create(&th, &attr, program_main, NULL) != 0) {
        __android_log_print(ANDROID_LOG_FATAL, TAG, "cannot start the program thread: %s", strerror(errno));
        pal_exit(70);
    }
    pthread_detach(th);
}
