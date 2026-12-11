// Kernel objects and handles, threads, synchronization (mutex arbitration, condition variables,
// the address arbiter, WaitSynchronization) and events, after Horizon's semantics as the
// reference emulators implement them (KConditionVariable, KAddressArbiter).
#define _GNU_SOURCE // clock and condition variable clocks
#include "horizon.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

pthread_mutex_t klock = PTHREAD_MUTEX_INITIALIZER;

// ---- handles ---------------------------------------------------------------------------------

#define MAX_HANDLES 1024
static KObj *handle_obj[MAX_HANDLES];
static uint32_t handle_serial[MAX_HANDLES];

// Every thread object, for the waits that scan them. Thread objects are never freed.
#define MAX_THREADS 1024
static KObj *threads[MAX_THREADS];
static int nthreads;

static KObj main_thread;
static uint64_t next_tid = 0x50, next_wait_seq;

KObj *self(void) {
    KObj *t = rt_thread_data();
    return t ? t : &main_thread;
}

// A handle is (serial << 15) | index, as Horizon builds them.
uint32_t handle_new(KObj *o) {
    for (uint32_t i = 1; i < MAX_HANDLES; i++)
        if (!handle_obj[i]) {
            handle_obj[i] = o;
            o->refs++;
            handle_serial[i] = (handle_serial[i] + 1) & 0x7fff;
            if (!handle_serial[i]) handle_serial[i] = 1;
            return handle_serial[i] << 15 | i;
        }
    return 0;
}

KObj *handle_get(uint32_t h) {
    if (h == H_CURRENT_THREAD) return self();
    uint32_t i = h & 0x7fff;
    if (i == 0 || i >= MAX_HANDLES || !handle_obj[i] || handle_serial[i] != h >> 15) return NULL;
    return handle_obj[i];
}

uint32_t handle_open(KObj *o) {
    pthread_mutex_lock(&klock);
    uint32_t h = handle_new(o);
    pthread_mutex_unlock(&klock);
    if (!h) rt_fatal("switch1: out of handles");
    return h;
}

static KObj *thread_get(uint32_t h) {
    KObj *o = handle_get(h);
    return o && o->type == K_THREAD ? o : NULL;
}

// No pseudo-handles: mutex tags name real handles.
static KObj *tag_thread(uint32_t h) { return h == H_CURRENT_THREAD ? NULL : thread_get(h); }

void obj_release(KObj *o) {
    if (--o->refs > 0 || o->type == K_THREAD) return;
    if (o->type == K_EVENT_W) obj_release(o->peer);
    if (o->type == K_SESSION) {
        // Service objects live as long as the process (see docs/dev/debt.md).
        if (o->dom && --o->dom->refs == 0) {
            free(o->dom->objs);
            free(o->dom);
        }
    }
    free(o);
}

// ---- waiting -------------------------------------------------------------------------------

enum { W_NONE, W_LOCK, W_CONDVAR, W_ARBITER, W_SYNC };

static void thread_init(KObj *t) {
    t->type = K_THREAD;
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&t->cond, &a);
    pthread_cond_init(&t->pcond, &a);
    pthread_condattr_destroy(&a);
    if (nthreads == MAX_THREADS) rt_fatal("switch1: more than %d threads", MAX_THREADS);
    threads[nthreads++] = t;
}

// Higher priority (lower number) first, then first come.
static int before(KObj *a, KObj *b) {
    return !b || a->prio < b->prio || (a->prio == b->prio && a->wait_seq < b->wait_seq);
}

static void end_wait(KObj *t, uint32_t rc) {
    t->waiting = 0;
    t->wait_kind = W_NONE;
    t->wait_rc = rc;
    pthread_cond_signal(&t->cond);
}

// Sleeps until end_wait or the timeout (ns; negative: none); the caller set up wait_kind and
// its fields. Called with klock held.
static uint32_t block(KObj *t, int64_t timeout) {
    t->waiting = 1;
    t->wait_seq = ++next_wait_seq;
    struct timespec dl;
    if (timeout > 0) {
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_sec += timeout / 1000000000;
        dl.tv_nsec += timeout % 1000000000;
        if (dl.tv_nsec >= 1000000000) dl.tv_sec++, dl.tv_nsec -= 1000000000;
    }
    while (t->waiting) {
        if (timeout < 0) {
            pthread_cond_wait(&t->cond, &klock);
        } else if (pthread_cond_timedwait(&t->cond, &klock, &dl) == ETIMEDOUT && t->waiting) {
            end_wait(t, RC_TIMED_OUT);
        }
    }
    return t->wait_rc;
}

// The best thread waiting in `kind` on `key` (and, for W_LOCK, held up by `owner`).
static KObj *best_waiter(int kind, uint64_t key, KObj *owner, int *count) {
    KObj *best = NULL;
    int n = 0;
    for (int i = 0; i < nthreads; i++) {
        KObj *t = threads[i];
        if (!t->waiting || t->wait_kind != kind) continue;
        if ((kind == W_CONDVAR ? t->key : t->addr) != key) continue;
        if (kind == W_LOCK && t->lock_owner != owner) continue;
        n++;
        if (before(t, best)) best = t;
    }
    if (count) *count = n;
    return best;
}

static uint32_t *user32(uint64_t addr) { return (uint32_t *)addr; }

// ---- mutexes and condition variables -------------------------------------------------------
// A mutex word holds its owner's handle, with HAS_WAITERS while threads wait in the kernel.

#define HAS_WAITERS 0x40000000u

// The current owner gives the mutex at addr to its best waiter (or frees it).
static void release_lock(KObj *owner, uint64_t addr) {
    int n;
    KObj *next = best_waiter(W_LOCK, addr, owner, &n);
    uint32_t v = 0;
    if (next) {
        for (int i = 0; i < nthreads; i++) {
            KObj *t = threads[i];
            if (t != next && t->waiting && t->wait_kind == W_LOCK && t->addr == addr && t->lock_owner == owner)
                t->lock_owner = next;
        }
        v = next->tag | (n > 1 ? HAS_WAITERS : 0);
    }
    __atomic_store_n(user32(addr), v, __ATOMIC_SEQ_CST);
    if (next) end_wait(next, RC_SUCCESS);
}

void svc_arbitrate_lock(ThCtx *c) {
    uint32_t owner_h = (uint32_t)c->x[0], tag = (uint32_t)c->x[2];
    uint64_t addr = c->x[1];
    if (addr & 3) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    KObj *me = self();
    pthread_mutex_lock(&klock);
    uint32_t rc = RC_SUCCESS;
    if (__atomic_load_n(user32(addr), __ATOMIC_SEQ_CST) == (owner_h | HAS_WAITERS)) {
        KObj *owner = tag_thread(owner_h);
        if (!owner) {
            rc = RC_INVALID_HANDLE;
        } else {
            me->wait_kind = W_LOCK;
            me->addr = addr;
            me->tag = tag;
            me->lock_owner = owner;
            rc = block(me, -1);
        }
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
}

void svc_arbitrate_unlock(ThCtx *c) {
    uint64_t addr = c->x[0];
    if (addr & 3) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    pthread_mutex_lock(&klock);
    release_lock(self(), addr);
    pthread_mutex_unlock(&klock);
    c->x[0] = RC_SUCCESS;
}

static int trace_cv(void) {
    static int v = -1;
    if (v < 0) v = getenv("THESEUS_TRACE_CV") != NULL;
    return v;
}

void svc_wait_process_wide_key(ThCtx *c) {
    uint64_t addr = c->x[0], key = c->x[1];
    uint32_t tag = (uint32_t)c->x[2];
    int64_t timeout = (int64_t)c->x[3];
    if (addr & 3) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    KObj *me = self();
    pthread_mutex_lock(&klock);
    if (trace_cv()) fprintf(stderr, "[cv] t%llu wait key %#llx mutex %#llx timeout %lld\n", (unsigned long long)me->tid, (unsigned long long)key, (unsigned long long)addr, (long long)timeout);
    // The key tells signalers (who skip the call when it is zero) there are waiters; it is set
    // before the mutex is given up, or a signal made by the mutex's next owner would be lost.
    if (timeout != 0) __atomic_store_n(user32(key), 1, __ATOMIC_SEQ_CST);
    release_lock(me, addr);
    uint32_t rc = RC_TIMED_OUT;
    if (timeout != 0) {
        me->wait_kind = W_CONDVAR;
        me->key = key;
        me->addr = addr;
        me->tag = tag;
        rc = block(me, timeout);
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
}

// A signaled condition variable waiter takes its mutex, or waits for its owner.
static void cv_wake(KObj *t) {
    uint32_t prev = __atomic_load_n(user32(t->addr), __ATOMIC_SEQ_CST), v;
    do {
        v = prev ? prev | HAS_WAITERS : t->tag;
    } while (!__atomic_compare_exchange_n(user32(t->addr), &prev, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    if (!prev) {
        end_wait(t, RC_SUCCESS);
        return;
    }
    KObj *owner = tag_thread(prev & ~HAS_WAITERS);
    if (!owner) {
        end_wait(t, RC_INVALID_STATE);
        return;
    }
    t->wait_kind = W_LOCK;
    t->lock_owner = owner;
}

void svc_signal_process_wide_key(ThCtx *c) {
    uint64_t key = c->x[0];
    int32_t count = (int32_t)c->x[1];
    pthread_mutex_lock(&klock);
    int woken = 0;
    for (int n = 0; count <= 0 || n < count; n++) {
        KObj *t = best_waiter(W_CONDVAR, key, NULL, NULL);
        if (!t) break;
        cv_wake(t);
        woken++;
    }
    if (trace_cv()) fprintf(stderr, "[cv] t%llu signal key %#llx count %d woke %d\n", (unsigned long long)self()->tid, (unsigned long long)key, count, woken);
    if (!best_waiter(W_CONDVAR, key, NULL, NULL)) __atomic_store_n(user32(key), 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&klock);
    c->x[0] = RC_SUCCESS;
}

// ---- address arbiter -----------------------------------------------------------------------

void svc_wait_for_address(ThCtx *c) {
    uint64_t addr = c->x[0];
    uint32_t type = (uint32_t)c->x[1];
    int32_t value = (int32_t)c->x[2];
    int64_t timeout = (int64_t)c->x[3];
    if (addr & 3) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    if (type > 2) {
        c->x[0] = RC_INVALID_ENUM;
        return;
    }
    KObj *me = self();
    pthread_mutex_lock(&klock);
    int32_t cur = (int32_t)__atomic_load_n(user32(addr), __ATOMIC_SEQ_CST);
    if (type == 1) // DecrementAndWaitIfLessThan
        while (cur < value && !__atomic_compare_exchange_n(user32(addr), (uint32_t *)&cur, (uint32_t)(cur - 1), 0,
                                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
    int wait = type == 2 ? cur == value : cur < value;
    uint32_t rc = !wait ? RC_INVALID_STATE : timeout == 0 ? RC_TIMED_OUT : 0xffffffff;
    if (rc == 0xffffffff) {
        me->wait_kind = W_ARBITER;
        me->addr = addr;
        rc = block(me, timeout);
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
}

static void arbiter_wake(uint64_t addr, int32_t count) {
    for (int n = 0; count <= 0 || n < count; n++) {
        KObj *t = best_waiter(W_ARBITER, addr, NULL, NULL);
        if (!t) break;
        end_wait(t, RC_SUCCESS);
    }
}

void svc_signal_to_address(ThCtx *c) {
    uint64_t addr = c->x[0];
    uint32_t type = (uint32_t)c->x[1];
    int32_t value = (int32_t)c->x[2], count = (int32_t)c->x[3];
    if (addr & 3) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    if (type > 2) {
        c->x[0] = RC_INVALID_ENUM;
        return;
    }
    pthread_mutex_lock(&klock);
    uint32_t rc = RC_SUCCESS;
    if (type != 0) {
        int32_t nv = value + 1; // SignalAndIncrementIfEqual
        if (type == 2) {        // SignalAndModifyByWaitingCountIfEqual
            int n;
            best_waiter(W_ARBITER, addr, NULL, &n);
            if (count <= 0) nv = n ? value - 2 : value + 1;
            else nv = !n ? value + 1 : n <= count ? value - 1 : value;
        }
        uint32_t cur = (uint32_t)value;
        if (nv != value)
            __atomic_compare_exchange_n(user32(addr), &cur, (uint32_t)nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
        else
            cur = __atomic_load_n(user32(addr), __ATOMIC_SEQ_CST);
        if ((int32_t)cur != value) rc = RC_INVALID_STATE;
    }
    if (rc == RC_SUCCESS) arbiter_wake(addr, count);
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
}

// ---- WaitSynchronization and events --------------------------------------------------------

static int signaled(KObj *o) {
    switch (o->type) {
    case K_THREAD: return o->exited;
    case K_EVENT_R: return o->signaled;
    default: return 0;
    }
}

// Some object became signaled: every W_SYNC waiter checks its objects again.
static void sync_notify(void) {
    for (int i = 0; i < nthreads; i++)
        if (threads[i]->waiting && threads[i]->wait_kind == W_SYNC) end_wait(threads[i], RC_SUCCESS);
}

void svc_wait_synchronization(ThCtx *c) {
    const uint32_t *hs = (const uint32_t *)c->x[1];
    int32_t n = (int32_t)c->x[2];
    int64_t timeout = (int64_t)c->x[3];
    if (n < 0 || n > 0x40) {
        c->x[0] = RC_OUT_OF_RANGE;
        return;
    }
    KObj *objs[0x40], *me = self();
    pthread_mutex_lock(&klock);
    uint32_t rc = RC_SUCCESS;
    for (int i = 0; i < n && rc == RC_SUCCESS; i++)
        if (!(objs[i] = handle_get(hs[i]))) rc = RC_INVALID_HANDLE;
    int index = -1;
    while (rc == RC_SUCCESS) {
        if (me->sync_cancel) {
            me->sync_cancel = 0;
            rc = RC_CANCELLED;
            break;
        }
        for (int i = 0; i < n && index < 0; i++)
            if (signaled(objs[i])) index = i;
        if (index >= 0) break;
        if (timeout == 0) {
            rc = RC_TIMED_OUT;
            break;
        }
        // Any wake-up rechecks; the deadline restarts, so a timed wait may run long (debt.md).
        me->wait_kind = W_SYNC;
        me->sync = objs;
        me->nsync = n;
        rc = block(me, timeout);
        if (rc == RC_CANCELLED) me->sync_cancel = 0;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
    c->x[1] = index >= 0 ? (uint64_t)index : 0;
}

void svc_cancel_synchronization(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (t) {
        if (t->waiting && t->wait_kind == W_SYNC) end_wait(t, RC_CANCELLED);
        else t->sync_cancel = 1;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

KObj *event_new(const char *label) {
    KObj *r = calloc(1, sizeof *r);
    if (!r) rt_fatal("switch1: out of memory");
    r->type = K_EVENT_R;
    r->label = label;
    r->refs = 1;
    return r;
}

// With klock held, like event_clear.
void event_signal(KObj *r) {
    if (!r->signaled) {
        r->signaled = 1;
        sync_notify();
    }
}

void event_clear(KObj *r) { r->signaled = 0; }

void svc_create_event(ThCtx *c) {
    KObj *r = event_new("event"), *w = calloc(1, sizeof *w);
    if (!w) rt_fatal("switch1: out of memory");
    w->type = K_EVENT_W;
    w->peer = r;
    pthread_mutex_lock(&klock);
    uint32_t hw = handle_new(w), hr = handle_new(r); // event_new's reference is the writable end's
    pthread_mutex_unlock(&klock);
    if (!hw || !hr) rt_fatal("switch1: out of handles creating an event");
    c->x[0] = RC_SUCCESS;
    c->x[1] = hw;
    c->x[2] = hr;
}

void svc_signal_event(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *w = handle_get((uint32_t)c->x[0]);
    int ok = w && w->type == K_EVENT_W;
    if (ok) event_signal(w->peer);
    pthread_mutex_unlock(&klock);
    c->x[0] = ok ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void svc_clear_event(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *o = handle_get((uint32_t)c->x[0]);
    KObj *r = !o ? NULL : o->type == K_EVENT_W ? o->peer : o->type == K_EVENT_R ? o : NULL;
    if (r) event_clear(r);
    pthread_mutex_unlock(&klock);
    c->x[0] = r ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void svc_reset_signal(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *r = handle_get((uint32_t)c->x[0]);
    uint32_t rc = !r || r->type != K_EVENT_R ? RC_INVALID_HANDLE : !r->signaled ? RC_INVALID_STATE : RC_SUCCESS;
    if (rc == RC_SUCCESS) event_clear(r);
    pthread_mutex_unlock(&klock);
    c->x[0] = rc;
}

// ---- transfer memory -----------------------------------------------------------------------
// Services run in this process and read the memory where it is; the owner's access is not
// restricted while it is lent out (see docs/dev/debt.md).

void svc_create_transfer_memory(ThCtx *c) {
    uint64_t addr = c->x[1], size = c->x[2];
    if (addr & 0xfff) {
        c->x[0] = RC_INVALID_ADDRESS;
        return;
    }
    if (!size || size & 0xfff) {
        c->x[0] = RC_INVALID_SIZE;
        return;
    }
    KObj *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("switch1: out of memory");
    t->type = K_TRANSFER_MEMORY;
    t->addr = addr;
    t->size = size;
    c->x[0] = RC_SUCCESS;
    c->x[1] = handle_open(t);
}

// ---- threads -------------------------------------------------------------------------------

// SIGUSR1: what every thread waits for. Reads the kernel state without its lock (a debugging aid).
static void dump_waits(int sig) {
    (void)sig;
    static const char *const kinds[] = {"running", "mutex", "condition variable", "address arbiter", "objects"};
    for (int i = 0; i < nthreads; i++) {
        KObj *t = threads[i];
        if (t->exited) continue;
        fprintf(stderr, "[wait] thread %llu prio %d: %s", (unsigned long long)t->tid, t->prio,
                t->waiting ? kinds[t->wait_kind] : "running");
        if (t->waiting && (t->wait_kind == W_LOCK || t->wait_kind == W_ARBITER))
            fprintf(stderr, " %#llx", (unsigned long long)t->addr);
        if (t->waiting && t->wait_kind == W_CONDVAR)
            fprintf(stderr, " key %#llx mutex %#llx", (unsigned long long)t->key, (unsigned long long)t->addr);
        if (t->waiting && t->wait_kind == W_SYNC)
            for (int k = 0; k < t->nsync; k++) {
                KObj *o = t->sync[k];
                fprintf(stderr, "%s %s", k ? "," : "",
                        o->type == K_THREAD ? "thread" : o->label ? o->label : "?");
                if (o->type == K_THREAD) fprintf(stderr, " %llu", (unsigned long long)o->tid);
            }
        fputc('\n', stderr);
    }
}

void kernel_start(uint32_t *main_handle) {
    signal(SIGUSR1, dump_waits);
    pthread_mutex_lock(&klock);
    thread_init(&main_thread);
    main_thread.tid = next_tid++;
    main_thread.prio = cfg.main_priority;
    main_thread.core = cfg.main_core;
    main_thread.affinity = 1ull << cfg.main_core;
    main_thread.started = 1;
    *main_handle = handle_new(&main_thread);
    pthread_mutex_unlock(&klock);
    main_thread.tls = new_tls();
}

void svc_create_thread(ThCtx *c) {
    int32_t prio = (int32_t)c->x[4], core = (int32_t)c->x[5];
    if (prio < 0 || prio > 63) {
        c->x[0] = RC_INVALID_PRIORITY;
        return;
    }
    if (core == -2) core = cfg.main_core; // the process's ideal core
    if (core < 0 || core > 3) {
        c->x[0] = RC_INVALID_CORE;
        return;
    }
    KObj *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("switch1: out of memory creating a thread");
    t->prio = prio;
    t->core = core;
    t->affinity = 1ull << core;
    t->tls = new_tls();
    t->init.pc = c->x[1];
    t->init.x[0] = c->x[2];
    t->init.sp = c->x[3];
    t->init.tpidrro = t->tls;
    t->init.fpcr = c->fpcr;
    pthread_mutex_lock(&klock);
    thread_init(t);
    t->tid = next_tid++;
    uint32_t h = handle_new(t);
    pthread_mutex_unlock(&klock);
    if (!h) {
        c->x[0] = RC_OUT_OF_HANDLES;
        return;
    }
    c->x[0] = RC_SUCCESS;
    c->x[1] = h;
}

void svc_start_thread(ThCtx *c) {
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    int ok = t && !t->started;
    if (ok) t->started = 1;
    pthread_mutex_unlock(&klock);
    if (!ok) {
        c->x[0] = RC_INVALID_HANDLE;
        return;
    }
    rt_thread_spawn(&t->init, t);
    c->x[0] = RC_SUCCESS;
}

_Noreturn void svc_exit_thread(void) {
    KObj *t = self();
    pthread_mutex_lock(&klock);
    t->exited = 1;
    sync_notify();
    pthread_mutex_unlock(&klock);
    if (t == &main_thread) _exit(0); // see docs/dev/debt.md
    rt_thread_exit();
}

void svc_sleep_thread(ThCtx *c) {
    int64_t ns = (int64_t)c->x[0];
    if (ns <= 0) {
        sched_yield(); // 0, -1, -2: yield variants
    } else {
        struct timespec ts = {ns / 1000000000, ns % 1000000000};
        while (nanosleep(&ts, &ts) && errno == EINTR) {}
    }
}

// Thread properties: `which` 0 priority, 1 core mask, 2 id. Handle in x1 (x2 for the core mask).
void svc_thread_query(ThCtx *c, int which) {
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)(which == 1 ? c->x[2] : c->x[1]));
    if (t) {
        if (which == 0) c->x[1] = (uint64_t)t->prio;
        if (which == 1) c->x[1] = (uint64_t)(uint32_t)t->core, c->x[2] = t->affinity;
        if (which == 2) c->x[1] = t->tid;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void svc_set_thread_priority(ThCtx *c) {
    int32_t prio = (int32_t)c->x[1];
    if (prio < 0 || prio > 63) {
        c->x[0] = RC_INVALID_PRIORITY;
        return;
    }
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (t) t->prio = prio;
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void svc_set_thread_core_mask(ThCtx *c) {
    int32_t core = (int32_t)c->x[1];
    uint64_t mask = c->x[2];
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (t) {
        if (core == -2) t->core = cfg.main_core;
        else if (core >= 0 && core <= 3) t->core = core; // -3 keeps the ideal core, -1 has none
        if (mask) {
            t->affinity = mask;
            if (core == -1 && !(mask >> t->core & 1)) t->core = __builtin_ctzll(mask) & 3; // the thread runs inside its mask
        }
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = t ? RC_SUCCESS : RC_INVALID_HANDLE;
}

void svc_close_handle(ThCtx *c) {
    uint32_t h = (uint32_t)c->x[0];
    if (h == H_CURRENT_THREAD || h == H_CURRENT_PROCESS) {
        c->x[0] = RC_SUCCESS;
        return;
    }
    pthread_mutex_lock(&klock);
    KObj *o = handle_get(h);
    if (o) {
        handle_obj[h & 0x7fff] = NULL;
        obj_release(o);
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = o ? RC_SUCCESS : RC_INVALID_HANDLE;
}

// ---- pausing threads -------------------------------------------------------------------------

// SetThreadActivity pauses a thread cooperatively: it parks at the next svc boundary (a thread
// inside a svc, blocked or not, parks on the way out), where its context is whole. A thread that
// runs on without a svc for a while is waited for, then given up on.
static void park_if_paused(KObj *t) {
    pthread_mutex_lock(&klock);
    while (t->pause_req) {
        t->parked = 1;
        pthread_cond_broadcast(&t->pcond);
        pthread_cond_wait(&t->pcond, &klock);
    }
    t->parked = 0;
    pthread_mutex_unlock(&klock);
}

void kernel_svc_enter(ThCtx *c) {
    KObj *t = self();
    t->ctx = c;
    for (;;) {
        if (__atomic_load_n(&t->pause_req, __ATOMIC_SEQ_CST)) park_if_paused(t);
        __atomic_store_n(&t->in_svc, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&t->pause_req, __ATOMIC_SEQ_CST)) return;
        __atomic_store_n(&t->in_svc, 0, __ATOMIC_SEQ_CST);
    }
}

void kernel_svc_leave(void) {
    KObj *t = self();
    __atomic_store_n(&t->in_svc, 0, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&t->pause_req, __ATOMIC_SEQ_CST)) park_if_paused(t);
}

// SetThreadActivity(thread, activity): 0 runnable, 1 paused.
void svc_set_thread_activity(ThCtx *c) {
    uint32_t activity = (uint32_t)c->x[1];
    if (activity > 1) {
        c->x[0] = RC_INVALID_ENUM;
        return;
    }
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[0]);
    if (!t || t == self()) {
        pthread_mutex_unlock(&klock);
        c->x[0] = t ? RC_INVALID_STATE : RC_INVALID_HANDLE;
        return;
    }
    if (activity == 0) {
        __atomic_store_n(&t->pause_req, 0, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&t->pcond);
    } else {
        __atomic_store_n(&t->pause_req, 1, __ATOMIC_SEQ_CST);
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec += 5;
        while (!t->parked && !t->exited && !__atomic_load_n(&t->in_svc, __ATOMIC_SEQ_CST) && t->started)
            if (pthread_cond_timedwait(&t->pcond, &klock, &ts)) break;
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = RC_SUCCESS;
}

// GetThreadContext3(out, thread): the registers as of the thread's last svc, as a ThreadContext
// (r[29], fp, lr, sp, pc, psr, fpu[32], fpcr, fpsr, tpidr).
void svc_get_thread_context(ThCtx *c) {
    uint8_t *o = (uint8_t *)c->x[0];
    pthread_mutex_lock(&klock);
    KObj *t = thread_get((uint32_t)c->x[1]);
    const ThCtx *s = t ? (t->ctx ? t->ctx : &t->init) : NULL;
    if (s) {
        memset(o, 0, 0x320);
        memcpy(o, s->x, 31 * 8); // r0-r28, fp, lr
        memcpy(o + 0xf8, &s->sp, 8);
        memcpy(o + 0x100, &s->pc, 8);
        uint32_t psr = (uint32_t)s->n << 31 | (uint32_t)s->z << 30 | (uint32_t)s->c << 29 | (uint32_t)s->v << 28;
        memcpy(o + 0x108, &psr, 4);
        memcpy(o + 0x110, s->vreg, 32 * 16);
        memcpy(o + 0x310, &s->fpcr, 4);
        memcpy(o + 0x314, &s->fpsr, 4);
        memcpy(o + 0x318, &s->tpidr, 8);
    }
    pthread_mutex_unlock(&klock);
    c->x[0] = s ? RC_SUCCESS : RC_INVALID_HANDLE;
}
