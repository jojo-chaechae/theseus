// IPC: HIPC messages carrying CMIF requests, from the title to services implemented here.
// The kernel's part (descriptors, handles) and the service framework's part (CMIF headers,
// domains, control requests) are both done in place on the message buffer: a request is parsed
// into a Req, the service fills in the reply, and the reply overwrites the request.
#include "horizon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MSG_SIZE 0x100
#define CMIF_IN 0x49434653u  // "SFCI"
#define CMIF_OUT 0x4f434653u // "SFCO"
#define POINTER_BUFFER_SIZE 0x8000

static int trace = -1;

#define PERF_IPC 64
typedef struct {
    const char *name;
    uint64_t calls, ns;
} PerfIpc;
static PerfIpc perf_ipc[PERF_IPC];

void perf_ipc_note(const char *name, uint64_t ns) {
    for (int i = 0; i < PERF_IPC; i++) {
        if (!perf_ipc[i].name) {
            perf_ipc[i].name = name;
            perf_ipc[i].calls = 1;
            perf_ipc[i].ns = ns;
            return;
        }
        if (!strcmp(perf_ipc[i].name, name)) {
            perf_ipc[i].calls++;
            perf_ipc[i].ns += ns;
            return;
        }
    }
}

void perf_ipc_dump(void) {
    PerfIpc top[10] = {{0}};
    for (int i = 0; i < PERF_IPC; i++) {
        if (!perf_ipc[i].calls) continue;
        for (int k = 0; k < 10; k++)
            if (perf_ipc[i].ns > top[k].ns) {
                for (int j = 9; j > k; j--) top[j] = top[j - 1];
                top[k] = perf_ipc[i];
                break;
            }
        perf_ipc[i] = (PerfIpc){0};
    }
    for (int k = 0; k < 10 && top[k].calls; k++)
        rt_log("[ipc] %-20s calls=%llu time=%.1fms\n", top[k].name, (unsigned long long)top[k].calls, top[k].ns / 1e6);
}

static void service_call(SObj *o, Req *r) {
    if (!perf_active() || !perf_main_thread()) {
        o->handle(o, r);
        return;
    }
    uint64_t t0 = pal_now_ns();
    o->handle(o, r);
    perf_ipc_note(o->name, pal_now_ns() - t0);
}

SObj *sobj_new(const char *name, Handler h, void *state) {
    SObj *o = calloc(1, sizeof *o);
    if (!o) rt_fatal("switch1: out of memory");
    o->name = name;
    o->handle = h;
    o->state = state;
    o->refs = 1;
    return o;
}

uint32_t session_new(SObj *o) {
    KObj *s = calloc(1, sizeof *s);
    if (!s) rt_fatal("switch1: out of memory");
    s->type = K_SESSION;
    s->obj = o;
    pthread_mutex_lock(&klock);
    uint32_t h = handle_new(s);
    pthread_mutex_unlock(&klock);
    if (!h) rt_fatal("switch1: out of handles opening a session to %s", o->name);
    return h;
}

// ---- request helpers -------------------------------------------------------------------------

// The thread whose request is being served, per host thread (no ELF TLS: see theseus/pal.h).
static pthread_key_t request_key;
static int request_key_made;
static void request_key_make(void) { pthread_key_create(&request_key, NULL); }

_Noreturn void unknown_cmd(SObj *self, Req *r) {
    rt_once(&request_key_made, request_key_make);
    const ThCtx *request_ctx = pthread_getspecific(request_key);
    rt_fatal("switch1: %s: command %u is not implemented (payload %u bytes; caller lr %#llx, request pc %#llx)", self->name, r->cmd,
             r->in_size, request_ctx ? (unsigned long long)request_ctx->x[30] : 0ull, request_ctx ? (unsigned long long)request_ctx->pc : 0ull);
}

uint32_t in_u32(Req *r, uint32_t off) {
    if (off + 4 > r->in_size) rt_fatal("switch1: command %u: input too short", r->cmd);
    uint32_t v;
    memcpy(&v, r->in + off, 4);
    return v;
}

uint64_t in_u64(Req *r, uint32_t off) {
    if (off + 8 > r->in_size) rt_fatal("switch1: command %u: input too short", r->cmd);
    uint64_t v;
    memcpy(&v, r->in + off, 8);
    return v;
}

void *out_reserve(Req *r, uint32_t size) {
    uint32_t at = (r->out_size + 3) & ~3u;
    if (at + size > sizeof r->out) rt_fatal("switch1: command %u: reply too long", r->cmd);
    r->out_size = at + size;
    memset(r->out + at, 0, size);
    return r->out + at;
}

void out_u32(Req *r, uint32_t v) { memcpy(out_reserve(r, 4), &v, 4); }

void out_u64(Req *r, uint64_t v) {
    r->out_size = (r->out_size + 7) & ~7u;
    memcpy(out_reserve(r, 8), &v, 8);
}

void out_object(Req *r, SObj *o) {
    if (r->nout_obj == 8) rt_fatal("switch1: command %u: too many objects", r->cmd);
    r->out_obj[r->nout_obj++] = o;
}

void out_copy_handle(Req *r, uint32_t h) {
    if (r->nout_copy == 8) rt_fatal("switch1: command %u: too many handles", r->cmd);
    r->out_copy[r->nout_copy++] = h;
}

void out_move_handle(Req *r, uint32_t h) {
    if (r->nout_move == 8) rt_fatal("switch1: command %u: too many handles", r->cmd);
    r->out_move[r->nout_move++] = h;
}

Buf buf_in(Req *r, int i) { return r->a[i].size ? r->a[i] : r->x[i]; }
Buf buf_out(Req *r, int i) { return r->b[i].size ? r->b[i] : r->c[i]; }

// ---- the service framework's control requests ------------------------------------------------

// Called with klock held.
static int dom_add(struct Domain *d, SObj *o) {
    for (int i = 0; i < d->n; i++)
        if (!d->objs[i]) {
            d->objs[i] = o;
            return i + 1;
        }
    SObj **v = realloc(d->objs, (size_t)(d->n + 16) * sizeof *v);
    if (!v) rt_fatal("switch1: out of memory");
    memset(v + d->n, 0, 16 * sizeof *v);
    d->objs = v;
    d->n += 16;
    return dom_add(d, o);
}

// The domain object with this id, or NULL. Called with klock held.
static SObj *dom_get(struct Domain *d, uint32_t id) {
    return d && id && (int)id <= d->n ? d->objs[id - 1] : NULL;
}

SObj *in_object(Req *r, int i) {
    if (i >= (r->dom ? r->nin_obj : r->nmove)) rt_fatal("switch1: a request passes no object %d", i);
    SObj *o;
    pthread_mutex_lock(&klock);
    if (r->dom) {
        o = dom_get(r->dom, r->in_obj[i]);
    } else {
        KObj *k = handle_get(r->move_h[i]);
        o = k && k->type == K_SESSION ? k->obj : NULL;
    }
    pthread_mutex_unlock(&klock);
    if (!o) rt_fatal("switch1: a request passes an object that does not exist");
    return o;
}

static uint32_t session_clone(KObj *s) {
    if (!s->dom) return session_new(s->obj);
    KObj *n = calloc(1, sizeof *n);
    if (!n) rt_fatal("switch1: out of memory");
    n->type = K_SESSION;
    n->obj = s->obj;
    pthread_mutex_lock(&klock);
    n->dom = s->dom;
    s->dom->refs++;
    pthread_mutex_unlock(&klock);
    return handle_open(n);
}

static void control(KObj *s, Req *r) {
    switch (r->cmd) {
    case 0: { // ConvertCurrentObjectToDomain
        if (s->dom) rt_fatal("switch1: %s: session is already a domain", s->obj->name);
        struct Domain *d = calloc(1, sizeof *d);
        if (!d) rt_fatal("switch1: out of memory");
        d->refs = 1;
        pthread_mutex_lock(&klock);
        s->dom = d;
        int id = dom_add(d, s->obj);
        pthread_mutex_unlock(&klock);
        out_u32(r, (uint32_t)id);
        return;
    }
    case 1: { // CopyFromCurrentDomain
        uint32_t id = in_u32(r, 0);
        pthread_mutex_lock(&klock);
        SObj *o = dom_get(s->dom, id);
        pthread_mutex_unlock(&klock);
        if (!o) rt_fatal("switch1: CopyFromCurrentDomain of unknown object %u", id);
        out_move_handle(r, session_new(o));
        return;
    }
    case 2: // CloneCurrentObject
    case 4: // CloneCurrentObjectEx
        out_move_handle(r, session_clone(s));
        return;
    case 3: // QueryPointerBufferSize
        out_u32(r, POINTER_BUFFER_SIZE);
        return;
    }
    rt_fatal("switch1: control request %u is not implemented", r->cmd);
}

// ---- messages --------------------------------------------------------------------------------

static Buf static_desc(const uint32_t *p, uint32_t *index) {
    *index = p[0] & 0x3f;
    uint64_t addr = p[1] | (uint64_t)((p[0] >> 12) & 0xf) << 32 | (uint64_t)((p[0] >> 6) & 0x3f) << 36;
    return (Buf){addr, p[0] >> 16};
}

static Buf buffer_desc(const uint32_t *p) {
    uint64_t size = p[0] | (uint64_t)((p[2] >> 24) & 0xf) << 32;
    uint64_t addr = p[1] | (uint64_t)((p[2] >> 28) & 0xf) << 32 | (uint64_t)((p[2] >> 2) & 0x3fffff) << 36;
    return (Buf){addr, size};
}

void svc_send_sync_request(ThCtx *c, uint64_t msg, uint32_t handle) {
    pthread_mutex_lock(&klock);
    KObj *s = handle_get(handle);
    if (s && s->type != K_SESSION) s = NULL;
    pthread_mutex_unlock(&klock);
    if (!s) {
        c->x[0] = RC_INVALID_HANDLE;
        return;
    }
    if (trace < 0) trace = getenv("THESEUS_TRACE_IPC") != NULL;
    rt_once(&request_key_made, request_key_make);
    pthread_setspecific(request_key, c);

    uint32_t *m = (uint32_t *)msg;
    Req r;
    memset(&r, 0, sizeof r);
    r.dom = s->dom;
    uint32_t type = m[0] & 0xffff;
    int nx = (m[0] >> 16) & 15, na = (m[0] >> 20) & 15, nb = (m[0] >> 24) & 15, nw = (m[0] >> 28) & 15;
    uint32_t ndata = m[1] & 0x3ff, c_mode = (m[1] >> 10) & 15, c_off = (m[1] >> 20) & 0x7ff;
    if (nw) rt_fatal("switch1: exchange (W) buffers are not implemented");
    const uint32_t *p = m + 2;
    if (m[1] >> 31) {
        uint32_t sh = *p++;
        r.ncopy = (sh >> 1) & 15;
        r.nmove = (sh >> 5) & 15;
        if (r.ncopy > 8 || r.nmove > 8) rt_fatal("switch1: too many handles in a request");
        if (sh & 1) {
            r.pid = 0x51; // the kernel fills in the sender's process id
            p += 2;
        }
        for (int i = 0; i < r.ncopy; i++) r.copy_h[i] = *p++;
        for (int i = 0; i < r.nmove; i++) r.move_h[i] = *p++;
    }
    for (int i = 0; i < nx; i++, p += 2) {
        uint32_t idx;
        Buf b = static_desc(p, &idx);
        r.x[idx & 15] = b;
        if ((int)(idx & 15) >= r.nx) r.nx = (int)(idx & 15) + 1;
    }
    for (int i = 0; i < na; i++, p += 3) r.a[r.na++] = buffer_desc(p);
    for (int i = 0; i < nb; i++, p += 3) r.b[r.nb++] = buffer_desc(p);
    const uint32_t *raw = p;
    if (c_mode >= 2) {
        const uint32_t *e = c_off ? m + c_off : raw + ndata;
        int n = c_mode == 2 ? 1 : (int)c_mode - 2;
        for (int i = 0; i < n && i < 16; i++, e += 2)
            r.c[r.nc++] = (Buf){e[0] | (uint64_t)(e[1] & 0xffff) << 32, e[1] >> 16};
    }

    if (type == 2) { // Close: the client closes its handle next
        c->x[0] = RC_SUCCESS;
        return;
    }
    if (type >= 16) { // TIPC: the command is the message type less 16, and the raw data has no CMIF framing
        r.cmd = type - 16;
        r.in = (const uint8_t *)raw;
        r.in_size = ndata * 4;
        if (trace) rt_log("[ipc] tipc %s %u\n", s->obj->name, r.cmd);
        service_call(s->obj, &r);
        if (trace && r.rc) rt_log("[ipc]   -> result %#x\n", r.rc);
        int nm = r.nout_move + r.nout_obj;
        if (nm > 8) rt_fatal("switch1: too many handles in a reply");
        for (int i = 0; i < r.nout_obj; i++) r.out_move[r.nout_move + i] = session_new(r.out_obj[i]);
        uint32_t *q = m + 2;
        int special = r.nout_copy || nm;
        if (special) {
            *q++ = (uint32_t)r.nout_copy << 1 | (uint32_t)nm << 5;
            for (int i = 0; i < r.nout_copy; i++) *q++ = r.out_copy[i];
            for (int i = 0; i < nm; i++) *q++ = r.out_move[i];
        }
        uint32_t out_size = (r.out_size + 3) & ~3u;
        if ((uint8_t *)(q + 1) + out_size > (uint8_t *)m + MSG_SIZE) rt_fatal("switch1: tipc reply too long");
        *q++ = r.rc;
        memcpy(q, r.out, out_size);
        m[0] = 0;
        m[1] = 1 + out_size / 4 | (special ? 1u << 31 : 0);
        c->x[0] = RC_SUCCESS;
        return;
    }
    if (type != 4 && type != 5 && type != 6 && type != 7)
        rt_fatal("switch1: IPC message type %u (to %s, handle %#x, words %08x %08x %08x %08x, pc %#llx) is not implemented", type,
                 s->obj ? s->obj->name : "?", handle, m[0], m[1], m[2], m[3], (unsigned long long)c->pc);
    int is_control = type == 5 || type == 7;
    int in_domain = s->dom && !is_control;

    const uint8_t *data = (const uint8_t *)(((uint64_t)raw + 15) & ~15ull);
    const uint8_t *end = (const uint8_t *)(raw + ndata);
    SObj *target = s->obj;
    if (in_domain) {
        uint8_t dtype = data[0];
        r.nin_obj = data[1];
        uint16_t dsize;
        uint32_t id;
        memcpy(&dsize, data + 2, 2);
        memcpy(&id, data + 4, 4);
        pthread_mutex_lock(&klock);
        target = dom_get(s->dom, id);
        if (target && dtype == 2) s->dom->objs[id - 1] = NULL; // close the object
        pthread_mutex_unlock(&klock);
        if (!target) rt_fatal("switch1: request to unknown domain object %u", id);
        if (dtype == 2) {
            m[0] = 0;
            m[1] = 0;
            c->x[0] = RC_SUCCESS;
            return;
        }
        if (dtype != 1) rt_fatal("switch1: domain message type %u is not implemented", dtype);
        data += 16;
        if (r.nin_obj > 8) rt_fatal("switch1: too many objects in a request");
        for (int i = 0; i < r.nin_obj; i++) memcpy(&r.in_obj[i], data + dsize + 4 * i, 4);
        end = data + dsize;
    }
    uint32_t magic;
    memcpy(&magic, data, 4);
    if (magic != CMIF_IN) rt_fatal("switch1: request to %s without a CMIF header", target->name);
    memcpy(&r.cmd, data + 8, 4);
    r.in = data + 16;
    r.in_size = end > r.in ? (uint32_t)(end - r.in) : 0;

    if (trace) rt_log("[ipc] %s%s %u\n", is_control ? "control " : "", target->name, r.cmd);
    if (is_control) control(s, &r);
    else service_call(target, &r);
    if (trace && r.rc) rt_log("[ipc]   -> result %#x\n", r.rc);

    // The reply. Objects go into the domain, or out as sessions (before other moved handles).
    uint32_t objs[8];
    int nmove = r.nout_move;
    for (int i = 0; i < r.nout_obj; i++) {
        if (in_domain) {
            pthread_mutex_lock(&klock);
            objs[i] = (uint32_t)dom_add(s->dom, r.out_obj[i]);
            pthread_mutex_unlock(&klock);
        } else {
            objs[i] = session_new(r.out_obj[i]);
        }
    }
    if (!in_domain) {
        memmove(r.out_move + r.nout_obj, r.out_move, (size_t)r.nout_move * 4);
        memcpy(r.out_move, objs, (size_t)r.nout_obj * 4);
        nmove += r.nout_obj;
        if (nmove > 8) rt_fatal("switch1: too many handles in a reply");
    }
    uint32_t *o = m;
    uint32_t *q = o + 2;
    int special = r.nout_copy || nmove;
    if (special) {
        *q++ = (uint32_t)r.nout_copy << 1 | (uint32_t)nmove << 5;
        for (int i = 0; i < r.nout_copy; i++) *q++ = r.out_copy[i];
        for (int i = 0; i < nmove; i++) *q++ = r.out_move[i];
    }
    uint32_t *oraw = q;
    uint8_t *d = (uint8_t *)(((uint64_t)oraw + 15) & ~15ull);
    memset(oraw, 0, (size_t)(d - (uint8_t *)oraw));
    uint32_t out_size = (r.out_size + 3) & ~3u;
    uint8_t *stop = d + (in_domain ? 16 : 0) + 16 + out_size + (in_domain ? 4 * (uint32_t)r.nout_obj : 0);
    if (stop > (uint8_t *)m + MSG_SIZE) rt_fatal("switch1: %s command %u: reply too long", target->name, r.cmd);
    if (in_domain) {
        uint32_t h[4] = {(uint32_t)r.nout_obj, 0, 0, 0};
        memcpy(d, h, 16);
        d += 16;
    }
    uint32_t hdr[4] = {CMIF_OUT, 0, r.rc, 0};
    memcpy(d, hdr, 16);
    memcpy(d + 16, r.out, out_size);
    if (in_domain) memcpy(d + 16 + out_size, objs, 4 * (size_t)r.nout_obj);
    o[0] = 0;
    o[1] = (uint32_t)((stop - (uint8_t *)oraw + 3) / 4) | (special ? 1u << 31 : 0);
    c->x[0] = RC_SUCCESS;
}

void svc_connect_to_named_port(ThCtx *c) {
    char name[13] = {0};
    memcpy(name, (const char *)c->x[1], 12);
    if (strcmp(name, "sm:") != 0) rt_fatal("switch1: named port \"%s\" is not implemented", name);
    static SObj *sm;
    pthread_mutex_lock(&klock);
    if (!sm) sm = sm_open();
    pthread_mutex_unlock(&klock);
    c->x[0] = RC_SUCCESS;
    c->x[1] = session_new(sm);
}
