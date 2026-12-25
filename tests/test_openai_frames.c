/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_openai_frames.c — POST /v1/frames/interpolations through the real handler, over a
 * socketpair, with a fake frames backend (no model)
 *
 *   A. json: 200, data[i] {t, b64_json} in order, each PNG the fake's blend of the keyframes;
 *      timings and usage; the backend gets the size, times and scale;
 *   B. stream: one progress event per frame (step k of n, stage interpolate), then "event: done"
 *      with the json body; a failure after a frame is an "event: error", one before any frame is
 *      plain HTTP;
 *   C. clean errors: a model the backend does not interpolate with, no backend, a keyframe over
 *      the backend's side limit, sizes that differ, a refusal by the backend (400), a backend
 *      failure (500), no multipart boundary and a bad field through oai_handle_frames (400),
 *      an empty registry (503);
 *   D. one request at a time per model: the backend runs under the model's lock;
 *   E. the client leaving stops the work at the next frame (json and stream);
 *   F. the queue: with PN_FRAMES_QUEUE_MAX=1, one running + one waiting, the next is 429
 *      queue_full with Retry-After; both admitted requests then finish;
 *   G. the capability probe follows the backend;
 *   H. 500 requests: peak RSS flat (growth under 4 MiB after a warm-up of 50).
 *
 * Red proof (by hand): drop the pthread_mutex_lock in run_frames and D fails; skip the
 * hs_client_alive check in on_frame and E fails; skip queue_enter's cap test and F fails; drop
 * the free of each frame's b64 in oai_frames_answer and H fails.
 */

#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "../src/serve/base64.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/openai_frames.h"
#include "frames_test_form.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* ---- the fake backend ---- */

#define FAKE_MAX_SIDE 64

static pn_model *const k_frames_model = (pn_model *)0x1;   /* never dereferenced */
static pn_model *const k_chat_model = (pn_model *)0x2;
static pn_frames_gen_opts g_seen;
static float g_seen_times[PN_FR_TIMES_MAX];
static int g_calls, g_frames_run;
static int g_refuse;                       /* C: refuse at once */
static int g_fail_at;                      /* B/C: fail at this frame (1-based; 0 = never) */
static int g_close_at;                     /* E: the client leaves before this frame (0 = never) */
static int g_client_fd = -1;
static pthread_mutex_t *g_expect_locked;   /* D */
static int g_lock_was_held;
static pthread_mutex_t g_block_lock = PTHREAD_MUTEX_INITIALIZER;   /* F: hold the first request */
static pthread_cond_t g_block_cond = PTHREAD_COND_INITIALIZER;
static int g_block, g_blocked;

static int fake_is_interpolator(const pn_model *m) { return m == k_frames_model; }

static int fake_max_side(const pn_model *m)
{
    (void)m;
    return FAKE_MAX_SIDE;
}

/* The in-between the fake makes: the keyframes blended at t, rounded. */
static void blend(const pn_frames_gen_opts *o, float t, uint8_t *out)
{
    size_t n = (size_t)o->width * (size_t)o->height * 3;
    for (size_t k = 0; k < n; k++)
        out[k] = (uint8_t)(o->rgb0[k] * (1.0f - t) + o->rgb1[k] * t + 0.5f);
}

static void wait_if_blocked(void)
{
    pthread_mutex_lock(&g_block_lock);
    if (g_block) {
        g_blocked = 1;
        pthread_cond_broadcast(&g_block_cond);
        while (g_block)
            pthread_cond_wait(&g_block_cond, &g_block_lock);
    }
    pthread_mutex_unlock(&g_block_lock);
}

static int fake_interpolate(pn_model *model, const pn_frames_gen_opts *opts, pn_frames_frame_fn on_frame,
                            void *user, double *head_s, char *err, size_t err_cap)
{
    (void)model;
    g_seen = *opts;
    memcpy(g_seen_times, opts->times, sizeof(float) * (size_t)opts->n_times);
    g_calls++;
    if (g_expect_locked)
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
    wait_if_blocked();
    *head_s = 0.001;
    if (g_refuse) {
        snprintf(err, err_cap, "the model refuses this size");
        return PN_FRAMES_EINVALID;
    }
    uint8_t *mid = malloc((size_t)opts->width * (size_t)opts->height * 3);
    int rc = PN_FRAMES_OK;
    for (int i = 0; i < opts->n_times && rc == PN_FRAMES_OK; i++) {
        if (g_fail_at == i + 1) {
            snprintf(err, err_cap, "the die fell over");
            rc = PN_FRAMES_ESERVER;
            break;
        }
        if (g_close_at == i + 1 && g_client_fd >= 0)
            shutdown(g_client_fd, SHUT_RDWR);   /* the client leaves */
        blend(opts, opts->times[i], mid);
        if (on_frame(i, opts->times[i], mid, user) != 0)
            rc = PN_FRAMES_ESTOPPED;
        else
            g_frames_run++;
    }
    free(mid);
    return rc;
}

static const pn_frames_backend k_fake = { fake_is_interpolator, fake_max_side, fake_interpolate };

/* ---- request plumbing ---- */

static char *drain(int fd)
{
    size_t cap = 1 << 16, len = 0;
    char *buf = malloc(cap);
    for (;;) {
        if (len + 1 >= cap) {
            char *b = realloc(buf, cap *= 2);
            if (!b)
                break;
            buf = b;
        }
        ssize_t r = read(fd, buf + len, cap - len - 1);
        if (r <= 0)
            break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    return buf;
}

/* One request: the form parsed as the handler does, answered on a worker thread while this thread
 * reads the reply. */
typedef struct {
    pthread_mutex_t *lock;
    pn_model        *model;
    const ft_body   *body;
    int              fd;
    const char      *finish;
    int              n_frames;
} job;

static void *answer_thread(void *arg)
{
    job *j = arg;
    pn_mp_form form;
    pn_fr_request freq;
    pn_fr_refusal why;
    if (pn_mp_parse(j->body->data, j->body->len, FT_BOUNDARY, &form) != PN_MP_OK)
        hs_send_openai_error(j->fd, 400, "invalid_request_error", "invalid_multipart", NULL, "form");
    else if (pn_fr_request_parse(&form, &freq, &why) != 0)
        hs_send_openai_error(j->fd, why.status, "invalid_request_error", why.code, why.param, why.message);
    else {
        oai_frames_target t = { "m", j->model, j->lock };
        j->finish = oai_frames_answer(j->fd, &t, &freq, &j->n_frames);
    }
    close(j->fd);
    return NULL;
}

static char *run(job *j)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    j->fd = sv[1];
    j->finish = NULL;
    g_client_fd = sv[0];
    pthread_t th;
    if (pthread_create(&th, NULL, answer_thread, j) != 0) {
        close(sv[0]);
        close(sv[1]);
        return strdup("");
    }
    char *reply = drain(sv[0]);
    pthread_join(th, NULL);
    close(sv[0]);
    g_client_fd = -1;
    return reply;
}

static unsigned char *g_png0, *g_png1;
static size_t g_n0, g_n1;
static pthread_mutex_t g_model_lock = PTHREAD_MUTEX_INITIALIZER;

/* The keyframes plus "name", "value" text fields (NULL-terminated). */
static ft_body form(const char *const *fields)
{
    ft_body b = { 0 };
    ft_file(&b, "image0", g_png0, g_n0);
    ft_file(&b, "image1", g_png1, g_n1);
    for (int i = 0; fields && fields[i]; i += 2)
        ft_field(&b, fields[i], fields[i + 1]);
    ft_end(&b);
    return b;
}

static char *request_on(pn_model *model, const char *const *fields, const char **finish)
{
    ft_body b = form(fields);
    job j = { &g_model_lock, model, &b, -1, NULL, 0 };
    char *r = run(&j);
    if (finish)
        *finish = j.finish;
    free(b.data);
    return r;
}

static char *request(const char *const *fields) { return request_on(k_frames_model, fields, NULL); }

static jr_value *json_after(const char *reply, const char *marker)
{
    const char *p = strstr(reply, marker);
    return p ? jr_parse(p + strlen(marker)) : NULL;
}

/* data[i]'s PNG decodes to the fake's blend at t. */
static int frame_is_blend(const jr_value *item, float t)
{
    size_t n = 0;
    unsigned char *png = pn_base64_decode(jr_as_string(jr_object_get(item, "b64_json")), &n);
    uint8_t *rgb = NULL, *a = ft_frame(12, 8, 1), *b = ft_frame(12, 8, 2), *want = malloc(12 * 8 * 3);
    int w = 0, h = 0;
    pn_frames_gen_opts o = { a, b, 12, 8, NULL, 0, 1.0f };
    blend(&o, t, want);
    int ok = png && pn_png_decode(png, n, &rgb, &w, &h, NULL) == 0 && w == 12 && h == 8 &&
             memcmp(rgb, want, 12 * 8 * 3) == 0;
    free(png), free(rgb), free(a), free(b), free(want);
    return ok;
}

static void test_json(void)
{
    const char *const f[] = { "times", "0.25,0.5,0.75", "scale", "0.5", NULL };
    char *r = request(f);
    jr_value *root = json_after(r, "\r\n\r\n");
    const jr_value *data = jr_object_get(root, "data");
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && jr_array_len(data) == 3, "A: 200 with three frames");
    CHECK(jr_as_number(jr_object_get(jr_array_get(data, 0), "t"), 0) == 0.25 &&
          jr_as_number(jr_object_get(jr_array_get(data, 2), "t"), 0) == 0.75 &&
          frame_is_blend(jr_array_get(data, 0), 0.25f) && frame_is_blend(jr_array_get(data, 2), 0.75f),
          "A: data[i] in order, each PNG the backend's frame");
    const jr_value *tm = jr_object_get(root, "timings");
    CHECK(jr_as_number(jr_object_get(tm, "head_s"), -1) == 0.001 && jr_as_number(jr_object_get(tm, "flow_s"), -1) >= 0 &&
          jr_as_number(jr_object_get(tm, "png_s"), -1) > 0 &&
          jr_as_number(jr_object_get(jr_object_get(root, "usage"), "frames"), 0) == 3, "A: timings and usage");
    CHECK(g_seen.width == 12 && g_seen.height == 8 && g_seen.n_times == 3 && g_seen_times[1] == 0.5f &&
          g_seen.scale == 0.5f, "A: the backend got the size, times and scale");
    jr_free(root);
    free(r);
}

static void test_stream(void)
{
    const char *const f[] = { "n", "3", "stream", "true", NULL };
    char *r = request(f);
    const char *p1 = strstr(r, "event: progress\ndata: {\"step\":1,\"of\":3,\"stage\":\"interpolate\"}");
    const char *p3 = strstr(r, "event: progress\ndata: {\"step\":3,\"of\":3,\"stage\":\"interpolate\"}");
    const char *done = strstr(r, "event: done\ndata: {\"created\":");
    CHECK(strstr(r, "text/event-stream") && p1 && p3 && done && p1 < p3 && p3 < done, "B: progress per frame, then done");
    jr_value *root = json_after(r, "event: done\ndata: ");
    CHECK(jr_array_len(jr_object_get(root, "data")) == 3, "B: done carries the json body");
    jr_free(root);
    free(r);
    g_fail_at = 2;
    r = request(f);
    CHECK(strstr(r, "event: progress") && strstr(r, "event: error\ndata: {\"error\":{\"message\":\"the die fell over\"") &&
          !strstr(r, "event: done"), "B: a failure after a frame is an error event");
    free(r);
    g_fail_at = 1;
    r = request(f);
    CHECK(strncmp(r, "HTTP/1.1 500", 12) == 0 && !strstr(r, "event-stream") && strstr(r, "the die fell over"),
          "B: a failure before any frame is plain HTTP 500");
    free(r);
    g_fail_at = 0;
}

static int is_error(const char *r, const char *status, const char *code)
{
    char want[64];
    snprintf(want, sizeof want, "\"code\":\"%s\"", code);
    return strncmp(r, status, strlen(status)) == 0 && strstr(r, want) != NULL;
}

static void test_errors(void)
{
    const char *const f[] = { "n", "1", NULL };
    char *r = request_on(k_chat_model, f, NULL);
    CHECK(is_error(r, "HTTP/1.1 400", "model_not_supported"), "C: a model the backend does not interpolate with");
    free(r);
    oai_frames_set_backend(NULL);
    r = request(f);
    CHECK(is_error(r, "HTTP/1.1 400", "model_not_supported"), "C: no backend");
    free(r);
    oai_frames_set_backend(&k_fake);
    unsigned char *keep0 = g_png0;
    size_t keep_n0 = g_n0;
    g_png0 = ft_png(FAKE_MAX_SIDE + 1, 8, 1, &g_n0);
    g_calls = 0;
    r = request(f);
    CHECK(is_error(r, "HTTP/1.1 400", "image_too_large") && g_calls == 0, "C: a side over the backend's limit");
    free(r);
    free(g_png0);
    g_png0 = ft_png(12, 9, 1, &g_n0);
    r = request(f);
    CHECK(is_error(r, "HTTP/1.1 400", "size_mismatch") && g_calls == 0, "C: sizes differ");
    free(r);
    free(g_png0);
    g_png0 = keep0, g_n0 = keep_n0;
    g_refuse = 1;
    r = request(f);
    CHECK(is_error(r, "HTTP/1.1 400", "invalid_value") && strstr(r, "refuses this size"), "C: the backend refuses (400)");
    free(r);
    g_refuse = 0;
}

static char *handle(mr_registry *reg, const char *content_type, const ft_body *b)
{
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = "POST";
    req.path = "/v1/frames/interpolations";
    req.body = b->data;
    req.body_len = b->len;
    req.content_type = (char *)content_type;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    oai_handle_frames(sv[1], reg, &req);
    close(sv[1]);
    char *r = drain(sv[0]);
    close(sv[0]);
    return r;
}

static void test_handler(void)
{
    mr_registry reg;
    if (mr_init(&reg) != 0) {
        CHECK(0, "C: mr_init");
        return;
    }
    const char *const ok[] = { "n", "1", NULL };
    const char *const bad[] = { "n", "99", NULL };
    ft_body b = form(ok), b2 = form(bad);
    char *r = handle(&reg, "text/plain", &b);
    CHECK(is_error(r, "HTTP/1.1 400", "invalid_multipart"), "C: no multipart boundary");
    free(r);
    r = handle(&reg, FT_CONTENT_TYPE, &b2);
    CHECK(is_error(r, "HTTP/1.1 400", "invalid_value") && strstr(r, "\"param\":\"n\""), "C: a bad field before routing");
    free(r);
    r = handle(&reg, FT_CONTENT_TYPE, &b);
    CHECK(is_error(r, "HTTP/1.1 503", "no_models_loaded"), "C: an empty registry -> 503");
    free(r);
    free(b.data);
    free(b2.data);
    mr_free(&reg);
}

static void test_serialized(void)
{
    const char *const f[] = { "n", "1", NULL };
    g_expect_locked = &g_model_lock;
    g_lock_was_held = 0;
    free(request(f));
    g_expect_locked = NULL;
    CHECK(g_lock_was_held, "D: the backend runs under the model's lock");
}

static void test_cancel(void)
{
    const char *const json[] = { "n", "5", NULL };
    const char *const stream[] = { "n", "5", "stream", "true", NULL };
    const char *finish = NULL;
    g_frames_run = 0;
    g_close_at = 3;
    free(request_on(k_frames_model, json, &finish));
    CHECK(g_frames_run == 2 && finish && strcmp(finish, "cancelled") == 0, "E: json: stops at the next frame");
    g_frames_run = 0;
    free(request_on(k_frames_model, stream, &finish));
    CHECK(g_frames_run == 2 && finish && strcmp(finish, "cancelled") == 0, "E: stream: stops at the next frame");
    g_close_at = 0;
}

typedef struct {
    ft_body b;
    job     j;
    char   *reply;
    int     done;
} bg_req;

static void *bg_thread(void *arg)
{
    bg_req *q = arg;
    q->reply = run(&q->j);
    __atomic_store_n(&q->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static bg_req *g_third;
static int third_done(void) { return __atomic_load_n(&g_third->done, __ATOMIC_ACQUIRE); }

/* Wait (at most 5 s) until `cond` holds. */
static int wait_for(int (*cond)(void))
{
    for (int i = 0; i < 5000 && !cond(); i++) {
        struct timespec ts = { 0, 1000000 };
        nanosleep(&ts, NULL);
    }
    return cond();
}

static int first_blocked(void)
{
    pthread_mutex_lock(&g_block_lock);
    int b = g_blocked;
    pthread_mutex_unlock(&g_block_lock);
    return b;
}

static int two_in_flight(void) { return oai_frames_in_flight(k_frames_model) == 2; }

static void test_queue(void)
{
    const char *const f[] = { "n", "1", NULL };
    setenv("PN_FRAMES_QUEUE_MAX", "1", 1);
    g_block = 1, g_blocked = 0;
    bg_req a = { form(f), { &g_model_lock, k_frames_model, NULL, -1, NULL, 0 }, NULL, 0 };
    bg_req b = { form(f), { &g_model_lock, k_frames_model, NULL, -1, NULL, 0 }, NULL, 0 };
    bg_req c = { form(f), { &g_model_lock, k_frames_model, NULL, -1, NULL, 0 }, NULL, 0 };
    a.j.body = &a.b, b.j.body = &b.b, c.j.body = &c.b;
    pthread_t ta, tb, tc;
    int started = pthread_create(&ta, NULL, bg_thread, &a) == 0;
    started = started && wait_for(first_blocked) && pthread_create(&tb, NULL, bg_thread, &b) == 0;
    CHECK(started && wait_for(two_in_flight), "F: one running, one waiting");
    /* The third on its own thread: if the queue wrongly admits it, it waits behind the first (blocked)
     * instead of answering, and the wait below times out rather than hanging the test. */
    g_third = &c;
    int third = started && pthread_create(&tc, NULL, bg_thread, &c) == 0;
    CHECK(third && wait_for(third_done) && c.reply && is_error(c.reply, "HTTP/1.1 429", "queue_full") &&
          strstr(c.reply, "Retry-After: 1\r\n"), "F: the next is 429 with Retry-After");
    pthread_mutex_lock(&g_block_lock);
    g_block = 0;
    pthread_cond_broadcast(&g_block_cond);
    pthread_mutex_unlock(&g_block_lock);
    if (started) {
        pthread_join(ta, NULL);
        pthread_join(tb, NULL);
    }
    if (third)
        pthread_join(tc, NULL);
    CHECK(a.reply && b.reply && strncmp(a.reply, "HTTP/1.1 200", 12) == 0 && strncmp(b.reply, "HTTP/1.1 200", 12) == 0 &&
          oai_frames_in_flight(k_frames_model) == 0, "F: both admitted requests finish; the queue empties");
    free(a.reply), free(b.reply), free(c.reply), free(a.b.data), free(b.b.data), free(c.b.data);
    unsetenv("PN_FRAMES_QUEUE_MAX");
}

static void test_probe(void)
{
    CHECK(oai_frames_model_interpolates(k_frames_model) && !oai_frames_model_interpolates(k_chat_model),
          "G: the probe follows the backend");
    oai_frames_set_backend(NULL);
    CHECK(!oai_frames_model_interpolates(k_frames_model), "G: no backend, no capability");
    oai_frames_set_backend(&k_fake);
}

static long long peak_rss_bytes(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (long long)ru.ru_maxrss;          /* bytes */
#else
    return (long long)ru.ru_maxrss * 1024;   /* KiB */
#endif
}

static void test_rss(void)
{
    unsigned char *keep0 = g_png0, *keep1 = g_png1;
    size_t k0 = g_n0, k1 = g_n1;
    g_png0 = ft_png(FAKE_MAX_SIDE, 48, 1, &g_n0);
    g_png1 = ft_png(FAKE_MAX_SIDE, 48, 2, &g_n1);
    const char *const f[] = { "n", "3", NULL };
    ft_body b = form(f);
    long long warm = 0;
    int ok = 1;
    for (int i = 0; i < 500 && ok; i++) {
        if (i == 50)
            warm = peak_rss_bytes();
        job j = { &g_model_lock, k_frames_model, &b, -1, NULL, 0 };
        char *r = run(&j);
        ok = strncmp(r, "HTTP/1.1 200", 12) == 0 && j.n_frames == 3;
        free(r);
    }
    long long grew = peak_rss_bytes() - warm;
    printf("  rss: peak grew %lld bytes over 450 requests\n", grew);
    CHECK(ok && grew < 4ll * 1024 * 1024, "H: 500 requests, peak RSS flat");
    free(b.data);
    free(g_png0), free(g_png1);
    g_png0 = keep0, g_png1 = keep1, g_n0 = k0, g_n1 = k1;
}

int main(void)
{
    signal(SIGPIPE, SIG_IGN);
    printf("test_openai_frames\n");
    g_png0 = ft_png(12, 8, 1, &g_n0);
    g_png1 = ft_png(12, 8, 2, &g_n1);
    if (!g_png0 || !g_png1) {
        fprintf(stderr, "  FAIL: fixture PNGs\n");
        return 1;
    }
    oai_frames_set_backend(&k_fake);
    test_json();
    test_stream();
    test_errors();
    test_handler();
    test_serialized();
    test_cancel();
    test_queue();
    test_probe();
    test_rss();
    free(g_png0);
    free(g_png1);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
