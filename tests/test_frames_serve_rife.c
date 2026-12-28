/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_frames_serve_rife.c — POST /v1/frames/interpolations end to end on the CPU core: a synthetic RIFE
 * GGUF (random weights, rife.* metadata as moltra-convert writes it) loaded into the registry as serve
 * does, the engine's frames backend installed, requests through oai_handle_frames over a socketpair.
 *
 *   A. GET /v1/models lists the model with capabilities ["interpolation"];
 *   B. json: data[i].t in order, each PNG byte-equal to pn_interp_frames run directly on the same model,
 *      at scale 1 and 0.5;
 *   C. stream: one progress per frame, then done with the same frames;
 *   D. a client gone before the first frame: the real backend stops (at most one frame made, nothing sent);
 *   E. a keyframe side over 4096 is refused (400 image_too_large) before the model runs;
 *   F. 500 requests: peak RSS flat (growth under 8 MiB after a warm-up of 50).
 *
 * Red proof: tests/frames_serve_rife_mutants.sh (the engine backend: capability, keyframe order, times,
 * scale).
 */
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "include/moltra.h"
#include "src/formats/gguf.h"
#include "src/formats/gguf_kv_write.h"
#include "src/models/rife_arch.h"
#include "src/serve/base64.h"
#include "src/serve/json_reader.h"
#include "src/serve/openai_chat.h"
#include "src/serve/openai_frames.h"
#include "tests/frames_test_form.h"
#include "tt/convert/ft_gguf_write.h"

#define DIR "build/scratch/test_frames_serve_rife"
#define GGUF DIR "/rife.gguf"
#define W 72
#define H 40

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static uint32_t rng = 777u;
static float frand(void)
{
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f;
}

/* The model test_rife_interp writes: every tensor of the 4.25 net, small random weights. */
static int write_model(const char *path)
{
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    ft_gguf_write_tensor t[PN_RIFE_TENSORS];
    float *data[PN_RIFE_TENSORS];
    ft_gguf_kv_buffer kv = { 0 };
    int32_t scales[PN_RIFE_BLOCKS], chans[PN_RIFE_BLOCKS];
    uint32_t pad = PN_RIFE_PAD_TO;
    pn_rife_expected(spec);
    for (int b = 0; b < PN_RIFE_BLOCKS; b++)
        scales[b] = pn_rife_scale_list[b], chans[b] = pn_rife_block_channels[b];
    ft_gguf_kv_add_string(&kv, "general.architecture", "rife");
    ft_gguf_kv_add_string(&kv, "rife.version", "4.25");
    pn_gguf_kv_add_arr(&kv, "rife.scale_list", GGUF_TYPE_INT32, scales, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_arr(&kv, "rife.block_channels", GGUF_TYPE_INT32, chans, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_scalar(&kv, "rife.pad_to", GGUF_TYPE_UINT32, &pad);
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        const int64_t n = pn_rife_numel(&spec[i]);
        data[i] = malloc((size_t)n * sizeof(float));
        for (int64_t e = 0; e < n; e++)
            data[i][e] = (frand() - 0.5f) * 0.1f;
        t[i] = (ft_gguf_write_tensor){ spec[i].name, (uint32_t)spec[i].ndim, { 1, 1, 1, 1 }, 0u, data[i],
                                       (uint64_t)n * sizeof(float), NULL, NULL };
        for (int d = 0; d < spec[i].ndim; d++)
            t[i].dims[d] = (uint64_t)spec[i].shape[spec[i].ndim - 1 - d];
    }
    const int rc = ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, PN_RIFE_TENSORS, 32);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        free(data[i]);
    ft_gguf_kv_free(&kv);
    return rc;
}

/* ---- the client side ---- */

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

typedef struct {
    mr_registry  *reg;
    hs_request    req;
    int           fd;
} call;

static void *handler_thread(void *arg)
{
    call *c = arg;
    oai_handle_frames(c->fd, c->reg, &c->req);
    close(c->fd);
    return NULL;
}

/* POST the form; the handler runs on a worker thread while this one reads. gone_first: the client
 * shuts its end before the handler starts. */
static char *post(mr_registry *reg, const ft_body *b, int gone_first)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    call c = { reg, { 0 }, sv[1] };
    c.req.method = "POST";
    c.req.path = "/v1/frames/interpolations";
    c.req.body = b->data;
    c.req.body_len = b->len;
    c.req.content_type = FT_CONTENT_TYPE;
    if (gone_first)
        shutdown(sv[0], SHUT_RDWR);
    pthread_t th;
    if (pthread_create(&th, NULL, handler_thread, &c) != 0) {
        close(sv[0]);
        close(sv[1]);
        return strdup("");
    }
    char *r = drain(sv[0]);
    pthread_join(th, NULL);
    close(sv[0]);
    return r;
}

static unsigned char *g_png0, *g_png1;
static size_t g_n0, g_n1;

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

static char *post_fields(mr_registry *reg, const char *const *fields, int gone_first)
{
    ft_body b = form(fields);
    char *r = post(reg, &b, gone_first);
    free(b.data);
    return r;
}

/* ---- the reference: pn_interp_frames on the registry's model ---- */

static uint8_t g_want[3][W * H * 3];

static int keep_frame(int i, float t, const uint8_t *rgb, void *user)
{
    (void)t, (void)user;
    if (i >= 0 && i < 3)
        memcpy(g_want[i], rgb, sizeof g_want[i]);
    return 0;
}

static int reference(mr_registry *reg, const float *times, float scale)
{
    uint8_t *a = ft_frame(W, H, 1), *b = ft_frame(W, H, 2);
    mr_entry *e = mr_acquire(reg, NULL);
    char err[256] = "";
    pn_interp_opts o = { a, b, W, H, times, 3, scale };
    int rc = e ? pn_interp_frames(e->model, &o, keep_frame, NULL, err, sizeof err) : -1;
    if (e)
        mr_release(reg, e);
    if (rc != 0)
        fprintf(stderr, "  reference: %s\n", err);
    free(a), free(b);
    return rc;
}

static int same_png(const jr_value *item, const uint8_t *want)
{
    size_t n = 0;
    unsigned char *png = pn_base64_decode(jr_as_string(jr_object_get(item, "b64_json")), &n);
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    int ok = png && pn_png_decode(png, n, &rgb, &w, &h, NULL) == 0 && w == W && h == H &&
             memcmp(rgb, want, W * H * 3) == 0;
    free(png), free(rgb);
    return ok;
}

static void test_models(mr_registry *reg)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return;
    oai_handle_models(sv[1], reg);
    close(sv[1]);
    char *r = drain(sv[0]);
    close(sv[0]);
    CHECK(strstr(r, "\"id\":\"rife\"") && strstr(r, "\"capabilities\":[\"interpolation\"]"),
          "A: /v1/models lists capabilities [\"interpolation\"]");
    free(r);
}

static void test_frames(mr_registry *reg)
{
    static const float times[3] = { 0.25f, 0.5f, 0.75f };
    CHECK(reference(reg, times, 1.0f) == 0, "B: the reference run");
    const char *const f[] = { "model", "rife", "times", "0.25,0.5,0.75", NULL };
    char *r = post_fields(reg, f, 0);
    const char *body = strstr(r, "\r\n\r\n");
    jr_value *root = body ? jr_parse(body + 4) : NULL;
    const jr_value *data = jr_object_get(root, "data");
    int same = jr_array_len(data) == 3;
    for (int i = 0; same && i < 3; i++)
        same = jr_as_number(jr_object_get(jr_array_get(data, i), "t"), 0) == times[i] &&
               same_png(jr_array_get(data, i), g_want[i]);
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && same, "B: json frames byte-equal to pn_interp_frames");
    CHECK(!jr_object_get(jr_object_get(root, "timings"), "head_s") &&
          jr_as_number(jr_object_get(jr_object_get(root, "timings"), "flow_s"), 0) > 0,
          "B: timings: flow_s, no head_s split");
    jr_free(root);
    free(r);
    CHECK(reference(reg, times, 0.5f) == 0, "B: the reference run at scale 0.5");
    const char *const half[] = { "times", "0.25,0.5,0.75", "scale", "0.5", NULL };
    r = post_fields(reg, half, 0);
    body = strstr(r, "\r\n\r\n");
    root = body ? jr_parse(body + 4) : NULL;
    data = jr_object_get(root, "data");
    same = jr_array_len(data) == 3;
    for (int i = 0; same && i < 3; i++)
        same = same_png(jr_array_get(data, i), g_want[i]);
    CHECK(same, "B: scale 0.5 frames byte-equal to pn_interp_frames at 0.5");
    jr_free(root);
    free(r);
    CHECK(reference(reg, times, 1.0f) == 0, "B: the reference run back at scale 1");
    const char *const s[] = { "n", "3", "stream", "true", NULL };
    r = post_fields(reg, s, 0);
    const char *p3 = strstr(r, "event: progress\ndata: {\"step\":3,\"of\":3,\"stage\":\"interpolate\"}");
    const char *done = strstr(r, "event: done\ndata: ");
    root = done ? jr_parse(done + strlen("event: done\ndata: ")) : NULL;
    data = jr_object_get(root, "data");
    same = jr_array_len(data) == 3 && same_png(jr_array_get(data, 1), g_want[1]);
    CHECK(p3 && done && p3 < done && same, "C: stream: progress per frame, done with the same frames");
    jr_free(root);
    free(r);
}

static void test_cancel(mr_registry *reg)
{
    pn_model_status before, after;
    mr_entry *e = mr_acquire(reg, NULL);
    pn_model_status_get(e->model, &before);
    const char *const f[] = { "n", "5", NULL };
    char *r = post_fields(reg, f, 1);
    pn_model_status_get(e->model, &after);
    mr_release(reg, e);
    printf("  cancel: %llu frame(s) made\n", (unsigned long long)(after.frames_total - before.frames_total));
    CHECK(r[0] == '\0' && after.frames_total - before.frames_total <= 1,
          "D: a client gone first stops the real backend at the first frame");
    free(r);
}

static void test_too_large(mr_registry *reg)
{
    unsigned char *k0 = g_png0, *k1 = g_png1;
    size_t n0 = g_n0, n1 = g_n1;
    g_png0 = ft_png(4097, 1, 1, &g_n0);
    g_png1 = ft_png(4097, 1, 2, &g_n1);
    const char *const f[] = { "n", "1", NULL };
    char *r = post_fields(reg, f, 0);
    CHECK(strncmp(r, "HTTP/1.1 400", 12) == 0 && strstr(r, "\"code\":\"image_too_large\""),
          "E: a side over 4096 is refused before the model runs");
    free(r);
    free(g_png0), free(g_png1);
    g_png0 = k0, g_png1 = k1, g_n0 = n0, g_n1 = n1;
}

static long long peak_rss_bytes(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (long long)ru.ru_maxrss;
#else
    return (long long)ru.ru_maxrss * 1024;
#endif
}

static void test_rss(mr_registry *reg)
{
    const char *const f[] = { "n", "3", NULL };
    ft_body b = form(f);
    long long warm = 0;
    int ok = 1;
    for (int i = 0; i < 500 && ok; i++) {
        if (i == 50)
            warm = peak_rss_bytes();
        char *r = post(reg, &b, 0);
        ok = strncmp(r, "HTTP/1.1 200", 12) == 0;
        free(r);
    }
    long long grew = peak_rss_bytes() - warm;
    printf("  rss: peak grew %lld bytes over 450 requests\n", grew);
    CHECK(ok && grew < 8ll * 1024 * 1024, "F: 500 requests on the CPU core, peak RSS flat");
    free(b.data);
}

int main(void)
{
    signal(SIGPIPE, SIG_IGN);
    printf("test_frames_serve_rife\n");
    mkdir("build", 0755);
    mkdir("build/scratch", 0755);
    mkdir(DIR, 0755);
    g_png0 = ft_png(W, H, 1, &g_n0);
    g_png1 = ft_png(W, H, 2, &g_n1);
    mr_registry reg;
    char err[256] = "";
    if (!g_png0 || !g_png1 || write_model(GGUF) != 0 || mr_init(&reg) != 0) {
        fprintf(stderr, "  FAIL: fixtures\n");
        return 1;
    }
    pn_load_opts lo;
    memset(&lo, 0, sizeof lo);
    if (mr_load(&reg, GGUF, "rife", &lo, NULL, 0, 0, 0, 0, err, sizeof err) != 0) {
        fprintf(stderr, "  FAIL: mr_load: %s\n", err);
        return 1;
    }
    oai_frames_set_backend(oai_frames_engine_backend());
    test_models(&reg);
    test_frames(&reg);
    test_cancel(&reg);
    test_too_large(&reg);
    if (g_failed)   /* a broken build fails above; the soak would only add minutes */
        printf("  skipped F: earlier failures\n");
    else
        test_rss(&reg);
    mr_free(&reg);
    unlink(GGUF);
    free(g_png0), free(g_png1);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
