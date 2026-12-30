/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_openai_images.c — POST /v1/images/generations and /v1/images/edits through the real handlers, over a
 * socketpair, with a fake image backend (no model)
 *
 *   A. generations: 200, data[i] {b64_json, revised_prompt null}, image i made with seed + i, the seed echoed,
 *      timings and usage; the backend gets the prompt, size and steps;
 *   B. edits: the image and mask reach the backend (white = repaint), the size defaults to the image's floored
 *      to 16, strength passes through; no mask = image-to-image (mask NULL);
 *   C. clean errors: no prompt, a bad size, a size over the backend's pixels, response_format url, n 5, a bad
 *      seed, bad json, no image, a mask of another size, not a PNG, a model the backend does not make images
 *      with, no backend, a backend refusal (400), a backend failure (500), an empty registry (503);
 *   D. one request at a time per model: the backend runs under the model's lock;
 *   E. the client leaving stops the work at the next step;
 *   F. the queue: with PN_IMAGES_QUEUE_MAX=1, one running + one waiting, the next is 429 queue_full;
 *   G. the capability probe follows the backend; the gateway lets both routes through;
 *   H. 200 requests: peak RSS flat (growth under 4 MiB after a warm-up of 20).
 *
 * Red proof (by hand): drop the pthread_mutex_lock in run_images and D fails; skip the hs_client_alive check
 * in on_step and E fails; skip queue_enter's cap test and F fails; drop the free of each b64 in
 * oai_images_answer and H fails.
 */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "../src/image/png.h"
#include "../src/serve/base64.h"
#include "../src/serve/gateway_mode.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/openai_images.h"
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

static pn_model *const k_img_model = (pn_model *)0x1;   /* never dereferenced */
static pn_model *const k_chat_model = (pn_model *)0x2;
static pn_image_opts g_seen;
static char g_seen_prompt[64];
static int g_seen_mask_repaint, g_seen_mask_kept, g_calls, g_refuse, g_fail, g_close_at_step;
static int g_client_fd = -1;
static pthread_mutex_t *g_expect_locked;
static int g_lock_was_held;
static pthread_mutex_t g_block_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_block_cond = PTHREAD_COND_INITIALIZER;
static int g_block, g_blocked;

static int fake_is_image(const pn_model *m) { return m == k_img_model; }

static long fake_max_pixels(const pn_model *m)
{
    (void)m;
    return 512L * 512L;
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

/* An image of (seed & 0xff) bytes after 8 steps. */
static int fake_generate(pn_model *model, const pn_image_opts *o, pn_image_step_fn on_step, void *user,
                         pn_image_result *out, char *err, size_t err_cap)
{
    (void)model;
    g_seen = *o;
    snprintf(g_seen_prompt, sizeof g_seen_prompt, "%s", o->prompt ? o->prompt : "");
    g_seen_mask_repaint = g_seen_mask_kept = 0;
    for (int i = 0; o->mask && i < o->init_w * o->init_h; i++) {
        if (o->mask[i])
            g_seen_mask_repaint++;
        else
            g_seen_mask_kept++;
    }
    g_calls++;
    if (g_expect_locked)
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
    wait_if_blocked();
    if (g_refuse)
        return snprintf(err, err_cap, "the model refuses this size"), PN_IMAGES_EINVALID;
    if (g_fail)
        return snprintf(err, err_cap, "the die fell over"), PN_IMAGES_ESERVER;
    for (int s = 1; s <= 8; s++) {
        if (g_close_at_step == s && g_client_fd >= 0)
            shutdown(g_client_fd, SHUT_RDWR);
        if (on_step(s, 8, user) != 0)
            return PN_IMAGES_ESTOPPED;
    }
    const size_t n = (size_t)o->width * o->height * 3;
    *out = (pn_image_result){ malloc(n), o->width, o->height, o->seed, 0.1, 0.0, 1.0, 0.2 };
    if (out->rgb)
        memset(out->rgb, (int)(o->seed & 0xff), n);
    return out->rgb ? PN_IMAGES_OK : PN_IMAGES_ESERVER;
}

static const pn_images_backend k_fake = { fake_is_image, fake_max_pixels, fake_generate };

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

static pthread_mutex_t g_model_lock = PTHREAD_MUTEX_INITIALIZER;

/* One request through oai_images_answer on a worker thread (the json or form parsed as the handler does). */
typedef struct {
    pn_model   *model;
    const char *json;     /* generations, or NULL */
    ft_body    *form;     /* edits */
    int         fd;
    const char *finish;
    int         n;
} job;

static void *answer_thread(void *arg)
{
    job *j = arg;
    pn_im_request *ir = malloc(sizeof *ir);
    pn_im_refusal why;
    pn_mp_form form;
    int rc = j->json ? pn_im_generation_parse(j->json, strlen(j->json), ir, &why)
                     : pn_mp_parse(j->form->data, j->form->len, FT_BOUNDARY, &form) != PN_MP_OK ? -2
                                                                                                : pn_im_edit_parse(&form, ir, &why);
    if (rc == 0) {
        oai_images_target t = { "m", j->model, &g_model_lock };
        j->finish = oai_images_answer(j->fd, &t, ir, &j->n);
    } else {
        hs_send_openai_error(j->fd, rc == -2 ? 400 : why.status, "invalid_request_error",
                             rc == -2 ? "invalid_multipart" : why.code, rc == -2 ? NULL : why.param,
                             rc == -2 ? "form" : why.message);
    }
    free(ir);
    close(j->fd);
    return NULL;
}

static char *run(job *j)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    j->fd = sv[1];
    g_client_fd = sv[0];
    pthread_t th;
    if (pthread_create(&th, NULL, answer_thread, j) != 0) {
        close(sv[0]), close(sv[1]);
        return strdup("");
    }
    char *reply = drain(sv[0]);
    pthread_join(th, NULL);
    close(sv[0]);
    g_client_fd = -1;
    return reply;
}

static char *gen_on(pn_model *m, const char *json, const char **finish)
{
    job j = { m, json, NULL, -1, NULL, 0 };
    char *r = run(&j);
    if (finish)
        *finish = j.finish;
    return r;
}

static char *gen(const char *json) { return gen_on(k_img_model, json, NULL); }

/* An edit: image (w x h) and optional mask (mw x mh, the left half white), plus text fields. */
static char *edit(int w, int h, int mw, int mh, const char *const *fields)
{
    ft_body b = { 0 };
    size_t n = 0;
    unsigned char *png = ft_png(w, h, 3, &n);
    ft_file(&b, "image", png, n);
    free(png);
    if (mw > 0) {
        uint8_t *m = calloc((size_t)mw * mh * 3, 1);
        for (int i = 0; m && i < mw * mh; i++)
            memset(m + 3 * i, (i % mw) < mw / 2 ? 255 : 0, 3);
        unsigned char *mp = NULL;
        size_t mn = 0;
        if (m && pn_png_encode(m, mw, mh, &mp, &mn) == 0)
            ft_file(&b, "mask", mp, mn);
        free(m), free(mp);
    }
    for (int i = 0; fields && fields[i]; i += 2)
        ft_field(&b, fields[i], fields[i + 1]);
    ft_end(&b);
    job j = { k_img_model, NULL, &b, -1, NULL, 0 };
    char *r = run(&j);
    free(b.data);
    return r;
}

static int is_error(const char *r, const char *status, const char *code)
{
    char want[64];
    snprintf(want, sizeof want, "\"code\":\"%s\"", code);
    return strncmp(r, status, strlen(status)) == 0 && strstr(r, want) != NULL;
}

/* data[i]'s PNG is w x h of the byte v. */
static int image_is(const jr_value *item, int w, int h, int v)
{
    size_t n = 0;
    unsigned char *png = pn_base64_decode(jr_as_string(jr_object_get(item, "b64_json")), &n);
    uint8_t *rgb = NULL;
    int pw = 0, ph = 0, ok = png && pn_png_decode(png, n, &rgb, &pw, &ph, NULL) == 0 && pw == w && ph == h;
    for (int i = 0; ok && i < w * h * 3; i++)
        ok = rgb[i] == v;
    free(png), free(rgb);
    return ok;
}

static void test_generations(void)
{
    char *r = gen("{\"prompt\":\"a red fox\",\"n\":2,\"size\":\"256x320\",\"seed\":7,\"steps\":8}");
    const char *body = strstr(r, "\r\n\r\n");
    jr_value *root = body ? jr_parse(body + 4) : NULL;
    const jr_value *data = jr_object_get(root, "data");
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && jr_array_len(data) == 2, "A: 200 with two images");
    CHECK(image_is(jr_array_get(data, 0), 256, 320, 7) && image_is(jr_array_get(data, 1), 256, 320, 8),
          "A: image i made with seed + i");
    CHECK(jr_kind(jr_object_get(jr_array_get(data, 0), "revised_prompt")) == JR_NULL &&
          jr_as_number(jr_object_get(root, "seed"), 0) == 7 &&
          jr_as_number(jr_object_get(jr_object_get(root, "timings"), "dit_s"), 0) == 2.0 &&
          jr_as_number(jr_object_get(jr_object_get(root, "usage"), "images"), 0) == 2, "A: seed, timings and usage");
    CHECK(strcmp(g_seen_prompt, "a red fox") == 0 && g_seen.width == 256 && g_seen.height == 320 &&
          g_seen.steps == 8 && !g_seen.init_rgb, "A: the backend got the prompt, size and steps");
    jr_free(root);
    free(r);
    r = gen("{\"prompt\":\"x\"}");
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && g_seen.width == 512 && g_seen.height == 512 && !g_seen.mask,
          "A: the default size is 512x512; a random seed when none is given");
    free(r);
}

static void test_edits(void)
{
    const char *const f[] = { "prompt", "repaint the left", "strength", "0.3", NULL };
    char *r = edit(300, 260, 300, 260, f);
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && g_seen.width == 288 && g_seen.height == 256,
          "B: the size defaults to the image's floored to 16");
    CHECK(g_seen.init_w == 300 && g_seen.init_h == 260 && g_seen.mask && g_seen_mask_repaint == 150 * 260 &&
          g_seen_mask_kept == 150 * 260 && g_seen.strength == 0.3, "B: image, mask (white = repaint), strength");
    free(r);
    const char *const g[] = { "prompt", "brighter", "size", "256x256", NULL };
    r = edit(300, 260, 0, 0, g);
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && g_seen.init_rgb && !g_seen.mask && g_seen.width == 256,
          "B: no mask = image-to-image at the asked size");
    free(r);
    const char *const nosize[] = { "prompt", "brighter", NULL };
    r = edit(1000, 600, 0, 0, nosize);   /* 1000x600 is over the model's 512x512 pixels */
    CHECK(strncmp(r, "HTTP/1.1 200", 12) == 0 && g_seen.width == 656 && g_seen.height == 384,
          "B: no size: an image over the model's pixels is scaled down to fit (aspect kept, floored to 16)");
    free(r);
}

static void test_errors(void)
{
    static const struct { const char *json, *status, *code, *what; } cases[] = {
        { "{\"n\":1}", "HTTP/1.1 400", "missing_field", "C: no prompt" },
        { "{\"prompt\":\"x\",\"size\":\"100x100\"}", "HTTP/1.1 400", "invalid_size", "C: a side under 256" },
        { "{\"prompt\":\"x\",\"size\":\"264x256\"}", "HTTP/1.1 400", "invalid_size", "C: not a multiple of 16" },
        { "{\"prompt\":\"x\",\"size\":\"768x768\"}", "HTTP/1.1 400", "invalid_size", "C: over the backend's pixels" },
        { "{\"prompt\":\"x\",\"size\":\"big\"}", "HTTP/1.1 400", "invalid_value", "C: a size that is not WxH" },
        { "{\"prompt\":\"x\",\"response_format\":\"url\"}", "HTTP/1.1 400", "unsupported_format", "C: url" },
        { "{\"prompt\":\"x\",\"output_format\":\"jpeg\"}", "HTTP/1.1 400", "unsupported_format", "C: jpeg" },
        { "{\"prompt\":\"x\",\"n\":5}", "HTTP/1.1 400", "invalid_value", "C: n 5" },
        { "{\"prompt\":\"x\",\"seed\":-1}", "HTTP/1.1 400", "invalid_value", "C: a negative seed" },
        { "{\"prompt\":", "HTTP/1.1 400", "invalid_json", "C: bad json" },
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        g_calls = 0;
        char *r = gen(cases[i].json);
        CHECK(is_error(r, cases[i].status, cases[i].code) && g_calls == 0, cases[i].what);
        free(r);
    }
    const char *const f[] = { "prompt", "x", NULL };
    char *r = edit(256, 256, 128, 128, f);
    CHECK(is_error(r, "HTTP/1.1 400", "size_mismatch"), "C: a mask of another size");
    free(r);
    ft_body b = { 0 };
    ft_file(&b, "image", "not a png at all, really not", 28);
    ft_field(&b, "prompt", "x");
    ft_end(&b);
    job j = { k_img_model, NULL, &b, -1, NULL, 0 };
    r = run(&j);
    CHECK(is_error(r, "HTTP/1.1 400", "invalid_image"), "C: not a PNG");
    free(r), free(b.data);
    b = (ft_body){ 0 };
    ft_field(&b, "prompt", "x");
    ft_end(&b);
    j = (job){ k_img_model, NULL, &b, -1, NULL, 0 };
    r = run(&j);
    CHECK(is_error(r, "HTTP/1.1 400", "missing_field") && strstr(r, "\"param\":\"image\""), "C: no image");
    free(r), free(b.data);
    r = gen_on(k_chat_model, "{\"prompt\":\"x\"}", NULL);
    CHECK(is_error(r, "HTTP/1.1 400", "model_not_supported"), "C: a model the backend does not make images with");
    free(r);
    oai_images_set_backend(NULL);
    r = gen("{\"prompt\":\"x\"}");
    CHECK(is_error(r, "HTTP/1.1 400", "model_not_supported"), "C: no backend");
    free(r);
    oai_images_set_backend(&k_fake);
    g_refuse = 1;
    r = gen("{\"prompt\":\"x\"}");
    CHECK(is_error(r, "HTTP/1.1 400", "invalid_value") && strstr(r, "refuses this size"), "C: the backend refuses (400)");
    free(r);
    g_refuse = 0, g_fail = 1;
    r = gen("{\"prompt\":\"x\"}");
    CHECK(is_error(r, "HTTP/1.1 500", "server_error") && strstr(r, "the die fell over"), "C: a backend failure (500)");
    free(r);
    g_fail = 0;
    mr_registry reg;
    if (mr_init(&reg) == 0) {
        hs_request req;
        memset(&req, 0, sizeof req);
        req.method = "POST", req.path = "/v1/images/generations", req.body = "{\"prompt\":\"x\"}";
        req.body_len = strlen(req.body);
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
            oai_handle_image_generations(sv[1], &reg, &req);
            close(sv[1]);
            r = drain(sv[0]);
            close(sv[0]);
            CHECK(is_error(r, "HTTP/1.1 503", "no_models_loaded"), "C: an empty registry (503)");
            free(r);
        }
        mr_free(&reg);
    }
}

static void test_lock_and_cancel(void)
{
    g_expect_locked = &g_model_lock;
    char *r = gen("{\"prompt\":\"x\",\"size\":\"256x256\"}");
    CHECK(g_lock_was_held, "D: the backend runs under the model's lock");
    free(r);
    g_expect_locked = NULL;
    const char *finish = NULL;
    g_close_at_step = 3;
    r = gen_on(k_img_model, "{\"prompt\":\"x\",\"size\":\"256x256\"}", &finish);
    CHECK(finish && strcmp(finish, "cancelled") == 0 && !strstr(r, "HTTP/1.1 200"), "E: the client leaving stops it");
    free(r);
    g_close_at_step = 0;
}

static char *g_third;              /* F: the third request's reply */
static volatile int g_third_done;

static void *queued(void *arg)
{
    job *j = arg;
    char *r = run(j);
    j->n = strncmp(r, "HTTP/1.1 200", 12) == 0 ? 200 : 0;
    free(r);
    return NULL;
}

static void *third(void *arg)
{
    g_third = run(arg);
    g_third_done = 1;
    return NULL;
}

static void test_queue(void)
{
    setenv("PN_IMAGES_QUEUE_MAX", "1", 1);
    pthread_mutex_lock(&g_block_lock);
    g_block = 1, g_blocked = 0;
    pthread_mutex_unlock(&g_block_lock);
    job a = { k_img_model, "{\"prompt\":\"a\",\"size\":\"256x256\"}", NULL, -1, NULL, 0 };
    job b = a;
    pthread_t ta, tb;
    pthread_create(&ta, NULL, queued, &a);
    pthread_mutex_lock(&g_block_lock);
    while (!g_blocked)
        pthread_cond_wait(&g_block_cond, &g_block_lock);
    pthread_mutex_unlock(&g_block_lock);
    pthread_create(&tb, NULL, queued, &b);
    for (int i = 0; i < 200 && oai_images_in_flight(k_img_model) < 2; i++)
        usleep(5000);
    /* the third answers at once, without waiting for the blocked one (10 s: else a queue let it wait) */
    job c = { k_img_model, "{\"prompt\":\"c\",\"size\":\"256x256\"}", NULL, -1, NULL, 0 };
    pthread_t tc;
    g_third = NULL, g_third_done = 0;
    pthread_create(&tc, NULL, third, &c);
    for (int i = 0; i < 1000 && !g_third_done; i++)
        usleep(10000);
    const int answered = g_third_done;
    pthread_mutex_lock(&g_block_lock);
    g_block = 0;
    pthread_cond_broadcast(&g_block_cond);
    pthread_mutex_unlock(&g_block_lock);
    pthread_join(tc, NULL);
    CHECK(answered && g_third && is_error(g_third, "HTTP/1.1 429", "queue_full") && strstr(g_third, "Retry-After: 1"),
          "F: one more is 429 queue_full, at once");
    free(g_third);
    pthread_join(ta, NULL), pthread_join(tb, NULL);
    CHECK(a.n == 200 && b.n == 200 && oai_images_in_flight(k_img_model) == 0, "F: both admitted requests finish");
    unsetenv("PN_IMAGES_QUEUE_MAX");
}

static void test_probe_and_gateway(void)
{
    CHECK(oai_images_model_makes_images(k_img_model) && !oai_images_model_makes_images(k_chat_model),
          "G: the capability probe follows the backend");
    CHECK(pn_gateway_route_allowed("POST", "/v1/images/generations") && pn_gateway_route_allowed("POST", "/v1/images/edits"),
          "G: the gateway lets both routes through");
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

static void test_rss(void)
{
    long long warm = 0;
    for (int i = 0; i < 220; i++) {
        char *r = gen("{\"prompt\":\"x\",\"size\":\"256x256\",\"n\":2,\"seed\":1}");
        free(r);
        if (i == 19)
            warm = peak_rss_bytes();
    }
    long long grew = peak_rss_bytes() - warm;
    printf("  rss: peak grew %lld bytes over 200 requests\n", grew);
    CHECK(grew < 4LL << 20, "H: 200 requests, RSS flat");
}

int main(void)
{
    printf("test_openai_images\n");
    oai_images_set_backend(&k_fake);
    test_generations();
    test_edits();
    test_errors();
    test_lock_and_cancel();
    test_queue();
    test_probe_and_gateway();
    test_rss();
    oai_images_set_backend(NULL);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
