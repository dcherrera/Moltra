/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_zimage_stage.c — the k80-stage layout on a tiny synthetic Z-Image (the CPU)
 *
 *   A. roles: PN_ZIMAGE_ROLE=stage loads the text encoder and the VAE, no DiT (its forward refuses); =dit the DiT,
 *      no VAE and no encoder (they refuse); a stage makes no images; a DiT without a stage refuses;
 *   B. a DiT-role model with a loopback stage (the stage model's own functions) makes the full model's image byte
 *      for byte: text-to-image, image-to-image, inpaint;
 *   C. the same over HTTP: the stage behind oai_handle_zimage_stage on a localhost socket, the DiT through
 *      oai_zimage_stage_http, byte for byte; a body of the wrong size is 400; a stage that is gone fails cleanly.
 *      Every reply is bounded (PN_ZIMAGE_STAGE_TIMEOUT_MS), and so is the server's join: a lost reply fails fast.
 *
 * Red proof (by hand): make vae_decode's reply one float short and C fails; let a stage load its DiT
 * (zimage_load.c) and A fails. In the suite: --red-drop (the server swallows one encode's reply) and --red-stuck
 * (the server ignores the stop) must each fail within seconds.
 */
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/zimage.h"
#include "../src/serve/http_client.h"
#include "../src/serve/zimage_stage.h"
#include "zimage_tiny.h"

#define DIR "build/test_zimage_stage"
#define ZPATH DIR "/tiny_zimage.gguf"
#define W 256
#define H 256

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static tz_model TZ;

static pn_model *load_role(const char *role) {
    if (role)
        setenv("PN_ZIMAGE_ROLE", role, 1);
    pn_model *m = pn_load(ZPATH);
    unsetenv("PN_ZIMAGE_ROLE");
    return m;
}

static zim_model *zm(pn_model *m) { return m ? (zim_model *)m->weights : NULL; }

/* ---- the loopback stage: the stage model's own functions ---- */

static int lb_encode(void *ctx, const char *prompt, float **rows, int *n) {
    const int rc = zim_te_encode(ctx, prompt, rows, n);
    zim_te_unload(ctx);
    return rc;
}
static int lb_vae_encode(void *ctx, const float *p, int h, int w, int ch, float *lat) {
    (void)ch;
    return zim_vae_encode(ctx, p, h, w, lat);
}
static int lb_vae_decode(void *ctx, const float *lat, int ch, int lh, int lw, float *p) {
    (void)ch;
    return zim_vae_decode(ctx, lat, lh, lw, p);
}

/* t2i, img2img, inpaint on `a` and `b`: each byte-equal. */
static uint8_t g_init[300 * 280 * 3], g_mask[300 * 280];

static int same_images(pn_model *a, pn_model *b, const char *what) {
    pn_image_opts o[3] = { { "a red fox", W, H, 11, 0, NULL, 0, 0, 0.0, NULL },
                           { "a red fox", W, H, 11, 0, g_init, 300, 280, 0.0, NULL },
                           { "a red fox", W, H, 11, 0, g_init, 300, 280, 0.0, g_mask } };
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        pn_image_result ra = {0}, rb = {0};
        char ea[160] = "", eb[160] = "";
        const int ca = pn_image_generate(a, &o[i], NULL, NULL, &ra, ea, sizeof ea);
        const int cb = pn_image_generate(b, &o[i], NULL, NULL, &rb, eb, sizeof eb);
        const int same = ca == 0 && cb == 0 && memcmp(ra.rgb, rb.rgb, (size_t)W * H * 3) == 0;
        if (!same)
            fprintf(stderr, "  %s case %d: rc %d %d (%s / %s)\n", what, i, ca, cb, ea, eb);
        ok &= same;
        pn_image_result_free(&ra), pn_image_result_free(&rb);
    }
    return ok;
}

/* ---- the HTTP stage: a localhost listener answering through oai_handle_zimage_stage ---- */

static mr_registry g_reg;
static int g_listen = -1, g_stop, g_red;   /* g_red: 0, 1 --red-drop, 2 --red-stuck */
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static int g_done;

static void *server(void *arg) {
    (void)arg;
    int encodes = 0;
    while (!g_stop) {
        int fd = hs_accept(g_listen);
        if (fd < 0)
            continue;
        hs_request req;
        if (hs_read_request(fd, &req) == 0) {
            char c;
            if (g_red == 1 && req.path && strcmp(req.path, "/internal/zimage/encode") == 0 && ++encodes == 2)
                while (recv(fd, &c, 1, 0) > 0) {   /* the reply is lost: hold the socket until the client gives up */
                }
            else
                oai_handle_zimage_stage(fd, &g_reg, &req);
            hs_request_free(&req);
        }
        close(fd);
    }
    while (g_red == 2)
        sleep(1);
    pthread_mutex_lock(&g_mu);
    g_done = 1;
    pthread_cond_signal(&g_cv);
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

/* Join the server within `s` seconds: 1, or 0 when it is still running (left behind). */
static int join_server(pthread_t th, int s) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += s;
    pthread_mutex_lock(&g_mu);
    int rc = 0;
    while (!g_done && rc == 0)
        rc = pthread_cond_timedwait(&g_cv, &g_mu, &t);
    const int done = g_done;
    pthread_mutex_unlock(&g_mu);
    if (done)
        pthread_join(th, NULL);
    return done;
}

static int sink(const char *b, size_t n, void *u) {
    (void)b;
    *(size_t *)u += n;
    return 0;
}

int main(int argc, char **argv) {
    g_red = argc > 1 ? !strcmp(argv[1], "--red-drop") ? 1 : !strcmp(argv[1], "--red-stuck") ? 2 : -1 : 0;
    if (g_red < 0) {
        fprintf(stderr, "usage: test_zimage_stage [--red-drop | --red-stuck]\n");
        return 2;
    }
    const int io_ms = g_red ? 2000 : 20000;   /* a reply silent this long is lost; the tiny stage answers in ms */
    char io[16];
    snprintf(io, sizeof io, "%d", io_ms);
    setenv("PN_ZIMAGE_STAGE_TIMEOUT_MS", io, 1);
    printf("test_zimage_stage%s\n", g_red == 1 ? " --red-drop" : g_red == 2 ? " --red-stuck" : "");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    (void)tz_get, (void)tz_write_qwen3;
    tz_build(&TZ);
    if (tz_write(&TZ, ZPATH, NULL) != 0) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    for (int i = 0; i < 300 * 280; i++) {
        for (int k = 0; k < 3; k++)
            g_init[3 * i + k] = (uint8_t)((i * 13 + k * 71) & 0xff);
        g_mask[i] = (i % 300) >= 150;
    }
    pn_model *full = load_role(NULL), *stage = load_role("stage"), *dit = load_role("dit");
    CHECK(full && stage && dit, "A: the three roles load");
    if (!full || !stage || !dit)
        return 1;

    /* A */
    enum { LH = 8, LW = 8, NL = TZ_IN * LH * LW };
    static float x[NL], out[NL], cap[5 * TZ_CAP], img[3 * 64 * LH * LW];
    CHECK(zm(stage)->role == ZIM_ROLE_STAGE && !zm(stage)->layers[0].q.data && zm(full)->layers[0].q.data &&
          zim_dit_forward(zm(stage), x, LH, LW, 0.5f, cap, 5, out) == -1, "A: a stage holds no DiT");
    CHECK(!zm(dit)->vae.conv_in.data && zm(full)->vae.conv_in.data, "A: a DiT role holds no VAE weights");
    float *rows = NULL;
    int n = 0;
    CHECK(zm(dit)->role == ZIM_ROLE_DIT && zim_vae_decode(zm(dit), x, LH, LW, img) == -1 &&
          zim_te_encode(zm(dit), "a", &rows, &n) == -1, "A: a DiT role holds no VAE and no encoder");
    pn_image_opts o = { "a red fox", W, H, 1, 0, NULL, 0, 0, 0.0, NULL };
    pn_image_result r = {0};
    char err[160] = "";
    CHECK(pn_image_generate(stage, &o, NULL, NULL, &r, err, sizeof err) == -1 && strstr(err, "stage"),
          "A: a stage makes no images");
    CHECK(pn_image_generate(dit, &o, NULL, NULL, &r, err, sizeof err) == -1 && strstr(err, "no stage"),
          "A: a DiT without a stage refuses");

    /* B */
    static zim_stage loop;
    loop = (zim_stage){ lb_encode, lb_vae_encode, lb_vae_decode, zm(stage) };
    CHECK(zim_set_stage(zm(dit), &loop) == 0 && zim_set_stage(zm(full), &loop) == -1, "B: only a DiT takes a stage");
    CHECK(same_images(full, dit, "loopback"), "B: DiT + loopback stage == the full model (t2i, img2img, inpaint)");

    /* C */
    char e2[160];
    setenv("PN_ZIMAGE_ROLE", "stage", 1);
    const int loaded = mr_init(&g_reg) == 0 && mr_load(&g_reg, ZPATH, "zs", NULL, NULL, 0, 0, 0, 0, e2, sizeof e2) == 0;
    unsetenv("PN_ZIMAGE_ROLE");
    CHECK(loaded, "C: the stage loads into a registry");
    g_listen = hs_listen("127.0.0.1", 0);
    struct sockaddr_in a;
    socklen_t al = sizeof a;
    char ep[64] = "";
    pthread_t th;
    if (loaded && g_listen >= 0 && getsockname(g_listen, (struct sockaddr *)&a, &al) == 0 &&
        pthread_create(&th, NULL, server, NULL) == 0) {
        snprintf(ep, sizeof ep, "http://127.0.0.1:%d", ntohs(a.sin_port));
        const zim_stage *hs = oai_zimage_stage_http(ep);
        CHECK(hs && zim_set_stage(zm(dit), hs) == 0, "C: the HTTP stage");
        CHECK(same_images(full, dit, "http"), "C: DiT + HTTP stage == the full model (t2i, img2img, inpaint)");
        size_t got = 0;
        int status = 0;
        const float junk[3] = { 0 };
        hc_post_stream_timed(ep, "/internal/zimage/decode?lh=8&lw=8", (const char *)junk, sizeof junk, NULL, 2000,
                             io_ms, sink, &got, &status);
        CHECK(status == 400, "C: a body of the wrong size is 400");
        g_stop = 1;
        /* wake the accept */
        hc_post_stream_timed(ep, "/internal/zimage/encode", "x", 1, NULL, 2000, io_ms, sink, &got, &status);
        const int joined = join_server(th, 2 * io_ms / 1000 + 1);
        CHECK(joined, "C: the stage server stops (a bounded join)");
        if (!joined) {   /* a server thread still running: leave it, do not free what it holds */
            printf("FAILED: %d\n", g_failed);
            fflush(stdout);
            _exit(1);
        }
        close(g_listen);
        CHECK(pn_image_generate(dit, &o, NULL, NULL, &r, err, sizeof err) == -1 && !r.rgb,
              "C: a stage that is gone fails cleanly");
    } else {
        CHECK(0, "C: the localhost listener");
    }
    zim_set_stage(zm(dit), NULL);
    if (loaded)
        mr_free(&g_reg);
    pn_model_free(full), pn_model_free(stage), pn_model_free(dit);
    tz_free(&TZ);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
