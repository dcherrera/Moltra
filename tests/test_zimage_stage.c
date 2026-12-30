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
 *
 * Red proof (by hand): make vae_decode's reply one float short and C fails; let a stage load its DiT
 * (zimage_load.c) and A fails.
 */
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
static int g_listen = -1, g_stop;

static void *server(void *arg) {
    (void)arg;
    while (!g_stop) {
        int fd = hs_accept(g_listen);
        if (fd < 0)
            continue;
        hs_request req;
        if (hs_read_request(fd, &req) == 0) {
            oai_handle_zimage_stage(fd, &g_reg, &req);
            hs_request_free(&req);
        }
        close(fd);
    }
    return NULL;
}

static int sink(const char *b, size_t n, void *u) {
    (void)b;
    *(size_t *)u += n;
    return 0;
}

int main(void) {
    printf("test_zimage_stage\n");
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
        hc_post_stream(ep, "/internal/zimage/decode?lh=8&lw=8", (const char *)junk, sizeof junk, NULL, 2000, sink, &got,
                       &status);
        CHECK(status == 400, "C: a body of the wrong size is 400");
        g_stop = 1;
        hc_post_stream(ep, "/internal/zimage/encode", "x", 1, NULL, 2000, sink, &got, &status);   /* wake accept */
        pthread_join(th, NULL);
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
