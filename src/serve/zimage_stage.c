/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_stage.c
 * @brief  The k80-stage wire: the stage's /internal/zimage handler and the DiT side's HTTP client
 *         (see zimage_stage.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage_stage.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/engine.h"
#include "http_client.h"

#define ZS_SIDE_MAX 2048
#define ZS_CONNECT_MS 2000
#define ZS_IO_MS 600000   /* a reply silent this long is lost (the die's first encode is ~180 s) */

static const char *const k_paths[] = { "/internal/zimage/encode", "/internal/zimage/vae_encode",
                                       "/internal/zimage/decode" };

/* Which route (0..2), or -1. */
static int route_of(const char *path)
{
    const size_t n = path ? strcspn(path, "?") : 0;
    for (int i = 0; i < 3; i++)
        if (strlen(k_paths[i]) == n && strncmp(path, k_paths[i], n) == 0)
            return i;
    return -1;
}

int oai_zimage_stage_path(const char *path) { return route_of(path) >= 0; }

/* The query's integer `key` in 1..ZS_SIDE_MAX, or 0. */
static int query_int(const char *path, const char *key)
{
    const char *q = path ? strchr(path, '?') : NULL;
    const size_t kl = strlen(key);
    for (const char *p = q; p && *p; p = strchr(p + 1, '&')) {
        if (strncmp(p + 1, key, kl) == 0 && p[1 + kl] == '=') {
            long v = strtol(p + 2 + kl, NULL, 10);
            return v >= 1 && v <= ZS_SIDE_MAX ? (int)v : 0;
        }
    }
    return 0;
}

static void bad(int fd, const char *code, const char *msg)
{
    hs_send_openai_error(fd, 400, "invalid_request_error", code, NULL, msg);
}

/* One request on the stage model (its lock held). */
static void answer(int fd, zim_model *m, int route, const hs_request *req)
{
    char *reply = NULL;
    size_t len = 0;
    if (route == 0) {
        char *prompt = malloc(req->body_len + 1);
        float *rows = NULL;
        int n = 0;
        if (prompt)
            memcpy(prompt, req->body ? req->body : "", req->body_len), prompt[req->body_len] = '\0';
        const int rc = prompt && req->body_len ? zim_te_encode(m, prompt, &rows, &n) : -1;
        if (!zim_te_resident(m))
            zim_te_unload(m);   /* a stage sharing its die with the DiT (PN_ZIMAGE_TE_RESIDENT=0) */
        free(prompt);
        if (rc != 0) {
            free(rows);
            bad(fd, "invalid_value", "the prompt could not be encoded");
            return;
        }
        const int32_t hdr[2] = { n, m->te_hidden };
        len = sizeof hdr + (size_t)n * m->te_hidden * sizeof(float);
        if ((reply = malloc(len))) {
            memcpy(reply, hdr, sizeof hdr);
            memcpy(reply + sizeof hdr, rows, len - sizeof hdr);
        }
        free(rows);
    } else if (route == 1) {
        const int h = query_int(req->path, "h"), w = query_int(req->path, "w");
        if (!h || !w || h % 8 || w % 8 || req->body_len != (size_t)3 * h * w * sizeof(float)) {
            bad(fd, "invalid_size", "vae_encode takes ?h=&w= (multiples of 8) and 3*h*w floats");
            return;
        }
        len = (size_t)m->vae.latent_ch * (h / 8) * (w / 8) * sizeof(float);
        if ((reply = malloc(len)) && zim_vae_encode(m, (const float *)(const void *)req->body, h, w, (float *)(void *)reply) != 0) {
            free(reply);
            hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "the VAE encode failed");
            return;
        }
    } else {
        const int lh = query_int(req->path, "lh"), lw = query_int(req->path, "lw");
        if (!lh || !lw || req->body_len != (size_t)m->vae.latent_ch * lh * lw * sizeof(float)) {
            bad(fd, "invalid_size", "decode takes ?lh=&lw= and latent_ch*lh*lw floats");
            return;
        }
        len = (size_t)3 * 64 * lh * lw * sizeof(float);
        if ((reply = malloc(len)) && zim_vae_decode(m, (const float *)(const void *)req->body, lh, lw, (float *)(void *)reply) != 0) {
            free(reply);
            hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "the VAE decode failed");
            return;
        }
    }
    if (!reply)
        hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "out of memory");
    else
        hs_send_body(fd, 200, "application/octet-stream", reply, len);
    free(reply);
}

void oai_handle_zimage_stage(int client_fd, mr_registry *reg, const hs_request *req)
{
    const int route = route_of(req->path);
    mr_entry *e = route >= 0 ? mr_acquire(reg, NULL) : NULL;
    zim_model *m = e && e->model && e->model->config.arch == PN_ARCH_ZIMAGE ? (zim_model *)e->model->weights : NULL;
    if (!m || m->role != ZIM_ROLE_STAGE) {
        bad(client_fd, "model_not_supported", "no Z-Image stage is loaded here (PN_ZIMAGE_ROLE=stage)");
    } else {
        pthread_mutex_lock(&e->gen_lock);
        answer(client_fd, m, route, req);
        pthread_mutex_unlock(&e->gen_lock);
    }
    if (e)
        mr_release(reg, e);
}

/* ---- the client ---- */

typedef struct {
    char  *data;
    size_t len, cap;
    int    oom;
} zs_buf;

static int sink(const char *bytes, size_t n, void *user)
{
    zs_buf *b = user;
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 1 << 16;
        while (cap < b->len + n)
            cap *= 2;
        char *d = realloc(b->data, cap);
        if (!d)
            return b->oom = 1;
        b->data = d, b->cap = cap;
    }
    memcpy(b->data + b->len, bytes, n);
    b->len += n;
    return 0;
}

/* POST to the stage; 0 with the reply in *out (malloc'd, free it), or -1. */
static int post(const char *endpoint, const char *path, const void *body, size_t n, zs_buf *out)
{
    int status = 0;
    *out = (zs_buf){ 0 };
    const char *e = getenv("PN_ZIMAGE_STAGE_TIMEOUT_MS");
    const int io_ms = e && atoi(e) > 0 ? atoi(e) : ZS_IO_MS;
    hc_result r = hc_post_stream_timed(endpoint, path, body, n, "Content-Type: application/octet-stream\r\n",
                                       ZS_CONNECT_MS, io_ms, sink, out, &status);
    if (r == HC_OK && status == 200 && !out->oom)
        return 0;
    fprintf(stderr, "zimage stage: %s%s: %s\n", endpoint, path,
            r == HC_CONNECT_FAILED ? "not reachable" : status ? "refused" : "failed");
    free(out->data);
    *out = (zs_buf){ 0 };
    return -1;
}

static int http_encode(void *ctx, const char *prompt, float **rows, int *n)
{
    zs_buf b;
    if (post(ctx, "/internal/zimage/encode", prompt, strlen(prompt), &b) != 0)
        return -1;
    int32_t hdr[2] = { 0, 0 };
    if (b.len >= sizeof hdr)
        memcpy(hdr, b.data, sizeof hdr);
    const size_t want = sizeof hdr + (size_t)(hdr[0] > 0 ? hdr[0] : 0) * (size_t)(hdr[1] > 0 ? hdr[1] : 0) * sizeof(float);
    float *r = hdr[0] > 0 && hdr[1] > 0 && b.len == want ? malloc(want - sizeof hdr) : NULL;
    if (r)
        memcpy(r, b.data + sizeof hdr, want - sizeof hdr);
    free(b.data);
    if (!r)
        return -1;
    *rows = r, *n = hdr[0];
    return 0;
}

/* POST floats to path?query and copy exactly `want` bytes of reply into out. */
static int floats(void *ctx, const char *path, const float *in, size_t in_n, float *out, size_t want)
{
    zs_buf b;
    if (post(ctx, path, in, in_n * sizeof(float), &b) != 0)
        return -1;
    const int ok = b.len == want;
    if (ok)
        memcpy(out, b.data, want);
    free(b.data);
    return ok ? 0 : -1;
}

static int http_vae_encode(void *ctx, const float *planar, int h, int w, int ch, float *latent)
{
    char path[96];
    snprintf(path, sizeof path, "/internal/zimage/vae_encode?h=%d&w=%d", h, w);
    return floats(ctx, path, planar, (size_t)3 * h * w, latent, (size_t)ch * (h / 8) * (w / 8) * sizeof(float));
}

static int http_vae_decode(void *ctx, const float *latent, int ch, int lh, int lw, float *planar)
{
    char path[96];
    snprintf(path, sizeof path, "/internal/zimage/decode?lh=%d&lw=%d", lh, lw);
    return floats(ctx, path, latent, (size_t)ch * lh * lw, planar, (size_t)3 * 64 * lh * lw * sizeof(float));
}

const zim_stage *oai_zimage_stage_http(const char *endpoint)
{
    if (!endpoint || strncmp(endpoint, "http://", 7) != 0)
        return NULL;
    zim_stage *s = calloc(1, sizeof *s);
    char *ep = strdup(endpoint);
    if (!s || !ep) {
        free(s), free(ep);
        return NULL;
    }
    *s = (zim_stage){ http_encode, http_vae_encode, http_vae_decode, ep };
    return s;
}
