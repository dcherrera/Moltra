/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_model.c
 * @brief  A loaded RIFE model and pn_interp_frames: RGB8 keyframes in, RGB8 in-betweens out, through one
 *         network sized to the last request, on the host backend (BLAS + NEON with USE_BLAS; PN_RIFE_OPS=cpu
 *         or a build without BLAS: the C reference ops).
 *
 * Head cache: each slot keeps a copy of the frame it holds; a request whose keyframe has the same bytes
 * (wherever it lives) reuses its Head, and a gap starting where the last one ended shifts slot 1 into
 * slot 0. A network rebuild (new size or scale) empties both.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "rife_model.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "include/moltra.h"
#include "rife.h"
#include "rife_load.h"
#include "src/core/engine.h"
#include "src/formats/gguf.h"
#include "src/formats/gguf_ingot.h"
#ifdef USE_CUDA
#include "rife_ops_cuda.h"
#endif

struct pn_rife_model {
    pn_gguf_file *gguf;
    pn_rife_weights w;
    const pn_rife_ops *ops;
    pn_rife_ops *cuda;                /* the die's table (USE_CUDA), or NULL */
    float *dev_w[PN_RIFE_TENSORS];   /* the weights on the die, or NULL (host backends read the file) */
    const float *t[PN_RIFE_TENSORS]; /* the weights the net reads */
    pthread_mutex_t lock;            /* one request at a time */
    pn_rife_net *net;
    int h, w_px;                     /* the net's frame size */
    float scale;
    uint8_t *key[2];                 /* the frame each slot holds (h * w * 3 bytes), or NULL */
    float *host, *dev_in, *dev_out;  /* [3][h][w] staging: host, backend in, backend out */
    uint8_t *rgb;                    /* the frame handed to on_frame */
    pthread_mutex_t stats_lock;      /* the counters below (read while a request runs) */
    uint64_t heads, frames;
    double s_per_frame;
    int busy;
};

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Move the model to GPU die `die`: its op table, and the weights uploaded. */
static int to_die(pn_rife_model *m, int die, char *err, size_t err_cap)
{
#ifdef USE_CUDA
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    if (!(m->cuda = pn_rife_ops_cuda_new(die, err, err_cap)))
        return -1;
    m->ops = m->cuda;
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        const size_t n = (size_t)pn_rife_numel(&spec[i]);
        if (!(m->dev_w[i] = m->ops->alloc(m->ops->backend, n)) ||
            m->ops->upload(m->ops->backend, m->dev_w[i], m->w.t[i], n) != 0) {
            snprintf(err, err_cap, "cannot upload the weights to die %d", die);
            return -1;
        }
        m->t[i] = m->dev_w[i];
    }
    return 0;
#else
    (void)m;
    snprintf(err, err_cap, "die %d asked of a build without CUDA", die);
    return -1;
#endif
}

pn_rife_model *pn_rife_model_open(const char *path, int die, char *err, size_t err_cap)
{
    pn_rife_model *m = calloc(1, sizeof(*m));
    if (!m) {
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    pthread_mutex_init(&m->lock, NULL);
    pthread_mutex_init(&m->stats_lock, NULL);
    m->ops = pn_rife_ops_cpu();
#ifdef USE_BLAS
    const char *ops = getenv("PN_RIFE_OPS");  /* "cpu": the C reference, for comparisons */
    if (!ops || strcmp(ops, "cpu") != 0)
        m->ops = pn_rife_ops_blas();
#endif
    if (getenv("PN_RIFE_OPS") && strcmp(getenv("PN_RIFE_OPS"), "cpu") == 0)
        die = -1;
    m->gguf = pn_gguf_open_any(path);
    if (!m->gguf) {
        snprintf(err, err_cap, "cannot open %s", path);
        goto fail;
    }
    if (pn_gguf_is_coded(m->gguf) && pn_gguf_acquire(m->gguf, NULL, NULL, 1) != 0) {
        snprintf(err, err_cap, "cannot decode %s", path);
        goto fail;
    }
    if (pn_rife_bind(m->gguf, &m->w, err, err_cap) != 0)
        goto fail;
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        m->t[i] = m->w.t[i];
    if (die >= 0 && to_die(m, die, err, err_cap) != 0)
        goto fail;
    return m;
fail:
    pn_rife_model_close(m);
    return NULL;
}

static void drop_net(pn_rife_model *m)
{
    pn_rife_net_free(m->net);
    if (m->dev_in)
        m->ops->free_buf(m->ops->backend, m->dev_in);
    if (m->dev_out)
        m->ops->free_buf(m->ops->backend, m->dev_out);
    free(m->key[0]);
    free(m->key[1]);
    free(m->host);
    free(m->rgb);
    m->net = NULL;
    m->dev_in = m->dev_out = m->host = NULL;
    m->key[0] = m->key[1] = m->rgb = NULL;
    m->h = m->w_px = 0;
}

void pn_rife_model_close(pn_rife_model *m)
{
    if (!m)
        return;
    drop_net(m);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        if (m->dev_w[i])
            m->ops->free_buf(m->ops->backend, m->dev_w[i]);
#ifdef USE_CUDA
    if (m->cuda)
        pn_rife_ops_cuda_free(m->cuda);
#endif
    if (m->gguf)
        pn_gguf_close(m->gguf);
    pthread_mutex_destroy(&m->lock);
    pthread_mutex_destroy(&m->stats_lock);
    free(m);
}

void pn_rife_model_stats(pn_rife_model *m, double *s_per_frame_last, uint64_t *frames_total, int *busy)
{
    pthread_mutex_lock(&m->stats_lock);
    *s_per_frame_last = m->s_per_frame;
    *frames_total = m->frames;
    *busy = m->busy;
    pthread_mutex_unlock(&m->stats_lock);
}

const pn_rife_ops *pn_rife_model_ops(const pn_rife_model *m)
{
    return m->ops;
}

int pn_rife_model_on_die(const pn_rife_model *m)
{
    return m->cuda != NULL;
}

uint64_t pn_rife_model_heads(pn_rife_model *m)
{
    pthread_mutex_lock(&m->stats_lock);
    uint64_t n = m->heads;
    pthread_mutex_unlock(&m->stats_lock);
    return n;
}

/* The net for h x w at `scale`, rebuilt (both slots emptied) when either changed. */
static int size_net(pn_rife_model *m, int h, int w, float scale, char *err, size_t err_cap)
{
    if (m->net && m->h == h && m->w_px == w && m->scale == scale)
        return 0;
    drop_net(m);
    const size_t n = (size_t)3 * (size_t)h * (size_t)w;
    m->net = pn_rife_net_new(m->ops, m->t, h, w, m->w.pad_to, scale, err, err_cap);
    if (!m->net)
        return -1;
    m->host = malloc(n * sizeof(float));
    m->rgb = malloc(n);
    m->dev_in = m->ops->alloc(m->ops->backend, n);
    m->dev_out = m->ops->alloc(m->ops->backend, n);
    if (!m->host || !m->rgb || !m->dev_in || !m->dev_out) {
        drop_net(m);
        snprintf(err, err_cap, "out of memory for %dx%d frames", w, h);
        return -1;
    }
    m->h = h, m->w_px = w, m->scale = scale;
    return 0;
}

/* A keyframe rgb [hw][3] into dev_in [3][hw]: on the backend when it converts RGB8 itself, else on the host. */
static int frame_in(pn_rife_model *m, const uint8_t *rgb, size_t hw)
{
    if (m->ops->from_rgb8)
        return m->ops->from_rgb8(m->ops->backend, m->dev_in, rgb, hw);
    for (size_t i = 0; i < hw; i++)
        for (int c = 0; c < 3; c++)
            m->host[(size_t)c * hw + i] = (float)rgb[3 * i + (size_t)c] / 255.0f;
    return m->ops->upload(m->ops->backend, m->dev_in, m->host, 3 * hw);
}

/* dev_out [3][hw] into m->rgb [hw][3], rounded: on the backend when it can (an RGB8 download), else on the host. */
static int frame_out(pn_rife_model *m, size_t hw)
{
    if (m->ops->to_rgb8)
        return m->ops->to_rgb8(m->ops->backend, m->rgb, m->dev_out, hw);
    if (m->ops->download(m->ops->backend, m->host, m->dev_out, 3 * hw) != 0)
        return -1;
    for (size_t p = 0; p < hw; p++)
        for (int c = 0; c < 3; c++) {
            const float v = m->host[(size_t)c * hw + p] * 255.0f + 0.5f;
            m->rgb[3 * p + (size_t)c] = v <= 0.0f ? 0 : v >= 255.0f ? 255 : (uint8_t)v;
        }
    return 0;
}

/* Put `rgb` (RGB8 interleaved) into `slot` and compute its Head, unless the slot already holds it. */
static int load_slot(pn_rife_model *m, int slot, const uint8_t *rgb, char *err, size_t err_cap)
{
    const size_t hw = (size_t)m->h * (size_t)m->w_px, n = 3 * hw;
    if (m->key[slot] && memcmp(m->key[slot], rgb, n) == 0)
        return 0;
    free(m->key[slot]);
    m->key[slot] = NULL;
    if (frame_in(m, rgb, hw) != 0 || pn_rife_net_set_image(m->net, slot, m->dev_in) != 0) {
        snprintf(err, err_cap, "the %s backend failed on a keyframe", m->ops->name);
        return -1;
    }
    pthread_mutex_lock(&m->stats_lock);
    m->heads++;
    pthread_mutex_unlock(&m->stats_lock);
    m->key[slot] = malloc(n);
    if (m->key[slot])
        memcpy(m->key[slot], rgb, n);
    return 0;
}

static void set_busy(pn_rife_model *m, int busy)
{
    pthread_mutex_lock(&m->stats_lock);
    m->busy = busy;
    pthread_mutex_unlock(&m->stats_lock);
}

static int bad_opts(const pn_interp_opts *o, char *err, size_t err_cap)
{
    if (!o || !o->rgb0 || !o->rgb1 || !o->times) {
        snprintf(err, err_cap, "missing frames or times");
        return 1;
    }
    if (o->width < 1 || o->height < 1 || o->width > PN_RIFE_MAX_SIDE || o->height > PN_RIFE_MAX_SIDE) {
        snprintf(err, err_cap, "frame size %dx%d outside 1..%d", o->width, o->height, PN_RIFE_MAX_SIDE);
        return 1;
    }
    if (o->n_times < 1) {
        snprintf(err, err_cap, "no times");
        return 1;
    }
    for (int i = 0; i < o->n_times; i++)
        if (!(o->times[i] > 0.0f && o->times[i] < 1.0f)) {
            snprintf(err, err_cap, "time %d is %g, not in (0, 1)", i, (double)o->times[i]);
            return 1;
        }
    if (o->scale != 0.0f && o->scale != 1.0f && o->scale != 0.5f) {
        snprintf(err, err_cap, "scale %g is not 1.0 or 0.5", (double)o->scale);
        return 1;
    }
    return 0;
}

/* Gap rgb0 -> rgb1: reuse slots that hold them (slot 1 shifts down when rgb0 is the last gap's end). */
static int load_gap(pn_rife_model *m, const pn_interp_opts *o, char *err, size_t err_cap)
{
    const size_t n = (size_t)3 * (size_t)m->h * (size_t)m->w_px;
    if (!(m->key[0] && memcmp(m->key[0], o->rgb0, n) == 0) && m->key[1] && memcmp(m->key[1], o->rgb0, n) == 0) {
        pn_rife_net_shift(m->net);
        free(m->key[0]);
        m->key[0] = m->key[1];
        m->key[1] = NULL;
    }
    return load_slot(m, 0, o->rgb0, err, err_cap) != 0 || load_slot(m, 1, o->rgb1, err, err_cap) != 0 ? -1 : 0;
}

static int run(pn_rife_model *m, const pn_interp_opts *o, pn_interp_frame_fn on_frame, void *user, char *err,
               size_t err_cap)
{
    const float scale = o->scale == 0.0f ? 1.0f : o->scale;
    const size_t hw = (size_t)o->height * (size_t)o->width;
    const double t0 = now_s();
    int made = 0;
    if (size_net(m, o->height, o->width, scale, err, err_cap) != 0 || load_gap(m, o, err, err_cap) != 0)
        return -1;
    for (int i = 0; i < o->n_times; i++) {
        if (pn_rife_net_interp(m->net, o->times[i], m->dev_out, NULL, NULL) != 0 || frame_out(m, hw) != 0) {
            snprintf(err, err_cap, "the %s backend failed at t = %g", m->ops->name, (double)o->times[i]);
            return -1;
        }
        made++;
        pthread_mutex_lock(&m->stats_lock);
        m->frames++;
        m->s_per_frame = (now_s() - t0) / made;
        pthread_mutex_unlock(&m->stats_lock);
        if (on_frame && on_frame(i, o->times[i], m->rgb, user) != 0)
            return 1;
    }
    return 0;
}

int pn_interp_frames(pn_model *model, const pn_interp_opts *opts, pn_interp_frame_fn on_frame, void *user,
                     char *err, size_t err_cap)
{
    char dummy[8];
    if (!err || !err_cap)
        err = dummy, err_cap = sizeof(dummy);
    err[0] = 0;
    if (!model || model->config.arch != PN_ARCH_RIFE || !model->weights) {
        snprintf(err, err_cap, "not a frame interpolation model");
        return -1;
    }
    if (bad_opts(opts, err, err_cap))
        return -1;
    pn_rife_model *m = model->weights;
    pthread_mutex_lock(&m->lock);
    set_busy(m, 1);
    const int rc = run(m, opts, on_frame, user, err, err_cap);
    set_busy(m, 0);
    pthread_mutex_unlock(&m->lock);
    return rc;
}
