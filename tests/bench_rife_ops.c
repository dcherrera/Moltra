/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_rife_ops.c
 * @brief  Where one RIFE in-between's time goes on a host backend: the net on random weights (no model file)
 *         through a timing wrapper of the op table, per op name and total.
 *         --cpu times by this thread's CPU clock instead of the wall clock: with --threads 1 every pixel
 *         loop runs on this thread, so the resize / warp / pixel-shuffle numbers hold on a loaded machine
 *         (the GEMMs may run on the library's own threads and are not counted then).
 *
 *   bench_rife_ops [--backend cpu|blas] [--h 576] [--w 1024] [--reps 3] [--scale 1|0.5] [--threads 4] [--cpu]
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "src/models/rife.h"
#include "src/models/rife_arch.h"

static clockid_t g_clock = CLOCK_MONOTONIC;

static double now(void)
{
    struct timespec t;
    clock_gettime(g_clock, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

enum { OP_CONV, OP_CONVT, OP_RESCONV, OP_SHUFFLE, OP_RESIZE, OP_WARP, OP_BLEND, OP_OTHER, OP_N };
static const char *k_names[OP_N] = {"conv3x3", "convt4x4s2", "resconv", "pixel_shuffle2", "resize", "warp", "blend",
                                    "copy/fill/axpy/pad/crop"};
static double g_sec[OP_N];
static const pn_rife_ops *g_in;

#define TIMED(op, call) do { double t0_ = now(); int rc_ = (call); g_sec[op] += now() - t0_; return rc_; } while (0)
static int t_conv(void *be, const pn_rife_conv *p, float *y, const float *x, const float *w, const float *b)
{ TIMED(OP_CONV, g_in->conv3x3(be, p, y, x, w, b)); }
static int t_convt(void *be, const pn_rife_convt *p, float *y, const float *x, const float *w, const float *b)
{ TIMED(OP_CONVT, g_in->convt4x4s2(be, p, y, x, w, b)); }
static int t_res(void *be, float *y, const float *c, const float *x, const float *b, int ch, int hw)
{ TIMED(OP_RESCONV, g_in->resconv(be, y, c, x, b, ch, hw)); }
static int t_shuf(void *be, float *y, const float *x, int c, int h, int w)
{ TIMED(OP_SHUFFLE, g_in->pixel_shuffle2(be, y, x, c, h, w)); }
static int t_resize(void *be, float *y, const float *x, int c, int hi, int wi, int ho, int wo, float m)
{ TIMED(OP_RESIZE, g_in->resize(be, y, x, c, hi, wi, ho, wo, m)); }
static int t_warp(void *be, float *y, const float *x, const float *f, int c, int h, int w)
{ TIMED(OP_WARP, g_in->warp(be, y, x, f, c, h, w)); }
static int t_blend(void *be, float *o, const float *a, const float *b, const float *m, int c, int hw)
{ TIMED(OP_BLEND, g_in->blend(be, o, a, b, m, c, hw)); }
static int t_copy(void *be, float *d, const float *s, size_t n) { TIMED(OP_OTHER, g_in->copy(be, d, s, n)); }
static int t_fill(void *be, float *d, float v, size_t n) { TIMED(OP_OTHER, g_in->fill(be, d, v, n)); }
static int t_axpy(void *be, float *x, const float *y, float k, size_t n) { TIMED(OP_OTHER, g_in->axpy(be, x, y, k, n)); }
static int t_pad(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp)
{ TIMED(OP_OTHER, g_in->pad(be, y, x, c, h, w, hp, wp)); }
static int t_crop(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp)
{ TIMED(OP_OTHER, g_in->crop(be, y, x, c, h, w, hp, wp)); }

int main(int argc, char **argv)
{
    const char *backend = "blas";
    int h = 576, w = 1024, reps = 3;
    float scale = 1.0f;
    int threads = 4;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--cpu"))
            g_clock = CLOCK_THREAD_CPUTIME_ID;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--backend")) backend = argv[i + 1];
        else if (!strcmp(argv[i], "--h")) h = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--w")) w = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--scale")) scale = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
    }
#ifdef USE_BLAS
    g_in = !strcmp(backend, "blas") ? pn_rife_ops_blas() : pn_rife_ops_cpu();
    pn_rife_ops_blas_threads(threads);
#else
    g_in = pn_rife_ops_cpu();
#endif
    pn_rife_ops t = *g_in;
    t.conv3x3 = t_conv, t.convt4x4s2 = t_convt, t.resconv = t_res, t.pixel_shuffle2 = t_shuf, t.resize = t_resize;
    t.warp = t_warp, t.blend = t_blend, t.copy = t_copy, t.fill = t_fill, t.axpy = t_axpy, t.pad = t_pad;
    t.crop = t_crop;
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    float *ws[PN_RIFE_TENSORS];
    uint32_t r = 1;
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        size_t n = (size_t)pn_rife_numel(&spec[i]);
        ws[i] = malloc(n * sizeof(float));
        for (size_t j = 0; j < n; j++)
            r = r * 1664525u + 1013904223u, ws[i][j] = ((float)(r >> 9) / 8388608.0f - 0.5f) * 0.05f;
    }
    float *a = malloc((size_t)3 * h * w * sizeof(float)), *b = malloc((size_t)3 * h * w * sizeof(float));
    float *o = malloc((size_t)3 * h * w * sizeof(float));
    for (size_t i = 0; i < (size_t)3 * h * w; i++)
        r = r * 1664525u + 1013904223u, a[i] = (float)(r >> 9) / 8388608.0f, b[i] = 1.0f - a[i];
    char err[128];
    pn_rife_net *n = pn_rife_net_new(&t, (const float *const *)ws, h, w, 64, scale, err, sizeof(err));
    if (!n) {
        fprintf(stderr, "bench_rife_ops: %s\n", err);
        return 1;
    }
    double t0 = now();
    pn_rife_net_set_image(n, 0, a);
    pn_rife_net_set_image(n, 1, b);
    double head = (now() - t0) / 2.0;
    double best = 1e9, sum = 0.0, op_best[OP_N], op_sum[OP_N] = {0};
    for (int i = 0; i < OP_N; i++)
        op_best[i] = 1e9;
    for (int k = 0; k < reps; k++) {
        memset(g_sec, 0, sizeof(g_sec));
        double s0 = now();
        pn_rife_net_interp(n, 0.5f, o, NULL, NULL);
        double s = now() - s0;
        for (int i = 0; i < OP_N; i++)
            op_sum[i] += g_sec[i], op_best[i] = g_sec[i] < op_best[i] ? g_sec[i] : op_best[i];
        best = s < best ? s : best;
        sum += s;
    }
    printf("backend %s (%d threads, %s clock) %dx%d scale %g: Head %.3f s per image; in-between best %.3f s, mean %.3f s (%d reps)\n",
           g_in->name, threads, g_clock == CLOCK_MONOTONIC ? "wall" : "thread CPU", w, h, (double)scale, head, best, sum / reps, reps);
    for (int i = 0; i < OP_N; i++)
        printf("  %-24s best %7.3f s, mean %7.3f s per in-between (%4.1f%%)\n", k_names[i], op_best[i], op_sum[i] / reps,
               100.0 * op_sum[i] / sum);
    pn_rife_net_free(n);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        free(ws[i]);
    free(a), free(b), free(o);
    return 0;
}
