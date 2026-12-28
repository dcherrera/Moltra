/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * rife_bench: seconds per in-between through pn_interp_frames on a converted RIFE model, the way a video
 * runs it: keyframes alternate A, B, A, ... so every gap brings one new keyframe (one Head) and n
 * in-betweens. Per size the keyframes are A and B resized (nearest) to WxH; the first gap is a warm-up
 * (net build, both Heads) and is left out. Prints p50 / p95 of the per-frame time (callback to callback,
 * the first frame of a gap carrying its Head) and the mean per gap / n, with @assay metric lines.
 *   rife_bench --model M --a A.png --b B.png [--sizes 768x432,1024x576,1920x1088] [--n 4] [--gaps 9]
 *              [--scale 1|0.5] [--cpu]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "include/moltra.h"
#include "src/image/png.h"

#define MAX_N 64
#define MAX_FRAMES 4096

typedef struct {
    double last;
    double t[MAX_FRAMES];
    int n;
} clock_sink;

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int on_frame(int i, float t, const uint8_t *rgb, void *user)
{
    clock_sink *s = user;
    const double now = now_s();
    (void)i;
    (void)t;
    (void)rgb;
    if (s->n < MAX_FRAMES)
        s->t[s->n++] = now - s->last;
    s->last = now;
    return 0;
}

static uint8_t *read_png(const char *path, int *w, int *h)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = NULL;
    uint8_t *rgb = NULL;
    long len = 0;
    if (f && fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)len)) && fread(buf, 1, (size_t)len, f) == (size_t)len &&
        pn_png_decode(buf, (size_t)len, &rgb, w, h, NULL) != 0)
        rgb = NULL;
    if (f)
        fclose(f);
    free(buf);
    if (!rgb)
        fprintf(stderr, "rife_bench: cannot read %s\n", path);
    return rgb;
}

static uint8_t *resize(const uint8_t *src, int sw, int sh, int w, int h)
{
    uint8_t *dst = malloc((size_t)w * (size_t)h * 3);
    for (int y = 0; dst && y < h; y++)
        for (int x = 0; x < w; x++)
            memcpy(dst + ((size_t)y * (size_t)w + (size_t)x) * 3,
                   src + ((size_t)(y * sh / h) * (size_t)sw + (size_t)(x * sw / w)) * 3, 3);
    return dst;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct(const double *sorted, int n, double p)
{
    int k = (int)(p * (double)(n - 1) + 0.5);
    return sorted[k < 0 ? 0 : k >= n ? n - 1 : k];
}

/* One size: gaps A->B, B->A, ...; 0 or -1. */
static int bench_size(pn_model *m, int step, const uint8_t *a, int aw, int ah, const uint8_t *b, int bw,
                      int bh, int w, int h, int n, int gaps, float scale)
{
    static clock_sink s;
    float times[MAX_N];
    char err[512] = "";
    uint8_t *k[2] = { resize(a, aw, ah, w, h), resize(b, bw, bh, w, h) };
    int rc = 0;
    for (int i = 0; i < n; i++)
        times[i] = (float)(i + 1) / (float)(n + 1);
    s.n = 0;
    double total = 0.0;
    for (int g = 0; k[0] && k[1] && g < gaps; g++) {
        pn_interp_opts o = { k[g & 1], k[(g + 1) & 1], w, h, times, n, scale };
        const int kept = s.n;
        const double t0 = s.last = now_s();
        if (pn_interp_frames(m, &o, on_frame, &s, err, sizeof(err)) != 0) {
            fprintf(stderr, "rife_bench: %dx%d: %s\n", w, h, err);
            rc = -1;
            break;
        }
        if (g == 0)
            s.n = kept;  /* the warm-up gap */
        else
            total += now_s() - t0;
    }
    if (rc == 0 && s.n > 0) {
        qsort(s.t, (size_t)s.n, sizeof(s.t[0]), cmp_double);
        const double p50 = pct(s.t, s.n, 0.50), p95 = pct(s.t, s.n, 0.95);
        const double mean = total / (double)((gaps - 1) * n);
        printf("%dx%d scale %g: s/frame p50 %.4f p95 %.4f, gap mean %.4f (%d frames, %d gaps)\n", w, h,
               (double)scale, p50, p95, mean, s.n, gaps - 1);
        printf("@assay metric step=%d width=%d height=%d s_frame_p50=%.4f s_frame_p95=%.4f s_frame_mean=%.4f\n",
               step, w, h, p50, p95, mean);
    }
    free(k[0]);
    free(k[1]);
    return rc;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *pa = NULL, *pb = NULL, *sizes = "768x432,1024x576,1920x1088";
    int n = 4, gaps = 9, cpu = 0, aw, ah, bw, bh;
    float scale = 1.0f;
    for (int i = 1; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(argv[i], "--cpu")) { cpu = 1; continue; }
        if (!strcmp(argv[i], "--model")) model = v;
        else if (!strcmp(argv[i], "--a")) pa = v;
        else if (!strcmp(argv[i], "--b")) pb = v;
        else if (!strcmp(argv[i], "--sizes")) sizes = v;
        else if (!strcmp(argv[i], "--n")) n = atoi(v);
        else if (!strcmp(argv[i], "--gaps")) gaps = atoi(v);
        else if (!strcmp(argv[i], "--scale")) scale = strtof(v, NULL);
        else { fprintf(stderr, "rife_bench: unknown %s\n", argv[i]); return 2; }
        i++;
    }
    if (!model || !pa || !pb || n < 1 || n > MAX_N || gaps < 2 || (gaps - 1) * n > MAX_FRAMES) {
        fprintf(stderr, "usage: rife_bench --model M --a A.png --b B.png [--sizes WxH,...] [--n 1..%d] "
                        "[--gaps G>=2] [--scale 1|0.5] [--cpu]\n", MAX_N);
        return 2;
    }
    uint8_t *a = read_png(pa, &aw, &ah), *b = a ? read_png(pb, &bw, &bh) : NULL;
    if (!a || !b)
        return 1;
    char err[512] = "";
    pn_open_opts oo = { .profile = cpu ? "cpu" : NULL };
    const double t0 = now_s();
    pn_model *m = pn_open(model, &oo, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "rife_bench: %s\n", err);
        return 1;
    }
    pn_model_status st;
    if (pn_model_status_get(m, &st) == 0)
        printf("model %s, backend %s, loaded in %.2f s\n", model, st.backend, now_s() - t0);
    int rc = 0, step = 0;
    for (const char *p = sizes; *p && rc == 0; step++) {
        int w = 0, h = 0, used = 0;
        if (sscanf(p, "%dx%d%n", &w, &h, &used) != 2 || w < 1 || h < 1) {
            fprintf(stderr, "rife_bench: bad size list %s\n", sizes);
            rc = 2;
            break;
        }
        rc = bench_size(m, step, a, aw, ah, b, bw, bh, w, h, n, gaps, scale) ? 1 : 0;
        p += used;
        p += *p == ',';
    }
    pn_model_free(m);
    free(a);
    free(b);
    printf("@assay done\n");
    return rc;
}
