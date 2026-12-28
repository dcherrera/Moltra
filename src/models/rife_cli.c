/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_cli.c
 * @brief  `moltra interpolate`: the in-betweens of two PNG keyframes from a RIFE model, as PNGs
 *         (<out>/frame_NN.png, NN from 01), with the seconds per frame on stderr. On one die in a CUDA build
 *         unless --cpu.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "rife_cli.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "include/moltra.h"
#include "src/image/png.h"

#define MAX_TIMES 255

typedef struct {
    const char *dir;
    int w, h;
    double t_last;
    int failed;
} sink;

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void usage(void)
{
    fprintf(stderr, "usage: moltra interpolate --model rife.gguf --a a.png --b b.png (--n N | --times t,t,...)\n"
                    "                          [--scale 1.0|0.5] [--cpu] --out DIR\n");
}

static unsigned char *read_all(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = NULL;
    long len;
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)len)) && fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *n = buf ? (size_t)len : 0;
    return buf;
}

static uint8_t *read_png(const char *path, int *w, int *h)
{
    size_t n;
    uint8_t *rgb = NULL;
    unsigned char *png = read_all(path, &n);
    if (!png || pn_png_decode(png, n, &rgb, w, h, NULL) != 0)
        fprintf(stderr, "interpolate: %s is not a PNG this reads\n", path);
    free(png);
    return rgb;
}

/* "0.25,0.5" -> times; the count, or -1. */
static int parse_times(const char *s, float *t)
{
    int n = 0;
    while (*s && n < MAX_TIMES) {
        char *e;
        t[n++] = strtof(s, &e);
        if (e == s || (*e && *e != ','))
            return -1;
        s = *e ? e + 1 : e;
    }
    return *s ? -1 : n;
}

static int on_frame(int i, float t, const uint8_t *rgb, void *user)
{
    sink *k = user;
    char path[4096];
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f;
    snprintf(path, sizeof(path), "%s/frame_%02d.png", k->dir, i + 1);
    if (pn_png_encode(rgb, k->w, k->h, &png, &n) != 0 || !(f = fopen(path, "wb"))) {
        fprintf(stderr, "interpolate: cannot write %s\n", path);
        free(png);
        k->failed = 1;
        return 1;
    }
    k->failed = fwrite(png, 1, n, f) != n;
    k->failed |= fclose(f) != 0;
    free(png);
    const double now = now_s();
    fprintf(stderr, "interpolate: t=%.4f %s %.3f s\n", (double)t, path, now - k->t_last);
    k->t_last = now;
    return k->failed;
}

int pn_rife_cli_main(int argc, char **argv)
{
    const char *model_path = NULL, *a = NULL, *b = NULL, *out = NULL, *times_s = NULL;
    int n = 0, w0, h0, w1, h1, rc = 1, cpu = 0;
    float scale = 1.0f, times[MAX_TIMES];
    for (int i = 1; i < argc; i += 2) {
        if (strcmp(argv[i], "--cpu") == 0) {
            cpu = 1, i--;
            continue;
        }
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) {
            usage();
            return 2;
        }
        if (strcmp(argv[i], "--model") == 0) model_path = v;
        else if (strcmp(argv[i], "--a") == 0) a = v;
        else if (strcmp(argv[i], "--b") == 0) b = v;
        else if (strcmp(argv[i], "--out") == 0) out = v;
        else if (strcmp(argv[i], "--n") == 0) n = atoi(v);
        else if (strcmp(argv[i], "--times") == 0) times_s = v;
        else if (strcmp(argv[i], "--scale") == 0) scale = strtof(v, NULL);
        else {
            usage();
            return 2;
        }
    }
    if (!model_path || !a || !b || !out || (n > 0) == (times_s != NULL)) {
        usage();
        return 2;
    }
    if (times_s) {
        n = parse_times(times_s, times);
    } else if (n <= MAX_TIMES) {
        for (int i = 0; i < n; i++)
            times[i] = (float)(i + 1) / (float)(n + 1);
    }
    if (n < 1 || n > MAX_TIMES) {
        fprintf(stderr, "interpolate: 1 .. %d times\n", MAX_TIMES);
        return 2;
    }
    if (mkdir(out, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "interpolate: cannot make %s: %s\n", out, strerror(errno));
        return 1;
    }
    uint8_t *rgb0 = read_png(a, &w0, &h0), *rgb1 = rgb0 ? read_png(b, &w1, &h1) : NULL;
    pn_model *m = NULL;
    char err[512] = "";
    if (!rgb0 || !rgb1)
        goto done;
    if (w0 != w1 || h0 != h1) {
        fprintf(stderr, "interpolate: %s is %dx%d, %s is %dx%d\n", a, w0, h0, b, w1, h1);
        goto done;
    }
    pn_open_opts oo = { .profile = cpu ? "cpu" : NULL };  /* default placement: one die in a CUDA build */
    double t0 = now_s();
    if (!(m = pn_open(model_path, &oo, err, sizeof(err)))) {
        fprintf(stderr, "interpolate: %s\n", err);
        goto done;
    }
    fprintf(stderr, "interpolate: loaded %s in %.2f s\n", model_path, now_s() - t0);
    sink k = { out, w0, h0, now_s(), 0 };
    const double t1 = k.t_last;
    pn_interp_opts o = { rgb0, rgb1, w0, h0, times, n, scale };
    const int r = pn_interp_frames(m, &o, on_frame, &k, err, sizeof(err));
    if (r < 0)
        fprintf(stderr, "interpolate: %s\n", err);
    rc = r != 0 || k.failed;
    if (!rc)
        fprintf(stderr, "interpolate: %d frames, %.3f s/frame\n", n, (now_s() - t1) / n);
done:
    if (m)
        pn_model_free(m);
    free(rgb0);
    free(rgb1);
    return rc;
}
