/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_g1c.c
 * @brief  Gate R-G1c: pn_interp_frames on a converted RIFE model (one die in a CUDA build, unless --cpu) against
 *         the CPU oracle's frames, PSNR per case (RGB8, peak 255; identical frames count as 999 dB).
 * @status None
 * @issues None
 * @todo   None
 *
 *   rife_g1c --model M --eval DIR --oracle DIR --list triplets.txt [--times 0.25,0.5,0.75] [--min 50] [--cpu]
 *
 * For each id of the list (lines "id seq first step kind", # comments): keyframes EVAL/<id>_0.png and _2.png,
 * the in-betweens at each time compared with ORACLE/<id>_t<NNN>.png (NNN = t x 100). A case passes at
 * PSNR >= --min. Prints a line and an @assay metric line per case and an @assay result line.
 * Exit 0 every case passed, 1 a case failed, 2 usage / IO.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "include/moltra.h"
#include "src/image/png.h"

#define MAX_T 8

typedef struct {
    const char *oracle, *id;
    const float *times;
    int w, h, n;
    double psnr[MAX_T];
    int bad[MAX_T];  /* the oracle frame missing or another size */
} cmp_sink;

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
    return rgb;
}

static double psnr8(const uint8_t *a, const uint8_t *b, size_t n)
{
    double se = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        se += d * d;
    }
    return se == 0.0 ? 999.0 : 10.0 * log10(255.0 * 255.0 / (se / (double)n));
}

static int on_frame(int i, float t, const uint8_t *rgb, void *user)
{
    cmp_sink *s = user;
    char path[1200];
    int w = 0, h = 0;
    (void)t;
    if (i < 0 || i >= s->n)
        return 0;
    snprintf(path, sizeof(path), "%s/%s_t%03d.png", s->oracle, s->id, (int)lroundf(s->times[i] * 100.0f));
    uint8_t *want = read_png(path, &w, &h);
    if (!want || w != s->w || h != s->h) {
        fprintf(stderr, "rife_g1c: %s missing or not %dx%d\n", path, s->w, s->h);
        s->bad[i] = 1;
    } else {
        s->psnr[i] = psnr8(rgb, want, (size_t)w * (size_t)h * 3);
    }
    free(want);
    return 0;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *eval = NULL, *oracle = NULL, *list = NULL, *times_s = "0.25,0.5,0.75";
    double min = 50.0;
    int cpu = 0;
    for (int i = 1; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(argv[i], "--cpu")) { cpu = 1; continue; }
        if (!v) { fprintf(stderr, "rife_g1c: %s needs a value\n", argv[i]); return 2; }
        if (!strcmp(argv[i], "--model")) model = v;
        else if (!strcmp(argv[i], "--eval")) eval = v;
        else if (!strcmp(argv[i], "--oracle")) oracle = v;
        else if (!strcmp(argv[i], "--list")) list = v;
        else if (!strcmp(argv[i], "--times")) times_s = v;
        else if (!strcmp(argv[i], "--min")) min = strtod(v, NULL);
        else { fprintf(stderr, "rife_g1c: unknown %s\n", argv[i]); return 2; }
        i++;
    }
    float times[MAX_T];
    int nt = 0;
    for (const char *p = times_s; *p && nt < MAX_T; p = strchr(p, ',') ? strchr(p, ',') + 1 : p + strlen(p))
        times[nt++] = strtof(p, NULL);
    if (!model || !eval || !oracle || !list || nt < 1) {
        fprintf(stderr, "usage: rife_g1c --model M --eval DIR --oracle DIR --list triplets.txt [--times a,b,c] "
                        "[--min dB] [--cpu]\n");
        return 2;
    }
    FILE *lf = fopen(list, "r");
    char err[512] = "";
    pn_open_opts oo = { .profile = cpu ? "cpu" : NULL };
    pn_model *m = lf ? pn_open(model, &oo, err, sizeof(err)) : NULL;
    if (!m) {
        fprintf(stderr, "rife_g1c: %s\n", lf ? err : "cannot open the list");
        return 2;
    }
    pn_model_status st;
    if (pn_model_status_get(m, &st) == 0)
        printf("@assay config min_psnr_db=%g times=%s backend=%s\n", min, times_s, st.backend);
    char line[512];
    int cases = 0, passed = 0, step = 0, rc = 0;
    double worst = 1e9, sum = 0.0;
    while (rc == 0 && fgets(line, sizeof(line), lf)) {
        char id[64];
        if (line[0] == '#' || sscanf(line, "%63s", id) != 1)
            continue;
        char pa[1200], pb[1200];
        snprintf(pa, sizeof(pa), "%s/%s_0.png", eval, id);
        snprintf(pb, sizeof(pb), "%s/%s_2.png", eval, id);
        int aw = 0, ah = 0, bw = 0, bh = 0;
        uint8_t *a = read_png(pa, &aw, &ah), *b = a ? read_png(pb, &bw, &bh) : NULL;
        if (!b || aw != bw || ah != bh) {
            fprintf(stderr, "rife_g1c: %s: keyframes missing or of two sizes\n", id);
            free(a), free(b);
            rc = 2;
            break;
        }
        cmp_sink s = { oracle, id, times, aw, ah, nt, { 0 }, { 0 } };
        pn_interp_opts o = { a, b, aw, ah, times, nt, 1.0f };
        if (pn_interp_frames(m, &o, on_frame, &s, err, sizeof(err)) != 0) {
            fprintf(stderr, "rife_g1c: %s: %s\n", id, err);
            for (int k = 0; k < nt; k++)
                s.bad[k] = 1;
        }
        for (int k = 0; k < nt; k++) {
            int ok = !s.bad[k] && s.psnr[k] >= min;
            printf("%s t=%.2f psnr %.3f dB %s\n", id, (double)times[k], s.psnr[k], ok ? "ok" : "FAIL");
            printf("@assay metric step=%d psnr_vs_oracle_db=%.3f pass=%d\n", step++, s.psnr[k], ok);
            worst = s.bad[k] ? 0.0 : (s.psnr[k] < worst ? s.psnr[k] : worst);
            sum += s.psnr[k];
            cases++, passed += ok;
        }
        free(a), free(b);
    }
    printf("@assay result cases=%d passed=%d psnr_vs_oracle_db_worst=%.3f psnr_vs_oracle_db_mean=%.3f\n", cases,
           passed, cases ? worst : -1.0, cases ? sum / cases : -1.0);
    printf("@assay done\n");
    pn_model_free(m);
    fclose(lf);
    if (rc)
        return rc;
    return cases > 0 && passed == cases ? 0 : 1;
}
