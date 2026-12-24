/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_modes.c
 * @brief  ACE-Step edit-mode contexts, splices and extend padding (see acestep_modes.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_modes.h"

#include <stdlib.h>
#include <string.h>

#include "../core/pn_log.h"

int pn_ace_mode_context(const pn_ace_cond *c, pn_ace_mode mode, const float *src, int n_src, int T, int t0, int t1,
                        float *ctx)
{
    const int L = c->latent_ch;
    if (!src || n_src <= 0 || T <= 0 || T > c->silence_frames || (mode != PN_ACE_COVER && mode != PN_ACE_REPAINT))
        return -1;
    float *cover = NULL;
    if (mode == PN_ACE_COVER) {  /* the source through the tokenizer and back: what the DiT hears of it */
        const int G = (n_src + c->pool - 1) / c->pool;
        int *codes = malloc(sizeof(int) * (size_t)G);
        float *rt = malloc(sizeof(float) * (size_t)G * c->pool * L);
        cover = malloc(sizeof(float) * (size_t)n_src * L);
        int rc = !codes || !rt || !cover || pn_ace_cond_tokenize(c, src, n_src, codes) != G ||
                 pn_ace_cond_detok(c, codes, G, rt, NULL, NULL) != 0;
        if (!rc) {
            const int keep = G * c->pool < n_src ? G * c->pool : n_src;
            memcpy(cover, src, sizeof(float) * (size_t)n_src * L);
            memcpy(cover, rt, sizeof(float) * (size_t)keep * L);
        }
        free(codes);
        free(rt);
        if (rc) {
            free(cover);
            pn_logf("acestep: the cover's FSQ round trip failed (no tokenizer in the model?)\n");
            return -1;
        }
        src = cover;
    }
    for (int t = 0; t < T; t++) {
        const int in_region = mode == PN_ACE_REPAINT && t >= t0 && t < t1;
        const float *s = in_region || t >= n_src ? c->silence + (size_t)t * L : src + (size_t)t * L;
        const float mask = mode == PN_ACE_REPAINT ? (in_region ? 1.0f : 0.0f) : 1.0f;
        memcpy(ctx + (size_t)t * 2 * L, s, sizeof(float) * (size_t)L);
        for (int j = 0; j < L; j++)
            ctx[(size_t)t * 2 * L + L + j] = mask;
    }
    free(cover);
    return 0;
}

void pn_ace_latent_splice(float *x0, const float *src, int n_src, int T, int L, int t0, int t1)
{
    const int n = n_src < T ? n_src : T;
    for (int t = 0; t < n; t++)
        if (t < t0 || t >= t1)
            memcpy(x0 + (size_t)t * L, src + (size_t)t * L, sizeof(float) * (size_t)L);
}

void pn_ace_wave_splice(float *audio, int ch, size_t frames, const float *src, size_t src_frames, size_t s0, size_t s1)
{
    const size_t n = frames < src_frames ? frames : src_frames;
    for (int c = 0; c < ch; c++)
        for (size_t i = 0; i < n; i++)
            if (i < s0 || i >= s1)
                audio[(size_t)c * frames + i] = src[(size_t)c * src_frames + i];
}

int pn_ace_outpaint(const float *src, int ch, size_t n, int rate, int hop, double start_s, double end_s, float **out,
                    size_t *n_out, int *t0, int *t1)
{
    /* in float, as the reference computes it (a pad sample more or less otherwise) */
    const float st = (float)start_s, en = (float)end_s, fr = (float)rate;
    const float dur = (float)n / fr, end = en < 0.0f ? dur : en;
    const float lpad = st < 0.0f ? -st : 0.0f, rpad = end > dur ? end - dur : 0.0f;
    const size_t ls = (size_t)(int)(lpad * fr), rs = (size_t)(int)(rpad * fr), total = n + ls + rs;
    const float rs_adj = st + lpad;  /* the region on the padded canvas */
    const float re_adj = en < 0.0f ? (st < 0.0f ? lpad : dur + lpad) : en + lpad;
    if (re_adj <= rs_adj || ch <= 0 || n == 0) {
        pn_logf("acestep: an empty region (%.2f s .. %.2f s)\n", (double)rs_adj, (double)re_adj);
        return -1;
    }
    float *p = calloc((size_t)ch * total, sizeof(float));
    if (!p)
        return -1;
    for (int c = 0; c < ch; c++)
        memcpy(p + (size_t)c * total + ls, src + (size_t)c * n, sizeof(float) * n);
    *out = p;
    *n_out = total;
    *t0 = (int)(rs_adj * fr / (float)hop);
    *t1 = (int)(re_adj * fr / (float)hop);
    return 0;
}
