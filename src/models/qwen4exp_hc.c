/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_hc.c
 * @brief  Qwen4 hyper-connections, CPU reference: gated mixer and residual combine.
 *
 * Written from the Qwen4 hyper-connection design. fp32 throughout; the stream mean is a sum in stream
 * order times 1/hc.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp.h"

#include <math.h>
#include <stdio.h>

#include "../formats/gguf_dequant.h"

pn_qweight pn_qwen4exp_qweight(const pn_qwen4exp_tensor *t) {
    pn_qweight w = {0};
    if (!t || !t->data)
        return w;
    uint64_t rows = 1;
    for (int d = 1; d < t->n_dims; d++)
        rows *= t->ne[d];
    w.data = t->data;
    w.type = t->type;
    w.cols = (int)t->ne[0];
    w.rows = (int)rows;
    w.row_stride = pn_gguf_type_size(t->type, (size_t)t->ne[0]);
    return w;
}

size_t pn_qwen4exp_hc_scratch_floats(const pn_qwen4exp_hparams *hp) {
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    return 2 * hcd + (size_t)hp->hc_low_rank + (size_t)hp->hc_count;
}

static float sigmoidf(float x) { return pn_qwen4exp_sigmoidf(x); }

/* Xn = per-stream RMS norm of X times the hc * n_embd gamma. */
static void group_rms(const pn_qwen4exp_hparams *hp, const float *X, const float *gamma, float *Xn) {
    const int e = hp->n_embd;
    for (int s = 0; s < hp->hc_count; s++) {
        const float *x = X + (size_t)s * e;
        float ss = 0.0f;
        for (int i = 0; i < e; i++)
            ss += x[i] * x[i];
        const float inv = 1.0f / sqrtf(ss / (float)e + hp->rms_eps);
        for (int i = 0; i < e; i++)
            Xn[(size_t)s * e + i] = x[i] * inv * gamma[(size_t)s * e + i];
    }
}

int pn_qwen4exp_hc_mix(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_hc_weights *w,
                       const float *X, float *m, float *inject, float *scratch) {
    const int hc = hp->hc_count, e = hp->n_embd, lr = hp->hc_low_rank;
    const size_t hcd = (size_t)hc * (size_t)e;
    if (!w || !w->norm || !w->norm->data || w->norm->type != GGUF_QUANT_F32 || !w->up ||
        !(w->down_inject || w->down) || (inject && !w->down_inject && !w->inject)) {
        fprintf(stderr, "qwen4exp: hc_mix: missing weights\n");
        return -1;
    }
    float *Xn = scratch, *G = scratch + hcd, *lo = G + hcd;   /* lo: lr (+ hc inject rows) */
    group_rms(hp, X, (const float *)w->norm->data, Xn);
    const float inv_hc = 1.0f / (float)hc;
    if (w->down_inject) {
        const pn_qweight dj = pn_qwen4exp_qweight(w->down_inject);
        pn_qmv(&dj, Xn, lo);   /* rows: lr down, then hc inject */
    } else {
        const pn_qweight d = pn_qwen4exp_qweight(w->down);
        pn_qmv(&d, Xn, lo);
        if (inject) {
            const pn_qweight j = pn_qwen4exp_qweight(w->inject);
            pn_qmv(&j, Xn, lo + lr);
        }
    }
    for (int k = 0; k < lr; k++) {
        const float v = lo[k] * inv_hc;
        lo[k] = v * sigmoidf(v);
    }
    if (inject)
        for (int k = 0; k < hc; k++)
            inject[k] = lo[lr + k] * inv_hc;
    const pn_qweight up = pn_qwen4exp_qweight(w->up);
    pn_qmv(&up, lo, G);
    for (int i = 0; i < e; i++) {
        float acc = 0.0f;
        for (int s = 0; s < hc; s++) {
            const size_t k = (size_t)s * e + i;
            acc += Xn[k] * sigmoidf(G[k]);
        }
        m[i] = acc * inv_hc;
    }
    return 0;
}

void pn_qwen4exp_hc_combine(const pn_qwen4exp_hparams *hp, float *X, const float *y,
                            const float *inject) {
    const int e = hp->n_embd;
    for (int s = 0; s < hp->hc_count; s++) {
        const float w = 2.0f * sigmoidf(inject[s]);
        for (int i = 0; i < e; i++)
            X[(size_t)s * e + i] += w * y[i];
    }
}
