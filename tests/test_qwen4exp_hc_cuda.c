/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 5a, gate G2: the K80 hyper-connection kernels (foundry fc_hc_mix_ctx /
 * fc_hc_combine_ctx) vs the CPU reference (pn_qwen4exp_hc_mix / _combine, fp32 path) on the
 * tiny model. Every layer's attn and ffn mixer and the head mixer, in both weight forms
 * (merged [D;J], split D + J), on the residuals the CPU forward produced over a prompt;
 * each mixer once alone and once with the previous block's combine fused in (y = the CPU
 * mixer output, its inject logits), and the standalone combine. All tokens of the prompt
 * go to the device as one batch.
 *
 * Pass: max |gpu - cpu| / max |cpu| <= G2_TOL for every array (combined X, inject, m);
 * the worst value is printed. Red proof: the foundry PTX built with -DFC_HC_RED=1/2/3 must
 * fail here too.
 *
 * Build (CUDA host): make USE_CUDA=1 tests/test_qwen4exp_hc_cuda
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "cuda/fc_cuda.h"
#include "qwen4exp_tiny.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/hc_cuda"
#define G2_TOL 1e-4f
#define N_TOK 12
#define HCD (TINY_HC * TINY_N_EMBD)
#define G2_FAIL 1e30f   /* finite: the build uses -ffast-math */

static fc_cuda_ctx *g_ctx;
static float g_worst;

typedef struct {
    fc_buffer *gamma, *down, *inject, *up, *inj_view;
    fc_hc_weights w;
} dev_hc;

static size_t row_bytes(const pn_qwen4exp_tensor *t) {
    return pn_gguf_type_size(t->type, (size_t)t->ne[0]);
}

static fc_buffer *upload(const pn_qwen4exp_tensor *t) {
    size_t rows = 1;
    for (int d = 1; d < t->n_dims; d++)
        rows *= (size_t)t->ne[d];
    return fc_buffer_from_ptr_ctx(g_ctx, t->data, rows * row_bytes(t));
}

/* The device copy of one mixer's weights; the merged tensor becomes down + an inject view. */
static void dev_hc_init(dev_hc *d, const pn_qwen4exp_hc_weights *w, int lr) {
    memset(d, 0, sizeof(*d));
    const pn_qwen4exp_tensor *down = w->down_inject ? w->down_inject : w->down;
    d->gamma = upload(w->norm);
    d->up = upload(w->up);
    d->down = upload(down);
    if (w->down_inject)
        d->inj_view = fc_buffer_offset_view(d->down, (size_t)lr * row_bytes(down));
    else if (w->inject)
        d->inject = upload(w->inject);
    d->w = (fc_hc_weights){ d->gamma, d->down, d->inj_view ? d->inj_view : d->inject, d->up,
                            (int)down->type, (int)row_bytes(down), (int)row_bytes(w->up) };
}

static void dev_hc_free(dev_hc *d) {
    fc_buffer_free_view(d->inj_view);
    fc_buffer_free(d->gamma);
    fc_buffer_free(d->down);
    fc_buffer_free(d->inject);
    fc_buffer_free(d->up);
}

/* NaN or inf by its bits: -ffast-math folds x != x away. */
static int bad_float(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static float rel_err(const float *got, const float *want, size_t n) {
    float diff = 0.0f, mag = 1e-30f;
    for (size_t i = 0; i < n; i++) {
        if (bad_float(got[i]))
            return G2_FAIL;
        const float e = fabsf(got[i] - want[i]);
        diff = e > diff ? e : diff;
        mag = fabsf(want[i]) > mag ? fabsf(want[i]) : mag;
    }
    return diff / mag;
}

/* One mixer over the N_TOK residuals X, alone and with a fused combine; returns the worst
 * error. The CPU side runs token by token, the device side as one batch. */
static float check_mixer(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_hc_weights *w,
                         const float *X, const char *name) {
    const int inj_on = w->down_inject || w->inject, e = hp->n_embd, hc = hp->hc_count;
    float *scratch = malloc(pn_qwen4exp_hc_scratch_floats(hp) * sizeof(float));
    static float m[N_TOK][TINY_N_EMBD], inj[N_TOK][TINY_HC], Xc[N_TOK][HCD];
    static float m2[N_TOK][TINY_N_EMBD], inj2[N_TOK][TINY_HC];
    static float gm[N_TOK][TINY_N_EMBD], ginj[N_TOK][TINY_HC], gXc[N_TOK][HCD];
    float worst = 0.0f;
    for (int t = 0; t < N_TOK; t++) {
        pn_qwen4exp_hc_mix(hp, w, X + t * HCD, m[t], inj_on ? inj[t] : NULL, scratch);
        if (!inj_on)   /* the head mixer: give the combine some inject logits anyway */
            for (int s = 0; s < hc; s++)
                inj[t][s] = 0.25f * (float)(s - 1);
        memcpy(Xc[t], X + t * HCD, sizeof(Xc[t]));
        pn_qwen4exp_hc_combine(hp, Xc[t], m[t], inj[t]);
        pn_qwen4exp_hc_mix(hp, w, Xc[t], m2[t], inj_on ? inj2[t] : NULL, scratch);
    }
    dev_hc d;
    dev_hc_init(&d, w, hp->hc_low_rank);
    const size_t fx = sizeof(float) * HCD * N_TOK;
    fc_buffer *dX = fc_buffer_from_ptr_ctx(g_ctx, X, fx), *dXo = fc_buffer_alloc_ctx(g_ctx, fx);
    fc_buffer *dy = fc_buffer_from_ptr_ctx(g_ctx, m, sizeof(m));
    fc_buffer *dinjp = fc_buffer_from_ptr_ctx(g_ctx, inj, sizeof(inj));
    fc_buffer *dm = fc_buffer_alloc_ctx(g_ctx, sizeof(gm));
    fc_buffer *dinj = inj_on ? fc_buffer_alloc_ctx(g_ctx, sizeof(ginj)) : NULL;
    fc_buffer *dxn = fc_buffer_alloc_ctx(g_ctx, fx);
    fc_buffer *dlo = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * hp->hc_low_rank * N_TOK);
    const fc_hc_dims dims = { e, hc, hp->hc_low_rank, hp->rms_eps };
    const fc_hc_io alone = { dX, NULL, NULL, NULL, dm, dinj, dxn, dlo };
    const fc_hc_io fused = { dX, dy, dinjp, dXo, dm, dinj, dxn, dlo };
    int rc = fc_hc_mix_ctx(g_ctx, &dims, &d.w, &alone, N_TOK);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(dm, gm);
    if (inj_on)
        fc_buffer_to_cpu(dinj, ginj);
    float e_m = rel_err(&gm[0][0], &m[0][0], N_TOK * e);
    float e_inj = inj_on ? rel_err(&ginj[0][0], &inj[0][0], N_TOK * hc) : 0.0f;
    rc |= fc_hc_mix_ctx(g_ctx, &dims, &d.w, &fused, N_TOK);
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(dm, gm);
    fc_buffer_to_cpu(dXo, gXc);
    if (inj_on)
        fc_buffer_to_cpu(dinj, ginj);
    const float f_m = rel_err(&gm[0][0], &m2[0][0], N_TOK * e);
    const float f_inj = inj_on ? rel_err(&ginj[0][0], &inj2[0][0], N_TOK * hc) : 0.0f;
    const float f_x = rel_err(&gXc[0][0], &Xc[0][0], N_TOK * HCD);
    rc |= fc_hc_combine_ctx(g_ctx, &dims, dX, dy, dinjp, N_TOK);   /* in place on X */
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu(dX, gXc);
    const float c_x = rel_err(&gXc[0][0], &Xc[0][0], N_TOK * HCD);
    const float all[6] = { e_m, e_inj, f_m, f_inj, f_x, c_x };
    for (int k = 0; k < 6; k++)
        worst = all[k] > worst ? all[k] : worst;
    worst = rc != 0 ? G2_FAIL : worst;
    printf("    %-14s m %.1e inj %.1e | fused: X %.1e m %.1e inj %.1e | combine %.1e\n", name,
           e_m, e_inj, f_x, f_m, f_inj, c_x);
    fc_buffer *bufs[] = { dX, dXo, dy, dinjp, dm, dinj, dxn, dlo };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        fc_buffer_free(bufs[i]);
    dev_hc_free(&d);
    free(scratch);
    return worst;
}

static pn_qwen4exp_hc_weights layer_hc(const pn_qwen4exp_layer *l, int ffn) {
    const pn_qwen4exp_tensor *dj = ffn ? &l->hc_ffn_down_inject : &l->hc_attn_down_inject;
    const pn_qwen4exp_tensor *d = ffn ? &l->hc_ffn_down : &l->hc_attn_down;
    const pn_qwen4exp_tensor *j = ffn ? &l->hc_ffn_inject : &l->hc_attn_inject;
    pn_qwen4exp_hc_weights w = { ffn ? &l->hc_ffn_norm : &l->hc_attn_norm,
                                 ffn ? &l->hc_ffn_up : &l->hc_attn_up,
                                 dj->data ? dj : NULL, d->data ? d : NULL, j->data ? j : NULL };
    return w;
}

/* The CPU forward over a prompt: the residual after every layer, and before the head. */
static int collect_residuals(const pn_qwen4exp_model *m, float *layer_X, float *head_X) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, N_TOK);
    if (!s)
        return -1;
    for (int t = 0; t < N_TOK; t++) {
        const uint32_t tok = (uint32_t)(t * 97 + 5) % TINY_N_VOCAB;
        if (pn_qwen4exp_session_step(s, tok, NULL, head_X + t * HCD) != 0) {
            pn_qwen4exp_session_free(s);
            return -1;
        }
        for (int il = 0; il < m->hp.n_layer; il++)
            memcpy(layer_X + ((size_t)il * N_TOK + t) * HCD, pn_qwen4exp_session_layer_out(s, il),
                   HCD * sizeof(float));
    }
    pn_qwen4exp_session_free(s);
    return 0;
}

/* Every mixer of one tiny model; the input of layer l's mixers is the residual after l - 1. */
static void run_model(int flip_pairs, const char *form) {
    tiny_opts o = { .flip_pairs = flip_pairs };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, form, &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    ASSERT_INT_EQ(m->hp.hc_count, TINY_HC);
    ASSERT_INT_EQ(m->hp.n_embd, TINY_N_EMBD);
    ASSERT_INT_EQ(m->layers[0].hc_attn_down_inject.data == NULL, flip_pairs);   /* the form asked */
    float *layer_X = malloc(sizeof(float) * HCD * N_TOK * m->hp.n_layer);
    float *head_X = malloc(sizeof(float) * HCD * N_TOK);
    ASSERT_INT_EQ(collect_residuals(m, layer_X, head_X), 0);
    printf("  %s form\n", form);
    float worst = 0.0f;
    for (int il = 0; il < m->hp.n_layer; il++) {
        const float *X = layer_X + (size_t)(il ? il - 1 : 0) * N_TOK * HCD;
        char name[32];
        for (int ffn = 0; ffn < 2; ffn++) {
            const pn_qwen4exp_hc_weights w = layer_hc(&m->layers[il], ffn);
            snprintf(name, sizeof(name), "blk.%d.%s", il, ffn ? "ffn" : "attn");
            worst = fmaxf(worst, check_mixer(&m->hp, &w, X, name));
        }
    }
    const pn_qwen4exp_hc_weights head = { &m->output_hc_norm, &m->output_hc_up, NULL,
                                          &m->output_hc_down, NULL };
    worst = fmaxf(worst, check_mixer(&m->hp, &head, head_X, "head"));
    g_worst = fmaxf(g_worst, worst);
    free(layer_X);
    free(head_X);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    ASSERT_TRUE(worst <= G2_TOL);
}

static void test_merged_form(void) { run_model(0, "merged"); }

static void test_split_form(void) { run_model(1, "split"); }

int main(void) {
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || !fc_hc_available_ctx(g_ctx)) {
        printf("test_qwen4exp_hc_cuda: hyper-connection kernels not available -- FAIL\n");
        return 1;
    }
    RUN_TEST(merged_form);
    RUN_TEST(split_form);
    printf("  G2 worst rel err %.2e (tol %.0e)\n", (double)g_worst, (double)G2_TOL);
    TEST_REPORT();
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed > 0 ? 1 : 0;
}
