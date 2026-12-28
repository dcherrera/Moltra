/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_qwen3_asr_ops_cuda.c — the CUDA encoder op table against the CPU reference op table, at
 * the model's shapes with random weights, on ONE die (no model file)
 *
 *   A. gemm_bias for F32, BF16, F16 and Q8_0 weights (104 rows, 1024 -> 1024 and 1024 -> 4096), on
 *      both GEMM arms (the default SGEMM, PN_ASR_CUDA_GEMM=nx);
 *   B. layer_norm_bias, gelu_erf, add;
 *   C. the stem on 3 chunks (128 mels x 100 frames, 480 channels, conv_out 7680 -> 1024);
 *   D. windowed attention, 16 heads x 64, windows 104 + 39;
 *   E. sinusoid_pe_add with chunks 13 apart (the periodic table) and irregular chunks: bit for bit;
 *   F. pn_asr_encode end to end: a 2-layer encoder at full width on 1,100 frames (143 tokens,
 *      two windows).
 * Each comparison prints max |cuda - cpu| / max |cpu|; the bounds are below. The kernels are
 * bit-exact against their own C references (Foundry), not against this CPU table, whose
 * reduction orders differ: these are float-noise bounds.
 *
 * Red proof: build with -DQWEN3_ASR_CUDA_RED=1 (conv_out without its column permutation) or
 * 2 (the periodic position table one row off); each must fail C/F or E.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/qwen3_asr.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/models/qwen3_asr_ops_cuda.h"

#ifdef USE_CUDA

#define TOL_LINEAR 2e-5
#define TOL_STEM 1e-4
#define TOL_ENCODE 2e-4

static int g_failed;
static const pn_asr_ops *g_cpu;
static pn_asr_ops *g_cu;
static const char *g_arm = "default";   /* the GEMM arm the linear cases run on */

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed += !ok;
}

static float *rnd(size_t n, unsigned seed, float scale)
{
    float *v = malloc(n * sizeof(float));
    unsigned s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        v[i] = scale * ((float)(s >> 8) / 8388608.0f - 1.0f);
    }
    return v;
}

/* max |a - b| / max |b| */
static double rel_err(const float *a, const float *b, size_t n)
{
    double e = 0.0, m = 1e-30;
    for (size_t i = 0; i < n; i++) {
        e = fmax(e, fabs((double)a[i] - b[i]));
        m = fmax(m, fabs((double)b[i]));
    }
    return e / m;
}

/* A device buffer holding host values. */
static pn_asr_buf dev(const float *h, size_t n)
{
    pn_asr_buf b = { NULL, 0 };
    if (g_cu->alloc(g_cu->ctx, &b, n) == 0 && h)
        g_cu->upload(g_cu->ctx, &b, h, n);
    return b;
}

static float *back(const pn_asr_buf *b)
{
    float *h = malloc(b->n * sizeof(float));
    g_cu->download(g_cu->ctx, h, b, b->n);
    return h;
}

static int report(const char *what, const float *cu, const float *cpu, size_t n, double tol)
{
    double e = rel_err(cu, cpu, n);
    char line[160];
    snprintf(line, sizeof line, "%s (rel err %.3g, bound %.0e)", what, e, tol);
    check(e <= tol, line);
    return e <= tol;
}

/* ---- A: linear layers ---- */

static uint16_t to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }

static void *weight_bytes(const float *f, size_t n, pn_asr_wtype t, int cols)
{
    if (t == PN_ASR_W_F32)
        return memcpy(malloc(n * 4), f, n * 4);
    if (t == PN_ASR_W_BF16 || t == PN_ASR_W_F16) {
        uint16_t *h = malloc(n * 2);
        for (size_t i = 0; i < n; i++)
            h[i] = t == PN_ASR_W_BF16 ? to_bf16(f[i]) : 0;
        if (t == PN_ASR_W_F16) {
            for (size_t i = 0; i < n; i++)
                h[i] = pn_float_to_half(f[i]);
        }
        return h;
    }
    size_t blocks = n / 32;   /* Q8_0: d (binary16) + 32 int8 per block */
    unsigned char *q = malloc(blocks * 34);
    for (size_t b = 0; b < blocks; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++)
            amax = fmaxf(amax, fabsf(f[b * 32 + i]));
        float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        uint16_t dh = pn_float_to_half(d);
        memcpy(q + b * 34, &dh, 2);
        for (int i = 0; i < 32; i++)
            ((signed char *)q)[b * 34 + 2 + i] = (signed char)lrintf(f[b * 32 + i] * id);
    }
    (void)cols;
    return q;
}

static void gemm_case(pn_asr_wtype t, const char *name, int out, int in)
{
    int rows = 104;
    float *wf = rnd((size_t)out * in, 3, 0.05f), *x = rnd((size_t)rows * in, 4, 1.0f);
    float *bias = rnd((size_t)out, 5, 0.1f), *ycpu = calloc((size_t)rows * out, 4);
    void *wb = weight_bytes(wf, (size_t)out * in, t, in);
    pn_asr_weight wc = { wb, NULL, t, out, in }, wg = wc;
    pn_asr_buf xc = { x, (size_t)rows * in }, bc = { bias, (size_t)out }, yc = { ycpu, (size_t)rows * out };
    g_cpu->upload_weight(g_cpu->ctx, &wc);
    g_cpu->gemm_bias(g_cpu->ctx, &yc, &xc, &wc, &bc, rows);
    pn_asr_buf xg = dev(x, xc.n), bg = dev(bias, bc.n), yg = dev(NULL, yc.n);
    int rc = g_cu->upload_weight(g_cu->ctx, &wg) | g_cu->gemm_bias(g_cu->ctx, &yg, &xg, &wg, &bg, rows);
    float *ygh = back(&yg);
    char what[80];
    snprintf(what, sizeof what, "A: gemm_bias %s %s %dx%d", g_arm, name, out, in);
    report(what, ygh, ycpu, yc.n, TOL_LINEAR);
    check(rc == 0, "A: launches");
    g_cu->release(g_cu->ctx, &xg); g_cu->release(g_cu->ctx, &bg); g_cu->release(g_cu->ctx, &yg);
    free(wf); free(x); free(bias); free(ycpu); free(wb); free(ygh);
}

/* Both GEMM arms: the table's default (cuBLAS SGEMM on f32 copies) and PN_ASR_CUDA_GEMM=nx (the
 * weight type's batched matvec), a second table on the same die. */
static void test_linear(void)
{
    char err[160] = "";
    setenv("PN_ASR_CUDA_GEMM", "nx", 1);
    pn_asr_ops *nx = pn_asr_ops_cuda_new(0, err, sizeof err);
    unsetenv("PN_ASR_CUDA_GEMM");
    check(nx != NULL, "A: a batched-matvec table");
    pn_asr_ops *dflt = g_cu;
    for (int arm = 0; arm < 2 && (arm == 0 || nx); arm++) {
        g_cu = arm ? nx : dflt;
        g_arm = arm ? "nx" : "default";
        gemm_case(PN_ASR_W_F32, "f32", 1024, 1024);
        gemm_case(PN_ASR_W_BF16, "bf16", 1024, 1024);
        gemm_case(PN_ASR_W_F16, "f16", 1024, 1024);
        gemm_case(PN_ASR_W_Q8_0, "q8_0", 1024, 1024);
        gemm_case(PN_ASR_W_BF16, "bf16", 4096, 1024);
    }
    g_cu = dflt;
    g_arm = "default";
    pn_asr_ops_cuda_free(nx);
}

/* ---- B: norm and elementwise ---- */

static void test_norm_elementwise(void)
{
    int rows = 104, d = 1024;
    size_t n = (size_t)rows * d;
    float *x = rnd(n, 7, 3.0f), *g = rnd((size_t)d, 8, 1.0f), *b = rnd((size_t)d, 9, 0.2f);
    float *ycpu = calloc(n, 4), *gel = memcpy(malloc(n * 4), x, n * 4), *sum = memcpy(malloc(n * 4), x, n * 4);
    pn_asr_buf xc = { x, n }, gc = { g, (size_t)d }, bc = { b, (size_t)d }, yc = { ycpu, n };
    pn_asr_buf gelc = { gel, n }, sumc = { sum, n };
    g_cpu->layer_norm_bias(g_cpu->ctx, &yc, &xc, &gc, &bc, rows, d, 1e-5f);
    g_cpu->gelu_erf(g_cpu->ctx, &gelc, n);
    g_cpu->add(g_cpu->ctx, &sumc, &xc, n);
    pn_asr_buf xg = dev(x, n), gg = dev(g, (size_t)d), bg = dev(b, (size_t)d), yg = dev(NULL, n);
    pn_asr_buf gelg = dev(x, n), sumg = dev(x, n);
    g_cu->layer_norm_bias(g_cu->ctx, &yg, &xg, &gg, &bg, rows, d, 1e-5f);
    g_cu->gelu_erf(g_cu->ctx, &gelg, n);
    g_cu->add(g_cu->ctx, &sumg, &xg, n);
    float *y1 = back(&yg), *y2 = back(&gelg), *y3 = back(&sumg);
    report("B: layer_norm_bias", y1, ycpu, n, 1e-5);
    report("B: gelu_erf", y2, gel, n, 1e-6);
    check(memcmp(y3, sum, n * 4) == 0, "B: add bit for bit");
    pn_asr_buf all[] = { xg, gg, bg, yg, gelg, sumg };
    for (int i = 0; i < 6; i++)
        g_cu->release(g_cu->ctx, &all[i]);
    free(x); free(g); free(b); free(ycpu); free(gel); free(sum); free(y1); free(y2); free(y3);
}

/* ---- C: the stem ---- */

static pn_asr_weight host_w(float *v, int rows, int cols)
{
    pn_asr_weight w = { v, NULL, PN_ASR_W_F32, rows, cols };
    return w;
}

/* Random encoder weights at full width with n_layer layers; CPU buffers point at host arrays,
 * the CUDA copy's at device buffers. keep[] collects the host arrays. */
static void make_weights(pn_asr_encoder_weights *wc, pn_asr_encoder_weights *wg, int n_layer,
                         float **keep, int *nk)
{
    memset(wc, 0, sizeof *wc);
    unsigned seed = 100;
    #define MAT(field, r, c, s) do { float *v_ = rnd((size_t)(r) * (c), seed++, (s)); keep[(*nk)++] = v_; \
        wc->field = host_w(v_, (r), (c)); } while (0)
    #define VEC(field, len, base, s) do { float *v_ = rnd((size_t)(len), seed++, (s)); \
        for (int i_ = 0; i_ < (len); i_++) { v_[i_] += (base); } keep[(*nk)++] = v_; \
        wc->field.p = v_; wc->field.n = (size_t)(len); } while (0)
    MAT(conv[0], 480, 9, 0.3f);
    MAT(conv[1], 480, 4320, 0.02f);
    MAT(conv[2], 480, 4320, 0.02f);
    for (int i = 0; i < 3; i++)
        VEC(conv_b[i], 480, 0.0f, 0.1f);
    MAT(conv_out, 1024, 7680, 0.01f);
    for (int l = 0; l < n_layer; l++) {
        VEC(layer[l].ln1_g, 1024, 1.0f, 0.1f); VEC(layer[l].ln1_b, 1024, 0.0f, 0.1f);
        VEC(layer[l].ln2_g, 1024, 1.0f, 0.1f); VEC(layer[l].ln2_b, 1024, 0.0f, 0.1f);
        MAT(layer[l].wq, 1024, 1024, 0.03f); MAT(layer[l].wk, 1024, 1024, 0.03f);
        MAT(layer[l].wv, 1024, 1024, 0.03f); MAT(layer[l].wo, 1024, 1024, 0.03f);
        MAT(layer[l].w1, 4096, 1024, 0.03f); MAT(layer[l].w2, 1024, 4096, 0.015f);
        VEC(layer[l].bq, 1024, 0.0f, 0.05f); VEC(layer[l].bk, 1024, 0.0f, 0.05f);
        VEC(layer[l].bv, 1024, 0.0f, 0.05f); VEC(layer[l].bo, 1024, 0.0f, 0.05f);
        VEC(layer[l].b1, 4096, 0.0f, 0.05f); VEC(layer[l].b2, 1024, 0.0f, 0.05f);
    }
    VEC(ln_post_g, 1024, 1.0f, 0.1f); VEC(ln_post_b, 1024, 0.0f, 0.1f);
    MAT(proj1, 1024, 1024, 0.03f); MAT(proj2, 2048, 1024, 0.03f);
    VEC(proj1_b, 1024, 0.0f, 0.05f); VEC(proj2_b, 2048, 0.0f, 0.05f);
    #undef MAT
    #undef VEC
    *wg = *wc;   /* weights share the host bytes; every buffer gets a device copy */
    pn_asr_buf *bufs[] = { &wg->conv_b[0], &wg->conv_b[1], &wg->conv_b[2], &wg->ln_post_g,
                           &wg->ln_post_b, &wg->proj1_b, &wg->proj2_b };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        *bufs[i] = dev(bufs[i]->p, bufs[i]->n);
    for (int l = 0; l < n_layer; l++) {
        pn_asr_enc_layer *L = &wg->layer[l];
        pn_asr_buf *lb[] = { &L->ln1_g, &L->ln1_b, &L->ln2_g, &L->ln2_b, &L->bq, &L->bk, &L->bv,
                             &L->bo, &L->b1, &L->b2 };
        for (size_t i = 0; i < sizeof lb / sizeof lb[0]; i++)
            *lb[i] = dev(lb[i]->p, lb[i]->n);
        pn_asr_weight *lw[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w2 };
        for (size_t i = 0; i < sizeof lw / sizeof lw[0]; i++)
            g_cu->upload_weight(g_cu->ctx, lw[i]);
    }
    g_cu->upload_weight(g_cu->ctx, &wg->proj1);
    g_cu->upload_weight(g_cu->ctx, &wg->proj2);
}

static pn_asr_encoder_weights g_wc, g_wg;

static void test_stem(void)
{
    int n = 3;
    size_t nm = (size_t)n * 128 * 100, ny = (size_t)n * 13 * 1024;
    float *mel = rnd(nm, 21, 1.0f), *ycpu = calloc(ny, 4);
    pn_asr_buf mc = { mel, nm }, yc = { ycpu, ny };
    g_cpu->stem(g_cpu->ctx, &yc, &mc, &g_wc, n, 128, 100);
    pn_asr_buf mg = dev(mel, nm), yg = dev(NULL, ny);
    check(g_cu->stem(g_cu->ctx, &yg, &mg, &g_wg, n, 128, 100) == 0, "C: stem runs");
    float *y = back(&yg);
    report("C: stem, 3 chunks", y, ycpu, ny, TOL_STEM);
    g_cu->release(g_cu->ctx, &mg); g_cu->release(g_cu->ctx, &yg);
    free(mel); free(ycpu); free(y);
}

/* ---- D: attention ---- */

static void test_attention(void)
{
    int n_tok = 143, ld = 1024;
    const int win[] = { 0, 104, 143 };
    size_t n = (size_t)n_tok * ld;
    float *q = rnd(n, 31, 1.0f), *k = rnd(n, 32, 1.0f), *v = rnd(n, 33, 1.0f), *ocpu = calloc(n, 4);
    pn_asr_buf qc = { q, n }, kc = { k, n }, vc = { v, n }, oc = { ocpu, n };
    g_cpu->attn_window_bidir(g_cpu->ctx, &oc, &qc, &kc, &vc, n_tok, 16, 64, win, 2);
    pn_asr_buf qg = dev(q, n), kg = dev(k, n), vg = dev(v, n), og = dev(NULL, n);
    check(g_cu->attn_window_bidir(g_cu->ctx, &og, &qg, &kg, &vg, n_tok, 16, 64, win, 2) == 0,
          "D: attention runs");
    float *o = back(&og);
    report("D: attn_window_bidir 104 + 39", o, ocpu, n, 1e-5);
    pn_asr_buf all[] = { qg, kg, vg, og };
    for (int i = 0; i < 4; i++)
        g_cu->release(g_cu->ctx, &all[i]);
    free(q); free(k); free(v); free(ocpu); free(o);
}

/* ---- E: position embedding ---- */

static void pe_case(const int *starts, int n_chunks, int n_tok, const char *what)
{
    size_t n = (size_t)n_tok * 1024;
    float *x = rnd(n, 41, 1.0f), *xc = memcpy(malloc(n * 4), x, n * 4);
    pn_asr_buf bc = { xc, n };
    g_cpu->sinusoid_pe_add(g_cpu->ctx, &bc, n_tok, 1024, starts, n_chunks);
    pn_asr_buf bg = dev(x, n);
    int rc = g_cu->sinusoid_pe_add(g_cu->ctx, &bg, n_tok, 1024, starts, n_chunks);
    float *y = back(&bg);
    check(rc == 0 && memcmp(y, xc, n * 4) == 0, what);
    g_cu->release(g_cu->ctx, &bg);
    free(x); free(xc); free(y);
}

static void test_pe(void)
{
    const int regular[] = { 0, 13, 26, 39 }, irregular[] = { 0, 13, 20, 33 };
    pe_case(regular, 4, 46, "E: PE, chunks 13 apart, bit for bit");
    pe_case(irregular, 4, 40, "E: PE, irregular chunks, bit for bit");
}

/* ---- F: the whole encoder ---- */

static void test_encode(void)
{
    pn_asr_hparams hp = { 16000, 400, 160, 128, 100, 800, 480, 1024, 2, 16, 4096, 2048, 1500, 1e-5f,
                          0, 0, 0, 0, 0, 0, { 0, 0 } };
    int frames = 1100, nt = pn_asr_encoder_tokens(frames), a_n = 0, b_n = 0;
    float *mel = rnd((size_t)128 * frames, 51, 1.0f);
    float *a = calloc((size_t)nt * 2048, 4), *b = calloc((size_t)nt * 2048, 4);
    int rc = pn_asr_encode(g_cpu, &hp, &g_wc, mel, frames, a, &a_n) |
             pn_asr_encode(g_cu, &hp, &g_wg, mel, frames, b, &b_n);
    check(rc == 0 && a_n == nt && b_n == nt, "F: both encoders ran, same token count");
    char what[80];
    snprintf(what, sizeof what, "F: encoder output, 2 layers, %d frames -> %d tokens", frames, nt);
    report(what, b, a, (size_t)nt * 2048, TOL_ENCODE);
    free(mel); free(a); free(b);
}

int main(void)
{
    char err[160] = "";
    g_cpu = pn_asr_ops_cpu();
    g_cu = pn_asr_ops_cuda_new(0, err, sizeof err);
    if (!g_cu) {
        printf("test_qwen3_asr_ops_cuda: no CUDA op table (%s) -- FAIL\n", err);
        return 1;
    }
    printf("test_qwen3_asr_ops_cuda\n");
    test_linear();
    test_norm_elementwise();
    float *keep[256];
    int nk = 0;
    make_weights(&g_wc, &g_wg, 2, keep, &nk);
    test_stem();
    test_attention();
    test_pe();
    test_encode();
    for (int i = 0; i < nk; i++)
        free(keep[i]);
    pn_asr_ops_cuda_free(g_cu);   /* the device copies of the weight buffers go with the table */
    if (g_failed) {
        printf("test_qwen3_asr_ops_cuda: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_qwen3_asr_ops_cuda: all passed\n");
    return 0;
}

#else
int main(void)
{
    printf("test_qwen3_asr_ops_cuda: needs a USE_CUDA=1 build -- SKIP\n");
    return 0;
}
#endif /* USE_CUDA */
