/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_vocoder_ops_cuda.c
 * @brief  The CUDA vocoder table against the CPU table, op by op, at Kokoro-82M shapes (needs one
 *         CUDA die; USE_CUDA=1 build). Same inputs through both tables; the die's output must be
 *         within a relative bound of the CPU's (max |d| / max |cpu|): 2e-6 for exact-order ops
 *         and layout (0 for copies), 1e-5 for the reductions (convolutions on both paths, direct
 *         and GEMM; norms, attention, cuBLAS linear,
 *         STFT), 1e-4 for the harmonic source (phase in float vs double). Also: alloc is
 *         zeroed, views (ptr + n) address the same allocation, an op the die lacks sets the
 *         error, and the error clears once taken; the channel-first GEMM conv equal to the time-major one and the
 *         windowed GEMM conv_transpose to one window, bit for bit.
 *
 *         Red proof: build vocoder_ops_cuda*.c with -DVC_RED=1 (LSTM reverse flag dropped),
 *         2 (concat order swapped), 3 (STFT magnitude and phase swapped), 4 (a reused buffer not
 *         zeroed), 5 (the GEMM conv's im2col padding one off), 6 (gather ignores accumulate), 7 (the
 *         attention bias dropped), 8 (the GEMM conv_transpose one row short on a causal trim), 9 (the
 *         channel-first GEMM conv's output stride its chunk, not T) or 10 (the windowed GEMM conv_transpose
 *         skipping a row a window);
 *         each must fail. Codec shapes: rms_norm, rope_neox, causal-window and cross attention, the
 *         RVQ gather sum, channel_affine, SiLU / clamp, causal conv_transpose1d.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/models/vocoder_ops.h"
#include "../src/models/vocoder_ops_cuda.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

#define VC_PI 3.14159265358979323846

static const pn_voc_ops *C, *G;

typedef struct {
    pn_vbuf c, g;
    size_t n;
} pair;

static pair mk(size_t n, uint64_t seed, float scale, float offset)
{
    pair p = { .n = n };
    float *h = malloc(sizeof(float) * (n ? n : 1));
    for (size_t i = 0; i < n; i++)
        h[i] = offset + scale * check_rand_f(&seed);
    C->alloc(&p.c, n);
    G->alloc(&p.g, n);
    if (seed)
        C->upload(&p.c, h, n), G->upload(&p.g, h, n);
    free(h);
    return p;
}

static pair zeros(size_t n) { return mk(n, 0, 0.0f, 0.0f); }

static void drop(pair *p)
{
    C->release(&p->c);
    G->release(&p->g);
}

/* Non-finite by its bits (the build uses -ffast-math, so x != x proves nothing). */
static int nonfinite(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return (u & 0x7f800000u) == 0x7f800000u;
}

/* max |gpu - cpu| / (max |cpu| + 1e-12) over the first n; 1e30 when either side is non-finite. */
static double diff(const pair *p, size_t n)
{
    float *a = malloc(sizeof(float) * n), *b = malloc(sizeof(float) * n);
    C->download(a, &p->c, n);
    G->download(b, &p->g, n);
    double d = 0.0, m = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (nonfinite(a[i]) || nonfinite(b[i])) {
            d = 1e30;
            break;
        }
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > d)
            d = e;
        if (fabs(a[i]) > m)
            m = fabs(a[i]);
    }
    free(a);
    free(b);
    return d / (m + 1e-12);
}

static void no_error(const char *what)
{
    char err[256];
    if (pn_voc_cuda_take_error(err, sizeof(err)))
        CHECK(0, "%s: %s", what, err);
}

#define BOTH(call_c, call_g) do { call_c; call_g; } while (0)
#define CK(p, n, tol, what) do { double e_ = diff(&(p), (n)); no_error(what); \
    CHECK(e_ <= (tol), "%s: rel diff %.3g > %.3g", what, e_, (double)(tol)); } while (0)

static void check_memory(void)
{
    pair z = zeros(1000);
    float h[1000];
    G->download(h, &z.g, 1000);
    int all0 = 1;
    for (int i = 0; i < 1000; i++)
        all0 &= h[i] == 0.0f;
    CHECK(all0, "alloc is zeroed");
    pn_vbuf view = { z.g.ptr + 500, 500 };
    float in[500];
    for (int i = 0; i < 500; i++)
        in[i] = (float)i;
    CHECK(G->upload(&view, in, 500) == 0, "upload through a view");
    G->download(h, &z.g, 1000);
    CHECK(h[499] == 0.0f && h[500] == 0.0f && h[999] == 499.0f, "a view addresses ptr + n");
    pn_vbuf past = { z.g.ptr + 900, 200 };
    CHECK(G->upload(&past, in, 200) != 0, "a view past the end is refused");
    char err[256];
    CHECK(pn_voc_cuda_take_error(err, sizeof(err)) == 1, "the refusal set the error");
    CHECK(pn_voc_cuda_take_error(err, sizeof(err)) == 0, "the error clears once taken");
    drop(&z);
    /* a released buffer comes back from the cache: still zeroed for its next user */
    pn_vbuf r;
    float ones[1000];
    for (int i = 0; i < 1000; i++)
        ones[i] = 1.0f;
    G->alloc(&r, 1000);
    G->upload(&r, ones, 1000);
    G->release(&r);
    G->alloc(&r, 1000);
    G->download(h, &r, 1000);
    all0 = 1;
    for (int i = 0; i < 1000; i++)
        all0 &= h[i] == 0.0f;
    CHECK(all0, "a reused buffer is zeroed");
    G->release(&r);
}

static void check_conv_mode(const char *mode)
{
    setenv("PN_VOC_CUDA_CONV", mode, 1);
    printf("  conv path: %s\n", mode);
    struct { int cin, cout, t, k, s, d, g, pad; } cs[] = {
        { 512, 512, 200, 5, 1, 1, 1, 2 },     /* text encoder CNN */
        { 256, 256, 2000, 11, 1, 3, 1, 15 },  /* generator resblock, dilation 3 */
        { 22, 256, 1200, 12, 6, 1, 1, 3 },    /* noise conv, stride 6 */
        { 514, 514, 160, 3, 1, 1, 514, 1 },   /* depthwise */
    };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        pn_voc_conv1d p = { 1, cs[i].cin, cs[i].t, cs[i].cout, cs[i].k, cs[i].s, cs[i].d, cs[i].g,
                            cs[i].pad, 0 };
        p.t_out = (cs[i].t + 2 * cs[i].pad - cs[i].d * (cs[i].k - 1) - 1) / cs[i].s + 1;
        pair x = mk((size_t)cs[i].cin * cs[i].t, 11 + i, 1.0f, 0.0f);
        pair w = mk((size_t)cs[i].cout * (cs[i].cin / cs[i].g) * cs[i].k, 21 + i, 0.05f, 0.0f);
        pair b = mk((size_t)cs[i].cout, 31 + i, 0.1f, 0.0f), y = zeros((size_t)cs[i].cout * p.t_out);
        BOTH(C->conv1d(&p, &x.c, &w.c, &b.c, &y.c), G->conv1d(&p, &x.g, &w.g, &b.g, &y.g));
        CK(y, y.n, 1e-5, "conv1d");   /* the GEMM path sums in cuBLAS's order */
        drop(&x); drop(&w); drop(&b); drop(&y);
    }
    /* generator upsamplers: 512 -> 256 k20 s10, 256 -> 128 k12 s6 (padding (k - s) / 2); the Qwen3-TTS
     * codec's causal ones (no padding, the last k - s trimmed): 768 -> 384 k10 s5, 192 -> 96 k6 s3 */
    int ci[4] = { 512, 256, 768, 192 }, co[4] = { 256, 128, 384, 96 }, k[4] = { 20, 12, 10, 6 };
    int s[4] = { 10, 6, 5, 3 }, t[4] = { 80, 800, 60, 800 };
    for (int i = 0; i < 4; i++) {
        int causal = i >= 2, pad = causal ? 0 : (k[i] - s[i]) / 2;
        pn_voc_conv_t1d p = { 1, ci[i], t[i], co[i], k[i], s[i], 1, pad,
                              causal ? t[i] * s[i] : (t[i] - 1) * s[i] - 2 * pad + k[i] };
        pair x = mk((size_t)ci[i] * t[i], 41 + i, 1.0f, 0.0f);
        pair w = mk((size_t)ci[i] * co[i] * k[i], 51 + i, 0.05f, 0.0f);
        pair b = mk((size_t)co[i], 61 + i, 0.1f, 0.0f), y = zeros((size_t)co[i] * p.t_out);
        BOTH(C->conv_transpose1d(&p, &x.c, &w.c, &b.c, &y.c), G->conv_transpose1d(&p, &x.g, &w.g, &b.g, &y.g));
        CK(y, y.n, 1e-5, causal ? "conv_transpose1d (causal)" : "conv_transpose1d");
        drop(&x); drop(&w); drop(&b); drop(&y);
    }
}

/* The GEMM conv channel-first (im2col from x itself, the GEMM straight into y) against the time-major one
 * (PN_VOC_CUDA_CONV_ROWS=1: transposes around the row im2col), at the Oobleck VAE's shapes and a strided one: the
 * same bits. */
static void check_conv_cf(void)
{
    setenv("PN_VOC_CUDA_CONV", "gemm", 1);
    struct { int cin, cout, t, k, s, d, pad; } cs[] = {
        { 64, 2048, 384, 7, 1, 1, 3 },      /* the VAE's conv1 */
        { 512, 512, 3000, 7, 1, 9, 27 },    /* a residual conv, dilation 9 */
        { 128, 128, 20000, 7, 1, 3, 9 },    /* the last block's, dilation 3, two im2col chunks */
        { 256, 256, 8000, 1, 1, 1, 0 },     /* a residual 1x1 */
        { 22, 256, 1200, 12, 6, 1, 3 },     /* stride 6 */
    };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        pn_voc_conv1d p = { 1, cs[i].cin, cs[i].t, cs[i].cout, cs[i].k, cs[i].s, cs[i].d, 1, cs[i].pad, 0 };
        p.t_out = (cs[i].t + 2 * cs[i].pad - cs[i].d * (cs[i].k - 1) - 1) / cs[i].s + 1;
        const size_t n = (size_t)cs[i].cout * p.t_out;
        pair x = mk((size_t)cs[i].cin * cs[i].t, 111 + i, 1.0f, 0.0f);
        pair w = mk((size_t)cs[i].cout * cs[i].cin * cs[i].k, 121 + i, 0.05f, 0.0f);
        pair b = mk((size_t)cs[i].cout, 131 + i, 0.1f, 0.0f), yr = zeros(n), yc = zeros(n);
        setenv("PN_VOC_CUDA_CONV_ROWS", "1", 1);
        G->conv1d(&p, &x.g, &w.g, &b.g, &yr.g);
        unsetenv("PN_VOC_CUDA_CONV_ROWS");
        G->conv1d(&p, &x.g, &w.g, &b.g, &yc.g);
        no_error("conv1d channel-first");
        float *a = malloc(sizeof(float) * n), *c = malloc(sizeof(float) * n);
        G->download(a, &yr.g, n);
        G->download(c, &yc.g, n);
        size_t bad = 0;
        for (size_t j = 0; j < n; j++)
            bad += memcmp(&a[j], &c[j], sizeof(float)) != 0;
        CHECK(bad == 0, "conv1d %d -> %d k%d s%d d%d: channel-first differs from time-major in %zu of %zu", cs[i].cin,
              cs[i].cout, cs[i].k, cs[i].s, cs[i].d, bad, n);
        free(a);
        free(c);
        drop(&x); drop(&w); drop(&b); drop(&yr); drop(&yc);
    }
}

/* The GEMM conv_transpose1d in windows of output rows (Y for their input frames only) against one window
 * (PN_VOC_CUDA_CONVT_WHOLE=1), at the Oobleck VAE's upsamplers (k = 2s, pad s / 2, t_out = t * s): the same bits. */
static void check_convt_windows(void)
{
    setenv("PN_VOC_CUDA_CONV", "gemm", 1);
    struct { int cin, cout, t, s; } cs[] = { { 256, 128, 70000, 2 }, { 512, 256, 20000, 4 }, { 1024, 512, 3000, 6 } };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        pn_voc_conv_t1d p = { 1, cs[i].cin, cs[i].t, cs[i].cout, 2 * cs[i].s, cs[i].s, 1, cs[i].s / 2,
                              cs[i].t * cs[i].s };
        const size_t n = (size_t)cs[i].cout * p.t_out;
        pair x = mk((size_t)cs[i].cin * cs[i].t, 141 + i, 1.0f, 0.0f);
        pair w = mk((size_t)cs[i].cin * cs[i].cout * p.kernel, 151 + i, 0.05f, 0.0f);
        pair b = mk((size_t)cs[i].cout, 161 + i, 0.1f, 0.0f), y1 = zeros(n), yw = zeros(n);
        setenv("PN_VOC_CUDA_CONVT_WHOLE", "1", 1);
        G->conv_transpose1d(&p, &x.g, &w.g, &b.g, &y1.g);
        unsetenv("PN_VOC_CUDA_CONVT_WHOLE");
        G->conv_transpose1d(&p, &x.g, &w.g, &b.g, &yw.g);
        no_error("conv_transpose1d in windows");
        float *a = malloc(sizeof(float) * n), *c = malloc(sizeof(float) * n);
        G->download(a, &y1.g, n);
        G->download(c, &yw.g, n);
        size_t bad = 0;
        for (size_t j = 0; j < n; j++)
            bad += memcmp(&a[j], &c[j], sizeof(float)) != 0;
        CHECK(bad == 0, "conv_transpose1d %d -> %d s%d: windows differ from one in %zu of %zu", cs[i].cin, cs[i].cout,
              cs[i].s, bad, n);
        free(a);
        free(c);
        drop(&x); drop(&w); drop(&b); drop(&y1); drop(&yw);
    }
}

static void check_conv(void)
{
    check_conv_mode("direct");
    check_conv_mode("gemm");
    check_conv_cf();
    check_convt_windows();
    unsetenv("PN_VOC_CUDA_CONV");
}

static void check_linear_act(void)
{
    pair x = mk(510 * 768, 71, 1.0f, 0.0f), w = mk(2048 * 768, 72, 0.03f, 0.0f);
    pair b = mk(2048, 73, 0.1f, 0.0f), y = zeros(510 * 2048);
    BOTH(C->linear(510, 768, 2048, &x.c, &w.c, &b.c, &y.c), G->linear(510, 768, 2048, &x.g, &w.g, &b.g, &y.g));
    CK(y, y.n, 1e-5, "linear 510 x 768 -> 2048");
    pn_voc_act acts[] = { PN_VOC_ACT_LEAKY_RELU, PN_VOC_ACT_GELU_TANH, PN_VOC_ACT_TANH,
                          PN_VOC_ACT_SIGMOID, PN_VOC_ACT_SIN, PN_VOC_ACT_GELU_ERF };
    for (size_t i = 0; i < sizeof(acts) / sizeof(acts[0]); i++) {
        pair a = mk(100000, 80 + i, 6.0f, 0.0f);
        BOTH(C->act(acts[i], 0.2f, a.n, &a.c, &a.c), G->act(acts[i], 0.2f, a.n, &a.g, &a.g));
        CK(a, a.n, 2e-6, "act");
        drop(&a);
    }
    pair z = mk(510 * 2048, 74, 1.0f, 0.0f);
    BOTH(C->axpbz(y.n, 0.5f, &y.c, -1.5f, &z.c, &y.c), G->axpbz(y.n, 0.5f, &y.g, -1.5f, &z.g, &y.g));
    CK(y, y.n, 2e-6, "axpbz");
    BOTH(C->mul(y.n, &y.c, &z.c, &y.c), G->mul(y.n, &y.g, &z.g, &y.g));
    CK(y, y.n, 2e-6, "mul");
    pair al = mk(256, 75, 0.5f, 1.0f), sx = mk(256 * 4000, 76, 3.0f, 0.0f);
    pn_voc_snake sp = { .batch = 1, .channels = 256, .t = 4000 };
    BOTH(C->snake(&sp, &sx.c, &al.c, NULL, &sx.c), G->snake(&sp, &sx.g, &al.g, NULL, &sx.g));
    CK(sx, sx.n, 2e-6, "snake");
    drop(&x); drop(&w); drop(&b); drop(&y); drop(&z); drop(&al); drop(&sx);
}

static void check_norms(void)
{
    /* AdaIN gains as Kokoro passes them: gamma and beta are views into one [2C] row */
    const int Cn = 1024, T = 400;
    pair x = mk((size_t)Cn * T, 91, 2.0f, 0.3f), h = mk(2 * Cn, 92, 0.4f, 1.0f), y = zeros((size_t)Cn * T);
    pn_vbuf bc = { h.c.ptr + Cn, Cn }, bg = { h.g.ptr + Cn, Cn };
    pn_voc_norm p = { 1, Cn, T, 1e-5f };
    BOTH(C->instance_norm(&p, &x.c, &h.c, &bc, &y.c), G->instance_norm(&p, &x.g, &h.g, &bg, &y.g));
    CK(y, y.n, 1e-5, "instance_norm");
    pn_voc_norm q = { 1, 512, 300, 1e-5f };
    pair lx = mk(512 * 300, 93, 2.0f, 0.1f), lg = mk(512, 94, 0.3f, 1.0f), lb = mk(512, 95, 0.3f, 0.0f);
    BOTH(C->layer_norm_cf(&q, &lx.c, &lg.c, &lb.c, &lx.c), G->layer_norm_cf(&q, &lx.g, &lg.g, &lb.g, &lx.g));
    CK(lx, lx.n, 1e-5, "layer_norm_cf");
    pn_voc_norm r = { 1, 768, 510, 1e-12f };
    pair cx = mk(768 * 510, 96, 2.0f, 0.1f), cg = mk(768, 97, 0.3f, 1.0f), cb = mk(768, 98, 0.3f, 0.0f);
    BOTH(C->layer_norm_cl(&r, &cx.c, &cg.c, &cb.c, &cx.c), G->layer_norm_cl(&r, &cx.g, &cg.g, &cb.g, &cx.g));
    CK(cx, cx.n, 1e-5, "layer_norm_cl");
    drop(&x); drop(&h); drop(&y); drop(&lx); drop(&lg); drop(&lb); drop(&cx); drop(&cg); drop(&cb);
}

static void check_lstm_attn(void)
{
    const int H = 256, T = 120;
    pair gx = mk((size_t)4 * H * T, 101, 1.0f, 0.0f), whh = mk((size_t)4 * H * H, 102, 0.06f, 0.0f);
    pair y = zeros((size_t)2 * H * T);
    for (int rev = 0; rev <= 1; rev++)
        BOTH(C->lstm_seq(T, H, rev, &gx.c, &whh.c, &y.c, rev ? H : 0),
             G->lstm_seq(T, H, rev, &gx.g, &whh.g, &y.g, rev ? H : 0));
    CK(y, y.n, 1e-5, "lstm_seq (forward rows, reverse rows)");
    pn_voc_attn ap = { 12, 100, 100, 64, 0.125f };
    pair q = mk(100 * 768, 103, 1.0f, 0.0f), k = mk(100 * 768, 104, 1.0f, 0.0f);
    pair v = mk(100 * 768, 105, 1.0f, 0.0f), o = zeros(100 * 768);
    BOTH(C->attn(&ap, &q.c, &k.c, &v.c, NULL, &o.c), G->attn(&ap, &q.g, &k.g, &v.g, NULL, &o.g));
    CK(o, o.n, 1e-5, "attn 12 x 64");
    drop(&gx); drop(&whh); drop(&y); drop(&q); drop(&k); drop(&v); drop(&o);
}

static void check_layout(void)
{
    pair x = mk(510 * 768, 111, 1.0f, 0.0f), y = zeros(510 * 768);
    BOTH(C->transpose(1, 510, 768, &x.c, &y.c), G->transpose(1, 510, 768, &x.g, &y.g));
    CK(y, y.n, 0.0, "transpose");
    pair u = zeros(510 * 768 * 2);
    BOTH(C->upsample_nearest(510, 768, 2, &x.c, &u.c), G->upsample_nearest(510, 768, 2, &x.g, &u.g));
    CK(u, u.n, 0.0, "upsample_nearest");
    pair pr = zeros(510 * 771);
    BOTH(C->pad_reflect(510, 768, 1, 2, &x.c, &pr.c), G->pad_reflect(510, 768, 1, 2, &x.g, &pr.g));
    CK(pr, pr.n, 0.0, "pad_reflect");
    pair x2 = mk(300 * 768, 112, 1.0f, 0.0f), cat = zeros(810 * 768);
    BOTH(C->concat_rows(1, 510, 300, 768, &x.c, &x2.c, &cat.c), G->concat_rows(1, 510, 300, 768, &x.g, &x2.g, &cat.g));
    CK(cat, cat.n, 0.0, "concat_rows");
    drop(&x); drop(&y); drop(&u); drop(&pr); drop(&x2); drop(&cat);
}

static void check_dsp(void)
{
    const int frames = 160, up = 300, harm = 9;
    size_t samples = (size_t)frames * up;
    pair f0 = mk(frames, 121, 80.0f, 160.0f), noise = mk((size_t)harm * samples, 122, 1.0f, 0.0f);
    pair mw = mk(harm, 123, 0.3f, 0.0f), src = zeros(samples);
    float *fz = malloc(sizeof(float) * frames);   /* a few unvoiced frames */
    C->download(fz, &f0.c, frames);
    for (int i = 0; i < 10; i++)
        fz[i] = 0.0f;
    C->upload(&f0.c, fz, frames);
    G->upload(&f0.g, fz, frames);
    free(fz);
    pn_voc_sinegen sp = { PN_VOC_SINEGEN_KOKORO, frames, up, harm, 24000.0f, 0.1f, 0.003f, 10.0f };
    BOTH(C->sinegen(&sp, &f0.c, NULL, &noise.c, &mw.c, 0.05f, &src.c, NULL),
         G->sinegen(&sp, &f0.g, NULL, &noise.g, &mw.g, 0.05f, &src.g, NULL));
    CK(src, src.n, 1e-4, "sinegen (Kokoro)");
    size_t F = samples / 5 + 1;
    pair mag = zeros(11 * F), ph = zeros(11 * F);
    BOTH(C->stft_mag_phase(1, 20, 5, (int)samples, &src.c, &mag.c, &ph.c),
         G->stft_mag_phase(1, 20, 5, (int)samples, &src.g, &mag.g, &ph.g));
    CK(mag, mag.n, 1e-5, "stft magnitude");
    /* phase near +-pi can wrap on tiny bins: compare the magnitudes only, phases where mag > 1e-3 */
    {
        float *pc = malloc(sizeof(float) * ph.n), *pg = malloc(sizeof(float) * ph.n);
        float *mc = malloc(sizeof(float) * ph.n);
        C->download(pc, &ph.c, ph.n);
        G->download(pg, &ph.g, ph.n);
        C->download(mc, &mag.c, mag.n);
        double worst = 0.0;
        for (size_t i = 0; i < ph.n; i++)
            if (mc[i] > 1e-3f) {
                double d = fabs((double)pc[i] - pg[i]);
                if (d > VC_PI)
                    d = 2 * VC_PI - d;
                if (d > worst)
                    worst = d;
            }
        no_error("stft phase");
        CHECK(worst < 1e-3, "stft phase worst %.3g rad", worst);
        free(pc); free(pg); free(mc);
    }
    pn_voc_istft ip = { 1, 20, 5, 1000, 0.0f, 0.0f };
    pair spec = mk(22 * 1000, 124, 1.0f, -1.0f), wav = zeros(5 * 999);
    BOTH(C->istft_head(&ip, &spec.c, &wav.c), G->istft_head(&ip, &spec.g, &wav.g));
    CK(wav, wav.n, 1e-5, "istft_head");
    drop(&f0); drop(&noise); drop(&mw); drop(&src); drop(&mag); drop(&ph); drop(&spec); drop(&wav);
}


/* The Qwen3-TTS codec transformer and speaker encoder's ops at their shapes (325-frame chunk, 16 x 64 heads,
 * causal window 72; RVQ sum of 16 codebooks [2048][512]; ECAPA's channel affine). */
static void check_codec(void)
{
    const int T = 325, H = 16, D = 64, W = 72;
    pair x = mk((size_t)T * 512, 131, 2.0f, 0.1f), w = mk(512, 132, 0.3f, 1.0f), y = zeros((size_t)T * 512);
    BOTH(C->rms_norm(T, 512, 1e-5f, &x.c, &w.c, &y.c), G->rms_norm(T, 512, 1e-5f, &x.g, &w.g, &y.g));
    CK(y, y.n, 1e-5, "rms_norm 325 x 512");
    pair r = mk((size_t)T * H * D, 133, 1.0f, 0.0f);
    BOTH(C->rope_neox(T, H, D, 0, 10000.0f, &r.c), G->rope_neox(T, H, D, 0, 10000.0f, &r.g));
    CK(r, r.n, 1e-5, "rope_neox 325 x 16 x 64");
    BOTH(C->rope_neox(T, H, D, 25, 10000.0f, &r.c), G->rope_neox(T, H, D, 25, 10000.0f, &r.g));
    CK(r, r.n, 1e-5, "rope_neox from position 25");
    pair q = mk((size_t)T * H * D, 134, 1.0f, 0.0f), k = mk((size_t)T * H * D, 135, 1.0f, 0.0f);
    pair v = mk((size_t)T * H * D, 136, 1.0f, 0.0f), o = zeros((size_t)T * H * D);
    size_t nm = (size_t)H * T * T;
    float *mh = malloc(sizeof(float) * nm);
    for (int h = 0; h < H; h++)
        for (int i = 0; i < T; i++)
            for (int j = 0; j < T; j++)
                mh[((size_t)h * T + i) * T + j] = j <= i && j > i - W ? 0.0f : -1e30f;
    pair m = zeros(nm);
    C->upload(&m.c, mh, nm);
    G->upload(&m.g, mh, nm);
    pn_voc_attn ap = { H, T, T, D, 0.125f };
    BOTH(C->attn(&ap, &q.c, &k.c, &v.c, &m.c, &o.c), G->attn(&ap, &q.g, &k.g, &v.g, &m.g, &o.g));
    CK(o, o.n, 1e-5, "attn causal window 72");
    pn_voc_attn cross = { H, 40, T, D, 0.125f };
    BOTH(C->attn(&cross, &q.c, &k.c, &v.c, NULL, &o.c), G->attn(&cross, &q.g, &k.g, &v.g, NULL, &o.g));
    CK(o, (size_t)40 * H * D, 1e-5, "attn 40 queries over 325 keys");
    const int V = 2048, R = 300;
    pair tab = mk((size_t)16 * V * 512, 137, 1.0f, 0.0f), g = zeros((size_t)R * 512);
    int *ids = malloc(sizeof(int) * R);
    uint64_t s = 138;
    for (int cb = 0; cb < 16; cb++) {
        for (int i = 0; i < R; i++)
            ids[i] = (int)(check_rand_f(&s) * 0.5f * V + 0.5f * V) % V;
        pn_vbuf tc = { tab.c.ptr + (size_t)cb * V * 512, (size_t)V * 512 };
        pn_vbuf tg = { tab.g.ptr + (size_t)cb * V * 512, (size_t)V * 512 };
        BOTH(C->gather_rows(R, 512, &tc, ids, cb > 0, &g.c), G->gather_rows(R, 512, &tg, ids, cb > 0, &g.g));
    }
    CK(g, g.n, 2e-6, "gather_rows: 16 codebooks summed");
    pair ax = mk((size_t)512 * 1000, 139, 3.0f, 0.0f), sc = mk(512, 140, 0.5f, 1.0f), sh = mk(512, 141, 1.0f, 0.0f);
    BOTH(C->channel_affine(1, 512, 1000, &ax.c, &sc.c, &sh.c, &ax.c), G->channel_affine(1, 512, 1000, &ax.g, &sc.g, &sh.g, &ax.g));
    CK(ax, ax.n, 2e-6, "channel_affine 512 x 1000");
    pn_voc_act acts[] = { PN_VOC_ACT_SILU, PN_VOC_ACT_CLAMP };
    for (int i = 0; i < 2; i++) {
        pair a = mk(100000, 142 + i, 6.0f, 0.0f);
        BOTH(C->act(acts[i], 1.0f, a.n, &a.c, &a.c), G->act(acts[i], 1.0f, a.n, &a.g, &a.g));
        CK(a, a.n, 2e-6, i ? "act clamp" : "act silu");
        drop(&a);
    }
    free(mh);
    free(ids);
    drop(&x); drop(&w); drop(&y); drop(&r); drop(&q); drop(&k); drop(&v); drop(&o); drop(&m);
    drop(&tab); drop(&g); drop(&ax); drop(&sc); drop(&sh);
}
static void check_missing(void)
{
    pair x = zeros(64), y = zeros(64);
    G->interp_linear(1, 32, 64, &x.g, &y.g);
    char err[256];
    CHECK(pn_voc_cuda_take_error(err, sizeof(err)) == 1 && strstr(err, "interp_linear"),
          "an op the die lacks sets the error");
    CHECK(G->conv2d && G->group_norm, "the table has no NULL op");
    pn_voc_norm gn = { 1, 8, 8, 1e-5f };
    G->group_norm(&gn, 2, &x.g, NULL, NULL, &y.g);
    CHECK(pn_voc_cuda_take_error(err, sizeof(err)) == 1 && strstr(err, "group_norm"), "group_norm sets the error");
    drop(&x); drop(&y);
}

int main(void)
{
    char err[256];
#ifndef USE_CUDA
    printf("test_vocoder_ops_cuda: skip: no CUDA (built without USE_CUDA)\n");
    return 0;
#endif
    C = pn_voc_ops_cpu();
    G = pn_voc_ops_cuda(0, err, sizeof(err));
    if (!G) {
        fprintf(stderr, "test_vocoder_ops_cuda: %s -- FAIL\n", err);
        return 1;
    }
    check_memory();
    check_conv();
    check_linear_act();
    check_norms();
    check_lstm_attn();
    check_layout();
    check_dsp();
    check_codec();
    check_missing();
    size_t peak;
    pn_voc_cuda_bytes(&peak);
    printf("test_vocoder_ops_cuda: %llu launches, device peak %.1f MiB\n", pn_voc_cuda_launches(),
           (double)peak / 1048576.0);
    if (g_failed) {
        fprintf(stderr, "test_vocoder_ops_cuda: %d failed\n", g_failed);
        return 1;
    }
    printf("test_vocoder_ops_cuda: all ops within bounds\n");
    return 0;
}
