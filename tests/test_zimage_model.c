/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_zimage_model.c
 * @brief  Z-Image on a tiny synthetic GGUF: the DiT forward and the VAE decode against naive
 *         references written here from the model's definition; the text encoder's in-memory view
 *         against the same weights as a plain Qwen3 file; the template's token ids; sampling
 *         determinism and cancel; refusal of a file missing a tensor; the engine's arch hook.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "lib/test.h"

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/models/zimage.h"
#include "../src/formats/gguf_encode.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/image/png.h"
#include "../src/image/rgb.h"
#include "ingot/container/ingot_writer.h"
#include "zimage_tiny.h"

#define DIR "build/test_zimage_model"
#define ZPATH DIR "/tiny_zimage.gguf"

static tz_model TZ;
static int R_SDCPP;   /* r_dit rounds as zim_dit_set_sdcpp_compat: the patches and silu(adaln) to bf16 */

static float r_bf16(float v) {
    const uint32_t u = (uint32_t)pn_float_to_bf16(v) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return R_SDCPP ? f : v;
}

/* ---- naive references ---- */

static void r_lin(const float *x, int rows, const float *w, const float *b, int out, int in, float *y) {
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < out; o++) {
            double acc = b ? b[o] : 0.0;
            for (int i = 0; i < in; i++)
                acc += (double)x[(size_t)r * in + i] * w[(size_t)o * in + i];
            y[(size_t)r * out + o] = (float)acc;
        }
}

static void r_rms(float *y, const float *x, const float *g, int rows, int d, float eps) {
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int i = 0; i < d; i++)
            ss += (double)x[(size_t)r * d + i] * x[(size_t)r * d + i];
        const double inv = 1.0 / sqrt(ss / d + eps);
        for (int i = 0; i < d; i++)
            y[(size_t)r * d + i] = (float)(x[(size_t)r * d + i] * inv * (g ? g[i] : 1.0f));
    }
}

static float r_silu(float x) { return x / (1.0f + expf(-x)); }

/* Interleaved pairs; pair p of a head: axis by the 4/6/6 split, angle = pos * 256^(-2j / d_axis). */
static void r_rope(float *x, int rows, int heads, const int *pos) {
    for (int r = 0; r < rows; r++)
        for (int h = 0; h < heads; h++)
            for (int p = 0; p < TZ_HD / 2; p++) {
                const int a = p < 4 ? 0 : p < 10 ? 1 : 2, j = p - (a == 0 ? 0 : a == 1 ? 4 : 10);
                const int da = TZ_AXES[a];
                const float ang = (float)((double)pos[r * 3 + a] * pow(256.0, -2.0 * j / da));
                float *v = x + ((size_t)r * heads + h) * TZ_HD + 2 * p;
                const float c = cosf(ang), s = sinf(ang), x0 = v[0], x1 = v[1];
                v[0] = x0 * c - x1 * s;
                v[1] = x0 * s + x1 * c;
            }
}

static void r_attn(const float *q, const float *k, const float *v, int rows, int heads, int hd, float *out) {
    double *sc = malloc((size_t)rows * sizeof(double));
    for (int h = 0; h < heads; h++)
        for (int i = 0; i < rows; i++) {
            double mx = -1e300, sum = 0;
            for (int j = 0; j < rows; j++) {
                double d = 0;
                for (int e = 0; e < hd; e++)
                    d += (double)q[((size_t)i * heads + h) * hd + e] * k[((size_t)j * heads + h) * hd + e];
                sc[j] = d / sqrt((double)hd);
                mx = sc[j] > mx ? sc[j] : mx;
            }
            for (int j = 0; j < rows; j++)
                sum += (sc[j] = exp(sc[j] - mx));
            for (int e = 0; e < hd; e++) {
                double acc = 0;
                for (int j = 0; j < rows; j++)
                    acc += sc[j] / sum * v[((size_t)j * heads + h) * hd + e];
                out[((size_t)i * heads + h) * hd + e] = (float)acc;
            }
        }
    free(sc);
}

#define G(s) tz_get(&TZ, s)

/* One block (diffusers' ZImageTransformerBlock), x[rows][dim] in place. adaln NULL: unmodulated. */
static void r_block(const char *pre, float *x, int rows, const int *pos, const float *adaln) {
    char n[128];
#define W(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), G(n))
    const int d = TZ_DIM, nd = rows * d;
    float mod[4 * TZ_DIM];
    float *h = malloc(nd * 4), *q = malloc(nd * 4), *k = malloc(nd * 4), *v = malloc(nd * 4), *a = malloc(nd * 4);
    float *f1 = malloc((size_t)rows * TZ_FFN * 4), *f3 = malloc((size_t)rows * TZ_FFN * 4);
    if (adaln)
        r_lin(adaln, 1, W("adaLN_modulation.0.weight"), W("adaLN_modulation.0.bias"), 4 * d, 256, mod);
    r_rms(h, x, W("attention_norm1.weight"), rows, d, 1e-5f);
    for (int i = 0; adaln && i < nd; i++)
        h[i] *= 1.0f + mod[i % d];
    r_lin(h, rows, W("attention.to_q.weight"), NULL, d, d, q);
    r_lin(h, rows, W("attention.to_k.weight"), NULL, d, d, k);
    r_lin(h, rows, W("attention.to_v.weight"), NULL, d, d, v);
    r_rms(q, q, W("attention.norm_q.weight"), rows * TZ_HEADS, TZ_HD, 1e-5f);
    r_rms(k, k, W("attention.norm_k.weight"), rows * TZ_HEADS, TZ_HD, 1e-5f);
    r_rope(q, rows, TZ_HEADS, pos), r_rope(k, rows, TZ_HEADS, pos);
    r_attn(q, k, v, rows, TZ_HEADS, TZ_HD, a);
    r_lin(a, rows, W("attention.to_out.0.weight"), NULL, d, d, h);
    r_rms(h, h, W("attention_norm2.weight"), rows, d, 1e-5f);
    for (int i = 0; i < nd; i++)
        x[i] += adaln ? tanhf(mod[d + i % d]) * h[i] : h[i];
    r_rms(h, x, W("ffn_norm1.weight"), rows, d, 1e-5f);
    for (int i = 0; adaln && i < nd; i++)
        h[i] *= 1.0f + mod[2 * d + i % d];
    r_lin(h, rows, W("feed_forward.w1.weight"), NULL, TZ_FFN, d, f1);
    r_lin(h, rows, W("feed_forward.w3.weight"), NULL, TZ_FFN, d, f3);
    for (int i = 0; i < rows * TZ_FFN; i++)
        f1[i] = r_silu(f1[i]) * f3[i];
    r_lin(f1, rows, W("feed_forward.w2.weight"), NULL, d, TZ_FFN, h);
    r_rms(h, h, W("ffn_norm2.weight"), rows, d, 1e-5f);
    for (int i = 0; i < nd; i++)
        x[i] += adaln ? tanhf(mod[3 * d + i % d]) * h[i] : h[i];
#undef W
    free(h), free(q), free(k), free(v), free(a), free(f1), free(f3);
}

/* The DiT (diffusers ZImageTransformer2DModel at batch 1), raw output. */
static void r_dit(const float *x, int lh, int lw, float sigma, const float *cap, int n_cap, float *out) {
    const int d = TZ_DIM, tw = lw / 2, n_img = (lh / 2) * tw, pin = 4 * TZ_IN;
    const int capP = (n_cap + 31) / 32 * 32, imgP = (n_img + 31) / 32 * 32, rows = capP + imgP;
    float emb[256], hid[128], adaln[256], sa[256], fscale[TZ_DIM];
    const float t = (1.0f - sigma) * 1000.0f;
    for (int k = 0; k < 128; k++) {
        const float f = expf(-logf(10000.0f) * (float)k / 128.0f);
        emb[k] = cosf(t * f), emb[128 + k] = sinf(t * f);
    }
    r_lin(emb, 1, G("dit.t_embedder.mlp.0.weight"), G("dit.t_embedder.mlp.0.bias"), 128, 256, hid);
    for (int i = 0; i < 128; i++)
        hid[i] = r_silu(hid[i]);
    r_lin(hid, 1, G("dit.t_embedder.mlp.2.weight"), G("dit.t_embedder.mlp.2.bias"), 256, 128, adaln);
    for (int i = 0; i < 256; i++)
        sa[i] = r_bf16(r_silu(adaln[i]));
    r_lin(sa, 1, G("dit.final_layer.adaLN_modulation.1.weight"), G("dit.final_layer.adaLN_modulation.1.bias"), d, 256,
          fscale);
    float *seq = calloc((size_t)rows * d, 4), *patch = malloc((size_t)n_img * pin * 4), *cn = malloc((size_t)n_cap * TZ_CAP * 4);
    int *pos = calloc((size_t)rows * 3, sizeof(int));
    r_rms(cn, cap, G("dit.cap_embedder.0.weight"), n_cap, TZ_CAP, 1e-5f);
    r_lin(cn, n_cap, G("dit.cap_embedder.1.weight"), G("dit.cap_embedder.1.bias"), d, TZ_CAP, seq);
    for (int r = n_cap; r < capP; r++)
        memcpy(seq + (size_t)r * d, G("dit.cap_pad_token"), (size_t)d * 4);
    for (int i = 0; i < n_img; i++)
        for (int py = 0; py < 2; py++)
            for (int px = 0; px < 2; px++)
                for (int c = 0; c < TZ_IN; c++)
                    patch[(size_t)i * pin + (py * 2 + px) * TZ_IN + c] =
                        r_bf16(x[((size_t)c * lh + (i / tw) * 2 + py) * lw + (i % tw) * 2 + px]);
    float *img = seq + (size_t)capP * d;
    r_lin(patch, n_img, G("dit.x_embedder.weight"), G("dit.x_embedder.bias"), d, pin, img);
    for (int r = n_img; r < imgP; r++)
        memcpy(img + (size_t)r * d, G("dit.x_pad_token"), (size_t)d * 4);
    for (int i = 0; i < capP; i++)
        pos[i * 3] = i + 1;
    for (int i = 0; i < n_img; i++)
        pos[(capP + i) * 3] = capP + 1, pos[(capP + i) * 3 + 1] = i / tw, pos[(capP + i) * 3 + 2] = i % tw;
    char n[64];
    for (int i = 0; i < TZ_REF; i++)
        snprintf(n, sizeof(n), "dit.context_refiner.%d", i), r_block(n, seq, capP, pos, NULL);
    for (int i = 0; i < TZ_REF; i++)
        snprintf(n, sizeof(n), "dit.noise_refiner.%d", i), r_block(n, img, imgP, pos + capP * 3, adaln);
    for (int i = 0; i < TZ_LAYERS; i++)
        snprintf(n, sizeof(n), "dit.layers.%d", i), r_block(n, seq, rows, pos, adaln);
    float *o = malloc((size_t)n_img * pin * 4);
    for (int r = 0; r < n_img; r++) {
        float *v = img + (size_t)r * d;
        double mu = 0, var = 0;
        for (int i = 0; i < d; i++)
            mu += v[i];
        mu /= d;
        for (int i = 0; i < d; i++)
            var += (v[i] - mu) * (v[i] - mu);
        for (int i = 0; i < d; i++)
            v[i] = (float)((v[i] - mu) / sqrt(var / d + 1e-6)) * (1.0f + fscale[i]);
    }
    r_lin(img, n_img, G("dit.final_layer.linear.weight"), G("dit.final_layer.linear.bias"), pin, d, o);
    for (int i = 0; i < n_img; i++)
        for (int py = 0; py < 2; py++)
            for (int px = 0; px < 2; px++)
                for (int c = 0; c < TZ_IN; c++)
                    out[((size_t)c * lh + (i / tw) * 2 + py) * lw + (i % tw) * 2 + px] =
                        o[(size_t)i * pin + (py * 2 + px) * TZ_IN + c];
    free(seq), free(patch), free(cn), free(pos), free(o);
}

static float rel_err(const float *a, const float *b, size_t n) {
    double mx = 0, ref = 0;
    for (size_t i = 0; i < n; i++) {
        mx = fabs((double)a[i] - b[i]) > mx ? fabs((double)a[i] - b[i]) : mx;
        ref = fabs(b[i]) > ref ? fabs(b[i]) : ref;
    }
    return (float)(mx / (ref > 0 ? ref : 1));
}

static void fill(float *x, size_t n, unsigned s) {
    for (size_t i = 0; i < n; i++)
        x[i] = (float)((int)(tz_rng(&s) & 0xffff) - 32768) / 32768.0f;
}

/* ---- tests ---- */

static void test_dit_matches_reference(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    enum { LH = 8, LW = 12, NC = 7 };
    float x[TZ_IN * LH * LW], cap[NC * TZ_CAP], ours[TZ_IN * LH * LW], ref[TZ_IN * LH * LW];
    fill(x, sizeof(x) / 4, 11), fill(cap, sizeof(cap) / 4, 12);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, ours));
    r_dit(x, LH, LW, 0.75f, cap, NC, ref);
    const float e = rel_err(ours, ref, sizeof(ours) / 4);
    printf("    DiT rel err %.3g\n", (double)e);
    ASSERT_TRUE(e < 2e-5f);
    /* a different sigma changes the output (the timestep path is live) */
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.3f, cap, NC, ref));
    ASSERT_TRUE(rel_err(ours, ref, sizeof(ours) / 4) > 1e-3f);
    zim_close(m);
}

/* sdcpp compat: the forward matches the reference rounded the same way; off again, the exact forward */
static void test_dit_sdcpp_compat(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    enum { LH = 8, LW = 12, NC = 7 };
    float x[TZ_IN * LH * LW], cap[NC * TZ_CAP], plain[TZ_IN * LH * LW], ours[TZ_IN * LH * LW], ref[TZ_IN * LH * LW];
    fill(x, sizeof(x) / 4, 11), fill(cap, sizeof(cap) / 4, 12);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, plain));
    zim_dit_set_sdcpp_compat(m, 1);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, ours));
    R_SDCPP = 1, r_dit(x, LH, LW, 0.75f, cap, NC, ref), R_SDCPP = 0;
    const float e = rel_err(ours, ref, sizeof(ours) / 4), moved = rel_err(ours, plain, sizeof(ours) / 4);
    printf("    compat rel err %.3g, vs exact %.3g\n", (double)e, (double)moved);
    ASSERT_TRUE(e < 2e-5f && moved > 1e-4f);
    zim_dit_set_sdcpp_compat(m, 0);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, ours));
    ASSERT_TRUE(memcmp(plain, ours, sizeof(plain)) == 0);
    zim_close(m);
}

/* VAE decoder reference: direct convolutions, GroupNorm in double. */
static void r_conv(const float *x, int c, int h, int w, const char *base, int out, int k, float *y) {
    char n[128];
    snprintf(n, sizeof(n), "%s.weight", base);
    const float *wt = G(n);
    snprintf(n, sizeof(n), "%s.bias", base);
    const float *b = G(n);
    const int pad = k / 2;
    for (int o = 0; o < out; o++)
        for (int oy = 0; oy < h; oy++)
            for (int ox = 0; ox < w; ox++) {
                double acc = b[o];
                for (int ci = 0; ci < c; ci++)
                    for (int ky = 0; ky < k; ky++)
                        for (int kx = 0; kx < k; kx++) {
                            const int iy = oy + ky - pad, ix = ox + kx - pad;
                            if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                                acc += (double)wt[((size_t)(o * c + ci) * k + ky) * k + kx] * x[((size_t)ci * h + iy) * w + ix];
                        }
                y[((size_t)o * h + oy) * w + ox] = (float)acc;
            }
}

static void r_gn(float *y, const float *x, const char *base, int c, int hw, int silu) {
    char n[128];
    snprintf(n, sizeof(n), "%s.weight", base);
    const float *g = G(n);
    snprintf(n, sizeof(n), "%s.bias", base);
    const float *b = G(n);
    const int cg = c / TZ_GROUPS;
    for (int gi = 0; gi < TZ_GROUPS; gi++) {
        const float *xs = x + (size_t)gi * cg * hw;
        double mu = 0, var = 0;
        for (int i = 0; i < cg * hw; i++)
            mu += xs[i];
        mu /= cg * hw;
        for (int i = 0; i < cg * hw; i++)
            var += (xs[i] - mu) * (xs[i] - mu);
        const double inv = 1.0 / sqrt(var / (cg * hw) + 1e-6);
        for (int i = 0; i < cg * hw; i++) {
            const int ch = gi * cg + i / hw;
            const float t = (float)((xs[i] - mu) * inv) * g[ch] + b[ch];
            y[(size_t)gi * cg * hw + i] = silu ? r_silu(t) : t;
        }
    }
}

static float *r_resnet(const char *pre, const float *x, int cin, int cout, int h, int w) {
    char n[128];
    const int hw = h * w;
    float *t = malloc((size_t)cin * hw * 4), *y = malloc((size_t)cout * hw * 4), *t2 = malloc((size_t)cout * hw * 4);
    snprintf(n, sizeof(n), "%s.norm1", pre), r_gn(t, x, n, cin, hw, 1);
    snprintf(n, sizeof(n), "%s.conv1", pre), r_conv(t, cin, h, w, n, cout, 3, y);
    snprintf(n, sizeof(n), "%s.norm2", pre), r_gn(t2, y, n, cout, hw, 1);
    snprintf(n, sizeof(n), "%s.conv2", pre), r_conv(t2, cout, h, w, n, cout, 3, y);
    if (cin != cout) {
        snprintf(n, sizeof(n), "%s.conv_shortcut", pre), r_conv(x, cin, h, w, n, cout, 1, t2);
        for (int i = 0; i < cout * hw; i++)
            y[i] += t2[i];
    } else {
        for (int i = 0; i < cout * hw; i++)
            y[i] += x[i];
    }
    free(t), free(t2);
    return y;
}

static void r_mid_attn(const char *A, float *x, int c, int hw);

static void r_vae(const float *lat, int lh, int lw, float *rgb) {
    const int top = TZ_VAE_CH[3];
    int h = lh, w = lw, c = top;
    float *z = malloc((size_t)TZ_IN * h * w * 4), *x = malloc((size_t)top * h * w * 4), *y;
    for (int i = 0; i < TZ_IN * h * w; i++)
        z[i] = lat[i] / 0.3611f + 0.1159f;
    r_conv(z, TZ_IN, h, w, "vae.decoder.conv_in", top, 3, x);
    y = r_resnet("vae.decoder.mid_block.resnets.0", x, c, c, h, w), free(x), x = y;
    r_mid_attn("vae.decoder.mid_block.attentions.0", x, c, h * w);
    y = r_resnet("vae.decoder.mid_block.resnets.1", x, c, c, h, w), free(x), x = y;
    char n[128];
    for (int lvl = 0; lvl < 4; lvl++) {
        const int cout = TZ_VAE_CH[3 - lvl];
        for (int r = 0; r < 2; r++) {
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.resnets.%d", lvl, r);
            y = r_resnet(n, x, r ? cout : c, cout, h, w), free(x), x = y;
        }
        c = cout;
        if (lvl < 3) {
            float *u = malloc((size_t)c * 4 * h * w * 4);
            for (int ch = 0; ch < c; ch++)
                for (int iy = 0; iy < 2 * h; iy++)
                    for (int ix = 0; ix < 2 * w; ix++)
                        u[((size_t)ch * 2 * h + iy) * 2 * w + ix] = x[((size_t)ch * h + iy / 2) * w + ix / 2];
            h *= 2, w *= 2;
            y = malloc((size_t)c * h * w * 4);
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.upsamplers.0.conv", lvl), r_conv(u, c, h, w, n, c, 3, y);
            free(u), free(x), x = y;
        }
    }
    float *t = malloc((size_t)c * h * w * 4);
    r_gn(t, x, "vae.decoder.conv_norm_out", c, h * w, 1);
    r_conv(t, c, h, w, "vae.decoder.conv_out", 3, 3, rgb);
    free(t), free(x), free(z);
}

/* Single-head attention over the hw pixels of x[c][hw], residual. */
static void r_mid_attn(const char *A, float *x, int c, int hw) {
    char n[128];
    float *t = malloc((size_t)c * hw * 4), *tt = malloc((size_t)c * hw * 4), *q = malloc((size_t)c * hw * 4),
          *k = malloc((size_t)c * hw * 4), *v = malloc((size_t)c * hw * 4), *a = malloc((size_t)c * hw * 4);
    snprintf(n, sizeof(n), "%s.group_norm", A), r_gn(t, x, n, c, hw, 0);
    for (int ch = 0; ch < c; ch++)
        for (int p = 0; p < hw; p++)
            tt[(size_t)p * c + ch] = t[(size_t)ch * hw + p];
#define AW(s) (snprintf(n, sizeof(n), "%s.%s", A, s), G(n))
    r_lin(tt, hw, AW("to_q.weight"), AW("to_q.bias"), c, c, q);
    r_lin(tt, hw, AW("to_k.weight"), AW("to_k.bias"), c, c, k);
    r_lin(tt, hw, AW("to_v.weight"), AW("to_v.bias"), c, c, v);
    r_attn(q, k, v, hw, 1, c, a);
    r_lin(a, hw, AW("to_out.0.weight"), AW("to_out.0.bias"), c, c, tt);
#undef AW
    for (int ch = 0; ch < c; ch++)
        for (int p = 0; p < hw; p++)
            x[(size_t)ch * hw + p] += tt[(size_t)p * c + ch];
    free(t), free(tt), free(q), free(k), free(v), free(a);
}

/* The encoder's downsample: 3x3, stride 2, zero pad right / bottom by 1 (none left / top). */
static void r_down(const float *x, int c, int h, int w, const char *base, float *y) {
    char n[128];
    snprintf(n, sizeof(n), "%s.weight", base);
    const float *wt = G(n);
    snprintf(n, sizeof(n), "%s.bias", base);
    const float *b = G(n);
    for (int o = 0; o < c; o++)
        for (int oy = 0; oy < h / 2; oy++)
            for (int ox = 0; ox < w / 2; ox++) {
                double acc = b[o];
                for (int ci = 0; ci < c; ci++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            const int iy = 2 * oy + ky, ix = 2 * ox + kx;
                            if (iy < h && ix < w)
                                acc += (double)wt[((size_t)(o * c + ci) * 3 + ky) * 3 + kx] * x[((size_t)ci * h + iy) * w + ix];
                        }
                y[((size_t)o * (h / 2) + oy) * (w / 2) + ox] = (float)acc;
            }
}

static void r_vae_enc(const float *rgb, int h, int w, float *lat) {
    const int top = TZ_VAE_CH[3];
    float *x = malloc((size_t)TZ_VAE_CH[0] * h * w * 4), *y;
    r_conv(rgb, 3, h, w, "vae.encoder.conv_in", TZ_VAE_CH[0], 3, x);
    char n[128];
    for (int lvl = 0; lvl < 4; lvl++) {
        const int ci = TZ_VAE_CH[lvl > 0 ? lvl - 1 : 0], co = TZ_VAE_CH[lvl];
        snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.resnets.0", lvl);
        y = r_resnet(n, x, ci, co, h, w), free(x), x = y;
        if (lvl < 3) {
            y = malloc((size_t)co * (h / 2) * (w / 2) * 4);
            snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.downsamplers.0.conv", lvl), r_down(x, co, h, w, n, y);
            free(x), x = y, h /= 2, w /= 2;
        }
    }
    y = r_resnet("vae.encoder.mid_block.resnets.0", x, top, top, h, w), free(x), x = y;
    r_mid_attn("vae.encoder.mid_block.attentions.0", x, top, h * w);
    y = r_resnet("vae.encoder.mid_block.resnets.1", x, top, top, h, w), free(x), x = y;
    float *t = malloc((size_t)top * h * w * 4), *o = malloc((size_t)2 * TZ_IN * h * w * 4);
    r_gn(t, x, "vae.encoder.conv_norm_out", top, h * w, 1);
    r_conv(t, top, h, w, "vae.encoder.conv_out", 2 * TZ_IN, 3, o);
    for (int i = 0; i < TZ_IN * h * w; i++)
        lat[i] = (o[i] - 0.1159f) * 0.3611f;
    free(t), free(o), free(x);
}

static void test_encoder_matches_reference(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_TRUE(m && m->vae.has_encoder);
    enum { H = 32, W = 48 };
    float rgb[3 * H * W], ours[TZ_IN * (H / 8) * (W / 8)], ref[TZ_IN * (H / 8) * (W / 8)];
    fill(rgb, sizeof(rgb) / 4, 41);
    ASSERT_INT_EQ(0, zim_vae_encode(m, rgb, H, W, ours));
    r_vae_enc(rgb, H, W, ref);
    const float e = rel_err(ours, ref, sizeof(ours) / 4);
    printf("    VAE encoder rel err %.3g\n", (double)e);
    ASSERT_TRUE(e < 2e-5f);
    ASSERT_INT_EQ(-1, zim_vae_encode(m, rgb, 30, W, ours));   /* not a multiple of 8 */
    zim_close(m);
}

/* Image-to-image: the start table, strength 1 == text-to-image, and strength 0.6 == the loop by hand. */
static void test_img2img(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    ASSERT_INT_EQ(6, zim_img2img_start(m, 0.3f));
    ASSERT_INT_EQ(3, zim_img2img_start(m, 0.6f));
    ASSERT_INT_EQ(0, zim_img2img_start(m, 1.0f));
    ASSERT_INT_EQ(-1, zim_img2img_start(m, 0.0f));
    /* diffusers parses strength as a double: 1/3 gives 6; a float 1/3 (0.33333334) would give 5 */
    ASSERT_INT_EQ(6, zim_img2img_start(m, 0.3333333333));
    ASSERT_INT_EQ(6, zim_img2img_start(m, 1.0 / 3.0));
    enum { W = 32, H = 32, N = TZ_IN * (H / 8) * (W / 8), NC = 5 };
    float cap[NC * TZ_CAP], noise[N], init[N], t2i[N], got[N], x[N], v[N];
    fill(cap, sizeof(cap) / 4, 51), fill(noise, N, 52), fill(init, N, 53);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .noise = noise };
    ASSERT_INT_EQ(0, zim_sample(m, &req, t2i, NULL));
    req.init = init, req.strength = 1.0f;
    ASSERT_INT_EQ(0, zim_sample(m, &req, got, NULL));
    ASSERT_TRUE(memcmp(t2i, got, sizeof(got)) == 0);
    req.strength = 0.6f;
    ASSERT_INT_EQ(0, zim_sample(m, &req, got, NULL));
    pn_diff_sigmas sg;
    zim_sigmas(m, &sg);
    for (int i = 0; i < N; i++)
        x[i] = sg.sigma[3] * noise[i] + (1.0f - sg.sigma[3]) * init[i];
    for (int s = 3; s < 8; s++) {
        ASSERT_INT_EQ(0, zim_dit_forward(m, x, H / 8, W / 8, sg.sigma[s], cap, NC, v));
        for (int i = 0; i < N; i++)
            x[i] = x[i] + (sg.sigma[s + 1] - sg.sigma[s]) * -v[i];
    }
    ASSERT_TRUE(memcmp(x, got, sizeof(x)) == 0);
    zim_close(m);
}

/* Inpaint: kept latents end as the init exactly; paste-back keeps unmasked pixels byte for byte. */
static void test_inpaint(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    enum { W = 32, H = 32, LW = W / 8, LH = H / 8, N = TZ_IN * LH * LW, NC = 5 };
    float cap[NC * TZ_CAP], noise[N], init[N], got[N], mask[LH * LW];
    fill(cap, sizeof(cap) / 4, 61), fill(noise, N, 62), fill(init, N, 63);
    for (int i = 0; i < LH * LW; i++)
        mask[i] = (i % LW) >= LW / 2;   /* repaint the right half */
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .noise = noise, .init = init,
                           .strength = 1.0f, .mask = mask };
    ASSERT_INT_EQ(0, zim_sample(m, &req, got, NULL));
    int kept_equal = 1, repainted_differ = 0;
    for (int i = 0; i < N; i++) {
        if (mask[i % (LH * LW)] == 0.0f)
            kept_equal &= got[i] == init[i];
        else
            repainted_differ |= got[i] != init[i];
    }
    ASSERT_TRUE(kept_equal);
    ASSERT_TRUE(repainted_differ);
    /* pixels: a 20 x 12 image, the mask a 10 x 6 box */
    enum { PW = 20, PH = 12 };
    uint8_t out[PW * PH * 3], in[PW * PH * 3], mk[PW * PH];
    for (int i = 0; i < PW * PH; i++) {
        mk[i] = (i % PW) >= 5 && (i % PW) < 15 && (i / PW) >= 3 && (i / PW) < 9;
        for (int c = 0; c < 3; c++)
            in[3 * i + c] = (uint8_t)(i * 7 + c), out[3 * i + c] = 200;
    }
    zim_inpaint_paste(out, in, mk, PW, PH, 2);
    for (int i = 0; i < PW * PH; i++) {
        const int x = i % PW, y = i / PW, inner = x >= 7 && x <= 12 && y >= 5 && y <= 6;
        if (!mk[i])
            ASSERT_TRUE(memcmp(out + 3 * i, in + 3 * i, 3) == 0);
        if (inner)
            ASSERT_INT_EQ(200, out[3 * i]);
    }
    ASSERT_INT_EQ(200, out[3 * (5 * PW + 10)]);    /* distance 3 from a kept pixel: generated */
    ASSERT_TRUE(out[3 * (3 * PW + 5)] != 200);     /* distance 1: blended */
    zim_close(m);
}

static void test_vae_matches_reference(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    enum { LH = 4, LW = 6 };
    float lat[TZ_IN * LH * LW], *ours = malloc(3 * 64 * LH * LW * 4), *ref = malloc(3 * 64 * LH * LW * 4);
    fill(lat, sizeof(lat) / 4, 21);
    ASSERT_INT_EQ(0, zim_vae_decode(m, lat, LH, LW, ours));
    r_vae(lat, LH, LW, ref);
    const float e = rel_err(ours, ref, (size_t)3 * 64 * LH * LW);
    printf("    VAE rel err %.3g\n", (double)e);
    ASSERT_TRUE(e < 2e-5f);
    /* conv row chunks of one output row: the same bytes with Accelerate (its sum order does not depend on the
     * GEMM's N); other BLAS (OpenBLAS) pick kernels by shape, so there the chunked decode meets the same bar */
    float *chunked = malloc(3 * 64 * LH * LW * 4);
    zim_vae_cpu_set_chunk_floats(1);
    ASSERT_INT_EQ(0, zim_vae_decode(m, lat, LH, LW, chunked));
    zim_vae_cpu_set_chunk_floats(0);
#ifdef __APPLE__
    ASSERT_TRUE(memcmp(ours, chunked, (size_t)3 * 64 * LH * LW * 4) == 0);
#else
    const float ec = rel_err(chunked, ref, (size_t)3 * 64 * LH * LW);
    printf("    chunked VAE rel err %.3g\n", (double)ec);
    ASSERT_TRUE(ec < 2e-5f);
#endif
    free(chunked);
    free(ours), free(ref);
    zim_close(m);
}

static void test_template_ids(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    uint32_t *ids = NULL;
    int n = 0;
    ASSERT_INT_EQ(0, zim_te_tokenize(m, "ab", &ids, &n));
    /* <|im_start|> u s e r \n a b <|im_end|> \n <|im_start|> a s s i s t a n t \n */
    ASSERT_INT_EQ(21, n);
    ASSERT_INT_EQ(28, (int)ids[0]);
    ASSERT_INT_EQ(20, (int)ids[1]);
    ASSERT_INT_EQ(26, (int)ids[5]);
    ASSERT_INT_EQ(0, (int)ids[6]);
    ASSERT_INT_EQ(29, (int)ids[8]);
    ASSERT_INT_EQ(28, (int)ids[10]);
    free(ids);
    zim_close(m);
}

static void test_te_view_equals_plain_qwen3(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    pn_model *plain = pn_load(DIR "/tiny_qwen3.gguf");
    ASSERT_TRUE(m && plain);
    uint32_t *ids = NULL;
    int n = 0, nf = 0;
    float *feats = NULL;
    ASSERT_INT_EQ(0, zim_te_tokenize(m, "abc", &ids, &n));
    ASSERT_INT_EQ(0, zim_te_encode(m, "abc", &feats, &nf));
    ASSERT_INT_EQ(n, nf);
    float *want = malloc((size_t)n * TZ_CAP * 4);
    pn_state *st = pn_state_new(plain);
    ASSERT_INT_EQ(0, pn_llama_hidden_rows(plain, ids, n, 0, st, want));
    ASSERT_TRUE(memcmp(feats, want, (size_t)n * TZ_CAP * 4) == 0);
    /* the view's KV holds the prompt cap, not the encoder's training context */
    ASSERT_INT_EQ(512 + 64, m->te->config.n_ctx);
    /* the Q8_0 view: close, not equal */
    zim_model *q = zim_open(ZPATH, ZIM_TE_Q8_0);
    float *fq = NULL;
    ASSERT_TRUE(q && zim_te_encode(q, "abc", &fq, &nf) == 0);
    const float e = rel_err(fq, want, (size_t)n * TZ_CAP);
    printf("    Q8_0 text encoder rel err %.3g\n", (double)e);
    ASSERT_TRUE(e > 0.0f && e < 0.05f);
    pn_state_free(st);
    pn_model_free(plain);
    free(ids), free(feats), free(want), free(fq);
    zim_close(m), zim_close(q);
}

static int cancel_at = 0, calls = 0;
static int on_step(int done, int total, const float *latent, size_t n, void *user) {
    (void)total, (void)latent, (void)n, (void)user;
    calls++;
    return cancel_at && done == cancel_at;
}

static void test_sample_deterministic_and_cancel(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    float *cap = NULL;
    int nc = 0;
    ASSERT_INT_EQ(0, zim_te_encode(m, "a red cube", &cap, &nc));
    enum { W = 48, H = 32 };
    uint8_t a[W * H * 3], b[W * H * 3], c[W * H * 3];
    zim_sample_req req = { .cap = cap, .n_cap = nc, .width = W, .height = H, .seed = 42, .on_step = on_step };
    calls = 0;
    ASSERT_INT_EQ(0, zim_sample(m, &req, NULL, a));
    ASSERT_INT_EQ(8, calls);
    ASSERT_INT_EQ(0, zim_sample(m, &req, NULL, b));
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    req.seed = 7;
    ASSERT_INT_EQ(0, zim_sample(m, &req, NULL, c));
    ASSERT_TRUE(memcmp(a, c, sizeof(a)) != 0);
    cancel_at = 3, calls = 0;
    ASSERT_INT_EQ(-2, zim_sample(m, &req, NULL, c));
    ASSERT_INT_EQ(3, calls);
    cancel_at = 0;
    req.width = 40;   /* not a multiple of 16 */
    ASSERT_INT_EQ(-1, zim_sample(m, &req, NULL, c));
    free(cap);
    zim_close(m);
}

/* The pinned Turbo table (shift 3, 8 steps; M0 dump) and the loop: the Euler steps over -DiT, by hand. */
static void test_sigmas_and_manual_euler(void) {
    static const float pinned[9] = { 1.0f, 0.954545f, 0.9f, 0.833333f, 0.75f, 0.642857f, 0.5f, 0.3f, 0.0f };
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    pn_diff_sigmas sg;
    ASSERT_INT_EQ(0, zim_sigmas(m, &sg));
    ASSERT_INT_EQ(8, sg.n);
    for (int i = 0; i <= 8; i++)
        ASSERT_FLT_NEAR(pinned[i], sg.sigma[i], 1e-6f);
    enum { W = 32, H = 32, N = TZ_IN * (H / 8) * (W / 8), NC = 5 };
    float cap[NC * TZ_CAP], noise[N], x[N], v[N], got[N];
    fill(cap, sizeof(cap) / 4, 31), fill(noise, N, 32);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .noise = noise };
    ASSERT_INT_EQ(0, zim_sample(m, &req, got, NULL));
    memcpy(x, noise, sizeof(x));
    for (int s = 0; s < 8; s++) {
        ASSERT_INT_EQ(0, zim_dit_forward(m, x, H / 8, W / 8, sg.sigma[s], cap, NC, v));
        const float dt = sg.sigma[s + 1] - sg.sigma[s];
        for (int i = 0; i < N; i++)
            x[i] = x[i] + dt * -v[i];
    }
    ASSERT_TRUE(memcmp(x, got, sizeof(x)) == 0);
    zim_close(m);
}

/* The q8 profile: DiT matrices (rows a multiple of 32) and the text encoder in Q8_0; close to the oracle. */
static void test_q8_profile(void) {
    zim_model *o = zim_open(ZPATH, ZIM_TE_F32), *q = zim_open_q8(ZPATH);
    ASSERT_TRUE(o && q);
    ASSERT_INT_EQ(PN_DIT_W_Q8_0, (int)q->layers[0].q.type);
    ASSERT_INT_EQ(PN_DIT_W_Q8_0, (int)q->cap_lin.type);
    ASSERT_INT_EQ(PN_DIT_W_BF16, (int)q->x_emb.type);      /* 16 inputs: not a Q8_0 row */
    ASSERT_INT_EQ(PN_DIT_W_BF16, (int)q->vae.conv_in.type);
    ASSERT_INT_EQ(ZIM_TE_Q8_0, (int)q->te_format);
    enum { LH = 8, LW = 8, NC = 6 };
    float x[TZ_IN * LH * LW], cap[NC * TZ_CAP], a[TZ_IN * LH * LW], b[TZ_IN * LH * LW];
    fill(x, sizeof(x) / 4, 71), fill(cap, sizeof(cap) / 4, 72);
    ASSERT_INT_EQ(0, zim_dit_forward(o, x, LH, LW, 0.5f, cap, NC, a));
    ASSERT_INT_EQ(0, zim_dit_forward(q, x, LH, LW, 0.5f, cap, NC, b));
    const float e = rel_err(b, a, sizeof(a) / 4);
    printf("    q8 DiT vs oracle rel err %.3g\n", (double)e);
    ASSERT_TRUE(e > 0.0f && e < 0.05f);
    zim_close(o), zim_close(q);
}

/* The kept .ingot of the same file: every profile gives the plain file's bytes; the engine takes it. */
static void test_ingot_loads_like_gguf(void) {
    ingot_encode_options opt = { .threads = 2 };
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, ingot_encode_file(ZPATH, DIR "/tiny_zimage.ingot", &opt, &st));
    enum { LH = 8, LW = 8, NC = 6, N = TZ_IN * LH * LW };
    float x[N], cap[NC * TZ_CAP], a[N], b[N];
    fill(x, N, 81), fill(cap, sizeof(cap) / 4, 82);
    for (int q8 = 0; q8 < 2; q8++) {
        zim_model *g = q8 ? zim_open_q8(ZPATH) : zim_open(ZPATH, ZIM_TE_F32);
        zim_model *c = q8 ? zim_open_q8(DIR "/tiny_zimage.ingot") : zim_open(DIR "/tiny_zimage.ingot", ZIM_TE_F32);
        ASSERT_TRUE(g && c && pn_gguf_is_coded(c->gguf));
        ASSERT_INT_EQ(0, zim_dit_forward(g, x, LH, LW, 0.5f, cap, NC, a));
        ASSERT_INT_EQ(0, zim_dit_forward(c, x, LH, LW, 0.5f, cap, NC, b));
        ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
        float *fg = NULL, *fc = NULL;
        int ng = 0, nc = 0;
        ASSERT_INT_EQ(0, zim_te_encode(g, "abc", &fg, &ng));
        ASSERT_INT_EQ(0, zim_te_encode(c, "abc", &fc, &nc));
        ASSERT_TRUE(ng == nc && memcmp(fg, fc, (size_t)ng * TZ_CAP * 4) == 0);
        free(fg), free(fc);
        zim_close(g), zim_close(c);
    }
    pn_model *pm = pn_load(DIR "/tiny_zimage.ingot");
    ASSERT_TRUE(pm && pm->config.arch == PN_ARCH_ZIMAGE);
    pn_model_free(pm);
}

static void test_missing_tensor_refused(void) {
    ASSERT_INT_EQ(0, tz_write(&TZ, DIR "/missing.gguf", "dit.layers.1.feed_forward.w2.weight"));
    ASSERT_NULL(zim_open(DIR "/missing.gguf", ZIM_TE_F32));
    ASSERT_INT_EQ(0, tz_write(&TZ, DIR "/missing_vae.gguf", "vae.decoder.up_blocks.3.resnets.0.conv_shortcut.weight"));
    ASSERT_NULL(zim_open(DIR "/missing_vae.gguf", ZIM_TE_F32));
}

static void test_engine_arch_hook(void) {
    pn_model *pm = pn_load(ZPATH);
    ASSERT_NOT_NULL(pm);
    ASSERT_INT_EQ(PN_ARCH_ZIMAGE, (int)pm->config.arch);
    ASSERT_NOT_NULL(pm->weights);
    pn_state *st = pn_state_new(pm);
    ASSERT_NOT_NULL(st);
    ASSERT_NULL(pm->forward(pm, 0, st));   /* no token forward */
    pn_state_free(st);
    pn_model_free(pm);
}

/* ---- `moltra image` with an init image not at the output size ---- */

static int put_png(const char *path, const uint8_t *rgb, int w, int h) {
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f = pn_png_encode(rgb, w, h, &png, &n) == 0 ? fopen(path, "wb") : NULL;
    int ok = f && fwrite(png, 1, n, f) == n;
    if (f)
        ok = fclose(f) == 0 && ok;
    free(png);
    return ok ? 0 : -1;
}

static uint8_t *get_png(const char *path, int *w, int *h) {
    static unsigned char buf[1 << 16];
    FILE *f = fopen(path, "rb");
    size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
    if (f)
        fclose(f);
    uint8_t *rgb = NULL;
    return n && pn_png_decode(buf, n, &rgb, w, h, NULL) == 0 ? rgb : NULL;
}

/* No --size: the 40 x 37 init sets 32 x 32 (floored to 16), resized with Lanczos; the mask (left half
 * white) too. Pixels well right of the mask edge come back as the resized init, byte for byte. */
static void test_cli_init_resize(void) {
    enum { SW = 40, SH = 37, W = 32, H = 32 };
    static uint8_t init[SW * SH * 3], mask[SW * SH * 3], want[W * H * 3];
    for (int i = 0; i < SW * SH; i++)
        for (int c = 0; c < 3; c++) {
            init[3 * i + c] = (uint8_t)((i * 37 + c * 91) ^ (i >> 3));
            mask[3 * i + c] = (i % SW) < SW / 2 ? 255 : 0;
        }
    ASSERT_INT_EQ(0, put_png(DIR "/init.png", init, SW, SH));
    ASSERT_INT_EQ(0, put_png(DIR "/mask.png", mask, SW, SH));
    char *argv[] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--seed", "7", "--init", DIR "/init.png",
                     "--mask", DIR "/mask.png", "--strength", "0.6", "-o", DIR "/cli.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(argv) / sizeof(argv[0])), argv));
    int w = 0, h = 0;
    uint8_t *got = get_png(DIR "/cli.png", &w, &h);
    ASSERT_NOT_NULL(got);
    ASSERT_TRUE(w == W && h == H);
    ASSERT_INT_EQ(0, pn_u8_resize_lanczos(init, SW, SH, 3, want, W, H));
    int kept = 1, repainted = 0;
    for (int y = 0; got && y < H; y++)
        for (int x = 0; x < W; x++) {
            const int same = memcmp(got + 3 * (y * W + x), want + 3 * (y * W + x), 3) == 0;
            if (x >= 20)
                kept &= same;
            else if (x < 8)
                repainted |= !same;
        }
    ASSERT_TRUE(kept);
    ASSERT_TRUE(repainted);
    free(got);
    /* --size wins over the init's own size */
    char *argv2[] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--size", "48x16", "--init",
                      DIR "/init.png", "-o", DIR "/cli2.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(argv2) / sizeof(argv2[0])), argv2));
    got = get_png(DIR "/cli2.png", &w, &h);
    ASSERT_TRUE(got && w == 48 && h == 16);
    free(got);
}

/* Body of a '<f4' .npy written by `moltra image --dump` (header skipped): malloc'd values, count in *n. */
static float *get_npy(const char *path, size_t *n) {
    unsigned char pre[10];
    FILE *f = fopen(path, "rb");
    float *v = NULL;
    *n = 0;
    if (f && fread(pre, 1, 10, f) == 10 && fseek(f, 0, SEEK_END) == 0) {
        const long hlen = 10 + (long)(pre[8] | pre[9] << 8), end = ftell(f);
        *n = end > hlen ? (size_t)(end - hlen) / 4 : 0;
        v = *n && fseek(f, hlen, SEEK_SET) == 0 ? malloc(*n * 4) : NULL;
        if (v && fread(v, 4, *n, f) != *n)
            free(v), v = NULL, *n = 0;
    }
    if (f)
        fclose(f);
    return v;
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

/* --dump of an inpaint run: init_lat.npy == the encoder's output and mask_lat.npy == the latent mask, byte for
 * byte; step latents are named by schedule index (strength 0.6 starts at 3: lat_4..lat_8, no lat_1..lat_3);
 * decode.png is written before the paste-back. */
static void test_cli_modes_dump(void) {
    enum { W = 32, H = 32, LH = H / 8, LW = W / 8 };
    static uint8_t init[W * H * 3], mask[W * H * 3], m1[W * H];
    static float planar[3 * W * H], enc[TZ_IN * LH * LW], mlat[LH * LW];
    for (int i = 0; i < W * H; i++)
        for (int c = 0; c < 3; c++) {
            init[3 * i + c] = (uint8_t)((i * 53 + c * 29) ^ (i >> 2));
            mask[3 * i + c] = m1[i] = (i / W) < H / 2 ? 255 : 0;
        }
    ASSERT_INT_EQ(0, put_png(DIR "/minit.png", init, W, H));
    ASSERT_INT_EQ(0, put_png(DIR "/mmask.png", mask, W, H));
    char p[256];
    /* a file left by an earlier run proves nothing */
    const char *stale[] = { "init_lat", "mask_lat", "lat_1", "lat_2", "lat_3",
                            "lat_4", "lat_5", "lat_6", "lat_7", "lat_8" };
    for (size_t i = 0; i < sizeof(stale) / sizeof(stale[0]); i++) {
        snprintf(p, sizeof(p), DIR "/mdump/%s.npy", stale[i]);
        remove(p);
    }
    remove(DIR "/mdump/decode.png");
    char *argv[] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--seed", "9", "--init", DIR "/minit.png",
                     "--mask", DIR "/mmask.png", "--strength", "0.6", "--dump", DIR "/mdump", "-o", DIR "/mcli.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(argv) / sizeof(argv[0])), argv));
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    pn_rgb_to_planar(init, W, H, planar);
    ASSERT_INT_EQ(0, zim_vae_encode(m, planar, H, W, enc));
    zim_mask_to_latent(m1, W, H, mlat);
    zim_close(m);
    size_t n = 0;
    float *got = get_npy(DIR "/mdump/init_lat.npy", &n);
    ASSERT_TRUE(got && n == sizeof(enc) / 4 && memcmp(got, enc, sizeof(enc)) == 0);
    free(got);
    got = get_npy(DIR "/mdump/mask_lat.npy", &n);
    ASSERT_TRUE(got && n == sizeof(mlat) / 4 && memcmp(got, mlat, sizeof(mlat)) == 0);
    free(got);
    for (int k = 1; k <= 8; k++) {
        snprintf(p, sizeof(p), DIR "/mdump/lat_%d.npy", k);
        ASSERT_INT_EQ(k > 3, file_exists(p));
    }
    /* decode.png is the VAE's image before the paste-back: the output differs from it where the init came back */
    int w = 0, h = 0, w2 = 0, h2 = 0;
    uint8_t *dec = get_png(DIR "/mdump/decode.png", &w, &h), *out = get_png(DIR "/mcli.png", &w2, &h2);
    ASSERT_TRUE(dec && out && w == W && h == H && w2 == W && h2 == H);
    ASSERT_TRUE(dec && out && memcmp(dec, out, sizeof(init)) != 0);
    ASSERT_TRUE(out && memcmp(out + 3 * W * (H - 2), init + 3 * W * (H - 2), 3 * W * 2) == 0);   /* kept rows */
    free(dec), free(out);
}

typedef struct {
    char names[64][48];
    int rows[64], cols[64], n;
    const char *stop_at;
} tap_log;

static int log_tap(void *user, const char *name, const float *v, int rows, int cols) {
    tap_log *t = user;
    (void)v;
    if (t->n < 64) {
        snprintf(t->names[t->n], sizeof(t->names[0]), "%s", name);
        t->rows[t->n] = rows, t->cols[t->n] = cols, t->n++;
    }
    return t->stop_at && strcmp(name, t->stop_at) == 0;
}

static void test_dit_tap(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    enum { LH = 8, LW = 12, NC = 7 };
    float x[TZ_IN * LH * LW], cap[NC * TZ_CAP], plain[TZ_IN * LH * LW], tapped[TZ_IN * LH * LW];
    fill(x, sizeof(x) / 4, 11), fill(cap, sizeof(cap) / 4, 12);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, plain));
    static tap_log t;
    memset(&t, 0, sizeof(t));
    zim_dit_set_tap(m, log_tap, &t);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, tapped));
    ASSERT_TRUE(memcmp(plain, tapped, sizeof(plain)) == 0);   /* the tap only reads */
    const int n_img = (LH / 2) * (LW / 2), capP = (NC + m->seq_multi - 1) / m->seq_multi * m->seq_multi,
              imgP = (n_img + m->seq_multi - 1) / m->seq_multi * m->seq_multi;
    ASSERT_INT_EQ(3 + 2 * m->n_refiners + 1 + m->n_layers, t.n);
    ASSERT_TRUE(!strcmp(t.names[0], "prelude.t_emb") && t.rows[0] == 1 && t.cols[0] == 256);
    ASSERT_TRUE(!strcmp(t.names[1], "prelude.txt") && t.rows[1] == NC && t.cols[1] == m->dim);
    ASSERT_TRUE(!strcmp(t.names[2], "prelude.img") && t.rows[2] == n_img);
    ASSERT_TRUE(!strcmp(t.names[3], "context_refiner.0.txt") && t.rows[3] == capP);
    ASSERT_TRUE(!strcmp(t.names[3 + m->n_refiners], "noise_refiner.0.img") && t.rows[3 + m->n_refiners] == imgP);
    const int k = 3 + 2 * m->n_refiners;
    ASSERT_TRUE(!strcmp(t.names[k], "prelude.txt_img") && t.rows[k] == capP + imgP);
    char last[48];
    snprintf(last, sizeof(last), "layers.%d.txt_img", m->n_layers - 1);
    ASSERT_TRUE(!strcmp(t.names[t.n - 1], last) && t.rows[t.n - 1] == capP + imgP && t.cols[t.n - 1] == m->dim);
    /* nonzero from the tap stops the forward there */
    memset(&t, 0, sizeof(t));
    t.stop_at = "noise_refiner.0.img";
    ASSERT_INT_EQ(-1, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, tapped));
    ASSERT_TRUE(t.n == 4 + m->n_refiners && !strcmp(t.names[t.n - 1], "noise_refiner.0.img"));
    /* off again: the plain forward */
    zim_dit_set_tap(m, NULL, NULL);
    ASSERT_INT_EQ(0, zim_dit_forward(m, x, LH, LW, 0.75f, cap, NC, tapped));
    ASSERT_TRUE(memcmp(plain, tapped, sizeof(plain)) == 0);
    zim_close(m);
}

static void test_cli_stop_early(void) {
    char p[256], last[64];
    remove(DIR "/bdump/prelude.txt.npy");
    remove(DIR "/bcli.png");
    char *argv[] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--size", "32x32", "--dump-blocks", DIR "/bdump",
                     "-o", DIR "/bcli.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(argv) / sizeof(argv[0])), argv));
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    snprintf(last, sizeof(last), "layers.%d.txt_img", m->n_layers - 1);
    const int dim = m->dim;
    zim_close(m);
    size_t n = 0;
    snprintf(p, sizeof(p), DIR "/bdump/%s.npy", last);
    remove(p);   /* written again below by a second run: a stale file proves nothing */
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(argv) / sizeof(argv[0])), argv));
    float *got = get_npy(p, &n);
    ASSERT_TRUE(got && n > 0 && n % (size_t)dim == 0);
    free(got);
    ASSERT_TRUE(file_exists(DIR "/bdump/prelude.txt.npy"));
    ASSERT_INT_EQ(0, file_exists(DIR "/bcli.png"));   /* stopped after the first forward: no image */
    /* --stop-after te: the dump's te.npy, equal to the encoder's own output, and nothing after it; needs --dump */
    remove(DIR "/tdump/te.npy");
    char *ta[] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--stop-after", "te", "-o", DIR "/bcli.png",
                   "--dump", DIR "/tdump" };
    ASSERT_INT_EQ(2, pn_zimage_cli_main(9, ta));
    ASSERT_INT_EQ(0, pn_zimage_cli_main(11, ta));
    float *cap = NULL, *te = get_npy(DIR "/tdump/te.npy", &n);
    int nc = 0;
    ASSERT_TRUE((m = zim_open(ZPATH, ZIM_TE_F32)) && zim_te_encode(m, "a red fox", &cap, &nc) == 0);
    ASSERT_TRUE(te && n == (size_t)nc * m->cap_dim && !memcmp(te, cap, n * sizeof(float)));
    ASSERT_INT_EQ(0, file_exists(DIR "/bcli.png"));
    free(te), free(cap), zim_close(m);
}

int main(void) {
    printf("Z-Image model tests (tiny synthetic GGUF)\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    tz_build(&TZ);
    if (tz_write(&TZ, ZPATH, NULL) != 0 || tz_write_qwen3(&TZ, DIR "/tiny_qwen3.gguf") != 0) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    RUN_TEST(dit_matches_reference);
    RUN_TEST(dit_sdcpp_compat);
    RUN_TEST(dit_tap);
    RUN_TEST(vae_matches_reference);
    RUN_TEST(encoder_matches_reference);
    RUN_TEST(img2img);
    RUN_TEST(inpaint);
    RUN_TEST(template_ids);
    RUN_TEST(te_view_equals_plain_qwen3);
    RUN_TEST(sample_deterministic_and_cancel);
    RUN_TEST(sigmas_and_manual_euler);
    RUN_TEST(q8_profile);
    RUN_TEST(ingot_loads_like_gguf);
    RUN_TEST(missing_tensor_refused);
    RUN_TEST(engine_arch_hook);
    RUN_TEST(cli_init_resize);
    RUN_TEST(cli_modes_dump);
    RUN_TEST(cli_stop_early);
    tz_free(&TZ);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
