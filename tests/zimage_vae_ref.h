/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_vae_ref.h
 * @brief  The naive VAE references of test_zimage_model.c (decoder and encoder), written from the model's
 *         definition. Included there after its DiT references: uses its G, r_bf16, r_lin and r_attn.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef TESTS_ZIMAGE_VAE_REF_H
#define TESTS_ZIMAGE_VAE_REF_H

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
            tt[(size_t)p * c + ch] = r_bf16(t[(size_t)ch * hw + p]);
#define AW(s) (snprintf(n, sizeof(n), "%s.%s", A, s), G(n))
    r_lin(tt, hw, AW("to_q.weight"), AW("to_q.bias"), c, c, q);
    r_lin(tt, hw, AW("to_k.weight"), AW("to_k.bias"), c, c, k);
    r_lin(tt, hw, AW("to_v.weight"), AW("to_v.bias"), c, c, v);
    r_attn(q, k, v, hw, 1, c, a);
    for (size_t i = 0; i < (size_t)c * hw; i++)
        a[i] = r_bf16(a[i]);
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

#endif
