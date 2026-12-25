/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_vocoder_ops.c
 * @brief  Every CPU vocoder op against a direct double-precision reference written here from
 *         the PyTorch definitions (conv1d / conv_transpose1d / conv2d with stride, dilation,
 *         groups and padding at model shapes; LSTM; attention with a mask), or in closed form
 *         (activations, snake, norms, resampling, reflect pad, harmonic source, iSTFT head,
 *         weight-norm and batch-norm folds).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/models/vocoder_ops.h"

#include <stdlib.h>
#include <string.h>

#include "../src/audio/audio_post.h"
#include "../src/audio/stft.h"
#include "audio_check.h"

static const pn_voc_ops *OPS;

static pn_vbuf buf_rand(size_t n, uint64_t seed)
{
    pn_vbuf b;
    OPS->alloc(&b, n);
    for (size_t i = 0; i < n; i++)
        b.ptr[i] = check_rand_f(&seed);
    return b;
}

static pn_vbuf buf_zero(size_t n)
{
    pn_vbuf b;
    OPS->alloc(&b, n);
    return b;
}

static double rel_err(const float *got, const double *want, size_t n)
{
    double worst = 0.0, peak = 1e-12;
    for (size_t i = 0; i < n; i++)
        if (fabs(want[i]) > peak)
            peak = fabs(want[i]);
    for (size_t i = 0; i < n; i++) {
        double d = fabs(got[i] - want[i]) / peak;
        if (check_is_nan(d))
            return 1e300;
        if (d > worst)
            worst = d;
    }
    return worst;
}

/* ---- convolutions ------------------------------------------------------------------------- */

static void check_conv1d(const char *name, pn_voc_conv1d p)
{
    int g = p.groups ? p.groups : 1, s = p.stride ? p.stride : 1, d = p.dilation ? p.dilation : 1;
    int cin_g = p.c_in / g, cout_g = p.c_out / g;
    pn_vbuf x = buf_rand((size_t)p.batch * p.c_in * p.t_in, 1), w = buf_rand((size_t)p.c_out * cin_g * p.kernel, 2);
    pn_vbuf bias = buf_rand((size_t)p.c_out, 3), y = buf_zero((size_t)p.batch * p.c_out * p.t_out);
    size_t n = (size_t)p.batch * p.c_out * p.t_out;
    double *want = calloc(n, sizeof(double)), err;

    for (int b = 0; b < p.batch; b++)
        for (int co = 0; co < p.c_out; co++)
            for (int t = 0; t < p.t_out; t++) {
                double acc = bias.ptr[co];
                int grp = co / cout_g;
                for (int ci = 0; ci < cin_g; ci++)
                    for (int k = 0; k < p.kernel; k++) {
                        long src = (long)t * s - p.pad_left + (long)k * d;
                        if (src >= 0 && src < p.t_in)
                            acc += (double)w.ptr[((size_t)co * cin_g + ci) * p.kernel + k] *
                                   x.ptr[((size_t)b * p.c_in + grp * cin_g + ci) * p.t_in + src];
                    }
                want[((size_t)b * p.c_out + co) * p.t_out + t] = acc;
            }
    OPS->conv1d(&p, &x, &w, &bias, &y);
    err = rel_err(y.ptr, want, n);
    CHECK(err < 2e-6, "conv1d %s rel err %.3g", name, err);
    free(want);
    OPS->release(&x);
    OPS->release(&w);
    OPS->release(&bias);
    OPS->release(&y);
}

static void check_conv_t1d(const char *name, int c_in, int c_out, int t_in, int k, int s, int pad, int outpad, int g)
{
    int t_out = (t_in - 1) * s - 2 * pad + k + outpad, cin_g = c_in / g, cout_g = c_out / g;
    pn_voc_conv_t1d p = { .batch = 1, .c_in = c_in, .t_in = t_in, .c_out = c_out, .kernel = k,
                          .stride = s, .groups = g, .pad_left = pad, .t_out = t_out };
    pn_vbuf x = buf_rand((size_t)c_in * t_in, 4), w = buf_rand((size_t)c_in * cout_g * k, 5);
    pn_vbuf bias = buf_rand((size_t)c_out, 6), y = buf_zero((size_t)c_out * t_out);
    double *want = calloc((size_t)c_out * t_out, sizeof(double)), err;

    for (int co = 0; co < c_out; co++)
        for (int t = 0; t < t_out; t++)
            want[(size_t)co * t_out + t] = bias.ptr[co];
    for (int ci = 0; ci < c_in; ci++) {
        int grp = ci / cin_g;
        for (int col = 0; col < cout_g; col++)
            for (int kk = 0; kk < k; kk++)
                for (int si = 0; si < t_in; si++) {
                    long t = (long)si * s + kk - pad;
                    if (t >= 0 && t < t_out)
                        want[(size_t)(grp * cout_g + col) * t_out + t] +=
                            (double)x.ptr[(size_t)ci * t_in + si] * w.ptr[((size_t)ci * cout_g + col) * k + kk];
                }
    }
    OPS->conv_transpose1d(&p, &x, &w, &bias, &y);
    err = rel_err(y.ptr, want, (size_t)c_out * t_out);
    CHECK(err < 2e-6, "conv_transpose1d %s rel err %.3g", name, err);
    free(want);
    OPS->release(&x);
    OPS->release(&w);
    OPS->release(&bias);
    OPS->release(&y);
}

static void check_conv2d(void)
{
    pn_voc_conv2d p = { .batch = 1, .c_in = 4, .h_in = 20, .w_in = 9, .c_out = 6, .kh = 3, .kw = 3,
                        .stride_h = 2, .stride_w = 1, .pad_h = 1, .pad_w = 1, .groups = 2, .h_out = 10, .w_out = 9 };
    pn_vbuf x = buf_rand(4 * 20 * 9, 7), w = buf_rand(6 * 2 * 9, 8), bias = buf_rand(6, 9), y = buf_zero(6 * 10 * 9);
    double want[6 * 10 * 9], err;

    for (int co = 0; co < 6; co++)
        for (int oh = 0; oh < 10; oh++)
            for (int ow = 0; ow < 9; ow++) {
                double acc = bias.ptr[co];
                for (int ci = 0; ci < 2; ci++)
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) {
                            int ih = oh * 2 - 1 + i, iw = ow - 1 + j;
                            if (ih >= 0 && ih < 20 && iw >= 0 && iw < 9)
                                acc += (double)w.ptr[((co * 2 + ci) * 3 + i) * 3 + j] *
                                       x.ptr[((co / 3 * 2 + ci) * 20 + ih) * 9 + iw];
                        }
                want[(co * 10 + oh) * 9 + ow] = acc;
            }
    OPS->conv2d(&p, &x, &w, &bias, &y);
    err = rel_err(y.ptr, want, 6 * 10 * 9);
    CHECK(err < 2e-6, "conv2d 3x3 stride (2,1) groups 2 rel err %.3g", err);
    OPS->release(&x);
    OPS->release(&w);
    OPS->release(&bias);
    OPS->release(&y);
}

static void check_linear(void)
{
    pn_vbuf x = buf_rand(5 * 37, 10), w = buf_rand(11 * 37, 11), bias = buf_rand(11, 12), y = buf_zero(5 * 11);
    double want[5 * 11], err;

    for (int r = 0; r < 5; r++)
        for (int o = 0; o < 11; o++) {
            double acc = bias.ptr[o];
            for (int i = 0; i < 37; i++)
                acc += (double)x.ptr[r * 37 + i] * w.ptr[o * 37 + i];
            want[r * 11 + o] = acc;
        }
    OPS->linear(5, 37, 11, &x, &w, &bias, &y);
    err = rel_err(y.ptr, want, 55);
    CHECK(err < 2e-6, "linear rel err %.3g", err);
    OPS->release(&x);
    OPS->release(&w);
    OPS->release(&bias);
    OPS->release(&y);
}

/* ---- elementwise -------------------------------------------------------------------------- */

static void check_elementwise(void)
{
    float in[4] = { -2.0f, -0.5f, 0.0f, 1.5f };
    pn_vbuf x = buf_zero(4), y = buf_zero(4), alpha = buf_zero(1), beta = buf_zero(1);
    pn_voc_snake sn = { .batch = 1, .channels = 1, .t = 4 };

    memcpy(x.ptr, in, sizeof(in));
    OPS->act(PN_VOC_ACT_LEAKY_RELU, 0.2f, 4, &x, &y);
    CHECK(fabsf(y.ptr[0] + 0.4f) < 1e-7f && y.ptr[3] == 1.5f, "leaky relu");
    OPS->act(PN_VOC_ACT_MISH, 0.0f, 4, &x, &y);
    CHECK(fabs(y.ptr[3] - 1.5 * tanh(log1p(exp(1.5)))) < 1e-6, "mish");
    OPS->act(PN_VOC_ACT_GELU_ERF, 0.0f, 4, &x, &y);
    CHECK(fabs(y.ptr[1] - (-0.5 * 0.5 * (1.0 + erf(-0.5 / sqrt(2.0))))) < 1e-6, "gelu erf");
    OPS->act(PN_VOC_ACT_GELU_TANH, 0.0f, 4, &x, &y);
    CHECK(fabs(y.ptr[3] - 0.5 * 1.5 * (1 + tanh(sqrt(2 / M_PI) * (1.5 + 0.044715 * 3.375)))) < 1e-6, "gelu tanh");
    alpha.ptr[0] = 2.0f;
    OPS->snake(&sn, &x, &alpha, NULL, &y);
    CHECK(fabs(y.ptr[3] - (1.5 + pow(sin(3.0), 2) / 2.0)) < 1e-6, "snake x + sin^2(ax)/a");
    sn.log_scale = 1;
    sn.has_beta = 1;
    sn.eps = 1e-9f;
    alpha.ptr[0] = 0.5f;
    beta.ptr[0] = -1.0f;
    OPS->snake(&sn, &x, &alpha, &beta, &y);
    CHECK(fabs(y.ptr[0] - (-2.0 + pow(sin(exp(0.5) * -2.0), 2) / (exp(-1.0) + 1e-9))) < 1e-5,
          "snake-beta, log scale");
    {   /* long rows (past any block the op uses), several channels with their own alpha */
        pn_voc_snake ln = { .batch = 1, .channels = 3, .t = 2500 };
        pn_vbuf lx = buf_rand(3 * 2500, 9), ly = buf_zero(3 * 2500), la = buf_rand(3, 10);
        double worst = 0.0;

        for (int i = 0; i < 3; i++)
            la.ptr[i] = 0.5f + fabsf(la.ptr[i]) * 4.0f;
        for (size_t i = 0; i < lx.count; i++)
            lx.ptr[i] *= 8.0f;
        OPS->snake(&ln, &lx, &la, NULL, &ly);
        for (int c = 0; c < 3; c++)
            for (int t = 0; t < 2500; t++) {
                double v = lx.ptr[c * 2500 + t], a = la.ptr[c], s = sin(a * v);
                double e = fabs(ly.ptr[c * 2500 + t] - (v + s * s / a));
                worst = e > worst ? e : worst;
            }
        CHECK(worst < 2e-5, "snake, 3 x 2500 vs double (max |err| %.3g)", worst);
        OPS->release(&lx);
        OPS->release(&ly);
        OPS->release(&la);
    }
    OPS->axpbz(4, 2.0f, &x, 0.5f, NULL, &y);
    CHECK(y.ptr[2] == 0.5f && y.ptr[3] == 3.5f, "a*x + b");
    OPS->release(&x);
    OPS->release(&y);
    OPS->release(&alpha);
    OPS->release(&beta);
}

/* ---- norms -------------------------------------------------------------------------------- */

static void row_stats(const float *x, size_t n, size_t stride, double *mean, double *var)
{
    double s = 0, ss = 0;
    for (size_t i = 0; i < n; i++)
        s += x[i * stride];
    s /= n;
    for (size_t i = 0; i < n; i++)
        ss += (x[i * stride] - s) * (x[i * stride] - s);
    *mean = s;
    *var = ss / n;
}

static void check_norms(void)
{
    enum { B = 2, C = 6, T = 50 };
    pn_voc_norm p = { .batch = B, .channels = C, .t = T, .eps = 1e-5f };
    pn_vbuf x = buf_rand(B * C * T, 13), y = buf_zero(B * C * T), g = buf_zero(B * C), bt = buf_zero(B * C);
    double mean, var;
    int ok = 1;

    for (int i = 0; i < B * C; i++) {
        g.ptr[i] = 1.0f + 0.1f * i;
        bt.ptr[i] = -0.2f * i;
    }
    OPS->instance_norm(&p, &x, &g, &bt, &y);
    for (int r = 0; r < B * C; r++) {
        row_stats(y.ptr + r * T, T, 1, &mean, &var);
        if (fabs(mean - bt.ptr[r]) > 1e-5 || fabs(var - g.ptr[r] * g.ptr[r] * (1.0 - 0.0)) > 1e-3 * g.ptr[r])
            ok = 0;
    }
    CHECK(ok, "instance norm (AdaIN gains per batch row)");
    OPS->layer_norm_cf(&p, &x, NULL, NULL, &y);
    ok = 1;
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            row_stats(y.ptr + (size_t)b * C * T + t, C, T, &mean, &var);
            if (fabs(mean) > 1e-5 || fabs(var - 1.0) > 2e-3)
                ok = 0;
        }
    CHECK(ok, "layer norm over channels (channel-first)");
    p.channels = T;
    p.t = C;
    OPS->layer_norm_cl(&p, &x, NULL, NULL, &y);
    row_stats(y.ptr + T, T, 1, &mean, &var);
    CHECK(fabs(mean) < 1e-5 && fabs(var - 1.0) < 1e-3, "layer norm channel-last");
    p.channels = C;
    p.t = T;
    OPS->group_norm(&p, 3, &x, NULL, NULL, &y);
    row_stats(y.ptr + 2 * T, 2 * T, 1, &mean, &var);
    CHECK(fabs(mean) < 1e-5 && fabs(var - 1.0) < 1e-3, "group norm (3 groups of 2 channels)");
    OPS->release(&x);
    OPS->release(&y);
    OPS->release(&g);
    OPS->release(&bt);
}

/* ---- LSTM and attention ------------------------------------------------------------------- */

static double sig(double v)
{
    return 1.0 / (1.0 + exp(-v));
}

static void check_lstm(int reverse)
{
    enum { T = 17, H = 8 };
    pn_vbuf gx = buf_rand(4 * H * T, 14), whh = buf_rand(4 * H * H, 15), y = buf_zero(2 * H * T);
    double h[H] = { 0 }, c[H] = { 0 }, want[H * T], g[4 * H], worst = 0.0;

    for (int step = 0; step < T; step++) {
        int t = reverse ? T - 1 - step : step;
        for (int r = 0; r < 4 * H; r++) {
            g[r] = gx.ptr[r * T + t];
            for (int j = 0; j < H; j++)
                g[r] += (double)whh.ptr[r * H + j] * h[j];
        }
        for (int j = 0; j < H; j++) {
            c[j] = sig(g[H + j]) * c[j] + sig(g[j]) * tanh(g[2 * H + j]);
            h[j] = sig(g[3 * H + j]) * tanh(c[j]);
            want[j * T + t] = h[j];
        }
    }
    OPS->lstm_seq(T, H, reverse, &gx, &whh, &y, H);
    for (int i = 0; i < H * T; i++)
        if (fabs(y.ptr[H * T + i] - want[i]) > worst)
            worst = fabs(y.ptr[H * T + i] - want[i]);
    CHECK(worst < 1e-5, "lstm reverse=%d err %.3g", reverse, worst);
    CHECK(y.ptr[0] == 0.0f, "lstm writes only its rows");
    OPS->release(&gx);
    OPS->release(&whh);
    OPS->release(&y);
}

static void check_attn(void)
{
    enum { HD = 2, TQ = 5, TK = 7, D = 4 };
    pn_voc_attn p = { .heads = HD, .t_q = TQ, .t_k = TK, .dim = D, .scale = 0.5f };
    pn_vbuf q = buf_rand(HD * TQ * D, 16), k = buf_rand(HD * TK * D, 17), v = buf_rand(HD * TK * D, 18);
    pn_vbuf bias = buf_zero(HD * TQ * TK), out = buf_zero(HD * TQ * D);
    double want[HD * TQ * D], err;

    for (int i = 0; i < HD * TQ; i++)
        bias.ptr[i * TK + TK - 1] = -1e30f; /* last key masked */
    for (int h = 0; h < HD; h++)
        for (int i = 0; i < TQ; i++) {
            double s[TK], mx = -1e300, sum = 0;
            for (int j = 0; j < TK; j++) {
                s[j] = 0;
                for (int d = 0; d < D; d++)
                    s[j] += (double)q.ptr[i * HD * D + h * D + d] * k.ptr[j * HD * D + h * D + d];
                s[j] = s[j] * 0.5 + bias.ptr[(h * TQ + i) * TK + j];
                if (s[j] > mx)
                    mx = s[j];
            }
            for (int j = 0; j < TK; j++)
                sum += (s[j] = exp(s[j] - mx));
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int j = 0; j < TK; j++)
                    acc += s[j] / sum * v.ptr[j * HD * D + h * D + d];
                want[i * HD * D + h * D + d] = acc;
            }
        }
    OPS->attn(&p, &q, &k, &v, &bias, &out);
    err = rel_err(out.ptr, want, HD * TQ * D);
    CHECK(err < 1e-5, "attention with a key mask, rel err %.3g", err);
    OPS->release(&q);
    OPS->release(&k);
    OPS->release(&v);
    OPS->release(&bias);
    OPS->release(&out);
}

/* ---- resampling, pad, concat -------------------------------------------------------------- */

static void check_resampling(void)
{
    pn_vbuf x = buf_zero(3), y = buf_zero(12), z = buf_zero(4);

    x.ptr[0] = 1;
    x.ptr[1] = 2;
    x.ptr[2] = 3;
    OPS->upsample_nearest(1, 3, 4, &x, &y);
    CHECK(y.ptr[3] == 1 && y.ptr[4] == 2 && y.ptr[11] == 3, "nearest x4");
    OPS->interp_linear(1, 2, 4, &x, &y);
    CHECK(fabsf(y.ptr[0] - 1.0f) < 1e-6f && fabsf(y.ptr[1] - 1.25f) < 1e-6f && fabsf(y.ptr[2] - 1.75f) < 1e-6f &&
          fabsf(y.ptr[3] - 2.0f) < 1e-6f, "linear 2 -> 4 (align_corners False): %g %g %g %g",
          y.ptr[0], y.ptr[1], y.ptr[2], y.ptr[3]);
    OPS->pad_reflect(1, 3, 1, 0, &x, &z);
    CHECK(z.ptr[0] == 2 && z.ptr[1] == 1 && z.ptr[3] == 3, "ReflectionPad1d((1, 0))");
    OPS->pad_reflect(1, 3, 0, 2, &x, &y);
    CHECK(y.ptr[3] == 2 && y.ptr[4] == 1, "reflect right");
    OPS->concat_rows(1, 1, 1, 3, &x, &x, &y);
    CHECK(y.ptr[3] == 1 && y.ptr[5] == 3, "concat rows");
    OPS->transpose(1, 1, 3, &x, &y);
    CHECK(y.ptr[0] == 1 && y.ptr[2] == 3, "transpose 1x3");
    {
        pn_vbuf m = buf_zero(6), mt = buf_zero(6);
        for (int i = 0; i < 6; i++)
            m.ptr[i] = (float)i;
        OPS->transpose(1, 2, 3, &m, &mt);
        CHECK(mt.ptr[1] == 3 && mt.ptr[2] == 1 && mt.ptr[5] == 5, "transpose 2x3 -> 3x2");
        OPS->release(&m);
        OPS->release(&mt);
    }
    OPS->release(&x);
    OPS->release(&y);
    OPS->release(&z);
}

/* ---- harmonic source ---------------------------------------------------------------------- */

static void check_sinegen(pn_voc_sinegen_mode mode)
{
    enum { FRAMES = 8, UP = 300, H = 9, L = FRAMES * UP };
    pn_voc_sinegen p = { .mode = mode, .frames = FRAMES, .upsample = UP, .harmonics = H,
                         .sample_rate = 24000.0f, .sine_amp = 0.1f, .noise_std = 0.003f, .voiced_threshold = 10.0f };
    pn_vbuf f0 = buf_zero(FRAMES), ph = buf_zero(H), noise = buf_zero(H * L), w = buf_zero(H);
    pn_vbuf out = buf_zero(L), uv = buf_zero(L);
    double worst = 0.0;
    float f = 220.0f;

    for (int i = 0; i < FRAMES; i++)
        f0.ptr[i] = i < 6 ? f : 0.0f; /* last two frames unvoiced */
    for (int i = 0; i < H * L; i++)
        noise.ptr[i] = 1.0f;
    ph.ptr[0] = 1.0f;  /* must be ignored: the fundamental has no random phase */
    w.ptr[0] = 1.0f;   /* only the fundamental feeds the merge */
    OPS->sinegen(&p, &f0, &ph, &noise, &w, 0.0f, &out, &uv);
    for (int j = (mode == PN_VOC_SINEGEN_KOKORO ? 150 : 0); j < 6 * UP - (mode == PN_VOC_SINEGEN_KOKORO ? 150 : 0); j++) {
        double phase = mode == PN_VOC_SINEGEN_KOKORO ? 2 * M_PI * f * (j + 150.5) / 24000.0
                                                     : 2 * M_PI * fmod(f * (j + 1) / 24000.0, 1.0);
        double want = tanh(0.1 * sin(phase) + 0.003);
        if (fabs(out.ptr[j] - want) > worst)
            worst = fabs(out.ptr[j] - want);
    }
    CHECK(worst < 2e-5, "sinegen mode %d voiced closed form, err %.3g", mode, worst);
    CHECK(fabs(out.ptr[L - 1] - tanh(0.1 / 3.0)) < 1e-6 && uv.ptr[L - 1] == 0.0f && uv.ptr[0] == 1.0f,
          "sinegen mode %d unvoiced = amp / 3 * noise", mode);
    OPS->release(&f0);
    OPS->release(&ph);
    OPS->release(&noise);
    OPS->release(&w);
    OPS->release(&out);
    OPS->release(&uv);
}

/* ---- STFT heads, folds -------------------------------------------------------------------- */

static void check_istft_head(void)
{
    enum { NFFT = 20, HOP = 5, FRAMES = 40, BINS = NFFT / 2 + 1 };
    pn_voc_istft p = { .batch = 1, .n_fft = NFFT, .hop = HOP, .frames = FRAMES, .mag_max = 0.0f, .out_limit = 0.0f };
    pn_stft_cfg cfg = { .n_fft = NFFT, .hop = HOP, .center = 1 };
    pn_vbuf x = buf_rand(2 * BINS * FRAMES, 19), y = buf_zero(HOP * (FRAMES - 1)), y2 = buf_zero(HOP * (FRAMES - 1));
    float re[BINS * FRAMES], im[BINS * FRAMES], win[NFFT], want[HOP * (FRAMES - 1)];
    pn_vbuf sig_in = buf_rand(1000, 20), mag = buf_zero(BINS * 201), pha = buf_zero(BINS * 201);
    double err;

    for (int i = 0; i < BINS * FRAMES; i++) {
        double m = exp(x.ptr[i]), ph = sin(x.ptr[BINS * FRAMES + i]);
        re[i] = (float)(m * cos(ph));
        im[i] = (float)(m * sin(ph));
    }
    pn_window_hann(win, NFFT, 1);
    pn_istft(&cfg, win, re, im, FRAMES, HOP * (FRAMES - 1), want);
    OPS->istft_head(&p, &x, &y);
    err = check_max_abs_diff(y.ptr, want, HOP * (FRAMES - 1));
    CHECK(err < 1e-5, "istft head = istft(exp(lm) e^(i sin ph)), err %.3g", err);
    p.mag_max = 1.0f;
    p.out_limit = 0.05f;
    OPS->istft_head(&p, &x, &y2);
    CHECK(pn_audio_peak(y2.ptr, HOP * (FRAMES - 1)) <= 0.05f + 1e-7f, "istft head clamp");
    p.out_limit = 0.0f;
    for (int i = 0; i < BINS * FRAMES; i++) {
        double m = exp(x.ptr[i]), ph = sin(x.ptr[BINS * FRAMES + i]);
        m = m > 1.0 ? 1.0 : m;
        re[i] = (float)(m * cos(ph));
        im[i] = (float)(m * sin(ph));
    }
    pn_istft(&cfg, win, re, im, FRAMES, HOP * (FRAMES - 1), want);
    OPS->istft_head(&p, &x, &y2);
    err = check_max_abs_diff(y2.ptr, want, HOP * (FRAMES - 1));
    CHECK(err < 1e-5, "istft head magnitude clip at mag_max, err %.3g", err);
    OPS->stft_mag_phase(1, NFFT, HOP, 1000, &sig_in, &mag, &pha);
    CHECK(mag.ptr[0] >= 0.0f && fabsf(pha.ptr[5]) <= (float)M_PI + 1e-6f, "stft mag / phase ranges");
    OPS->release(&x);
    OPS->release(&y);
    OPS->release(&y2);
    OPS->release(&sig_in);
    OPS->release(&mag);
    OPS->release(&pha);
}

static void check_folds(void)
{
    float v[6] = { 3, 4, 0, 1, 0, 0 }, g[2] = { 2, 5 }, w[6];
    float bias[2] = { 1, 0 }, mean[2] = { 0.5f, 0 }, var[2] = { 3, 0 }, gm[2] = { 2, 1 }, bt[2] = { 0.25f, 0 };

    pn_voc_fold_weight_norm(w, g, v, 2, 3);
    CHECK(fabsf(w[0] - 1.2f) < 1e-6f && fabsf(w[1] - 1.6f) < 1e-6f && fabsf(w[3] - 5.0f) < 1e-6f,
          "weight norm fold g * v / |v|");
    w[0] = 1.0f;
    pn_voc_fold_batch_norm(w, bias, mean, var, gm, bt, 1.0f, 2, 3);
    CHECK(fabsf(w[0] - 1.0f) < 1e-6f && fabsf(bias[0] - (0.5f * 1.0f + 0.25f)) < 1e-6f,
          "batch norm fold (gamma / sqrt(var + eps) = 1)");
}

/* ---- sequence ops (Qwen3-TTS codec transformer) --------------------------------------------- */

static void check_seq_ops(void)
{
    enum { R = 3, D = 64, RH = 5, H = 2, HD = 8 };
    pn_vbuf x = buf_rand(R * D, 41), w = buf_rand(D, 42), y = buf_zero(R * D);
    double want[R * D];

    OPS->act(PN_VOC_ACT_SILU, 0.0f, 4, &x, &y);
    CHECK(fabs(y.ptr[2] - x.ptr[2] / (1.0 + exp(-x.ptr[2]))) < 1e-6, "silu");
    float c[3] = { -2.0f, 0.3f, 2.0f };
    pn_vbuf cb = { c, 3 };
    OPS->act(PN_VOC_ACT_CLAMP, 1.0f, 3, &cb, &cb);
    CHECK(c[0] == -1.0f && c[1] == 0.3f && c[2] == 1.0f, "clamp +-1");

    for (int r = 0; r < R; r++) {
        double ss = 0.0;
        for (int i = 0; i < D; i++)
            ss += (double)x.ptr[r * D + i] * x.ptr[r * D + i];
        for (int i = 0; i < D; i++)
            want[r * D + i] = w.ptr[i] * x.ptr[r * D + i] / sqrt(ss / D + 1e-5);
    }
    OPS->rms_norm(R, D, 1e-5f, &x, &w, &y);
    double err = rel_err(y.ptr, want, R * D);
    CHECK(err < 1e-6, "rms norm rel err %.3g", err);

    pn_vbuf q = buf_rand(RH * H * HD, 43);
    double rq[RH * H * HD];
    for (int r = 0; r < RH; r++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < HD / 2; i++) {
                const float *v = q.ptr + (r * H + h) * HD;
                double a = (3 + r) * pow(10000.0, -2.0 * i / HD), x1 = v[i], x2 = v[i + HD / 2];
                rq[(r * H + h) * HD + i] = x1 * cos(a) - x2 * sin(a);
                rq[(r * H + h) * HD + i + HD / 2] = x2 * cos(a) + x1 * sin(a);
            }
    OPS->rope_neox(RH, H, HD, 3, 10000.0f, &q);
    err = rel_err(q.ptr, rq, RH * H * HD);
    CHECK(err < 1e-5, "rope neox (pos 3..7, 2 heads) rel err %.3g", err);
    pn_vbuf q0 = buf_rand(H * HD, 44);
    float keep = q0.ptr[5];
    OPS->rope_neox(1, H, HD, 0, 1e6f, &q0);
    CHECK(q0.ptr[5] == keep, "rope at position 0 is the identity");

    pn_vbuf tab = buf_rand(4 * D, 45), g = buf_zero(2 * D);
    int ids[2] = { 3, 1 };
    OPS->gather_rows(2, D, &tab, ids, 0, &g);
    CHECK(g.ptr[0] == tab.ptr[3 * D] && g.ptr[D + 7] == tab.ptr[D + 7], "gather rows");
    OPS->gather_rows(2, D, &tab, ids, 1, &g);
    CHECK(g.ptr[D + 7] == 2.0f * tab.ptr[D + 7], "gather rows, accumulate");
    OPS->release(&x);
    OPS->release(&w);
    OPS->release(&y);
    OPS->release(&q);
    OPS->release(&q0);
    OPS->release(&tab);
    OPS->release(&g);
}

int main(void)
{
    OPS = pn_voc_ops_cpu();
    CHECK(strcmp(OPS->name, "cpu") == 0, "cpu table");
    check_conv1d("kokoro text conv k5 same", (pn_voc_conv1d){ .batch = 1, .c_in = 16, .t_in = 33, .c_out = 16, .kernel = 5, .pad_left = 2, .t_out = 33 });
    check_conv1d("dilated k3 d5 batch 2", (pn_voc_conv1d){ .batch = 2, .c_in = 8, .t_in = 60, .c_out = 6, .kernel = 3, .dilation = 5, .pad_left = 5, .t_out = 60 });
    check_conv1d("strided k4 s2 causal", (pn_voc_conv1d){ .batch = 1, .c_in = 4, .t_in = 41, .c_out = 7, .kernel = 4, .stride = 2, .pad_left = 3, .t_out = 21 });
    check_conv1d("depthwise k31 (FSMN)", (pn_voc_conv1d){ .batch = 1, .c_in = 12, .t_in = 50, .c_out = 12, .kernel = 31, .groups = 12, .pad_left = 15, .t_out = 50 });
    check_conv1d("noise_convs k12 s6", (pn_voc_conv1d){ .batch = 1, .c_in = 22, .t_in = 241, .c_out = 9, .kernel = 12, .stride = 6, .pad_left = 3, .t_out = 40 });
    check_conv1d("long k7 4097", (pn_voc_conv1d){ .batch = 1, .c_in = 3, .t_in = 4097, .c_out = 5, .kernel = 7, .pad_left = 3, .t_out = 4097 });
    /* the stride-1 shifted-GEMM path (cin x cout >= 64): across time tiles, dilated, valid (t_out < t_in) */
    check_conv1d("gemm k7 d3 4500 tiles", (pn_voc_conv1d){ .batch = 1, .c_in = 12, .t_in = 4500, .c_out = 10, .kernel = 7, .dilation = 3, .pad_left = 9, .t_out = 4500 });
    check_conv1d("gemm k5 valid", (pn_voc_conv1d){ .batch = 2, .c_in = 8, .t_in = 100, .c_out = 9, .kernel = 5, .t_out = 96 });
    check_conv_t1d("ups k20 s10 p5", 16, 8, 30, 20, 10, 5, 0, 1);
    check_conv_t1d("ups k12 s6 p3", 8, 4, 31, 12, 6, 3, 0, 1);
    check_conv_t1d("depthwise k3 s2 p1 op1", 10, 10, 25, 3, 2, 1, 1, 10);
    /* the GEMM + scatter path (cin x cout >= 64): across input tiles, output padding */
    check_conv_t1d("gemm k12 s6 p3 1100 tiles", 16, 8, 1100, 12, 6, 3, 0, 1);
    check_conv_t1d("gemm k3 s2 p1 op1", 16, 8, 40, 3, 2, 1, 1, 1);
    check_conv2d();
    check_linear();
    check_elementwise();
    check_norms();
    check_lstm(0);
    check_lstm(1);
    check_attn();
    check_resampling();
    check_sinegen(PN_VOC_SINEGEN_KOKORO);
    check_sinegen(PN_VOC_SINEGEN_HIFT);
    check_istft_head();
    check_folds();
    check_seq_ops();
    return check_report("test_vocoder_ops");
}
