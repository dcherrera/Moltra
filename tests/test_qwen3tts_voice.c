/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3tts_voice.c
 * @brief  The Qwen3-TTS speaker encoder: the log-mel against a direct DFT in double (reflect pad, periodic Hann,
 *         not centred, +1e-9 magnitude, log floor), and ECAPA on a tiny random encoder against a naive double
 *         reference written here (reflect "same" TDNNs, Res2Net chaining, SE, MFA, attentive statistics, fc).
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/models/qwen3tts_voice.h"

#include <stdlib.h>
#include <string.h>

#include "../src/audio/mel_fb.h"
#include "audio_check.h"

static const pn_voc_ops *OPS;
static uint64_t SEED = 11;

/* ---- mel ----------------------------------------------------------------------------------- */

static void check_mel(void)
{
    enum { N = 3000, NFFT = 1024, HOP = 256, PAD = 384, NF = NFFT / 2 + 1 };
    static float wav[N], fb[128 * NF];
    const size_t frames = pn_q3tts_spk_mel_frames(N);
    float *mel = malloc(sizeof(float) * 128 * frames);
    double worst = 0.0;

    for (int i = 0; i < N; i++)
        wav[i] = 0.4f * sinf(0.03f * i) + 0.2f * check_rand_f(&SEED);
    CHECK(frames == 11, "frames %zu", frames);
    CHECK(pn_q3tts_spk_mel(wav, N, mel) == 0, "mel");
    pn_mel_filterbank(fb, 128, NFFT, 24000.0, 0.0, 12000.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY);
    for (size_t t = 0; t < frames; t += 5) {
        static double mag[NF];
        for (int k = 0; k < NF; k++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < NFFT; j++) {
                long i = (long)(t * HOP + j) - PAD;
                double x = i < 0 ? wav[-i] : i >= N ? wav[2 * N - 2 - i] : wav[i];
                double w = 0.5 - 0.5 * cos(2.0 * M_PI * j / NFFT);
                re += x * w * cos(2.0 * M_PI * k * j / NFFT);
                im -= x * w * sin(2.0 * M_PI * k * j / NFFT);
            }
            mag[k] = sqrt(re * re + im * im + 1e-9);
        }
        for (int m = 0; m < 128; m++) {
            double s = 0.0;
            for (int k = 0; k < NF; k++)
                s += fb[m * NF + k] * mag[k];
            double want = log(s > 1e-5 ? s : 1e-5), d = fabs(mel[m * frames + t] - want);
            worst = d > worst ? d : worst;
        }
    }
    CHECK(worst < 2e-4, "log-mel vs direct DFT, max |d| %.3g", worst);
    free(mel);
}

/* ---- ECAPA ---------------------------------------------------------------------------------- */

enum { NM = 6, C = 16, CS = C / Q3V_SCALE, SE = 4, MF = 3 * C, ATT = 5, DIM = 7, K0 = 5, T = 13 };

static pn_vbuf rnd(size_t n, float scale)
{
    pn_vbuf b;
    OPS->alloc(&b, n);
    for (size_t i = 0; i < n; i++)
        b.ptr[i] = scale * check_rand_f(&SEED);
    return b;
}

static q3v_conv cv(int out, int in, int k)
{
    return (q3v_conv){ rnd((size_t)out * in * k, 0.4f), rnd((size_t)out, 0.1f) };
}

static void build(pn_q3tts_spk *s)
{
    static const int dil[Q3V_SE_BLOCKS] = { 2, 3, 4 };
    *s = (pn_q3tts_spk){ .n_mels = NM, .channels = C, .se_channels = SE, .mfa_channels = MF, .att_channels = ATT,
                         .dim = DIM, .k0 = K0 };
    s->b0 = cv(C, NM, K0);
    for (int b = 0; b < Q3V_SE_BLOCKS; b++) {
        q3v_se_block *B = &s->blk[b];
        B->kernel = 3;
        B->dilation = dil[b];
        B->tdnn1 = cv(C, C, 1);
        B->tdnn2 = cv(C, C, 1);
        for (int i = 0; i < Q3V_SCALE - 1; i++)
            B->res[i] = cv(CS, CS, 3);
        B->se1 = cv(SE, C, 1);
        B->se2 = cv(C, SE, 1);
    }
    s->mfa = cv(MF, 3 * C, 1);
    s->asp_tdnn = cv(ATT, 3 * MF, 1);
    s->asp_conv = cv(MF, ATT, 1);
    s->fc = cv(DIM, 2 * MF, 1);
}

/* y[o][t] = relu?(b[o] + sum_i,j w[o][i][j] x[i][reflect(t + j*d - p)]) in double. */
static void ref_conv(const q3v_conv *c, const double *x, int cin, int cout, int k, int d, int relu, double *y)
{
    int p = d * (k - 1) / 2;
    for (int o = 0; o < cout; o++)
        for (int t = 0; t < T; t++) {
            double s = c->b.ptr[o];
            for (int i = 0; i < cin; i++)
                for (int j = 0; j < k; j++) {
                    int u = t + j * d - p;
                    u = u < 0 ? -u : u >= T ? 2 * T - 2 - u : u;
                    s += (double)c->w.ptr[((size_t)o * cin + i) * k + j] * x[i * T + u];
                }
            y[o * T + t] = relu && s < 0 ? 0 : s;
        }
}

static void ref_stats(const double *x, const double *w, int c, double *mean, double *std)
{
    for (int i = 0; i < c; i++) {
        double m = 0, v = 0;
        for (int t = 0; t < T; t++)
            m += w[i * T + t] * x[i * T + t];
        for (int t = 0; t < T; t++)
            v += w[i * T + t] * (x[i * T + t] - m) * (x[i * T + t] - m);
        mean[i] = m;
        std[i] = sqrt(v > 1e-12 ? v : 1e-12);
    }
}

static void ref_embed(const pn_q3tts_spk *s, const float *mel, double *out)
{
    static double x[NM * T], a[C * T], cat[3 * C * T], h[C * T], r[C * T], m[MF * T], w[MF * T], ac[3 * MF * T];
    static double at[ATT * T], pooled[2 * MF];
    for (int i = 0; i < NM * T; i++)
        x[i] = mel[i];
    ref_conv(&s->b0, x, NM, C, K0, 1, 1, a);
    for (int b = 0; b < Q3V_SE_BLOCKS; b++) {
        const q3v_se_block *B = &s->blk[b];
        const double *in = b == 0 ? a : cat + (b - 1) * C * T;
        double *y = cat + b * C * T, mean[C], e[SE];
        ref_conv(&B->tdnn1, in, C, C, 1, 1, 1, h);
        memcpy(r, h, sizeof(double) * CS * T);
        for (int i = 1; i < Q3V_SCALE; i++) {
            static double part[CS * T];
            for (int j = 0; j < CS * T; j++)
                part[j] = h[i * CS * T + j] + (i >= 2 ? r[(i - 1) * CS * T + j] : 0.0);
            ref_conv(&B->res[i - 1], part, CS, CS, 3, B->dilation, 1, r + i * CS * T);
        }
        ref_conv(&B->tdnn2, r, C, C, 1, 1, 1, h);
        for (int c = 0; c < C; c++) {
            mean[c] = 0;
            for (int t = 0; t < T; t++)
                mean[c] += h[c * T + t] / T;
        }
        for (int o = 0; o < SE; o++) {
            double v = B->se1.b.ptr[o];
            for (int c = 0; c < C; c++)
                v += B->se1.w.ptr[o * C + c] * mean[c];
            e[o] = v > 0 ? v : 0;
        }
        for (int c = 0; c < C; c++) {
            double v = B->se2.b.ptr[c];
            for (int o = 0; o < SE; o++)
                v += B->se2.w.ptr[c * SE + o] * e[o];
            double g = 1.0 / (1.0 + exp(-v));
            for (int t = 0; t < T; t++)
                y[c * T + t] = h[c * T + t] * g + in[c * T + t];
        }
    }
    ref_conv(&s->mfa, cat, 3 * C, MF, 1, 1, 1, m);
    for (int i = 0; i < MF * T; i++)
        w[i] = 1.0 / T;
    ref_stats(m, w, MF, pooled, pooled + MF);
    memcpy(ac, m, sizeof(double) * MF * T);
    for (int i = 0; i < MF; i++)
        for (int t = 0; t < T; t++) {
            ac[(MF + i) * T + t] = pooled[i];
            ac[(2 * MF + i) * T + t] = pooled[MF + i];
        }
    ref_conv(&s->asp_tdnn, ac, 3 * MF, ATT, 1, 1, 1, at);
    for (int i = 0; i < ATT * T; i++)
        at[i] = tanh(at[i]);
    ref_conv(&s->asp_conv, at, ATT, MF, 1, 1, 0, w);
    for (int i = 0; i < MF; i++) {
        double mx = w[i * T], sum = 0;
        for (int t = 1; t < T; t++)
            mx = w[i * T + t] > mx ? w[i * T + t] : mx;
        for (int t = 0; t < T; t++)
            sum += (w[i * T + t] = exp(w[i * T + t] - mx));
        for (int t = 0; t < T; t++)
            w[i * T + t] /= sum;
    }
    ref_stats(m, w, MF, pooled, pooled + MF);
    for (int o = 0; o < DIM; o++) {
        double v = s->fc.b.ptr[o];
        for (int i = 0; i < 2 * MF; i++)
            v += s->fc.w.ptr[o * 2 * MF + i] * pooled[i];
        out[o] = v;
    }
}

static void check_ecapa(void)
{
    pn_q3tts_spk s;
    float mel[NM * T], got[DIM];
    double want[DIM];

    build(&s);
    for (int i = 0; i < NM * T; i++)
        mel[i] = check_rand_f(&SEED);
    CHECK(pn_q3tts_spk_embed(OPS, &s, mel, T, got) == 0, "embed");
    ref_embed(&s, mel, want);
    double worst = 0.0, peak = 1e-12;
    for (int i = 0; i < DIM; i++) {
        peak = fabs(want[i]) > peak ? fabs(want[i]) : peak;
        worst = fabs(got[i] - want[i]) > worst ? fabs(got[i] - want[i]) : worst;
    }
    CHECK(worst / peak < 1e-4, "x-vector vs the double reference, rel err %.3g", worst / peak);
    CHECK(pn_q3tts_spk_embed(OPS, &s, mel, 0, got) != 0, "no frames refused");
}

int main(void)
{
    OPS = pn_voc_ops_cpu();
    check_mel();
    check_ecapa();
    return check_report("test_qwen3tts_voice");
}
