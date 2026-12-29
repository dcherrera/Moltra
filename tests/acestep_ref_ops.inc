/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Plain double-precision building blocks of the ACE-Step test references (linear, SiLU, RMSNorm, per-head norm +
 * NEOX RoPE, GQA attention with a +-window), sharing no code with src/. Needs NH, NKV, HD defined.
 */

/* y[rows][out] = x[rows][in] W[out][in]^T (+ b) */
static void ref_linear(const double *x, int rows, int in, const double *w, const double *b, int out, double *y)
{
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < out; o++) {
            double a = b ? b[o] : 0;
            for (int i = 0; i < in; i++)
                a += x[r * in + i] * w[o * in + i];
            y[r * out + o] = a;
        }
}

static double silu(double v)
{
    return v / (1 + exp(-v));
}

static void ref_rms(double *x, int rows, int d, const double *g)
{
    for (int r = 0; r < rows; r++) {
        double s = 0;
        for (int i = 0; i < d; i++)
            s += x[r * d + i] * x[r * d + i];
        const double k = 1 / sqrt(s / d + 1e-6);
        for (int i = 0; i < d; i++)
            x[r * d + i] *= k * g[i];
    }
}

/* Per-head RMSNorm, then NEOX RoPE at position = row (rope on/off). x is [rows][heads][HD]. */
static void ref_heads(double *x, int rows, int heads, const double *g, int rope)
{
    for (int r = 0; r < rows; r++)
        for (int h = 0; h < heads; h++) {
            double *v = x + (r * heads + h) * HD;
            ref_rms(v, 1, HD, g);
            if (!rope)
                continue;
            for (int i = 0; i < HD / 2; i++) {
                const double ang = r * pow(1e6, -2.0 * i / HD), a = v[i], b = v[i + HD / 2];
                v[i] = a * cos(ang) - b * sin(ang);
                v[i + HD / 2] = b * cos(ang) + a * sin(ang);
            }
        }
}

/* out[rq][NH*HD] = softmax(q k^T / sqrt(HD)) v, kv head = h / (NH / NKV), keys beyond +-win masked (win < 0: none). */
static void ref_attn(const double *q, int rq, const double *k, const double *v, int rk, int win, double *out)
{
    for (int i = 0; i < rq; i++)
        for (int h = 0; h < NH; h++) {
            const int g = h / (NH / NKV);
            double sc[64], mx = -1e300, sum = 0;
            for (int j = 0; j < rk; j++) {
                double d = 0;
                for (int e = 0; e < HD; e++)
                    d += q[(i * NH + h) * HD + e] * k[(j * NKV + g) * HD + e];
                sc[j] = (win >= 0 && abs(i - j) > win) ? -1e300 : d / sqrt((double)HD);
                mx = fmax(mx, sc[j]);
            }
            for (int j = 0; j < rk; j++)
                sum += (sc[j] = sc[j] <= -1e299 ? 0 : exp(sc[j] - mx));
            for (int e = 0; e < HD; e++) {
                double a = 0;
                for (int j = 0; j < rk; j++)
                    a += sc[j] / sum * v[(j * NKV + g) * HD + e];
                out[(i * NH + h) * HD + e] = a;
            }
        }
}

