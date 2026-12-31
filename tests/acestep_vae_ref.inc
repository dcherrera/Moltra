/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The plain double-precision Oobleck decoder reference for test_acestep_vae.c (OobleckDecoder.forward), channel-first
 * [C][t] arrays, one loop per formula, sharing no code with src/.
 */

/* y = x + sin^2(e^a x) / (e^b + 1e-9), per channel */
static void ref_snake(double *x, int c, int t, const double *a, const double *b)
{
    for (int i = 0; i < c; i++)
        for (int j = 0; j < t; j++) {
            const double s = sin(exp(a[i]) * x[i * t + j]);
            x[i * t + j] += s * s / (exp(b[i]) + 1e-9);
        }
}

/* "same" conv, kernel k, dilation d, zero padding (k - 1) / 2 * d; w [co][ci][k] */
static void ref_conv(const double *x, int ci, int t, const double *w, const double *bias, int co, int k, int d,
                     double *y)
{
    const int pad = (k - 1) / 2 * d;
    for (int o = 0; o < co; o++)
        for (int j = 0; j < t; j++) {
            double a = bias ? bias[o] : 0;
            for (int i = 0; i < ci; i++)
                for (int q = 0; q < k; q++) {
                    const int s = j + q * d - pad;
                    if (s >= 0 && s < t)
                        a += w[(o * ci + i) * k + q] * x[i * t + s];
                }
            y[o * t + j] = a;
        }
}

/* ConvTranspose1d stride s, kernel 2s, padding s/2: out[n*s + q - s/2] += w[ci][co][q] x[ci][n]; w [ci][co][2s] */
static void ref_convt(const double *x, int ci, int t, const double *w, const double *bias, int co, int s, double *y)
{
    const int k = 2 * s, tout = t * s;
    for (int o = 0; o < co; o++)
        for (int j = 0; j < tout; j++)
            y[o * tout + j] = bias[o];
    for (int i = 0; i < ci; i++)
        for (int o = 0; o < co; o++)
            for (int n = 0; n < t; n++)
                for (int q = 0; q < k; q++) {
                    const int j = n * s + q - s / 2;
                    if (j >= 0 && j < tout)
                        y[o * tout + j] += w[(i * co + o) * k + q] * x[i * t + n];
                }
}

static void ref_decode(const float *latent, int T, double *audio)
{
    const size_t cap = (size_t)16 * T * 8;
    double *x = calloc(cap, sizeof(double)), *y = calloc(cap, sizeof(double)), *z = calloc(cap, sizeof(double));
    double *in = malloc(sizeof(double) * LAT * T);
    for (int c = 0; c < LAT; c++)
        for (int i = 0; i < T; i++)
            in[c * T + i] = latent[i * LAT + c];
    ref_conv(in, LAT, T, V("decoder.conv1.weight", 0, 0), V("decoder.conv1.bias", 0, 0), CIN[0], 7, 1, x);
    int t = T;
    for (int b = 0; b < NB; b++) {
        ref_snake(x, CIN[b], t, V("decoder.block.%d.snake1.alpha", b, 0), V("decoder.block.%d.snake1.beta", b, 0));
        ref_convt(x, CIN[b], t, V("decoder.block.%d.conv_t1.weight", b, 0), V("decoder.block.%d.conv_t1.bias", b, 0),
                  COUT[b], STR[b], y);
        t *= STR[b];
        memcpy(x, y, sizeof(double) * COUT[b] * t);
        const int dil[3] = { 1, 3, 9 };
        for (int r = 1; r <= 3; r++) {
            memcpy(y, x, sizeof(double) * COUT[b] * t);
            ref_snake(y, COUT[b], t, V("decoder.block.%d.res_unit%d.snake1.alpha", b, r),
                      V("decoder.block.%d.res_unit%d.snake1.beta", b, r));
            ref_conv(y, COUT[b], t, V("decoder.block.%d.res_unit%d.conv1.weight", b, r),
                     V("decoder.block.%d.res_unit%d.conv1.bias", b, r), COUT[b], 7, dil[r - 1], z);
            ref_snake(z, COUT[b], t, V("decoder.block.%d.res_unit%d.snake2.alpha", b, r),
                      V("decoder.block.%d.res_unit%d.snake2.beta", b, r));
            ref_conv(z, COUT[b], t, V("decoder.block.%d.res_unit%d.conv2.weight", b, r),
                     V("decoder.block.%d.res_unit%d.conv2.bias", b, r), COUT[b], 1, 1, y);
            for (int i = 0; i < COUT[b] * t; i++)
                x[i] += y[i];
        }
    }
    ref_snake(x, DC, t, V("decoder.snake1.alpha", 0, 0), V("decoder.snake1.beta", 0, 0));
    ref_conv(x, DC, t, V("decoder.conv2.weight", 0, 0), NULL, AUD, 7, 1, audio);
    free(x);
    free(y);
    free(z);
    free(in);
}

/* Conv1d stride s, kernel k, zero padding p: y[o][j] = b[o] + sum w[o][i][q] x[i][j*s + q - p]; returns the length */
static int ref_sconv(const double *x, int ci, int t, const double *w, const double *bias, int co, int k, int s, int p,
                     double *y)
{
    const int tout = (t + 2 * p - k) / s + 1;
    for (int o = 0; o < co; o++)
        for (int j = 0; j < tout; j++) {
            double a = bias[o];
            for (int i = 0; i < ci; i++)
                for (int q = 0; q < k; q++) {
                    const int src = j * s + q - p;
                    if (src >= 0 && src < t)
                        a += w[(o * ci + i) * k + q] * x[i * t + src];
                }
            y[o * tout + j] = a;
        }
    return tout;
}

/* OobleckEncoder.forward on planar audio[AUD][n]; the mean half of conv2 into latent[T][LAT]; returns T */
static int ref_encode(const float *audio, int n, double *latent)
{
    const size_t cap = (size_t)16 * n + 64;
    double *x = calloc(cap, sizeof(double)), *y = calloc(cap, sizeof(double)), *z = calloc(cap, sizeof(double));
    double *in = malloc(sizeof(double) * AUD * n);
    for (int i = 0; i < AUD * n; i++)
        in[i] = audio[i];
    ref_conv(in, AUD, n, V("encoder.conv1.weight", 0, 0), V("encoder.conv1.bias", 0, 0), ECIN[0], 7, 1, x);
    int t = n;
    const int dil[3] = { 1, 3, 9 };
    for (int b = 0; b < NB; b++) {
        const int C = ECIN[b];
        for (int r = 1; r <= 3; r++) {
            memcpy(y, x, sizeof(double) * C * t);
            ref_snake(y, C, t, V("encoder.block.%d.res_unit%d.snake1.alpha", b, r),
                      V("encoder.block.%d.res_unit%d.snake1.beta", b, r));
            ref_conv(y, C, t, V("encoder.block.%d.res_unit%d.conv1.weight", b, r),
                     V("encoder.block.%d.res_unit%d.conv1.bias", b, r), C, 7, dil[r - 1], z);
            ref_snake(z, C, t, V("encoder.block.%d.res_unit%d.snake2.alpha", b, r),
                      V("encoder.block.%d.res_unit%d.snake2.beta", b, r));
            ref_conv(z, C, t, V("encoder.block.%d.res_unit%d.conv2.weight", b, r),
                     V("encoder.block.%d.res_unit%d.conv2.bias", b, r), C, 1, 1, y);
            for (int i = 0; i < C * t; i++)
                x[i] += y[i];
        }
        ref_snake(x, C, t, V("encoder.block.%d.snake1.alpha", b, 0), V("encoder.block.%d.snake1.beta", b, 0));
        t = ref_sconv(x, C, t, V("encoder.block.%d.conv1.weight", b, 0), V("encoder.block.%d.conv1.bias", b, 0),
                      ECOUT[b], 2 * RATIO[b], RATIO[b], (RATIO[b] + 1) / 2, y);
        memcpy(x, y, sizeof(double) * ECOUT[b] * t);
    }
    ref_snake(x, ECOUT[NB - 1], t, V("encoder.snake1.alpha", 0, 0), V("encoder.snake1.beta", 0, 0));
    ref_conv(x, ECOUT[NB - 1], t, V("encoder.conv2.weight", 0, 0), V("encoder.conv2.bias", 0, 0), 2 * LAT, 3, 1, y);
    for (int j = 0; j < t; j++)
        for (int c = 0; c < LAT; c++)
            latent[j * LAT + c] = y[c * t + j];
    free(x), free(y), free(z), free(in);
    return t;
}
