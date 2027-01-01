/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   flac_enc.c
 * @brief  FLAC encoder written from the format specification (RFC 9639): fixed 4096-sample
 *         blocks, independent channels, per subframe the cheapest of constant, verbatim,
 *         fixed orders 0-4 and quantised LPC orders 1-8 (Tukey(0.5) window, Levinson-Durbin),
 *         partitioned Rice residuals (4- or 5-bit parameters), CRC-8 / CRC-16, STREAMINFO MD5.
 *
 * @status None
 * @issues - No stereo decorrelation (left/side, mid/side): stereo files are ~10-20 % larger
 *           than the reference encoder's; the streams are valid either way.
 * @todo   None
 */
#include "audio_encode.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "md5.h"

#define FLAC_BLOCK 4096
#define FLAC_MAX_LPC 8
#define FLAC_MAX_FIXED 4
#define FLAC_MAX_PARTITION_ORDER 8
#define FLAC_STREAMINFO_AT 8        /* "fLaC" + 4-byte metadata block header */
#define FLAC_RESIDUAL_LIMIT (1LL << 30)

struct pn_flac_encoder {
    int channels, rate, bits;
    int32_t *block[2];
    size_t fill;
    uint64_t total_samples;
    uint32_t frame_number;
    uint32_t min_frame_bytes, max_frame_bytes;
    pn_md5 md5;
};

/* ---- bit writer -------------------------------------------------------------------------- */

typedef struct {
    uint8_t *data;
    size_t len, cap;
    uint64_t acc;
    int acc_bits;
    int oom;
} bitw;

static void bw_byte(bitw *w, uint8_t b)
{
    if (w->len == w->cap) {
        size_t cap = w->cap ? w->cap * 2 : 4096;
        uint8_t *d = realloc(w->data, cap);

        if (!d) {
            w->oom = 1;
            return;
        }
        w->data = d;
        w->cap = cap;
    }
    w->data[w->len++] = b;
}

static void bw_put(bitw *w, uint32_t value, int n)
{
    if (n == 0)
        return;
    w->acc = (w->acc << n) | ((uint64_t)value & ((n == 32) ? 0xFFFFFFFFull : ((1ull << n) - 1)));
    w->acc_bits += n;
    while (w->acc_bits >= 8) {
        w->acc_bits -= 8;
        bw_byte(w, (uint8_t)(w->acc >> w->acc_bits));
    }
}

static void bw_signed(bitw *w, int64_t value, int n)
{
    bw_put(w, (uint32_t)(value & ((n == 32) ? 0xFFFFFFFFll : ((1ll << n) - 1))), n);
}

static void bw_unary_zeros(bitw *w, uint32_t q)
{
    while (q >= 24) {
        bw_put(w, 0, 24);
        q -= 24;
    }
    bw_put(w, 1, (int)q + 1);
}

static void bw_align(bitw *w)
{
    if (w->acc_bits)
        bw_put(w, 0, 8 - w->acc_bits);
}

/* ---- CRCs -------------------------------------------------------------------------------- */

static uint8_t crc8(const uint8_t *p, size_t n)
{
    uint8_t crc = 0;

    for (size_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++)
            crc = (uint8_t)((crc & 0x80) ? (crc << 1) ^ 0x07 : crc << 1);
    }
    return crc;
}

static uint16_t crc16(const uint8_t *p, size_t n)
{
    uint16_t crc = 0;

    for (size_t i = 0; i < n; i++) {
        crc ^= (uint16_t)(p[i] << 8);
        for (int b = 0; b < 8; b++)
            crc = (uint16_t)((crc & 0x8000) ? (crc << 1) ^ 0x8005 : crc << 1);
    }
    return crc;
}

/* ---- Rice residual ----------------------------------------------------------------------- */

static uint32_t zigzag(int64_t r)
{
    return (uint32_t)(r >= 0 ? 2 * r : -2 * r - 1);
}

/* Best parameter for one partition and its bit cost (excluding the parameter field). */
static int rice_best(const int32_t *res, size_t n, int max_param, uint64_t *bits_out)
{
    uint64_t sum = 0, best_bits = UINT64_MAX;
    int best = 0, guess = 0;

    for (size_t i = 0; i < n; i++)
        sum += zigzag(res[i]);
    while (guess < max_param && (n << (guess + 1)) < sum)
        guess++;
    for (int k = guess > 0 ? guess - 1 : 0; k <= guess + 1 && k <= max_param; k++) {
        uint64_t bits = (uint64_t)n * (uint64_t)(k + 1);

        for (size_t i = 0; i < n; i++)
            bits += zigzag(res[i]) >> k;
        if (bits < best_bits) {
            best_bits = bits;
            best = k;
        }
    }
    *bits_out = best_bits;
    return best;
}

typedef struct {
    int method;       /* 0: 4-bit params, 1: 5-bit */
    int order;        /* partition order */
    int params[1 << FLAC_MAX_PARTITION_ORDER];
    uint64_t bits;    /* total including the method / order / parameter fields */
} rice_plan;

static void rice_choose(const int32_t *res, size_t block, int pred_order, rice_plan *plan)
{
    plan->bits = UINT64_MAX;
    for (int order = 0; order <= FLAC_MAX_PARTITION_ORDER; order++) {
        size_t parts = (size_t)1 << order, part_len = block >> order;
        int params[1 << FLAC_MAX_PARTITION_ORDER], method = 0;
        uint64_t total = 6;
        size_t pos = 0;

        if ((block % parts) != 0 || part_len <= (size_t)pred_order)
            break;
        for (size_t p = 0; p < parts; p++) {
            size_t n = part_len - (p == 0 ? (size_t)pred_order : 0);
            uint64_t bits;

            params[p] = rice_best(res + pos, n, 30, &bits);
            if (params[p] > 14)
                method = 1;
            total += bits;
            pos += n;
        }
        total += parts * (method ? 5u : 4u);
        if (total < plan->bits) {
            plan->bits = total;
            plan->order = order;
            plan->method = method;
            memcpy(plan->params, params, sizeof(int) * parts);
        }
    }
}

static void rice_write(bitw *w, const int32_t *res, size_t block, int pred_order,
                       const rice_plan *plan)
{
    size_t parts = (size_t)1 << plan->order, part_len = block >> plan->order, pos = 0;

    bw_put(w, (uint32_t)plan->method, 2);
    bw_put(w, (uint32_t)plan->order, 4);
    for (size_t p = 0; p < parts; p++) {
        size_t n = part_len - (p == 0 ? (size_t)pred_order : 0);
        int k = plan->params[p];

        bw_put(w, (uint32_t)k, plan->method ? 5 : 4);
        for (size_t i = 0; i < n; i++) {
            uint32_t u = zigzag(res[pos + i]);

            bw_unary_zeros(w, u >> k);
            if (k)
                bw_put(w, u & ((1u << k) - 1), k);
        }
        pos += n;
    }
}

/* ---- predictors -------------------------------------------------------------------------- */

static int fixed_residual(const int32_t *x, size_t n, int order, int32_t *res)
{
    for (size_t i = (size_t)order; i < n; i++) {
        int64_t r;

        switch (order) {
        case 0: r = x[i]; break;
        case 1: r = (int64_t)x[i] - x[i - 1]; break;
        case 2: r = (int64_t)x[i] - 2LL * x[i - 1] + x[i - 2]; break;
        case 3: r = (int64_t)x[i] - 3LL * x[i - 1] + 3LL * x[i - 2] - x[i - 3]; break;
        default: r = (int64_t)x[i] - 4LL * x[i - 1] + 6LL * x[i - 2] - 4LL * x[i - 3] + x[i - 4]; break;
        }
        if (r >= FLAC_RESIDUAL_LIMIT || r <= -FLAC_RESIDUAL_LIMIT)
            return -1;
        res[i - (size_t)order] = (int32_t)r;
    }
    return 0;
}

/* Levinson-Durbin on autocorrelation r[0..max]: coeffs[k][0..k] for each order k + 1. */
static int lpc_coefficients(const double *r, int max_order, double coeffs[][FLAC_MAX_LPC])
{
    double err = r[0], c[FLAC_MAX_LPC] = { 0 }; /* x[n] ~ sum_j c[j] * x[n - 1 - j] */

    if (err <= 0.0)
        return 0;
    for (int i = 0; i < max_order; i++) {
        double acc = r[i + 1], k, prev[FLAC_MAX_LPC];

        for (int j = 0; j < i; j++)
            acc -= c[j] * r[i - j];
        k = acc / err;
        memcpy(prev, c, sizeof(prev));
        c[i] = k;
        for (int j = 0; j < i; j++)
            c[j] = prev[j] - k * prev[i - 1 - j];
        err *= (1.0 - k * k);
        for (int j = 0; j <= i; j++)
            coeffs[i][j] = c[j];
        if (err <= 0.0)
            return i + 1;
    }
    return max_order;
}

static int lpc_quantize(const double *lp, int order, int precision, int32_t *qlp, int *shift_out)
{
    double cmax = 0.0, error = 0.0;
    int log2cmax, shift, qmax = (1 << (precision - 1)) - 1, qmin = -qmax - 1;

    for (int i = 0; i < order; i++)
        if (fabs(lp[i]) > cmax)
            cmax = fabs(lp[i]);
    if (cmax <= 0.0)
        return -1;
    frexp(cmax, &log2cmax);
    shift = precision - 1 - log2cmax;
    if (shift > 15)
        shift = 15;
    if (shift < 0)
        return -1;
    for (int i = 0; i < order; i++) {
        long q;

        error += lp[i] * (double)(1 << shift);
        q = lround(error);
        if (q > qmax)
            q = qmax;
        if (q < qmin)
            q = qmin;
        error -= (double)q;
        qlp[i] = (int32_t)q;
    }
    *shift_out = shift;
    return 0;
}

static int lpc_residual(const int32_t *x, size_t n, const int32_t *qlp, int order, int shift,
                        int32_t *res)
{
    for (size_t i = (size_t)order; i < n; i++) {
        int64_t sum = 0, r;

        for (int j = 0; j < order; j++)
            sum += (int64_t)qlp[j] * x[i - 1 - (size_t)j];
        r = (int64_t)x[i] - (sum >> shift);
        if (r >= FLAC_RESIDUAL_LIMIT || r <= -FLAC_RESIDUAL_LIMIT)
            return -1;
        res[i - (size_t)order] = (int32_t)r;
    }
    return 0;
}

/* ---- subframes --------------------------------------------------------------------------- */

typedef enum { SUB_CONSTANT, SUB_VERBATIM, SUB_FIXED, SUB_LPC } sub_kind;

typedef struct {
    sub_kind kind;
    int order, precision, shift;
    int32_t qlp[FLAC_MAX_LPC];
    rice_plan rice;
    uint64_t bits;
} sub_choice;

static void autocorrelate(const int32_t *x, size_t n, int max_lag, double *r)
{
    double *win = malloc(sizeof(double) * n);

    for (int lag = 0; lag <= max_lag; lag++)
        r[lag] = 0.0;
    if (!win)
        return;
    for (size_t i = 0; i < n; i++) {
        /* Tukey(0.5): cosine tapers over the first and last quarter. */
        double pos = (double)i / (double)(n > 1 ? n - 1 : 1), taper = 0.25;
        double w = 1.0;

        if (pos < taper)
            w = 0.5 - 0.5 * cos(M_PI * pos / taper);
        else if (pos > 1.0 - taper)
            w = 0.5 - 0.5 * cos(M_PI * (1.0 - pos) / taper);
        win[i] = x[i] * w;
    }
    for (int lag = 0; lag <= max_lag; lag++)
        for (size_t i = (size_t)lag; i < n; i++)
            r[lag] += win[i] * win[i - (size_t)lag];
    free(win);
}

static void consider(sub_choice *best, const sub_choice *cand)
{
    if (cand->bits < best->bits)
        *best = *cand;
}

static int flac_exhaustive;   /* pn_flac_set_search */

void pn_flac_set_search(int exhaustive) { flac_exhaustive = exhaustive != 0; }

/* A residual's Rice bits estimated in one pass (one parameter from its mean): enough to rank predictors. */
static uint64_t rice_estimate(const int32_t *res, size_t n)
{
    uint64_t sum = 0;
    int k = 0;
    for (size_t i = 0; i < n; i++)
        sum += zigzag(res[i]);
    while (k < 30 && ((uint64_t)n << (k + 1)) < sum)
        k++;
#if defined(PN_FLAC_RED) && PN_FLAC_RED == 2   /* red: every predictor looks free */
    return 0;
#endif
    return (uint64_t)n * (uint64_t)(k + 1) + (sum >> k) + 10;   /* + the method, order and parameter fields */
}

/* A candidate's residual bits: every partition order exactly (the exhaustive search), else the estimate (the
 * exact plan is made for the winner only). */
static uint64_t residual_bits(const int32_t *res, size_t n, int order, rice_plan *plan)
{
    if (!flac_exhaustive)
        return rice_estimate(res, n - (size_t)order);
    rice_choose(res, n, order, plan);
    return plan->bits;
}

static void choose_subframe(const int32_t *x, size_t n, int bits, int32_t *res, sub_choice *best)
{
    double r[FLAC_MAX_LPC + 1], coeffs[FLAC_MAX_LPC][FLAC_MAX_LPC];
    int precision = bits <= 16 ? 12 : 15, max_lpc, orders;
    sub_choice cand;
    size_t i;

    memset(best, 0, sizeof(*best));
    best->kind = SUB_VERBATIM;
    best->bits = (uint64_t)n * (uint64_t)bits;
    for (i = 1; i < n && x[i] == x[0]; i++)
        ;
    if (i == n) {
        best->kind = SUB_CONSTANT;
        best->bits = (uint64_t)bits;
        return;
    }
    const sub_choice verbatim = *best;
    for (int order = 0; order <= FLAC_MAX_FIXED && (size_t)order < n; order++) {
        memset(&cand, 0, sizeof(cand));
        if (fixed_residual(x, n, order, res) != 0)
            continue;
        cand.kind = SUB_FIXED;
        cand.order = order;
        cand.bits = (uint64_t)order * (uint64_t)bits + residual_bits(res, n, order, &cand.rice);
        consider(best, &cand);
    }
    max_lpc = n > FLAC_MAX_LPC ? FLAC_MAX_LPC : (int)n - 1;
    autocorrelate(x, n, max_lpc, r);
    orders = lpc_coefficients(r, max_lpc, coeffs);
    for (int order = 1; order <= orders; order++) {
        memset(&cand, 0, sizeof(cand));
        cand.kind = SUB_LPC;
        cand.order = order;
        cand.precision = precision;
        if (lpc_quantize(coeffs[order - 1], order, precision, cand.qlp, &cand.shift) != 0 ||
            lpc_residual(x, n, cand.qlp, order, cand.shift, res) != 0)
            continue;
        cand.bits = (uint64_t)order * (uint64_t)(bits + precision) + 9 + residual_bits(res, n, order, &cand.rice);
        consider(best, &cand);
    }
    if (flac_exhaustive || best->kind == SUB_VERBATIM)
        return;
    /* the estimate's winner: its residual again and its exact partition plan; verbatim when that is no smaller */
    if (best->kind == SUB_FIXED)
        fixed_residual(x, n, best->order, res);
    else
        lpc_residual(x, n, best->qlp, best->order, best->shift, res);
    rice_choose(res, n, best->order, &best->rice);
    const uint64_t head = best->kind == SUB_FIXED ? (uint64_t)best->order * (uint64_t)bits
                                                  : (uint64_t)best->order * (uint64_t)(bits + precision) + 9;
    best->bits = head + best->rice.bits;
    if (best->bits >= verbatim.bits)
        *best = verbatim;
}

static void write_subframe(bitw *w, const int32_t *x, size_t n, int bits, const sub_choice *c,
                           int32_t *res)
{
    bw_put(w, 0, 1);
    switch (c->kind) {
    case SUB_CONSTANT:
        bw_put(w, 0x00, 6);
        bw_put(w, 0, 1);
        bw_signed(w, x[0], bits);
        return;
    case SUB_VERBATIM:
        bw_put(w, 0x01, 6);
        bw_put(w, 0, 1);
        for (size_t i = 0; i < n; i++)
            bw_signed(w, x[i], bits);
        return;
    case SUB_FIXED:
        bw_put(w, 0x08 | (uint32_t)c->order, 6);
        bw_put(w, 0, 1);
        for (int i = 0; i < c->order; i++)
            bw_signed(w, x[i], bits);
        fixed_residual(x, n, c->order, res);
        break;
    case SUB_LPC:
        bw_put(w, 0x20 | (uint32_t)(c->order - 1), 6);
        bw_put(w, 0, 1);
        for (int i = 0; i < c->order; i++)
            bw_signed(w, x[i], bits);
        bw_put(w, (uint32_t)(c->precision - 1), 4);
        bw_signed(w, c->shift, 5);
        for (int i = 0; i < c->order; i++)
            bw_signed(w, c->qlp[i], c->precision);
        lpc_residual(x, n, c->qlp, c->order, c->shift, res);
        break;
    }
    rice_write(w, res, n, c->order, &c->rice);
}

/* ---- frames ------------------------------------------------------------------------------ */

static int block_size_code(size_t n, int *extra_bits)
{
    *extra_bits = 0;
    if (n == 192)
        return 1;
    for (int c = 2; c <= 5; c++)
        if (n == (size_t)576 << (c - 2))
            return c;
    for (int c = 8; c <= 15; c++)
        if (n == (size_t)256 << (c - 8))
            return c;
    *extra_bits = n <= 256 ? 8 : 16;
    return n <= 256 ? 6 : 7;
}

static int rate_code(int rate, int *extra_bits)
{
    static const int rates[] = { 0, 88200, 176400, 192000, 8000, 16000, 22050, 24000,
                                 32000, 44100, 48000, 96000 };

    *extra_bits = 0;
    for (int c = 1; c < 12; c++)
        if (rate == rates[c])
            return c;
    if (rate % 1000 == 0 && rate / 1000 <= 255) {
        *extra_bits = 8;
        return 12;
    }
    if (rate <= 65535) {
        *extra_bits = 16;
        return 13;
    }
    if (rate % 10 == 0 && rate / 10 <= 65535) {
        *extra_bits = 16;
        return 14;
    }
    return 0;
}

static void write_utf8_number(bitw *w, uint32_t v)
{
    if (v < 0x80) {
        bw_put(w, v, 8);
        return;
    }
    int bytes = v < 0x800 ? 2 : v < 0x10000 ? 3 : v < 0x200000 ? 4 : v < 0x4000000 ? 5 : 6;
    bw_put(w, ((0xFF00u >> bytes) & 0xFFu) | (v >> (6 * (bytes - 1))), 8);
    for (int i = bytes - 2; i >= 0; i--)
        bw_put(w, 0x80 | ((v >> (6 * i)) & 0x3F), 8);
}

static int flac_threads = 2;   /* pn_flac_set_threads */

void pn_flac_set_threads(int n) { flac_threads = n > 1 ? 2 : 1; }

typedef struct {
    const int32_t *x;
    size_t n;
    int bits;
    int32_t *res;
    sub_choice *best;
} choose_job;

static void *choose_run(void *arg)
{
    choose_job *j = arg;
    choose_subframe(j->x, j->n, j->bits, j->res, j->best);
    return NULL;
}

/* Each channel's subframe: a stereo frame searches its second channel on a thread while this one takes the
 * first (the same choices: each search reads only its own channel). */
static void choose_all(pn_flac_encoder *f, size_t n, int32_t *res, int32_t *res1, sub_choice *choice)
{
    pthread_t t;
#if defined(PN_FLAC_RED) && PN_FLAC_RED == 1   /* red: the thread searches the first channel */
    choose_job j = { f->block[0], n, f->bits, res1, &choice[1] };
#else
    choose_job j = { f->channels == 2 ? f->block[1] : NULL, n, f->bits, res1, &choice[1] };
#endif
    const int two = f->channels == 2 && flac_threads > 1 && res1 && pthread_create(&t, NULL, choose_run, &j) == 0;
    choose_subframe(f->block[0], n, f->bits, res, &choice[0]);
    if (two)
        pthread_join(t, NULL);
    for (int ch = two ? 2 : 1; ch < f->channels; ch++)
        choose_subframe(f->block[ch], n, f->bits, res, &choice[ch]);
}

static int encode_frame(pn_flac_encoder *f, size_t n, pn_bytes *out)
{
    bitw w = { 0 };
    int bs_extra, rate_extra, rc = 0;
    int bs_code = block_size_code(n, &bs_extra), sr_code = rate_code(f->rate, &rate_extra);
    int size_code = f->bits == 16 ? 4 : 6;
    int32_t *res = malloc(sizeof(int32_t) * (n + 1));
    int32_t *res1 = f->channels == 2 ? malloc(sizeof(int32_t) * (n + 1)) : NULL;   /* the second channel's search */
    sub_choice choice[2];
    uint16_t crc;

    if (!res) {
        free(res1);
        return PN_AUDIO_ERR_NOMEM;
    }
    bw_put(&w, 0x3FFE, 14);
    bw_put(&w, 0, 1);
    bw_put(&w, 0, 1);
    bw_put(&w, (uint32_t)bs_code, 4);
    bw_put(&w, (uint32_t)sr_code, 4);
    bw_put(&w, (uint32_t)(f->channels - 1), 4);
    bw_put(&w, (uint32_t)size_code, 3);
    bw_put(&w, 0, 1);
    write_utf8_number(&w, f->frame_number);
    if (bs_extra)
        bw_put(&w, (uint32_t)(n - 1), bs_extra);
    if (rate_extra)
        bw_put(&w, (uint32_t)(sr_code == 12 ? f->rate / 1000 : sr_code == 14 ? f->rate / 10 : f->rate),
               rate_extra);
    bw_put(&w, crc8(w.data, w.len), 8);
    choose_all(f, n, res, res1, choice);
    for (int ch = 0; ch < f->channels; ch++)
        write_subframe(&w, f->block[ch], n, f->bits, &choice[ch], res);
    bw_align(&w);
    crc = crc16(w.data, w.len);
    bw_put(&w, crc, 16);
    if (w.oom)
        rc = PN_AUDIO_ERR_NOMEM;
    else
        rc = pn_bytes_append(out, w.data, w.len);
    if (rc == 0) {
        if (f->min_frame_bytes == 0 || w.len < f->min_frame_bytes)
            f->min_frame_bytes = (uint32_t)w.len;
        if (w.len > f->max_frame_bytes)
            f->max_frame_bytes = (uint32_t)w.len;
        f->frame_number++;
    }
    free(w.data);
    free(res);
    free(res1);
    return rc;
}

/* ---- stream ------------------------------------------------------------------------------ */

static void streaminfo(const pn_flac_encoder *f, const uint8_t md5[16], uint8_t si[34])
{
    uint64_t packed;

    memset(si, 0, 34);
    si[0] = FLAC_BLOCK >> 8;
    si[1] = FLAC_BLOCK & 0xFF;
    si[2] = FLAC_BLOCK >> 8;
    si[3] = FLAC_BLOCK & 0xFF;
    for (int i = 0; i < 3; i++) {
        si[4 + i] = (uint8_t)(f->min_frame_bytes >> (16 - 8 * i));
        si[7 + i] = (uint8_t)(f->max_frame_bytes >> (16 - 8 * i));
    }
    packed = ((uint64_t)f->rate << 44) | ((uint64_t)(f->channels - 1) << 41) |
             ((uint64_t)(f->bits - 1) << 36) | (f->total_samples & 0xFFFFFFFFFull);
    for (int i = 0; i < 8; i++)
        si[10 + i] = (uint8_t)(packed >> (56 - 8 * i));
    if (md5)
        memcpy(si + 18, md5, 16);
}

pn_flac_encoder *pn_flac_begin(int channels, int rate, int bits, pn_bytes *out, int *err)
{
    static const uint8_t magic[8] = { 'f', 'L', 'a', 'C', 0x80, 0, 0, 34 };
    pn_flac_encoder *f = NULL;
    uint8_t si[34];
    int code = PN_AUDIO_ERR_ARG;

    if (bits == 0)
        bits = 16;
    if (!out || channels < 1 || channels > 2 || rate < 1 || rate > 655350 ||
        (bits != 16 && bits != 24))
        goto fail;
    code = PN_AUDIO_ERR_NOMEM;
    f = calloc(1, sizeof(*f));
    if (!f)
        goto fail;
    f->channels = channels;
    f->rate = rate;
    f->bits = bits;
    for (int ch = 0; ch < channels; ch++) {
        f->block[ch] = malloc(sizeof(int32_t) * FLAC_BLOCK);
        if (!f->block[ch])
            goto fail;
    }
    pn_md5_init(&f->md5);
    streaminfo(f, NULL, si);
    if (pn_bytes_append(out, magic, sizeof(magic)) != 0 || pn_bytes_append(out, si, 34) != 0)
        goto fail;
    return f;
fail:
    if (f) {
        free(f->block[0]);
        free(f->block[1]);
        free(f);
    }
    if (err)
        *err = code;
    return NULL;
}

static void md5_samples(pn_flac_encoder *f, size_t n)
{
    uint8_t buf[6 * 256];
    int bytes = f->bits / 8;
    size_t pos = 0;

    for (size_t i = 0; i < n; i++) {
        for (int ch = 0; ch < f->channels; ch++) {
            int32_t s = f->block[ch][i];

            for (int b = 0; b < bytes; b++)
                buf[pos++] = (uint8_t)(s >> (8 * b));
        }
        if (pos + 6 > sizeof(buf)) {
            pn_md5_update(&f->md5, buf, pos);
            pos = 0;
        }
    }
    pn_md5_update(&f->md5, buf, pos);
}

static int flush_block(pn_flac_encoder *f, pn_bytes *out)
{
    int rc;

    if (f->fill == 0)
        return 0;
    md5_samples(f, f->fill);
    rc = encode_frame(f, f->fill, out);
    f->total_samples += f->fill;
    f->fill = 0;
    return rc;
}

int pn_flac_push(pn_flac_encoder *f, const float *pcm, size_t frames, pn_bytes *out)
{
    for (size_t i = 0; i < frames; i++) {
        for (int ch = 0; ch < f->channels; ch++)
            f->block[ch][f->fill] = pn_audio_quantize(pcm[i * (size_t)f->channels + (size_t)ch], f->bits);
        if (++f->fill == FLAC_BLOCK) {
            int rc = flush_block(f, out);

            if (rc != 0)
                return rc;
        }
    }
    return 0;
}

int pn_flac_end(pn_flac_encoder *f, pn_bytes *out, pn_bytes *whole)
{
    int rc = flush_block(f, out);
    uint8_t md5[16];

    if (rc == 0 && whole && whole->len >= FLAC_STREAMINFO_AT + 34 &&
        memcmp(whole->data, "fLaC", 4) == 0) {
        pn_md5_final(&f->md5, md5);
        streaminfo(f, md5, whole->data + FLAC_STREAMINFO_AT);
    }
    free(f->block[0]);
    free(f->block[1]);
    free(f);
    return rc;
}
