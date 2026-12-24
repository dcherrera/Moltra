/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cpu_mm.c
 * @brief  CPU GEMM and attention for pn_dit_ops. With USE_BLAS every product is an sgemm
 *         (Accelerate / OpenBLAS, which thread internally): weights in BF16 / Q8_0 are decoded to f32
 *         a block of output rows at a time (decode threaded here); attention runs per head and query
 *         block: S = scale * Q K^T (sgemm), mask, row softmax, O = P V (sgemm). Without BLAS the same
 *         blocks use plain loops, threaded over output rows / heads. Work is split so every element is
 *         computed by one thread with one fixed order: results do not depend on the thread count.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "pn_dit_ops_cpu_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef USE_BLAS
#ifdef __APPLE__
#include <vecLib/cblas_new.h>   /* the BLAS header only: Accelerate.h's vector helpers do not build with gcc */
#else
#include <cblas.h>
#endif
#endif

#define WBLOCK 256   /* output rows decoded per GEMM block */
#define QBLOCK 256   /* query rows per attention block */
#define MAX_THREADS 64

static int g_threads;

void pn_dit_cpu_set_threads(int threads) { g_threads = threads; }

int pn_dit_cpu_threads(void) {
    if (g_threads > 0)
        return g_threads < MAX_THREADS ? g_threads : MAX_THREADS;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : n > MAX_THREADS ? MAX_THREADS : (int)n;
}

/* Run fn(i, arg) for i in [0, n) on up to pn_dit_cpu_threads() threads, a contiguous slice each. */
typedef struct {
    void (*fn)(int, void *);
    void *arg;
    int lo, hi;
} fan_slice;

static void *fan_run(void *p) {
    fan_slice *s = p;
    for (int i = s->lo; i < s->hi; i++)
        s->fn(i, s->arg);
    return NULL;
}

static void fan_out(int n, void (*fn)(int, void *), void *arg) {
    int t = pn_dit_cpu_threads();
    if (t > n)
        t = n;
    if (t <= 1) {
        for (int i = 0; i < n; i++)
            fn(i, arg);
        return;
    }
    pthread_t tid[MAX_THREADS];
    fan_slice sl[MAX_THREADS];
    int started = 0;
    for (int k = 0; k < t; k++) {
        sl[k] = (fan_slice){ fn, arg, (int)((long)n * k / t), (int)((long)n * (k + 1) / t) };
        if (pthread_create(&tid[k], NULL, fan_run, &sl[k]) == 0)
            started = k + 1;
        else
            break;
    }
    for (int k = started; k < t; k++)
        fan_run(&sl[k]);
    for (int k = 0; k < started; k++)
        pthread_join(tid[k], NULL);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0x1f) {
        x = sign | 0x7f800000u | (m << 13);
    } else if (e == 0) {
        float f = (float)m * (1.0f / 16777216.0f);
        return sign ? -f : f;
    } else {
        x = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

void pn_dit_cpu_weight_rows(const pn_dit_weight *w, int r0, int n, float *dst) {
    const size_t in = (size_t)w->in;
    if (w->type == PN_DIT_W_F32) {
        memcpy(dst, (const float *)w->data + (size_t)r0 * in, (size_t)n * in * sizeof(float));
    } else if (w->type == PN_DIT_W_BF16) {
        const uint16_t *s = (const uint16_t *)w->data + (size_t)r0 * in;
        for (size_t i = 0; i < (size_t)n * in; i++) {
            const uint32_t x = (uint32_t)s[i] << 16;
            memcpy(&dst[i], &x, sizeof(float));
        }
    } else {
        const size_t blocks = (size_t)n * in / 32;
        const uint8_t *s = (const uint8_t *)w->data + (size_t)r0 * (in / 32) * 34;
        for (size_t b = 0; b < blocks; b++, s += 34) {
            uint16_t dh;
            memcpy(&dh, s, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 32; j++)
                dst[b * 32 + j] = d * (float)(int8_t)s[2 + j];
        }
    }
}

typedef struct {
    const pn_dit_weight *w;
    float *dst;
    int r0, n, per;
} decode_job;

static void decode_slice(int i, void *p) {
    decode_job *j = p;
    const int a = i * j->per, b = a + j->per < j->n ? a + j->per : j->n;
    if (a < b)
        pn_dit_cpu_weight_rows(j->w, j->r0 + a, b - a, j->dst + (size_t)a * j->w->in);
}

/* Rows [r0, r0 + n) of the weight as f32, decode split across threads. */
static void decode_block(const pn_dit_weight *w, int r0, int n, float *dst) {
    const int t = pn_dit_cpu_threads();
    decode_job j = { w, dst, r0, n, (n + t - 1) / t };
    if (w->type == PN_DIT_W_F32 || t == 1)
        pn_dit_cpu_weight_rows(w, r0, n, dst);
    else
        fan_out(t, decode_slice, &j);
}

#ifndef USE_BLAS
typedef struct {
    const float *x, *wb;
    float *y;
    int in, out, o0, nb;
} plain_gemm_job;

static void plain_gemm_row(int r, void *p) {
    const plain_gemm_job *j = p;
    const float *xr = j->x + (size_t)r * j->in;
    for (int o = 0; o < j->nb; o++) {
        const float *wr = j->wb + (size_t)o * j->in;
        float acc = 0.0f;
        for (int i = 0; i < j->in; i++)
            acc += xr[i] * wr[i];
        j->y[(size_t)r * j->out + j->o0 + o] = acc;
    }
}
#endif

/* y[:, o0 .. o0 + nb) = x wb^T for one decoded block. */
static void gemm_block(const float *x, const float *wb, float *y, int rows, int in, int out, int o0, int nb) {
#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, nb, in, 1.0f, x, in, wb, in, 0.0f, y + o0, out);
#else
    plain_gemm_job j = { x, wb, y, in, out, o0, nb };
    fan_out(rows, plain_gemm_row, &j);
#endif
}

int pn_dit_cpu_gemm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int rows) {
    (void)be;
    if (!y || !x || !w || !w->data || rows < 1 || w->in < 1 || w->out < 1 ||
        (w->type == PN_DIT_W_Q8_0 && w->in % 32) || pn_dit_cpu_len(x) / (size_t)w->in < (size_t)rows ||
        pn_dit_cpu_len(y) / (size_t)w->out < (size_t)rows)
        return -1;
    const float *xv = pn_dit_cpu_cdata(x);
    float *yv = pn_dit_cpu_data(y);
    if (w->type == PN_DIT_W_F32) {
        gemm_block(xv, w->data, yv, rows, w->in, w->out, 0, w->out);
    } else {
        const int blk = w->out < WBLOCK ? w->out : WBLOCK;
        float *wb = malloc((size_t)blk * (size_t)w->in * sizeof(float));
        if (!wb)
            return -1;
        for (int o0 = 0; o0 < w->out; o0 += blk) {
            const int nb = w->out - o0 < blk ? w->out - o0 : blk;
            decode_block(w, o0, nb, wb);
            gemm_block(xv, wb, yv, rows, w->in, w->out, o0, nb);
        }
        free(wb);
    }
    if (w->bias)
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < w->out; o++)
                yv[(size_t)r * w->out + o] = yv[(size_t)r * w->out + o] + w->bias[o];
    return 0;
}

/* ---- attention ---- */

typedef struct {
    const float *q, *k, *v, *mask;
    float *out;
    const pn_dit_attn_shape *s;
    float scale;
    float *scratch;   /* QBLOCK * rows_k scores per slot */
    int per_head;     /* 1: one slot per head (heads run in parallel); 0: one shared slot */
} attn_job;

/* Scores of query rows [q0, q0 + nq) of head h against every key, into sc[nq][rows_k]. */
static void attn_scores(const attn_job *j, int h, int q0, int nq, float *sc) {
    const pn_dit_attn_shape *s = j->s;
    const int hd = s->head_dim, kvh = h / (s->heads / s->kv_heads);
    const int qs = s->heads * hd, ks = s->kv_heads * hd;
    const float *qh = j->q + (size_t)q0 * qs + (size_t)h * hd, *kh = j->k + (size_t)kvh * hd;
#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nq, s->rows_k, hd, 1.0f, qh, qs, kh, ks, 0.0f, sc,
                s->rows_k);
#else
    for (int i = 0; i < nq; i++) {
        for (int t = 0; t < s->rows_k; t++) {
            float acc = 0.0f;
            for (int d = 0; d < hd; d++)
                acc += qh[(size_t)i * qs + d] * kh[(size_t)t * ks + d];
            sc[(size_t)i * s->rows_k + t] = acc;
        }
    }
#endif
}

/* Scale, mask and softmax one score row in place (a fully masked row becomes all zero). */
static void attn_softmax_row(const attn_job *j, int qi, float *row) {
    const pn_dit_attn_shape *s = j->s;
    float mx = -INFINITY;
    for (int t = 0; t < s->rows_k; t++) {
        const int seen = (!j->mask || j->mask[t] != 0.0f) && (s->window < 0 || abs(qi - t) <= s->window);
        row[t] = seen ? row[t] * j->scale : -INFINITY;
        mx = row[t] > mx ? row[t] : mx;
    }
    double sum = 0;
    for (int t = 0; t < s->rows_k; t++) {
        row[t] = mx == -INFINITY ? 0.0f : expf(row[t] - mx);
        sum += row[t];
    }
    const float inv = sum > 0 ? (float)(1.0 / sum) : 0.0f;
    for (int t = 0; t < s->rows_k; t++)
        row[t] = row[t] * inv;
}

/* out rows [q0, q0 + nq) of head h = P V. */
static void attn_values(const attn_job *j, int h, int q0, int nq, const float *p) {
    const pn_dit_attn_shape *s = j->s;
    const int hd = s->head_dim, kvh = h / (s->heads / s->kv_heads);
    const int os = s->heads * hd, vs = s->kv_heads * hd;
    float *oh = j->out + (size_t)q0 * os + (size_t)h * hd;
    const float *vh = j->v + (size_t)kvh * hd;
#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nq, hd, s->rows_k, 1.0f, p, s->rows_k, vh, vs, 0.0f, oh,
                os);
#else
    for (int i = 0; i < nq; i++) {
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f;
            for (int t = 0; t < s->rows_k; t++)
                acc += p[(size_t)i * s->rows_k + t] * vh[(size_t)t * vs + d];
            oh[(size_t)i * os + d] = acc;
        }
    }
#endif
}

static void attn_head(int h, void *p) {
    const attn_job *j = p;
    const pn_dit_attn_shape *s = j->s;
    float *sc = j->scratch + (size_t)(j->per_head ? h : 0) * QBLOCK * s->rows_k;
    for (int q0 = 0; q0 < s->rows_q; q0 += QBLOCK) {
        const int nq = s->rows_q - q0 < QBLOCK ? s->rows_q - q0 : QBLOCK;
        attn_scores(j, h, q0, nq, sc);
        for (int i = 0; i < nq; i++)
            attn_softmax_row(j, q0 + i, sc + (size_t)i * s->rows_k);
        attn_values(j, h, q0, nq, sc);
    }
}

int pn_dit_cpu_attn(void *be, pn_dit_buf *out, const pn_dit_buf *q, const pn_dit_buf *k, const pn_dit_buf *v,
                    const pn_dit_attn_shape *s) {
    (void)be;
    if (!out || !q || !k || !v || !s || s->rows_q < 1 || s->rows_k < 1 || s->head_dim < 1 || s->kv_heads < 1 ||
        s->heads % s->kv_heads || pn_dit_cpu_len(q) / ((size_t)s->heads * s->head_dim) < (size_t)s->rows_q ||
        pn_dit_cpu_len(out) / ((size_t)s->heads * s->head_dim) < (size_t)s->rows_q ||
        pn_dit_cpu_len(k) / ((size_t)s->kv_heads * s->head_dim) < (size_t)s->rows_k ||
        pn_dit_cpu_len(v) / ((size_t)s->kv_heads * s->head_dim) < (size_t)s->rows_k ||
        (s->key_mask && pn_dit_cpu_len(s->key_mask) < (size_t)s->rows_k))
        return -1;
#ifdef USE_BLAS
    const int slots = 1;   /* heads run one after another; the sgemms thread */
#else
    const int slots = s->heads;
#endif
    attn_job j = { pn_dit_cpu_cdata(q), pn_dit_cpu_cdata(k), pn_dit_cpu_cdata(v), pn_dit_cpu_cdata(s->key_mask),
                   pn_dit_cpu_data(out), s, s->scale > 0 ? s->scale : 1.0f / sqrtf((float)s->head_dim), NULL,
                   slots > 1 };
    j.scratch = malloc((size_t)slots * QBLOCK * s->rows_k * sizeof(float));
    if (!j.scratch)
        return -1;
#ifdef USE_BLAS
    for (int h = 0; h < s->heads; h++)
        attn_head(h, &j);
#else
    fan_out(s->heads, attn_head, &j);
#endif
    free(j.scratch);
    return 0;
}
