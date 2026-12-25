/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cpu.c
 * @brief  CPU backend of pn_dit_ops: buffers, norms, modulation, gates, activations and RoPE
 *         (GEMM and attention are in pn_dit_ops_cpu_mm.c). Single-threaded: these ops are a few
 *         percent of a forward next to the GEMMs.
 *
 * Row reductions (norm statistics) accumulate in double over the row in index order, then round
 * once to f32; element ops are f32 with every product rounded before its add.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "pn_dit_ops.h"
#include "pn_dit_ops_cpu_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct pn_dit_buf {
    size_t n;
    float *v;
};

float *pn_dit_cpu_data(pn_dit_buf *b) { return b ? b->v : NULL; }
const float *pn_dit_cpu_cdata(const pn_dit_buf *b) { return b ? b->v : NULL; }
size_t pn_dit_cpu_len(const pn_dit_buf *b) { return b ? b->n : 0; }

static pn_dit_buf *cpu_alloc(void *be, size_t n) {
    (void)be;
    pn_dit_buf *b = calloc(1, sizeof(*b));
    if (b && !(b->v = malloc((n ? n : 1) * sizeof(float)))) {
        free(b);
        return NULL;
    }
    if (b)
        b->n = n;
    return b;
}

static void cpu_free(void *be, pn_dit_buf *b) {
    (void)be;
    if (b)
        free(b->v);
    free(b);
}

static int cpu_upload(void *be, pn_dit_buf *dst, size_t at, const float *src, size_t n) {
    (void)be;
    if (!dst || !src || at > dst->n || n > dst->n - at)
        return -1;
    memcpy(dst->v + at, src, n * sizeof(float));
    return 0;
}

static int cpu_download(void *be, float *dst, const pn_dit_buf *src, size_t at, size_t n) {
    (void)be;
    if (!dst || !src || at > src->n || n > src->n - at)
        return -1;
    memcpy(dst, src->v + at, n * sizeof(float));
    return 0;
}

static int cpu_copy(void *be, pn_dit_buf *dst, size_t dst_at, const pn_dit_buf *src, size_t src_at, size_t n) {
    (void)be;
    if (!dst || !src || dst_at > dst->n || n > dst->n - dst_at || src_at > src->n || n > src->n - src_at)
        return -1;
    memmove(dst->v + dst_at, src->v + src_at, n * sizeof(float));
    return 0;
}

/* buf holds at least rows * dim floats */
static int fits(const pn_dit_buf *b, size_t rows, size_t dim) {
    return b && rows > 0 && dim > 0 && b->n / dim >= rows;
}

/* One row: y = x * rsqrt(mean(x^2) + eps) * gamma. */
static void rms_row(float *y, const float *x, const float *gamma, int dim, float eps) {
    double ss = 0;
    for (int i = 0; i < dim; i++)
        ss += (double)x[i] * (double)x[i];
    const float inv = 1.0f / sqrtf((float)(ss / dim) + eps);
    for (int i = 0; i < dim; i++)
        y[i] = gamma ? (x[i] * inv) * gamma[i] : x[i] * inv;
}

static int cpu_rms_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int dim,
                        float eps) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim) || (gamma && gamma->n < (size_t)dim))
        return -1;
    for (int r = 0; r < rows; r++)
        rms_row(y->v + (size_t)r * dim, x->v + (size_t)r * dim, gamma ? gamma->v : NULL, dim, eps);
    return 0;
}

static int cpu_head_rms_norm(void *be, pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int heads, int head_dim,
                             float eps) {
    (void)be;
    if (!fits(x, rows, (size_t)heads * head_dim) || !gamma || gamma->n < (size_t)head_dim)
        return -1;
    for (size_t h = 0; h < (size_t)rows * heads; h++)
        rms_row(x->v + h * head_dim, x->v + h * head_dim, gamma->v, head_dim, eps);
    return 0;
}

static int cpu_layer_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int dim, float eps) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim))
        return -1;
    for (int r = 0; r < rows; r++) {
        const float *xr = x->v + (size_t)r * dim;
        float *yr = y->v + (size_t)r * dim;
        double s = 0, ss = 0;
        for (int i = 0; i < dim; i++)
            s += xr[i];
        const double mean = s / dim;
        for (int i = 0; i < dim; i++)
            ss += ((double)xr[i] - mean) * ((double)xr[i] - mean);
        const float m = (float)mean, inv = 1.0f / sqrtf((float)(ss / dim) + eps);
        for (int i = 0; i < dim; i++)
            yr[i] = (xr[i] - m) * inv;
    }
    return 0;
}

static int cpu_modulate(void *be, pn_dit_buf *x, const pn_dit_buf *scale, size_t scale_at, const pn_dit_buf *shift,
                        size_t shift_at, int one_plus, int rows, int dim) {
    (void)be;
    if (!fits(x, rows, dim) || !scale || scale_at > scale->n || scale->n - scale_at < (size_t)dim ||
        (shift && (shift_at > shift->n || shift->n - shift_at < (size_t)dim)))
        return -1;
    const float *s = scale->v + scale_at, *b = shift ? shift->v + shift_at : NULL;
    for (int r = 0; r < rows; r++) {
        float *xr = x->v + (size_t)r * dim;
        for (int i = 0; i < dim; i++) {
            const float m = one_plus ? 1.0f + s[i] : s[i];
            xr[i] = b ? xr[i] * m + b[i] : xr[i] * m;
        }
    }
    return 0;
}

static int cpu_gated_add(void *be, pn_dit_buf *x, const pn_dit_buf *y, const pn_dit_buf *gate, size_t gate_at,
                         int use_tanh, int rows, int dim) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim) || !gate || gate_at > gate->n || gate->n - gate_at < (size_t)dim)
        return -1;
    const float *g = gate->v + gate_at;
    for (int r = 0; r < rows; r++) {
        float *xr = x->v + (size_t)r * dim;
        const float *yr = y->v + (size_t)r * dim;
        for (int i = 0; i < dim; i++) {
            const float gi = use_tanh ? tanhf(g[i]) : g[i];
            xr[i] = xr[i] + gi * yr[i];
        }
    }
    return 0;
}

static float silu1(float a) { return a / (1.0f + expf(-a)); }

static int cpu_swiglu(void *be, pn_dit_buf *out, const pn_dit_buf *a, const pn_dit_buf *b, size_t n) {
    (void)be;
    if (!out || !a || !b || out->n < n || a->n < n || b->n < n)
        return -1;
    for (size_t i = 0; i < n; i++)
        out->v[i] = silu1(a->v[i]) * b->v[i];
    return 0;
}

static int cpu_silu(void *be, pn_dit_buf *x, size_t n) {
    (void)be;
    if (!x || x->n < n)
        return -1;
    for (size_t i = 0; i < n; i++)
        x->v[i] = silu1(x->v[i]);
    return 0;
}

static int cpu_add(void *be, pn_dit_buf *x, const pn_dit_buf *y, size_t n) {
    (void)be;
    if (!x || !y || x->n < n || y->n < n)
        return -1;
    for (size_t i = 0; i < n; i++)
        x->v[i] = x->v[i] + y->v[i];
    return 0;
}

static int cpu_rope(void *be, pn_dit_buf *x, const pn_dit_buf *cos_t, const pn_dit_buf *sin_t, int rows, int heads,
                    int head_dim, pn_dit_rope_layout layout) {
    (void)be;
    const int half = head_dim / 2;
    if (head_dim % 2 || !fits(x, rows, (size_t)heads * head_dim) || !fits(cos_t, rows, half) || !fits(sin_t, rows, half))
        return -1;
    for (int r = 0; r < rows; r++) {
        const float *c = cos_t->v + (size_t)r * half, *s = sin_t->v + (size_t)r * half;
        for (int h = 0; h < heads; h++) {
            float *v = x->v + ((size_t)r * heads + h) * head_dim;
            for (int p = 0; p < half; p++) {
                const int i0 = layout == PN_DIT_ROPE_INTERLEAVED ? 2 * p : p;
                const int i1 = layout == PN_DIT_ROPE_INTERLEAVED ? 2 * p + 1 : p + half;
                const float a = v[i0], b = v[i1];
                v[i0] = a * c[p] - b * s[p];
                v[i1] = a * s[p] + b * c[p];
            }
        }
    }
    return 0;
}

const pn_dit_ops *pn_dit_ops_cpu(int threads) {
    static pn_dit_ops ops;
    ops = (pn_dit_ops){
        .name = "cpu",
        .backend = NULL,
        .alloc = cpu_alloc,
        .free_buf = cpu_free,
        .upload = cpu_upload,
        .download = cpu_download,
        .copy = cpu_copy,
        .gemm = pn_dit_cpu_gemm,
        .rms_norm = cpu_rms_norm,
        .layer_norm = cpu_layer_norm,
        .head_rms_norm = cpu_head_rms_norm,
        .modulate = cpu_modulate,
        .gated_add = cpu_gated_add,
        .swiglu = cpu_swiglu,
        .silu = cpu_silu,
        .add = cpu_add,
        .rope = cpu_rope,
        .attn = pn_dit_cpu_attn,
    };
    pn_dit_cpu_set_threads(threads);
    return &ops;
}
