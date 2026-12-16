/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert_rows.c
 * @brief  Qwen4 converter: build rows of an output tensor from the checkpoint, in F32.
 *
 * Every transform runs on F32 values of the BF16 source (as the reference converter does):
 * merges and splits by rows, gate/up halves of the fused experts, column concat (eh_proj),
 * the GDN V-head reorder from grouped to tiled order, +1 on zero-centred gammas, -exp(A_log).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_convert_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One source tensor as rows of `cols` elements. */
typedef struct {
    const void *data;
    fs_dtype dtype;
    uint64_t rows, cols;
} src_view;

static int open_src(const q4c_model *m, const char *name, src_view *v) {
    fs_tensor_info *info = NULL;
    v->data = q4c_tensor(m, name, &info);
    if (!v->data || !info)
        return -1;
    v->dtype = info->dtype;
    v->cols = info->ndim ? (uint64_t)info->shape[info->ndim - 1] : 1;
    uint64_t numel = 1;
    for (int d = 0; d < info->ndim; d++)
        numel *= (uint64_t)info->shape[d];
    /* conv kernels [C, 1, K] are rows of K; 1-D tensors are one row */
    v->rows = v->cols ? numel / v->cols : 0;
    fs_free_info(info);
    if (v->dtype != FS_DTYPE_BF16 && v->dtype != FS_DTYPE_F32) {
        fprintf(stderr, "qwen4exp_convert: %s: dtype %d is not BF16 / F32\n", name, (int)v->dtype);
        return -1;
    }
    return 0;
}

static float elem(const src_view *v, uint64_t i) {
    if (v->dtype == FS_DTYPE_F32)
        return ((const float *)v->data)[i];
    uint32_t u = (uint32_t)((const uint16_t *)v->data)[i] << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void read_row(const src_view *v, uint64_t r, uint64_t c0, uint64_t n, float *out) {
    for (uint64_t i = 0; i < n; i++)
        out[i] = elem(v, r * v->cols + c0 + i);
}

/* Grouped -> tiled V-head order: output position o of a block of nk * vpk * hd takes the
 * input position (k * vpk + v) * hd + d where o = (v * nk + k) * hd + d. */
static uint64_t vsrc(const q4c_config *c, int hd, uint64_t o) {
    const uint64_t nk = (uint64_t)c->lin_k_heads, vpk = (uint64_t)(c->lin_v_heads / c->lin_k_heads);
    const uint64_t d = o % (uint64_t)hd, t = o / (uint64_t)hd, v = t / nk, k = t % nk;
    return (k * vpk + v) * (uint64_t)hd + d;
}

/* Source row (in the row-concat of the sources) of output row r under VROWS. */
static uint64_t vrow_map(const q4c_config *c, const q4c_out *t, uint64_t r) {
    if (!(t->flags & Q4C_VROWS) || r < t->vrow0 || r >= t->vrow1)
        return r;
    const uint64_t block = (uint64_t)c->lin_v_heads * (uint64_t)t->vhd;
    const uint64_t off = r - t->vrow0;
    return t->vrow0 + off / block * block + vsrc(c, t->vhd, off % block);
}

static int rows_concat(const q4c_model *m, const q4c_out *t, uint64_t row0, uint64_t n, float *buf) {
    src_view v[Q4C_MAX_SRC];
    for (int s = 0; s < t->n_src; s++)
        if (open_src(m, t->src[s], &v[s]) != 0)
            return -1;
    const uint64_t L = t->dims[0];
    const int one_row = t->n_dims == 1;   /* 1-D: the reorder permutes elements */
    for (uint64_t i = 0; i < n; i++) {
        float *out = buf + i * L;
        for (uint64_t c = 0; c < (one_row ? L : 1); c++) {
            uint64_t r = vrow_map(&m->cfg, t, one_row ? c : row0 + i);
            int s = 0;
            while (s < t->n_src - 1 && r >= v[s].rows * (one_row ? v[s].cols : 1)) {
                r -= v[s].rows * (one_row ? v[s].cols : 1);
                s++;
            }
            if (one_row)
                out[c] = elem(&v[s], r);
            else if (v[s].cols != L)
                return -1;
            else
                read_row(&v[s], r, 0, L, out);
        }
        if (t->flags & Q4C_VCOLS) {
            float *tmp = malloc(L * sizeof(float));
            if (!tmp)
                return -1;
            for (uint64_t o = 0; o < L; o++)
                tmp[o] = out[vsrc(&m->cfg, t->vhd, o)];
            memcpy(out, tmp, L * sizeof(float));
            free(tmp);
        }
    }
    return 0;
}

static int rows_special(const q4c_model *m, const q4c_out *t, uint64_t row0, uint64_t n, float *buf) {
    src_view a, b;
    const uint64_t L = t->dims[0];
    if (open_src(m, t->src[0], &a) != 0)
        return -1;
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t r = row0 + i;
        float *out = buf + i * L;
        if (t->kind == Q4C_SPLIT) {
            read_row(&a, t->r0 + r, 0, L, out);
        } else if (t->kind == Q4C_GATE_UP) {
            const uint64_t ff = t->dims[1];
            read_row(&a, (r / ff) * 2 * ff + (uint64_t)t->part * ff + r % ff, 0, L, out);
        } else {   /* Q4C_COLS: [src0 row | src1 row] */
            if (open_src(m, t->src[1], &b) != 0 || a.cols + b.cols != L)
                return -1;
            read_row(&a, r, 0, a.cols, out);
            read_row(&b, r, 0, b.cols, out + a.cols);
        }
    }
    return 0;
}

static int rows_engram(const q4c_model *m, const q4c_out *t, uint64_t row0, uint64_t n, float *buf) {
    char name[192];
    uint64_t base = 0;
    const uint64_t L = t->dims[0];
    for (int s = 0; s < m->cfg.split_parts && n > 0; s++) {
        src_view v;
        snprintf(name, sizeof(name),
                 "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
                 m->cfg.ple_layer, s);
        if (open_src(m, name, &v) != 0 || v.cols != L)
            return -1;
        while (n > 0 && row0 >= base && row0 < base + v.rows) {
            read_row(&v, row0 - base, 0, L, buf);
            buf += L;
            row0++;
            n--;
        }
        base += v.rows;
    }
    return n == 0 ? 0 : -1;
}

int q4c_produce_rows(const q4c_model *m, const q4c_out *t, uint64_t row0, uint64_t n, float *buf) {
    int rc;
    if (t->kind == Q4C_ROWS)
        rc = rows_concat(m, t, row0, n, buf);
    else if (t->kind == Q4C_ENGRAM)
        rc = rows_engram(m, t, row0, n, buf);
    else
        rc = rows_special(m, t, row0, n, buf);
    if (rc != 0) {
        fprintf(stderr, "qwen4exp_convert: cannot build %s rows %llu..+%llu\n", t->name,
                (unsigned long long)row0, (unsigned long long)n);
        return -1;
    }
    const uint64_t total = n * t->dims[0];
    for (uint64_t i = 0; i < total; i++) {
        if (t->flags & Q4C_PLUS1)
            buf[i] += 1.0f;
        if (t->flags & Q4C_NEGEXP)
            buf[i] = (float)-exp((double)buf[i]);   /* correctly rounded, platform-stable */
    }
    return 0;
}
