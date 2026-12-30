/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_ple.c
 * @brief  Qwen4 engram (PLE) n-gram hash: token history and per-head row ids.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "ingot/codec/ingot_qtensor.h"

enum { ENGRAM_ROW_MAX = 512 }; /* coded engram row bytes (Q8_0, <= 480 weights) */

/*
 * Context of position p: c[s] = t[p-s], except that a predecessor at or before the most
 * recent EOS strictly before p reads as EOS. Keeping the history EOS-resolved
 * at push time makes that a plain lookup.
 */

void pn_qwen4exp_ple_ctx_init(pn_qwen4exp_ple_ctx *ctx, const pn_qwen4exp_hparams *hp) {
    for (int i = 0; i < PN_QWEN4EXP_MAX_NGRAM - 1; i++)
        ctx->hist[i] = hp->ple_eos;
}

void pn_qwen4exp_ple_rows(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_ple_ctx *ctx,
                          uint32_t token, uint64_t *rows) {
    /* every product is < 2^63 (token < vocab, multiplier < 2^63 / vocab), so uint64 xor and
     * % agree with the reference's signed int64 remainder */
    uint64_t mix = (uint64_t)token * hp->ple_multipliers[0];
    for (int n = 2; n <= hp->ple_ngram; n++) {
        mix ^= (uint64_t)ctx->hist[n - 2] * hp->ple_multipliers[n - 1];
        const int h0 = (n - 2) * hp->ple_heads_per_ngram;
        for (int h = h0; h < h0 + hp->ple_heads_per_ngram; h++)
            rows[h] = mix % hp->ple_head_vocab[h] + hp->ple_head_offsets[h];
    }
}

void pn_qwen4exp_ple_ctx_push(pn_qwen4exp_ple_ctx *ctx, const pn_qwen4exp_hparams *hp,
                              uint32_t token) {
    const int n = hp->ple_ngram - 1;
    if (token == hp->ple_eos) {
        for (int i = 0; i < n; i++)
            ctx->hist[i] = hp->ple_eos;
        return;
    }
    for (int i = n - 1; i > 0; i--)
        ctx->hist[i] = ctx->hist[i - 1];
    if (n > 0)
        ctx->hist[0] = token;
}

/* ============================================================
 * Engram sharding: contiguous row ranges per die; each die gathers the heads it owns
 * ============================================================ */

int pn_qwen4exp_engram_plan(uint64_t n_rows, int n_shards, const uint64_t *capacity,
                            uint64_t *row_begin) {
    if (n_shards < 1 || !capacity || !row_begin)
        return -1;
    long double total = 0;
    for (int s = 0; s < n_shards; s++)
        total += (long double)capacity[s];
    if (total < (long double)n_rows) {
        fprintf(stderr, "qwen4exp: engram plan: %d shards hold fewer than %llu rows\n", n_shards,
                (unsigned long long)n_rows);
        return -1;
    }
    uint64_t take[PN_QWEN4EXP_MAX_LAYERS], given = 0;
    for (int s = 0; s < n_shards && s < PN_QWEN4EXP_MAX_LAYERS; s++) {
        /* n_rows <= total, so a proportional share never exceeds its capacity */
        take[s] = (uint64_t)((long double)n_rows * (long double)capacity[s] / total);
        given += take[s];
    }
    /* rounding leftovers go to the shards with spare room, last first (the head die last) */
    for (int s = n_shards - 1; given < n_rows && s >= 0; s--) {
        const uint64_t room = capacity[s] - take[s];
        const uint64_t add = room < n_rows - given ? room : n_rows - given;
        take[s] += add;
        given += add;
    }
    row_begin[0] = 0;
    for (int s = 0; s < n_shards; s++)
        row_begin[s + 1] = row_begin[s] + take[s];
    return 0;
}

/* Rows the shards take at level L: room - L * cost, at least 0. */
static long double fill_rows(int n, const uint64_t *room, const uint64_t *cost, long double L) {
    long double t = 0;
    for (int s = 0; s < n; s++) {
        const long double r = (long double)room[s] - L * (long double)cost[s];
        t += r > 0 ? r : 0;
    }
    return t;
}

/* The water-fill of n_rows over room (see pn_qwen4exp_engram_fill) into take. */
static void fill_take(uint64_t n_rows, int n_shards, const uint64_t *room, const uint64_t *cost,
                      uint64_t *take) {
    /* the rows taken fall as L grows: the largest L that still places n_rows, by bisection */
    long double lo = 0, hi = 0;
    for (int s = 0; s < n_shards; s++)
        if (cost[s] && (long double)room[s] / (long double)cost[s] > hi)
            hi = (long double)room[s] / (long double)cost[s];
    for (int i = 0; i < 200 && hi > lo; i++) {
        const long double mid = (lo + hi) / 2;
        if (fill_rows(n_shards, room, cost, mid) >= (long double)n_rows)
            lo = mid;
        else
            hi = mid;
    }
    uint64_t given = 0;
    for (int s = 0; s < n_shards; s++) {
        const long double r = (long double)room[s] - lo * (long double)cost[s];
        take[s] = r > 0 ? (uint64_t)r : 0;
        if (take[s] > room[s])
            take[s] = room[s];
        if (given + take[s] > n_rows)
            take[s] = n_rows - given;
        given += take[s];
    }
    /* rounding leftovers go to the shards with spare room, last first */
    for (int s = n_shards - 1; given < n_rows && s >= 0; s--) {
        const uint64_t spare = room[s] - take[s];
        const uint64_t add = spare < n_rows - given ? spare : n_rows - given;
        take[s] += add;
        given += add;
    }
}

int pn_qwen4exp_engram_fill(uint64_t n_rows, int n_shards, const uint64_t *room,
                            const uint64_t *cost, uint64_t least, uint64_t *row_begin) {
    if (n_shards < 1 || n_shards > PN_QWEN4EXP_MAX_LAYERS || !room || !cost || !row_begin)
        return -1;
    uint64_t rest[PN_QWEN4EXP_MAX_LAYERS], take[PN_QWEN4EXP_MAX_LAYERS];
    int ok = least * (uint64_t)n_shards <= n_rows;
    for (int s = 0; ok && s < n_shards; s++) {
        ok = room[s] >= least;
        rest[s] = ok ? room[s] - least : 0;
    }
    const uint64_t n_rest = ok ? n_rows - least * (uint64_t)n_shards : 0;
    if (!ok || fill_rows(n_shards, rest, cost, 0) < (long double)n_rest) {
        fprintf(stderr, "qwen4exp: engram fill: %d shards of at least %llu rows hold fewer than "
                "%llu rows\n", n_shards, (unsigned long long)least, (unsigned long long)n_rows);
        return -1;
    }
    fill_take(n_rest, n_shards, rest, cost, take);
    row_begin[0] = 0;
    for (int s = 0; s < n_shards; s++)
        row_begin[s + 1] = row_begin[s] + take[s] + least;
    return 0;
}

uint64_t pn_qwen4exp_engram_gather(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_tensor *table,
                                   const uint64_t *rows, uint64_t row_begin, uint64_t row_end,
                                   float *out) {
    const size_t row_bytes = pn_gguf_type_size(table->type, (size_t)hp->ple_head_dim);
    uint8_t coded_row[ENGRAM_ROW_MAX];
    uint64_t mask = 0;
    for (int h = 0; h < hp->ple_n_heads; h++) {
        if (rows[h] < row_begin || rows[h] >= row_end)
            continue;
        const uint8_t *src = (const uint8_t *)table->data + rows[h] * row_bytes;
        if (table->coded) { /* Ingot row access: the row's bytes decoded from its group */
            if (row_bytes > sizeof(coded_row) ||
                ingot_qrow_reader_row(table->coded, rows[h], coded_row) != 0)
                continue;
            src = coded_row;
        }
        if (pn_dequantize(src, out + (size_t)h * hp->ple_head_dim, (size_t)hp->ple_head_dim,
                          table->type) != 0)
            continue;
        mask |= 1ull << h;
    }
    return mask;
}

int pn_qwen4exp_engram_combine(const pn_qwen4exp_hparams *hp, int n_shards,
                               const float *const *partials, const uint64_t *masks, float *out) {
    const size_t dim = (size_t)hp->ple_head_dim;
    for (int h = 0; h < hp->ple_n_heads; h++) {
        int owner = -1;
        for (int s = 0; s < n_shards; s++) {
            if (!(masks[s] >> h & 1))
                continue;
            if (owner >= 0)
                return -1;
            owner = s;
        }
        if (owner < 0)
            return -1;
        memcpy(out + h * dim, partials[owner] + h * dim, dim * sizeof(float));
    }
    return 0;
}

/* ============================================================
 * PLE layer
 * ============================================================ */

int pn_qwen4exp_ple_state_init(pn_qwen4exp_ple_state *st, const pn_qwen4exp_hparams *hp) {
    st->n_hist = (hp->ple_conv_kernel - 1) * hp->ple_dilation;
    st->hist = calloc((size_t)(st->n_hist > 0 ? st->n_hist : 1) * (size_t)hp->hc_count *
                          (size_t)hp->n_embd, sizeof(float));
    return st->hist ? 0 : -1;
}

void pn_qwen4exp_ple_state_free(pn_qwen4exp_ple_state *st) {
    if (!st)
        return;
    free(st->hist);
    st->hist = NULL;
}

size_t pn_qwen4exp_ple_scratch_floats(const pn_qwen4exp_hparams *hp) {
    return 4 * (size_t)hp->hc_count * (size_t)hp->n_embd + (size_t)hp->n_embd;
}

/* per-stream RMS norm of x [hc][e] times the hc * e gamma */
static void ple_group_rms(const pn_qwen4exp_hparams *hp, const float *x, const float *gamma,
                          float *out) {
    const int e = hp->n_embd;
    for (int s = 0; s < hp->hc_count; s++) {
        float ss = 0.0f;
        for (int i = 0; i < e; i++)
            ss += x[(size_t)s * e + i] * x[(size_t)s * e + i];
        const float inv = 1.0f / sqrtf(ss / (float)e + hp->rms_eps);
        for (int i = 0; i < e; i++)
            out[(size_t)s * e + i] = x[(size_t)s * e + i] * inv * gamma[(size_t)s * e + i];
    }
}

/* conv weight w[k, c] (row c holds the kernel taps), F32 or BF16 */
static float conv_w(const pn_qwen4exp_tensor *w, int k, size_t c) {
    const size_t i = c * (size_t)w->ne[0] + (size_t)k;
    if (w->type == GGUF_QUANT_F32)
        return ((const float *)w->data)[i];
    uint32_t u = (uint32_t)((const uint16_t *)w->data)[i] << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int ple_weights_ok(const pn_qwen4exp_model *m, const pn_qwen4exp_layer *l) {
    if (m->hp.ple_layer < 0 || (!m->engram.data && !m->engram.coded))
        return 0;
    return l->ple_norm_key.type == GGUF_QUANT_F32 && l->ple_norm_query.type == GGUF_QUANT_F32 &&
           l->ple_norm_conv.type == GGUF_QUANT_F32 &&
           (l->ple_conv1d.type == GGUF_QUANT_F32 || l->ple_conv1d.type == GGUF_QUANT_BF16);
}

int pn_qwen4exp_ple_apply(const pn_qwen4exp_model *m, pn_qwen4exp_ple_state *st, const float *E,
                          float *X, float *gate, float *gated, float *conv, float *scratch) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = hp->ple_layer >= 0 ? &m->layers[hp->ple_layer] : NULL;
    if (!l || !ple_weights_ok(m, l)) {
        fprintf(stderr, "qwen4exp: ple_apply: no PLE layer or unusable PLE weight types\n");
        return -1;
    }
    const int e = hp->n_embd, hc = hp->hc_count, kern = hp->ple_conv_kernel;
    const size_t hcd = (size_t)hc * (size_t)e;
    float *K = scratch, *Q = K + hcd, *Gv = Q + hcd, *N = Gv + hcd, *V = N + hcd;
    const pn_qweight wk = pn_qwen4exp_qweight(&l->ple_key), wv = pn_qwen4exp_qweight(&l->ple_value);
    pn_qmv(&wk, E, K);
    pn_qmv(&wv, E, V);
    ple_group_rms(hp, K, (const float *)l->ple_norm_key.data, K);
    ple_group_rms(hp, X, (const float *)l->ple_norm_query.data, Q);
    for (int s = 0; s < hc; s++) {
        float dot = 0.0f;
        for (int i = 0; i < e; i++)
            dot += K[(size_t)s * e + i] * Q[(size_t)s * e + i];
        const float a = dot / sqrtf((float)e);
        const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
        const float sg = pn_qwen4exp_sigmoidf(((a > 0.0f) - (a < 0.0f)) * mag);
        if (gate)
            gate[s] = sg;
        for (int i = 0; i < e; i++)
            Gv[(size_t)s * e + i] = sg * V[i];
    }
    ple_group_rms(hp, Gv, (const float *)l->ple_norm_conv.data, N);
    /* out[c] = silu(sum_k w[k,c] x[c, t - (K-1-k) * dil]); history rows are oldest first */
    for (size_t c = 0; c < hcd; c++) {
        float acc = conv_w(&l->ple_conv1d, kern - 1, c) * N[c];
        for (int k = 0; k < kern - 1; k++) {
            const int back = (kern - 1 - k) * hp->ple_dilation;   /* tokens back, >= dil */
            acc += conv_w(&l->ple_conv1d, k, c) * st->hist[(size_t)(st->n_hist - back) * hcd + c];
        }
        const float y = pn_qwen4exp_siluf(acc);
        if (conv)
            conv[c] = y;
        X[c] += Gv[c] + y;
    }
    if (gated)
        memcpy(gated, Gv, hcd * sizeof(float));
    if (st->n_hist > 0) {
        memmove(st->hist, st->hist + hcd, (size_t)(st->n_hist - 1) * hcd * sizeof(float));
        memcpy(st->hist + (size_t)(st->n_hist - 1) * hcd, N, hcd * sizeof(float));
    }
    return 0;
}
