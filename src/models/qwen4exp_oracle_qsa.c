/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle_qsa.c
 * @brief  Qwen4 oracle forward: sparse attention with its block indexer, f16 caches.
 *
 * llama.cpp 74e7f44 build_qsa_sel + build_layer_attn + build_attn_qsa: raw indexer keys and
 * pooled keys through the f16 indexer cache, ggml_lightning_indexer scores, top blocks plus
 * the tail as the fused top_k_mask keeps them, ggml_flash_attn_ext (the CPU kernel that
 * llama.cpp's ubatch size picks, src/oracle/oracle_flash_attn.c) over the kept cells in
 * cache order, sigmoid gate, o_proj.
 *
 * @status None
 * @issues Exact score ties at the budget's last block are broken by block index; ggml's
 *         std::partial_sort leaves them unspecified (G1s reports them).
 * @todo   None
 */
#include "qwen4exp_oracle_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../oracle/oracle_flash_attn.h"
#include "../oracle/oracle_libm.h"

#if defined(__FAST_MATH__)
#error "qwen4exp_oracle_qsa.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

static void to_f16(int n, const float *x, uint16_t *h) {
    for (int i = 0; i < n; i++)
        h[i] = pn_oracle_fp32_to_fp16(x[i]);
}

static void from_f16(int n, const uint16_t *h, float *x) {
    for (int i = 0; i < n; i++)
        x[i] = pn_oracle_fp16_to_fp32(h[i]);
}

/* Per-head rms_norm * w, then NeoX rope of the first rope_dim at pos. */
static void norm_rope_heads(const pn_qwen4exp_hparams *hp, int heads, int dim, int stride,
                            const pn_qwen4exp_tensor *w, int pos, float *x) {
    float cache[512];
    pn_oracle_rope_cache(pos, hp->rope_theta, hp->rope_dim, cache);
    for (int h = 0; h < heads; h++) {
        float *r = x + (size_t)h * stride;
        pn_oracle_rms_norm_row(dim, hp->rms_eps, r, (const float *)w->data, r);
        pn_oracle_rope_neox(hp->rope_dim, cache, r);
    }
}

/* Raw key into the cache; when pos completes a block, pool it (mean -> norm -> rope at the
 * block's first position) into the f16 pooled slot. */
static int indexer_keys(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, qo_qsa_state *st,
                        int pos, const float *m) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int d = hp->idx_head_dim, kp = hp->compress_ratio;
    float kraw[1024], pooled[1024], r[1024];
    if (d > 1024 || qo_matvec(o, &l->idx_k_proj, 0, 0, m, kraw) != 0)
        return -1;
    qo_tap(o, "indexer_k_raw", il, kraw, (size_t)d);
    to_f16(d, kraw, st->raw + (size_t)pos * d);
    if ((pos + 1) % kp != 0)
        return 0;
    const int b = pos / kp;
    from_f16(d, st->raw + (size_t)b * kp * d, pooled);
    for (int j = 1; j < kp; j++) {
        from_f16(d, st->raw + ((size_t)b * kp + j) * d, r);
        for (int i = 0; i < d; i++)
            pooled[i] = pooled[i] + r[i];
    }
    for (int i = 0; i < d; i++)
        pooled[i] *= 1.0f / (float)kp;
    norm_rope_heads(hp, 1, d, d, &l->idx_k_norm, b * kp, pooled);
    qo_tap(o, "indexer_pool_k_new", il, pooled, (size_t)d);
    to_f16(d, pooled, st->pool + (size_t)b * d);
    return 0;
}

/* ggml_lightning_indexer over the complete blocks, then the kept-cell mask (1 = attend). */
static int indexer_select(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il,
                          const qo_qsa_state *st, int pos, const float *m, uint8_t *keep) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int d = hp->idx_head_dim, nh = hp->idx_n_head, kp = hp->compress_ratio;
    const int n_blk = (pos + 1) / kp, budget = hp->idx_top_k / kp;
    float *q = o->buf[6], *score = o->buf[7], kb[1024];
    if (qo_matvec(o, &l->idx_q_proj, 0, 0, m, q) != 0)
        return -1;
    norm_rope_heads(hp, nh, d, d, &l->idx_q_norm, pos, q);
    qo_tap(o, "indexer_q", il, q, (size_t)nh * d);
    const float w = 1.0f / sqrtf((float)d);
    for (int b = 0; b < n_blk; b++) {
        from_f16(d, st->pool + (size_t)b * d, kb);
        float s = 0.0f;
        for (int h = 0; h < nh; h++) {
            const float qk = pn_oracle_dot_f32(d, q + (size_t)h * d, kb);
            s += (qk > 0.0f ? qk : 0.0f) * w;
        }
        score[b] = s + 0.0f;
    }
    qo_tap(o, "indexer_score", il, score, (size_t)n_blk);
    memset(keep, 0, (size_t)pos + 1);
    for (int c = n_blk * kp; c <= pos; c++)
        keep[c] = 1;
    for (int k = 0; k < (n_blk < budget ? n_blk : budget); k++) {
        int best = -1;
        for (int b = 0; b < n_blk; b++)
            if (!keep[b * kp] && (best < 0 || score[b] > score[best]))
                best = b;
        for (int j = 0; j < kp; j++)
            keep[best * kp + j] = 1;
    }
    return 0;
}

/* q (part 0), k (1) or v (2): the split tensor, or its rows of the merged attn_qkv. */
static int qsa_proj(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int part, const float *m,
                    float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const pn_qwen4exp_tensor *split[3] = { &l->attn_q, &l->attn_k, &l->attn_v };
    if (split[part]->data)
        return qo_matvec(o, split[part], 0, 0, m, out);
    const uint64_t q = 2 * (uint64_t)hp->head_dim_k * hp->n_head;
    const uint64_t k = (uint64_t)hp->head_dim_k * hp->n_head_kv;
    const uint64_t r0[3] = { 0, q, q + k }, n[3] = { q, k, k };
    return qo_matvec(o, &l->attn_qkv, r0[part], n[part], m, out);
}

/* llama.cpp's KV view for a cache holding pos + 1 cells: padded to 256, capped at n_ctx. */
static int ref_n_kv(const pn_qwen4exp_oracle *o, int pos) {
    const int used = ((pos + 1 + 255) / 256) * 256;
    const int n = used > 256 ? used : 256;
    return n < o->ref_ctx ? n : o->ref_ctx;
}

/* Every query head through the flash-attention kernel the reference's ubatch picks. */
static void attend(const pn_qwen4exp_oracle *o, const qo_qsa_state *st, int pos,
                   const uint8_t *keep, const float *qf, float *pre) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int hd = hp->head_dim_k, nh = hp->n_head, nkv = hp->n_head_kv;
    const int n_kv = ref_n_kv(o, pos);
    const int split = o->ub_size == 1 && n_kv >= PN_ORACLE_FA_SPLIT_KV_MIN;
    const pn_oracle_fa_kernel kern = o->ub_size >= PN_ORACLE_FA_TILE_Q ? PN_ORACLE_FA_TILED
                                                                       : PN_ORACLE_FA_ONE_CHUNK;
    const size_t stride = (size_t)nkv * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nh; h++) {
        const size_t off = (size_t)(h / (nh / nkv)) * hd;
        const float *q = qf + (size_t)h * 2 * hd;
        if (split)
            pn_oracle_flash_attn_row_split(hd, n_kv, o->ref_threads, pos + 1, st->k + off,
                                           st->v + off, stride, keep, q, scale,
                                           pre + (size_t)h * hd);
        else
            pn_oracle_flash_attn_row(kern, hd, pos + 1, st->k + off, st->v + off, stride, keep,
                                     q, scale, pre + (size_t)h * hd);
    }
}

int qo_qsa(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, qo_qsa_state *st, int pos,
           const float *m, float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int hd = hp->head_dim_k, nh = hp->n_head, nkv = hp->n_head_kv;
    float *qf = o->buf[3], *kv = o->buf[4], *pre = o->buf[5];
    uint8_t *keep = (uint8_t *)o->buf[2] + 64 * sizeof(float);
    if (hd > 1024 || indexer_keys(o, l, il, st, pos, m) != 0 ||
        indexer_select(o, l, il, st, pos, m, keep) != 0)
        return -1;
    if (qsa_proj(o, l, 0, m, qf) != 0)
        return -1;
    norm_rope_heads(hp, nh, hd, 2 * hd, &l->attn_q_norm, pos, qf);
    if (qsa_proj(o, l, 1, m, kv) != 0)
        return -1;
    norm_rope_heads(hp, nkv, hd, hd, &l->attn_k_norm, pos, kv);
    to_f16(nkv * hd, kv, st->k + (size_t)pos * nkv * hd);
    if (qsa_proj(o, l, 2, m, kv) != 0)
        return -1;
    to_f16(nkv * hd, kv, st->v + (size_t)pos * nkv * hd);
    attend(o, st, pos, keep, qf, pre);
    qo_tap(o, "attn_pregate", il, pre, (size_t)nh * hd);
    for (int h = 0; h < nh; h++)
        for (int i = 0; i < hd; i++)
            pre[(size_t)h * hd + i] = pre[(size_t)h * hd + i] *
                                      pn_oracle_sigmoid(qf[(size_t)h * 2 * hd + hd + i]);
    qo_tap(o, "attn_gated", il, pre, (size_t)nh * hd);
    if (qo_matvec(o, &l->attn_output, 0, 0, pre, out) != 0)
        return -1;
    qo_tap(o, "attn_output", il, out, (size_t)hp->n_embd);
    return 0;
}
