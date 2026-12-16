/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_load.c
 * @brief  qwen4exp hyperparameters, tensor name map (merged and split forms), engram shard.
 *
 * Written from the Qwen4 port spec (§2 architecture, §3 GGUF forms) and the published
 * file's key/tensor census; llama.cpp's loader was read only to check names.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/core/ingot_ggml.h"

/* ============================================================
 * Metadata readers (every required key missing is an error naming it)
 * ============================================================ */

#define Q4_KEY(buf, name) snprintf(buf, sizeof(buf), "qwen4exp.%s", name)

/* An integer key of any integer type. Returns 1 found, 0 absent, -1 not an integer. */
static int kv_int(pn_gguf_file *g, const char *key, int64_t *out) {
    const pn_gguf_kv *kv = pn_gguf_find_kv(g, key);
    if (!kv)
        return 0;
    switch (kv->type) {
    case GGUF_TYPE_UINT8:  *out = kv->value.u8; return 1;
    case GGUF_TYPE_INT8:   *out = kv->value.i8; return 1;
    case GGUF_TYPE_UINT16: *out = kv->value.u16; return 1;
    case GGUF_TYPE_INT16:  *out = kv->value.i16; return 1;
    case GGUF_TYPE_UINT32: *out = kv->value.u32; return 1;
    case GGUF_TYPE_INT32:  *out = kv->value.i32; return 1;
    case GGUF_TYPE_UINT64: *out = (int64_t)kv->value.u64; return 1;
    case GGUF_TYPE_INT64:  *out = kv->value.i64; return 1;
    default:
        fprintf(stderr, "qwen4exp: key %s is not an integer\n", key);
        return -1;
    }
}

/* qwen4exp.<name> as an int > 0 (>= 0 when allow_zero). def < 0 means required. */
static int hp_int(pn_gguf_file *g, const char *name, int def, int allow_zero, int *out) {
    char key[128];
    int64_t v = 0;
    Q4_KEY(key, name);
    int found = kv_int(g, key, &v);
    if (found < 0)
        return -1;
    if (!found) {
        if (def < 0) {
            fprintf(stderr, "qwen4exp: missing key %s\n", key);
            return -1;
        }
        v = def;
    }
    if (v < 0 || v > 0x7fffffff || (v == 0 && !allow_zero)) {
        fprintf(stderr, "qwen4exp: key %s = %lld is out of range\n", key, (long long)v);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int hp_f32(pn_gguf_file *g, const char *name, float *out) {
    char key[128];
    Q4_KEY(key, name);
    const pn_gguf_kv *kv = pn_gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_FLOAT32) {
        fprintf(stderr, "qwen4exp: missing float32 key %s\n", key);
        return -1;
    }
    *out = kv->value.f32;
    return 0;
}

/* Element i of an integer array (u8/bool, i32/u32, u64/i64) read without alignment. */
static int64_t arr_at(const pn_gguf_arr *a, uint64_t i) {
    const uint8_t *p = a->data;
    switch (a->elem_type) {
    case GGUF_TYPE_BOOL: case GGUF_TYPE_UINT8: return p[i];
    case GGUF_TYPE_INT32: { int32_t v; memcpy(&v, p + 4 * i, 4); return v; }
    case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; }
    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: { int64_t v; memcpy(&v, p + 8 * i, 8); return v; }
    default: return -1;
    }
}

/* Element i of a UINT64 array, all 64 bits. */
static uint64_t arr_u64(const pn_gguf_arr *a, uint64_t i) {
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)a->data + 8 * i, 8);
    return v;
}

/* qwen4exp.<name> as an array of at least n_min elements of an allowed type (bitmask of
 * 1u << pn_gguf_type). NULL with a stderr line otherwise. */
static pn_gguf_arr *hp_arr(pn_gguf_file *g, const char *name, uint64_t n_min, unsigned types) {
    char key[128];
    Q4_KEY(key, name);
    pn_gguf_arr *a = pn_gguf_get_arr(g, key);
    if (!a) {
        fprintf(stderr, "qwen4exp: missing array key %s\n", key);
        return NULL;
    }
    if (!(types & (1u << a->elem_type)) || a->n < n_min) {
        fprintf(stderr, "qwen4exp: key %s has %llu elements of type %d (need >= %llu of an "
                        "allowed type)\n", key, (unsigned long long)a->n, (int)a->elem_type,
                (unsigned long long)n_min);
        free(a);
        return NULL;
    }
    return a;
}

#define T_INT32 ((1u << GGUF_TYPE_INT32) | (1u << GGUF_TYPE_UINT32))
#define T_BOOL  (1u << GGUF_TYPE_BOOL)
#define T_U64   (1u << GGUF_TYPE_UINT64)

/* ============================================================
 * Hyperparameters
 * ============================================================ */

static int read_core(pn_gguf_file *g, pn_qwen4exp_hparams *hp) {
    if (hp_int(g, "block_count", -1, 0, &hp->n_layer_all) < 0 ||
        hp_int(g, "nextn_predict_layers", 0, 1, &hp->n_nextn) < 0 ||
        hp_int(g, "context_length", 0, 1, &hp->n_ctx_train) < 0 ||
        hp_int(g, "embedding_length", -1, 0, &hp->n_embd) < 0 ||
        hp_int(g, "attention.head_count", -1, 0, &hp->n_head) < 0 ||
        hp_int(g, "attention.head_count_kv", -1, 0, &hp->n_head_kv) < 0 ||
        hp_int(g, "attention.key_length", -1, 0, &hp->head_dim_k) < 0 ||
        hp_int(g, "attention.value_length", hp->head_dim_k, 0, &hp->head_dim_v) < 0 ||
        hp_int(g, "rope.dimension_count", -1, 0, &hp->rope_dim) < 0 ||
        hp_f32(g, "rope.freq_base", &hp->rope_theta) < 0 ||
        hp_f32(g, "attention.layer_norm_rms_epsilon", &hp->rms_eps) < 0 ||
        hp_int(g, "expert_count", -1, 0, &hp->n_expert) < 0 ||
        hp_int(g, "expert_used_count", -1, 0, &hp->n_expert_used) < 0 ||
        hp_int(g, "expert_feed_forward_length", -1, 0, &hp->expert_ff) < 0 ||
        hp_int(g, "expert_shared_feed_forward_length", -1, 0, &hp->shared_ff) < 0 ||
        hp_int(g, "ssm.conv_kernel", -1, 0, &hp->ssm_conv) < 0 ||
        hp_int(g, "ssm.state_size", -1, 0, &hp->ssm_state) < 0 ||
        hp_int(g, "ssm.group_count", -1, 0, &hp->ssm_n_group) < 0 ||
        hp_int(g, "ssm.time_step_rank", -1, 0, &hp->ssm_dt_rank) < 0 ||
        hp_int(g, "ssm.inner_size", -1, 0, &hp->ssm_inner) < 0 ||
        hp_int(g, "hyper_connection.count", -1, 0, &hp->hc_count) < 0 ||
        hp_int(g, "hyper_connection.low_rank", -1, 0, &hp->hc_low_rank) < 0 ||
        hp_int(g, "attention.indexer.head_count", -1, 0, &hp->idx_n_head) < 0 ||
        hp_int(g, "attention.indexer.key_length", -1, 0, &hp->idx_head_dim) < 0 ||
        hp_int(g, "attention.indexer.top_k", -1, 0, &hp->idx_top_k) < 0)
        return -1;
    if (hp->n_layer_all > PN_QWEN4EXP_MAX_LAYERS || hp->n_nextn >= hp->n_layer_all) {
        fprintf(stderr, "qwen4exp: block_count %d / nextn %d out of range\n", hp->n_layer_all,
                hp->n_nextn);
        return -1;
    }
    hp->n_layer = hp->n_layer_all - hp->n_nextn;
    if (hp->hc_count < 2 || hp->ssm_inner != hp->ssm_state * hp->ssm_dt_rank ||
        hp->ssm_dt_rank % hp->ssm_n_group != 0 || hp->n_head % hp->n_head_kv != 0 ||
        hp->n_expert_used > hp->n_expert || hp->rope_dim > hp->head_dim_k) {
        fprintf(stderr, "qwen4exp: inconsistent hparams (hc %d, ssm inner %d vs %d x %d, "
                        "heads %d/%d, experts %d/%d, rope %d/%d)\n", hp->hc_count,
                hp->ssm_inner, hp->ssm_state, hp->ssm_dt_rank, hp->n_head, hp->n_head_kv,
                hp->n_expert_used, hp->n_expert, hp->rope_dim, hp->head_dim_k);
        return -1;
    }
    return 0;
}

/* Rope sections, layer types and the single indexer compress ratio. */
static int read_layers(pn_gguf_file *g, pn_qwen4exp_hparams *hp) {
    int rc = -1;
    pn_gguf_arr *sec = hp_arr(g, "rope.dimension_sections", 1, T_INT32);
    pn_gguf_arr *rec = hp_arr(g, "attention.recurrent_layers", (uint64_t)hp->n_layer_all, T_BOOL);
    pn_gguf_arr *cr = hp_arr(g, "attention.compress_ratios", (uint64_t)hp->n_layer_all, T_INT32);
    if (!sec || !rec || !cr)
        goto cleanup;
    for (uint64_t i = 0; i < 4; i++)
        hp->rope_sections[i] = i < sec->n ? (int)arr_at(sec, i) : 0;
    hp->compress_ratio = 0;
    for (int il = 0; il < hp->n_layer_all; il++) {
        hp->is_recurrent[il] = arr_at(rec, (uint64_t)il) != 0;
        const int64_t r = arr_at(cr, (uint64_t)il);
        if ((r != 0) == hp->is_recurrent[il] || (il >= hp->n_layer && hp->is_recurrent[il]) ||
            (r != 0 && hp->compress_ratio != 0 && r != hp->compress_ratio)) {
            fprintf(stderr, "qwen4exp: layer %d: recurrent=%d with compress ratio %lld "
                            "(sparse-attention layers, and only they, share one ratio; the "
                            "MTP block is sparse attention)\n", il, hp->is_recurrent[il],
                    (long long)r);
            goto cleanup;
        }
        if (r != 0)
            hp->compress_ratio = (int)r;
    }
    if (hp->compress_ratio < 2 || hp->idx_top_k % hp->compress_ratio != 0) {
        fprintf(stderr, "qwen4exp: compress ratio %d must be > 1 and divide the budget %d\n",
                hp->compress_ratio, hp->idx_top_k);
        goto cleanup;
    }
    rc = 0;

cleanup:
    free(sec);
    free(rec);
    free(cr);
    return rc;
}

/* PLE (engram) keys. No qwen4exp.ple.layers key = no PLE (ple_layer -1). */
static int read_ple(pn_gguf_file *g, pn_qwen4exp_hparams *hp) {
    int rc = -1, eos = 0, img = 0;
    pn_gguf_arr *layers = NULL, *mult = NULL, *off = NULL, *voc = NULL;
    hp->ple_layer = -1;
    if (!pn_gguf_find_kv(g, "qwen4exp.ple.layers"))
        return 0;
    layers = hp_arr(g, "ple.layers", 1, T_INT32);
    if (!layers || layers->n != 1 ||
        hp_int(g, "ple.ngram_size", -1, 0, &hp->ple_ngram) < 0 ||
        hp_int(g, "ple.heads_per_ngram", -1, 0, &hp->ple_heads_per_ngram) < 0 ||
        hp_int(g, "ple.conv_kernel", -1, 0, &hp->ple_conv_kernel) < 0 ||
        hp_int(g, "ple.eos_token_id", -1, 1, &eos) < 0 ||
        hp_int(g, "ple.image_token_id", eos, 1, &img) < 0 ||
        hp_int(g, "embedding_length_per_layer_input", -1, 0, &hp->ple_head_dim) < 0) {
        if (layers && layers->n != 1)
            fprintf(stderr, "qwen4exp: exactly one PLE layer is supported\n");
        goto cleanup;
    }
    hp->ple_layer = (int)arr_at(layers, 0);
    hp->ple_eos = (uint32_t)eos;
    hp->ple_image_token = (uint32_t)img;
    hp->ple_dilation = hp->ple_ngram;
    hp->ple_n_heads = (hp->ple_ngram - 1) * hp->ple_heads_per_ngram;
    if (hp->ple_layer < 0 || hp->ple_layer >= hp->n_layer || !hp->is_recurrent[hp->ple_layer] ||
        hp->ple_ngram < 2 || hp->ple_ngram > PN_QWEN4EXP_MAX_NGRAM ||
        hp->ple_n_heads > PN_QWEN4EXP_MAX_PLE_HEADS ||
        hp->ple_n_heads * hp->ple_head_dim != hp->n_embd) {
        fprintf(stderr, "qwen4exp: PLE layer %d, n-gram %d, %d heads x %d (must be one GDN "
                        "layer, heads x dim = n_embd %d)\n", hp->ple_layer, hp->ple_ngram,
                hp->ple_n_heads, hp->ple_head_dim, hp->n_embd);
        goto cleanup;
    }
    /* hash constants: UINT64 only, never through float */
    mult = hp_arr(g, "ple.layer_multipliers", (uint64_t)hp->ple_ngram, T_U64);
    off = hp_arr(g, "ple.head_offsets", (uint64_t)hp->ple_n_heads, T_U64);
    voc = hp_arr(g, "ple.head_vocab_sizes", (uint64_t)hp->ple_n_heads, T_U64);
    if (!mult || !off || !voc)
        goto cleanup;
    hp->ple_rows_min = 0;
    for (int i = 0; i < hp->ple_ngram; i++)
        hp->ple_multipliers[i] = arr_u64(mult, (uint64_t)i);
    for (int h = 0; h < hp->ple_n_heads; h++) {
        hp->ple_head_offsets[h] = arr_u64(off, (uint64_t)h);
        hp->ple_head_vocab[h] = arr_u64(voc, (uint64_t)h);
        const uint64_t end = hp->ple_head_offsets[h] + hp->ple_head_vocab[h];
        if (hp->ple_head_vocab[h] == 0 || end < hp->ple_head_offsets[h]) {
            fprintf(stderr, "qwen4exp: PLE head %d has an empty or wrapping row range\n", h);
            goto cleanup;
        }
        if (end > hp->ple_rows_min)
            hp->ple_rows_min = end;
    }
    rc = 0;

cleanup:
    free(layers);
    free(mult);
    free(off);
    free(voc);
    return rc;
}

/* Vocab size from token_embd's rows, else from the tokenizer's token list. */
static int read_vocab(pn_gguf_file *g, pn_qwen4exp_hparams *hp) {
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, "token_embd.weight");
    if (t && t->n_dims == 2) {
        hp->n_vocab = (int)t->dims[1];
        return 0;
    }
    const uint64_t n = pn_gguf_get_arr_n(g, "tokenizer.ggml.tokens");
    if (n == 0 || n > 0x7fffffff) {
        fprintf(stderr, "qwen4exp: no token_embd.weight and no tokenizer.ggml.tokens\n");
        return -1;
    }
    hp->n_vocab = (int)n;
    return 0;
}

int pn_qwen4exp_read_hparams(pn_gguf_file *gguf, pn_qwen4exp_hparams *hp) {
    if (!gguf || !hp)
        return -1;
    memset(hp, 0, sizeof(*hp));
    const char *arch = pn_gguf_get_str(gguf, "general.architecture");
    if (!arch || strcmp(arch, "qwen4exp") != 0) {
        fprintf(stderr, "qwen4exp: general.architecture is %s, not qwen4exp\n",
                arch ? arch : "(missing)");
        return -1;
    }
    if (read_core(gguf, hp) < 0 || read_layers(gguf, hp) < 0 || read_ple(gguf, hp) < 0 ||
        read_vocab(gguf, hp) < 0)
        return -1;
    return 0;
}

/* ============================================================
 * Tensor binding
 * ============================================================ */

/* What a tensor must look like: exact dims (trailing 1s ignored), or only its element
 * count (gamma vectors a file may store flat or as [n_embd, hc]). */
typedef struct {
    int n_dims;
    uint64_t ne[3];
    int numel_only;
} shape;

#define SHAPE1(a)       ((shape){ 1, { (a), 1, 1 }, 0 })
#define SHAPE2(a, b)    ((shape){ 2, { (a), (b), 1 }, 0 })
#define SHAPE3(a, b, c) ((shape){ 3, { (a), (b), (c) }, 0 })
#define NUMEL(n)        ((shape){ 1, { (n), 1, 1 }, 1 })

static int effective_dims(const uint64_t *ne, int n) {
    while (n > 1 && ne[n - 1] == 1)
        n--;
    return n;
}

static int shape_ok(const pn_gguf_tensor_info *t, shape want) {
    uint64_t have = 1, need = want.ne[0] * want.ne[1] * want.ne[2];
    for (uint32_t d = 0; d < t->n_dims; d++)
        have *= t->dims[d];
    if (want.numel_only)
        return have == need;
    if (effective_dims(t->dims, (int)t->n_dims) != effective_dims(want.ne, want.n_dims))
        return 0;
    for (int d = 0; d < effective_dims(want.ne, want.n_dims); d++)
        if (t->dims[d] != want.ne[d])
            return 0;
    return 1;
}

/* Bind `name` if present and well-shaped. 1 bound, 0 absent, -1 bad shape (stderr). */
static int bind_opt(pn_gguf_file *g, const char *name, shape want, pn_qwen4exp_tensor *out) {
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, name);
    if (!t)
        return 0;
    const int blk = pn_gguf_block_size(t->type);
    if (blk <= 0 || t->dims[0] % (uint64_t)blk != 0) {
        fprintf(stderr, "qwen4exp: tensor %s: type %d with rows of %llu is not whole blocks\n",
                name, (int)t->type, (unsigned long long)t->dims[0]);
        return -1;
    }
    if (!shape_ok(t, want)) {
        fprintf(stderr, "qwen4exp: tensor %s has shape %llux%llux%llu, expected %llux%llux%llu\n",
                name, (unsigned long long)t->dims[0],
                (unsigned long long)(t->n_dims > 1 ? t->dims[1] : 1),
                (unsigned long long)(t->n_dims > 2 ? t->dims[2] : 1),
                (unsigned long long)want.ne[0], (unsigned long long)want.ne[1],
                (unsigned long long)want.ne[2]);
        return -1;
    }
    out->data = pn_gguf_tensor_data(g, name);
    out->type = t->type;
    out->n_dims = (int)t->n_dims;
    memset(out->ne, 0, sizeof(out->ne));
    for (uint32_t d = 0; d < t->n_dims && d < 4; d++)
        out->ne[d] = t->dims[d];
    return out->data ? 1 : -1;
}

/* Name of block tensor `suffix` (il < 0: a model-level tensor). */
static void tname(char *buf, size_t n, int il, const char *suffix) {
    if (il < 0)
        snprintf(buf, n, "%s", suffix);
    else
        snprintf(buf, n, "blk.%d.%s", il, suffix);
}

static int bind_req(pn_gguf_file *g, int il, const char *suffix, shape want,
                    pn_qwen4exp_tensor *out) {
    char name[128];
    tname(name, sizeof(name), il, suffix);
    int r = bind_opt(g, name, want, out);
    if (r == 0)
        fprintf(stderr, "qwen4exp: missing tensor %s\n", name);
    return r == 1 ? 0 : -1;
}

/* The merged tensor, else every part. A missing part is named with the merged name. */
static int bind_parts(pn_gguf_file *g, int il, const char *merged_suffix, shape merged_shape,
                      pn_qwen4exp_tensor *merged, int n_parts, const char *const *suffixes,
                      const shape *shapes, pn_qwen4exp_tensor *const *parts) {
    char name[128], alt[128];
    tname(name, sizeof(name), il, merged_suffix);
    int r = bind_opt(g, name, merged_shape, merged);
    if (r != 0)
        return r == 1 ? 0 : -1;
    for (int p = 0; p < n_parts; p++) {
        tname(alt, sizeof(alt), il, suffixes[p]);
        int rp = bind_opt(g, alt, shapes[p], parts[p]);
        if (rp == 0)
            fprintf(stderr, "qwen4exp: missing tensor %s (or the merged %s)\n", alt, name);
        if (rp != 1)
            return -1;
    }
    return 0;
}

/* merged [a | b] by rows, or a and b */
static int bind_pair(pn_gguf_file *g, int il, const char *merged, const char *a, const char *b,
                     uint64_t ne0, uint64_t rows_a, uint64_t rows_b, pn_qwen4exp_tensor *tm,
                     pn_qwen4exp_tensor *ta, pn_qwen4exp_tensor *tb) {
    const char *const sfx[2] = { a, b };
    const shape shp[2] = { SHAPE2(ne0, rows_a), SHAPE2(ne0, rows_b) };
    pn_qwen4exp_tensor *const out[2] = { ta, tb };
    return bind_parts(g, il, merged, SHAPE2(ne0, rows_a + rows_b), tm, 2, sfx, shp, out);
}

static int bind_hc(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, int ffn,
                   pn_qwen4exp_layer *l) {
    const uint64_t hcd = (uint64_t)hp->hc_count * hp->n_embd, lr = (uint64_t)hp->hc_low_rank;
    char norm[32], up[32], m[40], d[32], j[32];
    const char *w = ffn ? "ffn" : "attn";
    snprintf(norm, sizeof(norm), "hc_%s_norm.weight", w);
    snprintf(up, sizeof(up), "hc_%s_up.weight", w);
    snprintf(m, sizeof(m), "hc_%s_down_inject.weight", w);
    snprintf(d, sizeof(d), "hc_%s_down.weight", w);
    snprintf(j, sizeof(j), "hc_%s_inject.weight", w);
    if (bind_req(g, il, norm, NUMEL(hcd), ffn ? &l->hc_ffn_norm : &l->hc_attn_norm) < 0 ||
        bind_req(g, il, up, SHAPE2(lr, hcd), ffn ? &l->hc_ffn_up : &l->hc_attn_up) < 0)
        return -1;
    return bind_pair(g, il, m, d, j, hcd, lr, (uint64_t)hp->hc_count,
                     ffn ? &l->hc_ffn_down_inject : &l->hc_attn_down_inject,
                     ffn ? &l->hc_ffn_down : &l->hc_attn_down,
                     ffn ? &l->hc_ffn_inject : &l->hc_attn_inject);
}

static int bind_gdn(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, pn_qwen4exp_layer *l) {
    const uint64_t e = (uint64_t)hp->n_embd, dt = (uint64_t)hp->ssm_dt_rank;
    const uint64_t key = (uint64_t)hp->ssm_state * hp->ssm_n_group, val = (uint64_t)hp->ssm_inner;
    const uint64_t conv = 2 * key + val;
    if (bind_pair(g, il, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", e, conv,
                  val, &l->attn_qkv_gate, &l->attn_qkv, &l->attn_gate) < 0 ||
        bind_req(g, il, "ssm_conv1d.weight", SHAPE2((uint64_t)hp->ssm_conv, conv),
                 &l->ssm_conv1d) < 0 ||
        bind_req(g, il, "ssm_dt.bias", SHAPE1(dt), &l->ssm_dt) < 0 ||
        bind_req(g, il, "ssm_a", SHAPE1(dt), &l->ssm_a) < 0 ||
        bind_pair(g, il, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", e, dt, dt,
                  &l->ssm_beta_alpha, &l->ssm_beta, &l->ssm_alpha) < 0 ||
        bind_req(g, il, "ssm_norm.weight", SHAPE1((uint64_t)hp->ssm_state), &l->ssm_norm) < 0 ||
        bind_req(g, il, "ssm_out.weight", SHAPE2(val, e), &l->ssm_out) < 0)
        return -1;
    return 0;
}

static int bind_qsa(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, pn_qwen4exp_layer *l) {
    const uint64_t e = (uint64_t)hp->n_embd, hd = (uint64_t)hp->head_dim_k;
    const uint64_t q = 2 * hd * (uint64_t)hp->n_head;   /* per head [q | gate] */
    const uint64_t k = hd * (uint64_t)hp->n_head_kv, v = (uint64_t)hp->head_dim_v * hp->n_head_kv;
    const uint64_t id = (uint64_t)hp->idx_head_dim;
    const char *const sfx[3] = { "attn_q.weight", "attn_k.weight", "attn_v.weight" };
    const shape shp[3] = { SHAPE2(e, q), SHAPE2(e, k), SHAPE2(e, v) };
    pn_qwen4exp_tensor *const out[3] = { &l->attn_q, &l->attn_k, &l->attn_v };
    if (bind_parts(g, il, "attn_qkv.weight", SHAPE2(e, q + k + v), &l->attn_qkv, 3, sfx, shp,
                   out) < 0 ||
        bind_req(g, il, "attn_output.weight", SHAPE2(hd * (uint64_t)hp->n_head, e),
                 &l->attn_output) < 0 ||
        bind_req(g, il, "attn_q_norm.weight", SHAPE1(hd), &l->attn_q_norm) < 0 ||
        bind_req(g, il, "attn_k_norm.weight", SHAPE1(hd), &l->attn_k_norm) < 0 ||
        bind_req(g, il, "indexer.q_proj.weight", SHAPE2(e, id * (uint64_t)hp->idx_n_head),
                 &l->idx_q_proj) < 0 ||
        bind_req(g, il, "indexer.k_proj.weight", SHAPE2(e, id), &l->idx_k_proj) < 0 ||
        bind_req(g, il, "indexer.q_norm.weight", SHAPE1(id), &l->idx_q_norm) < 0 ||
        bind_req(g, il, "indexer.k_norm.weight", SHAPE1(id), &l->idx_k_norm) < 0)
        return -1;
    return 0;
}

static int bind_ple(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, pn_qwen4exp_layer *l) {
    const uint64_t e = (uint64_t)hp->n_embd, hcd = (uint64_t)hp->hc_count * hp->n_embd;
    if (bind_req(g, il, "ple_key.weight", SHAPE2(e, hcd), &l->ple_key) < 0 ||
        bind_req(g, il, "ple_value.weight", SHAPE2(e, e), &l->ple_value) < 0 ||
        bind_req(g, il, "ple_norm_key.weight", NUMEL(hcd), &l->ple_norm_key) < 0 ||
        bind_req(g, il, "ple_norm_query.weight", NUMEL(hcd), &l->ple_norm_query) < 0 ||
        bind_req(g, il, "ple_norm_conv.weight", NUMEL(hcd), &l->ple_norm_conv) < 0 ||
        bind_req(g, il, "ple_conv1d.weight", SHAPE2((uint64_t)hp->ple_conv_kernel, hcd),
                 &l->ple_conv1d) < 0)
        return -1;
    return 0;
}

static int bind_moe(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, pn_qwen4exp_layer *l) {
    const uint64_t e = (uint64_t)hp->n_embd, ne = (uint64_t)hp->n_expert;
    const uint64_t ff = (uint64_t)hp->expert_ff, sff = (uint64_t)hp->shared_ff;
    const char *const sfx[2] = { "ffn_gate_exps.weight", "ffn_up_exps.weight" };
    const shape shp[2] = { SHAPE3(e, ff, ne), SHAPE3(e, ff, ne) };
    pn_qwen4exp_tensor *const out[2] = { &l->ffn_gate_exps, &l->ffn_up_exps };
    if (bind_req(g, il, "ffn_gate_inp.weight", SHAPE2(e, ne), &l->ffn_gate_inp) < 0 ||
        bind_parts(g, il, "ffn_gate_up_exps.weight", SHAPE3(e, 2 * ff, ne), &l->ffn_gate_up_exps,
                   2, sfx, shp, out) < 0 ||
        bind_req(g, il, "ffn_down_exps.weight", SHAPE3(ff, e, ne), &l->ffn_down_exps) < 0 ||
        bind_req(g, il, "ffn_gate_inp_shexp.weight", SHAPE1(e), &l->ffn_gate_inp_shexp) < 0 ||
        bind_req(g, il, "ffn_gate_shexp.weight", SHAPE2(e, sff), &l->ffn_gate_shexp) < 0 ||
        bind_req(g, il, "ffn_up_shexp.weight", SHAPE2(e, sff), &l->ffn_up_shexp) < 0 ||
        bind_req(g, il, "ffn_down_shexp.weight", SHAPE2(sff, e), &l->ffn_down_shexp) < 0)
        return -1;
    return 0;
}

static int bind_mtp_extras(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il,
                           pn_qwen4exp_layer *l) {
    const uint64_t e = (uint64_t)hp->n_embd, hcd = (uint64_t)hp->hc_count * hp->n_embd;
    const uint64_t lr = (uint64_t)hp->hc_low_rank;
    if (bind_req(g, il, "nextn.eh_proj.weight", SHAPE2(2 * e, e), &l->eh_proj) < 0 ||
        bind_req(g, il, "nextn.enorm.weight", SHAPE1(e), &l->enorm) < 0 ||
        bind_req(g, il, "nextn.hnorm.weight", NUMEL(hcd), &l->hnorm) < 0 ||
        bind_req(g, il, "nextn.hc_head_norm.weight", NUMEL(hcd), &l->hc_head_norm) < 0 ||
        bind_req(g, il, "nextn.hc_head_down.weight", SHAPE2(hcd, lr), &l->hc_head_down) < 0 ||
        bind_req(g, il, "nextn.hc_head_up.weight", SHAPE2(lr, hcd), &l->hc_head_up) < 0)
        return -1;
    return 0;
}

/* Every tensor of block il: a trunk layer, or (is_mtp) the MTP block. */
static int bind_block(pn_gguf_file *g, const pn_qwen4exp_hparams *hp, int il, int is_mtp,
                      pn_qwen4exp_layer *l) {
    memset(l, 0, sizeof(*l));
    if (bind_hc(g, hp, il, 0, l) < 0 || bind_hc(g, hp, il, 1, l) < 0 ||
        (hp->is_recurrent[il] ? bind_gdn(g, hp, il, l) : bind_qsa(g, hp, il, l)) < 0 ||
        (!is_mtp && il == hp->ple_layer && bind_ple(g, hp, il, l) < 0) ||
        bind_moe(g, hp, il, l) < 0 || (is_mtp && bind_mtp_extras(g, hp, il, l) < 0))
        return -1;
    return 0;
}

/* ============================================================
 * Model
 * ============================================================ */

static int bind_model_tensors(pn_gguf_file *g, pn_qwen4exp_model *m) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const uint64_t e = (uint64_t)hp->n_embd, hcd = (uint64_t)hp->hc_count * hp->n_embd;
    const uint64_t lr = (uint64_t)hp->hc_low_rank;
    if (bind_req(g, -1, "token_embd.weight", SHAPE2(e, (uint64_t)hp->n_vocab), &m->token_embd) < 0)
        return -1;
    int r = bind_opt(g, "output.weight", SHAPE2(e, (uint64_t)hp->n_vocab), &m->output);
    if (r < 0)
        return -1;
    if (r == 0)
        m->output = m->token_embd;   /* tied head */
    if (bind_req(g, -1, "output_hc_norm.weight", NUMEL(hcd), &m->output_hc_norm) < 0 ||
        bind_req(g, -1, "output_hc_down.weight", SHAPE2(hcd, lr), &m->output_hc_down) < 0 ||
        bind_req(g, -1, "output_hc_up.weight", SHAPE2(lr, hcd), &m->output_hc_up) < 0)
        return -1;
    for (int il = 0; il < hp->n_layer; il++)
        if (bind_block(g, hp, il, 0, &m->layers[il]) < 0)
            return -1;
    if (hp->n_nextn > 0) {
        if (bind_block(g, hp, hp->n_layer, 1, &m->mtp) < 0)
            return -1;
        m->has_mtp = 1;
    }
    return 0;
}

#define ENGRAM_NAME "per_layer_token_embd.weight"

/* The engram table from the shard as an .ingot file: Ingot mode 3 Q8_0 with row access (each
 * row decodes alone: here on the CPU, and on the engram dies). */
static int bind_engram_ingot(const char *path, pn_qwen4exp_model *m) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const ingot_dtype q8 = (ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0);
    size_t i = 0;
    uint64_t size = 0;
    if (ingot_reader_open(path, &m->engram_ingot) != 0 ||
        ingot_reader_find(m->engram_ingot, ENGRAM_NAME, &i) != 0) {
        fprintf(stderr, "qwen4exp: cannot read %s from the engram .ingot %s\n", ENGRAM_NAME, path);
        return -1;
    }
    const ingot_entry *e = ingot_reader_entry(m->engram_ingot, i);
    const uint8_t *p = ingot_reader_payload(m->engram_ingot, i, &size);
    if (e->dtype != q8 || e->mode != INGOT_MODE_QUANT || e->ndim != 2 ||
        e->shape[1] != (uint64_t)hp->ple_head_dim || e->shape[0] < hp->ple_rows_min ||
        size < INGOT_PAYLOAD_FRAME_BYTES ||
        ingot_qrow_reader_open(q8, e->shape[0], e->shape[1], p + INGOT_PAYLOAD_FRAME_BYTES,
                               size - INGOT_PAYLOAD_FRAME_BYTES, &m->engram_rows) != 0) {
        fprintf(stderr, "qwen4exp: %s in %s is not a Q8_0 row access table of %d-wide rows "
                        "(ingot encode --row-access %s)\n", ENGRAM_NAME, path, hp->ple_head_dim,
                ENGRAM_NAME);
        return -1;
    }
    m->engram = (pn_qwen4exp_tensor){.type = GGUF_QUANT_Q8_0, .n_dims = 2,
                                     .ne = {e->shape[1], e->shape[0]}, .coded = m->engram_rows};
    return 0;
}

/* The engram table from the trunk file, or from the shard at `path` (never both): a GGUF or its
 * .ingot (found by magic). */
static int bind_engram(pn_gguf_file *g, const char *path, pn_qwen4exp_model *m) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const shape want = SHAPE2((uint64_t)hp->ple_head_dim, 0);
    const int in_trunk = pn_gguf_find_tensor(g, ENGRAM_NAME) != NULL;
    if (hp->ple_layer < 0) {
        if (path)
            fprintf(stderr, "qwen4exp: the model has no PLE layer; --engram %s is not used\n",
                    path);
        return path ? -1 : 0;
    }
    if (in_trunk && path) {
        fprintf(stderr, "qwen4exp: %s is in both the model file and %s\n", ENGRAM_NAME, path);
        return -1;
    }
    if (!in_trunk && !path) {
        fprintf(stderr, "qwen4exp: missing tensor %s: the model file does not hold the engram "
                        "table; pass its GGUF with --engram (shard 2 of a split)\n", ENGRAM_NAME);
        return -1;
    }
    pn_gguf_file *src = g;
    if (path && ingot_reader_probe(path, NULL) == 1)
        return bind_engram_ingot(path, m);
    if (path) {
        m->engram_file = pn_gguf_open(path);
        if (!m->engram_file) {
            fprintf(stderr, "qwen4exp: cannot open the engram GGUF %s\n", path);
            return -1;
        }
        src = m->engram_file;
    }
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(src, ENGRAM_NAME);
    if (!t) {
        fprintf(stderr, "qwen4exp: missing tensor %s in %s\n", ENGRAM_NAME, path);
        return -1;
    }
    if (t->n_dims != 2 || t->dims[0] != want.ne[0] || t->dims[1] < hp->ple_rows_min) {
        fprintf(stderr, "qwen4exp: %s is %llux%llu; needs %llu x >= %llu rows\n", ENGRAM_NAME,
                (unsigned long long)t->dims[0],
                (unsigned long long)(t->n_dims > 1 ? t->dims[1] : 0),
                (unsigned long long)want.ne[0], (unsigned long long)hp->ple_rows_min);
        return -1;
    }
    return bind_opt(src, ENGRAM_NAME, SHAPE2(t->dims[0], t->dims[1]), &m->engram) == 1 ? 0 : -1;
}

pn_qwen4exp_model *pn_qwen4exp_load(pn_gguf_file *gguf, const char *engram_path) {
    if (!gguf)
        return NULL;
    pn_qwen4exp_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    if (pn_qwen4exp_read_hparams(gguf, &m->hp) < 0)
        goto fail;
    m->trunk_file = gguf;
    m->layers = calloc((size_t)m->hp.n_layer, sizeof(*m->layers));
    if (!m->layers || bind_model_tensors(gguf, m) < 0 || bind_engram(gguf, engram_path, m) < 0)
        goto fail;
    return m;

fail:
    pn_qwen4exp_free(m);
    return NULL;
}

/* The MTP file must describe the same trunk it extends. */
static int same_model(const pn_qwen4exp_hparams *a, const pn_qwen4exp_hparams *b) {
    return a->n_layer == b->n_layer && a->n_embd == b->n_embd && a->n_vocab == b->n_vocab &&
           a->hc_count == b->hc_count && a->hc_low_rank == b->hc_low_rank &&
           a->n_head == b->n_head && a->n_head_kv == b->n_head_kv &&
           a->head_dim_k == b->head_dim_k && a->n_expert == b->n_expert &&
           a->expert_ff == b->expert_ff && a->idx_head_dim == b->idx_head_dim;
}

int pn_qwen4exp_bind_mtp_file(pn_qwen4exp_model *model, pn_gguf_file *mtp_gguf) {
    pn_qwen4exp_hparams hp;
    pn_qwen4exp_layer l;
    if (!model || !mtp_gguf)
        return -1;
    if (model->has_mtp) {
        fprintf(stderr, "qwen4exp: the model already has an MTP block\n");
        return -1;
    }
    if (pn_qwen4exp_read_hparams(mtp_gguf, &hp) < 0)
        return -1;
    if (hp.n_nextn != 1 || !same_model(&hp, &model->hp)) {
        fprintf(stderr, "qwen4exp: the MTP file (block_count %d, nextn %d) does not extend "
                        "this %d-layer model\n", hp.n_layer_all, hp.n_nextn, model->hp.n_layer);
        return -1;
    }
    if (bind_block(mtp_gguf, &hp, hp.n_layer, 1, &l) < 0)
        return -1;
    model->mtp = l;
    model->has_mtp = 1;
    model->mtp_file = mtp_gguf;
    return 0;
}

void pn_qwen4exp_free(pn_qwen4exp_model *model) {
    if (!model)
        return;
    if (model->engram_file)
        pn_gguf_close(model->engram_file);
    ingot_qrow_reader_close(model->engram_rows);
    ingot_reader_close(model->engram_ingot);
    if (model->mtp_file)
        pn_gguf_close(model->mtp_file);
    free(model->layers);
    free(model);
}

const pn_qwen4exp_layer *pn_qwen4exp_block(const pn_qwen4exp_model *m, int il) {
    if (!m || il < 0)
        return NULL;
    if (il < m->hp.n_layer)
        return &m->layers[il];
    return il == m->hp.n_layer && m->has_mtp ? &m->mtp : NULL;
}
