/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_tiny.c
 * @brief  Tensors of the tiny `qwen4exp` model and the file writer (tests only).
 *
 * Types follow the published Q8_0 file: matmuls Q8_0, hyper-connection matrices,
 * ssm_beta_alpha, indexer projections and ple_conv1d BF16, norms / router / ssm_a / dt /
 * ssm_conv1d F32, engram Q8_0.
 */
#include "qwen4exp_tiny.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/formats/gguf_encode.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/formats/gguf_dequant.h"
#include "qwen4exp_tiny_meta.h"

typedef enum { V_WEIGHT, V_NORM, V_SSM_A, V_SMALL } value_kind;

typedef struct {
    ft_gguf_kv_buffer kv;
    ft_gguf_write_tensor *tensors;
    uint32_t n_tensors, cap_tensors;
    void **bufs;
    size_t n_bufs, cap_bufs;
    const tiny_opts *o;
    int failed;
} tiny_ctx;

static void *ctx_alloc(tiny_ctx *c, size_t bytes) {
    if (c->n_bufs == c->cap_bufs) {
        size_t want = c->cap_bufs ? c->cap_bufs * 2 : 256;
        void **grown = realloc(c->bufs, want * sizeof(*grown));
        if (!grown) {
            c->failed = 1;
            return NULL;
        }
        c->bufs = grown;
        c->cap_bufs = want;
    }
    void *p = calloc(1, bytes ? bytes : 1);
    if (!p)
        c->failed = 1;
    else
        c->bufs[c->n_bufs++] = p;
    return p;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Values for one logical tensor, seeded by its (split) name. */
static float *gen(tiny_ctx *c, const char *key, size_t n, value_kind kind) {
    float *v = ctx_alloc(c, n * sizeof(float));
    if (!v)
        return NULL;
    uint64_t s = TINY_SEED;
    for (const char *p = key; *p; p++)
        s = (s ^ (uint8_t)*p) * 0x100000001B3ull;
    for (size_t i = 0; i < n; i++) {
        float u = (float)((double)(splitmix64(&s) >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
        switch (kind) {
        case V_WEIGHT: v[i] = 0.25f * u; break;
        case V_NORM:   v[i] = 1.0f + 0.1f * u; break;
        case V_SSM_A:  v[i] = -(1.25f + u); break;
        case V_SMALL:  v[i] = 0.05f * u; break;
        }
    }
    return v;
}

static int add_tensor(tiny_ctx *c, const char *name, uint32_t nd, const uint64_t *ne,
                      pn_gguf_quant type, const void *data, size_t numel) {
    if (c->n_tensors == c->cap_tensors) {
        uint32_t want = c->cap_tensors ? c->cap_tensors * 2 : 128;
        ft_gguf_write_tensor *grown = realloc(c->tensors, want * sizeof(*grown));
        if (!grown)
            return -1;
        c->tensors = grown;
        c->cap_tensors = want;
    }
    char *copy = ctx_alloc(c, strlen(name) + 1);
    if (!copy)
        return -1;
    memcpy(copy, name, strlen(name) + 1);
    ft_gguf_write_tensor *t = &c->tensors[c->n_tensors++];
    memset(t, 0, sizeof(*t));
    t->name = copy;
    t->n_dims = nd;
    memcpy(t->dims, ne, nd * sizeof(ne[0]));
    t->ggml_type = (uint32_t)type;
    t->data = data;
    t->byte_count = pn_gguf_type_size(type, numel);
    return 0;
}

static void emit(tiny_ctx *c, const char *name, pn_gguf_quant type, uint32_t nd,
                 const uint64_t *ne, const float *vals) {
    if (c->failed || !vals || (c->o->omit && strcmp(c->o->omit, name) == 0))
        return;
    size_t numel = 1;
    for (uint32_t d = 0; d < nd; d++)
        numel *= (size_t)ne[d];
    void *data = NULL;
    if (type == GGUF_QUANT_F32) {
        data = ctx_alloc(c, numel * 4);
        if (data)
            memcpy(data, vals, numel * 4);
    } else if (type == GGUF_QUANT_BF16) {
        data = ctx_alloc(c, numel * 2);
        if (data)
            pn_encode_bf16(vals, data, numel);
    } else {
        data = ctx_alloc(c, numel / 32 * PN_Q8_0_BLOCK_BYTES);
        if (data)
            pn_encode_q8_0(vals, data, numel);
    }
    if (!data || add_tensor(c, name, nd, ne, type, data, numel) < 0)
        c->failed = 1;
}

/* A plain tensor: logical values keyed by its own name. */
static void plain(tiny_ctx *c, const char *name, pn_gguf_quant type, uint32_t nd,
                  uint64_t ne0, uint64_t ne1, uint64_t ne2, value_kind kind) {
    const uint64_t ne[3] = { ne0, ne1, ne2 };
    emit(c, name, type, nd, ne, gen(c, name, (size_t)(ne0 * ne1 * ne2), kind));
}

/* A matrix stored merged ([part0 | part1 | ...] by rows) or as its parts. */
static void parts(tiny_ctx *c, int merged, const char *merged_name, int n_parts,
                  const char *const *names, const uint64_t *rows, uint64_t ne0,
                  pn_gguf_quant type) {
    if (!merged) {
        for (int p = 0; p < n_parts; p++)
            plain(c, names[p], type, 2, ne0, rows[p], 1, V_WEIGHT);
        return;
    }
    uint64_t total = 0;
    for (int p = 0; p < n_parts; p++)
        total += rows[p];
    float *all = ctx_alloc(c, (size_t)(ne0 * total) * sizeof(float));
    if (!all)
        return;
    uint64_t at = 0;
    for (int p = 0; p < n_parts; p++) {
        const float *v = gen(c, names[p], (size_t)(ne0 * rows[p]), V_WEIGHT);
        if (!v)
            return;
        memcpy(all + at * ne0, v, (size_t)(ne0 * rows[p]) * sizeof(float));
        at += rows[p];
    }
    const uint64_t ne[2] = { ne0, total };
    emit(c, merged_name, type, 2, ne, all);
}

/* gate/up experts: merged = per expert [gate rows | up rows]. */
static void gate_up_exps(tiny_ctx *c, int merged, int il) {
    char ng[64], nu[64], nm[64];
    snprintf(ng, sizeof(ng), "blk.%d.ffn_gate_exps.weight", il);
    snprintf(nu, sizeof(nu), "blk.%d.ffn_up_exps.weight", il);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_up_exps.weight", il);
    const size_t per = (size_t)TINY_N_EMBD * TINY_EXPERT_FF;
    if (!merged) {
        plain(c, ng, GGUF_QUANT_Q8_0, 3, TINY_N_EMBD, TINY_EXPERT_FF, TINY_N_EXPERT, V_WEIGHT);
        plain(c, nu, GGUF_QUANT_Q8_0, 3, TINY_N_EMBD, TINY_EXPERT_FF, TINY_N_EXPERT, V_WEIGHT);
        return;
    }
    const float *g = gen(c, ng, per * TINY_N_EXPERT, V_WEIGHT);
    const float *u = gen(c, nu, per * TINY_N_EXPERT, V_WEIGHT);
    float *all = ctx_alloc(c, 2 * per * TINY_N_EXPERT * sizeof(float));
    if (!g || !u || !all)
        return;
    for (int e = 0; e < TINY_N_EXPERT; e++) {
        memcpy(all + (2 * e) * per, g + e * per, per * sizeof(float));
        memcpy(all + (2 * e + 1) * per, u + e * per, per * sizeof(float));
    }
    const uint64_t ne[3] = { TINY_N_EMBD, 2 * TINY_EXPERT_FF, TINY_N_EXPERT };
    emit(c, nm, GGUF_QUANT_Q8_0, 3, ne, all);
}

#define NM(buf, fmt) snprintf(buf, sizeof(buf), "blk.%d." fmt, il)

static void hc_block(tiny_ctx *c, int il, const char *which) {
    const uint64_t hcd = (uint64_t)TINY_HC * TINY_N_EMBD;
    char n[64], m[64], d[64], j[64];
    snprintf(n, sizeof(n), "blk.%d.hc_%s_norm.weight", il, which);
    plain(c, n, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
    snprintf(n, sizeof(n), "blk.%d.hc_%s_up.weight", il, which);
    plain(c, n, GGUF_QUANT_BF16, 2, TINY_HC_LR, hcd, 1, V_WEIGHT);
    snprintf(m, sizeof(m), "blk.%d.hc_%s_down_inject.weight", il, which);
    snprintf(d, sizeof(d), "blk.%d.hc_%s_down.weight", il, which);
    snprintf(j, sizeof(j), "blk.%d.hc_%s_inject.weight", il, which);
    const char *names[2] = { d, j };
    const uint64_t rows[2] = { TINY_HC_LR, TINY_HC };
    parts(c, !c->o->flip_pairs, m, 2, names, rows, hcd, GGUF_QUANT_BF16);
}

static void gdn_block(tiny_ctx *c, int il) {
    const uint64_t key = TINY_SSM_STATE * TINY_SSM_GROUP, val = TINY_SSM_INNER;
    char m[64], a[64], b[64];
    NM(m, "attn_qkv_gate.weight"); NM(a, "attn_qkv.weight"); NM(b, "attn_gate.weight");
    const char *qg[2] = { a, b };
    const uint64_t qg_rows[2] = { 2 * key + val, val };
    parts(c, !c->o->flip_pairs, m, 2, qg, qg_rows, TINY_N_EMBD, GGUF_QUANT_Q8_0);
    NM(m, "ssm_conv1d.weight");
    plain(c, m, GGUF_QUANT_F32, 2, TINY_SSM_CONV, 2 * key + val, 1, V_SMALL);
    NM(m, "ssm_dt.bias");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_SSM_DT_RANK, 1, 1, V_SMALL);
    NM(m, "ssm_a");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_SSM_DT_RANK, 1, 1, V_SSM_A);
    NM(m, "ssm_beta_alpha.weight"); NM(a, "ssm_beta.weight"); NM(b, "ssm_alpha.weight");
    const char *ba[2] = { a, b };
    const uint64_t ba_rows[2] = { TINY_SSM_DT_RANK, TINY_SSM_DT_RANK };
    parts(c, !c->o->flip_pairs, m, 2, ba, ba_rows, TINY_N_EMBD, GGUF_QUANT_BF16);
    NM(m, "ssm_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_SSM_STATE, 1, 1, V_NORM);
    NM(m, "ssm_out.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, val, TINY_N_EMBD, 1, V_WEIGHT);
}

static void qsa_block(tiny_ctx *c, int il) {
    const uint64_t q = 2 * TINY_HEAD_DIM * TINY_N_HEAD, kv = TINY_HEAD_DIM * TINY_N_HEAD_KV;
    char m[64], a[64], b[64], v[64];
    NM(m, "attn_qkv.weight"); NM(a, "attn_q.weight"); NM(b, "attn_k.weight");
    NM(v, "attn_v.weight");
    const char *names[3] = { a, b, v };
    const uint64_t rows[3] = { q, kv, kv };
    parts(c, c->o->flip_pairs, m, 3, names, rows, TINY_N_EMBD, GGUF_QUANT_Q8_0);
    NM(m, "attn_output.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_HEAD_DIM * TINY_N_HEAD, TINY_N_EMBD, 1, V_WEIGHT);
    NM(m, "attn_q_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_HEAD_DIM, 1, 1, V_NORM);
    NM(m, "attn_k_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_HEAD_DIM, 1, 1, V_NORM);
    NM(m, "indexer.q_proj.weight");
    plain(c, m, GGUF_QUANT_BF16, 2, TINY_N_EMBD, TINY_IDX_HEADS * TINY_IDX_DIM, 1, V_WEIGHT);
    NM(m, "indexer.k_proj.weight");
    plain(c, m, GGUF_QUANT_BF16, 2, TINY_N_EMBD, TINY_IDX_DIM, 1, V_WEIGHT);
    NM(m, "indexer.q_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_IDX_DIM, 1, 1, V_NORM);
    NM(m, "indexer.k_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_IDX_DIM, 1, 1, V_NORM);
}

static void ple_block(tiny_ctx *c, int il) {
    const uint64_t hcd = (uint64_t)TINY_HC * TINY_N_EMBD;
    char m[64];
    NM(m, "ple_conv1d.weight");
    plain(c, m, GGUF_QUANT_BF16, 2, TINY_PLE_CONV, hcd, 1, V_WEIGHT);
    NM(m, "ple_key.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, hcd, 1, V_WEIGHT);
    NM(m, "ple_value.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, TINY_N_EMBD, 1, V_WEIGHT);
    NM(m, "ple_norm_conv.weight");
    plain(c, m, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
    NM(m, "ple_norm_key.weight");
    plain(c, m, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
    NM(m, "ple_norm_query.weight");
    plain(c, m, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
}

static void moe_block(tiny_ctx *c, int il) {
    char m[64];
    NM(m, "ffn_gate_inp.weight");
    plain(c, m, GGUF_QUANT_F32, 2, TINY_N_EMBD, TINY_N_EXPERT, 1, V_WEIGHT);
    gate_up_exps(c, c->o->flip_pairs, il);
    NM(m, "ffn_down_exps.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 3, TINY_EXPERT_FF, TINY_N_EMBD, TINY_N_EXPERT, V_WEIGHT);
    NM(m, "ffn_gate_inp_shexp.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_N_EMBD, 1, 1, V_WEIGHT);
    NM(m, "ffn_gate_shexp.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, TINY_SHARED_FF, 1, V_WEIGHT);
    NM(m, "ffn_up_shexp.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, TINY_SHARED_FF, 1, V_WEIGHT);
    NM(m, "ffn_down_shexp.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, TINY_SHARED_FF, TINY_N_EMBD, 1, V_WEIGHT);
}

static void mtp_extras(tiny_ctx *c, int il) {
    const uint64_t hcd = (uint64_t)TINY_HC * TINY_N_EMBD;
    char m[64];
    NM(m, "nextn.eh_proj.weight");
    plain(c, m, GGUF_QUANT_Q8_0, 2, 2 * TINY_N_EMBD, TINY_N_EMBD, 1, V_WEIGHT);
    NM(m, "nextn.enorm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, TINY_N_EMBD, 1, 1, V_NORM);
    NM(m, "nextn.hnorm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
    NM(m, "nextn.hc_head_norm.weight");
    plain(c, m, GGUF_QUANT_F32, 1, hcd, 1, 1, V_NORM);
    /* Q8_0 in the published MTP file; BF16 here, as rank 8 is not a whole Q8_0 block */
    NM(m, "nextn.hc_head_down.weight");
    plain(c, m, GGUF_QUANT_BF16, 2, hcd, TINY_HC_LR, 1, V_WEIGHT);
    NM(m, "nextn.hc_head_up.weight");
    plain(c, m, GGUF_QUANT_BF16, 2, TINY_HC_LR, hcd, 1, V_WEIGHT);
}

static void layer(tiny_ctx *c, int il, int qsa) {
    hc_block(c, il, "attn");
    hc_block(c, il, "ffn");
    if (qsa)
        qsa_block(c, il);
    else
        gdn_block(c, il);
    if (il == TINY_PLE_LAYER)
        ple_block(c, il);
    moe_block(c, il);
}

static void embed_head(tiny_ctx *c) {
    plain(c, "token_embd.weight", GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, TINY_N_VOCAB, 1, V_WEIGHT);
    plain(c, "output.weight", GGUF_QUANT_Q8_0, 2, TINY_N_EMBD, TINY_N_VOCAB, 1, V_WEIGHT);
}

static void engram(tiny_ctx *c) {
    plain(c, "per_layer_token_embd.weight", GGUF_QUANT_Q8_0, 2, TINY_PLE_DIM, TINY_PLE_ROWS, 1,
          V_WEIGHT);
}

static void split_keys(tiny_ctx *c, uint16_t no, int32_t n_total) {
    const uint16_t count = 2;
    if (pn_gguf_kv_add_scalar(&c->kv, "split.no", GGUF_TYPE_UINT16, &no) < 0 ||
        pn_gguf_kv_add_scalar(&c->kv, "split.count", GGUF_TYPE_UINT16, &count) < 0 ||
        pn_gguf_kv_add_scalar(&c->kv, "split.tensors.count", GGUF_TYPE_INT32, &n_total) < 0)
        c->failed = 1;
}

static void ctx_reset(tiny_ctx *c) {
    for (size_t i = 0; i < c->n_bufs; i++)
        free(c->bufs[i]);
    free(c->bufs);
    free(c->tensors);
    ft_gguf_kv_free(&c->kv);
    c->bufs = NULL;
    c->tensors = NULL;
    c->n_bufs = c->cap_bufs = 0;
    c->n_tensors = c->cap_tensors = 0;
}

/* Write one file: build(c) adds its tensors after the metadata. A shard (split_no >= 0)
 * carries split.* keys; *split_total is the tensor count over both shards (set by shard 0,
 * which also counts the engram that shard 1 holds). */
static int write_file(const tiny_opts *o, const char *path, int n_layer_all, int n_nextn,
                      void (*build)(tiny_ctx *), int split_no, int32_t *split_total) {
    tiny_ctx c = { .o = o };
    if (n_layer_all > 0 &&
        (tiny_add_hparams(&c.kv, n_layer_all, n_nextn) < 0 || tiny_add_vocab(&c.kv) < 0))
        c.failed = 1;
    build(&c);
    if (split_no == 0)
        *split_total = (int32_t)c.n_tensors + 1;
    if (split_no >= 0)
        split_keys(&c, (uint16_t)split_no, *split_total);
    int rc = (c.failed || c.kv.failed ||
              ft_gguf_write_file(path, c.kv.bytes, c.kv.used, c.kv.count, c.tensors,
                                 c.n_tensors, 32) != FT_GGUF_WRITE_OK) ? -1 : 0;
    ctx_reset(&c);
    return rc;
}

static void build_trunk(tiny_ctx *c) {
    embed_head(c);
    for (int il = 0; il < TINY_N_LAYER; il++)
        layer(c, il, (il + 1) % 4 == 0);
    plain(c, "output_hc_norm.weight", GGUF_QUANT_F32, 1, TINY_HC * TINY_N_EMBD, 1, 1, V_NORM);
    plain(c, "output_hc_down.weight", GGUF_QUANT_BF16, 2, TINY_HC * TINY_N_EMBD, TINY_HC_LR, 1,
          V_WEIGHT);
    plain(c, "output_hc_up.weight", GGUF_QUANT_BF16, 2, TINY_HC_LR, TINY_HC * TINY_N_EMBD, 1,
          V_WEIGHT);
}

static void build_trunk_engram(tiny_ctx *c) {
    build_trunk(c);
    engram(c);
}

static void build_mtp(tiny_ctx *c) {
    embed_head(c);
    layer(c, TINY_N_LAYER, 1);
    mtp_extras(c, TINY_N_LAYER);
}

static int mkdir_p(const char *dir) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = 0;
        mkdir(tmp, 0755);
        *p = '/';
    }
    mkdir(tmp, 0755);
    return access(tmp, W_OK);
}

int qwen4exp_tiny_write(const char *dir, const char *base, const tiny_opts *opts,
                        tiny_paths *out) {
    int32_t total = 0;
    memset(out, 0, sizeof(*out));
    if (mkdir_p(dir) != 0)
        return -1;
    if (!opts->engram_shard) {
        snprintf(out->trunk, sizeof(out->trunk), "%s/%s.gguf", dir, base);
        if (write_file(opts, out->trunk, TINY_N_LAYER, 0, build_trunk_engram, -1, NULL) < 0)
            return -1;
    } else {
        snprintf(out->trunk, sizeof(out->trunk), "%s/%s-00001-of-00002.gguf", dir, base);
        snprintf(out->engram, sizeof(out->engram), "%s/%s-00002-of-00002.gguf", dir, base);
        if (write_file(opts, out->trunk, TINY_N_LAYER, 0, build_trunk, 0, &total) < 0 ||
            write_file(opts, out->engram, 0, 0, engram, 1, &total) < 0)
            return -1;
    }
    if (opts->mtp_file) {
        snprintf(out->mtp, sizeof(out->mtp), "%s/%s-mtp.gguf", dir, base);
        if (write_file(opts, out->mtp, TINY_N_LAYER + 1, 1, build_mtp, -1, NULL) < 0)
            return -1;
    }
    return 0;
}
