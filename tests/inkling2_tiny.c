/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_tiny.c
 * @brief  Tensors and metadata of the tiny `inkling2_loop` model (inkling2_tiny.h), written with
 *         foundry's GGUF writer. Names, shapes and keys are llama.cpp's (src/models/inkling2.cpp,
 *         inkling2-loop.cpp at the oracle commit); the tokenizer is the Qwen4 tiny model's.
 * @status New 2026-12-15 (Inkling 2 Mini CPU reference).
 * @issues None
 * @todo   None
 */
#include "inkling2_tiny.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf_dequant.h"
#include "../src/formats/gguf_encode.h"
#include "../src/formats/gguf_kv_write.h"
#include "qwen4exp_tiny_meta.h"

typedef enum { V_WEIGHT, V_NORM, V_QUERY, V_SMALL } value_kind;

typedef struct {
    ft_gguf_kv_buffer kv;
    ft_gguf_write_tensor tensors[512];
    uint32_t n_tensors;
    void *bufs[1024];
    size_t n_bufs;
    int failed;
    int all_f32;
    inkling2_tiny_shape shape;
    inkling2_tiny_tensor_fn fn;
    void *user;
} ik_ctx;

static void *ik_alloc(ik_ctx *c, size_t bytes) {
    void *p = c->n_bufs < 1024 ? calloc(1, bytes ? bytes : 1) : NULL;
    if (!p) {
        c->failed = 1;
        return NULL;
    }
    c->bufs[c->n_bufs++] = p;
    return p;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Values for one tensor, seeded by its name. */
static float *gen(ik_ctx *c, const char *name, size_t n, value_kind kind) {
    float *v = ik_alloc(c, n * sizeof(float));
    uint64_t s = IK_SEED;
    if (!v)
        return NULL;
    for (const char *p = name; *p; p++)
        s = (s ^ (uint8_t)*p) * 0x100000001B3ull;
    for (size_t i = 0; i < n; i++) {
        float u = (float)((double)(splitmix64(&s) >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
        v[i] = kind == V_WEIGHT ? 0.25f * u : kind == V_NORM ? 1.0f + 0.1f * u : kind == V_QUERY ? 0.5f * u : 0.05f * u;
        if (c->shape.bf16_values) { /* truncate to bf16: the release variant's values are bf16 */
            uint32_t bits;
            memcpy(&bits, &v[i], sizeof(bits));
            bits &= 0xffff0000u;
            memcpy(&v[i], &bits, sizeof(bits));
        }
    }
    return v;
}

/* One tensor: ne[] in GGML order (fastest first). */
static void emit(ik_ctx *c, const char *name, pn_gguf_quant type, uint32_t nd, uint64_t n0, uint64_t n1, uint64_t n2,
                 value_kind kind) {
    uint64_t ne[3] = {n0, n1, n2};
    size_t numel = (size_t)(n0 * n1 * n2);
    float *vals = gen(c, name, numel, kind);
    void *data = NULL;
    ft_gguf_write_tensor *t;

    if (c->failed || !vals || c->n_tensors == 512) {
        c->failed = 1;
        return;
    }
    if (c->fn)
        c->fn(name, nd, ne, vals, c->user);
    if (c->all_f32)
        type = GGUF_QUANT_F32;
    if (type == GGUF_QUANT_F32) {
        data = vals;
    } else {
        data = ik_alloc(c, numel / 32 * PN_Q8_0_BLOCK_BYTES);
        if (data)
            pn_encode_q8_0(vals, data, numel);
    }
    if (!data)
        return;
    t = &c->tensors[c->n_tensors++];
    memset(t, 0, sizeof(*t));
    t->name = strcpy(ik_alloc(c, strlen(name) + 1), name);
    t->n_dims = nd;
    memcpy(t->dims, ne, nd * sizeof(ne[0]));
    t->ggml_type = (uint32_t)type;
    t->data = data;
    t->byte_count = pn_gguf_type_size(type, numel);
}

#define Q8 GGUF_QUANT_Q8_0
#define F32 GGUF_QUANT_F32

static void layer_tensors(ik_ctx *c, int il) {
    char n[96];
    const uint64_t E = IK_N_EMBD, QD = IK_HEAD_DIM * IK_N_HEAD, KD = IK_HEAD_DIM * IK_N_HEAD_KV;
    const int global = IK_IS_GLOBAL(il);
#define T(suffix, type, nd, a, b, d, kind) \
    (snprintf(n, sizeof n, "blk.%d." suffix, il), emit(c, n, type, nd, a, b, d, kind))
    T("attn_q.weight", Q8, 2, E, QD, 1, V_WEIGHT);
    T("attn_k.weight", Q8, 2, E, KD, 1, V_WEIGHT);
    T("attn_v.weight", Q8, 2, E, KD, 1, V_WEIGHT);
    T("attn_output.weight", Q8, 2, QD, E, 1, V_WEIGHT);
    T("attn_gate.weight", Q8, 2, E, QD, 1, V_WEIGHT);
    T("attn_q_clip.weight", F32, 2, IK_HEAD_DIM, IK_N_HEAD, 1, V_NORM);
    T("attn_sink_proj.weight", Q8, 2, E, IK_N_HEAD, 1, V_WEIGHT);
    T("attn_rel.weight", Q8, 2, E, IK_N_REL * IK_N_HEAD, 1, V_WEIGHT);
    T("attn_rel_bias.weight", F32, 2, IK_N_REL, global ? IK_REL_EXTENT : IK_SWA, 1, V_WEIGHT);
    T("attn_rel_clip.weight", F32, 2, IK_N_REL, IK_N_HEAD, 1, V_NORM);
    T("attn_k_conv.weight", F32, 2, IK_CONV, KD, 1, V_WEIGHT);
    T("attn_v_conv.weight", F32, 2, IK_CONV, KD, 1, V_WEIGHT);
    T("attn_post_conv.weight", F32, 2, IK_CONV, E, 1, V_WEIGHT);
    T("ffn_post_conv.weight", F32, 2, IK_CONV, E, 1, V_WEIGHT);
    if (!global) {
        T("attn_norm.weight", F32, 1, E, 1, 1, V_NORM);
    } else {
        T("attn_q_inp_norm.weight", F32, 1, E, 1, 1, V_NORM);
        T("attn_k_inp_norm.weight", F32, 1, E, 1, 1, V_NORM);
        T("attn_v_inp_norm.weight", F32, 1, E, 1, 1, V_NORM);
        T("attn_k_conv_proj.weight", Q8, 2, E, IK_CONV * IK_N_HEAD_KV, 1, V_WEIGHT);
        T("attn_v_conv_proj.weight", Q8, 2, E, IK_CONV * IK_N_HEAD_KV, 1, V_WEIGHT);
    }
    if (il > 0)
        T("attn_res_query.weight", F32, 2, E, global ? 3 : 1, 1, V_QUERY);
    T("ffn_res_query.weight", F32, 1, E, 1, 1, V_QUERY);
    T("ffn_norm.weight", F32, 1, E, 1, 1, V_NORM);
    T("ffn_gate_inp.weight", F32, 2, E, IK_N_EXPERT, 1, V_WEIGHT);
    T("exp_probs_b.bias", F32, 1, IK_N_EXPERT, 1, 1, V_SMALL);
    T("ffn_gate_up_exps.weight", Q8, 3, E, 2 * (uint64_t)c->shape.expert_ff, IK_N_EXPERT, V_WEIGHT);
    T("ffn_down_exps.weight", Q8, 3, (uint64_t)c->shape.expert_ff, E, IK_N_EXPERT, V_WEIGHT);
    if (il >= IK_CORE_START && il < IK_CORE_END) {
        static const char *ctrl[4] = {"q", "k", "v", "ffn"};
        T("loop_msg_query.weight", F32, 2, E, 4, 1, V_QUERY);
        for (int k = 0; k < 4; k++) {
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_down.weight", il, ctrl[k]);
            emit(c, n, F32, 2, 2 * E, (uint64_t)c->shape.gate_rank, 1, V_WEIGHT);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_gain.weight", il, ctrl[k]);
            emit(c, n, F32, 2, (uint64_t)c->shape.gate_rank, E, 1, V_WEIGHT);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_forget.weight", il, ctrl[k]);
            emit(c, n, F32, 2, (uint64_t)c->shape.gate_rank, E, 1, V_WEIGHT);
        }
    }
#undef T
}

#define K(s) "inkling2_loop." s

static int add_hparams(ft_gguf_kv_buffer *w, const inkling2_tiny_shape *shape) {
    uint8_t swa[IK_N_LAYER];
    for (int i = 0; i < IK_N_LAYER; i++)
        swa[i] = (uint8_t)!IK_IS_GLOBAL(i);
    ft_gguf_kv_add_string(w, "general.architecture", "inkling2_loop");
    ft_gguf_kv_add_string(w, "general.name", "inkling2_loop tiny");
    ft_gguf_kv_add_u32(w, K("block_count"), IK_N_LAYER);
    ft_gguf_kv_add_u32(w, K("context_length"), 4096);
    ft_gguf_kv_add_u32(w, K("embedding_length"), IK_N_EMBD);
    if (shape->bf16_values) { /* the release variant: per-layer arrays, as the published GGUF stores them */
        uint32_t heads[IK_N_LAYER], heads_kv[IK_N_LAYER];
        for (int i = 0; i < IK_N_LAYER; i++)
            heads[i] = IK_N_HEAD, heads_kv[i] = IK_N_HEAD_KV;
        pn_gguf_kv_add_arr(w, K("attention.head_count"), GGUF_TYPE_UINT32, heads, IK_N_LAYER);
        pn_gguf_kv_add_arr(w, K("attention.head_count_kv"), GGUF_TYPE_UINT32, heads_kv, IK_N_LAYER);
    } else {
        ft_gguf_kv_add_u32(w, K("attention.head_count"), IK_N_HEAD);
        ft_gguf_kv_add_u32(w, K("attention.head_count_kv"), IK_N_HEAD_KV);
    }
    ft_gguf_kv_add_u32(w, K("attention.key_length"), IK_HEAD_DIM);
    ft_gguf_kv_add_u32(w, K("attention.value_length"), IK_HEAD_DIM);
    ft_gguf_kv_add_u32(w, K("attention.key_length_swa"), IK_HEAD_DIM);
    ft_gguf_kv_add_u32(w, K("attention.value_length_swa"), IK_HEAD_DIM);
    ft_gguf_kv_add_u32(w, K("rope.dimension_count"), 0);
    ft_gguf_kv_add_f32(w, K("attention.layer_norm_rms_epsilon"), 1e-6f);
    ft_gguf_kv_add_f32(w, K("attention.qk_clip"), IK_QK_CLIP);
    ft_gguf_kv_add_u32(w, K("attn_res.block_size"), IK_BLOCK);
    ft_gguf_kv_add_u32(w, K("shortconv.l_cache"), IK_CONV);
    ft_gguf_kv_add_u32(w, K("attention.relative_length"), IK_N_REL);
    ft_gguf_kv_add_u32(w, K("attention.relative_extent"), IK_REL_EXTENT);
    ft_gguf_kv_add_f32(w, K("attention.relative_clip"), IK_REL_CLIP);
    ft_gguf_kv_add_u32(w, K("attention.log_scale_floor"), IK_LOG_FLOOR);
    ft_gguf_kv_add_f32(w, K("attention.log_scale_alpha"), IK_LOG_ALPHA);
    ft_gguf_kv_add_u32(w, K("vocab_size"), IK_VOCAB_PADDED);
    ft_gguf_kv_add_u32(w, K("vocab_size_unpadded"), IK_VOCAB);
    ft_gguf_kv_add_u32(w, K("expert_count"), IK_N_EXPERT);
    ft_gguf_kv_add_u32(w, K("expert_used_count"), IK_N_EXPERT_USED);
    ft_gguf_kv_add_u32(w, K("expert_feed_forward_length"), (uint32_t)shape->expert_ff);
    ft_gguf_kv_add_f32(w, K("activation.situ_beta"), IK_SITU_BETA);
    ft_gguf_kv_add_f32(w, K("activation.situ_linear_beta"), IK_SITU_LINEAR);
    ft_gguf_kv_add_f32(w, K("expert_weights_scale"), IK_ROUTE_SCALE);
    ft_gguf_kv_add_f32(w, K("final_logit_softcapping"), IK_SOFTCAP);
    ft_gguf_kv_add_u32(w, K("attention.sliding_window"), IK_SWA);
    pn_gguf_kv_add_arr(w, K("attention.sliding_window_pattern"), GGUF_TYPE_BOOL, swa, IK_N_LAYER);
    ft_gguf_kv_add_u32(w, K("loop.start"), IK_CORE_START);
    ft_gguf_kv_add_u32(w, K("loop.end"), IK_CORE_END);
    ft_gguf_kv_add_u32(w, K("loop.count"), IK_PASSES);
    ft_gguf_kv_add_u32(w, K("loop.gate_rank"), (uint32_t)shape->gate_rank);
    pn_gguf_kv_add_bool(w, K("loop.varying"), false);
    ft_gguf_kv_add_u32(w, "general.quantization_version", 2);
    ft_gguf_kv_add_u32(w, "general.file_type", 7);
    return w->failed ? -1 : 0;
}

int inkling2_tiny_write(const char *path, int all_f32) {
    return inkling2_tiny_write_shape(path, all_f32, NULL, NULL, NULL);
}

int inkling2_tiny_write_shape(const char *path, int all_f32, const inkling2_tiny_shape *shape,
                              inkling2_tiny_tensor_fn fn, void *user) {
    static const inkling2_tiny_shape plain = {IK_EXPERT_FF, IK_GATE_RANK, 0};
    ik_ctx *c = calloc(1, sizeof(*c));
    int rc;

    if (!c)
        return -1;
    c->all_f32 = all_f32;
    c->shape = shape ? *shape : plain;
    c->fn = fn;
    c->user = user;
    if (add_hparams(&c->kv, &c->shape) < 0 || tiny_add_vocab(&c->kv) < 0)
        c->failed = 1;
    emit(c, "token_embd.weight", Q8, 2, IK_N_EMBD, IK_VOCAB_PADDED, 1, V_WEIGHT);
    emit(c, "token_embd_norm.weight", F32, 1, IK_N_EMBD, 1, 1, V_NORM);
    for (int il = 0; il < IK_N_LAYER; il++)
        layer_tensors(c, il);
    emit(c, "output_norm.weight", F32, 1, IK_N_EMBD, 1, 1, V_NORM);
    emit(c, "output_res_query.weight", F32, 1, IK_N_EMBD, 1, 1, V_QUERY);
    emit(c, "output.weight", Q8, 2, IK_N_EMBD, IK_VOCAB_PADDED, 1, V_WEIGHT);
    rc = (c->failed || c->kv.failed ||
          ft_gguf_write_file(path, c->kv.bytes, c->kv.used, c->kv.count, c->tensors, c->n_tensors, 32) !=
              FT_GGUF_WRITE_OK) ? -1 : 0;
    for (size_t i = 0; i < c->n_bufs; i++)
        free(c->bufs[i]);
    ft_gguf_kv_free(&c->kv);
    free(c);
    return rc;
}
