/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert_plan.c
 * @brief  Qwen4 converter: the output tensors of each file (names, dims, types) and the
 *         recipe that builds each from the checkpoint.
 *
 * Names, merged/split forms and transforms follow the published GGUF layout (port spec §2,
 * §4 converter paragraph; checked against llama.cpp's converter, never copied).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LM "model.language_model."

/* Storage type of an output tensor (port spec §4 for Q8_0; llama.cpp --outtype bf16 rules). */
static pn_gguf_quant out_type(pn_q4conv_mode mode, const char *name, uint32_t n_dims, uint64_t ne0) {
    static const char *const f32_names[] = { "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                                             "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias" };
    const size_t len = strlen(name);
    if (n_dims <= 1 || (len >= 11 && strcmp(name + len - 11, "norm.weight") == 0))
        return GGUF_QUANT_F32;
    for (size_t i = 0; i < sizeof(f32_names) / sizeof(f32_names[0]); i++) {
        const size_t l = strlen(f32_names[i]);
        if (len >= l && strcmp(name + len - l, f32_names[i]) == 0 && (len == l || name[len - l - 1] == '.'))
            return GGUF_QUANT_F32;
    }
    if (mode == PN_Q4CONV_BF16)
        return GGUF_QUANT_BF16;
    return ne0 % 32 == 0 ? GGUF_QUANT_Q8_0 : GGUF_QUANT_F32;
}

static q4c_out *add(q4c_plan *p, pn_q4conv_mode mode, int il, const char *suffix, q4c_kind kind,
                    uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2) {
    if (p->n == p->cap) {
        int want = p->cap ? p->cap * 2 : 1024;
        q4c_out *g = realloc(p->t, (size_t)want * sizeof(*g));
        if (!g)
            return NULL;
        p->t = g;
        p->cap = want;
    }
    q4c_out *t = &p->t[p->n++];
    memset(t, 0, sizeof(*t));
    if (il >= 0)
        snprintf(t->name, sizeof(t->name), "blk.%d.%s", il, suffix);
    else
        snprintf(t->name, sizeof(t->name), "%s", suffix);
    t->kind = kind;
    t->n_dims = nd;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->type = out_type(mode, t->name, nd, d0);
    return t;
}

static void src(q4c_out *t, const char *fmt, const char *a, const char *b) {
    if (!t || t->n_src >= Q4C_MAX_SRC)
        return;
    snprintf(t->src[t->n_src++], sizeof(t->src[0]), fmt, a, b);
}

static void hc_module(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *pre,
                      const char *hf, const char *gg) {
    const q4c_config *c = &m->cfg;
    const uint64_t hcd = (uint64_t)c->hc_count * c->n_embd, lr = (uint64_t)c->hc_lowrank;
    char sfx[64];
    snprintf(sfx, sizeof(sfx), "hc_%s_norm.weight", gg);
    q4c_out *t = add(p, mode, il, sfx, Q4C_ROWS, 1, hcd, 1, 1);
    src(t, "%s%s.hc_norm.weight", pre, hf);
    if (t)
        t->flags = Q4C_PLUS1;
    snprintf(sfx, sizeof(sfx), "hc_%s_up.weight", gg);
    src(add(p, mode, il, sfx, Q4C_ROWS, 2, lr, hcd, 1), "%s%s.input_mix_weight_up.weight", pre, hf);
    snprintf(sfx, sizeof(sfx), "hc_%s_down_inject.weight", gg);
    t = add(p, mode, il, sfx, Q4C_ROWS, 2, hcd, lr + (uint64_t)c->hc_count, 1);
    src(t, "%s%s.input_mix_weight_down.weight", pre, hf);
    src(t, "%s%s.block_inject_weight.weight", pre, hf);
}

static void gdn(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *pre) {
    const q4c_config *c = &m->cfg;
    const uint64_t e = (uint64_t)c->n_embd, nv = (uint64_t)c->lin_v_heads;
    const uint64_t key = (uint64_t)c->lin_k_heads * c->lin_k_dim, val = nv * c->lin_v_dim;
    const uint64_t conv = 2 * key + val;
    q4c_out *t = add(p, mode, il, "attn_qkv_gate.weight", Q4C_ROWS, 2, e, conv + val, 1);
    src(t, "%s%s", pre, "linear_attn.in_proj_qkv.weight");
    src(t, "%s%s", pre, "linear_attn.in_proj_z.weight");
    if (t) {
        t->flags = Q4C_VROWS;
        t->vrow0 = 2 * key;
        t->vrow1 = conv + val;
        t->vhd = c->lin_v_dim;
    }
    t = add(p, mode, il, "ssm_conv1d.weight", Q4C_ROWS, 2, (uint64_t)c->conv_kernel, conv, 1);
    src(t, "%s%s", pre, "linear_attn.conv1d.weight");
    if (t) {
        t->flags = Q4C_VROWS;
        t->vrow0 = 2 * key;
        t->vrow1 = conv;
        t->vhd = c->lin_v_dim;
    }
    t = add(p, mode, il, "ssm_dt.bias", Q4C_ROWS, 1, nv, 1, 1);
    src(t, "%s%s", pre, "linear_attn.dt_bias");
    if (t) {
        t->flags = Q4C_VROWS;
        t->vrow1 = nv;
        t->vhd = 1;
    }
    t = add(p, mode, il, "ssm_a", Q4C_ROWS, 1, nv, 1, 1);
    src(t, "%s%s", pre, "linear_attn.A_log");
    if (t) {
        t->flags = Q4C_VROWS | Q4C_NEGEXP;
        t->vrow1 = nv;
        t->vhd = 1;
    }
    t = add(p, mode, il, "ssm_beta_alpha.weight", Q4C_ROWS, 2, e, 2 * nv, 1);
    src(t, "%s%s", pre, "linear_attn.in_proj_b.weight");
    src(t, "%s%s", pre, "linear_attn.in_proj_a.weight");
    if (t) {
        t->flags = Q4C_VROWS;
        t->vrow1 = 2 * nv;
        t->vhd = 1;
    }
    src(add(p, mode, il, "ssm_norm.weight", Q4C_ROWS, 1, (uint64_t)c->lin_v_dim, 1, 1), "%s%s", pre,
        "linear_attn.norm.weight");
    t = add(p, mode, il, "ssm_out.weight", Q4C_ROWS, 2, val, e, 1);
    src(t, "%s%s", pre, "linear_attn.out_proj.weight");
    if (t) {
        t->flags = Q4C_VCOLS;
        t->vhd = c->lin_v_dim;
    }
}

static q4c_out *norm1(q4c_plan *p, pn_q4conv_mode mode, int il, const char *sfx, uint64_t n,
                      const char *pre, const char *hf) {
    q4c_out *t = add(p, mode, il, sfx, Q4C_ROWS, 1, n, 1, 1);
    src(t, "%s%s", pre, hf);
    if (t)
        t->flags = Q4C_PLUS1;
    return t;
}

static void qsa(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *pre) {
    const q4c_config *c = &m->cfg;
    const uint64_t e = (uint64_t)c->n_embd, hd = (uint64_t)c->head_dim, id = (uint64_t)c->idx_dim;
    const uint64_t nq = (uint64_t)c->idx_heads * id;
    src(add(p, mode, il, "attn_q.weight", Q4C_ROWS, 2, e, 2 * hd * c->n_head, 1), "%s%s", pre,
        "self_attn.q_proj.weight");
    src(add(p, mode, il, "attn_k.weight", Q4C_ROWS, 2, e, hd * c->n_head_kv, 1), "%s%s", pre,
        "self_attn.k_proj.weight");
    src(add(p, mode, il, "attn_v.weight", Q4C_ROWS, 2, e, hd * c->n_head_kv, 1), "%s%s", pre,
        "self_attn.v_proj.weight");
    src(add(p, mode, il, "attn_output.weight", Q4C_ROWS, 2, hd * c->n_head, e, 1), "%s%s", pre,
        "self_attn.o_proj.weight");
    norm1(p, mode, il, "attn_q_norm.weight", hd, pre, "self_attn.q_norm.weight");
    norm1(p, mode, il, "attn_k_norm.weight", hd, pre, "self_attn.k_norm.weight");
    src(add(p, mode, il, "indexer.q_proj.weight", Q4C_SPLIT, 2, e, nq, 1), "%s%s", pre,
        "self_attn.indexer.index_qk_proj.weight");
    q4c_out *t = add(p, mode, il, "indexer.k_proj.weight", Q4C_SPLIT, 2, e, id, 1);
    src(t, "%s%s", pre, "self_attn.indexer.index_qk_proj.weight");
    if (t)
        t->r0 = nq;
    norm1(p, mode, il, "indexer.q_norm.weight", id, pre, "self_attn.indexer.q_layernorm.weight");
    norm1(p, mode, il, "indexer.k_norm.weight", id, pre, "self_attn.indexer.k_layernorm.weight");
}

static void ple(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *pre) {
    const q4c_config *c = &m->cfg;
    const uint64_t e = (uint64_t)c->n_embd, hcd = (uint64_t)c->hc_count * c->n_embd;
    src(add(p, mode, il, "ple_key.weight", Q4C_ROWS, 2, e, hcd, 1), "%s%s", pre, "ple.key_proj.weight");
    src(add(p, mode, il, "ple_value.weight", Q4C_ROWS, 2, e, e, 1), "%s%s", pre, "ple.value_proj.weight");
    norm1(p, mode, il, "ple_norm_key.weight", hcd, pre, "ple.norm_key.weight");
    norm1(p, mode, il, "ple_norm_query.weight", hcd, pre, "ple.norm_query.weight");
    norm1(p, mode, il, "ple_norm_conv.weight", hcd, pre, "ple.norm_conv.weight");
    src(add(p, mode, il, "ple_conv1d.weight", Q4C_ROWS, 2, (uint64_t)c->ple_conv, hcd, 1), "%s%s", pre,
        "ple.conv1d.weight");
}

static void moe(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *pre) {
    const q4c_config *c = &m->cfg;
    const uint64_t e = (uint64_t)c->n_embd, ne = (uint64_t)c->n_expert, ff = (uint64_t)c->expert_ff;
    const uint64_t sff = (uint64_t)c->shared_ff;
    src(add(p, mode, il, "ffn_gate_inp.weight", Q4C_ROWS, 2, e, ne, 1), "%s%s", pre, "mlp.gate.weight");
    q4c_out *t = add(p, mode, il, "ffn_gate_exps.weight", Q4C_GATE_UP, 3, e, ff, ne);
    src(t, "%s%s", pre, "mlp.experts.gate_up_proj");
    t = add(p, mode, il, "ffn_up_exps.weight", Q4C_GATE_UP, 3, e, ff, ne);
    src(t, "%s%s", pre, "mlp.experts.gate_up_proj");
    if (t)
        t->part = 1;
    src(add(p, mode, il, "ffn_down_exps.weight", Q4C_ROWS, 3, ff, e, ne), "%s%s", pre,
        "mlp.experts.down_proj");
    src(add(p, mode, il, "ffn_gate_inp_shexp.weight", Q4C_ROWS, 2, e, 1, 1), "%s%s", pre,
        "mlp.shared_expert_gate.weight");
    src(add(p, mode, il, "ffn_gate_shexp.weight", Q4C_ROWS, 2, e, sff, 1), "%s%s", pre,
        "mlp.shared_expert.gate_proj.weight");
    src(add(p, mode, il, "ffn_up_shexp.weight", Q4C_ROWS, 2, e, sff, 1), "%s%s", pre,
        "mlp.shared_expert.up_proj.weight");
    src(add(p, mode, il, "ffn_down_shexp.weight", Q4C_ROWS, 2, sff, e, 1), "%s%s", pre,
        "mlp.shared_expert.down_proj.weight");
}

static void embed_head(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode) {
    const uint64_t e = (uint64_t)m->cfg.n_embd, v = (uint64_t)m->cfg.vocab;
    src(add(p, mode, -1, "token_embd.weight", Q4C_ROWS, 2, e, v, 1), "%s%s", LM, "embed_tokens.weight");
    src(add(p, mode, -1, "output.weight", Q4C_ROWS, 2, e, v, 1), "%s%s", "", "lm_head.weight");
}

static void hc_head(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode, int il, const char *gg,
                    const char *pre) {
    const uint64_t hcd = (uint64_t)m->cfg.hc_count * m->cfg.n_embd, lr = (uint64_t)m->cfg.hc_lowrank;
    char n[48], d[48], u[48];
    snprintf(n, sizeof(n), "%s_norm.weight", gg);
    snprintf(d, sizeof(d), "%s_down.weight", gg);
    snprintf(u, sizeof(u), "%s_up.weight", gg);
    norm1(p, mode, il, n, hcd, pre, "hyper_connection_mixer.hc_norm.weight");
    src(add(p, mode, il, d, Q4C_ROWS, 2, hcd, lr, 1), "%s%s", pre,
        "hyper_connection_mixer.input_mix_weight_down.weight");
    src(add(p, mode, il, u, Q4C_ROWS, 2, lr, hcd, 1), "%s%s", pre,
        "hyper_connection_mixer.input_mix_weight_up.weight");
}

static int plan_ok(const q4c_plan *p) {
    for (int i = 0; i < p->n; i++)
        if (p->t[i].n_src == 0) {
            fprintf(stderr, "qwen4exp_convert: plan: %s has no source\n", p->t[i].name);
            return -1;
        }
    return p->t ? 0 : -1;
}

static void engram_out(q4c_plan *p, const q4c_model *m, pn_q4conv_mode mode) {
    uint64_t rows = 0, dim = 0;
    char name[160];
    for (int s = 0; s < m->cfg.split_parts; s++) {
        fs_tensor_info *info = NULL;
        snprintf(name, sizeof(name), LM "layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
                 m->cfg.ple_layer, s);
        if (q4c_tensor(m, name, &info) && info && info->ndim == 2) {
            rows += (uint64_t)info->shape[0];
            dim = (uint64_t)info->shape[1];
        }
        fs_free_info(info);
    }
    q4c_out *t = add(p, mode, -1, "per_layer_token_embd.weight", Q4C_ENGRAM, 2, dim, rows, 1);
    src(t, "%s%s", LM, "layers");
    if (t)
        t->is_engram = 1;
}

int q4c_plan_trunk(const q4c_model *m, pn_q4conv_mode mode, int with_engram, q4c_plan *p) {
    memset(p, 0, sizeof(*p));
    embed_head(p, m, mode);
    hc_head(p, m, mode, -1, "output_hc", LM);
    if (with_engram && m->cfg.ple_layer >= 0)
        engram_out(p, m, mode);
    for (int il = 0; il < m->cfg.n_layer; il++) {
        char pre[64];
        snprintf(pre, sizeof(pre), LM "layers.%d.", il);
        hc_module(p, m, mode, il, pre, "attn_hyper_connection", "attn");
        hc_module(p, m, mode, il, pre, "mlp_hyper_connection", "ffn");
        if (m->cfg.is_linear[il])
            gdn(p, m, mode, il, pre);
        else
            qsa(p, m, mode, il, pre);
        if (il == m->cfg.ple_layer)
            ple(p, m, mode, il, pre);
        moe(p, m, mode, il, pre);
    }
    return plan_ok(p);
}

int q4c_plan_engram(const q4c_model *m, pn_q4conv_mode mode, q4c_plan *p) {
    memset(p, 0, sizeof(*p));
    engram_out(p, m, mode);
    return plan_ok(p);
}

int q4c_plan_mtp(const q4c_model *m, pn_q4conv_mode mode, q4c_plan *p) {
    const q4c_config *c = &m->cfg;
    const int il = c->n_layer;
    const uint64_t e = (uint64_t)c->n_embd, hcd = (uint64_t)c->hc_count * c->n_embd;
    memset(p, 0, sizeof(*p));
    embed_head(p, m, mode);
    hc_module(p, m, mode, il, "mtp.layers.0.", "attn_hyper_connection", "attn");
    hc_module(p, m, mode, il, "mtp.layers.0.", "mlp_hyper_connection", "ffn");
    qsa(p, m, mode, il, "mtp.layers.0.");
    moe(p, m, mode, il, "mtp.layers.0.");
    q4c_out *t = add(p, mode, il, "nextn.eh_proj.weight", Q4C_COLS, 2, 2 * e, e, 1);
    src(t, "%s%s", "mtp.", "fc_embedding.weight");
    src(t, "%s%s", "mtp.", "fc_hidden.weight");
    norm1(p, mode, il, "nextn.enorm.weight", e, "mtp.", "pre_fc_norm_embedding.weight");
    norm1(p, mode, il, "nextn.hnorm.weight", hcd, "mtp.", "pre_fc_norm_hidden.weight");
    hc_head(p, m, mode, il, "nextn.hc_head", "mtp.");
    return plan_ok(p);
}

void q4c_plan_free(q4c_plan *p) {
    free(p->t);
    memset(p, 0, sizeof(*p));
}
