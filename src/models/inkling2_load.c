/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_load.c
 * @brief  Inkling 2 Mini: hparams from the GGUF keys and tensor binding (llama.cpp's names).
 * Matmul weights stay in the file (pn_qweight over the mapping; experts one pn_qweight each);
 * norms, convs, clips, queries, the bias table, the router bias and the experts' T tables become
 * fp32 copies. An attached FTTW (PN_FTTW_ORACLE) supplies its tensors through the same names.
 * @status New 2026-12-15.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "../formats/gguf_fttw_overlay.h"
#include "inkling2.h"

#define K(s) "inkling2_loop." s

/* A count the published GGUF stores per layer (an array) and the tiny model as one value: the value,
 * or the array's when every layer has the same one; 0 when missing or not uniform. */
static int uniform_u32(pn_gguf_file *g, const char *key) {
    pn_gguf_kv *kv = pn_gguf_find_kv(g, key);
    pn_gguf_arr *a;
    uint32_t first;

    if (!kv)
        return 0;
    if (kv->type != GGUF_TYPE_ARRAY)
        return (int)pn_gguf_get_u32(g, key, 0);
    a = pn_gguf_get_arr(g, key);
    if (!a || !a->n || (a->elem_type != GGUF_TYPE_UINT32 && a->elem_type != GGUF_TYPE_INT32)) {
        free(a);
        return 0;
    }
    /* memcpy, not a uint32_t pointer: GGUF array data has no alignment, and gcc -O3 vectorises a typed
     * loop with aligned loads (it faulted on the G5) */
    memcpy(&first, a->data, sizeof(first));
    for (uint64_t i = 1; i < a->n; i++) {
        uint32_t v;
        memcpy(&v, (const unsigned char *)a->data + i * sizeof(v), sizeof(v));
        if (v != first) {
            free(a);
            return 0;
        }
    }
    free(a);
    return (int)first;
}

static int read_hparams(pn_gguf_file *g, pn_ik_hparams *hp) {
    const char *arch = pn_gguf_get_str(g, "general.architecture");
    pn_gguf_arr *pattern;

    if (!arch || strcmp(arch, "inkling2_loop") != 0) {
        fprintf(stderr, "inkling2: architecture '%s' is not inkling2_loop\n", arch ? arch : "?");
        return -1;
    }
    memset(hp, 0, sizeof(*hp));
    hp->n_embd = (int)pn_gguf_get_u32(g, K("embedding_length"), 0);
    hp->n_layer = (int)pn_gguf_get_u32(g, K("block_count"), 0);
    hp->n_head = uniform_u32(g, K("attention.head_count"));
    hp->n_head_kv = uniform_u32(g, K("attention.head_count_kv"));
    hp->head_dim = (int)pn_gguf_get_u32(g, K("attention.key_length"), 0);
    hp->n_rel = (int)pn_gguf_get_u32(g, K("attention.relative_length"), 0);
    hp->rel_extent = (int)pn_gguf_get_u32(g, K("attention.relative_extent"), 0);
    hp->swa = (int)pn_gguf_get_u32(g, K("attention.sliding_window"), 0);
    hp->n_expert = (int)pn_gguf_get_u32(g, K("expert_count"), 0);
    hp->n_expert_used = (int)pn_gguf_get_u32(g, K("expert_used_count"), 0);
    hp->expert_ff = (int)pn_gguf_get_u32(g, K("expert_feed_forward_length"), 0);
    hp->conv = (int)pn_gguf_get_u32(g, K("shortconv.l_cache"), 0);
    hp->vocab_padded = (int)pn_gguf_get_u32(g, K("vocab_size"), 0);
    hp->vocab = (int)pn_gguf_get_u32(g, K("vocab_size_unpadded"), 0);
    hp->block = (int)pn_gguf_get_u32(g, K("attn_res.block_size"), 0);
    hp->core_start = (int)pn_gguf_get_u32(g, K("loop.start"), 0);
    hp->core_end = (int)pn_gguf_get_u32(g, K("loop.end"), 0);
    hp->passes = (int)pn_gguf_get_u32(g, K("loop.count"), 0);
    hp->gate_rank = (int)pn_gguf_get_u32(g, K("loop.gate_rank"), 0);
    hp->log_floor = (int)pn_gguf_get_u32(g, K("attention.log_scale_floor"), 0);
    hp->eps = pn_gguf_get_f32(g, K("attention.layer_norm_rms_epsilon"), 0.0f);
    hp->qk_clip = pn_gguf_get_f32(g, K("attention.qk_clip"), 0.0f);
    hp->rel_clip = pn_gguf_get_f32(g, K("attention.relative_clip"), 0.0f);
    hp->log_alpha = pn_gguf_get_f32(g, K("attention.log_scale_alpha"), -1.0f);
    hp->situ_beta = pn_gguf_get_f32(g, K("activation.situ_beta"), 0.0f);
    hp->situ_linear = pn_gguf_get_f32(g, K("activation.situ_linear_beta"), 0.0f);
    hp->route_scale = pn_gguf_get_f32(g, K("expert_weights_scale"), 1.0f);
    hp->softcap = pn_gguf_get_f32(g, K("final_logit_softcapping"), 0.0f);
    pattern = pn_gguf_get_arr(g, K("attention.sliding_window_pattern"));
    if (!hp->n_embd || hp->n_layer <= 0 || hp->n_layer > PN_IK_MAX_LAYERS || !hp->n_head || !hp->n_head_kv ||
        hp->n_head % hp->n_head_kv || !hp->head_dim || !hp->n_rel || !hp->rel_extent || !hp->swa ||
        !hp->n_expert || !hp->n_expert_used || hp->n_expert_used > hp->n_expert || !hp->expert_ff ||
        hp->conv < 2 || !hp->vocab || hp->vocab > hp->vocab_padded || !hp->block || !hp->log_floor ||
        hp->passes < 2 || !hp->gate_rank || !hp->core_start || hp->core_start >= hp->core_end ||
        hp->core_end > hp->n_layer || hp->core_start % hp->block || hp->core_end % hp->block ||
        hp->eps <= 0.0f || hp->qk_clip <= 0.0f || hp->rel_clip <= 0.0f || hp->log_alpha < 0.0f ||
        hp->situ_beta <= 0.0f || hp->situ_linear <= 0.0f || !pattern || pattern->n != (uint64_t)hp->n_layer) {
        fprintf(stderr, "inkling2: missing or invalid hparams; the file's inkling2_loop keys:\n");
        for (uint64_t i = 0; i < g->n_kv; i++)
            if (g->kv[i].key.len > 14 && strncmp(g->kv[i].key.data, "inkling2_loop.", 14) == 0)
                fprintf(stderr, "  %.*s (type %d)\n", (int)g->kv[i].key.len, g->kv[i].key.data, (int)g->kv[i].type);
        return -1;
    }
    for (int i = 0; i < hp->n_layer; i++)
        hp->is_swa[i] = ((const uint8_t *)pattern->data)[i] != 0;
    hp->n_slot = hp->n_layer + (hp->passes - 1) * (hp->core_end - hp->core_start);
    return hp->n_slot <= PN_IK_MAX_SLOTS ? 0 : -1;
}

static int own(pn_ik_model *m, void *p) {
    if (m->n_owned == m->cap_owned) {
        int cap = m->cap_owned ? m->cap_owned * 2 : 256;
        void **grown = realloc(m->owned, (size_t)cap * sizeof(*grown));
        if (!grown)
            return -1;
        m->owned = grown;
        m->cap_owned = cap;
    }
    m->owned[m->n_owned++] = p;
    return 0;
}

/* An fp32 copy of a small tensor with exactly `numel` values; NULL (and *bad) when missing. */
static float *f32(pn_ik_model *m, const char *name, size_t numel, int required, int *bad) {
    size_t got = 0;
    float *v = pn_gguf_find_tensor(m->gguf, name) ? pn_gguf_dequantize_tensor(m->gguf, name, &got) : NULL;
    if (!v || got != numel || own(m, v) < 0) {
        if (v && got != numel)
            fprintf(stderr, "inkling2: %s has %zu values, expected %zu\n", name, got, numel);
        if (v && got != numel)
            free(v);
        if (required || v) {
            if (!v)
                fprintf(stderr, "inkling2: missing tensor %s\n", name);
            *bad = 1;
        }
        return NULL;
    }
    return v;
}

static void qw(pn_ik_model *m, const char *name, int rows, int cols, pn_qweight *out, int *bad) {
    if (pn_qweight_from_gguf(out, m->gguf, name) != 0 || out->rows != rows || out->cols != cols) {
        fprintf(stderr, "inkling2: %s missing or not [%d x %d]\n", name, rows, cols);
        *bad = 1;
    }
}

/* One pn_qweight per expert of a 3-D stack {cols, rows, n_expert}. */
static pn_qweight *experts(pn_ik_model *m, const char *name, int rows, int cols, int *bad) {
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(m->gguf, name);
    const unsigned char *data = t ? pn_gguf_tensor_data(m->gguf, name) : NULL;
    pn_qweight *w;
    const int n = m->hp.n_expert;

    if (!t || !data || t->n_dims != 3 || t->dims[0] != (uint64_t)cols || t->dims[1] != (uint64_t)rows ||
        t->dims[2] != (uint64_t)n || (w = calloc((size_t)n, sizeof(*w))) == NULL || own(m, w) < 0) {
        fprintf(stderr, "inkling2: expert stack %s missing or misshapen\n", name);
        *bad = 1;
        return NULL;
    }
    const size_t row_stride = pn_gguf_type_size(t->type, (size_t)cols);
    for (int e = 0; e < n; e++) {
        w[e].data = data + (size_t)e * (size_t)rows * row_stride;
        w[e].type = t->type;
        w[e].rows = rows;
        w[e].cols = cols;
        w[e].row_stride = row_stride;
    }
    return w;
}

static void bind_layer(pn_ik_model *m, int il, int *bad) {
    const pn_ik_hparams *hp = &m->hp;
    pn_ik_layer *L = &m->layers[il];
    const int E = hp->n_embd, QD = hp->head_dim * hp->n_head, KD = hp->head_dim * hp->n_head_kv;
    const int global = !hp->is_swa[il];
    char n[128];
#define N(s) (snprintf(n, sizeof n, "blk.%d." s, il), n)
    qw(m, N("attn_q.weight"), QD, E, &L->wq, bad);
    qw(m, N("attn_k.weight"), KD, E, &L->wk, bad);
    qw(m, N("attn_v.weight"), KD, E, &L->wv, bad);
    qw(m, N("attn_output.weight"), E, QD, &L->wo, bad);
    qw(m, N("attn_gate.weight"), QD, E, &L->wgate, bad);
    qw(m, N("attn_sink_proj.weight"), hp->n_head, E, &L->wsink, bad);
    qw(m, N("attn_rel.weight"), hp->n_rel * hp->n_head, E, &L->wrel, bad);
    qw(m, N("ffn_gate_inp.weight"), hp->n_expert, E, &L->router, bad);
    L->rel_rows = global ? hp->rel_extent : hp->swa;
    L->q_clip = f32(m, N("attn_q_clip.weight"), (size_t)QD, 1, bad);
    L->rel_clip = f32(m, N("attn_rel_clip.weight"), (size_t)(hp->n_rel * hp->n_head), 1, bad);
    L->rel_bias = f32(m, N("attn_rel_bias.weight"), (size_t)(hp->n_rel * L->rel_rows), 1, bad);
    L->k_conv = f32(m, N("attn_k_conv.weight"), (size_t)(hp->conv * KD), 1, bad);
    L->v_conv = f32(m, N("attn_v_conv.weight"), (size_t)(hp->conv * KD), 1, bad);
    L->post_conv = f32(m, N("attn_post_conv.weight"), (size_t)(hp->conv * E), 1, bad);
    L->ffn_conv = f32(m, N("ffn_post_conv.weight"), (size_t)(hp->conv * E), 1, bad);
    if (global) {
        L->q_norm = f32(m, N("attn_q_inp_norm.weight"), (size_t)E, 1, bad);
        L->k_norm = f32(m, N("attn_k_inp_norm.weight"), (size_t)E, 1, bad);
        L->v_norm = f32(m, N("attn_v_inp_norm.weight"), (size_t)E, 1, bad);
        qw(m, N("attn_k_conv_proj.weight"), hp->conv * hp->n_head_kv, E, &L->wk_dyn, bad);
        qw(m, N("attn_v_conv_proj.weight"), hp->conv * hp->n_head_kv, E, &L->wv_dyn, bad);
    } else {
        L->attn_norm = f32(m, N("attn_norm.weight"), (size_t)E, 1, bad);
    }
    if (il > 0)
        L->attn_query = f32(m, N("attn_res_query.weight"), (size_t)E * (global ? 3u : 1u), 1, bad);
    L->ffn_query = f32(m, N("ffn_res_query.weight"), (size_t)E, 1, bad);
    L->ffn_norm = f32(m, N("ffn_norm.weight"), (size_t)E, 1, bad);
    L->router_bias = f32(m, N("exp_probs_b.bias"), (size_t)hp->n_expert, 0, bad);
    L->gate_up = experts(m, N("ffn_gate_up_exps.weight"), 2 * hp->expert_ff, E, bad);
    L->down = experts(m, N("ffn_down_exps.weight"), E, hp->expert_ff, bad);
    L->gate_up_t = f32(m, N("ffn_gate_up_exps.scale"), (size_t)hp->n_expert, 0, bad);
    L->down_t = f32(m, N("ffn_down_exps.scale"), (size_t)hp->n_expert, 0, bad);
    if (il >= hp->core_start && il < hp->core_end) {
        static const char *ctrl[PN_IK_CTRL] = {"q", "k", "v", "ffn"};
        L->msg_query = f32(m, N("loop_msg_query.weight"), (size_t)E * PN_IK_CTRL, 1, bad);
        for (int c = 0; c < PN_IK_CTRL; c++) {
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_down.weight", il, ctrl[c]);
            qw(m, n, hp->gate_rank, 2 * E, &L->ctrl_down[c], bad);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_gain.weight", il, ctrl[c]);
            qw(m, n, E, hp->gate_rank, &L->ctrl_gain[c], bad);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_forget.weight", il, ctrl[c]);
            qw(m, n, E, hp->gate_rank, &L->ctrl_forget[c], bad);
        }
    }
#undef N
}

pn_ik_model *pn_ik_model_load(const char *gguf_path) {
    pn_ik_model *m = calloc(1, sizeof(*m));
    int bad = 0;

    if (!m)
        return NULL;
    m->gguf = pn_gguf_open(gguf_path);
    const char *fttw = getenv("PN_FTTW_ORACLE");
    if (m->gguf && fttw && *fttw && pn_gguf_attach_fttw(m->gguf, fttw) < 0) {
        fprintf(stderr, "inkling2: PN_FTTW_ORACLE=%s could not be attached\n", fttw);
        pn_ik_model_free(m);
        return NULL;
    }
    if (!m->gguf || read_hparams(m->gguf, &m->hp) != 0) {
        pn_ik_model_free(m);
        return NULL;
    }
    qw(m, "token_embd.weight", m->hp.vocab_padded, m->hp.n_embd, &m->embed, &bad);
    qw(m, "output.weight", m->hp.vocab_padded, m->hp.n_embd, &m->output, &bad);
    m->embed_norm = f32(m, "token_embd_norm.weight", (size_t)m->hp.n_embd, 1, &bad);
    m->out_norm = f32(m, "output_norm.weight", (size_t)m->hp.n_embd, 1, &bad);
    m->out_query = f32(m, "output_res_query.weight", (size_t)m->hp.n_embd, 1, &bad);
    for (int il = 0; il < m->hp.n_layer && !bad; il++)
        bind_layer(m, il, &bad);
    if (bad) {
        pn_ik_model_free(m);
        return NULL;
    }
    return m;
}

void pn_ik_model_free(pn_ik_model *m) {
    if (!m)
        return;
    for (int i = 0; i < m->n_owned; i++)
        free(m->owned[i]);
    free(m->owned);
    if (m->gguf)
        pn_gguf_close(m->gguf);
    free(m);
}
