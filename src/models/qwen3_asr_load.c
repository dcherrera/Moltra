/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_load.c
 * @brief  Qwen3-ASR audio tower from a `qwen3asr` GGUF (see qwen3_asr_load.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3_asr_load.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define A(s) "qwen3asr.audio." s
#define TOK(s) "qwen3asr.token." s

static int read_hparams(pn_gguf_file *g, pn_asr_hparams *hp, char *err, size_t cap)
{
    memset(hp, 0, sizeof(*hp));
    hp->sample_rate = (int)pn_gguf_get_u32(g, A("sample_rate"), 16000);
    hp->n_fft = (int)pn_gguf_get_u32(g, A("n_fft"), 400);
    hp->hop = (int)pn_gguf_get_u32(g, A("hop_length"), 160);
    hp->n_mels = (int)pn_gguf_get_u32(g, A("n_mels"), 0);
    hp->chunk_frames = (int)pn_gguf_get_u32(g, A("chunk_frames"), 100);
    hp->window_frames = (int)pn_gguf_get_u32(g, A("window_infer_frames"), 800);
    hp->conv_ch = (int)pn_gguf_get_u32(g, A("conv_channels"), 0);
    hp->d_model = (int)pn_gguf_get_u32(g, A("embedding_length"), 0);
    hp->n_layer = (int)pn_gguf_get_u32(g, A("block_count"), 0);
    hp->n_head = (int)pn_gguf_get_u32(g, A("attention.head_count"), 0);
    hp->ffn = (int)pn_gguf_get_u32(g, A("feed_forward_length"), 0);
    hp->out_dim = (int)pn_gguf_get_u32(g, A("output_length"), 0);
    hp->max_source_positions = (int)pn_gguf_get_u32(g, A("max_source_positions"), 1500);
    hp->ln_eps = 1e-5f;
    hp->tok_audio_start = pn_gguf_get_u32(g, TOK("audio_start"), 0);
    hp->tok_audio_end = pn_gguf_get_u32(g, TOK("audio_end"), 0);
    hp->tok_audio_pad = pn_gguf_get_u32(g, TOK("audio_pad"), 0);
    hp->tok_asr_text = pn_gguf_get_u32(g, TOK("asr_text"), 0);
    hp->tok_im_start = pn_gguf_get_u32(g, TOK("im_start"), 0);
    hp->tok_im_end = pn_gguf_get_u32(g, TOK("im_end"), 0);
    pn_gguf_arr *stop = pn_gguf_get_arr(g, TOK("stop"));
    for (int i = 0; stop && stop->elem_type == GGUF_TYPE_INT32 && (uint64_t)i < stop->n && i < 2; i++)
        hp->tok_stop[i] = (uint32_t)((const int32_t *)stop->data)[i];
    free(stop);
    int ok = hp->n_mels > 0 && hp->conv_ch > 0 && hp->d_model > 0 && hp->n_layer > 0 && hp->n_head > 0 &&
             hp->d_model % hp->n_head == 0 && hp->ffn > 0 && hp->out_dim > 0 && hp->n_layer <= PN_ASR_MAX_ENC_LAYERS &&
             hp->chunk_frames == 100 && hp->window_frames % hp->chunk_frames == 0 && hp->tok_audio_pad != 0;
    if (!ok)
        snprintf(err, cap, "missing or inconsistent qwen3asr.audio.* / qwen3asr.token.* keys");
    return ok ? 0 : -1;
}

/* A matrix [rows][cols] (GGUF dims: cols fastest; a 4-D conv weight folds its kernel and input channels). */
static int matrix(pn_gguf_file *g, const char *name, int rows, int cols, pn_asr_weight *w, char *err, size_t cap)
{
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, name);
    uint64_t inner = 1;
    for (uint32_t d = 0; t && d + 1 < t->n_dims; d++)
        inner *= t->dims[d];
    int type_ok = t && (t->type == GGUF_QUANT_F32 || t->type == GGUF_QUANT_BF16 || t->type == GGUF_QUANT_F16 ||
                        t->type == GGUF_QUANT_Q8_0);
    if (!t || !type_ok || inner != (uint64_t)cols || t->dims[t->n_dims - 1] != (uint64_t)rows) {
        snprintf(err, cap, "%s: missing, an unsupported type, or not [%d][%d]", name, rows, cols);
        return -1;
    }
    w->host = pn_gguf_tensor_data(g, name);
    w->dev = NULL;
    w->type = t->type == GGUF_QUANT_F32 ? PN_ASR_W_F32 : t->type == GGUF_QUANT_BF16 ? PN_ASR_W_BF16
              : t->type == GGUF_QUANT_F16 ? PN_ASR_W_F16 : PN_ASR_W_Q8_0;
    w->rows = rows;
    w->cols = cols;
    return w->host ? 0 : -1;
}

/* A vector of n as an owned f32 copy. */
static int vector(pn_qwen3_asr_model *m, pn_gguf_file *g, const char *name, int n, pn_asr_buf *b, char *err,
                  size_t cap)
{
    pn_asr_weight w;
    if (matrix(g, name, n, 1, &w, err, cap) != 0)
        return -1;
    if (w.type != PN_ASR_W_F32 && w.type != PN_ASR_W_BF16) {
        snprintf(err, cap, "%s: a vector must be F32 or BF16", name);
        return -1;
    }
    float *v = malloc((size_t)n * sizeof(float));
    if (v && m->n_owned == m->cap_owned) {
        float **grown = realloc(m->owned, (size_t)(m->cap_owned * 2 + 64) * sizeof(float *));
        if (grown) {
            m->owned = grown;
            m->cap_owned = m->cap_owned * 2 + 64;
        }
    }
    if (!v || m->n_owned == m->cap_owned) {
        free(v);
        snprintf(err, cap, "out of memory");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (w.type == PN_ASR_W_F32) {
            v[i] = ((const float *)w.host)[i];
        } else {
            uint32_t x = (uint32_t)((const uint16_t *)w.host)[i] << 16;
            memcpy(&v[i], &x, 4);
        }
    }
    m->owned[m->n_owned++] = v;
    b->p = v;
    b->n = (size_t)n;
    return 0;
}

static int load_layer(pn_qwen3_asr_model *m, pn_gguf_file *g, int i, char *err, size_t cap)
{
    const pn_asr_hparams *hp = &m->hp;
    pn_asr_enc_layer *l = &m->enc.layer[i];
    int d = hp->d_model;
    char n[128];
#define NAME(s) (snprintf(n, sizeof(n), "audio_tower.layers.%d.%s", i, s), n)
    return matrix(g, NAME("self_attn.q_proj.weight"), d, d, &l->wq, err, cap) ||
                   matrix(g, NAME("self_attn.k_proj.weight"), d, d, &l->wk, err, cap) ||
                   matrix(g, NAME("self_attn.v_proj.weight"), d, d, &l->wv, err, cap) ||
                   matrix(g, NAME("self_attn.out_proj.weight"), d, d, &l->wo, err, cap) ||
                   matrix(g, NAME("fc1.weight"), hp->ffn, d, &l->w1, err, cap) ||
                   matrix(g, NAME("fc2.weight"), d, hp->ffn, &l->w2, err, cap) ||
                   vector(m, g, NAME("self_attn.q_proj.bias"), d, &l->bq, err, cap) ||
                   vector(m, g, NAME("self_attn.k_proj.bias"), d, &l->bk, err, cap) ||
                   vector(m, g, NAME("self_attn.v_proj.bias"), d, &l->bv, err, cap) ||
                   vector(m, g, NAME("self_attn.out_proj.bias"), d, &l->bo, err, cap) ||
                   vector(m, g, NAME("fc1.bias"), hp->ffn, &l->b1, err, cap) ||
                   vector(m, g, NAME("fc2.bias"), d, &l->b2, err, cap) ||
                   vector(m, g, NAME("self_attn_layer_norm.weight"), d, &l->ln1_g, err, cap) ||
                   vector(m, g, NAME("self_attn_layer_norm.bias"), d, &l->ln1_b, err, cap) ||
                   vector(m, g, NAME("final_layer_norm.weight"), d, &l->ln2_g, err, cap) ||
                   vector(m, g, NAME("final_layer_norm.bias"), d, &l->ln2_b, err, cap)
               ? -1
               : 0;
#undef NAME
}

static int load_tower(pn_qwen3_asr_model *m, pn_gguf_file *g, char *err, size_t cap)
{
    const pn_asr_hparams *hp = &m->hp;
    int ch = hp->conv_ch, f3 = ((((hp->n_mels + 1) / 2) + 1) / 2 + 1) / 2;
    char n[64];
    for (int c = 0; c < 3; c++) {
        snprintf(n, sizeof(n), "audio_tower.conv2d%d.weight", c + 1);
        if (matrix(g, n, ch, (c == 0 ? 1 : ch) * 9, &m->enc.conv[c], err, cap))
            return -1;
        snprintf(n, sizeof(n), "audio_tower.conv2d%d.bias", c + 1);
        if (vector(m, g, n, ch, &m->enc.conv_b[c], err, cap))
            return -1;
    }
    if (matrix(g, "audio_tower.conv_out.weight", hp->d_model, ch * f3, &m->enc.conv_out, err, cap))
        return -1;
    for (int i = 0; i < hp->n_layer; i++)
        if (load_layer(m, g, i, err, cap) != 0)
            return -1;
    return vector(m, g, "audio_tower.ln_post.weight", hp->d_model, &m->enc.ln_post_g, err, cap) ||
                   vector(m, g, "audio_tower.ln_post.bias", hp->d_model, &m->enc.ln_post_b, err, cap) ||
                   matrix(g, "audio_tower.proj1.weight", hp->d_model, hp->d_model, &m->enc.proj1, err, cap) ||
                   vector(m, g, "audio_tower.proj1.bias", hp->d_model, &m->enc.proj1_b, err, cap) ||
                   matrix(g, "audio_tower.proj2.weight", hp->out_dim, hp->d_model, &m->enc.proj2, err, cap) ||
                   vector(m, g, "audio_tower.proj2.bias", hp->out_dim, &m->enc.proj2_b, err, cap)
               ? -1
               : 0;
}

pn_qwen3_asr_model *pn_qwen3_asr_attach(pn_gguf_file *gguf, char *err, size_t err_cap)
{
    pn_qwen3_asr_model *m = calloc(1, sizeof(*m));
    if (!m) {
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    if (read_hparams(gguf, &m->hp, err, err_cap) != 0 || load_tower(m, gguf, err, err_cap) != 0) {
        pn_qwen3_asr_free(m);
        return NULL;
    }
    return m;
}

void pn_qwen3_asr_free(void *model)
{
    pn_qwen3_asr_model *m = model;
    if (!m)
        return;
    if (m->ops_free)
        m->ops_free(m);
    for (int i = 0; i < m->n_owned; i++)
        free(m->owned[i]);
    free(m->owned);
    free(m);
}
