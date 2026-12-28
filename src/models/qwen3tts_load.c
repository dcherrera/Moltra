/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_load.c
 * @brief  Qwen3-TTS attachment loader (qwen3tts_model.h): GGUF keys and tensors -> pn_q3tts_model.
 *
 * Speaker-encoder sizes come from its tensor shapes (dilations 2 / 3 / 4: the reference's defaults, not in the
 * config); codec and talker shapes from the qwen3tts.* keys.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_model.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "qwen3tts_cp_dev.h"

typedef struct {
    pn_gguf_file *g;
    pn_q3tts_model *m;
    char *err;
    size_t cap;
    int failed;
} q3l;

static void fail(q3l *l, const char *what, const char *name)
{
    if (!l->failed)
        snprintf(l->err, l->cap, "%s %s", what, name);
    l->failed = 1;
}

static size_t numel(const pn_gguf_tensor_info *t)
{
    size_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= (size_t)t->dims[d];
    return n;
}

/* A tensor widened to f32 on the host (caller frees), checked against `want` elements. */
static float *host_f32(q3l *l, const char *name, size_t want)
{
    pn_gguf_tensor_info *t = l->failed ? NULL : pn_gguf_find_tensor(l->g, name);
    const void *src = t ? pn_gguf_tensor_data(l->g, name) : NULL;
    float *out = src && numel(t) == want ? malloc(sizeof(float) * want) : NULL;
    if (!out || pn_dequantize(src, out, want, t->type) != 0) {
        free(out);
        fail(l, t && numel(t) != want ? "wrong size:" : "missing tensor", name);
        return NULL;
    }
    return out;
}

/* Upload host floats into an owned buffer. */
static pn_vbuf upload(q3l *l, float *host, size_t n)
{
    pn_q3tts_model *m = l->m;
    pn_vbuf b = { 0 };
    if (!host || l->failed)
        goto out;
    if (m->n_owned == m->cap_owned) {
        int cap = m->cap_owned ? 2 * m->cap_owned : 256;
        pn_vbuf *grown = realloc(m->owned, sizeof(pn_vbuf) * (size_t)cap);
        if (!grown) {
            fail(l, "out of memory at", "attach");
            goto out;
        }
        m->owned = grown;
        m->cap_owned = cap;
    }
    if (m->ops->alloc(&b, n) != 0 || m->ops->upload(&b, host, n) != 0) {
        fail(l, "out of memory at", "attach");
        goto out;
    }
    m->owned[m->n_owned++] = b;
out:
    free(host);
    return b;
}

static pn_vbuf vec(q3l *l, const char *name, size_t n)
{
    return upload(l, host_f32(l, name, n), n);
}

static pn_vbuf vecf(q3l *l, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static pn_vbuf vecf(q3l *l, size_t n, const char *fmt, ...)
{
    char name[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    return vec(l, name, n);
}

/* A BF16 table [rows][cols] left in the mapping. */
static const uint16_t *bf16_table(q3l *l, const char *name, size_t rows, size_t cols)
{
    pn_gguf_tensor_info *t = l->failed ? NULL : pn_gguf_find_tensor(l->g, name);
    if (!t || t->type != GGUF_QUANT_BF16 || t->n_dims != 2 || t->dims[0] != cols || t->dims[1] != rows) {
        fail(l, "missing or not a BF16 table:", name);
        return NULL;
    }
    return pn_gguf_tensor_data(l->g, name);
}

static void load_ids(q3l *l)
{
    pn_q3tts_model *m = l->m;
    pn_gguf_file *g = l->g;
#define U(field, key) m->field = (int)pn_gguf_get_u32(g, "qwen3tts." key, 0)
    U(d, "embedding_length");
    U(codec_vocab, "vocab_size");
    U(text_vocab, "text_vocab_size");
    U(codec_pad, "codec.pad");
    U(codec_bos, "codec.bos");
    U(codec_eos, "codec.eos");
    U(think, "codec.think");
    U(nothink, "codec.nothink");
    U(think_bos, "codec.think_bos");
    U(think_eos, "codec.think_eos");
    U(tts_bos, "token.tts_bos");
    U(tts_eos, "token.tts_eos");
    U(tts_pad, "token.tts_pad");
    U(im_start, "token.im_start");
    U(im_end, "token.im_end");
    U(assistant, "token.assistant");
    U(max_frames, "sampling.max_new_tokens");
#undef U
    pn_gguf_arr *names = pn_gguf_get_arr(g, "qwen3tts.codec.language_names");
    pn_gguf_arr *ids = pn_gguf_get_arr(g, "qwen3tts.codec.language_ids");
    m->n_langs = names && ids && names->n == ids->n && names->n <= Q3T_MAX_LANGS ? (int)names->n : 0;
    for (int i = 0; i < m->n_langs; i++) {
        const char *s = pn_gguf_arr_str(names, (uint64_t)i);
        uint64_t len = 0;
        memcpy(&len, s - 8, 8);
        snprintf(m->lang_name[i], sizeof(m->lang_name[i]), "%.*s", (int)(len < 15 ? len : 15), s);
        m->lang_id[i] = ((const int32_t *)ids->data)[i];
    }
    m->talker_sampling = (pn_q3t_sampling){
        .temperature = pn_gguf_get_f32(g, "qwen3tts.sampling.temperature", 0.9f),
        .top_p = pn_gguf_get_f32(g, "qwen3tts.sampling.top_p", 1.0f),
        .repetition_penalty = pn_gguf_get_f32(g, "qwen3tts.sampling.repetition_penalty", 1.05f),
        .top_k = (int)pn_gguf_get_u32(g, "qwen3tts.sampling.top_k", 50),
        .eos = m->codec_eos, .min_new = 2, .suppress_lo = m->codec_vocab - 1024, .suppress_hi = m->codec_vocab };
    m->cp_sampling = (pn_q3t_sampling){
        .temperature = pn_gguf_get_f32(g, "qwen3tts.cp.sampling.temperature", 0.9f),
        .top_p = pn_gguf_get_f32(g, "qwen3tts.cp.sampling.top_p", 1.0f), .repetition_penalty = 1.0f,
        .top_k = (int)pn_gguf_get_u32(g, "qwen3tts.cp.sampling.top_k", 50), .eos = -1 };
    if (m->d < 1 || m->codec_vocab <= 1024 || m->text_vocab < 1)
        fail(l, "missing", "qwen3tts hyper-parameters");
}

static void load_text_and_cp(q3l *l)
{
    pn_q3tts_model *m = l->m;
    q3t_code_predictor *cp = &m->cp;
    const size_t d = (size_t)m->d;
    pn_gguf_file *g = l->g;

    m->text_emb = bf16_table(l, "talker.model.text_embedding.weight", (size_t)m->text_vocab, d);
    m->codec_emb = bf16_table(l, "token_embd.weight", (size_t)m->codec_vocab, d);
    m->fc1_w = vec(l, "talker.text_projection.linear_fc1.weight", d * d);
    m->fc1_b = vec(l, "talker.text_projection.linear_fc1.bias", d);
    m->fc2_w = vec(l, "talker.text_projection.linear_fc2.weight", d * d);
    m->fc2_b = vec(l, "talker.text_projection.linear_fc2.bias", d);
    *cp = (q3t_code_predictor){ .layers = (int)pn_gguf_get_u32(g, "qwen3tts.cp.block_count", 0),
                                .d = (int)pn_gguf_get_u32(g, "qwen3tts.cp.embedding_length", 0),
                                .heads = (int)pn_gguf_get_u32(g, "qwen3tts.cp.attention.head_count", 0),
                                .kv_heads = (int)pn_gguf_get_u32(g, "qwen3tts.cp.attention.head_count_kv", 0),
                                .head_dim = (int)pn_gguf_get_u32(g, "qwen3tts.cp.attention.key_length", 0),
                                .ffn = (int)pn_gguf_get_u32(g, "qwen3tts.cp.feed_forward_length", 0),
                                .vocab = (int)pn_gguf_get_u32(g, "qwen3tts.cp.vocab_size", 0),
                                .eps = pn_gguf_get_f32(g, "qwen3tts.cp.attention.layer_norm_rms_epsilon", 1e-6f),
                                .theta = pn_gguf_get_f32(g, "qwen3tts.cp.rope.freq_base", 1e6f) };
    if (cp->layers < 1 || cp->layers > Q3T_MAX_CP_LAYERS || cp->d < 1) {
        fail(l, "bad", "code predictor hyper-parameters");
        return;
    }
    const size_t cd = (size_t)cp->d, qd = (size_t)cp->heads * cp->head_dim, kd = (size_t)cp->kv_heads * cp->head_dim;
    const size_t f = (size_t)cp->ffn, hd = (size_t)cp->head_dim;
#define P "talker.code_predictor."
    for (int i = 0; i < cp->layers; i++) {
        q3t_cp_layer *L = &cp->layer[i];
        L->in_norm = vecf(l, cd, P "model.layers.%d.input_layernorm.weight", i);
        L->q = vecf(l, qd * cd, P "model.layers.%d.self_attn.q_proj.weight", i);
        L->k = vecf(l, kd * cd, P "model.layers.%d.self_attn.k_proj.weight", i);
        L->v = vecf(l, kd * cd, P "model.layers.%d.self_attn.v_proj.weight", i);
        L->o = vecf(l, cd * qd, P "model.layers.%d.self_attn.o_proj.weight", i);
        L->q_norm = vecf(l, hd, P "model.layers.%d.self_attn.q_norm.weight", i);
        L->k_norm = vecf(l, hd, P "model.layers.%d.self_attn.k_norm.weight", i);
        L->post_norm = vecf(l, cd, P "model.layers.%d.post_attention_layernorm.weight", i);
        L->gate = vecf(l, f * cd, P "model.layers.%d.mlp.gate_proj.weight", i);
        L->up = vecf(l, f * cd, P "model.layers.%d.mlp.up_proj.weight", i);
        L->down = vecf(l, cd * f, P "model.layers.%d.mlp.down_proj.weight", i);
    }
    cp->norm = vec(l, P "model.norm.weight", cd);
    cp->proj_w = vec(l, P "small_to_mtp_projection.weight", cd * d);
    cp->proj_b = vec(l, P "small_to_mtp_projection.bias", cd);
    for (int k = 0; k < Q3T_CODEBOOKS - 1; k++) {
        char name[128];
        cp->head[k] = vecf(l, (size_t)cp->vocab * cd, P "lm_head.%d.weight", k);
        snprintf(name, sizeof(name), P "model.codec_embedding.%d.weight", k);
        cp->emb[k] = bf16_table(l, name, (size_t)cp->vocab, d);
    }
#undef P
}

/* GGUF dim i of a tensor (dims are reversed: 0 = the innermost, e.g. a conv's kernel), or 0. */
static int tdim(q3l *l, const char *name, int i)
{
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(l->g, name);
    return t && (uint32_t)i < t->n_dims ? (int)t->dims[i] : 0;
}

static void load_speaker(q3l *l)
{
    static const int dil[Q3V_SE_BLOCKS] = { 2, 3, 4 };   /* the reference's enc_dilations [1, 2, 3, 4, 1] */
    pn_q3tts_spk *s = &l->m->spk;
#define S "speaker_encoder."
    *s = (pn_q3tts_spk){ .k0 = tdim(l, S "blocks.0.conv.weight", 0), .n_mels = tdim(l, S "blocks.0.conv.weight", 1),
                         .channels = tdim(l, S "blocks.0.conv.weight", 2),
                         .se_channels = tdim(l, S "blocks.1.se_block.conv1.weight", 2),
                         .mfa_channels = tdim(l, S "mfa.conv.weight", 2),
                         .att_channels = tdim(l, S "asp.tdnn.conv.weight", 2), .dim = tdim(l, S "fc.weight", 2) };
    const size_t c = (size_t)s->channels, cs = c / Q3V_SCALE, se = (size_t)s->se_channels;
    const size_t mf = (size_t)s->mfa_channels, at = (size_t)s->att_channels;
    const int k = tdim(l, S "blocks.1.res2net_block.blocks.0.conv.weight", 0);
    if (!s->k0 || !s->n_mels || c % Q3V_SCALE || !se || mf != 3 * c || !at || !s->dim || !k) {
        fail(l, "bad", "speaker encoder shapes");
        return;
    }
    s->b0 = (q3v_conv){ vec(l, S "blocks.0.conv.weight", c * (size_t)s->n_mels * (size_t)s->k0),
                        vec(l, S "blocks.0.conv.bias", c) };
    for (int b = 0; b < Q3V_SE_BLOCKS; b++) {
        q3v_se_block *B = &s->blk[b];
        B->kernel = k;
        B->dilation = dil[b];
        B->tdnn1 = (q3v_conv){ vecf(l, c * c, S "blocks.%d.tdnn1.conv.weight", b + 1),
                               vecf(l, c, S "blocks.%d.tdnn1.conv.bias", b + 1) };
        B->tdnn2 = (q3v_conv){ vecf(l, c * c, S "blocks.%d.tdnn2.conv.weight", b + 1),
                               vecf(l, c, S "blocks.%d.tdnn2.conv.bias", b + 1) };
        for (int i = 0; i < Q3V_SCALE - 1; i++)
            B->res[i] = (q3v_conv){ vecf(l, cs * cs * (size_t)k, S "blocks.%d.res2net_block.blocks.%d.conv.weight",
                                         b + 1, i),
                                    vecf(l, cs, S "blocks.%d.res2net_block.blocks.%d.conv.bias", b + 1, i) };
        B->se1 = (q3v_conv){ vecf(l, se * c, S "blocks.%d.se_block.conv1.weight", b + 1),
                             vecf(l, se, S "blocks.%d.se_block.conv1.bias", b + 1) };
        B->se2 = (q3v_conv){ vecf(l, c * se, S "blocks.%d.se_block.conv2.weight", b + 1),
                             vecf(l, c, S "blocks.%d.se_block.conv2.bias", b + 1) };
    }
    s->mfa = (q3v_conv){ vec(l, S "mfa.conv.weight", mf * mf), vec(l, S "mfa.conv.bias", mf) };
    s->asp_tdnn = (q3v_conv){ vec(l, S "asp.tdnn.conv.weight", at * 3 * mf), vec(l, S "asp.tdnn.conv.bias", at) };
    s->asp_conv = (q3v_conv){ vec(l, S "asp.conv.weight", mf * at), vec(l, S "asp.conv.bias", mf) };
    s->fc = (q3v_conv){ vec(l, S "fc.weight", (size_t)s->dim * 2 * mf), vec(l, S "fc.bias", (size_t)s->dim) };
#undef S
}

/* A host tensor scaled row-wise: w[r][:] *= s[r] (layer scales, ConvNeXt gamma), then uploaded. */
static pn_vbuf scaled(q3l *l, const char *name, size_t rows, size_t cols, const char *scale)
{
    float *w = host_f32(l, name, rows * cols), *s = host_f32(l, scale, rows);
    if (w && s)
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < cols; c++)
                w[r * cols + c] *= s[r];
    free(s);
    return upload(l, w, rows * cols);
}

/* codebook = embedding_sum / max(cluster_usage, 1e-5), row-wise. */
static pn_vbuf codebook(q3l *l, const char *pre, size_t size, size_t dim)
{
    char a[160], b[160];
    snprintf(a, sizeof(a), "%s._codebook.embedding_sum", pre);
    snprintf(b, sizeof(b), "%s._codebook.cluster_usage", pre);
    float *sum = host_f32(l, a, size * dim), *use = host_f32(l, b, size);
    if (sum && use)
        for (size_t i = 0; i < size; i++)
            for (size_t j = 0; j < dim; j++)
                sum[i * dim + j] /= use[i] > 1e-5f ? use[i] : 1e-5f;
    free(use);
    return upload(l, sum, size * dim);
}

static void load_codec(q3l *l)
{
    pn_q3tts_codec *c = &l->m->codec;
    pn_gguf_file *g = l->g;
#define CK(key) ((int)pn_gguf_get_u32(g, "qwen3tts.codec." key, 0))
    *c = (pn_q3tts_codec){ .codebook_size = CK("codebook_size"), .vq_dim = CK("codebook_dim") / 2,
                           .vq_out = CK("codebook_dim"), .latent = CK("latent_dim"), .hidden = CK("embedding_length"),
                           .heads = CK("attention.head_count"), .head_dim = CK("attention.key_length"),
                           .layers = CK("block_count"), .ffn = CK("feed_forward_length"),
                           .window = CK("attention.sliding_window"), .decoder_dim = CK("decoder_dim"),
                           .rope_theta = pn_gguf_get_f32(g, "qwen3tts.codec.rope.freq_base", 10000.0f),
                           .rms_eps = pn_gguf_get_f32(g, "qwen3tts.codec.attention.layer_norm_rms_epsilon", 1e-5f) };
#undef CK
    pn_gguf_arr *r = pn_gguf_get_arr(g, "qwen3tts.codec.upsample_rates");
    pn_gguf_arr *u = pn_gguf_get_arr(g, "qwen3tts.codec.upsampling_ratios");
    if (!r || r->n != Q3C_BLOCKS || !u || u->n != Q3C_UPS) {
        fail(l, "missing", "qwen3tts.codec upsampling keys");
        return;
    }
    for (int i = 0; i < Q3C_BLOCKS; i++)
        c->rates[i] = ((const int32_t *)r->data)[i];
    for (int i = 0; i < Q3C_UPS; i++)
        c->up_ratios[i] = ((const int32_t *)u->data)[i];
    if (c->layers < 1 || c->layers > 16 || c->vq_dim < 1 || c->decoder_dim % 16 != 0) {
        fail(l, "bad", "codec hyper-parameters");
        return;
    }
    const size_t cs = (size_t)c->codebook_size, vd = (size_t)c->vq_dim, vo = (size_t)c->vq_out;
    const size_t lat = (size_t)c->latent, hid = (size_t)c->hidden, qd = (size_t)c->heads * c->head_dim;
    const size_t f = (size_t)c->ffn;
#define D "codec.decoder."
    c->codebook[0] = codebook(l, D "quantizer.rvq_first.vq.layers.0", cs, vd);
    for (int q = 1; q < Q3C_CODEBOOKS; q++) {
        char pre[96];
        snprintf(pre, sizeof(pre), D "quantizer.rvq_rest.vq.layers.%d", q - 1);
        c->codebook[q] = codebook(l, pre, cs, vd);
    }
    c->group_proj[0] = vec(l, D "quantizer.rvq_first.output_proj.weight", vo * vd);
    c->group_proj[1] = vec(l, D "quantizer.rvq_rest.output_proj.weight", vo * vd);
    c->pre_conv = (q3c_lin){ vec(l, D "pre_conv.conv.weight", lat * vo * 3), vec(l, D "pre_conv.conv.bias", lat) };
    c->t_in = (q3c_lin){ vec(l, D "pre_transformer.input_proj.weight", hid * lat),
                         vec(l, D "pre_transformer.input_proj.bias", hid) };
    c->t_out = (q3c_lin){ vec(l, D "pre_transformer.output_proj.weight", lat * hid),
                          vec(l, D "pre_transformer.output_proj.bias", lat) };
    c->layer = l->m->codec_layers;
    for (int i = 0; i < c->layers; i++) {
        q3c_layer *L = &c->layer[i];
        char o[128], os[128], dn[128], ds[128];
        snprintf(o, sizeof(o), D "pre_transformer.layers.%d.self_attn.o_proj.weight", i);
        snprintf(os, sizeof(os), D "pre_transformer.layers.%d.self_attn_layer_scale.scale", i);
        snprintf(dn, sizeof(dn), D "pre_transformer.layers.%d.mlp.down_proj.weight", i);
        snprintf(ds, sizeof(ds), D "pre_transformer.layers.%d.mlp_layer_scale.scale", i);
        L->in_norm = vecf(l, hid, D "pre_transformer.layers.%d.input_layernorm.weight", i);
        L->q = vecf(l, qd * hid, D "pre_transformer.layers.%d.self_attn.q_proj.weight", i);
        L->k = vecf(l, qd * hid, D "pre_transformer.layers.%d.self_attn.k_proj.weight", i);
        L->v = vecf(l, qd * hid, D "pre_transformer.layers.%d.self_attn.v_proj.weight", i);
        L->o = scaled(l, o, hid, qd, os);
        L->post_norm = vecf(l, hid, D "pre_transformer.layers.%d.post_attention_layernorm.weight", i);
        L->gate = vecf(l, f * hid, D "pre_transformer.layers.%d.mlp.gate_proj.weight", i);
        L->up = vecf(l, f * hid, D "pre_transformer.layers.%d.mlp.up_proj.weight", i);
        L->down = scaled(l, dn, hid, f, ds);
    }
    c->t_norm = vec(l, D "pre_transformer.norm.weight", hid);
    for (int u = 0; u < Q3C_UPS; u++) {
        q3c_upstage *S = &c->stage[u];
        char pw2[96], g[96];
        snprintf(pw2, sizeof(pw2), D "upsample.%d.1.pwconv2.weight", u);
        snprintf(g, sizeof(g), D "upsample.%d.1.gamma", u);
        S->up = (q3c_lin){ vecf(l, lat * lat * 2, D "upsample.%d.0.conv.weight", u),
                           vecf(l, lat, D "upsample.%d.0.conv.bias", u) };
        S->dw = (q3c_lin){ vecf(l, lat * 7, D "upsample.%d.1.dwconv.conv.weight", u),
                           vecf(l, lat, D "upsample.%d.1.dwconv.conv.bias", u) };
        S->ln_w = vecf(l, lat, D "upsample.%d.1.norm.weight", u);
        S->ln_b = vecf(l, lat, D "upsample.%d.1.norm.bias", u);
        S->pw1 = (q3c_lin){ vecf(l, 4 * lat * lat, D "upsample.%d.1.pwconv1.weight", u),
                            vecf(l, 4 * lat, D "upsample.%d.1.pwconv1.bias", u) };
        S->pw2.w = scaled(l, pw2, lat, 4 * lat, g);
        char pb[96];
        snprintf(pb, sizeof(pb), D "upsample.%d.1.pwconv2.bias", u);
        S->pw2.b = scaled(l, pb, lat, 1, g);
    }
    size_t dd = (size_t)c->decoder_dim;
    c->dec_in = (q3c_lin){ vec(l, D "decoder.0.conv.weight", dd * lat * 7), vec(l, D "decoder.0.conv.bias", dd) };
    for (int i = 0; i < Q3C_BLOCKS; i++, dd /= 2) {
        q3c_block *B = &c->blk[i];
        size_t h = dd / 2, k = 2 * (size_t)c->rates[i];
        B->act = (q3c_snake){ vecf(l, dd, D "decoder.%d.block.0.alpha", i + 1),
                              vecf(l, dd, D "decoder.%d.block.0.beta", i + 1) };
        B->up = (q3c_lin){ vecf(l, dd * h * k, D "decoder.%d.block.1.conv.weight", i + 1),
                           vecf(l, h, D "decoder.%d.block.1.conv.bias", i + 1) };
        for (int u = 0; u < 3; u++) {
            q3c_resunit *R = &B->res[u];
            R->a1 = (q3c_snake){ vecf(l, h, D "decoder.%d.block.%d.act1.alpha", i + 1, u + 2),
                                 vecf(l, h, D "decoder.%d.block.%d.act1.beta", i + 1, u + 2) };
            R->a2 = (q3c_snake){ vecf(l, h, D "decoder.%d.block.%d.act2.alpha", i + 1, u + 2),
                                 vecf(l, h, D "decoder.%d.block.%d.act2.beta", i + 1, u + 2) };
            R->c1 = (q3c_lin){ vecf(l, h * h * 7, D "decoder.%d.block.%d.conv1.conv.weight", i + 1, u + 2),
                               vecf(l, h, D "decoder.%d.block.%d.conv1.conv.bias", i + 1, u + 2) };
            R->c2 = (q3c_lin){ vecf(l, h * h, D "decoder.%d.block.%d.conv2.conv.weight", i + 1, u + 2),
                               vecf(l, h, D "decoder.%d.block.%d.conv2.conv.bias", i + 1, u + 2) };
        }
    }
    c->final_act = (q3c_snake){ vec(l, D "decoder.5.alpha", dd), vec(l, D "decoder.5.beta", dd) };
    c->dec_out = (q3c_lin){ vec(l, D "decoder.6.conv.weight", dd * 7), vec(l, D "decoder.6.conv.bias", 1) };
#undef D
}

pn_q3tts_model *pn_q3tts_attach(pn_gguf_file *gguf, const pn_voc_ops *ops, char *err, size_t err_cap)
{
    pn_q3tts_model *m = calloc(1, sizeof(*m));
    q3l l = { gguf, m, err, err_cap, 0 };
    if (!m) {
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    m->ops = ops;
    load_ids(&l);
    load_text_and_cp(&l);
    load_speaker(&l);
    if (!l.failed)
        load_codec(&l);
    if (l.failed) {
        pn_q3tts_free(m);
        return NULL;
    }
    return m;
}

int pn_q3tts_ring_cap(int ctx_cap, const pn_q3tts_model *m)
{
    if (!m || m->max_frames <= 0)
        return ctx_cap;
    int need = Q3T_PROMPT_ROWS + m->max_frames;
    return ctx_cap > 0 && ctx_cap < need ? ctx_cap : need;
}

void pn_q3tts_free(void *model)
{
    pn_q3tts_model *m = model;
    if (!m)
        return;
    if (m->cp_dev) {
        m->cp_dev->free(m->cp_dev->ctx);
        free((void *)m->cp_dev);
    }
    for (int i = 0; i < m->n_owned; i++)
        m->ops->release(&m->owned[i]);
    free(m->owned);
    free(m);
}

void pn_q3tts_bf16_row(const uint16_t *row, int n, float *out)
{
    for (int i = 0; i < n; i++) {
        uint32_t bits = (uint32_t)row[i] << 16;
        memcpy(&out[i], &bits, sizeof(float));
    }
}

int pn_q3tts_lang(const pn_q3tts_model *m, const char *name)
{
    for (int i = 0; name && i < m->n_langs; i++)
        if (strcmp(m->lang_name[i], name) == 0)
            return m->lang_id[i];
    return -1;
}
