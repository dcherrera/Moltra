/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_cond.c
 * @brief  ACE-Step condition encoder (see acestep_cond.h): loading, the bidirectional Qwen3 encoder stack on the op
 *         table, and the packing.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_cond.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/pn_log.h"
#include "../diffusion/pn_dit_host.h"
#include "acestep_fsq.h"

#define BE (c->ops->backend)

static int load_encoder(pn_ace_cond *c, pn_gguf_file *f, const char *prefix, int n_layers, int in_dim,
                        pn_ace_encoder *e)
{
    char p[160], n[192];
    e->n_layers = n_layers;
    e->in_dim = in_dim;
    snprintf(p, sizeof(p), "%s.embed_tokens", prefix);
    if (pn_ace_w_linear(&c->own, f, p, c->hidden, in_dim, 1, &e->embed))
        return -1;
    for (int i = 0; i < n_layers; i++) {
        pn_ace_enc_layer *L = &e->layer[i];
        snprintf(p, sizeof(p), "%s.layers.%d", prefix, i);
        snprintf(n, sizeof(n), "%s.input_layernorm.weight", p);
        L->in_norm = pn_ace_w_buf(&c->own, f, n, (uint64_t)c->hidden);
        snprintf(n, sizeof(n), "%s.post_attention_layernorm.weight", p);
        L->post_norm = pn_ace_w_buf(&c->own, f, n, (uint64_t)c->hidden);
        if (!L->in_norm || !L->post_norm)
            return -1;
        snprintf(n, sizeof(n), "%s.self_attn", p);
        if (pn_ace_w_attn(&c->own, f, n, c->hidden, c->heads, c->kv_heads, c->head_dim, &L->at))
            return -1;
        snprintf(n, sizeof(n), "%s.mlp.gate_proj", p);
        if (pn_ace_w_linear(&c->own, f, n, c->inter, c->hidden, 0, &L->gate))
            return -1;
        snprintf(n, sizeof(n), "%s.mlp.up_proj", p);
        if (pn_ace_w_linear(&c->own, f, n, c->inter, c->hidden, 0, &L->up))
            return -1;
        snprintf(n, sizeof(n), "%s.mlp.down_proj", p);
        if (pn_ace_w_linear(&c->own, f, n, c->hidden, c->inter, 0, &L->down))
            return -1;
        L->sliding = i % 2 == 0;  /* layer_types: sliding, full, ... */
    }
    snprintf(n, sizeof(n), "%s.norm.weight", prefix);
    return (e->norm = pn_ace_w_buf(&c->own, f, n, (uint64_t)c->hidden)) ? 0 : -1;
}

/* acestep.fsq_input_levels must be the levels the FSQ map is written for. */
static int fsq_levels_ok(pn_gguf_file *f)
{
    static const int32_t want[PN_ACE_FSQ_DIMS] = { 8, 8, 8, 5, 5, 5 };
    pn_gguf_arr *a = pn_gguf_get_arr(f, "acestep.fsq_input_levels");
    int ok = a && a->elem_type == GGUF_TYPE_INT32 && a->n == PN_ACE_FSQ_DIMS &&
             memcmp(a->data, want, sizeof(want)) == 0;
    if (!ok)
        pn_logf("acestep cond: acestep.fsq_input_levels is not [8, 8, 8, 5, 5, 5]\n");
    return ok;
}

static int cfg(pn_gguf_file *f, const char *key, int *out)
{
    *out = (int)pn_gguf_get_u32(f, key, 0);
    if (!*out)
        pn_logf("acestep cond: missing or zero %s\n", key);
    return *out ? 0 : -1;
}

int pn_ace_cond_load(pn_ace_cond *c, pn_gguf_file *f, const pn_dit_ops *ops)
{
    memset(c, 0, sizeof(*c));
    c->ops = c->own.ops = ops;
    int n_lyric = 0, n_timbre = 0, n_detok = 0;
    const char *arch = pn_gguf_get_str(f, "general.architecture");
    int bad = !arch || strcmp(arch, "acestep-dit") != 0;
    bad |= cfg(f, "acestep.hidden_size", &c->hidden) | cfg(f, "acestep.intermediate_size", &c->inter) |
           cfg(f, "acestep.num_attention_heads", &c->heads) | cfg(f, "acestep.num_key_value_heads", &c->kv_heads) |
           cfg(f, "acestep.head_dim", &c->head_dim) | cfg(f, "acestep.sliding_window", &c->window) |
           cfg(f, "acestep.text_hidden_dim", &c->text_dim) | cfg(f, "acestep.timbre_hidden_dim", &c->timbre_dim) |
           cfg(f, "acestep.timbre_fix_frame", &c->timbre_frames) |
           cfg(f, "acestep.num_lyric_encoder_hidden_layers", &n_lyric) |
           cfg(f, "acestep.num_timbre_encoder_hidden_layers", &n_timbre) |
           cfg(f, "acestep.num_attention_pooler_hidden_layers", &n_detok) | cfg(f, "acestep.pool_window_size", &c->pool) |
           cfg(f, "acestep.audio_acoustic_hidden_dim", &c->latent_ch);
    bad |= !fsq_levels_ok(f);
    c->eps = pn_gguf_get_f32(f, "acestep.rms_norm_eps", 0.0f);
    c->rope_theta = pn_gguf_get_f32(f, "acestep.rope_theta", 0.0f);
    if (bad || n_lyric > PN_ACE_ENC_MAX_LAYERS || n_timbre > PN_ACE_ENC_MAX_LAYERS || n_detok > PN_ACE_ENC_MAX_LAYERS ||
        c->latent_ch != c->timbre_dim || c->eps <= 0 ||
        c->rope_theta <= 0 || c->heads % c->kv_heads) {
        pn_logf("acestep cond: not an acestep-dit GGUF or bad hyper-parameters\n");
        return -1;
    }
    const pn_gguf_tensor_info *ti;
    c->silence_frames = (int)pn_gguf_get_u32(f, "acestep.silence_frames", 0);
    c->silence = pn_ace_w_tensor(f, "silence_latent", (uint64_t)c->timbre_dim, (uint64_t)c->silence_frames, 0, &ti);
    if (!c->silence || ti->type != GGUF_QUANT_F32 || c->silence_frames < c->timbre_frames ||
        load_encoder(c, f, "encoder.lyric_encoder", n_lyric, c->text_dim, &c->lyric) ||
        load_encoder(c, f, "encoder.timbre_encoder", n_timbre, c->timbre_dim, &c->timbre) ||
        pn_ace_w_linear(&c->own, f, "encoder.text_projector", c->hidden, c->text_dim, 0, &c->text_proj) ||
        load_encoder(c, f, "detokenizer", n_detok, c->hidden, &c->detok) ||
        pn_ace_w_linear(&c->own, f, "tokenizer.quantizer.project_out", c->hidden, PN_ACE_FSQ_DIMS, 1, &c->fsq_out) ||
        pn_ace_w_linear(&c->own, f, "detokenizer.proj_out", c->latent_ch, c->hidden, 1, &c->detok_out) ||
        !(c->special = pn_ace_w_host(&c->own, f, "detokenizer.special_tokens", (uint64_t)c->hidden, (uint64_t)c->pool, 1))) {
        pn_ace_cond_free(c);
        return -1;
    }
    if (pn_gguf_find_tensor(f, "tokenizer.attention_pooler.special_token")) {
        if (load_encoder(c, f, "tokenizer.attention_pooler", n_detok, c->hidden, &c->tok) ||
            pn_ace_w_linear(&c->own, f, "tokenizer.audio_acoustic_proj", c->hidden, c->latent_ch, 1, &c->tok_proj) ||
            pn_ace_w_linear(&c->own, f, "tokenizer.quantizer.project_in", PN_ACE_FSQ_DIMS, c->hidden, 1, &c->tok_in) ||
            !(c->tok_cls = pn_ace_w_host(&c->own, f, "tokenizer.attention_pooler.special_token", (uint64_t)c->hidden,
                                         1, 1))) {
            pn_ace_cond_free(c);
            return -1;
        }
        c->has_tok = 1;
    }
    return 0;
}

void pn_ace_cond_free(pn_ace_cond *c)
{
    pn_ace_owner_free(&c->own);
    const pn_dit_ops *ops = c->ops;
    memset(c, 0, sizeof(*c));
    c->ops = c->own.ops = ops;
}

int pn_ace_cond_lyric_lookup(pn_gguf_file *te, const int *ids, int n, int dim, float *out)
{
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(te, "token_embd.weight");
    const void *d = pn_gguf_tensor_data(te, "token_embd.weight");
    if (!ti || !d || ti->n_dims != 2 || ti->dims[0] != (uint64_t)dim ||
        (ti->type != GGUF_QUANT_BF16 && ti->type != GGUF_QUANT_F32)) {
        pn_logf("acestep cond: the text encoder has no usable token_embd.weight\n");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint64_t)ids[i] >= ti->dims[1])
            return -1;
        for (int j = 0; j < dim; j++)
            out[(size_t)i * dim + j] = pn_ace_w_elem(ti, d, (size_t)ids[i] * dim + j);
    }
    return 0;
}

int pn_ace_cond_rows(int n_text, int n_lyric)
{
    return n_lyric + 1 + n_text;
}

/* softmax attention of `rows` rows; group > 0 makes it block-diagonal over consecutive groups of `group` rows (each
 * group's q / k / v copied into s[0..2], the result out of s[3]). */
static int attend(const pn_ace_cond *c, pn_dit_buf *att, pn_dit_buf *q, pn_dit_buf *k, pn_dit_buf *v, int rows,
                  int group, int window, pn_dit_buf *const s[4])
{
    const pn_dit_ops *o = c->ops;
    const size_t qd = (size_t)c->heads * c->head_dim, kvd = (size_t)c->kv_heads * c->head_dim;
    if (group <= 0 || group >= rows) {
        pn_dit_attn_shape sh = { rows, rows, c->heads, c->kv_heads, c->head_dim, window, NULL, 0.0f };
        return o->attn(BE, att, q, k, v, &sh);
    }
    for (int g0 = 0; g0 < rows; g0 += group) {
        const int n = rows - g0 < group ? rows - g0 : group;
        pn_dit_attn_shape sh = { n, n, c->heads, c->kv_heads, c->head_dim, window, NULL, 0.0f };
        if (o->copy(BE, s[0], 0, q, g0 * qd, n * qd) || o->copy(BE, s[1], 0, k, g0 * kvd, n * kvd) ||
            o->copy(BE, s[2], 0, v, g0 * kvd, n * kvd) || o->attn(BE, s[3], s[0], s[1], s[2], &sh) ||
            o->copy(BE, att, g0 * qd, s[3], 0, n * qd))
            return -1;
    }
    return 0;
}

int pn_ace_cond_layers(const pn_ace_cond *c, const pn_ace_encoder *e, pn_dit_buf *h, int rows, int group, float *out)
{
    const pn_dit_ops *o = c->ops;
    const size_t H = c->hidden, hd = c->head_dim, qd = (size_t)c->heads * hd, kvd = (size_t)c->kv_heads * hd;
    const size_t R = (size_t)rows, G = group > 0 && group < rows ? (size_t)group : R;
    pn_dit_buf *n = o->alloc(BE, R * H), *q = o->alloc(BE, R * qd), *k = o->alloc(BE, R * kvd);
    pn_dit_buf *v = o->alloc(BE, R * kvd), *att = o->alloc(BE, R * qd), *g = o->alloc(BE, R * c->inter);
    pn_dit_buf *u = o->alloc(BE, R * c->inter), *cs = o->alloc(BE, R * hd / 2), *sn = o->alloc(BE, R * hd / 2);
    pn_dit_buf *s[4] = { o->alloc(BE, G * qd), o->alloc(BE, G * kvd), o->alloc(BE, G * kvd), o->alloc(BE, G * qd) };
    pn_dit_buf *all[] = { n, q, k, v, att, g, u, cs, sn, s[0], s[1], s[2], s[3] };
    int *pos = malloc(R * sizeof(int));
    float *tab = malloc(R * hd * sizeof(float));
    int rc = !pos || !tab;
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        rc |= !all[i];
    if (!rc) {
        for (int i = 0; i < rows; i++)
            pos[i] = (int)((size_t)i % G);
        rc = pn_dit_rope_table_1d(pos, rows, c->head_dim, c->rope_theta, tab, tab + R * hd / 2) ||
             o->upload(BE, cs, 0, tab, R * hd / 2) || o->upload(BE, sn, 0, tab + R * hd / 2, R * hd / 2);
    }
    for (int l = 0; !rc && l < e->n_layers; l++) {
        const pn_ace_enc_layer *L = &e->layer[l];
        rc = o->rms_norm(BE, n, h, L->in_norm, rows, (int)H, c->eps) || o->gemm(BE, q, n, &L->at.q, rows) ||
             o->gemm(BE, k, n, &L->at.k, rows) || o->gemm(BE, v, n, &L->at.v, rows) ||
             o->head_rms_norm(BE, q, L->at.q_norm, rows, c->heads, c->head_dim, c->eps) ||
             o->head_rms_norm(BE, k, L->at.k_norm, rows, c->kv_heads, c->head_dim, c->eps) ||
             o->rope(BE, q, cs, sn, rows, c->heads, c->head_dim, PN_DIT_ROPE_NEOX) ||
             o->rope(BE, k, cs, sn, rows, c->kv_heads, c->head_dim, PN_DIT_ROPE_NEOX) ||
             attend(c, att, q, k, v, rows, group, L->sliding ? c->window : -1, s) ||
             o->gemm(BE, n, att, &L->at.o, rows) || o->add(BE, h, n, R * H) ||
             o->rms_norm(BE, n, h, L->post_norm, rows, (int)H, c->eps) || o->gemm(BE, g, n, &L->gate, rows) ||
             o->gemm(BE, u, n, &L->up, rows) || o->swiglu(BE, g, g, u, R * c->inter) ||
             o->gemm(BE, n, g, &L->down, rows) || o->add(BE, h, n, R * H);
    }
    if (!rc)
        rc = o->rms_norm(BE, n, h, e->norm, rows, (int)H, c->eps) || o->download(BE, out, n, 0, R * H);
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        if (all[i])
            o->free_buf(BE, all[i]);
    free(pos);
    free(tab);
    return rc ? -1 : 0;
}

/* One encoder over x[rows][e->in_dim]: embed, layers, norm -> out[rows][hidden] (host). */
static int run_encoder(const pn_ace_cond *c, const pn_ace_encoder *e, const float *x, int rows, float *out)
{
    const pn_dit_ops *o = c->ops;
    pn_dit_buf *in = o->alloc(BE, (size_t)rows * e->in_dim), *h = o->alloc(BE, (size_t)rows * c->hidden);
    int rc = !in || !h || o->upload(BE, in, 0, x, (size_t)rows * e->in_dim) || o->gemm(BE, h, in, &e->embed, rows) ||
             pn_ace_cond_layers(c, e, h, rows, 0, out);
    if (in)
        o->free_buf(BE, in);
    if (h)
        o->free_buf(BE, h);
    return rc ? -1 : 0;
}

int pn_ace_cond_encode(const pn_ace_cond *c, const float *text, int n_text, const float *lyric, int n_lyric,
                       const float *timbre, int n_timbre, float *out, pn_ace_dump_fn dump, void *user)
{
    const size_t H = c->hidden;
    if (n_text <= 0 || n_lyric <= 0)
        return -1;
    if (!timbre) {
        timbre = c->silence;
        n_timbre = c->timbre_frames;
    }
    float *lyr = out, *tim = out + (size_t)n_lyric * H, *txt = tim + H;
    float *tim_all = malloc(sizeof(float) * (size_t)n_timbre * H);
    int rc = !tim_all || n_timbre <= 0 || run_encoder(c, &c->lyric, lyric, n_lyric, lyr) ||
             run_encoder(c, &c->timbre, timbre, n_timbre, tim_all);
    if (!rc) {
        memcpy(tim, tim_all, H * sizeof(float));  /* the first position */
        pn_dit_buf *in = c->ops->alloc(BE, (size_t)n_text * c->text_dim), *pr = c->ops->alloc(BE, (size_t)n_text * H);
        rc = !in || !pr || c->ops->upload(BE, in, 0, text, (size_t)n_text * c->text_dim) ||
             c->ops->gemm(BE, pr, in, &c->text_proj, n_text) || c->ops->download(BE, txt, pr, 0, (size_t)n_text * H);
        if (in)
            c->ops->free_buf(BE, in);
        if (pr)
            c->ops->free_buf(BE, pr);
    }
    free(tim_all);
    if (!rc && dump) {
        dump("lyric_out", lyr, n_lyric, (int)H, user);
        dump("timbre_out", tim, 1, (int)H, user);
        dump("text_proj_out", txt, n_text, (int)H, user);
        dump("enc_hidden", out, pn_ace_cond_rows(n_text, n_lyric), (int)H, user);
    }
    return rc ? -1 : 0;
}
