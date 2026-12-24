/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_dit_load.c
 * @brief  ACE-Step DiT weights from its GGUF (HF names, GGUF dims = reversed HF shape): shape checks, BF16 / F32
 *         matmul weights in place, norms / biases / tables widened to f32, the two patch convolutions re-laid as
 *         GEMMs, and time_embed_r(0) computed once.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_dit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float bf16f(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* A tensor's element `i` as f32 (BF16 / F32 only). */
static float elem(const pn_gguf_tensor_info *ti, const void *d, size_t i)
{
    return ti->type == GGUF_QUANT_BF16 ? bf16f(((const uint16_t *)d)[i]) : ((const float *)d)[i];
}

/* The tensor `name` with GGUF dims d0, d1, d2 (0 = absent); its data, or NULL with a message. */
static const void *tensor(pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2,
                          const pn_gguf_tensor_info **ti_out)
{
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(f, name);
    if (!ti) {
        fprintf(stderr, "acestep dit: missing tensor %s\n", name);
        return NULL;
    }
    uint64_t want[3] = { d0, d1, d2 }, n = 1;
    for (uint32_t i = 0; i < ti->n_dims; i++)
        n *= ti->dims[i];
    for (int i = 0; i < 3; i++) {
        uint64_t have = i < (int)ti->n_dims ? ti->dims[i] : 1;
        if (want[i] && have != want[i]) {
            fprintf(stderr, "acestep dit: %s dim %d is %llu, want %llu\n", name, i, (unsigned long long)have,
                    (unsigned long long)want[i]);
            return NULL;
        }
    }
    if (n != (d0 ? d0 : 1) * (d1 ? d1 : 1) * (d2 ? d2 : 1) ||
        (ti->type != GGUF_QUANT_BF16 && ti->type != GGUF_QUANT_F32)) {
        fprintf(stderr, "acestep dit: %s has an unexpected size or type %d\n", name, (int)ti->type);
        return NULL;
    }
    *ti_out = ti;
    return pn_gguf_tensor_data(f, name);
}

static float *own_host(pn_ace_dit *m, size_t n)
{
    if (m->n_host >= (int)(sizeof(m->host) / sizeof(m->host[0])))
        return NULL;
    float *p = malloc(n * sizeof(float));
    if (p)
        m->host[m->n_host++] = p;
    return p;
}

/* The tensor as f32 into `out` (n = d0 * d1 * d2 values; `out` NULL = a new owned array). */
static float *host_f32_to(pn_ace_dit *m, pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2,
                          float *out)
{
    const pn_gguf_tensor_info *ti;
    const void *d = tensor(f, name, d0, d1, d2, &ti);
    size_t n = (size_t)(d0 ? d0 : 1) * (d1 ? d1 : 1) * (d2 ? d2 : 1);
    if (d && !out)
        out = own_host(m, n);
    if (!d || !out)
        return NULL;
    for (size_t i = 0; i < n; i++)
        out[i] = elem(ti, d, i);
    return out;
}

static float *host_f32(pn_ace_dit *m, pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2)
{
    return host_f32_to(m, f, name, d0, d1, d2, NULL);
}

/* A backend buffer holding the tensor (n values) as f32. */
static pn_dit_buf *buf_f32(pn_ace_dit *m, pn_gguf_file *f, const char *name, uint64_t n)
{
    float *h = malloc((size_t)n * sizeof(float));
    if (!h || !host_f32_to(m, f, name, n, 0, 0, h) || m->n_bufs >= (int)(sizeof(m->bufs) / sizeof(m->bufs[0]))) {
        free(h);
        return NULL;
    }
    pn_dit_buf *b = m->ops->alloc(m->ops->backend, n);
    int ok = b && m->ops->upload(m->ops->backend, b, 0, h, n) == 0;
    free(h);
    if (!ok) {
        if (b)
            m->ops->free_buf(m->ops->backend, b);
        return NULL;
    }
    m->bufs[m->n_bufs++] = b;
    return b;
}

/* A linear layer `prefix`.weight [out][in] (+ `prefix`.bias when with_bias). */
static int linear(pn_ace_dit *m, pn_gguf_file *f, const char *prefix, int out, int in, int with_bias,
                  pn_dit_weight *w)
{
    char name[160];
    const pn_gguf_tensor_info *ti;
    snprintf(name, sizeof(name), "%s.weight", prefix);
    const void *d = tensor(f, name, (uint64_t)in, (uint64_t)out, 0, &ti);
    if (!d)
        return -1;
    w->type = ti->type == GGUF_QUANT_BF16 ? PN_DIT_W_BF16 : PN_DIT_W_F32;
    w->out = out;
    w->in = in;
    w->data = d;
    w->bias = NULL;
    if (with_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        if (!(w->bias = host_f32(m, f, name, (uint64_t)out, 0, 0)))
            return -1;
    }
    return 0;
}

/* proj_in: Conv1d [hidden][in_ch][patch] -> a GEMM weight [hidden][patch * in_ch] (input = frame pairs). */
static int patch_in(pn_ace_dit *m, pn_gguf_file *f)
{
    const int H = m->hidden, C = m->in_ch, P = m->patch;
    const pn_gguf_tensor_info *ti;
    const void *d = tensor(f, "decoder.proj_in.1.weight", (uint64_t)P, (uint64_t)C, (uint64_t)H, &ti);
    float *w = d ? own_host(m, (size_t)H * C * P) : NULL;
    if (!w)
        return -1;
    for (int h = 0; h < H; h++)
        for (int c = 0; c < C; c++)
            for (int p = 0; p < P; p++)
                w[((size_t)h * P + p) * C + c] = elem(ti, d, ((size_t)h * C + c) * P + p);
    m->proj_in = (pn_dit_weight){ PN_DIT_W_F32, H, P * C, w, NULL };
    m->proj_in.bias = host_f32(m, f, "decoder.proj_in.1.bias", (uint64_t)H, 0, 0);
    return m->proj_in.bias ? 0 : -1;
}

/* proj_out: ConvTranspose1d [hidden][out_ch][patch] -> a GEMM weight [patch * out_ch][hidden], bias per patch. */
static int patch_out(pn_ace_dit *m, pn_gguf_file *f)
{
    const int H = m->hidden, C = m->out_ch, P = m->patch;
    const pn_gguf_tensor_info *ti;
    const void *d = tensor(f, "decoder.proj_out.1.weight", (uint64_t)P, (uint64_t)C, (uint64_t)H, &ti);
    float *w = d ? own_host(m, (size_t)H * C * P) : NULL;
    float *b = host_f32(m, f, "decoder.proj_out.1.bias", (uint64_t)C, 0, 0), *bp = own_host(m, (size_t)C * P);
    if (!w || !b || !bp)
        return -1;
    for (int h = 0; h < H; h++)
        for (int c = 0; c < C; c++)
            for (int p = 0; p < P; p++)
                w[((size_t)p * C + c) * H + h] = elem(ti, d, ((size_t)h * C + c) * P + p);
    for (int p = 0; p < P; p++)
        memcpy(bp + (size_t)p * C, b, (size_t)C * sizeof(float));
    m->proj_out = (pn_dit_weight){ PN_DIT_W_F32, P * C, H, w, bp };
    return 0;
}

static int temb(pn_ace_dit *m, pn_gguf_file *f, const char *prefix, pn_ace_temb_w *w)
{
    char p[96];
    snprintf(p, sizeof(p), "%s.linear_1", prefix);
    if (linear(m, f, p, m->hidden, 256, 1, &w->lin1))
        return -1;
    snprintf(p, sizeof(p), "%s.linear_2", prefix);
    if (linear(m, f, p, m->hidden, m->hidden, 1, &w->lin2))
        return -1;
    snprintf(p, sizeof(p), "%s.time_proj", prefix);
    return linear(m, f, p, 6 * m->hidden, m->hidden, 1, &w->proj);
}

static int attn(pn_ace_dit *m, pn_gguf_file *f, const char *prefix, pn_ace_attn_w *a)
{
    char p[160];
    const int q = m->heads * m->head_dim, kv = m->kv_heads * m->head_dim;
    snprintf(p, sizeof(p), "%s.q_proj", prefix);
    if (linear(m, f, p, q, m->hidden, 0, &a->q))
        return -1;
    snprintf(p, sizeof(p), "%s.k_proj", prefix);
    if (linear(m, f, p, kv, m->hidden, 0, &a->k))
        return -1;
    snprintf(p, sizeof(p), "%s.v_proj", prefix);
    if (linear(m, f, p, kv, m->hidden, 0, &a->v))
        return -1;
    snprintf(p, sizeof(p), "%s.o_proj", prefix);
    if (linear(m, f, p, m->hidden, q, 0, &a->o))
        return -1;
    snprintf(p, sizeof(p), "%s.q_norm.weight", prefix);
    a->q_norm = buf_f32(m, f, p, (uint64_t)m->head_dim);
    snprintf(p, sizeof(p), "%s.k_norm.weight", prefix);
    a->k_norm = buf_f32(m, f, p, (uint64_t)m->head_dim);
    return a->q_norm && a->k_norm ? 0 : -1;
}

static int layer(pn_ace_dit *m, pn_gguf_file *f, int i, const int32_t *sliding)
{
    pn_ace_dit_layer *L = &m->layer[i];
    char p[96], n[160];
    snprintf(p, sizeof(p), "decoder.layers.%d", i);
#define NORM(field, what)                                                                                    \
    snprintf(n, sizeof(n), "%s." what ".weight", p);                                                         \
    if (!(L->field = buf_f32(m, f, n, (uint64_t)m->hidden)))                                                 \
        return -1;
    NORM(sa_norm, "self_attn_norm")
    NORM(ca_norm, "cross_attn_norm")
    NORM(mlp_norm, "mlp_norm")
#undef NORM
    snprintf(n, sizeof(n), "%s.self_attn", p);
    if (attn(m, f, n, &L->sa))
        return -1;
    snprintf(n, sizeof(n), "%s.cross_attn", p);
    if (attn(m, f, n, &L->ca))
        return -1;
    snprintf(n, sizeof(n), "%s.mlp.gate_proj", p);
    if (linear(m, f, n, m->inter, m->hidden, 0, &L->gate))
        return -1;
    snprintf(n, sizeof(n), "%s.mlp.up_proj", p);
    if (linear(m, f, n, m->inter, m->hidden, 0, &L->up))
        return -1;
    snprintf(n, sizeof(n), "%s.mlp.down_proj", p);
    if (linear(m, f, n, m->hidden, m->inter, 0, &L->down))
        return -1;
    snprintf(n, sizeof(n), "%s.scale_shift_table", p);
    if (!(L->sst = host_f32(m, f, n, (uint64_t)m->hidden, 6, 1)))
        return -1;
    L->sliding = sliding[i] != 0;
    return 0;
}

static int cfg_int(pn_gguf_file *f, const char *key, int *out)
{
    uint32_t v = pn_gguf_get_u32(f, key, 0);
    if (!v)
        fprintf(stderr, "acestep dit: missing or zero %s\n", key);
    *out = (int)v;
    return v ? 0 : -1;
}

int pn_ace_dit_load(pn_ace_dit *m, pn_gguf_file *f, const pn_dit_ops *ops)
{
    memset(m, 0, sizeof(*m));
    m->ops = ops;
    const char *arch = pn_gguf_get_str(f, "general.architecture");
    if (!arch || strcmp(arch, "acestep-dit") != 0) {
        fprintf(stderr, "acestep dit: general.architecture is %s, want acestep-dit\n", arch ? arch : "(none)");
        return -1;
    }
    int bad = cfg_int(f, "acestep.hidden_size", &m->hidden) | cfg_int(f, "acestep.intermediate_size", &m->inter) |
              cfg_int(f, "acestep.num_attention_heads", &m->heads) |
              cfg_int(f, "acestep.num_key_value_heads", &m->kv_heads) | cfg_int(f, "acestep.head_dim", &m->head_dim) |
              cfg_int(f, "acestep.num_hidden_layers", &m->layers) | cfg_int(f, "acestep.in_channels", &m->in_ch) |
              cfg_int(f, "acestep.audio_acoustic_hidden_dim", &m->out_ch) | cfg_int(f, "acestep.patch_size", &m->patch) |
              cfg_int(f, "acestep.sliding_window", &m->window);
    m->eps = pn_gguf_get_f32(f, "acestep.rms_norm_eps", 0.0f);
    m->rope_theta = pn_gguf_get_f32(f, "acestep.rope_theta", 0.0f);
    pn_gguf_arr *sl = pn_gguf_get_arr(f, "acestep.sliding_layers");
    if (bad || m->layers > PN_ACE_DIT_MAX_LAYERS || m->eps <= 0 || m->rope_theta <= 0 || !sl ||
        sl->elem_type != GGUF_TYPE_INT32 || sl->n != (uint64_t)m->layers || m->heads % m->kv_heads ||
        m->in_ch <= m->out_ch || m->head_dim % 2) {
        fprintf(stderr, "acestep dit: bad hyper-parameters / sliding_layers\n");
        return -1;
    }
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(f, "decoder.condition_embedder.weight");
    m->enc_dim = ti && ti->n_dims == 2 ? (int)ti->dims[0] : 0;
    if (!m->enc_dim || temb(m, f, "decoder.time_embed", &m->te_t) || temb(m, f, "decoder.time_embed_r", &m->te_r) ||
        patch_in(m, f) || patch_out(m, f) ||
        linear(m, f, "decoder.condition_embedder", m->hidden, m->enc_dim, 1, &m->cond_emb))
        goto fail;
    for (int i = 0; i < m->layers; i++)
        if (layer(m, f, i, (const int32_t *)sl->data))
            goto fail;
    if (!(m->norm_out = buf_f32(m, f, "decoder.norm_out.weight", (uint64_t)m->hidden)) ||
        !(m->out_sst = host_f32(m, f, "decoder.scale_shift_table", (uint64_t)m->hidden, 2, 1)) ||
        !(m->temb_r = own_host(m, (size_t)m->hidden)) || !(m->tproj_r = own_host(m, 6 * (size_t)m->hidden)) ||
        pn_ace_dit_time(m, &m->te_r, 0.0f, m->temb_r, m->tproj_r))
        goto fail;
    return 0;
fail:
    pn_ace_dit_free(m);
    return -1;
}

void pn_ace_dit_free(pn_ace_dit *m)
{
    for (int i = 0; i < m->n_bufs; i++)
        m->ops->free_buf(m->ops->backend, m->bufs[i]);
    for (int i = 0; i < m->n_host; i++)
        free(m->host[i]);
    const pn_dit_ops *ops = m->ops;
    memset(m, 0, sizeof(*m));
    m->ops = ops;
}
