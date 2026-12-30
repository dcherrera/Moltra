/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_load.c
 * @brief  Z-Image GGUF -> zim_model: config keys, shape-checked DiT and VAE weight descriptors
 *         (matrices stay in the file's mapping in their stored format; vectors become f32 buffers).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "zimage.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "tokenizer/tokenizer.h"
#include "../core/engine.h"
#include "../formats/gguf_encode.h"
#include "../formats/gguf_ingot.h"

int zim_is_zimage_gguf(pn_gguf_file *gguf) {
    const char *arch = gguf ? pn_gguf_get_str(gguf, "general.architecture") : NULL;
    return arch && strcmp(arch, "zimage") == 0;
}

static bool pick_name(const char *name, void *ctx) { return strcmp(name, (const char *)ctx) == 0; }

const void *zim_tensor_acquire(zim_model *m, const char *name) {
    if (pn_gguf_is_coded(m->gguf) && pn_gguf_acquire(m->gguf, pick_name, (void *)name, 0) != 0)
        return NULL;
    return pn_gguf_tensor_data(m->gguf, name);
}

void zim_tensor_release(zim_model *m, const char *name) {
    if (pn_gguf_is_coded(m->gguf))
        pn_gguf_release(m->gguf, pick_name, (void *)name);
}

static int own(zim_model *m, void *p) {
    if (!p)
        return -1;
    if (m->n_owned == m->cap_owned) {
        int cap = m->cap_owned ? m->cap_owned * 2 : 256;
        void **g = realloc(m->owned, (size_t)cap * sizeof(*g));
        if (!g) {
            free(p);
            return -1;
        }
        m->owned = g, m->cap_owned = cap;
    }
    m->owned[m->n_owned++] = p;
    return 0;
}

static int own_buf(zim_model *m, pn_dit_buf *b) {
    if (!b)
        return -1;
    if (m->n_bufs == m->cap_bufs) {
        int cap = m->cap_bufs ? m->cap_bufs * 2 : 512;
        pn_dit_buf **g = realloc(m->bufs, (size_t)cap * sizeof(*g));
        if (!g) {
            m->ops->free_buf(m->ops->backend, b);
            return -1;
        }
        m->bufs = g, m->cap_bufs = cap;
    }
    m->bufs[m->n_bufs++] = b;
    return 0;
}

static uint64_t numel(const pn_gguf_tensor_info *t) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    return n;
}

static const pn_gguf_tensor_info *find(zim_model *m, const char *name) {
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(m->gguf, name);
    if (!t)
        fprintf(stderr, "zimage: tensor %s is missing\n", name);
    else if (t->type != GGUF_QUANT_BF16 && t->type != GGUF_QUANT_F32) {
        fprintf(stderr, "zimage: tensor %s is neither BF16 nor F32\n", name);
        return NULL;
    }
    return t;
}

/* A vector of n values as an owned f32 host array, or NULL. */
static float *vec(zim_model *m, const char *name, uint64_t n) {
    const pn_gguf_tensor_info *t = find(m, name);
    if (!t)
        return NULL;
    if (numel(t) != n) {
        fprintf(stderr, "zimage: %s has %llu values, want %llu\n", name, (unsigned long long)numel(t),
                (unsigned long long)n);
        return NULL;
    }
    float *f = malloc((size_t)n * sizeof(float));
    const void *src = f ? zim_tensor_acquire(m, name) : NULL;
    if (!f || !src) {
        free(f);
        return NULL;
    }
    if (t->type == GGUF_QUANT_F32) {
        memcpy(f, src, (size_t)n * sizeof(float));
    } else {
        const uint16_t *s = src;
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t x = (uint32_t)s[i] << 16;
            memcpy(&f[i], &x, sizeof(float));
        }
    }
    zim_tensor_release(m, name);
    return own(m, f) == 0 ? f : NULL;
}

/* A vector uploaded to a backend buffer, or NULL. */
static pn_dit_buf *vbuf(zim_model *m, const char *name, int n) {
    const float *f = vec(m, name, (uint64_t)n);
    if (!f)
        return NULL;
    pn_dit_buf *b = m->ops->alloc(m->ops->backend, (size_t)n);
    if (!b || m->ops->upload(m->ops->backend, b, 0, f, (size_t)n) != 0 || own_buf(m, b) != 0) {
        if (b)
            m->ops->free_buf(m->ops->backend, b);
        return NULL;
    }
    return b;
}

/* Quantise a stored DiT matrix to a malloc'd Q8_0 copy *out (rows of `in` values, in % 32 == 0). */
static int to_q8(pn_dit_weight *w, uint8_t **out) {
    const size_t blocks = (size_t)w->out * (size_t)(w->in / 32);
    uint8_t *q = malloc(blocks * PN_Q8_0_BLOCK_BYTES);
    float *row = malloc((size_t)w->in * sizeof(float));
    if (!q || !row) {
        free(q), free(row);
        return -1;
    }
    for (int r = 0; r < w->out; r++) {
        if (w->type == PN_DIT_W_F32) {
            memcpy(row, (const float *)w->data + (size_t)r * w->in, (size_t)w->in * sizeof(float));
        } else {
            const uint16_t *s = (const uint16_t *)w->data + (size_t)r * w->in;
            for (int i = 0; i < w->in; i++) {
                const uint32_t x = (uint32_t)s[i] << 16;
                memcpy(&row[i], &x, sizeof(float));
            }
        }
        pn_encode_q8_0(row, q + (size_t)r * (w->in / 32) * PN_Q8_0_BLOCK_BYTES, (size_t)w->in);
    }
    free(row);
    w->type = PN_DIT_W_Q8_0;
    w->data = *out = q;
    return 0;
}

/* Give back the pages a mapped tensor's bytes hold in this process: its stored copy is not read again
 * (quantised or uploaded). The file stays mapped; only whole pages inside the tensor are dropped. */
static void drop_pages(const zim_model *m, const void *p, size_t n) {
    if (!p || !n || pn_gguf_is_coded(m->gguf))
        return;
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE), a = ((uintptr_t)p + pg - 1) / pg * pg,
                    e = ((uintptr_t)p + n) / pg * pg;
    if (pg > 0 && e > a)
        madvise((void *)a, e - a, MADV_DONTNEED);
}

/* Move a weight into the backend (recorded for zim_close). */
static int upload_weight(zim_model *m, pn_dit_weight *w) {
    if (m->n_dev_w == m->cap_dev_w) {
        int cap = m->cap_dev_w ? m->cap_dev_w * 2 : 512;
        pn_dit_weight **g = realloc(m->dev_w, (size_t)cap * sizeof(*g));
        if (!g)
            return -1;
        m->dev_w = g, m->cap_dev_w = cap;
    }
    if (m->ops->weight_upload(m->ops->backend, w) != 0)
        return -1;
    m->dev_w[m->n_dev_w++] = w;
    return 0;
}

/* A matrix `out` x `in` (the outermost GGUF dim is `out`, the rest multiply to `in`), with the
 * optional bias `<base>.bias`. name = base + ".weight". Returns 0 or -1. */
static int mat(zim_model *m, const char *base, int out, int in, int has_bias, pn_dit_weight *w) {
    char name[160];
    snprintf(name, sizeof(name), "%s.weight", base);
    const pn_gguf_tensor_info *t = find(m, name);
    if (!t)
        return -1;
    if (t->n_dims < 1 || t->dims[t->n_dims - 1] != (uint64_t)out || numel(t) != (uint64_t)out * (uint64_t)in) {
        fprintf(stderr, "zimage: %s is not %d x %d\n", name, out, in);
        return -1;
    }
    memset(w, 0, sizeof(*w));
    w->type = t->type == GGUF_QUANT_F32 ? PN_DIT_W_F32 : PN_DIT_W_BF16;
    w->out = out, w->in = in;
    w->data = zim_tensor_acquire(m, name);   /* a coded file: decoded in place, kept unless quantised or uploaded */
    const void *stored = w->data;
    const size_t stored_bytes = (size_t)numel(t) * (t->type == GGUF_QUANT_F32 ? 4 : 2);
    if (!w->data)
        return -1;
    uint8_t *q8 = NULL;
    if (m->dit_q8 && strncmp(base, "dit.", 4) == 0 && in % 32 == 0) {
        if (to_q8(w, &q8) != 0)
            return -1;
        drop_pages(m, stored, stored_bytes);
        zim_tensor_release(m, name);
    }
    if (has_bias) {
        char bn[160];
        snprintf(bn, sizeof(bn), "%s.bias", base);
        if (!(w->bias = vec(m, bn, (uint64_t)out))) {
            free(q8);
            return -1;
        }
    }
    if (m->ops->weight_upload) {   /* device weights: no host copy is kept */
        const int rc = upload_weight(m, w);
        if (q8)
            free(q8);
        else
            drop_pages(m, stored, stored_bytes), zim_tensor_release(m, name);
        return rc;
    }
    return q8 ? own(m, q8) : 0;
}

static int block(zim_model *m, const char *pre, int modulated, zim_block *b) {
    const int d = m->dim, hd = m->head_dim, f = m->ffn;
    char n[160];
#define NM(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), n)
    memset(b, 0, sizeof(*b));
    if (mat(m, NM("attention.to_q"), d, d, 0, &b->q) || mat(m, NM("attention.to_k"), d, d, 0, &b->k) ||
        mat(m, NM("attention.to_v"), d, d, 0, &b->v) || mat(m, NM("attention.to_out.0"), d, d, 0, &b->o) ||
        mat(m, NM("feed_forward.w1"), f, d, 0, &b->w1) || mat(m, NM("feed_forward.w2"), d, f, 0, &b->w2) ||
        mat(m, NM("feed_forward.w3"), f, d, 0, &b->w3) ||
        (modulated && mat(m, NM("adaLN_modulation.0"), 4 * d, 256, 1, &b->ada)))
        return -1;
    b->norm_q = vbuf(m, NM("attention.norm_q.weight"), hd);
    b->norm_k = vbuf(m, NM("attention.norm_k.weight"), hd);
    b->an1 = vbuf(m, NM("attention_norm1.weight"), d);
    b->an2 = vbuf(m, NM("attention_norm2.weight"), d);
    b->fn1 = vbuf(m, NM("ffn_norm1.weight"), d);
    b->fn2 = vbuf(m, NM("ffn_norm2.weight"), d);
#undef NM
    return b->norm_q && b->norm_k && b->an1 && b->an2 && b->fn1 && b->fn2 ? 0 : -1;
}

static int resnet(zim_model *m, const char *pre, int cin, int cout, zim_resnet *r) {
    char n[160];
#define NM(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), n)
    memset(r, 0, sizeof(*r));
    r->cin = cin, r->cout = cout;
    if (mat(m, NM("conv1"), cout, cin * 9, 1, &r->c1) || mat(m, NM("conv2"), cout, cout * 9, 1, &r->c2) ||
        (cin != cout && mat(m, NM("conv_shortcut"), cout, cin, 1, &r->shortcut)))
        return -1;
    r->n1g = vbuf(m, NM("norm1.weight"), cin);
    r->n1b = vbuf(m, NM("norm1.bias"), cin);
    r->n2g = vbuf(m, NM("norm2.weight"), cout);
    r->n2b = vbuf(m, NM("norm2.bias"), cout);
#undef NM
    return r->n1g && r->n1b && r->n2g && r->n2b ? 0 : -1;
}

static int vae_attn(zim_model *m, const char *pre, int c, zim_vae_attn *a) {
    char n[160];
#define NM(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), n)
    if (mat(m, NM("to_q"), c, c, 1, &a->q) || mat(m, NM("to_k"), c, c, 1, &a->k) || mat(m, NM("to_v"), c, c, 1, &a->v) ||
        mat(m, NM("to_out.0"), c, c, 1, &a->o))
        return -1;
    a->ng = vbuf(m, NM("group_norm.weight"), c);
    a->nb = vbuf(m, NM("group_norm.bias"), c);
#undef NM
    return a->ng && a->nb ? 0 : -1;
}

static int load_vae(zim_model *m) {
    zim_vae *v = &m->vae;
    pn_gguf_arr *ch = pn_gguf_get_arr(m->gguf, "zimage.vae.block_out_channels");
    int ok = ch && ch->n == ZIM_VAE_LEVELS && (ch->elem_type == GGUF_TYPE_INT32 || ch->elem_type == GGUF_TYPE_UINT32);
    for (int i = 0; ok && i < ZIM_VAE_LEVELS; i++)
        memcpy(&v->ch[i], (const char *)ch->data + 4 * i, 4);
    free(ch);
    v->n_res = (int)pn_gguf_get_u32(m->gguf, "zimage.vae.layers_per_block", 0) + 1;
    v->latent_ch = (int)pn_gguf_get_u32(m->gguf, "zimage.vae.latent_channels", 0);
    v->out_ch = (int)pn_gguf_get_u32(m->gguf, "zimage.vae.in_channels", 3);
    v->groups = (int)pn_gguf_get_u32(m->gguf, "zimage.vae.norm_groups", 32);
    v->scaling = pn_gguf_get_f32(m->gguf, "zimage.vae.scaling_factor", 0.0f);
    v->shift = pn_gguf_get_f32(m->gguf, "zimage.vae.shift_factor", 0.0f);
    v->eps = 1e-6f;
    if (!ok || v->n_res < 2 || v->n_res > ZIM_VAE_MAX_RES || v->latent_ch < 1 || v->groups < 1 || v->scaling == 0.0f) {
        fprintf(stderr, "zimage: bad VAE config\n");
        return -1;
    }
    for (int i = 0; i < ZIM_VAE_LEVELS; i++)
        if (v->ch[i] < 1 || v->ch[i] % v->groups) {
            fprintf(stderr, "zimage: VAE channels %d not a multiple of %d groups\n", v->ch[i], v->groups);
            return -1;
        }
    const int top = v->ch[ZIM_VAE_LEVELS - 1];
    char n[160];
    if (mat(m, "vae.decoder.conv_in", top, v->latent_ch * 9, 1, &v->conv_in) ||
        resnet(m, "vae.decoder.mid_block.resnets.0", top, top, &v->mid[0]) ||
        vae_attn(m, "vae.decoder.mid_block.attentions.0", top, &v->mid_attn) ||
        resnet(m, "vae.decoder.mid_block.resnets.1", top, top, &v->mid[1]))
        return -1;
    int cin = top;
    for (int lvl = 0; lvl < ZIM_VAE_LEVELS; lvl++) {
        const int cout = v->ch[ZIM_VAE_LEVELS - 1 - lvl];
        for (int r = 0; r < v->n_res; r++) {
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.resnets.%d", lvl, r);
            if (resnet(m, n, r == 0 ? cin : cout, cout, &v->up[lvl][r]))
                return -1;
        }
        cin = cout;
        if (lvl < ZIM_VAE_LEVELS - 1) {
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.upsamplers.0.conv", lvl);
            if (mat(m, n, cout, cout * 9, 1, &v->up_conv[lvl]))
                return -1;
        }
    }
    v->norm_out_g = vbuf(m, "vae.decoder.conv_norm_out.weight", v->ch[0]);
    v->norm_out_b = vbuf(m, "vae.decoder.conv_norm_out.bias", v->ch[0]);
    if (!v->norm_out_g || !v->norm_out_b || mat(m, "vae.decoder.conv_out", v->out_ch, v->ch[0] * 9, 1, &v->conv_out))
        return -1;
    return 0;
}

/* The encoder, when the file has one (image-to-image and inpaint need it). */
static int load_vae_encoder(zim_model *m) {
    zim_vae *v = &m->vae;
    zim_vae_enc *e = &v->enc;
    if (!pn_gguf_find_tensor(m->gguf, "vae.encoder.conv_in.weight"))
        return 0;
    const int top = v->ch[ZIM_VAE_LEVELS - 1];
    char n[160];
    e->n_res = v->n_res - 1;
    if (mat(m, "vae.encoder.conv_in", v->ch[0], v->out_ch * 9, 1, &e->conv_in))
        return -1;
    for (int lvl = 0; lvl < ZIM_VAE_LEVELS; lvl++) {
        const int cin = v->ch[lvl > 0 ? lvl - 1 : 0], cout = v->ch[lvl];
        for (int r = 0; r < e->n_res; r++) {
            snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.resnets.%d", lvl, r);
            if (resnet(m, n, r == 0 ? cin : cout, cout, &e->down[lvl][r]))
                return -1;
        }
        if (lvl < ZIM_VAE_LEVELS - 1) {
            snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.downsamplers.0.conv", lvl);
            if (mat(m, n, cout, cout * 9, 1, &e->down_conv[lvl]))
                return -1;
        }
    }
    if (resnet(m, "vae.encoder.mid_block.resnets.0", top, top, &e->mid[0]) ||
        vae_attn(m, "vae.encoder.mid_block.attentions.0", top, &e->mid_attn) ||
        resnet(m, "vae.encoder.mid_block.resnets.1", top, top, &e->mid[1]))
        return -1;
    e->norm_out_g = vbuf(m, "vae.encoder.conv_norm_out.weight", top);
    e->norm_out_b = vbuf(m, "vae.encoder.conv_norm_out.bias", top);
    if (!e->norm_out_g || !e->norm_out_b || mat(m, "vae.encoder.conv_out", 2 * v->latent_ch, top * 9, 1, &e->conv_out))
        return -1;
    v->has_encoder = 1;
    return 0;
}

static int load_config(zim_model *m) {
    pn_gguf_file *g = m->gguf;
    m->dim = (int)pn_gguf_get_u32(g, "zimage.dit.embedding_length", 0);
    m->n_layers = (int)pn_gguf_get_u32(g, "zimage.dit.block_count", 0);
    m->n_refiners = (int)pn_gguf_get_u32(g, "zimage.dit.refiner_block_count", 0);
    m->heads = (int)pn_gguf_get_u32(g, "zimage.dit.attention.head_count", 0);
    m->in_ch = (int)pn_gguf_get_u32(g, "zimage.dit.in_channels", 0);
    m->patch = (int)pn_gguf_get_u32(g, "zimage.dit.patch_size", 0);
    m->cap_dim = (int)pn_gguf_get_u32(g, "zimage.dit.caption_feature_length", 0);
    m->seq_multi = (int)pn_gguf_get_u32(g, "zimage.dit.seq_multiple_of", 32);
    m->theta = pn_gguf_get_f32(g, "zimage.dit.rope.freq_base", 256.0f);
    m->t_scale = pn_gguf_get_f32(g, "zimage.dit.t_scale", 1000.0f);
    m->eps = pn_gguf_get_f32(g, "zimage.dit.attention.layer_norm_rms_epsilon", 1e-5f);
    m->qk_eps = m->eps;     /* diffusers: the q / k RMSNorm takes the blocks' eps */
    m->final_eps = 1e-6f;   /* final LayerNorm (no affine) */
    m->sched_shift = pn_gguf_get_f32(g, "zimage.sched.shift", 3.0f);
    m->steps = (int)pn_gguf_get_u32(g, "zimage.sched.steps", 8);
    m->te_layers = (int)pn_gguf_get_u32(g, "zimage.te.block_count", 0);
    m->te_hidden = (int)pn_gguf_get_u32(g, "zimage.te.embedding_length", 0);
    m->max_prompt_tokens = (int)pn_gguf_get_u32(g, "zimage.te.max_prompt_tokens", 512);
    pn_gguf_arr *ax = pn_gguf_get_arr(g, "zimage.dit.rope.axes_dims");
    int ok = ax && ax->n == 3 && (ax->elem_type == GGUF_TYPE_INT32 || ax->elem_type == GGUF_TYPE_UINT32);
    for (int i = 0; ok && i < 3; i++)
        memcpy(&m->axes_dims[i], (const char *)ax->data + 4 * i, 4);
    free(ax);
    if (!ok || m->dim < 1 || m->heads < 1 || m->dim % m->heads || m->n_layers < 1 || m->n_layers > ZIM_MAX_BLOCKS ||
        m->n_refiners < 0 || m->n_refiners > 2 || m->patch < 1 || m->in_ch < 1 || m->cap_dim < 1 || m->seq_multi < 1 ||
        m->steps < 1 || m->steps > PN_DIFF_MAX_STEPS) {
        fprintf(stderr, "zimage: bad DiT config\n");
        return -1;
    }
    m->head_dim = m->dim / m->heads;
    if (m->axes_dims[0] + m->axes_dims[1] + m->axes_dims[2] != m->head_dim) {
        fprintf(stderr, "zimage: RoPE axes do not sum to the head dim %d\n", m->head_dim);
        return -1;
    }
    const pn_gguf_tensor_info *w1 = pn_gguf_find_tensor(g, "dit.layers.0.feed_forward.w1.weight");
    m->ffn = w1 && w1->n_dims == 2 ? (int)w1->dims[1] : 0;
    const char *pre = pn_gguf_get_str(g, "zimage.te.prompt_prefix"), *suf = pn_gguf_get_str(g, "zimage.te.prompt_suffix");
    m->prompt_prefix = strdup(pre ? pre : "");
    m->prompt_suffix = strdup(suf ? suf : "");
    if (m->ffn < 1 || !m->prompt_prefix || !m->prompt_suffix || m->te_layers < 1 || m->te_hidden != m->cap_dim) {
        fprintf(stderr, "zimage: bad FFN / text-encoder config\n");
        return -1;
    }
    return 0;
}

static int load_dit(zim_model *m) {
    const int d = m->dim, pin = m->patch * m->patch * m->in_ch;
    const pn_gguf_tensor_info *t0 = pn_gguf_find_tensor(m->gguf, "dit.t_embedder.mlp.0.weight");
    const int t_hidden = t0 && t0->n_dims == 2 ? (int)t0->dims[1] : 0;
    if (mat(m, "dit.x_embedder", d, pin, 1, &m->x_emb) || mat(m, "dit.cap_embedder.1", d, m->cap_dim, 1, &m->cap_lin) ||
        mat(m, "dit.t_embedder.mlp.0", t_hidden, 256, 1, &m->t_mlp0) ||
        mat(m, "dit.t_embedder.mlp.2", 256, m->t_mlp0.out, 1, &m->t_mlp2) ||
        mat(m, "dit.final_layer.adaLN_modulation.1", d, 256, 1, &m->final_ada) ||
        mat(m, "dit.final_layer.linear", pin, d, 1, &m->final_lin))
        return -1;
    if (!(m->cap_norm = vbuf(m, "dit.cap_embedder.0.weight", m->cap_dim)) || !(m->x_pad = vec(m, "dit.x_pad_token", d)) ||
        !(m->cap_pad = vec(m, "dit.cap_pad_token", d)))
        return -1;
    char n[96];
    for (int i = 0; i < m->n_refiners; i++) {
        snprintf(n, sizeof(n), "dit.noise_refiner.%d", i);
        if (block(m, n, 1, &m->noise_ref[i]))
            return -1;
        snprintf(n, sizeof(n), "dit.context_refiner.%d", i);
        if (block(m, n, 0, &m->ctx_ref[i]))
            return -1;
    }
    for (int i = 0; i < m->n_layers; i++) {
        snprintf(n, sizeof(n), "dit.layers.%d", i);
        if (block(m, n, 1, &m->layers[i]))
            return -1;
    }
    return 0;
}

zim_model *zim_open(const char *path, zim_te_format te_format) {
    pn_gguf_file *g = pn_gguf_open_any(path);
    if (!g || !zim_is_zimage_gguf(g)) {
        fprintf(stderr, "zimage: %s is not a Z-Image GGUF\n", path);
        if (g)
            pn_gguf_close(g);
        return NULL;
    }
    return zim_from_gguf(g, te_format, 1);
}

static zim_model *from_gguf(pn_gguf_file *gguf, zim_te_format te_format, int owns_gguf, int dit_q8, const pn_dit_ops *ops,
                            const zim_vae_ops *vops, zim_role role);

zim_model *zim_open_q8(const char *path) { return zim_open_ops(path, 1, ZIM_TE_Q8_0, NULL, NULL); }

zim_model *zim_open_ops(const char *path, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                        const zim_vae_ops *vops) {
    pn_gguf_file *g = pn_gguf_open_any(path);
    if (!g || !zim_is_zimage_gguf(g)) {
        fprintf(stderr, "zimage: %s is not a Z-Image GGUF\n", path);
        if (g)
            pn_gguf_close(g);
        return NULL;
    }
    return from_gguf(g, te_format, 1, dit_q8, ops, vops, ZIM_ROLE_FULL);
}

zim_model *zim_from_gguf(pn_gguf_file *gguf, zim_te_format te_format, int owns_gguf) {
    return from_gguf(gguf, te_format, owns_gguf, 0, NULL, NULL, ZIM_ROLE_FULL);
}

zim_model *zim_from_gguf_ops(pn_gguf_file *gguf, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                             const zim_vae_ops *vops, int owns_gguf) {
    return from_gguf(gguf, te_format, owns_gguf, dit_q8, ops, vops, ZIM_ROLE_FULL);
}

zim_model *zim_from_gguf_role(pn_gguf_file *gguf, int dit_q8, zim_te_format te_format, const pn_dit_ops *ops,
                              const zim_vae_ops *vops, int owns_gguf, zim_role role) {
    return from_gguf(gguf, te_format, owns_gguf, dit_q8, ops, vops, role);
}

int zim_on_die(const zim_model *m) { return m && m->vops && m->vops == zim_vae_ops_cuda(); }

zim_role zim_role_from_env(void) {
    const char *r = getenv("PN_ZIMAGE_ROLE");
    return r && strcmp(r, "stage") == 0 ? ZIM_ROLE_STAGE : r && strcmp(r, "dit") == 0 ? ZIM_ROLE_DIT : ZIM_ROLE_FULL;
}

static const zim_stage *g_default_stage;

void zim_set_default_stage(const zim_stage *stage) { g_default_stage = stage; }

const zim_stage *zim_stage_of(const zim_model *m) {
    return m && m->role == ZIM_ROLE_DIT ? (m->stage ? m->stage : g_default_stage) : NULL;
}

int zim_set_stage(zim_model *m, const zim_stage *stage) {
    if (!m || m->role != ZIM_ROLE_DIT)
        return -1;
    m->stage = stage;
    return 0;
}

static zim_model *from_gguf(pn_gguf_file *gguf, zim_te_format te_format, int owns_gguf, int dit_q8, const pn_dit_ops *ops,
                            const zim_vae_ops *vops, zim_role role) {
    zim_model *m = gguf ? calloc(1, sizeof(*m)) : NULL;
    if (!m) {
        if (gguf && owns_gguf)
            pn_gguf_close(gguf);
        return NULL;
    }
    m->ops = ops ? ops : pn_dit_ops_cpu(0);
    m->vops = vops ? vops : zim_vae_ops_cpu();
    m->te_format = te_format;
    m->gguf = gguf;
    m->owns_gguf = owns_gguf;
    m->dit_q8 = dit_q8;
    m->role = role;
    /* A coded file decodes in the backend where it can (the text encoder loads later, on the CPU). */
    const int attached = m->ops->file_attach && m->ops->file_attach(m->ops->backend, gguf) == 0;
    const int bad = load_config(m) || (role != ZIM_ROLE_STAGE && load_dit(m)) ||
                    (role != ZIM_ROLE_DIT && (load_vae(m) || load_vae_encoder(m)));
    if (attached)
        m->ops->file_detach(m->ops->backend, gguf);
    if (bad || !(m->tok = pn_tokenizer_from_gguf(m->gguf))) {
        zim_close(m);
        return NULL;
    }
    return m;
}

void zim_close(zim_model *m) {
    if (!m)
        return;
    zim_te_unload(m);
    for (int i = 0; i < m->n_dev_w; i++)
        m->ops->weight_free(m->ops->backend, m->dev_w[i]);
    free(m->dev_w);
    for (int i = 0; i < m->n_bufs; i++)
        m->ops->free_buf(m->ops->backend, m->bufs[i]);
    for (int i = 0; i < m->n_owned; i++)
        free(m->owned[i]);
    free(m->bufs);
    free(m->owned);
    if (m->tok)
        ft_free(m->tok);
    free(m->prompt_prefix);
    free(m->prompt_suffix);
    if (m->gguf && m->owns_gguf)
        pn_gguf_close(m->gguf);
    free(m);
}
