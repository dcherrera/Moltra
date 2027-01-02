/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_wload.c
 * @brief  ACE-Step weight loading helpers (see acestep_wload.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_wload.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/pn_log.h"
#include "../formats/gguf_ingot.h"

pn_gguf_file *pn_ace_open_gguf(const char *path, int threads)
{
    pn_gguf_file *f = pn_gguf_open_any(path);
    if (f && pn_gguf_is_coded(f) && pn_gguf_acquire(f, NULL, NULL, threads > 0 ? threads : 4) != 0) {
        pn_logf("acestep: cannot decode %s\n", path);
        pn_gguf_close(f);
        return NULL;
    }
    return f;
}

static float bf16f(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

float pn_ace_w_elem(const pn_gguf_tensor_info *ti, const void *d, size_t i)
{
    return ti->type == GGUF_QUANT_BF16 ? bf16f(((const uint16_t *)d)[i]) : ((const float *)d)[i];
}

const void *pn_ace_w_tensor(pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2,
                            const pn_gguf_tensor_info **ti_out)
{
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(f, name);
    if (!ti) {
        pn_logf("acestep: missing tensor %s\n", name);
        return NULL;
    }
    uint64_t want[3] = { d0, d1, d2 }, n = 1;
    for (uint32_t i = 0; i < ti->n_dims; i++)
        n *= ti->dims[i];
    for (int i = 0; i < 3; i++) {
        uint64_t have = i < (int)ti->n_dims ? ti->dims[i] : 1;
        if (want[i] && have != want[i]) {
            pn_logf("acestep: %s dim %d is %llu, want %llu\n", name, i, (unsigned long long)have,
                    (unsigned long long)want[i]);
            return NULL;
        }
    }
    if (n != (d0 ? d0 : 1) * (d1 ? d1 : 1) * (d2 ? d2 : 1) ||
        (ti->type != GGUF_QUANT_BF16 && ti->type != GGUF_QUANT_F32)) {
        pn_logf("acestep: %s has an unexpected size or type %d\n", name, (int)ti->type);
        return NULL;
    }
    *ti_out = ti;
    return pn_gguf_tensor_data(f, name);
}

float *pn_ace_w_alloc(pn_ace_owner *o, size_t n)
{
    float **grown = realloc(o->host, sizeof(float *) * (size_t)(o->n_host + 1));
    if (!grown)
        return NULL;
    o->host = grown;
    float *p = malloc(n * sizeof(float));
    if (p)
        o->host[o->n_host++] = p;
    return p;
}

/* The tensor as f32 into `out` (n = d0 * d1 * d2 values), or NULL. */
static float *host_to(pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2, float *out)
{
    const pn_gguf_tensor_info *ti;
    const void *d = pn_ace_w_tensor(f, name, d0, d1, d2, &ti);
    if (!d || !out)
        return NULL;
    const size_t n = (size_t)(d0 ? d0 : 1) * (d1 ? d1 : 1) * (d2 ? d2 : 1);
    for (size_t i = 0; i < n; i++)
        out[i] = pn_ace_w_elem(ti, d, i);
    return out;
}

float *pn_ace_w_host(pn_ace_owner *o, pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2)
{
    const pn_gguf_tensor_info *ti;
    if (!pn_ace_w_tensor(f, name, d0, d1, d2, &ti))
        return NULL;
    return host_to(f, name, d0, d1, d2, pn_ace_w_alloc(o, (size_t)(d0 ? d0 : 1) * (d1 ? d1 : 1) * (d2 ? d2 : 1)));
}

pn_dit_buf *pn_ace_w_buf(pn_ace_owner *o, pn_gguf_file *f, const char *name, uint64_t n)
{
    float *h = malloc((size_t)n * sizeof(float));
    pn_dit_buf **grown = realloc(o->bufs, sizeof(pn_dit_buf *) * (size_t)(o->n_bufs + 1));
    if (grown)
        o->bufs = grown;
    if (!h || !grown || !host_to(f, name, n, 0, 0, h)) {
        free(h);
        return NULL;
    }
    pn_dit_buf *b = o->ops->alloc(o->ops->backend, (size_t)n);
    const int ok = b && o->ops->upload(o->ops->backend, b, 0, h, (size_t)n) == 0;
    free(h);
    if (!ok) {
        if (b)
            o->ops->free_buf(o->ops->backend, b);
        return NULL;
    }
    o->bufs[o->n_bufs++] = b;
    return b;
}

int pn_ace_w_upload(pn_ace_owner *o, pn_dit_weight *w)
{
    if (!o->ops->weight_upload)
        return 0;
    pn_dit_weight **grown = realloc(o->up, sizeof(*grown) * (size_t)(o->n_up + 1));
    if (!grown)
        return -1;
    o->up = grown;
    if (o->ops->weight_upload(o->ops->backend, w) != 0) {
        pn_logf("acestep: a %d x %d weight did not move into the %s backend\n", w->out, w->in, o->ops->name);
        return -1;
    }
    o->up[o->n_up++] = w;
    return 0;
}

int pn_ace_w_linear(pn_ace_owner *o, pn_gguf_file *f, const char *prefix, int out, int in, int with_bias,
                    pn_dit_weight *w)
{
    char name[192];
    const pn_gguf_tensor_info *ti;
    const int nw = snprintf(name, sizeof(name), "%s.weight", prefix);
    if (nw < 0 || (size_t)nw >= sizeof(name))   /* a cut name would look up another tensor */
        return -1;
    const void *d = pn_ace_w_tensor(f, name, (uint64_t)in, (uint64_t)out, 0, &ti);
    if (!d)
        return -1;
    *w = (pn_dit_weight){ ti->type == GGUF_QUANT_BF16 ? PN_DIT_W_BF16 : PN_DIT_W_F32, out, in, d, NULL };
    if (with_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        if (!(w->bias = pn_ace_w_host(o, f, name, (uint64_t)out, 0, 0)))
            return -1;
    }
    return pn_ace_w_upload(o, w);
}

int pn_ace_w_attn(pn_ace_owner *o, pn_gguf_file *f, const char *prefix, int hidden, int heads, int kv_heads,
                  int head_dim, pn_ace_attn_w *a)
{
    char p[192];
    const int q = heads * head_dim, kv = kv_heads * head_dim;
#define LIN(field, sfx, out_, in_)                                                                           \
    snprintf(p, sizeof(p), "%s." sfx, prefix);                                                               \
    if (pn_ace_w_linear(o, f, p, out_, in_, 0, &a->field))                                                   \
        return -1;
    LIN(q, "q_proj", q, hidden)
    LIN(k, "k_proj", kv, hidden)
    LIN(v, "v_proj", kv, hidden)
    LIN(o, "o_proj", hidden, q)
#undef LIN
    snprintf(p, sizeof(p), "%s.q_norm.weight", prefix);
    a->q_norm = pn_ace_w_buf(o, f, p, (uint64_t)head_dim);
    snprintf(p, sizeof(p), "%s.k_norm.weight", prefix);
    a->k_norm = pn_ace_w_buf(o, f, p, (uint64_t)head_dim);
    return a->q_norm && a->k_norm ? 0 : -1;
}

void pn_ace_owner_free(pn_ace_owner *o)
{
    for (int i = 0; i < o->n_up; i++)
        o->ops->weight_free(o->ops->backend, o->up[i]);
    for (int i = 0; i < o->n_bufs; i++)
        o->ops->free_buf(o->ops->backend, o->bufs[i]);
    for (int i = 0; i < o->n_host; i++)
        free(o->host[i]);
    free(o->bufs);
    free(o->host);
    free(o->up);
    const pn_dit_ops *ops = o->ops;
    memset(o, 0, sizeof(*o));
    o->ops = ops;
}
