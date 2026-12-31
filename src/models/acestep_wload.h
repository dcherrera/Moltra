/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_wload.h
 * @brief  Weight loading shared by the ACE-Step DiT and condition encoder: shape-checked GGUF tensors (HF names,
 *         GGUF dims = reversed HF shape, BF16 / F32), matmul weights in place, vectors widened to f32 host arrays
 *         or op-table buffers, and the memory a model owns.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_WLOAD_H
#define PN_ACESTEP_WLOAD_H

#include "../diffusion/pn_dit_ops.h"
#include "../formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The buffers and host arrays a model owns (freed together). */
typedef struct {
    const pn_dit_ops *ops;
    pn_dit_buf **bufs;
    float **host;
    pn_dit_weight **up;   /* weights moved into the backend (weight_upload), freed with it */
    int n_bufs, n_host, n_up;
} pn_ace_owner;

/** One attention block's weights: q / k / v / o projections and the per-head q / k RMSNorm gains. */
typedef struct {
    pn_dit_weight q, k, v, o;
    pn_dit_buf *q_norm, *k_norm;  /* head_dim floats each */
} pn_ace_attn_w;

/** Open a plain GGUF or a kept .ingot (decoded whole, all tensors resident; threads 0 = 4), or NULL. */
pn_gguf_file *pn_ace_open_gguf(const char *path, int threads);

/** The data of tensor `name` with GGUF dims d0, d1, d2 (0 = absent, 1 when listed); NULL with a message. */
const void *pn_ace_w_tensor(pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2,
                            const pn_gguf_tensor_info **ti);

/** Element i of a BF16 / F32 tensor as f32. */
float pn_ace_w_elem(const pn_gguf_tensor_info *ti, const void *data, size_t i);

/** An owned host array of n floats (uninitialised), or NULL. */
float *pn_ace_w_alloc(pn_ace_owner *o, size_t n);

/** The tensor as an owned f32 host array, or NULL. */
float *pn_ace_w_host(pn_ace_owner *o, pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2);

/** The vector tensor (n values) in an owned op-table buffer as f32, or NULL. */
pn_dit_buf *pn_ace_w_buf(pn_ace_owner *o, pn_gguf_file *f, const char *name, uint64_t n);

/** Move a built weight into the backend when it has weight_upload (its handle replaces w->data; o frees it),
 *  else leave it in host memory. w must stay where it is while o owns it. 0 or -1. */
int pn_ace_w_upload(pn_ace_owner *o, pn_dit_weight *w);

/** `prefix`.weight [out][in] as stored (+ `prefix`.bias as owned f32 when with_bias), then pn_ace_w_upload.
 *  0 or -1. */
int pn_ace_w_linear(pn_ace_owner *o, pn_gguf_file *f, const char *prefix, int out, int in, int with_bias,
                    pn_dit_weight *w);

/** `prefix`.{q,k,v,o}_proj + q_norm / k_norm of a hidden-wide attention block. 0 or -1. */
int pn_ace_w_attn(pn_ace_owner *o, pn_gguf_file *f, const char *prefix, int hidden, int heads, int kv_heads,
                  int head_dim, pn_ace_attn_w *a);

/** A named intermediate (the C reference's stage names): rows x cols floats, row-major, host. */
typedef void (*pn_ace_dump_fn)(const char *name, const float *data, int rows, int cols, void *user);

/** Free everything `o` owns (keeps o->ops). */
void pn_ace_owner_free(pn_ace_owner *o);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_WLOAD_H */
