/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops.h
 * @brief  The diffusion-transformer op table: the operations a DiT forward is written in, behind one
 *         struct of function pointers so the orchestration is the same code on every backend.
 *
 * @status None
 * @issues None
 * @todo   None
 */

/*
 * CPU here; CUDA and Metal tables implement the same contract.
 *
 * Tensors are backend buffers of f32 (`pn_dit_buf`, host memory on the CPU, device memory on a GPU),
 * row-major: an activation of `rows` tokens x `dim` features is rows * dim floats. Weights are
 * `pn_dit_weight` descriptors in their stored format (F32, BF16 or Q8_0, uploaded once). Every op
 * returns 0, or -1 on bad arguments or a backend failure. Element ops round every product before its
 * add and use the reference's formulas (each documented below), so backends can agree bit for bit
 * on everything but the GEMM and attention sums, whose order is the backend's.
 */
#ifndef PN_DIT_OPS_H
#define PN_DIT_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** A backend buffer of f32 values (opaque; the CPU backend's is a float array). */
typedef struct pn_dit_buf pn_dit_buf;

/** Stored formats of a weight matrix. */
typedef enum { PN_DIT_W_F32 = 0, PN_DIT_W_BF16 = 1, PN_DIT_W_Q8_0 = 2 } pn_dit_wtype;

/** A linear layer y = x W^T (+ b): W is `out` x `in`, rows of `in` values, in `type`. */
typedef struct {
    pn_dit_wtype type;
    int out, in;
    const void *data;   /* host memory: out * in values (Q8_0: out * in / 32 blocks of 34 bytes); after
                           weight_upload, the backend's handle */
    const float *bias;  /* host memory, `out` floats, or NULL (NULL after weight_upload) */
} pn_dit_weight;

/** Rotary layouts: pairs (2i, 2i+1) (complex view, Z-Image) or (i, i + d/2) (NEOX, Qwen / ACE-Step). */
typedef enum { PN_DIT_ROPE_INTERLEAVED = 0, PN_DIT_ROPE_NEOX = 1 } pn_dit_rope_layout;

/** Attention geometry. Q is [rows_q][heads * head_dim], K and V are [rows_k][kv_heads * head_dim]. */
typedef struct {
    int rows_q, rows_k, heads, kv_heads, head_dim;
    int window;                    /* < 0: full; else key j is seen by query i only if |i - j| <= window */
    const pn_dit_buf *key_mask;    /* rows_k floats, nonzero = valid key; NULL = all valid */
    float scale;                   /* 0: 1/sqrt(head_dim) */
} pn_dit_attn_shape;

typedef struct pn_dit_ops {
    const char *name;
    void *backend;

    /** A buffer of n floats (uninitialised), or NULL. */
    pn_dit_buf *(*alloc)(void *be, size_t n);
    void (*free_buf)(void *be, pn_dit_buf *b);
    /** Copy n floats host -> buffer (at element `at`) / buffer -> host. */
    int (*upload)(void *be, pn_dit_buf *dst, size_t at, const float *src, size_t n);
    int (*download)(void *be, float *dst, const pn_dit_buf *src, size_t at, size_t n);
    /** dst[0 .. n) = src[at .. at + n) of another buffer (row slices). */
    int (*copy)(void *be, pn_dit_buf *dst, size_t dst_at, const pn_dit_buf *src, size_t src_at, size_t n);

    /** y[rows][w.out] = x[rows][w.in] W^T + b. */
    int (*gemm)(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int rows);

    /** y = x / sqrt(mean(x^2) + eps) * gamma per row (gamma: dim floats, NULL = 1). y may be x. */
    int (*rms_norm)(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int dim,
                    float eps);
    /** y = (x - mean) / sqrt(var + eps) per row, no affine (biased variance). y may be x. */
    int (*layer_norm)(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int dim, float eps);
    /** Per head of head_dim values: the rms_norm above with gamma[head_dim] (q / k norm). In place. */
    int (*head_rms_norm)(void *be, pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int heads, int head_dim,
                         float eps);
    /**
     * x = x * m + shift per row, m = 1 + scale (one_plus) or scale; scale and shift are dim-float rows of
     * a buffer starting at element scale_at / shift_at (adaLN chunks); shift may be NULL. In place.
     */
    int (*modulate)(void *be, pn_dit_buf *x, const pn_dit_buf *scale, size_t scale_at, const pn_dit_buf *shift,
                    size_t shift_at, int one_plus, int rows, int dim);
    /** x += g * y per row, g = tanh(gate) (use_tanh) or gate; gate is dim floats at gate_at. */
    int (*gated_add)(void *be, pn_dit_buf *x, const pn_dit_buf *y, const pn_dit_buf *gate, size_t gate_at,
                     int use_tanh, int rows, int dim);
    /** out[i] = silu(a[i]) * b[i], silu(a) = a / (1 + exp(-a)). out may be a. */
    int (*swiglu)(void *be, pn_dit_buf *out, const pn_dit_buf *a, const pn_dit_buf *b, size_t n);
    /** x = silu(x). */
    int (*silu)(void *be, pn_dit_buf *x, size_t n);
    /** x += y. */
    int (*add)(void *be, pn_dit_buf *x, const pn_dit_buf *y, size_t n);
    /**
     * Rotate each head of x[rows][heads * head_dim] by the per-row table: cos / sin are
     * [rows][head_dim / 2] buffers (pair p of every head uses entry p). In place.
     */
    int (*rope)(void *be, pn_dit_buf *x, const pn_dit_buf *cos_t, const pn_dit_buf *sin_t, int rows, int heads,
                int head_dim, pn_dit_rope_layout layout);
    /** out[rows_q][heads * head_dim] = softmax(scale * Q K^T + mask) V, GQA by head groups. */
    int (*attn)(void *be, pn_dit_buf *out, const pn_dit_buf *q, const pn_dit_buf *k, const pn_dit_buf *v,
                const pn_dit_attn_shape *shape);

    /**
     * Optional (NULL: weights stay where they are, host memory, as on the CPU): move a loaded weight
     * into the backend. On return w->data is the backend's handle (bias included, w->bias NULL) and
     * w->type the format it keeps there (Q8_0 stays Q8_0; BF16 and F32 become F32, or BF16 stays BF16 where
     * the backend keeps it); the caller may then
     * free its host copy. 0 or -1.
     */
    int (*weight_upload)(void *be, pn_dit_weight *w);
    /** Free an uploaded weight (set with weight_upload). */
    void (*weight_free)(void *be, pn_dit_weight *w);

    /**
     * Optional (NULL: the CPU decodes): while a model loads from a coded GGUF (`file`, a
     * pn_gguf_file), decode its tensors in the backend (pn_gguf_set_decoder; what the backend does
     * not take stays on the CPU). attach before the model's acquires, detach after them.
     * attach: 0, or -1 (not a coded file, or nothing attached; detach is then not needed).
     */
    int (*file_attach)(void *be, void *file);
    void (*file_detach)(void *be, void *file);
} pn_dit_ops;

/** The CPU backend (threads: 0 = all cores the process may use). Never NULL. */
const pn_dit_ops *pn_dit_ops_cpu(int threads);

/** The CPU buffer's float array (CPU backend only; NULL for NULL). */
float *pn_dit_cpu_data(pn_dit_buf *b);
const float *pn_dit_cpu_cdata(const pn_dit_buf *b);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIT_OPS_H */
