/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_view.h
 * @brief  An in-memory GGUF view of a Qwen3-style decoder stored inside another file (or stored in BF16): the
 *         picked tensors converted to F32 or Q8_0 (the embedding table and vectors stay F32), the scalar keys under
 *         a prefix renamed to `<arch>.`, the context length set, so llama.c's loader and batched paths run it
 *         unchanged (text encoders of diffusion / music models).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_LLAMA_VIEW_H
#define PN_LLAMA_VIEW_H

#include "../core/engine.h"
#include "../formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Matrices F32 (exact, 2x the BF16 bytes), Q8_0 (approximate), or BF16 as stored (exact: widened per row at use) */
typedef enum { PN_LLAMA_VIEW_F32 = 0, PN_LLAMA_VIEW_Q8_0 = 1, PN_LLAMA_VIEW_BF16 = 2 } pn_llama_view_format;

typedef struct {
    const char *key_prefix;  /* scalar keys starting with this become `<arch>.<rest>`; arrays are not copied */
    const char *arch;        /* the view's general.architecture (e.g. "qwen3") */
    int (*keep)(const char *tensor_name, void *ctx);  /* tensors to include; NULL = every tensor */
    void *keep_ctx;
    pn_llama_view_format format;
    int context_length;      /* > 0: `<arch>.context_length` is set to this (sizes the KV ring) */
    /* Tensor bytes: acquire returns a tensor's data (a coded file decodes it), release gives it back after the
     * conversion; NULL = pn_gguf_tensor_data and nothing to give back. */
    const void *(*acquire)(const char *tensor_name, void *ctx);
    void (*release)(const char *tensor_name, void *ctx);
    void *io_ctx;
    /* 1: a lazy view, for a loader that moves the weights elsewhere layer by layer (a GPU upload).
     * Its matrices are written by pn_gguf_acquire and given back by pn_gguf_release, so the host
     * holds what is acquired; the vectors are written at once, and the embedding table is kept in
     * its stored type (BF16 or F32). A forward on the host reads only acquired matrices. */
    int lazy;
} pn_llama_view_opts;

/**
 * Build the view of `src` (BF16 / F32 tensors). The view owns its memory (pn_gguf_close unmaps it); `src` may be
 * closed afterwards. NULL with a stderr line on failure.
 */
pn_gguf_file *pn_llama_view(pn_gguf_file *src, const pn_llama_view_opts *opts);

/** A lazy view's tensors written now (acquired or written at build), or -1 for a view that is not lazy. */
long pn_llama_view_written(const pn_gguf_file *view);

/**
 * A dense model of architecture `arch` on `view` (llama.c's quantized loader + forward, its own pool): the model owns
 * the view (pn_model_free closes it). NULL on failure, the view closed either way.
 */
pn_model *pn_llama_view_model(pn_gguf_file *view, pn_arch arch);

#ifdef __cplusplus
}
#endif

#endif /* PN_LLAMA_VIEW_H */
