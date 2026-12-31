/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_te.h
 * @brief  The ACE-Step text encoder (Qwen3-Embedding-0.6B, a plain `qwen3` GGUF, BF16): its tokenizer (inline
 *         `<|...|>` specials, then the post-processor's `<|endoftext|>` appended, truncated like the reference:
 *         content to max - 1 ids plus the end id) and the encoder run as llama.c's dense Qwen3 on an F32 view,
 *         every position's state after all layers and the final RMSNorm (the embeddings path would pool instead).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_TE_H
#define PN_ACESTEP_TE_H

#include <stdint.h>

#include "../core/engine.h"
#include "../formats/gguf.h"
#include "llama_view.h"
#include "tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    pn_model *model;   /* the encoder on its F32 view (owns the view) */
    ft_tokenizer *tok;
    float *out_norm;   /* output_norm.weight [hidden] */
    float eps;
    int hidden, max_tokens, end_id;
} pn_ace_te;

/** Load from an opened text-encoder GGUF (may be closed after). max_tokens caps a prompt (the KV ring); fmt: the
 *  matrices F32 (the oracle) or BF16 as stored (half the memory, the same products). 0 or -1. */
int pn_ace_te_load(pn_ace_te *te, pn_gguf_file *f, int max_tokens, pn_llama_view_format fmt);

/** pn_ace_te_load; lazy 1: a lazy view (its matrices are written as an accelerator upload acquires them, layer by
 *  layer), for a backend's te_attach. `f` must then stay open while the encoder is used. */
int pn_ace_te_load_ex(pn_ace_te *te, pn_gguf_file *f, int max_tokens, pn_llama_view_format fmt, int lazy);
void pn_ace_te_free(pn_ace_te *te);

/** Token ids of `text` (malloc'd into *ids, count *n), at most `max` ids, the end id last. 0 or -1. */
int pn_ace_te_tokenize(const pn_ace_te *te, const char *text, int max, uint32_t **ids, int *n);

/** Final states of ids[0 .. n) into out[n][hidden] (n <= max_tokens). 0 or -1. */
int pn_ace_te_encode(pn_ace_te *te, const uint32_t *ids, int n, float *out);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_TE_H */
