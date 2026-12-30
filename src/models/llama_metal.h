/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_metal.h
 * @brief  The dense Qwen3 forward on the Apple GPU (llama_forward_metal.c): one token (pn_llama_forward_metal) and a
 *         batch of prompt rows (pn_llama_prefill_metal, called by pn_llama_prefill), USE_METAL builds.
 * @status complete
 * @issues None
 * @todo   None
 *
 * BF16 matrices are read in place from the model file's mapping (one no-copy region, a byte offset per weight); the
 * norms are small f32 copies. The KV cache is the state's own host ring ([n_kv_head][max_seq][head_dim] per layer),
 * wrapped as Metal buffers without a copy (unified memory), so the CPU forward and this one read and write the same
 * rows: a rewind (state->pos = keep) or a switch between the two needs nothing. A step is one command buffer; the
 * host writes the input row, reads the logits and samples. Sampling, the embedding lookup and the stop rules stay
 * on the host.
 */
#ifndef PN_LLAMA_METAL_H
#define PN_LLAMA_METAL_H

#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"

struct pn_model;
struct pn_state;
struct tm_tensor;

/**
 * Put a loaded dense Qwen3 model (the quantized CPU path, every projection and the head BF16, q/k norms, no biases)
 * on Metal: binds the weights, copies the norms, selects pn_llama_forward_metal. 0, or -1 with the reason in err and
 * the model as it was (its CPU forward). PN_METAL_DISABLE=1 refuses.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_metal_upload(struct pn_model *model, char *err, size_t err_cap);

/** Undo pn_llama_metal_upload (the CPU forward again); a no-op for a model that is not on Metal. */
void pn_llama_metal_unload(struct pn_model *model);

/** Nonzero when the model's forward runs on Metal. */
int pn_llama_model_metal_loaded(const struct pn_model *model);

/** Rows (prompt rows and steps) the Metal forward has run since upload (status, tests). */
long pn_llama_metal_rows(const struct pn_model *model);

/** One token on Metal (the contract of pn_llama_forward): logits out, state->pos + 1. NULL on failure. */
struct tm_tensor *pn_llama_forward_metal(struct pn_model *model, uint32_t token, struct pn_state *state);

/** n prompt rows on Metal (the contract of pn_llama_prefill): the last row's logits, state->pos + n. */
struct tm_tensor *pn_llama_prefill_metal(struct pn_model *model, const uint32_t *tokens,
                                         const float *const *embd_rows, int n_tokens, struct pn_state *state);

/** n rows on Metal (the contract of pn_llama_prefill_argmax): the greedy token after each row from `from` on,
 * state->pos + n. 0, or -1 (state->pos is then where some prefix of the rows left it; the caller sets it back). */
int pn_llama_prefill_argmax_metal(struct pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                  int n_tokens, int from, struct pn_state *state, int *argmax);

/** A state's KV cache (pn_llama_kv_cache *) is going away: every Metal model drops its views of it (pn_state_free
 * calls it before freeing the cache). Thread-safe: yes. */
void pn_llama_metal_kv_forget(const void *kv_cache);

#endif /* PN_LLAMA_METAL_H */
