/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_engine.h
 * @brief  Inkling 2 Mini (GGUF arch `inkling2_loop`) in the engine: pn_load, pn_state and the forward entry over
 *         the CPU reference (inkling2_forward.c), so pn_generate / pn_stream and the serve run it.
 * One pn_state = one pn_ik_state (every visit's KV and convolution state, `ctx` positions). The forward is
 * token by token (prefill too); logits are the model's `vocab` rows, the padding dropped.
 * @status New 2026-12-17. 2026-12-18: the card backend (PN_IK_CARD) and its top-N head rows.
 * @issues None
 * @todo   None
 */
#ifndef PN_INKLING2_ENGINE_H
#define PN_INKLING2_ENGINE_H

#include <stdbool.h>

#include "../core/engine.h"
#include "../formats/gguf.h"

typedef struct pn_ik_engine pn_ik_engine;

/**
 * Load the model at `path` (the release-exact GGUF, or a metadata GGUF with PN_FTTW_ORACLE) and fill `config`.
 * Takes ownership of `gguf` (the engine's open handle, kept for the tokenizer and closed with the engine);
 * on failure it is closed. `ctx` = each state's positions (> 0).
 */
pn_ik_engine *pn_inkling2_engine_open(pn_gguf_file *gguf, const char *path, int ctx, pn_config *config);
void pn_inkling2_engine_close(pn_ik_engine *e);

/** True when the card backend (PN_IK_CARD) runs this engine's MoE: the model is on an accelerator. */
bool pn_inkling2_engine_on_card(const pn_ik_engine *e);

/** A fresh per-state cache in `state->kv_cache`; 0, or -1 (nothing attached). */
int pn_inkling2_state_attach(const pn_ik_engine *e, pn_state *state);
void pn_inkling2_state_release(pn_state *state);
/** Back to position 0 (a fresh cache of the same size). */
void pn_inkling2_state_reset(pn_state *state);

/** One token at `state->pos`: the logits as a new F32 tensor [n_vocab], or NULL (past ctx, a bad token). */
tm_tensor *pn_inkling2_forward(pn_model *model, uint32_t token, pn_state *state);

/**
 * This request's logit rows, decided before its prompt: a greedy request with nothing that reads past the argmax
 * (no grammar, logit bias, presence / frequency penalty, and `needs_full_logits` false) takes the card's exact
 * top-N row when the head is on the card (PN_IK_CARD=dense; PN_IK_TT_HEAD=0 keeps it off); any other request the
 * whole row. Returns N, or 0 (whole rows). Any other model: 0, untouched.
 */
uint32_t pn_inkling2_select_rows(pn_model *model, const pn_sampling_params *params, bool needs_full_logits);

/** pn_sampling_params.dense_row for a top-N row: the last token's whole softcapped row from the card. */
int pn_inkling2_dense_row(void *model_ctx, float *out, int n_vocab);

#endif /* PN_INKLING2_ENGINE_H */
