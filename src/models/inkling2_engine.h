/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_engine.h
 * @brief  Inkling 2 Mini (GGUF arch `inkling2_loop`) in the engine: pn_load, pn_state and the forward entry over
 *         the CPU reference (inkling2_forward.c), so pn_generate / pn_stream and the serve run it.
 * One pn_state = one pn_ik_state (every visit's KV and convolution state, `ctx` positions). The forward is
 * token by token (prefill too); logits are the model's `vocab` rows, the padding dropped.
 * @status New 2026-12-17. CPU only.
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

#endif /* PN_INKLING2_ENGINE_H */
