/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_engine.c
 * @brief  Inkling 2 Mini in the engine (see inkling2_engine.h).
 * @status New 2026-12-17. 2026-12-18: PN_IK_CARD runs the MoE (moe) or the MoE and the dense matmuls
 *         (dense) on a Tenstorrent card (inkling2_tt.h), weights from PN_FTTW_ORACLE. 2026-12-24: with dense the
 *         attention, projections and pre-ops on the card by default.
 * @issues None
 * @todo   None
 */
#include "inkling2_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inkling2.h"
#include "inkling2_tt.h"
#include "tensor/tensor.h"

struct pn_ik_engine {
    pn_ik_model *model;
    pn_gguf_file *gguf; /* the engine's handle (tokenizer, chat template); the model maps its own */
    int ctx;
    pn_ik_tt *tt;   /* the card backend (PN_IK_CARD), installed on `model`; NULL on the CPU */
    int head;       /* the head is on the card (PN_IK_TT_HEAD): top-N rows can be asked for */
};

#define IK_GREEDY_TOPN 8

/* What a pn_state's kv_cache holds: the per-visit state and the engine it belongs to (a reset rebuilds it). */
typedef struct {
    const pn_ik_engine *engine;
    pn_ik_state *state;
    float *logits; /* [vocab]: pn_ik_step's softcapped row */
} ik_cache;

#ifdef USE_TT
/* A card stage switch: on unless the variable is "0". */
static int ik_on(const char *name) {
    const char *v = getenv(name);

    return !v || strcmp(v, "0") != 0;
}

/* PN_IK_TT_STREAM: 2 (the default with the whole visit on the card: the MoE's conv too), 1 (the attention side's
 * conv and mixes only), 0 (the stream stays on the host). */
static int ik_stream_mode(void) {
    const char *v = getenv("PN_IK_TT_STREAM");

    if (v && *v)
        return atoi(v);
    return ik_on("PN_IK_TT_PRE") && ik_on("PN_IK_TT_PROJ") ? 2 : 0;
}
#endif

pn_ik_engine *pn_inkling2_engine_open(pn_gguf_file *gguf, const char *path, int ctx, pn_config *config) {
    pn_ik_engine *e = calloc(1, sizeof(*e));

    if (!e || ctx <= 0 || !(e->model = pn_ik_model_load(path))) {
        free(e);
        pn_gguf_close(gguf);
        return NULL;
    }
    e->gguf = gguf;
    e->ctx = ctx;
#ifdef USE_TT
    {
        const char *card = getenv("PN_IK_CARD"), *fttw = getenv("PN_FTTW_ORACLE"), *head = getenv("PN_IK_TT_HEAD");
        const int dense = card && strcmp(card, "dense") == 0;
        const unsigned flags = dense ? PN_IK_TT_DENSE | (head && strcmp(head, "0") == 0 ? 0u : PN_IK_TT_HEAD) : 0u;

        if (card && *card && strcmp(card, "0") != 0 && (!fttw || !(e->tt = pn_ik_tt_open(e->model, fttw, flags)))) {
            fprintf(stderr, "inkling2: PN_IK_CARD=%s: no card backend (needs PN_FTTW_ORACLE and the card)\n", card);
            pn_ik_model_free(e->model);
            pn_gguf_close(gguf);
            free(e);
            return NULL;
        }
        e->head = e->tt && (flags & PN_IK_TT_HEAD);
        /* With PN_IK_CARD=dense every visit's attention, projections, pre-ops and residual stream are on the card
         * too, unless PN_IK_TT_ATTN / PN_IK_TT_PROJ / PN_IK_TT_PRE / PN_IK_TT_STREAM=0 */
        if (e->tt && dense && ik_on("PN_IK_TT_ATTN") &&
            (pn_ik_tt_attention(e->tt, ctx, ik_on("PN_IK_TT_PRE") && ik_on("PN_IK_TT_PROJ")) != 0 ||
             (ik_on("PN_IK_TT_PROJ") && pn_ik_tt_projections(e->tt) != 0) ||
             (ik_stream_mode() > 0 && pn_ik_tt_stream(e->tt, ik_stream_mode()) != 0))) {
            fprintf(stderr, "inkling2: PN_IK_TT_ATTN: the card's attention did not arm\n");
            pn_ik_tt_close(e->tt);
            pn_ik_model_free(e->model);
            pn_gguf_close(gguf);
            free(e);
            return NULL;
        }
    }
#else
    if (getenv("PN_IK_CARD") && strcmp(getenv("PN_IK_CARD"), "0") != 0)
        fprintf(stderr, "inkling2: PN_IK_CARD set, built without USE_TT: on the CPU\n");
#endif
    {
        const pn_ik_hparams *hp = &e->model->hp;

        config->n_vocab = hp->vocab;
        config->n_embd = hp->n_embd;
        config->n_head = hp->n_head;
        config->n_kv_head = hp->n_head_kv;
        config->head_dim = hp->head_dim;
        config->n_layer = hp->n_layer;
        config->n_ff = hp->expert_ff;
        config->n_ctx = ctx;
        config->rms_norm_eps = hp->eps;
        config->n_experts = hp->n_expert;
        config->n_experts_used = hp->n_expert_used;
        fprintf(stderr, "inkling2: %d layers (%d visits a token), %d experts top-%d, vocab %d, ctx %d\n",
                hp->n_layer, hp->n_slot, hp->n_expert, hp->n_expert_used, hp->vocab, ctx);
    }
    return e;
}

bool pn_inkling2_engine_on_card(const pn_ik_engine *e) {
    return e && e->tt;
}

void pn_inkling2_engine_close(pn_ik_engine *e) {
    if (!e)
        return;
#ifdef USE_TT
    pn_ik_tt_close(e->tt);
#endif
    pn_ik_model_free(e->model);
    pn_gguf_close(e->gguf);
    free(e);
}

static ik_cache *cache_new(const pn_ik_engine *e) {
    ik_cache *c = calloc(1, sizeof(*c));

    if (!c)
        return NULL;
    c->engine = e;
    c->state = pn_ik_state_new(e->model, e->ctx);
    c->logits = malloc((size_t)e->model->hp.vocab * sizeof(float));
    if (!c->state || !c->logits) {
        pn_ik_state_free(c->state);
        free(c->logits);
        free(c);
        return NULL;
    }
    return c;
}

static void cache_free(ik_cache *c) {
    if (!c)
        return;
    pn_ik_state_free(c->state);
    free(c->logits);
    free(c);
}

int pn_inkling2_state_attach(const pn_ik_engine *e, pn_state *state) {
    ik_cache *c = e ? cache_new(e) : NULL;

    if (!c)
        return -1;
    state->kv_cache = c;
    state->pos = 0;
    return 0;
}

void pn_inkling2_state_release(pn_state *state) {
    cache_free(state->kv_cache);
    state->kv_cache = NULL;
}

void pn_inkling2_state_reset(pn_state *state) {
    ik_cache *c = state->kv_cache;
    pn_ik_state *fresh = c ? pn_ik_state_new(c->engine->model, c->engine->ctx) : NULL;

    if (fresh) {
        pn_ik_state_free(c->state);
        c->state = fresh;
    } else if (c) {
        c->state->n_pos = 0; /* out of memory: positions restart; the next token overwrites each slot's row */
    }
    state->pos = 0;
}

tm_tensor *pn_inkling2_forward(pn_model *model, uint32_t token, pn_state *state) {
    ik_cache *c = state ? state->kv_cache : NULL;
    const pn_ik_engine *e = model ? model->weights : NULL;
    int64_t shape[1];
    tm_tensor *out;

    if (!c || !e || c->engine != e || token >= (uint32_t)e->model->hp.vocab)
        return NULL;
    if (pn_ik_step(e->model, c->state, (int)token, c->logits) != 0)
        return NULL;
    shape[0] = e->model->hp.vocab;
    out = tm_empty(shape, 1, TM_F32);
    if (!out)
        return NULL;
    memcpy(tm_data_f32(out), c->logits, (size_t)e->model->hp.vocab * sizeof(float));
    state->pos++;
    return out;
}

uint32_t pn_inkling2_select_rows(pn_model *model, const pn_sampling_params *params, bool needs_full_logits) {
    pn_ik_engine *e = model && model->forward == pn_inkling2_forward ? model->weights : NULL;
    int n = 0;

    if (!e || !e->head || !params)
        return 0u;
    if (!needs_full_logits && params->temperature <= 0.0f && !params->tool_grammar && !params->logprobs &&
        !(params->logit_bias && params->n_logit_bias > 0) && params->presence_penalty == 0.0f &&
        params->frequency_penalty == 0.0f)
        n = IK_GREEDY_TOPN;
    e->model->head_topn = n;
    return (uint32_t)n;
}

int pn_inkling2_dense_row(void *model_ctx, float *out, int n_vocab) {
    pn_model *model = model_ctx;
    pn_ik_engine *e = model && model->forward == pn_inkling2_forward ? model->weights : NULL;

#ifdef USE_TT
    return e && e->head ? pn_ik_tt_dense_row(e->tt, out, n_vocab) : -1;
#else
    (void)e, (void)out, (void)n_vocab;
    return -1;
#endif
}
