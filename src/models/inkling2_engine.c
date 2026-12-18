/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_engine.c
 * @brief  Inkling 2 Mini in the engine (see inkling2_engine.h).
 * @status New 2026-12-17. CPU only.
 * @issues None
 * @todo   None
 */
#include "inkling2_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "inkling2.h"
#include "tensor/tensor.h"

struct pn_ik_engine {
    pn_ik_model *model;
    pn_gguf_file *gguf; /* the engine's handle (tokenizer, chat template); the model maps its own */
    int ctx;
};

/* What a pn_state's kv_cache holds: the per-visit state and the engine it belongs to (a reset rebuilds it). */
typedef struct {
    const pn_ik_engine *engine;
    pn_ik_state *state;
    float *logits; /* [vocab]: pn_ik_step's softcapped row */
} ik_cache;

pn_ik_engine *pn_inkling2_engine_open(pn_gguf_file *gguf, const char *path, int ctx, pn_config *config) {
    pn_ik_engine *e = calloc(1, sizeof(*e));

    if (!e || ctx <= 0 || !(e->model = pn_ik_model_load(path))) {
        free(e);
        pn_gguf_close(gguf);
        return NULL;
    }
    e->gguf = gguf;
    e->ctx = ctx;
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

void pn_inkling2_engine_close(pn_ik_engine *e) {
    if (!e)
        return;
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
