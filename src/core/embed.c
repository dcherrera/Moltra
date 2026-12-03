/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   embed.c
 * @brief  Text embeddings for last-token-pooled models (pn_embed_*, pantheon.h):
 *         tokenize + EOS, one batched forward without the LM head, L2-normalise.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../../include/pantheon.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../models/llama.h"
#include "bpe_pretokenize.h"
#include "engine.h"

const char *pn_embed_strerror(int err) {
    switch (err) {
        case PN_EMBED_OK:           return "ok";
        case PN_EMBED_EINVAL:       return "invalid argument or empty input";
        case PN_EMBED_EUNSUPPORTED: return "the model is not an embedding model";
        case PN_EMBED_ETOOLONG:     return "input is longer than the context window";
        case PN_EMBED_ENOMEM:       return "out of memory";
        case PN_EMBED_EBACKEND:     return "embeddings run on the CPU forward only";
        default:                    return "unknown embedding error";
    }
}

int pn_embed_dim(const pn_model *model) {
    if (!model || model->config.pooling_type != PN_POOLING_LAST)
        return 0;
    return model->config.n_embd;
}

int pn_embed_max_tokens(const pn_model *model) {
    if (!model)
        return 0;
    return pn_dense_session_max_seq(&model->config);
}

int pn_embed_tokenize(pn_model *model, const char *text, uint32_t **ids_out) {
    if (!model || !text || !ids_out || !text[0])
        return PN_EMBED_EINVAL;
    *ids_out = NULL;
    if (pn_embed_dim(model) == 0)
        return PN_EMBED_EUNSUPPORTED;

    ft_tokenizer *tok = model->tokenizer;
    int eos = ft_eos_id(tok);
    if (!tok || eos < 0)
        return PN_EMBED_EUNSUPPORTED;

    /* The same encoder the serve's prompt path uses for this tokenizer. */
    int n = 0;
    int *raw = (ft_get_model_type(tok) == 0) ? pn_bpe_encode(tok, text, &n)
                                             : ft_encode(tok, text, &n);
    if (!raw)
        return PN_EMBED_ENOMEM;

    uint32_t *ids = malloc(((size_t)n + 1) * sizeof(*ids));
    if (!ids) {
        free(raw);
        return PN_EMBED_ENOMEM;
    }
    int k = 0;
    for (int i = 0; i < n; i++)
        if (raw[i] >= 0)
            ids[k++] = (uint32_t)raw[i];
    free(raw);
    /* Last-token pooling reads the EOS position: the reference tokenizer
     * appends it, and the vector is trained to live there. */
    ids[k++] = (uint32_t)eos;
    *ids_out = ids;
    return k;
}

static void l2_normalise(float *v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)v[i] * v[i];
    if (sum <= 0.0)
        return;
    float inv = (float)(1.0 / sqrt(sum));
    for (int i = 0; i < n; i++)
        v[i] *= inv;
}

int pn_embed_tokens(pn_model *model, pn_state *state, const uint32_t *ids,
                    int n_ids, float *out) {
    if (!model || !state || !ids || !out || n_ids <= 0)
        return PN_EMBED_EINVAL;
    int dim = pn_embed_dim(model);
    if (dim == 0)
        return PN_EMBED_EUNSUPPORTED;
    if (n_ids > pn_embed_max_tokens(model))
        return PN_EMBED_ETOOLONG;

    /* Rewind, don't pn_state_reset: that zeroes the whole KV ring (1.9 GB at
     * 32k positions for a 0.6B model) on every text. Causal attention reads
     * only positions 0..row, all rewritten by this pass, so stale KV past the
     * end is never read and the vector is the same either way. */
    state->pos = 0;
    if (pn_llama_last_hidden(model, ids, n_ids, state, out) != 0)
        return PN_EMBED_EBACKEND;
    l2_normalise(out, dim);
    return PN_EMBED_OK;
}

float* pn_embed(pn_model *model, pn_state *state,
                const char *text, int *n_dims_out) {
    if (n_dims_out)
        *n_dims_out = 0;
    int dim = pn_embed_dim(model);
    if (dim == 0)
        return NULL;

    uint32_t *ids = NULL;
    int n = pn_embed_tokenize(model, text, &ids);
    if (n <= 0)
        return NULL;
    float *vec = malloc((size_t)dim * sizeof(*vec));
    if (vec && pn_embed_tokens(model, state, ids, n, vec) != PN_EMBED_OK) {
        free(vec);
        vec = NULL;
    }
    free(ids);
    if (vec && n_dims_out)
        *n_dims_out = dim;
    return vec;
}
