/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_decoder.c
 * @brief  The CPU pn_asr_decoder: a dense Qwen3 / Llama model's batched prefill with embedding-override rows (per
 *         token when the batched path declines the model), pn_llama_forward per step, the logits and optionally
 *         the final-normed hidden state (state->hidden_out) out of each; verify = pn_llama_prefill_argmax (the
 *         greedy token after every row of one batched pass, on whichever device the forward runs).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdlib.h>
#include <string.h>

#include "../../include/moltra.h"
#include "../core/engine.h"
#include "../core/pn_log.h"
#include "llama.h"
#include "qwen3_asr.h"

typedef struct {
    pn_model *m;
    pn_state *st;
} cpu_dec;

static int take_logits(tm_tensor *t, int n_vocab, float *logits)
{
    if (!t)
        return -1;
    int ok = t->shape[0] == n_vocab;
    if (ok && logits)
        memcpy(logits, t->data, (size_t)n_vocab * sizeof(float));
    tm_free(t);
    if (!ok)
        pn_logf("qwen3-asr decoder: logits are not n_vocab wide\n");
    return ok ? 0 : -1;
}

static int dec_reset(void *ctx)
{
    pn_state_reset(((cpu_dec *)ctx)->st);
    return 0;
}

static int dec_prefill(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                       float *logits, float *hidden_out)
{
    cpu_dec *c = ctx;
    pn_model *m = c->m;
    pn_state *st = c->st;
    int d = m->config.n_embd;
    if (n <= 0 || !tokens)
        return -1;
    const float **rows = calloc((size_t)n, sizeof(float *));
    if (!rows)
        return -1;
    for (int i = 0, k = 0; embd && use_embd && i < n; i++)
        rows[i] = use_embd[i] ? embd + (size_t)k++ * (size_t)d : NULL;
    st->hidden_out = hidden_out;
    tm_tensor *t = pn_llama_prefill(m, tokens, rows, n, st);
    for (int i = 0; !t && i < n; i++) {   /* the per-token path when the batched one declines */
        st->embd_override = rows[i];
        st->hidden_out = i + 1 == n ? hidden_out : NULL;
        tm_tensor *r = m->forward(m, rows[i] ? 0 : tokens[i], st);
        st->embd_override = NULL;
        if (!r)
            break;
        if (i + 1 < n)
            tm_free(r);
        else
            t = r;
    }
    st->hidden_out = NULL;
    free(rows);
    if (!t)
        pn_logf("qwen3-asr decoder: prefill failed\n");
    return take_logits(t, m->config.n_vocab, logits);
}

static int dec_step(void *ctx, uint32_t token, float *logits, float *hidden_out)
{
    cpu_dec *c = ctx;
    c->st->hidden_out = hidden_out;
    tm_tensor *t = c->m->forward(c->m, token, c->st);
    c->st->hidden_out = NULL;
    if (!t)
        pn_logf("qwen3-asr decoder: step failed\n");
    return take_logits(t, c->m->config.n_vocab, logits);
}

static int dec_verify(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                      int from, int *argmax)
{
    cpu_dec *c = ctx;
    int d = c->m->config.n_embd, rc = -1;
    const float **rows = n > 0 ? calloc((size_t)n, sizeof(float *)) : NULL;
    if (!rows)
        return -1;
    for (int i = 0, k = 0; embd && use_embd && i < n; i++)
        rows[i] = use_embd[i] ? embd + (size_t)k++ * (size_t)d : NULL;
    rc = pn_llama_prefill_argmax(c->m, tokens, rows, n, from, c->st, argmax);
    free(rows);
    return rc;
}

int pn_asr_decoder_cpu(pn_asr_decoder *d, pn_model *model, pn_state *state)
{
    if (!d || !model || !state || !model->forward)
        return -1;
    if (model->forward == pn_llama_forward_f32 && model->config.arch == PN_ARCH_QWEN3) {
        pn_logf("qwen3-asr decoder: the model loaded on the all-F32 llama path (its weight type is not on the "
                "quantized path), which has no Qwen3 q/k norm\n");
        return -1;
    }
    cpu_dec *c = calloc(1, sizeof(*c));
    if (!c)
        return -1;
    c->m = model;
    c->st = state;
    *d = (pn_asr_decoder){ .ctx = c, .n_vocab = model->config.n_vocab, .d_model = model->config.n_embd,
                           .reset = dec_reset, .prefill = dec_prefill, .step = dec_step,
                           .verify = dec_verify };
    return 0;
}

void pn_asr_decoder_close(pn_asr_decoder *d)
{
    if (!d)
        return;
    free(d->ctx);
    memset(d, 0, sizeof(*d));
}
