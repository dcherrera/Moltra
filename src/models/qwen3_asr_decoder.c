/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_decoder.c
 * @brief  The CPU pn_asr_decoder: a dense Qwen3 / Llama model's batched prefill with embedding-override rows (per
 *         token when the batched path declines the model), pn_llama_forward per step, the logits and optionally
 *         the final-normed hidden state (state->hidden_out) out of each; verify = pn_llama_prefill_argmax (the
 *         greedy token after every row of one batched pass, on whichever device the forward runs). With a device
 *         hook on the thread (pn_asr_set_device_hook) the prefill, step and verify go to its rows() as a
 *         pn_llama_seq each (a call that wants the hidden state, and the reset, through its exclusive()).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../include/moltra.h"
#include "../core/engine.h"
#include "../core/pn_log.h"
#include "llama.h"
#include "qwen3_asr.h"

typedef struct {
    pn_model *m;
    pn_state *st;
} cpu_dec;

static _Thread_local const pn_asr_device_hook *g_hook;

void pn_asr_set_device_hook(const pn_asr_device_hook *h)
{
    g_hook = h;
}

const pn_asr_device_hook *pn_asr_device_hook_get(void)
{
    return g_hook;
}

int pn_asr_device_run(int (*fn)(void *), void *arg)
{
    return g_hook ? g_hook->exclusive(g_hook->ctx, fn, arg) : fn(arg);
}

static int encode_fn(void *arg)
{
    pn_asr_encode_call *e = arg;
    return pn_asr_encode(e->ops, e->hp, e->w, e->mel, e->n_frames, e->out, e->n_tok);
}

static _Thread_local double g_enc_dev_s;

static double mono_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int pn_asr_encode_dev(const pn_asr_ops *ops, const pn_asr_hparams *hp, const struct pn_asr_encoder_weights *w,
                      const float *mel, int n_frames, float *out, int *n_tok)
{
    pn_asr_encode_call e = { ops, hp, w, mel, n_frames, out, n_tok };
    double t0 = mono_s();
    int rc = g_hook && g_hook->encode ? g_hook->encode(g_hook->ctx, &e) : pn_asr_device_run(encode_fn, &e);
    g_enc_dev_s += mono_s() - t0;
    return rc;
}

double pn_asr_encode_dev_take(void)
{
    double s = g_enc_dev_s;
    g_enc_dev_s = 0;
    return s;
}

/* The hook's rows() for one call: the rows as pn_llama_rows_multi reads them. */
static int hook_rows(pn_state *st, const uint32_t *tokens, const float *const *rows, int n, int from,
                     const int *expect, int n_expect, int *argmax, float *logits)
{
    pn_llama_seq q = { .state = st, .tokens = tokens, .embd_rows = rows, .n = n, .from = from, .argmax = argmax,
                       .expect = expect, .n_expect = n_expect, .logits = logits, .rc = -1 };
    int rc = g_hook->rows(g_hook->ctx, &q);
    return rc == 0 && q.rc == 0 ? 0 : -1;
}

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

static int reset_fn(void *st)
{
    pn_state_reset(st);
    return 0;
}

static int dec_reset(void *ctx)
{
    return pn_asr_device_run(reset_fn, ((cpu_dec *)ctx)->st);
}

typedef struct {
    cpu_dec *c;
    const uint32_t *tokens;
    const float *embd;
    const unsigned char *use_embd;
    int n;
    float *logits, *hidden_out;
    int rc;
} prefill_call;

static int prefill_direct(cpu_dec *c, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                          float *logits, float *hidden_out);

static int prefill_fn(void *arg)
{
    prefill_call *p = arg;
    return prefill_direct(p->c, p->tokens, p->embd, p->use_embd, p->n, p->logits, p->hidden_out);
}

static int dec_prefill(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                       float *logits, float *hidden_out)
{
    cpu_dec *c = ctx;
    if (g_hook && !hidden_out && n > 0 && tokens) {
        int d = c->m->config.n_embd, rc = -1;
        const float **rows = calloc((size_t)n, sizeof(float *));
        for (int i = 0, k = 0; rows && embd && use_embd && i < n; i++)
            rows[i] = use_embd[i] ? embd + (size_t)k++ * (size_t)d : NULL;
        if (rows)
            rc = hook_rows(c->st, tokens, rows, n, -1, NULL, 0, NULL, logits);
        free(rows);
        if (rc == 0)
            return 0;
    }
    if (g_hook) {   /* the hidden state wanted, or the stacked call declined: the plain prefill, alone */
        prefill_call p = { c, tokens, embd, use_embd, n, logits, hidden_out, -1 };
        return g_hook->exclusive(g_hook->ctx, prefill_fn, &p);
    }
    return prefill_direct(c, tokens, embd, use_embd, n, logits, hidden_out);
}

static int prefill_direct(cpu_dec *c, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                          float *logits, float *hidden_out)
{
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

typedef struct {
    cpu_dec *c;
    uint32_t token;
    float *logits, *hidden_out;
} step_call;

static int step_direct(cpu_dec *c, uint32_t token, float *logits, float *hidden_out);

static int step_fn(void *arg)
{
    step_call *p = arg;
    return step_direct(p->c, p->token, p->logits, p->hidden_out);
}

static int dec_step(void *ctx, uint32_t token, float *logits, float *hidden_out)
{
    cpu_dec *c = ctx;
    if (g_hook && !hidden_out && logits && hook_rows(c->st, &token, NULL, 1, -1, NULL, 0, NULL, logits) == 0)
        return 0;
    if (g_hook) {
        step_call p = { c, token, logits, hidden_out };
        return g_hook->exclusive(g_hook->ctx, step_fn, &p);
    }
    return step_direct(c, token, logits, hidden_out);
}

static int step_direct(cpu_dec *c, uint32_t token, float *logits, float *hidden_out)
{
    c->st->hidden_out = hidden_out;
    tm_tensor *t = c->m->forward(c->m, token, c->st);
    c->st->hidden_out = NULL;
    if (!t)
        pn_logf("qwen3-asr decoder: step failed\n");
    return take_logits(t, c->m->config.n_vocab, logits);
}

static int dec_verify(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                      int from, const int *expect, int n_expect, int *argmax)
{
    cpu_dec *c = ctx;
    int d = c->m->config.n_embd, rc = -1;
    const float **rows = n > 0 ? calloc((size_t)n, sizeof(float *)) : NULL;
    if (!rows)
        return -1;
    for (int i = 0, k = 0; embd && use_embd && i < n; i++)
        rows[i] = use_embd[i] ? embd + (size_t)k++ * (size_t)d : NULL;
    if (g_hook)
        rc = hook_rows(c->st, tokens, rows, n, from, expect, n_expect, argmax, NULL);
    else
        rc = pn_llama_prefill_argmax_until(c->m, tokens, rows, n, from, expect, n_expect, c->st, argmax);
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
