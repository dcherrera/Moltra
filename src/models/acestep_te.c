/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_te.c
 * @brief  ACE-Step text encoder (see acestep_te.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_te.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/bpe_specials.h"
#include "../core/pn_log.h"
#include "acestep_wload.h"
#include "llama.h"
#include "llama_view.h"

#define TE_CTX_SLACK 64  /* KV positions beyond the prompt cap */

int pn_ace_te_load(pn_ace_te *te, pn_gguf_file *f, int max_tokens, pn_llama_view_format fmt)
{
    return pn_ace_te_load_ex(te, f, max_tokens, fmt, 0);
}

int pn_ace_te_load_ex(pn_ace_te *te, pn_gguf_file *f, int max_tokens, pn_llama_view_format fmt, int lazy)
{
    memset(te, 0, sizeof(*te));
    const char *arch = pn_gguf_get_str(f, "general.architecture");
    te->hidden = (int)pn_gguf_get_u32(f, "qwen3.embedding_length", 0);
    te->eps = pn_gguf_get_f32(f, "qwen3.attention.layer_norm_rms_epsilon", 0.0f);
    te->max_tokens = max_tokens;
    if (!arch || strcmp(arch, "qwen3") != 0 || te->hidden <= 0 || te->eps <= 0 || max_tokens <= 0) {
        pn_logf("acestep te: not a qwen3 text encoder GGUF\n");
        return -1;
    }
    const pn_gguf_tensor_info *ti;
    const void *g = pn_ace_w_tensor(f, "output_norm.weight", (uint64_t)te->hidden, 0, 0, &ti);
    te->out_norm = g ? malloc(sizeof(float) * te->hidden) : NULL;
    te->tok = te->out_norm ? pn_tokenizer_from_gguf(f) : NULL;
    te->end_id = te->tok ? ft_token_to_id(te->tok, "<|endoftext|>") : -1;
    if (!te->tok || te->end_id < 0) {
        pn_logf("acestep te: no output_norm, tokenizer or <|endoftext|>\n");
        pn_ace_te_free(te);
        return -1;
    }
    for (int i = 0; i < te->hidden; i++)
        te->out_norm[i] = pn_ace_w_elem(ti, g, (size_t)i);
    const pn_llama_view_opts o = { .key_prefix = "qwen3.", .arch = "qwen3", .format = fmt,
                                   .context_length = max_tokens + TE_CTX_SLACK, .lazy = lazy };
    te->model = pn_llama_view_model(pn_llama_view(f, &o), PN_ARCH_QWEN3);
    if (!te->model || te->model->config.n_embd != te->hidden) {
        pn_logf("acestep te: the text encoder does not load as Qwen3\n");
        pn_ace_te_free(te);
        return -1;
    }
    return 0;
}

void pn_ace_te_free(pn_ace_te *te)
{
    if (te->model)
        pn_model_free(te->model);
    if (te->tok)
        ft_free(te->tok);
    free(te->out_norm);
    memset(te, 0, sizeof(*te));
}

int pn_ace_te_tokenize(const pn_ace_te *te, const char *text, int max, uint32_t **ids, int *n)
{
    int nt = 0;
    int *raw = max >= 1 ? pn_bpe_encode_specials(te->tok, text, &nt) : NULL;
    if (!raw)
        return -1;
    if (nt > max - 1)
        nt = max - 1;  /* truncation keeps the post-processor's end id */
    uint32_t *out = malloc(sizeof(*out) * (size_t)(nt + 1));
    for (int i = 0; out && i < nt; i++)
        out[i] = (uint32_t)raw[i];
    free(raw);
    if (!out)
        return -1;
    out[nt] = (uint32_t)te->end_id;
    *ids = out;
    *n = nt + 1;
    return 0;
}

int pn_ace_te_encode(pn_ace_te *te, const uint32_t *ids, int n, float *out)
{
    if (n <= 0 || n > te->max_tokens)
        return -1;
    pn_state *st = pn_state_new(te->model);
    int rc = !st || pn_llama_hidden_rows(te->model, ids, n, 0, st, out) != 0;
    if (st)
        pn_state_free(st);
    for (int r = 0; !rc && r < n; r++) {
        float *x = out + (size_t)r * te->hidden;
        double ss = 0;
        for (int i = 0; i < te->hidden; i++)
            ss += (double)x[i] * x[i];
        const float k = 1.0f / sqrtf((float)(ss / te->hidden) + te->eps);
        for (int i = 0; i < te->hidden; i++)
            x[i] = x[i] * k * te->out_norm[i];
    }
    return rc ? -1 : 0;
}
