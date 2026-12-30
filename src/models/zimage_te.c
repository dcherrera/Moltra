/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_te.c
 * @brief  Z-Image text encoder: the prompt template and tokenizer, and the Qwen3 encoder run
 *         through llama.c's batched prefill (early exit, every row) on an in-memory view of the
 *         file's text-encoder tensors converted to F32 or Q8_0; with the CUDA tables, the same
 *         prefill on their die (a lazy Q8_0 view uploaded layer by layer, no head).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "zimage.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer/tokenizer.h"
#include "../core/bpe_specials.h"
#include "../core/engine.h"
#include "llama.h"
#include "llama_view.h"

#define TE_CTX_SLACK 64   /* KV positions beyond the prompt cap */

/* ---- tokenizer ---- */

int zim_te_tokenize(zim_model *m, const char *prompt, uint32_t **ids, int *n) {
    if (!m || !prompt || !ids || !n)
        return -1;
    const size_t len = strlen(m->prompt_prefix) + strlen(prompt) + strlen(m->prompt_suffix);
    char *text = malloc(len + 1);
    if (!text)
        return -1;
    snprintf(text, len + 1, "%s%s%s", m->prompt_prefix, prompt, m->prompt_suffix);
    int nt = 0;
    int *raw = pn_bpe_encode_specials(m->tok, text, &nt);
    free(text);
    uint32_t *out = raw && nt >= 1 && nt <= m->max_prompt_tokens ? malloc((size_t)nt * sizeof(*out)) : NULL;
    if (raw && !out)
        fprintf(stderr, "zimage: prompt is %d tokens (1..%d)\n", nt, m->max_prompt_tokens);
    for (int i = 0; out && i < nt; i++)
        out[i] = (uint32_t)raw[i];
    free(raw);
    if (!out)
        return -1;
    *ids = out;
    *n = nt;
    return 0;
}

/* ---- the encoder view ---- */

static int is_te_tensor(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "dit.", 4) != 0 && strncmp(name, "vae.", 4) != 0;
}

/* The view reads each tensor through the model (an .ingot decodes it) and gives it back after converting it. */
static const void *te_acquire(const char *name, void *ctx) {
    return zim_tensor_acquire(ctx, name);
}

static void te_release(const char *name, void *ctx) {
    zim_tensor_release(ctx, name);
}

/* The text encoder goes to the die when the model runs on the CUDA tables (PN_ZIMAGE_TE=cpu: the CPU). */
static int te_on_die(const zim_model *m) {
    const char *e = getenv("PN_ZIMAGE_TE");
    return m->vops && m->vops == zim_vae_ops_cuda() && !(e && strcmp(e, "cpu") == 0);
}

int zim_te_load(zim_model *m) {
    if (!m || m->role == ZIM_ROLE_DIT)   /* a DiT role's prompts go to its stage */
        return -1;
    if (m->te)
        return 0;
    /* the file's `te` tensors converted, `zimage.te.*` keys as `qwen3.*`, the KV ring sized to the prompt cap; for
     * the die a lazy Q8_0 view (its upload writes and gives back one layer at a time) */
    const int die = te_on_die(m);
    const pn_llama_view_opts o = { "zimage.te.", "qwen3", is_te_tensor, NULL,
                                   die || m->te_format == ZIM_TE_Q8_0 ? PN_LLAMA_VIEW_Q8_0 : PN_LLAMA_VIEW_F32,
                                   m->max_prompt_tokens + TE_CTX_SLACK, te_acquire, te_release, m, die };
    pn_model *te = pn_llama_view_model(pn_llama_view(m->gguf, &o), PN_ARCH_QWEN3);
    if (!te || te->config.n_layer != m->te_layers || te->config.n_embd != m->te_hidden) {
        fprintf(stderr, "zimage: the text encoder does not load as Qwen3\n");
        if (te)
            pn_model_free(te);
        return -1;
    }
    if (die && zim_te_cuda_attach(te) != 0) {
        fprintf(stderr, "zimage: the text encoder did not move to the die (PN_ZIMAGE_TE=cpu runs it on the CPU)\n");
        pn_model_free(te);
        return -1;
    }
    m->te = te;
    return 0;
}

void zim_te_unload(zim_model *m) {
    if (m && m->te) {
        pn_model_free(m->te);   /* closes the view (qw->gguf), unmapping its memory */
        m->te = NULL;
    }
}

int zim_te_encode(zim_model *m, const char *prompt, float **feats, int *n) {
    uint32_t *ids = NULL;
    int nt = 0;
    if (!feats || !n || zim_te_tokenize(m, prompt, &ids, &nt) != 0)
        return -1;
    float *rows = zim_te_load(m) == 0 ? malloc((size_t)nt * (size_t)m->te_hidden * sizeof(float)) : NULL;
    pn_state *st = rows ? pn_state_new(m->te) : NULL;
    int rc = st ? pn_llama_hidden_rows(m->te, ids, nt, m->te_layers, st, rows) : -1;
    if (st)
        pn_state_free(st);
    free(ids);
    if (rc != 0) {
        free(rows);
        return -1;
    }
    *feats = rows;
    *n = nt;
    return 0;
}
