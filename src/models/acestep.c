/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep.c
 * @brief  ACE-Step DiT-side pipeline (see acestep.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_ingot.h"

/* A GGUF (or a coded one, decoded whole: the resident profile). */
static pn_gguf_file *open_resident(const char *path, int threads)
{
    pn_gguf_file *f = pn_gguf_open_any(path);
    if (f && pn_gguf_is_coded(f) && pn_gguf_acquire(f, NULL, NULL, threads > 0 ? threads : 4) != 0) {
        fprintf(stderr, "acestep: cannot decode %s\n", path);
        pn_gguf_close(f);
        return NULL;
    }
    return f;
}

int pn_acestep_open(pn_acestep *a, const char *dit_path, const char *te_path, int threads)
{
    memset(a, 0, sizeof(*a));
    const pn_dit_ops *ops = pn_dit_ops_cpu(threads);
    a->dit_f = open_resident(dit_path, threads);
    a->te_f = a->dit_f ? open_resident(te_path, threads) : NULL;
    if (!a->te_f || pn_ace_dit_load(&a->dit, a->dit_f, ops) || pn_ace_cond_load(&a->cond, a->dit_f, ops) ||
        pn_ace_te_load(&a->te, a->te_f, PN_ACE_CAPTION_MAX_TOKENS) || a->te.hidden != a->cond.text_dim) {
        pn_acestep_close(a);
        return -1;
    }
    return 0;
}

void pn_acestep_close(pn_acestep *a)
{
    if (a->dit.ops)
        pn_ace_dit_free(&a->dit);
    if (a->cond.ops)
        pn_ace_cond_free(&a->cond);
    if (a->te.model)
        pn_ace_te_free(&a->te);
    if (a->dit_f)
        pn_gguf_close(a->dit_f);
    if (a->te_f)
        pn_gguf_close(a->te_f);
    memset(a, 0, sizeof(*a));
}

int pn_acestep_frames(const pn_acestep *a, const pn_acestep_req *r)
{
    const int p = a->dit.patch > 0 ? a->dit.patch : 1;
    int T = r->codes ? r->n_codes * PN_ACE_FRAMES_PER_CODE
                     : (int)((float)r->prompt.duration_s * (float)PN_ACE_FRAMES_PER_SECOND);
    T = (T + p - 1) / p * p;
    return T > 0 && T <= a->cond.silence_frames ? T : -1;
}

/* Token ids of a prompt string (NULL prompt: failure). */
static uint32_t *tokens(const pn_acestep *a, char *text, int max, int *n)
{
    uint32_t *ids = NULL;
    const int rc = text ? pn_ace_te_tokenize(&a->te, text, max, &ids, n) : -1;
    free(text);
    return rc == 0 ? ids : NULL;
}

int pn_acestep_latents(pn_acestep *a, const pn_acestep_req *r, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser)
{
    pn_ace_prompt_in in = r->prompt;
    in.from_codes = r->codes != NULL;
    const int T = pn_acestep_frames(a, r), td = a->cond.text_dim, L = a->cond.latent_ch;
    int nt = 0, nl = 0, rc = PN_DIFF_ERROR;
    uint32_t *cap = T > 0 ? tokens(a, pn_ace_caption_prompt(&in), PN_ACE_CAPTION_MAX_TOKENS, &nt) : NULL;
    uint32_t *lyr = cap ? tokens(a, pn_ace_lyric_prompt(&in), PN_ACE_LYRIC_MAX_TOKENS, &nl) : NULL;
    float *text = lyr ? malloc(sizeof(float) * (size_t)nt * td) : NULL;
    float *lyric = text ? malloc(sizeof(float) * (size_t)nl * td) : NULL;
    int *lid = lyric ? malloc(sizeof(int) * (size_t)nl) : NULL;
    const int rows = pn_ace_cond_rows(nt, nl);
    float *enc = lid ? malloc(sizeof(float) * (size_t)rows * a->cond.hidden) : NULL;
    float *hints = enc && r->codes ? malloc(sizeof(float) * (size_t)r->n_codes * PN_ACE_FRAMES_PER_CODE * L) : NULL;
    float *ctx = enc && (hints || !r->codes) ? malloc(sizeof(float) * (size_t)T * 2 * L) : NULL;
    if (ctx) {
        for (int i = 0; i < nl; i++)
            lid[i] = (int)lyr[i];
        if (pn_ace_te_encode(&a->te, cap, nt, text) != 0 ||
            pn_ace_cond_lyric_lookup(a->te_f, lid, nl, td, lyric) != 0)
            goto out;
        if (dump) {
            dump("text_hidden", text, nt, td, duser);
            dump("lyric_embed", lyric, nl, td, duser);
        }
        if (pn_ace_cond_encode(&a->cond, text, nt, lyric, nl, NULL, 0, enc, dump, duser) != 0 ||
            (r->codes && pn_ace_cond_detok(&a->cond, r->codes, r->n_codes, hints, dump, duser) != 0) ||
            pn_ace_cond_context(&a->cond, hints, r->n_codes * PN_ACE_FRAMES_PER_CODE, T, ctx) != 0)
            goto out;
        if (dump)
            dump("context", ctx, T, 2 * L, duser);
        pn_ace_dit_cond dc;
        pn_ace_dit_run run;
        if (pn_ace_dit_cond_build(&a->dit, enc, rows, &dc) != 0)
            goto out;
        if (pn_ace_dit_run_init(&a->dit, T, &run) == 0) {
            rc = pn_ace_sample(&a->dit, &dc, &run, ctx, &r->sample, x0, on_step, user, dump, duser);
            pn_ace_dit_run_free(&a->dit, &run);
        }
        pn_ace_dit_cond_free(&a->dit, &dc);
    }
out:
    free(cap);
    free(lyr);
    free(text);
    free(lyric);
    free(lid);
    free(enc);
    free(hints);
    free(ctx);
    return rc;
}
