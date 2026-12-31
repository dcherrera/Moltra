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

#include "../core/pn_log.h"
#include "../formats/gguf_ingot.h"

/* Tensors the host still reads once the DiT side is on an accelerator: the silence latent (context, timbre). */
static bool not_host_read(const char *name, void *ctx)
{
    (void)ctx;
    return strcmp(name, "silence_latent") != 0;
}

int pn_acestep_open(pn_acestep *a, const char *dit_path, const char *te_path, int threads, pn_llama_view_format te_fmt)
{
    return pn_acestep_open_on(a, dit_path, te_path, threads, te_fmt, NULL);
}

int pn_acestep_open_on(pn_acestep *a, const char *dit_path, const char *te_path, int threads,
                       pn_llama_view_format te_fmt, const pn_ace_backend *be)
{
    memset(a, 0, sizeof(*a));
    if (be)
        a->be = *be;
    const pn_dit_ops *ops = a->be.dit ? a->be.dit : pn_dit_ops_cpu(threads);
    const int te_lazy = a->be.te_attach != NULL;
    a->dit_f = pn_ace_open_gguf(dit_path, threads);
    a->te_f = a->dit_f ? pn_ace_open_gguf(te_path, threads) : NULL;
    if (!a->te_f || pn_ace_dit_load(&a->dit, a->dit_f, ops) || pn_ace_cond_load(&a->cond, a->dit_f, ops) ||
        pn_ace_te_load_ex(&a->te, a->te_f, PN_ACE_CAPTION_MAX_TOKENS, te_fmt, te_lazy) ||
        a->te.hidden != a->cond.text_dim || (te_lazy && a->be.te_attach(a->te.model) != 0)) {
        pn_acestep_close(a);
        return -1;
    }
    if (a->be.dit)   /* the weights are on the accelerator: their file pages leave the host */
        pn_gguf_release(a->dit_f, not_host_read, NULL);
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
    pn_acestep_close_vae(a);
    memset(a, 0, sizeof(*a));
}

int pn_acestep_on_die(const pn_acestep *a)
{
    return a && a->be.dit != NULL;
}

int pn_acestep_frames(const pn_acestep *a, const pn_acestep_req *r)
{
    const int p = a->dit.patch > 0 ? a->dit.patch : 1;
    int T = r->mode == PN_ACE_COVER || r->mode == PN_ACE_REPAINT ? r->n_src
            : r->codes ? r->n_codes * PN_ACE_FRAMES_PER_CODE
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

/* The packed condition (lyric, timbre, text rows) of prompt `in` into *enc (malloc'd), *rows. 0 or -1. */
static int condition(pn_acestep *a, const pn_ace_prompt_in *in, const pn_acestep_req *r, float **enc, int *rows,
                     pn_ace_dump_fn dump, void *duser)
{
    const int td = a->cond.text_dim;
    int nt = 0, nl = 0, rc = -1;
    uint32_t *cap = tokens(a, pn_ace_caption_prompt(in), PN_ACE_CAPTION_MAX_TOKENS, &nt);
    uint32_t *lyr = cap ? tokens(a, pn_ace_lyric_prompt(in), PN_ACE_LYRIC_MAX_TOKENS, &nl) : NULL;
    float *text = lyr ? malloc(sizeof(float) * (size_t)nt * td) : NULL;
    float *lyric = text ? malloc(sizeof(float) * (size_t)nl * td) : NULL;
    int *lid = lyric ? malloc(sizeof(int) * (size_t)nl) : NULL;
    *rows = pn_ace_cond_rows(nt, nl);
    *enc = lid ? malloc(sizeof(float) * (size_t)*rows * a->cond.hidden) : NULL;
    if (*enc) {
        for (int i = 0; i < nl; i++)
            lid[i] = (int)lyr[i];
        rc = pn_ace_te_encode(&a->te, cap, nt, text) || pn_ace_cond_lyric_lookup(a->te_f, lid, nl, td, lyric) ? -1 : 0;
        if (!rc && dump) {
            dump("text_hidden", text, nt, td, duser);
            dump("lyric_embed", lyric, nl, td, duser);
        }
        if (!rc)
            rc = pn_ace_cond_encode(&a->cond, text, nt, lyric, nl, r->timbre, r->n_timbre, *enc, dump, duser);
    }
    free(cap), free(lyr), free(text), free(lyric), free(lid);
    if (rc) {
        free(*enc);
        *enc = NULL;
    }
    return rc;
}

/* The backend's memory after `stage`, and its error when `rc` failed. */
static int be_note(const pn_acestep *a, const char *stage, int rc)
{
    char e[256];
    if (a->be.note)
        a->be.note(stage);
    if (rc && a->be.take_error && a->be.take_error(e, sizeof(e)))
        pn_logf("acestep: %s on the accelerator: %s\n", stage, e);
    return rc;
}

int pn_acestep_latents(pn_acestep *a, const pn_acestep_req *r, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser)
{
    pn_ace_prompt_in in = r->prompt;
    const int src_task = r->mode == PN_ACE_COVER || r->mode == PN_ACE_REPAINT;
    const int T = pn_acestep_frames(a, r), L = a->cond.latent_ch;
    const int sw = r->mode == PN_ACE_COVER && r->strength > 0 && r->strength < 1;
    in.from_codes = r->codes != NULL;
    if (src_task) {  /* the metas say the source's length; the instruction says the task */
        in.duration_s = (double)r->n_src / PN_ACE_FRAMES_PER_SECOND;
        in.instruction = r->mode == PN_ACE_COVER ? PN_ACE_INSTR_FROM_CODES : PN_ACE_INSTR_REPAINT;
    }
    float *enc = NULL, *enc2 = NULL, *hints = NULL;
    float *ctx = T > 0 ? malloc(sizeof(float) * (size_t)T * 2 * L) : NULL;
    float *ctx2 = ctx && sw ? malloc(sizeof(float) * (size_t)T * 2 * L) : NULL;
    int rows = 0, rows2 = 0, rc = PN_DIFF_ERROR;
    if (!ctx || (sw && !ctx2) || (src_task && (!r->src || r->n_src <= 0)) ||
        be_note(a, "condition", condition(a, &in, r, &enc, &rows, dump, duser)) != 0)
        goto out;
    if (sw) {  /* cover strength < 1: the rest of the steps on silence with the text2music condition */
        pn_ace_prompt_in nc = in;
        nc.instruction = PN_ACE_INSTR_TEXT2MUSIC;
        if (condition(a, &nc, r, &enc2, &rows2, NULL, NULL) != 0 || pn_ace_cond_context(&a->cond, NULL, 0, T, ctx2))
            goto out;
    }
    if (src_task) {
        if (pn_ace_mode_context(&a->cond, r->mode, r->src, r->n_src, T, r->region0, r->region1, ctx) != 0)
            goto out;
    } else {
        hints = r->codes ? malloc(sizeof(float) * (size_t)r->n_codes * PN_ACE_FRAMES_PER_CODE * L) : NULL;
        if ((r->codes && (!hints || be_note(a, "detokenizer", pn_ace_cond_detok(&a->cond, r->codes, r->n_codes,
                                                                                 hints, dump, duser)) != 0)) ||
            pn_ace_cond_context(&a->cond, hints, r->n_codes * PN_ACE_FRAMES_PER_CODE, T, ctx) != 0)
            goto out;
    }
    if (dump)
        dump("context", ctx, T, 2 * L, duser);
    pn_ace_dit_cond dc, dc2;
    pn_ace_dit_run run;
    if (be_note(a, "cross-attention keys", pn_ace_dit_cond_build(&a->dit, enc, rows, &dc)) != 0)
        goto out;
    if (sw && pn_ace_dit_cond_build(&a->dit, enc2, rows2, &dc2) != 0) {
        pn_ace_dit_cond_free(&a->dit, &dc);
        goto out;
    }
    pn_ace_sample_opts o = r->sample;
    o.context_after = sw ? ctx2 : NULL;
    o.switch_step = sw ? (int)((float)o.steps * r->strength) : 0;
    if (be_note(a, "DiT buffers", pn_ace_dit_run_init(&a->dit, T, &run)) == 0) {
        rc = pn_ace_sample_switch(&a->dit, &dc, sw ? &dc2 : NULL, &run, ctx, &o, x0, on_step, user, dump, duser);
        pn_ace_dit_run_free(&a->dit, &run);
    }
    pn_ace_dit_cond_free(&a->dit, &dc);
    if (sw)
        pn_ace_dit_cond_free(&a->dit, &dc2);
    if (a->be.trim)   /* the DiT's kept buffers: the room the VAE needs */
        a->be.trim();
    be_note(a, "diffusion", rc != PN_DIFF_OK && rc != PN_DIFF_CANCELLED);
    if (rc == PN_DIFF_OK && r->mode == PN_ACE_REPAINT)  /* the source outside the region, as the reference does */
        pn_ace_latent_splice(x0, r->src, r->n_src, T, L, r->region0, r->region1);
out:
    free(enc);
    free(enc2);
    free(hints);
    free(ctx);
    free(ctx2);
    return rc;
}
