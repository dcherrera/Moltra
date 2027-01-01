/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_cuda.c
 * @brief  ACE-Step 1.5 on one CUDA die (pn_ace_backend_cuda, acestep.h): the DiT, the condition encoder and the
 *         detokenizer on the CUDA DiT table with their BF16 weights kept as stored (each GEMM widens one into the
 *         table's scratch: exact, half the memory of F32), the text encoder's layers on the same context (a lazy
 *         BF16 view uploaded layer by layer, every row out of the on-die prefill), the 5 Hz LM there too (BF16 as
 *         stored, its tied head on the die: full logits back per token; its matvecs warp-per-row, decode splits of
 *         16 keys; both CFG rows' KV resident, dropped after the plan), the Oobleck VAE on the CUDA vocoder table in
 *         384-frame tiles (PN_ACE_VAE_CHUNK=<frames>: another tile, for a measurement).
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
#include "acestep.h"

#include <stdio.h>

#ifndef USE_CUDA

int pn_ace_backend_cuda(int die, pn_ace_backend *be, char *err, size_t cap)
{
    (void)die, (void)be;
    if (err && cap)
        snprintf(err, cap, "this build has no CUDA (make USE_CUDA=1)");
    return -1;
}

#else

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../diffusion/pn_dit_ops_cuda.h"
#include "../diffusion/pn_dit_ops_cuda_internal.h"
#include "cuda/fc_cuda_rows.h"
#include "llama.h"
#include "llama_cuda_internal.h"
#include "vocoder_ops_cuda.h"

/* latent frames per VAE tile on a die: 1.7 GB with its ops' scratch (the conv channel-first, the conv_transpose in
 * windows) of the 2.1 GB a song leaves (the LM, the DiT and the text encoder resident); 512 does not fit */
#define ACE_DIE_VAE_CHUNK 384
#define ACE_LM_KV_SETS 2       /* the LM's two CFG rows keep their KV on the die: no hand-back per code */
#define ACE_LM_KPS 16          /* keys per decode split: a plan of a few hundred keys over many blocks, not 4 */

/* The encoder's layers (BF16 as the view holds them, vectors F32) onto the DiT table's context; no head. */
static int te_attach(pn_model *te)
{
    fc_cuda_ctx *fc = pn_dit_cuda_fc();
    size_t free0 = 0, free1 = 0, total = 0;
    pn_dit_cuda_mem(&free0, &total);
    if (!fc || !te || pn_llama_gpu_upload_rows(te, PN_LLAMA_GPU_NATIVE, fc) != 0 || !pn_llama_model_gpu_loaded(te))
        return -1;
    te->forward = pn_llama_forward_cuda;  /* pn_llama_hidden_rows on the die; the host has no matrices */
    pn_dit_cuda_mem(&free1, &total);
    fprintf(stderr, "acestep: text encoder on the die: %.0f MiB, %.0f of %.0f MiB free\n",
            (double)(free0 - free1) / 1048576.0, (double)free1 / 1048576.0, (double)total / 1048576.0);
    return 0;
}

/* The LM's dense weights onto the warp-per-row matvecs (fc_cuda_rows.h: 2-3x on these Qwen3 1.7B shapes in the TTS
 * talker), the tied head too (its embedding rows read back as stored whichever kernel runs it). Before the first
 * decode, so each set's captured graph has them. PN_ACE_LM_NO_ROWS=1 keeps the old kernel. 1 when they opted in. */
static int lm_rows(pn_model *lm)
{
    pn_llama_gpu *g = lm->gpu;
    const char *off = getenv("PN_ACE_LM_NO_ROWS");
    if ((off && off[0] == '1') || !fc_matvec_rows_available_ctx(g->ctx))
        return 0;
    for (int i = 0; i < g->n_layers; i++) {
        llama_gpu_layer *d = &g->layers[i];
        llama_gpu_weight *w[] = { &d->wq, &d->wk, &d->wv, &d->wo, &d->w_gate, &d->w_up, &d->w_down };
        for (size_t j = 0; j < sizeof(w) / sizeof(w[0]); j++)
            w[j]->warp_rows = 1;
    }
#if !defined(PN_ACE_CUDA_RED) || PN_ACE_CUDA_RED != 4   /* red 4: the head stays block-per-row */
    g->output.warp_rows = 1;
#endif
    return 1;
}

/* The LM (BF16 as the lazy view holds it, its head included) onto the same context. */
static int lm_attach(pn_model *lm)
{
    fc_cuda_ctx *fc = pn_dit_cuda_fc();
    size_t free0 = 0, free1 = 0, total = 0;
    pn_dit_cuda_mem(&free0, &total);
    if (!fc || !lm || pn_llama_gpu_upload_on(lm, PN_LLAMA_GPU_NATIVE, fc) != 0 || !pn_llama_model_gpu_loaded(lm) ||
        !pn_llama_cuda_attention_on_die(lm))
        return -1;
#if defined(PN_ACE_CUDA_RED) && PN_ACE_CUDA_RED == 3   /* red 3: the sets asked for before the forward (ignored) */
    if (pn_llama_kv_sets(lm, ACE_LM_KV_SETS) != 0)
        return -1;
    lm->forward = pn_llama_forward_cuda;
#else
    lm->forward = pn_llama_forward_cuda;   /* first: pn_llama_kv_sets acts only on the CUDA forward */
    if (pn_llama_kv_sets(lm, ACE_LM_KV_SETS) != 0)
        return -1;
    const char *kps = getenv("PN_ACE_LM_KPS");   /* a measurement arm: another split */
    if (pn_llama_cuda_decode_kps(lm, kps && atoi(kps) > 0 ? atoi(kps) : ACE_LM_KPS) != 0)
        return -1;
#endif
#if !defined(PN_ACE_CUDA_RED) || PN_ACE_CUDA_RED != 2   /* red 2: the eager ring stays */
    lm->config.host_kv_lazy = 1;   /* the KV lives on the die: each row's host ring is zero-on-demand, not charged */
#endif
    const int rows = lm_rows(lm);
    pn_dit_cuda_mem(&free1, &total);
    fprintf(stderr, "acestep: LM on the die: %.0f MiB, %.0f of %.0f MiB free; layer matvecs %s\n",
            (double)(free0 - free1) / 1048576.0, (double)free1 / 1048576.0, (double)total / 1048576.0,
            rows ? "warp-per-row" : "block-per-row");
    return 0;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* The die after a stage: free memory, what each table holds (its peak), and the time since the last note (both
 * tables synced first, so a stage's launches count in its own line). */
static void note(const char *stage)
{
    static double last;
    pn_dit_cuda_sync();
    pn_voc_cuda_sync();
    const double t = now_s(), took = last > 0 ? t - last : 0;
    last = t;
    size_t free_b = 0, total = 0, dpk = 0, vpk = 0;
    pn_dit_cuda_mem(&free_b, &total);
    const size_t d = pn_dit_cuda_bytes(&dpk), v = pn_voc_cuda_bytes(&vpk);
    fprintf(stderr, "acestep: die after %s: %zu of %zu MiB free; DiT scratch %zu MiB (peak %zu), VAE %zu (peak %zu); "
            "%.2f s since the last note\n", stage, free_b >> 20, total >> 20, d >> 20, dpk >> 20, v >> 20, vpk >> 20,
            took);
}

/* Both tables' kept buffers freed: the DiT's before the VAE runs, the VAE's before the next song's DiT. */
static void trim(void)
{
    pn_dit_cuda_trim();
    pn_voc_cuda_trim();
}

/* The DiT table's error first (it fails first in a song), then the VAE's. */
static int take_error(char *err, size_t cap)
{
    return pn_dit_cuda_take_error(err, cap) || pn_voc_cuda_take_error(err, cap);
}

int pn_ace_backend_cuda(int die, pn_ace_backend *be, char *err, size_t cap)
{
    memset(be, 0, sizeof(*be));
    const pn_dit_ops *dit = pn_dit_ops_cuda(die, err, cap);
    const pn_voc_ops *vae = dit ? pn_voc_ops_cuda(die, err, cap) : NULL;
    if (!dit || !vae)
        return -1;
    pn_dit_cuda_keep_bf16(1);
    be->dit = dit;
    be->vae = vae;
    be->te_attach = te_attach;
    be->lm_attach = lm_attach;
    const char *chunk = getenv("PN_ACE_VAE_CHUNK");   /* a measurement arm: another tile on the die */
    be->vae_chunk = chunk && atoi(chunk) > 0 ? atoi(chunk) : ACE_DIE_VAE_CHUNK;
    be->trim = trim;
    be->note = note;
    be->take_error = take_error;
    return 0;
}

#endif /* USE_CUDA */
