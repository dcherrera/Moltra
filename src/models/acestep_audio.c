/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_audio.c
 * @brief  ACE-Step 1.5 audio side: the Oobleck VAE on a vocoder op table (the CPU, or the backend's), the latent
 *         -> waveform decode in overlap-discard tiles, and the song post-process (interleave, peak normalise to
 *         -1 dBFS, no fade).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../audio/audio_post.h"
#include "../core/pn_log.h"
#include "../formats/gguf_ingot.h"

int pn_acestep_open_vae(pn_acestep *a, const char *vae_path, int threads)
{
    a->vae_f = pn_ace_open_gguf(vae_path, threads);
    const pn_voc_ops *ops = a->be.vae ? a->be.vae : pn_voc_ops_cpu();
    const int loaded = a->vae_f && pn_ace_vae_load(&a->vae, a->vae_f, ops) == 0;  /* frees itself on failure */
    if (!loaded || a->vae.latent_ch != a->cond.latent_ch) {
        if (!loaded && a->vae_f)
            pn_gguf_close(a->vae_f), a->vae_f = NULL;
        pn_acestep_close_vae(a);
        pn_logf("acestep: %s is not an Oobleck VAE for this DiT\n", vae_path);
        return -1;
    }
    if (a->be.vae)   /* the VAE's weights are on the accelerator */
        pn_gguf_release(a->vae_f, NULL, NULL);
    return 0;
}

void pn_acestep_close_vae(pn_acestep *a)
{
    if (a->vae_f) {
        pn_ace_vae_free(&a->vae);
        pn_gguf_close(a->vae_f);
    }
    a->vae_f = NULL;
    memset(&a->vae, 0, sizeof(a->vae));
}

size_t pn_acestep_samples(const pn_acestep *a, int T)
{
    return a->vae_f && T > 0 ? (size_t)T * (size_t)a->vae.hop : 0;
}

int pn_acestep_be_check(const pn_acestep *a, const char *stage, int rc)
{
    char e[256];
    if (a->be.note)
        a->be.note(stage);
    if (!a->be.take_error || !a->be.take_error(e, sizeof(e)))
        return rc;
    pn_logf("acestep: %s on the accelerator: %s\n", stage, e);
    return rc ? rc : -1;
}

int pn_acestep_decode(pn_acestep *a, const float *x0, int T, int chunk, int overlap, float *audio,
                      int (*cancel)(void *), void *user, pn_ace_dump_fn dump, void *duser)
{
    if (!a->vae_f || T <= 0)
        return -1;
    const int dflt = a->be.vae_chunk > 0 ? a->be.vae_chunk : PN_ACE_VAE_CHUNK;
    int rc = pn_ace_vae_decode_tiled(&a->vae, x0, T, chunk > 0 ? chunk : dflt,
                                     overlap > 0 ? overlap : PN_ACE_VAE_OVERLAP, audio, cancel, user);
    if (a->be.trim)
        a->be.trim();
    rc = pn_acestep_be_check(a, "VAE decode", rc);
    if (rc == 0 && dump)
        dump("vae_audio", audio, a->vae.audio_ch, (int)pn_acestep_samples(a, T), duser);
    return rc;
}

double pn_acestep_post(const float *audio, int channels, size_t frames, float *pcm)
{
    for (size_t i = 0; i < frames; i++)
        for (int c = 0; c < channels; c++)
            pcm[i * (size_t)channels + (size_t)c] = audio[(size_t)c * frames + i];
    return pn_audio_normalize_peak(pcm, frames * (size_t)channels, PN_ACE_PEAK_DBFS);
}
