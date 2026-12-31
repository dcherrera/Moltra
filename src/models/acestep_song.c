/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_song.c
 * @brief  One ACE-Step song end to end (see acestep_song.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_song.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../core/pn_log.h"
#include "acestep_wload.h"

/* dir/name, or dir/name.ingot when only the kept copy is there; NULL when neither. */
static char *part(const char *dir, const char *name)
{
    const size_t n = strlen(dir) + strlen(name) + 16;
    char *p = malloc(n);
    if (!p)
        return NULL;
    snprintf(p, n, "%s/%s", dir, name);
    if (access(p, R_OK) == 0)
        return p;
    snprintf(p, n, "%s/%s.ingot", dir, name);
    if (access(p, R_OK) == 0)
        return p;
    pn_logf("acestep: %s/%s (or its .ingot) is missing\n", dir, name);
    free(p);
    return NULL;
}

int pn_acestep_model_open(pn_acestep_model *m, const char *dir, int with_lm, int threads, pn_llama_view_format fmt)
{
    memset(m, 0, sizeof(*m));
    char *dit = part(dir, PN_ACE_DIT_FILE), *te = part(dir, PN_ACE_TE_FILE), *vae = part(dir, PN_ACE_VAE_FILE);
    char *lm = with_lm ? part(dir, PN_ACE_LM_FILE) : NULL;
    int rc = !dit || !te || !vae || (with_lm && !lm) || pn_acestep_open(&m->core, dit, te, threads, fmt) != 0;
    if (!rc && pn_acestep_open_vae(&m->core, vae, threads) != 0) {
        pn_acestep_close(&m->core);
        rc = 1;
    }
    if (!rc && lm) {
        m->lm_f = pn_ace_open_gguf(lm, threads);
        if (!m->lm_f || pn_ace_lm_load(&m->lm, m->lm_f, PN_ACE_LM_MAX_SEQ, fmt) != 0) {
            if (m->lm_f)
                pn_gguf_close(m->lm_f);
            m->lm_f = NULL;
            pn_acestep_close(&m->core);
            rc = 1;
        }
    }
    free(dit), free(te), free(vae), free(lm);
    return rc ? -1 : 0;
}

void pn_acestep_model_close(pn_acestep_model *m)
{
    if (m->lm_f) {
        pn_ace_lm_free(&m->lm);
        pn_gguf_close(m->lm_f);
    }
    pn_acestep_close(&m->core);
    memset(m, 0, sizeof(*m));
}

void pn_acestep_song_defaults(pn_acestep_song_req *r)
{
    memset(r, 0, sizeof(*r));
    r->plan = 1;
    pn_ace_lm_defaults(&r->lm);
    pn_ace_sample_defaults(&r->sample);
}

void pn_acestep_song_free(pn_acestep_song *s)
{
    free(s->pcm);
    free(s->codes);
    pn_ace_lm_meta_free(&s->plan);
    memset(s, 0, sizeof(*s));
}

/* Progress relays: the stage, a running count and its total. */
typedef struct {
    pn_acestep_progress_fn fn;
    void *user;
    const char *stage;
    int done, total;
} relay_t;

static int relay_count(void *u)
{
    relay_t *r = u;
    return r->fn ? r->fn(r->stage, r->done++, r->total, r->user) : 0;
}

static int relay_step(int done, int total, void *u)
{
    relay_t *r = u;
    return r->fn ? r->fn(r->stage, done, total, r->user) : 0;
}

/* Tiles the VAE runs for T frames (its overlap-discard rule). */
static int n_tiles(int T, int chunk, int overlap)
{
    if (T <= chunk)
        return 1;
    while (overlap > 0 && chunk - 2 * overlap <= 0)
        overlap /= 2;
    const int stride = chunk - 2 * overlap;
    return (T + stride - 1) / stride;
}

int pn_acestep_song_make(pn_acestep_model *m, const pn_acestep_song_req *r, pn_acestep_song *out,
                         pn_acestep_progress_fn progress, void *user)
{
    memset(out, 0, sizeof(*out));
    const int given = r->codes && r->n_codes > 0;
    if (r->plan && !given && !m->lm_f) {
        pn_logf("acestep: a planned song needs the LM (open the model with it, or plan off)\n");
        return -1;
    }
    if (pn_ace_lm_meta_from(&out->plan, &r->prompt) != 0)
        return -1;
    if (given && out->plan.duration_s <= 0)
        out->plan.duration_s = (double)r->n_codes / PN_ACE_LM_CODES_PER_SECOND;
    if (!r->plan && out->plan.duration_s <= 0)
        out->plan.duration_s = PN_ACE_DEFAULT_DURATION;
    relay_t rl = { progress, user, "plan", 0, (int)(out->plan.duration_s * PN_ACE_LM_CODES_PER_SECOND) };
    int rc = 0;
    if (given) {
        if (!(out->codes = malloc(sizeof(int) * (size_t)r->n_codes))) {
            rc = -1;
            goto fail;
        }
        memcpy(out->codes, r->codes, sizeof(int) * (size_t)r->n_codes);
        out->n_codes = r->n_codes;
    }
    else if (r->plan) {
        rc = pn_ace_lm_plan(&m->lm, &out->plan, &r->lm, &out->codes, &out->n_codes, relay_count, &rl);
        if (rc != 0)
            goto fail;
        if (!out->plan.caption && r->prompt.caption)
            out->plan.caption = strdup(r->prompt.caption);
    }
    pn_acestep_req q;
    memset(&q, 0, sizeof(q));
    q.prompt = pn_ace_lm_meta_prompt(&out->plan);
    q.codes = out->codes;
    q.n_codes = out->n_codes;
    q.sample = r->sample;
    const int T = pn_acestep_frames(&m->core, &q);
    const size_t frames = pn_acestep_samples(&m->core, T);
    const int ch = m->core.vae.audio_ch;
    float *x0 = T > 0 ? malloc(sizeof(float) * (size_t)T * (size_t)m->core.dit.out_ch) : NULL;
    float *audio = x0 ? malloc(sizeof(float) * frames * (size_t)ch) : NULL;
    out->pcm = audio ? malloc(sizeof(float) * frames * (size_t)ch) : NULL;
    if (!out->pcm) {
        pn_logf("acestep: no room for %d latent frames\n", T);
        rc = -1;
    }
    if (!rc && progress && progress("encode", 0, 1, user))
        rc = -2;
    if (!rc) {
        rl.stage = "diffuse";
        const int d = pn_acestep_latents(&m->core, &q, x0, relay_step, &rl, NULL, NULL);
        rc = d == PN_DIFF_OK ? 0 : d == PN_DIFF_CANCELLED ? -2 : -1;
    }
    if (!rc) {
        const int chunk = r->vae_chunk > 0 ? r->vae_chunk : PN_ACE_VAE_CHUNK;
        const int ov = r->vae_overlap > 0 ? r->vae_overlap : PN_ACE_VAE_OVERLAP;
        rl.stage = "decode", rl.done = 0, rl.total = n_tiles(T, chunk, ov);
        rc = pn_acestep_decode(&m->core, x0, T, chunk, ov, audio, relay_count, &rl, NULL, NULL);
    }
    if (!rc) {
        out->gain = pn_acestep_post(audio, ch, frames, out->pcm);
        out->frames = frames;
        out->channels = ch;
        out->rate = PN_ACE_SAMPLE_RATE;
    }
    free(x0);
    free(audio);
    if (rc == 0)
        return 0;
fail:
    pn_acestep_song_free(out);
    return rc;
}
