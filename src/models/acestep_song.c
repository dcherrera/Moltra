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

#include <stdint.h>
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
    return pn_acestep_model_open_on(m, dir, with_lm, threads, fmt, NULL);
}

int pn_acestep_model_open_on(pn_acestep_model *m, const char *dir, int with_lm, int threads, pn_llama_view_format fmt,
                             const pn_ace_backend *be)
{
    memset(m, 0, sizeof(*m));
    char *dit = part(dir, PN_ACE_DIT_FILE), *te = part(dir, PN_ACE_TE_FILE), *vae = part(dir, PN_ACE_VAE_FILE);
    char *lm = with_lm ? part(dir, PN_ACE_LM_FILE) : NULL;
    int rc = !dit || !te || !vae || (with_lm && !lm) || pn_acestep_open_on(&m->core, dit, te, threads, fmt, be) != 0;
    if (!rc && pn_acestep_open_vae(&m->core, vae, threads) != 0) {
        pn_acestep_close(&m->core);
        rc = 1;
    }
    if (!rc && lm) {
        m->lm_f = pn_ace_open_gguf(lm, threads);
        if (!m->lm_f || pn_ace_lm_load_ex(&m->lm, m->lm_f, PN_ACE_LM_MAX_SEQ, fmt, be ? be->lm_attach : NULL) != 0) {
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

/* A dump hook that logs each stage's FNV-1a hash (PN_ACE_STAGE_HASH=1): two runs' first different stage. */
static void hash_dump(const char *name, const float *data, int rows, int cols, void *user)
{
    (void)user;
    const unsigned char *p = (const unsigned char *)data;
    const size_t n = sizeof(float) * (size_t)rows * (size_t)cols;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++)
        h = (h ^ p[i]) * 16777619u;
    pn_logf("acestep: stage %s %d x %d hash %08x\n", name, rows, cols, h);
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

/* An edit mode's source and reference, encoded. */
typedef struct {
    float *pad;        /* the source, planar [ch][n_pad] (extend: padded with silence) */
    size_t n_pad;
    float *lat, *ref;  /* their latents [n][64] */
    int n_lat, n_ref, t0, t1;
} src_t;

static void src_free(src_t *s)
{
    free(s->pad), free(s->lat), free(s->ref);
    memset(s, 0, sizeof(*s));
}

/* Interleaved [n][ch] -> planar [ch][n] (malloc'd), or NULL. */
static float *planar(const float *x, int ch, size_t n)
{
    float *p = malloc(sizeof(float) * (size_t)ch * n);
    for (size_t i = 0; p && i < n; i++)
        for (int c = 0; c < ch; c++)
            p[(size_t)c * n + i] = x[i * (size_t)ch + (size_t)c];
    return p;
}

/* VAE-encode planar audio[ch][n] into *lat (malloc'd); the frame count, or -1. */
static int encode(const pn_acestep_model *m, const float *audio, size_t n, float **lat, int chunk, int ov)
{
    const pn_ace_vae *v = &m->core.vae;
    *lat = malloc(sizeof(float) * (n / (size_t)v->hop + 2) * (size_t)v->latent_ch);
    const int T = *lat ? pn_ace_vae_encode_tiled(v, audio, (int)n, chunk, ov, *lat, NULL, NULL) : -1;
    return T;
}

/* The edit's source (when edit) and the reference (when given), encoded. 0 or -1. */
static int prepare(const pn_acestep_model *m, const pn_acestep_song_req *r, int edit, src_t *s, int chunk, int ov)
{
    const int ch = m->core.vae.audio_ch;
    memset(s, 0, sizeof(*s));
    if (!m->core.vae.enc.loaded || (edit && (!r->src || r->src_n == 0))) {
        pn_logf("acestep: an edit needs the source song, and a reference the VAE encoder\n");
        return -1;
    }
    float *p = edit ? planar(r->src, ch, r->src_n) : NULL;
    int rc = edit && !p;
    if (!rc && r->mode == PN_ACE_REPAINT) {
        rc = pn_ace_outpaint(p, ch, r->src_n, PN_ACE_SAMPLE_RATE, m->core.vae.hop, r->start_s, r->end_s, &s->pad,
                             &s->n_pad, &s->t0, &s->t1);
        free(p);
    } else if (!rc && edit) {
        s->pad = p, s->n_pad = r->src_n;
    }
    if (!rc && edit)
        rc = (s->n_lat = encode(m, s->pad, s->n_pad, &s->lat, chunk, ov)) <= 0;
    if (!rc && r->ref && r->ref_n > 0) {  /* the timbre: the reference's first seconds */
        const size_t cap = (size_t)PN_ACE_REF_MAX_S * PN_ACE_SAMPLE_RATE, n = r->ref_n < cap ? r->ref_n : cap;
        float *q = planar(r->ref, ch, n);
        rc = !q || (s->n_ref = encode(m, q, n, &s->ref, chunk, ov)) <= 0;
        free(q);
    }
    if (rc)
        src_free(s);
    return rc ? -1 : 0;
}

int pn_acestep_song_make(pn_acestep_model *m, const pn_acestep_song_req *r, pn_acestep_song *out,
                         pn_acestep_progress_fn progress, void *user)
{
    memset(out, 0, sizeof(*out));
    /* edits run on the source's latents; given codes (not with an edit) skip the LM */
    const int edit = r->mode == PN_ACE_COVER || r->mode == PN_ACE_REPAINT;
    const int given = !edit && r->codes && r->n_codes > 0, plan = r->plan && !edit && !given;
    const int be_chunk = m->core.be.vae_chunk > 0 ? m->core.be.vae_chunk : PN_ACE_VAE_CHUNK;  /* a die's tile */
    const int chunk = r->vae_chunk > 0 ? r->vae_chunk : be_chunk;
    const int ov = r->vae_overlap > 0 ? r->vae_overlap : PN_ACE_VAE_OVERLAP;
    src_t s = { 0 };
    if ((edit || r->ref) && prepare(m, r, edit, &s, chunk, ov) != 0)
        return -1;
    if (plan && !m->lm_f) {
        src_free(&s);
        pn_logf("acestep: a planned song needs the LM (open the model with it, or plan off)\n");
        return -1;
    }
    if (pn_ace_lm_meta_from(&out->plan, &r->prompt) != 0) {
        src_free(&s);
        return -1;
    }
    if (edit)
        out->plan.duration_s = (double)s.n_lat / PN_ACE_FRAMES_PER_SECOND;
    else if (given && out->plan.duration_s <= 0)
        out->plan.duration_s = (double)r->n_codes / PN_ACE_LM_CODES_PER_SECOND;
    else if (!plan && out->plan.duration_s <= 0)
        out->plan.duration_s = PN_ACE_DEFAULT_DURATION;
    relay_t rl = { progress, user, "plan", 0, (int)(out->plan.duration_s * PN_ACE_LM_CODES_PER_SECOND) };
    const char *sh = getenv("PN_ACE_STAGE_HASH");
    pn_ace_dump_fn dump = sh && sh[0] == '1' ? hash_dump : NULL;
    int rc = 0;
    if (given) {
        if (!(out->codes = malloc(sizeof(int) * (size_t)r->n_codes))) {
            rc = -1;
            goto fail;
        }
        memcpy(out->codes, r->codes, sizeof(int) * (size_t)r->n_codes);
        out->n_codes = r->n_codes;
    }
    else if (plan) {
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
    q.mode = r->mode;
    q.src = s.lat, q.n_src = s.n_lat, q.region0 = s.t0, q.region1 = s.t1, q.strength = r->strength;
    q.timbre = s.ref, q.n_timbre = s.n_ref;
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
    if (m->core.be.note)
        m->core.be.note("the plan");
    if (!rc && progress && progress("encode", 0, 1, user))
        rc = -2;
    if (!rc) {
        rl.stage = "diffuse";
        const int d = pn_acestep_latents(&m->core, &q, x0, relay_step, &rl, dump, NULL);
        rc = d == PN_DIFF_OK ? 0 : d == PN_DIFF_CANCELLED ? -2 : -1;
    }
    if (!rc) {
        rl.stage = "decode", rl.done = 0, rl.total = n_tiles(T, chunk, ov);
        rc = pn_acestep_decode(&m->core, x0, T, chunk, ov, audio, relay_count, &rl, dump, NULL);
    }
    if (!rc && r->mode == PN_ACE_REPAINT)  /* the source's own samples outside the region (the VAE is lossy) */
        pn_ace_wave_splice(audio, ch, frames, s.pad, s.n_pad, (size_t)s.t0 * m->core.vae.hop,
                           (size_t)s.t1 * m->core.vae.hop);
    if (!rc) {
        out->gain = pn_acestep_post(audio, ch, frames, out->pcm);
        out->frames = frames;
        out->channels = ch;
        out->rate = PN_ACE_SAMPLE_RATE;
    }
    free(x0);
    free(audio);
    if (rc == 0) {
        src_free(&s);
        return 0;
    }
fail:
    src_free(&s);
    pn_acestep_song_free(out);
    return rc;
}

int pn_acestep_song_task(pn_acestep_song_req *r, const char *task, double duration_s, char *err, size_t err_cap)
{
    const double src_s = (double)r->src_n / PN_ACE_SAMPLE_RATE;
    r->mode = PN_ACE_TEXT2MUSIC;
    if (r->end_s <= 0)
        r->end_s = -1;
    if (!task || !*task || strcmp(task, "text2music") == 0)
        return 0;
    const int extend = strcmp(task, "extend") == 0;
    r->mode = strcmp(task, "cover") == 0 ? PN_ACE_COVER : strcmp(task, "repaint") == 0 || extend ? PN_ACE_REPAINT
                                                                                             : PN_ACE_TEXT2MUSIC;
    const char *why = r->mode == PN_ACE_TEXT2MUSIC ? "task is text2music, cover, repaint or extend"
                    : !r->src || r->src_n == 0      ? "the task needs the source audio"
                    : r->strength < 0 || r->strength > 1 ? "strength is 0 .. 1"
                    : extend && duration_s <= src_s ? "extend needs a duration past the source"
                                                     : NULL;
    if (why) {
        if (err && err_cap)
            snprintf(err, err_cap, "%s", why);
        return -1;
    }
    if (extend)  /* the new part: from the source end to the new length */
        r->start_s = src_s, r->end_s = duration_s;
    return 0;
}
