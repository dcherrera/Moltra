/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_backend.c
 * @brief  ACE-Step behind POST /v1/audio/generations: the serve's music backend (music_backend.h) on
 *         pn_music_generate, the lyric token count for the 413 check, and FLAC / WAV / MP3 encoding of a song.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#include "acestep_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../audio/audio_encode.h"
#include "../core/pn_log.h"
#include "../serve/music_request.h"
#include "acestep_engine.h"

static int is_music(const pn_model *model) { return model && model->config.arch == PN_ARCH_ACESTEP; }

static int lyric_tokens(pn_model *model, const char *lyrics) { return pn_acestep_engine_lyric_tokens(model, lyrics); }

static int generate(pn_model *model, pn_state *state, const pn_music_gen_opts *o, pn_music_progress_fn on_progress,
                    void *user, pn_music_gen_result *out, char *err, size_t err_cap)
{
    (void)state;
    memset(out, 0, sizeof(*out));
    const pn_music_req q = { .prompt = o->prompt, .lyrics = o->lyrics, .language = o->language, .key = o->key,
                             .duration_s = o->duration_s, .bpm = o->bpm, .time_sig = o->time_sig, .seed = o->seed,
                             .plan = o->plan, .steps = o->steps, .shift = o->shift };
    pn_music_result r;
    const int rc = pn_music_generate(model, &q, on_progress, user, &r, err, err_cap);
    if (rc != PN_MUSIC_GEN_OK)
        return rc == PN_MUSIC_GEN_STOPPED ? PN_MUSIC_ESTOPPED : rc == PN_MUSIC_GEN_INVALID ? PN_MUSIC_EINVALID
                                                                                            : PN_MUSIC_ESERVER;
    out->pcm = r.pcm;
    out->n_frames = r.n_frames;
    out->channels = r.channels;
    out->rate = r.rate;
    out->bpm = r.bpm;
    out->time_sig = r.time_sig;
    out->lm_tokens = r.n_codes;
    snprintf(out->key, sizeof(out->key), "%s", r.key);
    snprintf(out->language, sizeof(out->language), "%s", r.language);
    return PN_MUSIC_OK;
}

static void result_free(pn_music_gen_result *r)
{
    if (!r)
        return;
    free(r->pcm);
    memset(r, 0, sizeof(*r));
}

static int encode(const pn_music_gen_result *r, int format, unsigned char **bytes, size_t *len, char *err,
                  size_t err_cap)
{
    const pn_audio_fmt f = format == PN_MU_FMT_WAV ? PN_AUDIO_WAV : format == PN_MU_FMT_MP3 ? PN_AUDIO_MP3
                         : format == PN_MU_FMT_FLAC ? PN_AUDIO_FLAC : (pn_audio_fmt)-1;
    if ((int)f < 0) {
        snprintf(err, err_cap, "response_format %d is not one this build encodes", format);
        return PN_MUSIC_EFORMAT;
    }
    const pn_audio_enc_opts eo = { 16, f == PN_AUDIO_MP3 ? 320 : 0 };
    pn_bytes b = { 0 };
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int rc = pn_audio_encode(r->pcm, r->n_frames, r->channels, r->rate, f, &eo, &b);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double took = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    pn_logf("acestep: %s of %.1f s of audio in %.2f s (%zu bytes)\n", pn_audio_fmt_name(f),
            (double)r->n_frames / (r->rate > 0 ? r->rate : 1), took, b.len);
    if (rc != 0) {
        pn_bytes_free(&b);
        snprintf(err, err_cap, "%s", pn_audio_strerror(rc));
        return rc == PN_AUDIO_ERR_UNSUPPORTED ? PN_MUSIC_EFORMAT : PN_MUSIC_ESERVER;
    }
    *bytes = b.data;
    *len = b.len;
    return PN_MUSIC_OK;
}

const pn_music_backend *pn_acestep_music_backend(void)
{
    static const pn_music_backend b = { is_music, lyric_tokens, generate, result_free, encode };
    return &b;
}
