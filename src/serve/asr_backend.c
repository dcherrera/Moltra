/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_backend.c
 * @brief  The engine's transcription backend: WAV bytes -> pn_asr_transcribe.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "asr_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../audio/wav.h"
#include "../core/engine.h"

typedef struct {
    pn_audio_delta_fn fn;
    void *user;
    int stopped;   /* the route's callback asked to stop */
} delta_relay;

static int relay_delta(const char *piece, void *user)
{
    delta_relay *r = user;
    if (r->fn && r->fn(piece, r->user) != 0)
        r->stopped = 1;
    return r->stopped;
}

static int is_transcriber(const pn_model *model)
{
#ifdef PN_ASR_BACKEND_RED
    return model != NULL;   /* red proof (tests/test_asr_backend.c): every model "transcribes" */
#else
    return model && model->asr != NULL;
#endif
}

static int transcribe(pn_model *model, pn_state *state, const void *audio, size_t n_bytes,
                      const pn_audio_asr_opts *opts, pn_audio_delta_fn on_delta, void *user,
                      pn_audio_asr_result *out, char *err, size_t err_cap)
{
    memset(out, 0, sizeof(*out));
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    int wrc = pn_audio_wav_decode(audio, n_bytes, &pcm, &n, &rate);
    if (wrc != PN_WAV_OK) {
        snprintf(err, err_cap, "the file is not WAV audio this server reads: %s", pn_wav_strerror(wrc));
        return wrc == PN_WAV_ENOMEM ? PN_AUDIO_ESERVER : PN_AUDIO_EBADAUDIO;
    }
    if (n == 0) {
        free(pcm);
        snprintf(err, err_cap, "the audio has no samples");
        return PN_AUDIO_EBADAUDIO;
    }
    pn_asr_opts o = { 0 };
    o.language = opts ? opts->language : NULL;
    o.context = opts ? opts->context : NULL;
    delta_relay relay = { on_delta, user, 0 };
    pn_asr_result r;
    int rc = pn_asr_transcribe(model, state, pcm, n, rate, &o, relay_delta, &relay, &r);
    free(pcm);
    if (relay.stopped) {
        pn_asr_result_free(&r);
        return PN_AUDIO_ESTOPPED;
    }
    if (rc != 0) {
        pn_asr_result_free(&r);
        snprintf(err, err_cap, "transcription failed (see the server log)");
        return PN_AUDIO_ESERVER;
    }
    out->text = r.text;   /* ownership moves to out (result_free) */
    r.text = NULL;
    snprintf(out->language, sizeof(out->language), "%s", r.language);
    out->no_speech = r.no_speech;
    out->n_tokens = r.n_tokens;
    out->audio_s = r.audio_s;
    pn_asr_result_free(&r);
    return PN_AUDIO_OK;
}

static void result_free(pn_audio_asr_result *r)
{
    if (!r)
        return;
    free(r->text);
    r->text = NULL;
}

static const pn_audio_backend k_backend = { is_transcriber, transcribe, result_free };

const pn_audio_backend *pn_asr_audio_backend(void)
{
    return &k_backend;
}
