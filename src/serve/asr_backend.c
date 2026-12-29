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

/* Live sessions: pn_asr_stream_* (moltra.h). */
static void *stream_open(pn_model *model, pn_state *state, int sample_rate, const pn_audio_asr_opts *opts,
                         const pn_asr_stream_opts *so, char *err, size_t err_cap)
{
    pn_asr_opts o = { 0 };
    o.language = opts ? opts->language : NULL;
    o.context = opts ? opts->context : NULL;
    return pn_asr_stream_open(model, state, sample_rate, &o, so, err, err_cap);
}

static int stream_push(void *s, const float *pcm, size_t n)
{
    int rc = pn_asr_stream_push(s, pcm, n);
    return rc >= 0 ? rc : rc == -2 ? PN_AUDIO_ETOOLONG : PN_AUDIO_ESERVER;
}

static void stream_get(void *s, pn_asr_stream_info *out)
{
    pn_asr_stream_get(s, out);
}

static int stream_dictate(void *s, double start_s)
{
    return pn_asr_stream_dictate(s, start_s);
}

static int stream_finish(void *s, pn_audio_asr_result *out, char *err, size_t err_cap)
{
    pn_asr_result r;
    if (pn_asr_stream_finish(s, &r) != 0) {
        snprintf(err, err_cap, "transcription failed (see the server log)");
        return PN_AUDIO_ESERVER;
    }
    out->text = r.text;   /* ownership moves to out (result_free) */
    snprintf(out->language, sizeof(out->language), "%s", r.language);
    out->no_speech = r.no_speech;
    out->n_tokens = r.n_tokens;
    out->audio_s = r.audio_s;
    return PN_AUDIO_OK;
}

static void stream_close(void *s)
{
    pn_asr_stream_close(s);
}

static int stream_append(void *s, const float *pcm, size_t n)
{
    int rc = pn_asr_stream_append(s, pcm, n);
    return rc == 0 ? 0 : rc == -2 ? PN_AUDIO_ETOOLONG : PN_AUDIO_ESERVER;
}

static int stream_update(void *s)
{
    int rc = pn_asr_stream_update(s);
    return rc >= 0 ? rc : PN_AUDIO_ESERVER;
}

static const pn_audio_backend k_backend = { is_transcriber, transcribe,     result_free,    stream_open,
                                            stream_push,    stream_get,     stream_dictate, stream_finish,
                                            stream_close,   stream_append,  stream_update };

const pn_audio_backend *pn_asr_audio_backend(void)
{
    return &k_backend;
}
