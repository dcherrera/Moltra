/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_backend.h
 * @brief  The speech backend behind POST /v1/audio/speech, GET /v1/audio/voices and
 *         POST /v1/audio/voices/encode (openai_speech.h): the interface the serve installs at start
 *         (the engine's narration calls, speech_engine.c; tests install a fake), and the probe the
 *         model listings use for the "speech" capability. No serve dependencies, so the registry links
 *         it alone.
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_SPEECH_BACKEND_H
#define PN_SERVE_SPEECH_BACKEND_H

#include <stddef.h>

#include "../../include/moltra.h"
#include "../audio/audio_encode.h"

/* A voice to encode: the two uploads as sent (WAV files) and the words that go with them. */
typedef struct {
    const void *reference;          /* the reference clip */
    size_t      reference_len;
    const void *consent;            /* the consent clip: the speaker reading consent_text */
    size_t      consent_len;
    const char *reference_text;     /* what the reference clip says; "" = not given (x-vector-only voice) */
    const char *speaker_name;
    const char *consent_text;
} pn_speech_voice_req;

typedef struct {
    /* 1 when this model speaks. */
    int (*is_speech)(const pn_model *model);
    /* 1 when the model takes a voice file (cloned voices); NULL = preset voices only. */
    int (*clones)(const pn_model *model);
    /* Preset ids as pn_tts_voices: *ids malloc'd, each id malloc'd. 0, or -1. */
    int (*voices)(const pn_model *model, char ***ids, size_t *n);
    /* Narrate as pn_tts_synthesize: 0; 1 when on_chunk stopped it; -1 with err set. */
    int (*synthesize)(pn_model *model, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk,
                      void *user, pn_tts_result *out, char *err, size_t err_cap);
    void (*result_free)(pn_tts_result *r);
    /* Encode a cloned voice (POST /v1/audio/voices/encode; pn_voice_encode under it): 0 with *voice_file
     * (malloc'd, pn_bytes_free) and *similarity set; 1 when a check refused it (err = the reason, sent as
     * a 400); -1 on a failure (err). NULL = this backend clones no voices. */
    int (*encode)(pn_model *model, const pn_speech_voice_req *req, pn_bytes *voice_file, double *similarity,
                  char *err, size_t err_cap);
    /* Requests this model runs at once, at most want (it sets the model's cap): above 1 the route takes
     * no whole-request lock and the model admits and interleaves them itself. NULL = 1. */
    int (*sessions)(pn_model *model, int want);
} pn_speech_backend;

/** Install (or clear, NULL) the process-wide backend. Call before serving. */
void oai_speech_set_backend(const pn_speech_backend *backend);

/** The installed backend, or NULL. */
const pn_speech_backend *oai_speech_backend(void);

/** 1 when the installed backend speaks with this model (for capabilities lists). */
int oai_speech_model_speaks(const pn_model *model);

/** 1 when the installed backend also clones voices with this model (encode set, clones true): the
 *  "voice_clone" capability. */
int oai_speech_model_clones(const pn_model *model);

/** The engine's backend (pn_tts_* on a pn_load model; speech_engine.c). */
const pn_speech_backend *oai_speech_engine_backend(void);

#endif /* PN_SERVE_SPEECH_BACKEND_H */
