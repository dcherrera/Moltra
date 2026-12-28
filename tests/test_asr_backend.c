/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_asr_backend.c — the engine's transcription backend (src/serve/asr_backend.c) without a
 * model: which models transcribe, and the error each bad input maps to.
 *
 *   is_transcriber: a model with no speech-recognition part does not; one with it does;
 *   transcribe:     non-WAV bytes and a WAV cut inside its fmt chunk -> PN_AUDIO_EBADAUDIO with a
 *                   reason (a short data chunk is taken as it is, as streamed files need);
 *                   a WAV with no samples -> PN_AUDIO_EBADAUDIO; a good WAV on a model that is
 *                   not a speech model -> PN_AUDIO_ESERVER (pn_asr_transcribe refuses it);
 *   install:        oai_audio_set_backend(pn_asr_audio_backend()) makes the route list the
 *                   speech model and not the other.
 * Red proof: build with -DPN_ASR_BACKEND_RED (is_transcriber says yes to every model).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/engine.h"
#include "../src/serve/asr_backend.h"

static int g_failed;

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); g_failed++; } \
    else printf("  ok: %s\n", (msg)); \
} while (0)

static void put32(unsigned char *p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void put16(unsigned char *p, uint16_t v) { p[0] = v; p[1] = v >> 8; }

/* A mono PCM16 16 kHz WAV of n samples (a ramp); caller frees. */
static unsigned char *make_wav(int n, size_t *len)
{
    *len = 44 + (size_t)n * 2;
    unsigned char *w = calloc(1, *len);
    memcpy(w, "RIFF", 4);
    put32(w + 4, (uint32_t)(*len - 8));
    memcpy(w + 8, "WAVEfmt ", 8);
    put32(w + 16, 16);
    put16(w + 20, 1);
    put16(w + 22, 1);
    put32(w + 24, 16000);
    put32(w + 28, 32000);
    put16(w + 32, 2);
    put16(w + 34, 16);
    memcpy(w + 36, "data", 4);
    put32(w + 40, (uint32_t)n * 2);
    for (int i = 0; i < n; i++)
        put16(w + 44 + 2 * i, (uint16_t)(int16_t)((i % 200) * 100 - 10000));
    return w;
}

int main(void)
{
    const pn_audio_backend *b = pn_asr_audio_backend();
    pn_model plain, speech;
    memset(&plain, 0, sizeof(plain));
    memset(&speech, 0, sizeof(speech));
    int marker = 1;
    speech.asr = &marker;   /* only its presence is read by is_transcriber */
    pn_state *st = (pn_state *)&marker;   /* never dereferenced: every case fails before decode */

    printf("is_transcriber\n");
    CHECK(b && b->is_transcriber && b->transcribe && b->result_free, "backend has every hook");
    CHECK(b->is_transcriber(&plain) == 0, "a text model does not transcribe");
    CHECK(b->is_transcriber(&speech) == 1, "a speech-recognition model transcribes");
    CHECK(b->is_transcriber(NULL) == 0, "no model does not transcribe");

    printf("transcribe errors\n");
    char err[256];
    pn_audio_asr_result r;
    const char junk[] = "ID3 this is an mp3, not a wav at all.......................";
    err[0] = 0;
    CHECK(b->transcribe(&plain, st, junk, sizeof(junk), NULL, NULL, NULL, &r, err, sizeof(err)) ==
          PN_AUDIO_EBADAUDIO, "non-WAV bytes -> bad audio");
    CHECK(strstr(err, "WAV") != NULL, "the reason names WAV");
    CHECK(r.text == NULL, "no text on an error");

    size_t len;
    unsigned char *wav = make_wav(1600, &len);
    err[0] = 0;
    CHECK(b->transcribe(&plain, st, wav, 30, NULL, NULL, NULL, &r, err, sizeof(err)) ==
          PN_AUDIO_EBADAUDIO, "WAV cut inside its fmt chunk -> bad audio");
    CHECK(err[0] != 0, "a truncated WAV has a reason");

    size_t len0;
    unsigned char *empty = make_wav(0, &len0);
    CHECK(b->transcribe(&plain, st, empty, len0, NULL, NULL, NULL, &r, err, sizeof(err)) ==
          PN_AUDIO_EBADAUDIO, "WAV with no samples -> bad audio");

    pn_audio_asr_opts o = { "English", "names: Moltra" };
    err[0] = 0;
    CHECK(b->transcribe(&plain, st, wav, len, &o, NULL, NULL, &r, err, sizeof(err)) == PN_AUDIO_ESERVER,
          "good WAV on a text model -> server error (pn_asr_transcribe refuses)");
    CHECK(err[0] != 0 && r.text == NULL, "it has a reason and no text");
    b->result_free(&r);
    b->result_free(NULL);

    printf("install\n");
    oai_audio_set_backend(b);
    CHECK(oai_audio_model_transcribes(&speech) == 1, "installed: the speech model is listed");
    CHECK(oai_audio_model_transcribes(&plain) == 0, "installed: the text model is not");
    oai_audio_set_backend(NULL);
    CHECK(oai_audio_model_transcribes(&speech) == 0, "cleared: nothing is listed");

    free(wav);
    free(empty);
    if (g_failed) {
        fprintf(stderr, "test_asr_backend: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_asr_backend: all passed\n");
    return 0;
}
