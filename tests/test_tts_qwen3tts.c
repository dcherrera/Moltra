/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tts_qwen3tts.c — Qwen3-TTS through the public narration calls (pn_tts_voices, pn_tts_synthesize) on the
 * tiny random checkpoint tests/test_qwen3tts_model writes (build/test_qwen3tts_model/tiny.gguf; the suite runs that
 * test first, by name).
 *
 * Voices: the voices dir lists "default" and a second id, sorted, never a broken file; synthesize renders 24 kHz audio with the
 * default voice and with a named one; refused with a reason: a cloned voice file (no consent record), a voice mix,
 * an id that is not there, an id with a path in it, a .xvec of the wrong size. Same seed, same audio.
 *
 * Red proof: build src/models/tts_qwen3tts.c with -DPN_Q3T_TTS_RED=1 (a .xvec's size is not checked); must fail.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/qwen3tts_model.h"
#include "audio_check.h"

#define TINY "build/test_qwen3tts_model/tiny.gguf"
#define VOICES "build/test_tts_qwen3tts/voices"

/* d floats v * ((i % 7) - 3); nan: every value a quiet NaN, by its bits (the build is -ffast-math). */
static void write_xvec(const char *id, int d, float v, int nan)
{
    char path[256];
    const uint32_t qnan = 0x7FC00000u;
    snprintf(path, sizeof(path), VOICES "/%s.xvec", id);
    FILE *f = fopen(path, "wb");
    for (int i = 0; f && i < d; i++) {
        float x = v * (float)((i % 7) - 3);
        if (nan)
            memcpy(&x, &qnan, sizeof(x));
        fwrite(&x, sizeof(x), 1, f);
    }
    if (f)
        fclose(f);
}

static int speak(pn_model *m, const pn_tts_opts *o, pn_tts_result *r, char *err, size_t cap)
{
    return pn_tts_synthesize(m, "hello", o, NULL, NULL, r, err, cap);
}

int main(void)
{
    char err[256];
    mkdir("build/test_tts_qwen3tts", 0755);
    mkdir(VOICES, 0755);
    setenv("PN_Q3T_VOICES", VOICES, 1);
    pn_load_opts lo = { .cpu_only = 1 };
    pn_model *m = pn_load_ex(TINY, &lo);
    if (!m) {
        fprintf(stderr, "test_tts_qwen3tts: cannot load %s (run tests/test_qwen3tts_model first)\n", TINY);
        return 1;
    }
    const int d = ((const pn_q3tts_model *)m->tts)->spk.dim;
    write_xvec("default", d, 0.01f, 0);
    write_xvec("narrator_2", d, -0.02f, 0);
    write_xvec("short", d - 1, 0.01f, 0);   /* wrong size: one float short */
    write_xvec("nan", d, 0.0f, 1);

    char **ids = NULL;
    size_t n = 0;
    CHECK(pn_tts_voices(m, &ids, &n) == 0, "pn_tts_voices refused a Qwen3-TTS model");
    CHECK(n == 2 && strcmp(ids[0], "default") == 0 && strcmp(ids[1], "narrator_2") == 0,
          "voices listed: %zu (the short and NaN files must not be)", n);
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);

    pn_tts_result r1, r2, r3;
    pn_tts_opts o = { .seed = 7 };
    CHECK(speak(m, &o, &r1, err, sizeof(err)) == 0, "default voice: %s", err);
    CHECK(r1.rate == 24000 && r1.n > 0 && r1.chunks == 1, "default voice: rate %d, %zu samples, %d chunks", r1.rate,
          r1.n, r1.chunks);
    CHECK(speak(m, &o, &r2, err, sizeof(err)) == 0 && r2.n == r1.n &&
              check_max_abs_diff(r1.pcm, r2.pcm, r1.n) == 0.0,
          "same seed gave different audio");
    o.voice = "narrator_2";
    CHECK(speak(m, &o, &r3, err, sizeof(err)) == 0 && r3.n > 0, "named voice: %s", err);
    pn_tts_result_free(&r1);
    pn_tts_result_free(&r2);
    pn_tts_result_free(&r3);

    static const struct { const char *voice; const void *data; size_t len; const char *why; } bad[] = {
        { NULL, "RIFF", 4, "consent" },
        { "default,narrator_2", NULL, 0, "mix" },
        { "nobody", NULL, 0, "no voice" },
        { "../voices/default", NULL, 0, "bad voice id" },
        { "short", NULL, 0, "floats" },
        { "nan", NULL, 0, "finite" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        pn_tts_result r;
        pn_tts_opts b = { .seed = 7, .voice = bad[i].voice, .voice_data = bad[i].data, .voice_len = bad[i].len };
        err[0] = '\0';
        int rc = speak(m, &b, &r, err, sizeof(err));
        CHECK(rc == -1 && strstr(err, bad[i].why), "case %zu (%s) not refused: rc %d, \"%s\"", i,
              bad[i].voice ? bad[i].voice : "voice file", rc, err);
        if (rc == 0)
            pn_tts_result_free(&r);
    }
    pn_model_free(m);
    return check_report("test_tts_qwen3tts");
}
