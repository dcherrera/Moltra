/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_tts_model.c
 * @brief  The public narration calls on a pn_load model: a GGUF of architecture "kokoro" goes
 *         to the speech loader (whose reason reaches the load refusal), a non-speech model is
 *         refused by pn_tts_synthesize / pn_tts_voices / pn_synthesize. With PN_KOKORO_GGUF set
 *         (the real model; run by hand through the load guard) it also loads, lists the 54
 *         presets, narrates one sentence, and refuses token generation.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/load_guard.h"
#include "../src/formats/gguf_kv_write.h"
#include "audio_check.h"

#define GGUF_PATH "build/tests-out/tts_model_empty.gguf"

/* A kokoro-architecture GGUF with no tensors: the speech loader must refuse it. */
static int write_empty_kokoro(void)
{
    ft_gguf_kv_buffer kv = { 0 };
    int rc;

    mkdir("build", 0755);
    mkdir("build/tests-out", 0755);
    ft_gguf_kv_add_string(&kv, "general.architecture", "kokoro");
    rc = kv.failed ? -1 : ft_gguf_write_file(GGUF_PATH, kv.bytes, kv.used, kv.count, NULL, 0, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

static void not_speech(void)
{
    pn_tts_result r;
    char err[128] = "", **ids = (char **)1;
    size_t n = 7;
    float *pcm = NULL;
    int rate = 0;

    CHECK(pn_tts_synthesize(NULL, "Hello.", NULL, NULL, NULL, &r, err, sizeof(err)) == -1, "NULL model refused");
    CHECK(strstr(err, "not a speech model") != NULL, "reason: %s", err);
    CHECK(r.pcm == NULL && r.n == 0, "result zeroed on refusal");
    CHECK(pn_tts_voices(NULL, &ids, &n) == -1 && ids == NULL && n == 0, "voices refused on a non-speech model");
    CHECK(pn_synthesize(NULL, NULL, "Hello.", &pcm, &rate) == -1, "pn_synthesize refused");
}

static void routed_to_speech_loader(void)
{
    pn_model *m;

    CHECK(write_empty_kokoro() == 0, "wrote %s", GGUF_PATH);
    m = pn_load(GGUF_PATH);
    CHECK(m == NULL, "an empty kokoro GGUF does not load");
    /* The speech loader's own reason (not the llama fallback's): the routing is by architecture. */
    CHECK(strstr(pn_load_refusal_last(), "tts_model_empty.gguf not loaded") != NULL &&
          strstr(pn_load_refusal_last(), "phoneme vocabulary") != NULL, "refusal: %s", pn_load_refusal_last());
    pn_model_free(m);
}

static void real_model(const char *path)
{
    pn_tts_opts o = { .voice = "af_heart", .seed = 7 };
    pn_tts_result r;
    pn_model *m = pn_load(path);
    char err[256] = "", **ids = NULL;
    size_t n = 0;
    float *pcm = NULL;
    int rate = 0, got;

    CHECK(m != NULL, "loaded %s (%s)", path, pn_load_refusal_last());
    if (!m)
        return;
    CHECK(pn_model_caps(m) == PN_CAP_SPEECH, "capabilities %u = speech", pn_model_caps(m));
    CHECK(pn_tts_voices(m, &ids, &n) == 0 && n == 54, "54 presets (%zu)", n);
    CHECK(n > 0 && strcmp(ids[0], "af_alloy") == 0, "first preset %s", n ? ids[0] : "-");
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);
    CHECK(pn_tts_synthesize(m, "Hello there.", &o, NULL, NULL, &r, err, sizeof(err)) == 0, "narrated: %s", err);
    CHECK(r.rate == 24000 && r.n > 24000 / 2 && r.chunks == 1, "audio %zu samples at %d, %d chunk(s)", r.n, r.rate,
          r.chunks);
    {   /* the loaded row's live speed: noted by the request that just ran */
        pn_model_status st;
        double audio_s = (double)r.n / r.rate;

        CHECK(pn_model_status_get(m, &st) == 0 && st.rtf_last > 0 && st.rtf_p50 == st.rtf_last &&
                  st.audio_s_total > audio_s - 1e-6 && st.audio_s_total < audio_s + 1e-6,
              "status: rtf %.3f over %.2f s of audio", st.rtf_last, st.audio_s_total);
    }
    pn_tts_result_free(&r);
    got = pn_synthesize(m, NULL, "Hello there.", &pcm, &rate);
    CHECK(got > 24000 / 2 && rate == 24000 && pcm != NULL, "pn_synthesize %d samples", got);
    free(pcm);
    pn_model_free(m);
}

int main(void)
{
    const char *real = getenv("PN_KOKORO_GGUF");

    not_speech();
    routed_to_speech_loader();
    if (real && *real)
        real_model(real);
    else
        printf("skip: PN_KOKORO_GGUF not set (real-model checks)\n");
    return check_report("test_tts_model");
}
