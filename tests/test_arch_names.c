/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_arch_names.c
 * @brief  pn_model_status_get names every architecture by its own name (the enum and the name table cannot slip
 *         against each other), and the models whose decoder runs as qwen3 by their attachment: "qwen3asr",
 *         "qwen3tts"; pn_model_caps says speech for Kokoro and Qwen3-TTS, transcription for speech recognition, chat
 *         otherwise.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"

static int failures;

static void *tts_attach;   /* set: the model carries a Qwen3-TTS attachment */

static const char *status_arch(pn_arch arch, void *asr)
{
    static pn_model m;
    pn_model_status st;
    memset(&m, 0, sizeof(m));
    m.config.arch = arch;
    m.asr = asr;
    m.tts = tts_attach;
    return pn_model_status_get(&m, &st) == 0 ? st.arch : "(error)";
}

static void expect(pn_arch arch, void *asr, const char *want)
{
    const char *got = status_arch(arch, asr);
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL arch %d: \"%s\", want \"%s\"\n", (int)arch, got, want);
        failures++;
    }
}

/* pn_model_caps on the same kind of bare model (no file: no embedding pooling, so a text model is chat). */
static void expect_caps(pn_arch arch, void *asr, unsigned want)
{
    static pn_model m;
    memset(&m, 0, sizeof(m));
    m.config.arch = arch;
    m.asr = asr;
    m.tts = tts_attach;
    unsigned got = pn_model_caps(&m);
    if (got != want) {
        fprintf(stderr, "FAIL caps of arch %d: %u, want %u\n", (int)arch, got, want);
        failures++;
    }
}

int main(void)
{
    static int asr_model, tts_model;
    expect(PN_ARCH_LLAMA, NULL, "llama");
    expect(PN_ARCH_QWEN3, NULL, "qwen3");
    expect(PN_ARCH_INKLING2, NULL, "inkling2");
    expect(PN_ARCH_QWEN3_ASR, NULL, "qwen3asr");
    expect(PN_ARCH_KOKORO, NULL, "kokoro");
    expect(PN_ARCH_ZIMAGE, NULL, "zimage");
    expect(PN_ARCH_UNKNOWN, NULL, "unknown");
    expect(PN_ARCH_QWEN3, &asr_model, "qwen3asr");
    expect(PN_ARCH_QWEN3_TTS, NULL, "qwen3tts");
    tts_attach = &tts_model;
    expect(PN_ARCH_QWEN3, NULL, "qwen3tts");   /* the talker runs as qwen3 */
    expect_caps(PN_ARCH_QWEN3, NULL, PN_CAP_SPEECH);
    tts_attach = NULL;
    expect_caps(PN_ARCH_KOKORO, NULL, PN_CAP_SPEECH);
    expect_caps(PN_ARCH_QWEN3, &asr_model, PN_CAP_TRANSCRIBE);
    expect_caps(PN_ARCH_QWEN3, NULL, PN_CAP_CHAT);
    printf("test_arch_names: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
