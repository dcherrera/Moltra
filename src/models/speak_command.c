/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speak_command.c
 * @brief  `moltra speak --model <gguf|.ingot> [--voice V] (--text T | --file F) --out x.wav`:
 *         the narration driver end to end (Kokoro on the CPU; Qwen3-TTS on a die when one is free, voices
 *         from its voices dir); the output format comes from the --out
 *         extension (.wav .flac .mp3 .pcm) or --format. Prints chunks, audio seconds and RTF.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "speak_command.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "../audio/audio_encode.h"
#include "tts.h"

static void usage(void)
{
    fprintf(stderr,
            "usage: moltra speak --model <gguf|.ingot> (--text T | --file F) --out <x.wav|flac|mp3|pcm>\n"
            "         [--voice af_heart] [--speed 1.0] [--seed N] [--lang en-us|en-gb] [--format F]\n"
            "         [--pause-sentence MS] [--pause-paragraph MS] [--raw-text] [--list-voices]\n");
}

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    long n;

    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)n + 1)) != NULL) {
        if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
            free(buf);
            buf = NULL;
        } else {
            buf[n] = 0;
        }
    }
    fclose(f);
    return buf;
}

static int format_of(const char *out, const char *name, pn_audio_fmt *fmt)
{
    const char *dot = strrchr(out, '.');

    if (name)
        return pn_audio_fmt_parse(name, fmt);
    return pn_audio_fmt_parse(dot ? dot + 1 : "wav", fmt);
}

int pn_speak_main(int argc, char **argv)
{
    const char *model = NULL, *text = NULL, *file = NULL, *out = NULL, *fmt_name = NULL;
    pn_tts_opts o = { 0 };
    pn_tts_result r;
    pn_audio_fmt fmt;
    pn_bytes bytes = { 0 };
    char err[512] = "", *owned = NULL;
    int list = 0, rc;
    pn_model *m;
    FILE *f;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--list-voices") == 0) {
            list = 1;
            continue;
        }
        if (strcmp(a, "--raw-text") == 0) {
            o.normalize_text = PN_TTS_NORM_OFF;
            continue;
        }
        if (!v) {
            usage();
            return 2;
        }
        if (strcmp(a, "--model") == 0)
            model = v;
        else if (strcmp(a, "--text") == 0)
            text = v;
        else if (strcmp(a, "--file") == 0)
            file = v;
        else if (strcmp(a, "--out") == 0)
            out = v;
        else if (strcmp(a, "--voice") == 0)
            o.voice = v;
        else if (strcmp(a, "--speed") == 0)
            o.speed = strtof(v, NULL);
        else if (strcmp(a, "--seed") == 0)
            o.seed = strtoull(v, NULL, 10);
        else if (strcmp(a, "--lang") == 0)
            o.lang = v;
        else if (strcmp(a, "--format") == 0)
            fmt_name = v;
        else if (strcmp(a, "--pause-sentence") == 0)
            o.pause_sentence_ms = atoi(v);
        else if (strcmp(a, "--pause-paragraph") == 0)
            o.pause_paragraph_ms = atoi(v);
        else {
            usage();
            return 2;
        }
        i++;
    }
    if (!model || (!list && ((!text && !file) || !out))) {
        usage();
        return 2;
    }
    if (!list && format_of(out, fmt_name, &fmt) != 0) {
        fprintf(stderr, "speak: unknown audio format for %s\n", out);
        return 2;
    }
    if (file && !(text = owned = read_file(file))) {
        fprintf(stderr, "speak: cannot read %s\n", file);
        return 1;
    }
    if (!(m = pn_load(model))) {
        fprintf(stderr, "speak: cannot load %s\n", model);
        free(owned);
        return 1;
    }
    if (list) {
        char **ids;
        size_t n;
        rc = pn_tts_voices(m, &ids, &n);
        for (size_t i = 0; rc == 0 && i < n; i++) {
            printf("%s\n", ids[i]);
            free(ids[i]);
        }
        if (rc == 0)
            free(ids);
        else
            fprintf(stderr, "speak: %s is not a speech model\n", model);
        pn_model_free(m);
        return rc != 0;
    }
    rc = pn_tts_synthesize(m, text, &o, NULL, NULL, &r, err, sizeof(err));
    free(owned);
    if (rc != 0) {
        fprintf(stderr, "speak: %s\n", err);
        pn_model_free(m);
        return 1;
    }
    rc = pn_audio_encode(r.pcm, r.n, 1, r.rate, fmt, NULL, &bytes);
    if (rc == 0 && (f = fopen(out, "wb")) != NULL) {
        rc = fwrite(bytes.data, 1, bytes.len, f) == bytes.len ? 0 : -1;
        rc |= fclose(f);
    } else if (rc == 0) {
        rc = -1;
    }
    if (rc != 0)
        fprintf(stderr, "speak: cannot write %s\n", out);
    else
        printf("speak: %s: %d chunks, %.2f s audio, text %.3f s, synth %.3f s, RTF %.3f, oov %d\n", out, r.chunks,
               r.audio_s, r.text_s, r.synth_s, r.audio_s > 0 ? r.synth_s / r.audio_s : 0.0, r.oov_words);
    pn_bytes_free(&bytes);
    pn_tts_result_free(&r);
    pn_model_free(m);
    return rc != 0;
}
