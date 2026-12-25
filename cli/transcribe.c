/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   transcribe.c
 * @brief  `moltra transcribe --model <gguf|.ingot> (--audio x.wav | --batch list.tsv) [--language L] [--context C]
 *         [--profile P] [--ctx N] [--raw] [--stream]`: WAVs through a speech-recognition model; the transcript
 *         on stdout, timings on stderr. --profile picks the load profile (default cpu; cpu-q8 = Q8_0 weights;
 *         mac-q8 is refused); --ctx N caps the context to N rows (audio is then cut into passes that fit).
 *         --batch reads "id<TAB>wav" lines and prints "id<TAB>transcript" lines, with one model load for all.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/moltra.h"

static int print_piece(const char *piece, void *user)
{
    (void)user;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

static unsigned char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = NULL;
    long len = f && fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (len >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)len + 1)) != NULL &&
        fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        buf = NULL;
    }
    if (f)
        fclose(f);
    *n = buf ? (size_t)len : 0;
    return buf;
}

/* One WAV through the model: the transcript (after "id\t" in batch mode, one line) on stdout, timings on stderr. */
static int transcribe_one(pn_model *m, pn_state *st, const char *audio, const pn_asr_opts *o, int stream,
                          const char *id)
{
    size_t nb = 0, n = 0;
    int rate = 0;
    unsigned char *bytes = read_file(audio, &nb);
    float *pcm = NULL;
    int wrc = bytes ? pn_audio_wav_decode(bytes, nb, &pcm, &n, &rate) : -1;
    free(bytes);
    if (wrc != 0) {
        fprintf(stderr, "moltra transcribe: cannot read %s as WAV\n", audio);
        return 1;
    }
    pn_asr_result r;
    int rc = pn_asr_transcribe(m, st, pcm, n, rate, o, stream && !id ? print_piece : NULL, NULL, &r);
    free(pcm);
    if (rc != 0) {
        fprintf(stderr, "moltra transcribe: %s failed\n", audio);
        return 1;
    }
    if (id) {
        for (char *c = r.text; *c; c++)
            if (*c == '\t' || *c == '\n' || *c == '\r')
                *c = ' ';   /* one row per clip */
        printf("%s\t%s\n", id, r.text);
        fflush(stdout);
    } else if (stream) {
        putchar('\n');
    } else {
        printf("%s\n", r.text);
    }
    fprintf(stderr, "%s%slanguage %s%s, %d tokens, audio %.2f s: encode %.3f s, prefill %.3f s, decode %.3f s, RTF %.3f\n",
            id ? id : "", id ? ": " : "", r.language[0] ? r.language : "-", r.no_speech ? " (no speech)" : "",
            r.n_tokens, r.audio_s, r.encode_s, r.prefill_s, r.decode_s,
            (r.encode_s + r.prefill_s + r.decode_s) / (r.audio_s > 0 ? r.audio_s : 1));
    pn_asr_result_free(&r);
    return 0;
}

/* --batch: "id<TAB>wav" lines, one model load for all; a clip that fails is reported and skipped. */
static int transcribe_batch(pn_model *m, pn_state *st, const char *list, const pn_asr_opts *o)
{
    FILE *f = fopen(list, "r");
    if (!f) {
        fprintf(stderr, "moltra transcribe: cannot open %s\n", list);
        return 1;
    }
    char line[8192];
    int failed = 0;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *tab = strchr(line, '\t');
        if (!tab || tab == line || !tab[1])
            continue;
        *tab = 0;
        failed += transcribe_one(m, st, tab + 1, o, 0, line);
    }
    fclose(f);
    return failed ? 1 : 0;
}

int pn_transcribe_main(int argc, char **argv)
{
    const char *model_path = NULL, *audio = NULL, *batch = NULL, *profile = "cpu";
    int ctx_cap = 0;
    pn_asr_opts o = { NULL, NULL, 0, 0 };
    int stream = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--model") == 0 && v)
            model_path = argv[++i];
        else if (strcmp(a, "--audio") == 0 && v)
            audio = argv[++i];
        else if (strcmp(a, "--batch") == 0 && v)
            batch = argv[++i];
        else if (strcmp(a, "--profile") == 0 && v)
            profile = argv[++i];
        else if (strcmp(a, "--ctx") == 0 && v)
            ctx_cap = atoi(argv[++i]);
        else if (strcmp(a, "--language") == 0 && v)
            o.language = argv[++i];
        else if (strcmp(a, "--context") == 0 && v)
            o.context = argv[++i];
        else if (strcmp(a, "--max-tokens") == 0 && v)
            o.max_new_tokens = atoi(argv[++i]);
        else if (strcmp(a, "--raw") == 0)
            o.no_repetition_fix = 1;
        else if (strcmp(a, "--stream") == 0)
            stream = 1;
        else
            model_path = NULL, i = argc;
    }
    if (!model_path || !audio == !batch) {
        fprintf(stderr, "usage: moltra transcribe --model <gguf|.ingot> (--audio x.wav | --batch list.tsv) [--language L]\n"
                        "                         [--context C] [--max-tokens N] [--profile P] [--ctx N] [--raw]\n"
                        "                         [--stream]\n");
        return 2;
    }
    char err[256];
    pn_open_opts oo = { profile, 0, NULL, NULL, NULL, ctx_cap };
    pn_model *m = pn_open(model_path, &oo, err, sizeof(err));
    pn_state *st = m ? pn_state_new(m) : NULL;
    int rc = 1;
    if (!st)
        fprintf(stderr, "moltra transcribe: %s\n", m ? "cannot make a state" : err);
    else
        rc = batch ? transcribe_batch(m, st, batch, &o) : transcribe_one(m, st, audio, &o, stream, NULL);
    pn_state_free(st);
    pn_model_free(m);
    return rc;
}
