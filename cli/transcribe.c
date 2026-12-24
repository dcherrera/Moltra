/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   transcribe.c
 * @brief  `moltra transcribe --model <gguf|.ingot> --audio x.wav [--language L] [--context C] [--raw] [--stream]`:
 *         one WAV through a speech-recognition model; the transcript on stdout, timings on stderr.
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

int pn_transcribe_main(int argc, char **argv)
{
    const char *model_path = NULL, *audio = NULL;
    pn_asr_opts o = { NULL, NULL, 0, 0 };
    int stream = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (strcmp(a, "--model") == 0 && v)
            model_path = argv[++i];
        else if (strcmp(a, "--audio") == 0 && v)
            audio = argv[++i];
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
    if (!model_path || !audio) {
        fprintf(stderr, "usage: moltra transcribe --model <gguf|.ingot> --audio x.wav [--language L] [--context C]\n"
                        "                         [--max-tokens N] [--raw] [--stream]\n");
        return 2;
    }
    size_t nb = 0, n = 0;
    int rate = 0, rc = 1;
    unsigned char *bytes = read_file(audio, &nb);
    float *pcm = NULL;
    int wrc = bytes ? pn_audio_wav_decode(bytes, nb, &pcm, &n, &rate) : -1;
    free(bytes);
    if (wrc != 0) {
        fprintf(stderr, "moltra transcribe: cannot read %s as WAV\n", audio);
        return 1;
    }
    char err[256];
    pn_open_opts oo = { "cpu", 0, NULL, NULL, NULL };
    pn_model *m = pn_open(model_path, &oo, err, sizeof(err));
    pn_state *st = m ? pn_state_new(m) : NULL;
    pn_asr_result r;
    if (!st) {
        fprintf(stderr, "moltra transcribe: %s\n", m ? "cannot make a state" : err);
    } else if (pn_asr_transcribe(m, st, pcm, n, rate, &o, stream ? print_piece : NULL, NULL, &r) == 0) {
        if (stream)
            putchar('\n');
        else
            printf("%s\n", r.text);
        fprintf(stderr, "language %s%s, %d tokens, audio %.2f s: encode %.3f s, prefill %.3f s, decode %.3f s, RTF %.3f\n",
                r.language[0] ? r.language : "-", r.no_speech ? " (no speech)" : "", r.n_tokens, r.audio_s, r.encode_s,
                r.prefill_s, r.decode_s, (r.encode_s + r.prefill_s + r.decode_s) / (r.audio_s > 0 ? r.audio_s : 1));
        pn_asr_result_free(&r);
        rc = 0;
    }
    pn_state_free(st);
    pn_model_free(m);
    free(pcm);
    return rc;
}
