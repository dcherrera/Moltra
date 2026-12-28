/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_asr_check.c
 * @brief  Qwen3-TTS G1a intelligibility: transcribe each <dir>/NNN.wav with Qwen3-ASR and print the transcript and
 *         its word error rate against line NNN of the text file (case, punctuation and spacing ignored), one total
 *         per dir. Run on our renders and the reference's: the two WERs say whether both speak the words.
 *
 *           qwen3tts_asr_check <asr.gguf|.ingot> <lines.txt> <dir>...
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/audio/wav.h"
#include "../src/core/load_guard.h"

#define MAX_LINES 64
#define MAX_WORDS 256

static void *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    void *buf = NULL;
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

/* Lower-case words (letters, digits, in-word apostrophes) of s into w[] (pointers into s). */
static int words(char *s, char **w, int cap)
{
    int n = 0;
    char *o = s;
    for (char *p = s;; p++) {
        int keep = *p && (isalnum((unsigned char)*p) || (*p == '\'' && o > s && o[-1] != ' '));
        if (keep)
            *o++ = (char)tolower((unsigned char)*p);
        else if (o > s && o[-1] != ' ')
            *o++ = ' ';
        if (!*p)
            break;
    }
    *o = 0;
    for (char *t = strtok(s, " "); t && n < cap; t = strtok(NULL, " "))
        w[n++] = t;
    return n;
}

/* Word-level edit distance of hyp against ref. */
static int edits(char **r, int nr, char **h, int nh)
{
    static int d[MAX_WORDS + 1][MAX_WORDS + 1];
    for (int i = 0; i <= nr; i++)
        d[i][0] = i;
    for (int j = 0; j <= nh; j++)
        d[0][j] = j;
    for (int i = 1; i <= nr; i++)
        for (int j = 1; j <= nh; j++) {
            int sub = d[i - 1][j - 1] + (strcmp(r[i - 1], h[j - 1]) != 0);
            int del = d[i - 1][j] + 1, ins = d[i][j - 1] + 1;
            d[i][j] = sub < del ? (sub < ins ? sub : ins) : (del < ins ? del : ins);
        }
    return d[nr][nh];
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: qwen3tts_asr_check <asr.gguf|.ingot> <lines.txt> <dir>...\n");
        return 2;
    }
    char lines[MAX_LINES][2048];
    int n_lines = 0;
    FILE *lf = fopen(argv[2], "r");
    while (lf && n_lines < MAX_LINES && fgets(lines[n_lines], sizeof(lines[0]), lf)) {
        lines[n_lines][strcspn(lines[n_lines], "\r\n")] = 0;
        if (lines[n_lines][0])
            n_lines++;
    }
    if (lf)
        fclose(lf);
    pn_model *m = pn_load(argv[1]);
    pn_state *st = m ? pn_state_new(m) : NULL;
    if (!st) {
        fprintf(stderr, "ASR model did not load: %s\n", pn_load_refusal_last());
        return 1;
    }
    int bad = 0;
    for (int a = 3; a < argc; a++) {
        int tot_ref = 0, tot_err = 0;
        printf("== %s\n", argv[a]);
        for (int i = 0; i < n_lines; i++) {
            char path[1024], ref[2048], *rw[MAX_WORDS], *hw[MAX_WORDS];
            snprintf(path, sizeof(path), "%s/%03d.wav", argv[a], i + 1);
            size_t nb = 0, n = 0;
            void *bytes = slurp(path, &nb);
            float *pcm = NULL;
            int rate = 0;
            if (!bytes || pn_wav_decode(bytes, nb, &pcm, &n, &rate) != 0) {
                free(bytes);
                continue;
            }
            char *text = pn_transcribe(m, st, pcm, (int)n, rate);
            if (!text) {
                printf("%03d: transcribe failed\n", i + 1);
                bad++;
            } else {
                printf("%03d: %s\n", i + 1, text);
                snprintf(ref, sizeof(ref), "%s", lines[i]);
                int nr = words(ref, rw, MAX_WORDS), nh = words(text, hw, MAX_WORDS), e = edits(rw, nr, hw, nh);
                printf("     WER %.1f%% (%d edits / %d words)\n", nr ? 100.0 * e / nr : 0.0, e, nr);
                tot_ref += nr;
                tot_err += e;
            }
            free(text);
            free(pcm);
            free(bytes);
        }
        printf("   total WER %.1f%% (%d / %d)\n", tot_ref ? 100.0 * tot_err / tot_ref : 0.0, tot_err, tot_ref);
    }
    pn_state_free(st);
    pn_model_free(m);
    return bad ? 1 : 0;
}
