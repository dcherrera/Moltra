/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_stream_bench.c
 * @brief  What a live dictation costs on a real model: pn_asr_stream_* over each clip of a list, pushed in fixed
 *         pieces, and over all the clips back to back as one long dictation (until the longest pass).
 *
 *   asr_stream_bench --model M --list L [--piece S (0.5)] [--interval S (2)] [--ctx N]
 *       L: "<id>\t<WAV path>[\t...]" lines. One load. Per clip: "C <id> <audio_s> <updates> <live text> | <finish
 *       text>" (escaped). For every update of the long run: "U <audio_s> <decode_ms>". Then a summary: re-decode
 *       time p50 / max per audio-length band, the share of updates under interval_s (the stream keeps up), and how
 *       many live texts still carry the prompt tags (<asr_text>, "language ") — 0 when the prefix path parses.
 * Not in the suite (a real model; ONE die or the CPU).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/audio/resample.h"
#include "../src/core/engine.h"

#define BANDS 5
static const double k_band_top[BANDS] = { 10, 30, 60, 120, 1e9 };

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

static void print_escaped(const char *s)
{
    for (; s && *s; s++)
        if (*s == '\n')
            fputs("\\n", stdout);
        else if (*s == '\t')
            fputs("\\t", stdout);
        else
            putchar(*s);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* 16 kHz samples of one WAV (caller frees), or NULL. */
static float *load_16k(const char *path, size_t *n)
{
    size_t bytes = 0, m = 0;
    unsigned char *b = read_file(path, &bytes);
    float *pcm = NULL, *out = NULL;
    int rate = 0;
    if (b && pn_audio_wav_decode(b, bytes, &pcm, &m, &rate) == 0)
        pn_resample(pcm, m, rate, 16000, &out, n);
    free(b);
    free(pcm);
    return out;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *list = NULL;
    double piece_s = 0.5, interval = 2.0;
    int ctx = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--model"))
            model = argv[i + 1];
        else if (!strcmp(argv[i], "--list"))
            list = argv[i + 1];
        else if (!strcmp(argv[i], "--piece"))
            piece_s = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--interval"))
            interval = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx"))
            ctx = atoi(argv[i + 1]);
    }
    if (!model || !list || piece_s <= 0) {
        fprintf(stderr, "usage: asr_stream_bench --model M --list L [--piece S] [--interval S] [--ctx N]\n");
        return 2;
    }
    char err[256];
    pn_open_opts oo = { NULL, 0, NULL, NULL, NULL, ctx };
    pn_model *m = pn_open(model, &oo, err, sizeof err);
    pn_state *st = m ? pn_state_new(m) : NULL;
    FILE *lf = fopen(list, "r");
    if (!m || !st || !lf) {
        fprintf(stderr, "asr_stream_bench: %s\n", !m ? err : !st ? "no state" : "cannot read the list");
        return 1;
    }
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, interval, 0 };
    size_t piece = (size_t)(piece_s * 16000), all_n = 0, all_cap = 0;
    float *all = NULL;
    char line[4096];
    int tagged = 0, clips = 0;
    while (fgets(line, sizeof line, lf)) {
        char *id = strtok(line, "\t\r\n"), *path = strtok(NULL, "\t\r\n");
        size_t n = 0;
        float *x = id && path ? load_16k(path, &n) : NULL;
        if (!x)
            continue;
        if (all_n + n > all_cap) {
            all_cap = (all_n + n) * 2;
            all = realloc(all, all_cap * sizeof(float));
        }
        memcpy(all + all_n, x, n * sizeof(float));
        all_n += n;
        pn_asr_stream *s = pn_asr_stream_open(m, st, 16000, NULL, &so, err, sizeof err);
        int updates = 0;
        for (size_t at = 0; s && at < n; at += piece) {
            int u = pn_asr_stream_push(s, x + at, n - at < piece ? n - at : piece);
            updates += u > 0 ? u : 0;
        }
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        pn_asr_result fin;
        int f = s ? pn_asr_stream_finish(s, &fin) : -1;
        printf("C %s %.2f %d ", id, (double)n / 16000, updates);
        print_escaped(info.text);
        printf(" | ");
        print_escaped(f == 0 ? fin.text : "(finish failed)");
        putchar('\n');
        tagged += info.text && (strstr(info.text, "<asr_text>") || strncmp(info.text, "language ", 9) == 0);
        clips++;
        if (f == 0)
            pn_asr_result_free(&fin);
        pn_asr_stream_close(s);
        free(x);
    }
    fclose(lf);

    /* one long dictation: every clip back to back */
    double *ms[BANDS] = { 0 };
    int nb[BANDS] = { 0 }, total = 0, under = 0;
    for (int b = 0; b < BANDS; b++)
        ms[b] = malloc(4096 * sizeof(double));
    pn_asr_stream *s = pn_asr_stream_open(m, st, 16000, NULL, &so, err, sizeof err);
    for (size_t at = 0; s && at < all_n; at += piece) {
        int u = pn_asr_stream_push(s, all + at, all_n - at < piece ? all_n - at : piece);
        if (u == -2)
            break;
        if (u <= 0)
            continue;
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        printf("U %.2f %.1f\n", info.audio_s, info.decode_ms);
        int b = 0;
        while (info.audio_s >= k_band_top[b])
            b++;
        if (nb[b] < 4096)
            ms[b][nb[b]++] = info.decode_ms / u;
        total += u;
        under += info.decode_ms / u < interval * 1000;
    }
    pn_asr_stream_close(s);
    printf("clips %d, live texts with prompt tags %d\n", clips, tagged);
    for (int b = 0; b < BANDS; b++) {
        if (!nb[b])
            continue;
        qsort(ms[b], (size_t)nb[b], sizeof(double), cmp_double);
        printf("audio < %.0f s: %d updates, re-decode p50 %.0f ms, max %.0f ms\n", k_band_top[b], nb[b],
               ms[b][nb[b] / 2], ms[b][nb[b] - 1]);
    }
    printf("long dictation: %.1f s of audio, %d updates, %d under the %.1f s interval\n", (double)all_n / 16000,
           total, under, interval);
    for (int b = 0; b < BANDS; b++)
        free(ms[b]);
    free(all);
    pn_state_free(st);
    pn_model_free(m);
    return 0;
}
