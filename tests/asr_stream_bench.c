/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_stream_bench.c
 * @brief  What a live dictation costs on a real model: pn_asr_stream_* over each clip of a list, pushed in fixed
 *         pieces, and over all the clips back to back as one long dictation (until the longest pass).
 *
 *   asr_stream_bench --model M --list L [--piece S (0.5)] [--interval S (2)] [--ctx N] [--tail S (0)]
 *       [--live F] [--finish F] [--clips-only] [--pair | --gang N]
 *       L: "<id>\t<WAV path>[\t<reference>]" lines (a relative path is the list's directory's). One load. Each clip
 *       is pushed, then S seconds of zeros (the quiet a dictation ends on). Per clip: "C <id> <audio_s> <updates>
 *       <live text> | <finish text>" (escaped); with --live / --finish a JSONL row {id, ref, hyp} of each for asr_wer,
 *       and at the end how many clips the finish text equals the live text. For every update of the long run: "U <audio_s> <decode_ms>". Then a summary: re-decode
 *       time p50 / max per audio-length band, the share of updates under interval_s (the stream keeps up), and how
 *       many live texts still carry the prompt tags (<asr_text>, "language ") — 0 when the prefix path parses.
 *       --pair: the clips two at a time, each on its own state (two KV sets on a die), their pushes in turns (two
 *       dictations at once); the rows are the same shape, in list order. --gang N: the clips N at a time, each on
 *       its own state and thread, every stream call in a pass round of one gang (the serve's path, asr_gang.h): their
 *       decoder rows run stacked on a die; the rows in list order, then the rounds and the largest stacked call.
 * PN_BENCH_PROFILE=1 (a CUDA build): the profiler runs from after the load to the end (for nvprof
 * --profile-from-start off). Not in the suite (a real model; ONE die or the CPU).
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
#include "../src/models/llama.h"
#include "../src/serve/asr_gang.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif

#include <pthread.h>

#define BANDS 5
#define GANG_MAX 16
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

/* One clip of the list, as streamed. */
typedef struct {
    char *id, *ref;
    float *x;
    size_t n;
    pn_asr_stream *s;
    int updates;
} clip;

typedef struct {
    clip *c;
    pn_model *m;
    pn_state *st;
    const pn_asr_stream_opts *so;
    size_t piece;
    asr_gang *gang;
    char *live, *fin;   /* the last live text and the finish (owned; fin NULL: the finish failed) */
} gang_clip;

static pthread_mutex_t g_model_lock = PTHREAD_MUTEX_INITIALIZER;

static void take(pthread_mutex_t *l)
{
    pthread_mutex_lock(l);
}

static void give(pthread_mutex_t *l)
{
    pthread_mutex_unlock(l);
}

/* One clip streamed on its own thread, every stream call inside a round of the gang. */
static void *gang_run(void *arg)
{
    gang_clip *g = arg;
    clip *c = g->c;
    char err[256];
    asr_gang_enter(g->gang);
    c->s = pn_asr_stream_open(g->m, g->st, 16000, NULL, g->so, err, sizeof err);
    asr_gang_leave(g->gang);
    for (size_t at = 0; c->s && at < c->n; at += g->piece) {
        asr_gang_enter(g->gang);
        int u = pn_asr_stream_push(c->s, c->x + at, c->n - at < g->piece ? c->n - at : g->piece);
        asr_gang_leave(g->gang);
        c->updates += u > 0 ? u : 0;
    }
    pn_asr_stream_info info;
    pn_asr_result fin;
    asr_gang_enter(g->gang);
    pn_asr_stream_get(c->s, &info);
    g->live = strdup(info.text ? info.text : "");
    int f = c->s ? pn_asr_stream_finish(c->s, &fin) : -1;
    asr_gang_leave(g->gang);
    g->fin = f == 0 ? strdup(fin.text ? fin.text : "") : NULL;
    if (f == 0)
        pn_asr_result_free(&fin);
    return NULL;
}

/* A JSON row {id, ref, hyp} (asr_wer's input). */
static void json_row(FILE *f, const char *id, const char *ref, const char *hyp)
{
    const char *k[3] = { "id", "ref", "hyp" }, *v[3] = { id, ref ? ref : "", hyp ? hyp : "" };
    fputc('{', f);
    for (int i = 0; i < 3; i++) {
        fprintf(f, "%s\"%s\":\"", i ? "," : "", k[i]);
        for (const unsigned char *c = (const unsigned char *)v[i]; *c; c++)
            if (*c == '"' || *c == '\\')
                fprintf(f, "\\%c", *c);
            else if (*c < 0x20)
                fprintf(f, "\\u%04x", *c);
            else
                fputc(*c, f);
        fputc('"', f);
    }
    fputs("}\n", f);
}

int main(int argc, char **argv)
{
    const char *model = NULL, *list = NULL, *live_path = NULL, *fin_path = NULL;
    double piece_s = 0.5, interval = 2.0, tail_s = 0;
    int ctx = 0, clips_only = 0, pair = 0, gang_n = 0;
    for (int i = 1; i < argc; i++) {
        clips_only |= !strcmp(argv[i], "--clips-only");
        pair |= !strcmp(argv[i], "--pair");
    }
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--clips-only") || !strcmp(argv[i], "--pair")) {
            i--;
            continue;
        }
        if (!strcmp(argv[i], "--tail"))
            tail_s = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--live"))
            live_path = argv[i + 1];
        else if (!strcmp(argv[i], "--finish"))
            fin_path = argv[i + 1];
        else if (!strcmp(argv[i], "--model"))
            model = argv[i + 1];
        else if (!strcmp(argv[i], "--list"))
            list = argv[i + 1];
        else if (!strcmp(argv[i], "--piece"))
            piece_s = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--interval"))
            interval = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx"))
            ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--gang"))
            gang_n = atoi(argv[i + 1]);
    }
    if (!model || !list || piece_s <= 0 || tail_s < 0 || gang_n < 0 || gang_n > GANG_MAX || (pair && gang_n)) {
        fprintf(stderr, "usage: asr_stream_bench --model M --list L [--piece S] [--interval S] [--ctx N] [--tail S]"
                        " [--live F] [--finish F] [--clips-only] [--pair | --gang N (2-%d)]\n", GANG_MAX);
        return 2;
    }
    FILE *lj = live_path ? fopen(live_path, "w") : NULL, *fj = fin_path ? fopen(fin_path, "w") : NULL;
    if ((live_path && !lj) || (fin_path && !fj)) {
        fprintf(stderr, "asr_stream_bench: cannot write the JSONL output\n");
        return 1;
    }
    char dir[2048] = ".";
    const char *slash = strrchr(list, '/');
    if (slash && (size_t)(slash - list) < sizeof dir)
        snprintf(dir, sizeof dir, "%.*s", (int)(slash - list), list);
    char err[256];
    pn_open_opts oo = { NULL, 0, NULL, NULL, NULL, ctx };
    pn_model *m = pn_open(model, &oo, err, sizeof err);
    pn_state *st = m ? pn_state_new(m) : NULL;
    FILE *lf = fopen(list, "r");
    if (!m || !st || !lf) {
        fprintf(stderr, "asr_stream_bench: %s\n", !m ? err : !st ? "no state" : "cannot read the list");
        return 1;
    }
    const char *prof = getenv("PN_BENCH_PROFILE");
#ifdef USE_CUDA
    if (prof && prof[0] == '1')
        fc_cuda_profiler(1);
#endif
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, interval, 0 };
    size_t piece = (size_t)(piece_s * 16000), all_n = 0, all_cap = 0;
    float *all = NULL;
    char line[4096];
    int tagged = 0, clips = 0, same = 0;
    size_t tail = (size_t)(tail_s * 16000);
    clip batch[GANG_MAX];
    int width = gang_n > 1 ? gang_n : pair ? 2 : 1, held = 0, eof = 0;
    pn_state *sts[GANG_MAX] = { st };
    for (int k = 1; k < width; k++)
        sts[k] = pn_state_new(m);
    asr_gang *gang = gang_n > 1 ? asr_gang_for(m, &g_model_lock, take, give) : NULL;
    if ((width > 1 && (!sts[width - 1] || pn_llama_kv_sets(m, width) != 0)) || (gang_n > 1 && !gang)) {
        fprintf(stderr, "asr_stream_bench: %s\n", gang_n > 1 && !gang ? "no gang on this model (PN_ASR_GANG=1 forces "
                                                                        "one)" : "no state per clip");
        return 1;
    }
    while (!eof || held > 0) {
        if (!eof && fgets(line, sizeof line, lf)) {
            char *id = strtok(line, "\t\r\n"), *path = strtok(NULL, "\t\r\n"), *ref = strtok(NULL, "\r\n");
            char full[4096];
            if (path && path[0] != '/')
                snprintf(full, sizeof full, "%s/%s", dir, path);
            size_t n = 0;
            float *x = id && path ? load_16k(path[0] == '/' ? path : full, &n) : NULL;
            float *g = x && tail ? realloc(x, (n + tail) * sizeof(float)) : x;
            if (!g) {
                free(x);
                continue;
            }
            x = g;
            memset(x + n, 0, tail * sizeof(float));
            n += tail;
            if (all_n + n > all_cap) {
                all_cap = (all_n + n) * 2;
                all = realloc(all, all_cap * sizeof(float));
            }
            memcpy(all + all_n, x, n * sizeof(float));
            all_n += n;
            batch[held++] = (clip){ strdup(id), strdup(ref ? ref : ""), x, n, NULL, 0 };
            if (held < width)
                continue;
        } else {
            eof = 1;
            if (held == 0)
                break;
        }
        if (gang) {   /* each clip on its own thread, in rounds */
            gang_clip gc[GANG_MAX];
            pthread_t th[GANG_MAX];
            int started[GANG_MAX];
            for (int k = 0; k < held; k++) {
                gc[k] = (gang_clip){ &batch[k], m, sts[k], &so, piece, gang, NULL, NULL };
                started[k] = pthread_create(&th[k], NULL, gang_run, &gc[k]) == 0;
            }
            for (int k = 0; k < held; k++) {
                if (started[k])
                    pthread_join(th[k], NULL);
                clip *c = &batch[k];
                printf("C %s %.2f %d ", c->id, (double)c->n / 16000, c->updates);
                print_escaped(gc[k].live);
                printf(" | ");
                print_escaped(gc[k].fin ? gc[k].fin : "(finish failed)");
                putchar('\n');
                fflush(stdout);
                if (lj)
                    json_row(lj, c->id, c->ref, gc[k].live);
                if (fj)
                    json_row(fj, c->id, c->ref, gc[k].fin ? gc[k].fin : "");
                same += gc[k].fin && gc[k].live && strcmp(gc[k].live, gc[k].fin) == 0;
                clips++;
                pn_asr_stream_close(c->s);
                free(gc[k].live);
                free(gc[k].fin);
                free(c->x);
                free(c->id);
                free(c->ref);
            }
            held = 0;
            continue;
        }
        for (int k = 0; k < held; k++)
            batch[k].s = pn_asr_stream_open(m, sts[k], 16000, NULL, &so, err, sizeof err);
        for (size_t at = 0;; at += piece) {   /* pushes in turns */
            int more = 0;
            for (int k = 0; k < held; k++) {
                clip *c = &batch[k];
                if (!c->s || at >= c->n)
                    continue;
                int u = pn_asr_stream_push(c->s, c->x + at, c->n - at < piece ? c->n - at : piece);
                c->updates += u > 0 ? u : 0;
                more = 1;
            }
            if (!more)
                break;
        }
        for (int k = 0; k < held; k++) {
            clip *c = &batch[k];
            pn_asr_stream_info info;
            pn_asr_stream_get(c->s, &info);
            pn_asr_result fin;
            int f = c->s ? pn_asr_stream_finish(c->s, &fin) : -1;
            printf("C %s %.2f %d ", c->id, (double)c->n / 16000, c->updates);
            print_escaped(info.text);
            printf(" | ");
            print_escaped(f == 0 ? fin.text : "(finish failed)");
            putchar('\n');
            fflush(stdout);
            if (lj)
                json_row(lj, c->id, c->ref, info.text);
            if (fj)
                json_row(fj, c->id, c->ref, f == 0 ? fin.text : "");
            same += f == 0 && info.text && strcmp(info.text, fin.text) == 0;
            tagged += info.text && (strstr(info.text, "<asr_text>") || strncmp(info.text, "language ", 9) == 0);
            clips++;
            if (f == 0)
                pn_asr_result_free(&fin);
            pn_asr_stream_close(c->s);
            free(c->x);
            free(c->id);
            free(c->ref);
        }
        held = 0;
    }
    for (int k = 1; k < width; k++)
        pn_state_free(sts[k]);
    if (gang) {
        unsigned long rounds = 0;
        int most = 0;
        asr_gang_stats(gang, &rounds, &most);
        printf("gang: %lu rounds, the largest stacked call %d sequences\n", rounds, most);
    }
    fclose(lf);
    if (lj)
        fclose(lj);
    if (fj)
        fclose(fj);
    printf("clips %d, the finish text equals the live text in %d\n", clips, same);
#ifdef USE_CUDA
    if (prof && prof[0] == '1')
        fc_cuda_profiler(0);
#endif
    (void)prof;
    if (clips_only) {
        free(all);
        pn_state_free(st);
        pn_model_free(m);
        return 0;
    }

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
