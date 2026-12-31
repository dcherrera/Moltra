/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_sessions_check.c
 * @brief  Several Kokoro requests at once on one loaded model (tts.h Sessions), real weights: every line renders
 *         alone, then N at a time on the same model (a different voice and seed per line, low_latency as talk-back
 *         asks); each line's audio must be byte-identical to its render alone. Prints the memory: host RSS peak,
 *         and on a die the device bytes after the load, the peak alone and the peak with N at once.
 * @status None
 * @issues None
 * @todo   None
 *
 * Usage: kokoro_sessions_check <kokoro.gguf|.ingot> <lines> [--n N] [--count K] [--die D]
 *   lines: "id<TAB>text" or bare text, one request each (the first K). --die: the CUDA op table on die D (else
 *   the CPU). Exit 0 when all K lines match, 1 on a mismatch or a failure.
 * Red proof: built with CC="cc -DTTS_SESSIONS_RED=1" (one session shared by every request) it must exit 1.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "../src/models/tts.h"
#include "../src/models/tts_turns.h"
#include "../src/models/vocoder_ops_cuda.h"

#define MAX_N 8
#define MAX_LINES 64

static const char *k_voices[MAX_N] = { "af_heart", "am_adam", "bf_emma", "am_michael",
                                       "af_bella", "bm_george", "af_nicole", "am_eric" };

static double rss_peak_mb(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (double)ru.ru_maxrss / 1048576.0;
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    pn_tts *t;
    const char *text;
    int i;
    pn_tts_result r;
    double first_s, wall_s, t0;
    int rc;
    char err[256];
} job;

static int on_first(const float *pcm, size_t n, int rate, const pn_tts_progress *p, void *user)
{
    job *j = user;
    (void)pcm; (void)n; (void)rate; (void)p;
    if (j->first_s == 0)
        j->first_s = now_s() - j->t0;
    return 0;
}

static void *run_job(void *arg)
{
    job *j = arg;
    pn_tts_opts o = { .voice = k_voices[j->i % MAX_N], .seed = 1000 + (uint64_t)j->i, .low_latency = 1 };

    j->t0 = now_s();
    j->rc = pn_tts_run(j->t, j->text, &o, on_first, j, &j->r, j->err, sizeof(j->err));
    j->wall_s = now_s() - j->t0;
    return NULL;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *path = argc > 2 ? argv[1] : NULL, *lines_path = argc > 2 ? argv[2] : NULL;
    int n = 4, count = 8, die = -1;
    static char *text[MAX_LINES];
    char err[512], buf[8192];

    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--n")) n = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--count")) count = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--die")) die = atoi(argv[i + 1]);
    }
    if (!path || n < 1 || n > MAX_N || count < 1 || count > MAX_LINES) {
        fprintf(stderr, "usage: kokoro_sessions_check <kokoro.gguf|.ingot> <lines> [--n 1-%d] [--count 1-%d] [--die D]\n",
                MAX_N, MAX_LINES);
        return 2;
    }
    FILE *f = fopen(lines_path, "r");
    int nl = 0;
    while (f && nl < count && fgets(buf, sizeof(buf), f)) {
        buf[strcspn(buf, "\r\n")] = '\0';
        char *tab = strchr(buf, '\t');
        if (buf[0] && !(text[nl++] = strdup(tab ? tab + 1 : buf)))
            return 1;
    }
    if (f)
        fclose(f);
    if (nl < 1) {
        fprintf(stderr, "kokoro_sessions_check: no lines in %s\n", lines_path);
        return 2;
    }
    const struct pn_voc_ops *ops = NULL;
    if (die >= 0 && !(ops = pn_voc_ops_cuda(die, err, sizeof(err)))) {
        fprintf(stderr, "kokoro_sessions_check: %s\n", err);
        return 1;
    }
    pn_tts *t = pn_tts_open_ops(path, ops, err, sizeof(err));
    if (!t) {
        fprintf(stderr, "kokoro_sessions_check: load: %s\n", err);
        return 1;
    }
    size_t dev_peak = 0, dev_load = pn_voc_cuda_bytes(&dev_peak);
    printf("loaded on %s: host RSS peak %.0f MB, device %.1f MB\n", ops ? "the die" : "the CPU", rss_peak_mb(),
           (double)dev_load / 1048576.0);

    job alone[MAX_LINES], together[MAX_LINES];
    double alone_wall = 0;
    for (int i = 0; i < nl; i++) {
        alone[i] = (job){ .t = t, .text = text[i], .i = i };
        run_job(&alone[i]);
        alone_wall += alone[i].wall_s;
        if (alone[i].rc != 0) {
            fprintf(stderr, "kokoro_sessions_check: line %d alone: %s\n", i, alone[i].err);
            return 1;
        }
    }
    size_t peak_alone = 0;
    pn_voc_cuda_bytes(&peak_alone);
    printf("alone: %d lines, %.2f s wall; device peak %.1f MB\n", nl, alone_wall, (double)peak_alone / 1048576.0);

    const pn_tts_backend *b = pn_tts_backend_of(t);
    if (!b->turns || pn_tts_turns_cap(b->turns, n) != n) {
        fprintf(stderr, "kokoro_sessions_check: the model takes no %d sessions\n", n);
        return 1;
    }
    int mismatches = 0;
    double together_wall = 0;
    for (int at = 0; at < nl; at += n) {
        pthread_t th[MAX_N];
        int m = nl - at < n ? nl - at : n, started = 0;
        double t0 = now_s();
        for (int k = 0; k < m; k++)
            together[at + k] = (job){ .t = t, .text = text[at + k], .i = at + k };
        for (int k = 0; k < m; k++) {
            if (pthread_create(&th[k], NULL, run_job, &together[at + k]) != 0)
                break;
            started++;
        }
        for (int k = 0; k < started; k++)
            pthread_join(th[k], NULL);
        together_wall += now_s() - t0;
        for (int k = 0; k < m; k++) {
            job *a = &alone[at + k], *g = &together[at + k];
            int same = k < started && g->rc == 0 && g->r.n == a->r.n &&
                       memcmp(g->r.pcm, a->r.pcm, sizeof(float) * a->r.n) == 0;
            mismatches += !same;
            printf("line %d (%s, %zu chars): %s; audio %.2f s; first audio alone %.3f s, with %d at once %.3f s; "
                   "wall alone %.3f s, at once %.3f s\n", at + k, k_voices[(at + k) % MAX_N], strlen(text[at + k]),
                   same ? "byte-identical" : "DIFFERS", (double)a->r.n / 24000.0, a->first_s, m, g->first_s,
                   a->wall_s, g->wall_s);
        }
    }
    size_t peak_together = 0;
    pn_voc_cuda_bytes(&peak_together);
    double audio_s = 0;
    for (int i = 0; i < nl; i++)
        audio_s += (double)alone[i].r.n / 24000.0;
    printf("audio %.2f s: %.2f audio s per wall s alone, %.2f with %d at once\n", audio_s, audio_s / alone_wall,
           audio_s / together_wall, n);
    printf("with %d at once: %.2f s wall (alone %.2f s); device peak %.1f MB (alone %.1f MB, +%.1f MB); "
           "host RSS peak %.0f MB\n", n, together_wall, alone_wall, (double)peak_together / 1048576.0,
           (double)peak_alone / 1048576.0, (double)(peak_together - peak_alone) / 1048576.0, rss_peak_mb());
    printf("@assay metric step=%d sessions_identical=%d\n@assay metric step=%d sessions_dev_extra_mb=%.1f\n", n,
           nl - mismatches, n, (double)(peak_together - peak_alone) / 1048576.0);
    printf("%s: %d of %d lines byte-identical with %d at once\n", mismatches ? "FAIL" : "PASS", nl - mismatches, nl, n);
    for (int i = 0; i < nl; i++) {
        pn_tts_result_free(&alone[i].r);
        pn_tts_result_free(&together[i].r);
        free(text[i]);
    }
    pn_tts_close(t);
    return mismatches ? 1 : 0;
}
