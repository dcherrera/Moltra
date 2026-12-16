/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   seat_rates.c
 * @brief  Per-seat decode rates from Argus bench_stream token logs (ARGUS_BENCH_TOKLOG), for
 *         tests/local/seat_bench_k80.sh.
 *
 * A token log is "# t0_epoch <s>" then one "seq t_rel_s epoch_s channel" line per streamed chunk
 * (one token each from Pantheon). A last line cut short (a client killed mid-write: no newline) and
 * a line whose epoch runs backwards are skipped. Two modes:
 *   seat_rates common <log>...           the window every log is decoding in: from the latest first
 *                                        token to the earliest last token;
 *   seat_rates during <prefill log> <log>...  the window the first log's request was prefilling:
 *                                        from its t0 to its first token.
 * For each other log: the tokens whose epoch falls in the window, over the window; a log whose last
 * token is over a second before the window ends (ENDED_EARLY: it reached its max tokens or
 * stopped) is rated up to that token instead, so its idle tail does not count as slow decode
 * (SHORT, not counted, when that leaves under a second). Prints one line per log and a last line
 * with the window, the mean per-seat rate and the sum.
 * Build: cc -O2 -o build/seat_rates tests/local/seat_rates.c
 *
 * @status Complete
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LOGS 16

typedef struct {
    double t0, first, last;   /* epoch: request start, first and last token (-1: none) */
    double *at;               /* each token's epoch */
    int n, cap;
} toklog;

static int read_log(const char *path, toklog *l) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "seat_rates: cannot read %s\n", path);
        return -1;
    }
    char line[256];
    memset(l, 0, sizeof(*l));
    l->t0 = l->first = l->last = -1.0;
    while (fgets(line, sizeof(line), f)) {
        double rel, ep;
        int seq;
        if (sscanf(line, "# t0_epoch %lf", &ep) == 1) {
            l->t0 = ep;
            continue;
        }
        if (line[0] == '#' || !strchr(line, '\n') ||
            sscanf(line, "%d %lf %lf", &seq, &rel, &ep) != 3 || (l->n && ep < l->last))
            continue;
        if (l->n == l->cap) {
            l->cap = l->cap ? 2 * l->cap : 1024;
            double *grown = realloc(l->at, (size_t)l->cap * sizeof(double));
            if (!grown) {
                fclose(f);
                return -1;
            }
            l->at = grown;
        }
        l->at[l->n++] = ep;
        if (l->first < 0)
            l->first = ep;
        l->last = ep;
    }
    fclose(f);
    if (l->t0 < 0 || l->n == 0) {
        fprintf(stderr, "seat_rates: %s has no t0 or no tokens\n", path);
        return -1;
    }
    return 0;
}

static int in_window(const toklog *l, double a, double b) {
    int k = 0;
    for (int i = 0; i < l->n; i++)
        k += l->at[i] >= a && l->at[i] <= b;
    return k;
}

int main(int argc, char **argv) {
    if (argc < 3 || (strcmp(argv[1], "common") != 0 && strcmp(argv[1], "during") != 0)) {
        fprintf(stderr, "usage: seat_rates common <toklog>... | during <prefill toklog> <toklog>...\n");
        return 2;
    }
    const int during = strcmp(argv[1], "during") == 0, n = argc - 2;
    if (n > MAX_LOGS || (during && n < 2)) {
        fprintf(stderr, "seat_rates: 1 .. %d logs (during: a prefill log and at least one more)\n",
                MAX_LOGS);
        return 2;
    }
    toklog logs[MAX_LOGS];
    for (int i = 0; i < n; i++)
        if (read_log(argv[2 + i], &logs[i]) != 0)
            return 1;
    double a, b;
    if (during) {
        a = logs[0].t0;
        b = logs[0].first;
    } else {
        a = logs[0].first;
        b = logs[0].last;
        for (int i = 1; i < n; i++) {
            if (logs[i].first > a)
                a = logs[i].first;
            if (logs[i].last < b)
                b = logs[i].last;
        }
    }
    if (b - a < 1.0) {
        fprintf(stderr, "seat_rates: window %.2f s is too short to rate\n", b - a);
        return 1;
    }
    double sum = 0.0;
    int seats = 0;
    for (int i = during; i < n; i++) {
        /* a seat that stopped inside the window: rated to its last token, and flagged */
        const int early = logs[i].last < b - 1.0;
        const double e = early ? logs[i].last : b;
        const int k = in_window(&logs[i], a, e);
        if (e - a < 1.0) {
            printf("seat %s tokens=%d SHORT\n", argv[2 + i], k);
            continue;
        }
        const double r = k / (e - a);
        printf("seat %s tokens=%d tok_s=%.2f%s\n", argv[2 + i], k, r, early ? " ENDED_EARLY" : "");
        sum += r;
        seats++;
    }
    printf("window_s=%.2f seats=%d per_seat_tok_s=%.2f aggregate_tok_s=%.2f\n", b - a, seats,
           seats ? sum / seats : 0.0, sum);
    for (int i = 0; i < n; i++)
        free(logs[i].at);
    return 0;
}
