/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* ks_clocks — per-run clock check of a ks_eval output dir: for every ledger row, the samples of
 * eval_job.sh's 500 ms nvidia-smi log (clocks.csv, UTC timestamps) that fall in that run's last
 * WINDOW seconds (the decode passes; prefill and load come before) and, separately, in the rest
 * of the run. Prints per die the mean SM clock, the share of samples under the 875 MHz
 * application clock, the share with the SW power cap reason (0x4) set, and the mean power.
 *
 * Build: cc -O2 -o build/ks/ks_clocks tests/kernel_search/ks_clocks.c
 * Run:   ks_clocks <out dir> [window_s (30)] */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXS 200000

typedef struct { double t; int die, mhz; unsigned long reason; double watts; } samp_t;

static samp_t s[MAXS];
static int ns;

static int load_clocks(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char line[512];
    while (fgets(line, sizeof(line), f) && ns < MAXS) {
        int Y, M, D, h, m, die, mhz;
        double sec, w;
        unsigned long r;
        if (sscanf(line, "%d/%d/%d %d:%d:%lf, %d, %d MHz, 0x%lx, %lf W", &Y, &M, &D, &h, &m, &sec,
                   &die, &mhz, &r, &w) != 10)
            continue;
        struct tm tm = {0};
        tm.tm_year = Y - 1900; tm.tm_mon = M - 1; tm.tm_mday = D;
        tm.tm_hour = h; tm.tm_min = m; tm.tm_sec = 0;
        s[ns].t = (double)timegm(&tm) + sec;
        s[ns].die = die; s[ns].mhz = mhz; s[ns].reason = r; s[ns].watts = w;
        ns++;
    }
    fclose(f);
    return 0;
}

/* Stats over [a, b) for one die; prints "clk pct<875 pctcap W". */
static void stats(double a, double b, int die, char *out, size_t n) {
    int c = 0, low = 0, cap = 0;
    double clk = 0, w = 0;
    for (int i = 0; i < ns; i++) {
        if (s[i].die != die || s[i].t < a || s[i].t >= b) continue;
        c++;
        clk += s[i].mhz;
        w += s[i].watts;
        low += s[i].mhz < 875;
        cap += (s[i].reason & 0x4) != 0;
    }
    if (!c) { snprintf(out, n, "%26s", "-"); return; }
    snprintf(out, n, "%4.0f %3.0f%% %3.0f%% %5.1fW", clk / c, 100.0 * low / c, 100.0 * cap / c, w / c);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ks_clocks <out dir> [window_s]\n"); return 2; }
    double win = argc > 2 ? atof(argv[2]) : 30.0;
    char p[1024];
    snprintf(p, sizeof(p), "%s/clocks.csv", argv[1]);
    if (load_clocks(p)) return 1;
    snprintf(p, sizeof(p), "%s/ledger.tsv", argv[1]);
    FILE *f = fopen(p, "r");
    if (!f) { perror(p); return 1; }
    printf("# last %.0f s of each run (decode) | rest of the run (load + prefill); per die:"
           " mean SM MHz, %% samples < 875, %% with SW power cap, mean W\n", win);
    printf("%-4s %-30s %-8s %-27s %-27s | %-27s %-27s\n", "run", "name", "tok/s", "decode die0",
           "decode die1", "prefill die0", "prefill die1");
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') continue;
        char *col[16] = {0};
        int nc = 0;
        for (char *tok = strtok(line, "\t\n"); tok && nc < 16; tok = strtok(NULL, "\t\n")) col[nc++] = tok;
        if (nc < 14) continue;
        double t0 = atof(col[12]), t1 = atof(col[13]);
        char d0[64], d1[64], p0[64], p1[64];
        stats(t1 - win, t1, 0, d0, sizeof(d0));
        stats(t1 - win, t1, 1, d1, sizeof(d1));
        stats(t0, t1 - win, 0, p0, sizeof(p0));
        stats(t0, t1 - win, 1, p1, sizeof(p1));
        printf("%-4s %-30.30s %-8s %-27s %-27s | %-27s %-27s\n", col[0], col[2], col[8], d0, d1, p0, p1);
    }
    fclose(f);
    return 0;
}
