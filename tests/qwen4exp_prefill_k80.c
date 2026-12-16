/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 prefill on the K80, real model, six dies (2 TP2 stages + 2 engram dies, die list order):
 * prefill tok/s at each context length and the chunked prefill's ids vs the one-token path.
 *
 * The prompt file's ids are repeated to each length L. Fit first: a device copy at the first
 * length's cap reports the largest cap the dies hold with this KV format ("FIT kv=.. max_cap=..",
 * pn_qwen4exp_cuda_max_cap); lengths past it are skipped. Environment:
 *   FIT_CAP=1     the device copy is loaded at the fit (the largest multiple of 4096 that holds,
 *                 plus n_gen + 1), so every length runs on a copy at full capacity and the per-die
 *                 MiB at the end are that capacity's;
 *   FIT_LEN=1     the fit length is also run as the last length (a full-capacity prefill);
 *   SPEED_ONLY=1  arms B and C and the sweep are skipped (tok/s and fit only).
 * Then per L (ascending, one device copy at the largest chosen cap; a length that does not
 * load is reported and skipped):
 *   A  chunked prefill of L tokens in calls of `chunk` tokens (one pass each), then n_gen greedy
 *      steps: prefill tok/s, decode tok/s, the greedy ids;
 *   B  (L <= one_max) the same L tokens as one-token steps, then n_gen steps fed A's ids:
 *      one-token prefill tok/s; per position A vs B argmax (a flip where B's top-2 logit gap is
 *      under TIE_GAP is a tie flip, counted, not hidden) and |log-prob of A's id| delta;
 *   C  (L > 2051, first L only) prefill split at 2051 (the first position past the dense
 *      shortcut starts a call), then n_gen steps fed A's ids: the same comparison vs A;
 *   chunk sweep (first L only): prefill tok/s for each size in `sweep`.
 * Lines: "PREFILL L=.. chunk=.. s=.. tok/s=..", "DECODE ..", "CMP <arm> L=.. ids=a/b ties=t
 * lp_max=.. lp_mean=..", per-die MiB, "SKIP L=.." for a length that does not load.
 * IDS_RULE PASS|FAIL = no non-tie argmax flip; LP_RULE PASS|FAIL = every |log-prob delta| <= 1e-4
 * (the G3 number). A comparison that fails is data: the run goes on to the next length. RESULT
 * PASS = every arm of the loaded lengths ran and both rules pass; the exit code is 0 when every
 * arm ran (a run error or no device copy: 1).
 * Argus Assay lines beside them (step = L): prefill_tps, decode_tps, onetoken_tps, <arm>_flips /
 * _ties / _lp_max / _lp_mean (arm onetoken or split), sweep_tps_c<chunk>; results max_cap and
 * die<i>_mib. The job script prints the closing "@assay done".
 * Usage: qwen4exp_prefill_k80 <model.gguf> <engram.gguf> <prompt_ids> <lens a,b,..> <chunk>
 *        <n_gen> <one_max> <sweep a,b,..|-> <dies a,b,c,d,e,f> [fp32|f16|q8]
 *   the last argument is the K / V cache format (default fp32)
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif
#include "qwen4exp_finite.h"

#define MAX_LENS 8
#define MAX_FILE (1 << 20)
#define TIE_GAP 1e-3f
#define LP_TOL 1e-4

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int read_ints(const char *path, uint32_t *out, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int n = 0, c, in = 0;
    uint32_t v = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10u + (uint32_t)(c - '0');
            in = 1;
        } else {
            if (in && n < cap)
                out[n++] = v;
            v = 0;
            in = 0;
        }
    }
    if (in && n < cap)
        out[n++] = v;
    fclose(f);
    return n;
}

static int parse_list(const char *s, int *out, int cap) {
    int n = 0;
    while (s && *s && n < cap) {
        out[n++] = (int)strtol(s, (char **)&s, 10);
        if (*s == ',')
            s++;
    }
    return n;
}

/* argmax, top-2 gap and the log-prob of id (log-softmax in double) */
static int top(const float *x, int V, float *gap, int id, double *lp_id) {
    int b = 0;
    for (int i = 1; i < V; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    double sum = 0;
    for (int i = 0; i < V; i++) {
        if (i != b && x[i] > second)
            second = x[i];
        sum += exp((double)(x[i] - x[b]));
    }
    *gap = x[b] - second;
    *lp_id = (double)(x[id] - x[b]) - log(sum);
    return b;
}

typedef struct {
    int same, total, ties, flips;
    double lp_max, lp_sum;
} cmp_t;

/* One position: ref (A) vs other (B or C) logits, A's chosen id. */
static void compare(cmp_t *c, const float *ref, const float *oth, int V, int id) {
    float ga, gb;
    double la, lb;
    const int a = top(ref, V, &ga, id, &la), b = top(oth, V, &gb, id, &lb);
    c->total++;
    if (a == b)
        c->same++;
    else if (gb < TIE_GAP)
        c->ties++;
    else
        c->flips++;
    const double d = fabs(la - lb);
    c->lp_max = d > c->lp_max ? d : c->lp_max;
    c->lp_sum += d;
}

static void report(const char *arm, const char *tag, int L, const cmp_t *c, int *ids_ok, int *lp_ok) {
    const double mean = c->total ? c->lp_sum / c->total : 0.0;
    printf("CMP %s L=%d ids=%d/%d ties=%d flips=%d lp_max=%.3e lp_mean=%.3e\n", arm, L, c->same,
           c->total, c->ties, c->flips, c->lp_max, mean);
    printf("@assay metric step=%d %s_flips=%d %s_ties=%d %s_lp_max=%.6g %s_lp_mean=%.6g\n", L, tag,
           c->flips, tag, c->ties, tag, c->lp_max, tag, mean);
    *ids_ok &= c->flips == 0;
    *lp_ok &= c->lp_max <= LP_TOL;
}

/* Prefill ids[0..L) in calls of `chunk` (first call `first` when > 0), logits of the last. */
static int prefill(pn_qwen4exp_cuda *g, const uint32_t *ids, int L, int chunk, int first,
                   float *logits) {
    for (int at = 0; at < L;) {
        int c = at == 0 && first > 0 ? first : chunk;
        c = c > L - at ? L - at : c;
        if (pn_qwen4exp_cuda_prefill(g, ids + at, c, at + c == L ? logits : NULL, NULL) != 0)
            return -1;
        at += c;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 10 && argc != 11) {
        fprintf(stderr, "usage: %s model engram prompt_ids lens chunk n_gen one_max sweep dies [kv]\n",
                argv[0]);
        return 2;
    }
    const int kv_type = argc == 11 ? pn_qwen4exp_kv_parse(argv[10]) : PN_QWEN4EXP_KV_FP32;
    static uint32_t file[MAX_FILE];
    int lens[MAX_LENS], sweep[MAX_LENS], dies[6];
    const int nf = read_ints(argv[3], file, MAX_FILE), nl = parse_list(argv[4], lens, MAX_LENS);
    const int chunk = atoi(argv[5]), n_gen = atoi(argv[6]), one_max = atoi(argv[7]);
    const int ns = strcmp(argv[8], "-") ? parse_list(argv[8], sweep, MAX_LENS) : 0;
    if (nf <= 0 || nl <= 0 || chunk < 1 || n_gen < 1 || parse_list(argv[9], dies, 6) != 6 ||
        kv_type < 0) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }
    int max_chunk = chunk;
    for (int i = 0; i < ns; i++)
        max_chunk = sweep[i] > max_chunk ? sweep[i] : max_chunk;
    pn_gguf_file *gg = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    const int V = m->hp.n_vocab;
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = 2;
    o.n_rank = 2;
    o.n_engram = 2;
    for (int i = 0; i < 4; i++)
        o.stage_device[i] = dies[i];
    o.engram_device[0] = dies[4];
    o.engram_device[1] = dies[5];
    o.idx_f16 = 1;
    o.kv_type = kv_type;
    o.chunk = max_chunk;
    printf("KV %s\n", pn_qwen4exp_kv_name(kv_type));
    pn_qwen4exp_cuda *g = NULL;
    int top_len = nl;   /* lengths [0, top_len) fit the device copy */
    int fit_cap = 0;    /* FIT_CAP: the device copy's cap */
    const char *so = getenv("SPEED_ONLY");
    const int speed_only = so && atoi(so) == 1;
    {   /* fit: the largest cap these dies hold with this KV format */
        o.cap = lens[0] + n_gen + 1;
        const double t0 = now();
        pn_qwen4exp_cuda *probe = pn_qwen4exp_cuda_new(m, &o);
        const int most = probe ? pn_qwen4exp_cuda_max_cap(probe) : -1;
        pn_qwen4exp_cuda_free(probe);
        printf("FIT kv=%s max_cap=%d (probe at cap %d, %.1f s)\n", pn_qwen4exp_kv_name(kv_type), most,
               o.cap, now() - t0);
        while (most > 0 && top_len > 0 && lens[top_len - 1] + n_gen + 1 > most) {
            printf("SKIP L=%d: past the fit (max cap %d)\n", lens[top_len - 1], most);
            top_len--;
        }
        const char *fl = getenv("FIT_LEN"), *fc = getenv("FIT_CAP");
        const int fit_len = most > 0 ? (most - n_gen - 1) / 4096 * 4096 : 0;
        fit_cap = fc && atoi(fc) == 1 && fit_len > 0 ? fit_len + n_gen + 1 : 0;
        if (fl && atoi(fl) == 1 && top_len < MAX_LENS && fit_len > 0 &&
            (top_len == 0 || fit_len > lens[top_len - 1])) {
            lens[top_len++] = fit_len;
            printf("FIT_LEN L=%d added\n", fit_len);
        }
    }
    while (top_len > 0 && !g) {
        const int fit_try = fit_cap > lens[top_len - 1] + n_gen + 1;
        o.cap = fit_try ? fit_cap : lens[top_len - 1] + n_gen + 1;
        fit_cap = 0;   /* once: a refused fit falls back to the lengths */
        const double t0 = now();
        g = pn_qwen4exp_cuda_new(m, &o);
        if (g) {
            printf("device copy: cap %d, pass rows %d, %.1f s\n", o.cap, max_chunk, now() - t0);
            printf("@assay result max_cap=%d\n", o.cap);
        } else if (fit_try)
            printf("FIT the device copy at cap %d does not load: lengths at their own caps\n", o.cap);
        else
            printf("SKIP L=%d: the device copy with cap %d does not load\n", lens[top_len - 1], o.cap);
        top_len -= !g && !fit_try;
    }
    if (!g) {
        printf("RESULT FAIL\n");
        return 1;
    }
    float *la = malloc((size_t)(n_gen + 1) * V * sizeof(float));
    float *lb = malloc((size_t)(n_gen + 1) * V * sizeof(float));
    uint32_t *ids = malloc((size_t)lens[top_len - 1] * sizeof(uint32_t));
    uint32_t *gen = malloc((size_t)n_gen * sizeof(uint32_t));
    int ok = la && lb && ids && gen, ids_ok = 1, lp_ok = 1, ran = 0;
    for (int li = 0; ok && li < top_len; li++) {
        const int L = lens[li];
        for (int i = 0; i < L; i++)
            ids[i] = file[i % nf];
        /* A: chunked prefill, then greedy */
        double t0 = now();
        ok = pn_qwen4exp_cuda_reset(g) == 0 && prefill(g, ids, L, chunk, 0, la) == 0;
        double t1 = now();
        if (ok) {
            printf("PREFILL L=%d chunk=%d s=%.2f tok/s=%.1f\n", L, chunk, t1 - t0, L / (t1 - t0));
            printf("@assay metric step=%d prefill_tps=%.3f\n", L, L / (t1 - t0));
        }
        double dec = 0;   /* the steps only: the host argmax / log-sum-exp over the vocab is not decode */
        for (int t = 0; ok && t < n_gen; t++) {
            float gap;
            double lp;
            gen[t] = (uint32_t)top(la + (size_t)t * V, V, &gap, 0, &lp);
            ok = qwen4exp_first_nonfinite(la + (size_t)t * V, (size_t)V) < 0;
            const double s0 = now();
            ok = ok && pn_qwen4exp_cuda_step(g, gen[t], la + (size_t)(t + 1) * V, NULL) == 0;
            dec += now() - s0;
        }
        if (ok) {
            printf("DECODE L=%d n=%d ms/token=%.1f tok/s=%.2f\n", L, n_gen, 1e3 * dec / n_gen,
                   n_gen / dec);
            printf("@assay metric step=%d decode_tps=%.3f\n", L, n_gen / dec);
        }
        /* B: one-token path, fed A's ids */
        if (ok && !speed_only && L <= one_max) {
            cmp_t c = { 0 };
            t0 = now();
            ok = pn_qwen4exp_cuda_reset(g) == 0;
            for (int i = 0; ok && i < L; i++)
                ok = pn_qwen4exp_cuda_step(g, ids[i], i == L - 1 ? lb : NULL, NULL) == 0;
            t1 = now();
            if (ok) {
                printf("ONETOKEN L=%d s=%.2f tok/s=%.1f\n", L, t1 - t0, L / (t1 - t0));
                printf("@assay metric step=%d onetoken_tps=%.3f\n", L, L / (t1 - t0));
            }
            for (int t = 0; ok && t < n_gen; t++)
                ok = pn_qwen4exp_cuda_step(g, gen[t], lb + (size_t)(t + 1) * V, NULL) == 0;
            for (int t = 0; ok && t < n_gen; t++)
                compare(&c, la + (size_t)t * V, lb + (size_t)t * V, V, (int)gen[t]);
            if (ok)
                report("chunked-vs-onetoken", "onetoken", L, &c, &ids_ok, &lp_ok);
        }
        /* C: a call boundary at the first position past the dense shortcut */
        const int edge = m->hp.idx_top_k + 3;   /* 2,051: (2051 + 1) / 4 > 512 blocks */
        if (ok && !speed_only && li == 0 && L > edge) {
            cmp_t c = { 0 };
            ok = pn_qwen4exp_cuda_reset(g) == 0 && prefill(g, ids, L, chunk, edge, lb) == 0;
            for (int t = 0; ok && t < n_gen; t++)
                ok = pn_qwen4exp_cuda_step(g, gen[t], lb + (size_t)(t + 1) * V, NULL) == 0;
            for (int t = 0; ok && t < n_gen; t++)
                compare(&c, la + (size_t)t * V, lb + (size_t)t * V, V, (int)gen[t]);
            if (ok)
                report("split-at-2051", "split", L, &c, &ids_ok, &lp_ok);
        }
        for (int si = 0; ok && !speed_only && li == 0 && si < ns; si++) {
            t0 = now();
            ok = pn_qwen4exp_cuda_reset(g) == 0 && prefill(g, ids, L, sweep[si], 0, lb) == 0;
            t1 = now();
            if (ok) {
                printf("PREFILL L=%d chunk=%d s=%.2f tok/s=%.1f (sweep)\n", L, sweep[si], t1 - t0,
                       L / (t1 - t0));
                printf("@assay metric step=%d sweep_tps_c%d=%.3f\n", L, sweep[si], L / (t1 - t0));
            }
        }
        if (!ok)
            printf("FAILED at L=%d\n", L);
        ran += ok;
    }
#ifdef USE_CUDA
    for (int d = 0; d < 6; d++) {
        size_t free_b = 0, total_b = 0;
        if (fc_cuda_probe_device(dies[d], &free_b, &total_b) == 0) {
            printf("  die %d: %zu MiB used of %zu\n", dies[d], (total_b - free_b) >> 20, total_b >> 20);
            printf("@assay result die%d_mib=%zu\n", d, (total_b - free_b) >> 20);
        }
    }
#endif
    printf("IDS_RULE %s (no non-tie argmax flip)\n", ids_ok ? "PASS" : "FAIL");
    printf("LP_RULE %s (|log-prob delta| <= %.0e)\n", lp_ok ? "PASS" : "FAIL", LP_TOL);
    printf("@assay result ids_rule=%d lp_rule=%d lengths_run=%d\n", ids_ok, lp_ok, ran);
    printf("lengths run: %d of %d\n", ran, nl);
    printf("RESULT %s\n", ok && ids_ok && lp_ok ? "PASS" : "FAIL");
    free(la);
    free(lb);
    free(ids);
    free(gen);
    pn_qwen4exp_cuda_free(g);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return ok ? 0 : 1;
}
