/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 KV formats on the K80, real model, six dies (2 TP2 stages + 2 engram dies, die list
 * order): per format the capacity, the speed, and the drift per context length.
 *
 * Formats run in the order given (most precise first: fp32,f16,q8,q4). Per format:
 *   fit    a device copy at the first length's cap reports pn_qwen4exp_cuda_max_cap; the copy is
 *          reloaded at the largest multiple of 4096 that holds (+ n_gen + 1), so every length runs
 *          on a copy at full capacity ("FIT kv=.. max_cap=.. loaded=..");
 *   per L  (the prompt file's ids repeated to L, lengths past the fit skipped) a chunked prefill
 *          (tok/s), then n_gen decode steps (tok/s). The first format that runs L is its reference:
 *          its steps are greedy and its ids, argmax log-probs and top-2 gaps are kept. A later
 *          format is teacher-forced on those ids: per position argmax identical, a different
 *          argmax where the reference's top-2 gap < TIE_GAP is a near-tie flip (counted apart),
 *          and |log-prob at the reference id| is compared (max, mean, count over LP_TOL);
 *   per-die MiB used after the last length.
 * Lines: "FIT ..", "PREFILL kv=.. L=.. tok/s=..", "DECODE kv=.. L=.. tok/s=..",
 * "DRIFT kv=.. L=.. ref=.. ids=a/b near_tie=t flips=f lp_max=.. lp_mean=.. over=..", one
 * "DRIFTPOS kv=.. L=.. t=.. ref_id=.. ref_lp=.. ref_gap=.. id=.. lp_id=.. d=.." per position over
 * LP_TOL (where the drift sits and what the format picked), "RESULT DONE",
 * and the same numbers as Assay metrics ("@assay metric step=<L> prefill_tps=.. decode_tps=..
 * kv_lp_max=.. kv_lp_mean=.. kv_flips=.. kv_near_tie=.. kv_over_tol=..", step 0: max_cap and
 * die_mib_max).
 * REF_DIR (environment): references persist across runs there (ref_L<L>.tsv: the format, then
 * per position id, log-prob, gap), so one format per job still compares against an earlier
 * job's fp32; a length with a file is never re-referenced.
 * Usage: qwen4exp_kv_long <model.gguf> <engram.gguf> <prompt_ids> <lens a,b,..> <n_gen>
 *        <dies a,b,c,d,e,f> <kvs fp32,f16,q8,q4> [chunk]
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
#define MAX_KV 4
#define MAX_GEN 256
#define MAX_FILE (1 << 20)
#define TIE_GAP 1e-3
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

static int parse_ints(const char *s, int *out, int cap) {
    int n = 0;
    while (s && *s && n < cap) {
        out[n++] = (int)strtol(s, (char **)&s, 10);
        if (*s == ',')
            s++;
    }
    return n;
}

/* argmax, its log-prob, the top-2 log-prob gap, and the log-prob of id (log-softmax in double) */
static int top(const float *x, int V, double *lp_top, double *gap, int id, double *lp_id) {
    int b = 0;
    for (int i = 1; i < V; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    double sum = 0.0;
    for (int i = 0; i < V; i++) {
        if (i != b && x[i] > second)
            second = x[i];
        sum += exp((double)(x[i] - x[b]));
    }
    *lp_top = -log(sum);
    *gap = (double)(x[b] - second);
    *lp_id = (double)(x[id] - x[b]) - log(sum);
    return b;
}

/* The reference of one length: the format that ran it first, its ids, log-probs and gaps. */
typedef struct {
    int kv;   /* -1: none yet */
    uint32_t id[MAX_GEN];
    double lp[MAX_GEN], gap[MAX_GEN];
} ref_t;

static int prefill(pn_qwen4exp_cuda *g, const uint32_t *ids, int L, int chunk, float *logits) {
    for (int at = 0; at < L; at += chunk) {
        const int c = chunk < L - at ? chunk : L - at;
        if (pn_qwen4exp_cuda_prefill(g, ids + at, c, at + c == L ? logits : NULL, NULL) != 0)
            return -1;
    }
    return 0;
}

/* Each die's used MiB; returns the largest. */
static size_t report_dies(const int *dies) {
    size_t most = 0;
#ifdef USE_CUDA
    for (int d = 0; d < 6; d++) {
        size_t free_b = 0, total_b = 0;
        if (fc_cuda_probe_device(dies[d], &free_b, &total_b) == 0) {
            printf("  die %d: %zu MiB used of %zu\n", dies[d], (total_b - free_b) >> 20, total_b >> 20);
            most = (total_b - free_b) >> 20 > most ? (total_b - free_b) >> 20 : most;
        }
    }
#else
    (void)dies;
#endif
    return most;
}

/* REF_DIR/ref_L<L>.tsv: read into r (0) or write r (when it was just made); -1 if absent. */
static int ref_file(ref_t *r, int L, int n_gen, int write) {
    const char *dir = getenv("REF_DIR");
    char path[1024];
    if (!dir || !dir[0])
        return -1;
    snprintf(path, sizeof(path), "%s/ref_L%d.tsv", dir, L);
    FILE *f = fopen(path, write ? "w" : "r");
    if (!f)
        return -1;
    int rc = 0;
    if (write) {
        fprintf(f, "%s\n", pn_qwen4exp_kv_name(r->kv));
        for (int t = 0; t < n_gen; t++)
            fprintf(f, "%u\t%.9g\t%.9g\n", r->id[t], r->lp[t], r->gap[t]);
    } else {
        char name[16] = { 0 };
        rc = fscanf(f, "%15s", name) == 1 && (r->kv = pn_qwen4exp_kv_parse(name)) >= 0 ? 0 : -1;
        for (int t = 0; rc == 0 && t < n_gen; t++)
            rc = fscanf(f, "%u %lf %lf", &r->id[t], &r->lp[t], &r->gap[t]) == 3 ? 0 : -1;
        if (rc != 0)
            r->kv = -1;
    }
    fclose(f);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 8 && argc != 9) {
        fprintf(stderr, "usage: %s model engram prompt_ids lens n_gen dies kvs [chunk]\n", argv[0]);
        return 2;
    }
    static uint32_t file[MAX_FILE];
    static ref_t refs[MAX_LENS];
    int lens[MAX_LENS], dies[6], kvs[MAX_KV], n_kv = 0;
    const int nf = read_ints(argv[3], file, MAX_FILE), nl = parse_ints(argv[4], lens, MAX_LENS);
    const int n_gen = atoi(argv[5]), chunk = argc == 9 ? atoi(argv[8]) : PN_QWEN4EXP_CUDA_CHUNK;
    for (char *t = strtok(argv[7], ","); t && n_kv < MAX_KV; t = strtok(NULL, ","))
        if ((kvs[n_kv++] = pn_qwen4exp_kv_parse(t)) < 0) {
            fprintf(stderr, "unknown KV type %s\n", t);
            return 2;
        }
    if (nf <= 0 || nl <= 0 || n_gen < 1 || n_gen > MAX_GEN || chunk < 1 || n_kv < 1 ||
        parse_ints(argv[6], dies, 6) != 6) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }
    pn_gguf_file *gg = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    const int V = m->hp.n_vocab;
    int max_len = 0;
    for (int i = 0; i < nl; i++) {
        refs[i].kv = -1;
        if (ref_file(&refs[i], lens[i], n_gen, 0) == 0)
            printf("reference L=%d: %s (REF_DIR)\n", lens[i], pn_qwen4exp_kv_name(refs[i].kv));
        max_len = lens[i] > max_len ? lens[i] : max_len;
    }
    float *lg = malloc((size_t)V * sizeof(float));
    uint32_t *ids = malloc((size_t)max_len * sizeof(uint32_t));
    if (!lg || !ids)
        return 1;
    for (int i = 0; i < max_len; i++)
        ids[i] = file[i % nf];
    int fail = 0;
    for (int ki = 0; ki < n_kv; ki++) {
        const int kv = kvs[ki];
        const char *kn = pn_qwen4exp_kv_name(kv);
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
        o.kv_type = kv;
        o.chunk = chunk;
        o.cap = lens[0] + n_gen + 1;
        double t0 = now();
        pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
        const int most = g ? pn_qwen4exp_cuda_max_cap(g) : -1;
        pn_qwen4exp_cuda_free(g);
        const int fit_len = most > 0 ? (most - n_gen - 1) / 4096 * 4096 : 0;
        o.cap = fit_len > 0 ? fit_len + n_gen + 1 : o.cap;
        g = most > 0 ? pn_qwen4exp_cuda_new(m, &o) : NULL;
        printf("FIT kv=%s max_cap=%d loaded=%s cap %d (%.1f s)\n", kn, most, g ? "yes" : "NO", o.cap,
               now() - t0);
        if (most > 0)
            printf("@assay metric step=0 max_cap=%d loaded_cap=%d\n", most, g ? o.cap : 0);
        fflush(stdout);
        if (!g) {
            fail = 1;
            continue;
        }
        for (int li = 0; li < nl; li++) {
            const int L = lens[li];
            if (L + n_gen + 1 > o.cap) {
                printf("SKIP kv=%s L=%d: past the fit\n", kn, L);
                continue;
            }
            ref_t *r = &refs[li];
            const int is_ref = r->kv < 0;
            t0 = now();
            int ok = pn_qwen4exp_cuda_reset(g) == 0 && prefill(g, ids, L, chunk, lg) == 0;
            const double t1 = now();
            if (ok)
                printf("PREFILL kv=%s L=%d s=%.1f tok/s=%.1f\n", kn, L, t1 - t0, L / (t1 - t0));
            int same = 0, ties = 0, flips = 0, over = 0;
            double mx = 0.0, sum = 0.0;
            for (int t = 0; ok && t < n_gen; t++) {
                if (qwen4exp_first_nonfinite(lg, (size_t)V) >= 0) {
                    ok = 0;
                    break;
                }
                double lp_top, gap, lp_id;
                const int a = top(lg, V, &lp_top, &gap, is_ref ? 0 : (int)r->id[t], &lp_id);
                if (is_ref) {
                    r->id[t] = (uint32_t)a;
                    r->lp[t] = lp_top;
                    r->gap[t] = gap;
                } else {
                    same += (uint32_t)a == r->id[t];
                    if ((uint32_t)a != r->id[t])
                        *(r->gap[t] < TIE_GAP ? &ties : &flips) += 1;
                    const double d = fabs(lp_id - r->lp[t]);
                    mx = d > mx ? d : mx;
                    sum += d;
                    over += d > LP_TOL;
                    if (d > LP_TOL)
                        printf("DRIFTPOS kv=%s L=%d t=%d ref_id=%u ref_lp=%.3e ref_gap=%.3g id=%d "
                               "lp_id=%.3e d=%.3e\n", kn, L, t, r->id[t], r->lp[t], r->gap[t], a,
                               lp_id, d);
                }
                if (t + 1 < n_gen)
                    ok = pn_qwen4exp_cuda_step(g, r->id[t], lg, NULL) == 0;
            }
            const double t2 = now();
            if (ok && n_gen > 1)
                printf("DECODE kv=%s L=%d n=%d ms/token=%.1f tok/s=%.2f\n", kn, L, n_gen - 1,
                       1e3 * (t2 - t1) / (n_gen - 1), (n_gen - 1) / (t2 - t1));
            const double pf_tps = L / (t1 - t0), dc_tps = n_gen > 1 ? (n_gen - 1) / (t2 - t1) : 0.0;
            if (ok && is_ref) {
                r->kv = kv;
                ref_file(r, L, n_gen, 1);
                printf("@assay metric step=%d prefill_tps=%.2f decode_tps=%.3f\n", L, pf_tps, dc_tps);
            } else if (ok) {
                printf("DRIFT kv=%s L=%d ref=%s ids=%d/%d near_tie=%d flips=%d lp_max=%.3e "
                       "lp_mean=%.3e over=%d\n", kn, L, pn_qwen4exp_kv_name(r->kv), same, n_gen, ties,
                       flips, mx, sum / n_gen, over);
                printf("@assay metric step=%d prefill_tps=%.2f decode_tps=%.3f kv_lp_max=%.4g "
                       "kv_lp_mean=%.4g kv_flips=%d kv_near_tie=%d kv_over_tol=%d\n", L, pf_tps, dc_tps,
                       mx, sum / n_gen, flips, ties, over);
            }
            if (!ok) {
                printf("FAILED kv=%s L=%d\n", kn, L);
                fail = 1;
            }
            fflush(stdout);
        }
        printf("@assay metric step=0 die_mib_max=%zu\n", report_dies(dies));
        pn_qwen4exp_cuda_free(g);
    }
    printf("RESULT %s\n", fail ? "FAIL (see above)" : "DONE");
    free(lg);
    free(ids);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return fail;
}
