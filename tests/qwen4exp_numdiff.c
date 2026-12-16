#define _GNU_SOURCE   /* sigaction / siginfo_t under -std=c11 */
/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 G3 on the real model: where does the K80's disagreement with llama.cpp come from?
 * Two CPU sessions on the same prompt + llama.cpp's greedy ids (teacher forced):
 *   fp32     fp32 activations: what the K80 kernels compute (G3's reference)
 *   ggml     oracle mode: llama.cpp's CPU rounding (activations quantized to Q8_0 before a
 *            Q8_0 matvec), the G1 oracle
 * per generated position it prints both sessions' log-probabilities at llama.cpp's top-2 ids next to
 * llama.cpp's own (p<k>.top2.tsv: gen, chosen id, id1, logprob1, id2, logprob2 as dumped), then
 * the largest and mean |logprob error| of each session, and per trunk layer the relative residual
 * difference fp32 vs ggml (max over positions, and at gen position -g).
 * It stops with an error on the first NaN / Inf in a session's logits or any layer's residual
 * (bit test; the fast-math build uses it too), naming session, position and layer.
 *
 * Usage: qwen4exp_numdiff [-t threads] [-g gen_pos] [-F] [-I] <model.gguf> <engram | -> <dir> k [k ...]
 *   -F: fp32 session only (the fast-math build: no oracle session is allowed in that process)
 *   -I: the fp32 session keeps f16 indexer keys (the K80 runner's idx_f16 = 1); default fp32
 *   dir: p<k>.prompt_ids, p<k>.gen_ids, p<k>.top2.tsv (G1 t6 run); params.tsv gives n_ctx / threads.
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#endif

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp_forward.h"
#include "qwen4exp_finite.h"

#define MAX_IDS 65536

static int read_ints(const char *path, int *out, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int n = 0, c, v = 0, in = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            in = 1;
        } else {
            if (in && n < cap)
                out[n++] = v;
            v = in = 0;
        }
    }
    if (in && n < cap)
        out[n++] = v;
    fclose(f);
    return n;
}

static int g_threads = 1;
static int g_gen_pos = -1;

/* log softmax of x at id */
static double logprob_at(const float *x, size_t n, double lse, int id) {
    (void)n;
    return (double)x[id] - lse;
}

static double lse_of(const float *x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; i++)
        if (x[i] > mx)
            mx = x[i];
    double z = 0.0;
    for (size_t i = 0; i < n; i++)
        z += exp((double)x[i] - (double)mx);
    return (double)mx + log(z);
}

static int argmax(const float *x, size_t n) {
    size_t a = 0;
    for (size_t i = 1; i < n; i++)
        if (x[i] > x[a])
            a = i;
    return (int)a;
}

static int check_finite(const char *who, const pn_qwen4exp_session *s, const float *lg, size_t V,
                        int n_layer, size_t hcd, int pos) {
    int bad = 0;
    for (int il = 0; il < n_layer; il++) {
        const float *x = pn_qwen4exp_session_layer_out(s, il);
        const long e = x ? qwen4exp_first_nonfinite(x, hcd) : -1;
        if (e >= 0) {
            printf("NONFINITE %s residual at pos %d after layer %d (elem %ld)\n", who, pos, il, e);
            bad = 1;
            break;
        }
    }
    const long i = qwen4exp_first_nonfinite(lg, V);
    if (i >= 0) {
        printf("NONFINITE %s logits at pos %d, id %ld%s\n", who, pos, i,
               bad ? "" : " (all trunk layers finite: the head mixer or lm_head)");
        bad = 1;
    }
    return bad ? -1 : 0;
}

static int g_idx_f16;

static int one(const pn_qwen4exp_model *m, const char *dir, int k, int fp32_only) {
    static int ids[MAX_IDS], gen[1024];
    char path[700];
    snprintf(path, sizeof(path), "%s/p%d.prompt_ids", dir, k);
    const int n = read_ints(path, ids, MAX_IDS);
    snprintf(path, sizeof(path), "%s/p%d.gen_ids", dir, k);
    const int n_gen = read_ints(path, gen, 1024);
    if (n <= 0 || n_gen <= 0)
        return 1;
    /* llama.cpp's dump: gen, chosen id, id1, logprob1, id2, logprob2 */
    static int ref_id1[1024], ref_id2[1024];
    static double ref_lp1[1024], ref_lp2[1024];
    int have_ref = 0;
    snprintf(path, sizeof(path), "%s/p%d.top2.tsv", dir, k);
    FILE *tf = fopen(path, "r");
    if (tf) {
        int g, chosen;
        while (have_ref < 1024 && fscanf(tf, "%d %d %d %lf %d %lf", &g, &chosen, &ref_id1[have_ref],
                                         &ref_lp1[have_ref], &ref_id2[have_ref],
                                         &ref_lp2[have_ref]) == 6)
            have_ref++;
        fclose(tf);
    }
    snprintf(path, sizeof(path), "%s/params.tsv", dir);
    int ctx = 12288, thr = 6;
    FILE *pf = fopen(path, "r");
    if (pf) {
        char key[64];
        int v;
        while (fscanf(pf, "%63s", key) == 1) {
            if ((!strcmp(key, "n_ctx") || !strcmp(key, "threads")) && fscanf(pf, "%d", &v) == 1) {
                if (!strcmp(key, "n_ctx"))
                    ctx = v;
                else
                    thr = v;
            } else {
                int c;
                while ((c = fgetc(pf)) != EOF && c != '\n')
                    ;
            }
        }
        fclose(pf);
    }
    const size_t V = (size_t)m->hp.n_vocab, hcd = (size_t)m->hp.hc_count * (size_t)m->hp.n_embd;
    const int NL = m->hp.n_layer;
    const int cap = n + n_gen + 1;
    pn_qwen4exp_session *sf = pn_qwen4exp_session_new(m, cap);
    pn_qwen4exp_session *sg = fp32_only ? NULL : pn_qwen4exp_session_new_ex(m, cap, PN_QWEN4EXP_NUMERICS_GGML_CPU);
    float *lf = malloc(V * sizeof(float)), *lo = malloc(V * sizeof(float));
    double *lay_max = calloc((size_t)NL, sizeof(double)), *lay_at = calloc((size_t)NL, sizeof(double));
    if (!sf || (!fp32_only && !sg) || !lf || !lo || !lay_max || !lay_at) {
        fprintf(stderr, "qwen4exp_numdiff: session setup failed\n");
        return 1;
    }
    if (pn_qwen4exp_session_set_idx_f16(sf, g_idx_f16) != 0)
        return 1;
    printf("fp32 session indexer keys: %s\n", g_idx_f16 ? "f16" : "fp32");
    if (sg) {
        pn_qwen4exp_oracle *o = pn_qwen4exp_session_oracle(sg);
        pn_qwen4exp_oracle_set_threads(o, g_threads);
        pn_qwen4exp_oracle_set_reference(o, ctx, thr);
    }
    printf("p%d prompt %d gen %d (llama.cpp top2 rows %d)\n", k, n, n_gen, have_ref);
    printf("gen\tref_id\tllama_lp1\tfp32_id\tfp32_lp@ref1\tggml_id\tggml_lp@ref1\tfp32_gap\tggml_gap\tllama_gap\n");
    double ef_max = 0, eo_max = 0, ef_sum = 0, eo_sum = 0;
    int ne = 0, rc = 0, fp32_diff = 0, ggml_diff = 0;
    for (int p = 0; p < n + n_gen - 1 && rc == 0; p++) {
        const int tok = p < n ? ids[p] : gen[p - n];
        rc = pn_qwen4exp_session_step(sf, (uint32_t)tok, lf, NULL);
        if (rc == 0 && sg)
            rc = pn_qwen4exp_session_step(sg, (uint32_t)tok, lo, NULL);
        if (rc) {
            fprintf(stderr, "step failed at pos %d\n", p);
            break;
        }
        if (check_finite("fp32", sf, lf, V, NL, hcd, p) || (sg && check_finite("ggml", sg, lo, V, NL, hcd, p))) {
            rc = -1;
            break;
        }
        const int g = p + 1 - n;
        if (g < 0)
            continue;
        if (sg) {
            for (int il = 0; il < NL; il++) {
                const float *a = pn_qwen4exp_session_layer_out(sf, il), *b = pn_qwen4exp_session_layer_out(sg, il);
                double d = 0, nb = 0;
                for (size_t i = 0; i < hcd; i++) {
                    d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
                    nb += (double)b[i] * b[i];
                }
                const double rel = sqrt(d / (nb + 1e-30));
                if (rel > lay_max[il])
                    lay_max[il] = rel;
                if (g == g_gen_pos)
                    lay_at[il] = rel;
            }
        }
        const double zf = lse_of(lf, V), zo = sg ? lse_of(lo, V) : 0.0;
        const int af = argmax(lf, V), ao = sg ? argmax(lo, V) : -1;
        const int r1 = g < have_ref ? ref_id1[g] : gen[g], r2 = g < have_ref ? ref_id2[g] : -1;
        const double ef = g < have_ref ? fabs(logprob_at(lf, V, zf, r1) - ref_lp1[g]) : 0.0;
        const double eo = sg && g < have_ref ? fabs(logprob_at(lo, V, zo, r1) - ref_lp1[g]) : 0.0;
        if (g < have_ref) {
            ef_max = fmax(ef_max, ef);
            ef_sum += ef;
            eo_max = fmax(eo_max, eo);
            eo_sum += eo;
            ne++;
        }
        fp32_diff += af != gen[g];
        ggml_diff += sg && ao != gen[g];
        /* gaps of the top-2 in each session's own logits, llama.cpp's from its logprobs */
        float f2 = -FLT_MAX, o2 = -FLT_MAX;
        for (size_t i = 0; i < V; i++) {
            if ((int)i != af && lf[i] > f2)
                f2 = lf[i];
            if (sg && (int)i != ao && lo[i] > o2)
                o2 = lo[i];
        }
        printf("%d\t%d\t%.7f\t%d\t%.7f\t%d\t%.7f\t%.4f\t%.4f\t%.4f\n", g, gen[g],
               g < have_ref ? ref_lp1[g] : 0.0, af,
               logprob_at(lf, V, zf, r1), ao, sg ? logprob_at(lo, V, zo, r1) : 0.0,
               (double)(lf[af] - f2), sg ? (double)(lo[ao] - o2) : 0.0,
               g < have_ref && r2 >= 0 ? ref_lp1[g] - ref_lp2[g] : 0.0);
    }
    if (rc == 0) {
        printf("SUMMARY p%d: argmax != llama.cpp id: fp32 %d, ggml %d of %d positions\n", k, fp32_diff,
               ggml_diff, n_gen);
        printf("SUMMARY p%d: |logprob - llama.cpp| at its top-1: fp32 max %.4g mean %.4g; ggml max %.4g mean %.4g (%d rows)\n",
               k, ef_max, ne ? ef_sum / ne : 0.0, eo_max, ne ? eo_sum / ne : 0.0, ne);
        if (sg) {
            printf("layer\trel_fp32_vs_ggml_max\trel_at_gen%d\n", g_gen_pos);
            for (int il = 0; il < NL; il++)
                printf("L%d\t%.4g\t%.4g\n", il, lay_max[il], lay_at[il]);
        }
    }
    pn_qwen4exp_session_free(sf);
    pn_qwen4exp_session_free(sg);
    free(lf);
    free(lo);
    free(lay_max);
    free(lay_at);
    return rc != 0;
}

#ifdef __linux__
/* A crash prints the fault address and a backtrace (binary offsets: addr2line -e <binary> -f <off>);
 * the box has no gdb. Built with -g -rdynamic. */
static void on_segv(int sig, siginfo_t *si, void *ctx) {
    (void)ctx;
    void *bt[48];
    char msg[96];
    const int n = snprintf(msg, sizeof(msg), "numdiff: signal %d at address %p\n", sig, si->si_addr);
    if (write(2, msg, (size_t)n) < 0)
        _exit(2);
    backtrace_symbols_fd(bt, backtrace(bt, 48), 2);
    _exit(139);
}
#endif

int main(int argc, char **argv) {
#ifdef __linux__
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
#endif
    int fp32_only = 0;
    while (argc > 1 && argv[1][0] == '-') {
        if (!strcmp(argv[1], "-F")) {
            fp32_only = 1;
            argv += 1;
            argc -= 1;
        } else if (!strcmp(argv[1], "-I")) {
            g_idx_f16 = 1;
            argv += 1;
            argc -= 1;
        } else if (argc > 2 && !strcmp(argv[1], "-t")) {
            g_threads = atoi(argv[2]);
            argv += 2;
            argc -= 2;
        } else if (argc > 2 && !strcmp(argv[1], "-g")) {
            g_gen_pos = atoi(argv[2]);
            argv += 2;
            argc -= 2;
        } else {
            break;
        }
    }
    if (argc < 5) {
        fprintf(stderr, "usage: %s [-t threads] [-g gen_pos] [-F] [-I] <model.gguf> <engram | -> <dir> k ...\n",
                argv[0]);
        return 2;
    }
    const char *engram = strcmp(argv[2], "-") ? argv[2] : NULL;
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, engram) : NULL;
    if (!m)
        return 1;
    int fail = 0;
    for (int i = 4; i < argc; i++)
        fail += one(m, argv[3], atoi(argv[i]), fp32_only);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_numdiff: %s\n", fail ? "FAIL" : "DONE");
    return fail != 0;
}
