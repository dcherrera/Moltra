/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 6.1, gate G3 on the real model: the K80 forward (any layout) against
 *   ref <dir> [k ...]      llama.cpp's greedy ids (p<k>.prompt_ids, p<k>.gen_ids; the G1 dumps):
 *                          REPORTED (PASS / TIE / INFO), not gated: the real-model G3 rule is the K80
 *                          against the fp32 CPU reference (tests/qwen4exp_g3_compare on the logprob
 *                          files G3_LOGPROBS writes here and qwen4exp_numdiff writes for the CPU);
 *   cpu <n_gen> <ids> ...  the CPU reference (fp32) on prompt files: logits relative error per
 *                          position (max |gpu - cpu| / max |cpu|) and the same greedy rule with
 *                          the CPU's gap;
 *   bench <n_gen> <ids> greedy|sampled
 *                          decode tok/s at 1 user after the prompt (sampled: temp 1.0, top-k 20,
 *                          top-p 0.95, fixed seed; host sampling included);
 *   prefill <L> <ids> <chunk> <reps>
 *                          chunked prefill tok/s of the ids repeated to L, reps times, and the last
 *                          logit row's hash (placements compared bit for bit).
 * Every mode prints each die's used memory after the run (the peak: nothing is freed in it).
 * ref also prints "@assay metric step=<prompt tokens> prompt_tps decode_tps llama_mismatch" per prompt,
 * and a hash of every logit row it reads (FNV-1a over the float bits), so two placements of the
 * same weights can be checked bit for bit.
 * Usage: qwen4exp_g3 [-l stages,ranks,engram] [-c cap] [-f idx_f16] [-k fp32|f16|q8|q4|q8w]
 *                    [-p chunk] [-H 0|1] [-W 0|1] [-E 0|1] [-B 0|1] <model.gguf> <engram | -> <mode> ...
 *   -H 1: token_embd and lm_head on the trunk (opts.trunk_head); -W 1: Q8_0 HC mixers widened
 *       to F32 (opts.hc_widen); -E 1: Q8_0 experts in the 288-B layout (opts.moe_q80_wide);
 *       -B 1: a cuBLAS handle per die (opts.keep_cublas). All 0 by default
 *   -k: the K / V cache format (opts.kv_type); ref mode loads the device copy once for all
 *       prompts (cap = the longest prompt + its gen ids) and resets it between them
 *   -l: devices 0.. in order (stage s rank p = s * ranks + p; engram dies after); default 1,1,0
 *   -p: how ref and bench feed the prompt: chunk > 0 = batched prefill calls of chunk tokens
 *       (pass rows = chunk), 0 = one-token steps with no pass scratch (pass rows 1); unset =
 *       steps on the default pass rows
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "cuda/fc_cuda.h"
#include "qwen4exp_finite.h"

#define MAX_IDS 65536
#define TIE_GAP 0.05f

static pn_qwen4exp_cuda_opts g_opts;
static int g_chunk = -1;   /* -p: > 0 prefill calls of this many tokens; 0 steps, pass rows 1; -1 unset */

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

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int argmax(const float *x, size_t n, float *gap) {
    size_t b = 0;
    for (size_t i = 1; i < n; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    for (size_t i = 0; i < n; i++)
        if (i != b && x[i] > second)
            second = x[i];
    *gap = x[b] - second;
    return (int)b;
}

static pn_qwen4exp_cuda *open_gpu(const pn_qwen4exp_model *m, int cap) {
    pn_qwen4exp_cuda_opts o = g_opts;
    if (o.cap < cap)
        o.cap = cap;
    return pn_qwen4exp_cuda_new(m, &o);
}

/* The prompt ids[0..n) into gpu (-p: prefill calls or steps); the last token's logits in lg. */
static int feed_prompt(pn_qwen4exp_cuda *gpu, const int *ids, int n, float *lg) {
    static uint32_t chunk[PN_QWEN4EXP_CUDA_CHUNK];
    int rc = 0;
    for (int at = 0; at < n && rc == 0;) {
        const int c = g_chunk <= 0 ? 1 : n - at < g_chunk ? n - at : g_chunk;
        if (c == 1) {
            rc = pn_qwen4exp_cuda_step(gpu, (uint32_t)ids[at], at == n - 1 ? lg : NULL, NULL);
        } else {
            for (int i = 0; i < c; i++)
                chunk[i] = (uint32_t)ids[at + i];
            rc = pn_qwen4exp_cuda_prefill(gpu, chunk, c, at + c == n ? lg : NULL, NULL);
        }
        at += c;
    }
    return rc;
}

/* Each die's used memory (total - free), MiB. */
static void report_memory(void) {
    const int n = g_opts.n_stage * g_opts.n_rank + g_opts.n_engram;
    for (int d = 0; d < n; d++) {
        const int dev = d < g_opts.n_stage * g_opts.n_rank ? g_opts.stage_device[d]
                                                           : g_opts.engram_device[d - g_opts.n_stage * g_opts.n_rank];
        size_t free_b = 0, total_b = 0;
        if (fc_cuda_probe_device(dev, &free_b, &total_b) == 0)
            printf("  device %d: %zu MiB used of %zu\n", dev, (total_b - free_b) >> 20, total_b >> 20);
    }
}

/* log-softmax of x at the top-2 ids (llama.cpp's top2.tsv carries the same pairs). */
static void top2_logprobs(const float *x, size_t n, int *id1, float *lp1, int *id2, float *lp2) {
    int a = 0, b = -1;
    for (size_t i = 1; i < n; i++)
        if (x[i] > x[a])
            a = (int)i;
    for (size_t i = 0; i < n; i++)
        if ((int)i != a && (b < 0 || x[i] > x[b]))
            b = (int)i;
    double z = 0.0;
    for (size_t i = 0; i < n; i++)
        z += exp((double)x[i] - (double)x[a]);
    const double lse = (double)x[a] + log(z);
    *id1 = a;
    *id2 = b;
    *lp1 = (float)((double)x[a] - lse);
    *lp2 = (float)((double)x[b] - lse);
}

/* The G1 rule against llama.cpp's greedy ids. G3_LOGPROBS=<dir>: also write p<k>.k80.tsv
 * (gen, id1, logprob1, id2, logprob2, logprob of the reference id) beside the G1 files' top2.tsv. */
/* Prompt k's ids and gen ids from dir; n (and n_gen) or -1 when absent. */
static int ref_files(const char *dir, int k, int *ids, int *gen, int *n_gen) {
    char path[700];
    snprintf(path, sizeof(path), "%s/p%d.prompt_ids", dir, k);
    const int n = read_ints(path, ids, MAX_IDS);
    snprintf(path, sizeof(path), "%s/p%d.gen_ids", dir, k);
    *n_gen = read_ints(path, gen, 1024);
    return n > 0 && *n_gen > 0 ? n : -1;
}

/* FNV-1a 64 over n bytes, continuing from h. */
static uint64_t fnv1a(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 0x100000001b3ULL;
    return h;
}

static int ref_one(const pn_qwen4exp_model *m, pn_qwen4exp_cuda *gpu, const char *dir, int k) {
    static int ids[MAX_IDS], gen[1024];
    char path[700];
    int n_gen = 0;
    const int n = ref_files(dir, k, ids, gen, &n_gen);
    if (n <= 0)
        return -1;
    const size_t V = (size_t)m->hp.n_vocab;
    float *lg = malloc(V * sizeof(float));
    if (!lg || pn_qwen4exp_cuda_reset(gpu) != 0) {
        free(lg);
        return 1;
    }
    const double t0 = now();
    int rc = 0, first = -1, later = 0, tie = 0;
    float first_gap = 0.0f;
    uint64_t hash = 0xcbf29ce484222325ULL;
    const char *lpdir = getenv("G3_LOGPROBS");
    FILE *lpf = NULL;
    if (lpdir) {
        snprintf(path, sizeof(path), "%s/p%d.k80.tsv", lpdir, k);
        lpf = fopen(path, "w");
    }
    rc = feed_prompt(gpu, ids, n, lg);
    const double t1 = now();
    for (int g = 0; g < n_gen && rc == 0; g++) {
        float gap;
        if (qwen4exp_first_nonfinite(lg, V) >= 0) {
            fprintf(stderr, "p%d gen %d: non-finite K80 logits\n", k, g);
            rc = -1;
            break;
        }
        hash = fnv1a(hash, lg, V * sizeof(float));
        if (lpf) {
            int i1, i2;
            float l1, l2;
            top2_logprobs(lg, V, &i1, &l1, &i2, &l2);
            fprintf(lpf, "%d\t%d\t%.9g\t%d\t%.9g\t%.9g\n", g, i1, l1, i2, l2,
                    l1 - (lg[i1] - lg[gen[g]]));
        }
        if (argmax(lg, V, &gap) != gen[g]) {
            if (first < 0) {
                first = g;
                first_gap = gap;
                tie = gap < TIE_GAP;
            } else {
                later++;
            }
        }
        if (g + 1 < n_gen)
            rc = pn_qwen4exp_cuda_step(gpu, (uint32_t)gen[g], lg, NULL);
    }
    const double t2 = now();
    if (lpf)
        fclose(lpf);
    printf("p%d  prompt %d (chunk %d)  gen %d  ", k, n, g_chunk > 0 ? g_chunk : 1, n_gen);
    if (first < 0)
        printf("ids identical");
    else
        printf("first divergence at gen %d: K80 top-2 gap %.4g; %d later mismatches teacher-forced",
               first, first_gap, later);
    printf("  prompt %.1f s, decode %.1f ms/token  %s\n", t1 - t0, 1e3 * (t2 - t1) / n_gen,
           rc ? "ERROR" : first < 0 ? "PASS" : tie ? "TIE" : "INFO");
    if (rc == 0)
        printf("@assay metric step=%d prompt_tps=%.3f decode_tps=%.3f llama_mismatch=%d\n", n,
               n / (t1 - t0), n_gen / (t2 - t1), first < 0 ? 0 : 1 + later);
    printf("logits_hash p%d %016llx (%d rows)\n", k, (unsigned long long)hash, n_gen);
    if (k == 1)
        report_memory();
    free(lg);
    return rc != 0;   /* a divergence from llama.cpp is information; the gate is tests/qwen4exp_g3_compare */
}

/* K80 vs the CPU reference on one prompt file, then n_gen greedy tokens. */
static int cpu_one(const pn_qwen4exp_model *m, const char *file, int n_gen) {
    static int ids[MAX_IDS];
    const int n = read_ints(file, ids, MAX_IDS);
    const size_t V = (size_t)m->hp.n_vocab;
    float *lc = malloc(V * sizeof(float)), *lg = malloc(V * sizeof(float));
    pn_qwen4exp_session *cpu = n > 0 ? pn_qwen4exp_session_new(m, n + n_gen + 1) : NULL;
    pn_qwen4exp_cuda *gpu = cpu ? open_gpu(m, n + n_gen + 1) : NULL;
    int rc = gpu && lc && lg ? 0 : -1, same = 0, first = -1, tie = 0;
    float worst = 0.0f, first_gap = 0.0f;
    uint32_t tok = n > 0 ? (uint32_t)ids[0] : 0;
    for (int p = 0; p < n + n_gen && rc == 0; p++) {
        rc = pn_qwen4exp_session_step(cpu, tok, lc, NULL) | pn_qwen4exp_cuda_step(gpu, tok, lg, NULL);
        if (rc == 0 && (qwen4exp_first_nonfinite(lc, V) >= 0 || qwen4exp_first_nonfinite(lg, V) >= 0)) {
            fprintf(stderr, "%s pos %d: non-finite logits (cpu %ld, k80 %ld)\n", file, p,
                    qwen4exp_first_nonfinite(lc, V), qwen4exp_first_nonfinite(lg, V));
            rc = -1;
            break;
        }
        float diff = 0.0f, mag = 1e-30f, gc, gg;
        for (size_t i = 0; i < V; i++) {
            diff = fmaxf(diff, fabsf(lg[i] - lc[i]));
            mag = fmaxf(mag, fabsf(lc[i]));
        }
        if (first < 0)
            worst = fmaxf(worst, diff / mag);
        const int ic = argmax(lc, V, &gc), ig = argmax(lg, V, &gg);
        if (p + 1 >= n) {
            same += ic == ig;
            if (ic != ig && first < 0) {
                first = p + 1 - n;
                first_gap = gc;
                tie = gc < TIE_GAP;
            }
        }
        tok = p + 1 < n ? (uint32_t)ids[p + 1] : (uint32_t)ic;
    }
    printf("%s  prompt %d  gen %d  logits rel %.3g (to the first divergence)  greedy %d/%d same",
           file, n, n_gen, worst, same, n_gen + 1);
    if (first >= 0)
        printf(", first divergence at gen %d (CPU top-2 gap %.4g)", first, first_gap);
    printf("  %s\n", rc ? "ERROR" : first < 0 ? "PASS" : tie ? "TIE" : "FAIL");
    pn_qwen4exp_cuda_free(gpu);
    pn_qwen4exp_session_free(cpu);
    free(lc);
    free(lg);
    return rc || (first >= 0 && !tie);
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static float uniform01(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (float)(g_rng >> 40) / (float)(1ull << 24);
}

/* temp 1.0, top-k 20, top-p 0.95 */
static int sample(const float *lg, size_t V) {
    enum { K = 20 };
    int top[K];
    float val[K], pr[K], sum = 0.0f, acc = 0.0f;
    for (int j = 0; j < K; j++) {
        top[j] = -1;
        val[j] = -FLT_MAX;
    }
    for (size_t i = 0; i < V; i++) {
        if (lg[i] <= val[K - 1])
            continue;
        int j = K - 1;
        while (j > 0 && lg[i] > val[j - 1]) {
            val[j] = val[j - 1];
            top[j] = top[j - 1];
            j--;
        }
        val[j] = lg[i];
        top[j] = (int)i;
    }
    for (int j = 0; j < K; j++)
        sum += pr[j] = expf(val[j] - val[0]);
    int keep = 0;
    for (; keep < K && acc < 0.95f * sum; keep++)
        acc += pr[keep];
    float r = uniform01() * acc;
    for (int j = 0; j < keep; j++)
        if ((r -= pr[j]) <= 0.0f)
            return top[j];
    return top[0];
}

static int bench(const pn_qwen4exp_model *m, const char *file, int n_gen, int sampled) {
    static int ids[MAX_IDS];
    const int n = read_ints(file, ids, MAX_IDS);
    const size_t V = (size_t)m->hp.n_vocab;
    float *lg = malloc(V * sizeof(float));
    pn_qwen4exp_cuda *gpu = n > 0 && lg ? open_gpu(m, n + n_gen) : NULL;
    if (!gpu)
        return 1;
    int rc = 0;
    const double t0 = now();
    rc = feed_prompt(gpu, ids, n, lg);
    const double t1 = now();
    for (int g = 0; g < n_gen && rc == 0; g++) {
        float gap;
        const int tok = sampled ? sample(lg, V) : argmax(lg, V, &gap);
        rc = pn_qwen4exp_cuda_step(gpu, (uint32_t)tok, lg, NULL);
    }
    const double t2 = now();
    printf("bench %s  prompt %d (%.1f s, %.1f tok/s as decode steps)  decode %d %s: %.2f tok/s "
           "(%.1f ms/token)%s\n", file, n, t1 - t0, n / (t1 - t0), n_gen, sampled ? "sampled" : "greedy",
           n_gen / (t2 - t1), 1e3 * (t2 - t1) / n_gen, rc ? "  ERROR" : "");
    report_memory();
    pn_qwen4exp_cuda_free(gpu);
    free(lg);
    return rc;
}

/* Chunked prefill of the prompt file's ids repeated to L, reps times on one device copy (reset
 * between): tok/s per rep and the hash of the last logit row (the same bits every rep). */
static int prefill_bench(const pn_qwen4exp_model *m, const char *file, int L, int chunk, int reps) {
    static int ids[MAX_IDS];
    const int n = read_ints(file, ids, MAX_IDS);
    const size_t V = (size_t)m->hp.n_vocab;
    float *lg = malloc(V * sizeof(float));
    uint32_t *seq = L > 0 ? malloc((size_t)L * sizeof(uint32_t)) : NULL;
    pn_qwen4exp_cuda *gpu = n > 0 && lg && seq && chunk > 0 ? open_gpu(m, L + 1) : NULL;
    int rc = gpu ? 0 : 1;
    for (int i = 0; gpu && i < L; i++)
        seq[i] = (uint32_t)ids[i % n];
    for (int r = 0; r < reps && rc == 0; r++) {
        rc = pn_qwen4exp_cuda_reset(gpu);
        const double t0 = now();
        for (int at = 0; at < L && rc == 0; at += chunk) {
            const int c = chunk < L - at ? chunk : L - at;
            rc = pn_qwen4exp_cuda_prefill(gpu, seq + at, c, at + c == L ? lg : NULL, NULL);
        }
        const double t1 = now();
        const uint64_t h = fnv1a(0xcbf29ce484222325ULL, lg, V * sizeof(float));
        printf("prefill rep %d  L %d  chunk %d: %.1f s, %.2f tok/s  logits_hash %016llx%s\n", r, L, chunk,
               t1 - t0, L / (t1 - t0), (unsigned long long)h, rc ? "  ERROR" : "");
    }
    if (gpu)
        report_memory();
    pn_qwen4exp_cuda_free(gpu);
    free(seq);
    free(lg);
    return rc != 0;
}

static int parse_layout(const char *s) {
    int st = 1, rk = 1, en = 0;
    if (sscanf(s, "%d,%d,%d", &st, &rk, &en) != 3)
        return -1;
    memset(&g_opts, 0, sizeof(g_opts));
    g_opts.n_stage = st;
    g_opts.n_rank = rk;
    g_opts.n_engram = en;
    for (int i = 0; i < st * rk && i < 2 * PN_QWEN4EXP_CUDA_MAX_STAGES; i++)
        g_opts.stage_device[i] = i;
    for (int i = 0; i < en && i < PN_QWEN4EXP_CUDA_MAX_SHARDS; i++)
        g_opts.engram_device[i] = st * rk + i;
    return 0;
}

int main(int argc, char **argv) {
    int idx_f16 = 1, cap = 0, kv_type = PN_QWEN4EXP_KV_FP32, trunk_head = 0, hc_widen = 0;
    int moe_wide = 0, keep_cublas = 0;
    parse_layout("1,1,0");
    while (argc > 2 && argv[1][0] == '-') {
        if (!strcmp(argv[1], "-l") && parse_layout(argv[2]) != 0)
            return 2;
        if (!strcmp(argv[1], "-c"))
            cap = atoi(argv[2]);
        if (!strcmp(argv[1], "-f"))
            idx_f16 = atoi(argv[2]);
        if (!strcmp(argv[1], "-p")) {
            g_chunk = atoi(argv[2]);
            if (g_chunk < 0 || g_chunk > PN_QWEN4EXP_CUDA_CHUNK)
                return 2;
        }
        if (!strcmp(argv[1], "-k") && (kv_type = pn_qwen4exp_kv_parse(argv[2])) < 0)
            return 2;
        if (!strcmp(argv[1], "-H"))
            trunk_head = atoi(argv[2]);
        if (!strcmp(argv[1], "-W"))
            hc_widen = atoi(argv[2]);
        if (!strcmp(argv[1], "-E"))
            moe_wide = atoi(argv[2]);
        if (!strcmp(argv[1], "-B"))
            keep_cublas = atoi(argv[2]);
        argv += 2;
        argc -= 2;
    }
    g_opts.trunk_head = trunk_head;
    g_opts.hc_widen = hc_widen;
    g_opts.moe_q80_wide = moe_wide;
    g_opts.keep_cublas = keep_cublas;
    g_opts.cap = cap;
    g_opts.idx_f16 = idx_f16;
    g_opts.chunk = g_chunk > 0 ? g_chunk : g_chunk == 0 ? 1 : 0;
    g_opts.kv_type = kv_type;
    if (argc < 5) {
        fprintf(stderr, "usage: %s [-l stages,ranks,engram] [-c cap] [-f idx_f16] [-k kv] [-p chunk] <model.gguf> "
                        "<engram | -> ref <dir> [k ...] | cpu <n_gen> <ids> ... | "
                        "bench <n_gen> <ids> greedy|sampled | prefill <L> <ids> <chunk> <reps>\n", argv[0]);
        return 2;
    }
    const char *engram = strcmp(argv[2], "-") ? argv[2] : NULL, *mode = argv[3];
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, engram) : NULL;
    if (!m)
        return 1;
    printf("layout %d stage(s) x %d rank(s) + %d engram die(s), idx_f16 %d, KV %s, trunk_head %d, "
           "hc_widen %d, moe_q80_wide %d, keep_cublas %d\n", g_opts.n_stage, g_opts.n_rank,
           g_opts.n_engram, idx_f16, pn_qwen4exp_kv_name(kv_type), trunk_head, hc_widen, moe_wide,
           keep_cublas);
    int fail = 0, runs = 0;
    if (!strcmp(mode, "ref")) {
        static int ids[MAX_IDS], gen[1024];
        int want[65] = { 0 }, need = 0;
        for (int k = 1; k <= 64; k++) {
            want[k] = argc == 5;
            for (int i = 5; i < argc; i++)
                want[k] |= atoi(argv[i]) == k;
            int n_gen = 0;
            const int n = want[k] ? ref_files(argv[4], k, ids, gen, &n_gen) : -1;
            need = n > 0 && n + n_gen > need ? n + n_gen : need;
        }
        pn_qwen4exp_cuda *gpu = need > 0 ? open_gpu(m, need) : NULL;
        fail += need > 0 && !gpu;
        for (int k = 1; gpu && k <= 64; k++) {
            const int r = want[k] ? ref_one(m, gpu, argv[4], k) : -1;
            fail += r > 0;
            runs += r >= 0;
        }
        pn_qwen4exp_cuda_free(gpu);
    } else if (!strcmp(mode, "cpu")) {
        for (int i = 5; i < argc; i++, runs++)
            fail += cpu_one(m, argv[i], atoi(argv[4]));
    } else if (!strcmp(mode, "bench") && argc >= 7) {
        fail = bench(m, argv[5], atoi(argv[4]), !strcmp(argv[6], "sampled"));
        runs = 1;
    } else if (!strcmp(mode, "prefill") && argc >= 8) {
        fail = prefill_bench(m, argv[5], atoi(argv[4]), atoi(argv[6]), atoi(argv[7]));
        runs = 1;
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_g3 %s: %s (%d of %d runs fail)\n", mode, fail || !runs ? "FAIL" : "PASS", fail,
           runs);
    return fail || !runs;
}
