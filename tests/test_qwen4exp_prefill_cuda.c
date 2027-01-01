/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 prefill on the K80 forward (tiny model): pn_qwen4exp_cuda_prefill in chunks vs
 * one-token pn_qwen4exp_cuda_step on the same layout, and vs the fp32 CPU reference.
 *   - chunk schedules as test_qwen4exp_prefill: 1, odd sizes (indexer blocks straddle chunks),
 *     chunks ending around the last dense position (the tiny model's p = 10; the real model's
 *     2,050), the whole prompt; plus the forward's own pass limit (opts.chunk 16 splits a call);
 *   - passes of one token (schedule 1, or opts.chunk 1) must be the steps BIT FOR BIT;
 *   - longer passes: the last token's logits and every token's pre-head residual h within
 *     PF_TOL relative of the steps', log-probs within PF_LP, then N_AFTER greedy steps after the
 *     prefill teacher-forced on the steps' ids: same argmax at every position (a flip only
 *     where the steps' top-2 gap < PF_TIE_GAP, counted and printed, never hidden) and log-probs
 *     within PF_LP; with the fp32 indexer also the CPU reference's logits within G3_TOL;
 *   - layouts (2 x 1, 1 x 2, 2 x 2 + 2; devices from QWEN4EXP_G3_DEVICES): the chunked prefill's
 *     logits and h bit-identical to the chunked prefill on one die. The wide build (QWEN4EXP_TINY_WIDE,
 *     six GDN k-heads) runs only the layouts, plus 1 x 6 over three boards when six devices are listed;
 *   - overlap (2 x 1 and 2 x 2 + 2, passes of 16 tokens, no h): a prefill whose passes overlap their
 *     stages (opts.serial_prefill 0) leaves the bits of passes drained one by one: last logits,
 *     N_AFTER greedy steps and every rank's raw K / V cache bytes;
 *   - f16, Q8_0, Q4 and Q8W KV caches (opts.kv_type, fp32 indexer): the same rules, and against the
 *     CPU reference with the same KV type (pn_qwen4exp_session_set_kv_type) within G3_TOL; the
 *     layouts bit-identical to one die. Q4 / Q8W run with a 2-token sink and an 8-token window
 *     (set in main), so prompts past 8 tokens read the body;
 *   - a quantized cache is a step function of fp32 inputs that differ by rounding (chunked
 *     GEMMs vs step matvecs, the K80 vs the CPU): a value on a rounding boundary takes the other
 *     code and everything after it moves. A pair of runs that misses a rule above passes as a
 *     boundary flip (counted and printed, never hidden) only when both caches are read back and
 *     their first difference, in causal order (position, then layer), is at most FLIP_BLOCKS
 *     blocks of 32 whose values differ by at most one quantization step of their block; any
 *     other difference, or none, FAILS. Never for fp32 KV.
 * Red proof: tests/host/qwen4exp_prefill_cuda_red.sh.
 * Build (CUDA host): make USE_CUDA=1 tests/test_qwen4exp_prefill_cuda
 */
#include "lib/test.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "qwen4exp_tiny.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/prefill_cuda"
#define HCD (TINY_HC * TINY_N_EMBD)
#define V TINY_N_VOCAB
#define MAX_PROMPT 160
#define N_AFTER 16
#define CAP (MAX_PROMPT + N_AFTER + 1)
#define EDGE (TINY_IDX_TOP_K + 2)
#define PF_TOL 1e-4f       /* relative, logits / h: chunked pass vs steps */
#define PF_LP 1e-4f        /* absolute log-prob */
#define PF_TIE_GAP 1e-3f   /* steps' top-2 logit gap under which an argmax flip is a tie */
#define G3_TOL 1e-3f       /* vs the CPU reference (the 6.1 G3 rule on the tiny model) */
#define BAD 1e30f
#define KVD (TINY_N_HEAD_KV * TINY_HEAD_DIM)
#define FLIP_BLOCKS 2      /* blocks of 32 a boundary flip may move in its (position, layer) */
#ifdef QWEN4EXP_TINY_WIDE
#define WIDE_SHAPES 1      /* the wide build's layouts also run 1 stage x 6 ranks */
#else
#define WIDE_SHAPES 0
#endif

static int g_bad, g_ties, g_flips;
static int g_kv;   /* pn_qwen4exp_kv_type of every run (layout() and run_cpu) */
static int g_dev[16], g_n_dev = 1;

static void read_devices(void) {
    const char *e = getenv("QWEN4EXP_G3_DEVICES");
    g_n_dev = 0;
    while (e && *e && g_n_dev < 16) {
        g_dev[g_n_dev++] = atoi(e);
        e = strchr(e, ',');
        e = e ? e + 1 : NULL;
    }
    if (g_n_dev == 0)
        g_dev[g_n_dev++] = 0;
}

static pn_qwen4exp_cuda_opts layout(int n_stage, int n_rank, int n_engram, int idx_f16, int chunk) {
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = n_stage;
    o.n_rank = n_rank;
    o.n_engram = n_engram;
    for (int i = 0; i < n_stage * n_rank; i++)
        o.stage_device[i] = g_dev[i % g_n_dev];
    for (int i = 0; i < n_engram; i++)
        o.engram_device[i] = g_dev[(n_stage * n_rank + i) % g_n_dev];
    o.cap = CAP;
    o.idx_f16 = idx_f16;
    o.kv_type = g_kv;
    o.chunk = chunk;
    return o;
}

static int prompt(int k, uint32_t *ids) {
    static const int len[4] = { 23, 41, 100, 150 };
    uint32_t seed = 977u * (uint32_t)(k + 1);
    for (int i = 0; i < len[k]; i++) {
        seed = seed * 1664525u + 1013904223u;
        ids[i] = (seed >> 8) % V;
    }
    if (k == 1)
        ids[17] = TINY_PLE_EOS;
    if (k == 2) {
        ids[30] = TINY_PLE_EOS;
        ids[31] = TINY_PLE_EOS;
        ids[77] = TINY_PLE_EOS;
    }
    return len[k];
}

typedef struct {
    const char *name;
    int n, size[3];
} schedule;

static const schedule SCHEDULES[] = {
    { "1", 1, { 1 } },
    { "3", 1, { 3 } },
    { "5", 1, { 5 } },
    { "edge-1|7", 2, { EDGE, 7 } },
    { "edge|9", 2, { EDGE + 1, 9 } },
    { "edge+1|13", 2, { EDGE + 2, 13 } },
    { "2|edge|all", 3, { 2, EDGE, 0 } },
    { "all", 1, { 0 } },
};

typedef struct {
    float logits[V];
    float h[MAX_PROMPT * HCD];
    float after[N_AFTER * V];
    uint32_t ids[N_AFTER];
    int kv_n;                                     /* positions in kv (0: not read) */
    float kv[TINY_N_LAYER][2][CAP * KVD];        /* QSA layers' K / V values, [pos][head][dim] */
    float step[TINY_N_LAYER][2][CAP * KVD];      /* quantization step of each value (K80 runs) */
} run_out;

/* One stored row of head_dim values in g_kv's layout -> values and each value's step. */
static void decode_row(const unsigned char *b, int hd, float *val, float *step) {
    for (int j = 0; j < hd; j++) {
        uint16_t u;
        switch (g_kv) {
        case PN_QWEN4EXP_KV_F16:   /* step: the next binary16 code's distance */
            memcpy(&u, b + 2 * j, 2);
            val[j] = pn_half_to_float(u);
            step[j] = fabsf(pn_half_to_float((uint16_t)(u + 1)) - val[j]);
            break;
        case PN_QWEN4EXP_KV_Q8:    /* 34-byte blocks: binary16 d, 32 int8 codes */
        case PN_QWEN4EXP_KV_Q8W:   /* its body */
            memcpy(&u, b + (size_t)(j / 32) * 34, 2);
            step[j] = fabsf(pn_half_to_float(u));
            val[j] = (float)(int8_t)b[(size_t)(j / 32) * 34 + 2 + j % 32] * pn_half_to_float(u);
            break;
        case PN_QWEN4EXP_KV_Q4:    /* 18-byte Q4_0 blocks */
            memcpy(&u, b + (size_t)(j / 32) * 18, 2);
            step[j] = fabsf(pn_half_to_float(u));
            if (j % 32 == 0)
                pn_dequantize_block_q4_0(b + (size_t)(j / 32) * 18, val + j);
            break;
        default:
            memcpy(val + j, b + 4 * (size_t)j, 4);
            step[j] = 0.0f;
        }
    }
}

/* The K80 run's QSA caches (one die: rank 0 holds every KV head), positions 0 .. pos - 1. */
static void gpu_kv(const pn_qwen4exp_model *m, const pn_qwen4exp_cuda *g, run_out *r) {
    static unsigned char buf[(size_t)TINY_N_HEAD_KV * CAP * TINY_HEAD_DIM * 4];
    const size_t rb = pn_qwen4exp_kv_row_bytes(g_kv, TINY_HEAD_DIM);
    r->kv_n = pn_qwen4exp_cuda_pos(g);
    for (int il = 0; il < TINY_N_LAYER; il++)
        for (int w = 0; w < 2 && !m->hp.is_recurrent[il]; w++) {
            if (pn_qwen4exp_cuda_kv_bytes(g, 0, il, w, buf, sizeof(buf)) == 0) {
                r->kv_n = 0;
                return;
            }
            for (int t = 0; t < r->kv_n; t++)
                for (int h = 0; h < TINY_N_HEAD_KV; h++)
                    decode_row(buf + ((size_t)h * CAP + (size_t)t) * rb, TINY_HEAD_DIM,
                               r->kv[il][w] + (size_t)t * KVD + (size_t)h * TINY_HEAD_DIM,
                               r->step[il][w] + (size_t)t * KVD + (size_t)h * TINY_HEAD_DIM);
        }
}

/* The CPU session's QSA values (Q4 / Q8W: the body), positions 0 .. n - 1; no steps. */
static void cpu_kv(const pn_qwen4exp_model *m, const pn_qwen4exp_session *s, run_out *r) {
    r->kv_n = 0;
    for (int il = 0; il < TINY_N_LAYER; il++) {
        const pn_qwen4exp_qsa_state *st = m->hp.is_recurrent[il] ? NULL : pn_qwen4exp_session_qsa(s, il);
        if (m->hp.is_recurrent[il])
            continue;
        const float *k = st ? (pn_qwen4exp_kv_shadowed(g_kv) ? st->kq : st->k) : NULL;
        const float *v = st ? (pn_qwen4exp_kv_shadowed(g_kv) ? st->vq : st->v) : NULL;
        if (!k || !v)
            return;
        memcpy(r->kv[il][0], k, (size_t)st->n * KVD * sizeof(float));
        memcpy(r->kv[il][1], v, (size_t)st->n * KVD * sizeof(float));
        r->kv_n = st->n;
    }
}

/* A missed rule explained as a boundary flip: got (a K80 run, its steps) vs want; see the header.
 * Prints the verdict; returns 1 when explained. */
static int boundary_flip(const pn_qwen4exp_model *m, const run_out *got, const run_out *want) {
    if (g_kv == PN_QWEN4EXP_KV_FP32 || got->kv_n == 0 || got->kv_n != want->kv_n) {
        printf("[caches not comparable]");
        return 0;
    }
    for (int t = 0; t < got->kv_n; t++)
        for (int il = 0; il < TINY_N_LAYER; il++) {
            if (m->hp.is_recurrent[il])
                continue;
            int blocks = 0, far = 0;
            for (int w = 0; w < 2; w++)
                for (int b = 0; b < KVD / 32; b++) {
                    int moved = 0;
                    for (int j = b * 32; j < b * 32 + 32; j++) {
                        const size_t i = (size_t)t * KVD + (size_t)j;
                        const float d = fabsf(got->kv[il][w][i] - want->kv[il][w][i]);
                        moved |= d != 0.0f;
                        far |= !(d <= got->step[il][w][i] * 1.0001f);
                    }
                    blocks += moved;
                }
            if (blocks == 0)
                continue;
            const int ok = !far && blocks <= FLIP_BLOCKS;
            printf("[first cache difference pos %d layer %d: %d block(s)%s]", t, il, blocks,
                   far ? ", over one step" : "");
            return ok;
        }
    printf("[caches identical]");
    return 0;
}

static int bad_float(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static float rel_err(const float *got, const float *want, size_t n) {
    float diff = 0.0f, mag = 1e-30f;
    for (size_t i = 0; i < n; i++) {
        if (bad_float(got[i]))
            return BAD;
        diff = fmaxf(diff, fabsf(got[i] - want[i]));
        mag = fmaxf(mag, fabsf(want[i]));
    }
    return diff / mag;
}

/* max |log_softmax(a) - log_softmax(b)| over the vocabulary */
static float lp_err(const float *a, const float *b) {
    float ma = -FLT_MAX, mb = -FLT_MAX;
    for (int i = 0; i < V; i++) {
        ma = fmaxf(ma, a[i]);
        mb = fmaxf(mb, b[i]);
    }
    double sa = 0, sb = 0;
    for (int i = 0; i < V; i++) {
        sa += exp((double)(a[i] - ma));
        sb += exp((double)(b[i] - mb));
    }
    const double la = ma + log(sa), lb = mb + log(sb);
    float e = 0.0f;
    for (int i = 0; i < V; i++)
        e = fmaxf(e, (float)fabs(((double)a[i] - la) - ((double)b[i] - lb)));
    return e;
}

static int argmax(const float *x, float *gap) {
    int b = 0;
    for (int i = 1; i < V; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    for (int i = 0; i < V; i++)
        if (i != b && x[i] > second)
            second = x[i];
    if (gap)
        *gap = x[b] - second;
    return b;
}

/* The prompt by steps (sc NULL) or the schedule, then N_AFTER steps fed `force` (the steps'
 * ids) or, when force is NULL, greedy. */
static int run_gpu(const pn_qwen4exp_model *m, const pn_qwen4exp_cuda_opts *o, const uint32_t *ids,
                   int n, const schedule *sc, const uint32_t *force, run_out *r) {
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, o);
    int rc = g ? 0 : -1;
    for (int at = 0, i = 0; at < n && rc == 0; i += i + 1 < (sc ? sc->n : 1)) {
        int c = sc ? sc->size[i] : 1;
        c = c == 0 || c > n - at ? n - at : c;
        float *lg = at + c == n ? r->logits : NULL;
        rc = sc ? pn_qwen4exp_cuda_prefill(g, ids + at, c, lg, r->h + (size_t)at * HCD)
                : pn_qwen4exp_cuda_step(g, ids[at], lg, r->h + (size_t)at * HCD);
        at += c;
    }
    uint32_t tok = rc == 0 ? (uint32_t)argmax(r->logits, NULL) : 0;
    for (int t = 0; t < N_AFTER && rc == 0; t++) {
        tok = force ? force[t] : tok;
        r->ids[t] = tok;
        float *lg = r->after + (size_t)t * V;
        rc = pn_qwen4exp_cuda_step(g, tok, lg, NULL);
        tok = (uint32_t)argmax(lg, NULL);
    }
    r->kv_n = 0;
    if (rc == 0 && g_kv != PN_QWEN4EXP_KV_FP32)
        gpu_kv(m, g, r);
    pn_qwen4exp_cuda_free(g);
    return rc;
}

static int run_cpu(const pn_qwen4exp_model *m, const uint32_t *ids, int n, const uint32_t *force,
                   run_out *r) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, CAP);
    int rc = s && pn_qwen4exp_session_set_kv_type(s, g_kv) == 0
                 ? pn_qwen4exp_session_prefill(s, ids, n, r->logits, r->h) : -1;
    for (int t = 0; t < N_AFTER && rc == 0; t++)
        rc = pn_qwen4exp_session_step(s, force[t], r->after + (size_t)t * V, NULL);
    r->kv_n = 0;
    if (rc == 0 && g_kv != PN_QWEN4EXP_KV_FP32)
        cpu_kv(m, s, r);
    pn_qwen4exp_session_free(s);
    return rc;
}

/* got (a chunked run) vs want (steps): exact for one-token passes, else the tolerances. Prints
 * the worst numbers; returns 1 when within the rule. */
static int judge(const pn_qwen4exp_model *m, const run_out *got, const run_out *want, int n, int exact,
                 const char *name) {
    if (exact) {
        const int ok = memcmp(got->logits, want->logits, sizeof(got->logits)) == 0 &&
                       memcmp(got->h, want->h, (size_t)n * HCD * sizeof(float)) == 0 &&
                       memcmp(got->after, want->after, sizeof(got->after)) == 0;
        printf(" %s=%s", name, ok ? "bitwise" : "DIFF");
        return ok;
    }
    float le = rel_err(got->logits, want->logits, V), he = rel_err(got->h, want->h, (size_t)n * HCD);
    float lp = lp_err(got->logits, want->logits);
    int flips = 0, ties = 0;
    float gw, gg;
    if (argmax(got->logits, &gg) != argmax(want->logits, &gw))
        *(gw < PF_TIE_GAP ? &ties : &flips) += 1;
    for (int t = 0; t < N_AFTER; t++) {
        const float *a = got->after + (size_t)t * V, *b = want->after + (size_t)t * V;
        lp = fmaxf(lp, lp_err(a, b));
        le = fmaxf(le, rel_err(a, b, V));
        if (argmax(a, &gg) != argmax(b, &gw))
            *(gw < PF_TIE_GAP ? &ties : &flips) += 1;
    }
    g_ties += ties;
    int ok = le <= PF_TOL && he <= PF_TOL && lp <= PF_LP && flips == 0;
    printf(" %s=%s(l%.1e h%.1e lp%.1e%s)", name, ok ? "ok" : "miss", (double)le, (double)he,
           (double)lp, ties ? " tie" : "");
    if (!ok) {
        ok = boundary_flip(m, got, want);
        printf("%s", ok ? "flip" : "FAIL");
        g_flips += ok;
    }
    return ok;
}

static void run_model(int idx_f16) {
    tiny_opts to = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &to, &p), 0);
    pn_gguf_file *gg = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(gg);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    run_out *want = calloc(1, sizeof(*want)), *got = calloc(1, sizeof(*got));
    run_out *cpu = calloc(1, sizeof(*cpu));
    ASSERT_TRUE(m && want && got && cpu);
    printf("  %s indexer, %s KV, one die\n", idx_f16 ? "f16" : "f32", pn_qwen4exp_kv_name(g_kv));
    const pn_qwen4exp_cuda_opts one = layout(1, 1, 0, idx_f16, 0), small = layout(1, 1, 0, idx_f16, 16);
    const pn_qwen4exp_cuda_opts single = layout(1, 1, 0, idx_f16, 1);
    for (int k = 0; m && want && got && cpu && k < 4; k++) {
        uint32_t ids[MAX_PROMPT];
        const int n = prompt(k, ids);
        int bad = run_gpu(m, &one, ids, n, NULL, NULL, want) != 0;
        printf("    p%d (%d):", k, n);
        for (size_t j = 0; !bad && j < sizeof(SCHEDULES) / sizeof(SCHEDULES[0]); j++) {
            memset(got, 0, sizeof(*got));
            bad += run_gpu(m, &one, ids, n, &SCHEDULES[j], want->ids, got) != 0 ||
                   !judge(m, got, want, n, j == 0, SCHEDULES[j].name);
        }
        const schedule all = { "all", 1, { 0 } };
        memset(got, 0, sizeof(*got));   /* the pass limit splits one call into passes of 16 */
        bad += bad || run_gpu(m, &small, ids, n, &all, want->ids, got) != 0 ||
               !judge(m, got, want, n, 0, "chunk16");
        memset(got, 0, sizeof(*got));   /* chunk 1: prefill runs as steps */
        bad += bad || run_gpu(m, &single, ids, n, &all, want->ids, got) != 0 ||
               !judge(m, got, want, n, 1, "chunk1");
        if (!bad && !idx_f16) {   /* the fp32 CPU reference, same ids fed */
            const int rc = run_cpu(m, ids, n, want->ids, cpu);
            memset(got, 0, sizeof(*got));
            run_gpu(m, &one, ids, n, &all, want->ids, got);
            float e = rc == 0 ? rel_err(got->logits, cpu->logits, V) : BAD;
            for (int t = 0; rc == 0 && t < N_AFTER; t++)
                e = fmaxf(e, rel_err(got->after + (size_t)t * V, cpu->after + (size_t)t * V, V));
            int ok = e <= G3_TOL;
            printf(" cpu=%s(%.1e)", ok ? "ok" : "miss", (double)e);
            if (!ok && rc == 0) {
                ok = boundary_flip(m, got, cpu);
                printf("%s", ok ? "flip" : "FAIL");
                g_flips += ok;
            }
            bad += !ok;
        }
        printf("\n");
        g_bad += bad != 0;
    }
    free(want);
    free(got);
    free(cpu);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
}

/* Chunked prefill on a layout = chunked prefill on one die, bit for bit (logits, h). */
static void test_layouts(void) {
    tiny_opts to = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &to, &p), 0);
    pn_gguf_file *gg = pn_gguf_open(p.trunk);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    run_out *a = calloc(1, sizeof(*a)), *b = calloc(1, sizeof(*b));
    static const int shapes[][3] = { { 2, 1, 0 }, { 1, 2, 0 }, { 2, 2, 2 } }, wide[3] = { 1, 6, 0 };
    const schedule sc = { "edge|9", 2, { EDGE + 1, 9 } };
    for (size_t i = 0; m && a && b && i < sizeof(shapes) / sizeof(shapes[0]) + WIDE_SHAPES; i++) {
        int diff = 0;
        if (i >= sizeof(shapes) / sizeof(shapes[0]) && g_n_dev < 6) {
            printf("    1 stage x 6 ranks: skipped (needs 6 devices)\n");
            continue;
        }
        for (int k = 1; k <= 3; k += 2) {
            uint32_t ids[MAX_PROMPT];
            const int n = prompt(k, ids);
            const pn_qwen4exp_cuda_opts o1 = layout(1, 1, 0, 1, 0);   /* the run's KV type */
            const int *sh = i < sizeof(shapes) / sizeof(shapes[0]) ? shapes[i] : wide;
            const pn_qwen4exp_cuda_opts on = layout(sh[0], sh[1], sh[2], 1, 0);
            memset(a, 0, sizeof(*a));
            memset(b, 0, sizeof(*b));
            diff += run_gpu(m, &o1, ids, n, &sc, NULL, a) != 0 || run_gpu(m, &on, ids, n, &sc, NULL, b) != 0 ||
                    memcmp(a->logits, b->logits, sizeof(a->logits)) != 0 ||
                    memcmp(a->h, b->h, (size_t)n * HCD * sizeof(float)) != 0 ||
                    memcmp(a->after, b->after, sizeof(a->after)) != 0;
        }
        const int *sh = i < sizeof(shapes) / sizeof(shapes[0]) ? shapes[i] : wide;
        printf("    %d stage(s) x %d rank(s) + %d engram: %s\n", sh[0], sh[1], sh[2], diff ? "DIFFERS" : "bit-identical");
        g_bad += diff != 0;
    }
    free(a);
    free(b);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
}

/* Every rank's raw K / V bytes of every QSA layer of g into buf (the layers in order). Bytes, or 0. */
static size_t kv_raw(const pn_qwen4exp_model *m, const pn_qwen4exp_cuda *g, int n_rank, unsigned char *buf,
                     size_t cap) {
    size_t at = 0;
    for (int p = 0; p < n_rank; p++)
        for (int il = 0; il < TINY_N_LAYER; il++)
            for (int w = 0; w < 2 && !m->hp.is_recurrent[il]; w++) {
                const size_t b = pn_qwen4exp_cuda_kv_bytes(g, p, il, w, buf + at, cap - at);
                if (b == 0)
                    return 0;
                at += b;
            }
    return at;
}

/* The prompt as ONE prefill call (passes of 16, no h) then N_AFTER greedy steps, on o overlapped
 * and on o drained pass by pass: 0 when logits, steps and caches are the same bits. */
static int overlap_pair(const pn_qwen4exp_model *m, pn_qwen4exp_cuda_opts o, const uint32_t *ids, int n) {
    static unsigned char kva[1 << 22], kvb[1 << 22];
    run_out *r[2] = { calloc(1, sizeof(run_out)), calloc(1, sizeof(run_out)) };
    size_t kvn[2] = { 0, 0 };
    int rc = r[0] && r[1] ? 0 : -1;
    for (int arm = 0; arm < 2 && rc == 0; arm++) {
        o.serial_prefill = arm;
        pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
        rc = g ? pn_qwen4exp_cuda_prefill(g, ids, n, r[arm]->logits, NULL) : -1;
        uint32_t tok = (uint32_t)argmax(r[arm]->logits, NULL);
        for (int t = 0; t < N_AFTER && rc == 0; t++) {
            rc = pn_qwen4exp_cuda_step(g, tok, r[arm]->after + (size_t)t * V, NULL);
            tok = (uint32_t)argmax(r[arm]->after + (size_t)t * V, NULL);
        }
        if (rc == 0)
            kvn[arm] = kv_raw(m, g, o.n_rank, arm ? kvb : kva, sizeof(kva));
        pn_qwen4exp_cuda_free(g);
    }
    const int same = rc == 0 && kvn[0] > 0 && kvn[0] == kvn[1] && memcmp(kva, kvb, kvn[0]) == 0 &&
                     memcmp(r[0]->logits, r[1]->logits, sizeof(r[0]->logits)) == 0 &&
                     memcmp(r[0]->after, r[1]->after, sizeof(r[0]->after)) == 0;
    free(r[0]);
    free(r[1]);
    return same ? 0 : 1;
}

/* Overlapped prefill passes = passes drained one by one, bit for bit. */
static void test_overlap(void) {
    tiny_opts to = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &to, &p), 0);
    pn_gguf_file *gg = pn_gguf_open(p.trunk);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    static const int shapes[][3] = { { 2, 1, 0 }, { 2, 2, 2 } };
    for (size_t i = 0; m && i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        int diff = 0;
        for (int k = 1; k <= 3; k++) {
            uint32_t ids[MAX_PROMPT];
            const int n = prompt(k, ids);
            diff += overlap_pair(m, layout(shapes[i][0], shapes[i][1], shapes[i][2], 1, 16), ids, n);
        }
        printf("    overlap, %d stages x %d rank(s) + %d engram: %s\n", shapes[i][0], shapes[i][1],
               shapes[i][2], diff ? "DIFFERS" : "bit-identical");
        g_bad += diff != 0;
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
}

static void test_f32_indexer(void) { run_model(0); }
static void test_f16_indexer(void) { run_model(1); }

/* The f16 / Q8_0 caches: the rules above + the CPU reference with the same KV type, and the
 * six-die layout. */
static void kv_arm(int kv) {
    g_kv = kv;
    run_model(0);
    test_layouts();
    test_overlap();
    g_kv = PN_QWEN4EXP_KV_FP32;
}
static void test_kv16(void) { kv_arm(PN_QWEN4EXP_KV_F16); }
static void test_kv8(void) { kv_arm(PN_QWEN4EXP_KV_Q8); }
static void test_kv4(void) { kv_arm(PN_QWEN4EXP_KV_Q4); }
static void test_kv8w(void) { kv_arm(PN_QWEN4EXP_KV_Q8W); }

int main(void) {
    read_devices();
    setenv("QWEN35_KV_Q4_SINK", "2", 1);   /* Q4's shadow, read once per translation unit */
    setenv("QWEN35_KV_Q4_WIN", "8", 1);
    printf("test_qwen4exp_prefill_cuda (chunked vs steps: tol %.0e, log-prob %.0e, tie gap %.0e)\n",
           (double)PF_TOL, (double)PF_LP, (double)PF_TIE_GAP);
#ifndef QWEN4EXP_TINY_WIDE
    RUN_TEST(f32_indexer);
    RUN_TEST(f16_indexer);
#endif
    RUN_TEST(layouts);
#ifndef QWEN4EXP_TINY_WIDE
    RUN_TEST(overlap);
    RUN_TEST(kv16);
    RUN_TEST(kv8);
    RUN_TEST(kv4);
    RUN_TEST(kv8w);
#endif
    TEST_REPORT();
    printf("tie flips (counted, allowed): %d\n", g_ties);
    printf("quantized-KV boundary flips (counted, allowed): %d\n", g_flips);
    printf("test_qwen4exp_prefill_cuda: %s (%d failing checks)\n",
           g_bad == 0 && __ft_failed == 0 ? "PASS" : "FAIL", g_bad);
    return __ft_failed > 0 || g_bad > 0 ? 1 : 0;
}
