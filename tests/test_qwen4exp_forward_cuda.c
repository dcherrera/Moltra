/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4, gate G3 on the tiny model: the single-stage K80 forward
 * (pn_qwen4exp_cuda_step, one die) vs the CPU reference (pn_qwen4exp_session_step, fp32
 * path). Both layouts of the tiny model (merged and split pairs); 6 prompts: short, past the
 * indexer budget (selection on), with the PLE EOS mid-prompt, and long enough to wrap the
 * PLE conv ring many times. Each prompt is teacher-forced, then 64 greedy tokens follow.
 *
 * Pass rule: the greedy ids are identical, or the first divergence is at
 * a tie (the CPU top-2 gap < G3_TIE_GAP; afterwards the CPU id is fed to both). With the
 * fp32 indexer (idx_f16 = 0) the tiny run must also hold every logit row and every layer's
 * residual to G3_TOL relative (max |gpu - cpu| / max |cpu|) up to a tie divergence. The f16
 * indexer arm (llama.cpp's cache type) is held to the ids rule only. Layouts (pipeline
 * stages, rank pairs, engram dies; devices from QWEN4EXP_G3_DEVICES, default "0") must give
 * logits and the pre-head residual bit-identical to one die (the G4 shape); 2 x 2 + 2 is
 * the plan's 6-die layout. With engram dies the embedding and lm_head sit on them (the
 * default); 2 x 2 + 2 also runs with them on the trunk (opts.trunk_head). The engram given as
 * its .ingot (row access, decoded on the die) is bit-identical to its GGUF on 1, 2 x 2 + 2 and
 * 2 x 2 + 1. The TP all-reduce form (not the same bits) holds logits and residual to G3_TOL of one
 * die with the same greedy ids on 1 x 2 (one device and two), 2 x 2 + 2.
 *
 * Red proof: tests/host/qwen4exp_forward_cuda_red.sh (mutations of the forward must FAIL).
 * Build (CUDA host): make USE_CUDA=1 tests/test_qwen4exp_forward_cuda
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "../src/formats/gguf.h"
#include "qwen4exp_tiny.h"
#include "ingot/container/ingot_writer.h"

#include <float.h>
#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/forward_cuda"
#define G3_TOL 1e-3f
#define G3_TIE_GAP 0.05f
#define N_GREEDY 64
#define MAX_PROMPT 160
#define HCD (TINY_HC * TINY_N_EMBD)
#define G3_BAD 1e30f   /* finite: the build uses -ffast-math */

static int g_failing;   /* failing prompts over every arm */

/* NaN or inf by its bits: -ffast-math folds x != x away. */
static int bad_float(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static float rel_err(const float *got, const float *want, size_t n) {
    float diff = 0.0f, mag = 1e-30f;
    for (size_t i = 0; i < n; i++) {
        if (bad_float(got[i]))
            return G3_BAD;
        const float e = fabsf(got[i] - want[i]);
        diff = e > diff ? e : diff;
        mag = fabsf(want[i]) > mag ? fabsf(want[i]) : mag;
    }
    return diff / mag;
}

/* argmax (lowest index on a tie) and the top-2 gap */
static int argmax(const float *x, int n, float *gap) {
    int b = 0;
    for (int i = 1; i < n; i++)
        b = x[i] > x[b] ? i : b;
    float second = -FLT_MAX;
    for (int i = 0; i < n; i++)
        if (i != b && x[i] > second)
            second = x[i];
    *gap = x[b] - second;
    return b;
}

/* Prompt k: length and ids (PLE EOS at fixed places in prompts 2 and 4). */
static int prompt(int k, uint32_t *ids) {
    static const int len[6] = { 7, 23, 41, 40, 100, 150 };
    uint32_t seed = 977u * (uint32_t)(k + 1);
    for (int i = 0; i < len[k]; i++) {
        seed = seed * 1664525u + 1013904223u;
        ids[i] = (seed >> 8) % TINY_N_VOCAB;
    }
    if (k == 2)
        ids[17] = TINY_PLE_EOS;
    if (k == 4) {
        ids[30] = TINY_PLE_EOS;
        ids[31] = TINY_PLE_EOS;
        ids[77] = TINY_PLE_EOS;
    }
    return len[k];
}

static int g_dev[16], g_n_dev = 1;   /* QWEN4EXP_G3_DEVICES="0,1,..." (default "0") */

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

/* n_stage x n_rank trunk dies then n_engram engram dies, devices taken round-robin from the
 * list. */
static pn_qwen4exp_cuda_opts layout(int n_stage, int n_rank, int n_engram, int cap, int idx_f16,
                                    int taps) {
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = n_stage;
    o.n_rank = n_rank;
    o.n_engram = n_engram;
    for (int i = 0; i < n_stage * n_rank; i++)
        o.stage_device[i] = g_dev[i % g_n_dev];
    for (int i = 0; i < n_engram; i++)
        o.engram_device[i] = g_dev[(n_stage * n_rank + i) % g_n_dev];
    o.cap = cap;
    o.idx_f16 = idx_f16;
    o.taps = taps;
    return o;
}

typedef struct {
    float logit_err, layer_err;
    int greedy_same, ties, diverged_at;
} prompt_result;

/* One position on both sides; errors accumulate while no tie divergence has happened. */
static int step_both(pn_qwen4exp_session *cpu, pn_qwen4exp_cuda *gpu, const pn_qwen4exp_model *m,
                     uint32_t tok, float *lc, float *lg, prompt_result *r, int strict) {
    if (pn_qwen4exp_session_step(cpu, tok, lc, NULL) != 0 ||
        pn_qwen4exp_cuda_step(gpu, tok, lg, NULL) != 0)
        return -1;
    if (r->diverged_at >= 0 || !strict)
        return 0;
    r->logit_err = fmaxf(r->logit_err, rel_err(lg, lc, TINY_N_VOCAB));
    for (int il = 0; il < m->hp.n_layer; il++)
        r->layer_err = fmaxf(r->layer_err, rel_err(pn_qwen4exp_cuda_layer_out(gpu, il),
                                                    pn_qwen4exp_session_layer_out(cpu, il), HCD));
    return 0;
}

static int run_prompt(const pn_qwen4exp_model *m, int k, int idx_f16, prompt_result *r) {
    uint32_t ids[MAX_PROMPT];
    static float lc[TINY_N_VOCAB], lg[TINY_N_VOCAB];
    const int n = prompt(k, ids);
    const pn_qwen4exp_cuda_opts o = layout(1, 1, 0, n + N_GREEDY + 1, idx_f16, 1);
    pn_qwen4exp_session *cpu = pn_qwen4exp_session_new(m, n + N_GREEDY + 1);
    pn_qwen4exp_cuda *gpu = pn_qwen4exp_cuda_new(m, &o);
    int rc = cpu && gpu ? 0 : -1;
    memset(r, 0, sizeof(*r));
    r->diverged_at = -1;
    for (int p = 0; p < n && rc == 0; p++)
        rc = step_both(cpu, gpu, m, ids[p], lc, lg, r, !idx_f16);
    for (int t = 0; t < N_GREEDY && rc == 0; t++) {
        float gc, gg;
        const int ic = argmax(lc, TINY_N_VOCAB, &gc), ig = argmax(lg, TINY_N_VOCAB, &gg);
        if (ic == ig) {
            r->greedy_same++;
        } else if (gc < G3_TIE_GAP) {
            r->ties++;
            if (r->diverged_at < 0)
                r->diverged_at = t;
        } else {
            printf("      greedy %d: cpu %d gpu %d, cpu top-2 gap %.4f: not a tie\n", t, ic, ig,
                   (double)gc);
            rc = 1;
            break;
        }
        rc = step_both(cpu, gpu, m, (uint32_t)ic, lc, lg, r, !idx_f16);
    }
    pn_qwen4exp_cuda_free(gpu);
    pn_qwen4exp_session_free(cpu);
    return rc;
}

static void run_model(int flip_pairs, int idx_f16) {
    const char *form = flip_pairs ? "split" : "merged";
    tiny_opts o = { .flip_pairs = flip_pairs };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, form, &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    printf("  %s form, %s indexer\n", form, idx_f16 ? "f16" : "f32");
    int bad = 0;
    for (int k = 0; k < 6; k++) {
        prompt_result r;
        const int rc = run_prompt(m, k, idx_f16, &r);
        const int ok = rc == 0 && (idx_f16 || (r.logit_err <= G3_TOL && r.layer_err <= G3_TOL));
        printf("    p%d: logits %.2e layers %.2e greedy %d/%d same, %d tie(s)%s -- %s\n", k,
               (double)r.logit_err, (double)r.layer_err, r.greedy_same, N_GREEDY, r.ties,
               r.diverged_at >= 0 ? " (first at a tie)" : "", ok ? "ok" : "FAIL");
        bad += !ok;
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    g_failing += bad;
    ASSERT_INT_EQ(bad, 0);
}

/* G4 shape on the tiny model: every layout's logits and pre-head residual are bit-identical
 * to one stage at every step (prompts 2 and 4, then 16 greedy tokens of the one-stage run). */
static int layout_same(const pn_qwen4exp_model *m, int n_stage, int n_rank, int n_engram,
                       int one_device, int trunk_head) {
    static float l1[TINY_N_VOCAB], ln[TINY_N_VOCAB], h1[HCD], hn[HCD];
    int diff = 0;
    for (int k = 2; k <= 4; k += 2) {
        uint32_t ids[MAX_PROMPT];
        const int n = prompt(k, ids), cap = n + 17;
        const pn_qwen4exp_cuda_opts o1 = layout(1, 1, 0, cap, 1, 0);
        pn_qwen4exp_cuda_opts on = layout(n_stage, n_rank, n_engram, cap, 1, 0);
        on.trunk_head = trunk_head;
        for (int i = 0; one_device && i < n_stage * n_rank; i++)
            on.stage_device[i] = g_dev[0];
        pn_qwen4exp_cuda *a = pn_qwen4exp_cuda_new(m, &o1), *b = pn_qwen4exp_cuda_new(m, &on);
        if (!a || !b)
            diff = 1;
        uint32_t tok = ids[0];
        for (int p = 0; p < n + 16 && !diff; p++) {
            if (pn_qwen4exp_cuda_step(a, tok, l1, h1) != 0 || pn_qwen4exp_cuda_step(b, tok, ln, hn) != 0) {
                diff = 1;
                break;
            }
            diff += memcmp(l1, ln, sizeof(l1)) != 0 || memcmp(h1, hn, sizeof(h1)) != 0;
            float gap;
            tok = p + 1 < n ? ids[p + 1] : (uint32_t)argmax(l1, TINY_N_VOCAB, &gap);
        }
        pn_qwen4exp_cuda_free(a);
        pn_qwen4exp_cuda_free(b);
    }
    printf("    %d stage(s) x %d rank(s) + %d engram die(s)%s%s: %s\n", n_stage, n_rank, n_engram,
           one_device ? " (trunk on one device)" : "",
           n_engram ? (trunk_head ? ", embedding + lm_head on the trunk"
                                  : ", embedding + lm_head on the engram dies") : "",
           diff ? "DIFFERS" : "bit-identical");
    return diff == 0;
}

static void test_layouts_bit_identical(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    printf("  layouts vs one stage (devices:");
    for (int i = 0; i < g_n_dev; i++)
        printf(" %d", g_dev[i]);
    printf(")\n");
    static const int shapes[][5] = { { 2, 1, 0, 0, 0 }, { 3, 1, 2, 0, 0 }, { 1, 2, 0, 1, 0 },
                                     { 1, 2, 0, 0, 0 }, { 2, 2, 2, 0, 0 }, { 2, 2, 2, 0, 1 },
                                     { 2, 2, 1, 0, 0 } };
    int bad = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
        bad += !layout_same(m, shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3],
                            shapes[i][4]);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    g_failing += bad;
    ASSERT_INT_EQ(bad, 0);
}

/* The TP all-reduce form (opts.tp_allreduce: column-split out / down, one reduce per half) is
 * not the gather form's bits: its logits and pre-head residual stay within G3_TOL relative of
 * one die at every step and its greedy ids match (prompts 2 and 4, then 16 greedy tokens of the
 * one-die run). */
static int allreduce_close(const pn_qwen4exp_model *m, int n_stage, int n_engram, int one_device) {
    static float l1[TINY_N_VOCAB], ln[TINY_N_VOCAB], h1[HCD], hn[HCD];
    float worst = 0.0f;
    int bad = 0;
    for (int k = 2; k <= 4 && !bad; k += 2) {
        uint32_t ids[MAX_PROMPT];
        const int n = prompt(k, ids), cap = n + 17;
        const pn_qwen4exp_cuda_opts o1 = layout(1, 1, 0, cap, 1, 0);
        pn_qwen4exp_cuda_opts on = layout(n_stage, 2, n_engram, cap, 1, 0);
        on.tp_allreduce = 1;
        for (int i = 0; one_device && i < n_stage * 2; i++)
            on.stage_device[i] = g_dev[0];
        pn_qwen4exp_cuda *a = pn_qwen4exp_cuda_new(m, &o1), *b = pn_qwen4exp_cuda_new(m, &on);
        bad = !a || !b;
        uint32_t tok = ids[0];
        for (int p = 0; p < n + 16 && !bad; p++) {
            if (pn_qwen4exp_cuda_step(a, tok, l1, h1) != 0 || pn_qwen4exp_cuda_step(b, tok, ln, hn) != 0) {
                bad = 1;
                break;
            }
            const float el = rel_err(ln, l1, TINY_N_VOCAB), eh = rel_err(hn, h1, HCD);
            worst = el > worst ? el : worst;
            worst = eh > worst ? eh : worst;
            float g1, gn;
            const int t1 = argmax(l1, TINY_N_VOCAB, &g1), tn = argmax(ln, TINY_N_VOCAB, &gn);
            bad = el > G3_TOL || eh > G3_TOL || (p + 1 >= n && t1 != tn && g1 >= G3_TIE_GAP);
            tok = p + 1 < n ? ids[p + 1] : (uint32_t)t1;
        }
        pn_qwen4exp_cuda_free(a);
        pn_qwen4exp_cuda_free(b);
    }
    printf("    %d stage(s) x 2 ranks + %d engram die(s)%s, all-reduce form: max rel err %.2e -- %s\n",
           n_stage, n_engram, one_device ? " (trunk on one device)" : "", (double)worst,
           bad ? "FAIL" : "ok");
    return !bad;
}

static void test_tp_allreduce_close(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    static const int shapes[][3] = { { 1, 0, 1 }, { 1, 0, 0 }, { 2, 2, 0 } };
    int bad = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
        bad += !allreduce_close(m, shapes[i][0], shapes[i][1], shapes[i][2]);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    g_failing += bad;
    ASSERT_INT_EQ(bad, 0);
}

/* The engram as .ingot (row access, rows decoded on the die that holds them) against the same
 * table from its GGUF, on the same layout: logits and pre-head residual bit-identical at every
 * step (prompts 2 and 4, then 16 greedy tokens). */
static int coded_same(const pn_qwen4exp_model *raw, const pn_qwen4exp_model *ing, int n_stage,
                      int n_rank, int n_engram) {
    static float la[TINY_N_VOCAB], lb[TINY_N_VOCAB], ha[HCD], hb[HCD];
    int diff = 0;
    for (int k = 2; k <= 4 && !diff; k += 2) {
        uint32_t ids[MAX_PROMPT];
        const int n = prompt(k, ids);
        const pn_qwen4exp_cuda_opts o = layout(n_stage, n_rank, n_engram, n + 17, 1, 0);
        pn_qwen4exp_cuda *a = pn_qwen4exp_cuda_new(raw, &o), *b = pn_qwen4exp_cuda_new(ing, &o);
        diff = !a || !b;
        uint32_t tok = ids[0];
        for (int p = 0; p < n + 16 && !diff; p++) {
            if (pn_qwen4exp_cuda_step(a, tok, la, ha) != 0 ||
                pn_qwen4exp_cuda_step(b, tok, lb, hb) != 0) {
                diff = 1;
                break;
            }
            diff += memcmp(la, lb, sizeof(la)) != 0 || memcmp(ha, hb, sizeof(ha)) != 0;
            float gap;
            tok = p + 1 < n ? ids[p + 1] : (uint32_t)argmax(la, TINY_N_VOCAB, &gap);
        }
        pn_qwen4exp_cuda_free(a);
        pn_qwen4exp_cuda_free(b);
    }
    printf("    %d stage(s) x %d rank(s) + %d engram die(s), engram .ingot vs GGUF: %s\n", n_stage,
           n_rank, n_engram, diff ? "DIFFERS" : "bit-identical");
    return diff == 0;
}

static void test_engram_ingot_bit_identical(void) {
    tiny_opts two = { .engram_shard = 1 };
    tiny_paths p;
    char ingot[600];
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "two", &two, &p), 0);
    snprintf(ingot, sizeof(ingot), "%s.ingot", p.engram);
    ingot_row_access ra = { "per_layer_token_embd.weight", 16, NULL };
    ingot_encode_options eo = { .threads = 2, .row_access = &ra, .row_access_count = 1 };
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, ingot_encode_file(p.engram, ingot, &eo, &st));
    pn_gguf_file *g1 = pn_gguf_open(p.trunk), *g2 = pn_gguf_open(p.trunk);
    pn_qwen4exp_model *raw = g1 ? pn_qwen4exp_load(g1, p.engram) : NULL;
    pn_qwen4exp_model *ing = g2 ? pn_qwen4exp_load(g2, ingot) : NULL;
    ASSERT_NOT_NULL(raw);
    ASSERT_NOT_NULL(ing);
    static const int shapes[][3] = { { 1, 1, 0 }, { 2, 2, 2 }, { 2, 2, 1 } };
    int bad = 0;
    for (size_t i = 0; raw && ing && i < sizeof(shapes) / sizeof(shapes[0]); i++)
        bad += !coded_same(raw, ing, shapes[i][0], shapes[i][1], shapes[i][2]);
    pn_qwen4exp_free(raw);
    pn_qwen4exp_free(ing);
    pn_gguf_close(g1);
    pn_gguf_close(g2);
    g_failing += bad;
    ASSERT_INT_EQ(bad, 0);
}

static void test_merged_f32(void) { run_model(0, 0); }
static void test_split_f32(void) { run_model(1, 0); }
static void test_merged_f16_indexer(void) { run_model(0, 1); }

int main(void) {
    read_devices();
    printf("test_qwen4exp_forward_cuda (G3 tiny, tol %.0e, tie gap %.2f)\n", (double)G3_TOL,
           (double)G3_TIE_GAP);
    RUN_TEST(merged_f32);
    RUN_TEST(split_f32);
    RUN_TEST(merged_f16_indexer);
    RUN_TEST(layouts_bit_identical);
    RUN_TEST(tp_allreduce_close);
    RUN_TEST(engram_ingot_bit_identical);
    TEST_REPORT();
    printf("test_qwen4exp_forward_cuda: %s (%d failing checks)\n",
           g_failing == 0 && __ft_failed == 0 ? "PASS" : "FAIL", g_failing);
    return __ft_failed > 0 || g_failing > 0 ? 1 : 0;
}
