/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 batched decode on the K80 forward (tiny model): pn_qwen4exp_cuda_step_slots over several
 * sequences vs each sequence alone through pn_qwen4exp_cuda_step, on the same device copy.
 *   - four conversations of different lengths (one with PLE end-of-sequence ids, two past the
 *     dense-attention edge so the indexer selects, one that crosses it while decoding) are
 *     prefilled into sequences 0..3; sequence 4 replays each conversation alone (reset, the same
 *     prefill, the same tokens one step at a time): the reference;
 *   - N_AFTER batched steps per conversation in changing subsets and orders (1, 2, 3 and 4 rows):
 *     every row's logits BIT-IDENTICAL to the reference's at that position;
 *   - refusals: a repeated sequence, an unknown one, a full one; a refused call steps nothing;
 *   - layouts: one die, and 2 TP2 stages + 2 engram dies (devices from QWEN4EXP_G3_DEVICES); the wide
 *     build (QWEN4EXP_TINY_WIDE, six GDN k-heads) also 1 stage x 6 ranks when six devices are listed;
 *   - every KV format: fp32, f16, Q8_0, Q4 and Q8W (sink 2, window 8, so the Q4 / Q8_0 body is read).
 * Red proof: tests/host/qwen4exp_slots_cuda_red.sh.
 * Build (CUDA host): make USE_CUDA=1 tests/test_qwen4exp_slots_cuda
 */
#include "lib/test.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "qwen4exp_tiny.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/slots_cuda"
#define V TINY_N_VOCAB
#define N_CONV 4
#define N_AFTER 14
#define MAX_PROMPT 64
#define CAP (MAX_PROMPT + N_AFTER + 2)
#define REF N_CONV   /* the reference's sequence */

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

static pn_qwen4exp_cuda_opts layout(int n_stage, int n_rank, int n_engram, int kv_type) {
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
    o.idx_f16 = 1;
    o.kv_type = kv_type;
    return o;
}

/* Conversation c: its prompt length, and token t (prompt then decode). */
static const int PROMPT_LEN[N_CONV] = { 5, 23, 41, 9 };

static uint32_t token_of(int c, int t) {
    if ((c == 1 && (t == 6 || t == 7)) || (c == 2 && t == 30))
        return TINY_PLE_EOS;
    uint32_t seed = 977u * (uint32_t)(c + 1) + 7919u * (uint32_t)t;
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % V;
}

typedef struct {
    float logits[N_CONV][N_AFTER][V];   /* after decode token k of conversation c */
} conv_out;

/* Sequence `seq` <- conversation c's prompt (one prefill call), selected afterwards. */
static int prefill_conv(pn_qwen4exp_cuda *g, int seq, int c) {
    uint32_t ids[MAX_PROMPT];
    for (int t = 0; t < PROMPT_LEN[c]; t++)
        ids[t] = token_of(c, t);
    return pn_qwen4exp_cuda_select(g, seq) || pn_qwen4exp_cuda_reset(g) ||
           pn_qwen4exp_cuda_prefill(g, ids, PROMPT_LEN[c], NULL, NULL) ? -1 : 0;
}

/* Each conversation alone on the reference sequence: prompt, then N_AFTER one-token steps. */
static int reference(pn_qwen4exp_cuda *g, conv_out *ref) {
    for (int c = 0; c < N_CONV; c++) {
        if (prefill_conv(g, REF, c) != 0)
            return -1;
        for (int k = 0; k < N_AFTER; k++)
            if (pn_qwen4exp_cuda_step(g, token_of(c, PROMPT_LEN[c] + k), ref->logits[c][k], NULL) != 0)
                return -1;
    }
    return 0;
}

/* Rows per step: the subsets and orders cycle; a conversation that has run N_AFTER tokens drops out. */
static const int PLAN[][N_CONV + 1] = {   /* { n, conversations... } */
    { 4, 0, 1, 2, 3 }, { 2, 3, 1 }, { 3, 2, 0, 3 }, { 1, 1 }, { 4, 3, 2, 1, 0 }, { 2, 0, 2 },
    { 3, 1, 3, 0 }, { 1, 2 } };

/* Batched decode of every conversation in sequences 0..3; rows compared bit for bit. Returns
 * the rows that differ (max |diff| into *worst), or -1 when a step failed. */
static int batched(pn_qwen4exp_cuda *g, const conv_out *ref, float *worst) {
    static float rows[N_CONV * V];
    int done[N_CONV] = { 0 }, bad = 0, left = N_CONV * N_AFTER;
    for (int step = 0; left > 0 && step < 1000; step++) {
        const int *plan = PLAN[step % (int)(sizeof(PLAN) / sizeof(PLAN[0]))];
        int seqs[N_CONV], n = 0;
        uint32_t tok[N_CONV];
        for (int i = 1; i <= plan[0]; i++)
            if (done[plan[i]] < N_AFTER) {
                seqs[n] = plan[i];
                tok[n++] = token_of(plan[i], PROMPT_LEN[plan[i]] + done[plan[i]]);
            }
        if (n == 0)
            continue;
        if (pn_qwen4exp_cuda_step_slots(g, seqs, tok, n, rows) != 0)
            return -1;
        for (int u = 0; u < n; u++) {
            const float *want = ref->logits[seqs[u]][done[seqs[u]]];
            if (memcmp(rows + (size_t)u * V, want, V * sizeof(float)) != 0) {
                bad++;
                for (int i = 0; i < V; i++)
                    *worst = fmaxf(*worst, fabsf(rows[(size_t)u * V + i] - want[i]));
            }
            done[seqs[u]]++;
            left--;
        }
    }
    return bad;
}

static void run_layout(const pn_qwen4exp_model *m, int n_stage, int n_rank, int n_engram,
                       int kv_type) {
    const pn_qwen4exp_cuda_opts o = layout(n_stage, n_rank, n_engram, kv_type);
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    conv_out *ref = calloc(1, sizeof(*ref));
    ASSERT_NOT_NULL(g);
    ASSERT_NOT_NULL(ref);
    if (!g || !ref) {
        free(ref);
        pn_qwen4exp_cuda_free(g);
        return;
    }
    ASSERT_INT_EQ(pn_qwen4exp_cuda_seqs(g, N_CONV + 1), 0);
    ASSERT_INT_EQ(pn_qwen4exp_cuda_n_seq(g), N_CONV + 1);
    ASSERT_INT_EQ(reference(g, ref), 0);
    int prefilled = 0;
    for (int c = 0; c < N_CONV; c++)
        prefilled += prefill_conv(g, c, c) == 0;
    ASSERT_INT_EQ(prefilled, N_CONV);
    float worst = 0.0f;
    const int bad = batched(g, ref, &worst);
    printf("  layout %dx%d+%d, %s KV: %d of %d rows differ from the steps (max |diff| %.3e)\n",
           n_stage, n_rank, n_engram, pn_qwen4exp_kv_name(kv_type), bad, N_CONV * N_AFTER, worst);
    ASSERT_INT_EQ(bad, 0);
    for (int c = 0; c < N_CONV; c++) {
        pn_qwen4exp_cuda_select(g, c);
        ASSERT_INT_EQ(pn_qwen4exp_cuda_pos(g), PROMPT_LEN[c] + N_AFTER);
    }
    /* refusals step nothing */
    int twice[2] = { 0, 0 }, unknown[2] = { 1, N_CONV + 1 };
    uint32_t tok[2] = { 3, 4 };
    ASSERT_INT_EQ(pn_qwen4exp_cuda_step_slots(g, twice, tok, 2, NULL), -1);
    ASSERT_INT_EQ(pn_qwen4exp_cuda_step_slots(g, unknown, tok, 2, NULL), -1);
    pn_qwen4exp_cuda_select(g, 1);
    ASSERT_INT_EQ(pn_qwen4exp_cuda_pos(g), PROMPT_LEN[1] + N_AFTER);
    pn_qwen4exp_cuda_select(g, 0);
    int full = 0;
    while (pn_qwen4exp_cuda_pos(g) < CAP && full < CAP)
        full += pn_qwen4exp_cuda_step(g, 5, NULL, NULL) == 0;
    int zero[1] = { 0 };
    ASSERT_INT_EQ(pn_qwen4exp_cuda_step_slots(g, zero, tok, 1, NULL), -1);
    free(ref);
    pn_qwen4exp_cuda_free(g);
}

static void test_layouts(void) {
    tiny_opts to = { 0 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "merged", &to, &p), 0);
    pn_gguf_file *gg = pn_gguf_open(p.trunk);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    if (m) {
        for (int kv = PN_QWEN4EXP_KV_FP32; kv <= PN_QWEN4EXP_KV_Q8W; kv++) {
            run_layout(m, 1, 1, 0, kv);
            run_layout(m, 2, 2, 2, kv);
#ifdef QWEN4EXP_TINY_WIDE
            /* six ranks in one stage over three boards (QWEN4EXP_G3_DEVICES lists each board's dies in pairs) */
            if (g_n_dev >= 6)
                run_layout(m, 1, 6, 0, kv);
            else
                printf("  layout 1x6: skipped (needs 6 devices)\n");
#endif
        }
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
}

int main(void) {
    printf("test_qwen4exp_slots_cuda\n");
    setenv("QWEN35_KV_Q4_SINK", "2", 1);   /* small, so the tiny rows reach the quantized body */
    setenv("QWEN35_KV_Q4_WIN", "8", 1);
    read_devices();
    RUN_TEST(layouts);
    TEST_REPORT();
    printf("test_qwen4exp_slots_cuda: %s (%d failing checks)\n", __ft_failed ? "FAIL" : "PASS",
           __ft_failed);
    return __ft_failed > 0 ? 1 : 0;
}
