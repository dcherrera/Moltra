/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4's KV cache formats on the CPU reference (the K80 forward's opts.kv_type; foundry
 * kv_format.cuh holds the same bytes):
 *   - round_row: f16 = round to nearest even; Q8_0 = a separate transcription of the Q8_0 rule
 *     (d = amax / 127 to binary16, code = roundf(x * (1 / d)), value = code * d), value for
 *     value, on random rows, a zero block, a negative extreme and a half-way code; Q4 = a
 *     transcription of the TurboQuant Q4_0 rule (d = amax / -8, code = rint(x / d) + 8 clamped);
 *     Q8W's body = Q8_0;
 *   - stage_state_bytes at the real shape (2 stages x 2 ranks): the allocation by hand per
 *     format, and the 6-die per-token figures the spec quotes;
 *   - tiny model, 64 prompt tokens (past the 2-block budget) + 32 greedy: f16 / Q8_0 / Q4
 *     sessions differ from fp32 (the rounding is on; the drift is printed), every stored K / V
 *     value is representable in its format, prefill == steps bit for bit per format, a stepped
 *     session refuses the option; Q4 with a 2-token sink and an 8-token window (set in main) so
 *     the Q4 body is read: a session with the window at the whole sequence matches f16 exactly
 *     (the shadow is f16), and one without the shadow differs; Q8W (Q8_0 body + the same
 *     shadow) the same way, and it differs from both f16 and Q8_0;
 *   - load options: kv_type "f16" / "q8" / "q8w" map to the load formats, the catalog takes them off
 *     the p150, the qwen4exp mapping (DEFAULT -> QWEN4EXP_KV, else f16; Q4 refused).
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/local/catalog_manifest.h"
#include "../src/local/load_options.h"
#include "../src/local/local_kv_policy.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_serve.h"
#include "../src/oracle/oracle_ops.h"
#include "qwen4exp_tiny.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/kv"
#define N_PROMPT 64
#define N_GEN 32
#define CAP (N_PROMPT + N_GEN + 1)

static pn_gguf_file *g_g;
static pn_qwen4exp_model *g_m;

static int load(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "m", &o, &p) != 0 || !(g_g = pn_gguf_open(p.trunk)) ||
        !(g_m = pn_qwen4exp_load(g_g, NULL)))
        return -1;
    return 0;
}

/* TurboQuant Q4_0 of one block of 32, transcribed from the rule (not through qwen35moe_kv_q4.h). */
static void q4_ref(const float *x, float *out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++)
        amax = fabsf(x[j]) > amax ? fabsf(x[j]) : amax;
    const float d = amax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const float dh = pn_oracle_fp16_to_fp32(pn_oracle_fp32_to_fp16(d));
    for (int j = 0; j < 32; j++) {
        int c = (int)rintf(x[j] * id) + 8;
        c = c < 0 ? 0 : c > 15 ? 15 : c;
        out[j] = (float)(c - 8) * dh;
    }
}

/* Q8_0 of one block of 32, transcribed from the rule (not through pn_oracle). */
static void q8_ref(const float *x, float *out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++)
        amax = fabsf(x[j]) > amax ? fabsf(x[j]) : amax;
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const float dh = pn_oracle_fp16_to_fp32(pn_oracle_fp32_to_fp16(d));
    for (int j = 0; j < 32; j++)
        out[j] = (float)(int)roundf(x[j] * id) * dh;
}

static void test_round_row(void) {
    float x[256], y[256], want[256];
    srand(3);
    int f16_bad = 0, q8_bad = 0, q4_bad = 0, q8w_bad = 0, changed = 0;
    for (int rep = 0; rep < 64; rep++) {
        for (int i = 0; i < 256; i++)
            x[i] = ((float)rand() / (float)RAND_MAX * 2.0f - 1.0f) * (rep % 7 + 1) * 0.37f;
        if (rep == 1)
            memset(x + 32, 0, 32 * sizeof(float));   /* a zero block */
        if (rep == 2)
            x[5] = -40.0f;                           /* a negative extreme */
        if (rep == 3) {                              /* code 63.5 exactly: half away from zero */
            x[0] = 127.0f;
            x[1] = 63.5f;
            x[2] = -63.5f;
        }
        memcpy(y, x, sizeof(x));
        pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_F16, y, 256);
        for (int i = 0; i < 256; i++)
            f16_bad += y[i] != pn_oracle_round_fp16(x[i]);
        memcpy(y, x, sizeof(x));
        pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_Q8, y, 256);
        for (int b = 0; b < 256; b += 32)
            q8_ref(x + b, want + b);
        for (int i = 0; i < 256; i++) {
            q8_bad += y[i] != want[i];
            changed += y[i] != x[i];
        }
        if (rep == 3) {
            ASSERT_TRUE(y[1] == 64.0f && y[2] == -64.0f);
        }
        memcpy(y, x, sizeof(x));
        pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_Q8W, y, 256);   /* its body: Q8_0 */
        for (int i = 0; i < 256; i++)
            q8w_bad += y[i] != want[i];
        memcpy(y, x, sizeof(x));
        pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_Q4, y, 256);
        for (int b = 0; b < 256; b += 32)
            q4_ref(x + b, want + b);
        for (int i = 0; i < 256; i++)
            q4_bad += y[i] != want[i];
        memcpy(y, x, sizeof(x));
        pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_FP32, y, 256);
        ASSERT_TRUE(memcmp(x, y, sizeof(x)) == 0);
    }
    printf("    f16 mismatches %d, q8 mismatches %d, q4 mismatches %d, q8 values changed %d of %d\n",
           f16_bad, q8_bad, q4_bad, changed, 64 * 256);
    ASSERT_INT_EQ(f16_bad, 0);
    ASSERT_INT_EQ(q8_bad, 0);
    ASSERT_INT_EQ(q4_bad, 0);
    ASSERT_INT_EQ(q8w_bad, 0);
    ASSERT_TRUE(changed > 0);
}

static void test_names_and_rows(void) {
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("fp32"), PN_QWEN4EXP_KV_FP32);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("f16"), PN_QWEN4EXP_KV_F16);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("q8"), PN_QWEN4EXP_KV_Q8);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("q4"), PN_QWEN4EXP_KV_Q4);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("q8w"), PN_QWEN4EXP_KV_Q8W);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse("q5"), -1);
    ASSERT_INT_EQ(pn_qwen4exp_kv_parse(NULL), -1);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_FP32, 256), 1024);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_F16, 256), 512);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_Q8, 256), 272);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_Q8, 48), 0);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_Q4, 256), 144);
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_Q8W, 256), 272);
    ASSERT_TRUE(pn_qwen4exp_kv_shadowed(PN_QWEN4EXP_KV_Q4) && pn_qwen4exp_kv_shadowed(PN_QWEN4EXP_KV_Q8W) &&
                !pn_qwen4exp_kv_shadowed(PN_QWEN4EXP_KV_Q8));
    ASSERT_INT_EQ((int)pn_qwen4exp_kv_row_bytes(7, 256), 0);
}

/* Qwen4's attention shape: 40 layers, QSA at (i + 1) % 4 == 0. */
static void real_hparams(pn_qwen4exp_hparams *hp) {
    memset(hp, 0, sizeof(*hp));
    hp->n_layer = 40;
    hp->n_head_kv = 2;
    hp->head_dim_k = hp->head_dim_v = 256;
    hp->idx_head_dim = 128;
    hp->compress_ratio = 4;
    for (int il = 0; il < 40; il++)
        hp->is_recurrent[il] = (il + 1) % 4 != 0;
}

static void test_stage_state_bytes(void) {
    pn_qwen4exp_hparams hp;
    real_hparams(&hp);
    const int cap = 131072;
    const uint64_t pool = 4 * 128 * 2 + (uint64_t)(cap / 4 + 1) * 128 * 2;   /* ring + pooled, f16 */
    const uint64_t rows[5] = { 1024, 512, 272, 144, 272 };
    const uint64_t shadow = 2 * (8 + 256) * 256 * 2;   /* Q4 / Q8W: fp16 sink + window ring, K and V */
    for (int t = 0; t < 5; t++)
        for (int s = 0; s < 2; s++) {   /* each stage holds 5 QSA layers, 1 KV head per rank */
            const uint64_t want = 5 * (2 * (uint64_t)cap * rows[t] + pool + (t >= 3 ? shadow : 0));
            ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 2, 2, s, t, 1, cap) == want);
        }
    /* the spec's per-token figures (one trunk die, f16 indexer): 10240 / 5120 / 2720 / 1440 B
     * of KV + 320 B of pooled keys */
    for (int t = 0; t < 5; t++) {
        const uint64_t a = pn_qwen4exp_stage_state_bytes(&hp, 2, 2, 0, t, 1, 4096);
        const uint64_t b = pn_qwen4exp_stage_state_bytes(&hp, 2, 2, 0, t, 1, 8192);
        printf("    %s: %llu B/token per trunk die\n", pn_qwen4exp_kv_name(t),
               (unsigned long long)((b - a) / 4096));
        ASSERT_TRUE((b - a) / 4096 == 10 * rows[t] + 320);
    }
    ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 2, 2, 2, 0, 1, cap) == 0);
    ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 2, 3, 0, 0, 1, cap) == 0);
    ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 2, 2, 0, 9, 1, cap) == 0);
    ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 2, 2, 0, 5, 1, cap) == 0);
}

/* Per die: 2 ranks share alike; 6 ranks in one stage hold their board pair's QSA layers (layer q
 * on pair q % 3: 4, 3, 3 of the 10), one KV head a die; rank 0 is the stage's figure. */
static void test_rank_state_bytes(void) {
    pn_qwen4exp_hparams hp;
    real_hparams(&hp);
    const int cap = 131072;
    const uint64_t per = 2 * (uint64_t)cap * 512 + 4 * 128 * 2 + (uint64_t)(cap / 4 + 1) * 128 * 2;
    for (int s = 0; s < 2; s++)
        for (int p = 0; p < 2; p++)
            ASSERT_TRUE(pn_qwen4exp_rank_state_bytes(&hp, 2, 2, s, p, 1, 1, cap) ==
                        pn_qwen4exp_stage_state_bytes(&hp, 2, 2, s, 1, 1, cap));
    const uint64_t want[6] = { 4 * per, 4 * per, 3 * per, 3 * per, 3 * per, 3 * per };
    for (int p = 0; p < 6; p++)
        ASSERT_TRUE(pn_qwen4exp_rank_state_bytes(&hp, 1, 6, 0, p, 1, 1, cap) == want[p]);
    ASSERT_TRUE(pn_qwen4exp_stage_state_bytes(&hp, 1, 6, 0, 1, 1, cap) == want[0]);
    ASSERT_TRUE(pn_qwen4exp_rank_state_bytes(&hp, 1, 6, 0, 6, 1, 1, cap) == 0);
    ASSERT_TRUE(pn_qwen4exp_rank_state_bytes(&hp, 1, 6, 0, -1, 1, 1, cap) == 0);
}

typedef struct {
    float logits[N_GEN][TINY_N_VOCAB];
    uint32_t gen[N_GEN];
} run_out;

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        b = x[i] > x[b] ? i : b;
    return b;
}

/* N_PROMPT fixed ids (prefill in one call, or steps), then N_GEN tokens: greedy, or teacher-
 * forced on `forced` when given. */
static int run(int kv_type, int prefill, const uint32_t *forced, run_out *o) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(g_m, CAP);
    uint32_t ids[N_PROMPT];
    for (int i = 0; i < N_PROMPT; i++)
        ids[i] = (uint32_t)((i * 37 + 11) % (TINY_N_VOCAB - 8)) + 1;
    int rc = s && pn_qwen4exp_session_set_kv_type(s, kv_type) == 0 ? 0 : -1;
    if (rc == 0 && prefill)
        rc = pn_qwen4exp_session_prefill(s, ids, N_PROMPT, o->logits[0], NULL);
    for (int i = 0; rc == 0 && !prefill && i < N_PROMPT; i++)
        rc = pn_qwen4exp_session_step(s, ids[i], i == N_PROMPT - 1 ? o->logits[0] : NULL, NULL);
    for (int t = 0; rc == 0 && t < N_GEN; t++) {
        o->gen[t] = forced ? forced[t] : (uint32_t)argmax(o->logits[t], TINY_N_VOCAB);
        if (t + 1 < N_GEN)
            rc = pn_qwen4exp_session_step(s, o->gen[t], o->logits[t + 1], NULL);
    }
    pn_qwen4exp_session_free(s);
    return rc;
}

/* Every K / V value a layer stored is the value its format reads back (round_row is a fixed
 * point on it): checked on a QSA state stepped directly. */
static int stored_not_representable(int kv_type) {
    const pn_qwen4exp_hparams *hp = &g_m->hp;
    int il = 0;
    while (il < hp->n_layer && hp->is_recurrent[il])
        il++;
    pn_qwen4exp_qsa_state st;
    if (il >= hp->n_layer || pn_qwen4exp_qsa_init(&st, hp, il, 48) != 0)
        return -1;
    st.kv_type = kv_type;
    st.kv_sink = 2;
    st.kv_win = 8;
    float *scratch = calloc(pn_qwen4exp_qsa_scratch_floats(hp, 48), sizeof(float));
    float x[TINY_N_EMBD], out[TINY_N_EMBD], row[TINY_HEAD_DIM];
    int rc = scratch ? 0 : -1, bad = 0;
    srand(5);
    for (int t = 0; t < 48 && rc == 0; t++) {
        for (int i = 0; i < TINY_N_EMBD; i++)
            x[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
        rc = pn_qwen4exp_qsa_step(g_m, &st, x, NULL, NULL, out, scratch);
    }
    const int q4 = kv_type == PN_QWEN4EXP_KV_Q4, sh = pn_qwen4exp_kv_shadowed(kv_type);
    for (int r = 0; rc == 0 && r < 48 * hp->n_head_kv; r++)
        for (int kv = 0; kv < 2 + 2 * sh; kv++) {   /* Q4 / Q8W: the shadow's (f16) and the body's */
            const float *arr = kv == 0 ? st.k : kv == 1 ? st.v : kv == 2 ? st.kq : st.vq;
            const float *src = arr ? arr + (size_t)r * TINY_HEAD_DIM : NULL;
            if (!src) {
                bad++;
                continue;
            }
            if (q4 && kv >= 2) {   /* the body: at most 16 levels per block of 32 (Q4 is not
                                     * idempotent, so not round_row's fixed point) */
                for (int b = 0; b < TINY_HEAD_DIM; b += 32) {
                    float lv[32];
                    int n_lv = 0;
                    for (int j = 0; j < 32; j++) {
                        int seen = 0;
                        for (int k = 0; k < n_lv; k++)
                            seen |= lv[k] == src[b + j];
                        if (!seen)
                            lv[n_lv++] = src[b + j];
                    }
                    bad += n_lv > 16;
                }
                continue;
            }
            memcpy(row, src, sizeof(row));   /* a fixed point of the format (Q8W's body: Q8_0) */
            pn_qwen4exp_kv_round_row(sh && kv < 2 ? PN_QWEN4EXP_KV_F16 : kv_type, row, TINY_HEAD_DIM);
            bad += memcmp(row, src, sizeof(row)) != 0;
        }
    free(scratch);
    pn_qwen4exp_qsa_free(&st);
    return rc == 0 ? bad : -1;
}

static void test_tiny_sessions(void) {
    static run_out ref, got, pre;
    ASSERT_INT_EQ(run(PN_QWEN4EXP_KV_FP32, 0, NULL, &ref), 0);
    for (int t = PN_QWEN4EXP_KV_F16; t <= PN_QWEN4EXP_KV_Q8W; t++) {
        ASSERT_INT_EQ(run(t, 0, ref.gen, &got), 0);
        double mx = 0.0, den = 0.0;
        int same = 0;
        for (int p = 0; p < N_GEN; p++) {
            same += argmax(got.logits[p], TINY_N_VOCAB) == argmax(ref.logits[p], TINY_N_VOCAB);
            for (int i = 0; i < TINY_N_VOCAB; i++) {
                mx = fmax(mx, fabs((double)got.logits[p][i] - ref.logits[p][i]));
                den = fmax(den, fabs((double)ref.logits[p][i]));
            }
        }
        printf("    %s vs fp32 (teacher-forced, %d positions): argmax same %d, logits rel %.3g\n",
               pn_qwen4exp_kv_name(t), N_GEN, same, mx / den);
        ASSERT_TRUE(mx > 0.0);   /* the rounding is on */
        ASSERT_INT_EQ(stored_not_representable(t), 0);
        ASSERT_INT_EQ(run(t, 1, ref.gen, &pre), 0);
        ASSERT_TRUE(memcmp(pre.logits, got.logits, sizeof(got.logits)) == 0);
    }
    ASSERT_TRUE(stored_not_representable(PN_QWEN4EXP_KV_FP32) >= 0);
    /* Q4 reads its body outside the window: it differs from f16 here (window 8 of 96 tokens) */
    ASSERT_INT_EQ(run(PN_QWEN4EXP_KV_F16, 0, ref.gen, &got), 0);
    ASSERT_INT_EQ(run(PN_QWEN4EXP_KV_Q4, 0, ref.gen, &pre), 0);
    ASSERT_TRUE(memcmp(pre.logits, got.logits, sizeof(got.logits)) != 0);
    /* Q8W too, and its shadow is on: it differs from plain Q8_0 */
    ASSERT_INT_EQ(run(PN_QWEN4EXP_KV_Q8W, 0, ref.gen, &pre), 0);
    ASSERT_TRUE(memcmp(pre.logits, got.logits, sizeof(got.logits)) != 0);
    ASSERT_INT_EQ(run(PN_QWEN4EXP_KV_Q8, 0, ref.gen, &got), 0);
    ASSERT_TRUE(memcmp(pre.logits, got.logits, sizeof(got.logits)) != 0);
    /* fp32 stores values f16 would change, so the representability check can fail */
    {
        const pn_qwen4exp_hparams *hp = &g_m->hp;
        int il = 0;
        while (il < hp->n_layer && hp->is_recurrent[il])
            il++;
        pn_qwen4exp_qsa_state st;
        ASSERT_INT_EQ(pn_qwen4exp_qsa_init(&st, hp, il, 8), 0);
        float *scratch = calloc(pn_qwen4exp_qsa_scratch_floats(hp, 8), sizeof(float));
        float x[TINY_N_EMBD], out[TINY_N_EMBD];
        for (int i = 0; i < TINY_N_EMBD; i++)
            x[i] = 0.3f + 0.01f * (float)i;
        ASSERT_INT_EQ(pn_qwen4exp_qsa_step(g_m, &st, x, NULL, NULL, out, scratch), 0);
        int changes = 0;
        for (int i = 0; i < TINY_N_HEAD_KV * TINY_HEAD_DIM; i++)
            changes += pn_oracle_round_fp16(st.k[i]) != st.k[i];
        ASSERT_TRUE(changes > 0);
        free(scratch);
        pn_qwen4exp_qsa_free(&st);
    }
}

/* The attention outputs of 48 tokens through the first QSA layer with kv_type / sink / win. */
static int qsa_outputs(int kv_type, int sink, int win, float *outs) {
    const pn_qwen4exp_hparams *hp = &g_m->hp;
    int il = 0;
    while (il < hp->n_layer && hp->is_recurrent[il])
        il++;
    pn_qwen4exp_qsa_state st;
    if (il >= hp->n_layer || pn_qwen4exp_qsa_init(&st, hp, il, 48) != 0)
        return -1;
    st.kv_type = kv_type;
    st.kv_sink = sink;
    st.kv_win = win;
    float *scratch = calloc(pn_qwen4exp_qsa_scratch_floats(hp, 48), sizeof(float));
    float x[TINY_N_EMBD];
    int rc = scratch ? 0 : -1;
    srand(9);
    for (int t = 0; t < 48 && rc == 0; t++) {
        for (int i = 0; i < TINY_N_EMBD; i++)
            x[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
        rc = pn_qwen4exp_qsa_step(g_m, &st, x, NULL, NULL, outs + (size_t)t * TINY_N_EMBD, scratch);
    }
    free(scratch);
    pn_qwen4exp_qsa_free(&st);
    return rc;
}

/* Q4's window rule: a window past the sequence reads only the fp16 shadow (= the f16 cache, bit
 * for bit); a sink alone or a short window reads the Q4 body (differs); the sink matters. */
static void test_q4_window(void) {
    static float f16[48 * TINY_N_EMBD], wide[48 * TINY_N_EMBD], narrow[48 * TINY_N_EMBD],
        nosink[48 * TINY_N_EMBD];
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_F16, 0, 0, f16), 0);
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_Q4, 0, 64, wide), 0);
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_Q4, 4, 8, narrow), 0);
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_Q4, 0, 8, nosink), 0);
    ASSERT_TRUE(memcmp(f16, wide, sizeof(f16)) == 0);
    ASSERT_TRUE(memcmp(f16, narrow, sizeof(f16)) != 0);
    ASSERT_TRUE(memcmp(narrow, nosink, sizeof(f16)) != 0);
    /* the boundary, sink 0 / window 8: token p reads key s from the shadow iff s > p - 8, so
     * tokens 0..7 see only fp16 keys (= f16, bit for bit) and token 8 reads key 0 from the body */
    const size_t row = TINY_N_EMBD * sizeof(float);
    ASSERT_TRUE(memcmp(f16, nosink, 8 * row) == 0);
    ASSERT_TRUE(memcmp(f16 + 8 * TINY_N_EMBD, nosink + 8 * TINY_N_EMBD, row) != 0);
    /* Q8W: the same rule over a Q8_0 body */
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_Q8W, 0, 64, wide), 0);
    ASSERT_INT_EQ(qsa_outputs(PN_QWEN4EXP_KV_Q8W, 0, 8, nosink), 0);
    ASSERT_TRUE(memcmp(f16, wide, sizeof(f16)) == 0);
    ASSERT_TRUE(memcmp(f16, nosink, 8 * row) == 0);
    ASSERT_TRUE(memcmp(f16 + 8 * TINY_N_EMBD, nosink + 8 * TINY_N_EMBD, row) != 0);
}

static void test_session_refusals(void) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(g_m, CAP);
    ASSERT_TRUE(s != NULL);
    ASSERT_INT_EQ(pn_qwen4exp_session_set_kv_type(s, 9), -1);
    ASSERT_INT_EQ(pn_qwen4exp_session_set_kv_type(s, PN_QWEN4EXP_KV_Q8), 0);
    ASSERT_INT_EQ(pn_qwen4exp_session_step(s, 11, NULL, NULL), 0);
    ASSERT_INT_EQ(pn_qwen4exp_session_set_kv_type(s, PN_QWEN4EXP_KV_F16), -1);
    pn_qwen4exp_session_free(s);
}

static void test_load_options(void) {
    ASSERT_INT_EQ(pn_local_kv_format_of("f16"), PN_KV_FORMAT_F16);
    ASSERT_INT_EQ(pn_local_kv_format_of("q8"), PN_KV_FORMAT_Q8);
    ASSERT_INT_EQ(pn_local_kv_format_of("q4"), PN_KV_FORMAT_Q4);
    ASSERT_INT_EQ(pn_local_kv_format_of("fp32"), PN_KV_FORMAT_FP32);
    ASSERT_INT_EQ(pn_local_kv_format_of("q8w"), PN_KV_FORMAT_Q8W);
    ASSERT_TRUE(pn_cat_kv_type_allowed("k80-gpu", "q8w") == !PN_LOCAL_KV_FP32_ONLY);
    ASSERT_TRUE(!pn_cat_kv_type_allowed("p150", "q8w"));
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_Q8W), PN_QWEN4EXP_KV_Q8W);
    ASSERT_TRUE(pn_cat_kv_type_allowed("k80-gpu", "f16") == !PN_LOCAL_KV_FP32_ONLY);
    ASSERT_TRUE(pn_cat_kv_type_allowed("k80-gpu", "q8") == !PN_LOCAL_KV_FP32_ONLY);
    ASSERT_TRUE(pn_cat_kv_type_allowed("cpu", "q8") == !PN_LOCAL_KV_FP32_ONLY);
    ASSERT_TRUE(!pn_cat_kv_type_allowed("p150", "f16"));
    ASSERT_TRUE(!pn_cat_kv_type_allowed("k80-gpu", "q5"));
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_F16), PN_QWEN4EXP_KV_F16);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_Q8), PN_QWEN4EXP_KV_Q8);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_FP32), PN_QWEN4EXP_KV_FP32);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_Q4), PN_QWEN4EXP_KV_Q4);
    unsetenv("QWEN4EXP_KV");
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_DEFAULT), PN_QWEN4EXP_KV_F16);
    setenv("QWEN4EXP_KV", "q8", 1);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_DEFAULT), PN_QWEN4EXP_KV_Q8);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_F16), PN_QWEN4EXP_KV_F16);
    setenv("QWEN4EXP_KV", "bf16", 1);
    ASSERT_INT_EQ(pn_qwen4exp_kv_type_of(PN_KV_FORMAT_DEFAULT), -1);
    unsetenv("QWEN4EXP_KV");
}

int main(void) {
    printf("test_qwen4exp_kv\n");
    /* Q4's shadow: a 2-token sink and an 8-token window, read once per translation unit */
    setenv("QWEN35_KV_Q4_SINK", "2", 1);
    setenv("QWEN35_KV_Q4_WIN", "8", 1);
    RUN_TEST(round_row);
    RUN_TEST(names_and_rows);
    RUN_TEST(stage_state_bytes);
    RUN_TEST(rank_state_bytes);
    RUN_TEST(load_options);
    if (load() != 0) {
        printf("  tiny model load failed\n");
        return 1;
    }
    RUN_TEST(tiny_sessions);
    RUN_TEST(q4_window);
    RUN_TEST(session_refusals);
    pn_qwen4exp_free(g_m);
    pn_gguf_close(g_g);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
