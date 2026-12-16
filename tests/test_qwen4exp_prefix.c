/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 multi-turn: prefix reuse and session snapshots on the tiny model (CPU reference), through
 * the engine's pn_state seam the serve uses. Every comparison is bit for bit against the same
 * tokens prefilled from position 0 with the same prefill boundaries (prefix A, then suffix C, then
 * teacher-forced decode steps D):
 *   - one pass over A + C gives those bits (CPU layer-major prefill = steps);
 *   - checkpoint at |A|, a divergent run B, restore, C + D (the prefix cache's turn tier);
 *   - FULL image at |A| -> blob -> another state uses the model -> blob back -> C + D (export /
 *     restore); the blob round-trips byte for byte;
 *   - a checkpoint is refused once another state took the sequence, a blob of another layout is
 *     refused without disturbing the resident sequence;
 *   - the prefix cache: turn 1 cold with system and turn captures, turn 2 re-renders the reply and
 *     resumes at the turn start (PN_RESUME_TURN_CKPT), its logits those of a cold prefill split
 *     at the same point; a displaced conversation falls back to a full prefill.
 *   - the scheduler's checkpoints (ENGINE_SEQ) on two sequences: a slot's turn checkpoint survives
 *     the other slot running and rewinds it bit for bit; wrong index, position or slot refused.
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/core/prefix_cache.h"
#include "../src/core/session_snapshot.h"
#include "../src/models/qwen4exp_serve.h"
#include "../src/models/qwen4exp_snapshot.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/prefix"
#define CAP 96
#define N_A 23   /* not a multiple of the indexer block: a partial block at the cut */
#define N_B 11
#define N_C 9
#define N_D 6
#define V TINY_N_VOCAB

static uint32_t tok(int seed, int t) {
    const uint32_t x = (uint32_t)(t * 37 + seed * 101 + 11) % V;
    return t == 7 ? TINY_PLE_EOS : x;   /* an EOS inside A resets the n-gram context */
}

static void fill(uint32_t *out, int seed, int n) {
    for (int t = 0; t < n; t++)
        out[t] = tok(seed, t);
}

static int g_kv_format;   /* pn_load_opts.kv_format of every load (main runs each format) */

static pn_model *load_kv(int kv_format) {
    tiny_opts o = {0};
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "tiny", &o, &p) != 0)
        return NULL;
    pn_load_opts lo = { .ctx_cap = CAP, .cpu_only = true, .kv_format = kv_format };
    return pn_load_ex(p.trunk, &lo);
}

static pn_model *load_tiny(void) { return load_kv(g_kv_format); }

/* Prefill n tokens through the serve's adapter; the last logits to out (or dropped). 0 or -1. */
static int prefill(pn_model *m, pn_state *s, const uint32_t *t, int n, float *out) {
    tm_tensor *l = pn_qwen4exp_prefill(m, t, n, s);
    if (!l)
        return -1;
    if (out)
        memcpy(out, tm_data_f32(l), V * sizeof(float));
    tm_free(l);
    return 0;
}

/* C (its last logits to out[0]) then D one token at a time (out[1..N_D]). */
static int finish(pn_model *m, pn_state *s, const uint32_t *c, const uint32_t *d, float *out) {
    if (prefill(m, s, c, N_C, out) != 0)
        return -1;
    for (int t = 0; t < N_D; t++) {
        tm_tensor *l = m->forward(m, d[t], s);
        if (!l)
            return -1;
        memcpy(out + (size_t)(t + 1) * V, tm_data_f32(l), V * sizeof(float));
        tm_free(l);
    }
    return 0;
}

typedef struct {
    uint32_t a[N_A], b[N_B], c[N_C], d[N_D], ac[N_A + N_C];
    float want[(N_D + 1) * V], got[(N_D + 1) * V];
} fixture;

static fixture F;

/* The reference: A then C then D on a fresh state. */
static int reference(pn_model *m) {
    fill(F.a, 1, N_A);
    fill(F.b, 2, N_B);
    fill(F.c, 3, N_C);
    fill(F.d, 4, N_D);
    memcpy(F.ac, F.a, sizeof(F.a));
    memcpy(F.ac + N_A, F.c, sizeof(F.c));
    pn_state *s = pn_state_new(m);
    int rc = s && prefill(m, s, F.a, N_A, NULL) == 0 && finish(m, s, F.c, F.d, F.want) == 0 ? 0 : -1;
    pn_state_free(s);
    return rc;
}

static void test_one_pass_equals_prefix_then_suffix(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m || reference(m) != 0) {
        ASSERT_TRUE(0);
        pn_model_free(m);
        return;
    }
    pn_state *s = pn_state_new(m);
    float last[V];
    ASSERT_INT_EQ(prefill(m, s, F.ac, N_A + N_C, last), 0);
    ASSERT_TRUE(memcmp(last, F.want, sizeof(last)) == 0);
    pn_state_free(s);
    pn_model_free(m);
}

static void test_checkpoint_rewinds_a_divergent_turn(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m || reference(m) != 0) {
        ASSERT_TRUE(0);
        pn_model_free(m);
        return;
    }
    pn_state *s = pn_state_new(m);
    ASSERT_INT_EQ(prefill(m, s, F.a, N_A, NULL), 0);
    void *ck = pn_qwen4exp_state_snapshot(s, N_A, 0);
    ASSERT_NOT_NULL(ck);
    ASSERT_INT_EQ(prefill(m, s, F.b, N_B, NULL), 0);          /* the reply the client re-renders */
    ASSERT_TRUE(pn_qwen4exp_state_snapshot_valid(s, ck));
    ASSERT_INT_EQ(pn_qwen4exp_state_restore(s, ck), 0);
    ASSERT_INT_EQ(s->pos, N_A);
    ASSERT_INT_EQ(finish(m, s, F.c, F.d, F.got), 0);
    ASSERT_TRUE(memcmp(F.got, F.want, sizeof(F.got)) == 0);
    pn_qwen4exp_snap_free(ck);
    pn_state_free(s);
    pn_model_free(m);
}

static void test_full_image_survives_another_session(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m || reference(m) != 0) {
        ASSERT_TRUE(0);
        pn_model_free(m);
        return;
    }
    const pn_arch arch = PN_ARCH_QWEN4EXP;
    pn_state *s = pn_state_new(m), *other = pn_state_new(m);
    ASSERT_INT_EQ(prefill(m, s, F.a, N_A, NULL), 0);
    void *img = pn_session_snapshot_capture(arch, s, N_A);
    ASSERT_NOT_NULL(img);
    unsigned char *blob = NULL, *blob2 = NULL;
    size_t len = 0, len2 = 0;
    uint64_t wv = 0;
    ASSERT_INT_EQ(pn_session_snapshot_serialize(arch, img, 77, &blob, &len), 0);
    pn_session_snapshot_free(arch, img);
    ASSERT_INT_EQ(prefill(m, other, F.b, N_B, NULL), 0);      /* another conversation runs */
    ASSERT_INT_EQ(s->pos, 0);                                 /* s lost the sequence */
    void *back = pn_session_snapshot_deserialize(arch, blob, len, &wv);
    ASSERT_NOT_NULL(back);
    ASSERT_TRUE(wv == 77);
    ASSERT_INT_EQ(pn_session_snapshot_pos(arch, back), N_A);
    ASSERT_INT_EQ(pn_session_snapshot_serialize(arch, back, 77, &blob2, &len2), 0);
    ASSERT_TRUE(len2 == len && blob2 && memcmp(blob, blob2, len) == 0);
    ASSERT_INT_EQ(pn_session_snapshot_restore(arch, s, back), 0);
    ASSERT_INT_EQ(s->pos, N_A);
    ASSERT_INT_EQ(other->pos, 0);                             /* the restore took it back */
    ASSERT_INT_EQ(finish(m, s, F.c, F.d, F.got), 0);
    ASSERT_TRUE(memcmp(F.got, F.want, sizeof(F.got)) == 0);
    pn_session_snapshot_free(arch, back);
    free(blob);
    free(blob2);
    pn_state_free(other);
    pn_state_free(s);
    pn_model_free(m);
}

static void test_stale_checkpoint_and_foreign_blob_are_refused(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m) return;
    pn_state *s = pn_state_new(m), *other = pn_state_new(m);
    fill(F.a, 1, N_A);
    ASSERT_INT_EQ(prefill(m, s, F.a, N_A, NULL), 0);
    void *ck = pn_qwen4exp_state_snapshot(s, N_A, 0);
    ASSERT_TRUE(pn_qwen4exp_state_snapshot(s, N_A - 1, 0) == NULL);   /* not its position */
    ASSERT_INT_EQ(prefill(m, other, F.a, 3, NULL), 0);        /* takes the sequence over */
    ASSERT_TRUE(!pn_qwen4exp_state_snapshot_valid(s, ck));
    ASSERT_INT_EQ(pn_qwen4exp_state_restore(s, ck), -1);
    ASSERT_INT_EQ(other->pos, 3);                             /* untouched */
    /* the owner itself started over and ran past the checkpoint: other rows, refused too */
    void *ck2 = pn_qwen4exp_state_snapshot(other, 3, 0);
    ASSERT_NOT_NULL(ck2);
    pn_state_reset(other);
    fill(F.b, 2, N_B);
    ASSERT_INT_EQ(prefill(m, other, F.b, N_B, NULL), 0);
    ASSERT_TRUE(!pn_qwen4exp_state_snapshot_valid(other, ck2));
    ASSERT_INT_EQ(pn_qwen4exp_state_restore(other, ck2), -1);
    pn_qwen4exp_snap_free(ck2);
    /* a blob whose layout key differs: refused before the take-over */
    pn_qwen4exp_snap *alien = pn_qwen4exp_snap_new(PN_QWEN4EXP_SNAP_FULL, 4, 12345);
    ASSERT_INT_EQ(pn_qwen4exp_state_restore(s, alien), -1);
    ASSERT_INT_EQ(other->pos, N_B);
    unsigned char junk[64] = { 'P', 'N', 'Q', '4' };
    ASSERT_TRUE(pn_qwen4exp_snap_deserialize(junk, sizeof(junk), NULL) == NULL);
    pn_qwen4exp_snap_free(alien);
    pn_qwen4exp_snap_free(ck);
    pn_state_free(other);
    pn_state_free(s);
    pn_model_free(m);
}

/* One serve turn over the cache: acquire, prefill from delta with the system and turn captures,
 * then n_gen forwards of gen[]; commit prompt + gen. Fills the acquire result and the logits of
 * the prompt's last token. 0 or -1. */
static int serve_turn(pn_prefix_cache *pc, pn_model *m, const char *sid, const uint32_t *p, int n,
                      int sys_len, int turn_start, const uint32_t *gen, int n_gen,
                      pn_prefix_acquire_result *acq, float *last) {
    pn_prefix_acquire_opts o = { sys_len, n, false };
    pn_state *s = pn_prefix_cache_acquire_bounded(pc, sid, p, n, &o, acq);
    if (!s)
        return -1;
    int at = acq->delta_start;
    const int cuts[2] = { acq->capture_sys && at == 0 ? sys_len : -1, turn_start };
    for (int i = 0; i < 2; i++) {
        if (cuts[i] <= at || cuts[i] >= n)
            continue;
        if (prefill(m, s, p + at, cuts[i] - at, NULL) != 0)
            return -1;
        at = cuts[i];
        if (i == 0 ? pn_prefix_cache_capture_sys(pc, sid, p, at)
                   : pn_prefix_cache_capture_turn(pc, sid, p, at))
            return -1;
    }
    if (prefill(m, s, p + at, n - at, last) != 0)
        return -1;
    uint32_t hist[CAP];
    memcpy(hist, p, (size_t)n * sizeof(uint32_t));
    for (int t = 0; t < n_gen; t++) {
        tm_tensor *l = m->forward(m, gen[t], s);
        if (!l)
            return -1;
        tm_free(l);
        hist[n + t] = gen[t];
    }
    return pn_prefix_cache_commit(pc, sid, hist, n + n_gen);
}

static void test_prefix_cache_resumes_at_the_turn_start(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m) return;
    pn_prefix_cache *pc = pn_prefix_cache_new(m, 2);
    ASSERT_NOT_NULL(pc);
    ASSERT_TRUE(pn_prefix_cache_turn_snapshot_always(pc));
    enum { SYS = 8, T1 = 30, P1 = 32, P2 = 50 };
    uint32_t p1[P1], p2[P2], gen[4];
    fill(p1, 5, P1);
    fill(gen, 6, 4);
    memcpy(p2, p1, T1 * sizeof(uint32_t));
    fill(p2 + T1, 7, P2 - T1);         /* the reply re-rendered (not the generated tokens) + turn 2 */
    pn_prefix_acquire_result acq;
    float got[V], want[V];
    ASSERT_INT_EQ(serve_turn(pc, m, "conv", p1, P1, SYS, T1, gen, 4, &acq, got), 0);
    ASSERT_INT_EQ(acq.delta_start, 0);
    ASSERT_INT_EQ(acq.capture_sys, 1);
    ASSERT_INT_EQ(serve_turn(pc, m, "conv", p2, P2, SYS, P2 - 2, gen, 2, &acq, got), 0);
    ASSERT_INT_EQ((int)acq.kind, (int)PN_RESUME_TURN_CKPT);
    ASSERT_INT_EQ(acq.delta_start, T1);
    /* cold, split at the same point */
    pn_state *cold = pn_state_new(m);
    ASSERT_INT_EQ(prefill(m, cold, p2, T1, NULL), 0);
    ASSERT_INT_EQ(prefill(m, cold, p2 + T1, P2 - 2 - T1, NULL), 0);
    ASSERT_INT_EQ(prefill(m, cold, p2 + P2 - 2, 2, want), 0);
    ASSERT_TRUE(memcmp(got, want, sizeof(got)) == 0);
    /* the cold state displaced the conversation: its next turn is a full prefill, still exact */
    ASSERT_INT_EQ(serve_turn(pc, m, "conv", p2, P2, SYS, P2 - 2, NULL, 0, &acq, got), 0);
    ASSERT_INT_EQ(acq.delta_start, 0);
    ASSERT_TRUE(memcmp(got, want, sizeof(got)) == 0);
    pn_state_free(cold);
    pn_prefix_cache_free(pc);
    pn_model_free(m);
}

/* The batch scheduler's checkpoints (ENGINE_SEQ): two pinned slot states, one sequence each; slot
 * a's turn checkpoint survives slot b running beside it and a's divergent reply, and rewinds a
 * bit for bit; a checkpoint index or position that does not match is refused. */
static void test_scheduler_checkpoints_on_two_sequences(void) {
    pn_model *m = load_tiny();
    ASSERT_NOT_NULL(m);
    if (!m || reference(m) != 0 || pn_qwen4exp_engine_seqs(m->weights, 2) != 0) {
        ASSERT_TRUE(0);
        pn_model_free(m);
        return;
    }
    pn_state *a = pn_state_new(m), *b = pn_state_new(m);
    ASSERT_INT_EQ(pn_qwen4exp_state_bind(a, 0), 0);
    ASSERT_INT_EQ(pn_qwen4exp_state_bind(b, 1), 0);
    ASSERT_INT_EQ(prefill(m, a, F.a, N_A, NULL), 0);
    ASSERT_INT_EQ(pn_qwen4exp_checkpoint_save(a, 0), 0);
    ASSERT_INT_EQ(prefill(m, b, F.b, N_B, NULL), 0);          /* the other slot runs */
    ASSERT_INT_EQ(prefill(m, a, F.b, N_B, NULL), 0);          /* a's reply, re-rendered next turn */
    ASSERT_INT_EQ(pn_qwen4exp_checkpoint_restore(a, 1, N_A), -1);        /* nothing saved there */
    ASSERT_INT_EQ(pn_qwen4exp_checkpoint_restore(a, 0, N_A - 1), -1);    /* another position */
    ASSERT_INT_EQ(pn_qwen4exp_checkpoint_restore(b, 0, N_A), -1);        /* not b's sequence */
    ASSERT_INT_EQ(pn_qwen4exp_checkpoint_restore(a, 0, N_A), 0);
    ASSERT_INT_EQ(a->pos, N_A);
    ASSERT_INT_EQ(b->pos, N_B);                               /* untouched */
    ASSERT_INT_EQ(finish(m, a, F.c, F.d, F.got), 0);
    ASSERT_TRUE(memcmp(F.got, F.want, sizeof(F.got)) == 0);
    pn_state_free(a);
    pn_state_free(b);
    pn_model_free(m);
}

/* An image of one KV format is refused by an engine of another (the layout key names it). */
static void test_image_of_another_kv_format_is_refused(void) {
    pn_model *f16 = load_kv(PN_KV_FORMAT_F16), *q8w = load_kv(PN_KV_FORMAT_Q8W);
    ASSERT_TRUE(f16 && q8w);
    if (!f16 || !q8w) {
        pn_model_free(f16);
        pn_model_free(q8w);
        return;
    }
    pn_state *s = pn_state_new(f16), *t = pn_state_new(q8w);
    fill(F.a, 1, N_A);
    ASSERT_INT_EQ(prefill(f16, s, F.a, N_A, NULL), 0);
    ASSERT_INT_EQ(prefill(q8w, t, F.a, 3, NULL), 0);
    void *img = pn_session_snapshot_capture(PN_ARCH_QWEN4EXP, s, N_A);
    ASSERT_NOT_NULL(img);
    ASSERT_INT_EQ(pn_session_snapshot_restore(PN_ARCH_QWEN4EXP, t, img), -1);
    ASSERT_INT_EQ(t->pos, 3);                                 /* untouched */
    pn_session_snapshot_free(PN_ARCH_QWEN4EXP, img);
    pn_state_free(t);
    pn_state_free(s);
    pn_model_free(q8w);
    pn_model_free(f16);
}

/* A counting stand-in for the K80's page-locked memory; refuse makes alloc return NULL. */
typedef struct {
    int allocs, releases, refuse;
} fake_mem;

static void *fake_alloc(void *ud, size_t bytes) {
    fake_mem *f = ud;
    if (f->refuse)
        return NULL;
    f->allocs++;
    return malloc(bytes);
}

static void fake_release(void *ud, void *p) {
    ((fake_mem *)ud)->releases++;
    free(p);
}

/* Fill a rewound snapshot as a take does: sized once, then two segments. */
static int fill_snap(pn_qwen4exp_snap *s, unsigned char v) {
    unsigned char seg[100];
    memset(seg, v, sizeof(seg));
    return pn_qwen4exp_snap_expect(s, 2 * (8 + sizeof(seg))) | pn_qwen4exp_snap_append(s, seg, 60) |
           pn_qwen4exp_snap_append(s, seg, 40);
}

/* A checkpoint retaken into the same snapshot keeps the caller's storage: one alloc for any number
 * of takes, the bytes of the last take only, one release at free; alloc refused falls to malloc. */
static void test_rewound_snapshot_keeps_its_storage(void) {
    fake_mem f = { 0, 0, 0 };
    const pn_qwen4exp_snap_mem mem = { fake_alloc, fake_release, &f };
    pn_qwen4exp_snap *s = pn_qwen4exp_snap_new(PN_QWEN4EXP_SNAP_RECURRENT, 7, 99);
    ASSERT_NOT_NULL(s);
    pn_qwen4exp_snap_set_mem(s, &mem);
    for (int take = 0; take < 3; take++) {
        pn_qwen4exp_snap_rewind(s, PN_QWEN4EXP_SNAP_RECURRENT, 10 + take, 99);
        ASSERT_INT_EQ(fill_snap(s, (unsigned char)take), 0);
    }
    ASSERT_INT_EQ(f.allocs, 1);
    ASSERT_INT_EQ(pn_qwen4exp_snap_pos(s), 12);
    ASSERT_INT_EQ((int)pn_qwen4exp_snap_bytes(s), 8 + 60 + 8 + 40);
    pn_qwen4exp_snap_reader r;
    pn_qwen4exp_snap_read_begin(&r, s);
    const unsigned char *a = pn_qwen4exp_snap_next(&r, 60), *b = pn_qwen4exp_snap_next(&r, 40);
    ASSERT_TRUE(a && b && a[0] == 2 && a[59] == 2 && b[39] == 2);
    ASSERT_TRUE(pn_qwen4exp_snap_read_done(&r));
    pn_qwen4exp_snap_free(s);
    ASSERT_INT_EQ(f.releases, 1);

    fake_mem g = { 0, 0, 1 };
    const pn_qwen4exp_snap_mem none = { fake_alloc, fake_release, &g };
    s = pn_qwen4exp_snap_new(PN_QWEN4EXP_SNAP_RECURRENT, 7, 99);
    ASSERT_NOT_NULL(s);
    pn_qwen4exp_snap_set_mem(s, &none);
    ASSERT_INT_EQ(fill_snap(s, 5), 0);
    pn_qwen4exp_snap_free(s);
    ASSERT_INT_EQ(g.allocs + g.releases, 0);
}

int main(void) {
    printf("test_qwen4exp_prefix\n");
    /* a short fp16 shadow, so Q4 / Q8W read their quantized body inside CAP */
    setenv("QWEN35_KV_Q4_SINK", "2", 1);
    setenv("QWEN35_KV_Q4_WIN", "8", 1);
    const int formats[] = { PN_KV_FORMAT_FP32, PN_KV_FORMAT_F16, PN_KV_FORMAT_Q8W, PN_KV_FORMAT_Q4 };
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
        g_kv_format = formats[i];
        printf("KV format %d\n", g_kv_format);
        RUN_TEST(one_pass_equals_prefix_then_suffix);
        RUN_TEST(checkpoint_rewinds_a_divergent_turn);
        RUN_TEST(full_image_survives_another_session);
        RUN_TEST(stale_checkpoint_and_foreign_blob_are_refused);
        RUN_TEST(prefix_cache_resumes_at_the_turn_start);
        RUN_TEST(scheduler_checkpoints_on_two_sequences);
    }
    RUN_TEST(image_of_another_kv_format_is_refused);
    RUN_TEST(rewound_snapshot_keeps_its_storage);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
