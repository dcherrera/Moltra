/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_lm.c
 * @brief  The ACE-Step LM planner on a tiny 1-layer BF16 Qwen3 with the real vocabulary: our head on the final
 *         hidden matches llama.c's own logits; the row-restricted head equals the full head on its rows (bit for
 *         bit); the codes phase gives exactly int(duration * 5) codes in 0 .. 63,999, the same for the same seed
 *         and not for another; teacher forcing's first row is the codes prompt's logits; the plan phase under the
 *         state machine fills the missing fields with values from their sets and keeps the given ones. On a CUDA
 *         build, the LM on die 0: a zero-on-demand host KV ring, only the arena admitted, logits as the CPU's; a CFG
 *         plan keeps both rows' KV on the die (no hand-back); the matvecs warp-per-row, the head too, its embedding
 *         rows still read from the die; the codes phase's codes-only head gives the full head's codes, and its
 *         two-row CFG step each row's codes alone. Red proofs: ACE_RED=2 (the attach keeps the eager ring), ACE_RED=3
 *         (the KV sets asked for before the CUDA forward: ignored), ACE_RED=4 (the head block-per-row), LC_RED=12 (the
 *         codes-only head one row late) and LC_RED=13 (the two-row step ropes row 1 at row 0's position) fail the
 *         die part; so does the green build run with PN_ACE_LM_KPS=128 (the decode splits of 16 keys not set).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "tt/convert/ft_gguf_write.h"

#include "../src/core/engine.h"
#include "../src/core/mem/pn_session_host_fit.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/acestep.h"
#include "../src/models/acestep_lm.h"
#include "../src/models/llama.h"
#ifdef USE_CUDA
#include "../src/models/llama_cuda_internal.h"
#include "cuda/fc_cuda_rows.h"
#endif

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

#define TINY_HD 16   /* the die's attention takes head sizes in multiples of 16 */
#include "acestep_lm_tiny.inc"

#define NR (1 + PN_ACE_LM_CODES_ALLOWED)

static pn_ace_lm LM;

/* Our head vs llama.c's logits after the same prompt; the restricted head vs the full one. */
static void test_head(const pn_ace_lm_meta *m)
{
    int *ids = NULL, n = 0;
    CHECK(pn_ace_lm_prompt(LM.tok, m, PN_ACE_LM_CODES, &ids, &n) == 0, "prompt");
    float *ours = malloc(sizeof(float) * TINY_VOCAB), *rows = malloc(sizeof(float) * NR);
    CHECK(pn_ace_lm_prompt_logits(&LM, ids, n, ours) == 0, "prompt logits");
    pn_state *st = pn_state_new(LM.model);
    uint32_t *u = malloc(sizeof(uint32_t) * (size_t)n);
    for (int i = 0; i < n; i++)
        u[i] = (uint32_t)ids[i];
    tm_tensor *t = pn_llama_prefill(LM.model, u, NULL, n, st);
    CHECK(t != NULL, "llama prefill");
    if (t) {
        const float *ref = (const float *)t->data;
        double e = 0, mag = 0;
        for (int v = 0; v < TINY_VOCAB; v++)
            e = fmax(e, fabs(ours[v] - ref[v])), mag = fmax(mag, fabs(ref[v]));
        CHECK(e <= 1e-5 * fmax(1.0, mag), "head vs llama.c logits: %.3g (magnitude %.3g)", e, mag);
        tm_free(t);
    }
    pn_state_free(st);
    free(u);
    /* restricted rows, from the same hidden: teacher row 0 */
    float *tr = malloc(sizeof(float) * NR);
    CHECK(pn_ace_lm_teacher(&LM, m, NULL, 0, tr) == 0, "teacher (no codes)");
    int same = ours[PN_ACE_TOK_IM_END] == tr[0];
    for (int c = 0; c < PN_ACE_LM_CODES_ALLOWED; c++)
        same &= ours[PN_ACE_TOK_CODE0 + c] == tr[1 + c];
    CHECK(same, "restricted head differs from the full head on its rows");
    free(tr);
    free(rows);
    free(ours);
    free(ids);
}

static void test_codes(pn_ace_lm_meta *m)
{
    pn_ace_lm_opts o;
    pn_ace_lm_defaults(&o);
    o.seed = 11;
    int *a = NULL, *b = NULL, *c = NULL, na = 0, nb = 0, nc = 0;
    CHECK(pn_ace_lm_plan(&LM, m, &o, &a, &na, NULL, NULL) == 0 && na == 13, "codes: %d (want 13)", na);
    CHECK(pn_ace_lm_plan(&LM, m, &o, &b, &nb, NULL, NULL) == 0 && nb == na && a && b &&
          memcmp(a, b, sizeof(int) * (size_t)na) == 0, "same seed, other codes");
    o.seed = 12;
    CHECK(pn_ace_lm_plan(&LM, m, &o, &c, &nc, NULL, NULL) == 0 && nc == na && a && c &&
          memcmp(a, c, sizeof(int) * (size_t)na) != 0, "another seed, the same codes");
    int in_range = 1;
    for (int i = 0; a && i < na; i++)
        in_range &= a[i] >= 0 && a[i] < PN_ACE_LM_CODES_ALLOWED;
    CHECK(in_range, "a code outside 0 .. 63,999");
    /* teacher forcing along the codes: n + 1 rows, finite */
    float *tr = malloc(sizeof(float) * NR * (size_t)(na + 1));
    CHECK(a && pn_ace_lm_teacher(&LM, m, a, na, tr) == 0 && isfinite(tr[(size_t)na * NR + 5]), "teacher");
    free(tr);
    free(a), free(b), free(c);
    /* greedy, no CFG: each code is the argmax of its teacher-forced row (end excluded) */
    o.temperature = 0.0f, o.cfg = 1.0f;
    int *g = NULL, ng = 0, argmax_ok = 1;
    float *gt = malloc(sizeof(float) * NR * 14);
    CHECK(pn_ace_lm_plan(&LM, m, &o, &g, &ng, NULL, NULL) == 0 && ng == 13 && pn_ace_lm_teacher(&LM, m, g, ng, gt) == 0,
          "greedy plan");
    for (int i = 0; g && i < ng; i++) {
        int best = 1;
        for (int k = 2; k < NR; k++)
            best = gt[(size_t)i * NR + k] > gt[(size_t)i * NR + best] ? k : best;
        argmax_ok &= g[i] == best - 1;
    }
    CHECK(argmax_ok, "a greedy code is not its row's argmax");
    free(gt), free(g);
}

static int stop_at_3(void *u) { return ++*(int *)u > 3; }

static void test_plan_fills(void)
{
    const pn_ace_prompt_in in = { "a song", "la", "en", NULL, "3", 90, 2.0, 0 };  /* no key: the plan phase runs */
    pn_ace_lm_meta m;
    pn_ace_lm_meta_from(&m, &in);
    pn_ace_lm_opts o;
    pn_ace_lm_defaults(&o);
    o.use_cot_caption = 0;
    o.seed = 3;
    int *codes = NULL, n = 0;
    CHECK(pn_ace_lm_plan(&LM, &m, &o, &codes, &n, NULL, NULL) == 0, "plan with the plan phase");
    const size_t kl = m.keyscale ? strlen(m.keyscale) : 0;
    CHECK(m.keyscale && kl >= 7 && m.keyscale[0] >= 'A' && m.keyscale[0] <= 'G' &&
          (strcmp(m.keyscale + kl - 5, "major") == 0 || strcmp(m.keyscale + kl - 5, "minor") == 0),
          "key from its set: [%s]", m.keyscale ? m.keyscale : "(null)");
    CHECK(m.bpm == 90 && m.duration_s == 2.0 && strcmp(m.timesig, "3") == 0 && strcmp(m.caption, "a song") == 0 &&
          strcmp(m.language, "en") == 0, "given fields kept: bpm %d dur %.1f ts %s cap %s lang %s", m.bpm, m.duration_s,
          m.timesig, m.caption, m.language);
    CHECK(n == 10, "codes after the plan phase: %d", n);
    free(codes);
    int calls = 0;
    pn_ace_lm_meta_free(&m);
    pn_ace_lm_meta_from(&m, &in);
    CHECK(pn_ace_lm_plan(&LM, &m, &o, &codes, &n, stop_at_3, &calls) == -2 && codes == NULL, "cancel");
    pn_ace_lm_meta_free(&m);
}

/* The same LM with its matrices kept BF16: the codes prompt's logits match the f32 view. */
static void test_bf16_view(pn_gguf_file *f, const pn_ace_lm_meta *m)
{
    pn_ace_lm b;
    CHECK(pn_ace_lm_load(&b, f, 1024, PN_LLAMA_VIEW_BF16) == 0, "load (bf16)");
    int *ids = NULL, n = 0;
    pn_ace_lm_prompt(LM.tok, m, PN_ACE_LM_CODES, &ids, &n);
    float *x = malloc(sizeof(float) * TINY_VOCAB), *y = malloc(sizeof(float) * TINY_VOCAB);
    CHECK(pn_ace_lm_prompt_logits(&LM, ids, n, x) == 0 && pn_ace_lm_prompt_logits(&b, ids, n, y) == 0, "logits");
    double e = 0, mag = 0;
    for (int v = 0; v < TINY_VOCAB; v++)
        e = fmax(e, fabs(x[v] - y[v])), mag = fmax(mag, fabs(x[v]));
    CHECK(e <= 1e-6 * fmax(1.0, mag), "bf16 matrices vs f32: %.3g (magnitude %.3g)", e, mag);
    printf("test_acestep_lm: bf16 view vs f32 max diff %.3g\n", e);
    free(x), free(y), free(ids);
    pn_ace_lm_free(&b);
}

/* The LM attached to a CUDA die (pn_ace_backend_cuda's lm_attach): each row's host KV ring is zero-on-demand and
 * host admission charges only the arena, its codes-prompt logits match the CPU's, and a CFG plan keeps both rows'
 * KV on the die (no hand-back, a graph per row). CPU builds: skipped. */
static void test_die_lm(pn_gguf_file *f, pn_ace_lm_meta *m)
{
#ifdef USE_CUDA
    char why[256] = "";
    pn_ace_backend be;
    pn_ace_lm d;
    if (pn_ace_backend_cuda(0, &be, why, sizeof(why)) != 0 ||
        pn_ace_lm_load_ex(&d, f, 1024, PN_LLAMA_VIEW_BF16, be.lm_attach) != 0) {
        printf("test_acestep_lm: die part skipped (%s)\n", *why ? why : "the LM did not attach");
        return;
    }
    const pn_config *cfg = &d.model->config;
    CHECK(cfg->host_kv_lazy == 1, "the LM on the die keeps an eager host KV ring");
    CHECK(pn_session_host_bytes(cfg) == (uint64_t)pn_dense_arena_bytes(cfg),
          "host admission charges %llu bytes, not just the arena's %zu", (unsigned long long)pn_session_host_bytes(cfg),
          pn_dense_arena_bytes(cfg));
    pn_state *st = pn_state_new(d.model);
    const pn_llama_kv_cache *kv = st ? (const pn_llama_kv_cache *)st->kv_cache : NULL;
    CHECK(kv && kv->lazy_map, "a row's host KV ring is not zero-on-demand");
    if (st)
        pn_state_free(st);
    const pn_llama_gpu *g = d.model->gpu;
    const pn_llama_qweights *qw = d.model->weights;
    if (fc_matvec_rows_available_ctx(g->ctx))   /* the head too: its embedding rows still read back from the die */
        CHECK(g->layers[0].wq.warp_rows && g->output.warp_rows && qw->embd_row_ctx == g,
              "warp-per-row: layers %d, head %d, embedding rows from the die %d", g->layers[0].wq.warp_rows,
              g->output.warp_rows, qw->embd_row_ctx == g);
    CHECK(g->kps == 16, "the LM's decode splits hold %d keys, not 16", g->kps);
    int *ids = NULL, n = 0;
    pn_ace_lm_prompt(LM.tok, m, PN_ACE_LM_CODES, &ids, &n);
    float *x = malloc(sizeof(float) * TINY_VOCAB), *y = malloc(sizeof(float) * TINY_VOCAB);
    CHECK(pn_ace_lm_prompt_logits(&LM, ids, n, x) == 0 && pn_ace_lm_prompt_logits(&d, ids, n, y) == 0, "die logits");
    double e = 0, mag = 0;
    for (int v = 0; v < TINY_VOCAB; v++)
        e = fmax(e, fabs(x[v] - y[v])), mag = fmax(mag, fabs(x[v]));
    CHECK(e <= 1e-3 * fmax(1.0, mag), "die vs CPU logits: %.3g (magnitude %.3g)", e, mag);
    /* The codes phase with CFG: both rows stay on the die (no hand-back), at most one decode graph each, every
     * code after the first a two-row step. */
    pn_ace_lm_opts o;
    pn_ace_lm_defaults(&o);
    o.seed = 11;
    const unsigned caps0 = g->graph_track.lifetime_captures;
    const long pairs0 = g->pair_steps;
    long hb0 = 0, hb1 = 0;
    int *codes = NULL, nc = 0;
    pn_llama_cuda_kv_stats(d.model, NULL, &hb0, NULL);
    CHECK(pn_ace_lm_plan(&d, m, &o, &codes, &nc, NULL, NULL) == 0 && nc == 13, "die codes: %d (want 13)", nc);
    pn_llama_cuda_kv_stats(d.model, NULL, &hb1, NULL);
    const unsigned caps = g->graph_track.lifetime_captures - caps0;
    CHECK(hb1 == hb0, "the CFG rows handed their KV back %ld times", hb1 - hb0);
    CHECK(caps <= 2, "%u decode graphs captured for two rows", caps);
    CHECK(g->pair_steps - pairs0 == nc - 1, "two-row steps: %ld (want %d)", g->pair_steps - pairs0, nc - 1);
    /* The codes phase reads only the codes' rows of the head: the same codes as the full head's. */
    int *full = NULL, nf = 0;
    o.full_head = 1;
    CHECK(pn_ace_lm_plan(&d, m, &o, &full, &nf, NULL, NULL) == 0 && nf == nc, "full-head codes: %d", nf);
    int same = full && codes && nf == nc;
    for (int i = 0; same && i < nc; i++)
        same = full[i] == codes[i];
    CHECK(same, "the codes-only head gave other codes than the full head");
    CHECK(!d.codes_head, "the head stayed on the codes' rows after the plan");
    /* Both CFG rows in one step: the same codes as each row stepped alone. */
    int *alone = NULL, na = 0;
    o.full_head = 0;
    o.no_pair = 1;
    CHECK(pn_ace_lm_plan(&d, m, &o, &alone, &na, NULL, NULL) == 0 && na == nc, "one-row codes: %d", na);
    int pair_same = alone && codes && na == nc;
    for (int i = 0; pair_same && i < nc; i++)
        pair_same = alone[i] == codes[i];
    CHECK(pair_same, "the two-row step gave other codes than each row stepped alone");
    printf("test_acestep_lm: die LM: lazy ring, %zu bytes admitted, logits vs CPU max diff %.3g; CFG codes: %ld "
           "hand-backs, %u graphs, codes-only head %s, two-row step %s\n", (size_t)pn_session_host_bytes(cfg), e,
           hb1 - hb0, caps, same ? "as the full head" : "DIFFERS", pair_same ? "as one row at a time" : "DIFFERS");
    free(alone);
    free(full);
    free(codes);
    free(x), free(y), free(ids);
    pn_ace_lm_free(&d);
#else
    (void)f, (void)m;
#endif
}

int main(void)
{
    const char *dir = "build/test_acestep_lm";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    tiny_vocab();
    tiny_build();
    char path[256];
    snprintf(path, sizeof(path), "%s/lm.gguf", dir);
    pn_gguf_file *f = tiny_write(path, "qwen3", 1) == 0 ? pn_gguf_open(path) : NULL;
    if (!f || pn_ace_lm_load(&LM, f, 1024, PN_LLAMA_VIEW_F32) != 0) {
        printf("test_acestep_lm: the tiny LM does not load\n");
        return 1;
    }
    const pn_ace_prompt_in in = { "calm", "la la", "en", "C major", "4", 80, 2.6, 0 };
    pn_ace_lm_meta m;
    pn_ace_lm_meta_from(&m, &in);
    test_head(&m);
    test_bf16_view(f, &m);
    test_die_lm(f, &m);
    test_codes(&m);
    pn_ace_lm_meta_free(&m);
    test_plan_fills();
    pn_ace_lm_free(&LM);
    pn_gguf_close(f);
    /* refusal: not a qwen3 file */
    snprintf(path, sizeof(path), "%s/wrong.gguf", dir);
    f = tiny_write(path, "llama", 1) == 0 ? pn_gguf_open(path) : NULL;
    CHECK(f && pn_ace_lm_load(&LM, f, 1024, PN_LLAMA_VIEW_F32) == -1, "a non-qwen3 file loaded");
    if (f)
        pn_gguf_close(f);
    if (failures) {
        printf("test_acestep_lm: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_lm: all passed\n");
    return 0;
}
