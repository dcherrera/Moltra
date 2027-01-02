/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_lm_fsm.c
 * @brief  The ACE-Step LM's CoT state machine, prompts, CoT YAML / parse and sampler on a byte-level tokenizer with
 *         the real special ids: a valid CoT walks through with every token allowed and ends in the codes state;
 *         out-of-set values (bpm 999, duration 5, key H) are refused; field names are forced; a forced value is
 *         injected token by token; the caption blocks codes, wraps on an indented line and ends on a field name;
 *         prompt ids byte-exact against strings written here; sampler limits (greedy, top-k 1, nucleus, seeds);
 *         the nucleus shortcut (a radix sort of its top buckets) draws as a full qsort does, bit for bit. Red proof:
 *         ACE_LM_RED=1 (tokens past the sorted buckets kept), 2 (the radix sort skips the top byte).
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
#include <time.h>

#include "tt/convert/ft_gguf_write.h"

#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/acestep_lm.h"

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

#include "acestep_lm_tiny.inc"

static ft_tokenizer *TOK;
static float LG[TINY_VOCAB];

/* Mask, check `tok` survived (and, when sole, that it is the only one), update. Returns 1 when allowed. */
static int step(pn_ace_fsm *m, int tok, int sole)
{
    for (int v = 0; v < TINY_VOCAB; v++)
        LG[v] = 0.0f;
    pn_ace_fsm_mask(m, LG);
    int allowed = LG[tok] == 0.0f, others = 0;
    for (int v = 0; v < TINY_VOCAB; v++)
        others += v != tok && LG[v] == 0.0f;
    if (sole)
        allowed &= others == 0;
    pn_ace_fsm_update(m, tok);
    return allowed;
}

/* Feed text byte by byte (byte b = token b); 1 when every byte was allowed. */
static int walk(pn_ace_fsm *m, const char *s)
{
    int ok = 1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (!step(m, *p, 0)) {
            if (ok)
                printf("  refused byte %d at offset %d of [%s] (state %d)\n", *p, (int)(p - (const unsigned char *)s), s, m->state);
            ok = 0;
        }
    return ok;
}

/* Is byte `b` allowed now (no update)? */
static int allows(pn_ace_fsm *m, int b)
{
    for (int v = 0; v < TINY_VOCAB; v++)
        LG[v] = 0.0f;
    pn_ace_fsm_mask(m, LG);
    return LG[b] == 0.0f;
}

static void test_valid_cot(void)
{
    pn_ace_fsm m;
    CHECK(pn_ace_fsm_init(&m, TOK, TINY_VOCAB) == 0, "init");
    CHECK(walk(&m, "bpm: 120\ncaption: a calm song\n  with strings\nduration: 30\nkeyscale: G major\n"
                   "language: en\ntimesignature: 4\n"),
          "a valid CoT was refused (state %d)", m.state);
    CHECK(m.state == PN_ACE_FSM_THINK_END && step(&m, PN_ACE_TOK_THINK_END, 1), "think end (state %d)", m.state);
    CHECK(m.state == PN_ACE_FSM_CODES, "codes state after </think> (state %d)", m.state);
    pn_ace_fsm_free(&m);
}

static void test_refusals(void)
{
    pn_ace_fsm m;
    pn_ace_fsm_init(&m, TOK, TINY_VOCAB);
    CHECK(allows(&m, 'b') && !allows(&m, 'x'), "the field name is not forced");
    walk(&m, "bpm: 99");
    CHECK(!allows(&m, '9') && allows(&m, '\n'), "bpm 999 allowed, or 99 not ended");
    walk(&m, "\ncaption: x\nduration: 5");
    CHECK(!allows(&m, '\n') && allows(&m, '0'), "duration 5 allowed");
    walk(&m, "0\nkeyscale: ");
    CHECK(!allows(&m, 'H') && allows(&m, 'G'), "key H allowed");
    walk(&m, "C# minor\nlanguage: ");
    CHECK(allows(&m, 'y') && !allows(&m, 'q'), "language set");
    walk(&m, "yue\ntimesignature: ");
    CHECK(!allows(&m, '5') && allows(&m, '6'), "time signature 5 allowed");
    pn_ace_fsm_free(&m);
}

static void test_caption(void)
{
    pn_ace_fsm m;
    pn_ace_fsm_init(&m, TOK, TINY_VOCAB);
    walk(&m, "bpm: 60\ncaption: ");
    for (int v = 0; v < TINY_VOCAB; v++)
        LG[v] = 0.0f;
    pn_ace_fsm_mask(&m, LG);
    CHECK(LG[PN_ACE_TOK_CODE0] < -1e8f && LG[PN_ACE_TOK_CODE0 + 65534] < -1e8f && LG['Z'] == 0.0f,
          "caption: codes not blocked, or text blocked");
    walk(&m, "lofi beat\n  more");
    CHECK(m.state == 2 * PN_ACE_F_CAPTION + 1, "a wrapped line left the caption (state %d)", m.state);
    walk(&m, "\nkeyscale:");
    CHECK(m.state == 2 * PN_ACE_F_KEYSCALE + 1, "a field name did not end the caption (state %d)", m.state);
    pn_ace_fsm_free(&m);
    /* caption skipped: bpm then duration */
    pn_ace_fsm_init(&m, TOK, TINY_VOCAB);
    m.skip_caption = 1;
    walk(&m, "bpm: 60\n");
    CHECK(m.state == 2 * PN_ACE_F_DURATION && allows(&m, 'd'), "skip_caption (state %d)", m.state);
    pn_ace_fsm_free(&m);
}

static void test_forced(void)
{
    pn_ace_fsm m;
    pn_ace_fsm_init(&m, TOK, TINY_VOCAB);
    CHECK(pn_ace_fsm_force(&m, PN_ACE_F_BPM, "90") == 0 && pn_ace_fsm_force(&m, PN_ACE_F_CAPTION, "x") == -1,
          "force");
    walk(&m, "bpm:");
    int ok = 1;
    for (const char *p = " 90\n"; *p; p++)
        ok &= step(&m, (unsigned char)*p, 1);
    CHECK(ok && m.state == 2 * PN_ACE_F_CAPTION, "forced bpm not injected alone (state %d)", m.state);
    pn_ace_fsm_reset(&m);
    walk(&m, "bpm:");
    CHECK(!allows(&m, '1'), "the forced value survives a reset");
    pn_ace_fsm_free(&m);
}

/* Ids of a prompt written here: ^ = <|im_start|>, $ = <|im_end|>, { = <think>, } = </think>, the rest bytes. */
static int same_ids(const int *ids, int n, const char *spec)
{
    int k = 0;
    for (const unsigned char *p = (const unsigned char *)spec; *p; p++, k++) {
        const int want = *p == '^' ? PN_ACE_TOK_IM_START : *p == '$' ? PN_ACE_TOK_IM_END
                       : *p == '{' ? PN_ACE_TOK_THINK : *p == '}' ? PN_ACE_TOK_THINK_END : *p;
        if (k >= n || ids[k] != want) {
            printf("  prompt id %d: got %d want %d\n", k, k < n ? ids[k] : -1, want);
            return 0;
        }
    }
    return k == n;
}

static void test_prompts(void)
{
    const pn_ace_prompt_in in = { "calm", "la la", "en", "C major", "4/4", 80, 12.7, 0, NULL };
    pn_ace_lm_meta m;
    CHECK(pn_ace_lm_meta_from(&m, &in) == 0, "meta");
    char *y = pn_ace_lm_cot_yaml(&m);
    CHECK(y && strcmp(y, "bpm: 80\ncaption: calm\nduration: 12\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n") == 0,
          "yaml: [%s]", y ? y : "(null)");
    free(y);
    int *ids = NULL, n = 0;
    const char *head = "^system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n$\n^";
    char want[512];
    pn_ace_lm_prompt(TOK, &m, PN_ACE_LM_CODES, &ids, &n);
    snprintf(want, sizeof(want), "%suser\n# Caption\ncalm\n\n# Lyric\nla la\n$\n^assistant\n{\nbpm: 80\ncaption: calm\n"
             "duration: 12\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n}\n\n", head);
    CHECK(same_ids(ids, n, want), "codes prompt");
    free(ids);
    pn_ace_lm_prompt(TOK, &m, PN_ACE_LM_CODES_UNCOND, &ids, &n);
    snprintf(want, sizeof(want), "%suser\nNO USER INPUT$\n^assistant\n{\n\n}\n\n", head);
    CHECK(same_ids(ids, n, want), "codes uncond prompt");
    free(ids);
    pn_ace_lm_prompt(TOK, &m, PN_ACE_LM_PLAN, &ids, &n);
    snprintf(want, sizeof(want), "%suser\n# Caption\ncalm\n\n# Lyric\nla la\n$\n^assistant\n", head);
    CHECK(same_ids(ids, n, want), "plan prompt");
    free(ids);
    pn_ace_lm_prompt(TOK, &m, PN_ACE_LM_PLAN_UNCOND, &ids, &n);
    snprintf(want, sizeof(want), "%suser\n# Lyric\nla la\n$\n^assistant\n", head);
    CHECK(same_ids(ids, n, want), "plan uncond prompt");
    free(ids);
    pn_ace_lm_meta_free(&m);
    /* instrumental; a long caption wraps after column 80 */
    const pn_ace_prompt_in inst = { "word word word word word word word word word word word word word word word word "
                                    "word word", NULL, "en", NULL, NULL, 0, 0, 0, NULL };
    pn_ace_lm_meta_from(&m, &inst);
    y = pn_ace_lm_cot_yaml(&m);
    CHECK(strcmp(m.lyrics, "[Instrumental]") == 0 && strcmp(m.language, "unknown") == 0, "instrumental");
    char w[256] = "caption:";
    for (int i = 0; i < 18; i++)
        strcat(w, i == 15 ? "\n  word" : " word");  /* past column 80 after 15 words */
    strcat(w, "\nlanguage: unknown\n");
    CHECK(y && strcmp(y, w) == 0, "wrap: [%s]", y ? y : "(null)");
    free(y);
    pn_ace_lm_meta_free(&m);
}

static void test_parse(void)
{
    const pn_ace_prompt_in in = { "mine", "x", "unknown", "D minor", NULL, 0, 0, 0, NULL };
    pn_ace_lm_meta m;
    pn_ace_lm_meta_from(&m, &in);
    const char *cot = "<think>\nbpm: 128\ncaption: an upbeat\n  pop song\nduration: 45\nkeyscale: E major\n"
                      "language: en\ntimesignature: 3\n</think>";
    CHECK(pn_ace_lm_parse_cot(cot, &m, 1) == 1, "parse");
    CHECK(m.bpm == 128 && m.duration_s == 45 && strcmp(m.keyscale, "D minor") == 0 && strcmp(m.timesig, "3") == 0 &&
          strcmp(m.language, "en") == 0 && strcmp(m.caption, "an upbeat pop song") == 0,
          "gap fill: bpm %d dur %.0f key %s ts %s lang %s cap [%s]", m.bpm, m.duration_s, m.keyscale, m.timesig,
          m.language, m.caption);
    pn_ace_lm_meta_free(&m);
    pn_ace_lm_meta_from(&m, &in);
    CHECK(pn_ace_lm_parse_cot("<think>\ncaption: other\n</think>", &m, 0) == 0 && strcmp(m.caption, "mine") == 0 &&
          m.duration_s == 120, "caption lock / default duration");
    pn_ace_lm_meta_free(&m);
}

static void test_sampler(void)
{
    float lg[8];
    pn_ace_rng r;
    pn_ace_rng_seed(&r, 1);
    const float base[8] = { 0.1f, 3.0f, 2.9f, -1.0f, 0.0f, 0.5f, 2.95f, -5.0f };
    memcpy(lg, base, sizeof(lg));
    CHECK(pn_ace_lm_sample(lg, 8, 0.0f, 0.9f, 0, &r) == 1, "greedy");
    int hits[8] = { 0 }, ok_k1 = 1;
    for (int i = 0; i < 4000; i++) {
        memcpy(lg, base, sizeof(lg));
        ok_k1 &= pn_ace_lm_sample(lg, 8, 1.0f, 1.0f, 1, &r) == 1;
        memcpy(lg, base, sizeof(lg));
        hits[pn_ace_lm_sample(lg, 8, 1.0f, 0.5f, 0, &r)]++;
    }
    CHECK(ok_k1, "top-k 1 is not the argmax");
    int only_top = 1;  /* nucleus 0.3: the most likely alone (0.33) */
    for (int i = 0; i < 200; i++) {
        memcpy(lg, base, sizeof(lg));
        only_top &= pn_ace_lm_sample(lg, 8, 1.0f, 0.3f, 0, &r) == 1;
    }
    CHECK(only_top, "nucleus 0.3 kept more than the top token");
    /* nucleus 0.5: the 2 most likely (3.0 ~0.33, 2.95 ~0.32) cover it; 2.9 must never come up */
    CHECK(hits[1] > 1600 && hits[6] > 1600 && hits[1] + hits[6] == 4000, "nucleus: %d %d %d", hits[1], hits[6], hits[2]);
    pn_ace_rng a, b;
    pn_ace_rng_seed(&a, 77), pn_ace_rng_seed(&b, 77);
    int same = 1;
    for (int i = 0; i < 50; i++) {
        float x[8], y[8];
        memcpy(x, base, sizeof(x)), memcpy(y, base, sizeof(y));
        same &= pn_ace_lm_sample(x, 8, 0.85f, 0.9f, 0, &a) == pn_ace_lm_sample(y, 8, 0.85f, 0.9f, 0, &b);
    }
    CHECK(same, "same seed, different draws");
}

/* The nucleus sorts only its top buckets: the same draw and the same weights as sorting every candidate, over flat,
 * spread, peaked and tied logits at the codes phase's width. */
static void test_sampler_exact(void)
{
    enum { V = 64001 };
    float *a = malloc(sizeof(float) * V), *b = malloc(sizeof(float) * V);
    uint64_t seed = 5;
    int same = 1, weights = 1, trials = 0;
    double t_new = 0, t_ref = 0;
    const float tops[] = { 0.1f, 0.5f, 0.9f, 0.95f, 0.999f };
    for (int kind = 0; kind < 4; kind++)
        for (int k = 0; k < 5; k++)
            for (int rep = 0; rep < 6; rep++, trials++) {
                for (int i = 0; i < V; i++) {
                    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                    const float u = (float)(seed >> 40) / 16777216.0f;
                    a[i] = kind == 0 ? 0.5f * u                          /* near flat */
                         : kind == 1 ? 8.0f * u                          /* spread */
                         : kind == 2 ? (i % 997 == 0 ? 12.0f : 0.0f) + u /* a few peaks */
                                     : floorf(4.0f * u) * 0.5f;          /* four tied levels */
                }
                memcpy(b, a, sizeof(float) * V);
                pn_ace_rng r, q;
                pn_ace_rng_seed(&r, seed), pn_ace_rng_seed(&q, seed);
                clock_t c0 = clock();
                const int x = pn_ace_lm_sample(a, V, 0.85f, tops[k], 0, &r);
                clock_t c1 = clock();
                pn_ace_lm_sample_sort_all(1);
                const int y = pn_ace_lm_sample(b, V, 0.85f, tops[k], 0, &q);
                pn_ace_lm_sample_sort_all(0);
                clock_t c2 = clock();
                t_new += (double)(c1 - c0) / CLOCKS_PER_SEC;
                t_ref += (double)(c2 - c1) / CLOCKS_PER_SEC;
                same &= x == y;
                weights &= memcmp(a, b, sizeof(float) * V) == 0;
            }
    CHECK(same, "the nucleus shortcut drew another token than a full sort");
    CHECK(weights, "the nucleus shortcut kept other tokens than a full sort");
    printf("test_acestep_lm_fsm: sampler over %d draws of %d logits: %.2f ms each (full sort %.2f ms)\n", trials, V,
           1e3 * t_new / trials, 1e3 * t_ref / trials);
    free(a);
    free(b);
}

int main(void)
{
    const char *dir = "build/test_acestep_lm_fsm";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    tiny_vocab();
    char path[256];
    snprintf(path, sizeof(path), "%s/tok.gguf", dir);
    pn_gguf_file *f = tiny_write(path, "qwen3", 0) == 0 ? pn_gguf_open(path) : NULL;
    TOK = f ? pn_tokenizer_from_gguf(f) : NULL;
    if (!TOK) {
        printf("test_acestep_lm_fsm: no tokenizer\n");
        return 1;
    }
    test_valid_cot();
    test_refusals();
    test_caption();
    test_forced();
    test_prompts();
    test_parse();
    test_sampler();
    test_sampler_exact();
    ft_free(TOK);
    pn_gguf_close(f);
    if (failures) {
        printf("test_acestep_lm_fsm: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_lm_fsm: all passed\n");
    return 0;
}
