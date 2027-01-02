/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The G3 amended rule's tooling, on the tiny model and on synthetic dumps.
 *
 * Replay: the tiny model's 48 tokens as one logits hash. Dumping changes nothing; replaying a run's own
 * selections and routings gives the same hash; replaying a forced non-tie difference (one routed expert
 * swapped for the best unchosen one, one selected block for an unselected one) gives another hash, so the
 * rule's part (a) fails on it. Each run is a child process (the switches are read once).
 *
 * Compare tools: a near-tie swap passes, a far swap, a missing counterpart and an unreadable dump fail.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/formats/gguf.h"
#include "qwen4exp_tiny.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/replay"
#define N_TOK 48
#define IDX_TOOL "tests/qwen4exp_idx_dump_compare"
#define ROUTER_TOOL "tests/qwen4exp_router_dump_compare"

static const char *g_self;

/* Child mode: the logits of N_TOK tokens as an FNV-1a hash on stdout. */
static int print_logits_hash(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    static float lg[TINY_N_VOCAB];
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = NULL;
    pn_qwen4exp_session *s = NULL;
    if (qwen4exp_tiny_write(DIR, "m", &o, &p) != 0 || !(g = pn_gguf_open(p.trunk)) ||
        !(m = pn_qwen4exp_load(g, NULL)) || !(s = pn_qwen4exp_session_new(m, N_TOK)))
        return 1;
    uint64_t h = 1469598103934665603ull;
    for (int t = 0; t < N_TOK; t++) {
        const uint32_t tok = t == 20 ? TINY_PLE_EOS : (uint32_t)(t * 37 + 11) % TINY_N_VOCAB;
        if (pn_qwen4exp_session_step(s, tok, lg, NULL) != 0)
            return 1;
        const unsigned char *b = (const unsigned char *)lg;
        for (size_t i = 0; i < sizeof(lg); i++)
            h = (h ^ b[i]) * 1099511628211ull;
    }
    printf("%016llx\n", (unsigned long long)h);
    pn_qwen4exp_session_free(s);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    return 0;
}

/* Run a child with the given environment prefix; its hash line, or "" on failure. */
static void run_child(const char *env, char *hash) {
    char cmd[1024], line[64] = "";
    snprintf(cmd, sizeof(cmd), "%s %s --hash 2>/dev/null", env, g_self);
    FILE *f = popen(cmd, "r");
    if (f) {
        if (!fgets(line, sizeof(line), f))
            line[0] = 0;
        pclose(f);
    }
    line[strcspn(line, "\n")] = 0;
    strcpy(hash, line);
}

static long file_bytes(const char *path, char **buf) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buf = malloc((size_t)n);
    const int ok = *buf && fread(*buf, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok ? n : -1;
}

/* Copy a dump with one forced difference per record: chosen[0] becomes the lowest id not chosen. */
static int flip_dump(const char *in, const char *out) {
    char *b = NULL;
    const long len = file_bytes(in, &b);
    if (len < 0)
        return -1;
    long o = 0;
    int records = 0;
    while (o + 16 <= len) {
        int *h = (int *)(b + o);
        const int n = h[2], k = h[3];
        int *chosen = (int *)(b + o + 16 + 4L * n);
        int pick = -1;
        for (int e = 0; e < n && pick < 0; e++) {
            int used = 0;
            for (int j = 0; j < k; j++)
                used |= chosen[j] == e;
            if (!used)
                pick = e;
        }
        if (pick >= 0) {
            chosen[0] = pick;
            records++;
        }
        o += 16 + 4L * n + 4L * k;
    }
    FILE *f = fopen(out, "wb");
    const int ok = f && fwrite(b, 1, (size_t)len, f) == (size_t)len;
    if (f)
        fclose(f);
    free(b);
    return ok && records > 0 ? 0 : -1;
}

static void test_replay_on_tiny_model(void) {
    char base[64], dumped[64], replayed[64], flipped[64], cmd[1024];
    ASSERT_TRUE(system("mkdir -p " DIR) == 0);
    run_child("env", base);
    ASSERT_TRUE(strlen(base) == 16);
    run_child("QWEN4EXP_IDX_DUMP=" DIR "/i.dump QWEN4EXP_ROUTER_DUMP=" DIR "/r.dump", dumped);
    ASSERT_STR_EQ(dumped, base);   /* dumping changes nothing */
    char *buf = NULL;
    ASSERT_TRUE(file_bytes(DIR "/i.dump", &buf) > 0);
    free(buf);
    ASSERT_TRUE(file_bytes(DIR "/r.dump", &buf) > 0);
    free(buf);
    run_child("QWEN4EXP_IDX_REPLAY=" DIR "/i.dump QWEN4EXP_ROUTER_REPLAY=" DIR "/r.dump", replayed);
    ASSERT_STR_EQ(replayed, base);   /* replaying a run's own choices: the same logits */
    ASSERT_INT_EQ(flip_dump(DIR "/r.dump", DIR "/r_flip.dump"), 0);
    run_child("QWEN4EXP_ROUTER_REPLAY=" DIR "/r_flip.dump", flipped);
    ASSERT_TRUE(strlen(flipped) == 16 && strcmp(flipped, base) != 0);   /* a forced routing difference shows */
    ASSERT_INT_EQ(flip_dump(DIR "/i.dump", DIR "/i_flip.dump"), 0);
    run_child("QWEN4EXP_IDX_REPLAY=" DIR "/i_flip.dump", flipped);
    ASSERT_TRUE(strlen(flipped) == 16 && strcmp(flipped, base) != 0);   /* and a forced selection difference */
    snprintf(cmd, sizeof(cmd), "%s %s/i.dump %s/i.dump > /dev/null && %s %s/r.dump %s/r.dump > /dev/null",
             IDX_TOOL, DIR, DIR, ROUTER_TOOL, DIR, DIR);
    ASSERT_INT_EQ(system(cmd), 0);   /* the run against itself: no difference, the rule passes */
}

/* One synthetic record: n values, k chosen ids (the dumps' layout). */
static void write_record(FILE *f, int il, int p, int n, int k, const float *v, const int *chosen) {
    const int h[4] = { il, p, n, k };
    fwrite(h, sizeof(int), 4, f);
    fwrite(v, sizeof(float), (size_t)n, f);
    fwrite(chosen, sizeof(int), (size_t)k, f);
}

/* Reference values: ids 0..2 are the top 3; the boundary sits between ids 2 and 3 (0.700 / 0.690). */
#define SYN_N 10
#define SYN_K 3
static const float SYN_REF[SYN_N] = { 0.9f, 0.8f, 0.7f, 0.69f, 0.5f, 0.4f, 0.3f, 0.2f, 0.15f, 0.1f };

static void write_pair(const char *tool_a, const char *tool_b, const int *a_chosen, const float *a_noise,
                       int drop_a) {
    float ref[SYN_N], a_v[SYN_N];
    const int b_chosen[SYN_K] = { 0, 1, 2 };
    for (int i = 0; i < SYN_N; i++) {
        ref[i] = SYN_REF[i];
        a_v[i] = ref[i] + a_noise[i];
    }
    FILE *fa = fopen(tool_a, "wb"), *fb = fopen(tool_b, "wb");
    if (!fa || !fb)
        return;
    if (!drop_a)
        write_record(fa, 1, 5, SYN_N, SYN_K, a_v, a_chosen);
    write_record(fb, 1, 5, SYN_N, SYN_K, ref, b_chosen);
    fclose(fa);
    fclose(fb);
}

/* Run a tool on a synthetic pair; its exit code. */
static int tool_exit(const char *tool, const int *a_chosen, const float *noise, int drop_a) {
    char cmd[512];
    write_pair(DIR "/syn_a.dump", DIR "/syn_b.dump", a_chosen, noise, drop_a);
    snprintf(cmd, sizeof(cmd), "%s " DIR "/syn_a.dump " DIR "/syn_b.dump > " DIR "/syn.out 2>&1", tool);
    const int st = system(cmd);
    return st == 0 ? 0 : 1;
}

static void test_compare_tools_rule(void) {
    ASSERT_TRUE(system("mkdir -p " DIR) == 0);
    float noise[SYN_N];
    memset(noise, 0, sizeof(noise));
    noise[6] = 0.02f;   /* the score error: 0.02, the near swap is 0.25x of it, the far swap 30x */
    const int same[SYN_K] = { 0, 1, 2 }, near_swap[SYN_K] = { 0, 1, 3 }, far_swap[SYN_K] = { 0, 1, 9 };
    for (int t = 0; t < 2; t++) {
        const char *tool = t ? ROUTER_TOOL : IDX_TOOL;
        ASSERT_INT_EQ(tool_exit(tool, same, noise, 0), 0);
        ASSERT_INT_EQ(tool_exit(tool, near_swap, noise, 0), 0);   /* ids 2 / 3: 0.005 from the boundary */
        ASSERT_INT_EQ(tool_exit(tool, far_swap, noise, 0), 1);    /* FAR: id 9 sits 0.595 away = 30x the error */
        ASSERT_INT_EQ(tool_exit(tool, same, noise, 1), 1);        /* a selection with no counterpart */
    }
    ASSERT_INT_EQ(system(IDX_TOOL " " DIR "/missing_a " DIR "/missing_b > /dev/null 2>&1") == 0, 0);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--hash"))
        return print_logits_hash();
    g_self = argv[0];
    printf("test_qwen4exp_replay\n");
    RUN_TEST(replay_on_tiny_model);
    RUN_TEST(compare_tools_rule);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
