/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 3.7 (MTP block) and 3.6b decode, gated on the tiny model against llama.cpp's
 * target + MTP draft context (oracle tiny_mtp_dump, <root>/mtp_p<k>_t<threads>[_g300]):
 *   tgt h       oracle trunk h_nextn of every prompt position, bit for bit
 *   catch-up    oracle MTP rows (t_q, h_{q-1}): logits + h_out bit for bit
 *   drafts      3 draft steps (one row each) chained on their own h: logits + h bit for bit
 *   decode      greedy continuation, one token per step (split-KV attention past 256 cells
 *               at the dump's thread count): logits bit for bit
 *   fp32 MTP    the K80 reference path: argmax agrees with the oracle or the oracle's top-2
 *               gap is < 0.05 (MoE routing flips at near-ties); max rel diff reported
 *   replay      truncate + replay reproduces the catch-up bit for bit
 * Every prompt needs its mtp_p<k>_t1 dump and some prompt a _t8_g300 one (split-KV decode),
 * or the gate fails; --self-only runs just the fp32 and replay checks.
 * Usage: qwen4exp_mtp_gate <tiny.gguf> <tiny-mtp.gguf> <prompts.txt> <dump root>
 *        [--self-only]
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp_mtp.h"
#include "qwen4exp_dump.h"

#define MAX_TOK 512

static int g_fail, g_dumps, g_split;

static void verdict(const char *what, int k, int bad, int total) {
    g_fail += bad != 0;
    printf("%-22s p%d  %d/%d rows bit-identical  %s\n", what, k, total - bad, total,
           bad ? "FAIL" : "PASS");
}

static float rel_diff(const float *a, const float *b, size_t n) {
    float d = 0.0f, s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        d = fmaxf(d, fabsf(a[i] - b[i]));
        s = fmaxf(s, fabsf(b[i]));
    }
    return d / (1.0f + s);
}

static float *read_bin(const char *dir, const char *name, long *n) {
    char path[700];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    return dump_read_file(path, n);
}

static int read_ids(const char *dir, const char *name, int *ids, int cap) {
    char path[700];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "r");
    int n = 0;
    while (f && n < cap && fscanf(f, "%d", &ids[n]) == 1)
        n++;
    if (f)
        fclose(f);
    return n;
}

/* Rows of n floats: count rows not bit-identical to ref. */
static int rows_differ(const float *a, const float *ref, int rows, size_t n) {
    int bad = 0;
    for (int r = 0; r < rows; r++)
        bad += memcmp(a + (size_t)r * n, ref + (size_t)r * n, n * sizeof(float)) != 0;
    return bad;
}

/* Trunk over the prompt (one ubatch) collecting h; then the greedy continuation. */
static int trunk(const pn_qwen4exp_model *m, const int *ids, int n, int threads, float *h,
                 float *lg_last, const int *gen, int n_gen, float *gen_lg) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    pn_qwen4exp_session *s = pn_qwen4exp_session_new_ex(m, MAX_TOK, PN_QWEN4EXP_NUMERICS_GGML_CPU);
    if (!s)
        return -1;
    pn_qwen4exp_oracle *o = pn_qwen4exp_session_oracle(s);
    pn_qwen4exp_oracle_set_reference(o, 512, threads);
    pn_qwen4exp_oracle_ubatch(o, n);
    int rc = 0;
    for (int p = 0; p < n && rc == 0; p++)
        rc = pn_qwen4exp_session_step(s, (uint32_t)ids[p], lg_last, h + (size_t)p * H);
    for (int g = 0; g < n_gen && rc == 0; g++)
        rc = pn_qwen4exp_session_step(s, (uint32_t)gen[g], gen_lg + (size_t)g * V, NULL);
    pn_qwen4exp_session_free(s);
    return rc;
}


static int argmax(const float *v, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return (int)b;
}

/* Catch-up rows (t_q, h_{q-1}, h_{-1} = 0) as one ubatch, then n_draft chained one-row steps
 * from (argmax of the last prompt logits, last target h). lg / ho: n + n_draft rows. */
static int mtp_run(pn_qwen4exp_mtp *t, const pn_qwen4exp_model *m, const int *ids, int n,
                   const float *h, const float *lg_last, int n_draft, float *lg, float *ho,
                   int *draft_ids) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    float *zero = calloc(H, sizeof(float)), *hs = malloc(H * sizeof(float));
    pn_qwen4exp_oracle *o = pn_qwen4exp_mtp_oracle(t);
    int rc = zero && hs ? 0 : -1;
    if (o)
        pn_qwen4exp_oracle_ubatch(o, n);
    for (int q = 0; q < n && rc == 0; q++)
        rc = pn_qwen4exp_mtp_step(t, (uint32_t)ids[q], q ? h + (size_t)(q - 1) * H : zero,
                                  lg + (size_t)q * V, ho + (size_t)q * H);
    int tok = argmax(lg_last, V);
    if (rc == 0)
        memcpy(hs, h + (size_t)(n - 1) * H, H * sizeof(float));
    for (int i = 0; i < n_draft && rc == 0; i++) {
        float *l = lg + (size_t)(n + i) * V, *hh = ho + (size_t)(n + i) * H;
        draft_ids[i] = tok;
        rc = pn_qwen4exp_mtp_step(t, (uint32_t)tok, hs, l, hh);
        memcpy(hs, hh, H * sizeof(float));
        tok = argmax(l, V);
    }
    free(zero);
    free(hs);
    return rc;
}

/* Self checks: oracle vs fp32 MTP close; truncate + replay of the catch-up bit for bit. */
static void self_checks(const pn_qwen4exp_model *m, const int *ids, int n, const float *h,
                        const float *lg_last, const float *olg, int k) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    float *lg = calloc((size_t)(n + 3) * V, sizeof(float)), *ho = calloc((size_t)(n + 3) * H, 4);
    int d[3];
    pn_qwen4exp_mtp *f = pn_qwen4exp_mtp_new(m, MAX_TOK, PN_QWEN4EXP_NUMERICS_FP32);
    if (!f || mtp_run(f, m, ids, n, h, lg_last, 3, lg, ho, d) != 0) {
        printf("p%d: fp32 MTP failed\n", k);
        g_fail++;
    } else {
        /* fp32 vs ggml rounding flips MoE routing at near-ties (as the trunk does): rows
         * are reported, the gate is argmax agreement or an oracle top-2 gap < 0.05 */
        int over = 0, agree = 0, tie = 0;
        float worst = 0.0f;
        for (int r = 0; r < n + 3; r++) {
            const float *a = lg + (size_t)r * V, *b = olg + (size_t)r * V;
            const float rd = rel_diff(a, b, V);
            over += rd > 5e-2f;
            worst = fmaxf(worst, rd);
            const int ia = argmax(a, V), ib = argmax(b, V);
            float second = -FLT_MAX;
            for (size_t v = 0; v < V; v++)
                if ((int)v != ib && b[v] > second)
                    second = b[v];
            agree += ia == ib;
            tie += ia != ib && b[ib] - second < 0.05f;
        }
        const int ok = agree + tie == n + 3;
        g_fail += !ok;
        printf("%-22s p%d  argmax %d/%d agree, %d near-tie; %d rows rel > 5e-2 (max %.3g)  %s\n",
               "mtp fp32~oracle", k, agree, n + 3, tie, over, worst, ok ? "PASS" : "FAIL");
    }
    pn_qwen4exp_mtp_free(f);
    pn_qwen4exp_mtp *o = pn_qwen4exp_mtp_new(m, MAX_TOK, PN_QWEN4EXP_NUMERICS_GGML_CPU);
    const int cut = n / 2;
    int rc = o ? mtp_run(o, m, ids, n, h, lg_last, 3, lg, ho, d) : -1;
    if (rc == 0 && pn_qwen4exp_mtp_truncate(o, cut) == 0) {
        /* same flash-attention kernel as the full catch-up: declare its ubatch size */
        pn_qwen4exp_oracle_ubatch(pn_qwen4exp_mtp_oracle(o), n);
        for (int q = cut; q < n && rc == 0; q++)
            rc = pn_qwen4exp_mtp_step(o, (uint32_t)ids[q], h + (size_t)(q - 1) * H,
                                      lg + (size_t)q * V, NULL);
    }
    const int bad = rc ? n : rows_differ(lg + (size_t)cut * V, olg + (size_t)cut * V, n - cut, V);
    verdict("mtp truncate+replay", k, bad, n - cut);
    pn_qwen4exp_mtp_free(o);
    free(lg);
    free(ho);
}

/* Greedy continuation against one dump dir (its tokens, its thread count). */
static void check_decode(const pn_qwen4exp_model *m, const int *ids, int n, const char *dir,
                         int threads, int k, const char *tag) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    static int gen[MAX_TOK];
    long nl = 0;
    const int n_gen = read_ids(dir, "gen_ids.txt", gen, MAX_TOK);
    float *ref = read_bin(dir, "gen_logits.bin", &nl);
    float *h = calloc((size_t)n * H, sizeof(float)), *last = calloc(V, sizeof(float));
    float *lg = calloc((size_t)(n_gen + 1) * V, sizeof(float));
    if (!ref || n_gen == 0 || nl < (long)(n_gen * V) ||
        trunk(m, ids, n, threads, h, last, gen, n_gen, lg) != 0) {
        printf("p%d: %s: no decode reference or trunk failed\n", k, tag);
        g_fail++;
    } else {
        verdict(tag, k, rows_differ(lg, ref, n_gen, V), n_gen);
    }
    free(ref);
    free(h);
    free(last);
    free(lg);
}

/* The prompt's trunk h and MTP rows against the dump of prompt k (threads 1). */
static void check_mtp(const pn_qwen4exp_model *m, int n, const char *dir,
                      const float *h, const float *olg, const float *oho, const int *d, int k) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    long a = 0, b = 0, c = 0, e = 0, f = 0;
    static int rd[8];
    float *th = read_bin(dir, "tgt_h.bin", &a), *ml = read_bin(dir, "mtp_logits.bin", &b);
    float *mh = read_bin(dir, "mtp_h.bin", &c), *dl = read_bin(dir, "draft_logits.bin", &e);
    float *dh = read_bin(dir, "draft_h.bin", &f);
    const int nd = read_ids(dir, "draft_ids.txt", rd, 8);
    if (!th || !ml || !mh || !dl || !dh || nd != 3 || a < (long)(n * H) || b < (long)(n * V)) {
        printf("p%d: incomplete MTP dump in %s\n", k, dir);
        g_fail++;
    } else {
        verdict("tgt h_nextn", k, rows_differ(h, th, n, H), n);
        verdict("mtp catch-up logits", k, rows_differ(olg, ml, n, V), n);
        verdict("mtp catch-up h", k, rows_differ(oho, mh, n, H), n);
        const int ids_ok = memcmp(d, rd, 3 * sizeof(int)) == 0;
        verdict("mtp draft logits", k, ids_ok ? rows_differ(olg + n * V, dl, 3, V) : 3, 3);
        verdict("mtp draft h", k, ids_ok ? rows_differ(oho + n * H, dh, 3, H) : 3, 3);
    }
    free(th);
    free(ml);
    free(mh);
    free(dl);
    free(dh);
}

static int read_prompt(FILE *f, int *ids) {
    char line[8192];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#')
            continue;
        int n = 0;
        for (char *p = strtok(line, " \n"); p && n < MAX_TOK; p = strtok(NULL, " \n"))
            ids[n++] = atoi(p);
        return n;
    }
    return 0;
}

static int dir_exists(const char *dir) {
    char path[700];
    snprintf(path, sizeof(path), "%s/mtp_logits.bin", dir);
    FILE *f = fopen(path, "rb");
    if (f)
        fclose(f);
    return f != NULL;
}

static void run_prompt(const pn_qwen4exp_model *m, const int *ids, int n, const char *root, int k,
                       int self_only) {
    const size_t V = (size_t)m->hp.n_vocab, H = (size_t)m->hp.hc_count * m->hp.n_embd;
    float *h = calloc((size_t)n * H, sizeof(float)), *last = calloc(V, sizeof(float));
    float *olg = calloc((size_t)(n + 3) * V, sizeof(float));
    float *oho = calloc((size_t)(n + 3) * H, sizeof(float));
    int d[3];
    pn_qwen4exp_mtp *o = pn_qwen4exp_mtp_new(m, MAX_TOK, PN_QWEN4EXP_NUMERICS_GGML_CPU);
    if (!o || trunk(m, ids, n, 1, h, last, NULL, 0, NULL) != 0 ||
        mtp_run(o, m, ids, n, h, last, 3, olg, oho, d) != 0) {
        printf("p%d: oracle trunk / MTP failed\n", k);
        g_fail++;
        goto out;
    }
    self_checks(m, ids, n, h, last, olg, k);
    if (self_only)
        goto out;
    char dir[700];
    snprintf(dir, sizeof(dir), "%s/mtp_p%d_t1", root, k);
    if (!dir_exists(dir)) {
        printf("p%d: no MTP dump (%s)\n", k, dir);
        goto out;
    }
    g_dumps++;
    check_mtp(m, n, dir, h, olg, oho, d, k);
    check_decode(m, ids, n, dir, 1, k, "decode t1");
    for (int t = 1; t <= 8; t += 7) {
        char g[700], tag[32];
        snprintf(g, sizeof(g), "%s/mtp_p%d_t%d_g300", root, k, t);
        snprintf(tag, sizeof(tag), "decode t%d g300", t);
        if (dir_exists(g)) {
            check_decode(m, ids, n, g, t, k, tag);
            g_split += t > 1;
        }
    }
out:
    pn_qwen4exp_mtp_free(o);
    free(h);
    free(last);
    free(olg);
    free(oho);
}

int main(int argc, char **argv) {
    const int self_only = argc == 6 && strcmp(argv[5], "--self-only") == 0;
    if (argc != 5 && !self_only) {
        fprintf(stderr, "usage: %s <tiny.gguf> <tiny-mtp.gguf> <prompts.txt> <dump root>"
                        " [--self-only]\n", argv[0]);
        return 2;
    }
    pn_gguf_file *g = pn_gguf_open(argv[1]), *gm = pn_gguf_open(argv[2]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, NULL) : NULL;
    FILE *pf = fopen(argv[3], "r");
    if (!m || !gm || !pf || pn_qwen4exp_bind_mtp_file(m, gm) != 0)
        return 1;
    int ids[MAX_TOK], n, k = 0;
    while ((n = read_prompt(pf, ids)) > 0)
        run_prompt(m, ids, n, argv[4], ++k, self_only);
    fclose(pf);
    if (!self_only && (g_dumps != k || g_split == 0)) {
        printf("dumps: %d of %d prompts, %d split-KV decode runs: incomplete\n", g_dumps, k,
               g_split);
        g_fail++;
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_mtp_gate: %s (%d failing checks)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
