/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 3.6b, gate G0 in oracle mode: Pantheon's GGML_CPU forward from token ids vs
 * llama.cpp's graph dumps of the tiny model (oracle tiny_dump, <root>/p<k>_t1), every node
 * the forward taps compared BIT FOR BIT at every position, then the logits. The forward runs
 * on its own values (never fed llama.cpp's), so the first differing node is the defect.
 * Usage: qwen4exp_oracle_gate <tiny.gguf> <prompts.txt> <dump root> [-v]
 *        qwen4exp_oracle_gate <model.gguf> --dir <dump dir> [--engram <shard 2>] [-v]
 *          one dump dir with its own ids.txt (real_dump "all" on the real model, plan 4.1)
 * Exit 0 only when every tapped node and every logit of every prompt is identical.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp_forward.h"
#include "qwen4exp_dump.h"

#define MAX_TOK 4096
#define MAX_NODES 4096   /* node keys per prompt (40 layers x ~60 nodes) */

typedef struct {
    char name[96];
    long first_pos;     /* first position that differs, -1 = never */
    long n_diff, n_cmp;
    float max_abs;
} node_stat;

typedef struct {
    const dump_set *d;
    int pos, n_tok;
    node_stat st[MAX_NODES];
    int n_st;
    char seen[MAX_NODES][96];   /* names tapped this step (occurrence counting) */
    int seen_n[MAX_NODES], n_seen;
    long missing, overflow;   /* taps with no dump entry; keys past MAX_NODES */
} tap_ctx;

static node_stat *stat_of(tap_ctx *c, const char *name) {
    for (int i = 0; i < c->n_st; i++)
        if (strcmp(c->st[i].name, name) == 0)
            return &c->st[i];
    if (c->n_st == MAX_NODES)
        return NULL;
    node_stat *s = &c->st[c->n_st++];
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof(s->name), "%s", name);
    s->first_pos = -1;
    return s;
}

static int occurrence(tap_ctx *c, const char *name) {
    for (int i = 0; i < c->n_seen; i++)
        if (strcmp(c->seen[i], name) == 0)
            return c->seen_n[i]++;
    if (c->n_seen == MAX_NODES) {
        c->overflow++;
        return 0;
    }
    snprintf(c->seen[c->n_seen], sizeof(c->seen[0]), "%s", name);
    c->seen_n[c->n_seen++] = 1;
    return 0;
}

static void on_tap(void *user, const char *name, int il, const float *x, size_t n) {
    tap_ctx *c = user;
    char full[96];
    if (il >= 0)
        snprintf(full, sizeof(full), "%s-%d", name, il);
    else
        snprintf(full, sizeof(full), "%s", name);
    const int k = occurrence(c, full);
    char key[100];
    snprintf(key, sizeof(key), "%s#%d", full, k);
    const dump_entry *e = dump_find(c->d, full, k);
    node_stat *s = stat_of(c, key);
    if (!e || !s) {
        c->missing += e == NULL;
        c->overflow += e && !s;
        return;
    }
    const long total = e->ne[0] * e->ne[1] * e->ne[2] * e->ne[3];
    const long chunk = total / c->n_tok;
    if (chunk * c->n_tok != total || (long)n > chunk)
        return;   /* not one row per token (e.g. per-ubatch pooled keys): not compared */
    const float *ref = dump_data(c->d, e) + (size_t)c->pos * chunk;
    long nd = 0;
    for (size_t i = 0; i < n; i++) {
        if (memcmp(&x[i], &ref[i], sizeof(float)) != 0) {
            nd++;
            const float a = fabsf(x[i] - ref[i]);
            if (a > s->max_abs || isnan(a))
                s->max_abs = a;
        }
    }
    s->n_cmp += (long)n;
    s->n_diff += nd;
    if (nd && s->first_pos < 0)
        s->first_pos = c->pos;
}

static int read_prompt(FILE *f, int *ids) {
    static char line[65536];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#')
            continue;
        int n = 0;
        for (char *p = strtok(line, " ,\n"); p && n < MAX_TOK; p = strtok(NULL, " ,\n"))
            ids[n++] = atoi(p);
        return n;
    }
    return 0;
}

/* One prompt: forward with taps; returns the number of differing nodes + logit rows. */
static int run_prompt(const pn_qwen4exp_model *m, const dump_set *d, const int *ids, int n, int k,
                      int verbose) {
    static tap_ctx c;
    memset(&c, 0, sizeof(c));
    c.d = d;
    c.n_tok = n;
    const size_t V = (size_t)m->hp.n_vocab;
    pn_qwen4exp_session *s = pn_qwen4exp_session_new_ex(m, n, PN_QWEN4EXP_NUMERICS_GGML_CPU);
    float *lg = calloc(V, sizeof(float));
    if (!s || !lg || d->n_logits < (long)(n * V)) {
        printf("p%d: setup failed\n", k);
        pn_qwen4exp_session_free(s);
        free(lg);
        return 1;
    }
    pn_qwen4exp_oracle_set_tap(pn_qwen4exp_session_oracle(s), on_tap, &c);
    pn_qwen4exp_oracle_ubatch(pn_qwen4exp_session_oracle(s), n);   /* tiny_dump: one decode call */
    int bad_rows = 0, agree = 0, first_bad = -1;
    for (int p = 0; p < n; p++) {
        c.pos = p;
        c.n_seen = 0;
        if (pn_qwen4exp_session_step(s, (uint32_t)ids[p], lg, NULL) != 0) {
            printf("p%d: step %d failed\n", k, p);
            bad_rows = n;
            break;
        }
        const float *ref = d->logits + (size_t)p * V;
        const int same = memcmp(lg, ref, V * sizeof(float)) == 0;
        size_t ia = 0, ib = 0;
        for (size_t v = 1; v < V; v++) {
            if (lg[v] > lg[ia]) ia = v;
            if (ref[v] > ref[ib]) ib = v;
        }
        agree += ia == ib;
        if (!same && first_bad < 0)
            first_bad = p;
        bad_rows += !same;
    }
    int bad_nodes = 0;
    for (int i = 0; i < c.n_st; i++) {
        const node_stat *st = &c.st[i];
        bad_nodes += st->n_diff > 0;
        if (st->n_diff > 0 || verbose)
            printf("  p%d %-34s %s  diff %ld/%ld  first pos %ld  max|d| %.3g\n", k, st->name,
                   st->n_diff ? "DIFF" : "same", st->n_diff, st->n_cmp, st->first_pos, st->max_abs);
    }
    if (c.overflow)
        printf("  p%d: %ld taps past MAX_NODES not compared\n", k, c.overflow);
    bad_nodes += c.overflow > 0;
    printf("p%d  %d tokens  %d nodes compared, %d differ  logits: %d/%d rows bit-identical"
           " (first diff pos %d)  argmax %d/%d  %s\n", k, n, c.n_st, bad_nodes, n - bad_rows, n,
           first_bad, agree, n, bad_nodes || bad_rows ? "FAIL" : "PASS");
    pn_qwen4exp_session_free(s);
    free(lg);
    return bad_nodes + bad_rows;
}

/* One dump dir with its own ids.txt: the real model's short dump. */
static int run_dir(const pn_qwen4exp_model *m, const char *dir, int verbose) {
    char path[600];
    int ids[MAX_TOK];
    dump_set d;
    snprintf(path, sizeof(path), "%s/ids.txt", dir);
    FILE *f = fopen(path, "r");
    const int n = f ? read_prompt(f, ids) : 0;
    if (f)
        fclose(f);
    if (n == 0 || dump_open(&d, dir) != 0) {
        printf("cannot read %s (ids.txt, index.tsv, data.bin, logits.bin)\n", dir);
        return 1;
    }
    const int bad = run_prompt(m, &d, ids, n, 1, verbose);
    dump_close(&d);
    return bad != 0;
}

int main(int argc, char **argv) {
    const char *one = NULL, *engram = NULL, *prompts = NULL, *root = NULL;
    int verbose = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0)
            verbose = 1;
        else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc)
            one = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc)
            engram = argv[++i];
        else if (!prompts)
            prompts = argv[i];
        else
            root = argv[i];
    }
    if (argc < 3 || (!one && (!prompts || !root))) {
        fprintf(stderr, "usage: %s <tiny.gguf> <prompts.txt> <dump root> [-v]\n"
                        "       %s <model.gguf> --dir <dump dir> [--engram <shard 2>] [-v]\n",
                argv[0], argv[0]);
        return 2;
    }
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, engram) : NULL;
    if (m && one) {
        const int bad = run_dir(m, one, verbose);
        pn_qwen4exp_free(m);
        pn_gguf_close(g);
        printf("qwen4exp_oracle_gate: %s (%d of 1 prompts differ)\n", bad ? "FAIL" : "PASS", bad);
        return bad;
    }
    FILE *pf = prompts ? fopen(prompts, "r") : NULL;
    if (!m || !pf)
        return 1;
    static int ids[MAX_TOK];
    int n, k = 0, fail = 0;
    while ((n = read_prompt(pf, ids)) > 0) {
        char dir[600];
        dump_set d;
        snprintf(dir, sizeof(dir), "%s/p%d_t1", root, ++k);
        if (dump_open(&d, dir) != 0) {
            printf("p%d: cannot read %s\n", k, dir);
            fail++;
            continue;
        }
        fail += run_prompt(m, &d, ids, n, k, verbose) != 0;
        dump_close(&d);
    }
    fclose(pf);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_oracle_gate: %s (%d of %d prompts differ)\n", fail ? "FAIL" : "PASS", fail, k);
    return fail ? 1 : 0;
}
