/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 4.1, gate G1 / G1s: Pantheon's oracle-mode forward on the real Q8_0 against
 * llama.cpp 74e7f44 on the same box (the scheduler jobs g1_greedy.sh / real_dumps.sh). The
 * reference context (n_ctx, n_ubatch, threads) is read from each run's params.tsv: ggml's
 * flash attention picks its kernel per ubatch size and splits a one-token decode by threads.
 *
 *   greedy <dir> [k ...]   prompts p<k>.prompt_ids, 128 greedy ids p<k>.gen_ids (llama-server).
 *                          The server cuts a prompt into batches (n_batch, user-message starts,
 *                          4 + n_ubatch and 4 tokens before the end for its checkpoints), each
 *                          split into n_ubatch ubatches: the batch starts come from
 *                          p<k>.batch_starts (from its -lv 5 log, in <dir> or -b <dir>); without
 *                          them the split is n_ubatch chunks and the line says ASSUMED.
 *                          Gate:
 *                          ids identical, or the first divergence is at a tie: the oracle's top-2
 *                          logit gap < 0.05, or an internal tie at that position (MoE top-8 or
 *                          QSA rank-512 relative margin < 1e-3 at some layer, reported). After a
 *                          divergence the reference ids are fed on (teacher forced) and later
 *                          mismatches are counted, as a diagnostic.
 *   long <dir>             one prompt (ids.txt) fed in params.tsv's chunks: the 20 dumped
 *                          (id, logit) pairs of every position bit for bit, the full logits at the
 *                          dump positions, a per-layer report of the dumped nodes there (rows.tsv /
 *                          rows.bin), and G1s: each layer's QSA selection identical to
 *                          indexer_top_k except at a tie at rank 512.
 * The short dump (every node of an 8-token prompt) is qwen4exp_oracle_gate --dir.
 * Usage: qwen4exp_g1 [-t threads] [-b batch dir] <model.gguf> <engram | ->
 *                    greedy|long <dir> [k ...]
 *   -t: the oracle's matvec threads (same bits for any count; not the reference's threads)
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp_oracle.h"

#define MAX_IDS 65536
#define TIE_GAP 0.05f       /* oracle top-2 logit gap */
#define TIE_INTERNAL 1e-3f  /* relative MoE top-8 / QSA rank-512 margin */

typedef struct {
    int n_ctx, n_ubatch, threads, chunk;
} ref_params;

/* ---- inputs ---- */

static int read_ints(const char *path, int *out, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int n = 0, c, v = 0, in = 0, neg = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            in = 1;
        } else if (c == '-' && !in) {
            neg = 1;
        } else {
            if (in && n < cap)
                out[n++] = neg ? -v : v;
            v = in = neg = 0;
        }
    }
    if (in && n < cap)
        out[n++] = neg ? -v : v;
    fclose(f);
    return n;
}

static int read_params(const char *dir, ref_params *p) {
    char path[700], key[64], val[256];
    snprintf(path, sizeof(path), "%s/params.tsv", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    memset(p, 0, sizeof(*p));
    int fa = -1;
    while (fscanf(f, "%63[^\t]\t%255[^\n]\n", key, val) == 2) {
        if (!strcmp(key, "n_ctx")) p->n_ctx = atoi(val);
        else if (!strcmp(key, "n_ubatch")) p->n_ubatch = atoi(val);
        else if (!strcmp(key, "threads")) p->threads = atoi(val);
        else if (!strcmp(key, "chunk")) p->chunk = atoi(val);
        else if (!strcmp(key, "flash_attn")) fa = !strcmp(val, "on") || !strcmp(val, "enabled");
    }
    fclose(f);
    if (p->n_ctx <= 0 || p->n_ubatch <= 0 || p->threads <= 0 || fa != 1) {
        fprintf(stderr, "%s: needs n_ctx, n_ubatch, threads and flash_attn on\n", path);
        return -1;
    }
    return 0;
}

/* ---- per-step internal margins (from the taps) ---- */

typedef struct {
    float moe, qsa;     /* smallest relative margin this step */
    int moe_il, qsa_il;
} margins;

static int cmp_desc(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

/* Relative gap between the k-th and (k+1)-th largest of x (k is 1-based), or FLT_MAX. */
static float kth_margin(const float *x, size_t n, size_t k, float *tmp) {
    if (n <= k)
        return FLT_MAX;
    memcpy(tmp, x, n * sizeof(float));
    qsort(tmp, n, sizeof(float), cmp_desc);
    const float a = tmp[k - 1], b = tmp[k];
    return (a - b) / fmaxf(fabsf(a), FLT_MIN);
}

/* ---- long mode: dumped rows ---- */

typedef struct {
    char name[64];
    int il, pos, i32;
    long off, n;    /* element offset into rows.bin, element count */
    int used;
} row_entry;

typedef struct {
    row_entry *r;
    int n;
    float *data;    /* rows.bin, F32 or I32 by entry */
} row_set;

static int rows_open(row_set *rs, const char *dir) {
    char path[700], line[1024];
    memset(rs, 0, sizeof(*rs));
    snprintf(path, sizeof(path), "%s/rows.tsv", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int cap = 0;
    while (fgets(line, sizeof(line), f)) {
        char name[96], ty[8], pos[16];
        long ne[4], off, nb;
        int call;
        if (sscanf(line, "%d\t%95s\t%7s\t%ld\t%ld\t%ld\t%ld\t%15s\t%ld\t%ld", &call, name, ty,
                   &ne[0], &ne[1], &ne[2], &ne[3], pos, &off, &nb) != 10 || pos[0] == '-')
            continue;
        if (rs->n == cap) {
            cap = cap ? 2 * cap : 4096;
            rs->r = realloc(rs->r, (size_t)cap * sizeof(*rs->r));
        }
        row_entry *e = &rs->r[rs->n++];
        memset(e, 0, sizeof(*e));
        char *dash = strrchr(name, '-');
        const int layered = dash && dash[1] && strspn(dash + 1, "0123456789") == strlen(dash + 1);
        e->il = layered ? atoi(dash + 1) : -1;
        if (layered)
            *dash = 0;
        snprintf(e->name, sizeof(e->name), "%s", name);
        e->pos = atoi(pos);
        e->i32 = !strcmp(ty, "i32");
        e->off = off / 4;
        e->n = nb / 4;
    }
    fclose(f);
    snprintf(path, sizeof(path), "%s/rows.bin", dir);
    f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    rs->data = malloc((size_t)sz + 4);
    const int ok = rs->data && fread(rs->data, 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    return ok ? 0 : -1;
}

/* The next unused row of (name, il, pos): llama.cpp's call order = the oracle's tap order. */
static row_entry *row_next(row_set *rs, const char *name, int il, int pos) {
    for (int i = 0; i < rs->n; i++) {
        row_entry *e = &rs->r[i];
        if (!e->used && e->pos == pos && e->il == il && !strcmp(e->name, name)) {
            e->used = 1;
            return e;
        }
    }
    return NULL;
}

typedef struct {
    char name[64];
    long n_rows, n_same;
    float worst_rel;
    int worst_il, worst_pos;
} node_report;

/* ---- the tap ---- */

typedef struct {
    const pn_qwen4exp_hparams *hp;
    margins mg;
    float *tmp;
    /* long mode */
    row_set *rows;
    int pos, dump_pos;  /* dump_pos: this position has rows */
    node_report rep[32];
    int n_rep;
    long g1s_layers, g1s_same, g1s_tie, g1s_diff, unmatched;
} tap_ctx;

static node_report *report_of(tap_ctx *c, const char *name) {
    for (int i = 0; i < c->n_rep; i++)
        if (!strcmp(c->rep[i].name, name))
            return &c->rep[i];
    if (c->n_rep == 32)
        return NULL;
    node_report *r = &c->rep[c->n_rep++];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    return r;
}

static void compare_row(tap_ctx *c, const char *name, int il, const float *x, size_t n) {
    row_entry *e = row_next(c->rows, name, il, c->pos);
    node_report *r = report_of(c, name);
    if (!e || !r || e->i32 || (long)n > e->n) {
        c->unmatched += e == NULL;
        return;
    }
    const float *ref = c->rows->data + e->off;
    float dmax = 0.0f, rmax = 0.0f;
    int same = 1;
    for (size_t i = 0; i < n; i++) {
        same &= memcmp(&x[i], &ref[i], sizeof(float)) == 0;
        dmax = fmaxf(dmax, fabsf(x[i] - ref[i]));
        rmax = fmaxf(rmax, fabsf(ref[i]));
    }
    const float rel = dmax / fmaxf(rmax, FLT_MIN);
    r->n_rows++;
    r->n_same += same;
    if (!same && (rel > r->worst_rel || r->n_rows - r->n_same == 1)) {
        r->worst_rel = rel;
        r->worst_il = il;
        r->worst_pos = c->pos;
    }
}

/* G1s at one layer: the oracle's top budget blocks (score desc, index asc) vs indexer_top_k. */
static void compare_selection(tap_ctx *c, int il, const float *score, size_t n_blk) {
    const int budget = c->hp->idx_top_k / c->hp->compress_ratio;
    row_entry *e = row_next(c->rows, "indexer_top_k", il, c->pos);
    if (!e || !e->i32 || (long)n_blk <= budget)
        return;
    const int *ref = (const int *)(c->rows->data + e->off);
    char *in_ref = calloc(n_blk, 1), *in_ora = calloc(n_blk, 1);
    for (long i = 0; i < e->n; i++)
        if (ref[i] >= 0 && (size_t)ref[i] < n_blk)
            in_ref[ref[i]] = 1;
    for (int k = 0; k < budget; k++) {
        size_t best = n_blk;
        for (size_t b = 0; b < n_blk; b++)
            if (!in_ora[b] && (best == n_blk || score[b] > score[best]))
                best = b;
        in_ora[best] = 1;
    }
    const float edge = kth_margin(score, n_blk, (size_t)budget, c->tmp);
    long diff = 0;
    for (size_t b = 0; b < n_blk; b++)
        diff += in_ref[b] != in_ora[b];
    c->g1s_layers++;
    if (!diff)
        c->g1s_same++;
    else if (edge == 0.0f)
        c->g1s_tie++;
    else {
        c->g1s_diff++;
        printf("  G1s pos %d layer %d: %ld blocks differ (rank-512 margin %.3g)\n", c->pos, il,
               diff, edge);
    }
    free(in_ref);
    free(in_ora);
}

static void on_tap(void *user, const char *name, int il, const float *x, size_t n) {
    tap_ctx *c = user;
    if (!strcmp(name, "ffn_moe_probs")) {
        const float m = kth_margin(x, n, (size_t)c->hp->n_expert_used, c->tmp);
        if (m < c->mg.moe) {
            c->mg.moe = m;
            c->mg.moe_il = il;
        }
    } else if (!strcmp(name, "indexer_score")) {
        const int budget = c->hp->idx_top_k / c->hp->compress_ratio;
        const float m = kth_margin(x, n, (size_t)budget, c->tmp);
        if (m < c->mg.qsa) {
            c->mg.qsa = m;
            c->mg.qsa_il = il;
        }
        if (c->rows && c->dump_pos)
            compare_selection(c, il, x, n);
    }
    if (c->rows && c->dump_pos)
        compare_row(c, name, il, x, n);
}

static void margins_reset(margins *m) {
    m->moe = m->qsa = FLT_MAX;
    m->moe_il = m->qsa_il = -1;
}

static int argmax(const float *x, size_t n, float *gap) {
    size_t a = 0;
    for (size_t i = 1; i < n; i++)
        if (x[i] > x[a])
            a = i;
    float second = -FLT_MAX;
    for (size_t i = 0; i < n; i++)
        if (i != a && x[i] > second)
            second = x[i];
    if (gap)
        *gap = x[a] - second;
    return (int)a;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int g_threads = 1;
static const char *g_batch_dir;   /* p<k>.batch_starts, else the greedy dir */

static pn_qwen4exp_oracle *oracle_for(const pn_qwen4exp_model *m, int cap, const ref_params *p,
                                      tap_ctx *c) {
    pn_qwen4exp_oracle *o = pn_qwen4exp_oracle_new(m, cap);
    if (o) {
        if (pn_qwen4exp_oracle_set_threads(o, g_threads) != 0)
            fprintf(stderr, "qwen4exp_g1: %d threads not started, running serially\n", g_threads);
        pn_qwen4exp_oracle_set_reference(o, p->n_ctx, p->threads);
        pn_qwen4exp_oracle_set_tap(o, on_tap, c);
    }
    return o;
}

/* ---- greedy ---- */

static int greedy_one(const pn_qwen4exp_model *m, const char *dir, int k, const ref_params *p) {
    static int ids[MAX_IDS], gen[1024];
    char path[700];
    snprintf(path, sizeof(path), "%s/p%d.prompt_ids", dir, k);
    const int n = read_ints(path, ids, MAX_IDS);
    snprintf(path, sizeof(path), "%s/p%d.gen_ids", dir, k);
    const int n_gen = read_ints(path, gen, 1024);
    if (n <= 0 || n_gen <= 0) {
        printf("p%d: no prompt_ids / gen_ids in %s\n", k, dir);
        return 1;
    }
    const size_t V = (size_t)m->hp.n_vocab;
    tap_ctx c = { .hp = &m->hp, .tmp = malloc(65536 * sizeof(float)) };
    float *lg = malloc(V * sizeof(float));
    pn_qwen4exp_oracle *o = oracle_for(m, n + n_gen, p, &c);
    if (!o || !lg || !c.tmp)
        return 1;
    /* the server's batches (starts ascending, first 0), each split into n_ubatch ubatches */
    static int bs[MAX_IDS];
    snprintf(path, sizeof(path), "%s/p%d.batch_starts", g_batch_dir ? g_batch_dir : dir, k);
    int n_bs = read_ints(path, bs, MAX_IDS);
    const int split_known = n_bs > 0 && bs[0] == 0;
    if (!split_known) {
        bs[0] = 0;
        n_bs = 1;
    }
    char ubs[512] = "";   /* the ubatch sizes used, for the record */
    const double t0 = now();
    int rc = 0, b = 0, ub_end = 0;
    for (int i = 0; i < n && rc == 0; i++) {
        if (i == ub_end) {
            while (b < n_bs && bs[b] <= i)
                b++;
            const int batch_end = b < n_bs && bs[b] < n ? bs[b] : n;
            ub_end = i + p->n_ubatch < batch_end ? i + p->n_ubatch : batch_end;
            pn_qwen4exp_oracle_ubatch(o, ub_end - i);
            const size_t l = strlen(ubs);
            if (l + 16 < sizeof(ubs))
                snprintf(ubs + l, sizeof(ubs) - l, "%s%d", l ? "," : "", ub_end - i);
        }
        margins_reset(&c.mg);
        rc = pn_qwen4exp_oracle_step(o, (uint32_t)ids[i], i == n - 1 ? lg : NULL, NULL);
    }
    const double t1 = now();
    int first = -1, later = 0, verdict_tie = 0;
    float first_gap = 0.0f;
    margins first_mg = c.mg;
    for (int g = 0; g < n_gen && rc == 0; g++) {
        float gap;
        const int tok = argmax(lg, V, &gap);
        if (tok != gen[g]) {
            if (first < 0) {
                first = g;
                first_gap = gap;
                first_mg = c.mg;
                verdict_tie = gap < TIE_GAP || c.mg.moe < TIE_INTERNAL || c.mg.qsa < TIE_INTERNAL;
            } else {
                later++;
            }
        }
        if (g + 1 < n_gen) {
            margins_reset(&c.mg);
            rc = pn_qwen4exp_oracle_step(o, (uint32_t)gen[g], lg, NULL);
        }
    }
    const double t2 = now();
    const char *v = rc ? "ERROR" : first < 0 ? "PASS" : verdict_tie ? "TIE" : "FAIL";
    printf("p%d  prompt %d  gen %d  ubatches %s (%s)  ", k, n, n_gen, ubs,
           split_known ? "server batches" : "ASSUMED: no batch_starts");
    if (first < 0)
        printf("ids identical");
    else
        printf("first divergence at gen %d (pos %d): top-2 gap %.4g, MoE margin %.3g (layer %d), "
               "QSA margin %.3g (layer %d); %d later mismatches teacher-forced", first,
               n - 1 + first, first_gap, first_mg.moe, first_mg.moe_il, first_mg.qsa,
               first_mg.qsa_il, later);
    printf("  prefill %.1f s, decode %.2f s/token  %s\n", t1 - t0, (t2 - t1) / n_gen, v);
    pn_qwen4exp_oracle_free(o);
    free(lg);
    free(c.tmp);
    return rc || (first >= 0 && !verdict_tie);
}

/* ---- long ---- */

static int long_run(const pn_qwen4exp_model *m, const char *dir, const ref_params *p) {
    static int ids[MAX_IDS];
    char path[700];
    snprintf(path, sizeof(path), "%s/ids.txt", dir);
    const int n = read_ints(path, ids, MAX_IDS);
    row_set rs;
    if (n <= 0 || rows_open(&rs, dir) != 0) {
        printf("long: cannot read ids.txt / rows.tsv / rows.bin in %s\n", dir);
        return 1;
    }
    const size_t V = (size_t)m->hp.n_vocab;
    const size_t H = (size_t)m->hp.hc_count * m->hp.n_embd;
    long n_full = 0;
    snprintf(path, sizeof(path), "%s/logits.bin", dir);
    FILE *fl = fopen(path, "rb");
    snprintf(path, sizeof(path), "%s/topk.tsv", dir);
    FILE *ft = fopen(path, "r");
    tap_ctx c = { .hp = &m->hp, .tmp = malloc(65536 * sizeof(float)), .rows = &rs };
    float *lg = malloc(V * sizeof(float)), *full = malloc(V * sizeof(float));
    float *h = malloc(H * sizeof(float));
    pn_qwen4exp_oracle *o = oracle_for(m, n, p, &c);
    if (!o || !lg || !full || !h || !c.tmp || !fl || !ft)
        return 1;
    const int chunk = p->chunk > 0 ? p->chunk : n;
    long top_pairs = 0, top_same = 0, top1 = 0, full_same = 0;
    int first_bad = -1, rc = 0;
    static char line[1 << 16];
    const double t0 = now();
    for (int i = 0; i < n && rc == 0; i++) {
        if (i % chunk == 0)
            pn_qwen4exp_oracle_ubatch(o, n - i < chunk ? n - i : chunk);
        c.pos = i;
        c.dump_pos = 0;
        for (int r = 0; r < rs.n && !c.dump_pos; r++)
            c.dump_pos = rs.r[r].pos == i;
        margins_reset(&c.mg);
        rc = pn_qwen4exp_oracle_step(o, (uint32_t)ids[i], lg, h);
        if (rc || !fgets(line, sizeof(line), ft) || atoi(line) != i) {
            rc = -1;
            break;
        }
        int same = 1, k = 0, ref_top = -1;
        for (char *t = strchr(line, '\t'); t; t = strchr(t + 1, '\t'), k++) {
            const int id = atoi(t + 1);
            const float v = strtof(strchr(t, ':') + 1, NULL);
            if (k == 0)
                ref_top = id;
            same &= id >= 0 && (size_t)id < V && memcmp(&lg[id], &v, sizeof(float)) == 0;
        }
        top_pairs++;
        top_same += same;
        top1 += argmax(lg, V, NULL) == ref_top;
        if (!same && first_bad < 0)
            first_bad = i;
        if (c.dump_pos) {
            const int got = fread(full, sizeof(float), V, fl) == V;
            full_same += got && !memcmp(full, lg, V * sizeof(float));
            n_full++;
            compare_row(&c, "h_nextn", -1, h, H);
        }
    }
    printf("long  %d tokens in chunks of %d (%.0f s)%s\n", n, chunk, now() - t0,
           rc ? "  STEP ERROR" : "");
    printf("  top-20 logits bit-identical at %ld/%ld positions (first differing %d), top-1 %ld/%ld;"
           " full logits identical at %ld/%ld dump positions\n", top_same, top_pairs, first_bad,
           top1, top_pairs, full_same, n_full);
    for (int i = 0; i < c.n_rep; i++) {
        const node_report *r = &c.rep[i];
        printf("  %-22s rows %ld, bit-identical %ld", r->name, r->n_rows, r->n_same);
        if (r->n_same < r->n_rows)
            printf(", worst rel %.3g (layer %d, pos %d)", r->worst_rel, r->worst_il, r->worst_pos);
        printf("\n");
    }
    long not_tapped = 0;
    for (int r = 0; r < rs.n; r++)
        not_tapped += !rs.r[r].used;
    printf("  dumped rows the oracle does not tap: %ld\n", not_tapped);
    printf("  G1s: %ld selecting layers, %ld identical, %ld differ at a rank-512 tie, %ld differ"
           "  %s\n",
           c.g1s_layers, c.g1s_same, c.g1s_tie, c.g1s_diff, c.g1s_diff ? "FAIL" : "PASS");
    pn_qwen4exp_oracle_free(o);
    fclose(fl);
    fclose(ft);
    free(lg);
    free(full);
    free(h);
    free(c.tmp);
    free(rs.r);
    free(rs.data);
    return rc != 0 || c.g1s_diff != 0 || top_same != top_pairs;
}

int main(int argc, char **argv) {
    while (argc > 2 && (!strcmp(argv[1], "-t") || !strcmp(argv[1], "-b"))) {
        if (!strcmp(argv[1], "-t"))
            g_threads = atoi(argv[2]);
        else
            g_batch_dir = argv[2];
        argv += 2;
        argc -= 2;
    }
    if (argc < 5) {
        fprintf(stderr, "usage: %s [-t threads] [-b batch dir] <model.gguf> <engram | -> "
                        "greedy|long <dir> [k ...]\n", argv[0]);
        return 2;
    }
    const char *engram = strcmp(argv[2], "-") ? argv[2] : NULL, *mode = argv[3], *dir = argv[4];
    ref_params p;
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, engram) : NULL;
    if (!m || read_params(dir, &p) != 0)
        return 1;
    printf("reference: n_ctx %d, n_ubatch %d, threads %d, chunk %d; oracle matvec threads %d\n",
           p.n_ctx, p.n_ubatch, p.threads, p.chunk, g_threads);
    int fail = 0, runs = 0;
    if (!strcmp(mode, "greedy")) {
        for (int k = 1; k <= 64; k++) {
            int want = argc == 5;
            for (int i = 5; i < argc; i++)
                want |= atoi(argv[i]) == k;
            char path[700];
            snprintf(path, sizeof(path), "%s/p%d.prompt_ids", dir, k);
            FILE *f = want ? fopen(path, "r") : NULL;
            if (!f)
                continue;
            fclose(f);
            fail += greedy_one(m, dir, k, &p);
            runs++;
        }
    } else if (!strcmp(mode, "long")) {
        fail = long_run(m, dir, &p);
        runs = 1;
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_g1 %s: %s (%d of %d runs fail)\n", mode, fail || !runs ? "FAIL" : "PASS", fail,
           runs);
    return fail || !runs;
}
