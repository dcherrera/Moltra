/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 prefix reuse and session images on the K80 forward, six dies (2 TP2 stages + 2 engram
 * dies, die list order). Any qwen4exp GGUF: the real model, or the tiny one (the gate, no files).
 *
 * The prompt file's ids are repeated as needed. Per prefix length A (list), with B, C, D after it:
 *   ref   reset, prefill A, prefill C, then D teacher-forced one-token steps (the next ids);
 *   ckpt  reset, prefill A, checkpoint (RECURRENT), prefill B (other ids: the divergent reply),
 *         restore, prefill C, D: the prefix cache's turn tier;
 *   full  reset, prefill A, FULL image -> blob, reset, prefill B (another conversation), blob ->
 *         restore, prefill C, D: session export / restore.
 * Every arm has the same pass boundaries (A from 0, C from |A|), so its C logits and every D
 * step's logits must be the ref's BIT FOR BIT. Lines: "CMP <arm> A=.. rows=n exact=e flips=f
 * max_abs=..", "TIME A=.. ckpt_take_ms ckpt_restore_ms full_mb full_take_ms full_restore_ms",
 * "RESULT PASS|FAIL" (PASS = every row of every arm exact). Assay lines (step = A):
 * <arm>_exact (1/0), <arm>_flips, <arm>_max_abs, the times; result exact_all.
 * kv: the K / V cache format (fp32 default, f16, q8, q4, q8w; opts.kv_type). Q4 / Q8W's fp16
 * window ring laps at 256 positions, so B >= 256 makes the checkpoint arm depend on it.
 * Usage: qwen4exp_prefix_k80 <model.gguf> <engram.gguf|-> <prompt_ids|-> <A a,b,..> <B> <C> <D>
 *        <dies a,b,c,d,e,f> [kv]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#include "../src/models/qwen4exp_snapshot.h"

#define MAX_LENS 8
#define MAX_IDS (1 << 20)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

/* Token ids from a whitespace-separated file, or pseudo-random ids below `vocab` ("-"). */
static int load_ids(const char *path, uint32_t *out, int cap, int vocab) {
    int n = 0;
    if (strcmp(path, "-") != 0) {
        FILE *f = fopen(path, "r");
        unsigned v;
        while (f && n < cap && fscanf(f, "%u", &v) == 1)
            out[n++] = v;
        if (f)
            fclose(f);
        return n;
    }
    uint32_t s = 12345;
    for (n = 0; n < 4096; n++) {
        s = s * 1103515245u + 12345u;
        out[n] = (s >> 8) % (uint32_t)(vocab > 200000 ? 200000 : vocab - 16);
    }
    return n;
}

static int parse_list(const char *s, int *out, int cap) {
    int n = 0;
    while (s && *s && n < cap) {
        out[n++] = atoi(s);
        s = strchr(s, ',');
        s = s ? s + 1 : NULL;
    }
    return n;
}

typedef struct {
    pn_qwen4exp_cuda *g;
    const uint32_t *ids;
    int n_ids, vocab;
} ctx;

/* ids[(from + t) % n] for t in [0, n). */
static void span(const ctx *c, int from, int n, uint32_t *out) {
    for (int t = 0; t < n; t++)
        out[t] = c->ids[(from + t) % c->n_ids];
}

/* Prefill C then the D steps: rows[0] = C's last logits, rows[1..D] the steps'. 0 or -1. */
static int finish(ctx *c, const uint32_t *cc, int nc, const uint32_t *d, int nd, float *rows) {
    if (pn_qwen4exp_cuda_prefill(c->g, cc, nc, rows, NULL) != 0)
        return -1;
    for (int t = 0; t < nd; t++)
        if (pn_qwen4exp_cuda_step(c->g, d[t], rows + (size_t)(t + 1) * (size_t)c->vocab, NULL) != 0)
            return -1;
    return 0;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

/* Compare an arm's rows with the ref's; print and return 1 when every row is bit-identical. */
static int judge(const char *arm, int a, const float *got, const float *want, int rows, int vocab) {
    int exact = 0, flips = 0;
    double max_abs = 0;
    for (int r = 0; r < rows; r++) {
        const float *x = got + (size_t)r * (size_t)vocab, *y = want + (size_t)r * (size_t)vocab;
        exact += memcmp(x, y, (size_t)vocab * sizeof(float)) == 0;
        flips += argmax(x, vocab) != argmax(y, vocab);
        for (int i = 0; i < vocab; i++)
            if (fabs((double)x[i] - (double)y[i]) > max_abs)
                max_abs = fabs((double)x[i] - (double)y[i]);
    }
    printf("CMP %s A=%d rows=%d exact=%d flips=%d max_abs=%.3g\n", arm, a, rows, exact, flips, max_abs);
    printf("@assay metric step=%d %s_exact=%d %s_flips=%d %s_max_abs=%.6g\n", a, arm,
           exact == rows, arm, flips, arm, max_abs);
    return exact == rows;
}

/* The three arms at prefix length a. 1 all exact, 0 a mismatch, -1 a run error. */
static int run_len(ctx *c, int a, int nb, int nc, int nd, float *want, float *got) {
    uint32_t *A = malloc((size_t)a * 4), *B = malloc((size_t)nb * 4), *C = malloc((size_t)nc * 4),
             *D = malloc((size_t)nd * 4);
    pn_qwen4exp_snap *ck = NULL, *img = NULL, *back = NULL;
    unsigned char *blob = NULL;
    size_t len = 0;
    int ok = -1;
    double t0, t_first = 0, t_take = 0, t_rest = 0, t_ftake = 0, t_frest = 0;
    if (!A || !B || !C || !D)
        goto out;
    span(c, 0, a, A);
    span(c, a + 7919, nb, B);          /* elsewhere in the prompt: not A's continuation */
    span(c, a, nc, C);
    span(c, a + nc, nd, D);
    const int rows = nd + 1;
    /* ref */
    if (pn_qwen4exp_cuda_reset(c->g) || pn_qwen4exp_cuda_prefill(c->g, A, a, NULL, NULL) ||
        finish(c, C, nc, D, nd, want))
        goto out;
    /* ckpt */
    if (pn_qwen4exp_cuda_reset(c->g) || pn_qwen4exp_cuda_prefill(c->g, A, a, NULL, NULL))
        goto out;
    /* as the serve takes it: the first take pins its storage, a retake reuses it */
    t0 = now_ms();
    if (pn_qwen4exp_cuda_checkpoint(c->g, &ck) != 0)
        goto out;
    t_first = now_ms() - t0;
    t0 = now_ms();
    if (pn_qwen4exp_cuda_checkpoint(c->g, &ck) != 0)
        goto out;
    t_take = now_ms() - t0;
    if (pn_qwen4exp_cuda_prefill(c->g, B, nb, NULL, NULL))
        goto out;
    t0 = now_ms();
    if (pn_qwen4exp_cuda_restore(c->g, ck) != 0)
        goto out;
    t_rest = now_ms() - t0;
    if (finish(c, C, nc, D, nd, got))
        goto out;
    int all = judge("ckpt", a, got, want, rows, c->vocab);
    /* full */
    if (pn_qwen4exp_cuda_reset(c->g) || pn_qwen4exp_cuda_prefill(c->g, A, a, NULL, NULL))
        goto out;
    t0 = now_ms();
    img = pn_qwen4exp_cuda_snapshot(c->g, PN_QWEN4EXP_SNAP_FULL);
    if (!img || pn_qwen4exp_snap_serialize(img, 1, &blob, &len) != 0)
        goto out;
    t_ftake = now_ms() - t0;
    pn_qwen4exp_snap_free(img);
    img = NULL;
    if (pn_qwen4exp_cuda_reset(c->g) || pn_qwen4exp_cuda_prefill(c->g, B, nb, NULL, NULL))
        goto out;
    t0 = now_ms();
    back = pn_qwen4exp_snap_deserialize(blob, len, NULL);
    if (!back || pn_qwen4exp_cuda_restore(c->g, back) != 0)
        goto out;
    t_frest = now_ms() - t0;
    if (finish(c, C, nc, D, nd, got))
        goto out;
    all &= judge("full", a, got, want, rows, c->vocab);
    printf("TIME A=%d ckpt_mb=%.1f ckpt_first_ms=%.1f ckpt_take_ms=%.1f ckpt_restore_ms=%.1f "
           "full_mb=%.1f full_take_ms=%.1f full_restore_ms=%.1f\n", a,
           pn_qwen4exp_snap_bytes(ck) / 1048576.0, t_first, t_take, t_rest, len / 1048576.0, t_ftake,
           t_frest);
    printf("@assay metric step=%d ckpt_mb=%.2f ckpt_first_ms=%.2f ckpt_take_ms=%.2f ckpt_restore_ms=%.2f "
           "full_mb=%.2f full_take_ms=%.2f full_restore_ms=%.2f\n", a,
           pn_qwen4exp_snap_bytes(ck) / 1048576.0, t_first, t_take, t_rest, len / 1048576.0, t_ftake,
           t_frest);
    ok = all;
out:
    if (ok < 0)
        printf("ERROR A=%d: a step, snapshot or restore failed (stderr)\n", a);
    pn_qwen4exp_snap_free(ck);
    pn_qwen4exp_snap_free(img);
    pn_qwen4exp_snap_free(back);
    free(blob);
    free(A);
    free(B);
    free(C);
    free(D);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 9 && argc != 10) {
        fprintf(stderr, "usage: %s model engram|- prompt_ids|- A,.. B C D dies [kv]\n", argv[0]);
        return 2;
    }
    int lens[MAX_LENS], dies[8];
    const int n_lens = parse_list(argv[4], lens, MAX_LENS), nb = atoi(argv[5]), nc = atoi(argv[6]),
              nd = atoi(argv[7]), kv = argc == 10 ? pn_qwen4exp_kv_parse(argv[9]) : PN_QWEN4EXP_KV_FP32;
    if (n_lens < 1 || parse_list(argv[8], dies, 8) != 6 || nb < 1 || nc < 1 || nd < 1 || kv < 0)
        return 2;
    pn_gguf_file *gg = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = gg ? pn_qwen4exp_load(gg, strcmp(argv[2], "-") ? argv[2] : NULL) : NULL;
    if (!m) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    static uint32_t ids[MAX_IDS];
    ctx c = { NULL, ids, load_ids(argv[3], ids, MAX_IDS, m->hp.n_vocab), m->hp.n_vocab };
    int top = 0;
    for (int i = 0; i < n_lens; i++)
        top = lens[i] > top ? lens[i] : top;
    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = 2;
    o.n_rank = 2;
    o.n_engram = 2;
    for (int i = 0; i < 4; i++)
        o.stage_device[i] = dies[i];
    o.engram_device[0] = dies[4];
    o.engram_device[1] = dies[5];
    o.idx_f16 = 1;
    o.kv_type = kv;
    o.cap = top + (nb > nc ? nb : nc) + nd + 1;
    c.g = c.n_ids > 0 ? pn_qwen4exp_cuda_new(m, &o) : NULL;
    float *want = malloc((size_t)(nd + 1) * (size_t)c.vocab * sizeof(float));
    float *got = malloc((size_t)(nd + 1) * (size_t)c.vocab * sizeof(float));
    int pass = c.g && want && got, err = !pass;
    printf("model %s: %d layers, vocab %d, cap %d, KV %s, %d prompt ids\n", argv[1], m->hp.n_layer,
           c.vocab, o.cap, pn_qwen4exp_kv_name(kv), c.n_ids);
    for (int i = 0; pass >= 0 && c.g && i < n_lens; i++) {
        const int r = run_len(&c, lens[i], nb, nc, nd, want, got);
        err |= r < 0;
        pass &= r == 1;
    }
    printf("@assay result exact_all=%d\n", pass && !err);
    printf("RESULT %s\n", pass && !err ? "PASS" : "FAIL");
    free(want);
    free(got);
    pn_qwen4exp_cuda_free(c.g);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return err ? 1 : 0;
}
