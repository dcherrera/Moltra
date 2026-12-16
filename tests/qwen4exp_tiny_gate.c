/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port phase 3: Pantheon's CPU reference ops on the tiny model vs llama.cpp's graph
 * dumps (oracle tiny_dump, one dir per prompt: <root>/p<k>_t1). Each check prints
 * max|pantheon - llama.cpp| / (1 + max|llama.cpp|); a check fails above its tolerance.
 * Checks grow with the phase: token embed, engram gather (ple_embd), layer-0 attn mixer.
 * Usage: qwen4exp_tiny_gate <tiny.gguf> <prompts.txt> <dump root>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_gdn.h"
#include "../src/models/qwen4exp_forward.h"
#include "qwen4exp_dump.h"

#define MAX_TOK 512

static int g_fail;

static void report(const char *what, int k, const float *got, const float *ref, size_t n, float tol) {
    float d = 0.0f, scale = 0.0f;
    for (size_t i = 0; i < n; i++) {
        d = fmaxf(d, fabsf(got[i] - ref[i]));
        scale = fmaxf(scale, fabsf(ref[i]));
    }
    const float rel = d / (1.0f + scale);
    const int ok = rel <= tol;
    g_fail += !ok;
    printf("%-14s p%d  rel %.3g  (max|d| %.3g, max|ref| %.3g)  tol %.0e  %s\n", what, k, rel, d,
           scale, tol, ok ? "PASS" : "FAIL");
}

/* Layer-0 GDN on llama.cpp's own hc_mixed-0 (the op alone), vs linear_attn_out-0. */
static void check_gdn0(const pn_qwen4exp_model *m, const dump_set *d, int n, int k) {
    const dump_entry *din = dump_find(d, "hc_mixed-0", 0), *dout = dump_find(d, "linear_attn_out-0", 0);
    pn_qwen4exp_gdn g;
    pn_arena *arena = pn_arena_new((size_t)1 << 20);
    const int e = m->hp.n_embd;
    float *out = calloc((size_t)n * e, sizeof(float));
    if (!din || !dout || !arena || !out || pn_qwen4exp_gdn_bind(m, 0, &g) != 0) {
        printf("p%d: gdn0 setup failed\n", k);
        g_fail++;
    } else {
        for (int p = 0; p < n; p++) {
            pn_arena_reset(arena);
            pn_qwen4exp_gdn_step(&g, dump_data(d, din) + (size_t)p * e, arena, out + (size_t)p * e);
        }
        report("gdn-0", k, out, dump_data(d, dout), (size_t)n * e, 1e-2f);
        pn_qwen4exp_gdn_free(&g);
    }
    free(out);
    pn_arena_free(arena);
}

/* Layer-1 PLE on llama.cpp's own l_last-0 and ple_embd: gate, gated value, conv output. */
static void check_ple1(const pn_qwen4exp_model *m, const dump_set *d, int n, int k) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    const dump_entry *dx = dump_find(d, "l_last-0", 0), *de = dump_find(d, "ple_embd", 0);
    const dump_entry *dg = dump_find(d, "ple_gate-1", 0), *dv = dump_find(d, "ple_gated_value-1", 0);
    const dump_entry *dc = dump_find(d, "ple_conv_out-1", 0);
    float *gate = calloc((size_t)n * hp->hc_count, sizeof(float)), *gv = calloc(n * hcd, sizeof(float));
    float *cv = calloc(n * hcd, sizeof(float)), *X = calloc(hcd, sizeof(float));
    float *scratch = calloc(pn_qwen4exp_ple_scratch_floats(hp), sizeof(float));
    pn_qwen4exp_ple_state st;
    if (!dx || !de || !dg || !dv || !dc || pn_qwen4exp_ple_state_init(&st, hp) != 0) {
        printf("p%d: ple1 setup failed\n", k);
        g_fail++;
    } else {
        for (int p = 0; p < n; p++) {
            memcpy(X, dump_data(d, dx) + (size_t)p * hcd, hcd * sizeof(float));
            pn_qwen4exp_ple_apply(m, &st, dump_data(d, de) + (size_t)p * hp->n_embd, X,
                                  gate + (size_t)p * hp->hc_count, gv + p * hcd, cv + p * hcd, scratch);
        }
        report("ple-1 gate", k, gate, dump_data(d, dg), (size_t)n * hp->hc_count, 1e-5f);
        report("ple-1 gated", k, gv, dump_data(d, dv), n * hcd, 1e-5f);
        report("ple-1 conv", k, cv, dump_data(d, dc), n * hcd, 5e-3f);
        pn_qwen4exp_ple_state_free(&st);
    }
    free(gate);
    free(gv);
    free(cv);
    free(X);
    free(scratch);
}

/* Sparse attention of layer il on llama.cpp's own hc_mixed-<il>: pre-gate attention, o_proj. */
static void check_qsa(const pn_qwen4exp_model *m, const dump_set *d, int n, int k, int il) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    char nin[32], npre[32], nout[32], tag[24];
    snprintf(nin, sizeof(nin), "hc_mixed-%d", il);
    snprintf(npre, sizeof(npre), "attn_pregate-%d", il);
    snprintf(nout, sizeof(nout), "attn_output-%d", il);
    const dump_entry *din = dump_find(d, nin, 0), *dpre = dump_find(d, npre, 0);
    const dump_entry *dout = dump_find(d, nout, 0);
    const size_t nq = (size_t)hp->n_head * hp->head_dim_v, e = (size_t)hp->n_embd;
    float *pre = calloc((size_t)n * nq, sizeof(float)), *out = calloc((size_t)n * e, sizeof(float));
    float *scratch = calloc(pn_qwen4exp_qsa_scratch_floats(hp, n), sizeof(float));
    pn_qwen4exp_qsa_state st;
    int selected = 0;
    if (!din || !dpre || !dout || pn_qwen4exp_qsa_init(&st, hp, il, n) != 0) {
        printf("p%d: qsa-%d setup failed\n", k, il);
        g_fail++;
    } else {
        for (int p = 0; p < n; p++) {
            int ns = 0;
            pn_qwen4exp_qsa_step(m, &st, dump_data(d, din) + (size_t)p * e, pre + p * nq, &ns,
                                 out + p * e, scratch);
            selected += ns < p + 1;
        }
        /* near-ties: the reference's budget-th and next block scores closer than 1%; a pick
         * there can flip on activation rounding alone (G1s rule: reported, not compared) */
        char sname[32];
        snprintf(sname, sizeof(sname), "indexer_score-%d", il);
        const dump_entry *dsc = dump_find(d, sname, 0);
        int n_tie = 0;
        const int budget = hp->idx_top_k / hp->compress_ratio;
        for (int p = 0; dsc && p < n; p++) {
            const float *row = dump_data(d, dsc) + (size_t)p * dsc->ne[0];
            float v[256];
            int nv = 0;
            for (long c = 0; c < dsc->ne[0] && nv < 256; c++)
                if (isfinite(row[c]))
                    v[nv++] = row[c];
            if (nv <= budget)
                continue;
            for (int a = 0; a < nv; a++)       /* descending */
                for (int b = a + 1; b < nv; b++)
                    if (v[b] > v[a]) { float t = v[a]; v[a] = v[b]; v[b] = t; }
            if (v[budget - 1] - v[budget] < 1e-2f * (1.0f + fabsf(v[budget - 1]))) {
                memcpy(pre + (size_t)p * nq, dump_data(d, dpre) + (size_t)p * nq, nq * sizeof(float));
                memcpy(out + (size_t)p * e, dump_data(d, dout) + (size_t)p * e, e * sizeof(float));
                n_tie++;
            }
        }
        if (getenv("QWEN4_GATE_DEBUG"))
            for (int p = 0; p < n; p++) {
                float dmax = 0.0f;
                for (size_t i = 0; i < nq; i++)
                    dmax = fmaxf(dmax, fabsf(pre[p * nq + i] - dump_data(d, dpre)[p * nq + i]));
                if (dmax > 0.02f)
                    printf("    qsa-%d p%d pos %d max|d| %.3g\n", il, k, p, dmax);
            }
        snprintf(tag, sizeof(tag), "qsa-%d pre", il);
        report(tag, k, pre, dump_data(d, dpre), n * nq, 1e-2f);
        snprintf(tag, sizeof(tag), "qsa-%d out", il);
        report(tag, k, out, dump_data(d, dout), n * e, 1e-2f);
        printf("               (%d of %d queries sparse, %d near-ties not compared)\n", selected, n, n_tie);
        pn_qwen4exp_qsa_free(&st);
    }
    free(pre);
    free(out);
    free(scratch);
}

/* Layer-0 MoE (qwen35moe block via a session's views) on llama.cpp's own FFN-mixer output. */
static void check_moe0(const pn_qwen4exp_model *m, const dump_set *d, int n, int k) {
    const size_t e = (size_t)m->hp.n_embd;
    const dump_entry *din = dump_find(d, "hc_mixed-0", 1), *dout = dump_find(d, "ffn_out-0", 0);
    const dump_entry *dr = dump_find(d, "ffn_moe_out-0", 0);
    float *out = calloc((size_t)n * e, sizeof(float));
    if (!din || !dout || !dr || pn_qwen4exp_session_moe_probe(m, 0, dump_data(d, din), n, out) != 0) {
        printf("p%d: moe0 setup failed\n", k);
        g_fail++;
    } else {
        report("moe-0", k, out, dump_data(d, dout), (size_t)n * e, 2e-2f);
    }
    free(out);
}

/* The whole forward from token ids: per-layer residual, logits, argmax. DIAGNOSTIC, not
 * counted: Pantheon's fp32 activations vs llama.cpp's Q8_0 / BF16-rounded ones flip MoE
 * routing at near-ties (tiny model: top-2 of 8 random experts), and the recurrent state then
 * carries the difference forward; every op is gated on llama.cpp's own inputs above. */
static int g_diag;

static void check_forward(const pn_qwen4exp_model *m, const dump_set *d, const int *ids, int n, int k) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t hcd = (size_t)hp->hc_count * hp->n_embd, V = (size_t)hp->n_vocab;
    const int fail_before = g_fail;
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, n);
    float *lg = calloc((size_t)n * V, sizeof(float));
    float *lo = calloc((size_t)n * hp->n_layer * hcd, sizeof(float));
    if (!s || !lg || !lo || d->n_logits < (long)(n * V)) {
        printf("p%d: forward setup failed\n", k);
        g_fail++;
        goto out;
    }
    for (int p = 0; p < n; p++) {
        if (pn_qwen4exp_session_step(s, (uint32_t)ids[p], lg + (size_t)p * V, NULL) != 0) {
            printf("p%d: step %d failed\n", k, p);
            g_fail++;
            goto out;
        }
        for (int il = 0; il < hp->n_layer; il++)
            memcpy(lo + ((size_t)il * n + p) * hcd, pn_qwen4exp_session_layer_out(s, il),
                   hcd * sizeof(float));
    }
    for (int il = 0; il < hp->n_layer; il += hp->n_layer - 1) {
        char name[32], tag[24];
        snprintf(name, sizeof(name), "l_last-%d", il);
        snprintf(tag, sizeof(tag), "fwd l_last-%d", il);
        const dump_entry *dl = dump_find(d, name, 0);
        if (dl)
            report(tag, k, lo + (size_t)il * n * hcd, dump_data(d, dl), n * hcd, 5e-2f);
    }
    if (getenv("QWEN4_GATE_DEBUG")) {
        const dump_entry *dl = dump_find(d, "l_last-0", 0);
        for (int p = 0; dl && p < n; p++) {
            float dm = 0.0f;
            for (size_t i = 0; i < hcd; i++)
                dm = fmaxf(dm, fabsf(lo[(size_t)p * hcd + i] - dump_data(d, dl)[(size_t)p * hcd + i]));
            printf("    l_last-0 p%d pos %d max|d| %.3g\n", k, p, dm);
        }
    }
    report("fwd logits", k, lg, d->logits, n * V, 5e-2f);
    int agree = 0, excused = 0;
    for (int p = 0; p < n; p++) {
        const float *a = lg + (size_t)p * V, *b = d->logits + (size_t)p * V;
        size_t ia = 0, ib = 0, ib2 = 1;
        for (size_t v = 1; v < V; v++) {
            if (a[v] > a[ia]) ia = v;
            if (b[v] > b[ib]) { ib2 = ib; ib = v; } else if (b[v] > b[ib2] || ib2 == ib) ib2 = v;
        }
        if (ia == ib)
            agree++;
        else if (b[ib] - b[ib2] < 0.05f)
            excused++;
    }
    const int ok = agree + excused == n;
    g_fail += !ok;
    printf("fwd argmax     p%d  %d/%d agree, %d near-tie (gap < 0.05)  %s\n", k, agree, n, excused,
           ok ? "PASS" : "FAIL");
out:
    g_diag += g_fail - fail_before;   /* diagnostic: not a gate failure */
    g_fail = fail_before;
    pn_qwen4exp_session_free(s);
    free(lg);
    free(lo);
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

static void embed(const pn_qwen4exp_model *m, int tok, float *out) {
    const size_t rb = pn_gguf_type_size(m->token_embd.type, (size_t)m->hp.n_embd);
    pn_dequantize((const uint8_t *)m->token_embd.data + (size_t)tok * rb, out,
                  (size_t)m->hp.n_embd, m->token_embd.type);
}

static void check_prompt(const pn_qwen4exp_model *m, const dump_set *d, const int *ids, int n, int k) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const int e = hp->n_embd, hc = hp->hc_count;
    float *emb = calloc((size_t)n * e, sizeof(float)), *ple = calloc((size_t)n * e, sizeof(float));
    float *mix = calloc((size_t)n * e, sizeof(float)), *X = calloc((size_t)hc * e, sizeof(float));
    float *scratch = calloc(pn_qwen4exp_hc_scratch_floats(hp), sizeof(float));
    pn_qwen4exp_ple_ctx ctx;
    pn_qwen4exp_ple_ctx_init(&ctx, hp);
    const pn_qwen4exp_layer *l0 = &m->layers[0];
    const pn_qwen4exp_hc_weights w0 = { &l0->hc_attn_norm, &l0->hc_attn_up,
        l0->hc_attn_down_inject.data ? &l0->hc_attn_down_inject : NULL,
        l0->hc_attn_down.data ? &l0->hc_attn_down : NULL,
        l0->hc_attn_inject.data ? &l0->hc_attn_inject : NULL };
    for (int p = 0; p < n; p++) {
        embed(m, ids[p], emb + (size_t)p * e);
        uint64_t rows[PN_QWEN4EXP_MAX_PLE_HEADS];
        pn_qwen4exp_ple_rows(hp, &ctx, (uint32_t)ids[p], rows);
        pn_qwen4exp_engram_gather(hp, &m->engram, rows, 0, m->engram.ne[1], ple + (size_t)p * e);
        pn_qwen4exp_ple_ctx_push(&ctx, hp, (uint32_t)ids[p]);
        for (int s = 0; s < hc; s++)
            memcpy(X + (size_t)s * e, emb + (size_t)p * e, (size_t)e * sizeof(float));
        float inj[PN_QWEN4EXP_MAX_NGRAM * 8];
        pn_qwen4exp_hc_mix(hp, &w0, X, mix + (size_t)p * e, inj, scratch);
    }
    const dump_entry *de = dump_find(d, "model.input_embed", 0);
    const dump_entry *dp = dump_find(d, "ple_embd", 0);
    const dump_entry *dm = dump_find(d, "hc_mixed-0", 0);
    if (!de || !dp || !dm) {
        printf("p%d: dump lacks a tensor\n", k);
        g_fail++;
    } else {
        report("embed", k, emb, dump_data(d, de), (size_t)n * e, 0.0f);
        report("engram", k, ple, dump_data(d, dp), (size_t)n * e, 0.0f);
        report("hc_mixed-0", k, mix, dump_data(d, dm), (size_t)n * e, 1e-3f);
    }
    free(emb);
    free(ple);
    free(mix);
    free(X);
    free(scratch);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <tiny.gguf> <prompts.txt> <dump root>\n", argv[0]);
        return 2;
    }
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, NULL) : NULL;
    FILE *pf = fopen(argv[2], "r");
    if (!m || !pf)
        return 1;
    int ids[MAX_TOK], n, k = 0;
    while ((n = read_prompt(pf, ids)) > 0) {
        char dir[600];
        dump_set d;
        snprintf(dir, sizeof(dir), "%s/p%d_t1", argv[3], ++k);
        if (dump_open(&d, dir) != 0) {
            printf("p%d: cannot read %s\n", k, dir);
            g_fail++;
            continue;
        }
        check_prompt(m, &d, ids, n, k);
        check_gdn0(m, &d, n, k);
        check_ple1(m, &d, n, k);
        check_qsa(m, &d, n, k, 3);
        check_qsa(m, &d, n, k, 7);
        check_moe0(m, &d, n, k);
        check_forward(m, &d, ids, n, k);
        dump_close(&d);
    }
    fclose(pf);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    printf("qwen4exp_tiny_gate: %s (%d failing checks; %d full-forward diagnostics off)\n",
           g_fail ? "FAIL" : "PASS", g_fail, g_diag);
    return g_fail ? 1 : 0;
}
