/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini CPU reference, gate G0: the tiny model's logits at every position of every prompt vs llama.cpp's
 * (oracle tiny_dump: <root>/p<k>_t1/logits.bin, n_tokens x vocab F32). Per prompt: max|d| / (1 + max|ref|) and the
 * teacher-forced argmax agreement; FAIL above the tolerance or on any argmax mismatch.
 * Usage: inkling2_tiny_gate <tiny.gguf> <prompts.txt> <dump root> [tol]
 * With a 5th argument `trace=K`, prompt K's traced values (src/models/inkling2.h pn_ik_set_trace) are compared with
 * the oracle's tensors of the same name, per token, and every name above the tolerance is printed once.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/inkling2.h"

#define MAX_TOK 256

static float *read_floats(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    float *v;
    long bytes;
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    v = malloc((size_t)bytes);
    *n = v && fread(v, 1, (size_t)bytes, f) == (size_t)bytes ? (size_t)bytes / sizeof(float) : 0;
    fclose(f);
    return v;
}

/* ---- trace compare: the oracle's per-tensor dump (index.tsv + data.bin) ---- */
typedef struct {
    char name[64];
    long offset, values;
} dump_entry;

static struct {
    dump_entry e[4096];
    int n, tokens, t;
    float *data;
    float tol;
    char reported[256][64];
    int n_reported;
} g_dump;

static int dump_load(const char *dir, int tokens) {
    char path[1024], line[512];
    size_t n = 0;
    snprintf(path, sizeof path, "%s/index.tsv", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f) && g_dump.n < 4096) {
        dump_entry *d = &g_dump.e[g_dump.n];
        char *fields[8];
        int nf = 0;
        for (char *p = strtok(line, "\t\n"); p && nf < 8; p = strtok(NULL, "\t\n"))
            fields[nf++] = p;
        if (nf < 8)
            continue;
        snprintf(d->name, sizeof d->name, "%s", fields[1]);
        d->values = atol(fields[2]) * atol(fields[3]) * atol(fields[4]) * atol(fields[5]);
        d->offset = atol(fields[6]) / 4;
        g_dump.n++;
    }
    fclose(f);
    snprintf(path, sizeof path, "%s/data.bin", dir);
    g_dump.data = read_floats(path, &n);
    g_dump.tokens = tokens;
    return g_dump.data ? 0 : -1;
}

static void trace_cb(const char *name, int slot, const float *v, int n, void *user) {
    char key[64];
    (void)user;
    if (slot >= 0)
        snprintf(key, sizeof key, "%s-%d", name, slot);
    else
        snprintf(key, sizeof key, "%s", name);
    for (int i = 0; i < g_dump.n; i++) {
        const dump_entry *d = &g_dump.e[i];
        if (strcmp(d->name, key) != 0 || d->values != (long)n * g_dump.tokens)
            continue;
        const float *r = g_dump.data + d->offset + (long)g_dump.t * n;
        float dd = 0.0f, sc = 0.0f;
        for (int j = 0; j < n; j++) {
            dd = fmaxf(dd, fabsf(v[j] - r[j]));
            sc = fmaxf(sc, fabsf(r[j]));
        }
        if (dd / (1.0f + sc) > g_dump.tol && g_dump.n_reported < 256) {
            for (int k = 0; k < g_dump.n_reported; k++)
                if (!strcmp(g_dump.reported[k], key))
                    return;
            snprintf(g_dump.reported[g_dump.n_reported++], 64, "%s", key);
            printf("  trace t%d %-14s rel %.3g  ours[0..3] %.5f %.5f %.5f  ref %.5f %.5f %.5f\n", g_dump.t, key,
                   dd / (1.0f + sc), v[0], v[1], v[2], r[0], r[1], r[2]);
        }
        return;
    }
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: inkling2_tiny_gate <tiny.gguf> <prompts.txt> <dump root> [tol]\n");
        return 2;
    }
    const float tol = argc > 4 ? strtof(argv[4], NULL) : 1e-5f;
    const int trace_k = argc > 5 && !strncmp(argv[5], "trace=", 6) ? atoi(argv[5] + 6) : 0;
    g_dump.tol = tol;
    pn_ik_model *m = pn_ik_model_load(argv[1]);
    FILE *pf = fopen(argv[2], "r");
    char line[4096];
    int k = 0, fails = 0;
    if (!m || !pf) {
        fprintf(stderr, "inkling2_tiny_gate: cannot open the model or the prompts\n");
        return 2;
    }
    const int V = m->hp.vocab;
    float *logits = malloc((size_t)V * sizeof(float));
    while (fgets(line, sizeof line, pf)) {
        int ids[MAX_TOK], n = 0, agree = 0;
        char path[1024], *tok = strtok(line, " \t\n,");
        size_t nref = 0;
        float d = 0.0f, scale = 0.0f;
        if (line[0] == '#' || !tok)
            continue;
        for (; tok && n < MAX_TOK; tok = strtok(NULL, " \t\n,"))
            ids[n++] = atoi(tok);
        k++;
        snprintf(path, sizeof path, "%s/p%d_t1/logits.bin", argv[3], k);
        float *ref = read_floats(path, &nref);
        if (!ref || nref != (size_t)n * (size_t)V) {
            fprintf(stderr, "p%d: %s missing or not %d x %d\n", k, path, n, V);
            return 2;
        }
        pn_ik_state *s = pn_ik_state_new(m, n + 1);
        if (k == trace_k) {
            snprintf(path, sizeof path, "%s/p%d_t1", argv[3], k);
            if (dump_load(path, n) != 0)
                return 2;
            pn_ik_set_trace(trace_cb, NULL);
        } else {
            pn_ik_set_trace(NULL, NULL);
        }
        for (int t = 0; t < n; t++) {
            g_dump.t = t;
            if (pn_ik_step(m, s, ids[t], logits) != 0)
                return 2;
            const float *r = ref + (size_t)t * (size_t)V;
            for (int i = 0; i < V; i++) {
                d = fmaxf(d, fabsf(logits[i] - r[i]));
                scale = fmaxf(scale, fabsf(r[i]));
            }
            agree += argmax(logits, V) == argmax(r, V);
        }
        const float rel = d / (1.0f + scale);
        const int ok = rel <= tol && agree == n && isfinite(rel);
        fails += !ok;
        printf("p%d  n %2d  rel %.3g  (max|d| %.3g, max|ref| %.3g)  argmax %d/%d  tol %.0e  %s\n", k, n, rel, d, scale,
               agree, n, tol, ok ? "PASS" : "FAIL");
        pn_ik_state_free(s);
        free(ref);
    }
    printf("G0 tiny: %s\n", fails ? "FAIL" : "PASS");
    free(logits);
    pn_ik_model_free(m);
    return fails ? 1 : 0;
}
