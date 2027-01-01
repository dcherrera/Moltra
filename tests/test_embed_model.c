/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_embed_model.c — pn_embed_* against a reference, on a real embedding GGUF.
 *
 * Reference: tests/golden/qwen3_embedding_0.6b_ref.bin, written by
 * tools/embedding_reference.py from the Hugging Face checkpoint in float32
 * (texts: tests/data/embedding_ref_texts.txt). Checks:
 *   1. dimension = the reference's, and the token ids match the reference
 *      tokenizer's exactly (EOS appended);
 *   2. every vector is unit length and within tolerance of the reference
 *      (cosine >= PN_EMBED_TEST_COS, default 0.999; max |diff| <= 0.01);
 *   3. determinism: re-embedding in reverse order, and again after other
 *      texts, gives bit-identical vectors;
 *   4. negative control: one deliberately wrong weight (a layer's FFN norm
 *      scaled by 1.25) must FAIL the tolerance check, and restoring it must
 *      pass again — the check can go red;
 *   5. a measurement line: tokens/s, ms per text, peak RSS.
 *
 * Model: PN_EMBED_TEST_MODEL, default
 * models/qwen3-embedding-0.6b-gguf/Qwen3-Embedding-0.6B-Q8_0.gguf. Skips (exit
 * 0, [SKIP]) when the model or the reference is absent.
 */
#include "../include/pantheon.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define REF_PATH  "tests/golden/qwen3_embedding_0.6b_ref.bin"
#define MAX_TEXTS 16
#define ABS_MAX   0.01f

static int g_failed = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_failed++; \
    } \
} while (0)

typedef struct {
    int       n_texts, dim;
    char     *texts[MAX_TEXTS];
    int       n_tok[MAX_TEXTS];
    uint32_t *ids[MAX_TEXTS];
    float    *vecs;                 /* n_texts * dim */
} ref_set;

static int read_u32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }

static int load_texts(ref_set *r) {
    FILE *f = fopen("tests/data/embedding_ref_texts.txt", "r");
    if (!f) return -1;
    char line[8192];
    int n = 0;
    while (n < MAX_TEXTS && fgets(line, sizeof(line), f)) {
        size_t len = strcspn(line, "\n");
        if (len == 0) continue;
        line[len] = '\0';
        char *t = malloc(len + 1), *o = t;
        for (const char *p = line; *p; p++) {
            if (p[0] == '\\' && p[1] == 'n') { *o++ = '\n'; p++; }
            else *o++ = *p;
        }
        *o = '\0';
        r->texts[n++] = t;
    }
    fclose(f);
    return n;
}

static int load_ref(ref_set *r) {
    FILE *f = fopen(REF_PATH, "rb");
    if (!f) return -1;
    char magic[8];
    uint32_t nt = 0, dim = 0;
    int rc = -1;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "PNEMBREF", 8) != 0) goto out;
    if (read_u32(f, &nt) || read_u32(f, &dim) || nt == 0 || nt > MAX_TEXTS) goto out;
    r->n_texts = (int)nt;
    r->dim = (int)dim;
    for (int i = 0; i < r->n_texts; i++) {
        uint32_t n = 0;
        if (read_u32(f, &n) || n == 0 || n > 65536) goto out;
        r->n_tok[i] = (int)n;
        r->ids[i] = malloc(n * sizeof(uint32_t));
        if (fread(r->ids[i], 4, n, f) != n) goto out;
    }
    r->vecs = malloc((size_t)nt * dim * sizeof(float));
    if (fread(r->vecs, sizeof(float), (size_t)nt * dim, f) != (size_t)nt * dim) goto out;
    rc = 0;
out:
    fclose(f);
    return rc;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Cosine and max |diff| of a against the reference row. */
static void compare(const float *a, const float *ref, int dim, double *cos, float *maxd) {
    double dot = 0, na = 0, nb = 0;
    float m = 0;
    for (int i = 0; i < dim; i++) {
        dot += (double)a[i] * ref[i];
        na += (double)a[i] * a[i];
        nb += (double)ref[i] * ref[i];
        float d = fabsf(a[i] - ref[i]);
        if (d > m) m = d;
    }
    *cos = dot / (sqrt(na) * sqrt(nb));
    *maxd = m;
}

/* Embed every text into out[n_texts*dim] in the given order. Returns tokens run. */
static long embed_all(pn_model *m, pn_state *s, const ref_set *r, const int *order,
                      float *out) {
    long toks = 0;
    for (int k = 0; k < r->n_texts; k++) {
        int i = order[k];
        uint32_t *ids = NULL;
        int n = pn_embed_tokenize(m, r->texts[i], &ids);
        CHECK(n > 0, "text %d: tokenize returned %d", i, n);
        if (n <= 0) continue;
        double t0 = now_s();
        int rc = pn_embed_tokens(m, s, ids, n, out + (size_t)i * r->dim);
        if (getenv("PN_EMBED_TEST_TIMING"))
            printf("  text %d: %d tok %.1f ms\n", i, n, 1000.0 * (now_s() - t0));
        CHECK(rc == PN_EMBED_OK, "text %d: %s", i, pn_embed_strerror(rc));
        toks += n;
        free(ids);
    }
    return toks;
}

/* How many texts miss the tolerance (quiet: used by the negative control too). */
static int count_out_of_tolerance(const ref_set *r, const float *got, double cos_min,
                                  int verbose) {
    int bad = 0;
    for (int i = 0; i < r->n_texts; i++) {
        double cos; float maxd;
        compare(got + (size_t)i * r->dim, r->vecs + (size_t)i * r->dim, r->dim, &cos, &maxd);
        int ok = cos >= cos_min && maxd <= ABS_MAX;
        if (verbose)
            printf("  text %d (%3d tok): cos=%.6f max|d|=%.5f %s\n", i, r->n_tok[i], cos,
                   maxd, ok ? "ok" : "OUT");
        bad += !ok;
    }
    return bad;
}

static void check_tokens(pn_model *m, const ref_set *r) {
    printf("tokens:\n");
    for (int i = 0; i < r->n_texts; i++) {
        uint32_t *ids = NULL;
        int n = pn_embed_tokenize(m, r->texts[i], &ids);
        int same = n == r->n_tok[i] && memcmp(ids, r->ids[i], (size_t)n * 4) == 0;
        CHECK(same, "text %d: %d tokens vs reference %d (or ids differ)", i, n, r->n_tok[i]);
        free(ids);
    }
}

static void check_norms(const ref_set *r, const float *got) {
    for (int i = 0; i < r->n_texts; i++) {
        double ss = 0;
        for (int j = 0; j < r->dim; j++)
            ss += (double)got[(size_t)i * r->dim + j] * got[(size_t)i * r->dim + j];
        CHECK(fabs(sqrt(ss) - 1.0) < 1e-5, "text %d: norm %.7f", i, sqrt(ss));
    }
}

static void check_determinism(pn_model *m, pn_state *s, const ref_set *r, const float *fwd) {
    printf("determinism:\n");
    size_t bytes = (size_t)r->n_texts * r->dim * sizeof(float);
    float *rev = malloc(bytes), *again = malloc(bytes);
    int order[MAX_TEXTS] = { 0 };
    for (int i = 0; i < r->n_texts; i++) order[i] = r->n_texts - 1 - i;
    embed_all(m, s, r, order, rev);
    CHECK(memcmp(fwd, rev, bytes) == 0, "reverse order changed a vector");
    /* Again, now starting from the KV the reverse pass left behind. */
    for (int i = 0; i < r->n_texts; i++) order[i] = i;
    embed_all(m, s, r, order, again);
    CHECK(memcmp(fwd, again, bytes) == 0, "a second pass changed a vector");
    free(rev);
    free(again);
}

/* A wrong weight must fail the reference check; restoring it must pass. */
static void check_negative_control(pn_model *m, pn_state *s, const ref_set *r,
                                   double cos_min) {
    printf("negative control (layer FFN norm x1.25):\n");
    pn_llama_qweights *qw = (pn_llama_qweights *)m->weights;
    float *w = qw->layers[m->config.n_layer / 2].ffn_norm;
    int n = m->config.n_embd;
    float *saved = malloc((size_t)n * sizeof(float));
    memcpy(saved, w, (size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) w[i] *= 1.25f;

    float *got = malloc((size_t)r->n_texts * r->dim * sizeof(float));
    int order[MAX_TEXTS];
    for (int i = 0; i < r->n_texts; i++) order[i] = i;
    embed_all(m, s, r, order, got);
    int bad = count_out_of_tolerance(r, got, cos_min, 0);
    printf("  wrong weight: %d/%d texts out of tolerance\n", bad, r->n_texts);
    CHECK(bad > 0, "a wrong weight passed the reference check");

    memcpy(w, saved, (size_t)n * sizeof(float));
    embed_all(m, s, r, order, got);
    bad = count_out_of_tolerance(r, got, cos_min, 0);
    CHECK(bad == 0, "restored weight still out of tolerance (%d)", bad);
    free(got);
    free(saved);
}

int main(void) {
    const char *path = getenv("PN_EMBED_TEST_MODEL");
    if (!path || !*path) path = "models/qwen3-embedding-0.6b-gguf/Qwen3-Embedding-0.6B-Q8_0.gguf";
    const char *cos_env = getenv("PN_EMBED_TEST_COS");
    double cos_min = cos_env && *cos_env ? atof(cos_env) : 0.999;

    ref_set r = {0};
    if (access(path, R_OK) != 0 || load_ref(&r) != 0) {
        printf("test_embed_model: [SKIP] %s or %s not found (set PN_EMBED_TEST_MODEL)\n",
               path, REF_PATH);
        return 0;
    }
    if (load_texts(&r) != r.n_texts) {
        fprintf(stderr, "texts file does not match the reference (%d texts)\n", r.n_texts);
        return 1;
    }
    pn_model *m = pn_load(path);
    pn_state *s = m ? pn_state_new(m) : NULL;
    if (!m || !s) { fprintf(stderr, "load failed: %s\n", path); return 1; }

    CHECK(pn_embed_dim(m) == r.dim, "dim %d vs reference %d", pn_embed_dim(m), r.dim);
    check_tokens(m, &r);

    printf("reference (cos >= %.4f, max|d| <= %.3f):\n", cos_min, ABS_MAX);
    float *fwd = malloc((size_t)r.n_texts * r.dim * sizeof(float));
    int order[MAX_TEXTS];
    for (int i = 0; i < r.n_texts; i++) order[i] = i;
    embed_all(m, s, &r, order, fwd);   /* cold pass: page-in, first-touch */
    double t0 = now_s();
    long toks = embed_all(m, s, &r, order, fwd);
    double dt = now_s() - t0;
    CHECK(count_out_of_tolerance(&r, fwd, cos_min, 1) == 0, "vectors out of tolerance");
    check_norms(&r, fwd);
    check_determinism(m, s, &r, fwd);
    check_negative_control(m, s, &r, cos_min);

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifndef __APPLE__
    ru.ru_maxrss *= 1024;   /* Linux reports KiB, macOS bytes */
#endif
    printf("measure (warm): %d texts, %ld tokens in %.3f s: %.1f tok/s, %.1f ms/text, peak RSS %.0f MB\n",
           r.n_texts, toks, dt, toks / dt, 1000.0 * dt / r.n_texts,
           ru.ru_maxrss / (1024.0 * 1024.0));

    free(fwd);
    pn_state_free(s);
    pn_model_free(m);
    printf("test_embed_model: %s (%d failures)\n", g_failed ? "FAIL" : "PASS", g_failed);
    return g_failed ? 1 : 0;
}
