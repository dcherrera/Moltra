/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_ops_metal.c
 * @brief  The Metal encoder op table (qwen3_asr_ops_metal.c) against the C reference table, and profile
 *         mac-metal-bf16 through pn_open.
 *
 * 1. An encoder at the model's widths (128 mels, 480 stem channels, d 1024, 16 heads, FFN 4096, out 2048; 2
 *    layers) with random BF16 matrices in one page-aligned mapping, the way a model file is mapped: pn_asr_encode
 *    on Metal vs the reference over 3 chunks (the last one partial), worst |delta| / RMS <= 1e-4; the positional
 *    add bit-exact; the reference runs the same weights bit for bit while they are bound and after
 *    pn_asr_ops_metal_free (the model's vectors are never changed); a non-BF16 matrix is refused.
 * 2. The tiny Qwen3-ASR model: mac-metal-bf16 reports backend "metal-encoder", its encoder output matches a
 *    mac-bf16 load's, both transcribe; with PN_METAL_DISABLE=1 (or a build without Metal) it loads on the CPU
 *    and says why.
 *
 * Without USE_METAL only the fallback checks run.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/audio/log_mel.h"
#include "../src/core/engine.h"
#include "../src/models/qwen3_asr_cache.h"
#include "../src/models/qwen3_asr_load.h"
#include "../src/models/qwen3_asr_ops_metal.h"
#include "../src/models/qwen3_asr_pass.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_qwen3_asr_ops_metal"
#define SR 16000
#define ENC_TOL 1e-4

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

#ifdef USE_METAL
static uint32_t g_rng = 0x1234567u;

static float urand(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)((int32_t)g_rng) / 2147483648.0f;
}

static double rel_err(const float *a, const float *b, size_t n)
{
    double ss = 0.0, worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (!(d == d))
            return 1e30;
        ss += (double)b[i] * b[i];
        worst = d > worst ? d : worst;
    }
    return n && ss > 0.0 ? worst / sqrt(ss / (double)n) : worst;
}

/* The synthetic encoder: matrices carved out of one mapping, vectors on the heap. */
typedef struct {
    pn_asr_hparams hp;
    pn_asr_encoder_weights w;
    uint8_t *map;
    size_t map_size, used;
    float *vecs[256];
    int n_vecs;
} synth;

static void mat(synth *s, pn_asr_weight *w, int rows, int cols)
{
    if (s->used + (size_t)rows * (size_t)cols * 2 > s->map_size) {
        s->used = s->map_size + 1;   /* synth_make fails */
        return;
    }
    uint16_t *p = (uint16_t *)(s->map + s->used);
    float scale = 1.0f / sqrtf((float)cols);
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; i++) {
        float f = urand() * 1.7f * scale;
        uint32_t u;
        memcpy(&u, &f, 4);
        p[i] = (uint16_t)(u >> 16);
    }
    *w = (pn_asr_weight){ p, NULL, PN_ASR_W_BF16, rows, cols };
    s->used += ((size_t)rows * (size_t)cols * 2 + 63) & ~(size_t)63;
}

static void vec(synth *s, pn_asr_buf *b, int n, float base, float spread)
{
    float *p = malloc((size_t)n * sizeof(float));
    for (int i = 0; p && i < n; i++)
        p[i] = base + spread * urand();
    s->vecs[s->n_vecs++] = p;
    *b = (pn_asr_buf){ p, (size_t)n };
}

static int synth_make(synth *s)
{
    memset(s, 0, sizeof(*s));
    s->hp = (pn_asr_hparams){ .sample_rate = SR, .n_fft = 400, .hop = 160, .n_mels = 128, .chunk_frames = 100,
                              .window_frames = 800, .conv_ch = 480, .d_model = 1024, .n_layer = 2, .n_head = 16,
                              .ffn = 4096, .out_dim = 2048, .ln_eps = 1e-5f };
    const pn_asr_hparams *hp = &s->hp;
    s->map_size = (size_t)128 << 20;   /* ~78 MB of BF16 matrices */
    s->map = mmap(NULL, s->map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (s->map == MAP_FAILED)
        return -1;
    int ch = hp->conv_ch, d = hp->d_model;
    for (int i = 0; i < 3; i++) {
        mat(s, &s->w.conv[i], ch, (i ? ch : 1) * 9);
        vec(s, &s->w.conv_b[i], ch, 0.0f, 0.05f);
    }
    mat(s, &s->w.conv_out, d, ch * 16);
    for (int l = 0; l < hp->n_layer; l++) {
        pn_asr_enc_layer *L = &s->w.layer[l];
        vec(s, &L->ln1_g, d, 1.0f, 0.1f);
        vec(s, &L->ln1_b, d, 0.0f, 0.1f);
        vec(s, &L->ln2_g, d, 1.0f, 0.1f);
        vec(s, &L->ln2_b, d, 0.0f, 0.1f);
        mat(s, &L->wq, d, d);
        mat(s, &L->wk, d, d);
        mat(s, &L->wv, d, d);
        mat(s, &L->wo, d, d);
        mat(s, &L->w1, hp->ffn, d);
        mat(s, &L->w2, d, hp->ffn);
        vec(s, &L->bq, d, 0.0f, 0.05f);
        vec(s, &L->bk, d, 0.0f, 0.05f);
        vec(s, &L->bv, d, 0.0f, 0.05f);
        vec(s, &L->bo, d, 0.0f, 0.05f);
        vec(s, &L->b1, hp->ffn, 0.0f, 0.05f);
        vec(s, &L->b2, d, 0.0f, 0.05f);
    }
    vec(s, &s->w.ln_post_g, d, 1.0f, 0.1f);
    vec(s, &s->w.ln_post_b, d, 0.0f, 0.1f);
    mat(s, &s->w.proj1, d, d);
    vec(s, &s->w.proj1_b, d, 0.0f, 0.05f);
    mat(s, &s->w.proj2, hp->out_dim, d);
    vec(s, &s->w.proj2_b, hp->out_dim, 0.0f, 0.05f);
    return s->used <= s->map_size ? 0 : -1;
}

static void synth_free(synth *s)
{
    for (int i = 0; i < s->n_vecs; i++)
        free(s->vecs[i]);
    if (s->map && s->map != MAP_FAILED)
        munmap(s->map, s->map_size);
}

static int encode(const pn_asr_ops *ops, const synth *s, const float *mel, int frames, float *out, int *n_tok)
{
    return pn_asr_encode(ops, &s->hp, &s->w, mel, frames, out, n_tok);
}

static void test_model_width_encoder(void)
{
    synth s;
    int frames = 250, n_ref = 0, n_mt = 0, n_again = 0;   /* 2 full chunks + a half one */
    check(synth_make(&s) == 0, "a model-width encoder in one mapping");
    size_t nm = 128, out_n = (size_t)3 * PN_ASR_CHUNK_TOKENS * 2048;
    float *mel = malloc(nm * (size_t)frames * sizeof(float)), *ref = calloc(out_n, sizeof(float));
    float *mt = calloc(out_n, sizeof(float)), *again = calloc(out_n, sizeof(float));
    for (size_t i = 0; mel && i < nm * (size_t)frames; i++)
        mel[i] = urand();
    const pn_asr_ops *cpu = pn_asr_ops_cpu();
    check(mel && ref && encode(cpu, &s, mel, frames, ref, &n_ref) == 0 && n_ref > 26, "the reference encodes");
    char err[256] = "";
    pn_asr_ops *ops = pn_asr_ops_metal_new(s.map, s.map_size, err, sizeof err);
    check(ops != NULL, ops ? "a Metal op table over the mapping" : err);
    if (!ops)
        goto out;
    check(pn_asr_ops_metal_bind(ops, &s.w, &s.hp, err, sizeof err) == 0, "the weights bind in place");
    check(encode(ops, &s, mel, frames, mt, &n_mt) == 0 && n_mt == n_ref, "the Metal table encodes, same tokens");
    double e = rel_err(mt, ref, (size_t)n_ref * 2048);
    printf("    encoder output, Metal vs reference: worst |delta| / RMS %.3g\n", e);
    check(e <= ENC_TOL, "Metal encoder output within 1e-4 of the reference");
    check(encode(cpu, &s, mel, frames, again, &n_again) == 0 && memcmp(again, ref, out_n * sizeof(float)) == 0,
          "while bound, the reference still runs the same weights, bit for bit");

    /* The positional add alone: bit for bit. */
    int n_tok = 39, d = 1024, starts[3] = { 0, 13, 26 };
    float *x = malloc((size_t)n_tok * d * sizeof(float)), *y = malloc((size_t)n_tok * d * sizeof(float));
    pn_asr_buf hb = { x, (size_t)n_tok * d }, db = { 0 };
    for (size_t i = 0; x && i < hb.n; i++)
        x[i] = urand();
    int ok = x && y && ops->alloc(ops->ctx, &db, hb.n) == 0 && ops->upload(ops->ctx, &db, x, hb.n) == 0 &&
             ops->sinusoid_pe_add(ops->ctx, &db, n_tok, d, starts, 3) == 0 && ops->download(ops->ctx, y, &db, hb.n) == 0 &&
             cpu->sinusoid_pe_add(NULL, &hb, n_tok, d, starts, 3) == 0;
    check(ok && memcmp(x, y, hb.n * sizeof(float)) == 0, "sinusoid_pe_add: Metal == reference, bit for bit");
    if (db.p)
        ops->release(ops->ctx, &db);
    free(x);
    free(y);

    pn_asr_ops_metal_free(ops);
    check(encode(cpu, &s, mel, frames, again, &n_again) == 0 && memcmp(again, ref, out_n * sizeof(float)) == 0,
          "after free the reference runs them, bit for bit");

    /* A matrix that is not BF16: refused. */
    ops = pn_asr_ops_metal_new(s.map, s.map_size, err, sizeof err);
    s.w.layer[1].w2.type = PN_ASR_W_F32;
    err[0] = '\0';
    check(ops && pn_asr_ops_metal_bind(ops, &s.w, &s.hp, err, sizeof err) == -1 && strstr(err, "BF16"),
          "a non-BF16 matrix is refused with the reason");
    s.w.layer[1].w2.type = PN_ASR_W_BF16;
    memset(again, 0, out_n * sizeof(float));
    check(encode(cpu, &s, mel, frames, again, &n_again) == 0 && memcmp(again, ref, out_n * sizeof(float)) == 0,
          "after the refused bind the reference runs them, bit for bit");
    pn_asr_ops_metal_free(ops);
out:
    free(mel);
    free(ref);
    free(mt);
    free(again);
    synth_free(&s);
}
#endif /* USE_METAL */

static pn_model *open_profile(const char *path, const char *profile)
{
    char err[256];
    pn_open_opts o = { .profile = profile };
    pn_model *m = pn_open(path, &o, err, sizeof err);
    if (!m)
        printf("    open %s: %s\n", profile, err);
    return m;
}

#ifdef USE_METAL
/* The tiny model's encoder output for a tone (caller frees). */
static float *tiny_encode(pn_model *m, int *n_tok)
{
    const pn_qwen3_asr_model *a = m->asr;
    const pn_asr_hparams *hp = &a->hp;
    size_t n = (size_t)(2.5 * SR), frames = pn_log_mel_frames(n, hp->hop);
    float *x = malloc(n * sizeof(float)), *mel = malloc((size_t)hp->n_mels * frames * sizeof(float));
    float *e = malloc((frames / 100 + 1) * PN_ASR_CHUNK_TOKENS * (size_t)hp->out_dim * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.2f * sinf(2.0f * 3.14159265f * 330.0f * (float)i / SR);
    int ok = x && mel && e && pn_log_mel(x, n, SR, hp->n_fft, hp->hop, hp->n_mels, mel) == 0 &&
             pn_asr_encode(a->ops ? a->ops : pn_asr_ops_host(), hp, &a->enc, mel, (int)frames, e, n_tok) == 0;
    free(x);
    free(mel);
    if (!ok) {
        free(e);
        return NULL;
    }
    return e;
}

static int transcribes(pn_model *m, char *text, size_t cap)
{
    pn_state *st = pn_state_new(m);
    size_t n = 2 * SR;
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.2f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / SR);
    pn_asr_opts o = { NULL, NULL, 12, 1 };
    pn_asr_result r;
    memset(&r, 0, sizeof r);
    int rc = st && x ? pn_asr_transcribe(m, st, x, n, SR, &o, NULL, NULL, &r) : -1;
    snprintf(text, cap, "%s", rc == 0 && r.text ? r.text : "");
    pn_asr_result_free(&r);
    free(x);
    pn_state_free(st);
    return rc;
}

/* The live re-decode cache on the Metal model: growing passes with the cache (decoder rows kept, state->pos rewound)
 * give the raw text of uncached passes on a second state. */
static void test_metal_cache(pn_model *mt)
{
    pn_state *st = pn_state_new(mt), *ref = pn_state_new(mt);
    pn_asr_cache *c = pn_asr_cache_new();
    size_t n_all = (size_t)12 * SR;
    float *x = malloc(n_all * sizeof(float));
    for (size_t i = 0; x && i < n_all; i++)
        x[i] = 0.15f * sinf(2.0f * 3.14159265f * (220.0f + (float)(i / 8000) * 40.0f) * (float)i / SR);
    const pn_asr_opts o = { NULL, NULL, 16, 1 };
    char *raw = strdup("");
    int same = st && ref && c && x, kept = 0;
    for (int k = 1; same && k <= 6; k++) {
        char *prefix = pn_asr_rollback_prefix(mt, raw, k - 1), *rc = NULL, *rr = NULL;
        pn_asr_result a, b;
        int ok = prefix && pn_asr_pass(mt, st, x, (size_t)k * 2 * SR, &o, prefix, c, &a, &rc) == 0 &&
                 pn_asr_pass(mt, ref, x, (size_t)k * 2 * SR, &o, prefix, NULL, &b, &rr) == 0;
        same = ok && strcmp(rc, rr) == 0;
        kept += ok && pn_asr_cache_kept(c) > 0;
        if (ok) {
            pn_asr_result_free(&a);
            pn_asr_result_free(&b);
        }
        free(raw);
        raw = rr ? rr : strdup("");
        free(rc);
        free(prefix);
    }
    printf("    cached Metal passes keeping decoder rows: %d of 6\n", kept);
    check(same && kept >= 5, "Metal: 6 cached passes (rows kept, the state rewound) = the uncached passes");
    free(raw);
    free(x);
    pn_asr_cache_free(c);
    pn_state_free(st);
    pn_state_free(ref);
}
#endif

static void test_tiny_profiles(const char *path)
{
    pn_model_status s;
    pn_model *cpu = open_profile(path, "mac-bf16");
    check(cpu && pn_model_status_get(cpu, &s) == 0 && strcmp(s.backend, "cpu") == 0 && !s.backend_note[0],
          "mac-bf16: backend cpu, no note");
#ifdef USE_METAL
    pn_model *mt = open_profile(path, "mac-metal-bf16");
    check(mt && pn_model_status_get(mt, &s) == 0 && strcmp(s.backend, "metal") == 0 && !s.backend_note[0],
          "mac-metal-bf16: backend metal (encoder and decoder), no note");
    if (cpu && mt) {
        int n0 = 0, n1 = 0;
        float *e0 = tiny_encode(cpu, &n0), *e1 = tiny_encode(mt, &n1);
        double e = e0 && e1 && n0 == n1 ? rel_err(e1, e0, (size_t)n0 * 128) : 1e30;
        printf("    tiny encoder, Metal vs mac-bf16: worst |delta| / RMS %.3g\n", e);
        check(e <= ENC_TOL, "tiny encoder output: Metal within 1e-4 of the CPU load");
        free(e0);
        free(e1);
        char t0[256], t1[256];
        check(transcribes(cpu, t0, sizeof t0) == 0 && transcribes(mt, t1, sizeof t1) == 0,
              "both profiles transcribe");
        printf("    texts %s\n", strcmp(t0, t1) == 0 ? "identical" : "differ (random weights, a near tie)");
        test_metal_cache(mt);
    }
    pn_model_free(mt);
    setenv("PN_METAL_DISABLE", "1", 1);
#endif
    pn_model *fb = open_profile(path, "mac-metal-bf16");
    check(fb && pn_model_status_get(fb, &s) == 0 && strcmp(s.backend, "cpu") == 0 && strstr(s.backend_note, "Metal"),
          "Metal unavailable: mac-metal-bf16 loads on the CPU and the status says why");
    if (fb)
        printf("    note: %s\n", s.backend_note);
    unsetenv("PN_METAL_DISABLE");
    pn_model_free(fb);
    pn_model_free(cpu);
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    setvbuf(stdout, NULL, _IONBF, 0);   /* each line out before a crash */
    printf("test_qwen3_asr_ops_metal\n");
#ifdef USE_METAL
    test_model_width_encoder();
#endif
    check(qwen3_asr_tiny_write(path) == 0, "the tiny Qwen3-ASR model is written");
    test_tiny_profiles(path);
    printf(g_failed ? "test_qwen3_asr_ops_metal: FAILED\n" : "test_qwen3_asr_ops_metal: all passed\n");
    return g_failed;
}
