/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_cache.c
 * @brief  The live re-decode cache (qwen3_asr_cache.c) on the tiny Qwen3-ASR model, CPU: pn_log_mel_raw from any frame
 *         equals the same frames of a whole-clip call; over a growing dictation (3 s of digital silence, then tones,
 *         a loud burst at 17 s) the cached encoder rows equal pn_log_mel + pn_asr_encode of all the audio, bit for bit,
 *         keep whole windows, re-encode the silent window when the burst raises the clamp floor, and re-encode from a
 *         changed sample on; cached passes (their decoder rows kept in their own state) give the raw text an uncached
 *         pass gives on another state, also after another transcription used the state; a cached dictation stream
 *         equals uncached passes with the reference prefix.
 *
 * No child processes. Red proof: mutants of the dirty-frame bound, the floor rule, the state tag and the kept rows
 * (see the PR).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/audio/log_mel.h"
#include "../src/core/engine.h"
#include "../src/models/qwen3_asr_cache.h"
#include "../src/models/qwen3_asr_load.h"
#include "../src/models/qwen3_asr_pass.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_qwen3_asr_cache"
#define SR 16000

static int g_failed;
static pn_model *g_m;
static pn_state *g_st, *g_ref;
static const pn_asr_opts g_opts = { NULL, NULL, 24, 1 };   /* raw text, 24 tokens a pass */

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

/* 3 s of zeros, then two tones (the upper one steps every 0.5 s), 2x louder at 3 .. 3.5 s (the maximum until the
 * burst, by a margin no platform's libm rounding crosses), a burst 4.75x louder at 17 .. 17.5 s. */
static float *make_audio(size_t n)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++) {
        float t = (float)i / SR, g = i >= 17 * SR && i < 17 * SR + SR / 2 ? 4.75f : i < 3 * SR + SR / 2 ? 2.0f : 1.0f;
        x[i] = i < 3 * SR ? 0.0f
                          : g * (0.15f * sinf(2.0f * 3.14159265f * 220.0f * t) +
                                 0.05f * sinf(2.0f * 3.14159265f * (700.0f + (float)(i / 8000) * 150.0f) * t));
    }
    return x;
}

static const pn_qwen3_asr_model *asr(void)
{
    return (const pn_qwen3_asr_model *)g_m->asr;
}

static void test_raw(const float *x)
{
    const pn_asr_hparams *hp = &asr()->hp;
    size_t n = (size_t)(3.3 * SR), frames = pn_log_mel_frames(n, hp->hop), nm = (size_t)hp->n_mels;
    const float *y = x + 3 * SR;
    float *full = malloc(nm * frames * sizeof(float)), *mel = malloc(nm * frames * sizeof(float));
    int ok = full && mel && pn_log_mel_raw(y, n, SR, hp->n_fft, hp->hop, hp->n_mels, 0, full) == 0 &&
             pn_log_mel(y, n, SR, hp->n_fft, hp->hop, hp->n_mels, mel) == 0;
    size_t t0s[] = { 1, 2, 3, 50, frames - 1 };
    for (size_t k = 0; ok && k < sizeof t0s / sizeof t0s[0]; k++) {
        size_t t0 = t0s[k], m = frames - t0;
        float *part = malloc(nm * m * sizeof(float));
        ok = part && pn_log_mel_raw(y, n, SR, hp->n_fft, hp->hop, hp->n_mels, t0, part) == 0;
        for (size_t r = 0; ok && r < nm; r++)
            ok = memcmp(part + r * m, full + r * frames + t0, m * sizeof(float)) == 0;
        free(part);
    }
    check(ok, "pn_log_mel_raw from frames 1, 2, 3, 50 and the last equals those frames of a whole-clip call");
    float mx = -1e30f;
    for (size_t i = 0; ok && i < nm * frames; i++)
        mx = full[i] > mx ? full[i] : mx;
    int same = ok;
    for (size_t i = 0; same && i < nm * frames; i++) {
        float v = pn_log_mel_scale(full[i], pn_log_mel_floor(mx));
        same = memcmp(&v, &mel[i], sizeof v) == 0;
    }
    check(same, "pn_log_mel = the raw values clamped at the clip's floor");
    check(ok && pn_log_mel_raw(y, n, SR, hp->n_fft, hp->hop, hp->n_mels, frames, full) == -1, "t0 past the end: -1");
    free(full);
    free(mel);
}

/* pn_log_mel + pn_asr_encode of x[0, n) (caller frees). */
static float *ref_rows(const float *x, size_t n, int *n_tok)
{
    const pn_asr_hparams *hp = &asr()->hp;
    int frames = (int)pn_log_mel_frames(n, hp->hop), chunks = (frames + hp->chunk_frames - 1) / hp->chunk_frames;
    float *mel = malloc((size_t)hp->n_mels * (size_t)frames * sizeof(float));
    float *e = malloc((size_t)chunks * PN_ASR_CHUNK_TOKENS * (size_t)hp->out_dim * sizeof(float));
    const pn_asr_ops *ops = asr()->ops ? asr()->ops : pn_asr_ops_host();
    if (!mel || !e || pn_log_mel(x, n, SR, hp->n_fft, hp->hop, hp->n_mels, mel) != 0 ||
        pn_asr_encode(ops, hp, &asr()->enc, mel, frames, e, n_tok) != 0) {
        free(e);
        e = NULL;
    }
    free(mel);
    return e;
}

/* One cached encode against the reference: 1 when the rows match; *stable out. */
static int encode_matches(pn_asr_cache *c, const float *x, size_t n, int *stable)
{
    const pn_asr_hparams *hp = &asr()->hp;
    const pn_asr_ops *ops = asr()->ops ? asr()->ops : pn_asr_ops_host();
    const float *emb = NULL;
    int na = 0, nr = 0;
    float *want = ref_rows(x, n, &nr);
    int ok = want && pn_asr_cache_encode(c, ops, hp, &asr()->enc, x, n, &emb, &na, stable) == 0 && na == nr &&
             memcmp(emb, want, (size_t)na * (size_t)hp->out_dim * sizeof(float)) == 0;
    free(want);
    return ok;
}

static void test_encode(const float *x)
{
    pn_asr_cache *c = pn_asr_cache_new();
    int all = c != NULL, st[14] = { 0 };
    for (int k = 1; all && k <= 13; k++)
        all = encode_matches(c, x, (size_t)k * 2 * SR, &st[k]);
    printf("  stable rows per 2 s call:");
    for (int k = 1; k <= 13; k++)
        printf(" %d", st[k]);
    printf("\n");
    check(all, "13 growing calls: every cached row equals pn_log_mel + pn_asr_encode of all the audio");
    /* window 0 holds the silence, under any floor: it is kept only while the clip's maximum holds (12 .. 16 s) */
    check(st[5] == 0 && st[6] == 104 && st[7] == 104 && st[8] == 104,
          "a whole window (104 rows) is kept while its clamp holds");
    check(st[9] == 0, "the burst raises the clamp floor: the window of digital silence is encoded again");
    check(st[13] >= 208, "after it, whole windows are kept again");
    size_t n = 26 * SR;
    float *y = malloc(n * sizeof(float));
    memcpy(y, x, n * sizeof(float));
    y[11 * SR] += 0.01f;   /* in window 1 (8 .. 16 s) */
    int s2 = -1;
    check(y && encode_matches(c, y, n, &s2) && s2 == 104,
          "a changed sample at 11 s: window 0 kept, the rest encoded again, rows equal");
    pn_asr_cache_clear(c);
    check(encode_matches(c, y, n, &s2) && s2 == 0, "clear: nothing kept, rows equal");
    free(y);
    pn_asr_cache_free(c);
}

static void test_pass(const float *x)
{
    pn_asr_cache *c = pn_asr_cache_new();
    char *raw = strdup("");
    int same = c != NULL, kept_audio = 0, kept_head = 0;
    for (int k = 1; same && k <= 12; k++) {
        size_t n = (size_t)k * 2 * SR;
        char *prefix = pn_asr_rollback_prefix(g_m, raw, k - 1), *rc = NULL, *rr = NULL;
        pn_asr_result a, b;
        int ok = prefix && pn_asr_pass(g_m, g_st, x, n, &g_opts, prefix, c, &a, &rc) == 0 &&
                 pn_asr_pass(g_m, g_ref, x, n, &g_opts, prefix, NULL, &b, &rr) == 0;
        same = ok && strcmp(rc, rr) == 0 && strcmp(a.text, b.text) == 0;
        int kept = pn_asr_cache_kept(c);
        kept_head += kept > 0;
        kept_audio = kept > kept_audio ? kept : kept_audio;
        if (ok) {
            pn_asr_result_free(&a);
            pn_asr_result_free(&b);
        }
        free(raw);
        raw = rr ? rr : strdup("");
        free(rc);
        free(prefix);
    }
    printf("  passes with kept decoder rows: %d of 12, most rows kept %d\n", kept_head, kept_audio);
    check(same, "12 cached passes give the raw text and transcript of uncached passes");
    check(kept_head == 11 && kept_audio > 208, "every pass after the first keeps decoder rows, whole windows among them");
    pn_asr_result o;   /* other audio, as long: the state then holds as many rows, under the same system prompt */
    check(pn_asr_transcribe(g_m, g_st, x + SR, 25 * SR, SR, &g_opts, NULL, NULL, &o) == 0 && g_st->asr_tag == 0,
          "another transcription on the state clears its tag");
    pn_asr_result_free(&o);
    char *prefix = pn_asr_rollback_prefix(g_m, raw, 12), *rc = NULL, *rr = NULL;
    pn_asr_result a, b;
    int ok = prefix && pn_asr_pass(g_m, g_st, x, 26 * SR, &g_opts, prefix, c, &a, &rc) == 0 &&
             pn_asr_pass(g_m, g_ref, x, 26 * SR, &g_opts, prefix, NULL, &b, &rr) == 0;
    check(ok && pn_asr_cache_kept(c) == 0 && strcmp(rc, rr) == 0,
          "the next cached pass keeps no decoder rows and still equals the uncached pass");
    if (ok) {
        pn_asr_result_free(&a);
        pn_asr_result_free(&b);
    }
    free(rc);
    free(rr);
    free(prefix);
    free(raw);
    pn_asr_cache_free(c);
}

static void test_stream(const float *x)
{
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 2.0, 0 };
    pn_asr_stream *s = pn_asr_stream_open(g_m, g_st, SR, &g_opts, &so, NULL, 0);
    size_t n = 20 * SR, step = SR / 2;
    char *got[16] = { 0 };
    int u = 0, bad = !s;
    for (size_t at = 0; s && at < n; at += step) {
        int r = pn_asr_stream_push(s, x + at, step);
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        bad |= r < 0;
        if (r > 0 && u < 16)
            got[u++] = strdup(info.text);
    }
    pn_asr_stream_close(s);
    char *raw = strdup("");
    int same = !bad && u == 10;
    for (int k = 0; same && k < u; k++) {
        char *prefix = pn_asr_rollback_prefix(g_m, raw, k), *rr = NULL;
        pn_asr_result b;
        same = prefix && pn_asr_pass(g_m, g_ref, x, (size_t)(k + 1) * 2 * SR, &g_opts, prefix, NULL, &b, &rr) == 0 &&
               strcmp(got[k], b.text) == 0;
        if (rr) {
            pn_asr_result_free(&b);
            free(raw);
            raw = rr;
        }
        free(prefix);
    }
    check(same, "a cached 20 s dictation: all 10 updates equal uncached passes with the reference prefix");
    for (int k = 0; k < u; k++)
        free(got[k]);
    free(raw);
}

int main(void)
{
    char path[256];
    setenv("PN_ASR_SEGMENTS", "0", 1);   /* the whole-audio re-feed (test_qwen3_asr_segments covers segments) */
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_qwen3_asr_cache\n");
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    g_st = g_m ? pn_state_new(g_m) : NULL;
    g_ref = g_m ? pn_state_new(g_m) : NULL;
    check(g_m && g_st && g_ref, "the tiny Qwen3-ASR model loads, two states");
    size_t n = 26 * SR;
    float *x = make_audio(n);
    if (g_m && g_st && g_ref && x) {
        test_raw(x);
        test_encode(x);
        test_pass(x);
        test_stream(x);
    }
    free(x);
    pn_state_free(g_st);
    pn_state_free(g_ref);
    pn_model_free(g_m);
    printf(g_failed ? "test_qwen3_asr_cache: FAILED\n" : "test_qwen3_asr_cache: all passed\n");
    return g_failed;
}
