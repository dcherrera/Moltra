/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_stream.c
 * @brief  pn_asr_stream_* (qwen3_asr_stream.c) on the tiny Qwen3-ASR model, CPU: every live update equals a direct
 *         pn_asr_pass of the same audio with the reference's prefix, rebuilt here from the rule (no prefix for the
 *         first 2 chunks, then the raw output's tokens minus the last 5, backed off past split UTF-8); a tail shorter
 *         than a chunk waits; finish equals pn_asr_transcribe of all the audio (so does pn_asr_finish with the offline
 *         ids as its draft, one of them wrong, or an unrelated draft); push sizes and a 48 kHz open do not change the
 *         samples; wake mode decodes the last window from its last pause (none across a cut word or over
 *         silence, 12 tokens at most) and keeps no more, and dictate starts inside it, no earlier than that pause;
 *         live passes take the last pass's text as a draft; the longest pass refuses more audio (-2); trailing silence is reported; bad options are refused.
 *         append + update (the serve's background sessions): append only buffers; update runs ONE re-decode to the
 *         latest whole chunk (6 s of audio: one pass over 6 s, no prefix; the 3 chunks count, so the next pass has
 *         the reference prefix); decoded_s says how far the text reaches; wake: one pass over the last window from its pause.
 *
 * No child processes. Red proof: mutants of the prefix rule, the wake window and the silence measure (see the PR).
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
#include "../src/audio/resample.h"
#include "../src/core/bpe_specials.h"
#include "../src/core/engine.h"
#include "../src/models/qwen3_asr_cache.h"
#include "../src/models/qwen3_asr_load.h"
#include "../src/models/qwen3_asr_pass.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_qwen3_asr_stream"
#define SR 16000

static int g_failed;
static pn_model *g_m;
static pn_state *g_st;
static const pn_asr_opts g_opts = { NULL, NULL, 24, 1 };   /* raw text, 24 tokens a pass */

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static float *make_audio(size_t n)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float)i / SR) +
               0.1f * sinf(2.0f * 3.14159265f * (700.0f + (float)(i / 8000) * 150.0f) * (float)i / SR);
    return x;
}

/* x with quiet (zeros) at [1.5, 2.0) and [3.8, 4.4) s and before 0.5 s: speech with pauses. */
static float *make_bursts(const float *x, size_t n)
{
    float *y = malloc(n * sizeof(float));
    for (size_t i = 0; y && i < n; i++) {
        double t = (double)i / SR;
        y[i] = t < 0.5 || (t >= 1.5 && t < 2.0) || (t >= 3.8 && t < 4.4) ? 0.0f : x[i];
    }
    return y;
}

/* A wake pass's text: at most 12 tokens (the stream's wake cap). */
static char *wake_text(const float *x, size_t n)
{
    pn_asr_opts o = g_opts;
    o.max_new_tokens = 12;
    pn_asr_result r;
    char *raw = NULL;
    if (pn_asr_pass(g_m, g_st, x, n, &o, "", NULL, &r, &raw) != 0)
        return NULL;
    free(raw);
    return r.text;
}

static char *pass_text(const float *x, size_t n, const char *prefix, char **raw)
{
    pn_asr_result r;
    if (pn_asr_pass(g_m, g_st, x, n, &g_opts, prefix, NULL, &r, raw) != 0)
        return NULL;
    return r.text;
}

/* The reference prefix rule, written out again from qwen_asr streaming_transcribe. */
static char *ref_prefix(const char *raw, int chunk_id)
{
    if (chunk_id < 2 || !raw[0])
        return strdup("");
    int n = 0;
    int *ids = pn_asr_text_ids(g_m, raw, &n);
    char *out = NULL;
    for (int k = 5; ids; k++) {
        int end = n - k > 0 ? n - k : 0;
        size_t len = 0;
        free(out);
        out = calloc(1, 1);
        for (int i = 0; out && i < end; i++) {
            char *p = pn_asr_token_bytes(g_m->tokenizer, ids[i]);
            out = realloc(out, len + strlen(p) + 1);
            memcpy(out + len, p, strlen(p) + 1);
            len += strlen(p);
            free(p);
        }
        int whole = 1;   /* no split UTF-8 sequence */
        for (size_t i = 0; out && i < len;) {
            unsigned c = (unsigned char)out[i];
            size_t w = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (w == 0 || i + w > len) {
                whole = 0;
                break;
            }
            for (size_t j = 1; j < w; j++)
                whole &= ((unsigned char)out[i + j] & 0xc0) == 0x80;
            i += w;
        }
        if (end == 0 || whole)
            break;
    }
    free(ids);
    return out ? out : strdup("");
}

static pn_asr_stream *open16(int mode, double interval, double window)
{
    pn_asr_stream_opts so = { mode, interval, window };
    char err[128] = "";
    return pn_asr_stream_open(g_m, g_st, SR, &g_opts, &so, err, sizeof err);
}

static void test_dictation(const float *x, size_t n)
{
    setenv("PN_ASR_FINISH", "exact", 1);   /* the live passes check their prefix, the finish is the offline text */
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    check(s != NULL, "a dictation stream opens");
    if (!s)
        return;
    pn_asr_stream_info info;
    size_t chunk = 2 * SR, step = SR / 4, pushed = 0;
    int updates = 0, match = 1, chunk_id = 0, buffered_ok = 1;
    int drafted = 0, more = 0, with_draft = 0;   /* tokens the live passes took from the last pass's text */
    char *raw = strdup(""), *want = NULL;
    for (; pushed + step <= n; pushed += step) {
        int u = pn_asr_stream_push(s, x + pushed, step);
        pn_asr_stream_get(s, &info);
        drafted += u > 0 ? pn_asr_last_drafted() : 0;
        more += u > 0 ? pn_asr_last_verify_passes() : 0;
        with_draft += u > 0 && pn_asr_last_drafted() > 0;
        if (u < 0)
            match = 0;
        if (u == 0 && (pushed + step) / chunk == (size_t)updates && info.decode_ms != 0)
            buffered_ok = 0;
        for (int i = 0; i < u; i++, updates++) {
            char *prefix = ref_prefix(raw, chunk_id), *nraw = NULL;
            free(want);
            want = pass_text(x, (size_t)(updates + 1) * chunk, prefix, &nraw);
            free(prefix);
            free(raw);
            raw = nraw ? nraw : strdup("");
            chunk_id++;
        }
        if (u > 0 && (!want || strcmp(want, info.text) != 0))
            match = 0;
    }
    pn_asr_stream_get(s, &info);
    printf("  %d updates over %.2f s; last \"%.40s\"\n", updates, info.audio_s, info.text);
    check(updates == (int)(pushed / chunk) && updates >= 3, "one re-decode per whole 2 s chunk, the tail waits");
    printf("  live passes took %d tokens from the last pass's text (%d passes, %d batched passes after the "
           "prefill's)\n", drafted, with_draft, more);
    check(match, "every update equals pn_asr_pass with the reference prefix");
    check(drafted > 0, "live passes take the last pass's text as a draft");
    check(buffered_ok, "a push that only buffers reports no decode time");
    char *next = ref_prefix(raw, chunk_id);   /* raw text (no repetition fix): the next prefix as the text shows it */
    size_t want_stable = next && strncmp(info.text, next, strlen(next)) == 0 ? strlen(next) : 0;
    printf("  stable %zu of %zu bytes (the reference rule: %zu)\n", info.stable_bytes, strlen(info.text), want_stable);
    check(want_stable > 0 && info.stable_bytes == want_stable, "stable bytes = the next prefix (5 tokens rolled back)");
    free(next);
    check(fabs(info.audio_s - (double)pushed / SR) < 1e-9, "audio_s counts every pushed sample");
    pn_asr_result fin, off;
    int f = pn_asr_stream_finish(s, &fin);
    int took = pn_asr_last_drafted();
    int o = pn_asr_transcribe(g_m, g_st, x, pushed, SR, &g_opts, NULL, NULL, &off);
    check(f == 0 && o == 0 && strcmp(fin.text, off.text) == 0, "finish equals pn_asr_transcribe of all the audio");
    printf("  finish took %d tokens from the live text\n", took);
    if (f == 0)
        pn_asr_result_free(&fin);
    if (o == 0)
        pn_asr_result_free(&off);
    pn_asr_stream_close(s);

    s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);   /* one push of everything: the same chunks, the same text */
    int u = s ? pn_asr_stream_push(s, x, pushed) : -1;
    pn_asr_stream_get(s, &info);
    check(u == updates && want && strcmp(info.text, want) == 0, "one big push runs the same updates, same text");
    pn_asr_stream_close(s);
    free(raw);
    free(want);
    unsetenv("PN_ASR_FINISH");
}

static void test_rate_48k(const float *x, size_t n)
{
    float *x48 = NULL;
    size_t n48 = 0;
    if (pn_resample(x, n, SR, 48000, &x48, &n48) != 0)
        return;
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 2.0, 0 };
    char *texts[2] = { NULL, NULL };
    size_t steps[2] = { 4800, 7001 };
    for (int t = 0; t < 2; t++) {
        pn_asr_stream *s = pn_asr_stream_open(g_m, g_st, 48000, &g_opts, &so, NULL, 0);
        for (size_t at = 0; s && at < 2 * 96000; at += steps[t]) {
            size_t k = 2 * 96000 - at < steps[t] ? 2 * 96000 - at : steps[t];
            pn_asr_stream_push(s, x48 + at, k);
        }
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        texts[t] = s ? strdup(info.text) : NULL;
        pn_asr_stream_close(s);
    }
    float *back = NULL;
    size_t nb = 0;
    char *raw = NULL, *want = pn_resample(x48, 2 * 96000, 48000, SR, &back, &nb) == 0 ? pass_text(back, nb, "", &raw)
                                                                                       : NULL;
    check(texts[0] && texts[1] && strcmp(texts[0], texts[1]) == 0, "48 kHz: push sizes do not change the text");
    check(want && texts[0] && strcmp(want, texts[0]) == 0, "48 kHz: the stream resamples what it decodes");
    free(texts[0]);
    free(texts[1]);
    free(back);
    free(raw);
    free(want);
    free(x48);
}

/* Wake over speech with pauses (make_bursts): each pass starts 0.1 s before the first sound after a 0.3 s pause in
 * the last window (the session's start counts as one), at most 12 tokens; dictate starts no earlier than that. */
static void test_wake(const float *x, size_t n)
{
    pn_asr_stream *s = open16(PN_ASR_STREAM_WAKE, 1.0, 3.0);
    float *y = make_bursts(x, n);
    check(s != NULL && y != NULL, "a wake stream opens");
    if (!s || !y || n < 7 * SR) {
        pn_asr_stream_close(s);
        free(y);
        return;
    }
    pn_asr_stream_info info;
    int u = pn_asr_stream_push(s, y, SR), k = 0;
    pn_asr_last_ids(&k);
    pn_asr_stream_get(s, &info);
    char *want = wake_text(y + (size_t)(0.4 * SR), (size_t)(0.6 * SR));
    check(u == 1 && want && strcmp(info.text, want) == 0,
          "wake: the first pass starts 0.1 s before the first sound (the session's start counts as a pause)");
    check(k > 0 && k <= 12, "wake: a pass writes at most 12 tokens");
    free(want);
    for (size_t at = SR; at < 5 * SR; at += SR / 2)
        u += pn_asr_stream_push(s, y + at, SR / 2);
    pn_asr_stream_get(s, &info);
    want = wake_text(y + (size_t)(4.3 * SR), (size_t)(0.7 * SR));
    check(u == 5, "wake: one update per interval");
    check(want && strcmp(info.text, want) == 0,
          "wake: the pass at 5 s reads from the last pause's end in the window (4.3 s), not the window's start");
    check(info.mode == PN_ASR_STREAM_WAKE && info.stable_bytes == 0 && fabs(info.decoded_s - 5.0) < 1e-9,
          "wake: no prefix, nothing stable, decoded to the audio's end");
    check(pn_asr_stream_dictate(s, 1.0) == -1, "dictate before the kept window is refused");
    check(pn_asr_stream_dictate(s, 3.5) == 0, "dictate inside the window");
    check(pn_asr_stream_dictate(s, 3.5) == -1, "dictate twice is refused");
    u = pn_asr_stream_push(s, y + 5 * SR, (size_t)(0.5 * SR));
    pn_asr_stream_get(s, &info);
    free(want);
    char *raw = NULL;
    want = pass_text(y + (size_t)(4.3 * SR), SR, "", &raw);
    check(u == 1 && info.mode == PN_ASR_STREAM_DICTATE && want && strcmp(info.text, want) == 0,
          "after dictate: from the last wake pass's start (4.3 s, not 3.5), 1 s chunks, no prefix yet");
    free(want);
    free(raw);
    pn_asr_stream_close(s);
    free(y);
}

/* Wake windows that cannot start with the wake word are not decoded: speech across the window's start (its first
 * word is cut), or no sound at all. The text is cleared and decoded_s reaches the audio's end. */
static void test_wake_skips(const float *x, size_t n)
{
    pn_asr_stream *s = open16(PN_ASR_STREAM_WAKE, 1.0, 3.0);
    if (!s || n < 6 * SR) {
        check(0, "wake skips: a wake stream opens");
        pn_asr_stream_close(s);
        return;
    }
    pn_asr_stream_info info;
    int u = 0;
    for (size_t at = 0; at < 3 * SR; at += SR)
        u += pn_asr_stream_push(s, x + at, SR);
    pn_asr_stream_get(s, &info);
    check(u == 3 && info.text[0], "wake skips: sound from the session's start: decoded while the window holds it");
    u = pn_asr_stream_push(s, x + 3 * SR, SR);
    pn_asr_stream_get(s, &info);
    check(u == 0 && info.text[0] == 0 && fabs(info.decoded_s - 4.0) < 1e-9,
          "wake skips: sound across the window's start: no pass, no text, decoded to the end");
    pn_asr_stream_close(s);
    float *quiet = calloc(SR, sizeof(float));
    s = open16(PN_ASR_STREAM_WAKE, 1.0, 3.0);
    u = s && quiet ? pn_asr_stream_push(s, quiet, SR) : -1;
    pn_asr_stream_get(s, &info);
    check(u == 0 && info.text[0] == 0 && fabs(info.decoded_s - 1.0) < 1e-9, "wake skips: no sound: no pass");
    pn_asr_stream_close(s);
    free(quiet);
}

/* The rollback on chosen text: plain words (exactly 5 tokens off), the first chunks (none), split multi-byte
 * characters (backed off to whole UTF-8), a special token kept as one. */
static void test_rollback(void)
{
    const char *texts[] = { "the quick brown fox jumps over the lazy dog again",
                            "na\xc3\xafve caf\xc3\xa9 \xe6\xbc\xa2\xe5\xad\x97\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88",
                            "language English<asr_text>hello there my friend, how are you",
                            "language English<asr_text>ok" };
    int same = 1, whole = 1;
    for (int i = 0; i < 4; i++) {
        char *got = pn_asr_rollback_prefix(g_m, texts[i], 2), *want = ref_prefix(texts[i], 2);
        same &= got && want && strcmp(got, want) == 0;
        whole &= got != NULL;
        if (i == 0 && got) {
            int n_all = 0, n_got = 0;
            int *a = pn_asr_text_ids(g_m, texts[0], &n_all);
            int *b = pn_asr_text_ids(g_m, got, &n_got);
            printf("  rollback: %d tokens -> %d (\"%s\")\n", n_all, n_got, got);
            check(n_all > 8 && n_got == n_all - 5, "plain text: exactly the last 5 tokens rolled back");
            free(a);
            free(b);
        }
        if (i == 2 && got)
            check(strncmp(got, "language English<asr_text>", 26) == 0, "the <asr_text> special token survives");
        if (i == 2) {   /* the tag (the asr_text token's own text) is ONE id; the <|...|> encoder spells it out */
            uint32_t tag_id = ((const pn_qwen3_asr_model *)g_m->asr)->hp.tok_asr_text;
            char *tag = pn_asr_token_bytes(g_m->tokenizer, (int)tag_id), line[160];
            snprintf(line, sizeof line, "language English%shello there", tag ? tag : "");
            int n_ids = 0, tags = 0, *ids = pn_asr_text_ids(g_m, line, &n_ids), n_old = 0, old_tags = 0;
            int *old = pn_bpe_encode_specials(g_m->tokenizer, line, &n_old);
            for (int k = 0; ids && k < n_ids; k++)
                tags += (uint32_t)ids[k] == tag_id;
            for (int k = 0; old && k < n_old; k++)
                old_tags += (uint32_t)old[k] == tag_id;
            check(tag && tag[0] && ids && tags == 1 && old_tags == 0, "the transcript tag encodes as its one token");
            free(old);
            free(ids);
            free(tag);
        }
        free(got);
        free(want);
    }
    check(same && whole, "the prefix equals the reference rule on plain, multi-byte and tagged text");
    char *first = pn_asr_rollback_prefix(g_m, texts[0], 1);
    check(first && first[0] == 0, "no prefix for the first 2 chunks");
    free(first);
}

static void test_catch_up(const float *x, size_t n)
{
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    check(s != NULL, "catch-up: a dictation stream opens");
    if (!s || n < 7 * SR)
        return;
    pn_asr_stream_info info;
    int a = pn_asr_stream_append(s, x, 6 * SR);
    pn_asr_stream_get(s, &info);
    check(a == 0 && info.updates == 0 && info.decoded_s == 0 && fabs(info.audio_s - 6.0) < 1e-9,
          "append buffers 6 s and decodes nothing (decoded_s 0)");
    int u = pn_asr_stream_update(s);
    pn_asr_stream_get(s, &info);
    char *raw = NULL, *want = pass_text(x, 6 * SR, "", &raw);
    check(u == 1 && want && strcmp(info.text, want) == 0, "update: ONE re-decode over all 6 s (no prefix yet)");
    check(fabs(info.decoded_s - 6.0) < 1e-9, "decoded_s = 6 s");
    check(pn_asr_stream_update(s) == 0, "update with no new whole chunk: nothing");
    free(want);
    pn_asr_stream_append(s, x + 6 * SR, (size_t)(1.5 * SR));
    check(pn_asr_stream_update(s) == 0, "1.5 s more is no whole chunk: it waits");
    pn_asr_stream_append(s, x, SR / 2);   /* 8 s now */
    char *prefix = ref_prefix(raw, 3), *nraw = NULL;
    float *x8 = malloc((size_t)8 * SR * sizeof(float));
    memcpy(x8, x, (size_t)(7.5 * SR) * sizeof(float));
    memcpy(x8 + (size_t)(7.5 * SR), x, (size_t)(0.5 * SR) * sizeof(float));
    want = pass_text(x8, 8 * SR, prefix, &nraw);
    u = pn_asr_stream_update(s);
    pn_asr_stream_get(s, &info);
    check(u == 1 && prefix && prefix[0] && want && strcmp(info.text, want) == 0 && fabs(info.decoded_s - 8.0) < 1e-9,
          "the 3 chunks the first pass covered count: the next has the reference prefix (chunk 3)");
    free(prefix);
    free(nraw);
    free(raw);
    free(want);
    free(x8);
    pn_asr_stream_close(s);

    s = open16(PN_ASR_STREAM_WAKE, 1.0, 3.0);
    float *y = make_bursts(x, n);
    if (!s || !y) {
        pn_asr_stream_close(s);
        free(y);
        return;
    }
    pn_asr_stream_append(s, y, 5 * SR);
    u = pn_asr_stream_update(s);
    pn_asr_stream_get(s, &info);
    want = wake_text(y + (size_t)(4.3 * SR), (size_t)(0.7 * SR));
    check(u == 1 && want && strcmp(info.text, want) == 0 && fabs(info.decoded_s - 5.0) < 1e-9 &&
              fabs(info.audio_s - 5.0) < 1e-9,
          "wake: append keeps the window, update decodes it once from its pause (decoded_s = audio_s)");
    check(pn_asr_stream_dictate(s, 2.5) == 0 && (pn_asr_stream_get(s, &info), fabs(info.decoded_s - 4.3) < 1e-9),
          "after dictate nothing of the dictation is decoded (decoded_s = its start, the wake pass's)");
    free(want);
    free(y);
    pn_asr_stream_close(s);
}

static void test_limits(const float *x)
{
    char err[128] = "";
    pn_asr_stream_opts bad = { PN_ASR_STREAM_DICTATE, 0.1, 0 };
    check(!pn_asr_stream_open(g_m, g_st, SR, NULL, &bad, err, sizeof err) && err[0], "a 0.1 s interval is refused");
    check(!pn_asr_stream_open(g_m, g_st, 4000, NULL, NULL, err, sizeof err), "a 4 kHz rate is refused");
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    float *z = calloc((size_t)SR, sizeof(float));
    if (s && z) {
        pn_asr_stream_push(s, x, SR);
        pn_asr_stream_push(s, z, (size_t)(0.6 * SR));
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        printf("  silence after 0.6 s of zeros: %.1f s\n", info.silence_s);
        check(fabs(info.silence_s - 0.6) < 0.11, "trailing silence is reported");
    }
    pn_asr_stream_close(s);
    int cap = g_m->config.ctx_cap;
    g_m->config.ctx_cap = 1500;   /* a short longest pass */
    pn_asr_stream *t = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    double pass = pn_asr_pass_seconds(pn_dense_session_max_seq(&g_m->config), &((pn_qwen3_asr_model *)g_m->asr)->hp);
    size_t more = (size_t)((pass + 1.0) * SR);
    float *big = calloc(more, sizeof(float));
    check(t && big && pass > 2 && pn_asr_stream_push(t, big, more) == -2, "past the longest pass: -2, not appended");
    pn_asr_stream_close(t);
    g_m->config.ctx_cap = cap;
    free(big);
    free(z);
}

/* The text of token ids (byte-level BPE pieces joined). */
static char *ids_text(const int *ids, int n)
{
    size_t len = 0;
    char *s = calloc(1, 1);
    for (int i = 0; s && i < n; i++) {
        char *p = pn_asr_token_bytes(g_m->tokenizer, ids[i]);
        size_t k = p ? strlen(p) : 0;
        char *g = realloc(s, len + k + 1);
        if (g)
            memcpy(g + len, p ? p : "", k + 1);
        else
            free(s);
        s = g;
        len += k;
        free(p);
    }
    return s;
}

/* pn_asr_finish = pn_asr_transcribe whatever the draft: the offline raw ids are taken whole (every token after the
 * first from the batched check), one wrong id in them costs a few steps and the rest is still taken, an unrelated
 * draft only costs its misses. */
static void test_finish_draft(const float *x, size_t n)
{
    pn_asr_result off, fin;
    char *raw = NULL;
    char *direct = pass_text(x, n, "", &raw);   /* one piece, no prefix: the offline decode */
    int nt = 0;
    const int *last = pn_asr_last_ids(&nt);
    int *ids = nt > 0 ? malloc((size_t)nt * sizeof(int)) : NULL;
    if (ids)
        memcpy(ids, last, (size_t)nt * sizeof(int));
    int o = pn_asr_transcribe(g_m, g_st, x, n, SR, &g_opts, NULL, NULL, &off);
    check(direct && o == 0 && strcmp(direct, off.text) == 0 && ids && nt == off.n_tokens && nt > 8,
          "draft: the one-piece pass is the offline decode, its ids kept");
    int f = pn_asr_finish(g_m, g_st, x, n, SR, &g_opts, NULL, ids, nt, &fin);
    int took = pn_asr_last_drafted(), more = pn_asr_last_verify_passes();
    printf("  exact draft: %d of %d tokens drafted, %d passes after the prefill's\n", took,
           f == 0 ? fin.n_tokens : -1, more);
    check(f == 0 && o == 0 && strcmp(fin.text, off.text) == 0 && took == fin.n_tokens - 1,
          "draft: the offline ids are taken whole, same text");
    check(more == 0, "draft: the prefill's own pass checks the whole draft");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (ids && nt > 8) {
        ids[5] = ids[5] == ids[6] ? ids[7] : ids[6];
        f = pn_asr_finish(g_m, g_st, x, n, SR, &g_opts, NULL, ids, nt, &fin);
        took = pn_asr_last_drafted();
        printf("  one wrong id: %d of %d tokens drafted\n", took, f == 0 ? fin.n_tokens : -1);
        check(f == 0 && o == 0 && strcmp(fin.text, off.text) == 0 && took >= fin.n_tokens - 6 &&
                  took < fin.n_tokens - 1,
              "draft: a wrong id is stepped past, the rest still taken, same text");
        if (f == 0)
            pn_asr_result_free(&fin);
    }
    const int junk[4] = { 1, 2, 3, 4 };
    f = pn_asr_finish(g_m, g_st, x, n, SR, &g_opts, NULL, junk, 4, &fin);
    check(f == 0 && o == 0 && strcmp(fin.text, off.text) == 0, "draft: an unrelated draft gives the same text");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (o == 0)
        pn_asr_result_free(&off);
    free(ids);
    free(raw);
    free(direct);
}

/* A live pass checks its prefix: with a prefix the offline decode would write itself (the offline ids, cut where
 * their text encodes back to the same ids), the pass says greedy and writes the offline raw text; one wrong word
 * appended to it, and the pass says not greedy. */
static void test_prefix_check(const float *x, size_t n)
{
    char *raw = NULL;
    char *direct = pass_text(x, n, "", &raw);
    int nt = 0;
    const int *last = pn_asr_last_ids(&nt);
    int *ids = nt > 0 ? malloc((size_t)nt * sizeof(int)) : NULL;
    if (ids)
        memcpy(ids, last, (size_t)nt * sizeof(int));
    int cut = 0;
    char *prefix = NULL;
    for (int k = nt - 1; ids && k >= 1 && !cut; k--) {   /* the longest leading ids whose text encodes back to them */
        char *p = ids_text(ids, k);
        int m = 0, *re = p ? pn_asr_text_ids(g_m, p, &m) : NULL;
        if (re && m == k && memcmp(re, ids, (size_t)k * sizeof(int)) == 0) {
            cut = k;
            prefix = p;
            p = NULL;
        }
        free(re);
        free(p);
    }
    printf("  prefix check: %d of %d offline ids as the prefix\n", cut, nt);
    pn_asr_cache *c = pn_asr_cache_new();
    pn_asr_result r;
    char *raw2 = NULL;
    int ok = c && prefix && pn_asr_pass(g_m, g_st, x, n, &g_opts, prefix, c, &r, &raw2) == 0;
    int g1 = pn_asr_last_greedy();   /* max_new counts after the prefix: the pass writes the offline text and more */
    check(ok && g1 == 1 && raw && raw2 && strncmp(raw, raw2, strlen(raw)) == 0,
          "prefix check: the offline decode's own prefix is greedy, the pass writes the offline raw text");
    if (ok)
        pn_asr_result_free(&r);
    free(raw2);
    raw2 = NULL;
    size_t pl = prefix ? strlen(prefix) : 0;
    char *bent = prefix ? malloc(pl + 16) : NULL;
    if (bent)
        snprintf(bent, pl + 16, "%s zebra", prefix);
    ok = c && bent && pn_asr_pass(g_m, g_st, x, n, &g_opts, bent, c, &r, &raw2) == 0;
    check(ok && pn_asr_last_greedy() == 0, "prefix check: a word the decode would not write is not greedy");
    if (ok)
        pn_asr_result_free(&r);
    free(raw2);
    free(bent);
    pn_asr_cache_free(c);
    free(prefix);
    free(ids);
    free(raw);
    free(direct);
}

/* PN_ASR_FINISH=exact from the live pass: 2 s of sound then 2.5 s of quiet in 2 s chunks: the last pass (chunk 1, no
 * prefix) is the plain decode of 4 s and the 0.5 s after it is quiet, so the finish is that pass's text with no
 * decode; sound in the tail instead, and the finish decodes everything. */
static void test_finish_live(const float *x)
{
    size_t n = (size_t)(4.5 * SR);
    float *a = calloc(n, sizeof(float));
    if (!a)
        return;
    setenv("PN_ASR_FINISH", "exact", 1);
    memcpy(a, x, 2 * SR * sizeof(float));
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    int u = s ? pn_asr_stream_push(s, a, n) : -1;
    int greedy = pn_asr_last_greedy();
    pn_asr_result fin, want;
    int f = s ? pn_asr_stream_finish(s, &fin) : -1;
    int w = pn_asr_transcribe(g_m, g_st, a, 4 * SR, SR, &g_opts, NULL, NULL, &want);
    check(u == 2 && greedy == 1 && f == 0 && w == 0 && strcmp(fin.text, want.text) == 0 && fin.encode_s == 0 &&
              fin.prefill_s == 0,
          "finish: a greedy last pass and a quiet tail: its text, no decode");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (w == 0)
        pn_asr_result_free(&want);
    pn_asr_stream_close(s);

    memcpy(a + 4 * SR, x + 4 * SR, (n - 4 * SR) * sizeof(float));   /* sound in the last 0.5 s */
    s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    u = s ? pn_asr_stream_push(s, a, n) : -1;
    f = s ? pn_asr_stream_finish(s, &fin) : -1;
    w = pn_asr_transcribe(g_m, g_st, a, n, SR, &g_opts, NULL, NULL, &want);
    check(u == 2 && f == 0 && w == 0 && strcmp(fin.text, want.text) == 0 && fin.encode_s > 0,
          "finish: sound after the last pass: everything decoded, the offline text");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (w == 0)
        pn_asr_result_free(&want);
    pn_asr_stream_close(s);
    free(a);
    unsetenv("PN_ASR_FINISH");
}

/* PN_ASR_FINISH=live: a quiet tail after the last pass gives that pass's text with no pass; sound in the
 * tail gives one more pass over all the audio with the next prefix (the reference rule), never the offline decode. */
static void test_finish_live_default(const float *x)
{
    size_t n = (size_t)(6.5 * SR);
    float *a = calloc(n, sizeof(float));
    if (!a)
        return;
    setenv("PN_ASR_FINISH", "live", 1);
    memcpy(a, x, 4 * SR * sizeof(float));   /* 4 s of sound, 2.5 s of quiet: passes at 2, 4 and 6 s */
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    int u = s ? pn_asr_stream_push(s, a, n) : -1;
    pn_asr_stream_info info;
    pn_asr_stream_get(s, &info);
    char *last = info.text ? strdup(info.text) : NULL;
    pn_asr_result fin;
    int f = s ? pn_asr_stream_finish(s, &fin) : -1;
    pn_asr_stream_get(s, &info);
    check(u == 3 && f == 0 && last && strcmp(fin.text, last) == 0 && info.updates == 3,
          "live finish: a quiet tail: the last pass's text, no pass");
    if (f == 0)
        pn_asr_result_free(&fin);
    pn_asr_stream_close(s);
    free(last);

    memcpy(a, x, n * sizeof(float));   /* sound to the end: the 0.5 s after the pass at 6 s is new */
    s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    u = s ? pn_asr_stream_push(s, a, n) : -1;
    char *raw = NULL, *want = NULL;
    for (int i = 0; i < 3; i++) {   /* the reference passes, to the raw text the finish's prefix comes from */
        char *prefix = ref_prefix(raw ? raw : "", i), *nraw = NULL;
        free(want);
        want = pass_text(a, (size_t)(i + 1) * 2 * SR, prefix, &nraw);
        free(prefix);
        free(raw);
        raw = nraw;
    }
    char *prefix = ref_prefix(raw ? raw : "", 3);
    free(want);
    want = pass_text(a, n, prefix, NULL);
    free(prefix);
    f = s ? pn_asr_stream_finish(s, &fin) : -1;
    pn_asr_stream_get(s, &info);
    pn_asr_result off;
    int o = pn_asr_transcribe(g_m, g_st, a, n, SR, &g_opts, NULL, NULL, &off);
    printf("  live finish \"%.40s\", offline \"%.40s\"\n", f == 0 ? fin.text : "", o == 0 ? off.text : "");
    check(u == 3 && f == 0 && want && strcmp(fin.text, want) == 0 && info.updates == 4 && info.decoded_s == 6.5,
          "live finish: sound in the tail: one more pass over all of it with the next prefix");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (o == 0)
        pn_asr_result_free(&off);
    pn_asr_stream_close(s);
    free(raw);
    free(want);
    free(a);
    unsetenv("PN_ASR_FINISH");
}

/* Quiet after a pass that ended on quiet costs no pass: 2 s of sound then 4 s of quiet in 2 s chunks runs the passes
 * at 2 and 4 s and skips the one at 6 s; the finish is the 4 s pass's text at once; sound again and the passes go on. */
static void test_quiet_skip(const float *x)
{
    size_t n = 6 * SR;
    float *a = calloc(n + 2 * SR, sizeof(float));
    if (!a)
        return;
    memcpy(a, x, 2 * SR * sizeof(float));
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    int u = s ? pn_asr_stream_push(s, a, n) : -1;
    pn_asr_stream_info info;
    pn_asr_stream_get(s, &info);
    char *want = pass_text(a, 4 * SR, "", NULL);
    check(u == 2 && info.decoded_s == 4.0 && want && info.text && strcmp(info.text, want) == 0,
          "quiet skip: no pass over quiet after a pass that ended on quiet");
    pn_asr_stream_close(s);

    memcpy(a + n, x + 2 * SR, 2 * SR * sizeof(float));   /* sound again at 6 s */
    s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    u = 0;
    for (size_t at = 0; s && at < n + 2 * SR; at += SR / 4)   /* as it comes: the pass at 6 s sees only quiet */
        u += pn_asr_stream_push(s, a + at, SR / 4);
    pn_asr_stream_get(s, &info);
    check(u == 3 && info.decoded_s == 8.0, "quiet skip: sound after the quiet: the passes go on over all of it");
    pn_asr_stream_close(s);
    free(want);
    free(a);
}

/* The default (exact) finish with a quiet end: the finish is the offline text of the audio up to the last pass (the quiet
 * after it left out), made in the quiet when that pass was not the plain decode, so the finish itself decodes nothing. */
static void test_exact_in_quiet(const float *x, size_t n)
{
    size_t sound = 6 * SR, all = sound + 4 * SR;
    float *a = calloc(all, sizeof(float));
    if (!a || n < sound) {
        free(a);
        return;
    }
    unsetenv("PN_ASR_FINISH");   /* the default is exact */
    memcpy(a, x, sound * sizeof(float));
    pn_asr_stream *s = open16(PN_ASR_STREAM_DICTATE, 2.0, 0);
    int u = 0, greedy = -2;
    for (size_t at = 0; s && at < all; at += SR / 4) {
        int k = pn_asr_stream_push(s, a + at, SR / 4);
        u += k;
        if (k > 0)
            greedy = pn_asr_last_greedy();
    }
    pn_asr_stream_info info;
    pn_asr_stream_get(s, &info);
    pn_asr_result fin, want;
    char *mark = pass_text(x, SR / 2, "", NULL);   /* a pass of its own: a finish that decodes replaces its ids */
    int marked = 0, after = -1;
    const int *ids = pn_asr_last_ids(&marked);
    int *keep = marked > 0 ? malloc((size_t)marked * sizeof(int)) : NULL;
    if (keep)
        memcpy(keep, ids, (size_t)marked * sizeof(int));
    int f = s ? pn_asr_stream_finish(s, &fin) : -1;
    ids = pn_asr_last_ids(&after);
    int same_ids = keep && after == marked && memcmp(ids, keep, (size_t)marked * sizeof(int)) == 0;
    free(keep);
    int w = pn_asr_transcribe(g_m, g_st, a, (size_t)(info.decoded_s * SR), SR, &g_opts, NULL, NULL, &want);
    printf("  exact in the quiet: %d passes, decoded %.1f s, last pass greedy %d\n", u, info.decoded_s, greedy);
    check(u == 4 && info.decoded_s == 8.0 && f == 0 && w == 0 && strcmp(fin.text, want.text) == 0,
          "exact in the quiet: the offline text of the audio to the last pass");
    check(greedy != 0 || (mark && same_ids), "exact in the quiet: made in the quiet, the finish decodes nothing");
    free(mark);
    if (f == 0)
        pn_asr_result_free(&fin);
    if (w == 0)
        pn_asr_result_free(&want);
    pn_asr_stream_close(s);
    free(a);
    unsetenv("PN_ASR_FINISH");
}

/* A live pass whose draft is what it writes (the same audio and prefix as the pass that wrote it): the prefill's own
 * pass takes the whole draft after the prefix, no more passes, the same text. */
static void test_live_draft(const float *x, size_t n)
{
    char *raw0 = NULL, *first = pass_text(x, n, "", &raw0);
    char *prefix = raw0 ? ref_prefix(raw0, 2) : NULL, *raw1 = NULL;
    char *want = prefix ? pass_text(x, n, prefix, &raw1) : NULL;
    int nt = 0;
    const int *last = pn_asr_last_ids(&nt);
    int *ids = nt > 0 ? malloc((size_t)nt * sizeof(int)) : NULL;
    if (ids)
        memcpy(ids, last, (size_t)nt * sizeof(int));
    pn_asr_result r;
    int rc = ids ? pn_asr_pass_draft(g_m, g_st, x, n, &g_opts, prefix, NULL, ids, nt, 0, &r, NULL) : -1;
    int took = pn_asr_last_drafted(), more = pn_asr_last_verify_passes();
    printf("  live draft: %d tokens taken, %d passes after the prefill's\n", took, more);
    check(rc == 0 && want && strcmp(r.text, want) == 0 && took > 0 && more == 0,
          "live draft: the prefill's own pass takes the draft after the prefix, same text");
    if (rc == 0)
        pn_asr_result_free(&r);
    free(ids);
    free(want);
    free(raw1);
    free(prefix);
    free(first);
    free(raw0);
}

/* The draft is found after a prefix by its bytes: a token and the two it was merged from read the same, either way
 * round; a draft that reads otherwise is not found. */
static void test_draft_align(void)
{
    int a = -1, b = -1, c = -1, nv = g_m->config.n_vocab;
    for (int i = 0; i < nv && c < 0; i++) {
        char *ci = pn_asr_token_bytes(g_m->tokenizer, i);
        size_t len = ci ? strlen(ci) : 0;
        for (int j = 0; len >= 2 && j < nv && c < 0; j++) {
            char *cj = pn_asr_token_bytes(g_m->tokenizer, j);
            size_t lj = cj ? strlen(cj) : 0;
            if (lj > 0 && lj < len && memcmp(ci, cj, lj) == 0)
                for (int k = 0; k < nv && c < 0; k++) {
                    char *ck = pn_asr_token_bytes(g_m->tokenizer, k);
                    if (ck && strcmp(ck, ci + lj) == 0)
                        c = i, a = j, b = k;
                    free(ck);
                }
            free(cj);
        }
        free(ci);
    }
    check(c >= 0, "align: the vocabulary has a token made of two others");
    if (c < 0)
        return;
    const uint32_t pre_c[1] = { (uint32_t)c }, pre_ab[2] = { (uint32_t)a, (uint32_t)b };
    const int d_ab[3] = { a, b, c }, d_c[2] = { c, a }, d_bad[2] = { b, a };
    check(pn_asr_draft_after_prefix(g_m, d_ab, 3, pre_c, 1) == 2, "align: a prefix token = two draft tokens");
    check(pn_asr_draft_after_prefix(g_m, d_c, 2, pre_ab, 2) == 1, "align: two prefix tokens = one draft token");
    check(pn_asr_draft_after_prefix(g_m, d_bad, 2, pre_c, 1) == -1, "align: other bytes: no draft");
    check(pn_asr_draft_after_prefix(g_m, d_c, 2, pre_c, 0) == 0, "align: no prefix: the draft from its start");
}

int main(void)
{
    char path[256];
    setenv("PN_ASR_SEGMENTS", "0", 1);   /* the whole-audio re-feed (test_qwen3_asr_segments covers segments) */
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_qwen3_asr_stream\n");
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    g_st = g_m ? pn_state_new(g_m) : NULL;
    check(g_m && g_st, "the tiny Qwen3-ASR model loads");
    size_t n = (size_t)(7.5 * SR);
    float *x = make_audio(n);
    if (g_m && g_st && x) {
        test_dictation(x, n);
        test_rate_48k(x, n);
        test_wake(x, n);
        test_wake_skips(x, n);
        test_rollback();
        test_limits(x);
        test_catch_up(x, n);
        test_finish_draft(x, n);
        test_prefix_check(x, 4 * SR);
        test_finish_live(x);
        test_finish_live_default(x);
        test_draft_align();
        test_live_draft(x, 4 * SR);
        test_quiet_skip(x);
        test_exact_in_quiet(x, n);
    }
    free(x);
    pn_state_free(g_st);
    pn_model_free(g_m);
    printf(g_failed ? "test_qwen3_asr_stream: FAILED\n" : "test_qwen3_asr_stream: all passed\n");
    return g_failed;
}
