/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_segments.c
 * @brief  A dictation in segments (qwen3_asr_stream.c, PN_ASR_SEGMENTS) on the tiny Qwen3-ASR model, CPU: speech
 *         with pauses, pushed in 0.25 s pieces, a pass every 0.75 s. Once a pass ends on a pause (after the least
 *         segment length) the next passes read only the audio from that pause on: every live text equals the ended
 *         segments' texts joined, then pn_asr_pass of the live segment's audio with the reference prefix rule
 *         counted from the segment's first chunk; the stable bytes cover the ended segments; the whole audio's
 *         encoder windows are primed on the stream's first state as they close, so the exact finish keeps them; the
 *         finish equals pn_asr_transcribe of all the audio (the offline text) byte for byte, as without segments;
 *         PN_ASR_SEGMENTS=0 ends none (every pass reads all the audio). A finish draft that keeps missing stops being
 *         checked after two later batched passes in a row that keep fewer than 4 of its tokens.
 *
 * No child processes. Red proof: -DPN_ASR_SEG_RED=1 (a live pass reads all the audio) fails the live texts;
 * -DPN_ASR_SEG_RED=2 (nothing primed) fails the finish's kept rows; -DPN_ASR_SEG_RED=3 (a missing draft checked to
 * its end) fails the two more batched passes.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/qwen3_asr_load.h"
#include "../src/models/qwen3_asr_pass.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_qwen3_asr_segments"
#define SR 16000

static int g_failed;
static pn_model *g_m;
static pn_state *g_st;
static pn_state *g_ref;   /* the reference passes' own state (the stream's keeps its rows) */
static const pn_asr_opts g_opts = { NULL, NULL, 24, 1 };   /* raw text, 24 tokens a pass */

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

/* Tones with quiet (zeros) before 0.3 s and at [3.5, 4.3), [7.5, 8.3), [11.0, 12.2) s and from 15 s, twice as loud
 * before 1 s (the clip's loudest frame comes first, so the mel clamp floor does not move later). */
static float *make_speech(size_t n)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++) {
        double t = (double)i / SR;
        int quiet = t < 0.3 || (t >= 3.5 && t < 4.3) || (t >= 7.5 && t < 8.3) || (t >= 11.0 && t < 12.2) || t >= 15.0;
        float g = t < 1.0 ? 2.0f : 1.0f;
        x[i] = quiet ? 0.0f
                     : g * (0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float)i / SR) +
                            0.1f * sinf(2.0f * 3.14159265f * (700.0f + (float)(i / 8000) * 150.0f) * (float)i / SR));
    }
    return x;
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

/* a, a space when both ends are non-space ASCII, then b: the stream's join, written out again. */
static char *join(const char *a, const char *b)
{
    size_t na = strlen(a), nb = strlen(b);
    int sp = na && nb && (unsigned char)a[na - 1] < 0x80 && (unsigned char)b[0] < 0x80 && a[na - 1] != ' ' &&
             b[0] != ' ' && a[na - 1] != '\n' && b[0] != '\n';
    char *s = malloc(na + nb + 2);
    snprintf(s, na + nb + 2, "%s%s%s", a, sp ? " " : "", b);
    return s;
}

static pn_asr_stream *open16(void)
{
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 0.75, 0 };
    char err[128] = "";
    return pn_asr_stream_open(g_m, g_st, SR, &g_opts, &so, err, sizeof err);
}

static void test_segments(const float *x, size_t n)
{
    setenv("PN_ASR_SEGMENTS", "2", 1);
    unsetenv("PN_ASR_FINISH");   /* exact */
    pn_asr_stream *s = open16();
    check(s != NULL, "a dictation stream opens");
    if (!s)
        return;
    size_t chunk = (size_t)(0.75 * SR), step = SR / 4, cur_at = 0;
    int passes = 0, match = 1, seen_segs = 0, seg_chunk0 = 0, stable_ok = 1, cuts = 0;
    char *done = strdup(""), *raw = strdup(""), *seg_text = strdup("");
    pn_asr_stream_info info;
    pn_asr_stream_segs sg;
    for (size_t pushed = 0; pushed + step <= n; pushed += step) {
        int u = pn_asr_stream_push(s, x + pushed, step);
        if (u <= 0)
            continue;
        pn_asr_stream_get(s, &info);
        pn_asr_stream_segs_get(s, &sg);
        size_t end = (size_t)llround(info.decoded_s * SR);
        int chunk_id = (int)(end / chunk) - 1, cut = u == 2;   /* this tick's chunk; two passes: a cut */
        if (sg.segs != seen_segs) {   /* a segment ended: its text is final */
            if (cut) {   /* at a pause in the new audio: a pass of it up to there was its last */
                char *prefix = ref_prefix(raw, chunk_id - seg_chunk0), *nraw = NULL;
                pn_asr_result r;
                int ok = pn_asr_pass(g_m, g_ref, x + cur_at, sg.ended_at - cur_at, &g_opts, prefix, NULL, &r,
                                     &nraw) == 0;
                free(prefix);
                free(nraw);
                free(seg_text);
                seg_text = ok ? r.text : strdup("");
                match &= ok;
                cuts++;
            }
            char *d = join(done, seg_text);
            free(done);
            done = d;
            free(raw);
            raw = strdup("");
            seg_chunk0 = chunk_id;
            cur_at = sg.seg_at;
        }
        char *prefix = ref_prefix(raw, chunk_id - seg_chunk0), *nraw = NULL;
        pn_asr_result r;
        int ok = pn_asr_pass(g_m, g_ref, x + cur_at, end - cur_at, &g_opts, prefix, NULL, &r, &nraw) == 0;
        free(prefix);
        free(seg_text);
        seg_text = ok ? r.text : strdup("");
        free(raw);
        raw = nraw ? nraw : strdup("");
        seen_segs = sg.segs;
        char *want = sg.segs > 0 ? join(done, seg_text) : strdup(seg_text);
        if (!ok || strcmp(want, info.text) != 0) {
            if (match)
                printf("  pass %d (segment %d from %.2f s, to %.2f s): \"%.60s\" vs \"%.60s\"\n", passes, sg.segs,
                       (double)cur_at / SR, info.decoded_s, info.text, want);
            match = 0;
        }
        if (sg.segs > 0 && info.stable_bytes < strlen(done))
            stable_ok = 0;
        free(want);
        passes += u;
    }
    pn_asr_stream_get(s, &info);
    pn_asr_stream_segs_get(s, &sg);
    printf("  %d passes, %d segments ended (%d at a pause inside a pass's new audio), the live one from %.2f s, "
           "%d windows primed\n", passes, sg.segs, cuts, (double)sg.seg_at / SR, sg.primed);
    check(sg.segs >= 3 && cuts >= 1, "pauses end segments (at a pass's end, and inside its new audio)");
    check(match, "every live text = the ended segments' texts + a pass over the live segment's audio only");
    check(stable_ok, "the ended segments' text counts as stable");
    check(sg.primed >= 1, "the whole audio's closed encoder windows are primed");
    pn_asr_result fin, off;
    int f = pn_asr_stream_finish(s, &fin);
    pn_asr_stream_segs_get(s, &sg);
    int o = pn_asr_transcribe(g_m, g_ref, x, (size_t)llround(info.decoded_s * SR), SR, &g_opts, NULL, NULL, &off);
    printf("  finish: \"%.60s\"; its decode kept %d rows\n", f == 0 ? fin.text : "", sg.kept);
    check(f == 0 && o == 0 && strcmp(fin.text, off.text) == 0,
          "the finish equals pn_asr_transcribe of the audio (the offline text), byte for byte");
    check(sg.kept >= 104, "the finish keeps the primed windows' rows (not prefilled again)");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (o == 0)
        pn_asr_result_free(&off);
    pn_asr_stream_close(s);

    setenv("PN_ASR_SEGMENTS", "0", 1);   /* off: today's passes over all the audio, the same finish */
    s = open16();
    for (size_t pushed = 0; s && pushed + step <= n; pushed += step)
        pn_asr_stream_push(s, x + pushed, step);
    pn_asr_stream_segs_get(s, &sg);
    f = s ? pn_asr_stream_finish(s, &fin) : -1;
    o = pn_asr_transcribe(g_m, g_ref, x, (size_t)llround(info.decoded_s * SR), SR, &g_opts, NULL, NULL, &off);
    check(sg.segs == 0 && f == 0 && o == 0 && strcmp(fin.text, off.text) == 0,
          "PN_ASR_SEGMENTS=0: no segments, the same finish");
    if (f == 0)
        pn_asr_result_free(&fin);
    if (o == 0)
        pn_asr_result_free(&off);
    pn_asr_stream_close(s);
    unsetenv("PN_ASR_SEGMENTS");
    free(done);
    free(raw);
    free(seg_text);
}

/* A finish draft that keeps missing (every third token wrong): after two later batched passes in a row that keep
 * fewer than 4 of its tokens the decode steps, two such passes and no more; the text is still the offline one. */
static void test_poor_draft(const float *x, size_t n)
{
    pn_asr_result off, fin;
    if (pn_asr_transcribe(g_m, g_ref, x, n, SR, &g_opts, NULL, NULL, &off) != 0)
        return;
    int nd = 0;
    const int *ids = pn_asr_last_ids(&nd);
    int *draft = nd > 0 ? malloc((size_t)nd * sizeof(int)) : NULL;
    for (int i = 0; draft && i < nd; i++)
        draft[i] = i % 3 == 2 ? (ids[i] + 1) % g_m->config.n_vocab : ids[i];
    int f = draft ? pn_asr_finish(g_m, g_ref, x, n, SR, &g_opts, NULL, draft, nd, &fin) : -1;
    int passes = pn_asr_last_verify_passes();
    printf("  a draft with every third token wrong (%d tokens): %d batched passes after the prefill's\n", nd, passes);
    check(f == 0 && strcmp(fin.text, off.text) == 0 && nd >= 12 && passes == 2,
          "a draft that keeps missing: two more batched passes, then steps; the offline text");
    if (f == 0)
        pn_asr_result_free(&fin);
    pn_asr_result_free(&off);
    free(draft);
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_qwen3_asr_segments\n");
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    g_st = g_m ? pn_state_new(g_m) : NULL;
    g_ref = g_m ? pn_state_new(g_m) : NULL;
    check(g_m && g_st && g_ref, "the tiny Qwen3-ASR model loads");
    size_t n = (size_t)(17.0 * SR);
    float *x = make_speech(n);
    if (g_m && g_st && g_ref && x) {
        test_segments(x, n);
        test_poor_draft(x, 4 * SR);   /* the first 4 s: one dictation piece */
    }
    free(x);
    pn_state_free(g_st);
    pn_state_free(g_ref);
    pn_model_free(g_m);
    printf(g_failed ? "test_qwen3_asr_segments: FAILED\n" : "test_qwen3_asr_segments: all passed\n");
    return g_failed;
}
